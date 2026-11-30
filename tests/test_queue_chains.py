"""Chained evaluation-queue cases (auriga/apps/evaluation/chains.py) through the real queue on the CPU.

A manifest of the sequential development group (four tasks x trials 0..2, one chain per task) goes through the real
queue preflight; fake gateways write finished RoboCasa runs and their trial snapshot. Covered: a successor is admitted
only after its predecessor exited and starts from that predecessor's snapshot (path and sha256 on its command line); a
missing snapshot breaks the rest of that chain only, without stalling the queue; a pre-start relaunch of a chain member
keeps its inherited snapshot, its successor waits for the relaunch, and the official report follows the chain through
the relaunch (consistent, listed in relaunched_inputs) while counting the first launch; an interrupted queue is
continued by a new queue that runs exactly the never-launched trials at their original directories; a stopping queue
gives a started trial's gateway its hold-step deadline beyond the shutdown grace; the manifest rules and the refusal of
OOM recovery for chained manifests. No simulator, model, GPU or network.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import tempfile
import unittest
from unittest import mock

from auriga.apps.evaluation import chains, retry
from auriga.robot.backends.robocasa import backend as robocasa_backend
from scripts import benchmark_group as group
from scripts import benchmark_queue as queue
from scripts import robocasa_official_report as official_report
from support.robocasa_runs import fake_robocasa_run
from test_config import robocasa_file

GROUP = "robocasa365-target50-sequential-dev"
ARTIFACT = "private/robot/trial_rng_snapshot.json"
TASKS = ("CloseFridge", "PreSoakPan", "RinseSinkBasin", "TurnOnSinkFaucet")
PARTITION = dict(group_id=GROUP, partition_id="p4x3", blocks=[dict(tasks=list(TASKS), trials=[0, 1, 2])])


def observation():
    return {"gpus": [dict(index=0, uuid="GPU-chains", utilization=0, free_mib=500000)], "error": None,
            "sample_started_monotonic": queue.time.monotonic()}


def case_id(task, trial):
    return f"{task}__target__s11__t{trial}"


class ChainQueueCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for name, value in (("GPU_LOCK_DIR", self.root / "locks"), ("EXPERIMENT_SETTINGS", self.root / "experiments.json"),
                            ("WAKE_THREAD_FILE", self.root / "completion-thread")):
            patch = mock.patch.object(queue, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        # The sandbox host check is the sandbox suites' (test_sandbox_preflight); here the host is taken as capable.
        patch = mock.patch("auriga.apps.evaluation.sandbox_preflight.sandbox_preflight",
                           return_value={"status": "passed", "checks": []})
        patch.start()
        self.addCleanup(patch.stop)
        self.config = robocasa_file("robocasa-sequential-dev.json", self.root).with_overrides(
            {"queue": {"oom_retry": {"initial_delay_s": 1, "max_delay_s": 1}}})
        self.launches = []

    def manifest(self, name="chains"):
        batch = self.root / "exp" / "benchmark" / GROUP / name
        manifest = group.build_manifest(GROUP, batch / "runs", config=self.config, partition=PARTITION, max_parallel=4)
        batch.mkdir(parents=True)
        path = batch / "queue-manifest.json"
        path.write_text(json.dumps(manifest, indent=2))
        return path, json.loads(path.read_text())

    def gateway(self, outcomes=None, missing=(), interrupt_at=None):
        """Popen stand-in: one finished synthetic run per launch, with the worker's copy of the inherited snapshot and
        its own snapshot (kind episode_end, reset ordinal trial + 1) unless (task, trial) is missing or the launch
        failed before its first step."""
        outcomes = outcomes or {}

        def launch(args, **kwargs):
            value = lambda flag: args[args.index(flag) + 1] if flag in args else None
            run, task, trial = Path(value("--run-dir")), value("--task"), int(value("--trial-index"))
            attempt = 1 + sum(1 for item in self.launches if (item["task"], item["trial"]) == (task, trial))
            outcome = outcomes.get((task, trial, attempt), "success")
            fake_robocasa_run(run, task=task, seed=int(value("--seed")), outcome=outcome,
                              memory_dir=value("--grasp-memory-dir"))
            (run / "private" / "robot").mkdir(parents=True, exist_ok=True)
            if value("--inherited-artifact") is not None:
                # The worker keeps the state it started from (trial_rng_snapshot_in.json) before it builds anything.
                shutil.copyfile(value("--inherited-artifact"), run / "private" / "robot" / "trial_rng_snapshot_in.json")
            if (task, trial) not in missing and outcome != "render_corrupted_pre_start":
                (run / ARTIFACT).write_text(json.dumps({"kind": "episode_end", "task": task, "trial_index": trial,
                                                        "official_reset_ordinal": trial + 1, "attempt": attempt,
                                                        "from": value("--inherited-artifact-sha256")}))
            self.launches.append(dict(task=task, trial=trial, attempt=attempt, run_dir=str(run),
                                      inherited=value("--inherited-artifact"),
                                      inherited_sha256=value("--inherited-artifact-sha256")))
            if interrupt_at is not None and len(self.launches) == interrupt_at:
                os.kill(os.getpid(), signal.SIGTERM)
            return mock.Mock(pid=4545000 + len(self.launches), returncode=0, poll=mock.Mock(return_value=0))
        return launch

    def run_queue(self, manifest, output, **gateway):
        with mock.patch.object(queue, "sample_gpus", side_effect=observation), \
                mock.patch.object(queue, "SAMPLE_INTERVAL_S", .001), \
                mock.patch.object(queue.subprocess, "Popen", side_effect=self.gateway(**gateway)):
            return queue.run_queue(json.loads(json.dumps(manifest)), output, wait_timeout_s=30)

    @staticmethod
    def state(output):
        return json.loads((Path(output) / "state.json").read_text())


class ChainAdmissionTests(ChainQueueCase):
    def test_a_trial_waits_for_its_predecessor_and_starts_from_its_snapshot(self):
        path, manifest = self.manifest()
        self.assertEqual(self.run_queue(manifest, self.root / "queue"), 0)
        by_cell = {(item["task"], item["trial"]): item for item in self.launches}
        self.assertEqual(len(self.launches), 12)
        for task in TASKS:
            order = [self.launches.index(by_cell[(task, trial)]) for trial in range(3)]
            self.assertEqual(order, sorted(order))
            self.assertEqual((by_cell[(task, 0)]["inherited"], by_cell[(task, 0)]["inherited_sha256"]), (None, None))
            for trial in (1, 2):
                previous = Path(by_cell[(task, trial - 1)]["run_dir"]) / ARTIFACT
                self.assertEqual(by_cell[(task, trial)]["inherited"], str(previous.resolve()))
                self.assertEqual(by_cell[(task, trial)]["inherited_sha256"],
                                 hashlib.sha256(previous.read_bytes()).hexdigest())
        state = self.state(self.root / "queue")
        self.assertEqual(state["status"], "finished")
        self.assertEqual((state["scheduling"]["chains"]["members"], state["scheduling"]["chains"]["roots"]), (12, 4))
        statuses = sorted((entry["chain"]["case_id"], entry["chain"]["status"]) for entry in state["cases"])
        self.assertEqual(statuses, sorted((case_id(task, trial), "root" if trial == 0 else "released")
                                          for task in TASKS for trial in range(3)))
        released = [entry for entry in state["cases"] if entry["chain"]["status"] == "released"]
        self.assertTrue(all(entry["inherited_artifact"]["case_id"] == entry["chain"]["depends_on"] for entry in released))
        events = [json.loads(line)["kind"] for line in (self.root / "queue" / "events.jsonl").read_text().splitlines()]
        self.assertEqual(events.count("chain_released"), 8)
        # The first-launch report reads every trial of the original manifest.
        report = official_report.build_report(path, queues=[self.root / "queue"])
        self.assertEqual((report["aggregate"]["cells"], report["aggregate"]["successes"], report["chain_breaks"]),
                         (12, 12, []))
        self.assertEqual((report["chain_integrity"]["consistent"], report["chain_integrity"]["relaunched_inputs"],
                          report["chain_integrity"]["stale_inputs"]), (True, [], []))
        self.assertEqual(report["leaderboard_blockers"], ["not_the_official_group"])

    def test_a_missing_snapshot_breaks_the_rest_of_that_chain_only(self):
        _, manifest = self.manifest()
        self.assertEqual(self.run_queue(manifest, self.root / "queue", missing={("CloseFridge", 0)}), 1)
        launched = {(item["task"], item["trial"]) for item in self.launches}
        self.assertEqual(launched, {(task, trial) for task in TASKS for trial in range(3)}
                         - {("CloseFridge", 1), ("CloseFridge", 2)})
        state = self.state(self.root / "queue")
        self.assertEqual(state["status"], "finished")                           # finished, not stalled
        broken = {entry["chain"]["case_id"]: entry for entry in state["cases"] if entry["chain"]["status"] == "broken"}
        self.assertEqual(set(broken), {case_id("CloseFridge", 1), case_id("CloseFridge", 2)})
        for entry in broken.values():
            self.assertEqual((entry["status"], entry["not_started_reason"], entry["chain"]["broken_reason"],
                              entry["chain"]["broken_at"]),
                             ("not_started", "chain_broken", "predecessor_artifact_missing", case_id("CloseFridge", 0)))

    def test_a_relaunched_member_keeps_its_snapshot_and_its_successor_waits_for_the_relaunch(self):
        path, manifest = self.manifest()
        outcomes = {("PreSoakPan", 1, 1): "render_corrupted_pre_start"}
        self.assertEqual(self.run_queue(manifest, self.root / "queue", outcomes=outcomes), 0)
        attempts = [item for item in self.launches if (item["task"], item["trial"]) == ("PreSoakPan", 1)]
        self.assertEqual([item["attempt"] for item in attempts], [1, 2])
        self.assertEqual(attempts[0]["inherited"], attempts[1]["inherited"])        # the same scene again
        successor = next(item for item in self.launches if (item["task"], item["trial"]) == ("PreSoakPan", 2))
        self.assertGreater(self.launches.index(successor), self.launches.index(attempts[1]))
        self.assertEqual(successor["inherited"], str((Path(attempts[1]["run_dir"]) / ARTIFACT).resolve()))
        # The report counts the first launch (unscored: a failure of its task) and follows the chain through the
        # relaunch the queue released the successor with: consistent, the successor listed among relaunched inputs.
        report = official_report.build_report(path, queues=[self.root / "queue"])
        cell = next(item for item in report["cells"] if item["case_id"] == case_id("PreSoakPan", 1))
        self.assertEqual((cell["outcome"], cell["run_dir"]), ("unscored_infrastructure", attempts[0]["run_dir"]))
        self.assertTrue(report["chain_integrity"]["consistent"], report["chain_integrity"]["problems"])
        self.assertEqual(report["chain_integrity"]["relaunched_inputs"],
                         [dict(case_id=case_id("PreSoakPan", 2), predecessor=case_id("PreSoakPan", 1),
                               source_run_dir=attempts[1]["run_dir"], attempt_number=2)])
        self.assertNotIn("chain_integrity", report["leaderboard_blockers"])
        # Without the queue's records the relaunch is invisible: the successor's input reads as foreign.
        bare = official_report.build_report(path)
        self.assertEqual([(item["case_id"], item["code"]) for item in bare["chain_integrity"]["problems"]],
                         [(case_id("PreSoakPan", 2), "input_is_not_the_predecessor_output")])

    def test_a_queue_stop_gives_a_started_trial_its_hold_step_deadline(self):
        _, manifest = self.manifest()
        horizon, deadlines, children = 4350, {}, []

        def launch(args, **kwargs):
            run = Path(args[args.index("--run-dir") + 1])
            run.mkdir(parents=True)
            # A started trial: its manifest records the worker's native step limit (the official horizon).
            (run / "manifest.json").write_text(json.dumps({"capabilities": {"action_budget": {"native_step_limit": horizon}}}))
            child = mock.Mock(pid=4646000 + len(children), returncode=None)
            child.poll.side_effect = lambda: child.returncode
            children.append(child)
            if len(children) == 1:
                os.kill(os.getpid(), signal.SIGTERM)
            return child

        def cleanup(process):
            tracker = mock.Mock(errors=[], remaining=mock.Mock(return_value=[]))

            def wait(deadline):
                deadlines[process.pid] = deadline - queue.time.monotonic()
                process.returncode = 0
                return True
            tracker.wait.side_effect = wait
            return tracker
        with mock.patch.object(queue, "sample_gpus", side_effect=observation), \
                mock.patch.object(queue.subprocess, "Popen", side_effect=launch), \
                mock.patch.object(queue, "GatewayCleanup", side_effect=cleanup):
            self.assertEqual(queue.run_queue(json.loads(json.dumps(manifest)), self.root / "stopped", wait_timeout_s=30), 1)
        stopped = [entry for entry in self.state(self.root / "stopped")["cases"] if entry.get("queue_cleanup")]
        expected = (queue.SHUTDOWN_GRACE_S + robocasa_backend.REPLY_GRACE_S
                    + robocasa_backend.PADDING_STEP_TIMEOUT_S * horizon)
        self.assertTrue(stopped)
        for entry in stopped:
            self.assertEqual(entry["queue_cleanup"]["grace_s"], expected)
        self.assertTrue(all(abs(value - expected) < 5 for value in deadlines.values()), deadlines)
        # Before its manifest, or without a trial index, a case keeps the plain grace.
        absent = str(self.root / "absent")
        self.assertEqual(queue.trial_finish_grace_s({"case": {"run_dir": absent, "trial_index": 3}}, "robocasa"),
                         robocasa_backend.REPLY_GRACE_S)
        self.assertEqual(queue.trial_finish_grace_s({"case": {"run_dir": absent}}, "robocasa"), 0.0)

    def test_an_interrupted_queue_is_continued_with_exactly_its_never_launched_trials(self):
        path, manifest = self.manifest()
        self.assertEqual(self.run_queue(manifest, self.root / "first", interrupt_at=6), 1)
        first = self.state(self.root / "first")
        self.assertEqual(first["status"], "interrupted")
        launched = {(item["task"], item["trial"]) for item in self.launches}
        self.assertEqual(len(launched), 6)
        continuation, record = chains.continuation_manifest(self.root / "first")
        remaining = [(case["task"], case["trial_index"]) for case in continuation["cases"]]
        self.assertEqual(set(remaining), {(task, trial) for task in TASKS for trial in range(3)} - launched)
        originals = {case["case_id"]: case for case in manifest["cases"]}
        for case in continuation["cases"]:
            self.assertEqual((case["run_dir"], case["grasp_memory_dir"]),
                             (originals[case["case_id"]]["run_dir"], originals[case["case_id"]]["grasp_memory_dir"]))
        externals = continuation["chain_predecessors"]
        self.assertEqual(set(externals), {case["depends_on"] for case in continuation["cases"]
                                          if case["depends_on"] not in {item["case_id"] for item in continuation["cases"]}})
        self.assertTrue(all(item["cleanup_confirmed"] for item in externals.values()))
        self.assertEqual(record["remaining_cases"], 6)
        before = len(self.launches)
        self.assertEqual(self.run_queue(continuation, self.root / "second"), 0)
        second = self.launches[before:]
        self.assertEqual({(item["task"], item["trial"]) for item in second}, set(remaining))   # nothing rerun
        by_cell = {(item["task"], item["trial"]): item for item in self.launches}
        for task, trial in remaining:
            previous = Path(by_cell[(task, trial - 1)]["run_dir"]) / ARTIFACT
            self.assertEqual(by_cell[(task, trial)]["inherited"], str(previous.resolve()))
        report = official_report.build_report(path, queues=[self.root / "first", self.root / "second"])
        self.assertEqual((report["aggregate"]["cells"], report["aggregate"]["successes"], report["chain_breaks"],
                          report["all_cells_accounted"], report["chain_integrity"]["consistent"]), (12, 12, [], True, True))
        # A continuation of a fully launched queue has nothing to run; a live queue cannot be continued.
        with self.assertRaisesRegex(ValueError, "chain_continuation_has_no_remaining_cases"):
            chains.continuation_manifest(self.root / "second")
        live = self.root / "live"
        live.mkdir()
        (live / "state.json").write_text(json.dumps(dict(first, status="running")))
        (live / "config.json").write_text((self.root / "first" / "config.json").read_text())
        with self.assertRaisesRegex(ValueError, "chain_continuation_requires_a_terminal_queue"):
            chains.continuation_manifest(live)
        # Chained manifests are continued, never recovered by OOM recovery (a relaunch would leave successors behind).
        with self.assertRaisesRegex(ValueError, "chained manifests are continued with --continue-from"):
            retry.recover_oom(self.root / "first")


class ChainManifestRuleTests(ChainQueueCase):
    def test_the_queue_refuses_malformed_chains_before_any_output_exists(self):
        _, manifest = self.manifest()
        cases = manifest["cases"]
        index = {case["case_id"]: position for position, case in enumerate(cases)}

        def variant(change):
            document = json.loads(json.dumps(manifest))
            change(document["cases"])
            return document
        first, second = index[case_id("CloseFridge", 1)], index[case_id("CloseFridge", 2)]
        rules = [
            ("duplicate", lambda items: items[second].update(case_id=case_id("CloseFridge", 1)), "duplicate_case_id"),
            ("forward", lambda items: items[first].update(depends_on=case_id("CloseFridge", 2)),
             "chain_depends_on_requires_an_earlier_case"),
            ("fan-out", lambda items: items[second].update(depends_on=case_id("CloseFridge", 0), trial_index=1),
             "chain_predecessor_has_two_successors"),
            ("undeclared", lambda items: items[first].update(inherit_artifact="actor/notes.txt"),
             "inherit_artifact_not_declared_by_backend"),
            ("escaping", lambda items: items[first].update(inherit_artifact="../other/private/robot/x.json"),
             "invalid_inherit_artifact"),
            ("half", lambda items: items[first].pop("inherit_artifact"),
             "chain_case_requires_depends_on_and_inherit_artifact"),
            ("arithmetic", lambda items: items[second].update(trial_index=5), "chain_trial_index_must_follow"),
        ]
        for name, change, error in rules:
            with self.subTest(rule=name), self.assertRaisesRegex(ValueError, error):
                queue.run_queue(variant(change), self.root / "queues" / name, wait_timeout_s=30)
            self.assertFalse((self.root / "queues" / name).exists())

    def test_the_plan_and_the_provisional_inheritance(self):
        cases = [dict(case_id="a", cwd="/x", run_dir="/runs/a", trial_index=0),
                 dict(case_id="b", cwd="/x", run_dir="/runs/b", trial_index=1, depends_on="a", inherit_artifact=ARTIFACT),
                 dict(case_id="c", cwd="/x", run_dir="/runs/c", trial_index=3, depends_on="z", inherit_artifact=ARTIFACT)]
        plan = chains.chain_plan(cases, {"z": {"run_dir": "/old/z"}}, (ARTIFACT,))
        self.assertEqual((plan[1]["predecessor_index"], plan[2]["external"]), (0, {"run_dir": "/old/z"}))
        self.assertEqual(chains.provisional_inheritance(cases, plan),
                         {1: {"path": "/runs/a/" + ARTIFACT, "sha256": None}, 2: {"path": "/old/z/" + ARTIFACT, "sha256": None}})
        self.assertEqual(chains.chain_plan([dict(cwd="/x", run_dir="/r")], None, ()), {})
        with self.assertRaisesRegex(ValueError, "chain_case_requires_case_id"):
            chains.chain_plan([dict(depends_on="a", inherit_artifact=ARTIFACT)], None, (ARTIFACT,))
        with self.assertRaisesRegex(ValueError, "chain_members_require_one_checkout"):
            chains.chain_plan([cases[0], dict(cases[1], cwd="/y")], None, (ARTIFACT,))

    def test_an_artifact_must_be_a_regular_file_inside_its_run(self):
        run = self.root / "run"
        (run / "private" / "robot").mkdir(parents=True)
        with self.assertRaises(chains.ChainBreak) as missing:
            chains.resolve_artifact(run, ARTIFACT)
        self.assertEqual(missing.exception.reason, "predecessor_artifact_missing")
        outside = self.root / "outside.json"
        outside.write_text("{}")
        (run / ARTIFACT).symlink_to(outside)
        with self.assertRaises(chains.ChainBreak):
            chains.resolve_artifact(run, ARTIFACT)
        (run / ARTIFACT).unlink()
        (run / ARTIFACT).write_text('{"a": 1}')
        artifact = chains.resolve_artifact(run, ARTIFACT)
        self.assertEqual(artifact["sha256"], hashlib.sha256(b'{"a": 1}').hexdigest())
        chains.verify_inherited(artifact)
        (run / ARTIFACT).write_text('{"a": 2}')
        with self.assertRaises(chains.ChainBreak) as changed:
            chains.verify_inherited(artifact)
        self.assertEqual(changed.exception.reason, "inherited_artifact_changed")


if __name__ == "__main__":
    unittest.main()
