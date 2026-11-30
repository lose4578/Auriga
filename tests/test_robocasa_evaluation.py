"""RoboCasa evaluation plumbing end to end on the CPU.

A partition manifest of the RoboCasa group goes through the real queue preflight on this checkout (frozen-source
binding, configuration audit and projection, fresh-memory checks), fake gateway runs shaped like finished RoboCasa
episodes, a declared render-corruption retry, the first-attempt report, the Experiment Library's scene identity,
an archive import, and the evidence audit. No simulator, model, GPU or network.
"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from auriga.apps.evaluation.audit import audit
from auriga.apps.library.experiment_comparisons import ExperimentGroups
from auriga.apps.library.experiments import Catalog, import_run
from auriga.apps.library.scoring import load_effective_summary
from auriga.core.contracts import canonical
from scripts import benchmark_group as group
from scripts import benchmark_queue as queue
from scripts import robocasa_report as report
from auriga.apps.evaluation import retry
from support.robocasa_runs import fake_robocasa_run

GROUP = "robocasa365-target50-dev"
PARTITION = dict(group_id=GROUP, partition_id="e2e", blocks=[dict(tasks=["CloseFridge", "OpenDrawer"], seeds=[2]),
                                                           dict(tasks=["StirVegetables", "WaffleReheat"], seeds=[2])])
# Outcome of each attempt, in launch order per case.
OUTCOMES = {"CloseFridge__target__g2__l0": ["render_corrupted", "success"], "OpenDrawer__target__g2__l0": ["success"],
            "StirVegetables__target__g2__l0": ["failure"], "WaffleReheat__target__g2__l0": ["success"]}


def observation():
    return {"gpus": [dict(index=0, uuid="GPU-robocasa", utilization=0, free_mib=500000)], "error": None,
            "sample_started_monotonic": queue.time.monotonic()}


class RoboCasaEvaluationCheck(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for name, value in (("GPU_LOCK_DIR", self.root / "locks"), ("EXPERIMENT_SETTINGS", self.root / "experiments.json"),
                            ("WAKE_THREAD_FILE", self.root / "completion-thread")):
            patch = mock.patch.object(queue, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def test_manifest_queue_report_library_and_audit_agree_on_case_identity(self):
        library = self.root / "exp"
        config = queue.Config.from_dict({"backend": {"environment": "robocasa"},
                                         "queue": {"oom_retry": {"initial_delay_s": 1, "max_delay_s": 1}}})
        batch = library / "benchmark" / GROUP / "e2e"
        manifest = group.build_manifest(GROUP, batch / "runs", config=config, partition=PARTITION,
                                        max_parallel=2, max_cases_per_gpu=1)
        batch.mkdir(parents=True)
        manifest_path = batch / "queue-manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2))
        launches = []

        def gateway(args, **kwargs):
            run = Path(args[args.index("--run-dir") + 1])
            memory = args[args.index("--grasp-memory-dir") + 1]
            self.assertEqual(kwargs["env"]["AURIGA_GRASP_MEMORY_DIR"], memory)
            self.assertEqual(Path(kwargs["cwd"]), group.ROOT)
            effective = json.loads(Path(args[args.index("--config") + 1]).read_text())
            self.assertEqual(effective["backend"]["environment"], "robocasa")
            case_id, attempt = run.name.split(".oom-retry-")[0], 1 + (".oom-retry-" in run.name)
            task, seed = args[args.index("--task") + 1], int(args[args.index("--seed") + 1])
            fake_robocasa_run(run, task=task, seed=seed, outcome=OUTCOMES[case_id][attempt - 1], memory_dir=memory)
            launches.append((case_id, attempt, str(run), memory))
            return mock.Mock(pid=4242000 + len(launches), returncode=0, poll=mock.Mock(return_value=0))

        output = self.root / "queues" / "e2e"
        with mock.patch.object(queue, "sample_gpus", side_effect=observation), \
             mock.patch.object(queue, "SAMPLE_INTERVAL_S", .001), mock.patch.object(queue.subprocess, "Popen", side_effect=gateway):
            self.assertEqual(queue.run_queue(json.loads(manifest_path.read_text()), output, wait_timeout_s=30), 0)

        # Queue preflight bound the frozen checkout, audited the configuration and kept memory fresh per attempt.
        state = json.loads((output / "state.json").read_text())
        frozen = json.loads((output / "config.json").read_text())
        self.assertEqual(state["status"], "finished")
        self.assertEqual(list(frozen["manifest"]["source_bindings"]), [str(group.ROOT)])
        self.assertIn("auriga/apps/evaluation/queue.py", frozen["manifest"]["source_bindings"][str(group.ROOT)]["files"])
        self.assertEqual(json.loads((output / "effective_config.json").read_text())["backend"]["environment"], "robocasa")
        self.assertEqual((state["scheduling"]["max_cases_per_gpu"], state["scheduling"]["grasp_memory_isolation"]),
                         (1, "fresh_per_attempt"))
        self.assertEqual(sorted((case_id, attempt) for case_id, attempt, _, _ in launches),
                         sorted([(case_id, 1) for case_id in OUTCOMES] + [("CloseFridge__target__g2__l0", 2)]))
        retry = next(entry for entry in state["cases"] if entry["attempt_number"] == 2)
        self.assertEqual(retry["case"]["grasp_memory_dir"], str(batch / "runs" / "case-memories" / "CloseFridge__target__g2__l0") + ".oom-retry-01")
        self.assertTrue(all(entry["memory_check"]["state"] == "absent" for entry in state["cases"]))
        corrupted = next(task for task in state["logical_tasks"].values() if task["retries_started"])
        self.assertEqual((corrupted["first_attempt_outcome"], corrupted["final_attempt_outcome"]),
                         ("unscored_infrastructure", "scored_success"))

        # First-attempt report: the retried success never replaces the unscored first attempt.
        result = report.build_report(manifest_path, queue_output=output)
        aggregate = result["aggregate"]
        self.assertEqual((aggregate["cells"], aggregate["successes"], aggregate["scored"]), (4, 2, 3))
        self.assertEqual(aggregate["weighted_success_rate"], (18 * .5 + 16 * 0 + 16 * 1) / 50)
        self.assertEqual(result["diagnostics"], [])
        self.assertEqual(result["benchmark_partition"], "e2e")

        # Library scene identity: variant is the split, eval_seed the seed, layout 0; one attempt per cell.
        catalog = Catalog(library)
        catalog.scan()
        groups = [item for item in ExperimentGroups(library).snapshot(catalog)["groups"]
                  if item["manifest"] == f"benchmark/{GROUP}/e2e/queue-manifest.json"]
        self.assertEqual(len(groups), 1)
        rows = {row["case_id"]: row for row in groups[0]["cases"]}
        self.assertEqual(groups[0]["protocol_case_count"], 4)
        for case_id, row in rows.items():
            task = case_id.split("__")[0]
            self.assertEqual(row["case_key"], canonical([task, "target", 2, 0]))
            self.assertEqual((row["variant"], row["eval_seed"], row["layout_id"], row["selection"]), ("target", 2, 0, "single"))
        self.assertIsNone(rows["CloseFridge__target__g2__l0"]["run"]["summary"]["normalized_score"])
        self.assertEqual(rows["OpenDrawer__target__g2__l0"]["run"]["summary"]["normalized_score"], 1.0)

        # An imported archive keeps its RoboCasa scoring authority and identity.
        first_run = Path(next(run for case_id, _, run, _ in launches if case_id == "OpenDrawer__target__g2__l0"))
        imported = import_run(first_run, self.root / "imported-library", category="benchmark", task="OpenDrawer")
        effective = load_effective_summary(imported, imported / "evidence")
        self.assertEqual((effective["primary_outcome"], effective["termination_authority"], effective["runtime_protocol"]),
                         ("scored_success", "robocasa_environment", "robocasa-native-v1"))
        evidence = json.loads((imported / "evidence" / "manifest.json").read_text())
        self.assertEqual((evidence["task"], evidence["seed"], evidence["layout_id"]), ("OpenDrawer", 2, 0))

        # Integrity audit passes; the native profile accepts the backend-declared RoboCasa origin.
        self.assertTrue(audit(first_run)["passed"])
        (first_run / "codex-raw.jsonl").write_text("")
        self.assertEqual(audit(first_run, profile="native")["failures"],
                         ["no EE action", "no completed or validly native-terminal-interrupted turn"])


class CompliantQueueCheck(unittest.TestCase):
    """The compliant profile's queue rules on the same plumbing: opaque per-attempt case tokens, fresh memory per
    attempt, and relaunch only of attempts that executed no native step. The profile lookup is stubbed at its two
    use sites (manifest generation and the queue's relaunch rule); the configuration stays the placeholder."""

    PROFILE = "policy_observations_v2"
    # Launch-order outcomes per (task, seed).
    OUTCOMES = {("CloseFridge", 2): ["render_corrupted_pre_start", "success"],
                ("OpenDrawer", 2): ["render_corrupted"], ("StirVegetables", 2): ["failure"],
                ("WaffleReheat", 2): ["success"]}

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for name, value in (("GPU_LOCK_DIR", self.root / "locks"), ("EXPERIMENT_SETTINGS", self.root / "experiments.json"),
                            ("WAKE_THREAD_FILE", self.root / "completion-thread")):
            patch = mock.patch.object(queue, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        for target in (group, retry):
            patch = mock.patch.object(target, "compliance_profile", return_value=self.PROFILE)
            patch.start()
            self.addCleanup(patch.stop)
        self.config = queue.Config.from_dict({"backend": {"environment": "robocasa"},
                                              "queue": {"oom_retry": {"initial_delay_s": 1, "max_delay_s": 1}}})

    def test_opaque_tokens_fresh_memory_and_pre_start_relaunch_only(self):
        batch = self.root / "exp" / "benchmark" / GROUP / "compliant"
        manifest = group.build_manifest(GROUP, batch / "runs", config=self.config, partition=PARTITION, max_parallel=2)
        self.assertEqual((manifest["case_naming"], manifest["grasp_memory_isolation"]),
                         ("opaque_per_attempt", "fresh_per_attempt"))
        names = [Path(case[key]).name for case in manifest["cases"] for key in ("run_dir", "grasp_memory_dir")]
        self.assertTrue(all(retry.CASE_TOKEN.fullmatch(name) for name in names))
        self.assertEqual(len(set(names)), len(names))
        for case in manifest["cases"]:
            self.assertFalse(any(case["task"] in part for key in ("run_dir", "grasp_memory_dir")
                                 for part in Path(case[key]).parts))
            # The case identity stays in the observer manifest: tags and title name it, the protocol rows too.
            case_id = f"{case['task']}__target__g{case['seed']}__l0"
            self.assertIn(case_id, case["tag"])
        launches, attempts = [], {}

        def gateway(args, **kwargs):
            run = Path(args[args.index("--run-dir") + 1])
            memory = args[args.index("--grasp-memory-dir") + 1]
            key = (args[args.index("--task") + 1], int(args[args.index("--seed") + 1]))
            attempts[key] = attempts.get(key, 0) + 1
            fake_robocasa_run(run, task=key[0], seed=key[1], outcome=self.OUTCOMES[key][attempts[key] - 1],
                              memory_dir=memory)
            launches.append((key, attempts[key], run, Path(memory)))
            return mock.Mock(pid=4343000 + len(launches), returncode=0, poll=mock.Mock(return_value=0))

        output = self.root / "queues" / "compliant"
        with mock.patch.object(queue, "sample_gpus", side_effect=observation), \
             mock.patch.object(queue, "SAMPLE_INTERVAL_S", .001), mock.patch.object(queue.subprocess, "Popen", side_effect=gateway):
            # Nonzero: a cell's last attempt ended in a native failure that was not relaunched (as for exhausted
            # retries); the cell stays in the denominator as launched.
            self.assertEqual(queue.run_queue(json.loads(json.dumps(manifest)), output, wait_timeout_s=30), 1)
        state = json.loads((output / "state.json").read_text())
        self.assertEqual(state["status"], "finished")
        self.assertEqual((state["scheduling"]["relaunch_rule"], state["scheduling"]["case_naming"]),
                         ("pre_start_only", "opaque_per_attempt"))
        self.assertEqual(sorted((key, attempt) for key, attempt, _, _ in launches),
                         sorted([(key, 1) for key in self.OUTCOMES] + [(("CloseFridge", 2), 2)]))
        # The pre-start failure was relaunched under fresh tokens, both run and memory, in the same parents.
        (first_run, first_memory), (second_run, second_memory) = [
            (run, memory) for key, _, run, memory in sorted(launches, key=lambda item: item[1]) if key == ("CloseFridge", 2)]
        for first, second in ((first_run, second_run), (first_memory, second_memory)):
            self.assertEqual(first.parent, second.parent)
            self.assertNotEqual(first.name, second.name)
            self.assertTrue(retry.CASE_TOKEN.fullmatch(second.name))
        self.assertTrue(all(entry["memory_check"]["state"] == "absent" for entry in state["cases"]))
        relaunched = next(entry for entry in state["cases"] if entry["attempt_number"] == 2)
        self.assertEqual(relaunched["previous_attempt_run_dir"], str(first_run))
        # The failure after native steps counts as launched: no relaunch, recorded with its reason.
        refused = next(entry for entry in state["cases"] if entry["case"]["task"] == "OpenDrawer")
        self.assertEqual(refused["retry_status"], "refused_after_native_steps")
        decisions = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()
                     if json.loads(line)["kind"] == "oom_retry_decision"]
        self.assertEqual(sorted((item["retry_status"], item["native_steps_executed"]) for item in decisions),
                         [("refused_after_native_steps", 40), ("scheduled", 0)])
        logical = {task["attempts"][0]["case"]["task"]: task for task in state["logical_tasks"].values()}
        self.assertEqual(logical["OpenDrawer"]["status"], "refused_after_native_steps")
        # The first-launch report reads the tokens through the manifest's case tags.
        manifest_path = batch / "queue-manifest.json"
        manifest_path.write_text(json.dumps(manifest))
        result = report.build_report(manifest_path, queue_output=output)
        self.assertEqual((result["aggregate"]["cells"], result["aggregate"]["successes"]), (4, 1))
        self.assertEqual(result["diagnostics"], [])

    def test_a_compliant_queue_refuses_case_named_or_shared_memory_manifests(self):
        batch = self.root / "exp" / "named"
        manifest = group.build_manifest(GROUP, batch / "runs", config=self.config, partition=PARTITION)
        named = json.loads(json.dumps(manifest))
        named.pop("case_naming")
        token_named = json.loads(json.dumps(manifest))
        case = token_named["cases"][0]
        case["run_dir"] = str(Path(case["run_dir"]).with_name(case["task"] + "__target__g2__l0"))
        leaking_root = json.loads(json.dumps(manifest))
        case = leaking_root["cases"][1]
        case["run_dir"] = str(Path(case["run_dir"]).parent / case["task"] / Path(case["run_dir"]).name)
        for name, document, error in (
                ("undeclared", named, "robocasa_compliance_requires_grasp_memory_isolation_fresh_per_attempt"),
                ("case-named", token_named, "requires a case-token run_dir name"),
                ("task-in-path", leaking_root, "forbids the task name in run_dir")):
            with self.subTest(manifest=name), self.assertRaisesRegex(ValueError, error):
                queue.run_queue(document, self.root / "queues" / name, wait_timeout_s=30)
            self.assertFalse((self.root / "queues" / name).exists())


if __name__ == "__main__":
    unittest.main()
