"""RoboCasa tool replay (auriga/apps/replay/robocasa_tool_replay.py) on CPU.

A recording is made the way a live run makes one: the real Workbench (fake agent session) on the real RoboCasa backend,
whose worker command line runs the real worker protocol and adapter on tests/robocasa_fixture.py's kitchen in a
subprocess; each scripted tool call takes the Codex session's dispatch and the Codex client's reply path
(RecordedClient._approval), and both the call and the reply are written to codex-raw.jsonl by the run Store. Both the
recording and the replay run the shipped parity condition, configs/robocasa-v1-parity.json, unchanged; the fixture's
host paths reach the recording as overrides, and the replay takes them from its command line, else from the recording.
The replay runs through its CLI entry on the same fixture worker launcher. Covered: call matching (arrival order,
JSON-RPC ids, unanswered calls, other RPC traffic), the session's namespace rule for deferred tools, the normalisation
rules, the skip list, identity with the recording and the first divergent call, native context compactions, the success
probe (observer only), research motion patches and the progress trace through the CLI, the fail-closed write guard,
and summarize. The
probe entry itself is tested in test_robocasa_probe_worker. No MuJoCo, robosuite, RPent, SAM service or model is
involved.
"""
import asyncio
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from auriga.apps.gateway.workbench import Workbench
from auriga.apps.replay import robocasa_probe_worker as probe_worker
from auriga.apps.replay import robocasa_tool_replay as replay
from auriga.core.config import Config
from auriga.cortex.session.codex import DYNAMIC_TOOL_NAMESPACE, RecordedClient
from support.fake_agent import FakeAgentSession

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
PARITY = ROOT / "configs" / "robocasa-v1-parity.json"
CLOSE_ERROR = "AURIGA_ROBOCASA_TEST_NATIVE_CLOSE_ERROR"
FIXTURE_PREFIX = f"""import os, sys
sys.path.insert(0, {str(TESTS)!r})
import robocasa_fixture
_kitchen_init, _kitchen_close = robocasa_fixture.FixtureKitchen.__init__, robocasa_fixture.FixtureKitchen.close
def _kitchen(self, *args, **kwargs):
    _kitchen_init(self, *args, **kwargs)
    self.facade.env._check_success = self.env.check_success    # robosuite's own success read
def _close(self):
    if os.environ.get({CLOSE_ERROR!r}):                          # the native environment close raises
        raise RuntimeError("native close failed")
    _kitchen_close(self)
robocasa_fixture.FixtureKitchen.__init__, robocasa_fixture.FixtureKitchen.close = _kitchen, _close
"""
LAUNCH = {
    replay.WORKER_MODULE: FIXTURE_PREFIX + "robocasa_fixture.serve_fixture(sys.argv[1:])\n",
    replay.PROBE_MODULE: FIXTURE_PREFIX + ("from auriga.apps.replay import robocasa_probe_worker\n"
                                           "robocasa_probe_worker.install_from_environment()\n"
                                           "robocasa_fixture.serve_fixture(sys.argv[1:])\n"),
}
PLAN = dict(plan="Observe the drawer, then pull its handle open and check the result.", ledger=[])
# The scripted episode: what a model asked for, in order, as (tool, arguments, native namespace). Skipped tools get a
# fabricated recorded reply. robot_capabilities is a deferred tool: Codex calls it in the dynamic-tool namespace, and
# the call without it is refused by the session's dispatch.
SCRIPT = (
    ("robot_observe", {}, None),
    ("task_plan", PLAN, None),
    ("robot_capabilities", {"detail": "summary"}, DYNAMIC_TOOL_NAMESPACE),
    ("robot_capabilities", {"detail": "summary"}, None),
    ("robot_action", {"stages": [{"kind": "wait", "steps": 3}]}, None),
    ("back_project_batch", {"pixels": [[1, 2], [3, 4]]}, None),
    ("object_table", {"queries": ["drawer handle"]}, None),
    ("task_progress", {}, None),
    ("program_run", {"source": "print(1)"}, None),
    ("program_status", {"job_id": "job_1"}, None),
    ("robot_action", {"stages": [{"kind": "wait", "steps": 2}]}, None),
    ("robot_action", {"stages": [{"kind": "move"}]}, None),
    ("query_world_map", {}, None),
)
TOOLS = [tool for tool, _, _ in SCRIPT]
COMPARED = [tool for tool in TOOLS if tool not in replay.SKIPPED_TOOLS]
ACTIONS = [index for index, tool in enumerate(TOOLS) if tool == "robot_action"]      # 3, 2 and 0 native steps


def compared_before(call):
    """The position of recorded call ``call`` among the compared calls."""
    return sum(tool not in replay.SKIPPED_TOOLS for tool in TOOLS[:call])
FABRICATED = {"success": True, "contentItems": [{"type": "inputText", "text": "{\"status\": \"not replayed\"}"}]}


class FixtureLauncher:
    """Popen stand-in of RobotProcess: the module the backend starts runs as the fixture worker (or the probe entry
    around it) with the command's own arguments; every command and environment is kept."""

    def __init__(self, environment=None):
        self.extra, self.commands, self.environments = dict(environment or {}), [], []
        self.popen = subprocess.Popen

    def __call__(self, command, **options):
        index = command.index("-m") if "-m" in command else -1
        if index < 0 or command[index + 1] not in LAUNCH:
            return self.popen(command, **options)        # the patch is module wide (git and other subprocesses)
        self.commands.append(list(command))
        options["env"] = dict(options["env"], **self.extra)
        self.environments.append(options["env"])
        return self.popen(command[:index] + ["-c", LAUNCH[command[index + 1]]] + command[index + 2:], **options)

    @contextmanager
    def patched(self):
        with mock.patch("auriga.robot.backends.robodojo.robot_process.subprocess.Popen", side_effect=self):
            yield self


async def record_run(directory, config_path, host_root, script=SCRIPT, *, environment=None, compaction_before=None,
                     unanswered=True):
    """A recorded run at ``directory`` (see the module docstring); returns the recorded thread id. ``host_root`` is the
    fixture's backend root; the worker runs under this interpreter and no terminal is attached."""
    root = directory.parent
    config = Config.load(config_path, environ={}, overrides=dict(
        run=dict(task="OpenDrawer", seed=2), backend=dict(root=str(host_root), python=sys.executable),
        features=dict(grasp_memory_dir=str(root / f"{directory.name}-memory"), terminal=False),
        model=dict(codex_home=str(root / "codex-home"))))
    sessions = []

    def create(config, run_dir, store, tool_handler, *, price_card=None, task_planning=None):
        sessions.append(FakeAgentSession(run_dir, store, tool_handler, price_card=price_card))
        return sessions[-1]
    with ExitStack() as stack:
        stack.enter_context(FixtureLauncher(environment).patched())
        stack.enter_context(mock.patch("auriga.apps.gateway.workbench.create_session", side_effect=create))
        workbench = Workbench(directory, config=config)
        try:
            await workbench.start("", benchmark=True)
            session, store = sessions[0], workbench.store
            deferred = {tool["name"] for tool in workbench.actor_tools() if tool.get("deferLoading", False)}

            def dispatch(params):                      # CodexSession's tool callback: namespace check, then Harness
                if params.get("namespace") != (DYNAMIC_TOOL_NAMESPACE if params["tool"] in deferred else None):
                    raise ValueError("native_tool_call_namespace_mismatch")
                return session.tool_handler(params)
            client = SimpleNamespace(tool_handler=dispatch, store=store)
            # Client RPC traffic sharing ids with server requests never pairs with a tool call.
            store.raw_codex("sent", dict(id=3, method="thread/read", params=dict(threadId=session.thread_id)))
            store.raw_codex("received", dict(id=3, result=dict(thread=dict(id=session.thread_id))))
            for index, (tool, arguments, namespace) in enumerate(script):
                if index == compaction_before:
                    # A native context compaction: the Codex session moves the image-context epoch.
                    item = dict(id="compaction-1", type="contextCompaction")
                    store.raw_codex("received", dict(method="item/started", params=dict(threadId=session.thread_id,
                                                                                        turnId=session.turn_id, item=item)))
                    store.set_state("runtime", "image_context_epoch", dict(
                        source="native_context_compaction", thread_id=session.thread_id, item_id="compaction-1",
                        phase="item/started"))
                params = dict(threadId=session.thread_id, turnId=session.turn_id, callId=f"call_{index}", tool=tool,
                              arguments=arguments, **({"namespace": namespace} if namespace else {}))
                store.raw_codex("received", dict(id=index + 1, method="item/tool/call", params=params))
                reply = (FABRICATED if tool in replay.SKIPPED_TOOLS else
                         await asyncio.to_thread(RecordedClient._approval, client, "item/tool/call", params))
                store.raw_codex("sent", dict(id=index + 1, result=reply))
            if unanswered:
                store.raw_codex("received", dict(id=99, method="item/tool/call", params=dict(
                    threadId=session.thread_id, turnId=session.turn_id, callId="call_late", tool="robot_observe",
                    arguments={})))
            native = store.read_state("runtime", "native_episode") or {}
            (directory / "summary.json").write_text(json.dumps(dict(
                task_success=bool(native.get("success")), native_episode=native,
                termination_reason="native_episode_ended" if native.get("ended") else "actor_no_progress")))
            return session.thread_id
        finally:
            await workbench.close()


def run_cli(*argv, environment=None, errors=None):
    """(exit code, stdout lines, launcher) of the replay CLI on the fixture worker; stderr goes to ``errors``."""
    launcher = FixtureLauncher(environment)
    output = io.StringIO()
    with launcher.patched(), redirect_stdout(output), redirect_stderr(errors if errors is not None else io.StringIO()):
        code = replay.main([str(item) for item in argv])
    return code, [line for line in output.getvalue().splitlines() if line], launcher


def replies(work):
    return [json.loads(line) for line in (Path(work) / "replies.jsonl").read_text().splitlines()]


def rewrite_reply(recording, call_id, change):
    """Apply ``change`` to the parsed JSON text of the recorded reply of ``call_id`` (a recording copy is edited)."""
    path = Path(recording) / "codex-raw.jsonl"
    lines = path.read_text().splitlines()
    calls = {}
    for number, line in enumerate(lines):
        record = json.loads(line)
        message = record["message"]
        if message.get("method") == "item/tool/call":
            calls[message["id"]] = message["params"]["callId"]
        elif record["direction"] == "sent" and calls.get(message.get("id")) == call_id and "result" in message:
            item = message["result"]["contentItems"][0]
            item["text"] = json.dumps(change(json.loads(item["text"])))
            lines[number] = json.dumps(record, sort_keys=True)
    path.write_text("\n".join(lines) + "\n")


class ReplayFixture(unittest.TestCase):
    """One plain recording and one whose fixture kitchen succeeds after 4 native steps, shared by the tests."""

    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.local = mock.patch("auriga.core.config.LOCAL_CONFIG_PATH", cls.root / "no-local-config.json")
        cls.local.start()
        cls.addClassCleanup(cls.local.stop)
        cls.config = PARITY
        cls.recording = cls.root / "runs" / "OpenDrawer_s2"
        cls.recording.parent.mkdir()
        cls.thread = asyncio.run(record_run(cls.recording, cls.config, cls.root, compaction_before=ACTIONS[1]))
        cls.success = cls.root / "runs" / "OpenDrawer_s2-success"
        cls.success_environment = {"AURIGA_ROBOCASA_FIXTURE_SUCCESS_AFTER": "4"}
        asyncio.run(record_run(cls.success, cls.config, cls.root, environment=cls.success_environment,
                               unanswered=False))

    def work(self, name):
        return self.root / "replays" / f"{self._testMethodName}-{name}"

    def copy_recording(self, name, source=None):
        target = self.root / "copies" / f"{self._testMethodName}-{name}"
        shutil.copytree(source or self.recording, target)
        return target


class IdentityTests(ReplayFixture):
    def test_replay_of_a_recorded_run_is_identical_and_lists_skipped_and_unanswered_calls(self):
        before = replay.Recording(self.recording).fingerprint()
        work = self.work("plain")
        code, output, launcher = run_cli("--run", self.recording, "--work", work, "--config", self.config,
                                         "--backend-root", self.root, "--robocasa-python", sys.executable)
        self.assertEqual(code, 0, output)
        result = json.loads((work / "result.json").read_text())
        self.assertEqual(result["status"], "completed", result.get("error"))
        self.assertEqual((result["calls"], result["identical_calls"], result["first_divergent_call"]),
                         (len(COMPARED), len(COMPARED), None))
        self.assertEqual(result["skipped_calls"], {"object_table": 1, "program_run": 1, "program_status": 1})
        self.assertEqual(result["unanswered_calls"], [{"rpc_id": 99, "tool": "robot_observe"}])
        self.assertEqual((result["recorded_calls"], result["model_calls"], result["recording_unchanged"]),
                         (len(SCRIPT), 0, True))
        self.assertEqual(result["episode"], {"task": "OpenDrawer", "split": "target", "seed": 2, "layout_id": 0})
        self.assertEqual((result["replay_native_steps"], result["recorded_native_steps"]), (5, 5))
        self.assertFalse(result["harness_episode_done"])
        self.assertEqual({key: result["worker_close"].get(key) for key in (
            "native_close_acknowledged", "environment_close_completed", "environment_close_error",
            "process_exit_confirmed", "reader_exit_confirmed", "exit_mode")},
            dict(native_close_acknowledged=True, environment_close_completed=True, environment_close_error=None,
                 process_exit_confirmed=True, reader_exit_confirmed=True, exit_mode="after_native_close_ack"))
        self.assertEqual(result["worker_module"], replay.WORKER_MODULE)
        self.assertIsNone(result["probe"])
        self.assertIsNone(result["config"]["local_config"])
        self.assertEqual(result["normalisation"], replay.NORMALISATION)
        rows = replies(work)
        self.assertEqual([row["tool"] for row in rows], TOOLS)                              # arrival order
        self.assertEqual([row["call"] for row in rows], list(range(len(SCRIPT))))
        self.assertEqual([row["skipped"] for row in rows], [tool in replay.SKIPPED_TOOLS for tool in TOOLS])
        deferred, refused = rows[2], rows[3]                    # the session's namespace rule, as in the recording
        self.assertTrue(deferred["replay"]["success"])
        self.assertFalse(refused["replay"]["success"])
        self.assertIn("native_tool_call_namespace_mismatch", json.dumps(refused["replay"]))
        action = rows[ACTIONS[0]]
        self.assertEqual(action["replay"], action["recorded"])
        self.assertEqual(action["replay"]["text"][0]["executed_native_steps"], 3)
        self.assertEqual(action["media_items"][0], action["media_items"][1])
        self.assertGreater(action["media_items"][1], 0)                       # images counted, never compared
        rejected = rows[ACTIONS[2]]["replay"]["text"][0]
        self.assertEqual(rejected["status"], "rejected")
        # The worker ran the real worker module, the recording was never written, the replay wrote a fresh run.
        command = launcher.commands[0]
        self.assertEqual(command[command.index("-m") + 1], replay.WORKER_MODULE)
        self.assertEqual(replay.Recording(self.recording).fingerprint(), before)
        self.assertEqual(json.loads((work / "effective_config.json").read_text())["run"]["run_dir"], str(work / "run"))
        self.assertTrue((work / "run" / "events.sqlite").is_file())
        self.assertEqual(json.loads(output[-1]), replay.summarize_replay(work))

    def test_the_shipped_parity_condition_loads_unchanged_with_the_recorded_host_paths(self):
        work = self.work("parity")
        code, output, _ = run_cli("--run", self.recording, "--work", work, "--config", PARITY, "--max-calls", 0)
        self.assertEqual(code, 0, output)
        result = json.loads((work / "result.json").read_text())
        self.assertEqual((result["status"], result["config"]["path"]), ("completed", str(PARITY.resolve())))
        effective = json.loads((work / "effective_config.json").read_text())
        # Every setting of the condition file, the model relay and continuation settings included.
        for section, values in json.loads(PARITY.read_text()).items():
            for key, value in (values.items() if isinstance(values, dict) else ()):
                with self.subTest(setting=f"{section}.{key}"):
                    self.assertEqual(effective[section][key], value)
        recorded = json.loads((self.recording / "effective_config.json").read_text())["backend"]
        self.assertEqual({key: effective["backend"][key] for key in ("root", "python")},
                         {key: recorded[key] for key in ("root", "python")})

    def test_a_failed_native_environment_close_is_in_the_close_evidence_and_the_replies_still_count(self):
        work = self.work("close-error")
        code, output, _ = run_cli("--run", self.recording, "--work", work, "--config", self.config,
                                  environment={CLOSE_ERROR: "1"})
        self.assertEqual(code, 0, output)
        result = json.loads((work / "result.json").read_text())
        self.assertEqual((result["status"], result["identical_calls"], result["first_divergent_call"]),
                         ("completed", result["calls"], None))
        # The worker still acknowledges the close and exits; the report says the environment did not close.
        self.assertEqual({key: result["worker_close"].get(key) for key in (
            "native_close_acknowledged", "environment_close_completed", "environment_close_error",
            "process_exit_confirmed", "exit_mode")},
            dict(native_close_acknowledged=True, environment_close_completed=False,
                 environment_close_error="RuntimeError", process_exit_confirmed=True,
                 exit_mode="after_native_close_ack"))

    def test_a_changed_receipt_is_the_first_divergent_call_and_the_replay_goes_on(self):
        recording = self.copy_recording("tampered")
        rewrite_reply(recording, f"call_{ACTIONS[1]}", lambda text: dict(text, executed_native_steps=7))
        work = self.work("tampered")
        code, output, _ = run_cli("--run", recording, "--work", work, "--config", self.config)
        self.assertEqual(code, 0, output)
        result = json.loads((work / "result.json").read_text())
        self.assertEqual(result["first_divergent_call"], {"call": ACTIONS[1], "compared": compared_before(ACTIONS[1]),
                                                          "rpc_id": ACTIONS[1] + 1, "tool": "robot_action"})
        self.assertEqual(result["identical_calls"], result["calls"] - 1)
        row = replies(work)[ACTIONS[1]]
        self.assertFalse(row["same_as_recorded"])
        self.assertEqual((row["recorded"]["text"][0]["executed_native_steps"],
                          row["replay"]["text"][0]["executed_native_steps"]), (7, 2))
        self.assertTrue(replies(work)[ACTIONS[2]]["same_as_recorded"])         # later calls are still replayed

    def test_max_calls_stops_after_that_many_compared_calls(self):
        work = self.work("limited")
        limit = compared_before(ACTIONS[0]) + 1                 # up to and including the first action
        code, output, _ = run_cli("--run", self.recording, "--work", work, "--config", self.config,
                                  "--max-calls", limit)
        self.assertEqual(code, 0, output)
        result = json.loads((work / "result.json").read_text())
        self.assertEqual((result["calls"], result["identical_calls"], result["truncated_at_call"]),
                         (limit, limit, ACTIONS[0] + 1))
        self.assertEqual(result["replay_native_steps"], 3)

    def test_a_native_context_compaction_moves_the_replay_epoch_as_the_session_did(self):
        recording = replay.Recording(self.recording)
        self.assertEqual([entry for kind, entry in recording.timeline if kind == "context_compaction"],
                         [dict(thread_id=self.thread, item_id="compaction-1", phase="item/started")])
        position = [kind for kind, _ in recording.timeline].index("context_compaction")
        self.assertEqual(recording.timeline[position + 1][1]["call"], ACTIONS[1])
        # Without the epoch move the second action's feedback leaves out what the first delivered, unlike the recording.
        work = self.work("no-epoch")
        with mock.patch.object(replay.ReplayRuntime, "context_compaction", lambda self, marker: None):
            code, output, _ = run_cli("--run", self.recording, "--work", work, "--config", self.config)
        self.assertEqual(code, 0, output)
        result = json.loads((work / "result.json").read_text())
        self.assertEqual(result["first_divergent_call"]["call"], ACTIONS[1])


class ProbeTests(ReplayFixture):
    def test_probe_records_the_first_success_step_without_changing_any_reply(self):
        work = self.work("probe")
        code, output, launcher = run_cli("--run", self.success, "--work", work, "--config", self.config,
                                         "--probe-success", environment=self.success_environment)
        self.assertEqual(code, 0, output)
        result = json.loads((work / "result.json").read_text())
        # The recording ran the plain worker: identical replies prove the probe is observer only.
        self.assertEqual((result["identical_calls"], result["first_divergent_call"]), (result["calls"], None))
        # Success holds from native step 4 (inside the second action); the receipt check sees it at its end, step 5.
        self.assertEqual(result["probe"], dict(first_success_step=4, native_steps=5, final=True, errors=[]))
        self.assertEqual(result["replay_episode_end"], dict(reason="native_success", native_action_count=5))
        self.assertTrue(result["harness_episode_done"])
        self.assertEqual((result["recorded_success"], result["recorded_native_steps"]), (True, 5))
        self.assertEqual(result["worker_module"], replay.PROBE_MODULE)
        command = launcher.commands[0]
        self.assertEqual(command[command.index("-m") + 1], replay.PROBE_MODULE)
        self.assertEqual(launcher.environments[0][probe_worker.PROBE_ENVIRONMENT], str(work / "probe.jsonl"))
        # One count per stage execution (the last action is refused by the Harness after the episode end) and the
        # final count at close.
        records = [json.loads(line) for line in (work / "probe.jsonl").read_text().splitlines()]
        self.assertEqual(records, [{"native_steps": 3}, {"first_success_step": 4}, {"native_steps": 5},
                                   {"final": True, "native_steps": 5}])
        summary = replay.summarize_replay(work)
        self.assertEqual((summary["first_success_step"], summary["probe_native_steps"], summary["recorded_native_steps"]),
                         (4, 5, 5))

    def test_the_progress_trace_reaches_the_worker_and_changes_no_reply(self):
        # The fixture executor never runs MotionExecutor.move, so its armed motions write no record; the trace's records
        # on the real executor are tested in test_robocasa_early_stop.
        work = self.work("progress")
        code, output, launcher = run_cli("--run", self.recording, "--work", work, "--config", self.config,
                                         "--record-progress")
        self.assertEqual(code, 0, output)
        result = json.loads((work / "result.json").read_text())
        self.assertEqual((result["identical_calls"], result["first_divergent_call"]), (result["calls"], None))
        self.assertEqual((result["record_progress"], result["progress_records"], result["worker_module"]),
                         (True, 0, replay.PROBE_MODULE))
        self.assertEqual(launcher.environments[0][probe_worker.PROGRESS_ENVIRONMENT], str(work / "progress.jsonl"))
        self.assertNotIn(probe_worker.PROBE_ENVIRONMENT, launcher.environments[0])

    def test_motion_patch_reaches_the_worker_and_invalid_patches_are_refused_before_anything_runs(self):
        work = self.work("patched")
        patch = {"converge_fraction": 0.8, "skip_hold2": True}
        code, output, launcher = run_cli("--run", self.recording, "--work", work, "--config", self.config,
                                         "--probe-success", "--motion-patch", json.dumps(patch))
        self.assertEqual(code, 0, output)
        records = [json.loads(line) for line in (work / "probe.jsonl").read_text().splitlines()]
        self.assertEqual(records[0], {"motion_patch": patch})
        self.assertEqual(json.loads(launcher.environments[0][probe_worker.MOTION_PATCH_ENVIRONMENT]), patch)
        self.assertEqual(json.loads((work / "result.json").read_text())["motion_patch"], patch)
        for bad in ('{"converge_fraction": 2}', '{"lead": 1.6}', '{"skip_hold2": 1}', "[1]", "{not json"):
            with self.subTest(patch=bad):
                refused = self.work("bad-" + str(abs(hash(bad))))
                code, _, launcher = run_cli("--run", self.recording, "--work", refused, "--config", self.config,
                                            "--motion-patch", bad)
                self.assertEqual(code, replay.EXIT_REFUSED)
                self.assertFalse(refused.exists())
                self.assertEqual(launcher.commands, [])


class WriteGuardTests(ReplayFixture):
    def assert_refused(self, work, *extra, recording=None):
        recording = recording or self.recording
        before = replay.Recording(recording).fingerprint()
        error = io.StringIO()
        code, _, launcher = run_cli("--run", recording, "--work", work, "--config", self.config, *extra, errors=error)
        self.assertEqual(code, replay.EXIT_REFUSED, error.getvalue())
        self.assertEqual(launcher.commands, [])                                   # no worker was started
        self.assertEqual(replay.Recording(recording).fingerprint(), before)
        return error.getvalue()

    def test_a_work_directory_inside_or_around_the_recording_is_refused(self):
        self.assertIn("work_dir_inside_recording", self.assert_refused(self.recording / "replay"))
        self.assertFalse((self.recording / "replay").exists())
        self.assertIn("work_dir_inside_recording", self.assert_refused(self.recording))
        self.assertIn("recording_inside_work_dir", self.assert_refused(self.recording.parent))
        link = self.root / "link-into-recording"
        link.symlink_to(self.recording / "private", target_is_directory=True)
        self.assertIn("work_dir_inside_recording", self.assert_refused(link / "replay"))

    def test_a_used_work_directory_and_bad_inputs_are_refused(self):
        used = self.work("used")
        used.mkdir(parents=True)
        (used / "replies.jsonl").write_text("")
        self.assertIn("work_dir_not_empty", self.assert_refused(used))
        self.assertIn("config_not_found", self.assert_refused(self.work("config"), "--config", self.root / "none.json"))
        empty = self.root / "copies" / "no-raw"
        empty.mkdir(parents=True)
        with self.assertRaisesRegex(replay.ReplayRefused, "recording_without_codex_raw"):
            replay.Recording(empty)
        plain = self.root / "robodojo.json"
        plain.write_text(json.dumps({"backend": {"environment": "robodojo"}}))
        self.assertIn("replay_requires_a_robocasa_config", self.assert_refused(self.work("robodojo"), "--config", plain))

    def test_paths_the_run_writes_must_stay_inside_the_work_directory(self):
        work = self.root / "guard-work"
        config = SimpleNamespace(run=SimpleNamespace(run_dir=str(work / "run")), scene=SimpleNamespace(root=str(work / "scene")),
                                 features=SimpleNamespace(grasp_memory_dir=str(Path.home() / ".local/share/auriga/grasp-memory")))
        with self.assertRaisesRegex(replay.ReplayRefused, "replay_path_outside_work_dir: features.grasp_memory_dir"):
            replay.check_writable_paths(config, work, self.recording)


class RecordingTests(unittest.TestCase):
    def write(self, directory, records, manifest=None, effective=None):
        directory.mkdir(parents=True)
        (directory / "codex-raw.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records) + "{broken\n")
        if manifest is not None:
            (directory / "manifest.json").write_text(json.dumps(manifest))
        if effective is not None:
            (directory / "effective_config.json").write_text(json.dumps(effective))
        return replay.Recording(directory)

    def test_calls_pair_with_sent_results_by_id_in_arrival_order(self):
        def call(rpc, tool, thread="t"):
            return dict(direction="received", message=dict(id=rpc, method="item/tool/call", params=dict(
                threadId=thread, turnId="u", callId=f"c{rpc}", tool=tool, arguments={})))

        def result(rpc, text):
            return dict(direction="sent", message=dict(id=rpc, result=dict(success=True, contentItems=[
                dict(type="inputText", text=text)])))
        with tempfile.TemporaryDirectory() as directory:
            recording = self.write(Path(directory) / "run", [
                dict(direction="sent", message=dict(id=1, method="turn/start", params={})),
                call(1, "robot_observe"), call(2, "task_progress"),
                dict(direction="received", message=dict(id=1, result=dict(turn=dict(id="u")))),   # turn/start's reply
                result(2, "second"), result(1, "first"),                                         # answered out of order
                call("1", "robot_action"), dict(direction="sent", message=dict(id="1", error=dict(code=-1))),
                call(4, "robot_observe")],
                manifest=dict(task="OpenDrawer", seed=2, capabilities=dict(task="OpenDrawer", seed=2, split="pretrain")),
                effective=dict(run=dict(gpu=5), backend=dict(root="/rpent", python="/py", assets_path="/assets")))
            self.assertEqual([(call["call"], call["rpc_id"], call["params"]["tool"]) for call in recording.calls],
                             [(0, 1, "robot_observe"), (1, 2, "task_progress"), (2, "1", "robot_action")])
            self.assertEqual([call["reply"]["contentItems"][0]["text"] for call in recording.calls[:2]],
                             ["first", "second"])
            self.assertEqual(recording.calls[2]["reply"], dict(rpc_error=dict(code=-1)))
            self.assertEqual(recording.unanswered, [dict(rpc_id=4, tool="robot_observe")])
            self.assertEqual(recording.unparsed_lines, 1)
            episode = recording.episode()
            self.assertEqual({key: episode[key] for key in ("task", "seed", "split", "layout_id", "gpu", "thread_id",
                                                            "identity")},
                             dict(task="OpenDrawer", seed=2, split="pretrain", layout_id=0, gpu=5, thread_id="t",
                                  identity=None))
            self.assertEqual(recording.host_paths(), dict(root="/rpent", python="/py", assets="/assets"))

    def test_episode_fields_of_both_layouts_and_a_recording_without_them(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = dict(run_id="r", episode_id="ep-1", env_instance_id="env-1", env_generation=1)
            recording = self.write(Path(directory) / "new", [], manifest=dict(task="CloseFridge", seed=3, layout_id=0,
                                                                              thread_id="thread", **identity),
                                   effective=dict(run=dict(gpu=None), robocasa=dict(split="target", assets_path="/a")))
            episode = recording.episode()
            self.assertEqual((episode["split"], episode["identity"], episode["thread_id"]), ("target", identity, "thread"))
            self.assertEqual(recording.host_paths()["assets"], "/a")
            empty = self.write(Path(directory) / "empty", [])
            with self.assertRaisesRegex(replay.ReplayRefused, "recording_without_task_and_seed"):
                empty.episode()


class NormalisationTests(unittest.TestCase):
    def test_each_rule_drops_only_its_keys(self):
        dropped = {"captured_at": "wall_clock_instant", "createdAt": "wall_clock_instant",
                   "timestamp": "wall_clock_instant", "elapsed_s": "wall_clock_span", "latency_s": "wall_clock_span",
                   "wall_s": "wall_clock_span", "planned_duration_s": "wall_clock_span", "build_ms": "wall_clock_span",
                   "capture_time": "wall_clock_span", "observation_id": "generated_id", "frame_id": "generated_id",
                   "callId": "generated_id", "id": "generated_id", "uuid": "generated_id",
                   "image_sha256": "digest", "digest": "digest", "byte_size": "digest", "hash": "digest",
                   "rgb_ref": "ref", "result_refs": "ref", "clock_domain": "clock_domain"}
        kept = ("sim_time_s", "timeout_s", "max_timeout_s", "map_shape", "executed_native_steps", "status", "reason",
                "pending_stage_ids", "camera", "physics_advanced", "timeline", "reference", "identity", "hashed_view")
        for key, rule in dropped.items():
            with self.subTest(key=key):
                self.assertEqual(replay.volatile_rule(key), rule)
        for key in kept:
            with self.subTest(key=key):
                self.assertIsNone(replay.volatile_rule(key))
        value = {"a": [{"captured_at": "2026", "x": 0.12345649, "y": -1e-9, "n": 3, "ok": True}], "clock_domain": "d"}
        self.assertEqual(replay.normalise(value), {"a": [{"x": 0.123456, "y": 0.0, "n": 3, "ok": True}]})
        self.assertEqual(replay.canonical_form(replay.normalise(-1e-9)), "0.0")
        self.assertEqual(replay.normalise(float("nan")), "nan")

    def test_replies_compare_success_and_text_items_never_images(self):
        def reply(text, success=True, images=1):
            return dict(success=success, contentItems=[dict(type="inputText", text=text)]
                        + [dict(type="inputImage", imageUrl=f"data:image/webp;base64,{index}") for index in range(images)])
        recorded, media = replay.compared_reply(reply('{"b": 1.0, "a": {"observation_id": "obs_1", "z": "x"}}', images=2))
        self.assertEqual((recorded, media), (dict(success=True, text=[{"b": 1.0, "a": {"z": "x"}}]), 2))
        same, _ = replay.compared_reply(reply('{"a": {"z": "x", "observation_id": "obs_9"}, "b": 1.0}', images=0))
        self.assertTrue(replay.same_reply(recorded, same))                         # key order and ids, images ignored
        for different in (reply('{"b": 1, "a": {"z": "x"}}'), reply('{"b": true, "a": {"z": "x"}}'),
                          reply('{"b": 1.0, "a": {"z": "x"}}', success=False), reply("plain text")):
            with self.subTest(different=different):
                self.assertFalse(replay.same_reply(recorded, replay.compared_reply(different)[0]))
        self.assertEqual(replay.compared_reply(reply("plain text"))[0]["text"], ["plain text"])


class SummarizeTests(ReplayFixture):
    def test_one_line_per_replay_directory_including_an_unfinished_one(self):
        parent = self.root / "batch"
        code, _, _ = run_cli("--run", self.recording, "--work", parent / "a-identical", "--config", self.config)
        self.assertEqual(code, 0)
        unfinished = parent / "b-unfinished"
        unfinished.mkdir()
        (unfinished / "replies.jsonl").write_text(
            json.dumps(dict(call=0, compared=0, tool="robot_observe", skipped=False, same_as_recorded=True)) + "\n"
            + json.dumps(dict(call=1, tool="object_table", skipped=True)) + "\n"
            + json.dumps(dict(call=2, compared=1, tool="robot_action", skipped=False, same_as_recorded=False)) + "\n"
            + '{"call": 3, "compared": 2, "tool": "robot_ob')                   # torn by a killed replay
        (parent / "not-a-replay").mkdir()
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(replay.main(["summarize", str(parent)]), 0)
        lines = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([line["replay"] for line in lines], ["a-identical", "b-unfinished"])
        identical, unfinished_line = lines
        self.assertEqual((identical["status"], identical["calls"], identical["identical_calls"],
                          identical["first_divergent_call"], identical["recorded_native_steps"]),
                         ("completed", len(COMPARED), len(COMPARED), None, 5))
        self.assertEqual(unfinished_line, dict(replay="b-unfinished", case=None, status="incomplete", calls=2,
                                               identical_calls=1,
                                               first_divergent_call=dict(call=2, compared=1, tool="robot_action"),
                                               skipped_calls={"object_table": 1}, first_success_step=None,
                                               probe_native_steps=None, replay_native_steps=None,
                                               recorded_native_steps=None, recorded_success=None))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(replay.main(["summarize", str(self.root / "copies-none")]), 1)


if __name__ == "__main__":
    unittest.main()
