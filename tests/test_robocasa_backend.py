"""RoboCasa host backend: construction from configuration, worker command line, native admission, retryable
render-corruption failures, the frozen query contracts, and the full worker lifecycle through the real Harness.

The lifecycle tests launch the real worker command line, protocol and RoboCasaAdapter as a subprocess on
tests/robocasa_fixture.py's kitchen (no MuJoCo, robosuite or RPent): start, observe, execute, cancel, owner EOF and
close evidence, all through the real RobotProcess, Harness and Store. The Python 3.10 test runs the same worker
under the RoboCasa interpreter's Python version.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from types import SimpleNamespace
import unittest
from unittest import mock

from auriga.core.config import Config
from auriga.core.contracts import SCHEMA_VERSION
from auriga.core.storage.store import Store
from auriga.robot.backends.factory import ENVIRONMENT_BACKENDS, create_backend
from auriga.robot.backends.robocasa.backend import (RENDER_CORRUPTED, RENDER_CORRUPTED_FAILURE, RobotBackend,
                                                    validate_action)
from auriga.robot.backends.robocasa.contracts import load_contracts
from auriga.robot.backends.robodojo.robot_process import GPU_OOM
from auriga.runtime.harness import Harness
from auriga.runtime.supervision import robot_native_failure

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
PARITY = {"object_table": True, "legacy_worker_contract": True, "legacy_task_queries": True,
          "legacy_navview_camera": True, "legacy_world_maps": True}
LAUNCH = ("import sys; sys.path.insert(0, {tests!r}); from robocasa_fixture import serve_fixture; "
          "serve_fixture(sys.argv[1:])").format(tests=str(TESTS))
# v1 digests of the two query entries as serialized in its robocasa_tools.json (json indent 1, sorted keys).
QUERY_CONTRACT_SHA256 = {"back_project_batch": "638381f0ac867eec9a1c738002004d23f2d4554d8e947074a2925cb864e65d9e",
                         "query_world_map": "f5e61bdc67db3a2bfedbe1b7c497085266e326d31d7953cddfa80933ba2de5fc"}


def robocasa_config(root, python=None, robocasa=None, **features):
    return Config.from_dict({"backend": {"environment": "robocasa", "robot_model_id": "panda-omron", "root": str(root),
                                         "python": python or sys.executable},
                             "run": {"task": "OpenDrawer", "seed": 2},
                             "features": {"observation_profile": "rgb_proprio_v1", "completion_guidance": "none",
                                          "external_perception": False, **features},
                             **({"robocasa": robocasa} if robocasa else {})})


def stage_action(harness, action_id, stages, timeout_s=60):
    return dict(schema_version=SCHEMA_VERSION, **harness.identity, action_id=action_id, world_kind="observed",
                based_on_observation_id=harness.latest["observation_id"], mode="absolute",
                frame_id=harness.capabilities["frame_id"], tcp_config_id=harness.capabilities["tcp_config_id"],
                type="BackendPrimitiveAction", primitive="robot_stages", args={"stages": stages}, timeout_s=timeout_s)


class BackendConstructionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_factory_selects_the_robocasa_backend_without_starting_it(self):
        self.assertIn("robocasa", ENVIRONMENT_BACKENDS)
        with mock.patch.object(RobotBackend, "start_process", side_effect=AssertionError("unexpected launch")):
            backend = create_backend(config=robocasa_config(self.root), run_dir=self.root / "worker", gpu_id=4)
        self.assertIsInstance(backend, RobotBackend)
        self.assertEqual((backend.task, backend.seed, backend.split, backend.layout_id, backend.gpu_id),
                         ("OpenDrawer", 2, "target", 0, 4))
        self.assertEqual(backend.robot_binding.robot.robot_model_id, "panda-omron")
        self.assertEqual(RobotBackend.native_failures, (GPU_OOM, RENDER_CORRUPTED))
        self.assertFalse(hasattr(backend, "preview_motion"))      # Harness refuses motion_review for this backend

    def test_unsupported_pairs_profiles_and_layouts_fail_before_launch(self):
        config = robocasa_config(self.root)
        for change, error in (
                (lambda: Config.from_dict({"backend": {"environment": "robocasa"}}), "unsupported_robocasa_robot"),
                (lambda: robocasa_config(self.root, observation_profile="rgb_proprio_calibrated_v1"),
                 "robocasa_observation_profile_unsupported:rgb_proprio_calibrated_v1")):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                create_backend(config=change())
        with self.assertRaisesRegex(ValueError, "robocasa_layout_id_unsupported"):
            create_backend(config=config, layout_id=3)
        with self.assertRaisesRegex(ValueError, "unsupported_robocasa_environment: robodojo"):
            RobotBackend(config=Config.from_dict({}))
        backend = create_backend(config=config, run_dir=self.root / "worker")
        for call in (backend.reset, backend.validate_reset):
            with self.assertRaisesRegex(ValueError, "robocasa_reset_disabled_in_evaluation"):
                call(1, 0)
        with self.assertRaisesRegex(ValueError, "motion_preview_unavailable_for_backend"):
            backend.preview_batch({})

    def test_worker_command_line_and_environment_carry_only_enabled_switches(self):
        commands = []
        for robocasa in (None, dict(PARITY, split="pretrain", assets_path=str(self.root / "assets"))):
            backend = create_backend(config=robocasa_config(self.root, robocasa=robocasa), run_dir=self.root / "worker",
                                     gpu_id=6)
            with mock.patch.object(backend, "start_process", return_value={"ready": True}) as launch:
                self.assertEqual(backend.start(), {"ready": True})
            command, options = launch.call_args.args[0], launch.call_args.kwargs
            commands.append(command)
            self.assertEqual(command[1:4], ["-u", "-m", "auriga.robot.backends.robocasa.worker"])
            self.assertEqual(options["cwd"], str(self.root))
            environment = options["environment"]
            self.assertEqual((environment["MUJOCO_GL"], environment["PYOPENGL_PLATFORM"]), ("egl", "egl"))
            self.assertEqual(environment["PYTHONPATH"].split(os.pathsep)[:2], [str(ROOT), str(self.root)])
            self.assertEqual(json.loads(environment["AURIGA_IMAGE_SETTINGS"]), backend.image_settings)
            self.assertEqual("ROBOCASA_ASSETS_PATH" in environment, robocasa is not None)
        plain, parity = commands
        flags = ["--object-table", "--legacy-worker-contract", "--legacy-task-queries", "--legacy-navview-camera",
                 "--legacy-world-maps"]
        self.assertFalse(set(flags) & set(plain))
        self.assertEqual(parity[-5:], flags)
        self.assertEqual([item for item in parity if item not in flags], [item if item != "target" else "pretrain"
                                                                          for item in plain])
        self.assertEqual(plain[plain.index("--gpu") + 1], "6")
        self.assertEqual(plain[plain.index("--observation-profile") + 1], "rgb_proprio_v1")

    def test_backend_admits_only_its_stage_program_primitive(self):
        action = dict(type="BackendPrimitiveAction", primitive="robot_stages", args={"stages": []}, timeout_s=600)
        self.assertIs(validate_action(action), action)
        for changes, error in ((dict(type="BatchAction"), "robocasa_requires_backend_primitive_action"),
                               (dict(args=[1]), "invalid_backend_primitive_action"),
                               (dict(primitive="move_to"), "backend_primitive_unavailable:move_to"),
                               (dict(timeout_s=0), "invalid_timeout_s"), (dict(timeout_s=3601), "invalid_timeout_s"),
                               (dict(timeout_s=True), "invalid_timeout_s")):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, error):
                validate_action(dict(action, **changes))

    def test_frozen_query_contracts_are_the_v1_entries_and_ship_as_package_data(self):
        entries = load_contracts()
        self.assertEqual([entry["name"] for entry in entries], ["back_project_batch", "query_world_map"])
        self.assertEqual({entry["effect"] for entry in entries}, {"read"})
        for entry in entries:
            block = json.dumps(entry, indent=1, sort_keys=True)
            self.assertEqual(hashlib.sha256(block.encode()).hexdigest(), QUERY_CONTRACT_SHA256[entry["name"]])
        package_data = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]
        self.assertEqual(package_data["auriga.robot.backends.robocasa"], ["robocasa_tools.json", "horizons.json"])
        for name in package_data["auriga.robot.backends.robocasa"]:
            self.assertIn(f"auriga/robot/backends/robocasa/{name}", (ROOT / "scripts/build_package.py").read_text())


class RenderCorruptionTests(unittest.TestCase):
    """Render corruption is the backend's declared retryable failure: never an actor result, never quoted."""

    def test_only_the_final_guard_line_or_an_exception_is_evidence(self):
        from test_robocasa_environment import FakeRenderBinding
        fake = FakeRenderBinding().install()
        fake.broken.add("depth")
        with self.assertRaises(RuntimeError):
            fake.sim.render(4, 2, depth=True)
        lines = fake.log.getvalue().splitlines()
        self.assertEqual([RENDER_CORRUPTED.log_signature(line) for line in lines], [None, None, "robot_render_corrupted:"])
        for text, signature in (("RuntimeError: robot_render_corrupted: unwritten read after context rebuild (x)",
                                 "robot_render_corrupted:"),
                                ("bootstrap_failed: RuntimeError: robot_render_corrupted: x", "robot_render_corrupted:"),
                                ("ValueError: actor said robot_render_corrupted: x", None),
                                (RENDER_CORRUPTED_FAILURE, "robot_render_corrupted:")):
            with self.subTest(text=text):
                self.assertEqual(RENDER_CORRUPTED.evidence(text), signature)
        self.assertTrue(RENDER_CORRUPTED.reply_matches({"error": "RuntimeError: robot_render_corrupted: x"}))
        self.assertFalse(RENDER_CORRUPTED.reply_matches({"error": "ValueError: actor said robot_render_corrupted: x"}))

    def test_worker_log_or_reply_fails_the_robot_and_stops_the_turn_as_infrastructure(self):
        code = '''import json, sys
mode = sys.argv[1]
for line in sys.stdin:
    request = json.loads(line)
    if request['op'] in ('ready', 'close'):
        print('AURIGA_JSON ' + json.dumps({'id': request['id'], 'result': {'ready': True}}), flush=True)
        if request['op'] == 'close':
            break
    elif mode == 'log':
        print('auriga render guard: robot_render_corrupted: offscreen read 8x8 left 100% unwritten; guard={}', file=sys.stderr, flush=True)
        print('robot_render_corrupted: unwritten read after context rebuild (/private/scene.xml)', file=sys.stderr, flush=True)
    else:
        print('AURIGA_JSON ' + json.dumps({'id': request['id'], 'error': 'RuntimeError: robot_render_corrupted: /private'}), flush=True)
'''
        popen = subprocess.Popen
        for mode in ("log", "reply"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                backend = create_backend(config=robocasa_config(directory), run_dir=Path(directory) / "worker")
                launch = lambda command, **kwargs: popen([sys.executable, "-u", "-c", code, mode], **kwargs)
                try:
                    with mock.patch("auriga.robot.backends.robodojo.robot_process.subprocess.Popen", side_effect=launch):
                        backend.start()
                    with self.assertRaisesRegex(RuntimeError, "^robot_render_corrupted: .*do not replay action$") as raised:
                        backend.observe()
                    self.assertNotIn("/private", str(raised.exception))
                    self.assertEqual(backend.failure, RENDER_CORRUPTED_FAILURE)
                    self.assertIs(robot_native_failure(SimpleNamespace(robot=backend)), RENDER_CORRUPTED)
                    self.assertEqual(RENDER_CORRUPTED.reason, "robot_render_corrupted")
                finally:
                    backend.close()


class RenderCorruptionRetryEvidenceTests(unittest.TestCase):
    """The queue retries render corruption like a native GPU OOM, from the backend's own declaration."""

    def test_summary_and_worker_log_evidence(self):
        from auriga.apps.evaluation.retry import native_oom_signature, oom_evidence
        from auriga.robot.backends.factory import retryable_native_failures
        self.assertEqual(retryable_native_failures(), (GPU_OOM, RENDER_CORRUPTED))
        failures = retryable_native_failures("robocasa")
        self.assertEqual(failures, RobotBackend.native_failures)
        summary = {"infrastructure_error": RENDER_CORRUPTED_FAILURE, "primary_outcome": "unscored_infrastructure"}
        with tempfile.TemporaryDirectory() as directory:
            evidence = oom_evidence({"summary": summary, "case": {"run_dir": directory}}, failures)
            self.assertEqual((evidence["field"], evidence["signature"]), ("infrastructure_error", "robot_render_corrupted:"))
            # A RoboDojo queue (the default) never retries a RoboCasa render failure.
            self.assertIsNone(oom_evidence({"summary": summary, "case": {"run_dir": directory}}))
            log = Path(directory, "private", "robot", "robot-worker.log")
            log.parent.mkdir(parents=True)
            log.write_text("auriga render guard: robot_render_corrupted: first read\n")     # recovered: not evidence
            summary = {"infrastructure_error": "robot worker disconnected (exit=1)", "status": "failed"}
            self.assertIsNone(oom_evidence({"summary": summary, "case": {"run_dir": directory}}, failures))
            log.write_text("RuntimeError: robot_render_corrupted: unwritten read after context rebuild\n")
            self.assertEqual(oom_evidence({"summary": summary, "case": {"run_dir": directory}}, failures)["signature"],
                             "robot_render_corrupted:")
        # GPU OOM evidence is unchanged.
        self.assertEqual(native_oom_signature("x robot_gpu_out_of_memory: y"), "robot_gpu_out_of_memory:")
        self.assertEqual(native_oom_signature("CUDA error: out of memory"), "CUDA error: out of memory")
        self.assertIsNone(native_oom_signature("ValueError: actor said robot_render_corrupted: x", failures))


class FixtureWorker:
    """Launch the real worker command line of a RobotBackend as the fixture worker (subprocess)."""

    def __init__(self, test, python=None, robocasa=PARITY, environment=None):
        temporary = tempfile.TemporaryDirectory()
        test.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        identity = dict(run_id="robocasa-lifecycle", episode_id="ep", env_instance_id="env", env_generation=1)
        self.store = Store(self.root / "run", identity)
        test.addCleanup(self.store.close)
        self.config = robocasa_config(self.root, python=python, robocasa=robocasa)
        self.backend = create_backend(config=self.config, run_dir=self.store.root / "private" / "robot", gpu_id=None)
        self.backend.python = python or sys.executable
        self.extra = dict(environment or {})
        test.addCleanup(self.backend.close)

    def launch(self, command, **kwargs):
        index = command.index("-m")
        self.command = command
        kwargs["env"] = dict(kwargs["env"], **self.extra)
        return self.popen(command[:index] + ["-c", LAUNCH] + command[index + 2:], **kwargs)

    @contextmanager
    def patched(self):
        self.popen = subprocess.Popen
        with mock.patch("auriga.robot.backends.robodojo.robot_process.subprocess.Popen", side_effect=self.launch):
            yield

    def harness(self):
        harness = Harness(self.store, self.backend, observation_profile="rgb_proprio_v1", motion_review=False,
                          config=self.config)
        with self.patched():
            harness.start()
        return harness


def wait_until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        time.sleep(0.01)


class LifecycleThroughHarnessTests(unittest.TestCase):
    def test_start_observe_execute_query_and_close_with_exit_evidence(self):
        worker = FixtureWorker(self)
        harness = worker.harness()
        self.assertEqual(harness.capabilities["task"], "OpenDrawer")                  # parity contract reached the Harness
        self.assertEqual(harness.capabilities["backend_queries"], ["back_project_batch", "query_world_map",
                                                                   "preview_stages", "success_criteria",
                                                                   "task_progress", "lift_masks"])
        initial = harness.latest
        self.assertEqual((initial["task_instruction"], initial["data_origin"]), ("Open the drawer.", "robocasa_runtime"))
        self.assertEqual([camera["camera_id"] for camera in initial["cameras"]], ["agentview", "wrist", "navview"])
        _, state = worker.store.resolve_artifact(initial["robot_state_ref"])
        state = json.loads(state)
        self.assertEqual(state["arms"]["right"]["gripper"]["opening_source_kind"], "measurement")
        self.assertEqual(state["mobile_base"]["frame_id"], "robocasa_world")
        activity = worker.backend.last_activity_at
        result = harness.execute(stage_action(harness, "stages-1", [{"kind": "wait", "steps": 3}]))
        receipt = result["receipt"]
        self.assertGreater(worker.backend.last_activity_at, activity)              # the inactivity clock saw progress
        self.assertEqual((receipt["status"], receipt["executed_native_steps"], receipt["primitive"]),
                         ("completed", 3, "robot_stages"))
        self.assertEqual(receipt["task_progress"]["success"], False)                 # legacy parity receipt field
        self.assertNotIn("episode_terminal", receipt)
        self.assertEqual(worker.store.read("observation", receipt["result_observation_id"])["sim_step"], 3)
        self.assertEqual(harness.native_action_count, 3)
        self.assertIsNone(harness.native_budget_limit)
        self.assertEqual(worker.backend.query("task_progress")["success"], False)
        self.assertEqual(worker.backend.query("preview_stages", {"stages": [{"kind": "wait"}]})["status"], "planned")
        with self.assertRaisesRegex(RuntimeError, "ValueError: backend_query_unavailable:other"):
            worker.backend.query("other")
        self.assertIsNone(worker.backend.failure)
        evaluation = worker.backend.evaluate()
        self.assertEqual((evaluation["task_success"], evaluation["success_authority"]),
                         (False, "robocasa env._check_success"))
        report = worker.backend.close()
        self.assertEqual({key: report[key] for key in ("native_close_acknowledged", "environment_close_completed",
                                                       "process_exit_confirmed", "reader_exit_confirmed",
                                                       "forced_termination", "exit_mode", "returncode")},
                         dict(native_close_acknowledged=True, environment_close_completed=True,
                              process_exit_confirmed=True, reader_exit_confirmed=True, forced_termination=None,
                              exit_mode="after_native_close_ack", returncode=0))
        self.assertIs(worker.backend.close(), report)                                 # confirmed close is idempotent

    def test_stop_request_cancels_between_native_steps_with_a_confirmed_stop(self):
        worker = FixtureWorker(self, environment={"AURIGA_ROBOCASA_FIXTURE_STEP_DELAY_S": "0.005"})
        harness = worker.harness()
        results = []
        runner = threading.Thread(target=lambda: results.append(harness.execute(
            stage_action(harness, "long-wait", [{"kind": "wait", "steps": 100}] * 20))))
        runner.start()
        wait_until(lambda: (harness.states.get("long-wait") or {}).get("status") == "running")
        harness.request_stop()
        runner.join(timeout=30)
        self.assertFalse(runner.is_alive())
        receipt = results[0]["receipt"]
        self.assertEqual((receipt["status"], receipt["stop_confirmed"]), ("stopped", True))
        self.assertLess(receipt["executed_native_steps"], 2000)
        self.assertEqual(receipt["primitive_result"]["stages"][0]["reason"], "stopped_by_cancel")
        self.assertIsNone(worker.backend.failure)
        refused = harness.execute(stage_action(harness, "after-stop", [{"kind": "wait"}]))["receipt"]
        self.assertEqual((refused["status"], refused["reason"]), ("rejected", "run_stopping_or_reconciliation_required"))
        self.assertTrue(worker.backend.close()["native_close_acknowledged"])

    def test_owner_eof_ends_the_worker_and_the_inflight_action_stays_unknown(self):
        worker = FixtureWorker(self, environment={"AURIGA_ROBOCASA_FIXTURE_STEP_DELAY_S": "0.005"})
        harness = worker.harness()
        results = []
        runner = threading.Thread(target=lambda: results.append(harness.execute(
            stage_action(harness, "orphaned", [{"kind": "wait", "steps": 100}] * 20))))
        runner.start()
        wait_until(lambda: (harness.states.get("orphaned") or {}).get("status") == "running")
        worker.backend.process.stdin.close()                                     # the owner's end of the pipe goes away
        runner.join(timeout=30)
        self.assertFalse(runner.is_alive())
        receipt = results[0]["receipt"]
        self.assertEqual(receipt["status"], "unknown")
        self.assertIn("robot worker disconnected", receipt["reason"])
        self.assertFalse(harness.accepting)                                      # never replayed, admission closed
        self.assertIsNone(robot_native_failure(harness))                         # a disconnect is not retryable
        report = worker.backend.close()
        self.assertEqual((report["process_exit_confirmed"], report["reader_exit_confirmed"],
                          report["native_close_acknowledged"], report["forced_termination"], report["exit_mode"],
                          report["returncode"]),
                         (True, True, False, None, "self_exit_without_close_ack", 0))

    def test_under_the_compliance_profile_a_disconnect_names_no_host_path(self):
        # The actor-visible unknown receipt and every later tool error carry a fixed code, not the private log's path.
        from auriga.robot.backends.robocasa.backend import WORKER_DISCONNECTED_FAILURE
        settings = dict(success_check="every_step", cameras="official_v1", state_record="observation_v1",
                        episode_identity="instruction_only")
        with tempfile.TemporaryDirectory() as directory:                 # the backend reads the profile of its config
            profile = Config.from_dict({
                "backend": {"environment": "robocasa", "robot_model_id": "panda-omron", "root": directory},
                "model": {"native_memories": False},
                "features": {"observation_profile": "rgb_proprio_v1", "completion_guidance": "none",
                             "external_perception": False, "sandbox_enabled": True, "sandbox_package_egress": False,
                             "self_briefing": False},
                "robocasa": dict(settings, compliance="policy_observations_v2")})
            self.assertEqual(create_backend(config=profile, run_dir=Path(directory) / "w").compliance,
                             "policy_observations_v2")
            self.assertIsNone(create_backend(config=robocasa_config(directory), run_dir=Path(directory) / "w").compliance)
        worker = FixtureWorker(self, robocasa=settings, environment={"AURIGA_ROBOCASA_FIXTURE_STEP_DELAY_S": "0.005"})
        worker.backend.compliance = "policy_observations_v2"
        harness = worker.harness()
        results = []
        runner = threading.Thread(target=lambda: results.append(harness.execute(
            stage_action(harness, "orphaned", [{"kind": "wait", "steps": 100}] * 20))))
        runner.start()
        wait_until(lambda: (harness.states.get("orphaned") or {}).get("status") == "running")
        worker.backend.process.stdin.close()
        runner.join(timeout=30)
        self.assertFalse(runner.is_alive())
        receipt = results[0]["receipt"]
        self.assertEqual((receipt["status"], receipt["reason"]), ("unknown", WORKER_DISCONNECTED_FAILURE))
        with self.assertRaisesRegex(RuntimeError, "^" + WORKER_DISCONNECTED_FAILURE + "$"):
            harness.observe()
        for leaked in (str(worker.root), "robot-worker.log", "exit="):
            self.assertNotIn(leaked, json.dumps(receipt))
        self.assertIsNone(robot_native_failure(harness))                         # still not a retryable failure
        self.assertEqual(worker.backend.close()["returncode"], 0)                # the exit status stays evidence

    def test_native_success_latches_the_episode_end_without_reaching_the_receipt(self):
        worker = FixtureWorker(self, environment={"AURIGA_ROBOCASA_FIXTURE_SUCCESS_AFTER": "2"})
        harness = worker.harness()
        receipt = harness.execute(stage_action(harness, "finish", [{"kind": "wait", "steps": 3}]))["receipt"]
        self.assertEqual(receipt["status"], "completed")
        self.assertNotIn("episode_terminal", receipt)
        self.assertTrue(harness.episode_done.is_set())
        self.assertEqual((harness.episode_terminal["reason"], harness.episode_terminal["native_action_count"]),
                         ("native_success", 3))
        refused = harness.execute(stage_action(harness, "after-end", [{"kind": "wait"}]))["receipt"]
        self.assertEqual(refused["reason"], "run_stopping_or_reconciliation_required")

    def test_default_contract_records_the_observer_video_and_publishes_the_torso(self):
        worker = FixtureWorker(self, robocasa=None)
        harness = worker.harness()
        self.assertNotIn("task", harness.capabilities)
        self.assertIs(harness.capabilities["observer_video"], True)
        _, state = worker.store.resolve_artifact(harness.latest["robot_state_ref"])
        self.assertEqual(json.loads(state)["torso"], {"height_m": 0.12, "source_kind": "measurement"})
        snapshot = worker.backend.observer_snapshot()
        self.assertEqual((snapshot["task"], snapshot["native_steps"]), ("OpenDrawer", 0))
        self.assertEqual(worker.backend.save_video()["frames"], 1)                # recording enabled by Harness.start


def python310():
    """The Python 3.10 interpreter for worker-side checks: AURIGA_ROBOCASA_TEST_PYTHON310, else python3.10 on PATH."""
    explicit = os.environ.get("AURIGA_ROBOCASA_TEST_PYTHON310")
    candidate = explicit or shutil.which("python3.10")
    reason = None
    if candidate is None:
        reason = "no Python 3.10 interpreter (set AURIGA_ROBOCASA_TEST_PYTHON310 or put python3.10 on PATH)"
    else:
        probe = subprocess.run([candidate, "-c", "import sys, numpy, PIL; print(sys.version_info[:2] == (3, 10))"],
                               capture_output=True, text=True)
        if probe.returncode != 0 or probe.stdout.strip() != "True":
            reason = f"{candidate} is not a Python 3.10 with numpy and Pillow: {(probe.stderr or probe.stdout).strip()[-200:]}"
    if reason and explicit:
        raise AssertionError("AURIGA_ROBOCASA_TEST_PYTHON310 is set but unusable: " + reason)
    return candidate, reason


class Python310WorkerTests(unittest.TestCase):
    """The worker runs under the RoboCasa interpreter (Python 3.10.12 in the v1 image), below Auriga's >=3.11."""

    @classmethod
    def setUpClass(cls):
        cls.python, reason = python310()
        if reason:
            raise unittest.SkipTest(reason)

    def test_worker_side_modules_compile_under_python_310(self):
        modules = [str(path) for path in sorted((ROOT / "auriga/core").rglob("*.py"))
                   + sorted((ROOT / "auriga/robot").rglob("*.py"))]
        code = ("import sys\nfor path in sys.argv[1:]:\n    compile(open(path, encoding='utf-8').read(), path, 'exec')\n"
                "print(len(sys.argv) - 1)")
        result = subprocess.run([self.python, "-c", code, *modules], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        self.assertEqual(int(result.stdout), len(modules))

    def test_protocol_round_trip_and_image_encoding_under_python_310(self):
        worker = FixtureWorker(self, python=self.python, environment={"AURIGA_ROBOCASA_FIXTURE_STEP_DELAY_S": "0.005"})
        harness = worker.harness()                                       # ready, capabilities and the first observe
        self.assertEqual(worker.command[0], self.python)
        camera = worker.store.read("observation", harness.latest["observation_id"])["cameras"][0]
        info, data = worker.store.resolve_artifact(camera["rgb_ref"])
        self.assertEqual((camera["image_encoding"]["format"], camera["image_encoding"]["quality"]),
                         ("jpeg", harness.image_settings["storage_jpeg_quality"]))
        self.assertEqual(camera["image_encoding"]["sha256"], hashlib.sha256(data).hexdigest())  # no host re-encode
        self.assertEqual(worker.backend.query("lift_masks", dict(camera="agentview", sim_step=0, ring_px=2,
                                                                 self_exclusion_m=0.03, masks=[]))["status"], "ok")
        receipt = harness.execute(stage_action(harness, "py310", [{"kind": "wait", "steps": 2}]))["receipt"]
        self.assertEqual((receipt["status"], receipt["executed_native_steps"]), ("completed", 2))
        results = []
        runner = threading.Thread(target=lambda: results.append(harness.execute(
            stage_action(harness, "py310-stop", [{"kind": "wait", "steps": 100}] * 20))))
        runner.start()
        wait_until(lambda: (harness.states.get("py310-stop") or {}).get("status") == "running")
        harness.request_stop()
        runner.join(timeout=30)
        self.assertEqual(results[0]["receipt"]["status"], "stopped")
        report = worker.backend.close()
        self.assertTrue(report["native_close_acknowledged"] and report["process_exit_confirmed"]
                        and report["reader_exit_confirmed"])
        version = subprocess.run([self.python, "-c", "import sys; print(sys.version_info[:2])"], capture_output=True,
                                 text=True).stdout.strip()
        self.assertEqual(version, "(3, 10)")


if __name__ == "__main__":
    unittest.main()
