"""Replay-only probe entry of the RoboCasa worker (auriga/apps/replay/robocasa_probe_worker.py).

The success probe on the real worker adapter and the fixture kitchen of tests/robocasa_fixture.py: the first counted
native step after which the success read holds, the step counts after each stage execution and at close, a failing read,
observer-only behaviour and uninstall. The research motion patches on the real motion module: every key, the method
wrappers, validation and restore. The probe entry under Python 3.10 when one is available.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

from auriga.apps.replay import robocasa_probe_worker as probe_worker
from auriga.robot.backends.robocasa import motion, worker
import robocasa_fixture
from test_robocasa_backend import python310

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
ADAPTER_METHODS = ("_count_steps", "execute", "close")


def wait(steps):
    return dict(type="BackendPrimitiveAction", primitive="robot_stages",
                args={"stages": [{"kind": "wait", "steps": steps}]}, timeout_s=60)


class ProbeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.probe = self.root / "probe.jsonl"
        self.originals = {name: worker.RoboCasaAdapter.__dict__[name] for name in ADAPTER_METHODS}

    def run_episode(self, kitchen, probe=True, name="worker"):
        """Two stage programs (3 and 2 native steps) and the close on the real adapter, probed or not."""
        uninstall = probe_worker.install(self.probe) if probe else (lambda: None)
        try:
            arguments = worker.parse_args(["--task", "OpenDrawer", "--seed", "2", "--run-dir", str(self.root / name)])
            adapter = robocasa_fixture.fixture_adapter(arguments, kitchen)
            receipts = [adapter.execute(wait(steps), lambda value: None, threading.Event()) for steps in (3, 2)]
            adapter.close()
        finally:
            uninstall()
        self.assertEqual({name: worker.RoboCasaAdapter.__dict__[name] for name in ADAPTER_METHODS}, self.originals)
        return receipts

    def records(self):
        return [json.loads(line) for line in self.probe.read_text().splitlines()]

    def test_first_success_step_counts_and_close_are_recorded_until_the_first_success_only(self):
        kitchen = robocasa_fixture.FixtureKitchen(success_after_steps=4)
        reads = []

        def check_success():
            reads.append(kitchen.env.steps)
            return kitchen.env.check_success()
        kitchen.facade.env._check_success = check_success            # robosuite's own success read
        receipts = self.run_episode(kitchen)
        # Success holds from step 4, inside the second program; the worker's receipt check sees it at its end, step 5.
        self.assertEqual(self.records(), [{"native_steps": 3}, {"first_success_step": 4}, {"native_steps": 5},
                                          {"final": True, "native_steps": 5}])
        self.assertEqual(reads, [1, 2, 3, 4])                            # one read per step, none after the success
        self.assertEqual((receipts[1]["episode_terminal"]["ended"], receipts[1]["episode_terminal"]["native_action_count"]),
                         (True, 5))
        self.assertTrue(kitchen.closed)

    def test_a_failing_success_read_is_recorded_once_and_never_reaches_the_episode(self):
        kitchen = robocasa_fixture.FixtureKitchen()
        kitchen.facade.env._check_success = mock.Mock(side_effect=RuntimeError("no evaluator"))
        receipts = self.run_episode(kitchen)
        self.assertEqual(self.records(), [{"native_steps": 1, "probe_error": "RuntimeError: no evaluator"},
                                          {"native_steps": 3}, {"native_steps": 5}, {"final": True, "native_steps": 5}])
        self.assertEqual(kitchen.facade.env._check_success.call_count, 1)
        self.assertEqual([receipt["status"] for receipt in receipts], ["completed", "completed"])

    def test_the_probe_changes_no_receipt(self):
        def episode(probe):
            kitchen = robocasa_fixture.FixtureKitchen(success_after_steps=4)
            kitchen.facade.env._check_success = kitchen.env.check_success
            receipts = self.run_episode(kitchen, probe=probe, name=f"worker-{probe}")
            for receipt in receipts:
                observation = receipt.pop("terminal_observation")     # minted ids and capture times differ per run
                receipt["observed"] = (observation["sim_step"], observation["robot_state"], observation["sim_time_s"])
            return receipts
        self.assertEqual(episode(True), episode(False))


class MotionPatchTests(unittest.TestCase):
    def test_every_key_changes_its_motion_setting_and_restore_puts_everything_back(self):
        executor = motion.MotionExecutor

        def state():
            return (motion.JOINT_PATH_SETTLE_STEPS, motion.JOINT_PATH_STEP_RAD, motion.CONVERGE_FRACTION,
                    motion.GRIP_OPEN_STEPS, dict(motion.ARM_STALL_WINDOWS), executor.__dict__["move"],
                    executor.__dict__["hold"], executor.gripper.__defaults__, dict(executor.move.__kwdefaults__))
        before = state()
        windows, move = before[4], before[5]
        restore = probe_worker.apply_motion_patch(dict(
            step_m_scale=1.6, min_scaled_step_m=0.025, joint_settle_steps=3, joint_step_rad=0.12, skip_hold2=True,
            stall_scale=0.5, grip_open_steps=8, converge_fraction=0.8))
        try:
            self.assertEqual((motion.JOINT_PATH_SETTLE_STEPS, motion.JOINT_PATH_STEP_RAD, motion.CONVERGE_FRACTION,
                              motion.GRIP_OPEN_STEPS), (3, 0.12, 0.8, 8))
            self.assertEqual(motion.ARM_STALL_WINDOWS, {key: max(3, round(value * 0.5)) for key, value in windows.items()})
            self.assertEqual(move.__kwdefaults__["stall_steps"], motion.ARM_STALL_WINDOWS["move"])
            self.assertEqual(executor.gripper.__defaults__[0], 8)
            self.assertIsNot(executor.__dict__["move"], move)
            self.assertIsNone(executor.hold(SimpleNamespace(), 2))                    # hold(2) is dropped
        finally:
            restore()
        self.assertEqual(state(), before)

    def test_the_lead_scale_and_the_settle_skip_wrap_the_executor_methods(self):
        steps, holds = [], []

        def move(self, position, rotation=None, *, step_m=0.03, stall_steps=25, **options):
            steps.append(round(step_m, 6))

        def hold(self, steps=3):
            holds.append(steps)
        with mock.patch.object(motion.MotionExecutor, "move", move), mock.patch.object(motion.MotionExecutor, "hold", hold):
            restore = probe_worker.apply_motion_patch(dict(step_m_scale=1.6, min_scaled_step_m=0.025, skip_hold2=True))
            try:
                for step_m in (0.03, 0.04, 0.01):
                    motion.MotionExecutor.move(None, [0.0, 0.0, 0.0], step_m=step_m)
                motion.MotionExecutor.move(None, [0.0, 0.0, 0.0])                    # the default lead, 0.03 m
                for count in (2, 3):
                    motion.MotionExecutor.hold(None, count)
            finally:
                restore()
            self.assertIs(motion.MotionExecutor.__dict__["move"], move)
        self.assertEqual(steps, [0.048, 0.05, 0.01, 0.048])         # scaled, capped at 0.05 m, unchanged below the floor
        self.assertEqual(holds, [3])

    def test_invalid_patches_name_the_key(self):
        for patch, error in (([], "motion_patch_must_be_a_json_object"), ({"lead": 1}, "motion_patch_unknown_keys:lead"),
                             ({"joint_settle_steps": 2.5}, "joint_settle_steps must be a integer"),
                             ({"stall_scale": 0}, "stall_scale must be a number"),
                             ({"skip_hold2": "yes"}, "skip_hold2 must be a boolean"),
                             ({"converge_fraction": float("nan")}, "converge_fraction")):
            with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, error):
                probe_worker.validate_motion_patch(patch)
        self.assertEqual(probe_worker.validate_motion_patch({}), {})

    def test_install_reads_both_settings_from_the_environment(self):
        close = worker.RoboCasaAdapter.__dict__["close"]
        with tempfile.TemporaryDirectory() as directory:
            probe = Path(directory) / "probe.jsonl"
            uninstall = probe_worker.install_from_environment({
                probe_worker.PROBE_ENVIRONMENT: str(probe),
                probe_worker.MOTION_PATCH_ENVIRONMENT: json.dumps({"grip_open_steps": 9})})
            try:
                self.assertEqual(motion.GRIP_OPEN_STEPS, 9)
                self.assertIsNot(worker.RoboCasaAdapter.__dict__["close"], close)        # the probe is installed
            finally:
                uninstall()
            self.assertEqual((motion.GRIP_OPEN_STEPS, worker.RoboCasaAdapter.__dict__["close"]), (15, close))
            self.assertEqual(probe.read_text().splitlines(), ['{"motion_patch": {"grip_open_steps": 9}}'])
        probe_worker.install_from_environment({})()                                # nothing configured
        self.assertIs(worker.RoboCasaAdapter.__dict__["close"], close)


class Python310ProbeTests(unittest.TestCase):
    """The probe entry runs in the RoboCasa interpreter (Python 3.10), like the worker it wraps."""

    @classmethod
    def setUpClass(cls):
        cls.python, reason = python310()
        if reason:
            raise unittest.SkipTest(reason)

    def test_probe_entry_imports_and_probes_the_fixture_worker_under_python_310(self):
        code = f"""import json, sys, threading
sys.path.insert(0, {str(TESTS)!r})
import robocasa_fixture
from auriga.apps.replay import robocasa_probe_worker as probe
probe.install(sys.argv[1], {{"converge_fraction": 0.8}})
from auriga.robot.backends.robocasa import motion, worker
kitchen = robocasa_fixture.FixtureKitchen(success_after_steps=2)
kitchen.facade.env._check_success = kitchen.env.check_success
arguments = worker.parse_args(["--task", "OpenDrawer", "--seed", "2", "--run-dir", sys.argv[2]])
adapter = robocasa_fixture.fixture_adapter(arguments, kitchen)
action = dict(type="BackendPrimitiveAction", primitive="robot_stages", args={{"stages": [{{"kind": "wait", "steps": 3}}]}},
              timeout_s=60)
receipt = adapter.execute(action, lambda value: None, threading.Event())
adapter.close()
print(json.dumps([sys.version_info[:2], receipt["executed_native_steps"], motion.CONVERGE_FRACTION]))
"""
        with tempfile.TemporaryDirectory() as directory:
            probe_file = Path(directory) / "probe.jsonl"
            result = subprocess.run([self.python, "-c", code, str(probe_file), str(Path(directory) / "worker")],
                                    capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=str(ROOT)))
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            self.assertEqual(json.loads(result.stdout.splitlines()[-1]), [[3, 10], 3, 0.8])
            self.assertEqual([json.loads(line) for line in probe_file.read_text().splitlines()],
                             [{"motion_patch": {"converge_fraction": 0.8}}, {"first_success_step": 2},
                              {"native_steps": 3}, {"final": True, "native_steps": 3}])


if __name__ == "__main__":
    unittest.main()
