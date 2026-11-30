"""robocasa.stage_step_receipts: every stage row of an execute receipt reports native_steps, the env.step calls that
stage spent including its hidden parts, and native_step_parts, the same steps by part; the rows sum to the program's
executed native steps.

CPU only. The real MotionExecutor and StageRunner over a point-mass world (PointWorld: the arm, base, torso and fingers
follow the 12-D command the executor's own step() sends), and the real worker adapter on the fixture kitchen
(tests/robocasa_fixture.py). Switched off, the rows are the v1 rows.
"""
import json
import threading
import unittest
from unittest import mock

import numpy as np

from auriga.core.config import Config, ConfigError
from auriga.robot.backends.robocasa import motion as M
from auriga.robot.backends.robocasa import termination, worker
from auriga.robot.backends.robocasa.backend import RobotBackend
from auriga.robot.backends.robocasa.motion import MotionExecutor
from auriga.robot.backends.robocasa.stages import StageRunner
from auriga.runtime.tools.plugins import robocasa as plugin
from robocasa_fixture import V1_INPUTS, FixtureKitchen
from test_robocasa_backend import FixtureWorker, python310, stage_action
from test_robocasa_worker import WorkerCase

WALL_X = 1.2          # the point arm cannot pass this world x (a blocked motion)
OBJECT_WIDTH = 0.04   # m, the fingers close on this width (an object is always between them)


class PointWorld:
    """Env client of a point-mass robot: one step moves the grip site by the commanded OSC delta (x POS_SCALE, the
    rotation x ROT_SCALE), the base by command x 0.6 m/s in its own frame under the mobile-base controller's convention
    as the calibration probe measured it on the simulator (+forward along +x, +lateral strafes left, +y; yaw x 1.0
    rad/s, + counter-clockwise; ``lateral_sign`` -1 strafes right, a base the constant command map is wrong for), the
    torso by command x 0.05 m/step and the fingers 8 mm/step toward open (0.08 m) or OBJECT_WIDTH. The grip site starts
    top-down. Counts every step."""

    def __init__(self, lateral_sign=1.0):
        self.steps, self.p, self.R = 0, np.array([1.0, 0.0, 1.0]), M.approach_frame([0, 0, -1], 0.0)
        self.base, self.yaw, self.torso, self.width = np.zeros(3), 0.0, 0.1, 0.08
        self.lateral_sign = lateral_sign
        self.current_raw_obs = {}
        self._observe()

    def _observe(self):
        q = [self.width / 2, -self.width / 2]
        self.current_raw_obs = {"robot0_base_pos": self.base.copy(),
                                "robot0_base_quat": np.array([0.0, 0.0, np.sin(self.yaw / 2), np.cos(self.yaw / 2)]),
                                "robot0_gripper_qpos": np.array(q)}

    def step(self, action):
        self.steps += 1
        a = np.asarray(action, float)
        self.p = self.p + a[0:3] * M.POS_SCALE
        self.p[0] = min(self.p[0], WALL_X)
        self.R = M.rot_from_vec(a[3:6] * M.ROT_SCALE) @ self.R
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        lateral = self.lateral_sign * a[8]
        self.base = self.base + np.array([c * a[7] - s * lateral, s * a[7] + c * lateral, 0.0]) * 0.6 * 0.05
        self.yaw += a[9] * 1.0 * 0.05
        self.torso = float(np.clip(self.torso + a[10] * 0.05 * 0.05, 0.0, 0.34))
        goal = 0.08 if a[6] < 0 else OBJECT_WIDTH
        self.width += float(np.clip(goal - self.width, -0.008, 0.008))
        self._observe()


def point_executor(world):
    """The real MotionExecutor (its step(), hold(), move(), gripper(), torso(), base_goal() and their step attribution)
    over a PointWorld; only the MuJoCo reads are replaced."""
    ex = MotionExecutor.__new__(MotionExecutor)
    ex.env_client, ex.check_cancelled, ex.clearance, ex.dt = world, None, None, 0.05
    ex.dim, ex.split = 12, dict(right=(0, 6), right_gripper=(6, 7), base=(7, 10), torso=(10, 11))
    ex.gripper_cmd, ex.grip_target, ex.guard_override = M.GRIPPER_OPEN, "object", None
    ex.grasp_width, ex.guard, ex.drop_count, ex.grip_shifts = None, M.grip_guard_defaults("object"), 0, []
    ex.grasp_shift_index, ex.grasp_reference_width, ex.base_map, ex.handle_releases = 0, None, None, []
    ex.kin = mock.Mock(solve=lambda *a, **k: (np.zeros(7), 0.0, 0.0), qadr=np.arange(7),
                       pose=lambda q=None: (world.p.copy(), world.R.copy()))
    ex.env = mock.Mock()
    ex.env.sim.data._data.qpos = np.zeros(9)
    ex.arm = mock.Mock(origin_ori=np.eye(3))
    ex.tcp = lambda: (world.p.copy(), world.R.copy())
    ex.mount = lambda: np.array([0.5, 0.0, 0.8])
    ex.torso_height = lambda: world.torso
    return ex


PROGRAM = [
    {"kind": "move", "position_m": [1.1, 0.0, 1.0]},                                  # arrives
    {"kind": "move_relative", "delta_m": [0.3, 0.0, 0.0]},                           # blocked by the wall: backoff
    {"kind": "gripper", "command": "open"},
    {"kind": "wait", "steps": 4},
    {"kind": "torso", "height_m": 0.2},
    {"kind": "base", "delta": {"forward": 0.2}},                                     # the first base stage calibrates
    {"kind": "grasp", "position_m": [1.0, 0.0, 0.9], "lift_m": 0.05},     # open, pregrasp, approach, close, lift,
]                                                                          # re-record hold


class ExecutorAttributionTests(unittest.TestCase):
    def run_program(self, receipts=True, program=PROGRAM, **options):
        world = PointWorld()
        ex = point_executor(world)
        runner = StageRunner(ex)
        if receipts:
            runner.step_counter, ex.step_parts = (lambda: world.steps), {}
        return runner.execute(program, **options), world

    def test_every_stage_reports_its_native_steps_by_part_and_the_rows_sum_to_the_program(self):
        result, world = self.run_program(continue_on_failure=True)
        rows = result["stages"]
        self.assertEqual([row["kind"] for row in rows], [stage["kind"] for stage in PROGRAM])
        self.assertEqual(sum(row["native_steps"] for row in rows), world.steps)
        for row in rows:
            with self.subTest(stage=row["index"]):
                self.assertEqual(sum(row["native_step_parts"].values()), row["native_steps"])
                self.assertLessEqual(set(row["native_step_parts"]), set(M.STEP_PARTS))
                self.assertTrue(all(value > 0 for value in row["native_step_parts"].values()))
        move, blocked, opened, wait, torso, base, grasp = rows
        self.assertTrue(move["ok"])
        self.assertEqual((move["native_step_parts"]["post_motion_hold"], move["native_steps"]),
                         (M.POST_MOTION_HOLD_STEPS, move["steps"] + M.POST_MOTION_HOLD_STEPS))
        self.assertEqual(blocked["reason"], "blocked_or_stalled")
        self.assertIn("backoff", blocked)
        self.assertEqual(set(blocked["native_step_parts"]), {"motion", "post_motion_hold", "backoff"})
        self.assertEqual(blocked["native_step_parts"]["motion"], blocked["steps"])         # the stall window included
        self.assertGreaterEqual(blocked["steps"], blocked["stall_guard"]["window_steps"])
        self.assertEqual(opened["native_step_parts"], {"gripper": M.GRIP_OPEN_STEPS})
        self.assertEqual(wait["native_step_parts"], {"wait": 4})
        self.assertEqual(torso["native_step_parts"], {"motion": torso["steps"], "post_motion_hold": 2})
        self.assertEqual(base["native_step_parts"], {"base_calibration": M.BASE_CALIBRATION_STEPS,
                                                     "motion": base["steps"], "post_motion_hold": M.BASE_HOLD_STEPS})
        self.assertEqual(M.BASE_CALIBRATION_STEPS, 21)
        labels = [sub["step"] for sub in grasp["steps"]]
        self.assertEqual(labels, ["open", "pregrasp", "approach", "close", "lift"])
        gripper_steps = sum(sub["gripper_steps"] for sub in grasp["steps"] if "gripper_steps" in sub)
        motion_steps = sum(sub["steps"] for sub in grasp["steps"] if "steps" in sub)
        self.assertEqual(grasp["native_step_parts"], {"motion": motion_steps, "post_motion_hold": 3 * 2,
                                                      "gripper": gripper_steps, "rerecord_hold": M.REGRASP_HOLD_STEPS})

    def test_switched_off_the_rows_are_the_v1_rows(self):
        on, _ = self.run_program(continue_on_failure=True)
        off, _ = self.run_program(receipts=False, continue_on_failure=True)
        self.assertEqual(off, json.loads(json.dumps(on), object_hook=lambda row: {
            key: value for key, value in row.items() if key not in ("native_steps", "native_step_parts")}))
        self.assertNotIn('"native_steps"', json.dumps(off))

    def test_a_failed_program_attributes_its_steps_up_to_the_failed_stage(self):
        result, world = self.run_program()                          # stops at the blocked move
        self.assertEqual((result["status"], result["failed_stage"], len(result["stages"])), ("failed", 1, 2))
        self.assertEqual(sum(row["native_steps"] for row in result["stages"]), world.steps)

    def test_a_cancelled_stage_reports_the_steps_it_ran(self):
        world = PointWorld()
        ex = point_executor(world)
        runner = StageRunner(ex)
        runner.step_counter, ex.step_parts = (lambda: world.steps), {}

        def cancel():
            if world.steps >= 30:
                raise RuntimeError("cancelled")
        ex.check_cancelled = cancel
        result = runner.execute([{"kind": "wait", "steps": 20}, {"kind": "wait", "steps": 20}])
        self.assertEqual(result["status"], "stopped")
        self.assertEqual([(row.get("reason"), row["native_steps"]) for row in result["stages"]],
                         [(None, 20), ("stopped_by_cancel", 10)])
        self.assertEqual(result["stages"][1]["native_step_parts"], {"wait": 10})
        self.assertIsNone(ex._step_part)                             # the part is reset when a step raises

    def test_the_outermost_part_wins_and_commands_nothing(self):
        world = PointWorld()
        ex = point_executor(world)
        ex.step_parts = {}
        with ex.spending("backoff"):
            with ex.spending("post_motion_hold"):
                ex.hold(2)
            ex.hold(1)
        ex.hold(1)
        self.assertEqual(ex.step_parts, {"backoff": 3, "motion": 1})
        # Without step_parts nothing is counted (the parity condition).
        ex.step_parts = None
        ex.hold(3)
        self.assertIsNone(ex.step_parts)
        self.assertEqual(world.steps, 7)


def program(*stages, timeout_s=60):
    return dict(type="BackendPrimitiveAction", primitive="robot_stages", args=dict(stages=list(stages)),
                timeout_s=timeout_s)


class WorkerReceiptTests(WorkerCase):
    def execute(self, adapter, *stages):
        return adapter.execute(program(*stages), lambda value: None, threading.Event())

    def test_the_receipt_rows_sum_to_the_executed_native_steps(self):
        adapter = self.adapter(stage_step_receipts=True)
        receipt = self.execute(adapter, {"kind": "wait", "steps": 3},
                               {"kind": "move_relative", "delta_m": [0, 0, 0.01]}, {"kind": "wait", "steps": 2})
        rows = receipt["primitive_result"]["stages"]
        self.assertEqual([row["native_steps"] for row in rows], [3, 2, 2])
        self.assertEqual(sum(row["native_steps"] for row in rows), receipt["executed_native_steps"])
        self.assertEqual([row["native_step_parts"] for row in rows], [{"wait": 3}, {"motion": 2}, {"wait": 2}])

    def test_without_the_switch_the_receipt_is_unchanged(self):
        stages = ({"kind": "wait", "steps": 3}, {"kind": "move_relative", "delta_m": [0, 0, 0.01]})
        on = self.execute(self.adapter(stage_step_receipts=True), *stages)
        off = self.execute(self.adapter(), *stages)
        for receipt in (on, off):
            receipt.pop("terminal_observation")
        strip = json.loads(json.dumps(on), object_hook=lambda row: {
            key: value for key, value in row.items() if key not in ("native_steps", "native_step_parts")})
        self.assertEqual(off, strip)
        self.assertNotIn('"native_steps"', json.dumps(off))

    def test_the_stage_the_native_terminal_stopped_reports_its_steps_up_to_the_latch(self):
        with mock.patch.object(termination, "pinned_horizons", lambda: {"OpenDrawer": 6}), \
                mock.patch.object(worker.RoboCasaAdapter, "horizon_registry", staticmethod(lambda task: 6)):
            adapter = self.adapter(FixtureKitchen(dict(V1_INPUTS)), stage_step_receipts=True,
                                   success_check="every_step", horizon="official")
        first = self.execute(adapter, {"kind": "wait", "steps": 4})
        self.assertEqual(first["primitive_result"]["stages"][0]["native_steps"], 4)
        receipt = self.execute(adapter, {"kind": "wait", "steps": 1}, {"kind": "wait", "steps": 5},
                               {"kind": "wait", "steps": 5})
        rows = receipt["primitive_result"]["stages"]
        self.assertEqual((receipt["status"], receipt["executed_native_steps"]), ("stopped", 2))
        self.assertEqual([(row["kind"], row["native_steps"]) for row in rows], [("wait", 1), ("wait", 1)])
        self.assertEqual(rows[1]["native_step_parts"], {"wait": 1})

    def test_rejected_and_refused_programs_report_no_steps(self):
        adapter = self.adapter(stage_step_receipts=True)
        rejected = self.execute(adapter, {"kind": "fly"})
        self.assertEqual((rejected["status"], rejected["executed_native_steps"],
                          rejected["primitive_result"]["stages"]), ("failed", 0, []))
        # A preflight refusal: the unreachable stage's row has native_steps 0 and no parts.
        runner = adapter.stages
        with mock.patch.object(adapter.motion.kin, "solve", lambda *a, **k: (np.zeros(7), 0.5, 0.0)):
            refused = self.execute(adapter, {"kind": "grasp", "position_m": [1.0, 0.0, 0.9]})
        self.assertIs(adapter.stages, runner)
        row, = refused["primitive_result"]["stages"]
        self.assertEqual((refused["primitive_result"]["reason"], refused["executed_native_steps"], row["native_steps"]),
                         ("preflight_target_unreachable", 0, 0))
        self.assertNotIn("native_step_parts", row)


class Python310ReceiptTests(unittest.TestCase):
    """The worker subprocess under the RoboCasa interpreter (Python 3.10) behind the real backend and Harness."""

    @classmethod
    def setUpClass(cls):
        cls.python, reason = python310()
        if reason:
            raise unittest.SkipTest(reason)

    def test_the_receipt_rows_reach_the_harness_with_their_steps(self):
        fixture = FixtureWorker(self, python=self.python, robocasa=dict(stage_step_receipts=True))
        harness = fixture.harness()
        self.assertEqual((fixture.command[0], fixture.command[-1]), (self.python, "--stage-step-receipts"))
        stages = [{"kind": "wait", "steps": 2}, {"kind": "move", "position_m": [0.4, 0.0, 0.95]}]
        receipt = harness.execute(stage_action(harness, "py310-steps", stages))["receipt"]
        rows = receipt["primitive_result"]["stages"]
        self.assertEqual([(row["native_steps"], row["native_step_parts"]) for row in rows],
                         [(2, {"wait": 2}), (2, {"motion": 2})])
        self.assertEqual(receipt["executed_native_steps"], 4)


class ConfigurationTests(unittest.TestCase):
    def config(self, **robocasa):
        return Config.from_dict({"backend": {"environment": "robocasa", "robot_model_id": "panda-omron"},
                                 "features": {"observation_profile": "rgb_proprio_v1"}, "robocasa": robocasa})

    def test_the_worker_flag_is_passed_only_when_the_switch_is_on(self):
        def command(**robocasa):
            backend = RobotBackend(config=self.config(**robocasa), run_dir="/tmp/unused-robocasa-worker", gpu_id=None)
            return backend.command()
        self.assertNotIn("--stage-step-receipts", command())
        self.assertEqual(command(stage_step_receipts=True)[-1], "--stage-step-receipts")
        self.assertEqual(command()[:-0 or None], [part for part in command(stage_step_receipts=True)
                                                  if part != "--stage-step-receipts"])
        self.assertFalse(self.config().robocasa.stage_step_receipts)
        self.assertNotIn("stage_step_receipts", self.config().to_dict().get("robocasa", {}))

    def test_the_v1_tool_texts_cannot_document_the_fields(self):
        with self.assertRaisesRegex(ConfigError, "robocasa_stage_step_receipts_require_current_tool_contracts"):
            self.config(stage_step_receipts=True, legacy_observation_contract=True, legacy_navview_camera=True,
                        legacy_world_maps=True)
        with self.assertRaisesRegex(ValueError, "robocasa_stage_step_receipts_require_the_current_tool_contract"):
            plugin.make_native_robot_action(plugin.RoboCasaToolPort(None, None, None), legacy_text=True,
                                            stage_steps=True)

    def test_the_contract_documents_every_part_only_when_the_switch_is_on(self):
        def description(**options):
            return plugin.make_native_robot_action(plugin.RoboCasaToolPort(None, None, None),
                                                   cameras=("agentview", "wrist"), **options).definition["description"]
        off, on = description(), description(stage_steps=True)
        self.assertNotIn(plugin.stage_steps_text(), off)
        self.assertNotIn("native_step_parts", off)
        self.assertEqual(on.replace(plugin.stage_steps_text(), ""), off)
        for part in M.STEP_PARTS:
            self.assertIn(part + ": ", on)
        self.assertIn("the rows sum to executed_native_steps", on)


if __name__ == "__main__":
    unittest.main()
