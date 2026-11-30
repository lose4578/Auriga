"""Grip-shift stop of the native stage executor (v1 features.carry_grip_shift_stop, off in the parity condition):
object-carrying stages stop cleanly on repeated grip_shift warnings.

CPU only: the real MotionExecutor grip/motion code over scripted finger openings and a point-mass arm/base (no MuJoCo).
Switched off, nothing changes: the stage receipts equal the recorded fixture.
"""
import json
import math
import unittest
from unittest import mock

import numpy as np

from auriga.robot.backends.robocasa.motion import (BASE_CARRY, GRIP_SLIP_HOLD_STEPS, MotionExecutor, grip_drop_width,
                                      grip_guard_defaults)
from auriga.robot.backends.robocasa.stages import (GRIP_SHIFT_STOP_AFTER, SAFETY_EFFECTS, StageRunner, grip_shift_stop_fields,
                                      validate)
from test_robocasa_stages import _FakeExecutor, _scripted_executor
from test_robocasa_clearance import FIXTURE, stage_scenario

GRASP = 0.05
# Two grip_shift warnings (each a narrowing over GRIP_SHIFT_WARN_M = 3 mm below the re-recorded width), never a drop.
SLIPPING = [GRASP] * 4 + [0.046] * 3 + [0.042] * 200
STEP_M = 0.005  # point-mass arm: grip-site travel per control step at full command


def point_arm(widths, stop=False, grasp=GRASP):
    """Real MotionExecutor.move/carry_check/hold over a point-mass grip site; one finger reading per control step."""
    ex = MotionExecutor.__new__(MotionExecutor)
    readings, state = list(widths), dict(p=np.array([1.0, 0.0, 1.0]), steps=[])
    ex.gripper_cmd, ex.grip_target, ex.guard_override = 1.0, "object", None
    ex.grasp_width, ex.guard = None, grip_guard_defaults("object")
    ex.drop_count, ex.grip_shifts, ex.check_cancelled, ex.grasp_shift_index = 0, [], None, 0
    ex.carry_grip_shift_stop = stop
    ex._arm(grasp)
    ex.kin = mock.Mock(solve=lambda *a, **k: (np.zeros(7), 0.0, 0.0), qadr=np.arange(7))
    ex.env = mock.Mock()
    ex.env.sim.data._data.qpos = np.zeros(9)
    ex.arm, ex.clearance, ex.dt = mock.Mock(), None, 0.05
    ex.gripper_width = lambda: readings[0]
    ex.tcp = lambda: (state["p"].copy(), np.eye(3))
    ex.base_pose = lambda: (np.zeros(3), 0.0)
    ex.mount = lambda: np.array([0.5, 0.0, 0.8])
    ex.arm_delta = lambda target, R=None: np.concatenate([np.clip((np.asarray(target) - state["p"]) / STEP_M, -1, 1),
                                                          np.zeros(3)])

    def step(arm=None, gripper=None, base=None, torso=0.0, base_mode=-1.0):
        if arm is not None:
            state["p"] = state["p"] + np.asarray(arm[:3]) * STEP_M
        state["steps"].append(dict(arm=None if arm is None else np.asarray(arm).tolist(),
                                   gripper=ex.gripper_cmd if gripper is None else gripper))
        if len(readings) > 1:
            readings.pop(0)
    ex.step = step
    return ex, state


def point_base(widths):
    """Real MotionExecutor.base_goal over a point-mass base (velocity = command x 0.3 m/s), carrying a grasp."""
    ex, state = point_arm(widths)
    base = dict(p=np.zeros(3), yaw=0.0, v=[])
    ex.base_map = dict(inverse=np.eye(2), direction=np.eye(2), yaw_sign=1.0)
    ex.base_pose = lambda: (base["p"].copy(), base["yaw"])

    def step(arm=None, gripper=None, base_cmd=None, **kw):
        command = np.zeros(3) if kw.get("base") is None else np.asarray(kw["base"], float)
        velocity = command[:2] * 0.3
        base["p"] = base["p"] + np.array([*velocity, 0.0]) * ex.dt
        base["v"].append(float(np.linalg.norm(velocity)))
        state["steps"].append(dict(gripper=ex.gripper_cmd if gripper is None else gripper, base=command.tolist()))
        if len(ex._readings) > 1:
            ex._readings.pop(0)
    ex._readings = list(widths)
    ex.gripper_width = lambda: ex._readings[0]
    ex.step = lambda arm=None, gripper=None, base=None, torso=0.0, base_mode=-1.0: step(arm, gripper, base=base)
    return ex, state, base


class MotionStopTests(unittest.TestCase):
    def test_arm_move_stops_after_the_second_warning_and_holds_with_the_gripper_closed(self):
        ex, state = point_arm(SLIPPING)
        ex.shift_stop = dict(after=2, start=0)
        out = ex.move([1.3, 0.0, 1.0], np.eye(3))
        self.assertEqual((out["ok"], out["reason"]), (False, "grip_slipping"))
        self.assertEqual(len(ex.grip_shifts), 2)
        self.assertAlmostEqual(out["finger_opening_m"], 0.042)
        self.assertLess(out["travelled_m"], 0.06)                     # stopped well short of the 0.3 m goal
        self.assertTrue(all(s["gripper"] > 0 for s in state["steps"]))  # never opened
        self.assertEqual([s["arm"] for s in state["steps"][-GRIP_SLIP_HOLD_STEPS:]], [None] * GRIP_SLIP_HOLD_STEPS)
        self.assertEqual(ex.gripper_cmd, 1.0)
        self.assertIsNotNone(ex.grasp_width)                         # still armed: the object is held

    def test_without_an_armed_stop_the_same_readings_only_warn(self):
        ex, _ = point_arm(SLIPPING)
        out = ex.move([1.3, 0.0, 1.0], np.eye(3))
        self.assertTrue(out["ok"])
        self.assertEqual(len(ex.grip_shifts), 2)
        self.assertNotIn("grip_slipping", json.dumps(out))

    def test_stop_after_counts_from_the_stage_start(self):
        ex, _ = point_arm(SLIPPING)
        ex.grip_shifts.append({"earlier": True})
        ex.shift_stop = dict(after=1, start=1)
        self.assertEqual(ex.move([1.3, 0.0, 1.0], np.eye(3))["reason"], "grip_slipping")
        self.assertEqual(ex.shift_stop_warnings(), 1)
        ex, _ = point_arm(SLIPPING)
        ex.shift_stop = dict(after=3, start=0)
        self.assertTrue(ex.move([1.3, 0.0, 1.0], np.eye(3))["ok"])   # only two warnings happen

    def test_carry_check_stops_on_the_warning_and_reports_it(self):
        ex, _ = point_arm([GRASP] * 3 + [0.045] * 30)
        ex.move = lambda *a, **k: dict(ok=True)
        ex.shift_stop = dict(after=1, start=0)
        out = ex.carry_check()
        self.assertEqual((out["ok"], out["grip_slipping"], out["grip_shifted"], out["grip_lost"]), (False, True, True, False))
        ex, _ = point_arm([GRASP] * 3 + [0.045] * 30)
        ex.move = lambda *a, **k: dict(ok=True)
        out = ex.carry_check()
        self.assertEqual((out["ok"], "grip_slipping" in out), (True, False))

    def test_base_brakes_at_the_carry_acceleration_then_holds(self):
        ex, state, base = point_base([GRASP] * 12 + [0.046] * 3 + [0.042] * 400)
        ex.shift_stop = dict(after=2, start=0)
        out = ex.base_goal(xy=[2.0, 0.0])
        self.assertEqual((out["ok"], out["reason"]), (False, "grip_slipping"))
        self.assertGreater(out["braking_steps"], 0)
        self.assertLessEqual(out["braking_steps"], math.ceil(BASE_CARRY["speed"] / (BASE_CARRY["accel"] * ex.dt)) + 1)
        self.assertLess(out["base_xy"][0], 0.5)
        self.assertNotIn("stall_guard", out)
        self.assertTrue(all(s["gripper"] > 0 for s in state["steps"]))
        self.assertEqual(state["steps"][-1]["base"], [0.0, 0.0, 0.0])
        ex, _, _ = point_base([GRASP] * 12 + [0.046] * 3 + [0.042] * 400)
        out = ex.base_goal(xy=[0.4, 0.0])
        self.assertNotIn("braking_steps", out)
        self.assertNotEqual(out["reason"], "grip_slipping")


    def test_first_brake_command_is_not_larger_than_the_last_drive_command(self):
        # The first braking step's velocity feedback uses the speed measured over the last drive step; re-reading the
        # pose would measure 0 m/s and add gain*v_des, a one-step push at the moment the grip slips.
        ex, state, _ = point_base([GRASP] * 12 + [0.046] * 3 + [0.042] * 400)
        ex.shift_stop = dict(after=2, start=0)
        out = ex.base_goal(xy=[2.0, 0.0])
        self.assertGreater(out["braking_steps"], 0)
        last_drive, first_brake = state["steps"][out["steps"] - 1]["base"], state["steps"][out["steps"]]["base"]
        self.assertGreater(np.linalg.norm(last_drive[:2]), 0.0)
        self.assertLessEqual(np.linalg.norm(first_brake[:2]), np.linalg.norm(last_drive[:2]) + 1e-9)

class StageStopTests(unittest.TestCase):
    def run_stage(self, stage, stop=True, widths=SLIPPING):
        ex, state = point_arm(widths, stop=stop)
        return StageRunner(ex).execute([stage, {"kind": "wait", "steps": 1}]), ex

    def test_move_relative_stage_fails_grip_slipping_with_measured_state(self):
        out, ex = self.run_stage({"kind": "move_relative", "delta_m": [0.3, 0.0, 0.0]})
        stage = out["stages"][0]
        self.assertEqual((out["status"], out["failed_stage"], stage["reason"]), ("failed", 0, "grip_slipping"))
        slip = stage["grip_slipping"]
        self.assertEqual((slip["grip_shift_warnings"], slip["grip_shift_stop_after"], slip["gripper"]), (2, 2, "closed"))
        self.assertEqual((slip["finger_opening_m"], slip["grasp_width_m"]), (0.042, 0.042))
        self.assertEqual(slip["grip_site_m"], stage["final_position_m"])
        self.assertEqual(stage["grip_shift_stop"], dict(armed=True, effective_shift_warn_m=0.003))
        self.assertEqual((stage["effective_params"]["on_grip_shift"], stage["effective_params"]["grip_shift_stop_after"]),
                         ("stop", GRIP_SHIFT_STOP_AFTER))
        self.assertEqual(len(stage["grip_shift"]), 2)
        self.assertNotIn("backoff", stage)
        self.assertIsNone(ex.shift_stop)                             # disarmed after the stage
        self.assertNotIn("safety_overrides", stage)

    def test_continue_and_larger_count_run_as_given_and_say_so(self):
        out, ex = self.run_stage({"kind": "line", "direction": [1, 0, 0], "distance_m": 0.3, "on_grip_shift": "continue"})
        stage = out["stages"][0]
        self.assertEqual((out["status"], stage["ok"]), ("completed", True))
        self.assertEqual(stage["grip_shift_stop"], dict(armed=False, not_armed="on_grip_shift_continue",
                                                        effective_shift_warn_m=0.003))
        self.assertEqual(stage["safety_overrides"], [dict(field="on_grip_shift", default="stop", used="continue",
                                                          effect=SAFETY_EFFECTS["on_grip_shift"])])
        out, _ = self.run_stage({"kind": "move", "position_m": [1.3, 0.0, 1.0], "grip_shift_stop_after": 3})
        stage = out["stages"][0]
        self.assertEqual((out["status"], stage["effective_params"]["grip_shift_stop_after"]), ("completed", 3))
        self.assertEqual([o["field"] for o in stage["safety_overrides"]], ["grip_shift_stop_after"])
        self.assertEqual((stage["safety_overrides"][0]["default"], stage["safety_overrides"][0]["used"]), (2, 3))

    def test_not_armed_without_an_object_grasp(self):
        ex, _ = point_arm(SLIPPING, stop=True)
        ex.grip_target = "fixture_handle"
        out = StageRunner(ex).execute([{"kind": "move_relative", "delta_m": [0.3, 0.0, 0.0]}])
        self.assertEqual(out["stages"][0]["grip_shift_stop"], dict(armed=False, not_armed="no_object_grasp"))
        self.assertEqual(out["status"], "completed")

    def test_base_stage_stops_in_the_carry_check_without_driving(self):
        ex = _FakeExecutor()
        ex.carry_grip_shift_stop, ex.grasp_width = True, 0.05
        armed = []

        def carry_check(**kw):
            armed.append(ex.shift_stop)
            return dict(ok=False, grip_slipping=True, grip_shifted=True, grip_lost=False)
        ex.carry_check = carry_check
        ex.slip_report = lambda: dict(grip_shift_warnings=2)
        out = StageRunner(ex).execute([{"kind": "base", "delta": {"forward": 0.5}}])
        stage = out["stages"][0]
        self.assertEqual((stage["reason"], stage["grip_slipping"]), ("grip_slipping", dict(grip_shift_warnings=2)))
        self.assertEqual(armed, [dict(after=2, start=0)])
        self.assertNotIn(("base",), ex.calls)
        self.assertIsNone(ex.shift_stop)

    def test_carry_check_disabled_with_an_object_grasp_is_a_safety_override(self):
        for grasp, lines in ((0.05, 1), (None, 0)):
            ex = _FakeExecutor()
            ex.carry_grip_shift_stop, ex.grasp_width = True, grasp
            out = StageRunner(ex).execute([{"kind": "base", "delta": {"forward": 0.5}, "carry_check": {"enabled": False}}])
            overrides = out["stages"][0].get("safety_overrides", [])
            self.assertEqual(len(overrides), lines)
            if lines:
                self.assertEqual(overrides[0], dict(field="carry_check.enabled", default=True, used=False,
                                                    effect=SAFETY_EFFECTS["carry_check_enabled"]))

    def test_drop_below_m_under_the_default_is_a_safety_override(self):
        widths = [0.078] + [0.03] * 12
        for used, line in ((0.002, True), (0.02, False)):
            ex = _scripted_executor(widths)
            ex.gripper_cmd, ex.carry_grip_shift_stop = -1.0, True
            ex.tcp = lambda: (np.array([1.0, 0.0, 1.0]), np.eye(3))
            out = StageRunner(ex).execute([{"kind": "gripper", "command": "close", "grip_guard": {"drop_below_m": used}}])
            stage = out["stages"][0]
            self.assertEqual(stage["armed_thresholds"]["drop_below_m"], used)
            if line:
                self.assertEqual(stage["safety_overrides"], [dict(field="grip_guard.drop_below_m",
                    default=round(grip_drop_width(0.03), 4), used=used, effect=SAFETY_EFFECTS["drop_below_m"])])
            else:
                self.assertNotIn("safety_overrides", stage)

    def test_overrides_compare_with_the_close_and_survive_a_lost_or_empty_grasp(self):
        # Empty close (finger pads touch): nothing armed, so the line has no default but still reports the weakening.
        ex = _scripted_executor([0.078, 0.03, 0.01, 0.004] + [0.004] * 10)
        ex.gripper_cmd, ex.carry_grip_shift_stop = -1.0, True
        ex.tcp = lambda: (np.array([1.0, 0.0, 1.0]), np.eye(3))
        out = StageRunner(ex).execute([{"kind": "gripper", "command": "close", "grip_guard": {"drop_below_m": 0.002}}])
        self.assertEqual(out["stages"][0]["safety_overrides"], [dict(
            field="grip_guard.drop_below_m", default=None, used=0.002, reason="no_grasp_armed", lowest_default_m=0.007,
            effect=SAFETY_EFFECTS["drop_below_m"])])
        # The default comes from the width the close armed, not from a width re-recorded later in the stage.
        ex = _scripted_executor([0.078] + [0.03] * 12)
        ex.gripper_cmd, ex.carry_grip_shift_stop = -1.0, True
        ex.tcp = lambda: (np.array([1.0, 0.0, 1.0]), np.eye(3))
        runner = StageRunner(ex)
        real_gripper = ex.gripper

        def close_then_rerecord(*a, **k):
            result = real_gripper(*a, **k)
            ex._arm(0.012)  # e.g. rerecord_grasp after a lift, or a grip_shift narrowing
            return result
        ex.gripper = close_then_rerecord
        out = runner.execute([{"kind": "gripper", "command": "close", "grip_guard": {"drop_below_m": 0.009}}])
        self.assertEqual(out["stages"][0]["safety_overrides"][0]["default"], round(grip_drop_width(0.03), 4))

    def test_shift_warn_zero_and_more_drop_steps_are_reported_and_the_stop_says_it_cannot_fire(self):
        ex, _ = point_arm(SLIPPING, stop=True)
        ex.gripper_cmd = -1.0
        readings = [0.078] + [GRASP] * 12
        ex.gripper_width = lambda: readings[0]
        ex.step = lambda *a, **k: readings.pop(0) if len(readings) > 1 else None
        out = StageRunner(ex).execute([
            {"kind": "gripper", "command": "close", "grip_guard": {"shift_warn_m": 0, "drop_consecutive_steps": 6}},
            {"kind": "wait", "steps": 1}])
        lines = out["stages"][0]["safety_overrides"]
        self.assertEqual(lines, [
            dict(field="grip_guard.shift_warn_m", default=0.003, used=0, effect=SAFETY_EFFECTS["shift_warn_m"]),
            dict(field="grip_guard.drop_consecutive_steps", default=3, used=6,
                 effect=SAFETY_EFFECTS["drop_consecutive_steps"])])
        stop = StageRunner(ex)._arm_grip_shift_stop({"kind": "move_relative", "delta_m": [0.1, 0, 0]})
        self.assertEqual(stop["grip_shift_stop"], dict(armed=False, not_armed="grasp_shift_warn_m_zero",
                                                       effective_shift_warn_m=0.0))
        self.assertIsNone(ex.shift_stop)
        # Stricter values are not overrides.
        ex = _scripted_executor([0.078] + [0.03] * 12)
        ex.gripper_cmd, ex.carry_grip_shift_stop = -1.0, True
        ex.tcp = lambda: (np.array([1.0, 0.0, 1.0]), np.eye(3))
        out = StageRunner(ex).execute([{"kind": "gripper", "command": "close",
                                        "grip_guard": {"shift_warn_m": 0.002, "drop_consecutive_steps": 2}}])
        self.assertNotIn("safety_overrides", out["stages"][0])

    def test_validation(self):
        validate([{"kind": "base", "xy": [1, 1], "on_grip_shift": "stop", "grip_shift_stop_after": 1}])
        for bad in ({"on_grip_shift": "halt"}, {"grip_shift_stop_after": 0}, {"grip_shift_stop_after": 21},
                    {"grip_shift_stop_after": 2.0}, {"on_grip_shift": "continue", "grip_shift_stop_after": 2}):
            with self.assertRaisesRegex(ValueError, "invalid_stage_field"):
                validate([dict({"kind": "move_relative", "delta_m": [0, 0, 0.1]}, **bad)])
        # A field on a kind it does not act on is ignored like every other optional field.
        ex = _FakeExecutor()
        ex.carry_grip_shift_stop = True
        out = StageRunner(ex).execute([{"kind": "gripper", "command": "open", "on_grip_shift": "stop"}])
        self.assertEqual(out["ignored_fields"][0]["field"], "on_grip_shift")


class SwitchOffTests(unittest.TestCase):
    def test_fields_are_rejected_while_off(self):
        grip_shift_stop_fields([{"kind": "move_relative", "delta_m": [0, 0, 0.1]}], False)
        for stage in ({"kind": "base", "xy": [1, 1], "on_grip_shift": "stop"},
                      {"kind": "wait", "grip_shift_stop_after": 2}):
            with self.assertRaisesRegex(ValueError, "^carry_grip_shift_stop_not_enabled$"):
                StageRunner(_FakeExecutor()).execute([stage])
            with self.assertRaisesRegex(ValueError, "^carry_grip_shift_stop_not_enabled$"):
                StageRunner(_FakeExecutor()).preview([stage])

    def test_off_receipts_equal_the_2ce399f_fixture_and_on_only_adds_its_keys(self):
        fixture = json.loads(FIXTURE.read_text())["receipts"]
        self.assertEqual(stage_scenario(), fixture)
        on = stage_scenario(lambda ex: setattr(ex, "carry_grip_shift_stop", True))
        added = set()
        for stage in on["execute"]["stages"]:
            for key in ("grip_shift_stop", "safety_overrides"):
                if stage.pop(key, None) is not None:
                    added.add(key)
            params = stage.get("effective_params", {})
            for key in ("on_grip_shift", "grip_shift_stop_after"):
                if params.pop(key, None) is not None:
                    added.add(key)
            if "effective_params" in stage and not params:
                del stage["effective_params"]
        self.assertEqual(on, fixture)
        self.assertEqual(added, {"grip_shift_stop", "on_grip_shift", "grip_shift_stop_after"})

    def test_off_moves_ignore_shift_stop_entirely(self):
        ex, _ = point_arm(SLIPPING, stop=False)
        out = StageRunner(ex).execute([{"kind": "move_relative", "delta_m": [0.3, 0.0, 0.0]}])
        stage = out["stages"][0]
        self.assertEqual(out["status"], "completed")
        for key in ("grip_shift_stop", "safety_overrides", "grip_slipping"):
            self.assertNotIn(key, stage)
        self.assertEqual(set(stage["effective_params"]), {"backoff_m"})


if __name__ == "__main__":
    unittest.main()
