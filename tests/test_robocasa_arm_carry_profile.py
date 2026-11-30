"""Carry speed profile of the native stage executor (v1 features.arm_carry_profile, off in the parity condition):
object-carrying arm stages track a trapezoidal Cartesian speed profile from rest.

CPU only: the real MotionExecutor.move over the point-mass arm of test_robocasa_grip_shift_stop (no MuJoCo). Switched
off, nothing changes: the stage receipts equal the recorded fixture.
"""
import json
import math
import unittest
from unittest import mock

import numpy as np

from auriga.robot.backends.robocasa.motion import (ARM_CARRY_ACCEL_MPS2, ARM_CARRY_BUDGET_FACTOR, ARM_CARRY_BUDGET_SLACK_STEPS,
                                      ARM_CARRY_DESCENT_SPEED_MPS, ARM_CARRY_MIN_TRAVEL_M, ARM_CARRY_SPEED_MPS,
                                      ARM_STALL_WINDOWS, carry_profile, carry_step_budget,
                                      GRIP_SLIP_HOLD_STEPS, grip_drop_width)
from auriga.robot.backends.robocasa.stages import (ARM_PROFILE_FIELDS, StageRunner, arm_carry_profile_fields, arm_profile_settings,
                                      validate)
from test_robocasa_stages import _FakeExecutor
from test_robocasa_clearance import FIXTURE, stage_scenario
from test_robocasa_grip_shift_stop import GRASP, SLIPPING, STEP_M, point_arm

DT = 0.05
HELD = [GRASP] * 2000
# Point-mass speed limit is STEP_M / DT = 0.1 m/s: profiles under it are tracked exactly.
SLOW = dict(speed_mps=0.06, accel_mps2=0.15)


def speeds(path):
    return np.diff(np.concatenate([[0.0], path])) / DT


def displacements(state):
    """Per-step grip-site displacement of the point arm (m) from the recorded arm commands."""
    out = []
    for step in state["steps"]:
        if step.get("arm") is not None:
            out.append(float(np.linalg.norm(np.asarray(step["arm"][:3]) * STEP_M)))
    return out


def carrying_arm(widths=HELD, profile=True, stop=False):
    ex, state = point_arm(widths, stop=stop)
    ex.arm_carry_profile = profile
    return ex, state


class ProfileShapeTests(unittest.TestCase):
    def test_reference_ramps_from_rest_never_exceeds_the_cap_and_brakes_to_the_target(self):
        for length, speed, accel in ((0.3, 0.10, 0.15), (0.6, 0.20, 1.0), (0.02, 0.10, 0.15), (0.3, 0.05, 0.05)):
            path = carry_profile(length, speed, accel, DT)
            v = speeds(path)
            self.assertAlmostEqual(path[-1], length, places=12)
            self.assertTrue(all(b >= a for a, b in zip(path, path[1:])))
            self.assertLessEqual(max(v), speed + 1e-9)                               # speed cap
            self.assertAlmostEqual(v[0], min(accel * DT, speed), places=12)          # from rest
            dv = np.diff(np.concatenate([[0.0], v, [0.0]]))                          # stops at the end too
            self.assertLessEqual(max(dv), accel * DT + 1e-9)                         # acceleration limit
            self.assertLessEqual(-min(dv), 2 * accel * DT + 1e-9)                    # braking (discrete sqrt brake)
            self.assertLessEqual(v[-1], 2 * accel * DT + 1e-9)                       # ramped down, not cut off
        self.assertEqual(carry_profile(0.0, 0.1, 0.15, DT), [])

    def test_long_profile_cruises_at_the_cap_and_short_one_is_triangular(self):
        v = speeds(carry_profile(0.3, 0.10, 0.15, DT))
        self.assertGreater(sum(abs(x - 0.10) < 1e-9 for x in v), 20)
        v = speeds(carry_profile(0.01, 0.10, 0.15, DT))
        self.assertLess(max(v), 0.10 - 0.04)

    def test_step_budget_is_never_below_the_default(self):
        self.assertEqual(carry_step_budget(300, 50), 300)
        self.assertEqual(carry_step_budget(300, 400), int(math.ceil(ARM_CARRY_BUDGET_FACTOR * 400)) +
                         ARM_CARRY_BUDGET_SLACK_STEPS)


class ExecutorProfileTests(unittest.TestCase):
    def test_profiled_move_tracks_the_reference_from_rest_under_the_cap(self):
        ex, state = carrying_arm()
        out = ex.move([1.3, 0.0, 1.0], np.eye(3), profile=SLOW)
        self.assertTrue(out["ok"])
        carry = out["carry_profile"]
        planned = carry_profile(0.3, SLOW["speed_mps"], SLOW["accel_mps2"], DT)
        self.assertEqual((carry["applied"], carry["planned_steps"], carry["path_kind"]), (True, len(planned), "cartesian"))
        self.assertEqual((carry["speed_mps"], carry["accel_mps2"], carry["lead_cap_m"]), (0.06, 0.15, 0.03))
        self.assertEqual(carry["reference_steps"], len(planned))
        moved = displacements(state)
        self.assertAlmostEqual(moved[0], SLOW["accel_mps2"] * DT * DT, places=9)       # starts from rest
        self.assertLessEqual(max(moved), SLOW["speed_mps"] * DT + 1e-9)                 # never above the cap
        self.assertLessEqual(carry["peak_speed_mps"], SLOW["speed_mps"] + 1e-4)          # measured, echoed
        self.assertFalse(carry["step_budget"]["extended"])

    def test_free_move_takes_the_full_lead_from_the_first_step(self):
        ex, state = carrying_arm()
        out = ex.move([1.3, 0.0, 1.0], np.eye(3))
        self.assertNotIn("carry_profile", out)
        self.assertAlmostEqual(displacements(state)[0], STEP_M)

    def test_slow_profile_extends_the_step_budget_and_says_so(self):
        ex, _ = carrying_arm()
        out = ex.move([1.6, 0.0, 1.0], np.eye(3), profile=dict(speed_mps=0.02, accel_mps2=0.15))
        budget = out["carry_profile"]["step_budget"]
        self.assertTrue(out["ok"])
        self.assertGreater(out["carry_profile"]["planned_steps"], 300)
        self.assertEqual(budget["default_max_steps"], 300)
        self.assertEqual(budget["effective_max_steps"], carry_step_budget(300, out["carry_profile"]["planned_steps"]))
        self.assertTrue(budget["extended"])
        self.assertGreater(out["steps"], 300)

    def test_short_translation_is_not_profiled_and_says_why(self):
        ex, _ = carrying_arm()
        out = ex.move([1.0 + ARM_CARRY_MIN_TRAVEL_M / 2, 0.0, 1.0], np.eye(3), profile=SLOW)
        self.assertEqual(out["carry_profile"], dict(applied=False, skipped="short_translation",
                                                    path_length_m=round(ARM_CARRY_MIN_TRAVEL_M / 2, 4),
                                                    min_travel_m=ARM_CARRY_MIN_TRAVEL_M))

    def test_blocked_profiled_move_stops_on_the_stall_guard(self):
        ex, state = carrying_arm()
        real_step = ex.step
        ex.step = lambda arm=None, **kw: real_step(arm=None if arm is None else np.zeros(6), **kw)  # never moves
        out = ex.move([1.3, 0.0, 1.0], np.eye(3), profile=SLOW)
        self.assertEqual((out["ok"], out["reason"]), (False, "blocked_or_stalled"))
        self.assertEqual(out["stall_guard"]["window_steps"], ARM_STALL_WINDOWS["move"])
        self.assertLess(out["steps"], ARM_STALL_WINDOWS["move"] + 10)
        self.assertLess(out["carry_profile"]["reference_steps"], out["carry_profile"]["planned_steps"])

    def test_joint_path_reference_is_parametrised_by_grip_site_arc_length(self):
        ex, _ = carrying_arm()
        radius = 0.4
        ex.kin = mock.Mock(pose=lambda q: (np.array([radius * math.cos(q[0]), radius * math.sin(q[0]), 1.0]),
                                           np.eye(3)))
        q0, q1 = np.zeros(7), np.array([1.0, 0, 0, 0, 0, 0, 0])
        start, target = ex.kin.pose(q0)[0], ex.kin.pose(q1)[0]
        receipt, reference = ex._carry_reference(SLOW, q0, q1, start, np.eye(3), target, None, "joint", 300, 0.03)
        self.assertAlmostEqual(receipt["path_length_m"], radius * 1.0, places=3)        # arc, not the chord
        points = [reference["pose"](s)[0] for s in reference["s"]]
        step = np.linalg.norm(np.diff(np.vstack([start, points]), axis=0), axis=1) / DT
        self.assertLessEqual(max(step), SLOW["speed_mps"] + 1e-3)
        self.assertTrue(np.allclose(points[-1], target, atol=1e-6))
        self.assertIsNotNone(reference["pose"](0.1)[2])                                  # null-space configuration


class StageProfileTests(unittest.TestCase):
    def run_stage(self, stage, armed=True, profile=True, widths=HELD, stop=False):
        ex, state = carrying_arm(widths, profile=profile, stop=stop)
        if not armed:
            ex._disarm()
        return StageRunner(ex).execute([stage]), ex, state

    def test_auto_carries_while_an_object_grasp_is_held(self):
        out, _, state = self.run_stage({"kind": "move_relative", "delta_m": [0.3, 0.0, 0.0]})
        stage = out["stages"][0]
        self.assertEqual(stage["effective_motion_profile"], dict(mode="carry", reason="object_grasp_held"))
        self.assertEqual({k: stage["effective_params"][k] for k in ("motion_profile", "carry_speed_mps", "carry_accel_mps2")},
                         dict(motion_profile="auto", carry_speed_mps=ARM_CARRY_SPEED_MPS,
                              carry_accel_mps2=ARM_CARRY_ACCEL_MPS2))
        self.assertTrue(stage["carry_profile"]["applied"])
        self.assertAlmostEqual(displacements(state)[0], ARM_CARRY_ACCEL_MPS2 * DT * DT, places=9)

    def test_auto_without_a_grasp_and_free_with_one_do_not_profile(self):
        for stage, armed, reason in (({"kind": "line", "direction": [1, 0, 0], "distance_m": 0.2}, False, "no_object_grasp"),
                                     ({"kind": "move_relative", "delta_m": [0.3, 0, 0], "motion_profile": "free"}, True,
                                      "requested")):
            out, _, state = self.run_stage(stage, armed=armed)
            row = out["stages"][0]
            self.assertEqual(row["effective_motion_profile"], dict(mode="free", reason=reason))
            self.assertNotIn("carry_profile", row)
            if stage.get("motion_profile") == "free":
                self.assertEqual(row["effective_params"]["motion_profile"], "free")
                self.assertNotIn("carry_speed_mps", row["effective_params"])
        out, _, _ = self.run_stage({"kind": "move_relative", "delta_m": [0.3, 0, 0], "motion_profile": "carry",
                                    "carry_speed_mps": 0.05, "carry_accel_mps2": 0.3}, armed=False)
        row = out["stages"][0]
        self.assertEqual(row["effective_motion_profile"], dict(mode="carry", reason="requested"))
        self.assertEqual((row["carry_profile"]["speed_mps"], row["carry_profile"]["accel_mps2"]), (0.05, 0.3))

    def test_free_on_equals_off_except_for_the_echo(self):
        off, _, off_state = self.run_stage({"kind": "move_relative", "delta_m": [0.3, 0, 0]}, profile=False)
        on, _, on_state = self.run_stage({"kind": "move_relative", "delta_m": [0.3, 0, 0], "motion_profile": "free"})
        row = on["stages"][0]
        row.pop("effective_motion_profile")
        row["effective_params"].pop("motion_profile")
        self.assertEqual(on, off)
        self.assertEqual(on_state["steps"], off_state["steps"])

    def test_place_profiles_transit_preplace_and_lower_only(self):
        class Recorder(_FakeExecutor):
            arm_carry_profile = True

            def move(self, position, rotation=None, **kw):
                self.profiles.append(kw.get("profile"))
                return super().move(position, rotation, **kw)
        ex = Recorder(moves=[dict(ok=True), dict(ok=True), dict(ok=False, reason="stopped_by_resistance")])
        ex.profiles, ex.grasp_width = [], 0.04
        out = StageRunner(ex).execute([{"kind": "place", "position_m": [1.1, 0.0, 0.9], "transit": "explicit",
                                        "via_m": [[1.0, 0.0, 1.1]], "carry_descent_speed_mps": 0.03}])
        stage = out["stages"][0]
        self.assertEqual([s["step"] for s in stage["steps"]], ["via", "preplace", "lower", "release", "retreat"])
        transit = dict(speed_mps=ARM_CARRY_SPEED_MPS, accel_mps2=ARM_CARRY_ACCEL_MPS2)
        self.assertEqual(ex.profiles, [transit, transit, dict(speed_mps=0.03, accel_mps2=ARM_CARRY_ACCEL_MPS2), None])
        self.assertEqual(stage["effective_params"]["carry_descent_speed_mps"], 0.03)
        self.assertEqual(stage["effective_motion_profile"], dict(mode="carry", reason="object_grasp_held"))
        params, _ = arm_profile_settings({"kind": "place"}, True)
        self.assertEqual(params["carry_descent_speed_mps"], ARM_CARRY_DESCENT_SPEED_MPS)

    def test_preview_echoes_the_predicted_profile(self):
        from test_robocasa_stages import _PreviewKinematics
        ex = _FakeExecutor(holding=True)
        ex.kin, ex.arm_carry_profile, ex.grasp_width = _PreviewKinematics(), True, 0.04
        out = StageRunner(ex).preview([{"kind": "move_relative", "delta_m": [0, 0, 0.05]},
                                       {"kind": "place", "position_m": [1.1, 0.0, 0.9]},
                                       {"kind": "move_relative", "delta_m": [0, 0, 0.05]}])
        self.assertEqual([row.get("effective_motion_profile") for row in out["stages"]],
                         [dict(mode="carry", reason="object_grasp_held", predicted=True),
                          dict(mode="carry", reason="object_grasp_held", predicted=True),
                          dict(mode="free", reason="no_object_grasp", predicted=True)])


class ContactReferenceTests(unittest.TestCase):
    # The fingers crept 2.8 mm below the armed grasp width before the lower (under shift_warn_m: never re-recorded) and
    # keep creeping during it (as measured natively with a held cucumber, ~0.07 mm per control step).
    CREPT = GRASP - 0.0028
    CREEPING = [CREPT] + [GRASP - 0.0032] * 400

    def lower(self, widths, profile):
        ex, state = carrying_arm(widths)
        p = state["p"].copy()
        kw = dict(profile=dict(speed_mps=0.05, accel_mps2=ARM_CARRY_ACCEL_MPS2)) if profile else {}
        return ex.move(p + np.array([0.0, 0.0, -0.08]), np.eye(3), step_m=0.015, expect_contact=True,
                       narrowing_is_contact=True, **kw), ex

    def test_creep_before_a_profiled_lower_is_not_contact_and_the_reference_is_echoed(self):
        out, ex = self.lower(self.CREEPING, True)
        self.assertTrue(out["ok"])
        self.assertNotIn("contact", out)
        self.assertEqual(out["carry_profile"]["contact_reference"],
                         dict(finger_opening_m=round(self.CREPT, 4), grasp_width_m=GRASP, narrowing_m=0.003))
        self.assertEqual(len(ex.grip_shifts), 1)                      # the creep past shift_warn_m is a grip_shift

    def test_unprofiled_lower_keeps_the_armed_width_reference(self):
        out, _ = self.lower(self.CREEPING, False)
        self.assertEqual((out["reason"], out["contact"], out["steps"]), ("stopped_by_resistance", "finger_narrowing", 1))

    def test_narrowing_from_the_start_width_is_still_contact(self):
        out, _ = self.lower([self.CREPT] * 10 + [self.CREPT - 0.0035] * 400, True)
        self.assertEqual((out["reason"], out["contact"]), ("stopped_by_resistance", "finger_narrowing"))
        self.assertLess(out["steps"], 15)


class DropLabelTests(unittest.TestCase):
    # Two grip_shift warnings, then the fingers close past the drop width while the stop holds.
    DROPPED = [GRASP] * 4 + [0.046] * 3 + [0.042] + [0.02] * 300

    def run_stage(self, widths, profile):
        ex, _ = carrying_arm(widths, profile=profile, stop=True)
        return StageRunner(ex).execute([{"kind": "move_relative", "delta_m": [0.3, 0.0, 0.0]}]), ex

    def test_stop_with_the_fingers_below_the_drop_width_reports_the_drop(self):
        out, ex = self.run_stage(self.DROPPED, True)
        stage = out["stages"][0]
        drop = round(grip_drop_width(GRASP), 4)
        self.assertEqual((stage["reason"], stage["grip_loss"]), ("grip_lost_during_move_relative", "object_dropped"))
        self.assertEqual(stage["drop_at_grip_shift_stop"], dict(detected_by="grip_shift_stop", measured_after="stop_hold",
                                                                hold_steps=GRIP_SLIP_HOLD_STEPS, finger_opening_m=0.02,
                                                                drop_below_m=drop))
        self.assertEqual(stage["grip_slipping"]["finger_opening_m"], 0.02)
        self.assertIsNone(ex.grasp_width)                                             # disarmed like a detected drop

    def test_switch_off_keeps_grip_slipping_and_a_held_object_stays_slipping(self):
        out, ex = self.run_stage(self.DROPPED, False)
        self.assertEqual(out["stages"][0]["reason"], "grip_slipping")
        self.assertNotIn("drop_at_grip_shift_stop", out["stages"][0])
        self.assertIsNotNone(ex.grasp_width)
        out, ex = self.run_stage(SLIPPING, True)
        self.assertEqual(out["stages"][0]["reason"], "grip_slipping")                 # 0.042 > drop width: held
        self.assertIsNotNone(ex.grasp_width)


class ValidationTests(unittest.TestCase):
    def test_ranges_and_free_conflicts(self):
        validate([{"kind": "move", "position_m": [1, 0, 1], "motion_profile": "carry", "carry_speed_mps": 0.2,
                   "carry_accel_mps2": 0.05},
                  {"kind": "place", "position_m": [1, 0, 1], "carry_descent_speed_mps": 0.01}])
        for bad in ({"motion_profile": "slow"}, {"carry_speed_mps": 0.01}, {"carry_speed_mps": 0.3},
                    {"carry_accel_mps2": 0.0}, {"carry_accel_mps2": 2.0}, {"carry_speed_mps": True},
                    {"motion_profile": "free", "carry_speed_mps": 0.05}):
            with self.assertRaisesRegex(ValueError, "invalid_stage_field"):
                validate([dict({"kind": "move_relative", "delta_m": [0, 0, 0.1]}, **bad)])
        with self.assertRaisesRegex(ValueError, "invalid_stage_field"):
            validate([{"kind": "place", "position_m": [1, 0, 1], "carry_descent_speed_mps": 0.5}])

    def test_inapplicable_kinds_are_ignored_and_off_rejects(self):
        ex = _FakeExecutor()
        ex.arm_carry_profile = True
        out = StageRunner(ex).execute([{"kind": "move_relative", "delta_m": [0, 0, 0.1], "carry_descent_speed_mps": 0.03},
                                       {"kind": "grasp", "position_m": [1.1, 0, 0.9], "motion_profile": "carry"}])
        self.assertEqual([(row["stage"], row["field"]) for row in out["ignored_fields"]],
                         [(0, "carry_descent_speed_mps"), (1, "motion_profile")])
        arm_carry_profile_fields([{"kind": "move_relative", "delta_m": [0, 0, 0.1]}], False)
        for field in ARM_PROFILE_FIELDS:
            stage = {"kind": "move_relative", "delta_m": [0, 0, 0.1], field: "auto" if field == "motion_profile" else 0.05}
            for call in (StageRunner(_FakeExecutor()).execute, StageRunner(_FakeExecutor()).preview):
                with self.assertRaisesRegex(ValueError, "^arm_carry_profile_not_enabled$"):
                    call([stage])


class SwitchOffTests(unittest.TestCase):
    def test_off_receipts_equal_the_2ce399f_fixture_and_on_only_adds_its_keys(self):
        fixture = json.loads(FIXTURE.read_text())["receipts"]
        self.assertEqual(stage_scenario(), fixture)
        on = stage_scenario(lambda ex: setattr(ex, "arm_carry_profile", True))
        added = set()
        for name in ("preview", "preflight"):
            for row in on[name]["stages"]:
                if row.pop("effective_motion_profile", None) is not None:
                    added.add("preview:effective_motion_profile")
        for name in ("execute", "unreachable"):
            for stage in on[name]["stages"]:
                for key in ("effective_motion_profile", "carry_profile"):
                    if stage.pop(key, None) is not None:
                        added.add(key)
                params = stage.get("effective_params", {})
                for key in ("motion_profile", "carry_speed_mps", "carry_accel_mps2", "carry_descent_speed_mps"):
                    if params.pop(key, None) is not None:
                        added.add(key)
                if "effective_params" in stage and not params:
                    del stage["effective_params"]
        self.assertEqual(on, fixture)
        self.assertEqual(added, {"preview:effective_motion_profile", "effective_motion_profile", "motion_profile",
                                 "carry_speed_mps", "carry_accel_mps2"})


if __name__ == "__main__":
    unittest.main()
