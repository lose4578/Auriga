"""RoboCasa native stage programs: validation, motion feedback, tolerances and receipts (stages.py, motion.py).

CPU only, ported from the v1 adaptation (Auriga-Robocasa tests/test_robocasa_backend.py): a scripted
MotionExecutor stand-in and the real grip/motion code over scripted finger readings replace MuJoCo. The shared
fakes defined here are imported by the other RoboCasa stage test modules.
"""
import unittest
from unittest import mock


class RoboCasaStageContractTests(unittest.TestCase):
    def test_stage_validation(self):
        from auriga.robot.backends.robocasa.stages import validate
        validate([{"kind": "grasp", "position_m": [1, 2, 0.9]}, {"kind": "base", "delta": {"forward": 0.2}}])
        for bad, code in (([], "stages_must_be_list"), ([{"kind": "fly"}], "unknown_kind"),
                          ([{"kind": "line", "direction": [0, 0, 0], "distance_m": 0.1}], "direction"),
                          ([{"kind": "torso", "height_m": 0.9}], "height_m")):
            with self.assertRaisesRegex(ValueError, code):
                validate(bad)

    def test_approach_frame_axes(self):
        import numpy as np
        from auriga.robot.backends.robocasa.motion import approach_frame, mat_to_quat_xyzw, quat_xyzw_to_mat
        R = approach_frame([0, 0, -1], 30)
        self.assertTrue(np.allclose(R[:, 2], [0, 0, -1], atol=1e-9))
        self.assertTrue(np.allclose(R @ R.T, np.eye(3), atol=1e-9))
        self.assertTrue(np.allclose(quat_xyzw_to_mat(mat_to_quat_xyzw(R)), R, atol=1e-9))
        current = approach_frame([0, 0, -1], 170)
        chosen = approach_frame([0, 0, -1], None, current)
        self.assertLess(abs(np.arccos(np.clip(chosen[:, 0] @ current[:, 0], -1, 1))), 0.1)
        jaw = approach_frame([0, 1, 0], None, None, jaw_axis=[1, 0, 0])
        self.assertTrue(np.allclose(np.abs(jaw[:, 0]), [1, 0, 0], atol=1e-9))
        self.assertTrue(np.allclose(jaw[:, 2], [0, 1, 0], atol=1e-9) and np.isclose(np.linalg.det(jaw), 1.0))

    def test_pixel_targets_and_sweep_stage_validation(self):
        from auriga.robot.backends.robocasa.stages import validate
        validate([{"kind": "grasp", "target_px": {"pixels": [[10, 20], [11, 20]]}},
                  {"kind": "arc", "axis_point_m": [1, 0, 0.9], "axis_dir": [0, 0, 1], "angle_deg": 70},
                  {"kind": "twist", "angle_deg": -60}])
        for bad, code in (([{"kind": "grasp", "position_m": [1, 2, 0.9], "target_px": {"pixels": [[1, 2]]}}], "not_both"),
                          ([{"kind": "grasp", "target_px": {"pixels": []}}], "target_px"),
                          ([{"kind": "arc", "axis_point_m": [1, 0, 0.9], "axis_dir": [0, 0, 1], "angle_deg": 270}], "angle_deg"),
                          ([{"kind": "twist"}], "angle_deg"),
                          ([{"kind": "move", "position_m": [1, 0, 1], "orientation": {"pitch_deg": 90}}], "orientation"),
                          ([{"kind": "grasp", "position_m": [1, 0, 1], "approach": [0, 0, -1], "jaw_axis": [0, 0, 1]}],
                           "jaw_axis_parallel")):
            with self.assertRaisesRegex(ValueError, code):
                validate(bad)

    def test_jaw_only_orientation_keeps_current_approach(self):
        import numpy as np
        from auriga.robot.backends.robocasa.motion import approach_frame
        from auriga.robot.backends.robocasa.stages import orientation, validate
        validate([{"kind": "move", "position_m": [1, 0, 1], "orientation": {"yaw_deg": 90}}])
        current = approach_frame([0, 1, 0], 0)
        R = orientation({"yaw_deg": 90}, current)
        self.assertTrue(np.allclose(R[:, 2], current[:, 2], atol=1e-9))
        R = orientation({"jaw_axis": [0, 0, 1]}, current)
        self.assertTrue(np.allclose(np.abs(R[:, 0]), [0, 0, 1], atol=1e-9) and np.allclose(R[:, 2], [0, 1, 0], atol=1e-9))

    def test_sweep_poses_and_transit_waypoint(self):
        import math
        import numpy as np
        from auriga.robot.backends.robocasa.stages import sweep_poses, via_point
        p0, R0 = np.array([1.0, 0.0, 0.9]), np.eye(3)
        poses = sweep_poses({"kind": "arc", "axis_point_m": [0.5, 0.0, 0.9], "axis_dir": [0, 0, 1], "angle_deg": 90}, p0, R0)
        p_end, R_end, deg = poses[-1]
        self.assertAlmostEqual(deg, 90.0)
        self.assertTrue(np.allclose(p_end, [0.5, 0.5, 0.9], atol=1e-9))
        self.assertTrue(np.allclose(R_end[:, 0], [0, 1, 0], atol=1e-9))
        twist = sweep_poses({"kind": "twist", "angle_deg": -45}, p0, R0)
        self.assertTrue(np.allclose(twist[-1][0], p0) and abs(twist[-1][2] + 45) < 1e-9)
        self.assertTrue(np.allclose(twist[-1][1][:, 2], [0, 0, 1], atol=1e-9))
        via = via_point(np.array([0.6, 0.0, 1.3]), np.array([1.2, 0.4, 0.8]), np.array([0.5, 0.0, 0.75]))
        self.assertAlmostEqual(float(np.linalg.norm(via[:2] - [0.5, 0.0])), 0.45, places=6)
        self.assertAlmostEqual(math.atan2(via[1], via[0] - 0.5), math.atan2(0.4, 0.7), places=6)
        self.assertAlmostEqual(via[2], 1.35)
        self.assertIsNone(via_point(np.array([1.0, 0.0, 0.9]), np.array([1.05, 0.0, 0.9]), np.array([0.5, 0.0, 0.75])))


class _FakeExecutor:
    """Scripted MotionExecutor stand-in: records calls; move results come from ``moves`` in order."""

    def __init__(self, moves=(), holding=True, handle=False, base=None):
        import numpy as np
        self.np, self.moves, self.calls = np, list(moves), []
        self.gripper_cmd, self.grasp_handle, self._holding = (1.0 if holding else -1.0), handle, holding
        self.grip_target, self.guard_override = ("fixture_handle" if handle else "object"), None
        self.grasp_width, self.grip_shifts = None, []
        self.base = base or dict(ok=True, reason=None)
        self.kin = mock.Mock(solve=lambda *a, **k: (np.zeros(7), 0.0, 0.0))

    def tcp(self):
        return self.np.array([1.0, 0.0, 1.0]), self.np.eye(3)

    def mount(self):
        return self.np.array([0.5, 0.0, 0.8])

    def base_pose(self):
        return self.np.zeros(3), 0.0

    def gripper_width(self):
        return 0.03 if self._holding else 0.0

    def holding(self):
        return self._holding

    def move(self, position, rotation=None, **kw):
        self.calls.append(("move", kw.get("expect_contact", False)))
        return dict(self.moves.pop(0)) if self.moves else dict(ok=True, reason=None, travelled_m=0.05)

    def gripper(self, command, **kw):
        self.calls.append(("gripper", command))
        self._holding = command == "close"
        return dict(ok=True, command=command)

    def rerecord_grasp(self):
        return self.gripper_width()

    def armed_thresholds(self):
        return None

    def backoff(self, direction, distance=0.03, **kw):
        self.calls.append(("backoff", distance))
        return dict(ok=True, distance_m=distance, travelled_m=distance)

    def carry_check(self, **kw):
        self.calls.append(("carry_check",))
        return dict(ok=True)

    def tuck(self, **kw):
        self.calls.append(("tuck",))
        return dict(ok=True, travelled_m=0.1)

    def base_goal(self, **kw):
        self.calls.append(("base",))
        return dict(self.base)


class RoboCasaDropGuardTests(unittest.TestCase):
    def test_trapezoid_ramp_limits_speed_and_acceleration(self):
        from auriga.robot.backends.robocasa.motion import ramp_speed
        dt, vmax, amax = 0.05, 0.2, 0.5
        self.assertAlmostEqual(ramp_speed(0.0, 1.0, vmax, amax, dt), amax * dt)
        self.assertEqual(ramp_speed(0.2, 1.0, vmax, amax, dt), vmax)
        self.assertEqual(ramp_speed(0.2, 0.0, vmax, amax, dt), 0.0)
        self.assertAlmostEqual(ramp_speed(0.2, 0.01, vmax, amax, dt), 0.03)  # proportional tail, no goal chatter
        remaining, v, speeds = 0.5, 0.0, []
        for _ in range(400):
            v = ramp_speed(v, remaining, vmax, amax, dt)
            remaining -= v * dt
            speeds.append(v)
            if v == 0.0:
                break
        self.assertLess(remaining, 0.01)
        self.assertLessEqual(max(speeds), vmax)
        rises = [b - a for a, b in zip(speeds, speeds[1:])]
        self.assertLessEqual(max(rises), amax * dt + 1e-9)
        self.assertLessEqual(-min(rises[:-3]), 2 * amax * dt)  # braking stays near amax until the final creep

    def test_base_command_compensates_deadband(self):
        import numpy as np
        from auriga.robot.backends.robocasa.motion import base_command
        self.assertTrue(np.allclose(base_command([0.0, 0.0], [0.0, 0.0]), 0.0))
        cmd = base_command([0.2, -0.2], [0.2, -0.2])
        self.assertTrue(np.allclose(cmd, [0.45, -0.45]))  # stiction deadband: 0.2 m/s needs command 0.45
        self.assertGreater(base_command([0.2], [0.0])[0], cmd[0])  # lagging: push harder
        self.assertEqual(base_command([5.0], [0.0])[0], 1.0)

    def test_grip_loss_is_relative_to_grasp_width(self):
        from auriga.robot.backends.robocasa.motion import grip_lost
        self.assertFalse(grip_lost(0.0, None))          # nothing grasped: unarmed
        self.assertFalse(grip_lost(0.0, 0.003))         # closed empty (press): unarmed
        self.assertFalse(grip_lost(0.023, 0.03))        # 7 mm narrower: a shift, still held
        self.assertTrue(grip_lost(0.014, 0.03))         # below half (and 12 mm narrower): slipped out
        self.assertFalse(grip_lost(0.0075, 0.008))      # thin object: absolute floor 7 mm
        self.assertTrue(grip_lost(0.0065, 0.008))

    def test_explicit_open_during_a_move_disarms_grip_loss(self):
        from auriga.robot.backends.robocasa.motion import MotionExecutor
        ex = MotionExecutor.__new__(MotionExecutor)
        ex.gripper_cmd, ex.gripper_width, ex.grip_target, ex.guard_override = 1.0, lambda: 0.0, "object", None
        ex.drop_count, ex.grip_shifts = 0, []
        ex._arm(0.03)
        self.assertFalse(ex.grip_lost(-1.0))
        self.assertIsNone(ex.grasp_width)
        ex._arm(0.03)
        self.assertEqual([ex.grip_lost() for _ in range(3)], [False, False, True])  # three readings in a row
        self.assertIsNone(ex.grasp_width)               # reported once
        self.assertFalse(ex.grip_lost())

    def test_tuck_point_and_rule(self):
        import numpy as np
        from auriga.robot.backends.robocasa.motion import TUCK_RADIUS_M, tuck_point
        from auriga.robot.backends.robocasa.stages import should_tuck
        point = tuck_point(np.array([1.3, 0.6, 1.1]), np.array([0.5, 0.0, 0.8]))
        self.assertAlmostEqual(float(np.linalg.norm(point[:2] - [0.5, 0.0])), TUCK_RADIUS_M)
        self.assertAlmostEqual(point[2], 1.1)
        self.assertAlmostEqual(float(np.arctan2(point[1], point[0] - 0.5)), float(np.arctan2(0.6, 0.8)))
        self.assertIsNone(tuck_point(np.array([0.8, 0.0, 1.1]), np.array([0.5, 0.0, 0.8])))
        self.assertTrue(should_tuck({}, True, False, 0.0))
        self.assertTrue(should_tuck({}, False, False, 0.5))
        self.assertFalse(should_tuck({}, False, False, 0.2))
        self.assertFalse(should_tuck({"tuck": False}, True, False, 1.0))
        self.assertFalse(should_tuck({}, True, True, 1.0))  # handle grasp: never yank the fixture

    def test_place_releases_only_on_support_contact(self):
        from auriga.robot.backends.robocasa.stages import StageRunner, validate
        place = {"kind": "place", "position_m": [1.0, 0.0, 0.95], "direct": True}
        contact = dict(ok=False, reason="stopped_by_resistance", travelled_m=0.02)
        air = dict(ok=True, reason=None, travelled_m=0.05)
        ex = _FakeExecutor(moves=[air, air, air])                     # preplace, lower and probe touch nothing
        out = StageRunner(ex).execute([place])
        self.assertEqual(out["stages"][0]["reason"], "no_support_contact")
        self.assertNotIn(("gripper", "open"), ex.calls)
        ex = _FakeExecutor(moves=[air, air, contact])                 # the probe finds the surface
        self.assertEqual(StageRunner(ex).execute([place])["status"], "completed")
        self.assertIn(("gripper", "open"), ex.calls)
        ex = _FakeExecutor(moves=[air, contact])                      # lower stopped on contact: no probe
        StageRunner(ex).execute([place])
        self.assertEqual(sum(1 for c in ex.calls if c[0] == "move"), 3)
        ex = _FakeExecutor(moves=[air, air])
        self.assertEqual(StageRunner(ex).execute([dict(place, release_without_contact=True)])["status"], "completed")
        with self.assertRaisesRegex(ValueError, "release_without_contact"):
            validate([dict(place, release_without_contact="yes")])

    def test_place_probe_goes_down_for_a_horizontal_approach(self):
        from auriga.robot.backends.robocasa.stages import StageRunner
        ex, targets = _FakeExecutor(moves=[dict(ok=True, reason=None, travelled_m=0.05)] * 2), []
        move = ex.move
        ex.move = lambda position, rotation=None, **kw: targets.append(list(position)) or move(position, rotation, **kw)
        StageRunner(ex).execute([{"kind": "place", "position_m": [1.0, 0.0, 0.95], "approach": [1, 0, 0], "direct": True}])
        self.assertEqual(targets[2], [1.0, 0.0, 0.95])  # probe from the measured grip site straight down onto a shelf

    def test_grip_loss_reasons_and_base_tuck(self):
        from auriga.robot.backends.robocasa.stages import StageRunner
        lost = dict(ok=False, reason="grip_lost", steps=5)
        ex = _FakeExecutor(base=lost)
        stage = StageRunner(ex).execute([{"kind": "base", "delta": {"forward": 0.4}}])["stages"][0]
        self.assertEqual((stage["reason"], stage["grip_loss"]), ("grip_lost_during_base", "object_dropped"))
        self.assertEqual(ex.calls[:2], [("tuck",), ("base",)])
        ex = _FakeExecutor(base=lost, handle=True)
        stage = StageRunner(ex).execute([{"kind": "base", "delta": {"forward": -0.2}}])["stages"][0]
        self.assertEqual(stage["grip_loss"], "handle_slipped")
        self.assertNotIn(("tuck",), ex.calls)
        ex = _FakeExecutor(moves=[lost])
        stage = StageRunner(ex).execute([{"kind": "line", "direction": [0, -1, 0], "distance_m": 0.2}])["stages"][0]
        self.assertEqual((stage["ok"], stage["reason"]), (False, "grip_lost_during_line"))


def _scripted_executor(widths, grasp_width=None, handle=False):
    """Real MotionExecutor grip logic over a scripted finger-opening sequence (one reading per step)."""
    from auriga.robot.backends.robocasa.motion import MotionExecutor
    ex = MotionExecutor.__new__(MotionExecutor)
    readings = list(widths)
    from auriga.robot.backends.robocasa.motion import grip_guard_defaults
    ex.gripper_cmd, ex.grip_target, ex.guard_override = 1.0, ("fixture_handle" if handle else "object"), None
    ex.grasp_width, ex.guard = None, grip_guard_defaults(ex.grip_target)
    ex.drop_count, ex.grip_shifts, ex.check_cancelled = 0, [], None
    if grasp_width is not None:
        ex._arm(grasp_width)
    ex.gripper_width = lambda: readings[0]
    ex.step = lambda *a, **k: readings.pop(0) if len(readings) > 1 else None
    return ex


class _PreviewKinematics:
    """Scratch kinematics stand-in: records body poses and IK targets; fk() reflects the last body pose."""

    def __init__(self):
        import numpy as np
        self.np, self.bodies, self.targets, self.body = np, [], [], None

    def solve(self, position, rotation=None, q_seed=None, **kw):
        self.targets.append(self.np.round(self.np.asarray(position, float), 4).tolist())
        return self.np.zeros(7), 0.0, 0.0

    def set_body(self, xy=None, yaw=None, torso=None):
        self.body = dict(xy=list(xy), yaw=yaw, torso=torso)
        self.bodies.append(self.body)

    def clear_body(self):
        self.body = None

    def fk(self, q=None):
        x, y = self.body["xy"] if self.body else (0.0, 0.0)
        z = 0.8 + (self.body["torso"] or 0.0 if self.body else 0.0)
        return self.np.array([x + 0.5, y, z + 0.2]), self.np.eye(3), self.np.array([x, y, z])


class RoboCasaMotionFeedbackTests(unittest.TestCase):
    def test_grip_decision_on_logged_pairs(self):
        from auriga.robot.backends.robocasa.motion import close_is_empty, grip_lost, grip_state, gripper_settled
        self.assertEqual(grip_state(0.043, 0.050), "shift")
        self.assertFalse(grip_lost(0.043, 0.050))
        self.assertEqual(grip_state(0.049, 0.050), "ok")
        self.assertEqual(grip_state(0.003, 0.050), "drop")
        self.assertEqual(grip_state(0.009, 0.0222), "drop")
        self.assertEqual(grip_state(0.0099, 0.0305, handle=True), "ok")   # knob twist narrows the jaws
        self.assertEqual(grip_state(0.006, 0.0305, handle=True), "drop")  # near-full closure: slipped off
        closing = [0.03, 0.02, 0.012, 0.006]
        self.assertFalse(gripper_settled(closing))
        closing += [0.0035, 0.0025, 0.0024, 0.0024, 0.0024]
        self.assertTrue(gripper_settled(closing))
        self.assertTrue(close_is_empty(closing[-1]))
        self.assertFalse(close_is_empty(0.0222))

    def test_close_settles_before_recording_and_reports_empty(self):
        ex = _scripted_executor([0.078, 0.05, 0.03, 0.02, 0.012, 0.006, 0.0035, 0.0025, 0.0024, 0.0024, 0.0024, 0.0024])
        ex.gripper_cmd = -1.0
        out = ex.gripper("close")
        self.assertTrue(out["empty_grasp"])
        self.assertFalse(out["holding_likely"])
        self.assertIsNone(ex.grasp_width)
        ex = _scripted_executor([0.078, 0.05, 0.03, 0.0225, 0.0222, 0.0222, 0.0222, 0.0222, 0.0222])
        out = ex.gripper("close", grip_target="fixture_handle")
        self.assertNotIn("empty_grasp", out)
        self.assertEqual((round(ex.grasp_width, 4), ex.grasp_handle), (0.0222, True))
        self.assertLessEqual(out["gripper_steps"], 8)

    def test_shift_rerecords_and_drop_needs_consecutive_readings(self):
        ex = _scripted_executor([0.043, 0.043, 0.02, 0.043, 0.02, 0.02, 0.02], grasp_width=0.050)
        events = []
        for _ in range(7):
            events.append(ex.grip_event())
            ex.step()
        self.assertEqual(events, [None] * 6 + ["lost"])
        self.assertEqual(ex.grip_shifts, [dict(grasp_width_m=0.05, finger_opening_m=0.043)])
        self.assertIsNone(ex.grasp_width)                         # reported once, then disarmed
        ex = _scripted_executor([0.040], grasp_width=0.050)
        self.assertEqual(ex.grip_event(contact=True), "contact")   # place lower/probe: narrowing is support contact
        self.assertEqual(ex.grasp_width, 0.050)
        ex = _scripted_executor([0.003, 0.003, 0.003], grasp_width=0.050)
        events = []
        for _ in range(3):                                         # closed to nothing while lowering: a drop
            events.append(ex.grip_event(contact=True))
            ex.step()
        self.assertEqual(events, [None, None, "lost"])

    def test_place_lower_and_probe_treat_narrowing_as_contact(self):
        import numpy as np
        from auriga.robot.backends.robocasa.stages import StageRunner, expand
        steps = expand({"kind": "place", "position_m": [1.0, 0.0, 0.95]}, np.eye(3))
        self.assertTrue(dict((label, kw) for label, _, kw in steps)["lower"]["narrowing_is_contact"])
        place = {"kind": "place", "position_m": [1.0, 0.0, 0.95], "direct": True}
        air = dict(ok=True, reason=None, travelled_m=0.05)
        pinched = dict(ok=False, reason="stopped_by_resistance", contact="finger_narrowing", travelled_m=0.02)
        ex = _FakeExecutor(moves=[air, pinched])
        self.assertEqual(StageRunner(ex).execute([place])["status"], "completed")
        self.assertIn(("gripper", "open"), ex.calls)
        ex = _FakeExecutor(moves=[air, air, dict(ok=False, reason="target_unreachable", steps=0)])
        out = StageRunner(ex).execute([place])
        self.assertEqual(out["stages"][0]["reason"], "probe_target_unreachable")
        self.assertNotIn(("gripper", "open"), ex.calls)

    def test_carry_check_and_short_moves(self):
        from auriga.robot.backends.robocasa.stages import StageRunner, should_tuck
        ex = _FakeExecutor()
        ex.grasp_width = 0.05
        ex.carry_check = lambda **kw: dict(ok=False, grip_shifted=False, grip_lost=True)
        stage = StageRunner(ex).execute([{"kind": "base", "delta": {"forward": 0.4}}])["stages"][0]
        self.assertEqual((stage["ok"], stage["reason"]), (False, "insecure_grasp_for_carry"))
        self.assertNotIn(("base",), ex.calls)
        ex = _FakeExecutor()
        ex.grasp_width = 0.05
        stage = StageRunner(ex).execute([{"kind": "base", "delta": {"forward": 0.2}}])["stages"][0]
        self.assertEqual(ex.calls, [("carry_check",), ("base",)])  # under 0.3 m: no tuck
        self.assertEqual(stage["carry_check"], dict(ok=True))
        self.assertFalse(should_tuck({}, True, False, 0.0, 0.2))
        self.assertTrue(should_tuck({}, True, False, 0.0, 0.4))
        self.assertTrue(should_tuck({}, False, False, 0.5, 0.1))
        ex = _FakeExecutor(handle=True)
        ex.grasp_width = 0.02
        StageRunner(ex).execute([{"kind": "base", "delta": {"forward": -0.2}}])
        self.assertEqual(ex.calls, [("base",)])                  # handle grasp: no carry check, no tuck

    def test_carry_check_lifts_holds_and_reads_grip(self):
        ex = _scripted_executor([0.05] * 12 + [0.045] * 3, grasp_width=0.05)
        import numpy as np
        moves = []
        ex.tcp = lambda: (np.array([1.0, 0.0, 1.0]), np.eye(3))
        ex.move = lambda position, rotation=None, **kw: moves.append(position) or dict(ok=True)
        self.assertEqual(ex.carry_check()["ok"], True)
        self.assertAlmostEqual(float(moves[0][2]), 1.025)
        out = ex.carry_check(fail_on_grip_shift=True)            # the hold sees a 5 mm narrowing: shifted
        self.assertEqual((out["ok"], out["grip_shifted"]), (False, True))
        ex = _scripted_executor([0.05] * 20, grasp_width=0.05)
        ex.tcp = lambda: (np.array([1.0, 0.0, 1.29]), np.eye(3))
        ex.move = lambda *a, **k: self.fail("no lift above CARRY_LIFT_MAX_Z")
        self.assertEqual(ex.carry_check()["lifted_m"], 0.0)

    def test_gripper_stage_grip_target_is_explicit(self):
        from auriga.robot.backends.robocasa.stages import StageRunner, grip_target_of, validate
        close = {"kind": "gripper", "command": "close"}
        self.assertEqual(grip_target_of(close), "object")                     # no inference from the next stage
        self.assertEqual(grip_target_of(dict(close, handle=True)), "fixture_handle")  # deprecated alias
        self.assertEqual(grip_target_of(dict(close, grip_target="fixture_handle")), "fixture_handle")
        with self.assertRaisesRegex(ValueError, "handle"):
            validate([dict(close, handle="yes")])
        ex = _FakeExecutor(holding=False)
        seen = []
        gripper = ex.gripper
        ex.gripper = lambda command, **kw: seen.append(kw.get("grip_target")) or gripper(command, **kw)
        StageRunner(ex).execute([close, {"kind": "twist", "angle_deg": 30}])
        self.assertEqual(seen[0], "object")

    def test_preview_checks_later_targets_at_the_predicted_body_pose(self):
        from auriga.robot.backends.robocasa.stages import StageRunner
        ex = _FakeExecutor(holding=False)
        ex.kin = _PreviewKinematics()
        ex.torso_height = lambda: 0.1
        out = StageRunner(ex).preview([{"kind": "torso", "height_m": 0.0}, {"kind": "base", "delta": {"forward": 0.2}},
                                       {"kind": "move_relative", "delta_m": [0.0, 0.0, 0.05]}])
        self.assertEqual(ex.kin.bodies[-1], dict(xy=[0.2, 0.0], yaw=0.0, torso=0.0))
        self.assertEqual(ex.kin.targets[-1], [0.7, 0.0, 1.05])   # predicted grip site at the moved base, plus delta
        self.assertEqual(out["assumed_body_pose"]["base_xy"], [0.2, 0.0])
        self.assertTrue(out["stages"][2]["body_pose"]["predicted"])
        self.assertIsNone(ex.kin.body)                            # scratch pose cleared
        out = StageRunner(ex).preview([{"kind": "move_relative", "delta_m": [0.0, 0.0, 0.05]}])
        self.assertEqual(out["assumed_body_pose"]["source"], "live")
        self.assertEqual(ex.kin.targets[-1], [1.0, 0.0, 1.05])    # no base/torso stage: the live grip site


def _still_executor(offset_m):
    """Real MotionExecutor.move over a grip site that never moves: it sits ``offset_m`` (x) from any target."""
    import numpy as np
    from auriga.robot.backends.robocasa.motion import MotionExecutor
    ex = MotionExecutor.__new__(MotionExecutor)
    ex.gripper_cmd, ex.grasp_width, ex.drop_count, ex.grip_shifts, ex.check_cancelled = -1.0, None, 0, [], None
    ex.kin = mock.Mock(solve=lambda *a, **k: (np.zeros(7), 0.0, 0.0), qadr=np.arange(7))
    ex.env = mock.Mock()
    ex.env.sim.data._data.qpos = np.zeros(9)
    ex.arm = mock.Mock()
    state = dict(p=None)
    ex.tcp = lambda: (state["p"], np.eye(3))
    ex.step = lambda *a, **k: None
    ex.arm_delta = lambda *a, **k: np.zeros(6)

    def move(target, **kw):
        state["p"] = np.asarray(target, float) + [offset_m, 0.0, 0.0]
        return MotionExecutor.move(ex, target, np.eye(3), **kw)
    return move


class RoboCasaTransparentV1Tests(unittest.TestCase):


    def test_tolerance_defaults_equal_the_old_effective_values(self):
        import numpy as np
        from auriga.robot.backends.robocasa.stages import expand, tolerances
        self.assertEqual(tolerances({"kind": "move"}), dict(position_m=0.012, rotation_rad=0.12))
        self.assertEqual(tolerances({"kind": "grasp"})["lift_position_m"], 0.024)
        self.assertEqual(tolerances({"kind": "base"}), dict(position_m=0.06, yaw_rad=0.10))
        self.assertEqual(tolerances({"kind": "torso"}), dict(position_m=0.010))
        self.assertIsNone(tolerances({"kind": "gripper"}))
        steps = {label: kw for label, _, kw in expand({"kind": "grasp", "position_m": [1, 0, 1]}, np.eye(3))}
        self.assertEqual((steps["approach"]["tol_m"], steps["lift"]["tol_m"]), (0.012, 0.024))
        steps = {label: kw for label, _, kw in expand({"kind": "grasp", "position_m": [1, 0, 1],
                                                       "tolerance": {"position_m": 0.004}}, np.eye(3))}
        self.assertEqual((steps["pregrasp"]["tol_m"], steps["lift"]["tol_m"]), (0.004, 0.024))

    def test_explicit_tolerance_is_honoured_without_hidden_doubling(self):
        move = _still_executor(0.009)
        tight = move([1.0, 0.0, 1.0], tol_m=0.006, max_steps=60)
        self.assertFalse(tight["ok"])                               # 9 mm residual against an explicit 6 mm tolerance
        self.assertEqual(tight["effective_tolerances"]["position_m"], 0.006)
        self.assertEqual(tight["stall_guard"]["window_steps"], 25)  # reported because it stopped the move
        self.assertEqual(tight["path_kind"], "cartesian")
        self.assertTrue(move([1.0, 0.0, 1.0], max_steps=60)["ok"])  # default 12 mm
        with self.assertRaisesRegex(ValueError, "tolerance"):
            from auriga.robot.backends.robocasa.stages import validate
            validate([{"kind": "move", "position_m": [1, 0, 1], "tolerance": {"yaw_rad": 0.1}}])

    def test_preview_rows_echo_tolerances_transit_and_ik_accept(self):
        from auriga.robot.backends.robocasa.stages import StageRunner
        ex = _FakeExecutor(holding=False)
        ex.kin = _PreviewKinematics()
        ex.torso_height = lambda: 0.1
        out = StageRunner(ex).preview([{"kind": "grasp", "position_m": [1.6, 0.4, 0.9], "transit": "auto"},
                                       {"kind": "base", "delta": {"forward": 0.2}, "tolerance": {"position_m": 0.02}}])
        self.assertEqual(out["ik_accept"], dict(position_m=0.03, rotation_rad=0.2))
        self.assertEqual(out["stages"][0]["effective_tolerances"]["position_m"], 0.012)
        self.assertEqual(out["stages"][0]["transit"]["mode"], "auto")
        self.assertEqual(len(out["stages"][0]["transit"]["via_m"]), 1)
        self.assertEqual(out["stages"][1]["effective_tolerances"], dict(position_m=0.02, yaw_rad=0.10))

    def test_transit_modes_and_deprecated_direct(self):
        import numpy as np
        from auriga.robot.backends.robocasa.stages import expand, transit_mode, validate
        tcp, mount = np.array([0.6, 0.0, 1.3]), np.array([0.5, 0.0, 0.75])
        grasp = {"kind": "grasp", "position_m": [1.2, 0.4, 0.8]}

        def vias(stage):
            return [label for label, _, _ in expand(stage, np.eye(3), tcp, mount) if label.startswith("via")]
        self.assertEqual(vias(grasp), [])                                     # default 'direct'
        self.assertEqual(vias(dict(grasp, transit="auto")), ["via"])
        self.assertEqual(vias(dict(grasp, direct=False)), ["via"])            # deprecated alias
        self.assertEqual(vias(dict(grasp, transit="auto", transit_auto={"min_travel_m": 2.0})), [])
        self.assertEqual(vias(dict(grasp, transit="explicit", via_m=[[1, 0, 1.3], [1.1, 0.2, 1.2]])), ["via_1", "via_2"])
        self.assertEqual(transit_mode(dict(grasp, direct=True)), "direct")
        for bad in (dict(grasp, transit="explicit"), dict(grasp, via_m=[[1, 0, 1]]), dict(grasp, transit="auto", direct=True)):
            with self.assertRaises(ValueError):
                validate([bad])
        validate([{"kind": "move", "position_m": [1, 0, 1], "transit": "auto"}])  # misplaced: ignored, not rejected

    def test_grip_target_is_explicit_and_guard_is_reported(self):
        import numpy as np
        from auriga.robot.backends.robocasa.stages import expand
        close = {label: kw for label, _, kw in expand({"kind": "grasp", "position_m": [1, 0, 1], "lift_m": 0}, np.eye(3))}["close"]
        self.assertEqual(close["grip_target"], "object")                     # lift_m 0 no longer implies a handle
        ex = _scripted_executor([0.078, 0.05, 0.0305, 0.0305, 0.0305, 0.0305, 0.0305, 0.0305])
        ex.gripper_cmd = -1.0
        out = ex.gripper("close")
        self.assertEqual(out["grip_target_used"], "object")
        armed = dict(out["armed_thresholds"])
        self.assertAlmostEqual(armed.pop("drop_below_m"), 0.5 * 0.0305, places=4)   # documented default formula
        self.assertEqual(armed, dict(grip_target="object", grasp_width_m=0.0305, shift_warn_m=0.003,
                                     drop_consecutive_steps=3, empty_below_m=0.005))
        ex = _scripted_executor([0.078, 0.0305, 0.0305, 0.0305, 0.0305, 0.0305, 0.0305])
        out = ex.gripper("close", grip_target="fixture_handle", grip_guard={"drop_consecutive_steps": 5})
        self.assertEqual((out["armed_thresholds"]["shift_warn_m"], out["armed_thresholds"]["drop_below_m"],
                          out["armed_thresholds"]["drop_consecutive_steps"]), (0.0, 0.007, 5))
        ex = _scripted_executor([0.025] * 3, grasp_width=0.03)
        ex.guard_override = {"drop_below_m": 0.026}
        ex._arm(0.03)
        self.assertEqual([ex.grip_event() for _ in range(3)], [None, None, "lost"])  # explicit drop threshold wins

    def test_carry_check_field_and_shift_no_longer_blocks_driving(self):
        from auriga.robot.backends.robocasa.stages import StageRunner
        ex = _FakeExecutor()
        ex.grasp_width, seen = 0.05, []
        ex.carry_check = lambda **kw: seen.append(kw) or dict(ok=True, grip_shifted=True, grip_lost=False, settings=kw)
        stage = StageRunner(ex).execute([{"kind": "base", "delta": {"forward": 0.2}}])["stages"][0]
        self.assertTrue(stage["ok"])
        self.assertEqual(seen[0], dict(lift_m=0.025, fail_on_grip_shift=False))
        self.assertEqual(stage["effective_tolerances"], dict(position_m=0.06, yaw_rad=0.10))
        self.assertEqual(stage["tuck"], dict(enabled=True, radius_m=0.38, raise_m=0.04, applied=False, skipped="short_move"))
        seen.clear()
        StageRunner(ex).execute([{"kind": "base", "delta": {"forward": 0.2}, "carry_check": {"enabled": False}}])
        self.assertEqual(seen, [])
        ex = _scripted_executor([0.05] * 12 + [0.045] * 3, grasp_width=0.05)
        import numpy as np
        ex.tcp = lambda: (np.array([1.0, 0.0, 1.0]), np.eye(3))
        ex.move = lambda position, rotation=None, **kw: dict(ok=True)
        ex.carry_check()
        out = ex.carry_check()
        self.assertEqual((out["ok"], out["grip_shifted"], out["settings"]["fail_on_grip_shift"]), (True, True, False))

    def test_tuck_field_is_passed_and_reported(self):
        from auriga.robot.backends.robocasa.stages import StageRunner, validate
        ex, seen = _FakeExecutor(), []
        ex.tuck = lambda **kw: seen.append(kw) or dict(ok=True, travelled_m=0.1, raised_m=0.02)
        stage = StageRunner(ex).execute([{"kind": "base", "delta": {"forward": 0.5}, "tuck": {"radius_m": 0.3, "raise_m": 0.0}}])
        self.assertEqual(seen, [dict(radius_m=0.3, raise_m=0.0)])
        self.assertTrue(stage["stages"][0]["tuck"]["applied"])
        ex = _FakeExecutor(handle=True)
        stage = StageRunner(ex).execute([{"kind": "base", "delta": {"forward": 0.5}}])["stages"][0]
        self.assertEqual(stage["tuck"]["skipped"], "fixture_handle_grasp")
        validate([{"kind": "move", "position_m": [1, 0, 1], "tuck": False}])  # misplaced: ignored, not rejected

    def test_backoff_m_controls_every_automatic_backoff(self):
        from auriga.robot.backends.robocasa.stages import StageRunner
        blocked = dict(ok=False, reason="blocked_or_stalled", travelled_m=0.01)
        line = {"kind": "move_relative", "delta_m": [0.0, 0.1, 0.0]}
        for stage, expected in ((line, 0.03), (dict(line, backoff_m=0.05), 0.05), (dict(line, backoff_m=0), None),
                                (dict(line, no_backoff=True), None)):
            ex = _FakeExecutor(moves=[blocked])
            result = StageRunner(ex).execute([stage])["stages"][0]
            self.assertEqual(result.get("backoff", {}).get("distance_m"), expected)
            self.assertEqual(result["effective_params"]["backoff_m"], expected or 0.0)
        short = dict(ok=False, reason="stopped_by_resistance", position_error_m=0.03, travelled_m=0.05)
        air = dict(ok=True, reason=None, travelled_m=0.05)
        grasp = {"kind": "grasp", "position_m": [1.0, 0.0, 0.9]}
        ex = _FakeExecutor(moves=[air, short])
        self.assertEqual(StageRunner(ex).execute([grasp])["stages"][0]["reason"], "approach_blocked_short")
        self.assertIn(("backoff", 0.03), ex.calls)
        ex = _FakeExecutor(moves=[air, short])
        out = StageRunner(ex).execute([dict(grasp, max_approach_shortfall_m=0.05, backoff_m=0)])["stages"][0]
        self.assertNotEqual(out["reason"], "approach_blocked_short")         # closes where the fingers stopped
        self.assertNotIn("backoff", [c[0] for c in ex.calls])

    def test_place_probe_fields(self):
        from auriga.robot.backends.robocasa.stages import StageRunner
        air = dict(ok=True, reason=None, travelled_m=0.05)
        place = {"kind": "place", "position_m": [1.0, 0.0, 0.95], "approach": [1, 0, 0]}
        ex = _FakeExecutor(moves=[air, air])
        out = StageRunner(ex).execute([dict(place, probe_m=0)])["stages"][0]
        self.assertEqual(out["reason"], "no_support_contact")
        self.assertEqual(sum(1 for c in ex.calls if c[0] == "move"), 2)     # no probe move
        ex, targets = _FakeExecutor(moves=[air, air, dict(ok=False, reason="stopped_by_resistance", travelled_m=0.01)]), []
        move = ex.move
        ex.move = lambda position, rotation=None, **kw: targets.append(list(position)) or move(position, rotation, **kw)
        out = StageRunner(ex).execute([dict(place, probe_axis="approach", probe_m=0.04)])["stages"][0]
        self.assertEqual(targets[2], [1.04, 0.0, 1.0])                       # along the approach from the grip site
        self.assertEqual((out["steps"][2]["probe_m"], out["steps"][2]["probe_axis"]), (0.04, "approach"))

    def test_line_and_twist_progress_fields(self):
        from auriga.robot.backends.robocasa.stages import StageRunner
        resisted = dict(ok=False, reason="stopped_by_resistance", travelled_m=0.09)
        line = {"kind": "line", "direction": [0, -1, 0], "distance_m": 0.2}
        self.assertFalse(StageRunner(_FakeExecutor(moves=[resisted])).execute([line])["stages"][0]["ok"])
        stage = StageRunner(_FakeExecutor(moves=[resisted])).execute([dict(line, min_progress_fraction=0.4)])["stages"][0]
        self.assertTrue(stage["ok"])
        self.assertEqual(stage["effective_params"]["min_progress_fraction"], 0.4)
        runner = StageRunner(_FakeExecutor())
        calls = []
        sweep = runner._run_sweep
        runner._run_sweep = lambda st: calls.append(st["angle_deg"]) or sweep(st)
        runner._run_sweep({"kind": "twist", "angle_deg": 200, "chunk_deg": 0})
        self.assertEqual(calls, [200])                                       # chunk_deg 0: one continuous turn

    def test_deprecated_aliases_in_existing_programs_still_validate(self):
        import numpy as np
        from auriga.robot.backends.robocasa.stages import effective_params, expand, validate
        grasp = {"kind": "grasp", "position_m": [1, 0, 1], "lift_m": 0, "handle": True, "direct": True}
        validate([grasp, {"kind": "move", "position_m": [1, 0, 1.1], "direct": True},
                  {"kind": "move_relative", "delta_m": [0, 0, 0.1], "direct": True}])
        self.assertEqual(effective_params(grasp)["grip_target"], "fixture_handle")
        close = {label: kw for label, _, kw in expand(grasp, np.eye(3))}["close"]
        self.assertEqual(close["grip_target"], "fixture_handle")
        for bad in ({"kind": "move", "position_m": [1, 0, 1], "direct": False},
                    dict(grasp, grip_target="object")):
            with self.assertRaises(ValueError):
                validate([bad])
        validate([{"kind": "base", "delta": {"forward": 0.1}, "handle": True}])  # misplaced: ignored, not rejected


class RoboCasaIgnoredFieldsTests(unittest.TestCase):
    def test_fields_on_inapplicable_kinds_are_ignored_and_reported_not_rejected(self):
        from auriga.robot.backends.robocasa.stages import split_inapplicable, validate
        stages = [{"kind": "arc", "axis_point_m": [1, 0, 1], "axis_dir": [0, 0, 1], "angle_deg": 30, "chunk_deg": 30},
                  {"kind": "gripper", "command": "open", "grip_target": "fixture_handle", "grip_guard": {"shift_warn_m": 0.003}},
                  {"kind": "move", "position_m": [1, 0, 1], "transit": "auto", "probe_m": 0.02},
                  {"kind": "gripper", "command": "close", "grip_target": "fixture_handle"},
                  {"kind": "torso", "height_m": 0.1, "tolerance": {"position_m": 0.01}}]
        self.assertIs(validate(stages), stages)
        clean, ignored = split_inapplicable(stages)
        self.assertEqual({(x["stage"], x["field"]) for x in ignored},
                         {(0, "chunk_deg"), (1, "grip_target"), (1, "grip_guard"), (2, "transit"), (2, "probe_m")})
        self.assertNotIn("chunk_deg", clean[0])
        self.assertEqual(clean[3]["grip_target"], "fixture_handle")
        self.assertEqual(clean[4]["tolerance"], {"position_m": 0.01})
        self.assertEqual(stages[0]["chunk_deg"], 30)

    def test_invalid_values_on_applicable_kinds_are_still_rejected(self):
        from auriga.robot.backends.robocasa.stages import validate
        for bad, code in (([{"kind": "twist", "angle_deg": 90, "chunk_deg": 5}], "chunk_deg"),
                          ([{"kind": "grasp", "position_m": [1, 0, 1], "grip_target": "cup"}], "grip_target"),
                          ([{"kind": "place", "position_m": [1, 0, 1], "probe_m": 1.0}], "probe_m")):
            with self.assertRaisesRegex(ValueError, code):
                validate(bad)


if __name__ == "__main__":
    unittest.main()


class RoboCasaEpisodeEndTests(unittest.TestCase):
    """A native terminal inside a stage (the worker's step wrapper raises NativeEpisodeOver) stops the program like a
    cancellation: the stage is reported stopped with reason episode_over and no later stage runs."""

    def test_the_episode_end_stops_the_program_after_the_ending_stage(self):
        from auriga.robot.backends.robocasa.stages import StageRunner
        from auriga.robot.backends.robocasa.termination import NativeEpisodeOver
        ex = _FakeExecutor()
        held = []

        def hold(steps=3):
            held.append(steps)
            if len(held) == 2:
                raise NativeEpisodeOver("native_success")
        ex.hold = hold
        out = StageRunner(ex).execute([{"kind": "wait", "steps": 2}, {"kind": "wait", "steps": 3},
                                       {"kind": "wait", "steps": 4}])
        self.assertEqual(out, {"status": "stopped", "completed_stages": 1,
                               "stages": [{"index": 0, "kind": "wait", "ok": True},
                                          {"index": 1, "kind": "wait", "ok": False, "reason": "episode_over"}]})
        self.assertEqual(held, [2, 3])                                   # the third stage never ran
