"""robocasa.step_economy: executor step savings that change no stage target, each reported where it applies.

Covered on the real MotionExecutor over simulated physics (tests/robocasa_motion_sim.py) and on the stage runner: an
open of a gripper already commanded open and open runs no step; an open that runs ends once the fingers settle; arm
motions owe their post-motion hold, control steps without an arm command pay it, and the program holds the rest after
its last motion (also when it fails; an episode end or a cancellation cuts it short); the constant base command map is
the map the probe measured on replayed parity recordings, equals the result of the calibration probe at any heading,
drives the simulated base to its goal, and the probe logs whether it matches; carry profile and tuck follow the jaws
holding something. Without the switch every one of these is the executor's previous behaviour (the parity and
compliant goldens are checked by their own tests). CPU only.
"""
import contextlib
import io
import json
import math
import threading
import unittest
from unittest import mock

import numpy as np

from auriga.robot.backends.robocasa import motion as M
from auriga.robot.backends.robocasa.stages import StageRunner, tuck_decision
from robocasa_motion_sim import SimArm, SimBase, sim_executor
from test_robocasa_stages import _FakeExecutor, _PreviewKinematics, _scripted_executor

OPENING = [0.001, 0.02, 0.04, 0.06, 0.078]      # an open from an empty close: settled at 0.078 m
# The probe's measured base command map (direction) on replays of recorded parity episodes, as the worker logged it
# (BASE_MAP_LOG): four undisturbed probes measured the first, a fifth the second; the yaw sign was 1 on every probe.
MEASURED_DIRECTIONS = ([[1.0, -0.0001], [0.0, 1.0]], [[0.9994, 0.0337], [-0.0295, 0.9996]])
REVERSED_LATERAL = ((1.0, 0.0), (0.0, -1.0))     # the earlier constant: a positive lateral command to the right


def counting(ex):
    """Wrap a scripted executor's step to count control steps."""
    calls, step = [], ex.step
    ex.step = lambda *a, **k: calls.append(1) or step(*a, **k)
    return calls


class GripperOpenTests(unittest.TestCase):
    def test_an_open_gripper_commanded_open_runs_no_step(self):
        ex = _scripted_executor([0.078])
        ex.gripper_cmd, ex.step_economy = -1.0, True
        calls = counting(ex)
        out = ex.gripper("open")
        self.assertEqual(out, dict(ok=True, command="open", finger_opening_m=0.078, holding_likely=False,
                                   gripper_steps=0, open_end="already_open"))
        self.assertEqual(calls, [])
        self.assertEqual(ex.gripper_cmd, M.GRIPPER_OPEN)

    def test_closed_or_not_open_enough_runs_the_open(self):
        # Commanded closed on a 7.5 cm object: the open releases it (never skipped by the measured width alone).
        ex = _scripted_executor([0.075, 0.078, 0.079, 0.079, 0.079, 0.079, 0.079])
        ex.step_economy = True                                      # gripper_cmd 1.0: closed
        out = ex.gripper("open")
        self.assertEqual((out["open_end"], out["gripper_steps"]), ("settled", 5))
        # Commanded open but blocked at 5 cm: the open runs and ends once the fingers stop moving.
        ex = _scripted_executor([0.05] * 20)
        ex.gripper_cmd, ex.step_economy = -1.0, True
        out = ex.gripper("open")
        self.assertEqual((out["open_end"], out["gripper_steps"], out["finger_opening_m"]), ("settled", 5, 0.05))

    def test_an_open_ends_once_the_fingers_settle_or_after_its_steps(self):
        ex = _scripted_executor(OPENING)
        ex.step_economy = True
        out = ex.gripper("open")
        self.assertEqual((out["open_end"], out["gripper_steps"], out["finger_opening_m"]), ("settled", 7, 0.078))
        creeping = [0.03 + 0.001 * k for k in range(30)]            # still opening 1 mm per step
        ex = _scripted_executor(creeping)
        ex.step_economy = True
        out = ex.gripper("open")
        self.assertEqual((out["open_end"], out["gripper_steps"]), ("max_steps", M.GRIP_OPEN_STEPS))

    def test_without_the_switch_every_open_takes_its_fixed_steps(self):
        for widths, command in (([0.078], -1.0), (OPENING, 1.0)):
            with self.subTest(widths=widths[:2]):
                ex = _scripted_executor(widths)
                ex.gripper_cmd = command
                calls = counting(ex)
                out = ex.gripper("open")
                self.assertEqual(len(calls), M.GRIP_OPEN_STEPS)
                self.assertNotIn("open_end", out)

    def test_a_close_is_unchanged(self):
        closing = [0.078, 0.05, 0.03, 0.0225, 0.0222, 0.0222, 0.0222, 0.0222, 0.0222]
        plain, economy = _scripted_executor(list(closing)), _scripted_executor(list(closing))
        plain.gripper_cmd = economy.gripper_cmd = -1.0
        economy.step_economy = True
        self.assertEqual(plain.gripper("close"), economy.gripper("close"))

    def test_the_grasp_macro_open_follows_the_rule(self):
        ex = _FakeExecutor(holding=False)
        ex.gripper = lambda command, **kw: ex.calls.append(("gripper", command)) or dict(
            ok=True, command=command, gripper_steps=0, open_end="already_open")
        out = StageRunner(ex).execute([{"kind": "grasp", "position_m": [1.1, 0.0, 0.9]}])
        self.assertEqual(out["stages"][0]["steps"][0], dict(step="open", ok=True, command="open", gripper_steps=0,
                                                             open_end="already_open"))


class HoldTests(unittest.TestCase):
    """Post-motion holds on the real executor through the stage runner (each move_relative: 5 arm steps)."""

    def run_program(self, stages, economy=True, **sim):
        arm = SimArm(**sim)
        ex = sim_executor(arm, gripper_cmd=1.0 if sim.get("widths") else -1.0, step_economy=economy)
        out = StageRunner(ex).execute(stages)
        return out, arm

    REL = {"kind": "move_relative", "delta_m": [0.055, 0.0, 0.0]}

    def test_consecutive_motions_hold_once_after_the_last(self):
        out, arm = self.run_program([self.REL, self.REL, self.REL])
        self.assertEqual(arm.kinds, ["arm"] * 15 + ["hold"] * 2)
        self.assertEqual((out["status"], out["final_hold_steps"]), ("completed", 2))
        plain, plain_arm = self.run_program([self.REL, self.REL, self.REL], economy=False)
        self.assertEqual(plain_arm.kinds, (["arm"] * 5 + ["hold"] * 2) * 3)
        self.assertNotIn("final_hold_steps", plain)
        self.assertEqual({k: v for k, v in out.items() if k not in ("final_hold_steps", "stages")},
                         {k: v for k, v in plain.items() if k != "stages"})

    def test_steps_without_an_arm_command_pay_the_owed_hold(self):
        # The open after the motion runs 7 steps without an arm command: nothing is left to hold at the end.
        out, arm = self.run_program([self.REL, {"kind": "gripper", "command": "open"}],
                                    widths=[0.001] * 6 + OPENING[1:])
        self.assertEqual(arm.kinds, ["arm"] * 5 + ["hold"] * 7)
        self.assertEqual(out["final_hold_steps"], 0)
        # One wait step pays one of the two: one more at the end.
        out, arm = self.run_program([self.REL, {"kind": "wait", "steps": 1}])
        self.assertEqual((arm.kinds, out["final_hold_steps"]), (["arm"] * 5 + ["hold"] * 2, 1))

    def test_the_last_motion_decides_the_owed_steps(self):
        # robocasa.speed_control: the hold a motion owes is its speed's post_motion_hold_steps (slow 3, faster 1).
        for first, last, owed in (("slow", "faster", 1), ("faster", "slow", 3)):
            with self.subTest(last=last):
                arm = SimArm()
                ex = sim_executor(arm, step_economy=True, speed_control=True)
                out = StageRunner(ex).execute([dict(self.REL, speed_preset=first), dict(self.REL, speed_preset=last)])
                self.assertEqual(out["final_hold_steps"], owed)
                self.assertEqual(arm.kinds.count("hold"), owed)

    def test_a_failed_program_still_holds_after_its_last_motion(self):
        unreachable = {"kind": "move_relative", "delta_m": [0.0, 0.0, 0.05]}
        arm = SimArm()
        ex = sim_executor(arm, step_economy=True)
        solve = ex.kin.solve
        ex.kin.solve = lambda position, *a, **k: (np.zeros(7), 0.5, 0.0) if position[2] > 1.04 else solve(position)
        out = StageRunner(ex).execute([self.REL, unreachable])
        self.assertEqual((out["status"], out["failed_stage"], out["final_hold_steps"]), ("failed", 1, 2))
        self.assertEqual(arm.kinds, ["arm"] * 5 + ["hold"] * 2)

    def test_an_episode_end_or_a_stop_cuts_the_final_hold_short(self):
        out, arm = self.run_program([self.REL, self.REL], end_at=11)
        self.assertEqual((out["status"], out["final_hold_steps"], out["final_hold_interrupted"]),
                         ("completed", 1, "episode_over"))
        self.assertEqual(arm.steps, 11)
        arm = SimArm()
        ex = sim_executor(arm, step_economy=True)
        cancel = threading.Event()

        def check():
            if cancel.is_set():
                raise RuntimeError("cancelled")
        ex.check_cancelled = check
        runner = StageRunner(ex)
        original = runner._final_hold
        runner._final_hold = lambda: cancel.set() or original()
        out = runner.execute([self.REL])
        self.assertEqual((out["final_hold_steps"], out["final_hold_interrupted"]), (0, "stopped_by_cancel"))
        self.assertEqual(arm.kinds, ["arm"] * 5)

    def test_a_stage_stopped_by_the_episode_end_runs_no_hold(self):
        out, arm = self.run_program([self.REL, self.REL], end_at=8)
        self.assertEqual((out["status"], out["stages"][-1]["reason"]), ("stopped", "episode_over"))
        self.assertNotIn("final_hold_steps", out)
        self.assertEqual(arm.steps, 8)

    def test_the_owed_hold_never_leaks_into_the_next_program(self):
        arm = SimArm()
        ex = sim_executor(arm, step_economy=True)
        StageRunner(ex).execute([self.REL])
        self.assertEqual((ex.defer_holds, ex.pending_hold), (False, 0))
        result = ex.move(arm.p + [0.055, 0.0, 0.0], np.eye(3))      # outside a program: holds as always
        self.assertEqual(arm.kinds[-2:], ["hold", "hold"])
        self.assertTrue(result["ok"])


class BaseCommandMapTests(unittest.TestCase):
    def probe(self, **base):
        sim = SimBase(**base)
        ex = sim_executor(sim)
        log = io.StringIO()
        with contextlib.redirect_stderr(log):
            ex._calibrate_base()
        lines = [line for line in log.getvalue().splitlines() if line.startswith(M.BASE_MAP_LOG)]
        return ex.base_map, sim, json.loads(lines[-1][len(M.BASE_MAP_LOG):])

    def test_the_constant_map_is_the_map_the_probe_measured_on_the_simulator(self):
        # The identity: +forward along +x and +lateral to the left (+y) of the base frame, +yaw counter-clockwise.
        self.assertEqual((M.BASE_COMMAND_DIRECTION, M.BASE_COMMAND_YAW_SIGN), (((1.0, 0.0), (0.0, 1.0)), 1.0))
        for direction in MEASURED_DIRECTIONS:
            with self.subTest(direction=direction):
                self.assertTrue(M.base_map_matches(direction, 1.0))
                # The earlier constant had the lateral sign reversed: no measured probe had its signed axes.
                self.assertFalse(np.array_equal(np.rint(direction), np.array(REVERSED_LATERAL)))

    def test_the_probe_measures_the_constant_map_at_every_heading(self):
        for heading in (0.0, 1.0, 2.5, -2.0, math.pi):
            with self.subTest(heading=heading):
                base_map, sim, record = self.probe(heading=heading)
                self.assertTrue(M.base_map_matches(base_map["direction"], base_map["yaw_sign"]))
                np.testing.assert_allclose(base_map["direction"], M.BASE_COMMAND_DIRECTION, atol=0.1)
                self.assertEqual(base_map["yaw_sign"], M.BASE_COMMAND_YAW_SIGN)
                self.assertEqual(sim.steps, 21)                       # three probes of 4 steps, each held 3 steps
                self.assertTrue(record["matches_constant_map"])
                self.assertLess(record["max_deviation"], 0.1)

    def test_the_probe_log_names_a_base_that_differs(self):
        for base in (dict(lateral_sign=-1.0), dict(yaw_sign_model=-1.0)):
            with self.subTest(base=base):
                base_map, _, record = self.probe(heading=0.7, **base)
                self.assertFalse(record["matches_constant_map"])
                self.assertFalse(M.base_map_matches(base_map["direction"], base_map["yaw_sign"]))

    def test_economy_drives_with_the_constant_map_and_no_probe(self):
        for heading in (0.0, 2.0, -2.5):
            with self.subTest(heading=heading):
                sim = SimBase(heading=heading)
                ex = sim_executor(sim, step_economy=True)
                ex._calibrate_base = mock.Mock(side_effect=AssertionError("no probe under step economy"))
                c, s = math.cos(heading), math.sin(heading)
                goal = [0.3 * c - 0.4 * s, 0.3 * s + 0.4 * c]          # 0.3 m forward, 0.4 m left of the base
                result = ex.base_goal(xy=goal, yaw=heading + 0.5)
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["base_command_map"], "constant")
                self.assertEqual(sim.steps, result["steps"] + 3)       # the drive and its hold: no probe step
                again = ex.base_goal(xy=[goal[0] + 0.1, goal[1]])
                self.assertNotIn("base_command_map", again)             # reported once
                np.testing.assert_array_equal(ex.base_map["direction"], np.array(M.BASE_COMMAND_DIRECTION))

    def test_the_probe_and_the_constant_map_drive_alike(self):
        results = []
        for economy in (False, True):
            sim = SimBase(heading=1.2)
            ex = sim_executor(sim, step_economy=economy)
            with contextlib.redirect_stderr(io.StringIO()):
                result = ex.base_goal(xy=[0.5, -0.3], yaw=0.4)
            results.append((result["ok"], result["steps"], sim.steps))
        (probe_ok, probe_drive, probe_total), (economy_ok, economy_drive, economy_total) = results
        self.assertTrue(probe_ok and economy_ok)
        self.assertLessEqual(abs(probe_drive - economy_drive), 3)
        self.assertEqual(probe_total - probe_drive, 21 + 3)
        self.assertEqual(economy_total - economy_drive, 3)


class WalledBase(SimBase):
    """SimBase whose origin cannot pass world x = ``wall_x`` (a fixture in the way of the drive)."""

    def __init__(self, wall_x, **base):
        super().__init__(**base)
        self.wall_x = wall_x

    def step(self, action):
        super().step(action)
        self.xy[0] = min(self.xy[0], self.wall_x)


class ConstantMapCheckTests(unittest.TestCase):
    """Fail closed: a drive with the constant base command map that ends not ok and moved against its goal, or turned
    against its commanded turn, contradicts the map; the next drive probes, and the constant map is never used again.
    With the measured convention nothing changes, also when a drive fails for another reason."""

    @staticmethod
    def drive(ex, **goal):
        log = io.StringIO()
        with contextlib.redirect_stderr(log):
            result = ex.base_goal(**goal)
        return result, log.getvalue()

    @staticmethod
    def economy(sim):
        return sim_executor(sim, step_economy=True, step_parts={})

    def test_a_reversed_lateral_axis_contradicts_the_constant_map_and_the_next_drive_probes(self):
        heading = 0.8
        sim = SimBase(heading=heading, lateral_sign=-1.0)          # +lateral strafes right: the constant map is wrong
        ex = self.economy(sim)
        goal = [-0.4 * math.sin(heading), 0.4 * math.cos(heading)]  # 0.4 m left of the base
        first, log = self.drive(ex, xy=goal)
        self.assertFalse(first["ok"])
        self.assertEqual(first["base_command_map"], "constant_contradicted")
        check = first["base_command_map_check"]
        self.assertEqual(check["desired_direction"], [0.0, 1.0])   # in the base frame at the drive start
        self.assertLess(check["displacement_m"][1], -M.BASE_MAP_CONTRADICTION_M)   # it strafed right
        self.assertAlmostEqual(check["along_desired_m"], check["displacement_m"][1], places=3)
        self.assertAlmostEqual(check["goal_distance_m"][0], 0.4, places=4)
        self.assertAlmostEqual(check["goal_distance_m"][1], first["position_error_m"], places=4)
        self.assertEqual((check["turn_rad"], check["commanded_turn_rad"]), (0.0, None))
        self.assertEqual((log, ex.step_parts.get("base_calibration")), ("", None))   # no probe ran
        self.assertEqual((ex.base_map, ex.constant_map_contradicted), (None, True))
        # The next drive runs the calibration probe first, measures the reversed lateral axis and reaches the goal.
        start = sim.steps
        second, log = self.drive(ex, xy=goal)
        self.assertTrue(second["ok"], second)
        self.assertEqual(second["base_command_map"], "calibrated")
        self.assertNotIn("base_command_map_check", second)
        self.assertEqual(ex.step_parts["base_calibration"], M.BASE_CALIBRATION_STEPS)
        self.assertEqual(sim.steps - start, M.BASE_CALIBRATION_STEPS + second["steps"] + M.BASE_HOLD_STEPS)
        self.assertIn('"matches_constant_map": false', log)
        self.assertFalse(M.base_map_matches(ex.base_map["direction"], ex.base_map["yaw_sign"]))
        # Never the constant map again: a later drive neither probes nor reports a map.
        third, log = self.drive(ex, xy=[goal[0] + 0.1, goal[1]])
        self.assertTrue(third["ok"], third)
        self.assertNotIn("base_command_map", third)
        self.assertEqual((log, ex.step_parts["base_calibration"]), ("", M.BASE_CALIBRATION_STEPS))

    def test_a_probe_that_cannot_move_the_base_leaves_that_drive_on_the_constant_map(self):
        heading = 0.8
        sim = SimBase(heading=heading, lateral_sign=-1.0)          # the constant map is wrong: the first drive contradicts
        ex = self.economy(sim)
        goal = [-0.4 * math.sin(heading), 0.4 * math.cos(heading)]
        first, _ = self.drive(ex, xy=goal)
        self.assertEqual(first["base_command_map"], "constant_contradicted")
        # A blocked base: the probe of the next drive measures no motion (base_calibration_degenerate).
        speed, yaw_rate = sim.speed, sim.yaw_rate
        sim.speed = sim.yaw_rate = 0.0
        second, log = self.drive(ex, xy=goal)
        self.assertFalse(second["ok"])
        self.assertEqual(second["base_calibration_probe"], "degenerate")
        self.assertEqual(second["base_command_map"], "constant")
        self.assertEqual(ex.step_parts["base_calibration"], 2 * (M.BASE_PROBE_STEPS + M.BASE_HOLD_STEPS))
        self.assertEqual((ex.base_map, ex.constant_map_contradicted), (None, True))
        self.assertEqual(log, "")                                  # no measured map to log
        # Free again: the next drive probes, measures the reversed lateral axis and arrives.
        sim.speed, sim.yaw_rate = speed, yaw_rate
        third, log = self.drive(ex, xy=goal)
        self.assertTrue(third["ok"], third)
        self.assertEqual(third["base_command_map"], "calibrated")
        self.assertNotIn("base_calibration_probe", third)
        self.assertIn('"matches_constant_map": false', log)

    def test_without_the_switch_a_degenerate_probe_stays_an_error(self):
        sim = SimBase(heading=0.3)
        sim.speed = sim.yaw_rate = 0.0
        ex = sim_executor(sim, step_economy=False, step_parts={})
        with self.assertRaises(RuntimeError) as raised:
            ex.base_goal(xy=[0.4, 0.0])
        self.assertEqual(str(raised.exception), "base_calibration_degenerate")

    def test_a_reversed_lateral_axis_is_caught_on_mostly_forward_goals_too(self):
        # Driven forward, the base strafes the wrong way on every lateral correction: the small lateral error (here the
        # simulated cross-coupling) grows, and the base ends far to the side without ever moving against the goal.
        for goal in ([0.5, 0.1], [0.5, 0.0], [1.0, 0.05]):
            with self.subTest(goal=goal):
                ex = self.economy(SimBase(lateral_sign=-1.0))
                first, _ = self.drive(ex, xy=goal)
                self.assertEqual((first["ok"], first["base_command_map"]), (False, "constant_contradicted"))
                check = first["base_command_map_check"]
                self.assertGreater(check["along_desired_m"], 0.0)           # it moved toward the goal ...
                start, end = check["goal_distance_m"]
                self.assertGreater(end - start, 0.8)                         # ... and ended far farther away
                self.assertGreater(abs(first["base_xy"][1]), 1.5)            # to the side
                second, _ = self.drive(ex, xy=goal)
                self.assertEqual((second["ok"], second["base_command_map"]), (True, "calibrated"))

    def test_a_reversed_yaw_sign_contradicts_the_constant_map(self):
        sim = SimBase(heading=0.3, yaw_sign_model=-1.0)
        ex = self.economy(sim)
        first, _ = self.drive(ex, yaw=0.8)                         # a 0.5 rad counter-clockwise turn
        self.assertFalse(first["ok"])
        self.assertEqual(first["base_command_map"], "constant_contradicted")
        check = first["base_command_map_check"]
        self.assertEqual((check["goal_distance_m"], check["desired_direction"], check["along_desired_m"],
                          check["commanded_turn_rad"]), (None, None, None, 0.5))
        self.assertLess(check["turn_rad"], -M.BASE_MAP_CONTRADICTION_RAD)   # it turned clockwise
        second, _ = self.drive(ex, yaw=0.8)
        self.assertTrue(second["ok"], second)
        self.assertEqual((second["base_command_map"], ex.base_map["yaw_sign"]), ("calibrated", -1.0))

    def test_with_the_measured_convention_nothing_changes(self):
        heading = -1.1
        sim = SimBase(heading=heading)
        ex = self.economy(sim)
        c, s = math.cos(heading), math.sin(heading)
        first, _ = self.drive(ex, xy=[0.3 * c - 0.4 * s, 0.3 * s + 0.4 * c], yaw=heading + 0.5)
        self.assertTrue(first["ok"], first)
        self.assertEqual(first["base_command_map"], "constant")
        self.assertNotIn("base_command_map_check", first)
        self.assertEqual(ex.step_parts, {"motion": first["steps"], "post_motion_hold": M.BASE_HOLD_STEPS})
        # A drive that fails for another reason (a wall in its way) still moved toward its goal: no contradiction, no
        # new field, and the next drive takes the constant map without a probe.
        walled = WalledBase(0.15)
        ex = self.economy(walled)
        blocked, _ = self.drive(ex, xy=[0.5, 0.1])
        self.assertEqual((blocked["ok"], blocked["reason"], blocked["base_command_map"]),
                         (False, "blocked_or_stalled", "constant"))
        self.assertNotIn("base_command_map_check", blocked)
        self.assertFalse(ex.constant_map_contradicted)
        after, log = self.drive(ex, xy=[0.1, 0.3])
        self.assertTrue(after["ok"], after)
        self.assertNotIn("base_command_map", after)
        self.assertEqual((log, set(ex.step_parts)), ("", {"motion", "post_motion_hold"}))
        self.assertEqual(walled.steps, blocked["steps"] + after["steps"] + 2 * M.BASE_HOLD_STEPS)

    def test_without_the_switch_a_failed_drive_reports_no_map(self):
        walled = WalledBase(0.15, lateral_sign=-1.0)
        ex = sim_executor(walled)
        blocked, _ = self.drive(ex, xy=[0.5, 0.1])
        self.assertFalse(blocked["ok"])
        self.assertFalse({"base_command_map", "base_command_map_check"} & set(blocked))
        self.assertFalse(ex.constant_map_contradicted)

    def test_the_margins_and_the_frame_of_the_check(self):
        check, heading = M.constant_map_contradiction, 1.0
        c, s = math.cos(heading), math.sin(heading)

        def world(forward, left):  # a base-frame offset from the start pose, in world coordinates
            return [forward * c - left * s, forward * s + left * c]
        start, goal = [0.0, 0.0], world(0.0, 0.5)                 # the goal 0.5 m left of the base
        self.assertIsNone(check(start, heading, goal, None, world(0.0, -0.019), 0.0))   # within the margin
        found = check(start, heading, goal, None, world(0.0, -0.021), 0.0)
        self.assertEqual((found["desired_direction"], found["goal_distance_m"]), ([0.0, 1.0], [0.5, 0.521]))
        np.testing.assert_allclose(found["displacement_m"], [0.0, -0.021], atol=1e-4)
        self.assertAlmostEqual(found["along_desired_m"], -0.021, places=4)
        # A displacement against the goal direction always ends farther from the goal: a forward part does not hide it.
        self.assertIsNotNone(check(start, heading, goal, None, world(0.3, -0.019), 0.0))
        self.assertIsNone(check(start, heading, goal, None, world(0.3, 0.2), 0.0))      # closer: not contradicted
        # Farther from the goal than at the start by more than the margin, here without moving against it: sideways.
        ahead = world(0.5, 0.0)
        self.assertIsNone(check(start, heading, ahead, None, world(0.0, 0.14), 0.0))     # 0.0194 m farther
        sideways = check(start, heading, ahead, None, world(0.0, 0.146), 0.0)            # 0.0209 m farther
        self.assertEqual((sideways["goal_distance_m"], sideways["along_desired_m"]), ([0.5, 0.5209], 0.0))
        # The turn: the measured heading change against a non-zero commanded turn (wrapped as the drive turns).
        self.assertIsNone(check(start, heading, None, heading + 0.5, start, -0.049))
        turned = check(start, heading, None, heading + 0.5, start, -0.051)
        self.assertEqual((turned["desired_direction"], turned["commanded_turn_rad"], turned["turn_rad"]),
                         (None, 0.5, -0.051))
        self.assertEqual(check(start, heading, None, heading + 0.5 + 2 * math.pi, start, -0.06)["commanded_turn_rad"],
                         0.5)
        # Summed per control step, a turn past half a revolution keeps its sign (wrapped it would read +2.78 rad).
        self.assertEqual(check(start, heading, None, heading + 0.2, start, -3.5)["turn_rad"], -3.5)
        self.assertIsNone(check(start, heading, None, None, start, -1.0))      # no heading goal
        self.assertIsNone(check(start, heading, None, heading, start, -1.0))   # no commanded turn
        # The goal at the start has no direction, but a drive that ends 0.5 m from it moved 0.5 m away.
        held = check(start, heading, start, None, world(-0.5, 0.0), 0.0)
        self.assertEqual((held["desired_direction"], held["along_desired_m"], held["goal_distance_m"]),
                         (None, None, [0.0, 0.5]))


class CarryRuleTests(unittest.TestCase):
    def drive(self, economy, gripper_cmd, width):
        sim = SimBase(width=width)
        ex = sim_executor(sim, gripper_cmd=gripper_cmd, step_economy=economy)
        ex.base_map = M.constant_base_map()
        with contextlib.redirect_stderr(io.StringIO()):
            return ex.base_goal(xy=[0.2, 0.0])["motion_profile"]

    def test_the_carry_profile_needs_the_jaws_to_hold_something(self):
        for gripper_cmd, width, mode, reason in ((1.0, 0.001, "free", "closed_empty"), (1.0, 0.03, "carry", "holding"),
                                                  (-1.0, 0.078, "free", "gripper_open")):
            with self.subTest(reason=reason):
                profile = self.drive(True, gripper_cmd, width)
                self.assertEqual((profile["mode"], profile["reason"]), (mode, reason))
        self.assertEqual(self.drive(False, 1.0, 0.001), M.motion_profile(True))   # without the switch: closed = carry

    def test_tuck_rule(self):
        self.assertEqual(tuck_decision(True, True, False, 0.1, 0.5, holding=False), (False, "closed_empty_small_turn"))
        self.assertEqual(tuck_decision(True, True, False, 0.1, 0.5, holding=True), (True, None))
        self.assertEqual(tuck_decision(True, True, False, 0.5, 0.5, holding=False), (True, None))     # a large turn
        self.assertEqual(tuck_decision(True, True, False, 0.1, 0.5), (True, None))                    # without economy
        self.assertEqual(tuck_decision(True, False, False, 0.1, 0.5, holding=False), (False, "gripper_open_small_turn"))
        self.assertEqual(tuck_decision(True, True, True, 0.1, 0.5, holding=True), (False, "fixture_handle_grasp"))

    def test_base_stages_tuck_only_while_holding(self):
        def run(economy, holding):
            ex = _FakeExecutor(holding=holding)
            ex.gripper_cmd, ex.step_economy = 1.0, economy           # commanded closed; holding() per the jaws
            return StageRunner(ex).execute([{"kind": "base", "delta": {"forward": 0.5}}])["stages"][0]["tuck"], ex.calls
        tuck, calls = run(True, False)
        self.assertEqual((tuck["applied"], tuck["skipped"]), (False, "closed_empty_small_turn"))
        self.assertNotIn(("tuck",), calls)
        self.assertTrue(run(True, True)[0]["applied"])
        self.assertTrue(run(False, False)[0]["applied"])            # without the switch a closed gripper tucks

    def test_the_preview_predicts_the_same_tuck(self):
        def tucked(stages, economy, holding=False):
            ex = _FakeExecutor(holding=holding)
            ex.gripper_cmd, ex.step_economy, ex.kin, ex.torso_height = 1.0, economy, _PreviewKinematics(), lambda: 0.1
            StageRunner(ex).preview(stages)
            mount = np.array(ex.mount()[:2])
            # A tuck target lies TUCK_RADIUS_M from the arm mount; the fake grip site and every stage target 0.5 m.
            return any(abs(float(np.linalg.norm(np.array(target[:2]) - mount)) - M.TUCK_RADIUS_M) < 1e-3
                       for target in ex.kin.targets)
        base = {"kind": "base", "delta": {"forward": 0.5}}
        self.assertFalse(tucked([base], True))                       # closed on nothing (measured now)
        self.assertTrue(tucked([base], True, holding=True))
        self.assertTrue(tucked([base], False))                        # without the switch: closed is carrying
        press = {"kind": "press", "position_m": [1.0, 0.0, 0.9], "normal": [0, 0, 1]}
        grasp = {"kind": "grasp", "position_m": [1.0, 0.0, 0.9]}
        self.assertFalse(tucked([press, base], True, holding=True))  # a press closes on nothing
        self.assertTrue(tucked([grasp, base], True))                 # a grasp holds


if __name__ == "__main__":
    unittest.main()
