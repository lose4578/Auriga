"""robocasa.carry_safety: executor rules that keep a held object in the jaws, each in the contract and in the receipts.

Covered on the real MotionExecutor and StageRunner over simulated physics (tests/robocasa_motion_sim.py: a holonomic
base under the measured command convention, a grip site that follows the arm commands and scripted finger openings):
the carry gate (a grip_shift warning, a finger opening at the gate below 0.9 x the grasp's reference width, the close's
or the one a grasp stage's lift re-recorded, a loss report, also across a re-close in the air, and a hold no close
recorded) refuses a base stage before it moves unless accept_insecure_grasp; the carry check fails on a grip_shift by
default; the first grip_shift warning from the tuck on stops a carrying drive, which brakes; the carry drive keeps its
measured yaw rate at or below the cap; the guard reads holds, waits, backoffs and the torso; a narrow grasp's default
drop threshold is half its width; a loss that settles above empty_below_m is a partial_loss; a loss decided in the
hold before a gripper command (a place's or a ratchet's release) keeps the jaws closed; every stage and program end
while holding reports the grasp; a loss decided before a cancellation or the episode's end is reported on the stage
that stopped; shift_warn_m 0 is refused for an object grasp, and a raised shift_warn_m or empty_below_m is a safety
override; a twist never ratchets the jaws open on a held object. Without the switch each scenario runs as before (the
parity and compliant goldens are checked by their own tests). Then the switch's plumbing: configuration, worker command
line, worker refusals and the tool contract. CPU only.
"""
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import threading
import unittest

import numpy as np

from auriga.core.config import ROBOCASA_COMPLIANT_SETTINGS, Config, ConfigError, robocasa_compliance_violations
from auriga.robot.backends.robocasa import motion as M
from auriga.robot.backends.robocasa import stages as S
from auriga.robot.backends.robocasa import worker
from auriga.robot.backends.robocasa.stages import SAFETY_EFFECTS, StageRunner
from robocasa_motion_sim import SimBase, sim_executor
from test_config import COMPLIANT_V2, ROBOCASA_BACKEND, robocasa_file, with_setting
from test_robocasa_worker import WorkerCase

ROOT = Path(__file__).resolve().parents[1]
GRASP = 0.05
# A close from an open gripper that settles at GRASP: the opening before the close, the ramp, then settled readings.
CLOSE = [0.078, 0.06, GRASP, GRASP, GRASP, GRASP, GRASP, GRASP]
CLOSE_STAGE = {"kind": "gripper", "command": "close"}
DRIVE = {"kind": "base", "delta": {"forward": 0.3}, "tuck": False, "carry_check": {"enabled": False}}
REL = {"kind": "move_relative", "delta_m": [0.05, 0.0, 0.0]}


class CarrySim(SimBase):
    """SimBase (holonomic base, the measured command convention) with a grip site that moves half of each commanded OSC
    delta per control step, a torso that rises 0.01 m per unit command and step, and scripted finger openings: one
    reading consumed per control step, the last one stays (``more`` appends readings later). ``grippers`` records the
    gripper command of every control step."""

    def __init__(self, widths=(0.078,), **base):
        self.readings = list(widths)
        super().__init__(**base)
        self.p, self.R, self.torso, self.grippers = np.array([0.5, 0.0, 1.0]), np.eye(3), 0.1, []

    @property
    def width(self):
        return self.readings[0]

    @width.setter
    def width(self, value):  # SimBase sets a fixed width; the script decides here
        pass

    def more(self, widths):
        self.readings = self.readings[:1] + list(widths)

    def step(self, action):
        super().step(action)
        a = np.asarray(action, float)
        self.p = self.p + 0.5 * a[0:3] * M.POS_SCALE
        self.R = M.rot_from_vec(0.5 * a[3:6] * M.ROT_SCALE) @ self.R
        self.torso += 0.01 * a[10]
        self.grippers.append(float(a[6]))
        if len(self.readings) > 1:
            self.readings.pop(0)


class LaggedYawBase(CarrySim):
    """CarrySim whose yaw rate follows a first-order lag (share ``lag`` per control step) toward ``gain`` x the steady
    response of the yaw command in motion.BASE_YAW_TABLE, the response the base_goal feedforward inverts."""

    def __init__(self, gain, lag, widths):
        super().__init__(widths)
        self.gain, self.lag, self.rate = gain, lag, 0.0

    def step(self, action):
        command = float(np.asarray(action, float)[9])
        steady = math.copysign(float(np.interp(abs(command), M.BASE_YAW_TABLE[1], M.BASE_YAW_TABLE[0])), command)
        self.rate += self.lag * (self.gain * steady - self.rate)
        super().step(np.concatenate([np.asarray(action, float)[:9], [0.0], np.asarray(action, float)[10:]]))
        self.heading = math.atan2(math.sin(self.heading + self.dt * self.rate), math.cos(self.heading + self.dt * self.rate))


class LiftSettleSim(CarrySim):
    """CarrySim whose fingers read open (0.078 m) until the gripper is commanded closed and then ``closed`` in order,
    one reading per control step from the first closed one (the last one stays; ``more`` replaces those not read
    yet), with the grip site pointing down as a top-down grasp holds it."""

    def __init__(self, closed):
        super().__init__([0.078])
        self.closed, self.closed_steps = list(closed), 0
        self.R = M.rot_from_vec(np.array([math.pi, 0.0, 0.0]))

    @property
    def width(self):
        return 0.078 if self.closed_steps == 0 else self.closed[min(self.closed_steps, len(self.closed)) - 1]

    @width.setter
    def width(self, value):
        pass

    def more(self, widths):
        self.closed = self.closed[:self.closed_steps] + list(widths)

    def step(self, action):
        super().step(action)
        self.closed_steps = self.closed_steps + 1 if self.grippers[-1] > 0 else 0


def executor(widths=(0.078,), safety=True, sim=None, **attributes):
    """The real MotionExecutor on a CarrySim (``sim``, or one reading ``widths``), its base command map known (no
    calibration probe); the scratch kinematics of a joint path pose every waypoint at the measured grip site."""
    sim = CarrySim(widths) if sim is None else sim
    ex = sim_executor(sim, carry_safety=safety, pose=lambda q: (sim.p.copy(), sim.R.copy()), **attributes)
    ex.tcp = lambda: (sim.p.copy(), sim.R.copy())
    ex.mount = lambda: np.array([0.3, 0.0, 0.8])
    ex.torso_height = lambda: sim.torso
    ex.base_map = dict(direction=np.eye(2), yaw_sign=1.0)
    return ex, sim


def grasped(widths_after, safety=True, close=CLOSE, **attributes):
    """An executor whose gripper closed on an object (GRASP wide, from an open gripper); the control steps after the
    close read ``widths_after`` in order."""
    ex, sim = executor(close, safety, **attributes)
    out = StageRunner(ex).execute([CLOSE_STAGE])
    assert out["status"] == "completed" and out["stages"][0]["holding_likely"], out
    sim.more(widths_after)
    return ex, sim


def run(ex, *stages, **options):
    return StageRunner(ex).execute(list(stages), **options)


class CarryGateTests(unittest.TestCase):
    def test_a_grip_shift_since_the_close_refuses_the_drive_before_it_moves(self):
        ex, sim = grasped([GRASP] * 2 + [0.046] * 50)
        self.assertEqual(run(ex, REL)["status"], "completed")
        self.assertEqual(len(ex.grip_shifts), 1)
        steps = sim.steps
        out = run(ex, dict(DRIVE, carry_check={}))
        stage = out["stages"][0]
        self.assertEqual((out["status"], stage["ok"], stage["reason"]), ("failed", False, "insecure_grasp_for_carry"))
        self.assertEqual(sim.steps, steps)                                   # nothing moved: no lift, tuck or drive
        gate = stage["carry_gate"]
        self.assertEqual((gate["failed"], gate["grip_shift_warnings"], gate["refused"]), (["grip_shift"], 1, True))
        self.assertEqual((gate["reference_width_m"], gate["finger_opening_m"], gate["ratio_limit"]),
                         (GRASP, 0.046, M.CARRY_GATE_OPENING_RATIO))
        self.assertEqual((gate["opening_ratio"], gate["loss_reports"], gate["re_closes_in_air"]), (0.92, [], 0))
        self.assertEqual(stage["grip"]["grip_shifts"], 1)
        # Without the switch the same history drives.
        ex, sim = grasped([GRASP] * 2 + [0.046] * 50, safety=False)
        run(ex, REL)
        self.assertTrue(run(ex, DRIVE)["stages"][0]["ok"])

    def test_a_narrowing_below_the_ratio_without_any_warning_refuses_it(self):
        # 20 mm grasp narrowing 2.5 mm: under the 3 mm shift warning, below 0.9 x its reference width (a gripper
        # close: the close's).
        close = [0.078, 0.04, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02]
        ex, sim = grasped([0.02] * 2 + [0.0175] * 80, close=close)
        run(ex, REL)
        self.assertEqual(ex.grip_shifts, [])
        stage = run(ex, DRIVE)["stages"][0]
        self.assertEqual((stage["reason"], stage["carry_gate"]["failed"]), ("insecure_grasp_for_carry", ["narrowed"]))
        self.assertEqual((stage["carry_gate"]["opening_ratio"], stage["carry_gate"]["finger_opening_m"]),
                         (0.875, 0.0175))
        self.assertNotIn("lowest_finger_opening_m", stage["carry_gate"])
        # The opening at the gate counts, as the drop evidence measured it: a narrowing that has recovered since (the
        # move's 4 steps read 0.0175 twice, its 2 hold steps 0.02 again) without a grip_shift warning drives.
        ex, sim = grasped([0.02, 0.0175, 0.0175] + [0.02] * 80, close=close)
        run(ex, REL)
        self.assertEqual(ex.grip_shifts, [])
        stage = run(ex, DRIVE)["stages"][0]
        self.assertTrue(stage["ok"])
        self.assertNotIn("carry_gate", stage)

    def test_the_reference_is_the_width_a_grasp_stage_re_records_after_its_lift(self):
        # A rim closed at 11.6 mm settles at 9.0 mm while the lift takes its weight (2.6 mm, under the 3 mm shift
        # warning): the grasp stage re-arms the guard at 9.0 mm, and the gate measures from there, as the drop evidence
        # did. Measured from the close (ratio 0.776) every drive of this grasp would be refused.
        def lift_grasped(safety=True):
            sim = LiftSettleSim([0.06] + [0.0116] * 8 + [0.0105, 0.0095] + [0.009] * 600)
            ex, sim = executor(safety=safety, sim=sim)
            stage = run(ex, {"kind": "grasp", "position_m": [0.55, 0.0, 0.95]})["stages"][0]
            close = [step for step in stage["steps"] if step["step"] == "close"][0]
            self.assertEqual((stage["ok"], close["finger_opening_m"], stage["grasp_width_m"]), (True, 0.0116, 0.009))
            self.assertEqual(ex.grip_shifts, [])
            return ex, sim, stage
        ex, sim, stage = lift_grasped()
        self.assertEqual((ex.hold_record["reference_width_m"], stage["grip"]["reference_width_m"]), (0.009, 0.009))
        self.assertEqual((stage["grip"]["narrowing_m"], stage["grip"]["opening_ratio"]), (0.0, 1.0))
        drive = run(ex, DRIVE)["stages"][0]
        self.assertTrue(drive["ok"])
        self.assertNotIn("carry_gate", drive)
        # A narrowing below 0.9 x the re-recorded width (1.1 mm, still under the shift warning) is refused, and a
        # re-close in the air keeps the reference: the narrowing stays in the grasp's history.
        sim.more([0.0079] * 600)
        run(ex, {"kind": "wait", "steps": 3})
        for re_closes in (0, 1):
            with self.subTest(re_closes=re_closes):
                if re_closes:
                    self.assertTrue(run(ex, CLOSE_STAGE)["stages"][0]["holding_likely"])
                gate = run(ex, DRIVE)["stages"][0]["carry_gate"]
                self.assertEqual((gate["failed"], gate["reference_width_m"], gate["finger_opening_m"],
                                  gate["opening_ratio"], gate["re_closes_in_air"]),
                                 (["narrowed"], 0.009, 0.0079, 0.878, re_closes))
        # Without the switch the same grasp drives either way.
        ex, sim, stage = lift_grasped(safety=False)
        self.assertIsNone(ex.hold_record)
        self.assertTrue(run(ex, DRIVE)["stages"][0]["ok"])

    def test_a_loss_report_survives_a_re_close_in_the_air(self):
        # The opening falls below the drop threshold (25 mm) and settles at 20 mm: a partial loss, still held.
        ex, sim = grasped([0.02] * 200)
        out = run(ex, REL)
        self.assertEqual(out["stages"][0]["reason"], "partial_loss_during_move_relative")
        self.assertTrue(ex.holding())
        out = run(ex, CLOSE_STAGE)                                          # re-close while closed: the same grasp
        self.assertTrue(out["stages"][0]["holding_likely"])
        gate = run(ex, DRIVE)["stages"][0]["carry_gate"]
        self.assertEqual(gate["failed"], ["narrowed", "loss_reported"])     # a drop reading is no grip_shift
        self.assertEqual((gate["re_closes_in_air"], gate["reference_width_m"]), (1, GRASP))  # kept by both re-arms
        self.assertEqual([(row["outcome"], row["detected_in"]) for row in gate["loss_reports"]],
                         [("partial_loss", "motion")])
        # A close from an open gripper starts a new grasp with an empty history.
        run(ex, {"kind": "gripper", "command": "open"})
        sim.more([0.078, 0.05] + [0.03] * 60)
        run(ex, CLOSE_STAGE)
        self.assertEqual(ex.hold_record["reference_width_m"], 0.03)
        self.assertTrue(run(ex, DRIVE)["stages"][0]["ok"])

    def test_accept_insecure_grasp_drives_and_says_so(self):
        ex, sim = grasped([GRASP] * 2 + [0.046] * 200)
        run(ex, REL)
        stage = run(ex, dict(DRIVE, accept_insecure_grasp=True))["stages"][0]
        self.assertTrue(stage["ok"])
        self.assertEqual((stage["carry_gate"]["refused"], stage["carry_gate"]["overridden_by"]),
                         (False, "accept_insecure_grasp"))
        self.assertEqual(stage["effective_params"]["accept_insecure_grasp"], True)
        self.assertEqual([line["field"] for line in stage["safety_overrides"]],
                         ["accept_insecure_grasp", "carry_check.enabled"])
        self.assertEqual(stage["safety_overrides"][0], dict(field="accept_insecure_grasp", default=False, used=True,
                                                            effect=SAFETY_EFFECTS["accept_insecure_grasp"]))

    def test_a_hold_no_close_recorded_is_refused_until_a_close_records_it(self):
        # A move_relative with gripper 'open' lets go on purpose (the grasp and its guard end), and the hold after the
        # motion closes the fingers on the object again: something is held, but no close recorded it.
        ex, sim = grasped([GRASP] * 400)
        run(ex, dict(REL, gripper="open"))
        self.assertTrue(ex.holding())
        self.assertIsNone(ex.hold_record)
        self.assertIsNone(ex.grasp_width)
        steps = sim.steps
        stage = run(ex, dict(DRIVE, carry_check={}))["stages"][0]
        self.assertEqual((stage["reason"], stage["carry_gate"]), ("insecure_grasp_for_carry", dict(
            failed=["no_grasp_record"], finger_opening_m=GRASP, refused=True)))
        self.assertEqual(sim.steps, steps)                                   # nothing moved
        self.assertEqual(stage["grip"]["grasp_width_m"], None)
        # The override drives and says so.
        stage = run(ex, dict(DRIVE, accept_insecure_grasp=True))["stages"][0]
        self.assertTrue(stage["ok"])
        self.assertEqual((stage["carry_gate"]["failed"], stage["carry_gate"]["refused"]), (["no_grasp_record"], False))
        self.assertEqual(stage["safety_overrides"][0]["field"], "accept_insecure_grasp")
        # A close records the grasp (a re-close in the air starts one when none is recorded) and arms its guard.
        run(ex, CLOSE_STAGE)
        self.assertEqual((ex.hold_record["reference_width_m"], ex.grasp_width), (GRASP, GRASP))
        self.assertTrue(run(ex, DRIVE)["stages"][0]["ok"])
        # Without the switch the same history drives.
        ex, sim = grasped([GRASP] * 400, safety=False)
        run(ex, dict(REL, gripper="open"))
        self.assertTrue(run(ex, DRIVE)["stages"][0]["ok"])

    def test_a_clean_grasp_an_open_gripper_and_a_fixture_handle_are_not_gated(self):
        ex, sim = grasped([GRASP] * 200)
        run(ex, REL)
        stage = run(ex, DRIVE)["stages"][0]
        self.assertTrue(stage["ok"])
        self.assertNotIn("carry_gate", stage)
        ex, sim = executor([0.078])
        self.assertTrue(run(ex, DRIVE)["stages"][0]["ok"])
        ex, sim = executor(CLOSE + [GRASP] * 2 + [0.046] * 200)
        run(ex, dict(CLOSE_STAGE, grip_target="fixture_handle"))
        run(ex, REL)
        self.assertTrue(run(ex, DRIVE)["stages"][0]["ok"])


class CarryCheckAndDriveStopTests(unittest.TestCase):
    def test_the_carry_check_fails_on_a_grip_shift_by_default(self):
        # A clean history, then a shift while the check lifts and holds: no drive.
        ex, sim = grasped([GRASP] * 4 + [0.046] * 200)
        stage = run(ex, {"kind": "base", "delta": {"forward": 0.3}, "tuck": False})["stages"][0]
        self.assertEqual(stage["reason"], "insecure_grasp_for_carry")
        self.assertEqual((stage["carry_check"]["grip_shifted"], stage["carry_check"]["settings"]["fail_on_grip_shift"]),
                         (True, True))
        self.assertNotIn("carry_gate", stage)
        # An explicit false drives and is a safety override.
        ex, sim = grasped([GRASP] * 4 + [0.046] * 200)
        stage = run(ex, {"kind": "base", "delta": {"forward": 0.3}, "tuck": False,
                         "carry_check": {"fail_on_grip_shift": False}})["stages"][0]
        self.assertTrue(stage["ok"])
        self.assertEqual(stage["safety_overrides"], [dict(field="carry_check.fail_on_grip_shift", default=True,
                                                          used=False,
                                                          effect=SAFETY_EFFECTS["carry_check_fail_on_grip_shift"])])
        self.assertEqual(S.carry_settings({}, True), dict(enabled=True, lift_m=M.CARRY_LIFT_M, fail_on_grip_shift=False))

    def test_the_first_grip_shift_in_a_drive_stops_it_with_braking(self):
        drive = {"kind": "base", "delta": {"forward": 1.0}, "tuck": False, "carry_check": {"enabled": False}}
        ex, sim = grasped([GRASP] * 25 + [0.046] * 400)
        stage = run(ex, drive)["stages"][0]
        self.assertEqual((stage["ok"], stage["reason"]), (False, "grip_slipping"))
        slip = stage["grip_slipping"]
        self.assertEqual((slip["grip_shift_warnings"], slip["grip_shift_stop_after"], slip["gripper"]), (1, 1, "closed"))
        self.assertGreater(stage["braking_steps"], 0)
        self.assertLess(stage["base_xy"][0], 0.8)                           # stopped well short of the 1 m goal
        self.assertTrue(all(command > 0 for command in sim.grippers))      # the jaws never opened
        self.assertEqual(stage["safety_overrides"][0]["field"], "carry_check.enabled")
        self.assertIsNone(ex.shift_stop)
        # Without the switch the drive goes on to its goal.
        ex, sim = grasped([GRASP] * 25 + [0.046] * 400, safety=False)
        stage = run(ex, drive)["stages"][0]
        self.assertTrue(stage["ok"])
        self.assertNotIn("braking_steps", stage)

    def test_a_warning_in_the_tuck_stops_the_stage_before_the_drive(self):
        ex, sim = grasped([GRASP] * 2 + [0.046] * 400)
        ex.mount = lambda: np.array([0.0, 0.0, 0.8])                        # grip site 0.5 m out: the tuck pulls in
        stage = run(ex, {"kind": "base", "delta": {"forward": 0.5}, "carry_check": {"enabled": False}})["stages"][0]
        self.assertEqual(stage["reason"], "grip_slipping")
        self.assertIn("grip_slipping", stage)
        self.assertEqual(sim.xy.tolist(), [0.0, 0.0])                      # the base never drove


class YawRateCapTests(unittest.TestCase):
    def peak(self, safety, turn=1.57):
        ex, sim = grasped([GRASP] * 600, safety=safety)
        stage = run(ex, {"kind": "base", "delta": {"yaw_rad": turn}, "tuck": False,
                         "carry_check": {"enabled": False}})["stages"][0]
        self.assertTrue(stage["ok"], stage)
        self.assertEqual(stage["motion_profile"]["mode"], "carry")
        return stage["peak_yaw_rate_rps"], stage["steps"]

    def test_the_carry_drive_keeps_its_measured_yaw_rate_at_the_cap(self):
        # The simulated base turns 1.33 rad/s per unit command, faster than the response table the feedforward inverts,
        # as the simulator's carry turns did (measured peaks 0.547 to 0.60 against the 0.5 cap).
        cap = M.BASE_CARRY["yaw_rate"]
        for turn in (0.8, 1.57, 3.1):
            with self.subTest(turn=turn):
                before, steps_before = self.peak(False, turn)
                after, steps_after = self.peak(True, turn)
                self.assertGreater(before, cap + 0.05)
                self.assertLessEqual(after, cap + 0.002)
                self.assertLess(steps_after, 1.3 * steps_before)

    def test_the_cap_holds_on_lagged_bases_that_over_or_under_respond(self):
        # A first-order lag toward gain x the response table the feedforward inverts: gain 1.14 with a two-step lag
        # reproduces the 0.547 rad/s plateau the proportional loop alone reached on the simulator's carry turns.
        cap = M.BASE_CARRY["yaw_rate"]
        for gain in (0.9, 1.14, 1.4):
            for lag in (1.0, 0.5, 0.25):
                for safety in (False, True):
                    with self.subTest(gain=gain, lag=lag, safety=safety):
                        sim = LaggedYawBase(gain, lag, [GRASP] * 800)
                        ex = sim_executor(sim, carry_safety=safety, gripper_cmd=1.0)
                        ex._arm(GRASP)
                        ex.base_map = dict(direction=np.eye(2), yaw_sign=1.0)
                        out = ex.base_goal(yaw=1.57)
                        self.assertTrue(out["ok"], out)
                        if safety:
                            self.assertLessEqual(out["peak_yaw_rate_rps"], cap + 0.001)
                        elif (gain, lag) == (1.14, 0.5):
                            self.assertAlmostEqual(out["peak_yaw_rate_rps"], 0.547, places=3)

    def test_free_drives_and_the_switch_off_are_unchanged(self):
        def free(safety):
            ex, sim = executor([0.078], safety)
            return run(ex, {"kind": "base", "delta": {"yaw_rad": 1.57}})["stages"][0]
        on, off = free(True), free(False)
        self.assertEqual(on["motion_profile"]["mode"], "free")
        self.assertEqual({k: v for k, v in on.items()}, {k: v for k, v in off.items()})


class DetectionTests(unittest.TestCase):
    def test_a_loss_during_a_wait_is_reported(self):
        stages = [{"kind": "wait", "steps": 20}]
        ex, sim = grasped([GRASP] * 5 + [0.001] * 50)
        stage = run(ex, *stages)["stages"][0]
        self.assertEqual((stage["ok"], stage["reason"], stage["grip_loss"]),
                         (False, "grip_lost_during_wait", "object_dropped"))
        check = stage["grip_loss_check"]
        self.assertEqual((check["outcome"], check["detected_in"], check["settle_steps"]), ("lost", "wait", 0))
        self.assertEqual((check["drop_below_m"], check["grasp_width_m"]), (0.025, GRASP))
        self.assertNotIn("grip", stage)                                     # nothing is held any more
        ex, sim = grasped([GRASP] * 5 + [0.001] * 50, safety=False)
        self.assertEqual(run(ex, *stages)["stages"][0], dict(index=0, kind="wait", ok=True))

    def test_a_loss_during_the_backoff_after_a_blocked_move_is_reported(self):
        ex, sim = grasped([GRASP] * 30 + [0.001] * 200)
        sim_step = sim.step

        def blocked(action):           # the grip site does not follow arm commands: every move stalls
            p = sim.p.copy()
            sim_step(action)
            sim.p = p
        sim.step = blocked
        stage = run(ex, REL)["stages"][0]
        self.assertEqual(stage["reason"], "grip_lost_during_move_relative")
        self.assertEqual((stage["reason_before_loss"], stage["grip_loss_check"]["detected_in"]),
                         ("blocked_or_stalled", "backoff"))
        self.assertIn("backoff", stage)
        ex, sim = grasped([GRASP] * 30 + [0.001] * 200, safety=False)
        sim_step = sim.step
        sim.step = blocked
        stage = run(ex, REL)["stages"][0]
        self.assertEqual(stage["reason"], "blocked_or_stalled")             # the loss in the backoff went unreported
        self.assertNotIn("grip_loss", stage)

    def test_the_torso_reads_the_guard_and_stops_on_a_loss(self):
        ex, sim = grasped([GRASP] * 3 + [0.001] * 50)
        stage = run(ex, {"kind": "torso", "height_m": 0.3})["stages"][0]
        self.assertEqual((stage["reason"], stage["grip_loss_check"]["detected_in"]), ("grip_lost_during_torso", "motion"))
        self.assertEqual(stage["steps"], 6)                                  # the third reading below decides it
        self.assertLess(sim.torso, 0.2)
        ex, sim = grasped([GRASP] * 3 + [0.001] * 50, safety=False)
        stage = run(ex, {"kind": "torso", "height_m": 0.3})["stages"][0]
        self.assertTrue(stage["ok"])
        self.assertNotIn("reason", stage)

    def test_no_motion_of_the_stage_runs_after_a_loss_decided_in_a_hold(self):
        # A place whose preplace (2 steps) and its hold (2 steps) read the collapse: decided in the hold, so the lower
        # never runs and the gripper never opens.
        ex, sim = grasped([GRASP] + [0.001] * 200)
        stage = run(ex, {"kind": "place", "position_m": [0.5, 0.0, 0.9]})["stages"][0]   # keeps the grip orientation
        self.assertEqual(stage["reason"], "grip_lost_during_place")
        self.assertEqual([step["step"] for step in stage["steps"]], ["preplace", "lower"])
        self.assertEqual(stage["grip_loss_check"]["detected_in"], "post_motion_hold")
        self.assertEqual((stage["steps"][1]["reason"], stage["steps"][1]["steps"]), ("grip_lost", 0))
        self.assertTrue(all(command > 0 for command in sim.grippers))

    def test_a_loss_decided_in_the_hold_before_a_gripper_command_keeps_the_jaws_closed(self):
        # Without step economy every motion holds 2 steps after it. When the third reading below the drop threshold
        # falls on the last of them, the loss is decided before the next sub-step, here a gripper command: a place's
        # release, or a ratchet's release after its first turn. The jaws stay closed, nothing later of the stage runs,
        # and the stage reports the loss.
        place = {"kind": "place", "position_m": [0.5, 0.0, 0.9], "release_without_contact": True}  # no probe: free air
        twist = {"kind": "twist", "angle_deg": 120}

        def scenario(stage, grip_target, opened_at=None):
            ex, sim = executor(CLOSE + [GRASP] * 2000)
            run(ex, dict(CLOSE_STAGE, grip_target=grip_target))
            if opened_at is not None:  # the readings collapse on the last three steps before the gripper opened
                sim.more([GRASP] * (opened_at - 3) + [0.001] * 400)
            before = len(sim.grippers)
            row = run(ex, stage)["stages"][0]
            commands = sim.grippers[before:]
            return row, next((k for k, command in enumerate(commands) if command < 0), None)

        for stage, grip_target, opens in ((place, "object", "release"), (twist, "fixture_handle", "ratchet")):
            with self.subTest(opens=opens):
                row, opened_at = scenario(stage, grip_target)
                self.assertTrue(row["ok"])
                self.assertIsNotNone(opened_at)                               # the jaws open there when nothing is lost
                row, opened = scenario(stage, grip_target, opened_at)
                self.assertIsNone(opened)                                     # the jaws never opened
                self.assertEqual((row["reason"], row["grip_loss_check"]["detected_in"],
                                  row["grip_loss_check"]["outcome"]),
                                 (f"grip_lost_during_{stage['kind']}", "post_motion_hold", "lost"))
                self.assertNotIn("reason_before_loss", row)
                if opens == "release":
                    self.assertEqual([step["step"] for step in row["steps"]], ["preplace", "lower", "release"])
                    self.assertEqual((row["steps"][2]["reason"], row["steps"][2]["gripper_steps"]), ("grip_lost", 0))
                else:
                    self.assertEqual(len(row["rounds_deg"]), 1)                # no regrasp, no second turn

    def test_every_stage_and_program_end_while_holding_reports_the_grasp(self):
        ex, sim = grasped([GRASP] * 2 + [0.046] * 200)
        out = run(ex, REL, {"kind": "wait", "steps": 2})
        expected = dict(finger_opening_m=0.046, grasp_width_m=0.046, reference_width_m=GRASP, narrowing_m=0.004,
                        opening_ratio=0.92, grip_shifts=1, loss_reports=0)
        self.assertEqual(out["stages"][1]["grip"], expected)
        self.assertEqual(out["grip"], expected)
        ex, sim = executor([0.078])
        out = run(ex, {"kind": "wait", "steps": 2})
        self.assertNotIn("grip", out)
        self.assertNotIn("grip", out["stages"][0])
        ex, sim = grasped([GRASP] * 50, safety=False)
        self.assertNotIn("grip", json.dumps(run(ex, REL)))

    def test_a_loss_decided_before_a_cancellation_is_reported_on_the_cancelled_stage(self):
        # The guard decides a loss (a collapse to 20 mm, below the 25 mm drop threshold and above empty_below_m) and a
        # cancellation arrives with the next control step: in the hold after the move, or in the settle the stage runner
        # starts after it. The cancelled stage reports the loss, undecided because the settle could not run, and the
        # next program neither settles it nor reports it as its own.
        # The move runs 3 control steps and holds 2; the third reading below the threshold decides the loss.
        for name, before, executed in (("in the hold after the move", 1, 4), ("in the stage runner's settle", 2, 5)):
            with self.subTest(cancelled=name):
                ex, sim = grasped([GRASP] * before + [0.02] * 300)

                def cancel():
                    if ex.pending_loss is not None:
                        raise RuntimeError("cancelled")
                ex.check_cancelled = cancel
                steps = sim.steps
                out = run(ex, REL)
                self.assertEqual((out["status"], sim.steps - steps), ("stopped", executed))
                stage = out["stages"][0]
                self.assertEqual(stage["reason"], "stopped_by_cancel")
                self.assertEqual(stage["grip_loss_check"], dict(
                    detected_in="post_motion_hold", opening_at_decision_m=0.02, drop_below_m=0.025,
                    grasp_width_m=GRASP, outcome="undecided", interrupted="stopped_by_cancel", finger_opening_m=0.02))
                self.assertIsNone(ex.pending_loss)
                self.assertEqual([row["outcome"] for row in ex.hold_record["losses"]], ["undecided"])
                # The next program: the gate reads the reported loss in the grasp's history; no loss is settled there.
                ex.check_cancelled = None
                stage = run(ex, DRIVE)["stages"][0]
                self.assertEqual(stage["reason"], "insecure_grasp_for_carry")
                self.assertNotIn("grip_loss_check", stage)
                self.assertIn("loss_reported", stage["carry_gate"]["failed"])
                self.assertEqual(stage["carry_gate"]["loss_reports"][0]["outcome"], "undecided")

    def test_a_loss_decided_when_the_episode_ends_is_reported_on_that_stage(self):
        # The episode's native terminal comes with the control step after the decision: no step can settle the loss,
        # so the stage that stopped reports it undecided.
        from auriga.robot.backends.robocasa.termination import NativeEpisodeOver
        ex, sim = grasped([GRASP] + [0.02] * 300)
        sim_step = sim.step

        def ending(action):
            sim_step(action)
            if ex.pending_loss is not None:
                raise NativeEpisodeOver("native_step_limit")
        sim.step = ending
        out = run(ex, REL)
        stage = out["stages"][0]
        self.assertEqual((out["status"], stage["reason"]), ("stopped", S.EPISODE_OVER_STAGE_REASON))
        self.assertEqual((stage["grip_loss_check"]["outcome"], stage["grip_loss_check"]["interrupted"]),
                         ("undecided", S.EPISODE_OVER_STAGE_REASON))
        self.assertIsNone(ex.pending_loss)

    def test_a_loss_in_the_final_hold_is_reported_on_the_last_stage(self):
        # robocasa.step_economy: the move owes its hold; its last two steps and the program's final hold read the
        # collapse, so the final hold decides the loss.
        rel = {"kind": "move_relative", "delta_m": [0.055, 0.0, 0.0]}
        ex, sim = grasped([GRASP] * 200, step_economy=True)
        before = sim.steps
        run(ex, rel)
        moved = sim.steps - before - 2                                       # the move's own steps (2 owed holds)
        ex, sim = grasped([GRASP] * (moved - 2) + [0.001] * 50, step_economy=True)
        out = run(ex, rel)
        self.assertEqual((out["status"], out["failed_stage"], out["completed_stages"]), ("failed", 0, 0))
        stage = out["stages"][0]
        self.assertEqual((stage["reason"], stage["grip_loss_check"]["detected_in"]),
                         ("grip_lost_during_move_relative", "post_motion_hold"))
        self.assertEqual(out["final_hold_steps"], 2)


class LossDecisionTests(unittest.TestCase):
    def test_a_collapse_that_settles_above_empty_is_a_partial_loss(self):
        ex, sim = grasped([0.02] * 200)
        out = run(ex, REL)
        stage = out["stages"][0]
        self.assertEqual((stage["ok"], stage["reason"], stage["finger_opening_m"]),
                         (False, "partial_loss_during_move_relative", 0.02))
        self.assertNotIn("grip_loss", stage)
        check = stage["grip_loss_check"]
        self.assertEqual((check["outcome"], check["settled"], check["opening_at_decision_m"]), ("partial_loss", True, 0.02))
        self.assertEqual(check["armed_thresholds"]["grasp_width_m"], 0.02)  # re-armed at the settled width
        self.assertEqual(stage["grip"]["loss_reports"], 1)
        self.assertEqual(ex.grasp_width, 0.02)
        # The re-armed guard keeps watching: a later collapse to nothing is a loss.
        sim.more([0.001] * 50)
        stage = run(ex, {"kind": "wait", "steps": 10})["stages"][0]
        self.assertEqual((stage["reason"], stage["grip_loss_check"]["outcome"]), ("grip_lost_during_wait", "lost"))
        # Without the switch the same partial collapse is a drop and the guard is gone.
        ex, sim = grasped([0.02] * 200, safety=False)
        stage = run(ex, REL)["stages"][0]
        self.assertEqual((stage["reason"], stage["grip_loss"]), ("grip_lost_during_move_relative", "object_dropped"))
        self.assertIsNone(ex.grasp_width)

    def test_a_falling_object_is_a_loss_once_the_fingers_close(self):
        ex, sim = grasped([0.03, 0.02, 0.015, 0.01, 0.006, 0.003, 0.001])
        stage = run(ex, REL)["stages"][0]
        check = stage["grip_loss_check"]
        self.assertEqual((stage["reason"], check["outcome"], check["opening_at_decision_m"]),
                         ("grip_lost_during_move_relative", "lost", 0.01))
        self.assertLessEqual(check["finger_opening_m"], M.GRIP_EMPTY_BELOW_M)
        self.assertIsNone(ex.grasp_width)

    def test_a_drive_brakes_after_a_loss(self):
        drive = {"kind": "base", "delta": {"forward": 1.0}, "tuck": False, "carry_check": {"enabled": False}}
        ex, sim = grasped([GRASP] * 25 + [0.02] * 400)
        stage = run(ex, drive)["stages"][0]
        self.assertEqual((stage["reason"], stage["grip_loss_check"]["detected_in"]), ("partial_loss_during_base", "motion"))
        self.assertGreater(stage["braking_steps"], 0)

    def test_a_loss_in_the_carry_check_is_decided_like_any_other(self):
        # The check's hold reads the collapse to 20 mm: settled with something between the fingers, so a partial loss
        # (not the check's own drop report) and no drive.
        ex, sim = grasped([GRASP] * 4 + [0.02] * 400)
        stage = run(ex, {"kind": "base", "delta": {"forward": 0.3}, "tuck": False})["stages"][0]
        self.assertEqual((stage["reason"], stage["reason_before_loss"]),
                         ("partial_loss_during_base", "insecure_grasp_for_carry"))
        self.assertEqual((stage["grip_loss_check"]["detected_in"], stage["carry_check"]["grip_lost"]),
                         ("carry_check", True))
        self.assertNotIn("grip_loss", stage)
        self.assertEqual(sim.xy.tolist(), [0.0, 0.0])

    def test_a_loss_during_the_calibration_probe_stops_the_drive_before_it_starts(self):
        ex, sim = grasped([GRASP] + [0.001] * 400)
        ex.base_map = None                                                  # the first drive probes the command map
        with contextlib.redirect_stderr(io.StringIO()):                     # the probe logs its measured map
            stage = run(ex, DRIVE)["stages"][0]
        self.assertEqual((stage["reason"], stage["grip_loss_check"]["detected_in"], stage["steps"]),
                         ("grip_lost_during_base", "base_calibration", 0))

    def test_settle_steps_count_as_their_own_part(self):
        ex, sim = grasped([0.03, 0.024, 0.022, 0.021] + [0.02] * 200)
        ex.step_parts = {}
        runner = StageRunner(ex)
        runner.step_counter = lambda: sim.steps
        stage = runner.execute([REL])["stages"][0]
        self.assertEqual(stage["reason"], "partial_loss_during_move_relative")
        self.assertEqual(stage["native_step_parts"]["grip_loss_settle"], stage["grip_loss_check"]["settle_steps"])
        self.assertEqual(sum(stage["native_step_parts"].values()), stage["native_steps"])


class GripGuardTests(unittest.TestCase):
    def test_a_narrow_grasp_loses_its_object_only_below_half_its_width(self):
        for width, scaled, unscaled in ((0.0088, 0.0044, 0.007), (0.012, 0.006, 0.007), (0.03, 0.015, 0.015),
                                        (0.0185, 0.007, 0.007), (0.05, 0.025, 0.025)):
            with self.subTest(width=width):
                self.assertAlmostEqual(M.grip_drop_width(width, narrow_scaled=True), scaled)
                self.assertAlmostEqual(M.grip_drop_width(width), unscaled)
        close = [0.078, 0.03, 0.0088] + [0.0088] * 6
        for safety, drop in ((True, 0.0044), (False, 0.007)):
            with self.subTest(safety=safety):
                ex, sim = executor(close + [0.0088] * 20, safety)
                stage = run(ex, CLOSE_STAGE)["stages"][0]
                self.assertEqual(stage["armed_thresholds"]["drop_below_m"], drop)
        # A 9 mm rim that settles 2 mm narrower under its weight stays held with the switch (and is a drop without it).
        for safety, reason in ((True, None), (False, "grip_lost_during_move_relative")):
            ex, sim = executor(close, safety)
            run(ex, CLOSE_STAGE)
            sim.more([0.0066] * 50)
            self.assertEqual(run(ex, REL)["stages"][0]["reason"], reason)

    def test_shift_warn_m_zero_is_refused_for_an_object_grasp_only(self):
        bad = dict(CLOSE_STAGE, grip_guard={"shift_warn_m": 0})
        ex, sim = executor([0.078])
        with self.assertRaisesRegex(ValueError, r"^invalid_stage_field:stage_0\.grip_guard\.shift_warn_m \(carry safety"):
            run(ex, bad)
        with self.assertRaisesRegex(ValueError, r"^invalid_stage_field:stage_1\.grip_guard\.shift_warn_m"):
            StageRunner(ex).preview([REL, {"kind": "grasp", "position_m": [1, 0, 1], "grip_guard": {"shift_warn_m": 0.0}}])
        S.carry_safety_fields([dict(bad, grip_target="fixture_handle")], True)
        S.carry_safety_fields([{"kind": "gripper", "command": "open", "grip_guard": {"shift_warn_m": 0}}], True)
        S.carry_safety_fields([bad], False)
        self.assertTrue(worker.request_code(ValueError("invalid_stage_field:stage_0.grip_guard.shift_warn_m (x)")))

    def test_a_weakened_guard_is_a_safety_override_against_the_scaled_default(self):
        close = [0.078, 0.03, 0.0088] + [0.0088] * 12
        ex, sim = executor(close)
        stage = run(ex, dict(CLOSE_STAGE, grip_guard={"drop_below_m": 0.002, "drop_consecutive_steps": 5}))["stages"][0]
        self.assertEqual(stage["safety_overrides"], [
            dict(field="grip_guard.drop_below_m", default=0.0044, used=0.002, effect=SAFETY_EFFECTS["drop_below_m"]),
            dict(field="grip_guard.drop_consecutive_steps", default=3, used=5,
                 effect=SAFETY_EFFECTS["drop_consecutive_steps"])])
        ex, sim = executor(close, safety=False)
        self.assertNotIn("safety_overrides", run(ex, dict(CLOSE_STAGE, grip_guard={"drop_below_m": 0.002}))["stages"][0])
        # A raised shift_warn_m names what it delays under carry safety (on_grip_shift is refused there).
        ex, sim = executor(CLOSE + [GRASP] * 10)
        stage = run(ex, dict(CLOSE_STAGE, grip_guard={"shift_warn_m": 0.01}))["stages"][0]
        self.assertEqual(stage["safety_overrides"], [dict(field="grip_guard.shift_warn_m", default=M.GRIP_SHIFT_WARN_M,
                                                          used=0.01,
                                                          effect=SAFETY_EFFECTS["shift_warn_m_carry_safety"])])
        self.assertIn("carry gate", stage["safety_overrides"][0]["effect"])
        self.assertNotIn("on_grip_shift 'stop'", stage["safety_overrides"][0]["effect"])

    def test_a_raised_empty_threshold_that_hides_a_held_object_is_a_safety_override(self):
        # empty_below_m above the 9 mm the fingers settle at: the close counts as empty, so no grasp is armed or
        # recorded and the gate never reads it; with step economy the drive also takes the free profile (the jaws count
        # as empty), without it the carry profile of a closed gripper. The line says so.
        close = [0.078, 0.03, 0.009] + [0.009] * 400
        for economy, profile in ((False, "carry"), (True, "free")):
            with self.subTest(step_economy=economy):
                ex, sim = executor(close, step_economy=economy)
                stage = run(ex, dict(CLOSE_STAGE, grip_guard={"empty_below_m": 0.01}))["stages"][0]
                self.assertEqual((stage["holding_likely"], stage["empty_grasp"]), (False, True))
                self.assertEqual(stage["safety_overrides"], [dict(
                    field="grip_guard.empty_below_m", default=M.GRIP_EMPTY_BELOW_M, used=0.01,
                    effect=SAFETY_EFFECTS["empty_below_m"])])
                self.assertIsNone(ex.hold_record)
                drive = run(ex, DRIVE)["stages"][0]
                self.assertNotIn("carry_gate", drive)
                self.assertEqual(drive["motion_profile"]["mode"], profile)
        self.assertIn("with step economy the jaws also count as empty for the drive, which takes the free profile",
                      SAFETY_EFFECTS["empty_below_m"])
        # A lowered threshold, the default and the switch off add no line.
        for safety, guard in ((True, {"empty_below_m": 0.002}), (True, {}), (False, {"empty_below_m": 0.01})):
            with self.subTest(safety=safety, guard=guard):
                ex, sim = executor(close, safety)
                self.assertNotIn("safety_overrides", run(ex, dict(CLOSE_STAGE, grip_guard=guard))["stages"][0])

    def test_the_lowered_threshold_still_reports_the_narrowing(self):
        # drop_below_m 1 mm cannot fire on fingers that close to 1 mm, but every narrowing is a grip_shift and the
        # stage end reports the collapse.
        ex, sim = executor(CLOSE)
        run(ex, dict(CLOSE_STAGE, grip_guard={"drop_below_m": 0.001, "empty_below_m": 0.0005}))
        sim.more([GRASP] * 2 + [0.03, 0.01, 0.001] + [0.001] * 50)
        stage = run(ex, REL)["stages"][0]
        self.assertGreaterEqual(len(stage["grip_shift"]), 2)
        self.assertEqual((stage["grip"]["finger_opening_m"], stage["grip"]["narrowing_m"]), (0.001, 0.049))


class HeldTwistTests(unittest.TestCase):
    def twist(self, stage, grip_target="object", safety=True):
        ex, sim = executor(CLOSE + [GRASP] * 2000, safety)
        run(ex, dict(CLOSE_STAGE, grip_target=grip_target))
        before = len(sim.grippers)
        out = run(ex, stage)
        return out, sim.grippers[before:]

    def test_a_held_object_turns_continuously_by_default(self):
        out, grippers = self.twist({"kind": "twist", "angle_deg": 120})
        stage = out["stages"][0]
        self.assertTrue(all(command > 0 for command in grippers))           # the jaws never opened
        self.assertEqual(stage["effective_params"]["chunk_deg"], 0)
        self.assertNotIn("rounds_deg", stage)
        self.assertEqual(stage["ratchet"], dict(applied=False, reason="object_held", chunk_deg=S.TWIST_CHUNK_DEG,
                                                chunk_deg_given=False, turn="continuous", finger_opening_m=GRASP))
        self.assertGreater(stage["swept_deg"], 100)

    def test_an_explicit_ratchet_on_a_held_object_is_refused_before_it_moves(self):
        out, grippers = self.twist({"kind": "twist", "angle_deg": 120, "chunk_deg": 60})
        stage = out["stages"][0]
        self.assertEqual((out["status"], stage["reason"]), ("failed", S.RATCHET_REFUSED))
        self.assertEqual(grippers, [])
        self.assertEqual((stage["ratchet"]["turn"], stage["ratchet"]["chunk_deg_given"]), ("refused", True))
        self.assertTrue(worker.REQUEST_CODE.fullmatch("carry_safety_not_enabled"))

    def test_fixture_handles_small_twists_and_the_switch_off_still_ratchet(self):
        out, grippers = self.twist({"kind": "twist", "angle_deg": 120}, grip_target="fixture_handle")
        self.assertIn("rounds_deg", out["stages"][0])
        self.assertTrue(any(command < 0 for command in grippers))            # the ratchet opened on the knob
        out, grippers = self.twist({"kind": "twist", "angle_deg": 70})        # within chunk_deg + 15: one turn
        self.assertNotIn("ratchet", out["stages"][0])
        out, grippers = self.twist({"kind": "twist", "angle_deg": 120}, safety=False)
        self.assertTrue(any(command < 0 for command in grippers))
        self.assertNotIn("ratchet", out["stages"][0])

    def test_the_preview_marks_the_predicted_decision_and_prices_one_turn(self):
        from test_robocasa_stages import _PreviewKinematics
        ex, sim = executor(CLOSE + [GRASP] * 20)
        run(ex, CLOSE_STAGE)
        ex.kin = _PreviewKinematics()
        runner = StageRunner(ex)
        runner.step_estimates = True
        out = runner.preview([{"kind": "twist", "angle_deg": 120}, {"kind": "twist", "angle_deg": 120, "chunk_deg": 60}])
        rows = out["stages"]
        self.assertEqual([row["ratchet"]["turn"] for row in rows], ["continuous", "refused"])
        self.assertTrue(all(row["ratchet"]["predicted"] for row in rows))
        self.assertNotIn("chunks", rows[0]["estimate_terms"][0])
        self.assertEqual(rows[1]["estimate_terms"][0]["chunks"], 2)


class OffTests(unittest.TestCase):
    def test_the_field_is_refused_without_the_switch(self):
        ex, sim = executor([0.078], safety=False)
        for call in (lambda stages: StageRunner(ex).execute(stages), lambda stages: StageRunner(ex).preview(stages)):
            with self.assertRaisesRegex(ValueError, "^carry_safety_not_enabled$"):
                call([dict(DRIVE, accept_insecure_grasp=True)])
            with self.assertRaisesRegex(ValueError, "^carry_safety_not_enabled$"):
                call([dict(REL, accept_insecure_grasp=True)])               # never ignored, on any kind
        with self.assertRaisesRegex(ValueError, "accept_insecure_grasp"):
            S.validate([dict(DRIVE, accept_insecure_grasp="yes")])
        # With the switch on a misplaced field is ignored like every other optional field.
        ex, sim = executor([0.078])
        out = run(ex, dict(REL, accept_insecure_grasp=True))
        self.assertEqual(out["ignored_fields"], [dict(stage=0, field="accept_insecure_grasp", reason="applies only to base")])

    def test_off_receipts_equal_the_recorded_fixture(self):
        from test_robocasa_clearance import FIXTURE, stage_scenario
        fixture = json.loads(FIXTURE.read_text())["receipts"]
        self.assertEqual(stage_scenario(lambda ex: setattr(ex, "carry_safety", False)), fixture)


def program(stages):
    return dict(type="BackendPrimitiveAction", primitive="robot_stages", args=dict(stages=stages), timeout_s=60)


class PlumbingTests(WorkerCase):
    def setUp(self):
        super().setUp()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.files = Path(temporary.name)

    def test_the_setting_defaults_off_needs_the_current_contract_and_is_free_under_the_profile(self):
        self.assertIn("carry_safety", ROBOCASA_COMPLIANT_SETTINGS)
        self.assertIs(Config.from_dict({'backend': ROBOCASA_BACKEND}).robocasa.carry_safety, False)
        for name in ('robocasa-v1-parity.json', 'robocasa.json', 'robocasa-rules.json', 'robocasa-horizon.json'):
            with self.subTest(condition=name):
                self.assertIs(robocasa_file(name, self.files).robocasa.carry_safety, False)
        with self.assertRaisesRegex(ConfigError, 'invalid_config_type:RoboCasaConfig.carry_safety'):
            Config.from_dict({'backend': ROBOCASA_BACKEND, 'robocasa': {'carry_safety': 'yes'}})
        parity = robocasa_file('robocasa-v1-parity.json', self.files).to_dict()
        with self.assertRaisesRegex(ConfigError, 'robocasa_carry_safety_requires_legacy_observation_contract_off'):
            Config.from_dict(with_setting(parity, 'robocasa.carry_safety', True))
        document = json.loads(json.dumps(COMPLIANT_V2))
        document['robocasa']['carry_safety'] = True
        self.assertEqual(robocasa_compliance_violations(Config.from_dict(document)), [])

    def test_frozen_checkouts_without_the_setting_run_it_only_off(self):
        from auriga.apps.evaluation import queue
        current = queue.runtime_config_schema(ROOT)
        older = {name: set(fields) for name, fields in current.items()}
        older['RoboCasaConfig'] -= {'carry_safety'}
        compliant = robocasa_file('robocasa.json', self.files).to_dict()
        omissions = []
        projected = queue.project_config_for_runtimes(compliant, [older], omissions)
        self.assertNotIn('carry_safety', projected['robocasa'])
        self.assertIn('robocasa.carry_safety', [item['key'] for item in omissions])
        with self.assertRaisesRegex(ValueError, 'unified_config_incompatible:robocasa.carry_safety'):
            queue.project_config_for_runtimes(with_setting(compliant, 'robocasa.carry_safety', True), [older])

    def test_the_worker_flag_is_passed_only_when_on_and_reaches_the_executor(self):
        from auriga.robot.backends.factory import create_backend
        from test_robocasa_backend import robocasa_config

        def command(**robocasa):
            return create_backend(config=robocasa_config(self.files, robocasa=robocasa or None),
                                  run_dir=self.files / "w").command()
        off = command()
        self.assertNotIn("--carry-safety", off)
        self.assertEqual(command(carry_safety=True), off + ["--carry-safety"])
        self.assertEqual(command(step_economy=True, carry_safety=True), off + ["--step-economy", "--carry-safety"])
        parsed = worker.parse_args(command(carry_safety=True)[off.index("-m") + 2:])
        self.assertTrue(parsed.carry_safety)
        self.assertFalse(getattr(self.adapter().motion, "carry_safety", False))
        self.assertTrue(self.adapter(carry_safety=True).motion.carry_safety)

    def test_the_worker_refuses_the_field_off_and_shift_warn_zero_on_before_any_motion(self):
        def execute(adapter, stages):
            return adapter.execute(program(stages), lambda value: None, threading.Event())
        receipt = execute(self.adapter(), [{"kind": "wait", "steps": 1, "accept_insecure_grasp": True}])
        self.assertEqual((receipt["status"], receipt["reason"], receipt["executed_native_steps"]),
                         ("failed", "invalid_stage_program:carry_safety_not_enabled", 0))
        bad = [{"kind": "gripper", "command": "close", "grip_guard": {"shift_warn_m": 0}}]
        receipt = execute(self.adapter(carry_safety=True, episode_identity="instruction_only"), bad)
        self.assertTrue(receipt["reason"].startswith(
            "invalid_stage_program:invalid_stage_field:stage_0.grip_guard.shift_warn_m (carry safety"), receipt)
        self.assertEqual(receipt["executed_native_steps"], 0)
        self.assertEqual(execute(self.adapter(carry_safety=True), [{"kind": "wait", "steps": 1}])["status"], "completed")


class Python310WorkerTests(unittest.TestCase):
    """The worker subprocess under the RoboCasa interpreter (Python 3.10) with --carry-safety, behind the real backend
    and Harness: the flag reaches it, and the stage field passes its check (ignored on a stage kind it does not act on)."""

    @classmethod
    def setUpClass(cls):
        from test_robocasa_backend import python310
        cls.python, reason = python310()
        if reason:
            raise unittest.SkipTest(reason)

    def test_the_switch_reaches_the_worker(self):
        from test_robocasa_backend import FixtureWorker, stage_action
        fixture = FixtureWorker(self, python=self.python, robocasa=dict(carry_safety=True))
        harness = fixture.harness()
        self.assertEqual((fixture.command[0], fixture.command[-1]), (self.python, "--carry-safety"))
        receipt = harness.execute(stage_action(harness, "py310-carry", [
            {"kind": "wait", "steps": 2, "accept_insecure_grasp": True}]))["receipt"]
        self.assertEqual(receipt["status"], "completed")
        self.assertEqual(receipt["primitive_result"]["ignored_fields"],
                         [dict(stage=0, field="accept_insecure_grasp", reason="applies only to base")])


class ContractTests(unittest.TestCase):
    @staticmethod
    def spec(**switches):
        from auriga.runtime.tools.plugins.robocasa import RoboCasaToolPort, make_robocasa_tools
        return make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=("agentview", "wrist"), **switches)[-1]

    @staticmethod
    def fields(definition):
        return definition["inputSchema"]["properties"]["stages"]["items"]["properties"]

    def test_off_the_contract_is_the_one_without_the_switch(self):
        plain = self.spec().definition
        self.assertEqual(json.dumps(plain), json.dumps(self.spec(carry_safety=False).definition))
        for absent in ("accept_insecure_grasp", "carry_gate", "partial_loss", "Carry safety", "grip_loss_check",
                       S.RATCHET_REFUSED):
            self.assertNotIn(absent, json.dumps(plain))

    def test_on_the_contract_states_every_rule_with_its_numbers(self):
        spec = self.spec(carry_safety=True)
        text, fields = spec.definition["description"], self.fields(spec.definition)
        self.assertEqual(spec.api_version, "2.2")
        self.assertEqual(self.spec(carry_safety=True, step_economy=True).api_version, "2.2")
        self.assertEqual(set(fields) - set(self.fields(self.spec().definition)), set(S.CARRY_SAFETY_FIELDS))
        for phrase in (f"below {M.CARRY_GATE_OPENING_RATIO:g} x the grasp's reference width",
                       "re-recorded at the end of a grasp stage's lift", "a re-close in the air keeps it",
                       "reference_width_m (the carry gate's)", "no later motion or gripper command of the stage runs",
                       "insecure_grasp_for_carry and carry_gate", "re-close in the air", "fail_on_grip_shift "
                       "defaults to true", "the first grip_shift warning stops an object-carrying base stage",
                       f"at most {M.CARRY_YAW_APPROACH_FRACTION:g} of the margin left",
                       f"lowers the yaw command by {M.CARRY_YAW_EXCESS_GAIN:g} per rad/s",
                       "partial_loss_during_<kind>", "grip_loss_check", "opening_at_decision_m",
                       f"chunk_deg + {S.TWIST_CHUNK_SLACK_DEG:g}", S.RATCHET_REFUSED,
                       "shift_warn_m 0 is refused", "safety_overrides", f"at most {M.GRIP_CLOSE_MAX_STEPS} steps",
                       "final hold is reported on its last stage", "backoffs, torso motions and the base calibration"):
            self.assertIn(phrase, text)
        self.assertIn("min(max(empty_below_m + 0.002, min(w - 0.012, 0.5 x w)), 0.5 x w)",
                      fields["grip_guard"]["properties"]["drop_below_m"]["description"])
        self.assertIn("Default true (carry safety)",
                      fields["carry_check"]["properties"]["fail_on_grip_shift"]["description"])
        self.assertIn("above 0 for an 'object' grasp", fields["grip_guard"]["properties"]["shift_warn_m"]["description"])
        self.assertIn("never ratchets", fields["chunk_deg"]["description"])
        self.assertEqual(fields["accept_insecure_grasp"]["type"], "boolean")
        steps = self.spec(carry_safety=True, stage_steps=True).definition["description"]
        self.assertIn("grip_loss_settle: after a grip loss stopped the stage", steps)
        self.assertNotIn("grip_loss_settle", self.spec(stage_steps=True).definition["description"])
        from auriga.runtime.tools.plugins.robocasa import RoboCasaToolPort, make_robocasa_tools
        with self.assertRaisesRegex(ValueError, "robocasa_carry_safety_requires_the_current_tool_contract"):
            make_robocasa_tools(RoboCasaToolPort(None, None, None), legacy_text=True, carry_safety=True)

    def test_the_catalogue_with_carry_safety_states_every_bound(self):
        from test_tool_registry_prose_bounds import gaps
        for switches in ({"carry_safety": True}, {"carry_safety": True, "stage_steps": True, "step_limit": True,
                                                  "step_estimates": True, "speed_control": True,
                                                  "step_economy": True}):
            with self.subTest(switches=switches):
                definition = self.spec(world_maps=True, **switches).definition
                self.assertEqual(gaps(definition), [])

    def test_the_handler_refuses_shift_warn_zero_before_the_worker(self):
        from test_robocasa_tools import RoboCasaToolHarness
        case = RoboCasaToolHarness()
        case.setUp()
        self.addCleanup(case.doCleanups)
        harness, robot, _ = case.harness(robocasa=dict(carry_safety=True), carry_safety=True)
        reply = case.call(harness, "robot_action", {"stages": [{"kind": "gripper", "command": "close",
                                                                "grip_guard": {"shift_warn_m": 0}}]})
        self.assertIn("invalid_stage_program:invalid_stage_field:stage_0.grip_guard.shift_warn_m", json.dumps(reply))
        self.assertEqual(robot.executions, [])


if __name__ == "__main__":
    unittest.main()
