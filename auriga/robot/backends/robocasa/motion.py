"""Native PandaOmron motion for the RoboCasa worker (Phase B): no VLA and no RPent primitives.

Planning runs on a scratch ``MjData`` copy (physics untouched); execution streams the native
12-D HYBRID_MOBILE_BASE action. Arm commands use the controller's exact OSC_POSE delta mapping
(robosuite ``controllers/parts/arm/osc.py``): position delta in the arm-mount origin frame scaled by
0.05 m, rotation delta as an origin-frame axis-angle scaled by 0.5 rad. The tool frame is the grip site
``gripper0_right_grip_site`` (position and orientation); its +z axis points out of the fingers.

Collision scope (declared): self-reach/joint-limit feasibility only. Fixture and object geometry and
contact truth are not used, matching the information an RPent planner has; blocked motion is detected
from measured progress (stall), not from contacts. With features.clearance_evidence the executor also reports
evidence (never a block): sampled body spheres (BODY_POINTS) along each arm path measured against the observed
surfaces of the latest 3 world maps (auriga/robocasa_clearance.py), and stall_evidence on blocked_or_stalled;
occluded and unobserved geometry stays invisible to it.

BASE_BODY_RADIUS_M: horizontal radius of the Omron base collision footprint about mobilebase0_base, measured once
from the model's collision geoms (see validation V0): the farthest horizontal corner of the collision box
``mobilebase0_pedestal_feet_col`` (0.70 x 0.50 m, its centre 0.20 m behind the base origin, top 0.38 m above the
floor). A circle of this radius therefore circumscribes the base box with slack on the arm side; it is reported
with base_body_radius_source 'model_collision_geoms_offline' wherever it is used.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import math

import numpy as np

GRIP_SITE = "gripper0_right_grip_site"
ARM_JOINTS = tuple(f"robot0_joint{i}" for i in range(1, 8))
POS_SCALE, ROT_SCALE = 0.05, 0.5
GRIPPER_OPEN, GRIPPER_CLOSE = -1.0, 1.0


def rotvec(R):
    """Axis-angle vector of a rotation matrix."""
    cos = (np.trace(R) - 1.0) / 2.0
    angle = math.acos(max(-1.0, min(1.0, cos)))
    if angle < 1e-8:
        return np.zeros(3)
    if abs(angle - math.pi) < 1e-5:
        axis = np.sqrt(np.clip((np.diag(R) + 1.0) / 2.0, 0.0, 1.0))
        axis *= np.sign(np.array([R[2, 1] - R[1, 2] or 1.0, R[0, 2] - R[2, 0] or 1.0, R[1, 0] - R[0, 1] or 1.0]))
        return axis / np.linalg.norm(axis) * angle
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(angle))
    return axis * angle


def rot_from_vec(v):
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = np.asarray(v) / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def quat_xyzw_to_mat(q):
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat_xyzw(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return (q / np.linalg.norm(q)).tolist()


def approach_frame(approach, yaw_deg=None, current=None, jaw_axis=None):
    """Tool rotation whose +z (approach, out of the fingers) is ``approach`` and whose jaw axis is set by yaw.

    ``jaw_axis`` (world direction along which the fingers close; the grip site's +x, measured from the finger
    bodies) overrides ``yaw_deg``:
    it is projected onto the plane normal to the approach, and its sign is chosen nearest ``current``.

    Without ``yaw_deg`` the jaw yaw closest to ``current`` (a rotation matrix) is chosen, treating the
    parallel jaw as symmetric under 180 degrees, so the wrist turns as little as possible."""
    if jaw_axis is not None:
        z = np.asarray(approach, float) / np.linalg.norm(approach)
        x = np.asarray(jaw_axis, float)
        x = x - z * float(x @ z)
        if np.linalg.norm(x) < 1e-3:
            raise ValueError("jaw_axis_parallel_to_approach")
        x /= np.linalg.norm(x)
        frames = [np.column_stack([v, np.cross(z, v), z]) for v in (x, -x)]
        if current is None:
            return frames[0]
        return min(frames, key=lambda R: float(np.linalg.norm(rotvec(R @ np.asarray(current).T))))
    if yaw_deg is None:
        if current is None:
            yaw_deg = 0.0
        else:
            best = min(range(0, 360, 5), key=lambda deg: float(np.linalg.norm(
                rotvec(approach_frame(approach, deg) @ np.asarray(current).T))))
            return approach_frame(approach, best)
    z = np.asarray(approach, float)
    z = z / np.linalg.norm(z)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = ref - z * float(ref @ z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    return R @ rot_from_vec(np.array([0.0, 0.0, math.radians(float(yaw_deg))]))


RANDOM_RESTARTS = 16
JOINT_PATH_MIN_TURN = 0.3  # rad of grip-site reorientation above which a move follows a joint path (path_kind 'joint')
JOINT_PATH_STEP_RAD = 0.08
JOINT_PATH_SETTLE_STEPS = 6

# ---- Documented defaults of the stage contract. tools/robocasa.py builds the field descriptions from these names,
# ---- so prose and behaviour cannot drift apart. Every value below is reported back in the receipts that use it.
# Tolerances: a motion is ok when its final residual is within the tolerance. The controller keeps converging until
# the residual is below CONVERGE_FRACTION of it (or progress stalls), so a settled motion normally ends well inside.
ARM_TOL_M, ARM_TOL_RAD = 0.012, 0.12     # arm motions (move, line, macro sub-steps, sweep waypoints)
GRASP_LIFT_TOL_M = 0.024                 # grasp lift sub-step (position)
BASE_TOL_M, BASE_TOL_RAD = 0.06, 0.10    # base goal: origin position and heading
TORSO_TOL_M = 0.010                      # torso lift height
CONVERGE_FRACTION = 0.5
# robocasa.speed_control: a stage's speed scale s (speed_preset or speed_scale; 1.0 is the motion without a speed
# setting) sets the overhead terms of its arm motions (speed_terms, stall_window). The commanded lead (step_m) is not
# scaled: the native OSC controller caps how fast the grip site follows it, so a speed trades settle and precision
# overhead, not top speed. A faster motion still converges below CONVERGE_FRACTION_MAX of its tolerance.
CONVERGE_FRACTION_MAX = 0.8
# Inverse-kinematic acceptance, shared by preview, preflight and execute: a target counts as reachable when the IK
# residual is within both.
IK_ACCEPT_POS_M, IK_ACCEPT_ROT_RAD = 0.03, 0.2
# Grip guard (armed by every close that holds something). Finger opening = distance between the finger pads.
GRIP_EMPTY_BELOW_M = 0.005     # a settled close at or below this opening holds nothing (empty_grasp)
GRIP_SHIFT_WARN_M = 0.003      # object grasp: narrowing past the grasp width by more than this is a grip_shift warning
GRIP_DROP_STEPS = 3            # consecutive control steps below drop_below_m before the grasp counts as lost
GRIP_DROP_FLOOR_MARGIN_M = 0.002  # drop floor = empty_below_m + this (near-full closure)
GRIP_DROP_MARGIN_M = 0.012     # object drop threshold (default): max(floor, min(w - this, GRIP_DROP_FRACTION * w))
GRIP_DROP_FRACTION = 0.5
CONTACT_NARROWING_M = 0.003   # place lower/probe: a narrowing by more than this (above the floor) is support contact
GRIP_SETTLE_M = 0.0003   # a close has settled when the opening changes less than this per step...
GRIP_SETTLE_STEPS = 3    # ...for this many consecutive steps
GRIP_CLOSE_MAX_STEPS = 40
GRIP_MIN_CLOSE_STEPS = 5
GRIP_OPEN_STEPS = 15
# robocasa.step_economy: an open is skipped (no control step) when the gripper is already commanded open and its
# finger opening is at least GRIP_OPEN_SKIP_MIN_M (the PandaOmron's fingers open to about 0.08 m), and an open that
# runs ends once the opening has settled (the close's GRIP_SETTLE_M / GRIP_SETTLE_STEPS rule) after at least
# GRIP_MIN_OPEN_STEPS steps, at most GRIP_OPEN_STEPS.
GRIP_OPEN_SKIP_MIN_M = 0.07
GRIP_MIN_OPEN_STEPS = GRIP_MIN_CLOSE_STEPS
GRIP_TARGETS = ("object", "fixture_handle")
# Tuck (base stages): pull the grip site in toward the arm mount before driving.
TUCK_RADIUS_M = 0.38     # grip-site horizontal distance from the arm mount after a tuck
TUCK_TRIGGER_M = 0.40    # tuck only when farther out than this
TUCK_RAISE_M = 0.04      # raise the grip site this much first (only when it ends at or below TUCK_RAISE_MAX_Z)
TUCK_RAISE_MAX_Z = 1.3
TUCK_STEP_M = 0.008
TUCK_MIN_TURN_RAD = 0.3  # with the gripper open, only a base turn above this tucks
TUCK_MIN_TRAVEL_M = 0.3  # a shorter base move without such a turn never tucks
# Carry check (base stages with an object grasp armed): lift, hold and read the grip guard before driving.
CARRY_LIFT_M = 0.025
CARRY_LIFT_MAX_Z = 1.3   # no lift when it would end above this height (world z, m)
CARRY_HOLD_STEPS = 10
# features.carry_grip_shift_stop: after the stop fires, the arm holds its measured pose this many control steps (the
# native controller brings it to rest; the gripper command is unchanged, so it stays closed). A driving base first
# ramps its speed down at the carry profile's accelerations (at most GRIP_SLIP_BRAKE_MAX_STEPS steps).
GRIP_SLIP_HOLD_STEPS = 5
GRIP_SLIP_BRAKE_MAX_STEPS = 60
# ---- robocasa.carry_safety (default off). Every rule below is stated in the robot_action contract under the switch and
# ---- reported in the receipts where it acts; the executor reads only its own measurements (finger opening, joints,
# ---- base pose, its commands). A grasp is the hold a close starts from an open gripper; a close while the gripper is
# ---- already commanded closed (a re-close in the air) continues it, history included, until the next open.
# Carry gate: before a base stage moves anything while the jaws hold an 'object' grasp, it reads that grasp's history:
# any grip_shift warning, a finger opening at the gate below CARRY_GATE_OPENING_RATIO x the grasp's reference width (the
# width recorded at its close, re-recorded where a grasp stage's lift re-arms the guard under the object's weight,
# rerecord_grasp; a re-close in the air keeps it), or any loss report refuses the stage (insecure_grasp_for_carry)
# unless the stage gives accept_insecure_grasp; so does a hold no close recorded (the stage runner's no_grasp_record).
CARRY_GATE_OPENING_RATIO = 0.9
# From its tuck on, this many grip_shift warnings stop an object-carrying base stage with the grip-shift stop above (a
# tuck holds; a drive brakes at the carry profile's accelerations, then holds GRIP_SLIP_HOLD_STEPS).
CARRY_DRIVE_SHIFT_STOP_AFTER = 1
# Carry yaw-rate cap (BASE_CARRY yaw_rate): the drive ramp raises its desired yaw rate by at most
# CARRY_YAW_APPROACH_FRACTION of its remaining margin to the cap per control step (besides yaw_accel), and every control
# step lowers the yaw command by CARRY_YAW_EXCESS_GAIN (command units per rad/s) x the measured yaw rate's excess over the
# desired rate, accumulated and never above the command without it (a speed-removing integral term). The proportional
# loop alone settled about 9% above the cap on the simulator: carry turns measured peaks of 0.547 to 0.60 rad/s against
# 0.5. A plant model fitted to that plateau (a first-order lag with 1.14 x the BASE_YAW_TABLE response) and plants of 0.9
# to 1.4 x the table, with lags of 1 to 4 control steps, stay at or below the cap with these two values.
CARRY_YAW_APPROACH_FRACTION = 0.15
CARRY_YAW_EXCESS_GAIN = 0.3
# A loss the guard decides (drop_consecutive_steps readings below drop_below_m) stops the stage; the arm then holds with
# the gripper still commanded closed until the opening settles by the close's rule (GRIP_SETTLE_M per step for
# GRIP_SETTLE_STEPS steps, at most GRIP_CLOSE_MAX_STEPS steps). Settled above empty_below_m, something is still between
# the fingers: partial_loss (the guard is re-armed at that width); otherwise the grasp is lost.
# Automatic backoff after a blocked motion (and after a failed grasp/place/press sub-step).
BACKOFF_M = 0.03
# ---- features.arm_carry_profile: trapezoidal Cartesian speed profile of arm motions that carry an object. ----
# Free arm motions command a setpoint step_m (3 cm for move) ahead of the measured grip site from the first control step,
# with no acceleration limit: their measured grip-site speed had a median
# of 0.12-0.14 m/s, reached within a few control steps from rest (of the order of 1 m/s^2), and 59% of real carry drops
# were fast slips in the first ~17 control steps of the first move/move_relative after a grasp; 20% happened in place
# descents. The carry profile moves a reference point along the path from rest: accelerate at accel up to speed, brake
# at accel to stop at the target; the commanded setpoint never leads the measured grip site by more than step_m.
ARM_CARRY_SPEED_MPS = 0.10    # m/s, ~25% under the measured free median; with the ramp, 0.13-0.15 m carried moves
#                               took ~2x the free control steps in the native smoke (place ~1.5x)
ARM_CARRY_ACCEL_MPS2 = 0.15   # m/s^2, 0 -> 0.10 m/s in 0.67 s (13 control steps): ~an order of magnitude below the
#                               free start and below the base carry profile's 0.25 m/s^2 (BASE_CARRY)
ARM_CARRY_DESCENT_SPEED_MPS = 0.05  # m/s, place lower: 2.5 mm per control step, so the support contact (finger
#                                     narrowing, CONTACT_NARROWING_M) stops the descent within a few mm of it
ARM_CARRY_SPEED_RANGE = (0.02, 0.20)          # m/s, accepted carry_speed_mps
ARM_CARRY_ACCEL_RANGE = (0.05, 1.0)           # m/s^2, accepted carry_accel_mps2
ARM_CARRY_DESCENT_SPEED_RANGE = (0.01, 0.20)  # m/s, accepted carry_descent_speed_mps
ARM_CARRY_MIN_TRAVEL_M = 0.005  # a motion whose grip-site path is shorter than this (pure reorientation) is not profiled
# The profiled reference needs more control steps than a free move: the step budget becomes
# max(default, ceil(ARM_CARRY_BUDGET_FACTOR x planned profile steps) + ARM_CARRY_BUDGET_SLACK_STEPS), the base carry rule.
ARM_CARRY_BUDGET_FACTOR, ARM_CARRY_BUDGET_SLACK_STEPS = 1.5, 100
# Stall guard: a motion stops as blocked when its progress (position error + 0.1 m/rad x rotation error for arm
# motions; distance + 0.3 m/rad x heading error for the base) has not improved by min_progress_m for window_steps.
ARM_STALL_ROT_WEIGHT = 0.1      # m per rad: arm progress = position error + this x rotation error
BASE_STALL_YAW_WEIGHT = 0.3     # m per rad: base progress = distance + this x heading error
BASE_PUSH_FRACTION = 0.25       # base 'pushing': progress and motion below this share of the profiled speed
CONTROL_HZ = 20                 # native control steps per second (env.control_freq; this is its default)
# Zero-command control steps after a motion, before its final pose is measured: every arm motion and the torso hold
# POST_MOTION_HOLD_STEPS, a base drive BASE_HOLD_STEPS; a grasp holds REGRASP_HOLD_STEPS after its lift before it
# re-records the grasp width. The first base stage of an episode first calibrates the base command map: three probes
# (forward, lateral, yaw) of BASE_PROBE_STEPS steps at command 0.5, each followed by BASE_HOLD_STEPS.
POST_MOTION_HOLD_STEPS = 2
BASE_HOLD_STEPS = 3
REGRASP_HOLD_STEPS = 5
BASE_PROBE_STEPS = 4
BASE_CALIBRATION_STEPS = 3 * (BASE_PROBE_STEPS + BASE_HOLD_STEPS)
# robocasa.stage_step_receipts: what a counted control step is spent on (MotionExecutor.step_parts; every stage row
# reports its native_steps split into these parts). A step belongs to the outermost part named around it, so the
# hold inside a backoff counts as backoff; any other step is 'motion'. STEP_PARTS are the parts without the motion
# switches; step_parts() states them as the run's robocasa.speed_control and robocasa.step_economy change them.
STEP_PARTS = dict(
    motion="steps commanding a motion toward its target (arm, base drive, torso), including the steps the stall guard "
           "waits without progress before it stops a blocked motion",
    post_motion_hold=f"zero-command steps after each motion before its pose is measured ({POST_MOTION_HOLD_STEPS} per "
                     f"arm or torso motion, {BASE_HOLD_STEPS} per base drive)",
    gripper=f"gripper open ({GRIP_OPEN_STEPS} steps) and close (until the opening settles, {GRIP_MIN_CLOSE_STEPS} to "
            f"{GRIP_CLOSE_MAX_STEPS} steps) ramps",
    backoff="the automatic retreat after a blocked motion or a failed grasp/place/press sub-step (backoff_m), and a "
            "twist ratchet's retreat (regrasp_backoff_m)",
    rerecord_hold=f"the {REGRASP_HOLD_STEPS}-step hold after a grasp's lift before the grasp width is re-recorded",
    carry_check=f"a base stage's carry check: the lift and the {CARRY_HOLD_STEPS}-step hold before driving",
    tuck="a base stage's tuck: the raise and the pull-in of the grip site before driving",
    base_calibration=f"the first base stage's {BASE_CALIBRATION_STEPS}-step probe of the base command map (once per "
                     "episode)",
    wait="a wait stage's hold",
    braking="the base braking to rest after a stop on repeated grip_shift warnings",
    grip_shift_stop_hold=f"the {GRIP_SLIP_HOLD_STEPS}-step hold after a stop on repeated grip_shift warnings")
ARM_STALL_MIN_PROGRESS_M = 0.002
ARM_STALL_WINDOWS = dict(move=25, press=12, sweep=15, probe=10, backoff=10, tuck=12, carry_lift=10)
# Step caps: the control steps one arm motion runs toward its target at most, at every speed (robocasa.speed_control
# does not scale them); a motion that reaches its cap short of its target without the stall guard stopping it ends with
# reason step_limit, and a joint path first finishes the waypoint it is tracking. move: move, move_relative, line and
# every macro sub-step; sweep: each arc/twist waypoint; probe: the place support probe; backoff: the automatic retreat;
# carry_lift: a tuck's raise and a carry check's lift; tuck: a tuck's pull-in.
ARM_MAX_STEPS = dict(move=300, sweep=60, probe=80, backoff=40, carry_lift=40, tuck=200)
# robocasa.motion_early_stop: the slow-progress stop of an arm motion the stage runner arms (stages.slow_progress_model:
# move, move_relative, a line stage and a macro's free and lift sub-steps; never a contact-seeking sub-step). With E the
# fitted control steps of the motion's cost model over the straight distance from its measured start to its target and
# p90 that fit's 90th-percentile residual (step_costs.slow_progress_bound), the motion is overdue after
# B = ceil(max(SLOW_PROGRESS_P90_FACTOR x (E + p90), E + SLOW_PROGRESS_MIN_OVERDUE_STEPS) x max(1, stall_window_factor))
# control steps: a faster stage keeps the bound of speed_scale 1, where it was calibrated, since its speed setting does
# not change a motion's Cartesian lead per control step. Overdue, outside its tolerance and one stall window into its
# converging part (where the stall guard runs; a joint path after its waypoints), it stops when the best progress
# gained over the last stall window, kept at that rate, would not bring it into its tolerance before the motion's step
# cap (slow_progress_remaining, slow_progress_check). The two constants are calibrated on the receipts of 100 compliant
# Target50 development episodes (speed_scale 1): 0.41% of the 1,692 successful motions of these kinds ran past their
# bound (docs/development/robocasa.md, early stop of failing motions).
SLOW_PROGRESS_P90_FACTOR = 2.0
SLOW_PROGRESS_MIN_OVERDUE_STEPS = 80
BASE_STALL_MIN_PROGRESS_M = 0.003
BASE_SLOW_STEPS = 30    # base: steps of < 25% of the profiled progress AND motion (pushing against something) = blocked
# Payload sag compensation: within SAG_RADIUS_M of the goal while holding, an integral setpoint offset (gain SAG_GAIN
# per step, clipped to SAG_MAX_M per axis) cancels steady sag; reported as setpoint_bias_m.
SAG_RADIUS_M, SAG_GAIN, SAG_MAX_M = 0.04, 0.15, 0.03

BASE_JOINTS = ("mobilebase0_joint_mobile_forward", "mobilebase0_joint_mobile_side", "mobilebase0_joint_mobile_yaw")
TORSO_JOINT = "mobilebase0_joint_torso_height"
BASE_BODY = "mobilebase0_base"
FINGER_JOINTS = ("gripper0_right_finger_joint1", "gripper0_right_finger_joint2")
BASE_BODY_RADIUS_M = 0.604   # see the module docstring (V0: max horizontal collision-box corner distance 0.6042 m)
BASE_BODY_RADIUS_SOURCE = "model_collision_geoms_offline"
MOUNT_SITE = "robot0_right_center"
# Measured steady base response (sim, 20 Hz, per unit command): linear speed has a ~0.25 stiction deadband, yaw rate
# is nonlinear. Commands invert these tables. Free driving keeps the old top speed with ramps; carry mode (gripper
# closed) is slow and gentle.
BASE_SPEED_TABLE = ((0.0, 0.02, 0.05, 0.15, 0.35, 0.546, 0.74), (0.0, 0.26, 0.3, 0.4, 0.6, 0.8, 1.0))   # m/s -> cmd
BASE_YAW_TABLE = ((0.0, 0.145, 0.38, 0.66, 1.33), (0.0, 0.2, 0.4, 0.6, 1.0))                          # rad/s -> cmd
BASE_FREE = dict(speed=0.7, accel=1.5, yaw_rate=1.2, yaw_accel=3.0, stall_steps=40)
BASE_CARRY = dict(speed=0.2, accel=0.25, yaw_rate=0.5, yaw_accel=0.4, stall_steps=80)
BASE_BRAKE_GAIN = 3.0   # 1/s: final approach is proportional (a pure sqrt brake chatters at the goal)
# robocasa.step_economy: the base command map without the per-episode calibration probe (_calibrate_base). The mobile
# base controller takes (forward, lateral, yaw) commands in the current base frame (x forward, y left): a positive
# forward command drives along +x, a positive lateral command strafes left (+y), a positive yaw command turns
# counter-clockwise. direction maps a desired base-frame velocity to the command axes (the probe's inverse of its
# column-normalised response), yaw_sign the yaw command. The constant is the map the probe measured on the simulator:
# the identity and +1 on every undisturbed probe of replayed parity recordings (docs/development/robocasa.md, step
# economy; an earlier constant had the lateral sign reversed). The probe does not depend on the kitchen and, the
# commands being in the current base frame, not on the heading; every run that still probes logs its measured map and
# whether it has these signed axes (BASE_MAP_LOG), the simulator check of this map.
BASE_COMMAND_DIRECTION = ((1.0, 0.0), (0.0, 1.0))
BASE_COMMAND_YAW_SIGN = 1.0
BASE_MAP_LOG = "auriga base calibration: "
# robocasa.step_economy, fail closed: a drive with the constant map that ends not ok contradicts the map when it ended
# more than BASE_MAP_CONTRADICTION_M farther from its goal than it started (so also whenever its measured base-origin
# displacement has a component of more than that against the direction from the start to its goal: a reversed lateral
# axis drives a mostly forward goal sideways without ever moving against it), or its measured heading change is more
# than BASE_MAP_CONTRADICTION_RAD against the commanded turn (constant_map_contradiction). The next base drive then runs
# the calibration probe and no later drive uses the constant map. The margins keep small deflections of a drive with a
# correct map (a blocked or pushed base) from counting; a larger one (the origin's swing about the off-centre yaw axis
# while a combined drive and turn fails) can still count, and a false contradiction costs one probe
# (BASE_CALIBRATION_STEPS), where a missed one would keep driving with a wrong map.
BASE_MAP_CONTRADICTION_M = 0.02
BASE_MAP_CONTRADICTION_RAD = 0.05
# ---- features.clearance_evidence: body points sampled along arm paths (robot geometry only; read from the model). ----
# (reported name, collision geom whose centre is the point or None for the body origin, radius override or None for
# that geom's model geom_rbound). The hand mesh's bounding sphere (0.119 m) spans the whole palm from finger to finger,
# so the hand uses HAND_RADIUS_M about the palm centre; the fingers and pads carry their own spheres.
HAND_RADIUS_M = 0.06
BODY_POINTS = (("robot0_link6", "robot0_link6_collision", None), ("robot0_link7", "robot0_link7_collision", None),
               ("robot0_right_hand", "gripper0_right_hand_collision", HAND_RADIUS_M),
               ("gripper0_right_eef", None, 0.0),
               ("gripper0_right_leftfinger", "gripper0_right_finger1_collision", None),
               ("gripper0_right_rightfinger", "gripper0_right_finger2_collision", None),
               ("gripper0_right_finger_joint1_tip", "gripper0_right_finger1_pad_collision", None),
               ("gripper0_right_finger_joint2_tip", "gripper0_right_finger2_pad_collision", None))
BODY_POINT_EEF = "gripper0_right_eef"
ROBOT_BODY_PREFIXES = ("robot0_", "gripper0_", "mobilebase0_")  # self-exclusion: robot collision geoms only
BASE_BOX_PREFIX = "mobilebase0_"  # base collision boxes (inside_base_collision_box, base stall_evidence perimeter)
BASE_FOOTPRINT_GEOM = "mobilebase0_pedestal_feet_col"  # the base's widest collision box: its outline is the footprint
CLEARANCE_SAMPLE_M = 0.02     # cartesian paths: grip-site spacing of the IK samples
CLEARANCE_MIN_MOVE_M = 0.005  # cartesian moves shorter than this report path_clearance {skipped: 'short_move'}


def motion_profile(carry, reason=None):
    """Reported base limits: 'carry' (gripper commanded closed; with robocasa.step_economy: the jaws hold something) or
    'free'. ``reason`` (step economy only): 'holding', 'closed_empty' or 'gripper_open'."""
    lim = BASE_CARRY if carry else BASE_FREE
    out = dict(mode="carry" if carry else "free", speed_mps=lim["speed"], accel_mps2=lim["accel"],
               yaw_rate_rps=lim["yaw_rate"], yaw_accel_rps2=lim["yaw_accel"])
    if reason is not None:
        out["reason"] = reason
    return out


def _half_up(value):
    """The nearest integer, halves rounded up; ``value`` is first rounded to 9 decimals, so 10 / 0.8 counts as 12.5."""
    return int(math.floor(round(float(value), 9) + 0.5))


def speed_terms(scale):
    """robocasa.speed_control: the overhead terms of a stage's arm motions at speed scale ``scale`` (0.25 to 2.0; 1.0 is
    exactly the motion without a speed setting). joint_path_step_rad: rad of the largest joint between joint-path
    waypoints, JOINT_PATH_STEP_RAD x s. joint_path_settle_steps: most control steps spent tracking one waypoint,
    ceil(JOINT_PATH_SETTLE_STEPS / s). converge_fraction: share of the tolerance a motion converges to,
    min(CONVERGE_FRACTION_MAX, CONVERGE_FRACTION x s). post_motion_hold_steps: POST_MOTION_HOLD_STEPS / s, halves up.
    stall_window_factor: 1 / s, the factor stall_window applies to each motion's default stall window."""
    s = float(scale)
    return dict(joint_path_step_rad=round(JOINT_PATH_STEP_RAD * s, 6),
                joint_path_settle_steps=int(math.ceil(round(JOINT_PATH_SETTLE_STEPS / s, 9))),
                converge_fraction=min(CONVERGE_FRACTION_MAX, round(CONVERGE_FRACTION * s, 6)),
                post_motion_hold_steps=_half_up(POST_MOTION_HOLD_STEPS / s),
                stall_window_factor=round(1.0 / s, 4))


def stall_window(window, scale):
    """robocasa.speed_control: a motion's default stall window (control steps) at speed scale ``scale``: window / s,
    halves up, at least 3 (the smallest stall_guard.window_steps a stage accepts)."""
    return max(3, _half_up(int(window) / float(scale)))


def slow_progress_remaining(position_error, rotation_error, tol_m, tol_rad):
    """robocasa.motion_early_stop: what the progress measure (position error + ARM_STALL_ROT_WEIGHT x rotation error, m)
    still has to fall for the motion to enter its tolerance: max(0, position_error - tol_m) + ARM_STALL_ROT_WEIGHT x
    max(0, rotation_error - tol_rad) (m, from m and rad); 0 exactly when the residual is within the tolerance, which is
    all an ok motion needs."""
    return (max(0.0, float(position_error) - float(tol_m))
            + ARM_STALL_ROT_WEIGHT * max(0.0, float(rotation_error) - float(tol_rad)))


def slow_progress_check(early_stop, history, best, remaining, steps, window, max_steps, arrived):
    """robocasa.motion_early_stop: the slow-progress stop at one control step of a motion's converging part.

    ``early_stop`` is the stage runner's {model, estimated_steps, overdue_after_steps} (step_costs.slow_progress_bound);
    ``history`` collects the best progress (m) of every step of the converging part, ``best`` is this step's best progress
    measure (position error + ARM_STALL_ROT_WEIGHT x rotation error, the stall guard's measure; it improves only by
    min_progress_m or more), ``remaining`` what that measure still has to fall to enter the tolerance
    (slow_progress_remaining, m), ``steps`` counts the motion's control steps so far, ``window`` is its stall window and
    ``arrived`` whether its residual is already within its tolerance. The motion stops when it is overdue (steps >=
    overdue_after_steps), outside its tolerance, ``window`` steps into its converging part, and the best progress gained
    over the last ``window`` steps, kept at that rate, would not cover ``remaining`` before ``max_steps``: steps + window
    x remaining / gained > max_steps. A window without gain is the stall guard's stop, which comes first. Returns the
    stall_guard evidence when the motion stops here, else None."""
    history.append(best)
    if arrived or steps < early_stop["overdue_after_steps"] or len(history) <= window:
        return None
    gained = history[-1 - window] - best
    if gained <= 0.0:
        return None
    projected = window * remaining / gained
    if steps + projected <= max_steps:
        return None
    return dict(fired_by="slow_progress", model=early_stop["model"], estimated_steps=early_stop["estimated_steps"],
                overdue_after_steps=early_stop["overdue_after_steps"], window_progress_m=round(gained, 4),
                remaining_m=round(remaining, 4), projected_steps=int(math.ceil(projected)), max_steps=int(max_steps))


def progress_trace_record(early_stop, result, window, min_progress_m, max_steps, converge_start, best, readings):
    """robocasa.motion_early_stop, replay instrumentation only (MotionExecutor.progress_trace): one armed motion's
    converging part, for an offline evaluation of the slow-progress stop (scripts/robocasa_early_stop_eval.py): the
    arming settings (model, estimated_steps, overdue_after_steps, distance_m, stall_window_factor and, for a line stage,
    accept_travel_m), the stall window, min_progress_m and step cap, converge_start (the motion's control steps when its
    converging part began: entry k of the per-step lists was read after converge_start + k steps), per step the best and
    the current progress measure (m), what the measure still had to fall to enter the tolerance (remaining, m; what the
    check projects) and whether the residual was within the tolerance, and the motion's outcome."""
    return dict(early_stop, window_steps=int(window), min_progress_m=float(min_progress_m), max_steps=int(max_steps),
                converge_start=int(converge_start), best=[round(float(value), 5) for value in best],
                progress=[round(float(value), 5) for value, _remaining, _within in readings],
                remaining=[round(float(remaining), 5) for _value, remaining, _within in readings],
                arrived=[bool(within) for _value, _remaining, within in readings], ok=bool(result["ok"]),
                reason=result["reason"], steps=int(result["steps"]), travelled_m=result["travelled_m"],
                position_error_m=result["position_error_m"], stall_guard=result.get("stall_guard"))


def step_parts(speed_control=False, step_economy=False, carry_safety=False):
    """STEP_PARTS as they are under the motion switches. robocasa.speed_control: an arm motion holds its stage's
    effective_speed.post_motion_hold_steps. robocasa.step_economy: an arm motion holds none of its own (later steps
    without an arm command pay it and count as their own part; the program's final hold counts as post_motion_hold of
    its last stage), an open is skipped or ends once the fingers settle, and the base calibration runs only in the first
    base stage after a drive contradicted the constant base command map. robocasa.carry_safety: the grip-shift stop of a
    carrying base stage brakes and holds, a drive brakes after a grip loss too, and the hold after a grip loss until the
    opening settles is grip_loss_settle."""
    if not (speed_control or step_economy or carry_safety):
        return dict(STEP_PARTS)
    parts = dict(STEP_PARTS)
    arm = (f"{POST_MOTION_HOLD_STEPS} per arm motion" if not speed_control else
           f"per arm motion its stage's effective_speed.post_motion_hold_steps, {POST_MOTION_HOLD_STEPS} at normal speed")
    if step_economy:
        arm = ("none per arm motion: a motion's hold is paid by the program's later steps without an arm command, "
               "which count as their own part, and the hold still owed after the program's last arm motion "
               "(final_hold_steps) counts here in the program's last stage")
    if speed_control or step_economy:
        parts["post_motion_hold"] = (f"zero-command steps after a motion before its pose is measured ({arm}; "
                                     f"{POST_MOTION_HOLD_STEPS} per torso motion, {BASE_HOLD_STEPS} per base drive)")
    if carry_safety:
        parts["braking"] = ("the base braking to rest at the carry profile's accelerations after a grip-shift stop or a "
                            "grip loss during a drive")
        parts["grip_shift_stop_hold"] = f"the {GRIP_SLIP_HOLD_STEPS}-step hold after a grip-shift stop"
        parts["grip_loss_settle"] = (f"after a grip loss stopped the stage, the hold with the gripper closed until the "
                                     f"finger opening settles (changes under {GRIP_SETTLE_M:g} m per step for "
                                     f"{GRIP_SETTLE_STEPS} steps), at most {GRIP_CLOSE_MAX_STEPS} steps")
    if step_economy:
        parts["gripper"] = (f"gripper open (none when the gripper is already commanded open and at least "
                            f"{GRIP_OPEN_SKIP_MIN_M:g} m open, else until the opening settles, {GRIP_MIN_OPEN_STEPS} "
                            f"to {GRIP_OPEN_STEPS} steps) and close (until the opening settles, {GRIP_MIN_CLOSE_STEPS} "
                            f"to {GRIP_CLOSE_MAX_STEPS} steps) ramps")
        parts["base_calibration"] = (f"the {BASE_CALIBRATION_STEPS}-step probe of the base command map, only in the "
                                     "first base stage after a drive contradicted the constant base command map (at "
                                     "most once per episode)")
    return parts


def constant_base_map():
    """robocasa.step_economy: the base command map without the calibration probe (BASE_COMMAND_DIRECTION, yaw sign),
    marked constant (a drive with it is checked against it, constant_map_contradiction)."""
    return dict(direction=np.array(BASE_COMMAND_DIRECTION, float), yaw_sign=BASE_COMMAND_YAW_SIGN, constant=True)


def base_map_matches(direction, yaw_sign):
    """Whether a measured base command map has the constant map's signed axes: each direction entry rounded to the
    nearest of -1, 0 and 1 equals BASE_COMMAND_DIRECTION, and the yaw sign is BASE_COMMAND_YAW_SIGN."""
    return bool(np.array_equal(np.rint(np.asarray(direction, float)), np.array(BASE_COMMAND_DIRECTION, float))
                and float(yaw_sign) == BASE_COMMAND_YAW_SIGN)


def constant_map_contradiction(start_xy, start_heading, goal_xy, goal_yaw, end_xy, turn_rad):
    """robocasa.step_economy: the evidence that a drive with the constant base command map, which ended not ok,
    contradicts that map; None when it does not. Measured from the base pose at the drive start (``start_xy`` world m,
    ``start_heading`` rad) to the pose after it (``end_xy`` world m), in the base frame at the start (x forward, y
    left): goal_distance_m, [start, end] distance of the base origin from ``goal_xy`` (None without a position goal);
    displacement_m, the base-origin displacement; desired_direction, the unit direction from the start to ``goal_xy``
    (None without a position goal or with the goal within 1e-4 m of the start, where the drive commands no
    translation); along_desired_m, the displacement's component along it; turn_rad, the drive's measured heading change
    (rad, counter-clockwise positive, summed over its control steps, so a turn past half a revolution keeps its sign);
    commanded_turn_rad, the heading goal ``goal_yaw`` minus the start heading, wrapped to [-pi, pi] as the drive turns
    (None without a heading goal). The map is contradicted when the end distance exceeds the start distance by more
    than BASE_MAP_CONTRADICTION_M (which every along_desired_m below -BASE_MAP_CONTRADICTION_M implies) or turn_rad is
    more than BASE_MAP_CONTRADICTION_RAD against a non-zero commanded turn."""
    c, s = math.cos(-start_heading), math.sin(-start_heading)
    rot = np.array([[c, -s], [s, c]])          # world -> base frame at the drive start
    start = np.asarray(start_xy, float)[:2]
    moved = rot @ (np.asarray(end_xy, float)[:2] - start)
    distances = direction = along = None
    if goal_xy is not None:
        to_goal = rot @ (np.asarray(goal_xy, float)[:2] - start)
        distance = float(np.linalg.norm(to_goal))
        distances = (distance, float(np.linalg.norm(to_goal - moved)))
        if distance > 1e-4:
            direction = to_goal / distance
            along = float(moved @ direction)
    commanded = (None if goal_yaw is None
                 else math.atan2(math.sin(goal_yaw - start_heading), math.cos(goal_yaw - start_heading)))
    against_goal = distances is not None and distances[1] - distances[0] > BASE_MAP_CONTRADICTION_M
    against_turn = bool(commanded) and float(turn_rad) * math.copysign(1.0, commanded) < -BASE_MAP_CONTRADICTION_RAD
    if not (against_goal or against_turn):
        return None
    return dict(goal_distance_m=None if distances is None else [round(value, 4) for value in distances],
                displacement_m=np.round(moved, 4).tolist(),
                desired_direction=None if direction is None else np.round(direction, 4).tolist(),
                along_desired_m=None if along is None else round(along, 4), turn_rad=round(float(turn_rad), 4),
                commanded_turn_rad=None if commanded is None else round(commanded, 4))


def ramp_speed(v_prev, remaining, vmax, amax, dt, gain=BASE_BRAKE_GAIN):
    """Next speed of a trapezoidal profile: accelerate at amax up to vmax, then brake to stop at ``remaining``."""
    remaining = max(remaining, 0.0)
    return max(0.0, min(vmax, v_prev + amax * dt, math.sqrt(2.0 * amax * remaining), gain * remaining))


def carry_profile(length_m, speed_mps, accel_mps2, dt):
    """features.arm_carry_profile: reference positions (m along the path, one per control step of ``dt`` s) of a
    trapezoidal speed profile from rest: accelerate at accel_mps2 up to speed_mps, then brake (speed at most
    sqrt(2 x accel x remaining)) to stop at length_m. The reference speed never exceeds speed_mps; the last entry is
    length_m. Empty for a non-positive length."""
    s, v, out = 0.0, 0.0, []
    length_m = float(length_m)
    while s < length_m - 1e-12:
        v = min(float(speed_mps), v + accel_mps2 * dt, math.sqrt(2.0 * accel_mps2 * (length_m - s)))
        s = min(length_m, s + v * dt)
        out.append(s)
    return out


def carry_step_budget(max_steps, planned_steps):
    """features.arm_carry_profile: step budget of a profiled motion (never below the motion's default)."""
    return max(int(max_steps), int(math.ceil(ARM_CARRY_BUDGET_FACTOR * planned_steps)) + ARM_CARRY_BUDGET_SLACK_STEPS)


def base_command(v_des, v_meas, table=BASE_SPEED_TABLE, gain=0.5):
    """Per-axis base command for a desired velocity: inverted response table plus proportional velocity feedback."""
    v_des, v_meas = np.asarray(v_des, float), np.asarray(v_meas, float)
    ff = np.sign(v_des) * np.interp(np.abs(v_des), *table)
    return np.clip(ff + gain * (v_des - v_meas), -1.0, 1.0)


def grip_drop_width(grasp_width, empty_below_m=GRIP_EMPTY_BELOW_M, narrow_scaled=False):
    """Object drop threshold beyond the expected squeeze or shift of a held object. ``narrow_scaled``
    (robocasa.carry_safety): at most GRIP_DROP_FRACTION x the grasp width, so a grasp narrower than twice the floor
    (empty_below_m + GRIP_DROP_FLOOR_MARGIN_M) loses its object only below that fraction of its own width instead of
    at a fixed floor it may never clear (a 9 mm rim against a 7 mm floor)."""
    width = max(empty_below_m + GRIP_DROP_FLOOR_MARGIN_M,
                min(grasp_width - GRIP_DROP_MARGIN_M, GRIP_DROP_FRACTION * grasp_width))
    return min(width, GRIP_DROP_FRACTION * grasp_width) if narrow_scaled else width


def grip_guard_defaults(grip_target):
    """Documented defaults per grip target; drop_below_m None means 'resolved from the grasp width at arming'."""
    if grip_target == "fixture_handle":  # a handle/knob twists and narrows as the fixture turns: drop only near closure
        return dict(shift_warn_m=0.0, drop_below_m=None, drop_consecutive_steps=GRIP_DROP_STEPS,
                    empty_below_m=GRIP_EMPTY_BELOW_M)
    return dict(shift_warn_m=GRIP_SHIFT_WARN_M, drop_below_m=None, drop_consecutive_steps=GRIP_DROP_STEPS,
                empty_below_m=GRIP_EMPTY_BELOW_M)


def resolve_grip_guard(grasp_width, grip_target="object", override=None, narrow_scaled=False):
    """Effective thresholds of a grasp: model overrides win; an unset drop_below_m is the documented default
    (object: grip_drop_width of the grasp width, ``narrow_scaled`` under robocasa.carry_safety; fixture_handle: the
    near-closure floor)."""
    guard = grip_guard_defaults(grip_target)
    guard.update({k: v for k, v in (override or {}).items() if v is not None})
    if guard["drop_below_m"] is None:
        floor = guard["empty_below_m"] + GRIP_DROP_FLOOR_MARGIN_M
        guard["drop_below_m"] = floor if grip_target == "fixture_handle" else grip_drop_width(
            grasp_width, guard["empty_below_m"], narrow_scaled)
    guard["drop_below_m"] = float(guard["drop_below_m"])
    return guard


def grip_state(width, grasp_width, handle=False, guard=None):
    """One reading against the recorded grasp: 'ok', 'shift' (narrowed by more than shift_warn_m, still held) or 'drop'
    (below drop_below_m). Unarmed ('ok') without a grasp. ``guard`` is a resolved grip guard; without it the documented
    defaults for the grasp width (``handle``: fixture_handle) apply."""
    if guard is None:
        if grasp_width is None:
            return "ok"
        guard = resolve_grip_guard(grasp_width, "fixture_handle" if handle else "object")
    if grasp_width is None or grasp_width <= guard["empty_below_m"]:
        return "ok"
    if width < guard["drop_below_m"]:
        return "drop"
    shift = guard["shift_warn_m"]
    return "shift" if shift and width < grasp_width - shift else "ok"


def grip_lost(width, grasp_width, handle=False):
    """True when one reading is below the drop threshold (the executor also needs drop_consecutive_steps in a row)."""
    return grip_state(width, grasp_width, handle) == "drop"


def gripper_settled(widths, tol=GRIP_SETTLE_M, steps=GRIP_SETTLE_STEPS):
    """True when the last ``steps`` per-step changes of the finger opening are all below ``tol``."""
    if len(widths) < steps + 1:
        return False
    tail = np.asarray(widths[-steps - 1:], float)
    return bool(np.all(np.abs(np.diff(tail)) < tol))


def close_is_empty(width, empty_below_m=GRIP_EMPTY_BELOW_M):
    """A settled close at or below this opening holds nothing (finger pads touching)."""
    return width <= empty_below_m


def tuck_point(p, mount, radius=TUCK_RADIUS_M, trigger=TUCK_TRIGGER_M):
    """Grip-site point pulled horizontally toward the arm mount to ``radius`` at the same height; None if already in."""
    d = np.asarray(p[:2], float) - np.asarray(mount[:2], float)
    r = float(np.linalg.norm(d))
    if r <= trigger:
        return None
    xy = np.asarray(mount[:2], float) + d * (radius / r)
    return np.array([xy[0], xy[1], float(p[2])])


def robot_snapshot(model, data):
    """Robot-only joint positions (arm 7, base 3, torso 1, fingers 2) plus the grip-site position and the base
    origin in world metres, read from MuJoCo ``data`` by joint/site/body name. No object or fixture state."""
    import mujoco

    def qpos(names):
        return [float(data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]])
                for name in names]
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, GRIP_SITE)
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BASE_BODY)
    return dict(arm=qpos(ARM_JOINTS), base=qpos(BASE_JOINTS), torso=qpos((TORSO_JOINT,))[0], fingers=qpos(FINGER_JOINTS),
                grip_site_m=[float(v) for v in data.site_xpos[site]], base_origin_m=[float(v) for v in data.xpos[base]],
                base_boxes=base_collision_boxes(model, data))


def base_collision_boxes(model, data):
    """The mobile base's collision geoms (body prefix BASE_BOX_PREFIX, contype or conaffinity non-zero) as oriented
    boxes posed in ``data``: [{geom, centre_m, rotation, half_extents_m}] from the model geom_aabb. Robot geometry
    only (the pedestal-feet footprint box and the torso support columns); never object or fixture geoms."""
    import mujoco
    boxes = []
    for g in range(model.ngeom):
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or ""
        if not body.startswith(BASE_BOX_PREFIX) or not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        R = data.geom_xmat[g].reshape(3, 3)
        boxes.append(dict(geom=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g),
                          centre_m=[float(v) for v in data.geom_xpos[g] + R @ model.geom_aabb[g][:3]],
                          rotation=[[float(v) for v in row] for row in R],
                          half_extents_m=[float(v) for v in model.geom_aabb[g][3:]]))
    return boxes


def joint_path_count(q_from, q_goal, p_from, p_goal, step_m, step_rad=None):
    """Waypoints of a joint-interpolated path (path_kind 'joint'): one per ``step_rad`` (default JOINT_PATH_STEP_RAD;
    robocasa.speed_control: speed_terms' joint_path_step_rad) of the largest joint change or per step_m of grip-site
    travel, whichever needs more."""
    step_rad = JOINT_PATH_STEP_RAD if step_rad is None else step_rad
    return int(max(np.ceil(np.max(np.abs(np.asarray(q_goal) - np.asarray(q_from))) / step_rad),
                   np.ceil(np.linalg.norm(np.asarray(p_goal, float) - np.asarray(p_from, float)) / step_m), 1))


def path_kind_of(R_from, rotation):
    """'joint' for a grip-site reorientation above JOINT_PATH_MIN_TURN, else 'cartesian' (the rule move() follows)."""
    turn = float(np.linalg.norm(rotvec(np.asarray(rotation) @ np.asarray(R_from).T))) if rotation is not None else 0.0
    return "joint" if turn > JOINT_PATH_MIN_TURN else "cartesian"


_DATA_ARRAY_FIELDS = {}


def copy_data(mj, dst, model, src):
    """``mj_copyData(dst, model, src)``: the official RoboCasa stack pins MuJoCo 3.3.1, whose Python bindings have no
    ``mj_copyData``. There every array field of ``src`` (state, derived kinematics, Jacobian inputs, contacts as
    arrays) and its ``time`` are copied into ``dst`` in place, which is what the scratch-data readers here use; with
    ``mj_copyData`` available it is called as before."""
    copy = getattr(mj, "mj_copyData", None)
    if copy is not None:
        copy(dst, model, src)
        return
    names = _DATA_ARRAY_FIELDS.get(type(src))
    if names is None:
        names = []
        for name in dir(src):
            if name.startswith("_"):
                continue
            try:
                value = getattr(src, name)
            except Exception:  # properties that need arguments or are unavailable on this build
                continue
            if isinstance(value, np.ndarray):
                names.append(name)
        _DATA_ARRAY_FIELDS[type(src)] = names = tuple(names)
    for name in names:
        target = getattr(dst, name)
        value = getattr(src, name)
        if target.shape == value.shape:
            np.copyto(target, value)
    dst.time = src.time


class Kinematics:
    """Damped-least-squares IK for the 7 arm joints on a scratch copy of the live model."""

    def __init__(self, model, live_data):
        import mujoco
        self.mj, self.m, self.live = mujoco, model, live_data
        self.d = mujoco.MjData(model)
        self.site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, GRIP_SITE)
        joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in ARM_JOINTS]
        self.qadr = np.array([model.jnt_qposadr[j] for j in joints])
        self.dadr = np.array([model.jnt_dofadr[j] for j in joints])
        self.lo = np.array([model.jnt_range[j][0] for j in joints])
        self.hi = np.array([model.jnt_range[j][1] for j in joints])
        self.mount_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MOUNT_SITE)
        self.body = None  # {qpos address: value}: scratch base/torso pose for previews (None: live body pose)

    def sync(self):
        copy_data(self.mj, self.d, self.m, self.live)
        if self.body:
            for adr, value in self.body.items():
                self.d.qpos[adr] = value
            self.mj.mj_kinematics(self.m, self.d)
            self.mj.mj_comPos(self.m, self.d)

    def set_body(self, xy=None, yaw=None, torso=None):
        """Scratch body pose for previews: later solves and fk() see the base origin at world ``xy`` with heading
        ``yaw`` and the torso at ``torso`` (None keeps the live value). Physics is untouched; clear_body() restores."""
        mj, m, d = self.mj, self.m, self.d
        ids = {name: mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name) for name in (*BASE_JOINTS, TORSO_JOINT)}
        base = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, BASE_BODY)
        copy_data(mj, d, m, self.live)
        body = {}
        if yaw is not None:
            R = self.live.xmat[base].reshape(3, 3)
            dyaw = float(yaw) - math.atan2(R[1, 0], R[0, 0])
            j = ids[BASE_JOINTS[2]]
            body[m.jnt_qposadr[j]] = float(d.qpos[m.jnt_qposadr[j]]) + math.atan2(math.sin(dyaw), math.cos(dyaw)) * float(
                np.sign(self.live.xaxis[j][2]) or 1.0)
        if torso is not None:
            body[m.jnt_qposadr[ids[TORSO_JOINT]]] = float(torso)
        if xy is not None:
            # The yaw hinge axis is off the base origin, so turn first; the slides then translate the turned base.
            for adr, value in body.items():
                d.qpos[adr] = value
            mj.mj_kinematics(m, d)
            slides = [ids[name] for name in BASE_JOINTS[:2]]
            A = np.column_stack([d.xaxis[j][:2] for j in slides])
            dq = np.linalg.lstsq(A, np.asarray(xy, float) - d.xpos[base][:2], rcond=None)[0]
            for j, delta in zip(slides, dq):
                body[m.jnt_qposadr[j]] = float(d.qpos[m.jnt_qposadr[j]]) + float(delta)
        self.body = body or None

    def clear_body(self):
        self.body = None

    # ---- features.clearance_evidence: robot geometry only (never object or fixture geoms) ----
    def _clearance_ids(self):
        if getattr(self, "_point_ids", None) is None:
            mj, m = self.mj, self.m
            points = []
            for name, geom, radius in BODY_POINTS:
                if geom is None:
                    points.append((name, mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, name), -1, float(radius), "declared"))
                    continue
                g = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, geom)
                if g < 0:
                    raise ValueError(f"clearance_geom_missing:{geom}")
                points.append((name, int(m.geom_bodyid[g]), g, float(m.geom_rbound[g]) if radius is None else float(radius),
                               "model_geom_rbound" if radius is None else "declared_override"))
            self._point_ids = points
            self._robot_geoms = [g for g in range(m.ngeom)
                                 if (m.geom_contype[g] or m.geom_conaffinity[g])
                                 and (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "").startswith(ROBOT_BODY_PREFIXES)]
            self._pose_data = mj.MjData(m)
        return self._point_ids

    def body_point_specs(self):
        """[(name, radius_m, radius_source)] of BODY_POINTS, read from the model."""
        return [(name, radius, source) for name, _b, _g, radius, source in self._clearance_ids()]

    def body_points(self, q):
        """World positions of BODY_POINTS for arm joints ``q`` on the scratch data at its current body pose (robot
        kinematics only; the caller syncs). A point is its collision geom's centre, or the body origin."""
        ids = self._clearance_ids()
        self.d.qpos[self.qadr] = q
        self.mj.mj_kinematics(self.m, self.d)
        return np.array([self.d.geom_xpos[g] if g >= 0 else self.d.xpos[b] for _n, b, g, _r, _s in ids], float)

    def grip_site(self):
        """Grip-site position on the scratch data as last posed."""
        return self.d.site_xpos[self.site].copy()

    def robot_boxes(self, snapshot):
        """Oriented boxes (centre, rotation, half extents; model geom_aabb) of the robot collision geoms posed at a
        robot_snapshot (arm, base, torso, fingers) on a second scratch MjData; objects and fixtures are never read."""
        self._clearance_ids()
        mj, m, d = self.mj, self.m, self._pose_data
        copy_data(mj, d, m, self.live)
        for names, values in ((ARM_JOINTS, snapshot["arm"]), (BASE_JOINTS, snapshot["base"]),
                              ((TORSO_JOINT,), [snapshot["torso"]]), (FINGER_JOINTS, snapshot["fingers"])):
            for name, value in zip(names, values):
                d.qpos[m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)]] = float(value)
        mj.mj_kinematics(m, d)
        boxes = []
        for g in self._robot_geoms:
            R = d.geom_xmat[g].reshape(3, 3).copy()
            boxes.append((d.geom_xpos[g] + R @ m.geom_aabb[g][:3], R, np.array(m.geom_aabb[g][3:], float)))
        return boxes

    def base_footprint(self):
        """(centre, rotation, half extents) of BASE_FOOTPRINT_GEOM at the live pose (model geom_aabb; robot only)."""
        mj, m, live = self.mj, self.m, self.live
        g = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, BASE_FOOTPRINT_GEOM)
        if g < 0:
            raise ValueError(f"clearance_geom_missing:{BASE_FOOTPRINT_GEOM}")
        R = live.geom_xmat[g].reshape(3, 3).copy()
        return live.geom_xpos[g] + R @ m.geom_aabb[g][:3], R, np.array(m.geom_aabb[g][3:], float)

    def base_origin(self):
        """Live world position of the base origin (mobilebase0_base)."""
        return self.live.xpos[self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_BODY, BASE_BODY)].copy()

    def fk(self, q=None):
        """Grip-site pose and arm-mount position for arm joints ``q`` (default live) at the scratch body pose."""
        self.sync()
        p, R = self.pose(np.array(self.live.qpos[self.qadr], float) if q is None else q)
        return p, R, self.d.site_xpos[self.mount_site].copy()

    def pose(self, q=None):
        if q is not None:
            self.d.qpos[self.qadr] = q
            self.mj.mj_kinematics(self.m, self.d)
            self.mj.mj_comPos(self.m, self.d)  # mj_jacSite reads cdof/subtree_com, which mj_kinematics leaves stale
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, position, rotation=None, q_seed=None, extra_seeds=(), random_restarts=True, **kwargs):
        """Best of several seeds: (q, position_error_m, rotation_error_rad); rotation None means position-only.
        random_restarts=False (features.program_preview_actions base search) skips the RANDOM_RESTARTS seeds."""
        self.sync()
        current = np.array(self.live.qpos[self.qadr], float)
        seeds = [current if q_seed is None else np.asarray(q_seed, float), current, *extra_seeds]
        for wrist in (math.pi / 2, -math.pi / 2):
            shifted = current.copy()
            shifted[6] = np.clip(shifted[6] + wrist, self.lo[6], self.hi[6])
            seeds.append(shifted)
        rng = np.random.default_rng(0)  # deterministic restarts, only used when the structured seeds fail
        seeds += [self.lo + rng.random(7) * (self.hi - self.lo) for _ in range(RANDOM_RESTARTS if random_restarts else 0)]
        best = None
        for seed in seeds:
            result = self._solve_from(position, rotation, seed, **kwargs)
            score = result[1] + 0.1 * result[2] + 0.01 * float(np.linalg.norm(result[0] - current))
            if best is None or score < best[0]:
                best = (score, result)
            if result[1] <= 0.004 and result[2] <= 0.03:
                break
        return best[1]

    def _solve_from(self, position, rotation, q, iterations=200, pos_tol=0.004, rot_tol=0.03, damping=0.05):
        q = np.array(q, float)
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iterations):
            p, R = self.pose(q)
            e_p = np.asarray(position, float) - p
            e_r = rotvec(np.asarray(rotation) @ R.T) if rotation is not None else np.zeros(3)
            if np.linalg.norm(e_p) < pos_tol and np.linalg.norm(e_r) < rot_tol:
                break
            self.mj.mj_jacSite(self.m, self.d, jacp, jacr, self.site)
            J = np.vstack([jacp[:, self.dadr], jacr[:, self.dadr]]) if rotation is not None else jacp[:, self.dadr]
            e = np.concatenate([e_p, e_r]) if rotation is not None else e_p
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(J.shape[0]), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        p, R = self.pose(q)
        rot_err = float(np.linalg.norm(rotvec(np.asarray(rotation) @ R.T))) if rotation is not None else 0.0
        return q, float(np.linalg.norm(np.asarray(position) - p)), rot_err


def _with_clearance(out, clearance):
    if clearance is not None:
        out["path_clearance"] = clearance
    return out


def _tol(position_m, rotation_rad=None):
    out = dict(position_m=round(float(position_m), 4))
    if rotation_rad is not None:
        out["rotation_rad"] = round(float(rotation_rad), 4)
    return out


class MotionExecutor:
    """Streams native actions for arm, gripper, torso and base; every motion reports measured outcome."""

    clearance = None        # features.clearance_evidence (class defaults keep executors built without __init__ off)
    carry_receipts = False  # features.carry_receipts
    carry_grip_shift_stop = False  # features.carry_grip_shift_stop
    shift_stop = None  # features.carry_grip_shift_stop: {after, start} while a stage runs with the stop armed
    grasp_shift_index, grasp_reference_width = 0, None
    # features.articulation_probe: the last probe fit, a serial per arming close (so a fit names the grasp it was
    # measured in), where the current fixture_handle grasp closed, and the releases of fixture_handle grasps.
    articulation_probe = False
    # features.program_preview_actions: unreachable preview checks add ik_residual and a base displacement search.
    preview_reach_diagnostics = False
    probe_fit, grasp_serial, handle_grasp, handle_releases = None, 0, None, ()
    # features.carry_grip_shift_stop (safety_overrides): a count of closes and what the last one armed
    # {grip_target, armed_width_m (None: nothing held), guard (resolved thresholds at arming)}, kept as armed so a
    # later re-record or grip_shift does not change the default a stage's grip_guard is compared with.
    close_count, last_close = 0, None
    # features.arm_carry_profile: the stage runner passes a carry profile to move() for object-carrying arm stages and
    # relabels a grip_shift stop whose fingers are already below the drop width (slip_stop_drop).
    arm_carry_profile = False
    # robocasa.stage_step_receipts: {part: control steps} counted by step() (STEP_PARTS; None: nothing is counted, the
    # default), and the part the steps being taken are spent on (set by spending(); None: 'motion').
    step_parts = None
    _step_part = None
    # robocasa.speed_control: arm stages may set speed_preset / speed_scale; the stage runner passes the resolved
    # speed (stages.speed_settings, speed_terms) to move().
    speed_control = False
    # robocasa.step_economy: skipped and settle-ended opens (gripper), the constant base command map and the carry
    # profile only while the jaws hold something (base_goal). While the stage runner sets defer_holds for a program, an
    # arm motion runs no post-motion hold of its own: pending_hold keeps the steps it owes, every later control step
    # without an arm command pays one, and the runner holds the rest when the program ends. constant_map_contradicted:
    # a drive contradicted the constant base command map (constant_map_contradiction), so the next drive probes and no
    # later drive uses the constant map.
    step_economy = False
    defer_holds, pending_hold = False, 0
    constant_map_contradicted = False
    # robocasa.carry_safety: the carry gate, the grip-shift stop of carrying base stages, the carry yaw-rate cap, guard
    # readings in every control step of an armed grasp (holds, torso and the base calibration included), loss decisions
    # (partial_loss or lost, settle_loss) and the grasp report. hold_record: the grasp from its close to the next open
    # {grip_target, reference_width_m (the close's width, replaced where a grasp stage's lift re-records the guard:
    # rerecord_grasp), shift_index (len(grip_shifts) at its close), losses [loss reports], re_closes (re-closes in the
    # air)}; None without a grasp. pending_loss: a loss the guard decided, until the stage runner
    # settles it (no motion runs meanwhile). _hold_contact: (contact, contact_width) of the motion whose post-motion hold
    # is running, so its readings keep that motion's contact rule.
    carry_safety = False
    hold_record = pending_loss = None
    _hold_contact = None
    # robocasa.motion_early_stop: the stage runner arms the slow-progress stop of its arm motions (move(early_stop=...),
    # slow_progress_check) and reports twist ratchets. 'observe' (replay instrumentation only, never a run) arms the
    # motions without ever stopping one and changes no receipt; with progress_trace a callable, every armed motion hands
    # it one record of its converging part (progress_trace_record).
    motion_early_stop = False
    progress_trace = None

    def __init__(self, facade, client, check_cancelled=None, clearance=None, carry_receipts=False,
                 carry_grip_shift_stop=False, articulation_probe=False, arm_carry_profile=False):
        self.facade, self.env_client = facade, client
        # features.clearance_evidence: a robocasa_clearance.ClearanceMaps (None: no clearance evidence anywhere).
        self.clearance = clearance
        # features.carry_receipts: tuck/carry_check/base receipt fields R1-R3 (program-result-semantics.md).
        self.carry_receipts = bool(carry_receipts)
        # features.carry_grip_shift_stop: the stage runner arms shift_stop on object-carrying stages.
        self.carry_grip_shift_stop = bool(carry_grip_shift_stop)
        # features.articulation_probe: fixture_handle grasp/release positions are recorded (proprioception only).
        self.articulation_probe = bool(articulation_probe)
        # features.arm_carry_profile: profiled object-carrying arm stages and the grip_shift stop drop relabel.
        self.arm_carry_profile = bool(arm_carry_profile)
        self.handle_releases = []
        self.env = facade.env
        self.robot = self.env.robots[0]
        self.cc = self.robot.composite_controller
        self.arm = self.cc.part_controllers["right"]
        self.split = dict(self.cc._action_split_indexes)
        self.dim = int(self.env.action_dim)
        self.kin = Kinematics(self.env.sim.model._model, self.env.sim.data._data)
        self.check_cancelled = check_cancelled
        self.gripper_cmd = GRIPPER_OPEN if self.gripper_width() > 0.03 else GRIPPER_CLOSE
        self.grasp_width = None   # armed grasp (set by each close that holds something); None: grip guard unarmed
        self.grip_target, self.guard_override = "object", None   # what the last close declared it grips
        self.guard = grip_guard_defaults("object")                 # resolved thresholds of the armed grasp
        self.drop_count = 0       # consecutive readings below the drop threshold
        self.grip_shifts = []     # non-fatal narrowing warnings, collected per stage by the stage runner
        self.grasp_shift_index = 0          # len(grip_shifts) at the close that armed the current grasp
        self.grasp_reference_width = None   # width the grasp was last armed at (close, or re-record after a lift)
        self.base_map = None
        self.dt = 1.0 / float(getattr(self.env, "control_freq", CONTROL_HZ))

    @property
    def grasp_handle(self):
        return self.grip_target == "fixture_handle"

    # ---- measurements (proprioception only) ----
    def tcp(self):
        site = self.kin.site
        d = self.env.sim.data._data
        return d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()

    def gripper_width(self):
        q = np.asarray(self.env_client.current_raw_obs.get("robot0_gripper_qpos", [0.04, -0.04]), float)
        return float(abs(q[0] - q[1])) if q.size >= 2 else 0.0

    def base_pose(self):
        obs = self.env_client.current_raw_obs
        pos = np.asarray(obs["robot0_base_pos"], float)
        x, y, z, w = (float(v) for v in obs["robot0_base_quat"])
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return pos, yaw

    def holding(self):
        return bool(self.gripper_cmd > 0 and self.gripper_width() > self.guard["empty_below_m"])

    def armed_thresholds(self):
        """The grip guard in force (reported by every close/grasp that arms it); None when unarmed."""
        if self.grasp_width is None:
            return None
        return dict(grip_target=self.grip_target, grasp_width_m=round(self.grasp_width, 4),
                    **{k: round(v, 4) if isinstance(v, float) else v for k, v in self.guard.items()})

    def grasp_receipt(self):
        """features.carry_receipts R3: grip_shift events since the close that armed the grasp, and the narrowing of the
        finger opening below the armed grasp width (grasp_width_m; re-recorded after a grasp's lift). None unarmed."""
        if self.grasp_width is None or self.grasp_reference_width is None:
            return dict(grip_shifts_since_grasp=None, narrowing_since_grasp_m=None)
        return dict(grip_shifts_since_grasp=len(self.grip_shifts) - self.grasp_shift_index,
                    narrowing_since_grasp_m=round(float(self.grasp_reference_width - self.gripper_width()), 4))

    def _arm(self, width):
        self.grasp_width = width
        self.grasp_reference_width = width
        self.guard = resolve_grip_guard(width, self.grip_target, self.guard_override, narrow_scaled=self.carry_safety)
        self.drop_count = 0

    def _disarm(self):
        self.grasp_width = None
        self.drop_count = 0

    def grip_event(self, gripper=None, contact=False, contact_width=None):
        """Grip check for one control step: None, 'lost' or 'contact'. A drop needs drop_consecutive_steps consecutive
        readings below drop_below_m and is reported once (the grasp is then disarmed). A narrowing by more than
        shift_warn_m is a non-fatal grip shift: recorded in ``grip_shifts`` and the grasp width re-recorded, detection
        stays armed. With ``contact`` (place lower/probe) any narrowing above the near-closure floor is the held
        object meeting the support and returns 'contact'. ``contact_width`` (features.arm_carry_profile: the finger
        opening at the start of a profiled lower) measures that narrowing from min(grasp width, contact_width), so
        creep of the fingers before the motion (under shift_warn_m, never re-recorded) is not read as contact."""
        if gripper is not None and gripper <= 0:
            self.note_handle_release("motion_gripper_open")  # features.articulation_probe (no-op otherwise)
            self._disarm()  # a move/line with gripper 'open' lets go on purpose
            if self.carry_safety:
                self._end_hold()
        if (self.gripper_cmd if gripper is None else gripper) <= 0 or self.grasp_width is None:
            self.drop_count = 0
            return None
        if self.carry_safety and self.pending_loss is not None:
            return "lost"  # robocasa.carry_safety: a decided loss stops every later motion until it is settled
        width = self.gripper_width()
        state = grip_state(width, self.grasp_width, guard=self.guard)
        floor = self.guard["empty_below_m"] + GRIP_DROP_FLOOR_MARGIN_M
        reference = self.grasp_width if contact_width is None else min(self.grasp_width, contact_width)
        if contact and width < reference - CONTACT_NARROWING_M and width > floor:
            self.drop_count = 0
            return "contact"
        if state == "drop":
            self.drop_count += 1
            if self.drop_count < self.guard["drop_consecutive_steps"]:
                return None
            if self.carry_safety:
                # robocasa.carry_safety: decided now, classified (partial_loss or lost) once the opening settles.
                self.pending_loss = dict(detected_in=self._step_part or "motion",
                                         opening_at_decision_m=round(float(width), 4),
                                         drop_below_m=round(float(self.guard["drop_below_m"]), 4),
                                         grasp_width_m=round(float(self.grasp_width), 4))
                self.drop_count = 0
                return "lost"
            self._disarm()
            return "lost"
        self.drop_count = 0
        if state == "shift":
            self.grip_shifts.append(dict(grasp_width_m=round(self.grasp_width, 4), finger_opening_m=round(width, 4)))
            self.grasp_width = width
        return None

    def grip_lost(self, gripper=None):
        return self.grip_event(gripper) == "lost"

    # ---- robocasa.carry_safety (inert while carry_safety is False) ----
    def _hold_read(self):
        """One guard reading after a control step that no motion loop reads (holds, waits, the torso, the base
        calibration), with the contact rule of the motion whose post-motion hold is running (_hold_contact)."""
        if self.pending_loss is None and self.grasp_width is not None and self.gripper_cmd > 0:
            contact, contact_width = self._hold_contact or (False, None)
            self.grip_event(None, contact, contact_width)

    @contextmanager
    def _post_motion_reads(self, contact, contact_width):
        """The post-motion hold of a motion reads the guard with that motion's contact rule (place lower and probe treat a
        narrowing as support contact)."""
        previous, self._hold_contact = self._hold_contact, (bool(contact), contact_width)
        try:
            yield
        finally:
            self._hold_contact = previous

    def _record_close(self, width, was_closed, grip_target):
        """A close settled at ``width`` (None: empty, it holds nothing). A close while the gripper was already commanded
        closed (a re-close in the air) continues the grasp, history and reference width included; any other close
        starts one, its reference width the close's."""
        if width is None:
            self.hold_record = None
            return
        if was_closed and self.hold_record is not None:
            self.hold_record["re_closes"] += 1
            self.hold_record["grip_target"] = grip_target
            return
        self.hold_record = dict(grip_target=grip_target, reference_width_m=float(width),
                                shift_index=len(self.grip_shifts), losses=[], re_closes=0)

    def _end_hold(self):
        """An open lets go on purpose: the grasp and an undecided loss end."""
        self.hold_record = self.pending_loss = None

    def _pending_loss_result(self, start_p, steps=0, **extra):
        """A motion asked to run while a loss waits to be settled: it does not move."""
        p, _ = self.tcp()
        return dict(ok=False, reason="grip_lost", steps=steps, final_position_m=np.round(p, 4).tolist(),
                    travelled_m=round(float(np.linalg.norm(np.asarray(p) - np.asarray(start_p))), 4),
                    finger_opening_m=round(self.gripper_width(), 4), **extra)

    def settle_loss(self):
        """Decide the pending loss. The gripper stays commanded closed and the arm holds still until the finger opening
        settles (the close's rule: changes under GRIP_SETTLE_M per step for GRIP_SETTLE_STEPS steps), at most
        GRIP_CLOSE_MAX_STEPS steps, and not at all when it is already at or below empty_below_m. Settled above
        empty_below_m, something is still between the fingers: partial_loss, and the guard is re-armed at that width;
        otherwise lost, and the guard is disarmed. The grasp's loss reports get the result. A settle that a cancellation
        or the episode's end interrupts (raised out of a step) leaves the loss pending for abandon_loss. Returns the
        evidence {outcome, detected_in (the step part whose reading decided it), opening_at_decision_m, finger_opening_m
        (after the settle), drop_below_m, empty_below_m, grasp_width_m (armed when the loss was decided), settle_steps,
        settled}."""
        report = dict(self.pending_loss, outcome="undecided")
        empty = float(self.guard["empty_below_m"])
        widths, settled, steps = [self.gripper_width()], False, 0
        if widths[-1] > empty and self.gripper_cmd > 0:
            with self.spending("grip_loss_settle"):
                while steps < GRIP_CLOSE_MAX_STEPS:
                    self.step()
                    steps += 1
                    widths.append(self.gripper_width())
                    if widths[-1] <= empty:
                        break
                    if gripper_settled(widths):
                        settled = True
                        break
        width = float(widths[-1])
        partial = bool(settled and width > empty and self.gripper_cmd > 0)
        report.update(outcome="partial_loss" if partial else "lost", finger_opening_m=round(width, 4))
        self.pending_loss = None
        if self.hold_record is not None:
            self.hold_record["losses"].append(report)
        if partial:
            self._arm(width)
        else:
            self._disarm()
        return dict(report, empty_below_m=round(empty, 4), settle_steps=steps, settled=settled)

    def abandon_loss(self, interrupted):
        """The pending loss when its settle cannot run (``interrupted``: 'stopped_by_cancel', or the stage stop reason of
        the episode's end): it is no longer pending, the grasp's loss reports get it as undecided, and the guard stays
        as it was. Returns {outcome 'undecided', interrupted, detected_in, opening_at_decision_m, drop_below_m,
        grasp_width_m, finger_opening_m (now)}."""
        pending, self.pending_loss = self.pending_loss, None
        report = dict(pending, outcome="undecided", interrupted=interrupted,
                      finger_opening_m=round(float(self.gripper_width()), 4))
        if self.hold_record is not None:
            self.hold_record["losses"].append(report)
        return dict(report)

    def carry_gate(self):
        """The carry gate's reading of the grasp's history (None without a grasp): failed lists the rules that hold
        (grip_shift: a warning since the close; narrowed: the opening now below CARRY_GATE_OPENING_RATIO x the grasp's
        reference width, the close's or the one a grasp stage's lift re-recorded; loss_reported: a loss report on this
        grasp), with the numbers."""
        record = self.hold_record
        if record is None:
            return None
        width, reference = float(self.gripper_width()), record["reference_width_m"]
        shifts = len(self.grip_shifts) - record["shift_index"]
        rules = (("grip_shift", shifts > 0), ("narrowed", width < CARRY_GATE_OPENING_RATIO * reference),
                 ("loss_reported", bool(record["losses"])))
        return dict(failed=[name for name, hit in rules if hit], grip_shift_warnings=shifts,
                    reference_width_m=round(reference, 4), finger_opening_m=round(width, 4),
                    opening_ratio=round(width / reference, 3), ratio_limit=CARRY_GATE_OPENING_RATIO,
                    loss_reports=[dict(outcome=row["outcome"], detected_in=row["detected_in"],
                                       finger_opening_m=row.get("finger_opening_m", row["opening_at_decision_m"]),
                                       drop_below_m=row["drop_below_m"])
                                  for row in record["losses"]],
                    re_closes_in_air=record["re_closes"])

    def grip_report(self):
        """The grasp as measured now while the jaws hold something (None otherwise): finger_opening_m, grasp_width_m
        (the width the guard compares with: the close's, re-recorded after a lift or a grip_shift; None while no guard
        is armed) and, from the grasp's record, reference_width_m (the carry gate's reference: the close's width or the
        one a grasp stage's lift re-recorded), narrowing_m (reference width minus the opening now), opening_ratio (the
        opening now over the reference width), grip_shifts and loss_reports (counts since the close)."""
        if not self.holding():
            return None
        width = float(self.gripper_width())
        out = dict(finger_opening_m=round(width, 4),
                   grasp_width_m=None if self.grasp_width is None else round(float(self.grasp_width), 4))
        record = self.hold_record
        if record is not None:
            reference = record["reference_width_m"]
            out.update(reference_width_m=round(reference, 4), narrowing_m=round(reference - width, 4),
                       opening_ratio=round(width / reference, 3),
                       grip_shifts=len(self.grip_shifts) - record["shift_index"], loss_reports=len(record["losses"]))
        return out

    # ---- features.articulation_probe (inert while articulation_probe is False) ----
    def note_handle_grasp(self):
        """A close that armed a fixture_handle grasp: remember where the grip site (and so the handle) was."""
        if self.articulation_probe and self.grasp_width is not None and self.grasp_handle:
            p, _ = self.tcp()
            self.handle_grasp = dict(serial=self.grasp_serial, site=np.asarray(p, float))
        else:
            self.handle_grasp = None

    def note_handle_release(self, how):
        """An intentional open of an armed fixture_handle grasp: record the grip-site change since that grasp's close.
        While held, the handle moves with the grip site, so this is the handle's measured displacement up to the
        release (proprioception only; nothing about the fixture's joints is read)."""
        if not self.articulation_probe or self.grasp_width is None or self.gripper_cmd <= 0 or self.handle_grasp is None:
            return
        p, _ = self.tcp()
        start = self.handle_grasp["site"]
        moved = np.asarray(p, float) - start
        self.handle_releases.append(dict(how=how, grasped_at_m=np.round(start, 4).tolist(),
                                         released_at_m=np.round(p, 4).tolist(),
                                         moved_while_held_m=np.round(moved, 4).tolist(),
                                         moved_distance_m=round(float(np.linalg.norm(moved)), 4)))
        self.handle_grasp = None

    # ---- features.carry_grip_shift_stop (inert while shift_stop is None) ----
    def shift_stop_warnings(self):
        """grip_shift warnings since the stage armed the stop; None when no stop is armed."""
        return None if self.shift_stop is None else len(self.grip_shifts) - self.shift_stop["start"]

    def shift_stop_due(self):
        """True once the armed stage has seen ``after`` grip_shift warnings (the grasp is still held)."""
        return self.shift_stop is not None and self.shift_stop_warnings() >= self.shift_stop["after"]

    def slip_report(self):
        """Measured state when a grip_shift stop fired: warning count, finger opening, grip site and base pose."""
        p, _ = self.tcp()
        base, yaw = self.base_pose()
        return dict(grip_shift_warnings=self.shift_stop_warnings(), grip_shift_stop_after=self.shift_stop["after"],
                    finger_opening_m=round(self.gripper_width(), 4),
                    grasp_width_m=None if self.grasp_width is None else round(self.grasp_width, 4),
                    gripper="closed" if self.gripper_cmd > 0 else "open", grip_site_m=np.round(p, 4).tolist(),
                    base_xy=np.round(np.asarray(base, float)[:2], 4).tolist(), base_yaw_rad=round(float(yaw), 4),
                    hold_steps=GRIP_SLIP_HOLD_STEPS)

    def _grip_slipping_result(self, start_p, steps, tolerances=None, path_kind=None):
        """Arm motion stopped by the grip_shift stop: hold the measured pose with the gripper command unchanged."""
        with self.spending("grip_shift_stop_hold"):
            self.hold(GRIP_SLIP_HOLD_STEPS)
        p, _ = self.tcp()
        out = dict(ok=False, reason="grip_slipping", steps=steps, final_position_m=np.round(p, 4).tolist(),
                   travelled_m=round(float(np.linalg.norm(p - start_p)), 4), finger_opening_m=round(self.gripper_width(), 4))
        if tolerances is not None:
            out.update(effective_tolerances=tolerances, path_kind=path_kind)
        return out

    def slip_stop_drop(self):
        """features.arm_carry_profile (receipt honesty): after a grip_shift stop and its GRIP_SLIP_HOLD_STEPS hold (the
        base brakes first; hold() runs no grip event), a finger opening at or below the armed grasp's drop_below_m
        means the object has left the jaws, possibly during that hold (the guard had not seen drop_consecutive_steps
        readings below it). Disarms the grasp like a detected drop and returns the evidence {detected_by,
        measured_after, hold_steps, finger_opening_m, drop_below_m}; None while the opening is above drop_below_m."""
        width, drop = self.gripper_width(), float(self.guard["drop_below_m"])
        if self.gripper_cmd <= 0 or self.grasp_width is None or width > drop:
            return None
        self._disarm()
        return dict(detected_by="grip_shift_stop", measured_after="stop_hold", hold_steps=GRIP_SLIP_HOLD_STEPS,
                    finger_opening_m=round(width, 4), drop_below_m=round(drop, 4))

    def rerecord_grasp(self, steps=REGRASP_HOLD_STEPS):
        """Hold a few steps after a lift and re-arm the grip guard at the width under the object's weight
        (robocasa.carry_safety: also the grasp's reference width for the carry gate)."""
        with self.spending("rerecord_hold"):
            self.hold(steps)
        width = self.gripper_width()
        if self.gripper_cmd > 0 and self.grasp_width is not None and not close_is_empty(width, self.guard["empty_below_m"]) \
                and self.pending_loss is None:  # robocasa.carry_safety: a loss decided in the hold is not re-armed over
            self._arm(width)
            if self.hold_record is not None:
                self.hold_record["reference_width_m"] = float(width)
        return width

    def mount(self):
        """World position of the arm mount (the OSC origin site), which moves with base and torso."""
        import mujoco
        m, d = self.env.sim.model._model, self.env.sim.data._data
        return d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, MOUNT_SITE)].copy()

    def backoff(self, direction, distance=BACKOFF_M, tol_m=ARM_TOL_M, tol_rad=ARM_TOL_RAD):
        """Short retreat of ``distance`` m against ``direction`` after contact, so the next command does not start
        touching."""
        n = float(np.linalg.norm(direction))
        if n < 1e-6:
            return dict(ok=False, reason="no_direction", distance_m=distance, travelled_m=0.0)
        p, R = self.tcp()
        with self.spending("backoff"):
            result = self.move(p - np.asarray(direction, float) / n * distance, R, step_m=0.01,
                               max_steps=ARM_MAX_STEPS["backoff"], stall_steps=ARM_STALL_WINDOWS["backoff"],
                               tol_m=tol_m, tol_rad=tol_rad)
        return dict(ok=result["ok"], distance_m=distance, travelled_m=result.get("travelled_m", 0.0),
                    effective_tolerances=result.get("effective_tolerances"))

    def torso_height(self):
        import mujoco
        m, d = self.env.sim.model._model, self.env.sim.data._data
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, TORSO_JOINT)
        return float(d.qpos[m.jnt_qposadr[j]])

    # ---- native action ----
    @contextmanager
    def spending(self, part):
        """robocasa.stage_step_receipts: count the control steps taken inside as ``part`` (a STEP_PARTS key). An
        enclosing call that already named a part keeps it (the hold inside a backoff is backoff). Commands nothing."""
        if self._step_part is not None:
            yield
            return
        self._step_part = part
        try:
            yield
        finally:
            self._step_part = None

    def native_action(self, arm=None, gripper=None, base=None, torso=0.0, base_mode=-1.0):
        """The flat native action of one control step in the composite controller's layout: arm OSC delta (6), gripper
        (+1 closes, -1 opens; default the last command), base velocity (3), torso delta, and base_mode last (-1: arm
        deltas from the achieved pose, +1: from the previous desired pose)."""
        a = np.zeros(self.dim)
        a[slice(*self.split["right"])] = np.zeros(6) if arm is None else arm
        a[slice(*self.split["right_gripper"])] = self.gripper_cmd if gripper is None else gripper
        a[slice(*self.split["base"])] = np.zeros(3) if base is None else base
        a[slice(*self.split["torso"])] = torso
        a[-1] = base_mode
        return a

    def hold_action(self):
        """The action of one hold step (``step()`` without arguments, as ``hold`` streams it): zero arm, base and torso
        deltas, the last gripper command, base_mode -1."""
        return self.native_action()

    def step(self, arm=None, gripper=None, base=None, torso=0.0, base_mode=-1.0):
        if self.check_cancelled is not None:
            self.check_cancelled()
        a = self.native_action(arm, gripper, base, torso, base_mode)
        if self.step_parts is not None:
            # Counted as the worker counts: before env.step, whose wrapper may end the episode after stepping.
            part = self._step_part or "motion"
            self.step_parts[part] = self.step_parts.get(part, 0) + 1
        self.env_client.step(a)
        if arm is None and self.pending_hold:
            self.pending_hold -= 1  # robocasa.step_economy: a step without an arm command pays one owed hold step

    def hold(self, steps=3):
        for _ in range(steps):
            self.step()
            if self.carry_safety:
                self._hold_read()  # robocasa.carry_safety: an armed guard reads every held step too

    def _post_motion_hold(self, steps):
        """Control steps a finished arm motion holds before its final residual is measured: ``steps``, or none while a
        robocasa.step_economy program defers holds (the motion then owes ``steps``; see step and pending_hold)."""
        if not self.defer_holds:
            return steps
        self.pending_hold = int(steps)
        return 0

    def arm_delta(self, target_p, target_R):
        p, R = self.tcp()
        Ro = np.asarray(self.arm.origin_ori)
        dp = np.clip(Ro.T @ (np.asarray(target_p) - p) / POS_SCALE, -1, 1)
        if target_R is None:
            dr = np.zeros(3)
        else:
            err_b = Ro.T @ np.asarray(target_R) @ (Ro.T @ R).T
            dr = np.clip(rotvec(err_b) / ROT_SCALE, -1, 1)
        return np.concatenate([dp, dr])

    # ---- primitives of the native motion stack ----
    def move(self, position, rotation=None, *, step_m=0.03, tol_m=ARM_TOL_M, tol_rad=ARM_TOL_RAD,
             max_steps=ARM_MAX_STEPS["move"],
             stall_steps=ARM_STALL_WINDOWS["move"], stall_min_progress_m=ARM_STALL_MIN_PROGRESS_M, gripper=None,
             expect_contact=False, narrowing_is_contact=False, profile=None, speed=None, early_stop=None):
        """Cartesian straight-line move of the grip site; returns measured outcome. ok when the final residual is within
        (tol_m, tol_rad); the controller converges to CONVERGE_FRACTION of them. With ``narrowing_is_contact`` (place
        lower/probe) the held object's fingers narrowing stops the move as support contact. ``profile``
        (features.arm_carry_profile) {speed_mps, accel_mps2}: first track a carry_profile reference along the path
        (see _carry_reference), then converge as usual; reported as carry_profile. ``speed`` (robocasa.speed_control:
        speed_terms of the stage's speed scale; None: the constants) sets the joint-path waypoint spacing and settle
        steps, the convergence fraction and the post-motion hold; the caller scales stall_steps (stall_window).
        ``early_stop`` (robocasa.motion_early_stop: {model, estimated_steps, overdue_after_steps} of
        step_costs.slow_progress_bound) arms the slow-progress stop in the converging part (slow_progress_check, with
        stall_steps as its window and slow_progress_remaining, the way left into the tolerance, as what it projects):
        the motion then ends as blocked by its stall guard (stopped_by_resistance with ``expect_contact``) and its
        stall_guard reports fired_by 'slow_progress' with the numbers, or 'no_progress' when the window stopped it. With
        'observe' true (replay instrumentation) nothing stops and the receipt is unchanged."""
        tolerances = _tol(tol_m, tol_rad)
        if self.carry_safety and self.pending_loss is not None:
            # robocasa.carry_safety: a decided loss is settled before anything moves again.
            return self._pending_loss_result(self.tcp()[0], effective_tolerances=tolerances)
        q_goal, ik_pos_err, ik_rot_err = self.kin.solve(position, rotation)
        if ik_pos_err > IK_ACCEPT_POS_M or ik_rot_err > IK_ACCEPT_ROT_RAD:
            out = dict(ok=False, reason="target_unreachable", ik_position_error_m=round(ik_pos_err, 4),
                       ik_rotation_error_rad=round(ik_rot_err, 3), steps=0, effective_tolerances=tolerances,
                       ik_accept=dict(position_m=IK_ACCEPT_POS_M, rotation_rad=IK_ACCEPT_ROT_RAD))
            if profile is not None:  # features.arm_carry_profile
                out["carry_profile"] = dict(applied=False, skipped="target_unreachable")
            return out
        converge = CONVERGE_FRACTION if speed is None else speed["converge_fraction"]
        conv_m, conv_rad = converge * tol_m, converge * tol_rad
        start_p, start_R = self.tcp()
        target = np.asarray(position, float)
        steps = 0
        q_now = np.array(self.env.sim.data._data.qpos[self.kin.qadr], float)
        pinched = False  # narrowing_is_contact: the fingers narrowed against the support
        path_kind = path_kind_of(start_R, rotation)
        clearance = None
        if self.clearance is not None:  # features.clearance_evidence: measured before any step, never changes the motion
            clearance = self.path_clearance(q_now, q_goal, start_p, start_R, target, rotation, path_kind, step_m)
        carry = reference = phase = None  # features.arm_carry_profile
        if profile is not None:
            carry, reference = self._carry_reference(profile, q_now, q_goal, start_p, start_R, target, rotation,
                                                     path_kind, max_steps, step_m)
            max_steps = carry.get("step_budget", {}).get("effective_max_steps", max_steps)
        # features.arm_carry_profile: a profiled lower/probe measures support contact from the finger opening at its
        # start (contact_reference); None (the armed grasp width) everywhere else.
        contact_width = self._contact_reference(carry, gripper) if narrowing_is_contact else None
        if reference is not None:  # features.arm_carry_profile: the profiled reference replaces the joint waypoints
            phase = self._track_reference(reference, target, rotation, gripper, step_m, max_steps, stall_steps,
                                          stall_min_progress_m, narrowing_is_contact, contact_width)
            steps, pinched = phase["steps"], phase["event"] == "contact"
            if phase["event"] in ("lost", "slipping"):
                result = (self._grip_lost_result if phase["event"] == "lost" else self._grip_slipping_result)(
                    start_p, steps, tolerances, path_kind)
                return _with_clearance(dict(result, carry_profile=self._carry_receipt(carry, phase)), clearance)
        elif path_kind == "joint":
            # Large reorientation: follow the joint-interpolated path to the IK solution. Each waypoint is the
            # forward-kinematic grip-site pose of an interpolated configuration, tracked by the native OSC with
            # its null space steered to that configuration, so position and orientation progress together.
            n = joint_path_count(q_now, q_goal, start_p, target, step_m,
                                 None if speed is None else speed["joint_path_step_rad"])
            settle = JOINT_PATH_SETTLE_STEPS if speed is None else speed["joint_path_settle_steps"]
            lag = 0
            lost = slipping = False
            for k in range(1, n + 1):
                q_k = q_now + (q_goal - q_now) * (k / n)
                p_k, R_k = self.kin.pose(q_k)
                self.arm.initial_joint = q_k
                for _ in range(settle):
                    p, R = self.tcp()
                    self.step(arm=self.arm_delta(p_k, R_k), gripper=gripper)
                    steps += 1
                    event = self.grip_event(gripper, narrowing_is_contact, contact_width)
                    lost, pinched = event == "lost", event == "contact"
                    slipping = not lost and self.shift_stop_due()
                    if lost or pinched or slipping or (np.linalg.norm(p_k - p) < 0.01 and np.linalg.norm(rotvec(R_k @ R.T)) < 0.1):
                        break
                p, R = self.tcp()
                lag = lag + 1 if np.linalg.norm(p_k - p) > 0.05 else 0
                if lost or pinched or slipping or lag >= 3 or steps >= max_steps:
                    break
            if lost:
                return _with_clearance(self._grip_lost_result(start_p, steps, tolerances, path_kind), clearance)
            if slipping:
                return _with_clearance(self._grip_slipping_result(start_p, steps, tolerances, path_kind), clearance)
        self.arm.initial_joint = np.array(q_goal)  # steer the null space toward the IK configuration
        best, since_best = (float("inf"), 0) if phase is None else (phase["best"], phase["since_best"])
        bias = np.zeros(3)  # integral setpoint offset: cancels steady sag (e.g. a held object's weight) near the goal
        # robocasa.motion_early_stop: the best progress at every step of this converging part, the stop's evidence, and
        # with a progress trace this part's start and its per-step (progress, arrived) readings.
        history = [] if early_stop is not None else None
        observe = bool(early_stop is not None and early_stop.get("observe"))
        slow, converge_start, readings = None, steps, []
        while steps < max_steps and not pinched and since_best < stall_steps:
            p, R = self.tcp()
            if phase is not None:  # features.arm_carry_profile: measured grip-site speed over the whole motion
                self._note_speed(phase, p)
            err = target - p
            dist = float(np.linalg.norm(err))
            rot_err = float(np.linalg.norm(rotvec(np.asarray(rotation) @ R.T))) if rotation is not None else 0.0
            if dist < conv_m and rot_err < conv_rad:
                break
            progress = dist + ARM_STALL_ROT_WEIGHT * rot_err  # rotation counts as progress, so pure reorientation is not a stall
            if progress < best - stall_min_progress_m:
                best, since_best = progress, 0
            else:
                since_best += 1
                if since_best >= stall_steps:
                    break
            if history is not None:
                within = dist <= tol_m and rot_err <= tol_rad
                remaining = slow_progress_remaining(dist, rot_err, tol_m, tol_rad)
                if self.progress_trace is not None:
                    readings.append((progress, remaining, within))
                if observe:
                    history.append(best)
                else:
                    slow = slow_progress_check(early_stop, history, best, remaining, steps, stall_steps, max_steps,
                                               within)
                    if slow is not None:
                        break
            if dist < SAG_RADIUS_M and not expect_contact and since_best == 0 and self.holding():
                bias = np.clip(bias + SAG_GAIN * err, -SAG_MAX_M, SAG_MAX_M)  # payload sag only; frozen while stalled
            waypoint = p + err * min(1.0, step_m / max(dist, 1e-9)) + bias
            self.step(arm=self.arm_delta(waypoint, rotation), gripper=gripper)
            steps += 1
            event = self.grip_event(gripper, narrowing_is_contact, contact_width)
            if event == "lost":
                return _with_clearance(self._carry_out(self._grip_lost_result(start_p, steps, tolerances, path_kind),
                                                       carry, phase), clearance)
            if self.shift_stop_due():
                return _with_clearance(self._carry_out(self._grip_slipping_result(start_p, steps, tolerances, path_kind),
                                                       carry, phase), clearance)
            pinched = event == "contact"
        with self.spending("post_motion_hold"), (self._post_motion_reads(narrowing_is_contact, contact_width)
                                                 if self.carry_safety else nullcontext()):
            self.hold(self._post_motion_hold(POST_MOTION_HOLD_STEPS if speed is None
                                             else speed["post_motion_hold_steps"]))
        p, R = self.tcp()
        dist = float(np.linalg.norm(target - p))
        rot_err = float(np.linalg.norm(rotvec(np.asarray(rotation) @ R.T))) if rotation is not None else 0.0
        arrived = dist <= tol_m and rot_err <= tol_rad
        stalled = since_best >= stall_steps or slow is not None
        reason = None if arrived else ("blocked_or_stalled" if stalled else "step_limit")
        if expect_contact and not arrived:
            reason = "stopped_by_resistance" if stalled else reason
        if pinched:  # the held object met the support: the fingers narrowed against it
            reason = "stopped_by_resistance"
        out = dict(ok=arrived, reason=reason, steps=steps, final_position_m=np.round(p, 4).tolist(),
                   position_error_m=round(dist, 4), rotation_error_rad=round(rot_err, 3),
                   travelled_m=round(float(np.linalg.norm(p - start_p)), 4), effective_tolerances=tolerances,
                   path_kind=path_kind)
        if float(np.linalg.norm(bias)) >= 0.0005:
            out["setpoint_bias_m"] = np.round(bias, 4).tolist()
        if stalled and not arrived and not pinched:
            out["stall_guard"] = dict(window_steps=int(stall_steps), min_progress_m=stall_min_progress_m)
            if early_stop is not None and not observe:  # robocasa.motion_early_stop: which stop it was
                out["stall_guard"].update(slow if slow is not None else dict(fired_by="no_progress"))
        if self.progress_trace is not None and early_stop is not None:
            self.progress_trace(progress_trace_record(early_stop, out, stall_steps, stall_min_progress_m, max_steps,
                                                      converge_start, history, readings))
        if pinched:
            out["contact"] = "finger_narrowing"
        if carry is not None:  # features.arm_carry_profile
            out["carry_profile"] = self._carry_receipt(carry, phase)
        if clearance is not None:
            out["path_clearance"] = clearance
            if reason == "blocked_or_stalled":
                out["stall_evidence"] = self.clearance.stall_evidence(*self._live_body_points())
        return out

    # ---- features.arm_carry_profile (inert while move() gets no profile) ----
    def _carry_reference(self, profile, q_now, q_goal, start_p, start_R, target, rotation, path_kind, max_steps, step_m):
        """(carry_profile receipt, reference) of a profiled move. The reference maps a path position s (m) to the
        commanded (grip-site point, rotation or None, arm configuration for the null space or None): cartesian paths
        run along the straight line with the rotation interpolated about one axis by the same path fraction; joint
        paths follow the joint-interpolated configurations, parametrised by the grip-site arc length of their forward
        kinematics (so the speed cap holds along the curved path). A path shorter than ARM_CARRY_MIN_TRAVEL_M (a pure
        reorientation) is not profiled: (receipt with applied false, None)."""
        speed, accel = float(profile["speed_mps"]), float(profile["accel_mps2"])
        q_now, q_goal = np.asarray(q_now, float), np.asarray(q_goal, float)
        start_p, target = np.asarray(start_p, float), np.asarray(target, float)
        if path_kind == "joint":
            fractions = np.linspace(0.0, 1.0, max(20, 4 * joint_path_count(q_now, q_goal, start_p, target, step_m) + 1))
            points = np.array([self.kin.pose(q_now + (q_goal - q_now) * f)[0] for f in fractions])
            arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
            length = float(arc[-1])
        else:
            length = float(np.linalg.norm(target - start_p))
        if length < ARM_CARRY_MIN_TRAVEL_M:
            return dict(applied=False, skipped="short_translation", path_length_m=round(length, 4),
                        min_travel_m=ARM_CARRY_MIN_TRAVEL_M), None
        s_list = carry_profile(length, speed, accel, self.dt)
        budget = carry_step_budget(max_steps, len(s_list))
        receipt = dict(applied=True, speed_mps=round(speed, 4), accel_mps2=round(accel, 4), path_length_m=round(length, 4),
                       path_kind=path_kind, lead_cap_m=round(float(step_m), 4), planned_steps=len(s_list),
                       planned_duration_s=round(len(s_list) * self.dt, 3),
                       step_budget=dict(default_max_steps=int(max_steps), effective_max_steps=budget,
                                        extended=budget > int(max_steps)))
        if path_kind == "joint":
            def pose(s):
                q = q_now + (q_goal - q_now) * float(np.interp(s, arc, fractions))
                p, R = self.kin.pose(q)
                return p, R, q
        else:
            turn = rotvec(np.asarray(rotation) @ np.asarray(start_R).T) if rotation is not None else None

            def pose(s):
                f = s / length
                R = None if turn is None else rot_from_vec(turn * f) @ np.asarray(start_R)
                return start_p + (target - start_p) * f, R, None
        return receipt, dict(s=s_list, pose=pose)

    def _contact_reference(self, carry, gripper):
        """features.arm_carry_profile: finger opening at the start of a profiled lower/probe with an armed grasp (a slower
        carry gives a squeezed or creeping object more time to narrow the fingers below the armed width without a
        grip_shift; that narrowing is not support contact). Echoed in the carry_profile receipt as contact_reference
        {finger_opening_m, grasp_width_m, narrowing_m}; None without a profile or an armed grasp."""
        if carry is None or self.grasp_width is None or (self.gripper_cmd if gripper is None else gripper) <= 0:
            return None
        width = self.gripper_width()
        carry["contact_reference"] = dict(finger_opening_m=round(width, 4), grasp_width_m=round(self.grasp_width, 4),
                                          narrowing_m=round(CONTACT_NARROWING_M, 4))
        return width

    def _note_speed(self, phase, p):
        """Measured grip-site speed between consecutive control-step readings (peak kept in phase)."""
        if phase["last_p"] is not None:
            phase["peak"] = max(phase["peak"], float(np.linalg.norm(np.asarray(p) - phase["last_p"])) / self.dt)
        phase["last_p"] = np.asarray(p, float).copy()

    def _track_reference(self, reference, target, rotation, gripper, step_m, max_steps, stall_steps,
                         stall_min_progress_m, narrowing_is_contact, contact_width=None):
        """Stream the profiled reference: each control step commands the reference pose, with the setpoint never more
        than step_m ahead of the measured grip site (the same lead bound as a free motion, so a blocked or contacting
        motion is pushed no harder). Grip events and the grip_shift stop are read every step as in move(). The stall
        guard counts a step without progress only once the reference itself has advanced stall_min_progress_m since the
        last improvement (a reference starting from rest cannot be expected to show progress earlier). Returns the
        phase state {steps, event (None | 'lost' | 'slipping' | 'contact'), best, since_best, peak, last_p,
        reference_steps}."""
        phase = dict(steps=0, event=None, best=float("inf"), since_best=0, peak=0.0, last_p=None, reference_steps=0)
        target = np.asarray(target, float)
        s_prev, s_best = 0.0, 0.0
        for s in reference["s"]:
            if phase["steps"] >= max_steps:
                break
            p, R = self.tcp()
            self._note_speed(phase, p)
            rot_err = float(np.linalg.norm(rotvec(np.asarray(rotation) @ R.T))) if rotation is not None else 0.0
            progress = float(np.linalg.norm(target - p)) + ARM_STALL_ROT_WEIGHT * rot_err
            if progress < phase["best"] - stall_min_progress_m:
                phase["best"], phase["since_best"], s_best = progress, 0, s_prev
            elif s_prev - s_best >= stall_min_progress_m:
                phase["since_best"] += 1
            if phase["since_best"] >= stall_steps:
                break
            point, R_ref, q_ref = reference["pose"](s)
            if q_ref is not None:
                self.arm.initial_joint = q_ref
            lead = np.asarray(point, float) - p
            n = float(np.linalg.norm(lead))
            waypoint = p + lead * min(1.0, step_m / n) if n > 1e-9 else np.asarray(point, float)
            self.step(arm=self.arm_delta(waypoint, R_ref), gripper=gripper)
            phase["steps"] += 1
            phase["reference_steps"] += 1
            s_prev = s
            event = self.grip_event(gripper, narrowing_is_contact, contact_width)
            if event == "lost":
                phase["event"] = "lost"
                break
            if self.shift_stop_due():
                phase["event"] = "slipping"
                break
            if event == "contact":
                phase["event"] = "contact"
                break
        return phase

    @staticmethod
    def _carry_receipt(carry, phase):
        """carry_profile receipt of a move: the plan plus measured reference_steps and peak_speed_mps (m/s, grip site)."""
        if phase is None:
            return carry
        return dict(carry, reference_steps=phase["reference_steps"], peak_speed_mps=round(phase["peak"], 4))

    def _carry_out(self, result, carry, phase):
        return result if carry is None else dict(result, carry_profile=self._carry_receipt(carry, phase))

    # ---- features.clearance_evidence (evidence only: nothing here commands the robot) ----
    def path_clearance(self, q_from, q_goal, p_from, R_from, target, rotation, path_kind, step_m):
        """path_clearance of one arm motion from the scratch kinematics (synced to the live body by the IK solve)."""
        from .clearance import evaluate_motion
        return evaluate_motion(self.clearance, self.kin, q_from, q_goal, p_from, R_from, target, rotation, path_kind, step_m)

    def _live_body_points(self):
        """(body point positions, names, radii) of the live robot."""
        self.kin.sync()
        points = self.kin.body_points(np.array(self.env.sim.data._data.qpos[self.kin.qadr], float))
        specs = self.kin.body_point_specs()
        return points, [name for name, _r, _s in specs], np.array([radius for _n, radius, _s in specs], float)

    def _grip_lost_result(self, start_p, steps, tolerances=None, path_kind=None):
        with self.spending("post_motion_hold"):
            self.hold(POST_MOTION_HOLD_STEPS)
        p, _ = self.tcp()
        out = dict(ok=False, reason="grip_lost", steps=steps, final_position_m=np.round(p, 4).tolist(),
                   travelled_m=round(float(np.linalg.norm(p - start_p)), 4), finger_opening_m=round(self.gripper_width(), 4))
        if tolerances is not None:
            out.update(effective_tolerances=tolerances, path_kind=path_kind)
        return out

    def gripper(self, command, steps=GRIP_OPEN_STEPS, grip_target="object", grip_guard=None):
        """Open/close. A close keeps closing until the opening settles (GRIP_SETTLE_M per step for GRIP_SETTLE_STEPS
        steps, at most GRIP_CLOSE_MAX_STEPS), then arms the grip guard for ``grip_target`` (with ``grip_guard``
        overrides) at the settled width; a settled opening at or below empty_below_m reports empty_grasp, unarmed.
        robocasa.step_economy: an open of a gripper already commanded open whose finger opening is at least
        GRIP_OPEN_SKIP_MIN_M runs no control step (open_end 'already_open'); an open that runs ends once the opening
        settles after at least GRIP_MIN_OPEN_STEPS steps (open_end 'settled'), else after ``steps`` ('max_steps').
        robocasa.carry_safety: while a decided loss waits to be settled the command changes nothing and runs no control
        step (reason grip_lost), so a later sub-step of the stage (a place's release, a ratchet's regrasp) neither
        opens the jaws nor ends the grasp before the loss is reported."""
        if self.carry_safety and self.pending_loss is not None:
            return dict(ok=False, reason="grip_lost", command=command, finger_opening_m=round(self.gripper_width(), 4),
                        holding_likely=self.holding(), gripper_steps=0)
        new_cmd = GRIPPER_CLOSE if command == "close" else GRIPPER_OPEN if command == "open" else float(command)
        economy_open = bool(self.step_economy and new_cmd <= 0)
        if economy_open and self.gripper_cmd <= 0:
            width = self.gripper_width()
            if width >= GRIP_OPEN_SKIP_MIN_M:  # the command would change nothing: the fingers are open and stay open
                return dict(ok=True, command=command, finger_opening_m=round(width, 4), holding_likely=False,
                            gripper_steps=0, open_end="already_open")
        if new_cmd <= 0:
            self.note_handle_release("gripper_open")  # features.articulation_probe (no-op otherwise)
            if self.carry_safety:
                self._end_hold()
        was_closed = self.gripper_cmd > 0   # robocasa.carry_safety: a close while closed is a re-close in the air
        self.gripper_cmd = new_cmd
        if self.gripper_cmd > 0:
            self.grip_target, self.guard_override = grip_target, dict(grip_guard or {}) or None
            self.guard = resolve_grip_guard(0.0, grip_target, self.guard_override)
        widths, settled = [self.gripper_width()], False
        with self.spending("gripper"):
            for k in range(GRIP_CLOSE_MAX_STEPS if self.gripper_cmd > 0 else steps):
                self.step()
                widths.append(self.gripper_width())
                if self.gripper_cmd > 0 and k + 1 >= GRIP_MIN_CLOSE_STEPS and gripper_settled(widths):
                    break
                if economy_open and k + 1 >= GRIP_MIN_OPEN_STEPS and gripper_settled(widths):
                    settled = True
                    break
        width = widths[-1]
        empty = bool(self.gripper_cmd > 0 and close_is_empty(width, self.guard["empty_below_m"]))
        holding = bool(self.gripper_cmd > 0 and not empty)
        if holding:
            self._arm(width)
            self.grasp_shift_index = len(self.grip_shifts)
        else:
            self._disarm()
        if self.gripper_cmd > 0:
            self.close_count += 1
            self.last_close = dict(grip_target=grip_target, armed_width_m=float(width) if holding else None,
                                   guard=dict(self.guard) if holding else None)
            if self.carry_safety:
                self._record_close(float(width) if holding else None, was_closed, grip_target)
        if self.articulation_probe and self.gripper_cmd > 0:
            self.grasp_serial += 1
            self.note_handle_grasp()
        out = dict(ok=True, command=command, finger_opening_m=round(width, 4), holding_likely=holding, gripper_steps=len(widths) - 1)
        if economy_open:
            out["open_end"] = "settled" if settled else "max_steps"
        if self.gripper_cmd > 0:
            out["grip_target_used"] = grip_target
            if holding:
                out["armed_thresholds"] = self.armed_thresholds()  # includes grasp_width_m
        if empty:
            out.update(empty_grasp=True, empty_below_m=self.guard["empty_below_m"])
        return out

    def tuck(self, radius_m=TUCK_RADIUS_M, raise_m=TUCK_RAISE_M):
        """Before base motion: raise the grip site ``raise_m`` (when it ends at or below TUCK_RAISE_MAX_Z; a blocked
        raise keeps what it got), then pull it horizontally toward the arm mount to ``radius_m`` in small steps at the
        same orientation. Only when it is farther out than max(TUCK_TRIGGER_M, radius_m)."""
        with self.spending("tuck"):
            return self._tuck(radius_m, raise_m)

    def _tuck(self, radius_m, raise_m):
        trigger = max(TUCK_TRIGGER_M, radius_m)
        p, R = self.tcp()
        if tuck_point(p, self.mount(), radius_m, trigger) is None:
            return dict(ok=True, skipped="already_tucked")
        raised = 0.0
        # features.carry_receipts R1: say when the raise was skipped by the height cap.
        extra = (dict(raise_skipped="above_max_z", max_z_m=TUCK_RAISE_MAX_Z)
                 if self.carry_receipts and raise_m > 0 and p[2] + raise_m > TUCK_RAISE_MAX_Z else {})
        if raise_m > 0 and p[2] + raise_m <= TUCK_RAISE_MAX_Z:
            up = self.move(p + np.array([0.0, 0.0, raise_m]), R, step_m=0.01, stall_steps=ARM_STALL_WINDOWS["carry_lift"],
                           max_steps=ARM_MAX_STEPS["carry_lift"])
            if up.get("reason") in ("grip_lost", "grip_slipping"):
                return up
            q, R = self.tcp()
            raised, p = round(float(q[2] - p[2]), 4), q
        target = tuck_point(p, self.mount(), radius_m, trigger)
        if target is None:
            return dict(ok=True, raised_m=raised, travelled_m=raised, **extra)
        result = self.move(target, R, step_m=TUCK_STEP_M, stall_steps=ARM_STALL_WINDOWS["tuck"],
                           max_steps=ARM_MAX_STEPS["tuck"])
        return dict(result, raised_m=raised, **extra)

    def carry_check(self, lift_m=CARRY_LIFT_M, fail_on_grip_shift=False, hold_steps=CARRY_HOLD_STEPS):
        """Before carrying a grasped object on the base: lift ``lift_m`` (when it ends at or below CARRY_LIFT_MAX_Z), hold
        ``hold_steps`` and read the grip guard. ok=False when the grasp was lost, or shifted with fail_on_grip_shift."""
        with self.spending("carry_check"):
            return self._carry_check(lift_m, fail_on_grip_shift, hold_steps)

    def _carry_check(self, lift_m, fail_on_grip_shift, hold_steps):
        settings = dict(lift_m=lift_m, hold_steps=hold_steps, fail_on_grip_shift=bool(fail_on_grip_shift))
        if self.gripper_cmd <= 0 or self.grasp_width is None:
            return dict(ok=True, skipped="no_grasp", settings=settings)
        shifts = len(self.grip_shifts)
        p, R = self.tcp()
        lifted, lost, up = 0.0, False, None
        if lift_m > 0 and p[2] + lift_m <= CARRY_LIFT_MAX_Z:
            up = self.move(p + np.array([0.0, 0.0, lift_m]), R, step_m=0.01, stall_steps=ARM_STALL_WINDOWS["carry_lift"],
                           max_steps=ARM_MAX_STEPS["carry_lift"])
            lost = up.get("reason") == "grip_lost"
            lifted = round(float(self.tcp()[0][2] - p[2]), 4)
        slipping = bool(up is not None and up.get("reason") == "grip_slipping")
        for _ in range(0 if lost or slipping else hold_steps):
            self.step()
            if self.grip_lost():
                lost = True
                break
            if self.shift_stop_due():  # features.carry_grip_shift_stop
                slipping = True
                break
        shifted = len(self.grip_shifts) > shifts
        out = dict(ok=not (lost or slipping or (shifted and fail_on_grip_shift)), lifted_m=lifted,
                   finger_opening_m=round(self.gripper_width(), 4), grip_shifted=shifted, grip_lost=lost, settings=settings)
        if slipping:  # features.carry_grip_shift_stop: the stage's grip_shift stop fired during the check
            out["grip_slipping"] = True
        if self.carry_receipts:  # R2: why lifted_m is what it is; R3: the grasp's history
            if lift_m <= 0:
                out["lift_skipped"] = "lift_m_zero"
            elif p[2] + lift_m > CARRY_LIFT_MAX_Z:
                out.update(lift_skipped="above_max_z", start_z_m=round(float(p[2]), 4), max_z_m=CARRY_LIFT_MAX_Z)
            elif up is not None and not up.get("ok"):
                out["lift_reason"] = up.get("reason")
            out.update(self.grasp_receipt())
        return out

    def torso(self, height_m, max_steps=200, tol=TORSO_TOL_M):
        """Torso lift to ``height_m``. robocasa.carry_safety: the moving torso carries a held object like an arm motion,
        so an armed guard reads every step and a decided loss stops it (reason grip_lost)."""
        if self.carry_safety and self.pending_loss is not None:
            return dict(ok=False, reason="grip_lost", height_m=round(self.torso_height(), 4), steps=0,
                        effective_tolerances=_tol(tol))
        steps, lost = 0, False
        while steps < max_steps:
            err = float(height_m) - self.torso_height()
            if abs(err) < CONVERGE_FRACTION * tol:
                break
            self.step(torso=float(np.clip(err / 0.05, -1, 1)))
            steps += 1
            if self.carry_safety and self.grip_lost():
                lost = True
                break
        with self.spending("post_motion_hold"):
            self.hold(POST_MOTION_HOLD_STEPS)
        h = self.torso_height()
        out = dict(ok=abs(h - float(height_m)) <= tol and not lost, height_m=round(h, 4), steps=steps,
                   effective_tolerances=_tol(tol))
        if lost:
            out["reason"] = "grip_lost"
        return out

    def _calibrate_base(self):
        """Map base velocity commands to world motion with two short probes (sign and frame are measured)."""
        columns = []
        for axis in range(2):
            p0, yaw0 = self.base_pose()
            command = np.zeros(3)
            command[axis] = 0.5
            for _ in range(BASE_PROBE_STEPS):
                self.step(base=command, base_mode=1.0)
                if self.carry_safety:
                    self._hold_read()  # robocasa.carry_safety: the probe moves a held object too
            p1, _ = self.base_pose()
            self.hold(BASE_HOLD_STEPS)
            delta_world = (p1 - p0)[:2]
            c, s = math.cos(-yaw0), math.sin(-yaw0)
            columns.append(np.array([c * delta_world[0] - s * delta_world[1], s * delta_world[0] + c * delta_world[1]]))
        M = np.column_stack(columns)  # base-frame displacement per unit command on (axis0, axis1)
        if abs(np.linalg.det(M)) < 1e-6:
            raise RuntimeError("base_calibration_degenerate")
        p0, yaw0 = self.base_pose()
        for _ in range(BASE_PROBE_STEPS):
            self.step(base=np.array([0.0, 0.0, 0.5]), base_mode=1.0)
            if self.carry_safety:
                self._hold_read()
        _, yaw1 = self.base_pose()
        self.hold(BASE_HOLD_STEPS)
        yaw_rate = math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0))
        self.base_map = dict(inverse=np.linalg.inv(M), direction=np.linalg.inv(M / np.linalg.norm(M, axis=0)),
                             yaw_sign=1.0 if yaw_rate >= 0 else -1.0)
        self._log_base_map()

    def _log_base_map(self):
        """Worker log only (never a reply): the probe's base command map and whether it has the signed axes of the
        constant map that robocasa.step_economy uses instead of the probe, so every probing run checks that map."""
        import json
        import sys
        direction = np.asarray(self.base_map["direction"], float)
        record = dict(direction=np.round(direction, 4).tolist(), yaw_sign=self.base_map["yaw_sign"],
                      constant_direction=[list(row) for row in BASE_COMMAND_DIRECTION],
                      constant_yaw_sign=BASE_COMMAND_YAW_SIGN,
                      max_deviation=round(float(np.max(np.abs(direction - np.array(BASE_COMMAND_DIRECTION)))), 4),
                      matches_constant_map=base_map_matches(direction, self.base_map["yaw_sign"]))
        print(BASE_MAP_LOG + json.dumps(record), file=sys.stderr, flush=True)

    def base_goal(self, xy=None, yaw=None, tol_m=BASE_TOL_M, tol_rad=BASE_TOL_RAD, max_steps=600, stall_steps=None,
                  stall_min_progress_m=BASE_STALL_MIN_PROGRESS_M):
        """Drive the base to a world (x, y) and/or yaw with measured-pose feedback; arm holds relative to the base.
        Speed follows trapezoidal ramps; with the gripper commanded closed (carry mode) speed, acceleration and yaw
        rate are limited so a held object is not shaken out, and a grip loss stops the base. ok when the final
        residuals are within (tol_m, tol_rad); the drive converges to CONVERGE_FRACTION of them.
        robocasa.step_economy: the first drive takes the constant base command map instead of the calibration probe
        (reported once as base_command_map 'constant'), and carry mode needs the jaws to hold something (the gripper
        commanded closed and the finger opening above empty_below_m; motion_profile.reason says which applied). A drive
        with the constant map that ends not ok and contradicts it (constant_map_contradiction) reports base_command_map
        'constant_contradicted' with base_command_map_check, the evidence; the next drive then runs the calibration
        probe (base_command_map 'calibrated') and no later drive uses the constant map; a probe that cannot move the
        base (base_calibration_degenerate, a blocked base) leaves that drive on the constant map (base_calibration_probe
        'degenerate') and the next drive probes again.
        robocasa.carry_safety: an armed guard reads every drive step (also outside carry mode), a decided loss brakes a
        carry drive to rest (braking_steps) and nothing drives while a loss waits to be settled; a carry drive keeps its
        measured yaw rate at or below the profile's yaw_rate (CARRY_YAW_APPROACH_FRACTION, CARRY_YAW_EXCESS_GAIN)."""
        constant_map = probed = degenerate_probe = False
        if self.carry_safety and self.pending_loss is not None:
            # robocasa.carry_safety: a decided loss is settled before anything moves again.
            p, heading = self.base_pose()
            return dict(ok=False, reason="grip_lost", steps=0, base_xy=np.round(p[:2], 4).tolist(),
                        base_yaw_rad=round(heading, 4))
        if self.base_map is None:
            if self.step_economy and not self.constant_map_contradicted:
                self.base_map, constant_map = constant_base_map(), True
            else:
                try:
                    with self.spending("base_calibration"):
                        self._calibrate_base()
                    probed = True
                except RuntimeError as error:
                    # robocasa.step_economy: the probe after a contradiction runs wherever the robot stands, often
                    # against what stopped the contradicted drive, and a probe that cannot move the base measures
                    # nothing. That drive takes the constant map and the next drive probes again. Without the switch
                    # the probe's error stands, as before.
                    if not (self.step_economy and str(error) == "base_calibration_degenerate"):
                        raise
                    self.base_map, constant_map, degenerate_probe = constant_base_map(), True, True
        with_constant = bool(self.base_map.get("constant"))
        carry = self.holding() if self.step_economy else self.gripper_cmd > 0
        carry_reason = None
        if self.step_economy:
            carry_reason = "holding" if carry else "closed_empty" if self.gripper_cmd > 0 else "gripper_open"
        lim = BASE_CARRY if carry else BASE_FREE
        # robocasa.carry_safety: the carry profile's yaw-rate cap holds for the measured rate (CARRY_YAW_*).
        yaw_limit, limit, limit_sign = bool(self.carry_safety and carry), 0.0, 0.0
        window = int(stall_steps or lim["stall_steps"])
        conv_m, conv_rad = CONVERGE_FRACTION * tol_m, CONVERGE_FRACTION * tol_rad
        dt, D = self.dt, self.base_map["direction"]
        steps, best, since_best, slow, v, w, lost = 0, float("inf"), 0, 0, 0.0, 0.0, False
        slipping, heading_dir, w_sign = False, np.zeros(2), 0.0  # features.carry_grip_shift_stop
        remaining_prev = None
        p_prev, h_prev = self.base_pose()
        # robocasa.step_economy, the constant map check: the start pose and the heading change summed per control step
        start_xy, start_heading, turned = np.array(p_prev[:2], float), h_prev, 0.0
        peak_v = peak_w = 0.0
        if carry:  # slow carry: allow the profiled travel time (+50%) instead of the free-driving step budget
            d0 = float(np.linalg.norm(np.asarray(xy, float) - p_prev[:2])) if xy is not None else 0.0
            a0 = abs(math.atan2(math.sin(yaw - h_prev), math.cos(yaw - h_prev))) if yaw is not None else 0.0
            max_steps = max(max_steps, int(1.5 * (d0 / lim["speed"] + a0 / lim["yaw_rate"]) / dt) + 100)
        while steps < max_steps:
            if self.carry_safety and self.pending_loss is not None:  # e.g. decided during the calibration probe
                lost = True
                break
            if self.carry_safety and carry and self.shift_stop_due():  # e.g. a warning in the tuck's hold: no start
                slipping = True
                break
            p, heading = self.base_pose()
            dxy = (np.asarray(xy, float) - p[:2]) if xy is not None else np.zeros(2)
            dyaw = math.atan2(math.sin(yaw - heading), math.cos(yaw - heading)) if yaw is not None else 0.0
            c, s = math.cos(-heading), math.sin(-heading)
            rot = np.array([[c, -s], [s, c]])
            local, vel = rot @ dxy, rot @ (p - p_prev)[:2] / dt
            turn = math.atan2(math.sin(heading - h_prev), math.cos(heading - h_prev))
            rate, turned = turn / dt, turned + turn
            p_prev, h_prev = p, heading
            peak_v, peak_w = max(peak_v, float(np.linalg.norm(vel))), max(peak_w, abs(rate))
            dist = float(np.linalg.norm(local))
            remaining = dist + BASE_STALL_YAW_WEIGHT * abs(dyaw)
            if remaining < best - stall_min_progress_m:
                best, since_best = remaining, 0
            else:
                since_best += 1
            if remaining_prev is not None:
                # Blocked = little progress AND little measured motion: a combined drive+turn can briefly move away
                # from the goal (the base turns about an off-centre axis) while driving freely.
                expected = BASE_PUSH_FRACTION * (v + BASE_STALL_YAW_WEIGHT * w)
                slow = slow + 1 if (remaining_prev - remaining < expected * dt
                                    and float(np.linalg.norm(vel)) + BASE_STALL_YAW_WEIGHT * abs(rate) < expected) else 0
            remaining_prev = remaining
            if since_best >= window or slow >= BASE_SLOW_STEPS:
                break
            if dist < conv_m and abs(dyaw) < conv_rad and float(np.linalg.norm(vel)) < 0.05 and abs(rate) < 0.1:
                break
            v = ramp_speed(v, dist, lim["speed"], lim["accel"], dt)
            w_prev, w = w, ramp_speed(w, abs(dyaw), lim["yaw_rate"], lim["yaw_accel"], dt)
            if yaw_limit and w > w_prev:  # robocasa.carry_safety: approach the cap by a share of the margin left
                w = min(w, w_prev + CARRY_YAW_APPROACH_FRACTION * (lim["yaw_rate"] - w_prev))
            v_des = local / dist * v if dist > 1e-4 else np.zeros(2)
            heading_dir, w_sign = (local / dist if dist > 1e-4 else np.zeros(2)), math.copysign(1.0, dyaw)
            cmd_xy = base_command(D @ v_des, D @ vel)
            w_des = math.copysign(w, dyaw)
            yaw_cmd = float(base_command([w_des], [rate], BASE_YAW_TABLE, gain=0.3)[0])
            if yaw_limit:
                # robocasa.carry_safety: the speed-removing integral term, per turn direction while the ramp turns.
                if w <= 0.0 or w_sign != limit_sign:
                    limit, limit_sign = 0.0, w_sign
                if w > 0.0:
                    limit = min(0.0, limit + CARRY_YAW_EXCESS_GAIN * (w - rate * w_sign))
                    yaw_cmd = float(np.clip(yaw_cmd + w_sign * limit, -1.0, 1.0))
            cmd_yaw = self.base_map["yaw_sign"] * yaw_cmd
            self.step(base=np.array([*cmd_xy, cmd_yaw]), base_mode=1.0)
            steps += 1
            if (carry or self.carry_safety) and self.grip_lost():  # carry safety: whenever a grasp is armed
                lost = True
                break
            if carry and self.shift_stop_due():  # features.carry_grip_shift_stop
                slipping = True
                break
        braking = 0
        # robocasa.carry_safety: a drive also brakes after a decided loss (the object may still be between the fingers).
        brakes = slipping or bool(lost and self.carry_safety and carry)
        if brakes:
            with self.spending("braking"):
                braking, lost_braking = self._brake_base(v, w, heading_dir, w_sign, lim, (p_prev, h_prev))
                lost = lost or lost_braking
        if slipping:
            with self.spending("grip_shift_stop_hold"):
                self.hold(GRIP_SLIP_HOLD_STEPS)
        with self.spending("post_motion_hold"):
            self.hold(BASE_HOLD_STEPS)
        p, heading = self.base_pose()
        pos_err = float(np.linalg.norm(np.asarray(xy, float) - p[:2])) if xy is not None else 0.0
        yaw_err = abs(math.atan2(math.sin(yaw - heading), math.cos(yaw - heading))) if yaw is not None else 0.0
        ok = pos_err <= tol_m and yaw_err <= tol_rad and not lost and not slipping
        stalled, pushing = since_best >= window, slow >= BASE_SLOW_STEPS
        reason = None if ok else "grip_lost" if lost else "grip_slipping" if slipping else (
            "blocked_or_stalled" if stalled or pushing else "step_limit")
        out = dict(ok=ok, reason=reason, steps=steps, motion_profile=motion_profile(carry, carry_reason),
                   base_xy=np.round(p[:2], 4).tolist(), base_yaw_rad=round(heading, 4),
                   position_error_m=round(pos_err, 4), yaw_error_rad=round(yaw_err, 4),
                   peak_speed_mps=round(peak_v, 3), peak_yaw_rate_rps=round(peak_w, 3),
                   effective_tolerances=dict(position_m=round(tol_m, 4), yaw_rad=round(tol_rad, 4)))
        turned += math.atan2(math.sin(heading - h_prev), math.cos(heading - h_prev))  # since the loop's last reading
        check = (constant_map_contradiction(start_xy, start_heading, xy, yaw, p[:2], turned)
                 if with_constant and not ok else None)
        if check is not None:  # robocasa.step_economy, fail closed: the next drive probes; the constant map is done
            self.base_map, self.constant_map_contradicted = None, True
            out.update(base_command_map="constant_contradicted", base_command_map_check=check)
        elif degenerate_probe:  # robocasa.step_economy: the next drive probes again
            self.base_map = None
            out["base_command_map"] = "constant"
        elif constant_map:
            out["base_command_map"] = "constant"
        elif probed and self.step_economy:
            out["base_command_map"] = "calibrated"
        if degenerate_probe:
            out["base_calibration_probe"] = "degenerate"
        if brakes:
            out["braking_steps"] = braking
        if not ok and not lost and not slipping and (stalled or pushing):
            out["stall_guard"] = dict(window_steps=window, min_progress_m=stall_min_progress_m,
                                      fired_by="no_progress" if stalled else "pushing",
                                      pushing_window_steps=BASE_SLOW_STEPS)
        if self.clearance is not None and reason == "blocked_or_stalled":  # features.clearance_evidence
            out["stall_evidence"] = dict(base=self.clearance.base_stall_evidence(self.kin.base_footprint(),
                                                                                 self.kin.base_origin()),
                                         gripper=self.clearance.stall_evidence(*self._live_body_points()))
        return out

    def _brake_base(self, v, w, direction, w_sign, lim, last_pose):
        """features.carry_grip_shift_stop: ramp the base speed v (m/s, along the base-frame unit ``direction``) and yaw
        rate w (rad/s, sign ``w_sign``) down to zero at the profile's accel/yaw_accel, with velocity feedback.
        ``last_pose`` is the drive loop's (position, heading) read before its last step, so the first braking step's
        feedback uses the measured speed of that step (re-reading the pose here would measure 0 and briefly push the
        base faster). Returns (control steps used, grip lost while braking)."""
        dt, D = self.dt, self.base_map["direction"]
        p_prev, h_prev = last_pose
        steps, lost = 0, False
        while (v > 0.0 or w > 0.0) and steps < GRIP_SLIP_BRAKE_MAX_STEPS:
            v, w = max(0.0, v - lim["accel"] * dt), max(0.0, w - lim["yaw_accel"] * dt)
            p, heading = self.base_pose()
            c, s = math.cos(-heading), math.sin(-heading)
            vel = np.array([[c, -s], [s, c]]) @ (p - p_prev)[:2] / dt
            rate = math.atan2(math.sin(heading - h_prev), math.cos(heading - h_prev)) / dt
            p_prev, h_prev = p, heading
            cmd_xy = base_command(D @ (np.asarray(direction, float) * v), D @ vel)
            cmd_yaw = self.base_map["yaw_sign"] * float(base_command([w_sign * w], [rate], BASE_YAW_TABLE, gain=0.3)[0])
            self.step(base=np.array([*cmd_xy, cmd_yaw]), base_mode=1.0)
            steps += 1
            if self.grip_lost():
                if not self.carry_safety:
                    return steps, True
                lost = True  # robocasa.carry_safety: keep braking to rest; the loss is settled after the drive
        return steps, lost
