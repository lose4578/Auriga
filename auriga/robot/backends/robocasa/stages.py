"""Stage programs for RoboCasa Phase B ``robot_action``: validation, macro expansion, preview and execution.

A request is an ordered list of stages, executed in one model call so a whole sub-goal (approach, grasp,
lift, carry, place) costs one request. Preview checks inverse-kinematic reachability of every arm target
on a scratch copy without stepping physics; execution reports a measured outcome per stage and stops at
the first failed stage unless ``continue_on_failure`` is set.
"""
from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext

import numpy as np

from . import motion as _motion
from . import step_costs
from .motion import (ARM_TOL_M, ARM_TOL_RAD, ARM_MAX_STEPS, ARM_STALL_WINDOWS, BACKOFF_M, BASE_TOL_M, BASE_TOL_RAD,
                              CARRY_LIFT_M, CARRY_LIFT_MAX_Z, GRASP_LIFT_TOL_M, GRIP_TARGETS, IK_ACCEPT_POS_M,
                              IK_ACCEPT_ROT_RAD, TORSO_TOL_M, TUCK_MIN_TRAVEL_M, TUCK_MIN_TURN_RAD, TUCK_RADIUS_M,
                              TUCK_RAISE_M, TUCK_RAISE_MAX_Z, TUCK_TRIGGER_M, approach_frame, mat_to_quat_xyzw,
                              path_kind_of, quat_xyzw_to_mat, resolve_grip_guard, rot_from_vec, rotvec, tuck_point,
                              GRIP_DROP_FLOOR_MARGIN_M, grip_guard_defaults)
from .termination import EPISODE_OVER_STAGE_REASON, NativeEpisodeOver

KINDS = ("move", "move_relative", "gripper", "grasp", "place", "line", "press", "base", "torso", "wait", "arc", "twist")
TARGET_KINDS = ("move", "grasp", "place", "press")
ARM_KINDS = ("move", "move_relative", "line", "grasp", "place", "press", "arc", "twist")
BACKOFF_KINDS = ("move", "move_relative", "line", "grasp", "place", "press")  # kinds that back off after a block
MACRO_KINDS = ("grasp", "place", "press")
STRAIGHT_KINDS = ("move", "move_relative", "line")  # no transit: they always go straight to their target
POST_CONTACT_TARGETS = ("lift", "retreat", "withdraw")  # follow a contact; never gate a program on them
MAX_STAGES = 24
# ---- Documented stage defaults (tools/robocasa.py builds the contract descriptions from these names). ----
PREGRASP_M = LIFT_M = PREPLACE_M = RETREAT_M = 0.08
STANDOFF_M, DEPTH_M = 0.06, 0.02
WAIT_STEPS = 10
APPROACH_SHORTFALL_M = 0.02   # grasp: an approach stopped by resistance farther than this from the target fails
PLACE_PROBE_M = 0.05          # place: extra descent searching for support contact before releasing (0: no probe)
PROBE_AXES = ("world_down", "approach")
MIN_PROGRESS_FRACTION = dict(line=0.5, arc=0.6, twist=0.6)  # ok share of the requested distance/angle on resistance
TWIST_CHUNK_DEG = 60.0        # larger twists ratchet: turn, release, back off, unwind the wrist, regrasp, repeat
TWIST_CHUNK_SLACK_DEG = 15.0  # a twist up to chunk_deg + this turns in one go
TWIST_DONE_DEG = 5.0          # a ratchet stops when this close to the requested angle
TWIST_REGRASP_BACKOFF_M = 0.05
# robocasa.preview_step_estimates: the cost model of each contact sub-step of a macro (step_costs.MOTIONS); every other
# macro motion (transit via, pregrasp, preplace, standoff, retreat, withdraw) is a free motion.
CONTACT_COST_MODELS = dict(approach="approach", lift="lift", lower="lower", press="press")
TRANSIT_MODES = ("direct", "auto", "explicit")
TRANSIT_DEFAULT = "direct"
VIA_RADIUS_M, VIA_CLEARANCE_M, VIA_MIN_TRAVEL_M = 0.45, 0.05, 0.2
VIA_MIN_SEPARATION_M = 0.04   # auto: no via point when it is this close to either end
MAX_VIA_POINTS = 4
TOLERANCE_KEYS = dict(base=("position_m", "yaw_rad"), torso=("position_m",), grasp=("position_m", "rotation_rad", "lift_position_m"),
                      probe_articulation=("position_m",))
GRIP_GUARD_KEYS = ("shift_warn_m", "drop_below_m", "drop_consecutive_steps", "empty_below_m")
# features.carry_grip_shift_stop: stage kinds that stop on repeated grip_shift warnings while an object grasp is armed.
GRIP_SHIFT_STOP_KINDS = ("base", "move", "move_relative", "line")
GRIP_SHIFT_STOP_FIELDS = ("on_grip_shift", "grip_shift_stop_after")
ON_GRIP_SHIFT = ("continue", "stop")
ON_GRIP_SHIFT_DEFAULT = "stop"
GRIP_SHIFT_STOP_AFTER, GRIP_SHIFT_STOP_AFTER_MAX = 2, 20
# features.articulation_probe: the probe_articulation stage kind (accepted only while the switch is on) and its settings.
# Every value below is a documented default of the articulation_probe stage field (tools/robocasa.py reads these names).
PROBE_KIND = "probe_articulation"
PROBE_DIRECTIONS = ("+x", "-x", "+y", "-y", "+z", "-z")  # 'auto' probes all six, in this order
PROBE_FRAMES = ("grip", "world")   # grip: the grip-site frame (+x jaw closing axis, +z out of the fingers)
PROBE_STEP_M, PROBE_STEP_MAX_M = 0.01, 0.03
PROBE_LEAD_M, PROBE_LEAD_MIN_M, PROBE_LEAD_MAX_M = 0.004, 0.001, 0.01
PROBE_FREE_FRACTION = 0.5
PROBE_FOLLOW_M, PROBE_FOLLOW_MAX_M = 0.08, 0.2
PROBE_FOLLOW_STEP_M, PROBE_FOLLOW_STEP_MIN_M, PROBE_FOLLOW_STEP_MAX_M = 0.01, 0.005, 0.03
PROBE_MAX_HINGE_RADIUS_M, PROBE_HINGE_RADIUS_MIN_M, PROBE_HINGE_RADIUS_MAX_M = 1.0, 0.05, 3.0
PROBE_TOL_M = 0.003          # probe_articulation tolerance.position_m default (each probe motion and the return)
PROBE_MOTION_MAX_STEPS = 60  # control steps per probe motion (one push, one return or one follow increment)
# fit.kind needs the path's curvature to be clearly resolved against its own measured noise: a curvature interval of
# +-PROBE_FIT_Z standard errors entirely below 1/max_hinge_radius_m is a slide, entirely above it (and a hinge sagitta
# of at least PROBE_FIT_SAGITTA_NOISE_RATIO x the circle's in-plane residual) a hinge, anything else 'ambiguous'.
PROBE_FIT_Z = 2.0
PROBE_FIT_SAGITTA_NOISE_RATIO = 4.0
PROBE_MIN_FIT_POINTS = 4     # the noise estimate needs more points than fitted parameters
PROBE_KEYS = ("directions", "frame", "step_m", "max_directions", "lead_m", "free_fraction", "follow_m", "follow_step_m",
              "max_hinge_radius_m")
PROBE_SHARED_FIELDS = ("tolerance", "stall_guard")  # existing stage fields that also act on probe_articulation
ARTICULATION_FIELDS = ("articulation_probe", "axis_from_probe")
# features.arm_carry_profile: stage kinds whose arm motions run under the carry speed profile (move/move_relative/line:
# the stage's motion; place: its transit via points, preplace and lower), the stage fields, and the profile modes.
ARM_PROFILE_KINDS = ("move", "move_relative", "line", "place")
ARM_PROFILE_FIELDS = ("motion_profile", "carry_speed_mps", "carry_accel_mps2", "carry_descent_speed_mps")
MOTION_PROFILES = ("auto", "carry", "free")
MOTION_PROFILE_DEFAULT = "auto"
# robocasa.speed_control: the speed of every arm motion a stage of these kinds runs, except its automatic backoff, named
# (speed_preset, the RoboDojo presets and multipliers) or numeric (speed_scale); motion.speed_terms maps the scale.
SPEED_KINDS = ARM_KINDS
SPEED_FIELDS = ("speed_preset", "speed_scale")
SPEED_PRESETS = dict(slow=0.8, normal=1.0, fast=1.25, faster=1.5)
SPEED_PRESET_DEFAULT = "normal"
SPEED_SCALE_RANGE = (0.25, 2.0)
SWEEP_STEP_DEG = 4.0          # arc/twist: one waypoint per this many degrees (x the speed scale under speed control)
# robocasa.carry_safety: its stage field (base stages: drive although the carry gate refused) and the stage reason of a
# ratcheting twist refused because it would open the jaws on a held object.
CARRY_SAFETY_FIELDS = ("accept_insecure_grasp",)
RATCHET_REFUSED = "ratchet_would_open_held_object"
# robocasa.motion_early_stop: the stage kinds whose arm motions can have the slow-progress stop (motion.slow_progress_check;
# stall_guard.slow_progress false turns it off for a stage), and the macro sub-steps that never do. Those seek contact:
# a grasp's approach, a place's lower and support probe and a press's push stop on resistance by design (the stall
# guard's stop is their contact). Nor do backoffs, arc/twist waypoints, a twist ratchet's own moves and a base stage's
# side actions, which the stage runner never arms.
SLOW_PROGRESS_KINDS = ("move", "move_relative", "line", "grasp", "place", "press")
SLOW_PROGRESS_EXCLUDED = ("approach", "lower", "probe", "press")
SLOW_PROGRESS_MODELS = ("free_cartesian", "free_joint", "lift", "line")   # what slow_progress_model returns


def _vec(value, n, name):
    if not isinstance(value, (list, tuple)) or len(value) != n or not all(
            isinstance(v, (int, float)) and math.isfinite(v) for v in value):
        raise ValueError(f"invalid_stage_field:{name}")
    return np.asarray(value, float)


def _unit(value, name):
    v = _vec(value, 3, name)
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        raise ValueError(f"invalid_stage_field:{name}")
    return v / n


def orientation(spec, current_R):
    """None keeps the current orientation; 'top_down', {approach, jaw_axis|yaw_deg}, {jaw_axis|yaw_deg} (current approach)
    or {quaternion_xyzw} set it."""
    if spec in (None, "keep"):
        return current_R
    if spec == "top_down":
        return approach_frame([0, 0, -1], None, current_R)
    if isinstance(spec, dict) and "quaternion_xyzw" in spec:
        return quat_xyzw_to_mat(_vec(spec["quaternion_xyzw"], 4, "quaternion_xyzw"))
    if isinstance(spec, dict) and "approach" in spec:
        return _frame(spec, _unit(spec["approach"], "approach"), current_R)
    if isinstance(spec, dict) and set(spec) & {"yaw_deg", "jaw_axis"} and not set(spec) - {"yaw_deg", "jaw_axis"}:
        # Only a jaw turn: keep the current approach direction.
        return _frame(spec, np.asarray(current_R)[:, 2], current_R)
    raise ValueError("invalid_stage_field:orientation")


def _frame(spec, approach, current_R):
    yaw = spec.get("yaw_deg")
    jaw = _unit(spec["jaw_axis"], "jaw_axis") if spec.get("jaw_axis") is not None else None
    return approach_frame(approach, None if yaw is None else float(yaw), current_R, jaw_axis=jaw)


def _num(value, lo, hi, name, integer=False, lo_open=False):
    ok = isinstance(value, int) if integer else isinstance(value, (int, float)) and not isinstance(value, bool)
    if not ok or not math.isfinite(value) or value > hi or value < lo or (lo_open and value == lo):
        raise ValueError(f"invalid_stage_field:{name}")
    return value


def _obj(value, allowed, name):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"invalid_stage_field:{name} (allowed keys: {', '.join(allowed)})")
    return value


def tolerance_keys(kind):
    return TOLERANCE_KEYS.get(kind, ("position_m", "rotation_rad") if kind in ARM_KINDS else ())


# Which stage kinds each optional field acts on. A field given on another kind has no effect there: it is
# dropped before validation and execution and listed in the result's ignored_fields, so a misplaced field
# never costs the program (and its model request) and is never silently applied.
FIELD_KINDS = {
    "backoff_m": BACKOFF_KINDS, "no_backoff": BACKOFF_KINDS, "max_approach_shortfall_m": ("grasp",),
    "probe_m": ("place",), "probe_axis": ("place",), "release_without_contact": ("place",),
    "min_progress_fraction": ("line", "arc", "twist"), "chunk_deg": ("twist",), "regrasp_backoff_m": ("twist",),
    "transit": MACRO_KINDS, "via_m": MACRO_KINDS, "transit_auto": MACRO_KINDS, "direct": MACRO_KINDS + STRAIGHT_KINDS,
    "stall_guard": ARM_KINDS + ("base",), "tuck": ("base",), "carry_check": ("base",), "target_px": TARGET_KINDS,
    "on_grip_shift": GRIP_SHIFT_STOP_KINDS, "grip_shift_stop_after": GRIP_SHIFT_STOP_KINDS,
    "articulation_probe": (PROBE_KIND,), "axis_from_probe": ("arc", "line"),
    "motion_profile": ARM_PROFILE_KINDS, "carry_speed_mps": ARM_PROFILE_KINDS, "carry_accel_mps2": ARM_PROFILE_KINDS,
    "carry_descent_speed_mps": ("place",), "speed_preset": SPEED_KINDS, "speed_scale": SPEED_KINDS,
    "accept_insecure_grasp": ("base",),
}
GRIP_FIELDS = ("grip_target", "grip_guard", "handle")  # act on grasp and on gripper 'close'


def inapplicable_fields(stage, articulation=False):
    """{field: description of where it applies} for optional fields given on a stage kind they do not act on.
    ``articulation`` (features.articulation_probe): tolerance and stall_guard also act on probe_articulation."""
    if not isinstance(stage, dict):
        return {}
    kind = stage.get("kind")
    out = {field: "applies only to " + "/".join(kinds + ((PROBE_KIND,) if articulation and field in PROBE_SHARED_FIELDS
                                                         else ()))
           for field, kinds in FIELD_KINDS.items() if field in stage and kind not in kinds
           and not (articulation and kind == PROBE_KIND and field in PROBE_SHARED_FIELDS)}
    if not (kind == "grasp" or (kind == "gripper" and stage.get("command") == "close")):
        out.update({field: "applies only to grasp and gripper close" for field in GRIP_FIELDS if field in stage})
    if "tolerance" in stage and not tolerance_keys(kind):
        out["tolerance"] = f"not applicable to {kind}"
    return out


def split_inapplicable(stages, articulation=False):
    """(stages without inapplicable fields, [{stage, field, reason}]); non-list input is returned unchanged."""
    if not isinstance(stages, list):
        return stages, []
    clean, ignored = [], []
    for i, stage in enumerate(stages):
        drop = inapplicable_fields(stage, articulation)
        clean.append({k: v for k, v in stage.items() if k not in drop} if drop else stage)
        ignored += [dict(stage=i, field=field, reason=reason) for field, reason in drop.items()]
    return clean, ignored


def _validate_fields(stage, i, kind, early_stop=False):
    """Range and applicability checks of the documented optional fields (one rule per field, no inference).
    ``early_stop`` (robocasa.motion_early_stop) also accepts stall_guard.slow_progress on SLOW_PROGRESS_KINDS."""
    f = f"stage_{i}"

    def only(field, kinds):
        if field in stage and kind not in kinds:
            raise ValueError(f"invalid_stage_field:{f}.{field}_only_on_{'_'.join(kinds)}")
        return field in stage
    if "tolerance" in stage:
        keys = tolerance_keys(kind)
        if not keys:
            raise ValueError(f"invalid_stage_field:{f}.tolerance_not_on_{kind}")
        t = _obj(stage["tolerance"], keys, f"{f}.tolerance")
        for key, value in t.items():
            _num(value, 0.0, 0.5 if key.endswith("_m") else math.pi, f"{f}.tolerance.{key}", lo_open=True)
    if only("backoff_m", BACKOFF_KINDS):
        _num(stage["backoff_m"], 0.0, 0.1, f"{f}.backoff_m")
    if only("no_backoff", BACKOFF_KINDS):
        if not isinstance(stage["no_backoff"], bool) or "backoff_m" in stage:
            raise ValueError(f"invalid_stage_field:{f}.no_backoff (deprecated bool; give backoff_m only)")
    if only("max_approach_shortfall_m", ("grasp",)):
        _num(stage["max_approach_shortfall_m"], 0.0, 0.2, f"{f}.max_approach_shortfall_m")
    if only("probe_m", ("place",)):
        _num(stage["probe_m"], 0.0, 0.15, f"{f}.probe_m")
    if only("probe_axis", ("place",)) and stage["probe_axis"] not in PROBE_AXES:
        raise ValueError(f"invalid_stage_field:{f}.probe_axis")
    if only("min_progress_fraction", ("line", "arc", "twist")):
        _num(stage["min_progress_fraction"], 0.0, 1.0, f"{f}.min_progress_fraction", lo_open=True)
    if only("chunk_deg", ("twist",)) and stage["chunk_deg"] != 0:
        _num(stage["chunk_deg"], 10, 180, f"{f}.chunk_deg")
    if only("regrasp_backoff_m", ("twist",)):
        _num(stage["regrasp_backoff_m"], 0.0, 0.15, f"{f}.regrasp_backoff_m")
    if "direct" in stage and kind in STRAIGHT_KINDS:
        if stage["direct"] is not True:  # these kinds always go straight; the alias only says so
            raise ValueError(f"invalid_stage_field:{f}.direct (move/move_relative/line always go straight; omit it)")
    elif only("direct", MACRO_KINDS) and (not isinstance(stage["direct"], bool) or "transit" in stage):
        raise ValueError(f"invalid_stage_field:{f}.direct (deprecated bool; give transit only)")
    if only("transit", MACRO_KINDS) and stage["transit"] not in TRANSIT_MODES:
        raise ValueError(f"invalid_stage_field:{f}.transit")
    mode = transit_mode(stage)
    if only("via_m", MACRO_KINDS) != (mode == "explicit"):
        raise ValueError(f"invalid_stage_field:{f}.via_m (required exactly when transit is 'explicit')")
    if mode == "explicit":
        via = stage["via_m"]
        if not isinstance(via, list) or not 1 <= len(via) <= MAX_VIA_POINTS:
            raise ValueError(f"invalid_stage_field:{f}.via_m")
        for k, point in enumerate(via):
            _vec(point, 3, f"{f}.via_m[{k}]")
    if only("transit_auto", MACRO_KINDS):
        if mode != "auto":
            raise ValueError(f"invalid_stage_field:{f}.transit_auto (only with transit 'auto')")
        t = _obj(stage["transit_auto"], ("radius_m", "clearance_m", "min_travel_m"), f"{f}.transit_auto")
        for key, value in t.items():
            _num(value, 0.0, 1.5, f"{f}.transit_auto.{key}")
    grips = kind == "grasp" or (kind == "gripper" and stage.get("command") == "close")
    for field in ("grip_target", "grip_guard", "handle"):
        if field in stage and not grips:
            raise ValueError(f"invalid_stage_field:{f}.{field}_only_on_grasp_or_gripper_close")
    if "grip_target" in stage and stage["grip_target"] not in GRIP_TARGETS:
        raise ValueError(f"invalid_stage_field:{f}.grip_target")
    if "handle" in stage and (not isinstance(stage["handle"], bool) or "grip_target" in stage):
        raise ValueError(f"invalid_stage_field:{f}.handle (deprecated bool on grasp/gripper close; give grip_target only)")
    if "grip_guard" in stage:
        g = _obj(stage["grip_guard"], GRIP_GUARD_KEYS, f"{f}.grip_guard")
        for key, value in g.items():
            if key == "drop_consecutive_steps":
                _num(value, 1, 20, f"{f}.grip_guard.{key}", integer=True)
            elif not (key == "drop_below_m" and value is None):
                _num(value, 0.0, 0.1, f"{f}.grip_guard.{key}")
    if only("stall_guard", ARM_KINDS + ("base",) + ((PROBE_KIND,) if kind == PROBE_KIND else ())):
        keys = ("window_steps", "min_progress_m") + (("slow_progress",) if early_stop and kind in SLOW_PROGRESS_KINDS
                                                     else ())
        g = _obj(stage["stall_guard"], keys, f"{f}.stall_guard")
        if "window_steps" in g:
            _num(g["window_steps"], 3, 200, f"{f}.stall_guard.window_steps", integer=True)
        if "min_progress_m" in g:
            _num(g["min_progress_m"], 0.0001, 0.05, f"{f}.stall_guard.min_progress_m")
        if "slow_progress" in g and not isinstance(g["slow_progress"], bool):
            raise ValueError(f"invalid_stage_field:{f}.stall_guard.slow_progress")
    if only("tuck", ("base",)) and not isinstance(stage["tuck"], bool):
        t = _obj(stage["tuck"], ("enabled", "radius_m", "raise_m"), f"{f}.tuck")
        if "enabled" in t and not isinstance(t["enabled"], bool):
            raise ValueError(f"invalid_stage_field:{f}.tuck.enabled")
        if "radius_m" in t:
            _num(t["radius_m"], 0.2, 0.6, f"{f}.tuck.radius_m")
        if "raise_m" in t:
            _num(t["raise_m"], 0.0, 0.15, f"{f}.tuck.raise_m")
    if only("carry_check", ("base",)):
        c = _obj(stage["carry_check"], ("enabled", "lift_m", "fail_on_grip_shift"), f"{f}.carry_check")
        for key in ("enabled", "fail_on_grip_shift"):
            if key in c and not isinstance(c[key], bool):
                raise ValueError(f"invalid_stage_field:{f}.carry_check.{key}")
        if "lift_m" in c:
            _num(c["lift_m"], 0.0, 0.1, f"{f}.carry_check.lift_m")
    if only("release_without_contact", ("place",)) and not isinstance(stage["release_without_contact"], bool):
        raise ValueError(f"invalid_stage_field:{f}.release_without_contact")
    if only("on_grip_shift", GRIP_SHIFT_STOP_KINDS) and stage["on_grip_shift"] not in ON_GRIP_SHIFT:
        raise ValueError(f"invalid_stage_field:{f}.on_grip_shift")
    if only("grip_shift_stop_after", GRIP_SHIFT_STOP_KINDS):
        _num(stage["grip_shift_stop_after"], 1, GRIP_SHIFT_STOP_AFTER_MAX, f"{f}.grip_shift_stop_after", integer=True)
        if stage.get("on_grip_shift", ON_GRIP_SHIFT_DEFAULT) != "stop":
            raise ValueError(f"invalid_stage_field:{f}.grip_shift_stop_after (only with on_grip_shift 'stop')")
    if only("motion_profile", ARM_PROFILE_KINDS) and stage["motion_profile"] not in MOTION_PROFILES:
        raise ValueError(f"invalid_stage_field:{f}.motion_profile")
    for key, kinds, (lo, hi) in (("carry_speed_mps", ARM_PROFILE_KINDS, _motion.ARM_CARRY_SPEED_RANGE),
                                 ("carry_accel_mps2", ARM_PROFILE_KINDS, _motion.ARM_CARRY_ACCEL_RANGE),
                                 ("carry_descent_speed_mps", ("place",), _motion.ARM_CARRY_DESCENT_SPEED_RANGE)):
        if only(key, kinds):
            _num(stage[key], lo, hi, f"{f}.{key}")
            if stage.get("motion_profile", MOTION_PROFILE_DEFAULT) == "free":
                raise ValueError(f"invalid_stage_field:{f}.{key} (not with motion_profile 'free')")
    if only("speed_preset", SPEED_KINDS):
        if stage["speed_preset"] not in SPEED_PRESETS:
            raise ValueError(f"invalid_stage_field:{f}.speed_preset")
        if "speed_scale" in stage:  # even when the values agree, as RoboDojo's speed fields
            raise ValueError(f"invalid_stage_field:{f}.speed_preset (give speed_preset or speed_scale, not both)")
    if only("speed_scale", SPEED_KINDS):
        _num(stage["speed_scale"], *SPEED_SCALE_RANGE, f"{f}.speed_scale")
    if only("axis_from_probe", ("arc", "line")) and not isinstance(stage["axis_from_probe"], bool):
        raise ValueError(f"invalid_stage_field:{f}.axis_from_probe")
    if only("accept_insecure_grasp", ("base",)) and not isinstance(stage["accept_insecure_grasp"], bool):
        raise ValueError(f"invalid_stage_field:{f}.accept_insecure_grasp")
    if only("articulation_probe", (PROBE_KIND,)):
        _validate_probe(stage["articulation_probe"], f"{f}.articulation_probe")


def _validate_probe(spec, name):
    """features.articulation_probe: the articulation_probe settings object (one rule per key, no inference)."""
    c = _obj(spec, PROBE_KEYS, name)
    directions = c.get("directions", "auto")
    if directions != "auto" and (not isinstance(directions, list) or not 1 <= len(directions) <= len(PROBE_DIRECTIONS)
                                 or len(set(map(str, directions))) != len(directions)
                                 or any(d not in PROBE_DIRECTIONS for d in directions)):
        raise ValueError(f"invalid_stage_field:{name}.directions ('auto' or distinct entries of "
                         f"{', '.join(PROBE_DIRECTIONS)})")
    if "frame" in c and c["frame"] not in PROBE_FRAMES:
        raise ValueError(f"invalid_stage_field:{name}.frame")
    ranges = dict(step_m=(0.0, PROBE_STEP_MAX_M, True), lead_m=(PROBE_LEAD_MIN_M, PROBE_LEAD_MAX_M, False),
                  free_fraction=(0.0, 1.0, True), follow_m=(0.0, PROBE_FOLLOW_MAX_M, False),
                  follow_step_m=(PROBE_FOLLOW_STEP_MIN_M, PROBE_FOLLOW_STEP_MAX_M, False),
                  max_hinge_radius_m=(PROBE_HINGE_RADIUS_MIN_M, PROBE_HINGE_RADIUS_MAX_M, False))
    for key, (lo, hi, lo_open) in ranges.items():
        if key in c:
            _num(c[key], lo, hi, f"{name}.{key}", lo_open=lo_open)
    if "max_directions" in c:
        _num(c["max_directions"], 1, len(PROBE_DIRECTIONS), f"{name}.max_directions", integer=True)


def probe_settings(stage):
    """Effective articulation_probe settings of a probe_articulation stage (defaults filled in; echoed)."""
    c = stage.get("articulation_probe") or {}
    directions = c.get("directions", "auto")
    return dict(directions=list(PROBE_DIRECTIONS) if directions == "auto" else list(directions),
                frame=c.get("frame", "grip"),
                step_m=float(c.get("step_m", PROBE_STEP_M)),
                max_directions=int(c.get("max_directions", len(PROBE_DIRECTIONS))),
                lead_m=float(c.get("lead_m", PROBE_LEAD_M)), free_fraction=float(c.get("free_fraction", PROBE_FREE_FRACTION)),
                follow_m=float(c.get("follow_m", PROBE_FOLLOW_M)), follow_step_m=float(c.get("follow_step_m", PROBE_FOLLOW_STEP_M)),
                max_hinge_radius_m=float(c.get("max_hinge_radius_m", PROBE_MAX_HINGE_RADIUS_M)))


def probe_directions(settings, R):
    """[(label, world unit vector)] of the probed directions (at most max_directions, in the given order). Grip frame:
    the columns of the grip-site rotation R (+x jaw closing axis, +y, +z out of the fingers); world: world axes."""
    axes = np.asarray(R, float) if settings["frame"] == "grip" else np.eye(3)
    out = []
    for label in settings["directions"][:settings["max_directions"]]:
        v = axes[:, "xyz".index(label[1])] * (1.0 if label[0] == "+" else -1.0)
        out.append((label, v / np.linalg.norm(v)))
    return out


def articulation_fields(stages, enabled):
    """features.articulation_probe: the probe_articulation kind and the articulation_probe/axis_from_probe fields are
    rejected (never ignored) while the switch is off."""
    if not enabled and isinstance(stages, list) and any(
            isinstance(stage, dict) and (stage.get("kind") == PROBE_KIND or set(ARTICULATION_FIELDS) & set(stage))
            for stage in stages):
        raise ValueError("articulation_probe_not_enabled")


def _rv(v):
    """Rounded vector without negative zeros (probe and fit receipts)."""
    return [round(float(x), 4) + 0.0 for x in v]


def fit_line(points):
    """Least-squares line through ``points`` (n x 3): (unit axis oriented from the first to the last point, RMS distance
    of the points from the line in m)."""
    P = np.asarray(points, float)
    c = P.mean(axis=0)
    axis = np.linalg.svd(P - c)[2][0]
    if float(axis @ (P[-1] - P[0])) < 0:
        axis = -axis
    off = (P - c) - np.outer((P - c) @ axis, axis)
    return axis, float(np.sqrt(np.mean(np.sum(off ** 2, axis=1))))


def fit_circle(points, plane=None):
    """Least-squares circle through ``points`` (n >= 3, n x 3): an algebraic (Kasa) circle in a plane, by default the
    best-fit (SVD) plane, else ``plane`` = (unit e1, unit e2 orthogonal to e1) through the centroid. Returns dict(centre,
    axis (plane normal, oriented so the path from the first to the last point is a positive right-hand rotation),
    radius_m, radius_sd_m (first-order standard error from the in-plane residual; None with n <= 3), arc_deg,
    residual_m (RMS of the 3-D distance of the points from the circle), inplane_residual_m (RMS radial distance in the
    plane, n - 3 degrees of freedom; None with n <= 3)) or None for collinear points."""
    P = np.asarray(points, float)
    if len(P) < 3:
        return None
    c = P.mean(axis=0)
    if plane is None:
        _, sv, Vt = np.linalg.svd(P - c)
        if sv[1] <= 1e-9 * max(sv[0], 1e-12):
            return None
        e1, e2, n = Vt[0], Vt[1], Vt[2]
    else:
        e1, e2 = (np.asarray(v, float) for v in plane)
        n = np.cross(e1, e2)
    x, y = (P - c) @ e1, (P - c) @ e2
    A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    if np.linalg.matrix_rank(A) < 3:
        return None
    (a, b, k), *_ = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)
    r2 = k + a * a + b * b
    if not math.isfinite(r2) or r2 <= 0:
        return None
    radius = math.sqrt(r2)
    centre = c + a * e1 + b * e2
    if float(n @ np.cross(P[0] - centre, P[-1] - centre)) < 0:
        n = -n
    h = (P - c) @ n
    rho = np.hypot(x - a, y - b)
    residual = float(np.sqrt(np.mean(h ** 2 + (rho - radius) ** 2)))
    inplane = radius_sd = None
    if len(P) > 3:
        inplane = float(np.sqrt(np.sum((rho - radius) ** 2) / (len(P) - 3)))
        # x^2 + y^2 noise is about 2 r x the radial noise; r^2 = k + a^2 + b^2, so var(r) = g' cov g / (4 r^2).
        cov = np.linalg.inv(A.T @ A) * (4.0 * r2 * inplane ** 2)
        g = np.array([2 * a, 2 * b, 1.0])
        radius_sd = math.sqrt(max(float(g @ cov @ g), 0.0) / (4.0 * r2))
    u, v = P[0] - centre, P[-1] - centre
    arc = math.degrees(math.atan2(float(n @ np.cross(u, v)), float(u @ v)))
    return dict(centre=centre, axis=n, radius_m=radius, radius_sd_m=radius_sd, arc_deg=arc, residual_m=residual,
                inplane_residual_m=inplane)


def path_curvature(points, axis):
    """Curvature of a path about its fitted line ``axis`` (unit), with its standard error: both perpendicular offsets
    are fitted as quadratics of the position along the axis (no plane is chosen, so noise does not pick one), the
    curvature vector is twice the quadratic coefficients and its error comes from the fit residual (2n - 6 degrees of
    freedom). Returns (curvature 1/m, standard error 1/m, unit curvature direction or None)."""
    P = np.asarray(points, float)
    c = P.mean(axis=0)
    t = (P - c) @ axis
    perp = np.linalg.svd(np.eye(3) - np.outer(axis, axis))[0][:, :2]  # two unit vectors orthogonal to axis
    Y = ((P - c) - np.outer(t, axis)) @ perp
    X = np.column_stack([np.ones_like(t), t, t * t])
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    variance = float(np.sum((Y - X @ coef) ** 2)) / (2 * len(P) - 6)
    vector = 2.0 * (perp @ coef[2])
    curvature = float(np.linalg.norm(vector))
    sd = 2.0 * math.sqrt(variance * float(np.linalg.inv(X.T @ X)[2, 2]))
    return curvature, sd, (vector / curvature if curvature > 1e-12 else None)


def fit_articulation(points, max_hinge_radius_m):
    """slide/hinge fit of a grip-site path (proprioception only). The line fit gives the slide, the path curvature
    (path_curvature) decides the kind, and a circle in the plane of the line and the curvature direction gives the
    hinge. kind: 'slide' when curvature + PROBE_FIT_Z x its standard error < 1/max_hinge_radius_m; 'hinge' when the
    circle's curvature - PROBE_FIT_Z x its standard error >= 1/max_hinge_radius_m and its sagitta over the chord is at
    least PROBE_FIT_SAGITTA_NOISE_RATIO x its in-plane residual; else 'ambiguous' (the path is too short or too noisy to
    tell; a longer follow_m helps). 'none' with fewer than PROBE_MIN_FIT_POINTS points. Both fits and the numbers the
    decision used (confidence) are reported."""
    P = np.asarray(points, float)
    out = dict(points=len(P), path_length_m=round(float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))), 4)
               if len(P) > 1 else 0.0)
    if len(P) < PROBE_MIN_FIT_POINTS:
        return dict(out, kind="none", reason="too_few_points", min_points=PROBE_MIN_FIT_POINTS, slide=None, hinge=None)
    axis, line_res = fit_line(P)
    out["slide"] = dict(axis_dir=_rv(axis), residual_m=round(line_res, 5))
    curvature, curvature_sd, bend = path_curvature(P, axis)
    threshold = 1.0 / max_hinge_radius_m
    chord = float(np.linalg.norm(P[-1] - P[0]))
    confidence = dict(chord_m=round(chord, 4), path_curvature_per_m=round(curvature, 4),
                      path_curvature_sd_per_m=round(curvature_sd, 4), hinge_min_curvature_per_m=round(threshold, 4),
                      z=PROBE_FIT_Z, min_sagitta_noise_ratio=PROBE_FIT_SAGITTA_NOISE_RATIO)
    circle = None
    if bend is not None:
        e2 = bend - axis * float(bend @ axis)
        if np.linalg.norm(e2) > 1e-9:
            circle = fit_circle(P, (axis, e2 / np.linalg.norm(e2)))
    out["hinge"] = None
    hinge = False
    if circle is not None:
        r, r_sd = circle["radius_m"], circle["radius_sd_m"]
        half = min(chord / 2.0, r)
        sagitta = r - math.sqrt(max(r * r - half * half, 0.0))
        k, k_sd = 1.0 / r, r_sd / (r * r)
        out["hinge"] = dict(axis_point_m=_rv(circle["centre"]), axis_dir=_rv(circle["axis"]), radius_m=round(r, 4),
                            radius_sd_m=round(r_sd, 4), arc_deg=round(circle["arc_deg"], 2),
                            residual_m=round(circle["residual_m"], 5), sagitta_m=round(sagitta, 5),
                            inplane_residual_m=round(circle["inplane_residual_m"], 5))
        confidence.update(hinge_curvature_per_m=round(k, 4), hinge_curvature_sd_per_m=round(k_sd, 4),
                          sagitta_noise_ratio=round(sagitta / circle["inplane_residual_m"], 2)
                          if circle["inplane_residual_m"] > 0 else None)
        hinge = (k - PROBE_FIT_Z * k_sd >= threshold
                 and sagitta >= PROBE_FIT_SAGITTA_NOISE_RATIO * circle["inplane_residual_m"])
    out["confidence"] = confidence
    if curvature + PROBE_FIT_Z * curvature_sd < threshold:
        return dict(out, kind="slide")
    if hinge:
        return dict(out, kind="hinge")
    return dict(out, kind="ambiguous", reason="curvature_not_resolved")


CLEARANCE_KEYS = ("conflict_threshold_m",)
CLEARANCE_SCOPE = ("kinematic reachability; clearance evidence from observed world maps (occluded/unobserved geometry "
                   "invisible); not a collision model")


def clearance_threshold(spec, enabled):
    """Effective program-level clearance.conflict_threshold_m (features.clearance_evidence); None when the evidence
    is off. A program that gives clearance while the worker has no clearance evidence is rejected, never ignored."""
    from .clearance import CONFLICT_THRESHOLD_M, CONFLICT_THRESHOLD_MAX_M
    if spec is None:
        return CONFLICT_THRESHOLD_M if enabled else None
    if not enabled:
        raise ValueError("clearance_evidence_not_enabled")
    c = _obj(spec, CLEARANCE_KEYS, "clearance")
    return float(_num(c.get("conflict_threshold_m", CONFLICT_THRESHOLD_M), 0.0, CONFLICT_THRESHOLD_MAX_M,
                      "clearance.conflict_threshold_m"))


# features.program_preview_actions: unreachable preview checks report the IK residual, and the first one a bounded
# search for the nearest base translation (heading and torso kept) that brings the target within ik_accept.
REACH_SEARCH_KEYS = ("radius_m", "step_m", "headings")
REACH_SEARCH_RADIUS_M, REACH_SEARCH_RADIUS_MAX_M = 0.30, 0.60    # m, largest base displacement tried (0: no search)
REACH_SEARCH_STEP_M, REACH_SEARCH_STEP_MIN_M, REACH_SEARCH_STEP_MAX_M = 0.05, 0.02, 0.20  # m between rings
REACH_SEARCH_HEADINGS, REACH_SEARCH_HEADINGS_MIN, REACH_SEARCH_HEADINGS_MAX = 8, 4, 16    # directions per ring
REACH_SEARCH_MAX_CANDIDATES = 96   # rings x headings; larger settings are rejected (each candidate is two IK solves)
REACH_SEARCH_SCOPE = ("kinematic only: base translated with heading and torso kept; IK seeded from the previous "
                      "solution, the current joints and their two +-90 deg wrist variants (no random restarts, so "
                      "not_found is not proof of unreachability); fixtures, objects and later stages are not checked")


def reach_search_settings(spec, enabled):
    """Effective program-level reach_search (features.program_preview_actions); None when the switch is off. A program
    that gives reach_search while the switch is off is rejected, never ignored."""
    if spec is None:
        return dict(radius_m=REACH_SEARCH_RADIUS_M, step_m=REACH_SEARCH_STEP_M,
                    headings=REACH_SEARCH_HEADINGS) if enabled else None
    if not enabled:
        raise ValueError("program_preview_actions_not_enabled")
    c = _obj(spec, REACH_SEARCH_KEYS, "reach_search")
    out = dict(radius_m=float(_num(c.get("radius_m", REACH_SEARCH_RADIUS_M), 0.0, REACH_SEARCH_RADIUS_MAX_M,
                                   "reach_search.radius_m")),
               step_m=float(_num(c.get("step_m", REACH_SEARCH_STEP_M), REACH_SEARCH_STEP_MIN_M, REACH_SEARCH_STEP_MAX_M,
                                 "reach_search.step_m")),
               headings=int(_num(c.get("headings", REACH_SEARCH_HEADINGS), REACH_SEARCH_HEADINGS_MIN,
                                 REACH_SEARCH_HEADINGS_MAX, "reach_search.headings", integer=True)))
    if _search_rings(out) * out["headings"] > REACH_SEARCH_MAX_CANDIDATES:
        raise ValueError(f"reach_search.too_many_candidates: floor(radius_m/step_m) x headings must be <= "
                         f"{REACH_SEARCH_MAX_CANDIDATES}")
    return out


def _search_rings(settings):
    return int(math.floor(settings["radius_m"] / settings["step_m"] + 1e-9))


def _to_base(v, heading):
    """World vector -> base frame [forward, lateral (left), up] at base heading ``heading`` (rad)."""
    c, s = math.cos(heading), math.sin(heading)
    return [c * v[0] + s * v[1], -s * v[0] + c * v[1], *([v[2]] if len(v) > 2 else [])]


def _unit_or_none(v):
    n = float(np.linalg.norm(v))
    return [round(float(x), 4) for x in np.asarray(v, float) / n] if n > 1e-6 else None


def ik_residual(target, reached, heading, rot_err):
    """IK residual of an unreachable check: target minus the grip site at the best IK solution (m), as a magnitude and
    unit directions in world and base frame (null below 1e-6 m, e.g. when only the orientation fails)."""
    v = np.asarray(target, float) - np.asarray(reached, float)
    return dict(position_m=round(float(np.linalg.norm(v)), 4), vector_world_m=_r(v),
                direction_world=_unit_or_none(v), direction_base=_unit_or_none(_to_base(v, heading)),
                rotation_rad=round(float(rot_err), 3), reached_grip_site_m=_r(reached),
                base_frame="x forward, y left (base delta lateral), z up at the assumed base heading")


def grip_shift_stop_fields(stages, enabled):
    """features.carry_grip_shift_stop: its stage fields are rejected (never ignored) while the switch is off."""
    if not enabled and isinstance(stages, list) and any(
            isinstance(stage, dict) and set(GRIP_SHIFT_STOP_FIELDS) & set(stage) for stage in stages):
        raise ValueError("carry_grip_shift_stop_not_enabled")


def arm_carry_profile_fields(stages, enabled):
    """features.arm_carry_profile: its stage fields are rejected (never ignored) while the switch is off."""
    if not enabled and isinstance(stages, list) and any(
            isinstance(stage, dict) and set(ARM_PROFILE_FIELDS) & set(stage) for stage in stages):
        raise ValueError("arm_carry_profile_not_enabled")


def arm_profile_settings(stage, object_grasp_armed):
    """features.arm_carry_profile: effective motion profile of a move/move_relative/line/place stage. 'auto' (default)
    is 'carry' exactly when an 'object' grasp is armed at the stage start; 'carry' and 'free' are used as given.
    Returns (effective_params entries, {mode, reason}): reason 'object_grasp_held' / 'no_object_grasp' (auto) or
    'requested'."""
    requested = stage.get("motion_profile", MOTION_PROFILE_DEFAULT)
    carry = requested == "carry" or (requested == "auto" and object_grasp_armed)
    params = dict(motion_profile=requested)
    if requested != "free":
        params.update(carry_speed_mps=float(stage.get("carry_speed_mps", _motion.ARM_CARRY_SPEED_MPS)),
                      carry_accel_mps2=float(stage.get("carry_accel_mps2", _motion.ARM_CARRY_ACCEL_MPS2)))
        if stage["kind"] == "place":
            params["carry_descent_speed_mps"] = float(stage.get("carry_descent_speed_mps",
                                                                _motion.ARM_CARRY_DESCENT_SPEED_MPS))
    reason = "requested" if requested != "auto" else "object_grasp_held" if object_grasp_armed else "no_object_grasp"
    return params, dict(mode="carry" if carry else "free", reason=reason)


def carry_profile_kw(params, mode, label=None):
    """move() kwargs of one profiled motion: {'profile': {speed_mps, accel_mps2}} in carry mode, else {}. ``label`` is a
    place sub-step: transit via points and preplace use carry_speed_mps, lower carry_descent_speed_mps, others none."""
    if mode["mode"] != "carry":
        return {}
    if label is None or label.startswith("via") or label == "preplace":
        speed = params["carry_speed_mps"]
    elif label == "lower":
        speed = params["carry_descent_speed_mps"]
    else:
        return {}
    return dict(profile=dict(speed_mps=speed, accel_mps2=params["carry_accel_mps2"]))


def speed_fields(stages, enabled):
    """robocasa.speed_control: speed_preset and speed_scale are rejected (never ignored) while the switch is off."""
    if not enabled and isinstance(stages, list) and any(
            isinstance(stage, dict) and set(SPEED_FIELDS) & set(stage) for stage in stages):
        raise ValueError("speed_control_not_enabled")


def carry_safety_fields(stages, enabled):
    """robocasa.carry_safety: accept_insecure_grasp is rejected (never ignored) while the switch is off. With it on, an
    object grasp (grasp or gripper close with grip_target 'object') must keep its grip_shift reports: grip_guard
    shift_warn_m 0 is rejected (the carry gate and the grip-shift stop of carrying base stages read those reports)."""
    if not isinstance(stages, list):
        return
    for i, stage in enumerate(stages):
        if not isinstance(stage, dict):
            continue
        if not enabled and set(CARRY_SAFETY_FIELDS) & set(stage):
            raise ValueError("carry_safety_not_enabled")
        grips = stage.get("kind") == "grasp" or (stage.get("kind") == "gripper" and stage.get("command") == "close")
        guard = stage.get("grip_guard")
        if enabled and grips and isinstance(guard, dict) and guard.get("shift_warn_m") == 0 \
                and not isinstance(guard.get("shift_warn_m"), bool) and grip_target_of(stage) == "object":
            raise ValueError(f"invalid_stage_field:stage_{i}.grip_guard.shift_warn_m (carry safety: above 0 for an "
                             "object grasp; 0 would turn off its grip_shift reports)")


def speed_settings(stage):
    """robocasa.speed_control: effective_speed of an arm stage (SPEED_KINDS): speed_preset (None when speed_scale is
    given), speed_scale (the preset's value, the given scale, or 1.0 when both are omitted) and the motion overhead
    terms that scale sets (motion.speed_terms), with sweep_step_deg (SWEEP_STEP_DEG x scale) on arc and twist."""
    if "speed_scale" in stage:
        preset, scale = None, float(stage["speed_scale"])
    else:
        preset = stage.get("speed_preset", SPEED_PRESET_DEFAULT)
        scale = SPEED_PRESETS[preset]
    out = dict(speed_preset=preset, speed_scale=scale, **_motion.speed_terms(scale))
    if stage["kind"] in ("arc", "twist"):
        out["sweep_step_deg"] = round(SWEEP_STEP_DEG * scale, 6)
    return out


def speed_kw(kw, speed, stage):
    """move() kwargs of one arm motion of ``stage`` at ``speed`` (speed_settings; None returns ``kw`` unchanged): the
    speed terms, and the motion's default stall window (kw's stall_steps, else the move default) scaled by
    motion.stall_window unless the stage sets stall_guard.window_steps, which is used as given."""
    if speed is None:
        return kw
    out = dict(kw, speed=speed)
    if "window_steps" not in (stage.get("stall_guard") or {}):
        default = kw.get("stall_steps", ARM_STALL_WINDOWS["move"])
        out["stall_steps"] = _motion.stall_window(default, speed["speed_scale"])
    return out


def slow_progress_model(kind, label, path_kind):
    """robocasa.motion_early_stop: the cost model (step_costs.MOTIONS) that prices an arm motion with the slow-progress
    stop, or None for a motion without it. ``label`` is the motion (the stage kind for move/move_relative/line, else the
    macro sub-step), ``path_kind`` its path (motion.path_kind_of). A line stage: 'line'; a grasp's lift: 'lift'; the
    contact-seeking sub-steps (SLOW_PROGRESS_EXCLUDED): None; every other motion of SLOW_PROGRESS_KINDS (move,
    move_relative, a macro's transit via, pregrasp, preplace, retreat, standoff or withdraw): free_joint on a joint path,
    else free_cartesian, as the preview prices it."""
    if kind not in SLOW_PROGRESS_KINDS or label in SLOW_PROGRESS_EXCLUDED:
        return None
    if kind == "line":
        return "line"
    if label == "lift":
        return "lift"
    return "free_joint" if path_kind == "joint" else "free_cartesian"


def ratchet_plan(stage):
    """A twist that ratchets (|angle_deg| above chunk_deg + TWIST_CHUNK_SLACK_DEG with chunk_deg above 0): (chunks,
    chunk_deg), its planned turns of chunk_deg until within TWIST_DONE_DEG of angle_deg (_run_sweep); None for a twist
    that turns in one go and for every other kind."""
    if stage.get("kind") != "twist":
        return None
    chunk, angle = effective_params(stage)["chunk_deg"], abs(float(stage["angle_deg"]))
    if not (chunk > 0 and angle > chunk + TWIST_CHUNK_SLACK_DEG):
        return None
    return max(1, math.ceil((angle - TWIST_DONE_DEG) / chunk)), chunk


def sweep_hold_per_deg(speed, economy):
    """The hold steps per degree an arc or twist estimate prices (step_costs.sweep hold_per_deg): None (the fit's own
    holds) without robocasa.speed_control and robocasa.step_economy, else the stage's post-motion hold steps per
    sweep_step_deg (``speed``: its effective_speed), 0 with step economy."""
    if speed is None and not economy:
        return None
    step_deg = SWEEP_STEP_DEG if speed is None else speed["sweep_step_deg"]
    hold = _motion.POST_MOTION_HOLD_STEPS if speed is None else speed["post_motion_hold_steps"]
    return (0 if economy else hold) / step_deg


def grip_shift_stop_settings(stage):
    """Effective on_grip_shift and grip_shift_stop_after of a stop-capable stage (features.carry_grip_shift_stop)."""
    return dict(on_grip_shift=stage.get("on_grip_shift", ON_GRIP_SHIFT_DEFAULT),
                grip_shift_stop_after=int(stage.get("grip_shift_stop_after", GRIP_SHIFT_STOP_AFTER)))


# features.carry_grip_shift_stop and robocasa.carry_safety: what each weakened safety default stops doing
# (safety_overrides receipt lines).
SAFETY_EFFECTS = dict(
    carry_check_enabled="no lift-and-hold grip check before the drive; a grasp that would fail it is first noticed "
                        "while the base moves",
    drop_below_m="the grasp counts as lost only below the used finger opening; a narrowing between used and default "
                 "is not reported as a drop",
    on_grip_shift="grip_shift warnings are reported but the stage keeps moving",
    grip_shift_stop_after="the stage stops only after the used number of grip_shift warnings",
    shift_warn_m="a grip_shift warning needs a narrowing over the used value (0: never recorded), so on_grip_shift "
                 "'stop' and carry_check fail_on_grip_shift fire later or never",
    # robocasa.carry_safety: what a raised shift_warn_m delays there (on_grip_shift is refused under it).
    shift_warn_m_carry_safety="a grip_shift warning needs a narrowing over the used value, so the carry gate's "
                              "grip_shift rule, carry_check fail_on_grip_shift and the grip-shift stop of an "
                              "object-carrying base stage fire later or never",
    empty_below_m="a close that settles at or below the used finger opening holds nothing: no grasp is armed or "
                  "recorded, so the grip guard, the carry gate, the default carry check and the grip-shift stop of a "
                  "carrying base stage do not act on what the fingers hold; with step economy the jaws also count as "
                  "empty for the drive, which takes the free profile (no carry speed, acceleration or yaw-rate limit) "
                  f"and tucks only for a turn above {TUCK_MIN_TURN_RAD:g} rad",
    drop_consecutive_steps="a drop is declared only after the used number of consecutive readings below drop_below_m, "
                           "so the stage keeps moving longer while the object falls",
    carry_check_fail_on_grip_shift="a grip_shift during the carry check is reported but the base drives",
    accept_insecure_grasp="the base drives although the carry gate found the grasp insecure (carry_gate.failed)")


def validate(stages, articulation=False, early_stop=False):
    """Checks every stage; optional fields on kinds they do not act on are ignored (see split_inapplicable).
    ``articulation`` (features.articulation_probe) also accepts the probe_articulation kind and axis_from_probe;
    ``early_stop`` (robocasa.motion_early_stop) stall_guard.slow_progress, which without it is an unknown stall_guard
    key (rejected, never ignored)."""
    _validate_clean(split_inapplicable(stages, articulation)[0], articulation, early_stop)
    return stages


def _validate_clean(stages, articulation=False, early_stop=False):
    kinds = KINDS + ((PROBE_KIND,) if articulation else ())
    if not isinstance(stages, list) or not 1 <= len(stages) <= MAX_STAGES:
        raise ValueError(f"stages_must_be_list_of_1_to_{MAX_STAGES}")
    for i, stage in enumerate(stages):
        if not isinstance(stage, dict) or stage.get("kind") not in kinds:
            raise ValueError(f"stage_{i}_unknown_kind")
        kind = stage["kind"]
        if "target_px_quality" in stage and not stage.get("resolved_from_pixels"):
            # Internal: the worker attaches it while resolving target_px (features.world_map_quality).
            raise ValueError(f"invalid_stage_field:stage_{i}.target_px_quality_only_with_resolved_target_px")
        if stage.get("orientation") is not None:
            try:
                orientation(stage["orientation"], np.eye(3))
            except ValueError:
                raise ValueError(f"invalid_stage_field:stage_{i}.orientation"
                                 " (use 'keep', 'top_down', {approach[, jaw_axis|yaw_deg]} or {quaternion_xyzw})") from None
        if kind in TARGET_KINDS:
            px = stage.get("target_px")
            if px is not None and stage.get("position_m") is not None and not stage.get("resolved_from_pixels"):
                raise ValueError(f"stage_{i}_give_position_m_or_target_px_not_both")
            if px is not None and not stage.get("resolved_from_pixels"):
                if not isinstance(px, dict) or not isinstance(px.get("pixels"), list) or not px["pixels"] or not all(
                        isinstance(q, (list, tuple)) and len(q) == 2 for q in px["pixels"]):
                    raise ValueError(f"invalid_stage_field:stage_{i}.target_px")
            else:
                _vec(stage.get("position_m"), 3, f"stage_{i}.position_m")
        elif stage.get("target_px") is not None:
            raise ValueError(f"invalid_stage_field:stage_{i}.target_px_only_on_move_grasp_place_press")
        from_probe = articulation and stage.get("axis_from_probe") is True  # features.articulation_probe
        if from_probe and ({"axis_point_m", "axis_dir", "direction"} & set(stage)):
            raise ValueError(f"invalid_stage_field:stage_{i}.axis_from_probe (give axis_from_probe or the axis/direction "
                             "fields, not both)")
        if kind == "arc" and not from_probe:
            _vec(stage.get("axis_point_m"), 3, f"stage_{i}.axis_point_m")
            _unit(stage.get("axis_dir"), f"stage_{i}.axis_dir")
        if kind in ("arc", "twist"):
            a = stage.get("angle_deg")
            if not isinstance(a, (int, float)) or not 1 <= abs(a) <= (360 if kind == "twist" else 180):
                raise ValueError(f"invalid_stage_field:stage_{i}.angle_deg")
        if kind == "move_relative":
            _vec(stage.get("delta_m"), 3, f"stage_{i}.delta_m")
        if kind == "line":
            if not from_probe:
                _unit(stage.get("direction"), f"stage_{i}.direction")
            d = stage.get("distance_m")
            if not isinstance(d, (int, float)) or not 0 < d <= 0.6:
                raise ValueError(f"invalid_stage_field:stage_{i}.distance_m")
        if kind == "press":
            _unit(stage.get("normal"), f"stage_{i}.normal")
        if stage.get("jaw_axis") is not None:
            jaw = _unit(stage["jaw_axis"], f"stage_{i}.jaw_axis")
            if kind in ("grasp", "place", "press"):
                axis = (-_unit(stage["normal"], "normal") if kind == "press"
                        else _unit(stage.get("approach", [0, 0, -1]), f"stage_{i}.approach"))
                if abs(float(jaw @ axis)) > 0.999:
                    raise ValueError(f"invalid_stage_field:stage_{i}.jaw_axis_parallel_to_approach")
        if kind == "gripper" and stage.get("command") not in ("open", "close"):
            raise ValueError(f"invalid_stage_field:stage_{i}.command")
        if kind == "torso":
            h = stage.get("height_m")
            if not isinstance(h, (int, float)) or not 0.0 <= h <= 0.34:
                raise ValueError(f"invalid_stage_field:stage_{i}.height_m")
        if kind == "base" and not any(k in stage for k in ("xy", "yaw_rad", "delta")):
            raise ValueError(f"invalid_stage_field:stage_{i}.base_target")
        if kind == "wait":
            steps = stage.get("steps", WAIT_STEPS)
            if not isinstance(steps, int) or not 1 <= steps <= 100:
                raise ValueError(f"invalid_stage_field:stage_{i}.steps")
        _validate_fields(stage, i, kind, early_stop)
    return stages


# ---- effective values of the documented fields (one resolver per field; receipts echo what these return) ----
def tolerances(stage):
    """Effective tolerances of a stage (None for kinds without a motion goal)."""
    keys = tolerance_keys(stage["kind"])
    if not keys:
        return None
    given = stage.get("tolerance") or {}
    if stage["kind"] == "base":
        defaults = dict(position_m=BASE_TOL_M, yaw_rad=BASE_TOL_RAD)
    elif stage["kind"] == "torso":
        defaults = dict(position_m=TORSO_TOL_M)
    elif stage["kind"] == PROBE_KIND:
        defaults = dict(position_m=PROBE_TOL_M)
    else:
        defaults = dict(position_m=ARM_TOL_M, rotation_rad=ARM_TOL_RAD, lift_position_m=GRASP_LIFT_TOL_M)
    return {k: float(given.get(k, defaults[k])) for k in keys}


def stall_override(stage):
    """Motion kwargs for a model-set stall_guard; {} keeps each motion's documented default window."""
    g = stage.get("stall_guard") or {}
    out = {}
    if "window_steps" in g:
        out["stall_steps"] = int(g["window_steps"])
    if "min_progress_m" in g:
        out["stall_min_progress_m"] = float(g["min_progress_m"])
    return out


def backoff_distance(stage):
    if "backoff_m" in stage:
        return float(stage["backoff_m"])
    return 0.0 if stage.get("no_backoff") else BACKOFF_M


def grip_target_of(stage):
    if "handle" in stage:
        return "fixture_handle" if stage["handle"] else "object"
    return stage.get("grip_target", "object")


def transit_mode(stage):
    if "transit" in stage:
        return stage["transit"]
    if "direct" in stage:
        return "direct" if stage["direct"] else "auto"
    return TRANSIT_DEFAULT


def tuck_settings(stage):
    t = stage.get("tuck", True)
    t = dict(enabled=t) if isinstance(t, bool) else dict(t)
    return dict(enabled=bool(t.get("enabled", True)), radius_m=float(t.get("radius_m", TUCK_RADIUS_M)),
                raise_m=float(t.get("raise_m", TUCK_RAISE_M)))


def carry_settings(stage, object_grasp_armed, carry_safety=False):
    """Effective carry_check of a base stage; fail_on_grip_shift defaults to true under robocasa.carry_safety."""
    c = stage.get("carry_check") or {}
    return dict(enabled=bool(c.get("enabled", object_grasp_armed)), lift_m=float(c.get("lift_m", CARRY_LIFT_M)),
                fail_on_grip_shift=bool(c.get("fail_on_grip_shift", bool(carry_safety))))


def effective_params(stage):
    """Side-action parameters a stage runs with (defaults filled in); echoed in each execute stage result."""
    kind, out = stage["kind"], {}
    if kind in BACKOFF_KINDS:
        out["backoff_m"] = backoff_distance(stage)
    if kind in MIN_PROGRESS_FRACTION:
        out["min_progress_fraction"] = float(stage.get("min_progress_fraction", MIN_PROGRESS_FRACTION[kind]))
    if kind == "grasp":
        out.update(pregrasp_m=float(stage.get("pregrasp_m", PREGRASP_M)), lift_m=float(stage.get("lift_m", LIFT_M)),
                   max_approach_shortfall_m=float(stage.get("max_approach_shortfall_m", APPROACH_SHORTFALL_M)),
                   grip_target=grip_target_of(stage))
    if kind == "place":
        out.update(preplace_m=float(stage.get("preplace_m", PREPLACE_M)), retreat_m=float(stage.get("retreat_m", RETREAT_M)),
                   probe_m=float(stage.get("probe_m", PLACE_PROBE_M)), probe_axis=stage.get("probe_axis", "world_down"),
                   release_without_contact=bool(stage.get("release_without_contact", False)))
    if kind == "press":
        out.update(standoff_m=float(stage.get("standoff_m", STANDOFF_M)), depth_m=float(stage.get("depth_m", DEPTH_M)))
    if kind == "twist":
        out.update(chunk_deg=float(stage.get("chunk_deg", TWIST_CHUNK_DEG)),
                   regrasp_backoff_m=float(stage.get("regrasp_backoff_m", TWIST_REGRASP_BACKOFF_M)))
    if kind == PROBE_KIND:
        out["articulation_probe"] = probe_settings(stage)
    if stage.get("axis_from_probe") is True:
        out["axis_from_probe"] = True
    if stage.get("stall_guard"):
        out["stall_guard"] = dict(stage["stall_guard"])
    if kind == "base" and "accept_insecure_grasp" in stage:  # robocasa.carry_safety (refused without it)
        out["accept_insecure_grasp"] = bool(stage["accept_insecure_grasp"])
    return out


def via_point(tcp_p, entry, mount, radius_m=VIA_RADIUS_M, clearance_m=VIA_CLEARANCE_M, min_travel_m=VIA_MIN_TRAVEL_M):
    """transit 'auto': one waypoint for an entry more than ``min_travel_m`` away, pulled in to ``radius_m`` from the
    arm mount toward the entry point, ``clearance_m`` above the higher end, so the arm does not sweep straight
    through fixtures in between. None when it would lie within VIA_MIN_SEPARATION_M of either end."""
    if tcp_p is None or mount is None or np.linalg.norm(np.asarray(entry) - tcp_p) < min_travel_m:
        return None
    m, t = np.asarray(mount, float), np.asarray(entry, float)
    d = t[:2] - m[:2]
    r = float(np.linalg.norm(d))
    xy = t[:2] if r <= radius_m else m[:2] + d * (radius_m / r)
    via = np.array([xy[0], xy[1], max(float(tcp_p[2]), float(t[2])) + clearance_m])
    if np.linalg.norm(via - tcp_p) < VIA_MIN_SEPARATION_M or np.linalg.norm(via - t) < VIA_MIN_SEPARATION_M:
        return None
    return via


def via_points(stage, tcp_p, entry, mount):
    """Transit waypoints before a macro's entry pose, per the stage's transit mode."""
    mode = transit_mode(stage)
    if mode == "explicit":
        return [np.asarray(v, float) for v in stage["via_m"]]
    if mode == "auto":
        via = via_point(tcp_p, entry, mount, **(stage.get("transit_auto") or {}))
        return [] if via is None else [via]
    return []


def expand(stage, tcp_R, tcp_p=None, mount=None):
    """Macro stage -> list of (label, primitive, kwargs) for the executor. Transit waypoints follow the stage's
    transit mode (auto needs tcp_p and mount). Every move carries the stage's tolerances and stall_guard."""
    kind = stage["kind"]
    tol = tolerances(stage)
    stall = stall_override(stage)

    def mv(position, R, tol_m=None, **kw):
        return dict(position=position, rotation=R, tol_m=tol["position_m"] if tol_m is None else tol_m,
                    tol_rad=tol["rotation_rad"], **dict(kw, **stall))

    def transit(entry, R):
        vias = via_points(stage, tcp_p, entry, mount)
        return [("via" if len(vias) == 1 else f"via_{k + 1}", "move", mv(v, R)) for k, v in enumerate(vias)]
    if kind == "grasp":
        approach = _unit(stage.get("approach", [0, 0, -1]), "approach")
        R = _frame(stage, approach, tcp_R)
        p = np.asarray(stage["position_m"], float)
        pre = p - approach * float(stage.get("pregrasp_m", PREGRASP_M))
        lift = p + np.array([0, 0, float(stage.get("lift_m", LIFT_M))])  # executed from the measured grasp point
        return [("open", "gripper", dict(command="open"))] + transit(pre, R) + [("pregrasp", "move", mv(pre, R)),
                ("approach", "move", mv(p, R, step_m=0.015, expect_contact=True)),
                ("close", "gripper", dict(command="close", grip_target=grip_target_of(stage), grip_guard=stage.get("grip_guard"))),
                ("lift", "move", mv(lift, R, tol["lift_position_m"], step_m=0.02))]
    if kind == "place":
        approach = _unit(stage.get("approach", [0, 0, -1]), "approach")
        R = _frame(stage, approach, tcp_R) if {"approach", "yaw_deg", "jaw_axis"} & set(stage) else tcp_R
        p = np.asarray(stage["position_m"], float)
        pre = p - approach * float(stage.get("preplace_m", PREPLACE_M))
        retreat = p - approach * float(stage.get("retreat_m", RETREAT_M))
        return transit(pre, R) + [("preplace", "move", mv(pre, R)),
                ("lower", "move", mv(p, R, step_m=0.015, expect_contact=True, narrowing_is_contact=True)),
                ("release", "gripper", dict(command="open")), ("retreat", "move", mv(retreat, R))]
    if kind == "press":
        n = _unit(stage["normal"], "normal")
        p = np.asarray(stage["position_m"], float)
        R = _frame(stage, -n, tcp_R)
        standoff = p + n * float(stage.get("standoff_m", STANDOFF_M))
        pressed = p - n * float(stage.get("depth_m", DEPTH_M))
        press_kw = dict(step_m=0.01, expect_contact=True, stall_steps=ARM_STALL_WINDOWS["press"])
        return [("close", "gripper", dict(command="close"))] + transit(standoff, R) + [("standoff", "move", mv(standoff, R)),
                ("press", "move", mv(pressed, R, **press_kw)), ("withdraw", "move", mv(standoff, R))]
    raise ValueError("not_a_macro")


def held_twist_turn(stage):
    """robocasa.carry_safety: what a twist does when it starts while the jaws hold an 'object' grasp. None when it does
    not ratchet (chunk_deg 0, or |angle_deg| at most chunk_deg + TWIST_CHUNK_SLACK_DEG); 'continuous' (one turn, as with
    chunk_deg 0) when chunk_deg was left at its default; 'refused' (RATCHET_REFUSED, before moving) when the stage gave
    chunk_deg: a ratchet opens the jaws, which would drop the object."""
    chunk = effective_params(stage)["chunk_deg"]
    if not (chunk > 0 and abs(float(stage["angle_deg"])) > chunk + TWIST_CHUNK_SLACK_DEG):
        return None
    return "refused" if "chunk_deg" in stage else "continuous"


def grip_loss_kind(handle):
    """A lost fixture_handle grasp slipped off a fixture; any other lost grasp dropped an object."""
    return "handle_slipped" if handle else "object_dropped"


def tuck_decision(enabled, gripper_closed, handle, turn_rad, travel_m=None, holding=None):
    """(tuck?, why not): base stages tuck when carrying (gripper closed) or turning more than TUCK_MIN_TURN_RAD, unless
    tuck is disabled, a fixture_handle grasp is held (pulling it toward the mount would yank the fixture), or the move
    is short (under TUCK_MIN_TRAVEL_M without such a turn). ``holding`` (robocasa.step_economy: the jaws hold something,
    the gripper closed with the finger opening above empty_below_m) replaces gripper_closed as carrying; a gripper
    closed on nothing then tucks only for such a turn ('closed_empty_small_turn' otherwise)."""
    if not enabled:
        return False, "disabled"
    if gripper_closed and handle:
        return False, "fixture_handle_grasp"
    carrying = gripper_closed if holding is None else bool(holding)
    if travel_m is not None and travel_m < TUCK_MIN_TRAVEL_M and abs(turn_rad) <= TUCK_MIN_TURN_RAD:
        return False, "short_move"
    if carrying or abs(turn_rad) > TUCK_MIN_TURN_RAD:
        return True, None
    return False, "closed_empty_small_turn" if gripper_closed else "gripper_open_small_turn"


def should_tuck(stage, gripper_closed, handle, turn_rad, travel_m=None):
    return tuck_decision(tuck_settings(stage)["enabled"], gripper_closed, handle, turn_rad, travel_m)[0]


def base_target(stage, xy, heading):
    """World (xy, yaw) goal of a base stage from the base position ``xy`` and ``heading``; None leaves it free."""
    goal, yaw = stage.get("xy"), stage.get("yaw_rad")
    if "delta" in stage:
        delta = stage["delta"]
        f, l = float(delta.get("forward", 0)), float(delta.get("lateral", 0))
        goal = ([xy[0] + f * math.cos(heading) - l * math.sin(heading), xy[1] + f * math.sin(heading) + l * math.cos(heading)]
                if f or l else None)
        yaw = heading + float(delta.get("yaw_rad", 0)) if delta.get("yaw_rad") else (heading if goal is not None else None)
    return goal, yaw


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def sweep_poses(stage, p0, R0, step_deg=SWEEP_STEP_DEG):
    """Waypoints of an arc (rotation of the grip pose about a world axis) or a twist (about the tool z axis), one per
    ``step_deg`` (robocasa.speed_control: the stage's sweep_step_deg)."""
    angle = math.radians(float(stage["angle_deg"]))
    n = max(1, int(math.ceil(abs(math.degrees(angle)) / step_deg)))
    if stage["kind"] == "twist":
        axis, centre = R0[:, 2], np.asarray(p0, float)
    else:
        axis, centre = _unit(stage["axis_dir"], "axis_dir"), np.asarray(stage["axis_point_m"], float)
    poses = []
    for k in range(1, n + 1):
        Rk = rot_from_vec(axis * angle * k / n)
        poses.append((centre + Rk @ (np.asarray(p0) - centre), Rk @ R0, math.degrees(angle * k / n)))
    return poses


def _r(v):
    return [round(float(x), 4) for x in v]


def _spending(executor, part):
    """robocasa.stage_step_receipts: ``executor.spending(part)`` (MotionExecutor), or no context for an executor that
    does not attribute its steps."""
    spending = getattr(executor, "spending", None)
    return spending(part) if callable(spending) else nullcontext()


class StageRunner:
    # Reason of the stage a NativeEpisodeOver stopped, and the detail text of a stage that raises a ValueError when it
    # is evaluated (invalid_stage_argument:<text>). For --episode-identity instruction_only the worker sets the neutral
    # reason (termination.NEUTRAL_STOP_REASON) and a text that keeps only its own request codes (worker.neutral_text).
    episode_over_reason = EPISODE_OVER_STAGE_REASON
    argument_error_text = staticmethod(str)

    def __init__(self, executor):
        self.ex = executor

    @property
    def clearance(self):
        """features.clearance_evidence: the executor's ClearanceMaps (None: no clearance evidence anywhere)."""
        return getattr(self.ex, "clearance", None)

    @property
    def carry_receipts(self):
        """features.carry_receipts: tuck/carry receipt fields R1-R3."""
        return bool(getattr(self.ex, "carry_receipts", False))

    @contextmanager
    def program_clearance(self, spec):
        """Validate the program-level clearance field and apply its threshold for this program only."""
        threshold = clearance_threshold(spec, self.clearance is not None)
        if threshold is None:
            yield
            return
        previous = self.clearance.conflict_threshold_m
        self.clearance.conflict_threshold_m = threshold
        try:
            yield
        finally:
            self.clearance.conflict_threshold_m = previous

    def _target(self, stage, p=None, R=None):
        if p is None:
            p, R = self.ex.tcp()
        if stage["kind"] == "move":
            return np.asarray(stage["position_m"], float), orientation(stage.get("orientation"), R)
        if stage["kind"] == "move_relative":
            return p + np.asarray(stage["delta_m"], float), orientation(stage.get("orientation"), R)
        if stage["kind"] == "line":
            return p + _unit(stage["direction"], "direction") * float(stage["distance_m"]), R
        return None

    def _object_grasp_armed(self):
        return bool(self.ex.gripper_cmd > 0 and self.ex.grasp_width is not None and not self.ex.grasp_handle)

    @property
    def grip_shift_stop(self):
        """features.carry_grip_shift_stop: object-carrying stages stop on repeated grip_shift warnings."""
        return bool(getattr(self.ex, "carry_grip_shift_stop", False))

    @property
    def arm_carry_profile(self):
        """features.arm_carry_profile: carry speed profile on object-carrying arm stages; grip_shift stop drop relabel."""
        return bool(getattr(self.ex, "arm_carry_profile", False))

    @property
    def articulation_probe(self):
        """features.articulation_probe: the probe_articulation kind, axis_from_probe and fixture_handle_release."""
        return bool(getattr(self.ex, "articulation_probe", False))

    @property
    def speed_control(self):
        """robocasa.speed_control: speed_preset / speed_scale on arm stages, echoed as effective_speed."""
        return bool(getattr(self.ex, "speed_control", False))

    @property
    def step_economy(self):
        """robocasa.step_economy: deferred post-motion holds (final_hold_steps), tuck and carry only while holding."""
        return bool(getattr(self.ex, "step_economy", False))

    @property
    def carry_safety(self):
        """robocasa.carry_safety: the carry gate and the grip-shift stop of carrying base stages, loss decisions
        (partial_loss), grasp reports at every stage and program end, and twists that never ratchet on a held object."""
        return bool(getattr(self.ex, "carry_safety", False))

    @property
    def motion_early_stop(self):
        """robocasa.motion_early_stop, the executor's value: True arms the slow-progress stop of the stages' arm motions
        (_early_stop_kw), accepts stall_guard.slow_progress and adds the ratchet receipt of twist rows; 'observe' (replay
        instrumentation, never a run) only arms the motions, which then never stop; False (the default) none of it."""
        return getattr(self.ex, "motion_early_stop", False)

    def _handle_grasp_armed(self):
        return bool(self.ex.gripper_cmd > 0 and self.ex.grasp_width is not None and self.ex.grasp_handle)

    @property
    def reach_diagnostics(self):
        """features.program_preview_actions: unreachable checks add ik_residual; the first one a base search."""
        return bool(getattr(self.ex, "preview_reach_diagnostics", False))

    # robocasa.stage_step_receipts: the worker's count of env.step calls (a zero-argument callable the worker sets);
    # None (the default) leaves every stage row as it was. _marks holds (stage index, count, executor part counts) at
    # each stage start of the running program.
    step_counter = None
    _marks = ()
    # robocasa.preview_step_estimates: preview rows add estimated_native_steps (step_costs.py); False (the default)
    # leaves every preview as it was.
    step_estimates = False

    def _mark_stage(self, index):
        """robocasa.stage_step_receipts: stage ``index`` starts now."""
        if self.step_counter is not None:
            parts = getattr(self.ex, "step_parts", None)
            self._marks.append((index, self.step_counter(), dict(parts) if isinstance(parts, dict) else None))

    def _with_stage_steps(self, result):
        """robocasa.stage_step_receipts: every stage row of an execute result with native_steps, the env.step calls of
        that stage (from its start to the next stage's start, or to the end of the program), and native_step_parts
        {part: steps} when the executor attributes its steps (MotionExecutor.step_parts; the parts sum to native_steps).
        A row of a stage that never started (the preflight's unreachable stage) has native_steps 0 and no parts. The
        rows then sum exactly to the program's executed native steps."""
        if self.step_counter is None or not isinstance(result.get("stages"), list):
            return result
        end = self.step_counter()
        parts_now = getattr(self.ex, "step_parts", None)
        parts_now = dict(parts_now) if isinstance(parts_now, dict) else None
        spans = {}
        for k, (index, count, parts) in enumerate(self._marks):
            stop, stop_parts = (self._marks[k + 1][1:] if k + 1 < len(self._marks) else (end, parts_now))
            spent = None
            if parts is not None and stop_parts is not None:
                names = list(_motion.STEP_PARTS) + sorted(set(stop_parts) - set(_motion.STEP_PARTS))
                spent = {name: stop_parts.get(name, 0) - parts.get(name, 0) for name in names}
                spent = {name: value for name, value in spent.items() if value}
            spans[index] = (stop - count, spent)
        rows = []
        for row in result["stages"]:
            steps, spent = spans.get(row.get("index"), (0, None))
            rows.append(dict(row, native_steps=steps, **({} if spent is None else {"native_step_parts": spent})))
        return dict(result, stages=rows)

    def preview(self, stages, clearance=None, reach_search=None):
        grip_shift_stop_fields(stages, self.grip_shift_stop)
        arm_carry_profile_fields(stages, self.arm_carry_profile)
        articulation_fields(stages, self.articulation_probe)
        speed_fields(stages, self.speed_control)
        carry_safety_fields(stages, self.carry_safety)
        search = reach_search_settings(reach_search, self.reach_diagnostics)
        stages, ignored = split_inapplicable(stages, self.articulation_probe)
        with self.program_clearance(clearance):
            result = self._preview(stages, search, estimate=self.step_estimates)
        return dict(result, ignored_fields=ignored) if ignored else result

    def _reach_search(self, position, rotation, q_seed, residual, xy, heading, torso, settings):
        """Nearest base translation (rings of settings['step_m'] up to settings['radius_m'], settings['headings']
        directions per ring starting along the horizontal IK residual ``residual``) whose IK (Kinematics.solve without
        random restarts) is within ik_accept; the scratch body pose is restored afterwards."""
        kin = self.ex.kin
        rings = _search_rings(settings)
        out = dict(settings=dict(settings), scope=REACH_SEARCH_SCOPE, candidates_tested=0)
        if rings < 1:
            return dict(out, status="not_computed", reason="radius_m_below_step_m")
        start = np.asarray(residual, float)
        angle0 = math.atan2(start[1], start[0]) if float(np.hypot(start[0], start[1])) > 1e-6 else heading
        found = None
        try:
            for ring in range(1, rings + 1):
                radius = ring * settings["step_m"]
                for k in range(settings["headings"]):
                    a = angle0 + 2 * math.pi * k / settings["headings"]
                    d = [radius * math.cos(a), radius * math.sin(a)]
                    kin.set_body(xy=[xy[0] + d[0], xy[1] + d[1]], yaw=heading, torso=torso)
                    _q, pos_err, rot_err = kin.solve(position, rotation, q_seed=q_seed, random_restarts=False)
                    out["candidates_tested"] += 1
                    if pos_err <= IK_ACCEPT_POS_M and rot_err <= IK_ACCEPT_ROT_RAD and (
                            found is None or pos_err + 0.1 * rot_err < found[1] + 0.1 * found[2]):
                        found = (d, pos_err, rot_err)
                if found is not None:
                    break
        finally:
            if self._scratch_body is None:
                kin.clear_body()
            else:
                kin.set_body(**self._scratch_body)
        if found is None:
            return dict(out, status="not_found")
        d, pos_err, rot_err = found
        return dict(out, status="found", displacement_world_m=_r(d), displacement_base_m=_r(_to_base(d, heading)),
                    distance_m=round(float(np.hypot(*d)), 4), base_xy=_r([xy[0] + d[0], xy[1] + d[1]]),
                    base_yaw_rad=round(float(heading), 4), ik_position_error_m=round(pos_err, 4),
                    ik_rotation_error_rad=round(rot_err, 3))

    def _preview(self, stages, reach_search=None, estimate=False):
        """Reachability of every arm target (scratch IK; physics untouched). Base and torso stages move a scratch body
        pose in order (with the carry-check lift and tuck a base stage would make), and later arm targets are checked
        from the predicted grip site and arm mount at that pose; rows after one report the assumed body_pose.
        ``estimate`` (robocasa.preview_step_estimates): every row adds its step estimate from its planned start
        (_stage_estimate) and the result the program totals.
        robocasa.speed_control: arm rows echo effective_speed (the checked arc/twist samples do not depend on it).
        robocasa.motion_early_stop: the row of a twist that ratchets adds its ratchet receipt (_ratchet).
        robocasa.step_economy: the tuck a base stage would make follows the jaws holding something (measured now,
        predicted after a gripper or macro stage: a close holds, a press closes on nothing, an open or place
        releases)."""
        validate(stages, self.articulation_probe, self.motion_early_stop is True)
        kin = self.ex.kin
        results, q = [], None
        probe_earlier = False  # features.articulation_probe: a probe stage earlier in this program (fit known at execute)
        p, R = self.ex.tcp()
        mount = self.ex.mount()
        base_p, heading = self.ex.base_pose()
        xy, torso, body = [float(base_p[0]), float(base_p[1])], None, None
        closed, handle = self.ex.gripper_cmd > 0, bool(self.ex.grasp_handle)
        economy, holding = self.step_economy, None  # robocasa.step_economy: None = measure the jaws at the base stage
        grasped = self._object_grasp_armed()  # an object grasp is armed: base stages run the carry check by default
        diagnostics = reach_search is not None  # features.program_preview_actions
        first_unreachable, self._scratch_body = None, None
        # robocasa.preview_step_estimates: whether the next base drive runs without the calibration probe (the base
        # command map is known, or with robocasa.step_economy the constant map stands in for it until a drive
        # contradicts it) and the predicted torso height; with robocasa.step_economy the pricing state carried across
        # stages (_stage_terms: the hold the last arm motion still owes and whether the fingers are open with the
        # gripper commanded open) and the last row's raw terms.
        calibrated = (getattr(self.ex, "base_map", None) is not None
                      or bool(economy and not getattr(self.ex, "constant_map_contradicted", False)))
        height = float(self.ex.torso_height()) if estimate else None
        pricing = (dict(owed=0, fingers_open=bool(not closed
                                                   and self.ex.gripper_width() >= _motion.GRIP_OPEN_SKIP_MIN_M))
                   if estimate and economy else None)
        terms = None

        def reachable(pos_err, rot_err):
            return bool(pos_err <= IK_ACCEPT_POS_M and rot_err <= IK_ACCEPT_ROT_RAD)
        try:
            for i, stage in enumerate(stages):
                kind, targets, extra = stage["kind"], [], {}
                start, drive = (p, R, mount, closed), None   # robocasa.preview_step_estimates: the planned start
                priced = stage  # robocasa.carry_safety: a held twist that turns continuously is priced as one turn
                if self.arm_carry_profile and kind in ARM_PROFILE_KINDS:  # features.arm_carry_profile (predicted grasp)
                    extra["effective_motion_profile"] = dict(arm_profile_settings(stage, grasped)[1], predicted=True)
                speed = speed_settings(stage) if self.speed_control and kind in SPEED_KINDS else None
                if speed is not None:  # robocasa.speed_control
                    extra["effective_speed"] = speed
                if kind in ("base", "torso"):
                    if kind == "base":
                        goal, yaw = base_target(stage, xy, heading)
                        turn = _wrap(yaw - heading) if yaw is not None else 0.0
                        travel = float(np.linalg.norm(np.asarray(goal) - xy)) if goal is not None else 0.0
                        pre = np.array(p, float)
                        carry = carry_settings(stage, grasped)
                        if carry["enabled"] and closed and pre[2] + carry["lift_m"] <= CARRY_LIFT_MAX_Z:
                            pre[2] += carry["lift_m"]
                        tuck = tuck_settings(stage)
                        trigger = max(TUCK_TRIGGER_M, tuck["radius_m"])
                        carrying = None
                        if economy:  # robocasa.step_economy: tuck while the jaws hold something
                            carrying = self.ex.holding() if holding is None else holding
                        tucks = bool(tuck_decision(tuck["enabled"], closed, handle, turn, travel, carrying)[0]
                                     and tuck_point(pre, mount, tuck["radius_m"], trigger) is not None)
                        drive = dict(travel=travel, turn=turn, carry=bool(carry["enabled"] and closed), tuck=tucks,
                                     carry_profile=bool(closed if carrying is None else carrying))
                        if tucks:
                            rise = tuck["raise_m"] if pre[2] + tuck["raise_m"] <= TUCK_RAISE_MAX_Z else 0.0
                            pre = tuck_point(pre + [0.0, 0.0, rise], mount, tuck["radius_m"], trigger)
                        if np.linalg.norm(pre - p) > 1e-6:
                            q_pre, pos_err, rot_err = kin.solve(pre, R, q_seed=q)
                            q = q_pre if reachable(pos_err, rot_err) else q
                        xy, heading = (list(goal) if goal is not None else xy), (yaw if yaw is not None else heading)
                    else:
                        torso = float(stage["height_m"])
                    kin.set_body(xy=xy, yaw=heading, torso=torso)
                    self._scratch_body = dict(xy=list(xy), yaw=heading, torso=torso)
                    p, R, mount = kin.fk(q)
                    body = dict(base_xy=_r(xy), base_yaw_rad=round(float(heading), 4),
                                torso_height_m=round(float(self.ex.torso_height() if torso is None else torso), 4),
                                grip_site_m=_r(p))
                elif kind == "gripper":
                    closed = stage["command"] == "close"
                    handle = closed and grip_target_of(stage) == "fixture_handle"
                    grasped = closed and not handle
                    holding = closed if economy else holding
                elif kind in MACRO_KINDS:
                    subs = [(label, kw) for label, prim, kw in expand(stage, R, p, mount) if prim == "move"]
                    targets = [(label, kw["position"], kw["rotation"]) for label, kw in subs]
                    vias = [_r(kw["position"]) for label, kw in subs if label.startswith("via")]
                    extra["transit"] = dict(mode=transit_mode(stage), via_m=vias)
                    closed = kind != "place"
                    handle = kind == "grasp" and grip_target_of(stage) == "fixture_handle"
                    grasped = kind == "grasp" and not handle
                    holding = (kind == "grasp") if economy else holding
                elif kind == PROBE_KIND:  # features.articulation_probe: each push target; the stage ends where it started
                    settings = probe_settings(stage)
                    targets = [(f"probe_{label}", p + d * settings["step_m"], None) for label, d in probe_directions(settings, R)]
                    extra["fixture_handle_held"] = bool(closed and handle)
                    probe_earlier = True
                elif stage.get("axis_from_probe") is True and probe_earlier:
                    extra["effective_axis"] = dict(source=PROBE_KIND, resolved="at_execute_from_an_earlier_probe_stage")
                elif kind in ("arc", "twist"):
                    resolved = stage
                    if stage.get("axis_from_probe") is True:  # features.articulation_probe: the last probe fit's axis
                        resolved, extra["effective_axis"] = self._probe_axis(stage)
                    if resolved is not None:  # reachability samples at the default sub-step, whatever the speed
                        poses = sweep_poses(resolved, p, R)
                        targets = [(f'{kind}_{round(deg)}deg', pk, Rk) for pk, Rk, deg in poses[len(poses) // 2::max(1, len(poses) // 2)]]
                    turn = held_twist_turn(stage) if self.carry_safety and kind == "twist" and grasped else None
                    if turn is not None:  # robocasa.carry_safety, for the object grasp predicted at this stage
                        extra["ratchet"] = dict(applied=False, reason="object_held", turn=turn, predicted=True)
                        priced = dict(stage, chunk_deg=0) if turn == "continuous" else stage
                    # robocasa.motion_early_stop: a twist that turns in chunks (not one carry safety keeps from it).
                    ratchet = self._ratchet(stage, speed) if self.motion_early_stop is True and turn is None else None
                    if ratchet is not None:
                        extra["ratchet"] = ratchet
                else:
                    resolved = stage
                    if stage.get("axis_from_probe") is True:  # features.articulation_probe: the last probe fit's axis
                        resolved, extra["effective_axis"] = self._probe_axis(stage)
                    t = self._target(resolved, p, R) if resolved is not None else None
                    if t is not None:
                        targets = [(kind, *t)]
                    if stage.get("gripper") in ("open", "close"):
                        closed = stage["gripper"] == "close"
                        grasped = grasped and closed
                        holding = closed if economy else holding
                checks, segments = [], []
                seg_p, seg_R = p, R  # features.clearance_evidence: each target's segment starts where the last ended
                for label, position, rotation in targets:
                    q_new, pos_err, rot_err = kin.solve(position, rotation, q_seed=q)
                    ok = reachable(pos_err, rot_err)
                    check = dict(target=label, reachable=ok,
                                 ik_position_error_m=round(pos_err, 4), ik_rotation_error_rad=round(rot_err, 3))
                    if diagnostics and not ok:  # features.program_preview_actions
                        check["ik_residual"] = ik_residual(position, kin.fk(q_new)[0], heading, rot_err)
                        if first_unreachable is None:
                            search = self._reach_search(position, rotation, q, check["ik_residual"]["vector_world_m"],
                                                        xy, heading, torso, reach_search)
                            first_unreachable = dict(stage_index=i, stage_kind=kind, target=label,
                                                     ik_residual=check["ik_residual"], base_reach_search=search)
                    if self.clearance is not None and ok:
                        q_from = np.array(kin.live.qpos[kin.qadr], float) if q is None else q
                        segment = self.ex.path_clearance(q_from, q_new, seg_p, seg_R, position, rotation,
                                                         path_kind_of(seg_R, rotation), 0.03)
                        check["min_clearance_m"] = segment.get("min_clearance_m")
                        segments.append(dict(segment, segment=label))
                        seg_p, seg_R = np.asarray(position, float), (seg_R if rotation is None else np.asarray(rotation))
                    q = q_new if ok else q
                    checks.append(check)
                if targets and kind != PROBE_KIND:  # later relative targets start where this stage ends
                    p, R = np.asarray(targets[-1][1], float), np.asarray(targets[-1][2], float)
                row = dict(index=i, kind=kind, checks=checks, reachable=all(c["reachable"] for c in checks) if checks else None)
                tol = tolerances(stage)
                if tol is not None:
                    row["effective_tolerances"] = tol
                row.update(extra)
                if "target_px_quality" in stage:  # features.world_map_quality: the resolved pixel target and its evidence
                    row.update(target_position_m=stage["position_m"], target_px_quality=stage["target_px_quality"])
                if body is not None:
                    row["body_pose"] = dict(body, predicted=True)
                measured = [seg for seg in segments if seg.get("min_clearance_m") is not None]
                if measured:  # the worst segment of this stage
                    row["clearance"] = min(measured, key=lambda seg: seg["min_clearance_m"])
                if estimate:  # robocasa.preview_step_estimates
                    terms = self._stage_terms(priced, kind, *start, drive=drive, calibrated=calibrated, height=height,
                                              speed=speed, pricing=pricing)
                    row.update(step_costs.stage_estimate(terms))
                    calibrated = calibrated or kind == "base"
                    height = float(stage["height_m"]) if kind == "torso" else height
                results.append(row)
            if pricing is not None and pricing["owed"] and terms is not None:
                # robocasa.step_economy: the program's final hold, counted in its last stage (as the receipts count it).
                results[-1].update(step_costs.stage_estimate(terms + [step_costs.exact("final_hold", pricing["owed"])]))
        finally:
            kin.clear_body()
        out = dict(status="planned" if all(r["reachable"] is not False for r in results) else "unreachable",
                   stages=results, physics_advanced=False,
                   ik_accept=dict(position_m=IK_ACCEPT_POS_M, rotation_rad=IK_ACCEPT_ROT_RAD),
                   collision_scope="kinematic reachability only; fixtures and objects are not modelled")
        out["assumed_body_pose"] = (dict(body, source="predicted after the program's base/torso stages") if body is not None
                                    else dict(base_xy=_r(xy), base_yaw_rad=round(float(heading), 4), source="live"))
        if self.clearance is not None:
            out.update(collision_scope=CLEARANCE_SCOPE, clearance_settings=self.clearance.settings())
        if first_unreachable is not None:
            out["first_unreachable"] = first_unreachable
        if estimate:  # robocasa.preview_step_estimates: the program totals
            out.update(step_costs.program_estimate(results))
        return out

    def _stage_estimate(self, stage, kind, p, R, mount, closed, drive=None, calibrated=True, height=None, speed=None,
                        pricing=None):
        """robocasa.preview_step_estimates: the estimate fields of one preview row (step_costs.stage_estimate of
        _stage_terms)."""
        return step_costs.stage_estimate(self._stage_terms(stage, kind, p, R, mount, closed, drive=drive,
                                                           calibrated=calibrated, height=height, speed=speed,
                                                           pricing=pricing))

    def _stage_terms(self, stage, kind, p, R, mount, closed, drive=None, calibrated=True, height=None, speed=None,
                     pricing=None):
        """robocasa.preview_step_estimates: the priced parts of one stage (step_costs terms; None for a stage kind
        without a cost model, probe_articulation), priced from the stage's planned start: grip-site pose (p, R), arm
        mount, commanded gripper (closed), the base stage's drive {travel, turn, carry, tuck, carry_profile}, whether
        a base stage drives without the calibration probe (``calibrated``: the map is known, or with
        robocasa.step_economy the constant map still stands) and the torso height. Each motion is priced by its own
        model over the straight distance from where the previous one ends. ``speed`` (robocasa.speed_control: the
        stage's effective_speed) sets the hold of its arm motions and sweep waypoints. ``pricing``
        (robocasa.step_economy: {owed, fingers_open}, carried across the program's stages) prices no hold of an arm
        motion (owed records what the last one owes; every part without an arm command pays it off) and each open by
        the skip and settle rule from fingers_open."""
        C = step_costs
        economy = pricing is not None
        hold = _motion.POST_MOTION_HOLD_STEPS if speed is None else speed["post_motion_hold_steps"]

        def arm(term, model, distance_m, owes=hold):
            # An arm motion: its own hold, or none with step economy (it owes ``owes`` hold steps instead).
            if economy:
                pricing["owed"] = owes
            return C.motion(term, model, distance_m, hold=0 if economy else owes)

        def pays(priced):
            # A part without an arm command: with step economy its control steps pay the hold still owed.
            if economy:
                pricing["owed"] = max(0, pricing["owed"] - priced["steps"])
            return priced

        def gripper(term, command, model="gripper_close"):
            if command == "open":
                priced = C.gripper_open(term, economy, economy and pricing["fingers_open"])
            else:
                priced = C.gripper_close(term, model)
            if economy:
                pricing["fingers_open"] = command == "open"
            return pays(priced)

        terms = []
        if kind in ("move", "move_relative"):
            position, rotation = self._target(stage, p, R)
            model = "free_joint" if path_kind_of(R, rotation) == "joint" else "free_cartesian"
            terms.append(arm(kind, model, float(np.linalg.norm(np.asarray(position, float) - p))))
        elif kind == "line":
            terms.append(arm(kind, "line", float(stage["distance_m"])))
        elif kind == "gripper":
            terms.append(gripper(stage["command"], stage["command"]))
        elif kind in MACRO_KINDS:
            point, frame = np.asarray(p, float), R
            for label, prim, kw in expand(stage, R, p, mount):
                if prim == "gripper":
                    terms.append(gripper(label, kw["command"], "press_close" if kind == "press" else "grasp_close"))
                    continue
                target = np.asarray(kw["position"], float)
                model = CONTACT_COST_MODELS.get(label) or (
                    "free_joint" if path_kind_of(frame, kw["rotation"]) == "joint" else "free_cartesian")
                terms.append(arm(label, model, float(np.linalg.norm(target - point))))
                point, frame = target, kw["rotation"]
            if kind == "grasp":
                terms.append(pays(C.exact("rerecord_hold", _motion.REGRASP_HOLD_STEPS)))
        elif kind == "torso":
            terms.append(pays(C.motion(kind, "torso", abs(float(stage["height_m"]) - float(height)))))
        elif kind == "wait":
            terms.append(pays(C.exact(kind, int(stage.get("steps", WAIT_STEPS)))))
        elif kind == "base":
            if not calibrated:      # step economy: only after a drive contradicted the constant base command map
                terms.append(C.exact("base_calibration", _motion.BASE_CALIBRATION_STEPS))
            if drive["carry"]:
                terms.append(pays(C.side_action("carry_check")))
            if drive["tuck"]:
                terms.append(C.side_action("tuck"))
                if economy:                                 # its last arm motion owes the default hold
                    pricing["owed"] = _motion.POST_MOTION_HOLD_STEPS
            terms.append(pays(C.base_drive(drive.get("carry_profile", closed), drive["travel"], drive["turn"])))
        elif kind == "arc":
            terms.append(C.sweep(kind, "arc", stage["angle_deg"], hold_per_deg=sweep_hold_per_deg(speed, economy)))
            if economy:
                pricing["owed"] = hold
        elif kind == "twist":
            terms.append(self._twist_term(stage, speed, economy))
            if economy:
                pricing["owed"] = hold
        else:
            return None
        if economy and kind in ("move", "move_relative", "line") and stage.get("gripper") in ("open", "close"):
            pricing["fingers_open"] = stage["gripper"] == "open"
        return terms

    def _twist_term(self, stage, speed, economy):
        """robocasa.preview_step_estimates: the estimate term of a twist stage (step_costs.sweep), one turn or, for a
        twist that ratchets (ratchet_plan), its planned chunks; its holds per sweep_hold_per_deg."""
        plan = ratchet_plan(stage)
        chunks, chunk = plan if plan is not None else (1, effective_params(stage)["chunk_deg"])
        return step_costs.sweep("twist", "twist", stage["angle_deg"], chunks=chunks, chunk_deg=chunk,
                                hold_per_deg=sweep_hold_per_deg(speed, economy))

    def _ratchet(self, stage, speed):
        """robocasa.motion_early_stop: the ratchet receipt of a twist that turns in chunks (ratchet_plan), on its preview
        and execute rows: {chunks (planned turns), chunk_deg (deg), extra_chunk_steps (the fitted control steps each
        chunk after the first adds, step_costs.ratchet_chunk), estimated_native_steps and estimated_native_steps_range
        (the whole twist, priced as its preview estimate: with the stage's speed and the run's step economy)}; None for a
        twist that turns in one go."""
        plan = ratchet_plan(stage)
        if plan is None:
            return None
        chunks, chunk = plan
        estimate = step_costs.stage_estimate([self._twist_term(stage, speed, self.step_economy)])
        return dict(chunks=chunks, chunk_deg=chunk,
                    extra_chunk_steps=int(math.floor(step_costs.ratchet_chunk(chunk)[0] + 0.5)),
                    estimated_native_steps=estimate["estimated_native_steps"],
                    estimated_native_steps_range=estimate["estimated_native_steps_range"])

    def _early_stop_kw(self, stage, label, position, rotation, start, speed):
        """robocasa.motion_early_stop: the move() kwargs that arm the slow-progress stop of one arm motion of ``stage``
        (``label``: the stage kind of move/move_relative/line, else the macro sub-step) toward ``position`` and
        ``rotation`` from ``start``, the grip-site (p, R) measured just before it: {early_stop:
        step_costs.slow_progress_bound of its cost model (slow_progress_model) over the straight distance, with
        distance_m and stall_window_factor (the stage's speed setting, 1 without speed control; the bound scales only
        by a factor above 1)}. A line stage adds accept_travel_m (min_progress_fraction x distance_m: the travel at
        which its stop on resistance is ok) for the progress trace, and the executor's 'observe' adds observe. {} for a
        motion without the stop, a stage with stall_guard.slow_progress false, and with the switch off."""
        mode = self.motion_early_stop
        if (mode is not True and mode != "observe") or (stage.get("stall_guard") or {}).get("slow_progress") is False:
            return {}
        p, R = start
        model = slow_progress_model(stage["kind"], label, path_kind_of(R, rotation))
        if model is None:
            return {}
        distance = float(np.linalg.norm(np.asarray(position, float) - np.asarray(p, float)))
        factor = 1.0 if speed is None else float(speed["stall_window_factor"])
        settings = dict(step_costs.slow_progress_bound(model, distance, factor), distance_m=round(distance, 4),
                        stall_window_factor=factor)
        if stage["kind"] == "line":
            settings["accept_travel_m"] = round(effective_params(stage)["min_progress_fraction"]
                                                * float(stage["distance_m"]), 4)
        if mode == "observe":
            settings["observe"] = True
        return dict(early_stop=settings)

    def preflight(self, stages):
        """Reachability of the absolute arm targets (move/grasp/place/press) that precede the first base/torso
        stage, which depend on the current body pose only; relative targets depend on where earlier stages end.
        Rejects only targets outside ik_accept (the same pair preview and execute use), never post-contact
        sub-targets."""
        indices = []
        for i, stage in enumerate(stages):
            if stage["kind"] in ("base", "torso"):
                break
            if stage["kind"] in TARGET_KINDS and not (stage["kind"] == "move" and stage.get("orientation") in (None, "keep")):
                indices.append(i)
        if not indices:
            return None
        # _preview, not preview: preview() opens its own program_clearance(None) scope, which would reset the
        # threshold execute() set from the program's clearance field (features.clearance_evidence).
        subset, ignored = split_inapplicable([stages[i] for i in indices])
        check = self._preview(subset)
        if ignored:
            check = dict(check, ignored_fields=ignored)
        for row, i in zip(check["stages"], indices):
            row["index"] = i
            row["blocking"] = [c for c in row["checks"] if c["target"] not in POST_CONTACT_TARGETS and not c["reachable"]]
        return check

    def _backoff(self, stage, direction, distance=None):
        """The stage's automatic backoff (None when backoff_m is 0)."""
        distance = backoff_distance(stage) if distance is None else distance
        if distance <= 0:
            return None
        tol = tolerances(stage) or dict(position_m=ARM_TOL_M, rotation_rad=ARM_TOL_RAD)
        return self.ex.backoff(direction, distance, tol_m=tol["position_m"], tol_rad=tol.get("rotation_rad", ARM_TOL_RAD))

    def _run_macro(self, stage, profile=None, speed=None):
        """grasp/place/press with measured sub-step outcomes; stops (and backs off backoff_m) at the first real failure.
        ``profile`` (features.arm_carry_profile, place only): (effective params, mode) of arm_profile_settings.
        ``speed`` (robocasa.speed_control, speed_settings): every sub-step motion, the place probe included, runs at
        it; the automatic backoff keeps its own settings."""
        kind = stage["kind"]
        p0, R = self.ex.tcp()
        steps = expand(stage, R, p0, self.ex.mount())
        approach = _unit(stage.get("approach", [0, 0, -1]), "approach") if kind != "press" else -_unit(stage["normal"], "normal")
        params = effective_params(stage)
        sub, reason = [], None

        def backoff(direction):
            b = self._backoff(stage, direction)
            if b is not None:
                sub.append(dict(step="backoff", **b))
        for label, prim, kw in steps:
            start, start_R = self.ex.tcp()
            if label == "lift":
                kw = dict(kw, position=start + np.array([0, 0, params["lift_m"]]))
            if profile is not None and prim == "move":  # features.arm_carry_profile: via, preplace, lower
                kw = dict(kw, **carry_profile_kw(*profile, label))
            if speed is not None and prim == "move":  # robocasa.speed_control
                kw = speed_kw(kw, speed, stage)
            if prim == "move":  # robocasa.motion_early_stop
                kw = dict(kw, **self._early_stop_kw(stage, label, kw["position"], kw["rotation"], (start, start_R),
                                                    speed))
            if label == "release" and self.ex.holding() and not params["release_without_contact"]:
                lower = sub[-1] if sub and sub[-1]["step"] == "lower" else {}
                if lower.get("reason") != "stopped_by_resistance":
                    # No contact on the way down: probe for the support before letting go, never drop from the air.
                    if params["probe_m"] <= 0:
                        reason = "no_support_contact"
                        break
                    p, Rp = self.ex.tcp()
                    axis = np.array([0.0, 0.0, -1.0]) if params["probe_axis"] == "world_down" else approach
                    tol = tolerances(stage)
                    probe = self.ex.move(p + axis * params["probe_m"], Rp, **speed_kw(dict(
                        step_m=0.01, max_steps=ARM_MAX_STEPS["probe"], tol_m=tol["position_m"],
                        tol_rad=tol["rotation_rad"], expect_contact=True, narrowing_is_contact=True,
                        **dict(dict(stall_steps=ARM_STALL_WINDOWS["probe"]), **stall_override(stage))), speed, stage))
                    sub.append(dict(step="probe", probe_m=params["probe_m"], probe_axis=params["probe_axis"], **probe))
                    if probe.get("reason") in ("grip_lost", "target_unreachable"):
                        reason = "grip_lost" if probe["reason"] == "grip_lost" else "probe_target_unreachable"
                        break
                    if probe.get("reason") != "stopped_by_resistance":
                        reason = "no_support_contact"
                        break
            result = getattr(self.ex, prim)(**kw)
            if kind == "grasp" and label == "close":
                result = {k: v for k, v in result.items() if k != "armed_thresholds"}  # reported once on the stage
            sub.append(dict(step=label, **result))
            if result.get("reason") == "grip_lost":
                reason = "grip_lost"
                break
            if kind == "grasp" and label == "approach" and result.get("reason") == "stopped_by_resistance" \
                    and result.get("position_error_m", 0) > params["max_approach_shortfall_m"]:
                reason = "approach_blocked_short"
                backoff(approach)
                break
            if kind == "grasp" and label == "close" and result.get("empty_grasp"):
                reason = "empty_grasp"
                self.ex.gripper("open")
                backoff(approach)
                break
            if not result.get("ok", True) and not (kw.get("expect_contact") and result.get("reason") == "stopped_by_resistance"):
                reason = f'{label}_{result.get("reason") or "failed"}'
                if prim == "move" and result.get("reason") == "blocked_or_stalled":
                    backoff(np.asarray(kw["position"]) - start)
                break
        out = dict(ok=reason is None, reason=reason, steps=sub)
        out["transit"] = dict(mode=transit_mode(stage), via_m=[_r(kw["position"]) for label, _, kw in steps if label.startswith("via")])
        if kind == "grasp" and reason is None:
            out["grasp_width_m"] = round(self.ex.rerecord_grasp(), 4)  # settled under the lifted object's weight
        if kind == "grasp" and self.ex.armed_thresholds() is not None:
            out["armed_thresholds"] = self.ex.armed_thresholds()  # the grip guard in force when the stage ends
        if kind == "grasp":
            out["holding_likely"] = bool(reason is None and self.ex.holding())
            if reason is None and not out["holding_likely"]:
                out.update(ok=False, reason="lost_after_lift")
        return out

    def _sweep_kw(self, stage):
        tol = tolerances(stage)
        return dict(dict(stall_steps=ARM_STALL_WINDOWS["sweep"]), tol_m=tol["position_m"], tol_rad=tol["rotation_rad"],
                    **stall_override(stage))

    def _run_sweep(self, stage, speed=None):
        """arc/twist: compliant rotation in small steps; stops on resistance and reports the swept angle. ok when at
        least min_progress_fraction of the angle was swept. A twist above chunk_deg + TWIST_CHUNK_SLACK_DEG ratchets in
        chunk_deg turns (release, back off regrasp_backoff_m, unwind the wrist, regrasp with the same grip guard);
        with robocasa.motion_early_stop its result adds the ratchet receipt (_ratchet), the ratchet itself unchanged.
        ``speed`` (robocasa.speed_control, speed_settings): waypoints every sweep_step_deg, and every motion at it
        except the ratchet's backoff."""
        requested = float(stage["angle_deg"])
        params = effective_params(stage)
        fraction, kw = params["min_progress_fraction"], speed_kw(self._sweep_kw(stage), speed, stage)
        chunk_deg = params.get("chunk_deg", 0.0)
        if stage["kind"] == "twist" and chunk_deg > 0 and abs(requested) > chunk_deg + TWIST_CHUNK_SLACK_DEG:
            # robocasa.motion_early_stop: the planned chunks and their estimate (ratchet), reported on the row.
            ratchet = {"ratchet": self._ratchet(stage, speed)} if self.motion_early_stop is True else {}
            p0, R0 = self.ex.tcp()
            approach = R0[:, 2].copy()
            grip_target, guard = self.ex.grip_target, self.ex.guard_override
            total, rounds, last = 0.0, [], None
            single = dict(stage, chunk_deg=0)
            while abs(requested - total) > TWIST_DONE_DEG:
                chunk = math.copysign(min(chunk_deg, abs(requested - total)), requested)
                last = (self._run_sweep(dict(single, angle_deg=chunk)) if speed is None
                        else self._run_sweep(dict(single, angle_deg=chunk), speed))
                total += last["swept_deg"]
                rounds.append(last["swept_deg"])
                if not last["ok"] or abs(requested - total) <= TWIST_DONE_DEG:
                    break
                if self.carry_safety and getattr(self.ex, "pending_loss", None) is not None:
                    # robocasa.carry_safety: a loss decided in the turn's last hold ends the twist there, before the
                    # release; the stage runner settles and reports it.
                    last = dict(last, ok=False, reason="grip_lost")
                    break
                self.ex.gripper("open")
                if params["regrasp_backoff_m"] > 0:
                    self.ex.backoff(approach, params["regrasp_backoff_m"], tol_m=kw["tol_m"], tol_rad=kw["tol_rad"])
                p, R = self.ex.tcp()
                self.ex.move(p, rot_from_vec(R[:, 2] * math.radians(-chunk)) @ R,
                             **speed_kw(dict(tol_m=kw["tol_m"], tol_rad=kw["tol_rad"]), speed, stage))  # unwind
                _, R = self.ex.tcp()
                self.ex.move(p0, R, **speed_kw(dict(step_m=0.015, expect_contact=True, tol_m=kw["tol_m"],
                                                    tol_rad=kw["tol_rad"]), speed, stage))               # back on
                if self.ex.gripper("close", grip_target=grip_target, grip_guard=guard).get("empty_grasp"):
                    return dict(ok=False, reason="regrasp_empty", requested_deg=requested, swept_deg=round(total, 1),
                                rounds_deg=rounds, **ratchet)
            ok = total * requested > 0 and abs(total) >= fraction * abs(requested) and (last or {}).get("reason") != "grip_lost"
            return dict(ok=ok, reason=None if ok else (last or {}).get("reason") or "insufficient_sweep",
                        requested_deg=requested, swept_deg=round(total, 1), rounds_deg=rounds,
                        finger_opening_m=round(self.ex.gripper_width(), 4), **ratchet)
        p0, R0 = self.ex.tcp()
        axis = R0[:, 2] if stage["kind"] == "twist" else _unit(stage["axis_dir"], "axis_dir")
        last, worst = None, None
        for pk, Rk, _deg in sweep_poses(stage, p0, R0, *(() if speed is None else (speed["sweep_step_deg"],))):
            last = self.ex.move(pk, Rk, step_m=0.015, max_steps=ARM_MAX_STEPS["sweep"], expect_contact=True, **kw)
            measured = (last.get("path_clearance") or {}).get("min_clearance_m")
            if measured is not None and (worst is None or measured < worst["min_clearance_m"]):
                worst = last["path_clearance"]
            if not last["ok"] and last.get("reason") in ("stopped_by_resistance", "target_unreachable", "step_limit", "grip_lost"):
                break
        p, R = self.ex.tcp()
        swept = math.degrees(float(rotvec(R @ R0.T) @ axis))
        ok = swept * requested > 0 and abs(swept) >= fraction * abs(requested) and (last or {}).get("reason") != "grip_lost"
        out = dict(ok=ok, reason=None if ok else (last or {}).get("reason") or "insufficient_sweep",
                   requested_deg=requested, swept_deg=round(swept, 1), final_position_m=_r(p),
                   finger_opening_m=round(self.ex.gripper_width(), 4))
        if (last or {}).get("stall_guard"):
            out["stall_guard"] = last["stall_guard"]
        if worst is not None:  # features.clearance_evidence: the waypoint move with the smallest clearance
            out["path_clearance"] = worst
        if (last or {}).get("stall_evidence"):
            out["stall_evidence"] = last["stall_evidence"]
        return out

    def _run_base(self, stage):
        """Base stage: carry check (by default when an object grasp is armed), tuck per tuck_decision, then drive.
        robocasa.carry_safety: the carry gate comes first (_carry_gate), the carry check fails on a grip_shift by
        default, and from the tuck on the first grip_shift warning stops an object-carrying stage (the grip-shift stop:
        the tuck holds, the drive brakes; grip_slipping); weakened safety defaults are safety_overrides lines."""
        safety, lines = self.carry_safety, []
        gate = None
        if safety:
            refusal, gate = self._carry_gate(stage, lines)
            if refusal is not None:
                return refusal
        p, heading = self.ex.base_pose()
        xy, yaw = base_target(stage, p[:2], heading)
        turn = _wrap(yaw - heading) if yaw is not None else 0.0
        travel = float(np.linalg.norm(np.asarray(xy) - p[:2])) if xy is not None else 0.0
        closed = self.ex.gripper_cmd > 0
        carry_cfg = carry_settings(stage, self._object_grasp_armed(), safety)
        if safety:
            lines += self._carry_check_overrides(stage)
        carry = None
        if carry_cfg["enabled"]:
            carry = self.ex.carry_check(lift_m=carry_cfg["lift_m"], fail_on_grip_shift=carry_cfg["fail_on_grip_shift"])
            if carry.get("grip_slipping"):  # features.carry_grip_shift_stop fired during the check: never drive
                return self._safe_base(self._grasp_receipt(dict(ok=False, reason="grip_slipping", carry_check=carry)),
                                       gate, lines)
            if not carry.get("ok"):  # lost (or shifted with fail_on_grip_shift) while lifted and held: never drive
                return self._safe_base(self._grasp_receipt(dict(ok=False, reason="insecure_grasp_for_carry", carry_check=carry,
                            **({"grip_loss": grip_loss_kind(self.ex.grasp_handle)} if carry.get("grip_lost") else {}))),
                                       gate, lines)
        if safety and self._object_grasp_armed() and getattr(self.ex, "shift_stop", None) is None:
            # robocasa.carry_safety: from the tuck on, the first grip_shift warning stops the stage.
            self.ex.shift_stop = dict(after=_motion.CARRY_DRIVE_SHIFT_STOP_AFTER, start=len(self.ex.grip_shifts))
        cfg = tuck_settings(stage)
        holding = self.ex.holding() if self.step_economy else None  # robocasa.step_economy: tuck only while holding
        do_tuck, why = tuck_decision(cfg["enabled"], closed, self.ex.grasp_handle, turn, travel, holding)
        tuck_report = dict(cfg, applied=do_tuck)
        if not do_tuck:
            tuck_report["skipped"] = why
        else:
            tuck = self.ex.tuck(radius_m=cfg["radius_m"], raise_m=cfg["raise_m"])
            if tuck.get("reason") in ("grip_lost", "grip_slipping"):
                return self._safe_base(self._grasp_receipt(dict(tuck, tuck=tuck_report)), gate, lines)
            tuck_report.update({k: tuck[k] for k in ("ok", "reason", "skipped", "travelled_m", "raised_m") if tuck.get(k) is not None})
            if self.carry_receipts:  # R1: applied only when the arm actually moved in (not skipped, not failed in place)
                moved = max(float(tuck.get("travelled_m") or 0.0), float(tuck.get("raised_m") or 0.0)) > 0.0
                tuck_report["applied"] = tuck.get("skipped") is None and (bool(tuck.get("ok")) or moved)
                tuck_report.update({k: tuck[k] for k in ("raise_skipped", "max_z_m") if k in tuck})
        tol = tolerances(stage)
        g = stall_override(stage)
        result = self.ex.base_goal(xy=xy, yaw=yaw, tol_m=tol["position_m"], tol_rad=tol["yaw_rad"],
                                   **({"stall_steps": g["stall_steps"]} if "stall_steps" in g else {}),
                                   **({"stall_min_progress_m": g["stall_min_progress_m"]} if "stall_min_progress_m" in g else {}))
        if carry is not None:
            result["carry_check"] = carry
        result["tuck"] = tuck_report
        return self._safe_base(self._grasp_receipt(result), gate, lines)

    # ---- robocasa.carry_safety ----
    def _carry_gate(self, stage, lines):
        """Before a base stage moves anything while the jaws hold an 'object' grasp, read that grasp's history
        (MotionExecutor.carry_gate: a grip_shift warning since its close, a finger opening below
        CARRY_GATE_OPENING_RATIO x its reference width, the close's or the one a grasp stage's lift re-recorded, a loss
        report). Returns (refusal, gate): with a failed rule
        the stage fails insecure_grasp_for_carry with carry_gate before moving, unless the stage gives
        accept_insecure_grasp true, which drives anyway and adds a safety_overrides line to ``lines``."""
        if not (self.ex.holding() and self.ex.grip_target == "object"):
            return None, None
        gate = self.ex.carry_gate()
        if gate is None:
            # Something holds the closed fingers apart, but no close recorded a grasp (a move or line that opened the
            # gripper during its motion ended it, and the hold after the motion closed the fingers again): no guard is
            # armed and there is no history to read, so the gate fails it too.
            gate = dict(failed=["no_grasp_record"], finger_opening_m=round(self.ex.gripper_width(), 4))
        if not gate["failed"]:
            return None, None
        if not stage.get("accept_insecure_grasp"):
            return dict(ok=False, reason="insecure_grasp_for_carry", carry_gate=dict(gate, refused=True)), None
        lines.append(dict(field="accept_insecure_grasp", default=False, used=True,
                          effect=SAFETY_EFFECTS["accept_insecure_grasp"]))
        return None, dict(gate, refused=False, overridden_by="accept_insecure_grasp")

    def _carry_check_overrides(self, stage):
        """safety_overrides lines of a base stage that weakens the carry check of an armed object grasp."""
        if not self._object_grasp_armed():
            return []
        given = stage.get("carry_check") or {}
        if given.get("enabled") is False:
            return [dict(field="carry_check.enabled", default=True, used=False,
                         effect=SAFETY_EFFECTS["carry_check_enabled"])]
        if given.get("fail_on_grip_shift") is False:
            return [dict(field="carry_check.fail_on_grip_shift", default=True, used=False,
                         effect=SAFETY_EFFECTS["carry_check_fail_on_grip_shift"])]
        return []

    def _safe_base(self, result, gate, lines):
        """A base result under robocasa.carry_safety: the overridden carry gate, the grip-shift stop's measured state
        (grip_slipping) and the stage's safety_overrides lines; unchanged without the switch."""
        if not self.carry_safety:
            return result
        result = dict(result)
        if gate is not None:
            result["carry_gate"] = gate
        if "grip_slipping" not in result and getattr(self.ex, "shift_stop", None) is not None \
                and self.ex.shift_stop_due():  # the stop fired (also when the object then fell during its stop)
            result["grip_slipping"] = self.ex.slip_report()
        if lines:
            result["safety_overrides"] = list(result.get("safety_overrides") or []) + lines
        return result

    def _held_twist(self, stage):
        """A twist whose angle would ratchet (chunk_deg above 0 and |angle_deg| above chunk_deg +
        TWIST_CHUNK_SLACK_DEG) never opens the jaws on a held object: while the jaws hold an 'object' grasp at the
        stage start it turns in one continuous turn (chunk_deg 0) when the stage left chunk_deg at its default, and it
        is refused before it moves (reason RATCHET_REFUSED) when the stage asked for the ratchet. Returns (stage to
        run, refused, ratchet report or None)."""
        turn = held_twist_turn(stage)
        if turn is None or not (self.ex.holding() and self.ex.grip_target == "object"):
            return stage, False, None
        report = dict(applied=False, reason="object_held", chunk_deg=effective_params(stage)["chunk_deg"],
                      chunk_deg_given="chunk_deg" in stage, turn=turn, finger_opening_m=round(self.ex.gripper_width(), 4))
        return (dict(stage, chunk_deg=0) if turn == "continuous" else stage), turn == "refused", report

    def _decide_loss(self, result):
        """Settle the loss the guard decided during this stage (MotionExecutor.settle_loss) and report it: reason
        grip_lost or partial_loss (then <reason>_during_<kind>), grip_loss_check the evidence (with the re-armed
        thresholds after a partial loss) and reason_before_loss what else had stopped the stage first."""
        check = self.ex.settle_loss()
        partial = check["outcome"] == "partial_loss"
        if partial:
            check = dict(check, armed_thresholds=self.ex.armed_thresholds())
        out = dict(result, ok=False, reason="partial_loss" if partial else "grip_lost", grip_loss_check=check)
        if partial:
            out.pop("grip_loss", None)  # e.g. the carry check's report of the reading that decided it
        if result.get("reason") not in (None, "grip_lost", "grip_slipping", "partial_loss"):
            out["reason_before_loss"] = result["reason"]
        if "armed_thresholds" in out:
            thresholds = self.ex.armed_thresholds()
            if thresholds is None:
                del out["armed_thresholds"]
            else:
                out["armed_thresholds"] = thresholds
        if "holding_likely" in out:
            out["holding_likely"] = bool(self.ex.holding())
        return out

    def _settle_program_loss(self, out):
        """A loss decided in the program's final hold (robocasa.step_economy, counted in its last stage) is settled
        and reported on the last stage row; returns (rows, index of that row when it was ok before, else None)."""
        if getattr(self.ex, "pending_loss", None) is None or not out:
            return out, None
        row = dict(out[-1])
        check = self._settle_loss_check()
        reason = "partial_loss" if check["outcome"] == "partial_loss" else "grip_lost"
        was_ok = bool(row.get("ok"))
        if row.get("reason") is not None:
            row["reason_before_loss"] = row["reason"]
        row.update(ok=False, reason=f"{reason}_during_{row.get('kind')}", grip_loss_check=check,
                   finger_opening_m=round(self.ex.gripper_width(), 4))
        if reason == "grip_lost":
            row["grip_loss"] = grip_loss_kind(self.ex.grasp_handle)
        row.pop("grip", None)
        grip = self.ex.grip_report()
        if grip is not None:
            row["grip"] = grip
        return out[:-1] + [row], (row.get("index") if was_ok else None)

    def _settle_loss_check(self):
        """robocasa.carry_safety: settle the pending loss (MotionExecutor.settle_loss) where a program ends or a
        cancellation stopped it: its evidence, or, when the episode's native terminal (the stage stop reason) or a
        cancellation ('stopped_by_cancel') keeps the settle from running, the loss abandoned as undecided
        (MotionExecutor.abandon_loss)."""
        try:
            return self.ex.settle_loss()
        except NativeEpisodeOver:
            return self.ex.abandon_loss(self.episode_over_reason)
        except RuntimeError as error:
            if str(error) != "cancelled":
                raise
            return self.ex.abandon_loss("stopped_by_cancel")

    def _with_grip(self, result):
        """robocasa.carry_safety: a program result reports grip while the jaws hold something."""
        if not self.carry_safety:
            return result
        grip = self.ex.grip_report()
        return dict(result, grip=grip) if grip is not None else result

    def _arm_grip_shift_stop(self, stage):
        """features.carry_grip_shift_stop: arm the executor's stop for a base/move/move_relative/line stage that
        starts with an object grasp armed and on_grip_shift 'stop'. Returns the receipt parts: settings (effective
        values, also echoed in effective_params), grip_shift_stop {armed, not_armed} and safety_overrides lines."""
        out = dict(settings=None, grip_shift_stop=None, overrides=[])
        kind, grasped = stage["kind"], self._object_grasp_armed()
        if kind == "base" and grasped and (stage.get("carry_check") or {}).get("enabled") is False:
            out["overrides"].append(dict(field="carry_check.enabled", default=True, used=False,
                                         effect=SAFETY_EFFECTS["carry_check_enabled"]))
        if kind not in GRIP_SHIFT_STOP_KINDS:
            return out
        settings = out["settings"] = grip_shift_stop_settings(stage)
        stopping = settings["on_grip_shift"] == "stop"
        armed = grasped and stopping
        # The stop counts grip_shift warnings, which the armed grasp's shift_warn_m (grip_guard of its close) decides;
        # with shift_warn_m 0 no warning can ever be recorded, so the stop is reported as not armed.
        warn = (getattr(self.ex, "guard", None) or {}).get("shift_warn_m") if grasped else None
        armed = armed and warn != 0
        out["grip_shift_stop"] = dict(armed=armed)
        if not armed:
            out["grip_shift_stop"]["not_armed"] = ("no_object_grasp" if not grasped else "on_grip_shift_continue"
                                                   if not stopping else "grasp_shift_warn_m_zero")
        if warn is not None:
            out["grip_shift_stop"]["effective_shift_warn_m"] = round(float(warn), 4)
        if grasped and not stopping:
            out["overrides"].append(dict(field="on_grip_shift", default=ON_GRIP_SHIFT_DEFAULT, used="continue",
                                         effect=SAFETY_EFFECTS["on_grip_shift"]))
        if grasped and stopping and settings["grip_shift_stop_after"] > GRIP_SHIFT_STOP_AFTER:
            out["overrides"].append(dict(field="grip_shift_stop_after", default=GRIP_SHIFT_STOP_AFTER,
                                         used=settings["grip_shift_stop_after"],
                                         effect=SAFETY_EFFECTS["grip_shift_stop_after"]))
        if armed:
            self.ex.shift_stop = dict(after=settings["grip_shift_stop_after"], start=len(self.ex.grip_shifts))
        return out

    def _guard_overrides(self, stage, closes_before):
        """features.carry_grip_shift_stop: safety_overrides lines of a grasp/gripper close whose grip_guard weakens a
        default, compared with the guard as armed by this stage's close (MotionExecutor.last_close, never the width
        re-recorded after a lift or a grip_shift). drop_below_m below the default for the armed width (the default the
        grasp would have used under its other grip_guard values); with no grasp armed (empty close, no close in the
        stage) a drop_below_m below the lowest default any grasp gets (empty_below_m + the floor margin) is reported
        with default null and the reason. shift_warn_m 0 or above the default, drop_consecutive_steps above it."""
        guard = stage.get("grip_guard") or {}
        if not guard or not (stage["kind"] == "grasp" or (stage["kind"] == "gripper" and stage.get("command") == "close")):
            return []
        close = getattr(self.ex, "last_close", None) if getattr(self.ex, "close_count", 0) > closes_before else None
        target = close["grip_target"] if close else grip_target_of(stage)
        defaults = grip_guard_defaults(target)
        lines = []
        if guard.get("drop_below_m") is not None:
            used = float(guard["drop_below_m"])
            others = {k: v for k, v in guard.items() if k != "drop_below_m"}
            width = close["armed_width_m"] if close else None
            if width is not None:
                default = resolve_grip_guard(width, target, others, narrow_scaled=self.carry_safety)["drop_below_m"]
                if used < default - 1e-9:
                    lines.append(dict(field="grip_guard.drop_below_m", default=round(default, 4), used=round(used, 4),
                                      effect=SAFETY_EFFECTS["drop_below_m"]))
            else:
                empty = float(others.get("empty_below_m", defaults["empty_below_m"]))
                lowest = empty + GRIP_DROP_FLOOR_MARGIN_M
                if self.carry_safety and target != "fixture_handle":
                    # robocasa.carry_safety: a grasp just wider than empty_below_m gets half its width.
                    lowest = min(lowest, _motion.GRIP_DROP_FRACTION * empty)
                if used < lowest - 1e-9:
                    lines.append(dict(field="grip_guard.drop_below_m", default=None, used=round(used, 4),
                                      reason="no_grasp_armed" if close else "no_close_in_stage",
                                      lowest_default_m=round(lowest, 4), effect=SAFETY_EFFECTS["drop_below_m"]))
        warn = guard.get("shift_warn_m")
        if warn is not None and defaults["shift_warn_m"] > 0 and (warn == 0 or warn > defaults["shift_warn_m"] + 1e-9):
            lines.append(dict(field="grip_guard.shift_warn_m", default=defaults["shift_warn_m"], used=warn,
                              effect=SAFETY_EFFECTS["shift_warn_m_carry_safety" if self.carry_safety
                                                    else "shift_warn_m"]))
        steps = guard.get("drop_consecutive_steps")
        if steps is not None and steps > defaults["drop_consecutive_steps"]:
            lines.append(dict(field="grip_guard.drop_consecutive_steps", default=defaults["drop_consecutive_steps"],
                              used=steps, effect=SAFETY_EFFECTS["drop_consecutive_steps"]))
        empty = guard.get("empty_below_m")
        if self.carry_safety and empty is not None and empty > defaults["empty_below_m"] + 1e-9:
            # robocasa.carry_safety: a raised empty threshold can turn a held object into an empty close.
            lines.append(dict(field="grip_guard.empty_below_m", default=defaults["empty_below_m"], used=empty,
                              effect=SAFETY_EFFECTS["empty_below_m"]))
        return lines

    # ---- features.articulation_probe ----
    def _probe_axis(self, stage):
        """(stage with the last probe fit's axis filled in, effective_axis receipt) for an arc (hinge fit) or line (slide
        fit) with axis_from_probe; (None, receipt with available false) when the last probe gave no such fit."""
        fit, kind = getattr(self.ex, "probe_fit", None), stage["kind"]
        need = "hinge" if kind == "arc" else "slide"
        if fit is None or fit["kind"] != need:
            return None, dict(source=PROBE_KIND, available=False, required_fit_kind=need,
                              last_fit_kind=None if fit is None else fit["kind"])
        same = bool(fit["grasp_serial"] == getattr(self.ex, "grasp_serial", 0) and self._handle_grasp_armed())
        if kind == "arc":
            hinge = fit["hinge"]
            receipt = dict(source=PROBE_KIND, available=True, fit_kind="hinge", axis_point_m=hinge["axis_point_m"],
                           axis_dir=hinge["axis_dir"], radius_m=hinge["radius_m"], residual_m=hinge["residual_m"],
                           same_grasp=same)
            return dict(stage, axis_point_m=hinge["axis_point_m"], axis_dir=hinge["axis_dir"]), receipt
        slide = fit["slide"]
        receipt = dict(source=PROBE_KIND, available=True, fit_kind="slide", direction=slide["axis_dir"],
                       residual_m=slide["residual_m"], same_grasp=same)
        return dict(stage, direction=slide["axis_dir"]), receipt

    def _run_probe(self, stage):
        """probe_articulation: bounded compliant pushes of the held handle (orientation not commanded, so the wrist
        follows it), the freest direction followed for follow_m, a slide/hinge fit of the measured grip-site path, and
        a return along that path to the start pose. Proprioception only."""
        ex = self.ex
        ex.probe_fit = None  # every probe stage replaces the last fit; one that fits nothing leaves none
        if not self._handle_grasp_armed():
            return dict(ok=False, reason="probe_requires_fixture_handle_grasp",
                        gripper="closed" if ex.gripper_cmd > 0 else "open",
                        grip_target=ex.grip_target if ex.grasp_width is not None else None)
        cfg, tol = probe_settings(stage), tolerances(stage)["position_m"]
        kw = dict(step_m=cfg["lead_m"], tol_m=tol, max_steps=PROBE_MOTION_MAX_STEPS, expect_contact=True,
                  **dict(dict(stall_steps=ARM_STALL_WINDOWS["probe"]), **stall_override(stage)))
        p0, R0 = ex.tcp()
        serial = getattr(ex, "grasp_serial", 0)
        out = dict(start_position_m=_rv(p0), directions=[])

        def lost(result):
            return result.get("reason") == "grip_lost"

        def failed(result):
            p, _ = ex.tcp()
            return dict(out, ok=False, reason="grip_lost", final_position_m=_rv(p),
                        finger_opening_m=round(ex.gripper_width(), 4))
        for label, d in probe_directions(cfg, R0):
            push = ex.move(p0 + d * cfg["step_m"], None, **kw)
            p1, _ = ex.tcp()
            if lost(push):
                return failed(push)
            disp = p1 - p0
            along = float(disp @ d)
            out["directions"].append(dict(
                direction=label, direction_world=_rv(d), displacement_m=_rv(disp), along_m=round(along, 4),
                lateral_m=round(float(np.linalg.norm(disp - along * d)), 4),
                free=bool(along >= cfg["free_fraction"] * cfg["step_m"]), stopped_by=push.get("reason") or "arrived"))
            back = ex.move(p0, None, **kw)
            if lost(back):
                return failed(back)
        best = max(out["directions"], key=lambda row: row["along_m"]) if out["directions"] else None
        out["free_direction"] = None if best is None or not best["free"] else dict(
            direction=best["direction"], direction_world=best["direction_world"], along_m=best["along_m"])
        path, follow_stop = [], None
        if out["free_direction"] is not None and cfg["follow_m"] > 0:
            start, _ = ex.tcp()
            path, u, length = [start], np.asarray(best["direction_world"], float), 0.0
            while cfg["follow_m"] - length >= tol:  # a remainder under the motion tolerance cannot be resolved
                inc = min(cfg["follow_step_m"], cfg["follow_m"] - length)
                step = ex.move(path[-1] + u * inc, None, **kw)
                q, _ = ex.tcp()
                if lost(step):
                    return failed(step)
                delta = q - path[-1]
                dn = float(np.linalg.norm(delta))
                if dn < cfg["free_fraction"] * inc:
                    follow_stop = "blocked"
                    break
                path.append(q)
                length += dn
                u = delta / dn  # steer the next increment along the measured motion (the constraint's tangent)
            follow_stop = follow_stop or "follow_m_reached"
            _, R_end = ex.tcp()
            turn = rotvec(R_end @ R0.T)
            angle = float(np.linalg.norm(turn))
            out["grip_rotation"] = dict(angle_deg=round(math.degrees(angle), 2),
                                        axis_dir=_rv(turn / angle) if angle > 1e-6 else None)
            for q in reversed(path[:-1]):  # back along the measured path, so a hinge is not forced along a chord
                back = ex.move(q, None, **kw)
                if lost(back):
                    return failed(back)
        out["follow"] = dict(requested_m=cfg["follow_m"], points=len(path),
                             stopped_by=follow_stop or ("no_free_direction" if out["free_direction"] is None else "follow_m_zero"),
                             path_m=[_rv(q) for q in path])
        if len(path) >= 2:
            fit = fit_articulation(path, cfg["max_hinge_radius_m"])
        else:
            fit = dict(kind="none", reason="no_free_direction" if out["free_direction"] is None else "no_follow_path",
                       points=len(path), slide=None, hinge=None)
        ex.probe_fit = dict(kind=fit["kind"], slide=fit.get("slide"), hinge=fit.get("hinge"), grasp_serial=serial)
        out["fit"] = fit
        ret = ex.move(p0, R0, **dict(kw, tol_rad=ARM_TOL_RAD))
        if lost(ret):
            return failed(ret)
        p, R = ex.tcp()
        err = float(np.linalg.norm(p - p0))
        rot = float(np.linalg.norm(rotvec(R @ R0.T)))
        out["returned"] = dict(ok=bool(err <= tol), position_error_m=round(err, 4), rotation_error_rad=round(rot, 3))
        return dict(out, ok=out["returned"]["ok"], reason=None if out["returned"]["ok"] else "return_not_reached")

    def _grasp_receipt(self, result):
        """features.carry_receipts R3 on a base result: grip_shifts_since_grasp and narrowing_since_grasp_m."""
        return dict(result, **self.ex.grasp_receipt()) if self.carry_receipts else result

    def _run_arm_move(self, stage, profile=None, speed=None):
        """move/move_relative/line; ``profile`` (features.arm_carry_profile): (effective params, mode); ``speed``
        (robocasa.speed_control): speed_settings of the stage (its automatic backoff keeps its own settings)."""
        kind = stage["kind"]
        position, rotation = self._target(stage)
        gripper = {"open": -1.0, "close": 1.0}.get(stage.get("gripper"))
        start, start_R = self.ex.tcp()
        tol = tolerances(stage)
        result = self.ex.move(position, rotation, **speed_kw(dict(
            gripper=gripper, expect_contact=kind == "line", step_m=0.015 if kind == "line" else 0.03,
            tol_m=tol["position_m"], tol_rad=tol["rotation_rad"], **stall_override(stage),
            **(carry_profile_kw(*profile) if profile is not None else {}),
            **self._early_stop_kw(stage, kind, position, rotation, (start, start_R), speed)), speed, stage))
        if kind == "line" and result.get("reason") == "stopped_by_resistance":
            fraction = effective_params(stage)["min_progress_fraction"]
            result["ok"] = result["travelled_m"] >= fraction * float(stage["distance_m"])
        if result.get("reason") == "blocked_or_stalled":
            b = self._backoff(stage, np.asarray(position) - start)
            if b is not None:
                result["backoff"] = b
        return result

    def execute(self, stages, continue_on_failure=False, clearance=None):
        grip_shift_stop_fields(stages, self.grip_shift_stop)
        arm_carry_profile_fields(stages, self.arm_carry_profile)
        articulation_fields(stages, self.articulation_probe)
        speed_fields(stages, self.speed_control)
        carry_safety_fields(stages, self.carry_safety)
        stages, ignored = split_inapplicable(stages, self.articulation_probe)
        self._marks = []
        with self.program_clearance(clearance):
            result = self._with_stage_steps(self._execute(stages, continue_on_failure))
        return dict(result, ignored_fields=ignored) if ignored else result

    def _execute(self, stages, continue_on_failure=False):
        validate(stages, self.articulation_probe, self.motion_early_stop is True)
        check = self.preflight(stages)
        extra = {}
        if self.clearance is not None:  # features.clearance_evidence: evidence only, never part of 'blocking'
            extra["clearance_settings"] = self.clearance.settings()
            if check is not None:
                extra["preflight_clearance"] = [dict(index=row["index"], kind=row["kind"],
                                                     **({"clearance": row["clearance"]} if "clearance" in row else {}),
                                                     checks=[dict(target=c["target"], min_clearance_m=c.get("min_clearance_m"))
                                                             for c in row["checks"]])
                                                for row in check["stages"]]
        bad = next((r for r in check["stages"] if r["blocking"]), None) if check is not None else None
        if bad is not None:
            return self._with_grip(dict(
                status="failed", reason="preflight_target_unreachable", completed_stages=0, failed_stage=bad["index"],
                physics_advanced=False, ik_accept=check["ik_accept"],
                stages=[dict(index=bad["index"], kind=bad["kind"], ok=False, reason="target_unreachable",
                             checks=bad["checks"])], **extra))
        with self._owed_holds():
            result = self._run_stages(stages, continue_on_failure)
        return dict(result, **extra) if extra else result

    @contextmanager
    def _owed_holds(self):
        """robocasa.step_economy: while a program runs, its arm motions owe their post-motion holds instead of running
        them (MotionExecutor.defer_holds, paid by later steps without an arm command and by _final_hold); nothing stays
        owed after the program. Without the switch it does nothing."""
        if not self.step_economy:
            yield
            return
        self.ex.defer_holds, self.ex.pending_hold = True, 0
        try:
            yield
        finally:
            self.ex.defer_holds, self.ex.pending_hold = False, 0

    def _final_hold(self):
        """robocasa.step_economy: the hold the program still owes after its last arm motion (that motion's post-motion
        hold steps minus the control steps without an arm command taken since), run before the program's result is
        measured: {final_hold_steps} (with final_hold_interrupted, the stage stop reason ('episode_over', or 'stopped' under
        --episode-identity instruction_only) or 'stopped_by_cancel', when the episode ended or a cancellation arrived during it); {} without the switch. With robocasa.stage_step_receipts its steps
        count as post_motion_hold of the program's last stage."""
        if not self.step_economy:
            return {}
        owed = int(getattr(self.ex, "pending_hold", 0) or 0)
        self.ex.defer_holds, self.ex.pending_hold = False, 0
        done, interrupted = 0, None
        try:
            with _spending(self.ex, "post_motion_hold"):
                for _ in range(owed):
                    self.ex.hold(1)
                    done += 1
        except NativeEpisodeOver:
            # The worker's step wrapper ends the episode right after the step that ended it (the episode was still
            # running when the hold began: a stage that ends it stops the program before this hold).
            done += 1
            interrupted = self.episode_over_reason
        except RuntimeError as error:  # a cancellation is checked before a step: that step never ran
            if str(error) != "cancelled":
                raise
            interrupted = "stopped_by_cancel"
        return dict(final_hold_steps=done, **({} if interrupted is None else {"final_hold_interrupted": interrupted}))

    def _run_stages(self, stages, continue_on_failure):
        out, ok_all = [], True
        safety = self.carry_safety  # robocasa.carry_safety
        for i, stage in enumerate(stages):
            self._mark_stage(i)
            kind = stage["kind"]
            shifts = len(self.ex.grip_shifts)
            # features.carry_grip_shift_stop: settings, arming and weakened safety defaults of this stage.
            stop = self._arm_grip_shift_stop(stage) if self.grip_shift_stop else None
            # features.arm_carry_profile: (effective params, {mode, reason}) of an arm stage, from the stage-start grasp.
            profile = (arm_profile_settings(stage, self._object_grasp_armed())
                       if self.arm_carry_profile and kind in ARM_PROFILE_KINDS else None)
            # robocasa.speed_control: the stage's speed (effective_speed) for every arm motion it runs.
            speed = speed_settings(stage) if self.speed_control and kind in SPEED_KINDS else None
            more = () if profile is None and speed is None else (profile,) if speed is None else (profile, speed)
            closes = getattr(self.ex, "close_count", 0)
            releases = len(self.ex.handle_releases) if self.articulation_probe else None
            axis = None  # features.articulation_probe: effective_axis of an arc/line with axis_from_probe
            refused, ratchet = False, None  # robocasa.carry_safety: a twist on a held object
            try:
                if stage.get("axis_from_probe") is True and self.articulation_probe:
                    resolved, axis = self._probe_axis(stage)
                    stage = resolved if resolved is not None else stage
                if safety and kind == "twist":
                    stage, refused, ratchet = self._held_twist(stage)
                if axis is not None and not axis["available"]:
                    result = dict(ok=False, reason="probe_fit_unavailable")
                elif refused:
                    result = dict(ok=False, reason=RATCHET_REFUSED)
                elif kind == PROBE_KIND:
                    result = self._run_probe(stage)
                elif kind in MACRO_KINDS:
                    result = self._run_macro(stage, *more)
                elif kind in ("arc", "twist"):
                    result = self._run_sweep(stage) if speed is None else self._run_sweep(stage, speed)
                elif kind in ("move", "move_relative", "line"):
                    result = self._run_arm_move(stage, *more)
                elif kind == "gripper":
                    if stage["command"] == "close":
                        result = self.ex.gripper("close", grip_target=grip_target_of(stage), grip_guard=stage.get("grip_guard"))
                    else:
                        result = self.ex.gripper("open")
                elif kind == "torso":
                    result = self.ex.torso(float(stage["height_m"]), tol=tolerances(stage)["position_m"])
                elif kind == "wait":
                    with _spending(self.ex, "wait"):
                        self.ex.hold(int(stage.get("steps", WAIT_STEPS)))
                    result = dict(ok=True)
                elif kind == "base":
                    result = self._run_base(stage)
                else:
                    raise ValueError(f"unsupported_stage_kind:{kind}")
                if stop is not None and result.get("reason") == "grip_slipping":
                    result = dict(result, grip_slipping=self.ex.slip_report())
                    # features.arm_carry_profile (receipt honesty): fingers at/below the drop width after the stop's
                    # hold (GRIP_SLIP_HOLD_STEPS; the object may have left during it): the object is out, so the stage
                    # reports the drop (grip_loss) instead of a slip.
                    drop = self.ex.slip_stop_drop() if self.arm_carry_profile else None
                    if drop is not None:
                        result = dict(result, reason="grip_lost", drop_at_grip_shift_stop=drop)
                if safety and getattr(self.ex, "pending_loss", None) is not None:
                    # robocasa.carry_safety: the loss the guard decided in this stage, partial_loss or lost.
                    result = self._decide_loss(result)
            except NativeEpisodeOver:
                # The episode ended at its native terminal inside this stage (the worker's step wrapper): the stage
                # stops where the step that ended it left the robot, and no later stage runs.
                row = dict(index=i, kind=kind, ok=False, reason=self.episode_over_reason)
                if safety and getattr(self.ex, "pending_loss", None) is not None:
                    # robocasa.carry_safety: a loss the guard decided in this stage; no step can settle it now.
                    row["grip_loss_check"] = self.ex.abandon_loss(self.episode_over_reason)
                out.append(row)
                return dict(status="stopped", stages=out, completed_stages=i)
            except RuntimeError as error:
                if str(error) == "cancelled":
                    row = dict(index=i, kind=kind, ok=False, reason="stopped_by_cancel")
                    if safety and getattr(self.ex, "pending_loss", None) is not None:
                        # robocasa.carry_safety: a loss the guard decided before the cancellation is reported here,
                        # never on the next program's first stage.
                        row["grip_loss_check"] = self._settle_loss_check()
                    out.append(row)
                    return self._with_grip(dict(status="stopped", stages=out, completed_stages=i))
                raise
            except ValueError as error:
                # A stage argument that only fails when evaluated (e.g. a degenerate frame): this stage fails,
                # the program stops, and the episode keeps accepting actions.
                result = dict(ok=False, reason=f"invalid_stage_argument:{self.argument_error_text(error)}")
            finally:
                self.ex.shift_stop = None
            if result.get("reason") == "grip_lost":
                result = dict(result, ok=False, reason=f"grip_lost_during_{kind}",
                              grip_loss=grip_loss_kind(self.ex.grasp_handle), finger_opening_m=round(self.ex.gripper_width(), 4))
            elif result.get("reason") == "partial_loss":  # robocasa.carry_safety: still between the fingers
                result = dict(result, ok=False, reason=f"partial_loss_during_{kind}",
                              finger_opening_m=round(self.ex.gripper_width(), 4))
            if len(self.ex.grip_shifts) > shifts:  # non-fatal: the object narrowed in the jaws but is still held
                result = dict(result, grip_shift=self.ex.grip_shifts[shifts:])
            if axis is not None:
                result = dict(result, effective_axis=axis)
            if ratchet is not None:
                result = dict(result, ratchet=ratchet)
            if releases is not None and len(self.ex.handle_releases) > releases:
                result = dict(result, fixture_handle_release=[dict(row) for row in self.ex.handle_releases[releases:]])
            if stage.get("resolved_from_pixels"):
                result = dict(result, target_position_m=stage["position_m"])
                if "target_px_quality" in stage:
                    result = dict(result, target_px_quality=stage["target_px_quality"])
            tol, params = tolerances(stage), effective_params(stage)
            if tol is not None:
                result = dict(result, effective_tolerances=tol)
            if stop is not None:
                params = dict(params, **stop["settings"]) if stop["settings"] else params
                result = dict(result, **{k: stop[k] for k in ("grip_shift_stop",) if stop[k] is not None})
                overrides = stop["overrides"] + self._guard_overrides(stage, closes)
                if safety:  # the base stage's own carry-safety lines, each field once
                    named = {line["field"] for line in overrides}
                    overrides += [line for line in result.get("safety_overrides") or () if line["field"] not in named]
                if overrides:
                    result = dict(result, safety_overrides=overrides)
            elif safety:  # robocasa.carry_safety: the base stage's lines and a close's weakened grip guard
                overrides = list(result.get("safety_overrides") or ()) + self._guard_overrides(stage, closes)
                if overrides:
                    result = dict(result, safety_overrides=overrides)
            if profile is not None:  # features.arm_carry_profile
                params = dict(params, **profile[0])
                result = dict(result, effective_motion_profile=profile[1])
            if speed is not None:  # robocasa.speed_control
                result = dict(result, effective_speed=speed)
            if params:
                result = dict(result, effective_params=params)
            if safety:  # robocasa.carry_safety: the grasp as measured at the stage end
                grip = self.ex.grip_report()
                if grip is not None:
                    result = dict(result, grip=grip)
            out.append(dict(index=i, kind=kind, **result))
            if not result.get("ok", False):
                ok_all = False
                if not continue_on_failure:
                    final = self._final_hold()
                    if safety:
                        out, _ = self._settle_program_loss(out)
                    return self._with_grip(dict(status="failed", stages=out, completed_stages=i, failed_stage=i,
                                                **final))
        final = self._final_hold()
        failed_at = None
        if safety:
            out, failed_at = self._settle_program_loss(out)
        p, R = self.ex.tcp()
        result = dict(status="completed" if ok_all and failed_at is None else "failed", stages=out,
                      completed_stages=len(stages) if failed_at is None else failed_at,
                      tcp_position_m=_r(p), tcp_quaternion_xyzw=[round(v, 4) for v in mat_to_quat_xyzw(R)],
                      finger_opening_m=round(self.ex.gripper_width(), 4), **final)
        if failed_at is not None:
            result["failed_stage"] = failed_at
        return self._with_grip(result)
