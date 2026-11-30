"""robocasa.preview_step_estimates: a data-fitted estimate of the native control steps a stage program spends.

``mode='preview'`` adds to every stage row ``estimated_native_steps`` (the expected control steps of the stage if every
motion reaches its target), ``estimated_native_steps_range`` (low and high from the fits' 10th and 90th residual
percentiles) and ``estimate_terms`` (the parts the estimate adds up), and the program totals. An estimate is never a
promise: it comes from the receipts of earlier runs, not from simulating this scene.

Source of every fitted constant (``n`` samples, ``p10``/``p90`` residual or ratio percentiles, ``fit`` what it was
fitted on): the robot_action receipts of the 2026-11-18 baseline run, 340 Target50 episodes of the parity condition
(5,526 execute calls). A motion's control steps are its receipt ``steps`` (without its post-motion hold) against its
measured straight travel ``travelled_m``, fitted by least squares over the motions that reached their target (``ok``);
the base drives over the base stages with a relative goal (``delta``) that reached it; an ok arc or twist and the tuck
and carry check from the remainder of the execute calls whose only unreported part they were (executed steps minus every
reported and exact part), a sweep per requested degree and a ratcheting twist's extra chunks by least squares over the
planned chunk count. The executor's own constants (motion.py) give the exact parts: holds, a gripper open, the base
calibration, wait. The fits come from the v1 executor in the privileged condition, at speed_scale 1 and without step
economy; a changed executor or condition needs a refit.

``n``, ``fit``, that source run and the model's name (MODEL) are provenance: contract_text, the model-visible text,
states each term's model, value and spread and leaves them out; docs/development/robocasa.md lists them per term.

Under the motion switches the estimate follows the executor's own counts and keeps the fits: robocasa.speed_control
prices an arm stage's holds at its effective_speed (post_motion_hold_steps per motion, per sweep_step_deg of a sweep),
robocasa.step_economy prices no hold of an arm motion (the program's last row adds the final hold the last one still
owes), the open by its skip and settle rule, the base calibration only for the first base stage after a drive
contradicted the constant base command map, and a base drive at the carry profile only while the jaws are predicted to
hold something. What a speed changes in the fitted motion steps themselves (joint-path spacing and settle, convergence)
is not in the estimate.

Not in an estimate: what a blocked or failed motion adds (its stall_guard window of control steps without progress,
then the automatic backoff, BACKOFF), the place support probe when lowering meets nothing, and the stages a failed
stage stops.

robocasa.motion_early_stop uses the same fits outside the preview: slow_progress_bound gives an executing arm motion its
estimate and the step count after which it is overdue (the slow-progress stop, motion.slow_progress_check), and
ratchet_chunk the steps an extra chunk of a ratcheting twist adds (the ratchet receipt of preview and execute rows).
"""
from __future__ import annotations

import math

from . import motion as _motion

MODEL = "robocasa-step-cost-v1"

# Arm and torso motions: steps = fixed + per_m x straight distance (m) between the motion's planned start and its
# target (torso: the height change), plus the post-motion hold. p10/p90: residual percentiles of the fit (steps).
MOTIONS = {
    "free_cartesian": dict(fixed=7.4, per_m=124.0, p10=-6.3, p90=13.0, n=3306,
                           fit="move, move_relative and the transit via, pregrasp, preplace, standoff, retreat and "
                               "withdraw motions on a straight path"),
    "free_joint": dict(fixed=45.0, per_m=184.0, p10=-39.3, p90=62.7, n=1417,
                       fit="the same motions on a joint path, a reorientation above "
                           f"{_motion.JOINT_PATH_MIN_TURN:g} rad"),
    "approach": dict(fixed=10.7, per_m=218.0, p10=-7.6, p90=18.9, n=881, fit="grasp approaches"),
    "lift": dict(fixed=0.2, per_m=202.0, p10=-3.0, p90=0.0, n=841, fit="grasp lifts"),
    "lower": dict(fixed=12.0, per_m=311.0, p10=-17.6, p90=23.0, n=164,
                  fit="place lowers, to the place point or the support contact"),
    "press": dict(fixed=18.6, per_m=333.0, p10=-4.8, p90=9.7, n=46, fit="press pushes, to the point or resistance"),
    "line": dict(fixed=30.7, per_m=226.0, p10=-25.7, p90=34.8, n=324, fit="line stages"),
    "torso": dict(fixed=12.2, per_m=47.0, p10=-2.2, p90=0.3, n=211, fit="torso stages, per metre of height change"),
}
# Base drives: steps = fixed + per_m x distance (m) + per_rad x |turn| (rad), never below the drive profile's travel
# time (distance / speed or |turn| / yaw rate of BASE_FREE / BASE_CARRY), plus the base hold.
BASE_DRIVES = {
    "base_free": dict(fixed=16.3, per_m=25.6, per_rad=13.9, p10=-4.3, p90=1.9, n=95, fit="gripper open",
                      profile=_motion.BASE_FREE),
    "base_carry": dict(fixed=24.8, per_m=64.4, per_rad=32.3, p10=-9.7, p90=11.5, n=59,
                       fit="gripper closed, the carry profile", profile=_motion.BASE_CARRY),
}
# Arc and twist stages: steps = per_deg x |angle_deg| (every 4-degree waypoint with its hold included); p10/p90 of the
# steps per degree.
SWEEP_FIT_STEP_DEG = 4.0      # deg between the fitted runs' sweep waypoints (stages.SWEEP_STEP_DEG at speed_scale 1)
SWEEPS = {
    "arc": dict(per_deg=3.4, p10=1.7, p90=6.2, n=119, fit="arc stages"),
    "twist": dict(per_deg=1.5, p10=1.3, p90=4.5, n=31, fit="twists that turn in one go"),
}
# A twist above chunk_deg + TWIST_CHUNK_SLACK_DEG ratchets: each extra chunk adds the release, the backoff, the unwind,
# the move back and the regrasp, fixed + per_chunk_deg x chunk_deg (p10/p90: residual per extra chunk).
TWIST_RATCHET = dict(fixed=106.6, per_chunk_deg=1.09, p10=-19.1, p90=35.6, n=13, fit="ratcheting twists")
# Gripper closes: steps until the opening settles (at least GRIP_MIN_CLOSE_STEPS, at most GRIP_CLOSE_MAX_STEPS).
CLOSES = {
    "grasp_close": dict(median=13, p10=10, p90=18, n=976, fit="the close of a grasp"),
    "gripper_close": dict(median=18, p10=12, p90=18, n=314, fit="a gripper stage's close"),
    "press_close": dict(median=5, p10=5, p90=18, n=66, fit="the close before a press, nothing held"),
}
# Side actions of a base stage, per occurrence.
SIDE_ACTIONS = {
    "tuck": dict(median=71.5, p10=24, p90=138, n=76, fit="the raise and pull-in before a drive"),
    "carry_check": dict(median=18, p10=10, p90=21.5, n=106, fit="the lift and hold before a drive with a grasp"),
}
# What a blocked motion adds after its stall window: the automatic backoff (not in any estimate).
BACKOFF = dict(median=13, p10=9, p90=20, n=1479, fit="backoffs after a blocked motion or a failed grasp/place/press")


def _round(value):
    return int(math.floor(value + 0.5))


def _term(term, model, steps, low, high, **geometry):
    """One priced part: estimated control steps (int) with its low/high (floats, summed before rounding)."""
    return dict(term=term, **({"model": model} if model else {}), **geometry, steps=_round(max(steps, 0.0)),
                low=max(low, 0.0), high=max(high, 0.0))


def motion_fit(model, distance_m):
    """(fitted, p10, p90) control steps of an arm or torso motion of MOTIONS[model] over ``distance_m`` (m of straight
    distance; the torso: of height change), without its hold."""
    fit = MOTIONS[model]
    base = max(fit["fixed"] + fit["per_m"] * float(distance_m), 0.0)
    return base, max(base + fit["p10"], 0.0), base + fit["p90"]


def motion(term, model, distance_m, hold=_motion.POST_MOTION_HOLD_STEPS):
    """An arm motion (or the torso: distance_m is the height change) of MOTIONS[model] with its hold."""
    base, low, high = motion_fit(model, distance_m)
    key = "height_change_m" if model == "torso" else "distance_m"
    return _term(term, model, base + hold, low + hold, high + hold, **{key: round(float(distance_m), 3)})


def slow_progress_bound(model, distance_m, factor=1.0, p90_factor=None, min_overdue_steps=None):
    """robocasa.motion_early_stop: the slow-progress settings of one arm motion of MOTIONS[model] whose straight distance
    from its measured start to its target is ``distance_m`` (m): {model, estimated_steps, overdue_after_steps}.
    estimated_steps is E, the fit without the hold (the preview term's motion steps, rounded); the motion is overdue
    after B = ceil(max(SLOW_PROGRESS_P90_FACTOR x (E + p90), E + SLOW_PROGRESS_MIN_OVERDUE_STEPS) x max(1, factor))
    control steps, ``factor`` the stage's stall_window_factor (1 / speed_scale; 1 without robocasa.speed_control). A
    slower stage (factor above 1) waits longer; a faster one keeps the bound of speed_scale 1, where the fits and the two
    constants were calibrated: a speed setting changes a motion's convergence fraction, hold and joint-path waypoints,
    not its Cartesian lead per control step (step_m) or the controller's increments, so a faster stage's motions are not
    shorter in proportion. ``p90_factor`` and ``min_overdue_steps`` replace the two constants
    (scripts/robocasa_early_stop_eval.py only)."""
    p90_factor = _motion.SLOW_PROGRESS_P90_FACTOR if p90_factor is None else float(p90_factor)
    overdue = _motion.SLOW_PROGRESS_MIN_OVERDUE_STEPS if min_overdue_steps is None else float(min_overdue_steps)
    estimate, _low, high = motion_fit(model, distance_m)
    bound = max(p90_factor * high, estimate + overdue)
    return dict(model=model, estimated_steps=_round(estimate),
                overdue_after_steps=int(math.ceil(round(bound * max(1.0, float(factor)), 9))))


def ratchet_chunk(chunk_deg):
    """(fitted, p10, p90) control steps one extra chunk of a ratcheting twist adds (the release, backoff, unwind, move
    back and regrasp after a turn): TWIST_RATCHET fixed + per_chunk_deg x ``chunk_deg`` (deg) and its spread."""
    per = TWIST_RATCHET["fixed"] + TWIST_RATCHET["per_chunk_deg"] * float(chunk_deg)
    return per, per + TWIST_RATCHET["p10"], per + TWIST_RATCHET["p90"]


def exact(term, steps):
    """A part whose step count is the executor's own constant (holds, a gripper open, the calibration, wait)."""
    return _term(term, None, steps, steps, steps)


def gripper_open(term="open", economy=False, fingers_open=False):
    """A gripper open: GRIP_OPEN_STEPS. With robocasa.step_economy the executor's rule: a gripper predicted commanded
    open with its fingers at least GRIP_OPEN_SKIP_MIN_M apart skips the open (model open_skip: 0 steps, up to
    GRIP_OPEN_STEPS when the prediction fails), any other open ends once the fingers settle (model open_settle: priced
    at its cap GRIP_OPEN_STEPS, at least GRIP_MIN_OPEN_STEPS; settle-ended opens are not fitted)."""
    if not economy:
        return exact(term, _motion.GRIP_OPEN_STEPS)
    if fingers_open:
        return _term(term, "open_skip", 0, 0, _motion.GRIP_OPEN_STEPS)
    return _term(term, "open_settle", _motion.GRIP_OPEN_STEPS, _motion.GRIP_MIN_OPEN_STEPS, _motion.GRIP_OPEN_STEPS)


def gripper_close(term, model):
    close = CLOSES[model]
    low, high = (max(close[key], _motion.GRIP_MIN_CLOSE_STEPS) for key in ("p10", "p90"))
    return _term(term, model, close["median"], low, min(high, _motion.GRIP_CLOSE_MAX_STEPS))


def side_action(term):
    side = SIDE_ACTIONS[term]
    return _term(term, term, side["median"], side["p10"], side["p90"])


def sweep(term, model, angle_deg, chunks=1, chunk_deg=0.0, hold_per_deg=None):
    """An arc or twist of |angle_deg|; a twist in ``chunks`` > 1 chunks of ``chunk_deg`` adds TWIST_RATCHET per extra
    chunk. ``hold_per_deg`` (the motion switches: the stage's hold steps per degree of its waypoint spacing, 0 with
    step economy) replaces the fit's own waypoint holds, POST_MOTION_HOLD_STEPS per SWEEP_FIT_STEP_DEG; None keeps
    them."""
    fit = SWEEPS[model]
    angle = abs(float(angle_deg))
    shift = 0.0 if hold_per_deg is None else float(hold_per_deg) - _motion.POST_MOTION_HOLD_STEPS / SWEEP_FIT_STEP_DEG
    steps, low, high = ((fit[key] + shift) * angle for key in ("per_deg", "p10", "p90"))
    if chunks <= 1:
        return _term(term, model, steps, low, high, angle_deg=round(angle, 1))
    per, per_low, per_high = ratchet_chunk(chunk_deg)
    extra = chunks - 1
    return _term(term, "twist_ratchet", steps + extra * per, low + extra * per_low, high + extra * per_high,
                 angle_deg=round(angle, 1), chunks=int(chunks), chunk_deg=round(float(chunk_deg), 1))


def base_drive(carry, distance_m, turn_rad):
    """A base drive with its hold; the profile's travel time is the floor of every value. ``carry``: the drive runs
    the carry profile (the gripper commanded closed; with robocasa.step_economy the jaws holding something)."""
    model = "base_carry" if carry else "base_free"
    fit = BASE_DRIVES[model]
    profile = fit["profile"]
    distance, turn = float(distance_m), abs(float(turn_rad))
    floor = max(distance / profile["speed"], turn / profile["yaw_rate"]) * _motion.CONTROL_HZ
    base = fit["fixed"] + fit["per_m"] * distance + fit["per_rad"] * turn
    hold = _motion.BASE_HOLD_STEPS
    return _term("drive", model, max(base, floor) + hold, max(base + fit["p10"], floor) + hold,
                 max(base + fit["p90"], floor) + hold, distance_m=round(distance, 3), turn_rad=round(turn, 3))


def stage_estimate(terms):
    """The preview row fields of one stage from its priced parts; None (no cost model for the stage) without parts."""
    if terms is None:
        return dict(estimated_native_steps=None, estimate_terms=None)
    steps = sum(term["steps"] for term in terms)
    low = int(math.floor(sum(term["low"] for term in terms) + 1e-9))
    high = int(math.ceil(sum(term["high"] for term in terms) - 1e-9))
    return dict(estimated_native_steps=steps, estimated_native_steps_range=[min(low, steps), max(high, steps)],
                estimate_terms=[{key: value for key, value in term.items() if key not in ("low", "high")}
                                for term in terms])


def program_estimate(rows):
    """The program totals of the preview rows: the sums of the stage estimates and of their ranges; None when a stage
    has no estimate."""
    values = [row.get("estimated_native_steps") for row in rows]
    if not values or any(value is None for value in values):
        return dict(estimated_native_steps=None)
    return dict(estimated_native_steps=sum(values),
                estimated_native_steps_range=[sum(row["estimated_native_steps_range"][0] for row in rows),
                                              sum(row["estimated_native_steps_range"][1] for row in rows)])


def contract_text(speed_control=False, step_economy=False):
    """The cost model as the robot_action contract states it: every term with its model, unit, value and spread
    (p10/p90), which part each model prices, and how the estimate follows robocasa.speed_control and
    robocasa.step_economy when the run has them on. The provenance (n, fit, the source run, MODEL) stays out."""
    def number(value):
        return f"{value:+g}" if value < 0 else f"{value:g}"

    def spread(fit):
        return f"p10 {number(fit['p10'])}, p90 {number(fit['p90'])}"
    motions = "; ".join(f"{name} {fit['fixed']:g} + {fit['per_m']:g}/m ({spread(fit)})" for name, fit in MOTIONS.items())
    drives = "; ".join(f"{name} {fit['fixed']:g} + {fit['per_m']:g}/m + {fit['per_rad']:g}/rad ({spread(fit)})"
                       for name, fit in BASE_DRIVES.items())
    sweeps = "; ".join(f"{name} {fit['per_deg']:g} ({spread(fit)})" for name, fit in SWEEPS.items())
    ratchet = TWIST_RATCHET
    medians = "; ".join(f"{name} {fit['median']:g} ({spread(fit)})" for name, fit in {**CLOSES, **SIDE_ACTIONS}.items())
    return (f"Step estimates (control steps, {_motion.CONTROL_HZ} per second) are fitted values that assume every "
            "motion reaches its target: estimates, never promises. Each term has a fitted value and a spread (p10/p90: "
            "the 10th/90th percentile of the fit's residual), which gives estimated_native_steps_range. Arm and torso "
            "motions, fixed + per metre of straight distance from where the previous motion ends (torso: of height "
            f"change), plus a {_motion.POST_MOTION_HOLD_STEPS}-step hold; a grasp's approach and lift, a place's lower, "
            "a press's push, a line stage and the torso have their own model, and any other arm motion is free_joint on "
            f"a joint path (a reorientation above {_motion.JOINT_PATH_MIN_TURN:g} rad), else free_cartesian: "
            f"{motions}. Base drives (base_carry on the carry profile, else base_free), fixed + per metre + per rad of "
            f"turn, plus a {_motion.BASE_HOLD_STEPS}-step hold, never below the drive profile's travel time: {drives}. "
            f"Sweeps per requested degree: {sweeps}; a ratcheting twist adds per extra chunk {ratchet['fixed']:g} + "
            f"{ratchet['per_chunk_deg']:g} x chunk_deg ({spread(ratchet)}). Medians per occurrence: {medians}. Exact "
            "executor counts: "
            + (f"gripper open {_motion.GRIP_OPEN_STEPS}, " if not step_economy else "")
            + f"the re-record hold after a grasp's lift {_motion.REGRASP_HOLD_STEPS}, "
            + (f"the first base stage's calibration {_motion.BASE_CALIBRATION_STEPS}, " if not step_economy else "")
            + "wait its steps." + (speed_text() if speed_control else "") + (economy_text() if step_economy else "")
            + " Not included: a blocked motion's stall_guard window and its backoff (median "
            f"{BACKOFF['median']:g}, {spread(BACKOFF)}), the place support probe, and the stages after a failed stage.")


def speed_text():
    """robocasa.speed_control: what a stage's speed setting changes in its estimate."""
    return (" The fits are at speed_scale 1: a stage's speed setting changes only its holds in the estimate (each arm "
            "motion's hold is the stage's effective_speed.post_motion_hold_steps, an arc or twist has that many per "
            "effective_speed.sweep_step_deg), not the fitted steps of its motions.")


def economy_text():
    """robocasa.step_economy: how the estimate follows the executor's step savings."""
    m = _motion
    return (" With step economy the estimate follows the executor's savings: arm motions price no hold of their own (a "
            f"sweep's fit drops its {m.POST_MOTION_HOLD_STEPS / SWEEP_FIT_STEP_DEG:g} hold steps per degree) and the "
            "program's last row adds final_hold, the hold its last arm motion still owes after the later parts without "
            "an arm command; an open of a gripper predicted commanded open with its fingers at least "
            f"{m.GRIP_OPEN_SKIP_MIN_M:g} m apart is priced 0 (model open_skip, range 0 to {m.GRIP_OPEN_STEPS}) and any "
            f"other open at its cap {m.GRIP_OPEN_STEPS} (model open_settle, range {m.GRIP_MIN_OPEN_STEPS} to "
            f"{m.GRIP_OPEN_STEPS}; settle-ended opens are not fitted); the base calibration ({m.BASE_CALIBRATION_STEPS}) "
            "is priced only for the first base stage after a drive contradicted the constant base command map; a base "
            "drive is priced base_carry only while the jaws are predicted to hold something.")
