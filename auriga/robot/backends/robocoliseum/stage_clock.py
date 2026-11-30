"""Model-asserted stage clock (``robocoliseum.stage_clock``, default off; Season II round 2).

The CoRobot request carries no stage index and no stage start (``stage_budget.py``), and this module
never infers either from evaluator state. Instead the model asserts a stage change with the
``stage_mark`` tool, naming the stage that is now running and the last observation taken *before*
the event that completed the previous stage (for a PickUp stage: the observation before the lift).
``action_budget.stage_clock`` then counts the marked stage's steps, checks and dispatches.

Why the clock is conservative (``assumed_stage_start_step``): a stage starts at the check step T at
which the previous stage was judged complete (``common_actions.py`` ActionList, a multiple of 30). A
basis observation taken before the completing event has ``native_steps_used`` u <= T, so starting the
count at u already overstates the elapsed steps. A mark placed after the event (u > T) would understate
them, so the clock also subtracts one check period: the assumed start is ``30*floor(u/30) - 30``
(never below 0). StepOut ends the episode at the first check step T2 with T2 - T > limit, so the last
check that still belongs to the stage is ``last_check_step = start + 30*floor(limit/30)``. Stage 1
starts with the episode at step 0 and needs no mark (and no margin). ``stage_index=1`` clears an earlier
mark (a mark made too early, e.g. the object slipped after a premature stage-2 mark): the clock returns to
the episode start, which is the only correct stage-1 clock, and the basis observation is not used.

``dispatches_in_stage`` / ``keepalive_dispatches_in_stage`` count replies that carried actions (and the
idle keepalive holds among them) since the basis observation, from the Bridge counters
(``Bridge.dispatches``/``Bridge.keepalive_rows``; a keepalive hold is one row and one dispatch).
Genie counts a stage's dispatches inside its own window, so a basis before the stage start can only
overcount.
"""
from __future__ import annotations

from .dispatch_score import baseline
from .stage_budget import CHECK_PERIOD_STEPS, parse_limits

MARGIN_STEPS = CHECK_PERIOD_STEPS
SOURCE_MARK = "model_asserted_stage_mark"
SOURCE_START = "episode_start"


def stage_limits(stage_step_limits):
    """Top-level stage limits (an enclosing ``{limit_steps, stages}`` entry counts as one stage), or None."""
    limits = parse_limits(stage_step_limits)
    if limits is None:
        return None
    return [entry if type(entry) is int else entry["limit_steps"] for entry in limits]


def assumed_start(stage_index, basis_steps):
    if stage_index == 1:
        return 0
    return max(0, basis_steps // CHECK_PERIOD_STEPS * CHECK_PERIOD_STEPS - MARGIN_STEPS)


def make_mark(stage_index, basis_observation_id, basis_steps, basis_counters):
    """The stored mark; ``basis_counters`` are the dispatch totals recorded with the basis observation."""
    counters = basis_counters or {}
    return dict(stage_index=stage_index, basis_observation_id=basis_observation_id, basis_native_steps=basis_steps,
                basis_dispatches=counters.get("dispatches_total"),
                basis_keepalive_dispatches=counters.get("keepalive_dispatches_total"))


def validate_mark(limits, stage_index, basis_steps, used):
    """``stage_index=1`` is a reset to the episode start and needs no basis step count."""
    if type(stage_index) is not int or stage_index < 1:
        raise ValueError("stage_mark_stage_index_must_be_at_least_1")
    if stage_index == 1:
        return
    if limits is not None and stage_index > len(limits):
        raise ValueError(f"stage_mark_stage_index_exceeds_stage_count_{len(limits)}")
    if type(basis_steps) is not int or basis_steps < 0:
        raise ValueError("stage_mark_basis_native_steps_unknown")
    if type(used) is int and basis_steps > used:
        raise ValueError("stage_mark_basis_after_current_step")


def snapshot(limits, mark, used, counters):
    """``action_budget.stage_clock``. ``limits`` from :func:`stage_limits`; ``mark`` from :func:`make_mark` or
    None (stage 1 from the episode start); ``used`` is ``native_steps_used`` (None when unknown);
    ``counters`` is ``{'dispatches': int, 'keepalive_dispatches': int}`` or None."""
    stage = mark["stage_index"] if mark else 1
    basis_steps = mark["basis_native_steps"] if mark else 0
    start = assumed_start(stage, basis_steps)
    limit = limits[stage-1] if limits is not None and stage <= len(limits) else None
    last = start + limit // CHECK_PERIOD_STEPS * CHECK_PERIOD_STEPS if limit is not None else None
    known = type(used) is int and used >= 0
    result = dict(source=SOURCE_MARK if mark else SOURCE_START, marked_stage=stage,
                  stage_count=len(limits) if limits is not None else None,
                  basis_observation_id=mark["basis_observation_id"] if mark else None,
                  marked_start_native_step=basis_steps, assumed_stage_start_step=start,
                  limit_steps=limit, last_check_step=last,
                  steps_elapsed=max(0, used - start) if known else None,
                  steps_left=max(0, last - used) if known and last is not None else None,
                  checks_left=(max(0, last // CHECK_PERIOD_STEPS - used // CHECK_PERIOD_STEPS)
                               if known and last is not None else None),
                  dispatch_baseline=baseline(limit) if limit is not None else None)
    if counters is not None:
        result["dispatches_total"] = counters["dispatches"]
        result["keepalive_dispatches_total"] = counters["keepalive_dispatches"]
        first, first_keepalive = ((mark.get("basis_dispatches"), mark.get("basis_keepalive_dispatches"))
                                  if mark else (0, 0))
        result["dispatches_in_stage"] = (counters["dispatches"] - first) if first is not None else None
        result["keepalive_dispatches_in_stage"] = ((counters["keepalive_dispatches"] - first_keepalive)
                                                   if first_keepalive is not None else None)
    return result


def tool_definition(stage_step_limits):
    limits = stage_limits(stage_step_limits)
    index = dict(type="integer", minimum=1, description=(
        "Index (1-based, in official stage order) of the stage that is running now, after the previous stage was "
        "completed. Stage 1 needs no mark; stage_index=1 undoes an earlier mark and returns the clock to the "
        "episode start (use it when a mark was too early and stage 1 is in fact still running)."))
    if limits is not None:
        index["maximum"] = max(1, len(limits))
    return dict(type="function", name="stage_mark", description=(
        "Assert that an official stage has started, so action_budget.stage_clock counts its steps, checks and "
        "dispatches. Moves nothing and spends no native step or dispatch. The simulator does not report stages: this "
        "is your own judgement from fresh evidence. Mark again to correct a wrong mark; stage_index=1 clears the mark "
        "(the basis observation is then not used)."),
        inputSchema=dict(type="object", additionalProperties=False, required=["stage_index", "basis_observation_id"],
                         properties=dict(stage_index=index, basis_observation_id=dict(type="string", description=(
                             "The last observation taken before the event that completed the previous stage (for a "
                             "pick-up stage, the observation before the lift began, not one after it)."))))
    )


def instructions(stage_step_limits):
    limits = stage_limits(stage_step_limits)
    text = ("Stage clock (action_budget.stage_clock): the simulator does not say which official stage is running. "
            "When fresh evidence shows that a stage has been completed, call stage_mark with the index of the stage "
            "now running and basis_observation_id = the last observation taken before the completing event (for a "
            "pick-up stage, the observation before the lift began). Stage 1 needs no mark; if a mark was too early (stage "
            "1 is still running), call stage_mark with stage_index=1 to return the clock to the episode start. The clock is your own "
            "assertion and is deliberately conservative: it assumes the stage started at assumed_stage_start_step, "
            f"one check ({CHECK_PERIOD_STEPS} steps) before the check step at or below the basis observation's "
            "native_steps_used, and last_check_step is the last check that still belongs to the stage under that "
            "assumption; steps_left and checks_left count down to it. The evaluator's real start may be later (more "
            "time left), but a mark placed after the event makes the real start earlier than assumed. A requirement "
            "that needs more consecutive checks than checks_left cannot be met in this stage. dispatches_in_stage and "
            "keepalive_dispatches_in_stage count policy dispatches since the basis observation, against "
            "dispatch_baseline.")
    if limits is None:
        text += " The official stage limits were not supplied, so limit-dependent fields are null."
    return text
