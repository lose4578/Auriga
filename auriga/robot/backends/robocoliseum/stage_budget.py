"""Optional G2 step-budget disclosure (``robocoliseum.stage_budget``, default 'off').

What the formal CoRobot request carries: images, robot state, the instruction
prompt, optional segment *texts* and ``episode_done`` (Genie
``benchmark/policy/corobotpolicy.py:458-495``). It carries no native step
counter, no stage index and no step budget: segment texts are stripped of
checker and budget metadata (``benchmark/instruction_segments.py:8-21``) and the
live checker/budget snapshot is local-only (``corobotpolicy.py:176-183``).

What the policy can still state exactly:

- ``native_steps_used``: the rows the next sequential request confirmed. Each
  row is one ``PiEnv.step`` call, so it equals the native ``current_step``.
- The check cadence: ``PiEnv.step`` increments ``current_step`` to ``s`` and,
  when ``s != 1 and s % 30 == 0``, runs the checker tree *before* applying row
  ``s`` (``benchmark/envs/pi_env.py:1036-1041``). That check judges the state
  after ``s - 1`` rows.

Per-stage StepOut limits are not in the formal channel. The segment
``step_out`` values in ``instructions.json`` are not a substitute: they are
absent for every pick/spatial task and differ from the scored StepOut tree in
several G2 manip tasks. Mode ``official_step_limits`` therefore displays only
limits that the RoboColiseum runner extracted at launch from the selected
official problem (``auriga/apps/robocoliseum/stage_limits.py``); the policy
process never opens task or evaluator files. The current stage index and its
elapsed steps are evaluator state and are never reported.
"""
from __future__ import annotations

import json

from .check_wait import TASK_CHECK_INTERVAL_ROWS

MODES = ("off", "checks", "official_step_limits")
CHECK_PERIOD_STEPS = TASK_CHECK_INTERVAL_ROWS
MAX_STAGES = 64


def _stage(entry, depth):
    if type(entry) is int:
        if entry < 1:
            raise ValueError("stage_step_limit_must_be_positive")
        return entry
    if (isinstance(entry, dict) and set(entry) == {"limit_steps", "stages"} and depth < 4
            and type(entry["limit_steps"]) is int and entry["limit_steps"] >= 1
            and isinstance(entry["stages"], list) and entry["stages"]):
        return {"limit_steps": entry["limit_steps"], "stages": [_stage(item, depth + 1) for item in entry["stages"]]}
    raise ValueError("invalid_stage_step_limits_entry")


def parse_limits(text):
    """Validate the runner's canonical JSON; None stays None (not supplied)."""
    if text is None:
        return None
    try:
        value = json.loads(text)
    except ValueError as error:
        raise ValueError("stage_step_limits_not_json") from error
    if not isinstance(value, list) or not value or len(value) > MAX_STAGES:
        raise ValueError("stage_step_limits_requires_nonempty_list")
    limits = [_stage(item, 0) for item in value]
    if encode_limits(limits) != text:
        raise ValueError("stage_step_limits_not_canonical")
    return limits


def encode_limits(limits):
    return json.dumps(limits, separators=(",", ":"), sort_keys=True)


def snapshot(mode, limits, native_steps_used):
    """Model-visible block under action_budget.stage_budget; None when off.

    ``last_check_step``/``next_check_step`` are native step numbers. The check at
    step s fires while row s is applied and judges the state after s-1 rows.
    Unknown counts stay null.
    """
    if mode == "off":
        return None
    if mode not in MODES:
        raise ValueError("invalid_stage_budget_mode")
    used = native_steps_used if type(native_steps_used) is int and native_steps_used >= 0 else None
    result = dict(check_period_steps=CHECK_PERIOD_STEPS,
                  last_check_step=None if used is None or used < CHECK_PERIOD_STEPS
                  else used // CHECK_PERIOD_STEPS * CHECK_PERIOD_STEPS,
                  next_check_step=None if used is None else (used // CHECK_PERIOD_STEPS + 1) * CHECK_PERIOD_STEPS)
    if mode == "official_step_limits":
        result["stage_step_limits"] = json.loads(encode_limits(limits)) if limits is not None else None
        if limits is None:
            result["stage_step_limits_unavailable_reason"] = "not_supplied_by_runner"
    return result


def instructions(mode, profile="v3", stage_step_limits=None):
    """One developer-instruction paragraph; empty when off.

    ``profile='v4a'`` (``robocoliseum.w34_profile``): no ``stage_budget`` block is
    attached to any ``action_budget`` (the Workbench keeps the base Harness), so
    this paragraph states the cadence rule and, for ``official_step_limits``,
    the static limits (``stage_step_limits``, the runner's canonical JSON or
    None) once. The per-reply ``last_check_step``/``next_check_step`` follow
    from ``native_steps_used`` by the stated rule.
    """
    if mode == "off":
        return ""
    if profile == "v4a":
        return _instructions_v4a(mode, stage_step_limits)
    text = ("Native step budget (action_budget.stage_budget, in observations, receipts and the task budget line): "
            "native_steps_used counts official native steps (one per confirmed control row). The official task "
            "checker runs only while native step s is applied, for s a multiple of check_period_steps (30), and "
            "judges the state reached after s-1 rows; nothing is judged between checks. last_check_step and "
            "next_check_step are those step numbers relative to native_steps_used (null when unknown); "
            "reaching next_check_step takes next_check_step - native_steps_used more rows.")
    if mode == "official_step_limits":
        text += (" stage_step_limits lists each official stage's step limit in stage order; an entry "
                 "{limit_steps, stages} is a stage whose limit encloses sequential sub-stages with their own limits. "
                 "Stage 1 starts with the episode at step 0; each later stage starts at the check step at which the "
                 "previous stage was judged complete. That judgement and the current stage index are not sent to "
                 "the policy. A stage that started at check step T ends the whole episode, with its remaining "
                 "stages unscored, at the first check step T2 with T2 - T greater than its limit. When the limits "
                 "were not supplied, stage_step_limits is null and stage_step_limits_unavailable_reason says why "
                 "(not_supplied_by_runner); no limit is assumed.")
    return text


def _instructions_v4a(mode, stage_step_limits):
    if mode not in MODES:
        raise ValueError("invalid_stage_budget_mode")
    text = ("Native step budget: action_budget.native_steps_used counts official native steps (one per confirmed "
            "control row). The official task checker runs only while native step s is applied, for s a multiple of "
            f"{CHECK_PERIOD_STEPS}, and judges the state reached after s-1 rows; nothing is judged between checks. With n "
            f"steps used, the next check is step {CHECK_PERIOD_STEPS}*(floor(n/{CHECK_PERIOD_STEPS})+1).")
    if mode == "official_step_limits":
        limits = parse_limits(stage_step_limits)
        if limits is None:
            text += " The official stage step limits were not supplied by the runner; no limit is assumed."
        else:
            text += (f" Official stage step limits of this episode, in stage order: {encode_limits(limits)}; an entry "
                     "{limit_steps, stages} is a stage whose limit encloses sequential sub-stages with their own limits.")
        text += (" Stage 1 starts with the episode at step 0; each later stage starts at the check step at which the "
                 "previous stage was judged complete. That judgement and the current stage index are not sent to the "
                 "policy. A stage that started at check step T ends the whole episode, with its remaining stages "
                 "unscored, at the first check step T2 with T2 - T greater than its limit.")
    return text
