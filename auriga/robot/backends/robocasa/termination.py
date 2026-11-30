"""When a RoboCasa365 episode ends in the worker: the success check, the first-success latch and the step limit.

The worker's only stepping call (``env.step``, wrapped by ``RoboCasaAdapter._count_steps``) applies the run's
``robocasa.success_check`` and ``robocasa.horizon`` (worker flags ``--success-check`` and ``--horizon``):

* ``action_end`` (the v1 condition): steps are counted only; the native terminal and the evaluation read RPent's
  success check when they are built (``environment.episode_terminal``), so once per stage program.
* ``every_step``: right after each ``env.step``, exactly one ``env._check_success()`` (the order of the official
  RoboCasa gym wrapper, whose ``info["success"]`` is read after ``env.step``), and no read anywhere else. The first
  True is latched (``first_success_step``) and ends the episode right after that step: the wrapper raises
  ``NativeEpisodeOver('native_success')``, which the stage runner reports as a stopped stage.
* ``horizon='official'``: the episode ends after exactly H ``env.step`` calls (``NativeEpisodeOver('native_step_limit')``),
  H = ``robocasa.utils.dataset_registry_utils.get_task_horizon(task)`` cross-checked against ``horizons.json`` (the
  registry of RoboCasa 1.0.1, pinned); a success at step H wins. ``none``: no limit (RoboCasa runs with ignore_done).

Once the episode is over every further ``env.step`` is refused before stepping, and the worker answers every execute,
observe and query with a refusal code (``EPISODE_OVER_REFUSAL``; ``NEUTRAL_REFUSAL`` under ``--episode-identity
instruction_only``) from which the host processes the ended terminal of the verdict record. Importing this module
starts nothing.
"""
from __future__ import annotations

import json
from pathlib import Path

NATIVE_SUCCESS = "native_success"
NATIVE_STEP_LIMIT = "native_step_limit"
SUCCESS_CHECKS = ("action_end", "every_step")
HORIZONS = ("none", "official")
# Stage reason of the stage a NativeEpisodeOver stopped (status 'stopped'; later stages are not run), and the same
# stage's reason under --episode-identity instruction_only, which names neither the episode end nor its cause (the
# receipt then reads like any other stopped program).
EPISODE_OVER_STAGE_REASON = "episode_over"
NEUTRAL_STOP_REASON = "stopped"
# The worker's request code for every execute, observe and query once the episode is over (the reason of the refused
# action's receipt, the error of a refused observation or query), and the same code under --episode-identity
# instruction_only, which names neither the episode end nor its cause. The host takes either reply as the ended
# terminal and reads that terminal from the verdict record (RobotBackend).
EPISODE_OVER_REFUSAL = "native_episode_over"
NEUTRAL_REFUSAL = "robot_request_refused"
PINNED_HORIZONS = Path(__file__).with_name("horizons.json")
# The private verdict record the worker writes in its run directory at the native terminal under every_step
# (observer only; the host reads it with RobotBackend.native_verdict): the ended terminal (TERMINAL_KEYS) with the
# success-check and horizon settings and the time.
VERDICT_FILE = "native_verdict.json"
TERMINAL_KEYS = ("ended", "reason", "success", "first_success_step", "native_action_count", "native_step_limit")
# capabilities.action_budget.source of each (success_check, horizon) setting: the v1 label under action_end (RoboCasa
# runs with ignore_done and nothing ends the episode), and under every_step a label that names only the step limit:
# 'unbounded' without a horizon (no native step limit) and the dataset registry with the official horizon.
BUDGET_SOURCES = {("action_end", "none"): "robocasa_ignore_done", ("every_step", "none"): "unbounded",
                  ("every_step", "official"): "robocasa_dataset_registry_horizon"}


class NativeEpisodeOver(Exception):
    """The episode ended at a native terminal (``reason``: native_success or native_step_limit). Raised by the step
    wrapper right after the ending step and before any later step; never an infrastructure failure."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def pinned_horizons():
    """``{task: horizon}`` of the pinned table (RoboCasa 1.0.1 dataset registry, every atomic and composite task)."""
    return dict(json.loads(PINNED_HORIZONS.read_text())["horizons"])


def registry_horizon(task):
    """The task's horizon from the installed RoboCasa's dataset registry (imports robocasa)."""
    from robocasa.utils.dataset_registry_utils import get_task_horizon
    return get_task_horizon(task)


def official_horizon(task, registry=registry_horizon):
    """H in env.step calls for ``task``: the installed registry's value, which must equal the pinned one.

    ValueError (fail closed, before any step) when the registry does not know the task, returns a value that is not a
    positive integer, or disagrees with the pinned table."""
    try:
        registered = registry(task)
    except (KeyError, ValueError):
        raise ValueError(f"robocasa_horizon_unknown_task:{task}") from None
    pinned = pinned_horizons().get(task)
    if type(registered) is not int or registered <= 0 or registered != pinned:
        raise ValueError(f"robocasa_horizon_mismatch:{task}: registry {registered!r}, pinned {pinned!r}")
    return registered


def latched_terminal(over, first_success_step, steps, limit):
    """The native terminal under success_check='every_step'.

    While the episode runs: ``{ended: false, native_action_count, native_step_limit}``, with no success or reason key.
    Once over: ``{ended: true, reason, success, first_success_step, native_action_count, native_step_limit}``;
    success is the latch (a step-limit end without a success is a failure) and first_success_step its step (None
    without a success). ``limit`` is H or None (no horizon)."""
    if over is None:
        return {"ended": False, "native_action_count": int(steps), "native_step_limit": limit}
    return {"ended": True, "reason": over, "success": first_success_step is not None,
            "first_success_step": first_success_step, "native_action_count": int(steps), "native_step_limit": limit}


def verdict_terminal(record):
    """The ended native terminal of a verdict record (its TERMINAL_KEYS, in that order), or None when ``record`` is
    not an ended record."""
    if not isinstance(record, dict) or record.get("ended") is not True:
        return None
    return {key: record[key] for key in TERMINAL_KEYS if key in record}
