"""Official task-check cadence for G2 holds (``robocoliseum.wait_until_check``).

The native Genie loop (``PiEnv.step``) increments ``current_step`` once per
applied CoRobot row and, when ``current_step % 30 == 0``, runs the task checker
*before* applying that row. On the sequential CoRobot session each confirmed
row is exactly one ``PiEnv.step``, so the formal counter the policy receives
(``Bridge.confirmed_rows``, reported as ``native_action_count``) equals the
native ``current_step``. With ``n`` rows confirmed, the next check runs inside
native step ``s = 30*(n//30 + 1)``; it sees the state after ``s-1`` rows, and it
has run once row ``s`` is confirmed. Holding until ``checks`` further checks
therefore takes ``30*(n//30 + checks) - n`` rows (1–30 rows for one check).

This module is not part of the actor-readable source snapshot, and a
``robocoliseum.submission_compliance`` run never imports it (``wait_contract``
builds that run's robot_wait definition; ``core/submission_host_guard.HARNESS_PRIVATE``).
With the switch off, :func:`wait_definition` returns the unchanged contract
definition and the backend never reads a ``check_wait`` field.
"""
from copy import deepcopy

from .contract import MAX_HORIZON, wait_definition as base_wait_definition
from .wait_contract import WAIT_DESCRIPTION_COMPLIANT, WAIT_HEAD, WAIT_TAIL

# Native Genie checker cadence (benchmark/envs/pi_env.py:1036-1041): kept here, outside the actor-readable
# contract.py, so robocoliseum.submission_compliance can keep it out of the model's context.
TASK_CHECK_INTERVAL_ROWS = 30
MAX_CHECKS = MAX_HORIZON // TASK_CHECK_INTERVAL_ROWS  # 8 checks = at most 240 rows
# The public head and tail and the compliant wording live in the actor-readable wait_contract.py.
WAIT_DESCRIPTION = (WAIT_HEAD + 'The native task checker runs every 30 control rows; '
                    'robot_observe, wall-clock sleep and a model finishing its response do not send rows or trigger a check. '
                    'Choose a wait when settling or a later check is needed. ' + WAIT_TAIL)


def wait_description(config):
    """robot_wait description: without the checker cadence under robocoliseum.submission_compliance."""
    compliant = getattr(getattr(config, "robocoliseum", None), "submission_compliance", False)
    return WAIT_DESCRIPTION_COMPLIANT if compliant else WAIT_DESCRIPTION


def enabled(config):
    return bool(getattr(getattr(config, "robocoliseum", None), "wait_until_check", False))


def check_steps(native_step, checks):
    """Native steps (1-based, multiples of 30) of the next ``checks`` official checks."""
    if type(native_step) is not int or native_step < 0:
        raise ValueError("invalid_g2_native_step_counter")
    if type(checks) is not int or not 1 <= checks <= MAX_CHECKS:
        raise ValueError("invalid_g2_wait_checks")
    first = native_step // TASK_CHECK_INTERVAL_ROWS + 1
    return [TASK_CHECK_INTERVAL_ROWS * (first + offset) for offset in range(checks)]


def rows_until_check(native_step, checks=1):
    """Rows to confirm so that ``checks`` further official checks have run."""
    return check_steps(native_step, checks)[-1] - native_step


def slim(config):
    """``robocoliseum.w34_profile='v4a'``: receipts omit the static cadence fields."""
    return getattr(getattr(config, "robocoliseum", None), "w34_profile", "v3") == "v4a"


def plan(native_step, checks, slim=False):
    """Typed hold plan recorded on the wait action and echoed in its receipt.

    With ``slim`` (profile v4a) the plan omits ``check_interval_native_steps``
    and ``counter_source``: both are the same in every receipt and the
    ``robot_wait`` schema already states them.
    """
    steps = check_steps(native_step, checks)
    result = dict(checks=checks, start_native_step=native_step, check_native_steps=steps,
                  target_native_step=steps[-1], planned_rows=steps[-1] - native_step)
    if not slim:
        result.update(check_interval_native_steps=TASK_CHECK_INTERVAL_ROWS,
                      counter_source="confirmed CoRobot rows (native_action_count) = native PiEnv.current_step")
    return result


def report(planned, native_step, rows_waited):
    """Receipt facts measured after the hold; never a task-success claim."""
    result = deepcopy(planned)
    result.update(end_native_step=native_step, rows_waited=rows_waited,
                  checks_completed=sum(1 for step in planned["check_native_steps"]
                                       if type(native_step) is int and native_step >= step))
    return result


def wait_definition(config):
    """robot_wait contract; extended only when ``robocoliseum.wait_until_check`` is on."""
    definition = base_wait_definition(config.robocoliseum.action_timeout_s, wait_description(config))
    if not enabled(config):
        return definition
    definition = deepcopy(definition)
    definition["description"] += (
        " Alternatively set checks to hold until the next official task check(s): with n rows confirmed so far "
        "(action_budget.native_steps_used), the check runs inside native step 30*(floor(n/30)+1), before that row is applied, "
        "so it sees the state after the preceding row; holding until `checks` further checks takes "
        "30*(floor(n/30)+checks)-n rows. The receipt check_wait reports the planned check steps, rows waited and "
        "checks completed.")
    schema = definition["inputSchema"]
    schema["required"] = ["observation_id"]
    schema["properties"]["native_steps"]["description"] = (
        "Number of native control rows to consume, 1–256. Provide exactly one of native_steps or checks; no default. "
        "May end early at the official terminal signal.")
    schema["properties"]["checks"] = dict(type="integer", minimum=1, maximum=MAX_CHECKS, description=(
        f"Hold the measured arm joints and retained gripper commands until this many further official task checks "
        f"have run (one check every {TASK_CHECK_INTERVAL_ROWS} confirmed rows), 1–{MAX_CHECKS}. "
        f"Provide exactly one of native_steps or checks; no default. One check costs 1–{TASK_CHECK_INTERVAL_ROWS} rows; "
        "each additional check costs 30 more rows. Every row consumes the official task budget."))
    return definition


def compile_rows(args, native_step, config):
    """Return (row count, check plan or None) for a robot_wait request."""
    if "checks" not in args:
        return args.get("native_steps"), None
    if not enabled(config):
        raise ValueError("g2_wait_checks_not_enabled")
    if "native_steps" in args:
        raise ValueError("g2_wait_requires_native_steps_or_checks_not_both")
    planned = plan(native_step, args["checks"], slim=slim(config))
    return planned["planned_rows"], planned
