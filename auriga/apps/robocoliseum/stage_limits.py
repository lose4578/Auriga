"""Launcher-side extraction of official per-stage StepOut limits (numbers only).

Used only when ``robocoliseum.stage_budget='official_step_limits'``. The runner
reads the case's official ``problems.json`` once, before the policy starts,
selects the scoring problem exactly as Genie does
(``plugins/ader/action/action_parsing.py:141-142``: ``problem{k+1}`` with
``k = episode_id % len(instructions)``; the native selector runs the case's
instruction index as that episode), and keeps only the StepOut integers and
their nesting. Checker names, object ids, regions and thresholds are dropped.
Problems with robot-specific or standalone scoring (``ScoringByRobot``,
``ScoreCheckers`` other than Genie 3.6's ``PolicyDispatchBudget``) are refused
rather than approximated; at the pinned Genie revision this refuses every
``g2op_crsemb_*`` sub-task, while at 3.6 only the Wuji ``ScoringByRobot`` problems remain refused. Tree shapes whose limits
would not read as one sequential list are refused too: more than one budgeted
child under ``ActionSetWaitAll`` (parallel budgets) or under an
``ActionSetWaitAny`` without its own StepOut (alternative budgets), and any
StepOut inside a node other than ``ActionList``/``ActionSetWaitAll``/
``ActionSetWaitAny`` (for example ``ActionSetWaitSome``). No G2 if/spatial/
manip/robust problem at the pinned revision has these shapes.

Season II Wuji dexmanip (``robocoliseum.embodiment_profile='g2_crsb_wuji'``, branch
s2-emb-wuji): the case's robot ``G2_crsB_wuji`` selects ``ScoringByRobot['G2_crsB_wuji']``
(its ``Acts`` and ``PolicyDispatchBudget`` checkers; ``stack_bowls_wuji``) and
``ActionSetSuccessFirst`` reads as a stage like ``ActionSetWaitAny``
(``pick_up_a_package``). The five native-runtime tasks (libuipc, Newton, MuJoCo Rubik)
have no ``llm_task`` problem: their single episode-scope budget comes from the task's
``config/<task>.yaml`` (libuipc ``libuipc.max_steps``, Newton ``max_steps``, Rubik
``floor(rubik.timeout_seconds * rubik.control_hz)``, as ``plugins/output_system/dexhand2.py``
callers pass ``step_out``) and is encoded as one stage. Other profiles are unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from auriga.robot.backends.robocoliseum.stage_budget import encode_limits, parse_limits

from .protocol import PACKAGE

_COMPOSITES = ("ActionList", "ActionSetWaitAll", "ActionSetWaitAny")
# Robot keys of ScoringByRobot this module may select (case robot -> Genie robot id).
SCORING_ROBOTS = {"g2_crsb_wuji": "G2_crsB_wuji"}
WUJI_PREFIX = "g2crsbwuji_dexmanip_"


def _node(node):
    if not isinstance(node, dict) or len(node) != 1:
        raise ValueError("problem_node_requires_one_key")
    (name, value), = node.items()
    return name, value


def _has_stepout(value):
    if isinstance(value, dict):
        return any(key == "StepOut" or _has_stepout(item) for key, item in value.items())
    if isinstance(value, list):
        return any(_has_stepout(item) for item in value)
    return False


def _stages(node, success_first=False):
    """Budgeted stages in execution order: a WaitAny with one StepOut child.

    ``success_first`` (Wuji problems only) reads ``ActionSetSuccessFirst`` as ``ActionSetWaitAny``."""
    name, value = _node(node)
    if success_first and name == "ActionSetSuccessFirst":
        name = "ActionSetWaitAny"
    if name == "StepOut":
        raise ValueError("stepout_outside_wait_any_unsupported")
    if name not in _COMPOSITES:
        if _has_stepout(value):
            raise ValueError("stepout_inside_unsupported_node")
        return []
    if not isinstance(value, list):
        raise ValueError("composite_requires_list")
    budgets = [child["StepOut"] for child in value
               if isinstance(child, dict) and list(child) == ["StepOut"]]
    children = [_stages(child, success_first) for child in value
                if not (isinstance(child, dict) and list(child) == ["StepOut"])]
    inner = [stage for stages in children for stage in stages]
    if not budgets:
        if name != "ActionList" and sum(1 for stages in children if stages) > 1:
            # Parallel (WaitAll) or alternative (WaitAny) budgets are not one sequence.
            raise ValueError("parallel_or_alternative_budgets_unsupported")
        return inner
    if name != "ActionSetWaitAny" or len(budgets) != 1:
        raise ValueError("stage_requires_one_stepout_in_wait_any")
    if sum(1 for stages in children if stages) > 1:
        raise ValueError("parallel_or_alternative_budgets_unsupported")
    limit = budgets[0]
    if type(limit) is not int or limit < 1:
        raise ValueError("invalid_stepout_limit")
    return [{"limit_steps": limit, "stages": inner} if inner else limit]


def extract_stage_step_limits(problem, robot=None):
    """Ordered StepOut limits of one official problem dict.

    ``robot`` (a ``SCORING_ROBOTS`` value) selects that robot's ``ScoringByRobot`` problem when
    present and accepts ``ActionSetSuccessFirst`` stages; None keeps the original rules."""
    if robot is not None:
        if robot not in SCORING_ROBOTS.values():
            raise ValueError("scoring_robot_unsupported")
        if isinstance(problem, dict) and isinstance(problem.get("ScoringByRobot"), dict) \
                and robot in problem["ScoringByRobot"]:
            problem = problem["ScoringByRobot"][robot]
    if not isinstance(problem, dict) or "Acts" not in problem:
        raise ValueError("problem_requires_acts")
    checkers = problem.get("ScoreCheckers")
    # Genie 3.6 Season II problems add only a PolicyDispatchBudget score checker; it
    # weights dispatches per stage and leaves the StepOut tree unchanged.
    if "ScoringByRobot" in problem or checkers is not None and not (
            isinstance(checkers, list) and checkers
            and all(isinstance(entry, dict) and list(entry) == ["PolicyDispatchBudget"] for entry in checkers)):
        raise ValueError("problem_scoring_variant_unsupported")
    acts = problem["Acts"]
    if not isinstance(acts, list) or not acts:
        raise ValueError("problem_requires_acts")
    limits = _stages(acts[0], robot is not None)  # configured_scoring_action uses Acts[0].
    if not limits:
        raise ValueError("problem_has_no_stepout")
    return parse_limits(encode_limits(limits))


def _case_profile(case):
    snapshot = ((case.get("policy") or {}).get("config_snapshot") or {}).get("robocoliseum") or {}
    return snapshot.get("embodiment_profile", "g2_omnipicker")


def _yaml_scalar(text, section, key):
    """A scalar of a flat two-level YAML mapping (top level when ``section`` is None), or None.

    The policy environment has no YAML library; the Genie 3.6 dexmanip task configs keep
    these keys as plain ``key: value`` lines (top level, or indented under ``section:``)."""
    current = None
    for line in text.splitlines():
        body = line.split(" #", 1)[0].rstrip()
        if not body.strip() or body.lstrip().startswith(("#", "-")):
            continue
        indent = len(body) - len(body.lstrip(" "))
        name, colon, value = body.strip().partition(":")
        if not colon:
            continue
        if indent == 0:
            current = name
            if section is None and name == key:
                return _scalar(value)
        elif section is not None and current == section and indent == 2 and name == key:
            return _scalar(value)
    return None


def _scalar(value):
    value = value.strip().strip("'\"")
    for kind in (int, float):
        try:
            return kind(value)
        except ValueError:
            pass
    return value or None


def native_episode_step_out(config_text):
    """(runtime, step_out) of a Genie 3.6 native dexmanip task config, or None for an Isaac task config."""
    runtime = _yaml_scalar(config_text, None, "runtime")
    if runtime == "libuipc":
        steps = _yaml_scalar(config_text, "libuipc", "max_steps")
    elif runtime == "newton":
        steps = _yaml_scalar(config_text, None, "max_steps")
    elif runtime is None and _yaml_scalar(config_text, "benchmark", "backend") == "mujoco":
        runtime = "mujoco"
        seconds, hz = (_yaml_scalar(config_text, "rubik", key) for key in ("timeout_seconds", "control_hz"))
        if type(seconds) not in (int, float) or type(hz) not in (int, float):
            raise ValueError("native_rubik_timeout_missing")
        steps = int(math.floor(seconds * hz))
    elif runtime is None:
        return None
    else:
        raise ValueError("native_runtime_unknown:" + str(runtime))
    if type(steps) is not int or steps < 1:
        raise ValueError("native_max_steps_missing")
    return runtime, steps


def read_official_step_limits(case):
    """Return (canonical limits JSON, provenance) for a frozen RoboColiseum case."""
    root = Path(case["native"]["root"])
    profile = _case_profile(case)
    robot = SCORING_ROBOTS.get(profile)
    if profile == "g2_crsb_wuji" and str(case.get("task", "")).startswith(WUJI_PREFIX):
        config_path = root / PACKAGE / "config" / (case["task"] + ".yaml")
        config_data = config_path.read_bytes()
        native = native_episode_step_out(config_data.decode())
        configured = ((case.get("policy") or {}).get("config_snapshot") or {}).get("robocoliseum", {}).get(
            "native_runtime", "isaac")
        if (native[0] if native is not None else "isaac") != configured:
            raise ValueError("native_runtime_does_not_match_task_config")
        if native is not None:
            limits = [native[1]]
            return encode_limits(parse_limits(encode_limits(limits))), {
                "file": str(config_path.relative_to(root)), "sha256": hashlib.sha256(config_data).hexdigest(),
                "runtime": native[0], "scope": "episode",
                "fields": "native max steps (one episode-scope budget) only"}
    folder = root / PACKAGE / "benchmark/config/llm_task" / case["sub_task_name"] / str(case["layout_id"])
    instructions = json.loads((folder / "instructions.json").read_text()).get("instructions")
    if not isinstance(instructions, list) or not instructions:
        raise ValueError("native_instructions_missing")
    path = folder / "problems.json"
    data = path.read_bytes()
    key = "problem" + str(case["instruction_index"] % len(instructions) + 1)
    problems = json.loads(data)
    if key not in problems:
        raise ValueError("native_scoring_problem_missing")
    limits = extract_stage_step_limits(problems[key]) if robot is None else extract_stage_step_limits(problems[key], robot)
    return encode_limits(limits), {"file": str(path.relative_to(root)), "sha256": hashlib.sha256(data).hexdigest(),
                                   "problem": key, "fields": "StepOut integers and nesting only"}
