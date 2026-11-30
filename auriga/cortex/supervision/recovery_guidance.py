"""Shared next-step advice and continuation context from actor-visible state."""

from ...core.contracts import canonical

VERSION = "recovery-guidance-v1"
EVIDENCE_VERSION = "recovery-guidance-v4"
NEXT_STEP_INSTRUCTIONS = (
    "Reassess the plan and concerns against actual feedback. If an expected event is absent, "
    "keep that prerequisite unresolved; choose a changed hypothesis or useful work that neither "
    "depends on nor interferes with it. Choose a useful bounded next step and the RGB or measured "
    "evidence that will verify it. Budget the step, necessary release, withdrawal or required "
    "return, and an uncertainty reserve. Consider remaining task cost without requiring a "
    "complete route to success before useful action. Keep unknown later outcomes unknown; "
    "update the plan and affected attention when your interpretation changes."
)
INSTRUCTIONS = (
    "Before spending more native steps, choose one concrete recovery objective and the fresh "
    "RGB/measured evidence that would verify it. Briefly identify what failed or remains uncertain "
    "and what changes in this attempt (arm, grasp, orientation, clearance route or support). "
    "Budget the complete attempt: approach, manipulation/correction, release or verification, "
    "withdrawal and any required final return, with an explicit uncertainty reserve. A cheap "
    "approach endpoint alone is not a viable recovery budget. Use cost previews when they can "
    "change this choice. robot_action preview costs cover the complete submitted batch, not "
    "omitted later work; its optional settling has a separate additional step limit. "
    "If evidence or remaining budget does not support a complete attempt, inspect the specific "
    "missing evidence or state the concrete limitation instead of repeating the failed motion. "
    "Native execution is not proof of useful task progress. This advice adds no action, approval "
    "gate or completion rule; existing native termination and continuation limits still apply."
)
EVIDENCE_INSTRUCTIONS = (
    "Use the tested-candidate ledger; do not repeat an unchanged candidate or recite the same "
    "budget limitation. A rejected preview rules out only its nominal candidate at its recorded "
    "state and budget, never all routes. Spend a new recovery turn only on a concrete changed "
    "hypothesis or missing observation that could change the decision. Fresh IDs, labels or a "
    "different unaffordable endpoint are not such evidence. A cheap approach "
    "alone does not establish the feasibility of later work. Do not add idle native motion to "
    "reset recovery accounting. If neither a useful next step nor a decision-changing observation "
    "is supported, state the concrete limitation once; do not claim native success or global "
    "infeasibility. This guidance changes no action admission, native termination or continuation "
    "limit and does not require consuming all remaining steps or more preview calls."
)


# Wording for a backend that declares no native-step limit (capabilities action_budget.native_step_limit null, so
# native_steps_remaining is null), selected by the run (``unbudgeted_wording``): the same advice without step-budget
# wording, and the recovery context omits the budget fields. These are the v1 RoboCasa continuation texts; the
# RoboCasa parity condition selects them (robocasa.legacy_continuation).
UNBUDGETED_INSTRUCTIONS = (
    "Before acting again, choose one concrete recovery objective and the fresh RGB/measured evidence "
    "that would verify it. Briefly identify what failed or remains uncertain and what changes in this "
    "attempt (grasp point, orientation, approach route, base pose or support). Plan the complete "
    "attempt: approach, manipulation/correction, release or verification and withdrawal. Use previews "
    "when they can change this choice. If the evidence does not support a complete attempt, inspect the "
    "specific missing evidence or state the concrete limitation instead of repeating the failed motion. "
    "Native execution is not proof of useful task progress. This episode has no native-step limit; "
    "this advice adds no action, approval gate or completion rule."
)
UNBUDGETED_EVIDENCE_INSTRUCTIONS = (
    "Use the tested-candidate ledger; do not repeat an unchanged candidate. An unreachable preview rules "
    "out only that candidate at its recorded state, never all routes. Spend a new recovery turn only on "
    "a concrete changed hypothesis or missing observation that could change the decision. Fresh IDs or "
    "labels are not such evidence. Do not add idle motion to reset recovery accounting. If neither a "
    "useful next step nor a decision-changing observation is supported, state the concrete limitation "
    "once; do not claim task success or global infeasibility. This episode has no native-step limit."
)
# Neutral wording, selected by the run (``neutral_wording``; the RoboCasa conditions without the v1 continuation):
# the same advice without any success, completion or termination rule, for a backend with or without a declared
# native-step limit (a null limit leaves the context's budget fields null). The episode's own end is never described.
NEUTRAL_INSTRUCTIONS = (
    "Before acting again, choose one concrete recovery objective and the fresh RGB or measured evidence that would "
    "verify it. Briefly identify what failed or remains uncertain and what changes in this attempt (grasp point, "
    "orientation, approach route, base pose or support). Plan the whole attempt: approach, manipulation or "
    "correction, release or verification and withdrawal; when the context states a remaining native-step budget, "
    "keep an explicit reserve within it. Use previews when they can change this choice. If the evidence does not "
    "support the attempt, inspect the specific missing evidence or state the concrete limitation instead of "
    "repeating the failed motion. Native execution is not proof of useful progress. This advice adds no action or "
    "approval gate."
)
NEUTRAL_EVIDENCE_INSTRUCTIONS = (
    "Use the tested-candidate ledger; do not repeat an unchanged candidate or restate the same limitation. A "
    "rejected or unreachable preview rules out only that candidate at its recorded state, never all routes. Spend a "
    "new recovery turn only on a concrete changed hypothesis or missing observation that could change the decision. "
    "Fresh IDs, labels or another unaffordable target are not such evidence. A cheap approach alone does not "
    "establish the feasibility of later work. Do not add idle native motion to reset recovery accounting. If "
    "neither a useful next step nor a decision-changing observation is supported, state the concrete limitation "
    "once; do not claim global infeasibility. This guidance changes no action admission and does not require using "
    "all remaining steps or more preview calls."
)
# Neutral wording for a backend that declares a native-step limit (capabilities action_budget.native_step_limit a
# positive integer; the RoboCasa condition with the official horizon), selected with the neutral wording
# (``budgeted``): the same rules, planned within the context's native_steps_remaining with a reserve, in RoboCasa terms
# (stage programs, their side-action steps and the preview's step estimates when it reports them). No success,
# completion or termination rule, and none of the ARX wording (final return to home, settling limits, batch costs).
NEUTRAL_BUDGETED_INSTRUCTIONS = (
    "Before acting again, choose one concrete recovery objective and the fresh RGB or measured evidence that would "
    "verify it. Briefly identify what failed or remains uncertain and what changes in this attempt (grasp point, "
    "orientation, approach route, base pose or support). Plan the whole attempt (approach, manipulation or "
    "correction, release or verification and withdrawal) within native_steps_remaining of the context's "
    "action_budget, keeping an explicit reserve for later work and retries: every robot_action stage spends control "
    "steps (20 per second), its holds, gripper ramps and backoffs included, and a blocked or failed stage spends steps "
    "as well. Use previews when they can change this choice; where a preview reports estimated_native_steps, compare "
    "candidates by them, as estimates rather than promises. If the evidence or the remaining steps do not support the "
    "attempt, inspect the specific missing evidence or state the concrete limitation instead of repeating the failed "
    "motion. Native execution is not proof of useful progress. This advice adds no action or approval gate."
)
NEUTRAL_BUDGETED_EVIDENCE_INSTRUCTIONS = (
    "Use the tested-candidate ledger; do not repeat an unchanged candidate or restate the same limitation. A "
    "rejected or unreachable preview rules out only that candidate at its recorded state, never all routes. Spend a "
    "new recovery turn only on a concrete changed hypothesis or missing observation that could change the decision. "
    "Fresh IDs, labels or another target that native_steps_remaining cannot cover are not such evidence. A cheap "
    "approach alone does not show that later work fits within native_steps_remaining. Do not add idle native motion "
    "to reset recovery accounting. If neither a useful next step nor a decision-changing observation is supported, "
    "state the concrete limitation once; do not claim global infeasibility. This guidance changes no action admission "
    "and does not require using all remaining steps or more preview calls."
)
# Tested-candidate fields that state a native-step budget; the unbudgeted wording omits them.
BUDGET_FIELDS = ("native_steps_remaining", "nominal_native_steps", "exceeds_episode_budget")


def declares_no_step_limit(capabilities):
    """True when the backend's capabilities declare ``action_budget.native_step_limit`` null (no native-step
    limit). A missing declaration is an unknown budget, not the absence of a limit."""
    declared = capabilities.get("action_budget") if isinstance(capabilities, dict) else None
    return isinstance(declared, dict) and "native_step_limit" in declared and declared["native_step_limit"] is None


def declares_step_limit(capabilities):
    """True when the backend's capabilities declare a native-step limit: ``action_budget.native_step_limit`` a
    positive integer (the RoboCasa official horizon)."""
    declared = capabilities.get("action_budget") if isinstance(capabilities, dict) else None
    limit = declared.get("native_step_limit") if isinstance(declared, dict) else None
    return type(limit) is int and limit > 0


def advice(*, evidence, unbudgeted=False, neutral=False, budgeted=False):
    """The recovery advice text a continuation appends: with or without the tested-candidate ledger, and in the
    step-budget, unbudgeted (v1) or neutral wording (``neutral`` wins over ``unbudgeted``). ``budgeted`` selects the
    neutral wording for a declared native-step limit (it applies only with ``neutral``)."""
    if neutral and budgeted:
        return NEUTRAL_BUDGETED_EVIDENCE_INSTRUCTIONS if evidence else NEUTRAL_BUDGETED_INSTRUCTIONS
    if neutral:
        return NEUTRAL_EVIDENCE_INSTRUCTIONS if evidence else NEUTRAL_INSTRUCTIONS
    if unbudgeted:
        return UNBUDGETED_EVIDENCE_INSTRUCTIONS if evidence else UNBUDGETED_INSTRUCTIONS
    return EVIDENCE_INSTRUCTIONS if evidence else INSTRUCTIONS


def recovery_guidance(harness, home_check=None, *, evidence=None, unbudgeted_wording=False, neutral_wording=False):
    """Return compact context and prose, without robot/observer calls or scene truth.

    unbudgeted_wording: when the backend declares no native-step limit and no native steps remain to report, the
    context carries no action_budget and no budget fields of tested candidates, and the advice is the unbudgeted
    wording. Off (default), or for a backend with a limit or an unknown budget, the budget wording applies.
    neutral_wording: the advice is the neutral wording and the context keeps its budget fields (null without a
    declared limit): ``NEUTRAL_BUDGETED_*`` when the backend declares a native-step limit (declares_step_limit), else
    ``NEUTRAL_*``; it excludes ``unbudgeted_wording``.
    """
    if neutral_wording and unbudgeted_wording:
        raise ValueError("recovery_guidance_wordings_are_exclusive")
    latest = getattr(harness, "latest", None) or {}
    budget_fn = getattr(harness, "action_budget", None)
    try:
        budget = budget_fn() if callable(budget_fn) else {}
    except Exception:
        budget = {}
    if not isinstance(budget, dict):
        budget = {}
    budget = {key: value if type(value) is int and value >= 0 else None
              for key in ("native_steps_used", "native_steps_limit", "native_steps_remaining")
              for value in (budget.get(key),)}
    unbudgeted = (unbudgeted_wording and declares_no_step_limit(getattr(harness, "capabilities", None))
                  and budget["native_steps_remaining"] is None)
    home_status = (home_check or {}).get("status")
    context = dict(version=VERSION, observation_id=latest.get("observation_id"),
                   **({} if unbudgeted else dict(action_budget=budget)),
                   measured_home_status=home_status if home_status in ("home", "away") else "unknown",
                   unknown_values_are_null=True)
    with_evidence = isinstance(evidence, dict) and evidence.get("version") == "recovery-evidence-v1"
    if with_evidence:
        context["version"] = EVIDENCE_VERSION
        allowed = ("version", "native_action_count", "native_steps_remaining", "no_native_finals",
                   "no_new_evidence_finals", "no_new_evidence_limit", "tested_candidate_count",
                   "earlier_candidate_count", "scope")
        context["tested_recovery"] = {key: evidence[key] for key in allowed if key in evidence}
        fields = ("label", "nominal_native_steps", "status", "reason", "exceeds_episode_budget",
                  "native_steps_remaining", "observation_id")
        if unbudgeted:
            fields = tuple(key for key in fields if key not in BUDGET_FIELDS)
            context["tested_recovery"].pop("native_steps_remaining", None)
        context["tested_recovery"]["tested_candidates"] = [
            {key: candidate[key] for key in fields if key in candidate}
            for candidate in evidence.get("tested_candidates", [])[-6:] if isinstance(candidate, dict)]
    budgeted = neutral_wording and declares_step_limit(getattr(harness, "capabilities", None))
    return context, "Recovery context: " + canonical(context) + "\n" + advice(evidence=with_evidence,
                                                                             unbudgeted=unbudgeted,
                                                                             neutral=neutral_wording,
                                                                             budgeted=budgeted)
