"""Delegation gates for policy delegation: cleanly decoupled WALL-OSS and StellarVLA-Atom modes.

The gate is prompt-level only. The actor decides from the tool description and
the startup guidance; the Harness never routes on its behalf. ``wall_oss.gate``
selects one of the modular gate specifications in ``GATE_SPECS``:

WALL-OSS (``adapter = "wallx"``, ``replan_steps = 16``, fresh keyframe memory per call):
* ``none`` (default): raw unsupervised mechanism — neutral description, no
  startup guidance, optional ``instruction`` (native task instruction by
  default), actor-chosen ``max_policy_steps`` (default
  ``wall_oss.default_policy_steps``, at most ``wall_oss.max_policy_steps`` =
  400), no supervisor.
* ``naive_atomic_v1``: fair untuned open-source atomic baseline — single
  plain-English atomic or single-object manipulation ``instruction`` (native
  input only; zero 9-round heuristics, zero identical-object/position rules,
  zero whole-episode native-task escape hatch), per-call budget bounded by
  ``wall_oss.call_budget_fraction`` (0.8) and ``wall_oss.call_budget_max_steps``
  (e.g. 400), and a basic fixed-cadence camera completion/stall monitor
  (``wall_oss.monitor_every_chunks`` = 4 chunks = 64 steps,
  ``wall_oss.monitor_takeover_consecutive`` = 1, standard ``progress_monitor``
  with ``goal_aware=False``, no passive-arm lock, no confidence engine) solely
  so the stop-head-free VLA stops when the step finishes.
* ``pickplace_v9``: historical tuned WALL-OSS mode — actor writes the native
  task instruction for the whole rest of the task when no decision is needed in
  between, otherwise the complete action on one object (or on the objects the
  task instruction handles together); never a fragment or a correction. The
  actor does not choose a budget: a call may use at most
  ``wall_oss.call_budget_fraction`` of the episode's remaining native budget
  (at most ``wall_oss.call_budget_max_steps`` = 2000), and the camera
  supervisor checks every ``wall_oss.monitor_every_chunks`` chunks (64 steps),
  ending on ``monitor_done`` or after ``wall_oss.monitor_takeover_consecutive``
  checks in a row without expected progress (``monitor_takeover``).

StellarVLA-Atom (``adapter = "atom"``; texts live in ``atom_delegation_gate.py``):
* ``atom_levels_v1``: actor-chosen Global/Sub/Atom task levels.
* ``atom_l3l2_v1``: single instruction sent as Atom's Sub Task under L3.
* ``atom_l1_v1`` (and with ``wall_oss.atom_synergy = true``): structured per-arm
  motion lists with gripper-event transitions, and optional Synergy v3 +
  Confidence Engine controls.

Every delegation and its outcome are logged by runtime/policy/delegation.py so
the quality of each gate can be measured offline.
"""
from dataclasses import dataclass

from . import atom_delegation_gate

# ---------------------------------------------------------------------------
# WALL-OSS gate texts (adapter="wallx"; StellarVLA-Atom texts stay in atom_delegation_gate.py)
# ---------------------------------------------------------------------------

MECHANISM = (
    "Delegate a whole subtask to the WALL-OSS-1.0-lite vision-language-action policy (dual-arm, native "
    "end-effector pose chunks). It runs closed-loop from current three-camera RGB and end-effector state: "
    "infer a chunk, execute up to replan_steps native steps, repeat, until max_policy_steps, the episode ends, "
    "a policy error or timeout, a rejected/failed chunk or a safety stop. Control then returns to you with a "
    "compact receipt and the final observation. Every executed row is one official native step from the "
    "episode budget; the receipt never reports task success.")

NAIVE_ATOMIC_V1 = (
    "Delegate one atomic or single-object manipulation step to the WALL-OSS-1.0-lite visuomotor policy "
    "(dual-arm closed-loop control from the current camera images and end-effector poses; policy memory is "
    "empty at every call). "
    "Instruction: write one short plain-English manipulation command describing a single atomic or "
    "single-object step (for example, grasping, moving, or placing an object). "
    "Stopping: the policy has no built-in stop head, so every {every} policy steps a camera monitor checks "
    "the images since the call started and ends the call when the step looks done (stop_reason monitor_done) "
    "or after {streak} consecutive check(s) without expected progress (stop_reason monitor_takeover); "
    "otherwise a call may use at most {fraction}% of the episode's remaining native step budget (and at most "
    "{steps} steps); you do not choose a budget. "
    "Control then returns to you with a compact receipt (steps used, stop reason, IK failures) and the final "
    "observation; every executed row spends one official native step. Inspect the returned observation "
    "yourself before deciding the next step.")

DEVELOPER_NAIVE_ATOMIC_V1 = """
## Atomic policy delegation (WALL-OSS)
robot_policy_delegate hands both arms to the WALL-OSS-1.0-lite visuomotor policy (closed-loop from current camera images and end-effector poses, fresh memory on every call). Pass one plain-English atomic or single-object manipulation command (e.g. grasping, moving, or placing an object). Because the policy has no stop head, a camera monitor checks every {every} policy steps and ends the call when the step looks done (monitor_done) or after {streak} consecutive check(s) without expected progress (monitor_takeover); otherwise a call uses at most {fraction}% of the remaining native step budget (at most {steps} steps). Inspect the returned observation yourself before deciding the next step.
"""

NAIVE_ATOMIC_V1_FIELD_HELP = {"instruction": (
    "Required. One short plain-English atomic or single-object manipulation command sent verbatim to the "
    "policy, 1..2000 characters (e.g. grasping, moving, or placing an object).")}

NAIVE_ATOMIC_V1_EXAMPLES = [dict(
    observation_id="obs_1",
    instruction="<one plain-English atomic or single-object manipulation command>",
    subtask_note="<which atomic step is delegated and its expected end state>")]

PICKPLACE_V9 = (
    "Hand both arms to a low-level visuomotor policy (WALL-OSS). It runs closed-loop from the current camera images and "
    "gripper poses. It was trained on whole manipulation tasks, each given as one plain instruction like the native task "
    "instructions. It does not read text, numbers or symbols and does no reasoning, and its memory is empty at every "
    "call. "
    "Instruction: one plain command in the style of this episode's native task instruction: that instruction itself for "
    "the whole rest of the task when no decision is needed in between, or otherwise the complete action on one object "
    "(or on the objects the task instruction handles together), naming the object and its destination. Decide the object "
    "and the destination yourself and name them by plain appearance and position; the policy cannot tell identical "
    "objects apart, so never single one out by its position. Never send a fragment (only a grasp, a single movement or a "
    "gripper command) or a correction of an earlier result: the policy does not stop after a fragment. Do a step yourself "
    "when breaking a task rule there fails the episode at once (read the task rules, e.g. a height limit), and delegate "
    "at most its coarse object moves. After a call that failed (monitor_takeover, a safety stop, or a result you find "
    "wrong), you may re-issue the same step once in the same wording; otherwise finish it yourself. "
    "Stopping: every {every} policy steps a supervisor looks at the camera images since the call started and the "
    "budget used. The call ends when it judges the subtask done (stop_reason monitor_done), or when "
    "{streak} consecutive check(s) find that progress is not as expected (the same attempt repeated, no "
    "object getting closer to its end state, an object lost while nothing else progresses, or too slow for "
    "the budget left; stop_reason monitor_takeover: take over yourself); "
    "otherwise it may use at most {fraction}% of the episode's remaining native step budget (and at most {steps} "
    "steps), so that you keep a reserve to finish or correct the step yourself; you do not choose a budget. "
    "Control then returns to you with a receipt (steps used, stop reason with the supervisor's reason, IK failures) "
    "and the final observation; every step is spent from the episode's native step budget. The supervisor can be "
    "wrong, especially for near misses (an object slightly off its target or tilted): after every call verify the "
    "result yourself (images, geometry_query) before the next step, and correct it yourself.")

DEVELOPER_PICKPLACE_V9 = """
## Object-level delegation (WALL-OSS)
robot_policy_delegate gives both arms to a low-level visuomotor policy trained on whole manipulation tasks; it does not read text, numbers or symbols, does no reasoning and remembers nothing between calls. Send one plain command in the style of the native task instruction: that instruction for the whole rest of the task when no decision is needed in between, otherwise the complete action on one object (or on the objects the instruction handles together). Decide the object and the destination yourself and name them by appearance and position; never pick one of several identical objects by position, and never send fragments or corrections. Do a step under an instant-fail task rule yourself. After a failed call you may re-issue the same step once; otherwise finish it yourself. A camera supervisor that sees the images since the call started and the budget used ends the call when the subtask looks done (monitor_done) or after {streak} consecutive check(s) with progress not as expected (monitor_takeover), otherwise after at most {fraction}% of the remaining native step budget (at most {steps} steps), keeping you a reserve; you do not choose a budget. Verify every result yourself before the next step.
"""

PICKPLACE_V9_FIELD_HELP = {"instruction": (
    "Required. One plain command in the style of the native task instruction, sent verbatim to the policy, 1..2000 "
    "characters: the native instruction for the whole rest of the task, or the complete action on one object, naming "
    "the object and its destination by plain appearance and position; no fragments. Arm names or distances in the text "
    "are not constraints.")}

PICKPLACE_V9_EXAMPLES = [dict(observation_id="obs_1",
                              instruction="<one plain command in the style of the native task instruction>",
                              subtask_note="<which step this is and the expected end state>")]


# ---------------------------------------------------------------------------
# Modular gate registry (single source of truth for WALL-OSS & Atom gate capabilities)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GateSpec:
    """Declarative capability specification for one ``wall_oss.gate`` mode."""
    name: str
    family: str  # "wallx" (plain-instruction WALL-OSS modes) or "atom" (hierarchical StellarVLA-Atom modes)
    supervised: bool
    fixed_budget: bool
    requires_instruction: bool
    level_fields: bool = False
    motions_only: bool = False


GATE_SPECS = {
    spec.name: spec
    for spec in (
        GateSpec("none", family="wallx", supervised=False, fixed_budget=False, requires_instruction=False),
        GateSpec("naive_atomic_v1", family="wallx", supervised=True, fixed_budget=True, requires_instruction=True),
        GateSpec("pickplace_v9", family="wallx", supervised=True, fixed_budget=True, requires_instruction=True),
        GateSpec(atom_delegation_gate.GATE, family="atom", supervised=True, fixed_budget=True,
                 requires_instruction=False, level_fields=True, motions_only=False),
        GateSpec(atom_delegation_gate.GATE_L3L2, family="atom", supervised=True, fixed_budget=True,
                 requires_instruction=True, level_fields=False, motions_only=False),
        GateSpec(atom_delegation_gate.GATE_L1, family="atom", supervised=True, fixed_budget=True,
                 requires_instruction=False, level_fields=True, motions_only=True),
    )
}

GATES = tuple(GATE_SPECS)
WALLX_GATES = tuple(name for name, spec in GATE_SPECS.items() if spec.family == "wallx")
ATOM_GATES = tuple(name for name, spec in GATE_SPECS.items() if spec.family == "atom")
# Gates with the camera supervisor (runtime/policy/progress_monitor.py) and a call budget fixed by the run
# (max_policy_steps not published, a supplied value ignored). The StellarVLA-Atom gates keep all of their text
# in atom_delegation_gate.py.
SUPERVISED_GATES = tuple(name for name, spec in GATE_SPECS.items() if spec.supervised)


def gate_spec(gate):
    """Return the ``GateSpec`` for ``gate``, or None for an unknown gate name."""
    return GATE_SPECS.get(gate)


def _render(template, steps, every, streak, fraction):
    return template.replace("{fraction}", str(int(round(fraction * 100)))).format(steps=steps, every=every,
                                                                                 streak=streak)


def naive_atomic_v1(steps=400, every=64, streak=1, fraction=0.8):
    return _render(NAIVE_ATOMIC_V1, steps, every, streak, fraction)


def developer_naive_atomic_v1(steps=400, every=64, streak=1, fraction=0.8):
    return _render(DEVELOPER_NAIVE_ATOMIC_V1, steps, every, streak, fraction)


def pickplace_v9(steps=2000, every=64, streak=1, fraction=0.8):
    return _render(PICKPLACE_V9, steps, every, streak, fraction)


def developer_pickplace_v9(steps=2000, every=64, streak=1, fraction=0.8):
    return _render(DEVELOPER_PICKPLACE_V9, steps, every, streak, fraction)


def supervised(gate):
    """Whether calls at this gate run under the camera supervisor."""
    spec = GATE_SPECS.get(gate)
    return bool(spec and spec.supervised)


def tool_description(gate, call_budget=2000, monitor_every=64, monitor_streak=1, call_fraction=0.8,
                     atom=(32, "episode", "fixed", "send", "every")):
    """``atom`` = (policy steps between supervisor checks of a call with an Atom Task, wall_oss.atom_memory,
    wall_oss.atom_level_updates[, wall_oss.atom_global_task[, wall_oss.atom_l1_use[,
    wall_oss.atom_l1_post_close_steps[, wall_oss.atom_per_call_omit[, wall_oss.atom_l1_min_motions[,
    wall_oss.atom_l1_hold_steps[, wall_oss.atom_l1_whole_step in force[,
    wall_oss.atom_l1_whole_step_narrow_own]]]]]]]]); used by the Atom gates only (atom_per_call_omit changes the input
    schema and field help only, see ``field_help``; the last two elements exist only while whole-step / its narrowed
    own-step clause are in force, see ``atom_settings``)."""
    if gate == "naive_atomic_v1":
        return naive_atomic_v1(call_budget, monitor_every, monitor_streak, call_fraction)
    if gate == "pickplace_v9":
        return pickplace_v9(call_budget, monitor_every, monitor_streak, call_fraction)
    if gate == atom_delegation_gate.GATE:
        return atom_delegation_gate.tool_description(call_budget, monitor_every, monitor_streak, call_fraction,
                                                     *atom[:3])
    if gate == atom_delegation_gate.GATE_L3L2:
        return atom_delegation_gate.tool_description_l3l2(call_budget, monitor_every, monitor_streak, call_fraction,
                                                          atom[1])
    if gate == atom_delegation_gate.GATE_L1:
        # Every call at this gate sends an Atom Task, so the supervisor cadence is the Atom Task cadence.
        return atom_delegation_gate.tool_description_l1(call_budget, atom[0], monitor_streak, call_fraction, atom[1],
                                                        atom[3] if len(atom) > 3 else "send",
                                                        atom[4] if len(atom) > 4 else "every", atom[2],
                                                        atom[5] if len(atom) > 5 else 0,
                                                        atom[7] if len(atom) > 7 else 1,
                                                        atom[8] if len(atom) > 8 else 0, whole_step(atom),
                                                        whole_step_narrow_own(atom),
                                                        synergy=synergy_enabled(atom),
                                                        min_takeover=synergy_min_takeover(atom),
                                                        synergy_v4=synergy_v4_enabled(atom),
                                                        pareto_tier=pareto_tier(atom),
                                                        max_actor_calls=pareto_max_actor_calls(atom),
                                                        synergy_v6=synergy_v6_enabled(atom))
    return MECHANISM


def whole_step(atom):
    """wall_oss.atom_l1_whole_step in force, from an ``atom_settings`` tuple: False when not in force (the tuple then has
    9 elements, as without the option)."""
    return bool(len(atom) > 9 and atom[9])


def whole_step_narrow_own(atom):
    """wall_oss.atom_l1_whole_step_narrow_own from an ``atom_settings`` tuple: False when off (no element 10)."""
    return bool(len(atom) > 10 and atom[10])


def synergy_enabled(atom):
    """wall_oss.atom_synergy from an ``atom_settings`` tuple: False when off (no element 11)."""
    return bool(len(atom) > 11 and atom[11])


def synergy_min_takeover(atom):
    """wall_oss.monitor_min_takeover_steps from an ``atom_settings`` tuple when synergy is on (else 0)."""
    return int(atom[12]) if len(atom) > 12 and atom[11] else 0


def synergy_v4_enabled(atom):
    """wall_oss.atom_synergy_v4 from an ``atom_settings`` tuple: False when off (no element 13)."""
    return bool(len(atom) > 13 and atom[13])


def pareto_tier(atom):
    """wall_oss.atom_pareto_tier from an ``atom_settings`` tuple: None when unset (no element 14)."""
    return atom[14] if len(atom) > 14 else None


def pareto_max_actor_calls(atom):
    """wall_oss.atom_max_actor_calls from an ``atom_settings`` tuple: None when unset (no element 15)."""
    return atom[15] if len(atom) > 15 else None


def grasp_snap(atom):
    """wall_oss.atom_grasp_snap != off, from an ``atom_settings`` tuple: (largest shift m, proximity gate m), else None
    (no element 16)."""
    return tuple(atom[16]) if len(atom) > 16 and atom[16] else None


def synergy_v6_enabled(atom):
    """wall_oss.atom_synergy_v6 from an ``atom_settings`` tuple: False when off (no element 17)."""
    return bool(len(atom) > 17 and atom[17])


def fixed_budget(gate):
    """Whether the run fixes the per-call budget (max_policy_steps is then not published and is ignored)."""
    spec = GATE_SPECS.get(gate)
    return bool(spec and spec.fixed_budget)


def call_budget(settings, native_remaining=None, motions=1):
    """The per-call budget the run fixes, or None when the actor chooses max_policy_steps. Supervised gates:
    wall_oss.call_budget_fraction of the episode's remaining native budget, at most wall_oss.call_budget_max_steps.
    ``motions`` (wall_oss.atom_level_updates = gripper): a call with n motion items may use n times the single-motion
    cap, still within the same share of the remaining budget."""
    if not fixed_budget(settings.gate):
        return None
    cap = settings.call_budget_max_steps * motions
    if not isinstance(native_remaining, int):
        return cap
    return max(1, min(cap, int(native_remaining * settings.call_budget_fraction)))


def published_budget(settings):
    """The step number quoted in the tool text: the upper bound of a fixed call budget, else wall_oss.max_policy_steps."""
    return settings.call_budget_max_steps if fixed_budget(settings.gate) else settings.max_policy_steps


def requires_instruction(gate):
    """Gates at which the actor must write the policy instruction itself (atom_levels_v1 / atom_l1_v1 send level fields instead)."""
    spec = GATE_SPECS.get(gate)
    return bool(spec and spec.requires_instruction)


def level_fields(gate):
    """Whether the actor writes Atom task levels (sub_task, left_arm_motion, right_arm_motion; at atom_l1_v1 the two arm
    motions only) instead of instruction."""
    spec = GATE_SPECS.get(gate)
    return bool(spec and spec.level_fields)


def motions_only(gate):
    """Whether every call must give all levels: a Sub Task and an arm motion (atom_l1_v1)."""
    spec = GATE_SPECS.get(gate)
    return bool(spec and spec.motions_only)


def field_help(gate, updates="fixed", per_call_omit=True, min_motions=1, hold=0, whole_step=False, synergy=False,
               synergy_v4=False, synergy_v6=False):
    """Gate-specific overrides of robot_policy_delegate field help (empty for none). ``updates``:
    wall_oss.atom_level_updates (gate atom_l1_v1 with 'gripper' describes the motion list); ``per_call_omit``:
    wall_oss.atom_per_call_omit (false drops the omit_global_task help at gate atom_l1_v1); ``min_motions``:
    wall_oss.atom_l1_min_motions (2: next_motions is required); ``hold``: wall_oss.atom_l1_hold_steps (> 0: it may hold
    a hold item); ``whole_step`` (wall_oss.atom_l1_whole_step in force): the two arm fields without the grasp /
    withdrawal examples and the next_motions hold sentence for a step of a single motion; ``synergy``:
    wall_oss.atom_synergy; ``synergy_v4``: wall_oss.atom_synergy_v4; ``synergy_v6``: wall_oss.atom_synergy_v6."""
    if gate == "naive_atomic_v1":
        return dict(NAIVE_ATOMIC_V1_FIELD_HELP)
    if gate == "pickplace_v9":
        return dict(PICKPLACE_V9_FIELD_HELP)
    if gate == atom_delegation_gate.GATE:
        return dict(atom_delegation_gate.FIELD_HELP)
    if gate == atom_delegation_gate.GATE_L3L2:
        return dict(atom_delegation_gate.FIELD_HELP_L3L2)
    if gate == atom_delegation_gate.GATE_L1:
        if synergy_v6:
            help_l1 = dict(atom_delegation_gate.FIELD_HELP_L1_SYNERGY_V6)
            if not per_call_omit:
                help_l1.pop("omit_global_task", None)
            return help_l1
        if synergy_v4:
            help_l1 = dict(atom_delegation_gate.FIELD_HELP_L1_SYNERGY_V4)
            if not per_call_omit:
                help_l1.pop("omit_global_task", None)
            return help_l1
        if synergy:
            help_l1 = dict(atom_delegation_gate.FIELD_HELP_L1_SYNERGY)
            if not per_call_omit:
                help_l1.pop("omit_global_task", None)
            return help_l1
        if updates == "gripper" and min_motions == 2:
            help_l1 = dict(atom_delegation_gate.FIELD_HELP_L1_GRIPPER_MIN2 if hold
                           else atom_delegation_gate.FIELD_HELP_L1_GRIPPER_MIN2_NO_HOLD)
        else:
            help_l1 = dict(atom_delegation_gate.FIELD_HELP_L1_GRIPPER if updates == "gripper"
                           else atom_delegation_gate.FIELD_HELP_L1)
        if not per_call_omit:
            help_l1.pop("omit_global_task", None)
        if whole_step and updates == "gripper" and min_motions == 2 and hold:
            help_l1 = atom_delegation_gate.field_help_l1_whole(help_l1)
        return help_l1
    return {}


def examples(gate, updates="fixed", min_motions=1, hold=0, whole_step=False, synergy=False, synergy_v4=False):
    if gate == "naive_atomic_v1":
        return [dict(item) for item in NAIVE_ATOMIC_V1_EXAMPLES]
    if gate == "pickplace_v9":
        return [dict(item) for item in PICKPLACE_V9_EXAMPLES]
    if gate == atom_delegation_gate.GATE:
        return [dict(item) for item in atom_delegation_gate.EXAMPLES]
    if gate == atom_delegation_gate.GATE_L3L2:
        return [dict(item) for item in atom_delegation_gate.EXAMPLES_L3L2]
    if gate == atom_delegation_gate.GATE_L1:
        if synergy_v4:
            return [dict(item) for item in atom_delegation_gate.EXAMPLES_L1_SYNERGY_V4]
        if synergy:
            return [dict(item) for item in atom_delegation_gate.EXAMPLES_L1_SYNERGY]
        if updates == "gripper" and min_motions == 2 and hold:
            if whole_step:
                # wall_oss.atom_l1_whole_step in force: three motions of any kind, then the same hold-item example.
                return [dict(item) for item in atom_delegation_gate.EXAMPLES_L1_GRIPPER_WHOLE]
            # wall_oss.atom_l1_hold_steps > 0: a second example shows a grasp followed by a hold item.
            return [dict(item) for item in atom_delegation_gate.EXAMPLES_L1_GRIPPER_MIN2]
        return [dict(item) for item in (atom_delegation_gate.EXAMPLES_L1_GRIPPER if updates == "gripper"
                                        else atom_delegation_gate.EXAMPLES_L1)]
    return None


def _atom_l1_gripper(settings):
    """Gate atom_l1_v1 with adapter atom and atom_level_updates gripper; a missing attribute counts as another mode."""
    return (getattr(settings, "adapter", None) == "atom"
            and getattr(settings, "gate", None) == atom_delegation_gate.GATE_L1
            and getattr(settings, "atom_level_updates", None) == "gripper")


def replan_steps(settings):
    """Policy rows executed per inference: wall_oss.replan_steps, or when it is None (automatic) 24 at gate atom_l1_v1
    with adapter atom and atom_level_updates gripper and 16 otherwise."""
    value = getattr(settings, "replan_steps", None)
    if value is not None:
        return value
    return 24 if _atom_l1_gripper(settings) else 16


def atom_l1_monitor_every_chunks(settings):
    """Supervisor cadence (chunks) of a call that sends an Atom Task: wall_oss.atom_l1_monitor_every_chunks, or when it
    is None (automatic) 1 at gate atom_l1_v1 with adapter atom and atom_level_updates gripper and 2 otherwise."""
    value = getattr(settings, "atom_l1_monitor_every_chunks", 2)
    if value is not None:
        return value
    return 1 if _atom_l1_gripper(settings) else 2


def atom_l1_whole_step(settings):
    """Whether wall_oss.atom_l1_whole_step is in force: the option (default true) at gate atom_l1_v1 with adapter atom
    and atom_level_updates gripper, with atom_l1_min_motions 2, atom_l1_hold_steps > 0 and atom_l1_use not 'every'
    (automatic or suited). Everywhere else, and with an explicit atom_l1_use = every, the option has no effect; a
    missing attribute counts as off."""
    return (getattr(settings, "atom_l1_whole_step", False) is True and _atom_l1_gripper(settings)
            and getattr(settings, "atom_l1_min_motions", 1) == 2 and getattr(settings, "atom_l1_hold_steps", 0) > 0
            and getattr(settings, "atom_l1_use", None) != "every")


def atom_l1_use(settings):
    """wall_oss.atom_l1_use, or when it is None (automatic) 'suited' while whole-step is in force and 'every'
    otherwise."""
    value = getattr(settings, "atom_l1_use", None)
    if value is not None:
        return value
    return "suited" if atom_l1_whole_step(settings) else "every"


def atom_l1_whole_step_narrow_own(settings):
    """wall_oss.atom_l1_whole_step_narrow_own while whole-step is in force (the config requires it)."""
    return getattr(settings, "atom_l1_whole_step_narrow_own", False) is True and atom_l1_whole_step(settings)


def monitor_steps(settings):
    """Policy steps between two supervisor checks."""
    return settings.monitor_every_chunks * replan_steps(settings)


def atom_settings(settings):
    """(policy steps between supervisor checks of a call with an Atom Task, atom memory mode, atom level updates,
    atom global task, atom l1 use, atom l1 post-close steps, atom per-call omit, atom l1 min motions, policy steps of a
    hold item) for the Atom gates. Outside atom_level_updates = gripper the min motions and hold steps passed are 1 and
    0 (the texts of a single motion): there the config keeps them at their gripper defaults (2 and 24). atom l1 use is
    the value in force (``atom_l1_use``). While wall_oss.atom_l1_whole_step is in force (``atom_l1_whole_step``) one
    more element (True), and with wall_oss.atom_l1_whole_step_narrow_own another one (True); otherwise the tuple has 9
    elements, as without the options."""
    gripper = (motions_only(getattr(settings, "gate", None))
               and getattr(settings, "atom_level_updates", "fixed") == "gripper")
    atom = (atom_l1_monitor_every_chunks(settings) * replan_steps(settings),
            getattr(settings, "atom_memory", "delegation"), getattr(settings, "atom_level_updates", "fixed"),
            getattr(settings, "atom_global_task", "send"), atom_l1_use(settings),
            getattr(settings, "atom_l1_post_close_steps", 0), getattr(settings, "atom_per_call_omit", True),
            getattr(settings, "atom_l1_min_motions", 1) if gripper else 1,
            getattr(settings, "atom_l1_hold_steps", 0) if gripper else 0)
    if atom_l1_whole_step(settings):
        atom += (True,) + ((True,) if atom_l1_whole_step_narrow_own(settings) else ())
    if getattr(settings, "atom_synergy", False):
        atom += (False,) * max(0, 11 - len(atom)) + (True, int(getattr(settings, "monitor_min_takeover_steps", 0)))
        if getattr(settings, "atom_synergy_v4", False):
            atom += (True,)
            tier = getattr(settings, "atom_pareto_tier", None)
            if tier is not None:
                atom += (tier, getattr(settings, "atom_max_actor_calls", None))
    if gripper and getattr(settings, "atom_grasp_snap", "off") != "off":
        # wall_oss.atom_grasp_snap != off adds element 16 (the grasp point fields): (largest shift in metres, proximity
        # gate in metres, 0 = none), stated in the field help; elements 9..15 are padded with their off values when the
        # options above are off. Absent otherwise (see grasp_snap).
        atom += (False, False, False, 0, False, None, None)[max(0, len(atom) - 9):] + (
            (float(getattr(settings, "atom_grasp_snap_max_shift_m", 0.10)),
             float(getattr(settings, "atom_grasp_snap_near_m", 0.0))),)
    if getattr(settings, "atom_synergy_v6", False):
        atom += (False, False, False, 0, False, None, None, None)[max(0, len(atom) - 9):] + (True,)
    return atom


def developer_instructions(config):
    """Startup guidance appended to the actor instructions, or empty."""
    if not config.features.wall_oss or not supervised(config.wall_oss.gate):
        return ""
    if "robot_policy_delegate" in config.features.disabled_tools:
        return ""
    settings = config.wall_oss
    if settings.gate == "naive_atomic_v1":
        return developer_naive_atomic_v1(published_budget(settings), monitor_steps(settings),
                                         settings.monitor_takeover_consecutive, settings.call_budget_fraction)
    if settings.gate == atom_delegation_gate.GATE:
        return atom_delegation_gate.developer_text(published_budget(settings), monitor_steps(settings),
                                                   settings.monitor_takeover_consecutive, settings.call_budget_fraction,
                                                   *atom_settings(settings)[:3])
    if settings.gate == atom_delegation_gate.GATE_L3L2:
        return atom_delegation_gate.developer_text_l3l2(published_budget(settings), monitor_steps(settings),
                                                        settings.monitor_takeover_consecutive,
                                                        settings.call_budget_fraction, atom_settings(settings)[1])
    if settings.gate == atom_delegation_gate.GATE_L1:
        atom = atom_settings(settings)
        every, memory, updates, global_task, use, post_close, _, min_motions, hold = atom[:9]
        return atom_delegation_gate.developer_text_l1(published_budget(settings), every,
                                                      settings.monitor_takeover_consecutive,
                                                      settings.call_budget_fraction, memory, global_task, use, updates,
                                                      post_close, min_motions, hold, whole_step(atom),
                                                      whole_step_narrow_own(atom),
                                                      synergy=synergy_enabled(atom),
                                                      min_takeover=synergy_min_takeover(atom),
                                                      synergy_v4=synergy_v4_enabled(atom),
                                                      pareto_tier=pareto_tier(atom),
                                                      max_actor_calls=pareto_max_actor_calls(atom),
                                                      synergy_v6=synergy_v6_enabled(atom))
    return developer_pickplace_v9(published_budget(settings), monitor_steps(settings),
                                  settings.monitor_takeover_consecutive, settings.call_budget_fraction)
