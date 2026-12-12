"""Delegation gate for whole-subtask policy delegation: when the actor should hand over to WALL-OSS.

The gate is prompt-level only. The actor decides from the tool description and
the startup guidance; the Harness never routes on its behalf. ``wall_oss.gate``
selects the text:

* ``none`` (default): a neutral description of the mechanism and no guidance.
  The actor may omit ``instruction`` (the native task instruction is sent) and
  chooses ``max_policy_steps`` (default ``wall_oss.default_policy_steps``, at
  most ``wall_oss.max_policy_steps``). No supervisor runs.
* ``pickplace_v9``: the actor writes the policy instruction itself: the native
  task instruction for the whole rest of the task when no decision is needed in
  between, otherwise the complete action on one object (or on the objects the
  task instruction handles together); never a fragment or a correction. The
  description keeps only facts about the policy (closed loop, trained on whole
  tasks, no reading or reasoning, empty memory), the instruction format and the
  instant-fail-rule step, with no concrete examples. The actor does not choose a
  budget: a call may use at most ``wall_oss.call_budget_fraction`` of the
  episode's remaining native budget (at most ``wall_oss.call_budget_max_steps``),
  so a failed call leaves the actor a reserve, and the same step may be
  re-issued once. A camera supervisor (runtime/policy/progress_monitor.py)
  checks the call every ``wall_oss.monitor_every_chunks`` chunks with the head
  camera at the call start and at the last few checks, the current three
  cameras and the budget used, and ends the call when the subtask is done
  (``monitor_done``) or after ``wall_oss.monitor_takeover_consecutive``
  checks in a row find that progress is not as expected (``monitor_takeover``).

Every delegation and its outcome are logged by runtime/policy/delegation.py so
the quality of the gate can be measured offline.
"""
from . import atom_delegation_gate

MECHANISM = (
    "Delegate a whole subtask to the WALL-OSS-1.0-lite vision-language-action policy (dual-arm, native "
    "end-effector pose chunks). It runs closed-loop from current three-camera RGB and end-effector state: "
    "infer a chunk, execute up to replan_steps native steps, repeat, until max_policy_steps, the episode ends, "
    "a policy error or timeout, a rejected/failed chunk or a safety stop. Control then returns to you with a "
    "compact receipt and the final observation. Every executed row is one official native step from the "
    "episode budget; the receipt never reports task success.")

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

GATES = ("none", "pickplace_v9", "atom_levels_v1", "atom_l3l2_v1", "atom_l1_v1")
# Gates with the camera supervisor (runtime/policy/progress_monitor.py) and a call budget fixed by the run
# (max_policy_steps not published, a supplied value ignored). The StellarVLA-Atom gates atom_levels_v1 (actor-chosen task
# levels), atom_l3l2_v1 (one instruction as the Sub Task) and atom_l1_v1 (single arm motions, only where needed) keep all
# of their text in atom_delegation_gate.py.
SUPERVISED_GATES = ("pickplace_v9", "atom_levels_v1", "atom_l3l2_v1", "atom_l1_v1")


def _render(template, steps, every, streak, fraction):
    return template.replace("{fraction}", str(int(round(fraction * 100)))).format(steps=steps, every=every,
                                                                                 streak=streak)


def pickplace_v9(steps=2000, every=64, streak=1, fraction=0.8):
    return _render(PICKPLACE_V9, steps, every, streak, fraction)


def developer_pickplace_v9(steps=2000, every=64, streak=1, fraction=0.8):
    return _render(DEVELOPER_PICKPLACE_V9, steps, every, streak, fraction)


def supervised(gate):
    """Whether calls at this gate run under the camera supervisor."""
    return gate in SUPERVISED_GATES


def tool_description(gate, call_budget=2000, monitor_every=64, monitor_streak=1, call_fraction=0.8,
                     atom=(32, "episode", "fixed", "send", "every")):
    """``atom`` = (policy steps between supervisor checks of a call with an Atom Task, wall_oss.atom_memory,
    wall_oss.atom_level_updates[, wall_oss.atom_global_task[, wall_oss.atom_l1_use[,
    wall_oss.atom_l1_post_close_steps[, wall_oss.atom_per_call_omit[, wall_oss.atom_l1_min_motions[,
    wall_oss.atom_l1_hold_steps[, wall_oss.atom_l1_whole_step in force[,
    wall_oss.atom_l1_whole_step_narrow_own]]]]]]]]); used by the Atom gates only (atom_per_call_omit changes the input
    schema and field help only, see ``field_help``; the last two elements exist only while whole-step / its narrowed
    own-step clause are in force, see ``atom_settings``)."""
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
                                                        whole_step_narrow_own(atom))
    return MECHANISM


def whole_step(atom):
    """wall_oss.atom_l1_whole_step in force, from an ``atom_settings`` tuple: False when not in force (the tuple then has
    9 elements, as without the option)."""
    return bool(len(atom) > 9 and atom[9])


def whole_step_narrow_own(atom):
    """wall_oss.atom_l1_whole_step_narrow_own from an ``atom_settings`` tuple: False when off (no element 10)."""
    return bool(len(atom) > 10 and atom[10])


def fixed_budget(gate):
    """Whether the run fixes the per-call budget (max_policy_steps is then not published and is ignored)."""
    return supervised(gate)


def call_budget(settings, native_remaining=None, motions=1):
    """The per-call budget the run fixes, or None when the actor chooses max_policy_steps. pickplace_v9:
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
    """Gates at which the actor must write the policy instruction itself (atom_levels_v1 sends level fields instead)."""
    return gate in ("pickplace_v9", atom_delegation_gate.GATE_L3L2)


def level_fields(gate):
    """Whether the actor writes Atom task levels (sub_task, left_arm_motion, right_arm_motion; at atom_l1_v1 the two arm
    motions only) instead of instruction."""
    return gate in (atom_delegation_gate.GATE, atom_delegation_gate.GATE_L1)


def motions_only(gate):
    """Whether every call must give all levels: a Sub Task and an arm motion (atom_l1_v1)."""
    return gate == atom_delegation_gate.GATE_L1


def field_help(gate, updates="fixed", per_call_omit=True, min_motions=1, hold=0, whole_step=False):
    """Gate-specific overrides of robot_policy_delegate field help (empty for none). ``updates``:
    wall_oss.atom_level_updates (gate atom_l1_v1 with 'gripper' describes the motion list); ``per_call_omit``:
    wall_oss.atom_per_call_omit (false drops the omit_global_task help at gate atom_l1_v1); ``min_motions``:
    wall_oss.atom_l1_min_motions (2: next_motions is required); ``hold``: wall_oss.atom_l1_hold_steps (> 0: it may hold
    a hold item); ``whole_step`` (wall_oss.atom_l1_whole_step in force): the two arm fields without the grasp /
    withdrawal examples and the next_motions hold sentence for a step of a single motion."""
    if gate == atom_delegation_gate.GATE:
        return dict(atom_delegation_gate.FIELD_HELP)
    if gate == atom_delegation_gate.GATE_L3L2:
        return dict(atom_delegation_gate.FIELD_HELP_L3L2)
    if gate == atom_delegation_gate.GATE_L1:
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
    return dict(PICKPLACE_V9_FIELD_HELP) if gate == "pickplace_v9" else {}


def examples(gate, updates="fixed", min_motions=1, hold=0, whole_step=False):
    if gate == atom_delegation_gate.GATE:
        return [dict(item) for item in atom_delegation_gate.EXAMPLES]
    if gate == atom_delegation_gate.GATE_L3L2:
        return [dict(item) for item in atom_delegation_gate.EXAMPLES_L3L2]
    if gate == atom_delegation_gate.GATE_L1:
        if updates == "gripper" and min_motions == 2 and hold:
            if whole_step:
                # wall_oss.atom_l1_whole_step in force: three motions of any kind, then the same hold-item example.
                return [dict(item) for item in atom_delegation_gate.EXAMPLES_L1_GRIPPER_WHOLE]
            # wall_oss.atom_l1_hold_steps > 0: a second example shows a grasp followed by a hold item.
            return [dict(item) for item in atom_delegation_gate.EXAMPLES_L1_GRIPPER_MIN2]
        return [dict(item) for item in (atom_delegation_gate.EXAMPLES_L1_GRIPPER if updates == "gripper"
                                        else atom_delegation_gate.EXAMPLES_L1)]
    return [dict(item) for item in PICKPLACE_V9_EXAMPLES] if gate == "pickplace_v9" else None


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
    return atom


def developer_instructions(config):
    """Startup guidance appended to the actor instructions, or empty."""
    if not config.features.wall_oss or config.wall_oss.gate not in SUPERVISED_GATES:
        return ""
    if "robot_policy_delegate" in config.features.disabled_tools:
        return ""
    settings = config.wall_oss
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
                                                      whole_step_narrow_own(atom))
    return developer_pickplace_v9(published_budget(settings), monitor_steps(settings),
                                  settings.monitor_takeover_consecutive, settings.call_budget_fraction)
