"""Gates for StellarVLA-Atom: what the actor (and the camera supervisor) is told when the actor delegates to Atom.

* ``atom_levels_v1`` (``wall_oss.instruction_levels = model_choice``): the actor chooses the Sub Task and per-arm Atom
  Task texts; with ``wall_oss.atom_level_updates = supervisor`` the supervisor may advance the arm motions in a call.
* ``atom_l3l2_v1`` (``wall_oss.instruction_levels = l3_l2``): the actor writes one instruction, sent as the Sub Task
  under the native task instruction (no Atom Task, no level choice).
* ``atom_l1_v1`` (``wall_oss.instruction_levels = model_choice``): the actor plans and the policy executes: the actor
  decides objects, places and order and hands every simple or clearly defined arm motion to the policy, one motion per
  call, keeping for its own tools only motions that need reasoning or exact numbers; every call sends all three levels:
  the native task instruction, the actor's Sub Task (the step the motion belongs to) and the per-arm Atom Task. With
  ``wall_oss.atom_global_task = omit`` the native task instruction is not sent as the Global Task, and only the
  sentences that say what a call sends change (``POLICY_L1_OMIT``, ``LEVELS_L1_OMIT``, ``DEVELOPER_L1_SENT``).
  With ``wall_oss.atom_l1_use = suited`` the actor works with its own tools and hands over only the motions the
  policy is suited to (``USE_L1_SUITED``, ``DEVELOPER_L1_SUITED``); the call format and everything else stay the
  same. With ``wall_oss.atom_level_updates = gripper`` a call carries the motions of one step in order (``next_motions``)
  and the run switches to the next one at a gripper event (``*_GRIPPER`` texts; runtime/policy/gripper_events.py).
  Gripper only, earlier-harness behaviour and the gripper defaults: with ``wall_oss.atom_l1_min_motions = 2`` every
  call gives at least two motions, and with ``wall_oss.atom_l1_hold_steps > 0`` as well the second may be a hold item
  when nothing follows the first within the call (``_LIST_MIN2``, ``*_MIN2``). With ``wall_oss.atom_l1_whole_step``
  (the default there, with ``atom_l1_use`` automatic = suited) the actor hands over a manipulation step whole, as one
  ordered motion list per call, and the texts describe a policy that does no reasoning (``WHOLE_STEP_*``); with
  ``wall_oss.atom_l1_whole_step_narrow_own`` as well their own-step sentence keeps only the condition on the step's
  course (``WHOLE_STEP_NARROW_OWN_*``). Execution is the same either way.

Both require ``wall_oss.adapter = atom``. Every sentence the actor or the supervisor reads about the Atom policy lives in
this file, so the text can be reviewed without touching the WALL-OSS gate (``delegation_gate.py``).

The text states facts only. Code facts are from the StellarVLA-Atom repository (f2228b0); label facts are measured on
the training labels (``robodojo_sim_arx_x5/meta/lang_l1.jsonl`` / ``lang_l2.jsonl``, 3,500 demonstrations, 25 fps,
sha256 equal to ``scripts/refiner/manifests/patch.sha256``):

* three text levels Global Task / Sub Task / Atom Task (``wall_x/model/core/atom_memory.py`` task_block); the Global
  Task strings are the native task instructions verbatim;
* Sub Task: a median of 4 steps per demonstration; 92 % name one object; most start 'Place the' (44 %), 'Pick up',
  'Press the', 'Put the', 'Insert the'; 69 / 97 / 211 frames (10 / 50 / 90 %);
* Atom Task: per-arm segments cut at gripper close and open events (labelling prompt), so the approach and the closing
  are one 'Grasp the ...' motion (83 % of grasp segments), carry-and-release one 'Place the ...' (or a specific verb),
  and the withdrawal one 'Move the empty gripper ...' / 'Withdraw the empty gripper ...'; texts name the gripper or the
  object, the arm in 4 %; 30 / 41 / 76 frames for a labelled motion; a step spans a median of 3 motions (``l1_refs``);
* an idle arm has no text and ``atoms.cut_atoms`` / ``atom_memory.atom_text`` write it as 'Keep still'; one arm keeps
  still in 62 % of the training atoms; a held object kept still is labelled 'Hold the ... steady ...';
* each level dropped independently with p = 0.2 (``workspace/robodojo/atoms_base_gpt_61_sol_relabeled_50k.yml``,
  ``atom_dataset.drop_task_levels``): all three present in 0.8^3 = 51 % of samples;
* memory: head camera every 4 steps over the last 60 steps, plus first frames of earlier atoms
  (``atom_memory.recent_frames`` / ``long_term_pool``); one policy step is one 25 Hz native step and one label frame.

No benchmark task or object is named and no rule is derived from earlier results, with one exception: the statement
of which motions the policy is suited to under ``wall_oss.atom_l1_use = suited`` (loose end tolerance against a fit
or an alignment) summarises measured single-object results of the checkpoint "55k pretrain, RoboDojo 50k finetune"
(2026-11-28), written at the level of the motion and not of a task. Procedural sentences shared with
``pickplace_v9`` are copied verbatim (a test keeps them identical); the supervisor, budget and stop reasons are the
``pickplace_v9`` mechanism.
"""

GATE = "atom_levels_v1"
GATE_L3L2 = "atom_l3l2_v1"
GATE_L1 = "atom_l1_v1"
from copy import deepcopy

# Shared by both gates: what the policy reads and how its demonstrations were cut into steps.
_POLICY_HEAD = ("Hand both arms to a learned visuomotor policy (StellarVLA-Atom). It runs closed-loop from the current "
                "camera images, the gripper poses, recent head-camera images and ")
_STEP = ("a demonstration is cut into a few consecutive steps, median 4, usually one object handled, typically 70 to "
         "210 policy steps, written like 'Place the <object> on the <place>.' or 'Press the <object>.'")

POLICY = (
    _POLICY_HEAD + "up to three text levels. It was trained on demonstrations of whole tasks whose text always described "
    "the current moment: Global Task, the episode's task instruction; Sub Task, the step in progress (" + _STEP + "); "
    "Atom Task, each arm's current motion, cut where its gripper closes or opens, typically 30 to 75 policy steps, so a "
    "step spans about 3 motions of the two arms. Motions are written without naming the arm, like 'Grasp the <object> on "
    "the <place>.' (approach and close), 'Place the <object> in the <place>.' (carry, set down and open), 'Move the "
    "empty gripper away from the <object>.' (withdraw) or 'Hold the <object> steady above the <place>.'; an arm without "
    "a motion of its own is told 'Keep still', as one of the two arms is in most training motions. In training each "
    "level was left out independently with probability 0.2, so every combination occurs; all three together (about "
    "half of the samples) is the most common. ")

_LEVELS_HEAD = (
    "In a call the Global Task is always this episode's native task instruction. You add sub_task (a Sub Task), "
    "left_arm_motion and/or right_arm_motion (an Atom Task; an arm you leave out is told 'Keep still'), both, or neither, "
    "each as one sentence in the style above, naming objects by plain appearance. ")
LEVELS = {
    "fixed": _LEVELS_HEAD + "Your texts stay fixed until the call returns. ",
    "supervisor": _LEVELS_HEAD + (
        "Your Sub Task stays fixed until the call returns. When you give a Sub Task and arm motions, the supervisor may "
        "replace the arm motions with the next motions of that step at its checks (each replacement is listed in the "
        "receipt); otherwise your texts stay fixed. "),
}

MEMORY = {
    "episode": ("Memory: the head camera over the last 60 steps the policy ran without interruption and, carried over "
                "from earlier calls of this episode, head-camera images from where those calls started and ended (the "
                "latest 10 at most); what your own actions did between calls is not in it. "),
    "delegation": "Memory: the head camera over the last 60 steps of this call; it is empty at every call start. ",
}

# Verbatim from delegation_gate.PICKPLACE_V9 (tests/test_atom_levels.py checks they stay identical).
TASK_RULE = ("Do a step yourself when breaking a task rule there fails the episode at once (read the task rules, e.g. a "
             "height limit), and delegate at most its coarse object moves. ")
STOPPING = (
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
# Atom-specific: what 'done' means for the supervisor and its cadence when an Atom Task is sent.
SUPERVISOR_TARGET = {
    "fixed": ("The supervisor judges the most specific text you gave (the arm motions, else the Sub Task, else the task) "
              "and checks every {every_l1} policy steps when you give an arm motion. "),
    "supervisor": ("The supervisor judges the most specific text you gave (the arm motions, else the Sub Task, else the "
                   "task), but the Sub Task when you give both, and checks every {every_l1} policy steps when you give an "
                   "arm motion. "),
}

DEVELOPER = """
## Policy delegation with task levels (StellarVLA-Atom)
robot_policy_delegate gives both arms to a learned policy trained on demonstrations whose text always described the current moment on three levels: the task (always sent), the step in progress (sub_task, usually one object handled, typically 70 to 210 policy steps) and each arm's current motion (left_arm_motion / right_arm_motion, cut where the gripper closes or opens, typically 30 to 75 policy steps; an arm left out is told 'Keep still'). Each level was absent from about a fifth of the training samples. Choose which levels to give, and their text, from what you observe; {updates}{memory}Do a step under an instant-fail task rule yourself. A camera supervisor ends the call when the most specific text you gave looks done (monitor_done) or after {streak} consecutive check(s) with progress not as expected (monitor_takeover), otherwise after at most {fraction}% of the remaining native step budget (at most {steps} steps), keeping you a reserve; you do not choose a budget. Verify every result yourself before the next step.
"""

DEVELOPER_UPDATES = {
    "fixed": "the texts stay fixed until the call returns. ",
    "supervisor": ("the Sub Task stays fixed until the call returns, and with a Sub Task and arm motions the supervisor may "
                   "advance the arm motions within that step (it then judges the Sub Task). "),
}

DEVELOPER_MEMORY = {
    "episode": "Its memory carries head-camera images from earlier calls of this episode, not your own actions. ",
    "delegation": "Its memory is empty at every call start. ",
}

FIELD_HELP = {
    "sub_task": ("Optional Sub Task (the step in progress): one sentence, 1..300 characters, naming the object and where "
                 "it goes by plain appearance, e.g. 'Place the <object> on the <place>.' Omit for no Sub Task."),
    "left_arm_motion": ("Optional Atom Task for the left arm: its current motion as one sentence, 1..300 characters, "
                        "without naming the arm, e.g. 'Grasp the <object> on the <place>.' or 'Move the empty gripper "
                        "away from the <object>.' If only the right arm has a motion, the left arm is told 'Keep still'. "
                        "Omit both arm fields for no Atom Task."),
    "right_arm_motion": ("Optional Atom Task for the right arm: its current motion as one sentence, 1..300 characters, "
                         "without naming the arm, e.g. 'Place the <object> in the <place>.' or 'Hold the <object> steady "
                         "above the <place>.' If only the left arm has a motion, the right arm is told 'Keep still'. Omit "
                         "both arm fields for no Atom Task."),
}

LEVEL_FIELDS = ("sub_task", "left_arm_motion", "right_arm_motion")
MAX_LEVEL_CHARS = 300

EXAMPLES = [dict(observation_id="obs_1", sub_task="<the step in progress>",
                 left_arm_motion="<the current motion of the left arm>",
                 subtask_note="<which step this is and the expected end state>")]

# Camera supervisor, wall_oss.atom_level_updates = supervisor: appended to its question at the checks of a call that
# sends a Sub Task and arm motions (runtime/policy/progress_monitor.py parses next_motion).
SUPERVISOR_MOTIONS = """The policy is also told one current motion per arm (the sub-instruction above is the step it belongs to): {motions}
Each motion was cut where that arm's gripper closes or opens and typically takes 30 to 75 policy steps. When an arm's motion is complete and the sub-instruction is not done, give the next motions with verdict normal by adding "next_motion": {{"left": "<sentence>" | null, "right": "<sentence>" | null}} to the JSON (null = that arm keeps still; repeat a motion that is still in progress). Write each like the policy's training labels, one motion per arm without naming the arm, objects by plain appearance: 'Grasp the <object> on the <place>.' (approach and close), 'Place the <object> in the <place>.' (carry, set down and open), 'Move the empty gripper away from the <object>.' (withdraw), 'Hold the <object> steady above the <place>.' Leave next_motion out while the current motions are still in progress, and with done or takeover."""

# ---------------------------------------------------------------- gate atom_l3l2_v1: one instruction as the Sub Task
POLICY_L3L2 = (
    _POLICY_HEAD + "two text levels: the episode's task instruction (always sent) and your instruction as the step in "
    "progress. It was trained on demonstrations of whole tasks whose step text always described the step in progress: "
    + _STEP + "; in training the step text was left out with probability 0.2. ")
LEVELS_L3L2 = (
    "Instruction: the step in progress as one sentence in that style, naming the object and where it goes by plain "
    "appearance; it is sent with the task instruction (the task instruction itself sends the task alone) and stays fixed "
    "until the call returns. ")
DEVELOPER_L3L2 = """
## Policy delegation (StellarVLA-Atom)
robot_policy_delegate gives both arms to a learned policy trained on demonstrations whose text described the task (always sent) and the step in progress (your instruction: usually one object handled, typically 70 to 210 policy steps, one sentence naming the object and where it goes). {memory}Do a step under an instant-fail task rule yourself. A camera supervisor ends the call when the step looks done (monitor_done) or after {streak} consecutive check(s) with progress not as expected (monitor_takeover), otherwise after at most {fraction}% of the remaining native step budget (at most {steps} steps), keeping you a reserve; you do not choose a budget. Verify every result yourself before the next step.
"""
FIELD_HELP_L3L2 = {"instruction": (
    "Required. The step in progress as one sentence, 1..2000 characters, naming the object and where it goes by plain "
    "appearance, e.g. 'Place the <object> on the <place>.'; sent with the episode's task instruction (the task "
    "instruction itself sends the task alone).")}
EXAMPLES_L3L2 = [dict(observation_id="obs_1", instruction="<the step in progress>",
                      subtask_note="<which step this is and the expected end state>")]

# ---------------------------------------------------------------- gate atom_l1_v1: the actor plans, the policy executes
_MOTION = ("an arm's motion is cut where its gripper closes or opens, typically 30 to 75 policy steps, and written without "
           "naming the arm, like 'Grasp the <object> on the <place>.' (approach and close), 'Place the <object> in the "
           "<place>.' (carry, set down and open), 'Move the empty gripper away from the <object>.' (withdraw) or 'Hold "
           "the <object> steady above the <place>.'; an arm without a motion of its own is told 'Keep still', as one of "
           "the two arms is in most training motions")
# wall_oss.atom_global_task: 'send' = the native task instruction travels as the Global Task; 'omit' = the policy reads
# only the actor's Sub Task and arm motions. Only the sentences about what a call sends differ between the two.
_POLICY_L1_HEAD = ("Hand both arms to a learned visuomotor policy (StellarVLA-Atom) for one arm motion. It runs "
                   "closed-loop from the current camera images, the gripper poses, recent head-camera images and ")
_POLICY_L1_BODY = (
    " text levels. It was trained on demonstrations of whole tasks whose text always described the current moment on "
    "all three: the episode's task instruction; the step in progress (" + _STEP + "); and each arm's current motion ("
    + _MOTION + "). A step spans about 3 motions of the two arms. ")
POLICY_L1 = _POLICY_L1_HEAD + "three" + _POLICY_L1_BODY
POLICY_L1_OMIT = _POLICY_L1_HEAD + "two" + _POLICY_L1_BODY
USE_L1 = (
    "You plan and the policy executes. You decide the objects, the places and the order, read, count and reason where "
    "the task needs it, and check every result; the arm motions themselves go to the policy, one motion per call. Hand "
    "over every motion that is simple or clearly defined: a single trajectory that needs no reasoning once you have "
    "named the object and the place, such as a grasp, a carry and set-down, a withdrawal or a hold. Keep for your own "
    "tools only a motion that cannot be told in one such sentence: one whose target must be computed or given as exact "
    "numbers. After a call that failed (monitor_takeover, a safety stop, or a result you find wrong), you may re-issue "
    "the same motion once in the same wording; otherwise finish that motion yourself and hand over the next one. ")
# wall_oss.atom_l1_use = suited: the actor keeps working with its own tools and hands over the motions the policy is
# suited to. Only this paragraph (and DEVELOPER_L1_SUITED) differs from the 'every' text.
USE_L1_SUITED = (
    "You plan and work with your own tools, and you hand single arm motions to the policy where it is suited, one motion "
    "per call. You decide the objects, the places and the order, read, count and reason where the task needs it, and "
    "check every result. The policy is suited to a motion with a loose end tolerance: a grasp of an object that lies or "
    "stands free, a carry and set-down in or on a place clearly larger than the object, a withdrawal or a hold; hand "
    "these over. It is less reliable the tighter the end state is, and unreliable where the end state needs a fit or an "
    "alignment: an insertion into an opening about the size of the object, or a set-down that needs a particular "
    "orientation of the object; do these yourself, as well as a motion whose target must be computed or given as exact "
    "numbers. After a call that failed (monitor_takeover, a safety stop, or a result you find wrong), you may re-issue "
    "the same motion once in the same wording; otherwise finish that motion yourself. ")
_LEVELS_L1_BODY = (
    "sub_task, the step this motion belongs to, and left_arm_motion and/or right_arm_motion, the motion itself, each as "
    "one sentence in the styles above, naming objects by plain appearance; an arm you leave out is told 'Keep still'. "
    "Keep the sub_task wording unchanged across the calls of one step. One call is one motion per arm, and your texts "
    "stay fixed until the call returns. ")
LEVELS_L1 = "Every call sends all three levels. The task instruction is added for you; you give " + _LEVELS_L1_BODY
LEVELS_L1_OMIT = ("Every call sends two levels. The policy does not receive the task instruction, so the sub_task has to "
                  "name the object and the destination by itself; you give " + _LEVELS_L1_BODY)
SUPERVISOR_TARGET_L1 = "The supervisor judges the arm motions you gave, not the whole step."
DEVELOPER_L1 = """
## Arm motions by a learned policy (StellarVLA-Atom)
You plan and the policy executes. Decide the objects, the places and the order yourself, then hand each arm motion to robot_policy_delegate, one motion per call. Every call gives the step the motion belongs to (sub_task: usually one object handled, like 'Place the <object> on the <place>.'; keep its wording across the calls of one step) and the motion itself (left_arm_motion / right_arm_motion: cut where the gripper closes or opens, typically 30 to 75 policy steps, like 'Grasp the <object> on the <place>.'; an arm left out is told 'Keep still'){sent} Hand over every motion that is simple or clearly defined: a single trajectory that needs no reasoning once the object and the place are named. Use your own tools only for a motion whose target must be computed or given as exact numbers, and to finish a motion the policy failed at after one retry in the same wording. {memory}Do a step under an instant-fail task rule yourself. A camera supervisor ends the call when the motion looks done (monitor_done) or after {streak} consecutive check(s) with progress not as expected (monitor_takeover), otherwise after at most {fraction}% of the remaining native step budget (at most {steps} steps); you do not choose a budget. Verify every result yourself before the next step.
"""
DEVELOPER_L1_SUITED = """
## Arm motions by a learned policy (StellarVLA-Atom)
You plan and work with your own tools, and you hand single arm motions to robot_policy_delegate where the policy is suited, one motion per call. Every call gives the step the motion belongs to (sub_task: usually one object handled, like 'Place the <object> on the <place>.'; keep its wording across the calls of one step) and the motion itself (left_arm_motion / right_arm_motion: cut where the gripper closes or opens, typically 30 to 75 policy steps, like 'Grasp the <object> on the <place>.'; an arm left out is told 'Keep still'){sent} Hand over a motion with a loose end tolerance: a grasp of an object that lies or stands free, a carry and set-down in or on a place clearly larger than the object, a withdrawal or a hold. Do a motion yourself when its end state needs a fit or an alignment (an insertion into an opening about the size of the object, a set-down that needs a particular orientation of the object) or when its target must be computed or given as exact numbers, and to finish a motion the policy failed at after one retry in the same wording. {memory}Do a step under an instant-fail task rule yourself. A camera supervisor ends the call when the motion looks done (monitor_done) or after {streak} consecutive check(s) with progress not as expected (monitor_takeover), otherwise after at most {fraction}% of the remaining native step budget (at most {steps} steps); you do not choose a budget. Verify every result yourself before the next step.
"""
DEVELOPER_L1_SENT = {
    "send": "; the task instruction is always sent with them, so the policy reads all three levels it was trained on.",
    "omit": ("; the task instruction is not sent, so the policy reads only these two levels and the sub_task has to name "
             "the object and the destination by itself."),
}
FIELD_HELP_L1 = {
    "sub_task": ("Required. The step in progress this motion belongs to: one sentence, 1..300 characters, naming the "
                 "object and where it goes by plain appearance, e.g. 'Place the <object> on the <place>.' Keep the same "
                 "wording across the calls of one step."),
    "left_arm_motion": ("The left arm's motion as one sentence, 1..300 characters, without naming the arm, e.g. 'Grasp "
                        "the <object> on the <place>.' or 'Move the empty gripper away from the <object>.' If only the "
                        "right arm has a motion, the left arm is told 'Keep still'. Give at least one of the two arm "
                        "fields."),
    "right_arm_motion": ("The right arm's motion as one sentence, 1..300 characters, without naming the arm, e.g. 'Place "
                         "the <object> in the <place>.' or 'Hold the <object> steady above the <place>.' If only the left "
                         "arm has a motion, the right arm is told 'Keep still'. Give at least one of the two arm fields."),
    "omit_global_task": ("Optional boolean. When true, the policy reads only your sub_task and arm motions without the "
                         "episode's overall task instruction — use for out-of-order or custom intermediate steps."),
}
L1_FIELDS = ("sub_task", "left_arm_motion", "right_arm_motion")
EXAMPLES_L1 = [dict(observation_id="obs_1", sub_task="<the step in progress>",
                    left_arm_motion="<the motion of the left arm>",
                    subtask_note="<which motion this is and the expected end state>")]


# ------------------------------------------- gate atom_l1_v1, wall_oss.atom_level_updates = gripper: a motion list per call
# A call carries the motions of one step in order (the arm fields as the first motion, next_motions for up to three more)
# and declares per arm and motion the gripper change that ends it (left_arm_ends_on / right_arm_ends_on: close, open or
# none); the run switches to the next motion when every arm declared close or open has made that change (the event the
# training motions were cut at) and returns after the last one. Only the sentences that state the call format, the use
# paragraph's "one motion per call", the supervisor target and the field help / example differ from the one-motion text;
# the training facts, the memory, the task-rule and stopping sentences are unchanged.
def _swap(text, *pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise AssertionError("atom_delegation_gate: sentence to replace not found once: " + old)
        text = text.replace(old, new)
    return text


_RETRY = ("you may re-issue the same motion once in the same wording; otherwise finish that motion yourself",
          "you may re-issue the motions that are not done once in the same wording; otherwise finish the current motion "
          "yourself")
_POLICY_L1_HEAD_GRIPPER = _swap(_POLICY_L1_HEAD, ("for one arm motion.", "for the arm motions of one step, in order."))
USE_L1_GRIPPER = _swap(USE_L1, ("the arm motions themselves go to the policy, one motion per call.",
                                "the arm motions themselves go to the policy, the motions of one step per call."),
                       _RETRY, ("and hand over the next one.", "and hand over the next ones."))
USE_L1_SUITED_GRIPPER = _swap(USE_L1_SUITED,
                              ("you hand single arm motions to the policy where it is suited, one motion per call.",
                               "you hand arm motions to the policy where it is suited, the suited motions of one step "
                               "per call."), _RETRY)
ENDS_ON = ("close", "open", "none")
_LIST_DEFAULT = (
    "Give the motions of a step as one list by default when, at the time of the call, their order is already known and "
    "the next motion does not depend on what the camera shows after the previous one, typically acquiring an object and "
    "then placing it; give a single motion when the next motion depends on the observed outcome of this one.")
MOTION_LIST = (
    "A call carries the motions of one step in order: left_arm_motion and/or right_arm_motion are the first motion, and "
    "next_motions lists up to three following ones, each with its own left_arm_motion and/or right_arm_motion. For every "
    "motion you also state, per arm, the gripper change that ends that arm's part of it (left_arm_ends_on / "
    "right_arm_ends_on): close for a motion that ends with the gripper closing on an object, open for a motion that ends "
    "with the gripper releasing, and none for a motion without a gripper change, such as pushing, pressing, moving or "
    "holding, and for an arm that keeps still. The training motions were cut at these changes: the approach and the "
    "closing are one grasp motion (close), the carry and the release are one placing motion (open), and what follows a "
    "release is a separate motion. Only a change into the stated state counts: a gripper that is already closed when a "
    "grasp motion starts has to open and then close again, and a change in the other direction or of an arm stated none "
    "does not end the motion. A motion ends when every arm stated close or open has made its change; the run then "
    "switches to the next motion without returning to you, and the call returns after the last one. A motion whose arms "
    "are all none is ended by the supervisor's check, or by the step budget. " + _LIST_DEFAULT + " ")
_LEVELS_L1_BODY_GRIPPER = _swap(
    _LEVELS_L1_BODY,
    ("sub_task, the step this motion belongs to, and left_arm_motion and/or right_arm_motion, the motion itself,",
     "sub_task, the step the motions belong to, and the motions themselves,"),
    ("One call is one motion per arm, and your texts stay fixed until the call returns. ", MOTION_LIST))
LEVELS_L1_GRIPPER = "Every call sends all three levels. The task instruction is added for you; you give " + \
    _LEVELS_L1_BODY_GRIPPER
LEVELS_L1_OMIT_GRIPPER = ("Every call sends two levels. The policy does not receive the task instruction, so the sub_task "
                          "has to name the object and the destination by itself; you give " + _LEVELS_L1_BODY_GRIPPER)
SUPERVISOR_TARGET_L1_GRIPPER = (
    "The supervisor judges the current motion, not the whole step: when it judges that motion done, the run switches to "
    "the next motion, or the call returns after the last one (monitor_done). When the last motion has made its stated "
    "gripper changes, the call returns with stop_reason motions_done. The step limit applies per motion: a call with several "
    "motions may use that many steps for each of them, within the same share of the remaining budget; the receipt lists "
    "every switch (atom_updates) and the motion the call ended in.")
_DEVELOPER_L1_FORMAT = (
    "then hand each arm motion to robot_policy_delegate, one motion per call. Every call gives the step the motion belongs "
    "to (sub_task: usually one object handled, like 'Place the <object> on the <place>.'; keep its wording across the "
    "calls of one step) and the motion itself (left_arm_motion / right_arm_motion: cut where the gripper closes or "
    "opens, typically 30 to 75 policy steps, like 'Grasp the <object> on the <place>.'; an arm left out is told 'Keep "
    "still'){sent}",
    "then hand the arm motions to robot_policy_delegate, the motions of one step per call. Every call gives the step the "
    "motions belong to (sub_task: usually one object handled, like 'Place the <object> on the <place>.'; keep its "
    "wording across the calls of one step) and the motions in order (left_arm_motion / right_arm_motion for the first, "
    "next_motions for up to three following ones; a motion typically takes 30 to 75 policy steps, like 'Grasp the "
    "<object> on the <place>.' (approach and close) or 'Place the <object> in the <place>.' (carry and release); an arm "
    "left out is told 'Keep still'){sent} For each arm of each motion state the gripper change that ends it "
    "(left_arm_ends_on / right_arm_ends_on): close when it ends with the gripper closing on an object, open when it ends "
    "with the gripper releasing, none when it has no gripper change (pushing, pressing, moving, holding, or an arm that "
    "keeps still). Only a change into the stated state counts. A motion ends when every arm stated close or open has "
    "made its change; the run then switches to the next motion without returning, and returns after the last one "
    "(motions_done). A motion whose arms are all none is ended by the supervisor's check. " + _LIST_DEFAULT)
_DEVELOPER_L1_SUPERVISOR = (
    "A camera supervisor ends the call when the motion looks done (monitor_done) or after {streak} consecutive check(s) "
    "with progress not as expected (monitor_takeover), otherwise after at most {fraction}% of the remaining native step "
    "budget (at most {steps} steps); you do not choose a budget.",
    "A camera supervisor checks the current motion: when it looks done the run switches to the next motion, or the call "
    "returns after the last one (monitor_done); after {streak} consecutive check(s) with progress not as expected the "
    "call returns (monitor_takeover); otherwise a call may use at most {fraction}% of the remaining native step budget "
    "(at most {steps} steps per motion); you do not choose a budget.")
DEVELOPER_L1_GRIPPER = _swap(DEVELOPER_L1, ("Decide the objects, the places and the order yourself, " + _DEVELOPER_L1_FORMAT[0],
                                            "Decide the objects, the places and the order yourself, " + _DEVELOPER_L1_FORMAT[1]),
                             _DEVELOPER_L1_SUPERVISOR)
DEVELOPER_L1_SUITED_GRIPPER = _swap(
    DEVELOPER_L1_SUITED,
    ("you hand single arm motions to robot_policy_delegate where the policy is suited, one motion per call. Every call "
     "gives the step the motion belongs to",
     "you hand arm motions to robot_policy_delegate where the policy is suited, the suited motions of one step per call. "
     "Every call gives the step the motions belong to"),
    ("and the motion itself (left_arm_motion / right_arm_motion: cut where the gripper closes or opens, typically 30 to "
     "75 policy steps, like 'Grasp the <object> on the <place>.'; an arm left out is told 'Keep still'){sent}",
     _DEVELOPER_L1_FORMAT[1].split("wording across the calls of one step) ", 1)[1]),
    _DEVELOPER_L1_SUPERVISOR)
FIELD_HELP_L1_GRIPPER = {
    "sub_task": ("Required. The step in progress these motions belong to: one sentence, 1..300 characters, naming the "
                 "object and where it goes by plain appearance, e.g. 'Place the <object> on the <place>.' Keep the same "
                 "wording across the calls of one step."),
    "left_arm_motion": ("The left arm's first motion as one sentence, 1..300 characters, without naming the arm, e.g. "
                        "'Grasp the <object> on the <place>.' or 'Move the empty gripper away from the <object>.' If only "
                        "the right arm has a motion, the left arm is told 'Keep still'. Give at least one of the two arm "
                        "fields."),
    "right_arm_motion": ("The right arm's first motion as one sentence, 1..300 characters, without naming the arm, e.g. "
                         "'Place the <object> in the <place>.' or 'Hold the <object> steady above the <place>.' If only "
                         "the left arm has a motion, the right arm is told 'Keep still'. Give at least one of the two arm "
                         "fields."),
    "left_arm_ends_on": ("Required. The gripper change that ends the left arm's part of the first motion: 'close' (the "
                         "gripper closes on an object), 'open' (the gripper releases) or 'none' (no gripper change, such "
                         "as pushing, pressing, moving or holding; always 'none' for an arm that keeps still). Only a "
                         "change into the stated state counts."),
    "right_arm_ends_on": ("Required. The gripper change that ends the right arm's part of the first motion: 'close' (the "
                          "gripper closes on an object), 'open' (the gripper releases) or 'none' (no gripper change, "
                          "such as pushing, pressing, moving or holding; always 'none' for an arm that keeps still). "
                          "Only a change into the stated state counts."),
    "next_motions": ("Optional. Up to three motions of the same step that follow the first one, in order; each gives "
                     "left_arm_motion and/or right_arm_motion in the same style (an arm left out is told 'Keep "
                     "still') and left_arm_ends_on and right_arm_ends_on. The run switches to the next motion when "
                     "every arm stated close or open in the current one has made that change, or when the supervisor "
                     "judges the current motion done."),
    "omit_global_task": FIELD_HELP_L1["omit_global_task"],
}
NEXT_MOTION_ITEM_HELP = {
    "left_arm_motion": "The left arm's motion in this item as one sentence, 1..300 characters, without naming the arm.",
    "right_arm_motion": "The right arm's motion in this item as one sentence, 1..300 characters, without naming the arm.",
    "left_arm_ends_on": ("Required. The gripper change that ends the left arm's part of this motion: close, open or none "
                         "(none for no gripper change and for an arm that keeps still)."),
    "right_arm_ends_on": ("Required. The gripper change that ends the right arm's part of this motion: close, open or "
                          "none (none for no gripper change and for an arm that keeps still)."),
}
EXAMPLES_L1_GRIPPER = [dict(observation_id="obs_1", sub_task="<the step in progress>",
                            left_arm_motion="<the first motion of the left arm, ending when its gripper closes>",
                            left_arm_ends_on="close", right_arm_ends_on="none",
                            next_motions=[dict(left_arm_motion="<the next motion of the left arm, ending when its "
                                                               "gripper opens>",
                                               left_arm_ends_on="open", right_arm_ends_on="none")],
                            subtask_note="<which motions these are and the expected end state>")]
LEVEL_UPDATES_L1 = ("fixed", "gripper")
# wall_oss.atom_grasp_snap != off: help of the optional left_grasp_point_m / right_grasp_point_m fields; grasp_point_help
# fills in the run's cap (atom_grasp_snap_max_shift_m) and gate (atom_grasp_snap_near_m).
GRASP_POINT_HELP = ("Give it whenever the {side} arm's first motion ends on 'close' (leave it out otherwise): the "
                    "gripper centre point [x, y, z] in metres (env_origin) at which that gripper should close on the "
                    "object, measured from the scene (for example the object's grasp point from your 3D perception "
                    "tools), the same kind of point as grasp_position_m in robot_action. The policy's path is shifted "
                    "by at most {max_shift_cm} cm so that it reaches this point{gate}.")
GRASP_POINT_GATE = ", and only when the policy's own grasp position is already within {near_cm} cm of it"


def grasp_point_help(side, max_shift_m=0.10, near_m=0.0):
    """Field help of {side}_grasp_point_m with the run's largest shift and proximity gate (metres; near_m 0 = no gate).
    With the defaults (0.10, 0) the text is the same as before the cap and the gate existed."""
    cm = lambda metres: f"{round(float(metres) * 100, 1):g}"
    gate = GRASP_POINT_GATE.format(near_cm=cm(near_m)) if near_m > 0 else ""
    return GRASP_POINT_HELP.format(side=side, max_shift_cm=cm(max_shift_m), gate=gate)


# wall_oss.atom_l1_post_close_steps > 0 (gripper only): the one sentence added after the motions_done sentence of the tool
# description and of the startup guidance; with 0 both texts are unchanged.
POST_CLOSE_L1 = ("When the last motion ends with a gripper closing, the policy keeps running for {post_close} more "
                 "policy steps before the call returns, so it finishes closing and may start lifting.")
_POST_CLOSE_AFTER_TOOL = "the call returns with stop_reason motions_done."
_POST_CLOSE_AFTER_DEVELOPER = "and returns after the last one (motions_done)."


def _post_close_l1(text, after, post_close, gripper):
    """Insert POST_CLOSE_L1 (with the step count) after ``after`` when ``post_close`` > 0 at the gripper setting."""
    if type(post_close) is not int or post_close < 0:
        raise ValueError("unsupported_atom_l1_post_close_steps:" + str(post_close))
    if not post_close:
        return text
    if not gripper:
        raise ValueError("atom_l1_post_close_steps_requires_atom_level_updates_gripper")
    return _swap(text, (after, after + " " + POST_CLOSE_L1.replace("{post_close}", str(post_close))))


# ------------------------- gate atom_l1_v1, atom_level_updates = gripper, wall_oss.atom_l1_min_motions = 2: two or more
# Restores the earlier harness's (0a55aaf) wording (the gripper default: min motions 2, hold steps 24). Every call
# gives at least two consecutive motions, as in the training
# demonstrations, where one motion is always followed by the next under the policy's control. With
# wall_oss.atom_l1_hold_steps > 0 as well, when nothing follows the first motion within the call the second item is a
# hold item (both arms keep still for that many policy steps, then the call returns). Only the list-default sentence
# (tool and developer text), the next_motions field help, the item help of the arm fields, the schema (next_motions
# required; with holds an item may leave both arm motions out) and the examples (with holds) differ from the gripper
# text. With min motions 2 and hold steps > 0 the texts are those of the earlier harness word for word; with hold steps
# 0 the hold sentences are left out. The defaults (1 and 0) leave every text unchanged.
MIN_MOTIONS_L1 = (1, 2)
_LIST_MIN2_MOTIONS = (
    "Every call gives at least two consecutive motions of the step, because the policy was trained on demonstrations in "
    "which one motion is always followed by the next. Give the motions that follow as one list when, at the time of the "
    "call, their order is already known and the next motion does not depend on what the camera shows after the previous "
    "one, typically acquiring an object and then placing it.")
_LIST_HOLD = (
    "When nothing follows the first motion within this call, because you continue with your own tools or the next motion "
    "depends on what you observe afterwards, the second item is a hold item: both arms keep still for a short time "
    "({hold} policy steps), after which the call returns with stop_reason motions_done. Write a hold item as a "
    "next_motions item without left_arm_motion and right_arm_motion and with left_arm_ends_on and right_arm_ends_on "
    "none; the policy is told 'Keep still' for both arms, and the hold ends by itself after its steps, without the "
    "supervisor's check.")
_LIST_MIN2 = _LIST_MIN2_MOTIONS + " " + _LIST_HOLD
_NEXT_MOTIONS_MIN2 = "Required, at least one item. " + FIELD_HELP_L1_GRIPPER["next_motions"].split("Optional. ", 1)[1]
_NEXT_MOTIONS_HOLD = (
    " When nothing follows the first motion within this call, give a hold item: no left_arm_motion and no "
    "right_arm_motion, left_arm_ends_on and right_arm_ends_on none; both arms keep still for a short time, then the call "
    "returns.")
FIELD_HELP_L1_GRIPPER_MIN2 = dict(FIELD_HELP_L1_GRIPPER, next_motions=_NEXT_MOTIONS_MIN2 + _NEXT_MOTIONS_HOLD)
FIELD_HELP_L1_GRIPPER_MIN2_NO_HOLD = dict(FIELD_HELP_L1_GRIPPER, next_motions=_NEXT_MOTIONS_MIN2)
NEXT_MOTION_ITEM_HELP_MIN2 = dict(
    NEXT_MOTION_ITEM_HELP,
    left_arm_motion=("The left arm's motion in this item as one sentence, 1..300 characters, without naming the arm. "
                     "Leave out both arm motions for a hold item."),
    right_arm_motion=("The right arm's motion in this item as one sentence, 1..300 characters, without naming the arm. "
                      "Leave out both arm motions for a hold item."))
EXAMPLES_L1_GRIPPER_MIN2 = [dict(EXAMPLES_L1_GRIPPER[0]),
                            dict(observation_id="obs_1", sub_task="<the step in progress>",
                                 left_arm_motion="<the motion of the left arm, ending when its gripper closes>",
                                 left_arm_ends_on="close", right_arm_ends_on="none",
                                 next_motions=[dict(left_arm_ends_on="none", right_arm_ends_on="none")],
                                 subtask_note="<which motion this is; a hold item follows because nothing follows it "
                                              "within this call>")]


# -------------------- gate atom_l1_v1, atom_level_updates = gripper, min motions 2 with hold items, atom_l1_use = suited:
# wall_oss.atom_l1_whole_step. Evidence (RoboDojo 10x5, two-motion calls with 24-step hold items, atom_l1_use suited):
# the actor handed almost only a grasp followed by a hold item to the policy and did the placement itself, because the
# suited sentences listed the motion kinds, the examples were built around a grasp, and the texts told it to do a motion
# that needs a fit or an alignment itself and to end a call with a hold item when it continues with its own tools.
# The whole-step texts ask for one manipulation step per call as an ordered motion list of any kinds of motion, and
# describe the policy as a controller that does no reasoning: the actor decides what needs reasoning before the call,
# keeps a step whose target must be computed or given as exact numbers, or whose course depends on reading, counting or
# comparing while it runs, finishes a step whose call returned before it was complete, and then does steps like it
# itself for the rest of the episode. Changed: the role and suitability sentences (tool description, startup guidance),
# the list rule, the hold-item condition, one paragraph after the hold sentences on how the run goes through the list,
# the help of the two arm fields and the next_motions hold sentence, and the first example (three motions). The
# supervisor texts, the schema and the execution loop (runtime/policy/delegation.py) are unchanged. Off leaves every
# text, the schema and the examples as with atom_l1_use = suited (or every) without the option.
_WHOLE_ROLE_TOOL = (
    "You plan and work with your own tools, and you hand arm motions to the policy where it is suited, the suited "
    "motions of one step per call.",
    "You plan and work with your own tools, and you hand arm motions to the policy where it is suited: a step that "
    "handles an object is handed over whole, as an ordered list of motions, one step per call.")
_WHOLE_ROLE_DEVELOPER = (
    "You plan and work with your own tools, and you hand arm motions to robot_policy_delegate where the policy is "
    "suited, the suited motions of one step per call.",
    "You plan and work with your own tools, and you hand arm motions to robot_policy_delegate where the policy is "
    "suited: a step that handles an object is handed over whole, as an ordered list of motions, one step per call.")
_WHOLE_SUITED_TOOL = (
    "The policy is suited to a motion with a loose end tolerance: a grasp of an object that lies or stands free, a carry "
    "and set-down in or on a place clearly larger than the object, a withdrawal or a hold; hand these over. It is less "
    "reliable the tighter the end state is, and unreliable where the end state needs a fit or an alignment: an "
    "insertion into an opening about the size of the object, or a set-down that needs a particular orientation of the "
    "object; do these yourself, as well as a motion whose target must be computed or given as exact numbers. After a "
    "call that failed (monitor_takeover, a safety stop, or a result you find wrong), " + _RETRY[1] + ".",
    "The policy is a visuomotor controller trained to carry out manipulation steps from camera images and a short text. "
    "It does no reasoning: it does not compute, read, count or compare, and it does not check its own result. Hand it, "
    "whole, a manipulation step that needs no reasoning while it runs: arm motions that bring an object you name to an "
    "end state you name, whatever kinds of motion it needs. Decide everything that needs reasoning yourself before the "
    "call (which object, where to, in what order). A step whose target must be computed or given as exact numbers, or "
    "whose course depends on reading, counting or comparing while it runs, you do yourself. The supervisor checks the "
    "motions as they run and returns the call to you when progress is not as expected. When a call is returned before "
    "the step is complete, finish that step yourself, and for the rest of the episode do steps like it yourself.")
_WHOLE_SUITED_DEVELOPER = (
    "Hand over a motion with a loose end tolerance: a grasp of an object that lies or stands free, a carry and set-down "
    "in or on a place clearly larger than the object, a withdrawal or a hold. Do a motion yourself when its end state "
    "needs a fit or an alignment (an insertion into an opening about the size of the object, a set-down that needs a "
    "particular orientation of the object) or when its target must be computed or given as exact numbers, and to "
    "finish a motion the policy failed at after one retry in the same wording.",
    "Hand over whole a manipulation step that needs no reasoning while it runs: arm motions that bring an object you "
    "name to an end state you name, whatever kinds of motion it needs. The policy is a visuomotor controller trained to "
    "carry out manipulation steps; it does no reasoning (it does not compute, read, count or compare) and does not check "
    "its own result, so decide which object, where to and in what order yourself before the call. Do a step yourself "
    "when its target must be computed or given as exact numbers or its course depends on reading, counting or comparing "
    "while it runs. When a call returns before the step is complete (monitor_takeover, a safety stop, or a result you "
    "find wrong), finish that step yourself, and for the rest of the episode do steps like it yourself.")
# The list rule and the hold-item condition of _list_min2, and the paragraph that follows the hold sentences.
_WHOLE_LIST = (
    "Give the motions that follow as one list when, at the time of the call, their order is already known and the "
    "next motion does not depend on what the camera shows after the previous one, typically acquiring an object and "
    "then placing it.",
    "Give all the motions of the step as one list, in the order they are carried out.")
_WHOLE_HOLD = (
    "When nothing follows the first motion within this call, because you continue with your own tools or the next "
    "motion depends on what you observe afterwards, the second item is a hold item:",
    "When the step consists of a single motion, the second item is a hold item:")
WHOLE_STEP_SEQUENCE = (
    "Give all the motions of the step in one call, in order: the first motion and up to three next_motions. The policy "
    "runs them one after another under the same sub_task, and only the motion text changes at each switch, until the "
    "last motion has ended, the supervisor ends the call or the step limit is reached. A motion that ends on close or "
    "open switches when that gripper change has happened; a motion whose arms are all none switches when the "
    "supervisor's check finds it done.")
# The changes of the tool description (use paragraph) and of the startup guidance, in order.
WHOLE_STEP_TOOL = (_WHOLE_ROLE_TOOL, _WHOLE_SUITED_TOOL)
WHOLE_STEP_DEVELOPER = (_WHOLE_ROLE_DEVELOPER, _WHOLE_SUITED_DEVELOPER)
# Field help: the two arm fields without the grasp / withdrawal / place / hold examples, and the next_motions hold
# sentence for a step of a single motion. The next_motions item help has no such example and is unchanged.
_WHOLE_ARM_HELP = {
    "left_arm_motion": ("The left arm's first motion as one sentence, 1..300 characters, without naming the arm, e.g. "
                        "'Grasp the <object> on the <place>.' or 'Move the empty gripper away from the <object>.'",
                        "The left arm's first motion, 1..300 characters, without naming the arm, as one short "
                        "imperative sentence that names the object and, where it applies, the target place."),
    "right_arm_motion": ("The right arm's first motion as one sentence, 1..300 characters, without naming the arm, e.g. "
                         "'Place the <object> in the <place>.' or 'Hold the <object> steady above the <place>.'",
                         "The right arm's first motion, 1..300 characters, without naming the arm, as one short "
                         "imperative sentence that names the object and, where it applies, the target place."),
}
_WHOLE_NEXT_HOLD = (
    "When nothing follows the first motion within this call, give a hold item:",
    "When the step consists of a single motion, give a hold item:")
# Examples (tool description and schema): three motions of any kind (close, open, none), then the hold-item example.
EXAMPLES_L1_GRIPPER_WHOLE = [
    dict(observation_id="obs_1", sub_task="<the step in progress>", left_arm_motion="<action 1>",
         left_arm_ends_on="close", right_arm_ends_on="none",
         next_motions=[dict(left_arm_motion="<action 2>", left_arm_ends_on="open", right_arm_ends_on="none"),
                       dict(left_arm_motion="<action 3>", left_arm_ends_on="none", right_arm_ends_on="none")],
         subtask_note="<what these actions achieve and the expected end state>"),
    dict(EXAMPLES_L1_GRIPPER_MIN2[1])]


def _l1_whole(updates, min_motions, hold, use, whole_step):
    """wall_oss.atom_l1_whole_step in force at gate atom_l1_v1: False or True (only with atom_level_updates = gripper,
    min motions 2, hold steps > 0 and atom_l1_use = suited)."""
    if type(whole_step) is not bool:
        raise ValueError("unsupported_atom_l1_whole_step:" + str(whole_step))
    if whole_step and not (_l1_gripper(updates) and min_motions == 2 and hold and use == "suited"):
        raise ValueError("atom_l1_whole_step_requires_gripper_min_motions_2_with_hold_and_atom_l1_use_suited")
    return whole_step


def _list_whole(hold):
    """The sentences that replace ``_LIST_DEFAULT`` with whole-step in force (min motions 2 with hold items)."""
    return _swap(_list_min2(hold), _WHOLE_LIST, _WHOLE_HOLD) + " " + WHOLE_STEP_SEQUENCE


def field_help_l1_whole(help_l1):
    """The field help with wall_oss.atom_l1_whole_step in force."""
    help_l1 = dict(help_l1)
    for name, pair in _WHOLE_ARM_HELP.items():
        help_l1[name] = _swap(help_l1[name], pair)
    help_l1["next_motions"] = _swap(help_l1["next_motions"], _WHOLE_NEXT_HOLD)
    return help_l1


# ------------- gate atom_l1_v1, wall_oss.atom_l1_whole_step with wall_oss.atom_l1_whole_step_narrow_own
# Narrowed own-step clause: in the two whole-step suitability paragraphs (tool description, startup guidance) the
# sentence on the steps the actor does itself keeps only the condition on the step's course (reading, counting or
# comparing while it runs); the condition 'whose target must be computed or given as exact numbers' is left out. Only
# these two sentences change; every other sentence, the field help, the examples, the supervisor texts and the
# execution loop are unchanged.
_NARROW_OWN_TOOL = (
    "A step whose target must be computed or given as exact numbers, or whose course depends on reading, counting or "
    "comparing while it runs, you do yourself.",
    "A step whose course depends on reading, counting or comparing while it runs, you do yourself.")
_NARROW_OWN_DEVELOPER = (
    "Do a step yourself when its target must be computed or given as exact numbers or its course depends on reading, "
    "counting or comparing while it runs.",
    "Do a step yourself when its course depends on reading, counting or comparing while it runs.")
WHOLE_STEP_NARROW_OWN_TOOL = (_NARROW_OWN_TOOL,)
WHOLE_STEP_NARROW_OWN_DEVELOPER = (_NARROW_OWN_DEVELOPER,)


def _l1_narrow_own(whole_step, narrow_own):
    """wall_oss.atom_l1_whole_step_narrow_own at gate atom_l1_v1: False (default) or True (only with whole-step in
    force)."""
    if type(narrow_own) is not bool:
        raise ValueError("unsupported_atom_l1_whole_step_narrow_own:" + str(narrow_own))
    if narrow_own and not whole_step:
        raise ValueError("atom_l1_whole_step_narrow_own_requires_atom_l1_whole_step")
    return narrow_own


def _l1_min2(updates, min_motions, hold=0):
    """wall_oss.atom_l1_min_motions at gate atom_l1_v1: 1 or 2 (only with atom_level_updates = gripper, its default);
    ``hold`` (wall_oss.atom_l1_hold_steps): 0 or the policy steps of a hold item (only with min motions 2; 24 by default
    with atom_level_updates = gripper)."""
    if min_motions not in MIN_MOTIONS_L1:
        raise ValueError("unsupported_atom_l1_min_motions:" + str(min_motions))
    if type(hold) is not int or hold < 0:
        raise ValueError("unsupported_atom_l1_hold_steps:" + str(hold))
    if min_motions == 2 and not _l1_gripper(updates):
        raise ValueError("atom_l1_min_motions_2_requires_atom_level_updates_gripper")
    if hold and min_motions != 2:
        raise ValueError("atom_l1_hold_steps_requires_atom_l1_min_motions_2")
    return min_motions == 2


def _list_min2(hold):
    """The sentences that replace ``_LIST_DEFAULT`` at min motions 2 (the hold sentences only when ``hold`` > 0)."""
    return _LIST_MIN2_MOTIONS + (" " + _LIST_HOLD.replace("{hold}", str(hold)) if hold else "")


def _render(template, steps, every, streak, fraction, every_l1=32):
    return template.replace("{fraction}", str(int(round(fraction * 100)))).format(
        steps=steps, every=every, streak=streak, every_l1=every_l1)


def tool_description(steps=2000, every=64, streak=1, fraction=0.8, every_l1=32, memory="episode", updates="fixed"):
    return _render(POLICY + LEVELS[updates] + MEMORY[memory] + TASK_RULE + STOPPING + " "
                   + SUPERVISOR_TARGET[updates].rstrip(), steps, every, streak, fraction, every_l1)


def developer_text(steps=2000, every=64, streak=1, fraction=0.8, every_l1=32, memory="episode", updates="fixed"):
    text = DEVELOPER.replace("{memory}", DEVELOPER_MEMORY[memory]).replace("{updates}", DEVELOPER_UPDATES[updates])
    return _render(text, steps, every, streak, fraction, every_l1)


def tool_description_l3l2(steps=2000, every=72, streak=1, fraction=0.8, memory="episode"):
    return _render(POLICY_L3L2 + LEVELS_L3L2 + MEMORY[memory] + TASK_RULE + STOPPING, steps, every, streak, fraction)


def developer_text_l3l2(steps=2000, every=72, streak=1, fraction=0.8, memory="episode"):
    return _render(DEVELOPER_L3L2.replace("{memory}", DEVELOPER_MEMORY[memory]), steps, every, streak, fraction)


GLOBAL_TASK_MODES = ("send", "omit")
L1_USE_MODES = ("every", "suited")


def _l1_texts(global_task, gripper=False):
    if global_task not in GLOBAL_TASK_MODES:
        raise ValueError("unsupported_atom_global_task:" + str(global_task))
    if gripper:
        head = _POLICY_L1_HEAD_GRIPPER + ("three" if global_task == "send" else "two") + _POLICY_L1_BODY
        return head, (LEVELS_L1_GRIPPER if global_task == "send" else LEVELS_L1_OMIT_GRIPPER)
    return (POLICY_L1, LEVELS_L1) if global_task == "send" else (POLICY_L1_OMIT, LEVELS_L1_OMIT)


def _l1_gripper(updates):
    """wall_oss.atom_level_updates at gate atom_l1_v1: 'fixed' (one motion per call) or 'gripper' (a motion list)."""
    if updates not in LEVEL_UPDATES_L1:
        raise ValueError("unsupported_atom_level_updates_at_atom_l1_v1:" + str(updates))
    return updates == "gripper"


def _l1_use(use):
    if use not in L1_USE_MODES:
        raise ValueError("unsupported_atom_l1_use:" + str(use))
    return use


# -------------- gate atom_l1_v1, wall_oss.atom_synergy (Bi-Modal System 2 <-> Atomic VLA Synergy v3)
DELEGATION_MODES = ("whole_step", "coarse_handoff")
SUPERVISION_MODES = ("adaptive", "every_chunk", "terminal_only")
MAX_NEXT_MOTIONS_SYNERGY = 6
MAX_SUBTASK_QUEUE_SYNERGY_V4 = 5
MAX_COARSE_HANDOFF_MOTIONS_V4 = 2

SYNERGY_TOOL_TEMPLATE = (
    "Delegate a continuous manipulation step or coarse grasp/transport phase to the dual-arm StellarVLA-Atom visuomotor "
    "policy (25 Hz native EE pose + gripper chunks). You remain the planner and spatial reasoner; Atom executes fluid "
    "visuomotor control from three-camera RGB and proprioception without reasoning, counting, reading, or checking its "
    "own end state. Choose delegation_mode per call: 'whole_step' (default and primary mode) hands over a complete "
    "ordered manipulation step (first motion plus next_motions, up to 7 motions total — e.g. grasp then carry/place/"
    "insert/release — switching on gripper close/open or supervisor completion); 'coarse_handoff' delegates a single "
    "coarse grasp/lift or transport phase and returns immediately with handoff_state when you explicitly intend to "
    "perform tight-clearance alignment, insertion, or computed placement yourself with robot_action and geometry_query. "
    "Task levels sent: {sent_desc} plus your sub_task (L2) and active per-arm motion sentence(s) (L1). "
    "An arm left out of a motion item is told 'Keep still'; with lock_passive_arm=true (default), the runtime "
    "kinematically locks that idle arm's pose and gripper to its motion-start state to prevent sympathetic drift and "
    "reports suppressed deltas in receipt.passive_arm_lock — set lock_passive_arm=false for bimanual handoffs/"
    "transfers where the holding arm must move to present or align the object for the active arm, or when either arm "
    "may perform the reach. "
    "{post_close_desc}"
    "Memory: {memory_desc} Manual robot_action/robot_wait moves invalidate stale episodic keyframes automatically. "
    "Confidence & supervision: before executing, a calibrated confidence check may reject an out-of-distribution call "
    "with status='rejected', stop_reason='atom_low_confidence' and 0 policy steps spent (inspect receipt.atom_mc "
    "calibrated_confidence and risk_factors: precondition/reposition with robot_action and re-delegate, or execute that "
    "step directly with robot_action). During execution, supervision_mode ('adaptive' default, 'every_chunk', or "
    "'terminal_only') checks physical subgoal progress every {every} steps (first non-collision takeover deferred until "
    "{min_takeover} steps; {streak} consecutive takeover verdict(s) stop the call), waking immediately on kinematic "
    "stall, IK stress, or jaw slip, and verifying physical seating/stability before monitor_done or after a whole_step "
    "final gripper-open release (continuing if a mid-step regrip is still visibly in progress). Each call may use at "
    "most {fraction}% of the remaining native budget (up to {steps} steps per motion). "
    "Scoped recovery: after monitor_takeover, safety_stop, or an imprecise result, inspect the returned RGB/state "
    "(including receipt.passive_arm_lock.suppressed_large_motion) and finish or adjust THAT step with robot_action or "
    "a revised delegation; do NOT abandon policy delegation for other independent objects or subsequent subtasks."
)

SYNERGY_DEVELOPER_TEMPLATE = """
## Bi-modal System 2 <-> Atomic VLA synergy (StellarVLA-Atom)
Combine robot_policy_delegate (fast closed-loop visuomotor execution) with robot_action + geometry_query (exact 3D precision and reasoning):
- Prefer delegation_mode='whole_step' (default) with all ordered motions of the step (grasp + carry/place/insert/release via next_motions, up to 7 motions) for fluid manipulation steps whose end state does not require reading, counting, or computed exact numbers.
- Use delegation_mode='coarse_handoff' only when a single grasp/lift (with automatic {post_close}-step post-close lift) or coarse transport genuinely completes the VLA phase before System 2 takes over for tight-clearance alignment/insertion with robot_action + geometry_query.
- lock_passive_arm=true (default) locks any idle ('Keep still') arm to its motion-start pose/gripper (ideal when idle or holding a stationary fixture); pass lock_passive_arm=false for bimanual handoffs/transfers where the holding arm must move to meet the active arm. If receipt.passive_arm_lock.suppressed_large_motion is true, retry with the other arm active or lock_passive_arm=false.
- If a call returns status='rejected', stop_reason='atom_low_confidence' (0 steps spent), read receipt.atom_mc and either precondition the pose with robot_action before re-delegating or do that step with robot_action.
- Scoped recovery: if monitor_takeover, safety_stop, or an imprecise end state occurs, inspect the final observation and finish/correct THAT step yourself; keep using robot_policy_delegate for independent objects and later subtasks where it is effective. Always verify physical seating/stability before moving on.
"""

FIELD_HELP_L1_SYNERGY = {
    "observation_id": (
        "Required. Current episode observation_id from the latest observation or action receipt."
    ),
    "sub_task": (
        "Required. Concise L2 subgoal sentence (1..300 chars) naming the target object and intended end state "
        "(e.g. 'Pick up the mug and place it on the coaster.')."
    ),
    "left_arm_motion": (
        "Optional (at least one arm motion required). Short imperative L1 sentence for the left arm (1..300 chars), "
        "without naming the arm (e.g. 'Grasp the handle of the red mug.'). Omit to keep the left arm still."
    ),
    "right_arm_motion": (
        "Optional (at least one arm motion required). Short imperative L1 sentence for the right arm (1..300 chars), "
        "without naming the arm (e.g. 'Place the mug onto the blue coaster.'). Omit to keep the right arm still."
    ),
    "left_arm_ends_on": (
        "Required. Gripper transition ending the left arm's first motion: 'close' (grasp), 'open' (release), or 'none' "
        "(must be 'none' when left_arm_motion is omitted)."
    ),
    "right_arm_ends_on": (
        "Required. Gripper transition ending the right arm's first motion: 'close' (grasp), 'open' (release), or 'none' "
        "(must be 'none' when right_arm_motion is omitted)."
    ),
    "next_motions": (
        "Optional ordered list of 1..6 subsequent motion items under the same sub_task (omit for a single-motion call). "
        "Each item specifies left_arm_motion and/or right_arm_motion plus left_arm_ends_on and right_arm_ends_on "
        "('close', 'open', or 'none'). No artificial hold item is needed."
    ),
    "delegation_mode": (
        "Optional mode controlling collaboration scope (default 'whole_step'): 'whole_step' (primary) delegates a "
        "complete 1..7-motion manipulation step end-to-end with terminal release verification; 'coarse_handoff' "
        "delegates a single coarse grasp/lift or transport phase (bounded to one motion budget) and returns "
        "immediately with handoff_state for System 2 precision terminal alignment with robot_action."
    ),
    "lock_passive_arm": (
        "Optional boolean (default true). When true and a motion leaves one arm idle ('Keep still'), kinematically clamps "
        "the idle arm's EE pose and gripper to its motion-start state (0 m sympathetic drift) and logs suppressed deltas "
        "in receipt.passive_arm_lock (including suppressed_large_motion >= 0.08 m). Set false for bimanual handoffs/"
        "transfers where the holding arm must move to present or align an object for the active arm, or when either arm "
        "may perform the reach."
    ),
    "supervision_mode": (
        "Optional VLM supervisor cadence policy (default 'adaptive'): 'adaptive' skips redundant mid-flight VLM calls "
        "during healthy high-confidence progress and wakes immediately on kinematic stall, velocity reversal, tracking "
        "residual, IK stress, jaw slip, or terminal verification; 'every_chunk' checks on every scheduled cadence "
        "interval; 'terminal_only' defers checks to completion or sustained kinematic stall."
    ),
    "min_confidence": (
        "Optional calibrated MCJudge confidence floor in [0.0, 1.0] overriding this run's default gate threshold for "
        "this call only (pass 0.0 to bypass pre-execution rejection while still logging calibrated confidence)."
    ),
    "omit_global_task": (
        "Optional boolean (default false). Set true only to hide the episode's Global Task (L3) line and condition Atom "
        "solely on sub_task (L2) and the per-arm L1 motion."
    ),
    "subtask_note": (
        "Optional short note (1..1000 chars) passed only to the camera supervisor stating the expected physical end state "
        "and stability criteria; not sent to the policy."
    ),
    "delegation_id": (
        "Optional caller-chosen idempotency ID (1..128 chars); omission derives it from the call."
    ),
}

EXAMPLES_L1_SYNERGY = [
    dict(
        observation_id="obs_1",
        sub_task="Pick up the mug and place it onto the mat.",
        right_arm_motion="Grasp the mug on the table.",
        left_arm_ends_on="none",
        right_arm_ends_on="close",
        next_motions=[
            dict(right_arm_motion="Place the mug upright onto the mat.", left_arm_ends_on="none", right_arm_ends_on="open"),
        ],
        delegation_mode="whole_step",
        lock_passive_arm=True,
        supervision_mode="adaptive",
        subtask_note="Mug seated upright and stable on the mat after release.",
    ),
    dict(
        observation_id="obs_2",
        sub_task="Grasp the peg for precision insertion.",
        left_arm_motion="Grasp the wooden peg near its upper end.",
        left_arm_ends_on="close",
        right_arm_ends_on="none",
        delegation_mode="coarse_handoff",
        lock_passive_arm=True,
        subtask_note="Peg grasped and lifted clear for System 2 precision insertion.",
    ),
]


def _render_synergy(steps, every, streak, fraction, memory, global_task, post_close, min_takeover):
    sent_desc = ("the episode's native Global Task (L3)" if global_task == "send"
                 else "L2 + L1 only (Global Task omitted)")
    memory_desc = ("episodic keyframe memory (bounded recent + long-term frames across calls)."
                   if memory == "episode" else "fresh empty memory per call.")
    post_close_desc = (
        f"When the last motion ends on a gripper close, the policy continues for {post_close} steps "
        f"({post_close / 25:.2f} s at 25 Hz) under the same text so the grasp lifts cleanly before returning "
        "(no 'Keep still' hold item needed). "
        if post_close > 0 else ""
    )
    tool_text = SYNERGY_TOOL_TEMPLATE.format(
        sent_desc=sent_desc,
        post_close_desc=post_close_desc,
        memory_desc=memory_desc,
        every=every,
        min_takeover=min_takeover,
        streak=streak,
        fraction=int(round(fraction * 100)),
        steps=steps,
    )
    dev_text = SYNERGY_DEVELOPER_TEMPLATE.format(post_close=post_close)
    return tool_text, dev_text


# -------------- gate atom_l1_v1, wall_oss.atom_synergy_v4 (Cognitive-Physical Decoupling & Autonomous Queue v4.1)
SYNERGY_V4_TOOL_TEMPLATE = (
    "Delegate one manipulation step or an autonomous multi-subtask queue to the dual-arm StellarVLA-Atom visuomotor "
    "policy (25 Hz native EE pose + gripper chunks). You own high-level cognition and tight 3D precision; Atom owns "
    "continuous closed-loop physical execution from three-camera RGB and proprioception without reasoning, counting, "
    "reading, or checking its own end state. "
    "1) Keep Global Task (L3) by Default (omit_global_task=false): leave omit_global_task omitted (false) on ordinary "
    "manipulation, sorting, sizing, ordering, container/compartment loading, tool use, and folding so Atom receives "
    "the native Global Task (L3) it was trained on (>80% of training samples include L3). Pass omit_global_task=true "
    "ONLY when the native task instruction is an indirect symbolic puzzle (such as solving an arithmetic problem, "
    "reading printed digits/words to infer a target, or playing a board game) where the task text does not directly "
    "state which physical object goes where — solve that logic once in 1 turn and translate each physical move into "
    "plain object appearance + spatial destination. "
    "2) Prefer whole_step + Batch Independent Steps (subtask_queue): prefer delegation_mode='whole_step' (default, "
    "1..7 ordered motions end-to-end with terminal release verification) for complete pick-and-place, container/"
    "compartment loading, folding, hanging, bimanual handoffs, and initial tool pickup/transfer. When moving, folding, "
    "sorting, or hanging multiple independent items in sequence, queue 2..5 follow-up subtasks in subtask_queue inside "
    "a single call instead of waking up between items; the runtime refreshes observations, preserves episodic "
    "long-term keyframes, runs MC confidence gating + Chunk-0 arm arbitration on each queued subtask, and stops "
    "immediately on monitor_takeover, atom_low_confidence, passive_arm_conflict, safety_stop, max_policy_steps, "
    "episode_ended, or coarse_handoff (returning receipt.queue_summary). "
    "3) Scoped coarse_handoff & Explicit Do-Not-Delegate Boundary: use delegation_mode='coarse_handoff' (1-stage "
    "grasp/lift, or 2-stage grasp ends_on='close' + coarse transport near the target opening ends_on='none' stopping "
    "on monitor_done or kinematic arrival settle, returning receipt.handoff_state with tcp_pose_m and "
    "measured_aperture_m) ONLY for solid or handle-grasped items requiring sub-centimeter terminal insertion into a "
    "tight opening/post/port where grasping the body or handle leaves the mating feature unobstructed; then finish "
    "the final 0.02..0.05 m (2..5 cm) terminal alignment with geometry_query + robot_action and resume "
    "robot_policy_delegate for remaining independent items. Do NOT delegate (execute directly with geometry_query + "
    "robot_action) when: (a) an object has an internal perforation or through-opening that must slide onto a post/rod "
    "where a policy center-grasp would physically cover or obstruct the opening with the gripper jaws, (b) "
    "constructing multi-tier unfastened freestanding structures or bridges where centimeter contact or release offset "
    "topples lower load-bearing supports, or (c) breaking an instant-fail task rule fails the episode at once. "
    "4) Passive-arm auto-lock & Chunk-0 arbitration: an omitted arm is told 'Keep still'. Omit lock_passive_arm by "
    "default so the runtime auto-locks idle arms while arbitrating single-arm vs bimanual reach at Chunk 0 (0 sim "
    "steps, 0 LLM tokens; unlocking bimanual coordination or swapping active arm when the passive arm is empty and "
    "predicted displacement >= 0.08 m, while NEVER unlocking or swapping a closed/holding arm); pass explicit "
    "lock_passive_arm=true only when holding an already-grasped object steady, or lock_passive_arm=false when known "
    "bimanual. "
    "Task levels sent: {sent_desc} (unless omit_global_task=true) plus sub_task (L2) and per-arm L1 motion(s). "
    "{post_close_desc}"
    "Memory: {memory_desc} Manual robot_action/robot_wait moves invalidate stale episodic keyframes automatically. "
    "Runtime guards: before Chunk 0, calibrated MC confidence may reject out-of-distribution calls at 0 steps "
    "(stop_reason='atom_low_confidence'); if a close motion collapses to an empty jaw, in-loop micro-recovery opens and "
    "lifts +0.035 m to let Atom re-grasp once before advancing; during healthy high-confidence progress, the per-step "
    "limit may extend once automatically within the remaining native reserve. supervision_mode ('adaptive' default, "
    "'every_chunk', or 'terminal_only') checks physical progress every {every} steps (first non-collision takeover "
    "deferred until {min_takeover} steps; {streak} consecutive takeover verdict(s) stop the call), bounded to at most "
    "{fraction}% of remaining native steps (base {steps} steps per motion). "
    "One-Strike recovery: read receipt.next_action_guidance and receipt.handoff_state after every call. After "
    "monitor_takeover, finish THAT failed subtask yourself with robot_action, and for the rest of the episode do steps "
    "like it yourself. After atom_low_confidence, finish THAT subtask directly with robot_action (do NOT repeatedly "
    "re-delegate the same failing motion or non-prehensile push/sweep); resume robot_policy_delegate afterwards only "
    "for separate independent objects or distinct fluid pick-and-place phases."
)

SYNERGY_V4_DEVELOPER_TEMPLATE = """
## Bi-modal System 2 <-> Atomic VLA synergy v4.1 (StellarVLA-Atom)
Combine closed-loop VLA execution with System 2 cognition and 3D precision using clear physical boundaries:
- Keep Global Task (L3) by default (omit_global_task=false): omit omit_global_task on ordinary manipulation, sorting, sizing, ordering, container/compartment loading, tool use, and folding so Atom receives the native Global Task (L3) it was trained on (>80% of training samples include L3). Pass omit_global_task=true ONLY when the native task instruction is an indirect symbolic puzzle (solving an arithmetic problem, reading printed digits/words to infer a target, or playing a board game) where the task text does not directly state which physical object goes where.
- Prefer whole_step + batch independent items (subtask_queue): prefer delegation_mode='whole_step' (default) for complete pick-and-place, container/compartment loading, folding, hanging, bimanual handoffs, and initial tool pickup/transfer; queue 2..5 follow-up subtasks in subtask_queue inside one call for multi-item sequences.
- Scoped coarse_handoff & Do-Not-Delegate boundary: use delegation_mode='coarse_handoff' (1-stage grasp keeping {post_close}-step post-close lift, or 2-stage grasp ends_on='close' + coarse transport ends_on='none' above the opening) ONLY for solid or handle-grasped items requiring sub-centimeter terminal insertion into a tight opening/post/port where grasping the body/handle leaves the mating feature unobstructed, then finish the final 0.02..0.05 m (2..5 cm) with geometry_query + robot_action and resume robot_policy_delegate for remaining independent items. Do NOT delegate (use geometry_query + robot_action directly) for: (a) objects with an internal perforation/through-opening sliding onto a post/rod where a policy center-grasp would cover or obstruct the opening, (b) multi-tier unfastened freestanding structures/bridges where cm contact or release offset topples lower supports, or (c) steps under an instant-fail task rule.
- Passive-arm auto-lock & Chunk-0 arbitration: omit lock_passive_arm by default so runtime auto-locks idle arms while arbitrating single-arm vs bimanual reach at Chunk 0 (0 steps / 0 tokens; never unlocks/swaps a holding arm); pass explicit lock_passive_arm=true only when holding an already-grasped object steady, or lock_passive_arm=false when known bimanual.
- One-Strike skill recovery: inspect receipt.next_action_guidance and receipt.handoff_state. After monitor_takeover, finish THAT failed subtask yourself with robot_action, and for the rest of the episode do steps like it yourself. After atom_low_confidence, finish THAT subtask directly with robot_action rather than re-delegating the same failing motion or non-prehensile push/sweep; resume robot_policy_delegate afterwards only for separate independent objects or distinct fluid pick-and-place phases.
"""

SUBTASK_QUEUE_ITEM_HELP = {
    "sub_task": (
        "Required. Concise L2 subgoal sentence (1..300 chars) for this queued subtask naming target object by plain "
        "appearance and spatial destination."
    ),
    "left_arm_motion": (
        "Optional (at least one arm motion required). Left-arm L1 motion sentence (1..300 chars), without naming the "
        "arm. Omit to keep the left arm still."
    ),
    "right_arm_motion": (
        "Optional (at least one arm motion required). Right-arm L1 motion sentence (1..300 chars), without naming the "
        "arm. Omit to keep the right arm still."
    ),
    "left_arm_ends_on": (
        "Required. Gripper transition ending left arm's first motion in this subtask: 'close', 'open', or 'none' "
        "(must be 'none' if left_arm_motion is omitted)."
    ),
    "right_arm_ends_on": (
        "Required. Gripper transition ending right arm's first motion in this subtask: 'close', 'open', or 'none' "
        "(must be 'none' if right_arm_motion is omitted)."
    ),
    "next_motions": (
        "Optional ordered list of 1..6 subsequent motions under this queued sub_task (1..2 total motions if "
        "delegation_mode='coarse_handoff')."
    ),
    "delegation_mode": (
        "Optional collaboration scope (default 'whole_step', preferred for complete pick-and-place, container/"
        "compartment loading, folding, hanging, bimanual handoffs, and initial tool transfer): 'whole_step' (1..7 "
        "motions end-to-end) or 'coarse_handoff' (1..2 motions, ONLY for solid/handle-grasped items needing "
        "sub-centimeter terminal insertion where the mating feature stays unobstructed; stops the queue after "
        "returning handoff_state)."
    ),
    "lock_passive_arm": (
        "Optional boolean. Omit by default so runtime auto-locks idle arms while arbitrating single-arm vs bimanual "
        "reach at Chunk 0; pass true only to force-lock an arm holding an object, or false for known bimanual motion."
    ),
    "omit_global_task": (
        "Optional boolean (default false). Keep omitted/false on ordinary manipulation, sorting, sizing, ordering, "
        "container/compartment loading, tool use, and folding so Atom keeps native Global Task (L3). Pass true ONLY "
        "for indirect symbolic puzzles (arithmetic problems, reading printed digits/words to infer a target, or board "
        "games) where the task text does not directly state which physical object goes where."
    ),
    "subtask_note": (
        "Optional short note (1..1000 chars) passed only to the camera supervisor stating expected physical end state."
    ),
}

FIELD_HELP_L1_SYNERGY_V4 = dict(
    FIELD_HELP_L1_SYNERGY,
    sub_task=(
        "Required. Concise L2 subgoal sentence (1..300 chars) naming the target object by plain appearance and spatial "
        "destination (e.g. 'Pick up the red cube and place it onto the left mat.')."
    ),
    left_arm_motion=(
        "Optional (at least one arm motion required). Short imperative L1 sentence for the left arm (1..300 chars), "
        "without naming the arm (e.g. 'Grasp the red cube on the table.'). Omit to keep the left arm still."
    ),
    right_arm_motion=(
        "Optional (at least one arm motion required). Short imperative L1 sentence for the right arm (1..300 chars), "
        "without naming the arm (e.g. 'Place the green token onto the tray.'). Omit to keep the right arm still."
    ),
    next_motions=(
        "Optional ordered list of 1..6 subsequent motion items under the same sub_task (omit for a single-motion call; "
        "at most 1 item when delegation_mode='coarse_handoff' for 2-stage grasp + coarse transport). Each item "
        "specifies left_arm_motion and/or right_arm_motion plus left_arm_ends_on and right_arm_ends_on ('close', "
        "'open', or 'none')."
    ),
    delegation_mode=(
        "Optional mode controlling collaboration scope (default 'whole_step'): prefer 'whole_step' (primary, 1..7 "
        "ordered motions end-to-end with terminal release verification) for complete pick-and-place, container/"
        "compartment loading, folding, hanging, bimanual handoffs, and initial tool pickup/transfer. Use "
        "'coarse_handoff' (1..2 motions — single grasp/lift, or 2-stage grasp 'close' + coarse transport above the "
        "opening 'none' stopping on monitor_done or kinematic settle — returning handoff_state with tcp_pose_m and "
        "measured_aperture_m for 0.02..0.05 m System 2 terminal alignment via robot_action) ONLY for solid or "
        "handle-grasped items requiring sub-centimeter terminal insertion into a tight opening/post/port where grasping "
        "the body/handle leaves the mating feature unobstructed."
    ),
    lock_passive_arm=(
        "Optional boolean. Omit by default so runtime auto-locks idle ('Keep still') arms while enabling Chunk-0 "
        "passive-arm arbitration (0 steps / 0 tokens: unlocks bimanual reach or swaps active arm if an empty passive "
        "arm has predicted displacement >= 0.08 m, while NEVER unlocking or swapping a closed/holding arm). Pass "
        "explicit true only when holding an already-grasped object steady, or false when known bimanual."
    ),
    omit_global_task=(
        "Optional boolean (default false). Keep omitted/false on ordinary manipulation, sorting, sizing, ordering, "
        "container/compartment loading, tool use, and folding so Atom receives the native Global Task (L3) it was "
        "trained on (>80% of training samples include L3). Pass true ONLY when the native task instruction is an "
        "indirect symbolic puzzle (e.g., solving an arithmetic problem, reading printed digits/words to infer a "
        "target, or playing a board game) where the task text does not directly state which physical object goes "
        "where (e.g., pass omit_global_task=true alongside plain-appearance sub_task and arm_motion after solving the "
        "puzzle once)."
    ),
    subtask_queue=(
        "Optional ordered array of 1..5 follow-up subtasks executed autonomously inside the same tool call whenever "
        "each prior subtask finishes cleanly in whole_step mode and >= 40 native steps remain. Each item accepts "
        "{sub_task, left_arm_motion, right_arm_motion, left_arm_ends_on, right_arm_ends_on, next_motions, "
        "delegation_mode, lock_passive_arm, omit_global_task, subtask_note} and is validated at admission (0 steps on "
        "schema error). Stops immediately on monitor_takeover, atom_low_confidence, passive_arm_conflict, safety_stop, "
        "max_policy_steps, episode_ended, or coarse_handoff; results are summarized in receipt.queue_summary."
    ),
)

EXAMPLES_L1_SYNERGY_V4 = [
    dict(
        observation_id="obs_1",
        sub_task="Pick up the red cube and place it onto the left mat.",
        left_arm_motion="Grasp the red cube on the table.",
        left_arm_ends_on="close",
        right_arm_ends_on="none",
        next_motions=[
            dict(left_arm_motion="Place the red cube onto the left mat.", left_arm_ends_on="open", right_arm_ends_on="none"),
        ],
        delegation_mode="whole_step",
        subtask_note="Red cube placed flat on the left mat after release.",
        subtask_queue=[
            dict(
                sub_task="Pick up the blue cube and place it onto the center mat.",
                right_arm_motion="Grasp the blue cube on the table.",
                left_arm_ends_on="none",
                right_arm_ends_on="close",
                next_motions=[
                    dict(right_arm_motion="Place the blue cube onto the center mat.",
                         left_arm_ends_on="none", right_arm_ends_on="open"),
                ],
                delegation_mode="whole_step",
                subtask_note="Blue cube seated stably on the center mat.",
            ),
            dict(
                sub_task="Pick up the green cube and place it onto the right mat.",
                right_arm_motion="Grasp the green cube on the table.",
                left_arm_ends_on="none",
                right_arm_ends_on="close",
                next_motions=[
                    dict(right_arm_motion="Place the green cube onto the right mat.",
                         left_arm_ends_on="none", right_arm_ends_on="open"),
                ],
                delegation_mode="whole_step",
                subtask_note="Green cube seated stably on the right mat.",
            ),
        ],
    ),
    dict(
        observation_id="obs_2",
        sub_task="Grasp the wooden cylinder and bring it right above the circular opening.",
        left_arm_motion="Grasp the wooden cylinder near its upper half.",
        left_arm_ends_on="close",
        right_arm_ends_on="none",
        next_motions=[
            dict(left_arm_motion="Carry the wooden cylinder directly above the circular opening.",
                 left_arm_ends_on="none", right_arm_ends_on="none"),
        ],
        delegation_mode="coarse_handoff",
        subtask_note="Cylinder grasped and positioned above the opening for final 0.02..0.05 m robot_action alignment.",
    ),
    dict(
        observation_id="obs_3",
        sub_task="Pick up the green token and place it onto the tray.",
        right_arm_motion="Grasp the green token on the table.",
        left_arm_ends_on="none",
        right_arm_ends_on="close",
        next_motions=[
            dict(right_arm_motion="Place the green token upright onto the tray.",
                 left_arm_ends_on="none", right_arm_ends_on="open"),
        ],
        delegation_mode="whole_step",
        supervision_mode="adaptive",
        subtask_note="Green token seated flat and stable on the tray after release.",
    ),
]


PARETO_TIER_TOOL_ADDENDUM = {
    "balanced": (
        " Pareto tier (balanced): you have a bounded planning budget of {max_calls} LLM call(s) total before the "
        "runtime automatically finalizes the episode cleanly. Prefer batching multi-item steps into "
        "robot_policy_delegate (delegation_mode='whole_step' with subtask_queue) and reserve robot_action + "
        "geometry_query for tight-clearance alignment, insertion, or targeted recovery rather than redundant "
        "exploratory queries."
    ),
    "vla_primary": (
        " Pareto tier (vla_primary): you have a tight planning budget of {max_calls} LLM call(s) total before the "
        "runtime automatically finalizes the episode cleanly. Immediately batch multi-step physical execution into "
        "robot_policy_delegate (delegation_mode='whole_step' with subtask_queue), reserve robot_action strictly for "
        "short 1..2-step terminal fixes, and avoid redundant exploratory robot_observe, geometry_query, or "
        "program_run calls."
    ),
    "oneturn_vla": (
        " Pareto tier (oneturn_vla): you have a strict 1-Turn Whole-Task VLA Plan budget ({max_calls} LLM call "
        "total). The initial camera views, robot state, and observation_id are already supplied in your opening task "
        "prompt — do NOT call robot_observe, task_plan, geometry_query, or program_run first. In Turn 1, inspect "
        "the initial cameras and decompose the entire task into a single robot_policy_delegate call "
        "(delegation_mode='whole_step', using sub_task plus subtask_queue of up to 5 follow-up subtasks = 1..6 "
        "subtasks covering the full episode); the runtime will execute the entire queue and automatically finalize "
        "the episode cleanly."
    ),
}

PARETO_TIER_DEVELOPER_ADDENDUM = {
    "balanced": (
        "- Operating budget (balanced): bounded to {max_calls} LLM call(s) total (with automatic clean episode "
        "finalization at the cap). Batch multi-step physical execution into robot_policy_delegate (whole_step + "
        "subtask_queue) and reserve robot_action + geometry_query for tight-clearance alignment, insertion, and "
        "targeted recovery rather than redundant exploratory queries.\n"
    ),
    "vla_primary": (
        "- Operating budget (vla_primary): tight {max_calls}-call planning budget (with automatic clean episode "
        "finalization at the cap). Immediately batch multi-step physical execution into robot_policy_delegate "
        "(delegation_mode='whole_step' + subtask_queue), reserve robot_action strictly for short 1..2-step terminal "
        "fixes, and avoid redundant exploratory queries.\n"
    ),
    "oneturn_vla": (
        "- Operating budget (oneturn_vla): strict 1-Turn Whole-Task VLA Plan ({max_calls} LLM call total). The "
        "initial camera views, measured robot state, and observation_id are already supplied in the opening prompt "
        "— do NOT call robot_observe, task_plan, geometry_query, or program_run first. Immediately inspect the "
        "provided initial views and emit ONE robot_policy_delegate call (delegation_mode='whole_step', decomposing "
        "the full task into 1..6 subtasks via sub_task + subtask_queue); the runtime executes the full queue and "
        "automatically finalizes the episode.\n"
    ),
}


def _pareto_addenda(pareto_tier, max_actor_calls):
    if pareto_tier not in PARETO_TIER_TOOL_ADDENDUM:
        return "", ""
    default_calls = {"balanced": 26, "vla_primary": 10, "oneturn_vla": 1}[pareto_tier]
    calls = max_actor_calls if type(max_actor_calls) is int and max_actor_calls > 0 else default_calls
    return (
        PARETO_TIER_TOOL_ADDENDUM[pareto_tier].format(max_calls=calls),
        PARETO_TIER_DEVELOPER_ADDENDUM[pareto_tier].format(max_calls=calls),
    )


FIELD_HELP_L1_SYNERGY_V6 = dict(
    FIELD_HELP_L1_SYNERGY_V4,
    delegation_mode=(
        "Optional mode controlling collaboration scope (default 'whole_step'): prefer 'whole_step' (1..4 ordered "
        "motions per subtask) for open-top receptacle/basket/bin/box/tray/platform pick-and-place or sorting, "
        "top-slot appliance loading plus lever/lid actuation, concentric bowl/wide-cup nesting, deformable cloth/garment "
        "folding, sweeping/gathering loose items, and bimanual handovers. Use 'coarse_handoff' (1..2 motions returning "
        "handoff_state for final 0.02..0.05 m System 2 alignment via robot_action) ONLY for rigid body/plug items "
        "requiring sub-centimeter terminal insertion into a tight port/socket where grasping leaves the mating end "
        "unobstructed. Do NOT delegate continuous container-tilting/pouring, internal-perforation-on-post threading or "
        "hanging closed handle loops onto small protruding hooks/pegs, colinear size/rank metric lineups, precision "
        "surface/stand arrangement onto small pedestals/cradles/frames or form-fitted molded cup/tool cavities, or "
        "multi-tier freestanding towers."
    ),
    omit_global_task=(
        "Optional boolean (default false). Keep omitted/false on direct visual manipulation where the Global Task (L3) "
        "naturally describes the physical goal. Set true (including on each queued item in subtask_queue) whenever the "
        "native Global Task is an indirect symbolic puzzle (arithmetic, reading printed digits/words, board games) OR "
        "contains templated category-to-destination routing rules or programmatic identifier tokens (e.g. snake_case "
        "class names or per-category permutation rules) rather than direct visual object appearance — resolve the "
        "mapping once in System 2 and pass plain visual appearance + spatial destination in sub_task and arm motions."
    ),
)

SYNERGY_V6_TOOL_TEMPLATE = (
    "Delegate one manipulation step or an autonomous multi-subtask queue to the dual-arm StellarVLA-Atom visuomotor "
    "policy (25 Hz native EE pose + gripper chunks). You own symbolic/category reasoning and sub-centimeter 3D "
    "geometry; Atom owns fast closed-loop physical execution from three-camera RGB and proprioception without "
    "reasoning, counting, reading, or metric measurement. "
    "1) Cognitive-Physical Decoupling (omit_global_task): keep omit_global_task omitted (false) on direct physical "
    "tasks so Atom receives its trained Global Task (L3). Pass omit_global_task=true (on the call and each "
    "subtask_queue item) whenever the native Global Task is an indirect symbolic puzzle (arithmetic, reading printed "
    "digits/words, board-game logic) OR states templated category-to-destination routing rules or programmatic "
    "identifier tokens (such as snake_case category labels) rather than direct visual object appearance — resolve the "
    "rule once in System 2 and write plain visual appearance + spatial destination in sub_task and arm motions. "
    "2) High-Throughput whole_step + Short-Stage subtask_queue Batching + Direct Continuation: prefer "
    "delegation_mode='whole_step' (default) for open-top receptacle/basket/bin/box/tray/platform pick-and-place or "
    "sorting, top-slot appliance loading plus lever/hinged-lid actuation, concentric bowl/wide-cup nesting, deformable "
    "cloth/garment folding, sweeping/gathering loose items, and bimanual handovers. When acting on 2..6 independent "
    "items OR executing a multi-stage sequential skill (such as folding left sleeve -> right sleeve -> bottom hem, or "
    "loading items into a top-slot appliance -> pressing its lever/lid), decompose into short 1..2-motion stages and "
    "batch them into sub_task + subtask_queue (up to 5 follow-up subtasks) in ONE call rather than packing 5..7 motions "
    "into a single monolithic sub_task. Because robot_policy_delegate already returns fresh post-action camera views "
    "and measured handoff_state, after a clean motions_done / monitor_done where placement or folding is visibly "
    "complete, do NOT spend a redundant standalone robot_observe or exploratory geometry_query turn — proceed "
    "immediately to the next batch, next stage, or episode completion. "
    "3) Focused Do-Not-Delegate Physical Boundary (Go Straight to geometry_query + robot_action Without Probing): do "
    "NOT call robot_policy_delegate for: (a) continuous container-tilting or liquid/granular pouring transfers "
    "(irreversible spill risk and continuous tilt-angle servoing), (b) threading an internal perforation/through-"
    "opening onto a post/rod where a center grasp covers the opening, or hanging a closed/narrow handle loop onto a "
    "small protruding hook/peg, (c) colinear multi-object metric lineups ordered by relative size/rank, or precision "
    "multi-item surface/stand arrangement requiring upright balancing on small pedestals/cradles, sliding planar items "
    "into tight surface frames, or seating items into recessed form-fitted molded cup/tool cavities, or (d) multi-tier "
    "unfastened freestanding towers/bridges or instant-fail rule boundaries. Use delegation_mode='coarse_handoff' ONLY "
    "for rigid body/plug items requiring sub-centimeter terminal insertion into a tight port/socket where grasping the "
    "body leaves the mating end unobstructed, then finish the final 0.02..0.05 m alignment with geometry_query + "
    "robot_action and resume robot_policy_delegate for remaining steps. "
    "4) Passive-arm auto-lock & Chunk-0 arbitration: omit lock_passive_arm by default so runtime auto-locks idle arms "
    "while arbitrating single-arm vs bimanual reach at Chunk 0 (0 steps / 0 tokens; never unlocks/swaps a holding "
    "arm); pass explicit lock_passive_arm=true only to clamp a holding arm, or false when known bimanual. "
    "Task levels sent: {sent_desc} (unless omit_global_task=true) plus sub_task (L2) and per-arm L1 motion(s). "
    "{post_close_desc}"
    "Memory: {memory_desc} Manual robot_action/robot_wait moves invalidate stale episodic keyframes automatically. "
    "Runtime guards: Chunk-0 calibrated MC confidence gates out-of-distribution calls at 0 steps "
    "(stop_reason='atom_low_confidence', with automatic 0-step L2+L1 prompt-shift rescue when L3 phrasing alone "
    "depresses confidence); adaptive sequence supervision checks progress every {every} steps (first takeover "
    "deferred until {min_takeover} steps; {streak} consecutive takeover verdict(s) stop the call), bounded to "
    "{fraction}% of remaining native steps (base {steps} steps per motion). "
    "One-Strike & Circuit-Breaker recovery: read receipt.next_action_guidance and receipt.queue_summary. Never redo "
    "subtasks already counted in completed_subtasks. After monitor_takeover or atom_low_confidence, finish THAT "
    "subtask directly with robot_action (and do steps like a takeover failure yourself for the rest of the episode); "
    "after 2 consecutive 0-completion delegations, the episode circuit-breaker pauses robot_policy_delegate so you "
    "complete remaining phases directly with batched robot_action."
)

SYNERGY_V6_DEVELOPER_TEMPLATE = """
## Bi-modal System 2 <-> Atomic VLA synergy v6 (StellarVLA-Atom)
Maximize both task accuracy and token economy by routing each physical phase cleanly on the first attempt:
- Cognitive-physical decoupling (omit_global_task): keep omit_global_task omitted (false) on direct manipulation, but pass omit_global_task=true (including on each subtask_queue item) whenever the Global Task is an indirect symbolic puzzle (arithmetic, reading printed digits/words, board games) OR contains templated category-to-destination routing rules or programmatic identifier tokens (e.g. snake_case class labels) rather than direct visual appearance — resolve the mapping once and give plain visual appearance + spatial destination in sub_task and arm motions.
- Aggressive whole_step + short-stage subtask_queue batching & zero redundant post-checks: use delegation_mode='whole_step' and batch 2..6 independent items OR sequential stages (e.g. left sleeve -> right sleeve -> bottom hem, or load top-slot appliance -> actuate lever/lid, each as a concise 1..2-motion queued subtask rather than a 6-motion monolith) into sub_task + subtask_queue in ONE call for open-top receptacle/basket/bin/box/tray/platform pick-and-place or sorting, top-slot appliance loading + lever/lid actuation, concentric bowl/wide-cup nesting, deformable cloth folding, sweeping/gathering loose items, and bimanual handovers. robot_policy_delegate returns fresh post-action camera views and handoff_state directly — after a clean motions_done / monitor_done where placement or folding is visibly achieved, do NOT burn a standalone robot_observe or exploratory geometry_query turn; proceed immediately to the next batch/phase or finish.
- Focused Do-Not-Delegate physical boundary (execute directly with geometry_query + batched robot_action without probing robot_policy_delegate): (a) continuous container-tilting or liquid/granular pouring transfers, (b) internal-perforation-on-post threading where a policy center-grasp covers the opening, or hanging closed/narrow handle loops onto small protruding hooks/pegs, (c) colinear multi-object metric lineups by relative size/rank, or precision multi-item surface/stand arrangement requiring upright balancing on small pedestals/cradles, sliding planar items into tight surface frames, or seating items into recessed form-fitted molded cup/tool cavities, and (d) multi-tier unfastened freestanding towers/bridges or instant-fail task rules. Reserve coarse_handoff ({post_close}-step post-close lift or 2-stage coarse transport) strictly for rigid body/plug items needing sub-centimeter terminal insertion into a tight port/socket whose mating end remains unobstructed for final 0.02..0.05 m robot_action insertion.
- Passive-arm auto-lock & Chunk-0 arbitration: omit lock_passive_arm by default (0-step Chunk-0 arbitration; never unlocks/swaps a holding arm).
- One-Strike & Circuit-Breaker discipline: respect receipt.next_action_guidance and receipt.queue_summary (never redo completed_subtasks). After monitor_takeover or atom_low_confidence, complete THAT subtask directly with robot_action; after 2 consecutive 0-completion delegations, complete remaining phases directly with batched robot_action without further delegation probes.
"""


def _render_synergy_v6(steps, every, streak, fraction, memory, global_task, post_close, min_takeover,
                       *, pareto_tier=None, max_actor_calls=None):
    sent_desc = ("the episode's native Global Task (L3)" if global_task == "send"
                 else "L2 + L1 only (Global Task omitted)")
    memory_desc = ("episodic keyframe memory (bounded recent + long-term frames across calls and queued subtasks)."
                   if memory == "episode" else "fresh empty memory per call.")
    post_close_desc = (
        f"When a single-motion call ends on a gripper close, the policy continues for {post_close} steps "
        f"({post_close / 25:.2f} s at 25 Hz) under the same text so the grasp lifts cleanly before returning "
        "(no 'Keep still' hold item needed). "
        if post_close > 0 else ""
    )
    tool_text = SYNERGY_V6_TOOL_TEMPLATE.format(
        sent_desc=sent_desc,
        post_close_desc=post_close_desc,
        memory_desc=memory_desc,
        every=every,
        min_takeover=min_takeover,
        streak=streak,
        fraction=int(round(fraction * 100)),
        steps=steps,
    )
    dev_text = SYNERGY_V6_DEVELOPER_TEMPLATE.format(post_close=post_close)
    tool_extra, dev_extra = _pareto_addenda(pareto_tier, max_actor_calls)
    return tool_text + tool_extra, dev_text + dev_extra


def _render_synergy_v4(steps, every, streak, fraction, memory, global_task, post_close, min_takeover,
                       *, pareto_tier=None, max_actor_calls=None):
    sent_desc = ("the episode's native Global Task (L3)" if global_task == "send"
                 else "L2 + L1 only (Global Task omitted)")
    memory_desc = ("episodic keyframe memory (bounded recent + long-term frames across calls and queued subtasks)."
                   if memory == "episode" else "fresh empty memory per call.")
    post_close_desc = (
        f"When a single-motion call ends on a gripper close, the policy continues for {post_close} steps "
        f"({post_close / 25:.2f} s at 25 Hz) under the same text so the grasp lifts cleanly before returning "
        "(no 'Keep still' hold item needed). "
        if post_close > 0 else ""
    )
    tool_text = SYNERGY_V4_TOOL_TEMPLATE.format(
        sent_desc=sent_desc,
        post_close_desc=post_close_desc,
        memory_desc=memory_desc,
        every=every,
        min_takeover=min_takeover,
        streak=streak,
        fraction=int(round(fraction * 100)),
        steps=steps,
    )
    dev_text = SYNERGY_V4_DEVELOPER_TEMPLATE.format(post_close=post_close)
    tool_extra, dev_extra = _pareto_addenda(pareto_tier, max_actor_calls)
    return tool_text + tool_extra, dev_text + dev_extra


def tool_description_l1(steps=2000, every=32, streak=1, fraction=0.8, memory="episode", global_task="send",
                        use="every", updates="fixed", post_close=0, min_motions=1, hold=0, whole_step=False,
                        whole_step_narrow_own=False, synergy=False, min_takeover=0, synergy_v4=False,
                        pareto_tier=None, max_actor_calls=None, synergy_v6=False):
    """``every``: policy steps between supervisor checks of a call with an Atom Task (every call at this gate);
    ``global_task``: wall_oss.atom_global_task; ``use``: wall_oss.atom_l1_use; ``updates``:
    wall_oss.atom_level_updates ('gripper': a call carries the motion list of one step); ``post_close``:
    wall_oss.atom_l1_post_close_steps (gripper only; 0 leaves the text unchanged); ``min_motions``:
    wall_oss.atom_l1_min_motions (2: at least two motions per call); ``hold``: wall_oss.atom_l1_hold_steps (> 0, with
    min motions 2: a hold item of that many policy steps when nothing follows); ``whole_step``:
    wall_oss.atom_l1_whole_step in force (True, with min motions 2, hold items and atom_l1_use = suited:
    WHOLE_STEP_TOOL and the whole-step list rule); ``whole_step_narrow_own``: wall_oss.atom_l1_whole_step_narrow_own
    (True, with whole_step: WHOLE_STEP_NARROW_OWN_TOOL); ``synergy``: wall_oss.atom_synergy; ``synergy_v4``:
    wall_oss.atom_synergy_v4; ``pareto_tier``: wall_oss.atom_pareto_tier; ``max_actor_calls``:
    wall_oss.atom_max_actor_calls; ``synergy_v6``: wall_oss.atom_synergy_v6; the defaults leave the text unchanged."""
    if synergy_v6:
        return _render_synergy_v6(steps, every, streak, fraction, memory, global_task, post_close, min_takeover,
                                  pareto_tier=pareto_tier, max_actor_calls=max_actor_calls)[0]
    if synergy_v4:
        return _render_synergy_v4(steps, every, streak, fraction, memory, global_task, post_close, min_takeover,
                                  pareto_tier=pareto_tier, max_actor_calls=max_actor_calls)[0]
    if synergy:
        tool_text = _render_synergy(steps, every, streak, fraction, memory, global_task, post_close, min_takeover)[0]
        return tool_text + _pareto_addenda(pareto_tier, max_actor_calls)[0]
    gripper = _l1_gripper(updates)
    min2 = _l1_min2(updates, min_motions, hold)
    whole = _l1_whole(updates, min_motions, hold, _l1_use(use), whole_step)
    narrow_own = _l1_narrow_own(whole, whole_step_narrow_own)
    policy, levels = _l1_texts(global_task, gripper)
    every_use = _l1_use(use) == "every"
    if gripper:
        use_text, target = (USE_L1_GRIPPER if every_use else USE_L1_SUITED_GRIPPER), SUPERVISOR_TARGET_L1_GRIPPER
    else:
        use_text, target = (USE_L1 if every_use else USE_L1_SUITED), SUPERVISOR_TARGET_L1
    if whole:
        levels = _swap(levels, (_LIST_DEFAULT, _list_whole(hold)))
        use_text = _swap(use_text, *WHOLE_STEP_TOOL)
        if narrow_own:
            use_text = _swap(use_text, *WHOLE_STEP_NARROW_OWN_TOOL)
    elif min2:
        levels = _swap(levels, (_LIST_DEFAULT, _list_min2(hold)))
    target = _post_close_l1(target, _POST_CLOSE_AFTER_TOOL, post_close, gripper)
    return _render(policy + use_text + levels + MEMORY[memory] + TASK_RULE + STOPPING + " " + target,
                   steps, every, streak, fraction)


def developer_text_l1(steps=2000, every=32, streak=1, fraction=0.8, memory="episode", global_task="send",
                      use="every", updates="fixed", post_close=0, min_motions=1, hold=0, whole_step=False,
                      whole_step_narrow_own=False, synergy=False, min_takeover=0, synergy_v4=False,
                      pareto_tier=None, max_actor_calls=None, synergy_v6=False):
    if synergy_v6:
        return _render_synergy_v6(steps, every, streak, fraction, memory, global_task, post_close, min_takeover,
                                  pareto_tier=pareto_tier, max_actor_calls=max_actor_calls)[1]
    if synergy_v4:
        return _render_synergy_v4(steps, every, streak, fraction, memory, global_task, post_close, min_takeover,
                                  pareto_tier=pareto_tier, max_actor_calls=max_actor_calls)[1]
    if synergy:
        dev_text = _render_synergy(steps, every, streak, fraction, memory, global_task, post_close, min_takeover)[1]
        return dev_text + _pareto_addenda(pareto_tier, max_actor_calls)[1]
    gripper = _l1_gripper(updates)
    min2 = _l1_min2(updates, min_motions, hold)
    whole = _l1_whole(updates, min_motions, hold, _l1_use(use), whole_step)
    narrow_own = _l1_narrow_own(whole, whole_step_narrow_own)
    _l1_texts(global_task)
    every_use = _l1_use(use) == "every"
    if gripper:
        template = DEVELOPER_L1_GRIPPER if every_use else DEVELOPER_L1_SUITED_GRIPPER
    else:
        template = DEVELOPER_L1 if every_use else DEVELOPER_L1_SUITED
    if whole:
        template = _swap(template, (_LIST_DEFAULT, _list_whole(hold)), *WHOLE_STEP_DEVELOPER)
        if narrow_own:
            template = _swap(template, *WHOLE_STEP_NARROW_OWN_DEVELOPER)
    elif min2:
        template = _swap(template, (_LIST_DEFAULT, _list_min2(hold)))
    template = _post_close_l1(template, _POST_CLOSE_AFTER_DEVELOPER, post_close, gripper)
    text = template.replace("{memory}", DEVELOPER_MEMORY[memory]).replace("{sent}", DEVELOPER_L1_SENT[global_task])
    return _render(text, steps, every, streak, fraction)


def supervisor_motions(motion_line):
    """The supervisor's addendum at a check where it may advance the arm motions (``motion_line``: the Atom Task line)."""
    return SUPERVISOR_MOTIONS.replace("{motions}", motion_line).replace("{{", "{").replace("}}", "}")


def adjust_schema(schema):
    """The robot_policy_delegate input schema at atom_levels_v1: no instruction (the Global Task is the native task text),
    the optional level fields instead."""
    schema["properties"].pop("instruction", None)
    for name in LEVEL_FIELDS:
        schema["properties"][name] = dict(type="string", minLength=1, maxLength=MAX_LEVEL_CHARS)
    schema["required"] = ["observation_id"]
    return schema


def adjust_schema_l1(schema, updates="fixed", per_call_omit=True, min_motions=1, hold=0, synergy=False,
                     synergy_v4=False):
    """The robot_policy_delegate input schema at atom_l1_v1: sub_task (required) and the two arm motion fields (at least
    one is required, checked at admission); no instruction. With wall_oss.atom_level_updates = gripper also the required
    left_arm_ends_on / right_arm_ends_on (close, open or none) and next_motions: up to three further items (or up to six
    under wall_oss.atom_synergy, alongside delegation_mode, lock_passive_arm and supervision_mode; plus subtask_queue
    with up to five follow-up subtasks under wall_oss.atom_synergy_v4)."""
    schema["properties"].pop("instruction", None)
    for name in L1_FIELDS:
        schema["properties"][name] = dict(type="string", minLength=1, maxLength=MAX_LEVEL_CHARS)
    if per_call_omit:
        schema["properties"]["omit_global_task"] = dict(type="boolean")
    schema["required"] = ["observation_id", "sub_task"]
    min2 = _l1_min2(updates, min_motions, hold)
    if _l1_gripper(updates):
        ends = ("left_arm_ends_on", "right_arm_ends_on")
        helps = NEXT_MOTION_ITEM_HELP_MIN2 if hold else NEXT_MOTION_ITEM_HELP
        for name in ends:
            schema["properties"][name] = dict(type="string", enum=list(ENDS_ON))
        item = {name: dict(type="string", minLength=1, maxLength=MAX_LEVEL_CHARS,
                           description=helps[name])
                for name in ("left_arm_motion", "right_arm_motion")}
        item.update({name: dict(type="string", enum=list(ENDS_ON), description=helps[name])
                     for name in ends})
        max_next = MAX_NEXT_MOTIONS_SYNERGY if (synergy or synergy_v4) else 3
        schema["properties"]["next_motions"] = dict(type="array", maxItems=max_next, items=dict(
            type="object", properties=item, required=list(ends), minProperties=2 if hold else 3,
            additionalProperties=False))
        schema["required"] = ["observation_id", "sub_task", *ends]
        if min2:
            schema["properties"]["next_motions"]["minItems"] = 1
            schema["required"].append("next_motions")
    if synergy or synergy_v4:
        schema["properties"]["delegation_mode"] = dict(
            type="string", enum=list(DELEGATION_MODES), default="whole_step")
        if synergy_v4:
            # Under v4, omitting lock_passive_arm enables auto-lock + Chunk-0 passive-arm arbitration.
            schema["properties"]["lock_passive_arm"] = dict(type="boolean")
        else:
            schema["properties"]["lock_passive_arm"] = dict(type="boolean", default=True)
        schema["properties"]["supervision_mode"] = dict(
            type="string", enum=list(SUPERVISION_MODES), default="adaptive")
        schema["properties"]["min_confidence"] = dict(
            type="number", minimum=0.0, maximum=1.0)
    if synergy_v4 and _l1_gripper(updates):
        q_next = deepcopy(schema["properties"]["next_motions"])
        q_next["description"] = SUBTASK_QUEUE_ITEM_HELP["next_motions"]
        q_props = {
            "sub_task": dict(type="string", minLength=1, maxLength=MAX_LEVEL_CHARS,
                             description=SUBTASK_QUEUE_ITEM_HELP["sub_task"]),
            "left_arm_motion": dict(type="string", minLength=1, maxLength=MAX_LEVEL_CHARS,
                                    description=SUBTASK_QUEUE_ITEM_HELP["left_arm_motion"]),
            "right_arm_motion": dict(type="string", minLength=1, maxLength=MAX_LEVEL_CHARS,
                                     description=SUBTASK_QUEUE_ITEM_HELP["right_arm_motion"]),
            "left_arm_ends_on": dict(type="string", enum=list(ENDS_ON),
                                     description=SUBTASK_QUEUE_ITEM_HELP["left_arm_ends_on"]),
            "right_arm_ends_on": dict(type="string", enum=list(ENDS_ON),
                                      description=SUBTASK_QUEUE_ITEM_HELP["right_arm_ends_on"]),
            "next_motions": q_next,
            "delegation_mode": dict(type="string", enum=list(DELEGATION_MODES), default="whole_step",
                                    description=SUBTASK_QUEUE_ITEM_HELP["delegation_mode"]),
            "lock_passive_arm": dict(type="boolean", description=SUBTASK_QUEUE_ITEM_HELP["lock_passive_arm"]),
            "subtask_note": dict(type="string", minLength=1, maxLength=1000,
                                 description=SUBTASK_QUEUE_ITEM_HELP["subtask_note"]),
        }
        if per_call_omit:
            q_props["omit_global_task"] = dict(type="boolean", description=SUBTASK_QUEUE_ITEM_HELP["omit_global_task"])
        schema["properties"]["subtask_queue"] = dict(
            type="array",
            maxItems=MAX_SUBTASK_QUEUE_SYNERGY_V4,
            items=dict(
                type="object",
                properties=q_props,
                required=["sub_task", "left_arm_ends_on", "right_arm_ends_on"],
                additionalProperties=False,
            ),
        )
    return schema
