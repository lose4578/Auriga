"""RoboCasa365 actor startup text: the observation contract, the execution contract, the domain guidance and the
benchmark name.

Two texts exist. ``robocasa.legacy_observation_contract`` (the v1 parity condition) keeps the v1 texts verbatim (Auriga-
Robocasa e3313d6: ``auriga/robocasa_guidance.py`` NATIVE and OBJECT_TABLE, and the RoboCasa observation contract of
``auriga/gateway.py``), together with the fixed ARX execution text and handoff policy of the shared actor instructions;
they name legacy behaviour (privileged task predicates, the navview camera, RPent world maps). Otherwise the startup
text is this backend's own contract: an observation contract naming exactly what the run delivers (its cameras, its
measured robot state and the tools that return world points), a RoboCasa execution contract in place of the ARX
execution text (``TASK_INSTRUCTIONS`` and ``EXECUTION_INSTRUCTIONS``; no handoff policy for the single arm) and, with
``robocasa.guidance``, domain guidance without task predicates; with ``robocasa.public_task_rules`` the task prompt lists
the task's public success conditions and the guidance adds one sentence asking for a check of each listed condition
against measured evidence (``TASK_RULES_RULE``; with ``robocasa.public_task_rules_catalog=v2``, whose rules state what
the cameras show, the camera images head that evidence). Neither text says when or why an episode ends. The
guidance was adapted from RPent ``robots/robocasa/prompts/evaluate.py`` (RLinf/RPent, Apache-2.0, Copyright 2026 The
RPent Authors); its RPent-primitive and VLA rules are not ported, as only native stage control is.
"""
from ...robot.backends.robocasa.binding import BENCHMARK_NAME  # noqa: F401  (the backend declares the name)
from .actor_instructions import OPERATION_MEMORY_INSTRUCTIONS, SANDBOX_INSTRUCTIONS

# v1 auriga/robocasa_guidance.py NATIVE, verbatim ({plan_update} was the v1 inline_plan_update sentence, not ported).
NATIVE = """## RoboCasa365 domain guidance (native control)
- Budget: the episode has {request_limit} model requests in total and every tool call costs one. Spend them on robot_action programs that change the scene. Submit task_plan once at the start; update it only when the strategy changes, not after every action.{plan_update} Do not read harness source files.
- The robot is a mobile-base PandaOmron in a kitchen. Coordinates are world metres; z is up and counter tops are near z 0.9. Base headings are world yaw in radians.
- Name targets by pixels: give a move/grasp/place/press stage target_px (pixels firmly on the target in the LATEST image of that camera) INSTEAD of position_m, and the robot back-projects them itself (reported as target_position_m). Use back_project_batch only for points you need as numbers (base parking, axis points, line directions); query_world_map finds things within a height band.
- Put a whole sub-goal in ONE robot_action call. Execution checks reachability of the arm targets before moving and rejects an unreachable program without motion, so preview only to compare alternatives.
- Reachability (physical): the arm mount is about 0.70 m above the floor plus the torso height (0-0.34 m) and the grip site reaches roughly 0.85 m from it. Objects on the floor are out of reach, so a dropped object usually cannot be recovered.
- There is no fixture collision model: choose entry poses and routes in free space (transit, via_m), and treat blocked_or_stalled as contact.
- Every side action and threshold (tolerance, backoff_m, transit, grip_target, grip_guard, carry_check, tuck, probe_m, min_progress_fraction, chunk_deg, stall_guard) is a robot_action field with its default in the contract; results echo the values used (effective_tolerances, effective_params, armed_thresholds). Set grip_target 'fixture_handle' when the jaws hold a handle, knob or lever of a fixture.
- Each result includes task_progress (live success predicates); the episode ends automatically when the task's _check_success() passes. Use success_criteria to read the exact predicate."""

# v1 robocasa.object_table: one rule naming the tool (its contract carries the field docs).
OBJECT_TABLE = ("- object_table(labels) returns SAM masks lifted to world-map 3D; labels are your own noun phrases.")

# v1 auriga/gateway.py ROBOCASA_OBSERVATION_BASE + ROBOCASA_NO_ROBOT_ACTION, verbatim. It says robot_action is
# unavailable although the native robot_action is the backend's physical tool: a v1 prompt defect kept for parity.
LEGACY_OBSERVATION_CONTRACT = (
    "Your observation contract is RGB from agentview, wrist and navview cameras, the measured end-effector pose, "
    "mobile-base pose and gripper finger positions of a PandaOmron mobile manipulator in a RoboCasa365 kitchen. Act "
    "with the declared RoboCasa primitives; each returns its result and a fresh observation. back_project_batch and "
    "query_world_map read the latest recorded world map. Use the success_criteria and task_progress tools when they "
    "are available. robot_action is not available for this backend.")

# The domain guidance of the current contract: the v1 rules without task predicates, the episode end or the harness
# source. {request_limit} is model.max_completed_responses; {world_points} and {object_table} are the rules of the
# world-point tools and of object_table, present only when the run publishes them, {evidence} names what the actor
# can judge the task from, and {task_rules} is TASK_RULES_RULE when the task prompt lists the public task rules.
GUIDANCE = """## RoboCasa365 domain guidance (native control)
- Budget: the episode allows {request_limit} model responses in total: each response you complete (one per tool-call round, and the final message) and each context compaction counts one; failed attempts do not. Spend them on robot_action programs that change the scene. Submit task_plan once at the start; update it only when the strategy changes, not after every action.
- The robot is a mobile-base PandaOmron in a kitchen. Coordinates are world metres; z is up and counter tops are near z 0.9. Base headings are world yaw in radians.{world_points}
- Put a whole sub-goal in ONE robot_action call. Execution checks reachability of the arm targets before moving and rejects an unreachable program without motion, so preview only to compare alternatives.
- Reachability (physical): the arm mount is about 0.70 m above the floor plus the torso height (0-0.34 m) and the grip site reaches roughly 0.85 m from it. Objects on the floor are out of reach, so a dropped object usually cannot be recovered.
- There is no fixture collision model: choose entry poses and routes in free space (transit, via_m), and treat blocked_or_stalled as contact.
- Every side action and threshold (tolerance, backoff_m, transit, grip_target, grip_guard, carry_check, tuck, probe_m, min_progress_fraction, chunk_deg, stall_guard) is a robot_action field with its default in the contract; results echo the values used (effective_tolerances, effective_params, armed_thresholds). Set grip_target 'fixture_handle' when the jaws hold a handle, knob or lever of a fixture.
- Judge the state of the task yourself from {evidence}: tool results report what the robot did and measured, not the state of the task.{object_table}{task_rules}"""
WORLD_POINT_RULE = "\n" + NATIVE.splitlines()[3]      # the v1 target_px / back_project_batch / query_world_map rule
OBJECT_TABLE_RULE = "\n- object_table(labels) returns SAM masks lifted to 3-D world points; labels are your own noun phrases."
# robocasa.public_task_rules: the one sentence that goes with the success conditions listed in the task prompt. It asks
# for a check against measured evidence before a turn ends as complete and says nothing about what follows a turn;
# {checks} names the measured evidence the run publishes (object_table, back_project_batch, the robot state; with
# catalogue version 2 the camera images first).
TASK_RULES_RULE = ("\n- Before ending a turn as complete, check every listed task success condition against measured "
                   "evidence ({checks}), and act on any condition that is not clearly met.")

# The world-point reads a run can publish, in the order the observation contract names them (the actor catalog decides).
WORLD_POINT_TOOLS = ("back_project_batch", "query_world_map", "robot_action target_px", "object_table")

# The RoboCasa execution contract: it replaces actor_instructions.TASK_INSTRUCTIONS and the ARX tools, motion, coordinate,
# feedback and program sections. SANDBOX_INSTRUCTIONS and OPERATION_MEMORY_INSTRUCTIONS stay embedded verbatim, so
# actor_instructions.instructions sets the shell sentence for the run's sandbox mode and drops the memory section when
# operation_memory is disabled, exactly as in the shared text.
TASK_INSTRUCTIONS = """## Task and evidence
Use the supplied task, images, measured robot state and available tools to complete the task.
Run autonomously: decide the plan and tool arguments yourself.
Resolve problems and continue without asking for human input or confirmation.
The world advances only while robot_action executes a stage program; observations, previews, world-point reads, programs and wall-clock sleep do not advance it.
Runtime capabilities are supplied below. Use their coordinate conventions and limits.
Do not read hidden object state, evaluator internals or private task assets.
"""

EXECUTION_INSTRUCTIONS = """## Tools and execution
Call the supplied tools directly. Their results contain text and independent images; use the images
as visual feedback. No JavaScript wrapper, image extraction or base64 printing is needed.
""" + SANDBOX_INSTRUCTIONS + """\
robot_action is the only physical tool: one execute call runs an ordered stage program on the robot and returns its
receipt with a fresh observation; mode='preview' checks a program without moving. Await each robot_action call before
the next one, and never execute or retry a program while reading its result. Execute checks every arm target before
moving and runs nothing when one is unreachable; it then runs the stages in order and stops at the first failed stage
unless continue_on_failure=true. Completed stages stay done: after a failure, continue from the measured state and the
completed range instead of repeating them. Tool success is distinct from physical success.

## Feedback and next decision
Inspect each result and its images before requesting another image or correcting a target. Distinguish commanded
targets, measured state and your own object judgments; missing evidence remains unknown. Images of historical frames
retain historical state; current budgets are separately identified. Use the actions that advance the task to test your
assumptions where possible: a useful approach, lift or withdrawal can also provide evidence. Add a separate probe only
if its answer changes the next decision and is not available in existing feedback.

## Programs
program_run cannot call robot_action: use programs for computation and read-only tool calls, and call robot_action
yourself. Python client.call returns success, kind, data and display contentItems; read typed data directly and treat
missing or untyped data as unknown. program_run/program_status forward tool images separately and return the final
observation; do not print image base64 into stdout. Program exit status does not prove anything about the robot or the
task.""" + OPERATION_MEMORY_INSTRUCTIONS


def _listed(names):
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else "".join(names)


def world_point_tools(catalog):
    """The world-point reads of an actor catalog (``{name: definition}`` of the published actor tools), in
    WORLD_POINT_TOOLS order: back_project_batch, query_world_map, robot_action target_px (when its stage schema has
    the field) and object_table."""
    stage = (((catalog.get("robot_action") or {}).get("inputSchema") or {}).get("properties") or {}).get("stages") or {}
    published = set(catalog)
    if "target_px" in ((stage.get("items") or {}).get("properties") or {}):
        published.add("robot_action target_px")
    return tuple(name for name in WORLD_POINT_TOOLS if name in published)


def observation_contract(cameras, *, world_points=(), torso=False, calibration=False, legacy=False):
    """The actor observation contract of a RoboCasa run.

    ``legacy`` (robocasa.legacy_observation_contract): the v1 text verbatim. Otherwise the contract names what the run
    delivers: its published ``cameras`` (camera ids of its first observation), the measured state (``torso``: the
    torso height outside the legacy worker contract), ``calibration`` (each observation carries camera intrinsics and
    poses) and ``world_points``, the published reads of the world points the robot computes from rendered depth
    (world_point_tools); robot_action is the physical tool. It never says when an episode ends."""
    if legacy:
        return LEGACY_OBSERVATION_CONTRACT
    names = list(cameras)
    if not names or any(not isinstance(name, str) or not name for name in names):
        # Named from the first observation: without it there is no contract to state.
        raise ValueError("robocasa_observation_contract_requires_published_cameras")
    state = ("the measured end-effector pose, mobile-base pose, torso height and gripper finger opening" if torso
             else "the measured end-effector pose, mobile-base pose and gripper finger opening")
    text = (f"Your observation contract is RGB from the {_listed(names)} camera{'s' if len(names) > 1 else ''}, {state} of "
            "a PandaOmron mobile manipulator in a RoboCasa365 kitchen, and the task's language instruction.")
    if calibration:
        text += " Each observation also carries each camera's intrinsics and world pose at its control step."
    reads = list(world_points)
    if reads:
        text += (" World points (world metres) are computed by the robot from each camera's rendered depth image and that "
                 "camera's intrinsics and pose at the same control step; they reach you only through " + _listed(reads)
                 + ", and the depth images " + ("themselves are" if calibration else "and camera parameters are")
                 + " not delivered.")
    return text + (" No object, fixture, contact or task state is delivered: judge it from these observations. "
                   "robot_action runs this backend's native stage programs; its contract lists the stage kinds, fields "
                   "and defaults, and each call returns its result and a fresh observation.")


def task_rules_rule(*, object_table=False, world_points=False, camera_images=False):
    """TASK_RULES_RULE with the measured evidence the run publishes: the camera images with ``camera_images`` (catalogue
    version 2, whose rules state visible evidence: the sink's water stream, the burner flames, the coffee stream),
    ``object_table`` and ``back_project_batch`` (``world_points``) when published, and always the measured robot state
    (the images instead of both reads). Without ``camera_images`` the version 1 sentence, byte for byte."""
    reads = [name for name, published in (("camera images", camera_images), ("object_table", object_table),
                                          ("back_project_batch", world_points)) if published]
    checks = _listed(reads + ["the measured robot state"]) if reads else "the images and the measured robot state"
    return TASK_RULES_RULE.format(checks=checks)


def guidance(*, request_limit, object_table=False, legacy=False, world_points=False, task_rules=False,
             task_rules_catalog="v1"):
    """The native-control domain guidance (robocasa.guidance).

    ``request_limit`` is the run's counted model-response budget (model.max_completed_responses), which the text
    states (so it is required). ``legacy`` (robocasa.legacy_observation_contract): the v1 text, which names task
    predicates and the episode end; ``object_table`` (robocasa.object_table) appends its object_table rule. Otherwise
    the current text, whose target-pixel and world-point rule needs ``world_points`` (back_project_batch,
    query_world_map and target_px published) and whose object_table rule needs ``object_table`` (the tool published).
    ``task_rules`` (robocasa.public_task_rules: the task prompt lists the task's public success conditions) appends
    task_rules_rule in either wording, naming the camera images among its evidence when ``task_rules_catalog``
    (robocasa.public_task_rules_catalog) is ``v2``; without ``task_rules`` both texts are unchanged."""
    if type(request_limit) is not int or request_limit < 1:
        raise ValueError("native_guidance_requires_request_limit")
    rules = (task_rules_rule(object_table=object_table, world_points=world_points,
                             camera_images=task_rules_catalog == "v2") if task_rules else "")
    if legacy:
        text = NATIVE.format(request_limit=request_limit, plan_update="")
        return (text + "\n" + OBJECT_TABLE if object_table else text) + rules
    return GUIDANCE.format(request_limit=request_limit, world_points=WORLD_POINT_RULE if world_points else "",
                           evidence=("the images, the measured robot state and the world points" if world_points
                                     else "the images and the measured robot state"),
                           object_table=OBJECT_TABLE_RULE if object_table else "", task_rules=rules)
