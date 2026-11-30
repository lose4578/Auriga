"""G2 tool assembly: cached pure previews and the existing physical admission port."""
from copy import deepcopy
import threading

from ...core.contracts import canonical, new_id
from ...core.tool_output import ToolOutput, ToolResponse, StructuredText, output_contract_error
from ...robot.backends.robocoliseum.contract import (
    ACTION_TYPE, FRAME, TCP, MAX_HORIZON, command_schema, option_schema, options, validate_command,
)
from ..tools.registry import ToolSpec


def instructions():
    from ...cortex.context.actor_instructions import SANDBOX_INSTRUCTIONS, OPERATION_MEMORY_INSTRUCTIONS
    return ("Use the supplied tools and their typed kind/data results. Physical actions go through robot_action or robot_wait. "
        "Preview inspects the exact joint sequence before execution; a preview does not establish task-object clearance. "
        "Use program_run for feedback loops, inspecting receipts before continuing. Program action approval is your decision, not a human approval step. "
        "For uncertain contact, stop the sequence at a useful observation and adapt from measured state. Never replay an unknown action. "
        "Use current RGB, calibrated geometry where available, and robot_information for the G2 frame and native flange conventions. "
        "Calibration/depth may be withheld by a benchmark perturbation; absent evidence remains unavailable. "
        "Do not apply ARX joint, jaw or grasp-angle conventions. Model-generated programs may compose the same tools as the actor.\n"
        + SANDBOX_INSTRUCTIONS + OPERATION_MEMORY_INSTRUCTIONS)


# robocoliseum.program_run_libraries_note: the program runtime exposes numpy and scipy to program sources
# (auriga/runtime/programs/runner.py program_runtime), while python3 run through exec_command has neither
# (Season II smokes 2026-11-15: "No module named 'numpy'" from exec_command, e.g. s2h-coin-off-i2).
PROGRAM_RUN_LIBRARIES_NOTE = ("Python libraries: numpy and scipy can be imported inside program_run sources but not "
                              "by python3 run through exec_command, so do numerical work (rotations, geometry) in "
                              "program_run; nothing needs installing.")


def _timeout_description(rc):
    text = ("Maximum execution wait in seconds for this action, including all rows; default 60. "
            "A timed-out dispatch is not automatically retried.")
    if rc is not None and rc.default_timeout_policy == "rows":
        text = ("Maximum execution wait in seconds for this action, including all rows. When omitted, "
                f"{rc.timeout_s_per_row:g} s per planned native row (settling allowance included), clamped "
                "to 60..300 and to the program's remaining time; preview reports estimated_wall_s. "
                "A timed-out dispatch is not automatically retried.")
    if rc is not None and rc.execute_timeout == "apply":
        text += " On execute, a supplied value replaces the previewed plan's deadline."
    elif rc is not None and rc.execute_timeout == "reject":
        text += " On execute, a value other than the previewed plan's deadline is rejected before dispatch."
    return text


def _motion_extensions(rc):
    """Default-off G2 motion options (robocoliseum ik_seeds, ik_alternatives, gripper_center_reference,
    cartesian_line_path); None while all are off, so no option is offered or imported."""
    if rc is None or not (getattr(rc, "ik_seeds", "single") != "single" or getattr(rc, "ik_alternatives", False)
                          or getattr(rc, "gripper_center_reference", False) or getattr(rc, "cartesian_line_path", False)
                          or getattr(rc, "pinch_point", False)):
        return None
    from ...robot.backends.robocoliseum import motion_extensions
    return motion_extensions


def _embodiment(rc):
    """Season II EmbodimentSpec (robocoliseum.embodiment_profile) or None. The two G2 profiles return
    None without importing the (unpublished) registry, so their tools stay byte-identical."""
    if getattr(rc, "embodiment_profile", "g2_omnipicker") in ("g2_omnipicker", "g2_crsb_90d", None):
        return None
    from ...robot.backends.robocoliseum.embodiments import active_spec
    return active_spec(rc)


def _rows_timeout(rc, rows, cap=None):
    upper = min(300., rc.action_timeout_s)
    value = min(max(rows*rc.timeout_s_per_row, min(60., upper)), upper)
    return value if cap is None else min(value, cap)


def definition(rc=None):
    return _definition(rc, _embodiment(rc))


def _definition(rc, spec):
    motion = _motion_extensions(rc)
    numeric = {"type": "number"}
    def vector(n, description):
        return dict(type="array", items=numeric, minItems=n, maxItems=n, description=description)
    stage = dict(type="object", additionalProperties=False, required=["arm", "kind"], properties={
        "arm": dict(type="string", enum=["left", "right"], description="Arm to change; the other arm retains its measured joints and last commanded gripper."),
        "kind": dict(type="string", enum=["move", "joint", "gripper"], description="move sets a native flange pose, joint sets seven joint angles, gripper changes only the jaw."),
        "position_m": vector(3, "Absolute native flange position in base_link metres. For move, provide this or grasp_position_m, never both."),
        "grasp_position_m": vector(3, "Absolute selected contact/grasp point in base_link metres. Requires your explicit calibrated tool_offset_local_m; no ARX or generic G2 offset is assumed."),
        "tool_offset_local_m": vector(3, "Flange-to-selected-contact vector expressed in the native flange frame, metres. Required only with grasp_position_m; obtain it from verified robot/tool geometry. The quaternion rotates this vector exactly once."),
        "quaternion_xyzw": vector(4, "Unit xyzw flange orientation in base_link. Required for move; angles are not ARX grasp angles."),
        "q_rad": vector(7, "Absolute seven arm joints in radians, in observed joint order. Required for joint."),
        "gripper_rad": dict(type="number", minimum=-.785, maximum=0, description="Signed native jaw target in radians: -0.785 open, 0 closed. Required for gripper, optional otherwise. On a move this command applies throughout the interpolated movement; use a separate gripper stage for after-arrival closure. Omission retains the previous command."),
        "hold_steps": dict(type="integer", minimum=1, maximum=MAX_HORIZON, default=1, description="Repeat this target for this many native control rows, including the first. Default 1; additional rows spend official task budget. Use measured jaw feedback to decide whether more holding is needed."),
    })
    if spec is not None:
        _spec_stage(spec, stage["properties"], vector)
    if getattr(rc, "gripper_until_still", False):
        from ...robot.backends.robocoliseum.gripper_still import extend_stage_schema
        stage = extend_stage_schema(rc, stage)
    if getattr(rc, "tcp_contract", False):  # robocoliseum.tcp_contract, robot/backends/robocoliseum/base_contract.py
        from ...robot.backends.robocoliseum.base_contract import robot_action_stage
        robot_action_stage(rc.gripper_center_offset_m, stage["properties"])
    properties = dict(
        mode=dict(type="string", enum=["preview", "direct", "execute", "inspect"], default="preview", description="preview plans without movement; direct previews then executes; execute consumes a cached plan; inspect reads a plan or action."),
        observation_id=dict(type="string", description="Current formal observation reference. Required when creating a plan."),
        command=command_schema() if spec is None else command_schema(spec),
        stages=dict(type="array", minItems=1, maxItems=32, items=stage, description="Sequential G2 moves/jaw operations. Use command instead for explicitly synchronized dual-arm/body rows; do not provide both."),
        plan_id=dict(type="string", description="Cached preview reference for execute/inspect. The original observation and exact planned command remain bound."),
        action_id=dict(type="string", description="Historical action reference for inspect; physical IDs are assigned by the Harness tool invocation."),
        expected_cursor=dict(type="integer", minimum=0, description="Reviewed plan cursor; the one-shot G2 plan starts at 0."),
        expected_revision=dict(type="integer", minimum=0, description="Reviewed plan revision; a fresh G2 plan is revision 0."),
        timeout_s=dict(type="number", exclusiveMinimum=0, maximum=300, default=60, description=_timeout_description(rc)),
        **option_schema(), **(motion.schema_properties(rc) if motion else {}),
    )
    if getattr(rc, "step_economy", "off") != "off" and getattr(rc, "chunk_dispatch", False):
        # robocoliseum.step_economy: the settle allowance is sent in parts (robot/backends/robocoliseum/step_economy.py).
        from ...robot.backends.robocoliseum.step_economy import SETTLE_DESCRIPTION_SUFFIX
        properties["max_settle_rows"] = dict(properties["max_settle_rows"], description=(
            properties["max_settle_rows"]["description"]
            + SETTLE_DESCRIPTION_SUFFIX.format(parts=int(rc.step_economy_settle_parts))))
    if getattr(rc, "chassis_control", False):  # robocoliseum.chassis_control (Season II wbc robot)
        from ...robot.backends.robocoliseum.contract import CHASSIS_WHEELS_DESCRIPTION
        properties["command"]["properties"]["wheels"]["description"] = CHASSIS_WHEELS_DESCRIPTION
    return dict(type="function", name="robot_action", description=(
        "Preview and execute G2 absolute arm/gripper/body commands. All physical execution uses Harness.execute. "
        "Default preview is read-only; inspect planned joint targets, tolerances and current RGB before executing plan_id. "
        "EEF positions name the native flange, not ARX link6 or grasp centre. IK and limit checks do not prove collision clearance. "
        "Example: {mode:'preview',observation_id:'obs_1',stages:[{kind:'gripper',arm:'right',gripper_rad:0,hold_steps:20}]}"),
        inputSchema=dict(type="object", properties=properties, additionalProperties=False))


def _spec_stage(spec, properties, vector):
    """Stage texts an EmbodimentSpec changes: joint size and the robot's default tool offset."""
    dof = spec.arm_dof
    words = {6: "six", 7: "seven"}
    properties["kind"]["description"] = properties["kind"]["description"].replace(
        "seven joint angles", f"{words.get(dof, dof)} joint angles")
    properties["q_rad"] = vector(dof, f"Absolute {words.get(dof, dof)} arm joints in radians, in observed joint order. Required for joint.")
    axis = {(1., 0., 0.): "+x", (0., 1., 0.): "+y", (0., 0., 1.): "+z"}.get(tuple(float(x) for x in spec.approach_axis),
                                                                       str(list(spec.approach_axis)))
    properties["tool_offset_local_m"]["description"] += (
        f" This robot's gripper centre is flange + {[float(x) for x in spec.tool_offset_m]} m"
        f" (approach along flange {axis}).")


def _state(runtime, observation):
    _, raw = runtime.store.resolve_artifact(observation["robot_state_ref"])
    import json
    return json.loads(raw)


def _stage_command(runtime, stages, spec=None):
    state = _state(runtime, runtime.latest)
    joints = {side: list(state["arms"][side]["q_rad"]) for side in ("left", "right")}
    poses = {side: list(state["arms"][side]["ee_pose"]["position_m"]) + list(state["arms"][side]["ee_pose"]["quaternion_xyzw"])
             for side in joints}
    grips = {}
    for side in joints:
        gripper = state["arms"][side]["gripper"]
        grips[side] = (float(gripper["command_normalized"]) * -.785
                       if "command_normalized" in gripper else float(gripper["q_rad"][0]))
    if any(stage["kind"] == "move" for stage in stages) and any(stage["kind"] == "joint" for stage in stages):
        raise ValueError("g2_batch_requires_one_arm_coordinate_kind")
    eef = any(stage["kind"] == "move" for stage in stages)
    commands = []
    for stage in stages:
        kind, side = stage["kind"], stage["arm"]
        move_fields = ({"grasp_position_m", "tool_offset_local_m", "quaternion_xyzw"}
                       if "grasp_position_m" in stage else {"position_m", "quaternion_xyzw"})
        required = {"move": move_fields, "joint": {"q_rad"}, "gripper": {"gripper_rad"}}[kind]
        allowed = required | {"arm", "kind", "hold_steps", "gripper_rad"}
        if not required <= stage.keys() or stage.keys() - allowed:
            raise ValueError("g2_stage_fields_do_not_match_kind")
        if kind == "move":
            position = stage.get("position_m")
            if "grasp_position_m" in stage:
                import numpy as np
                from scipy.spatial.transform import Rotation
                position = (np.asarray(stage["grasp_position_m"])
                    - Rotation.from_quat(stage["quaternion_xyzw"]).apply(stage["tool_offset_local_m"])).tolist()
            poses[side] = list(position) + list(stage["quaternion_xyzw"])
        elif kind == "joint":
            joints[side] = list(stage["q_rad"])
        if "gripper_rad" in stage:
            grips[side] = stage["gripper_rad"]
        targets = poses if eef else joints
        count = stage.get("hold_steps", 1)
        command = {name + "_arm": dict(kind="EEF_ABS" if eef else "JOINT_ABS", base_link=FRAME,
                    values=[deepcopy(targets[name]) for _ in range(count)]) for name in joints}
        command.update({name + "_effector": [[grips[name]] for _ in range(count)] for name in joints})
        commands.append(validate_command(command) if spec is None else validate_command(command, spec))
    result = deepcopy(commands[0])
    for command in commands[1:]:
        for key, value in command.items():
            if isinstance(value, dict):
                result[key]["values"].extend(value["values"])
            else:
                result[key].extend(value)
    return [validate_command(result) if spec is None else validate_command(result, spec)]


def make_tool(runtime):
    """Bind read-only planning and storage while execution uses ToolContext.execute. The spec replaces the built-in
    robot_action (ToolSpec.replaces_builtin) and keeps its catalog position (builtins.create_registry)."""
    lock = threading.RLock()
    rc = getattr(getattr(runtime, "config", None), "robocoliseum", None)
    motion = _motion_extensions(rc)
    spec = _embodiment(rc)

    def defaulted_timeout(arguments, correlation):
        """Return (defaulted, program cap): a program-inserted timeout_s is a cap, not a choice."""
        if "timeout_s" not in arguments:
            return True, None
        programs = getattr(runtime, "programs", None)
        if programs is None or not isinstance(correlation, dict) or not correlation.get("program_id"):
            return False, None
        entry = getattr(programs, "entries", {}).get(correlation["program_id"])
        if isinstance(entry, dict) and arguments["timeout_s"] != entry.get("_explicit_timeout"):
            return True, arguments["timeout_s"]
        return False, None

    def read_plan(identifier):
        plan = runtime.store.read_state("g2_plan", identifier)
        if not plan:
            raise ValueError("unknown_g2_plan")
        return plan

    def public_plan(plan):
        result = {key: deepcopy(value) for key, value in plan.items() if key != "actions"}
        # The reviewed command already contains the joint route; do not repeat
        # its target arrays in model-facing data.
        result.get("preview", {}).pop("joint_targets", None)
        return result

    def invoke(context, arguments, correlation):
        mode = arguments.get("mode", "preview")
        arguments, extension = motion.prepare(rc, arguments, mode) if motion else (arguments, None)
        if mode == "inspect" and arguments.get("action_id"):
            return ToolOutput(context.read_action(arguments["action_id"]), kind="action").response()
        if mode in {"inspect", "execute"}:
            plan = read_plan(arguments.get("plan_id"))
        else:
            if not context.observation or arguments.get("observation_id") != context.observation["observation_id"]:
                raise ValueError("preview_requires_current_observation")
            if ("command" in arguments) == ("stages" in arguments):
                raise ValueError("g2_requires_command_or_stages")
            stages, segments = arguments.get("stages"), []
            if getattr(rc, "gripper_until_still", False):
                from ...robot.backends.robocoliseum.gripper_still import lower_stages
                stages, segments = lower_stages(rc, stages)
            if spec is not None:
                commands = ([validate_command(arguments["command"], spec)] if "command" in arguments
                            else _stage_command(runtime, stages, spec))
            else:
                commands = ([validate_command(arguments["command"])] if "command" in arguments
                            else _stage_command(runtime, stages))
            action = dict(schema_version="0.1", **context.identity, world_kind="observed", type=ACTION_TYPE,
                action_id=new_id("action"), based_on_observation_id=arguments["observation_id"], mode="absolute",
                frame_id=FRAME, tcp_config_id=TCP, timeout_s=arguments.get("timeout_s", 60),
                command=commands[0], **options(arguments))
            if extension:
                action["motion_extension"] = extension
            preview = runtime.robot.preview_motion(action)
            if isinstance(preview, dict) and "jaw_symmetry_target_command" in preview:
                # robocoliseum.ik_jaw_symmetry='nearest': the EEF targets the plan actually solved.
                preview = dict(preview)
                action["command"] = preview.pop("jaw_symmetry_target_command")
            if extension:
                motion.retain(action, preview)
            if segments:
                from ...robot.backends.robocoliseum.gripper_still import bind_segments
                preview = bind_segments(segments, preview, action)
            if preview.get("status") not in {"admissible", "planned"}:
                return ToolOutput(dict(preview, status="failed", physics_advanced=False, executed_native_steps=0), kind="plan").response()
            if rc is not None and rc.default_timeout_policy == "rows":
                rows = (len(preview["command"]["left_arm"]["values"]) + action.get("max_settle_rows", 0)
                        + preview.get("check_hold_reserve_rows", 0))
                preview = dict(preview, estimated_wall_s=round(rows*rc.timeout_s_per_row, 3))
                defaulted, cap = defaulted_timeout(arguments, correlation)
                if defaulted:
                    action["timeout_s"] = round(_rows_timeout(rc, rows, cap), 3)
            # Cache the explicit compiled joint path, never recompute an EEF solution after approval.
            action["target_command"] = deepcopy(action["command"])
            action["command"] = deepcopy(preview["command"])
            identifier = new_id("plan")
            plan = dict(plan_id=identifier, status="planned", plan_revision=0, executed_batch_native_steps=0,
                observation_id=arguments["observation_id"], actions=[action], preview=preview, last_action_id=None)
            runtime.store.set_state("g2_plan", identifier, plan)
        if mode in {"inspect", "preview"}:
            return ToolOutput(public_plan(plan), kind="plan").response()
        with lock:
            plan = read_plan(plan["plan_id"])
            if plan.get("last_action_id"):
                result = context.read_action(plan["last_action_id"])
                return _response(runtime, result, correlation)
            if plan["status"] != "planned":
                raise ValueError("g2_plan_already_in_flight_or_unknown")
            if arguments.get("expected_revision", 0) != 0 or arguments.get("expected_cursor", 0) != 0:
                raise ValueError("g2_plan_review_changed")
            if not runtime.latest or runtime.latest["observation_id"] != plan["observation_id"]:
                raise ValueError("stale_observation")
            action = plan["actions"][0]
            if mode == "execute" and "timeout_s" in arguments and rc is not None and rc.execute_timeout != "ignore":
                if rc.execute_timeout == "reject" and arguments["timeout_s"] != action["timeout_s"]:
                    raise ValueError("g2_execute_timeout_differs_from_plan")
                value = arguments["timeout_s"]
                if type(value) not in (int, float) or not 0 < value <= min(300., rc.action_timeout_s):
                    raise ValueError("invalid_g2_execute_timeout")
                # Program admission still checks this value against the remaining work time.
                action = dict(action, timeout_s=value)
            plan["status"] = "executing"
            runtime.store.set_state("g2_plan", plan["plan_id"], plan)
        result = context.execute(action)
        with lock:
            plan["last_action_id"] = result["request"]["action_id"]
            plan["status"] = result["receipt"]["status"]
            plan["executed_batch_native_steps"] = result["receipt"].get("executed_control_steps")
            plan["plan_revision"] = 1
            runtime.store.set_state("g2_plan", plan["plan_id"], plan)
        result = dict(result, plan_id=plan["plan_id"])
        return _response(runtime, result, correlation)

    def effect(arguments):
        mode = arguments.get("mode", "preview")
        return "physical" if mode in {"execute", "direct"} else "plan" if mode == "preview" else "read"
    return ToolSpec(_definition(rc, spec), invoke, frozenset({"actor", "program", "trusted_legacy"}), effect,
        api_version="1.1", output_schemas={"plan": {"type": "object"}, "action": {
            "type": "object", "required": ["receipt"], "properties": {"receipt": {"type": "object", "required": ["status"]}}}},
        replaces_builtin=True)


def _response(runtime, result, correlation):
    from ..tools.actions import _action_response
    try:
        return _action_response(runtime, result, correlation)
    except Exception:
        return output_contract_error(ToolResponse([StructuredText(result, "action_result")],
            data=result, kind="action", data_projection="action_result"), "robot_action", "action_feedback_unavailable", "/content")
