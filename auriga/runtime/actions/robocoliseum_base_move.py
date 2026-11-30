"""``robot_base_move``: one mobile-base move as one chunk (``robocoliseum.chassis_control``, default off).

Registered only when the switch is on (``runtime/tools/builtins.py``), so the tool catalogue is unchanged
otherwise. The action (arms hold their measured joints, grippers keep their last command, every row carries
the full wheels POSE_DELTA) is built by the backend (``robot/backends/robocoliseum/embodiments/wbc.py``),
previewed (which pads it to the rows the move needs) and executed through ``ToolContext.execute``, so Harness
admission, receipts and dispatch accounting are those of robot_action. Nothing reads scene, object or
evaluator state.
"""
from copy import deepcopy

from ...core.tool_output import ToolOutput
from ..tools.registry import ToolSpec
from .robocoliseum import _response


def make_tool(runtime):
    rc = getattr(runtime, "config", runtime).robocoliseum  # create_registry may pass the Config itself
    from ...robot.backends.robocoliseum.embodiments.wbc import tool_definition

    def invoke(context, arguments, correlation):
        if not isinstance(arguments, dict):
            raise ValueError("robot_base_move_requires_object")
        if (not context.observation or not runtime.latest
                or arguments.get("observation_id") != context.observation["observation_id"]
                or runtime.latest["observation_id"] != context.observation["observation_id"]):
            raise ValueError("preview_requires_current_observation")
        compile_move = getattr(runtime.robot, "compile_base_move", None)
        if not callable(compile_move):
            raise ValueError("g2_chassis_control_unavailable")
        action = compile_move(arguments, context.identity)
        request = action.pop("base_move_request")
        preview = runtime.robot.preview_motion(action)
        if preview.get("status") != "admissible":
            return ToolOutput(dict(preview, status="failed", physics_advanced=False, executed_native_steps=0,
                                   base_move_request=request), kind="plan").response()
        action["target_command"] = deepcopy(action["command"])
        action["command"] = deepcopy(preview["command"])
        result = context.execute(action)
        result = dict(result, base_move_request=request, base_move_plan=preview.get("base_move"))
        return _response(runtime, result, correlation)

    def effect(arguments):
        return "physical"

    return ToolSpec(tool_definition(rc), invoke, frozenset({"actor", "program", "trusted_legacy"}), effect,
                    api_version="1.1", output_schemas={"plan": {"type": "object"}, "action": {
                        "type": "object", "required": ["receipt"],
                        "properties": {"receipt": {"type": "object", "required": ["status"]}}}})
