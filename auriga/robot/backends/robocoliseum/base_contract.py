"""G2 base-contract fixes (``robocoliseum.tcp_contract``, ``robocoliseum.urdf_on_request``,
``robocoliseum.geometry_contract``).

All three switches are model-visible conditions and default off. This module is not
part of ``actor_source.SOURCE_FILES``; the published callers
(``runtime/tools/builtins.py``, ``runtime/tools/handlers.py``,
``runtime/actions/robocoliseum.py``) import it lazily and only when a switch is
on, so with all off every tool definition, reply and row is unchanged.

``tcp_contract`` gives the model one TCP value. The G2 gripper centre
(``gripper_{l,r}_center_link``, the midpoint between the jaw fingers) is the
native flange (``arm_{l,r}_end_link``) plus ``[0, 0, gripper_center_offset_m]``
in flange axes, with the flange orientation. The default 0.14845 m is the
running simulator's value (native check 2026-11-11, docs/development/robocoliseum.md);
the shipped IK URDF places ``gripper_*_base_link`` on the flange and omits the
5.37 mm mounted spacer, so its centre joint (0.14308 m) is not the TCP; every
robot_information record that carries the URDF or its parsed joint tree gets that
annotation.

``urdf_on_request`` is a separate factor: the URDF (about 65 kB) is no longer
inlined at thread start; ``robot_information`` ``section='urdf'`` (and ``'all'``)
returns it (annotated when ``tcp_contract`` is also on).

``geometry_contract`` repairs the G2 geometry/depth contract: ``geometry_query``
``kind='help'`` names the calibration frame (it returned ``frame_id: null``,
which the output contract rejects as ``result_schema_mismatch``), batch results
carry the frame of their sub-results instead of a fixed ``env_origin``, G2 tool
texts drop ARX/env_origin/cam_head wording, and ``depth_points`` exposes the
previously hidden 15 mm neighbourhood spread limit as ``max_depth_spread_m``.
"""
from copy import deepcopy
import re
import xml.etree.ElementTree as ElementTree

from .contract import CAMERAS, FRAME

GUIDE_MARKER = "\nInput field guide (use only fields applicable to the selected mode/kind):\n"
# The ARX-only overlay is left untouched; it is a separate catalogue decision.
UNTOUCHED_TOOLS = frozenset({"robot_contact_overlay"})


def _section(config):
    return getattr(config, "robocoliseum", None)


def tcp_enabled(config):
    return bool(getattr(_section(config), "tcp_contract", False))


def geometry_enabled(config):
    return bool(getattr(_section(config), "geometry_contract", False))


def urdf_on_request_enabled(config):
    return bool(getattr(_section(config), "urdf_on_request", False))


def information_enabled(config):
    """A switch that rewrites robot_information records."""
    return tcp_enabled(config) or urdf_on_request_enabled(config)


def enabled(config):
    return information_enabled(config) or geometry_enabled(config)


# ---------------------------------------------------------------- TCP contract

def tcp_offset_m(config):
    return float(_section(config).gripper_center_offset_m)


def _number(value):
    return format(value, ".6g")


def tcp_text(config):
    offset = _number(tcp_offset_m(config))
    return (f"The G2 TCP (gripper centre between the jaw fingers, gripper_{{l,r}}_center_link) is the native "
            f"flange plus [0, 0, {offset}] m in flange axes, with the flange orientation")


def tcp_record(config):
    """Model-visible TCP fact for robot_information default/all."""
    return dict(point="gripper_{l,r}_center_link: midpoint between the jaw fingers",
                tool_offset_local_m=[0.0, 0.0, tcp_offset_m(config)],
                axes="native flange (arm_{l,r}_end_link) axes; the TCP keeps the flange orientation",
                use="robot_action grasp_position_m with this tool_offset_local_m targets the TCP")


def geometry_scope(config):
    return ("Native robot joint reference; physical control limits come from the mounted robot USD. "
            + tcp_text(config) + ". Finger/scoop contact surfaces and task-object collision geometry are not modelled.")


CENTER_JOINT = re.compile(r"gripper_[lr]_center_joint$")


def urdf_center_joints(urdf_text):
    """``{joint name: z metres}`` of the URDF gripper-centre joints (empty when absent)."""
    try:
        root = ElementTree.fromstring(urdf_text)
    except ElementTree.ParseError:
        return {}
    result = {}
    for joint in root.iter("joint"):
        name = joint.get("name", "")
        origin = joint.find("origin")
        if CENTER_JOINT.search(name) and origin is not None:
            try:
                result[name] = float(origin.get("xyz", "").split()[2])
            except (IndexError, ValueError):
                continue
    return result


def model_center_joints(model):
    """``{joint name: z metres}`` of the gripper-centre joints in a parsed robot_model."""
    result = {}
    for joint in (model or {}).get("joints", []) if isinstance(model, dict) else []:
        name = joint.get("name") or ""
        try:
            z = float(joint["T_parent_joint"][2][3])
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if CENTER_JOINT.search(name):
            result[name] = z
    return result


def center_joint_note(config, joints, subject):
    """Why the URDF centre joints (``subject`` names where the model sees them) are not the TCP."""
    offset = tcp_offset_m(config)
    if not joints:
        return tcp_text(config) + "."
    values = sorted(set(joints.values()))
    names = "/".join(sorted(joints))
    spacer = [round((offset - value) * 1000, 2) for value in values]
    return (f"{subject} puts gripper_{{l,r}}_base_link on the flange, so {names} "
            f"(z {', '.join(_number(value) for value in values)} m) omit the mounted "
            f"{', '.join(_number(value) for value in spacer)} mm flange spacer and are not the TCP. "
            + tcp_text(config) + ".")


def urdf_note(config, urdf_text):
    return center_joint_note(config, urdf_center_joints(urdf_text), "This IK URDF")


def robot_information(config, section, result, urdf_text):
    """Rewrite one backend robot_information record (tcp_contract and/or urdf_on_request on)."""
    tcp, on_request = tcp_enabled(config), urdf_on_request_enabled(config)
    if section == "urdf":  # only offered under urdf_on_request
        lean = {key: result[key] for key in ("robot_id", "robot_model_id", "section", "frame_id")}
        if urdf_text is None:
            return dict(lean, available=False, reason="g2_native_urdf_unavailable_for_injected_kinematics")
        return dict(lean, available=True, urdf=urdf_text,
                    **({"urdf_note": urdf_note(config, urdf_text)} if tcp else {}))
    if on_request and section == "default":
        result.pop("urdf", None)
        result["urdf_on_request"] = ("robot_information section='urdf' returns the native IK URDF text "
                                     "(joint tree and limits).")
    if on_request and section == "all" and urdf_text is not None:
        result["urdf"] = urdf_text
    if not tcp:
        return result
    result["geometry_scope"] = geometry_scope(config)
    result["tcp"] = tcp_record(config)
    if "urdf" in result:
        result["urdf_note"] = urdf_note(config, result["urdf"])
    if "robot_model" in result:
        result["robot_model_note"] = center_joint_note(
            config, model_center_joints(result["robot_model"]), "robot_model follows the IK URDF, which")
    return result


def robot_information_definition(config, definition):
    tcp, on_request = tcp_enabled(config), urdf_on_request_enabled(config)
    definition = deepcopy(definition)
    if on_request:
        sections = definition["inputSchema"]["properties"]["section"]["enum"]
        if "urdf" not in sections:
            sections.insert(1, "urdf")
        definition["inputSchema"]["examples"] = [{}, {"section": "calibration"}, {"section": "urdf"}]
    supplied = ([] if on_request else ["the IK URDF"]) + ["interface conventions"] + (["the TCP"] if tcp else [])
    default = ", ".join(supplied[:-1]) + " and " + supplied[-1] if len(supplied) > 1 else supplied[0]
    scope = (tcp_text(config) + "; finger/scoop contact surfaces and task-object collision geometry are not "
             "modelled." if tcp else "This IK-only URDF does not provide calibrated gripper/scoop contact offsets "
             "or task-object collision geometry.")
    definition["description"] = (
        "Read G2 robot-only kinematics and native command conventions without moving. "
        f"default supplies {default}; " + ("urdf returns the native IK URDF text; " if on_request else "")
        + "kinematics supplies its parsed joint tree; control supplies units and solver objective; all repeats "
        "the full reference" + (" including the URDF" if on_request else "") + ". calibration reads the latest "
        "formal camera calibration, preserving unavailable cameras. " + scope + " Omit robot_id for the current robot.")
    return definition


def robot_action_stage(offset_m, properties):
    """grasp_position_m/tool_offset_local_m descriptions of a G2 robot_action stage."""
    offset = _number(float(offset_m))
    properties["grasp_position_m"]["description"] = (
        "Absolute base_link position in metres of the point that tool_offset_local_m names, normally the TCP "
        f"(gripper centre between the jaw fingers, tool_offset_local_m=[0, 0, {offset}]). For move, provide this "
        "or position_m, never both.")
    properties["tool_offset_local_m"]["description"] = (
        "Flange-to-target-point vector in native flange axes, metres. Required only with grasp_position_m. "
        f"The G2 TCP (gripper centre) is [0, 0, {offset}]; a fingertip or another tool point needs its own "
        "verified offset. The quaternion rotates this vector exactly once.")
    return properties


# ----------------------------------------------------------- geometry contract

_CAMERA = {"cam_head": "head", "cam_right_wrist": "hand_right", "cam_left_wrist": "hand_left"}
# Ordered (longest first); each rewrites a shared ARX/RoboDojo phrase to its G2 meaning.
_TEXT = (
    ("Grasp/place candidates and the fixed skill_help catalogue require registered ARX contact geometry; "
     "G2 returns unsupported for those operations.",
     "grasp_candidates, place_candidates and skill_help return unsupported on G2: no gripper contact geometry "
     "is registered."),
    ("Grasp/place candidates and skill_help require registered ARX contact geometry.",
     "Grasp/place candidates and skill_help return unsupported on G2 (no gripper contact geometry is registered)."),
    ("ARX grasp candidates only: optional jaw-opening bound 0.005..0.088807166 metres, default 0.088807166; "
     "not a G2 jaw model or grasp verification.",
     "grasp_candidates only, unsupported on G2: optional jaw-opening bound 0.005..0.088807166 metres, "
     "default 0.088807166."),
    ("ARX place candidates only: optional yaw -180..180 degrees, default 0, using the ARX robot_action "
     "grasp-angle convention; not a native G2 flange orientation.",
     "place_candidates only, unsupported on G2: optional yaw -180..180 degrees, default 0."),
    ("Coordinates are calibration-frame metres: env_origin for RoboDojo, base_link for G2;",
     "Coordinates are base_link metres (the observation calibration frame);"),
    ("defaults to and must match the observation calibration reference: env_origin for RoboDojo or base_link for G2.",
     "defaults to and must match the observation calibration reference, base_link."),
    ("Distances use env_origin metres;", "Distances use base_link metres (the observation calibration frame);"),
    ("(normally env_origin)", "(base_link)"),
    ("normally env_origin.", "base_link."),
    ("link6/flange position", "native flange position"),
    ("such as cam_head or cam_right_wrist", "such as head or hand_right"),
    ('["env_origin","base_link"]', '["base_link"]'),
    ('"cam_head"', '"head"'),
)


def _rewrite_text(text):
    for old, new in _TEXT:
        text = text.replace(old, new)
    return text


def _rewrite(value):
    if isinstance(value, dict):
        result = {key: _rewrite(item) for key, item in value.items()}
        if result.get("enum") == ["env_origin", FRAME]:
            result["enum"] = [FRAME]
        return result
    if isinstance(value, list):
        return [_rewrite(item) for item in value]
    if isinstance(value, str):
        return _CAMERA.get(value, _rewrite_text(value))
    return value


def max_depth_spread_schema():
    from ....perception.depth.depth_geometry import REQUEST_PARAMETERS
    schema = deepcopy(REQUEST_PARAMETERS["max_depth_spread_m"])
    schema["description"] = (
        "depth_points only: largest accepted depth range in metres (max minus min optical z) over the "
        "(2*radius_px+1)^2 neighbourhood of each pixel, default 0.015, range 0.0005..0.15. A pixel whose "
        "neighbourhood spreads further (an edge between surfaces) or has an invalid neighbour is returned "
        "uncertain with depth_spread_m. Raise it for steep or thin surfaces you have judged to be one surface; "
        "quality.max_depth_spread_m reports the value applied.")
    return schema


def _add_depth_spread(definition):
    request = definition["inputSchema"]["properties"]["request"]
    for branch in request.get("oneOf", []):
        kind = branch.get("properties", {}).get("kind", {})
        if kind.get("const") == "depth_points":
            branch["properties"]["max_depth_spread_m"] = max_depth_spread_schema()


def geometry_definition(name, definition):
    """G2 wording, frames and depth_points parameter for one tool definition."""
    if name in UNTOUCHED_TOOLS:
        return definition
    head, marker, _ = definition["description"].partition(GUIDE_MARKER)
    item = _rewrite(dict(definition, description=head))
    if name == "depth_query":
        _add_depth_spread(item)
    if not marker:
        return item
    from ....runtime.tools.definitions import _with_input_guide
    return _with_input_guide(item)


def rewrite_definition(name, definition, config):
    """Builtins hook: applied to every G2 tool definition while a switch is on."""
    if information_enabled(config) and name == "robot_information":
        definition = robot_information_definition(config, definition)
    if geometry_enabled(config):
        definition = geometry_definition(name, definition)
    return definition


def geometry_help(result, frame_id):
    """Schema-valid geometry_query help for G2 (geometry_contract on)."""
    result = deepcopy(result)
    result["frame_id"] = frame_id
    result["common"] = result["common"].replace("(for example env_origin or base_link)", "(" + frame_id + ")")
    result["relative_coordinates"] = (
        "flange_relative: flange_position_m and point_minus_flange_reference_m use the calibrated reference "
        "frame; point_in_flange_frame_m uses the native flange axes. All are metres. No gripper centre, jaw "
        "plane or mounted-tool offset is inferred.")
    return result


def geometry_result(request, result, frame_id):
    """geometry_query result frame on G2 (geometry_contract on).

    help names the calibration frame. A result that failed before its camera was
    resolved (value null) carries the generic default ``env_origin``; it is
    relabelled with the calibration frame. Every resolved result keeps the frame
    the geometry owner reported.
    """
    if request.get("kind") == "help":
        return geometry_help(result, frame_id)
    if result.get("value") is None and result.get("frame_id") == "env_origin" and isinstance(frame_id, str):
        result = dict(result, frame_id=frame_id)
    return result


def batch_frame(result, frames, fallback):
    """Set the frame of a batch result (geometry_contract on).

    One frame across the sub-results: that frame. None reported: the calibration
    frame. Several: ``frame_id='mixed'`` and every batch item names its own frame.
    """
    used = {frame for frame in frames if isinstance(frame, str)}
    if len(used) <= 1:
        result["frame_id"] = used.pop() if used else fallback
        return result
    result["frame_id"] = "mixed"
    for item, frame in zip(result["value"]["batch_results"], frames):
        if isinstance(frame, str):
            item["frame_id"] = frame
    return result


def depth_help(result):
    """G2 wording and the depth_points parameters of depth help (geometry_contract on)."""
    result = deepcopy(result)
    queries = result.get("queries")
    if isinstance(queries, dict) and "depth_points" in queries:
        queries["depth_points"] += ", optional radius_px (0..4, default 1), max_depth_spread_m (default 0.015)"
    if isinstance(result.get("limits"), str):
        result["limits"] = result["limits"].replace(
            "Grasp/place candidates and skill helpers require registered ARX contact geometry.",
            "Grasp/place candidates and skill helpers are unsupported without registered gripper contact geometry.")
    return result


assert all(camera in CAMERAS for camera in _CAMERA.values())
