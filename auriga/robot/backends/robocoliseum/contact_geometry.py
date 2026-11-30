"""G2 gripper contact geometry (``robocoliseum.contact_geometry``, default ``'off'``).

``'off'`` changes nothing. ``'hide_overlay'`` removes the ARX-only
``robot_contact_overlay`` from the G2 catalogue (v3: listed in all 154 catalogues,
never usable: it requires a measured ARX link6 pose). ``'registered'`` registers
the G2 omnipicker contact geometry below so that ``robot_contact_overlay``,
``geometry_query`` ``gripper_relative`` and ``depth_query`` grasp/place candidates
work on G2, and ``robot_information`` states the registered geometry. Both non-off
values are model-visible conditions. Every registered number and rule below is
stated in model-visible text (``robot_information`` ``contact_geometry``, the
``depth_query`` help ``contact_model`` and the tool definitions). Like
``motion_extensions.py``, this module is not part of ``actor_source.SOURCE_FILES``;
the published callers import it lazily and only when the switch is not ``'off'``.

Frame. Every length is in metres in the *gripper frame*: origin at the gripper
centre ``gripper_{l,r}_center_link`` = native flange ``arm_{l,r}_end_link`` +
``[0, 0, gripper_center_offset_m]`` in flange axes, axes equal to the flange axes
(the centre link has the flange orientation). +z is the approach axis (palm to
fingertips); the two fingers move along x (jaw closing axis); y runs across the
finger width. The jaw plane (the plane the fingers move in) is x-z.

Provenance (developer record; none of it enters model text):

- Centre offset 0.14845 m and orientation: native check 2026-11-11 (Fabric world
  poses of ``gripper_*_center_link`` in ``arm_*_end_link``: [0, 0, 0.148450] m,
  rotation <= 2e-5 deg, both arms, 421 observations; docs/development/robocoliseum.md).
  The value is ``robocoliseum.gripper_center_offset_m``, the same number the
  ``gripper_center_reference`` switch uses.
- Jaw axis: runtime robot USD ``assets-full-v3/robot/G2_omnipicker/robot_fix.usda``
  (read with pxr in the native image, no simulation): ``idx91_ee_r_joint`` /
  ``idx51_ee_l_joint`` and ``idx92``/``idx52`` centre joints compose to an identity
  rotation flange -> centre; the finger cranks ``idx81/idx41 *_outer_joint1`` and
  ``idx71/idx31 *_inner_joint1`` pivot at (-0.0195, 0, -0.08658) and
  (+0.0195, 0, -0.08658) in the gripper frame about an axis within 0.75 deg of -y,
  so the fingers move in the x-z plane, symmetrically about x = 0, on both arms.
- Closed pads (gripper command 0 rad): the USD authored rest pose (all finger joints
  0, the native closed state; the four-bar closes to 0.56 mm). Finger meshes
  (``gripper_r_{inner,outer}_link{3,4}`` visual meshes, which are also the PhysX
  colliders, voxelised at 0.25 mm) transformed into the gripper frame: the two
  finger faces touch (gap <= 1 mm) on x = 0 for z in [-0.0095, +0.0105]; the
  fingertip is the distal end of that patch. Finger widths along y over the patch:
  59.1 mm for the x<0 finger (``outer``), 21.1 mm for the x>0 finger (``inner``).
- Fully open (command -0.785 rad, measured q -0.7777 rad): native readback of all
  16 finger joint positions in the same native check (outer/inner joint1 +-0.7777,
  joint3 +-0.062, joint4 +-0.034, joint0 -+0.4455 rad) through the same USD chain and
  meshes (loop closure 0.033 mm): fingertips at (-0.0672, 0.0008, -0.0027) and
  (+0.0673, -0.0006, -0.0025). Open-jaw gap profile ``OPEN_GAP_PROFILE_M``: the
  inner-face gap between the two open fingers (x>0 finger min x minus x<0 finger
  max x) in 2 mm slices (z +- 1 mm) from z = -0.048 (the narrowest gap, 0.0820 m)
  to the open fingertip slice z = -0.002 (0.1340 m). Recomputed 2026-11-11 from the
  same probe data (tools/usd_gripper_probe.json + usd_finger_points.json; loop
  closure 0.033 mm, tips within 0.3 mm of the values above). Intermediate jaw
  angles are not modelled.
- Grasp-candidate opening rule: the owner places gripper_center ``grasp_depth_m``
  below the visible section top, so the section top is at gripper z =
  -grasp_depth_m and the object lies at z >= -grasp_depth_m. The open fingers
  beside it are the profile slices with z >= -grasp_depth_m - 0.001 (slice
  half-width); the default ``max_opening_m`` is the narrowest of those gaps, or the
  fingertip slice gap when the open fingertips end above the section top
  (grasp_depth_m < 0.001). The model may pass any ``max_opening_m`` up to the
  fingertip gap; each candidate reports the rule's ``open_jaw_gap_m``.
- Wrist-camera check (developer note): the gripper centre stays fixed in each wrist
  camera to 0.8 um over all recorded poses. That shows the FK pose and the camera
  extrinsics are mutually consistent; it does not test the 0.14845 m offset (any
  flange-fixed point stays fixed in a flange-mounted camera). Only the native
  readback measures the offset.
- The measured G2 gripper state ``q_rad`` is the inner joint1 angle (-0.785 open,
  0 closed; v2 recordings show -0.785 open and about -0.23 closed on a block).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math

import numpy as np

MODES = ("off", "hide_overlay", "registered")
OVERLAY_TOOL = "robot_contact_overlay"
CONTACT_MODEL_ID = "g2_omnipicker_contact_v1"

# Registered geometry, gripper frame, metres (see the module docstring for sources).
CLOSED_PAD_Z_M = (-0.0095, 0.0105)
FINGER_WIDTH_M = {"x_negative_finger": 0.0591, "x_positive_finger": 0.0211}
OPEN_MEASURED_Q_RAD = -0.7777
OPEN_FINGERTIPS_M = {"x_negative_finger": (-0.0672, 0.0008, -0.0027),
                     "x_positive_finger": (0.0673, -0.0006, -0.0025)}
# (z, gap) metres: open-jaw inner-face gap per 2 mm slice (z +- OPEN_GAP_SLICE_HALF_M).
OPEN_GAP_SLICE_HALF_M = 0.001
OPEN_GAP_PROFILE_M = (
    (-0.048, 0.0820), (-0.046, 0.0825), (-0.044, 0.0841), (-0.042, 0.0893), (-0.040, 0.0968), (-0.038, 0.0928),
    (-0.036, 0.0943), (-0.034, 0.0973), (-0.032, 0.1008), (-0.030, 0.1031), (-0.028, 0.1052), (-0.026, 0.1066),
    (-0.024, 0.1079), (-0.022, 0.1087), (-0.020, 0.1093), (-0.018, 0.1099), (-0.016, 0.1106), (-0.014, 0.1148),
    (-0.012, 0.1176), (-0.010, 0.1205), (-0.008, 0.1238), (-0.006, 0.1284), (-0.004, 0.1316), (-0.002, 0.1340))
OPEN_TIP_GAP_M = OPEN_GAP_PROFILE_M[-1][1]
# Closed-jaw references, contact_depth_m: metres from the gripper centre toward the
# palm (-z). They hold at gripper q = 0 (the closed pad patch); the fully open
# fingertips are separate references (OPEN_FINGERTIPS_M).
CONTACT_REGIONS = {"gripper_center": 0.0, "closed_fingertip": -CLOSED_PAD_Z_M[1],
                   "closed_pad_proximal": -CLOSED_PAD_Z_M[0]}
MIN_CONTACT_DEPTH_M, MAX_CONTACT_DEPTH_M = -CLOSED_PAD_Z_M[1], -CLOSED_PAD_Z_M[0]
APPROACH_ARROW_M = 0.06
CANDIDATE_KINDS = frozenset({"grasp_candidates", "place_candidates"})
# G2 grasp_candidates max_opening_m: up to the open fingertip gap; the default
# depends on grasp_depth_m (open_jaw_gap_m), so the schema states no fixed default.
MAX_OPENING_SCHEMA = dict(type="number", minimum=.005, maximum=OPEN_TIP_GAP_M)
# The owner's pose check tolerance (robot/model/geometry.py flange_relative).
QUATERNION_NORM_TOLERANCE = 1e-3


def open_jaw_gap_m(grasp_depth_m):
    """Narrowest open-jaw gap beside an object whose top is ``grasp_depth_m`` above gripper_center."""
    beside = [gap for z, gap in OPEN_GAP_PROFILE_M if z >= -grasp_depth_m - OPEN_GAP_SLICE_HALF_M]
    return min(beside) if beside else OPEN_TIP_GAP_M


# ------------------------------------------------------------------ switch

def _config(runtime):
    return getattr(runtime, "config", runtime)


def mode(runtime):
    """The effective mode: 'off' outside RoboColiseum or without the section."""
    config = _config(runtime)
    if getattr(getattr(config, "backend", None), "environment", None) != "robocoliseum":
        return "off"
    value = getattr(getattr(config, "robocoliseum", None), "contact_geometry", "off")
    return value if value in MODES else "off"


def registered(runtime):
    return mode(runtime) == "registered"


def center_offset_m(runtime):
    return float(_config(runtime).robocoliseum.gripper_center_offset_m)


def _fmt(value):
    return format(float(value), ".6g")


def model_record(offset_m):
    """Model-visible registered geometry: physical meaning and units only."""
    narrowest = min(OPEN_GAP_PROFILE_M, key=lambda row: row[1])
    return dict(
        gripper_center=f"flange (arm_{{l,r}}_end_link) + [0, 0, {_fmt(offset_m)}] m in flange axes, flange orientation; "
                       "equals robot_action tool_offset_local_m=[0, 0, %s]" % _fmt(offset_m),
        gripper_frame="origin gripper_center, flange axes: +z approach (palm to fingertips), x jaw closing axis "
                      "(the fingers move along +-x in the x-z jaw plane), y across the finger width",
        closed_pad_z_m=list(CLOSED_PAD_Z_M),
        closed_pads="at gripper q 0 rad (closed) the two finger pads touch on x=0 over closed_pad_z_m; the closed "
                    "fingertip is the distal end (+z)",
        finger_width_m=dict(FINGER_WIDTH_M),
        open_measured_q_rad=OPEN_MEASURED_Q_RAD,
        open_fingertips_m={key: list(value) for key, value in OPEN_FINGERTIPS_M.items()},
        open_gap_profile_m=[list(row) for row in OPEN_GAP_PROFILE_M],
        open_jaw=("at q open_measured_q_rad (fully open) the fingers swing outward and back: fingertips at "
                  "open_fingertips_m; open_gap_profile_m lists [z, gap] = the inner-face gap between the open "
                  f"fingers in 2 mm slices (z +-{_fmt(OPEN_GAP_SLICE_HALF_M)}), narrowest {_fmt(narrowest[1])} at z "
                  f"{_fmt(narrowest[0])}, {_fmt(OPEN_TIP_GAP_M)} at the fingertip slice"),
        grasp_candidate_opening=(
            "depth_query grasp_candidates puts gripper_center grasp_depth_m below the visible section; its default "
            "max_opening_m is open_jaw_gap_m = the narrowest open_gap_profile_m gap with z >= -grasp_depth_m-"
            f"{_fmt(OPEN_GAP_SLICE_HALF_M)} (the open fingers beside the object), or {_fmt(OPEN_TIP_GAP_M)} when none"),
        limitation="Static robot geometry at q 0 and at the fully open q only; between them the fingers lie on "
                   "neither reference. References do not certify contact, clearance, collision or retention.")


def _rotation(quaternion_xyzw):
    from ...model.roboprobe_pose import quat_to_matrix
    q = np.asarray(quaternion_xyzw, dtype=float)
    return quat_to_matrix(np.r_[q[3], q[:3]])


def _quaternion_xyzw(rotation):
    """Unit quaternion [x, y, z, w] (w >= 0) of a proper rotation matrix."""
    r = np.asarray(rotation, dtype=float)
    trace = float(np.trace(r))
    if trace > 0:
        s = math.sqrt(trace + 1.) * 2
        q = [(r[2, 1]-r[1, 2])/s, (r[0, 2]-r[2, 0])/s, (r[1, 0]-r[0, 1])/s, s/4]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1. + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [s/4, (r[0, 1]+r[1, 0])/s, (r[0, 2]+r[2, 0])/s, (r[2, 1]-r[1, 2])/s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1. + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 1]+r[1, 0])/s, s/4, (r[1, 2]+r[2, 1])/s, (r[0, 2]-r[2, 0])/s]
    else:
        s = math.sqrt(1. + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[0, 2]+r[2, 0])/s, (r[1, 2]+r[2, 1])/s, s/4, (r[1, 0]-r[0, 1])/s]
    q = np.asarray(q) / np.linalg.norm(q)
    return (q if q[3] >= 0 else -q).tolist()


MEASURED_POSE_KINDS = ("measurement", "forward_kinematics")


def measured_gripper(state, arm, frame_id, source_kinds=MEASURED_POSE_KINDS):
    """``(flange_position, rotation, measured_q_rad)`` from the permitted G2 state, else None.

    The G2 ``ee_pose`` is the formal FK of the measured joints at the native flange
    (``source_kind='forward_kinematics'``); the jaw angle is the measured gripper q.
    ``source_kinds`` are the accepted pose source kinds; the quaternion norm
    tolerance is the owner's (QUATERNION_NORM_TOLERANCE).
    """
    from .contract import TCP
    record = (state or {}).get("arms", {}).get(arm, {})
    pose = record.get("ee_pose", {})
    if (not isinstance(pose, dict) or pose.get("frame_id") != frame_id or pose.get("tcp_config_id") != TCP
            or pose.get("source_kind") not in source_kinds):
        return None
    try:
        position = np.asarray(pose["position_m"], dtype=float)
        quaternion = np.asarray(pose["quaternion_xyzw"], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None
    if position.shape != (3,) or quaternion.shape != (4,) or not np.isfinite(position).all() \
            or not np.isfinite(quaternion).all() or abs(float(np.linalg.norm(quaternion)) - 1.) > QUATERNION_NORM_TOLERANCE:
        return None
    q = (record.get("gripper") or {}).get("q_rad")
    jaw = float(q[0]) if isinstance(q, list) and len(q) == 1 and type(q[0]) in (int, float) else None
    return position, _rotation(quaternion), jaw


# ----------------------------------------------------------- catalogue hook

OVERLAY_DESCRIPTION = (
    "Draw the G2 gripper contact references from the measured robot pose on a saved calibrated RGB image, without "
    "moving or advancing time. Per arm: gripper_center (flange + [0, 0, {offset}] m in flange axes, the robot_action "
    "TCP), the closed-jaw fingertip and pad base (where the pads are at gripper q 0, not at the current q) along the "
    "approach axis, the selected reference with a 0.06 m approach arrow (+z), and the fully-open fingertips (where "
    "they are at the open q) joined by the jaw axis (x); the reply states the measured jaw q. Optional "
    "selections maps arms to contact_region OR contact_depth_m; optional targets maps arms to a requested "
    "selected-reference position_m and approach_axis_world. Labels separate measured and requested positions. Robot "
    "geometry only: no object, contact, clearance or occlusion inference. Uses original image coordinates; useful to "
    "check a grasp target, yaw or approach against the image.")
OVERLAY_FIELDS = {
    "observation_id": "Saved observation ID whose RGB image and robot state are drawn (same capture).",
    "camera_id": "Calibrated camera of that observation: head, hand_left or hand_right.",
    "arms": "Optional unique left/right arms to draw; default both. selections/targets may name only these arms.",
    "selections": ("Optional arm-to-selection map. Each arm chooses contact_region=gripper_center (default), "
                   "closed_fingertip (closed-jaw pad distal end, {tip} m beyond the centre along +z) or "
                   "closed_pad_proximal ({prox} m behind it) OR contact_depth_m={lo}..{hi} metres from gripper_center "
                   "toward the palm (-z) on the closed-jaw pad span; never both."),
    "targets": ("Optional arm-to-requested-target map. Each target requires position_m=[x,y,z] in base_link metres of "
                "the selected reference (not the flange); optional approach_axis_world=[x,y,z] is a nonzero base_link "
                "direction. A target is caller input, never a measured object position."),
}


def overlay_definition(definition, offset_m):
    """G2 robot_contact_overlay definition with the same input shape and output contract."""
    from ....runtime.tools.definitions import _with_input_guide
    item = deepcopy(definition)
    item["description"] = OVERLAY_DESCRIPTION.format(offset=_fmt(offset_m))
    fields = {key: text.format(tip=_fmt(-MIN_CONTACT_DEPTH_M), prox=_fmt(MAX_CONTACT_DEPTH_M),
                               lo=_fmt(MIN_CONTACT_DEPTH_M), hi=_fmt(MAX_CONTACT_DEPTH_M))
              for key, text in OVERLAY_FIELDS.items()}
    schema = item["inputSchema"]
    for key, text in fields.items():
        schema["properties"][key]["description"] = text
    schema["examples"] = [dict(observation_id="obs_1", camera_id="head", arms=["left"],
                               selections=dict(left=dict(contact_region="closed_fingertip")))]
    from ....core.contracts import canonical
    item["description"] += (" Examples (replace IDs/pixels with actual saved evidence): "
                            + " ; ".join(canonical(example) for example in schema["examples"]))
    return _with_input_guide(item)


# Sentence-level rewrites of the shared depth_query texts that would be false on a
# registered G2 (main wording; the v4b geometry_contract wording is listed too).
# geometry_query keeps its definition: its help text and results carry gripper_relative.
_DEPTH_TEXT = (
    ("grasp_candidates, place_candidates and skill_help require registered ARX contact geometry; G2 returns "
     "unsupported for those operations. ",
     "grasp_candidates and place_candidates use the registered G2 gripper geometry (gripper_center TCP, jaw axis "
     "along flange x, approach along flange +z); skill_help returns unsupported on G2 (its skills use ARX motion "
     "tools). "),
    ("Grasp/place candidates and the fixed skill_help catalogue require registered ARX contact geometry; G2 returns "
     "unsupported for those operations.",
     "Grasp/place candidates use the registered G2 gripper geometry; skill_help returns unsupported on G2."),
    ("Grasp/place candidates and skill_help require registered ARX contact geometry.",
     "Grasp/place candidates use the registered G2 gripper geometry; skill_help returns unsupported on G2."),
    ("grasp_candidates, place_candidates and skill_help return unsupported on G2: no gripper contact geometry is "
     "registered.",
     "Grasp/place candidates use the registered G2 gripper geometry; skill_help returns unsupported on G2."),
    ("Grasp/place candidates and skill_help return unsupported on G2 (no gripper contact geometry is registered).",
     "Grasp/place candidates use the registered G2 gripper geometry; skill_help returns unsupported on G2."),
)
G2_YAW = ("place_candidates only: optional jaw-axis yaw -180..180 degrees about base_link +z, default 0 (jaw axis along "
          "base_link +x); it also rotates the held_dimensions_m footprint box. Returned poses are top-down G2 flange "
          "orientations.")
G2_MAX_OPENING = ("grasp_candidates only: optional widest observed section width in metres plus 2*clearance_m "
                  "that a candidate may have, 0.005..{max} (the open G2 fingertip gap). Default: open_jaw_gap_m, the "
                  "narrowest gap between the fully open fingers beside the object, i.e. over the open-gap slices at "
                  "z >= -grasp_depth_m-0.001 in the gripper frame (the fingertip gap {max} if none); {d10} at the "
                  "default grasp_depth_m 0.01, {d40} at 0.04. Profile: depth_query help contact_model. Not a grasp "
                  "verification.")


# Separator before the generated input field guide (runtime/tools/definitions._with_input_guide).
GUIDE_MARKER = "\nInput field guide (use only fields applicable to the selected mode/kind):\n"


def _rewrite(text, table):
    for old, new in table:
        text = text.replace(old, new)
    return text


def depth_definition(definition):
    """depth_query on a registered G2: candidate wording and the G2 jaw-opening bound."""
    from ....runtime.tools.definitions import _with_input_guide
    item = deepcopy(definition)
    head, marker, _ = item["description"].partition(GUIDE_MARKER)
    item["description"] = _rewrite(head, _DEPTH_TEXT)
    request = item["inputSchema"]["properties"]["request"]
    if "description" in request:
        request["description"] = _rewrite(request["description"], _DEPTH_TEXT)
    for branch in request.get("oneOf", []):
        properties = branch.get("properties", {})
        kind = properties.get("kind", {})
        if "description" in kind:
            kind["description"] = _rewrite(kind["description"], _DEPTH_TEXT)
        if kind.get("const") == "grasp_candidates" and "max_opening_m" in properties:
            properties["max_opening_m"] = dict(MAX_OPENING_SCHEMA, description=G2_MAX_OPENING.format(
                max=_fmt(OPEN_TIP_GAP_M), d10=_fmt(open_jaw_gap_m(.01)), d40=_fmt(open_jaw_gap_m(.04))))
        if kind.get("const") == "place_candidates" and "yaw_deg" in properties:
            properties["yaw_deg"] = dict(properties["yaw_deg"], description=G2_YAW)
    return _with_input_guide(item) if marker else item


# Sentence-level rewrites of the G2 robot_information texts (main and v4b
# base_contract wording) that would be false on a registered G2.
_INFORMATION_TEXT = (
    ("Gripper/scoop contact geometry is not calibrated.",
     "The G2 gripper contact geometry is registered (contact_geometry); scoop contact geometry is not calibrated."),
    ("Finger/scoop contact surfaces and task-object collision geometry are not modelled.",
     "The G2 gripper finger geometry is registered (contact_geometry: closed and fully open jaw); scoop contact "
     "surfaces and task-object collision geometry are not modelled."),
    ("finger/scoop contact surfaces and task-object collision geometry are not modelled.",
     "the registered G2 gripper geometry (closed and fully open jaw) is returned as contact_geometry in default and "
     "all; scoop contact surfaces and task-object collision geometry are not modelled."),
    ("This IK-only URDF does not provide calibrated gripper/scoop contact offsets or task-object collision geometry.",
     "This IK-only URDF does not provide gripper/scoop contact offsets or task-object collision geometry; the "
     "registered G2 gripper geometry is returned as contact_geometry in default and all."),
)


def robot_information_result(runtime, section, result):
    """robot_information on a registered G2 (Harness.robot_information hook)."""
    if not registered(runtime) or not isinstance(result, dict) or not result.get("available"):
        return result
    result = dict(result)
    if isinstance(result.get("geometry_scope"), str):
        result["geometry_scope"] = _rewrite(result["geometry_scope"], _INFORMATION_TEXT)
    if section in ("default", "all"):
        result["contact_geometry"] = model_record(center_offset_m(runtime))
    return result


def adjust_specs(specs, runtime):
    """Builtins hook (switch not 'off'): the G2 catalogue entries this switch owns."""
    current = mode(runtime)
    if current == "hide_overlay":
        return [spec for spec in specs if spec.definition["name"] != OVERLAY_TOOL]
    if current != "registered":
        return specs
    offset = center_offset_m(runtime)
    result = []
    for spec in specs:
        name = spec.definition["name"]
        if name == OVERLAY_TOOL:
            spec = replace(spec, definition=overlay_definition(spec.definition, offset), handler=_overlay_handler(runtime))
        elif name == "depth_query":
            spec = replace(spec, definition=depth_definition(spec.definition))
        elif name == "robot_information":
            spec = replace(spec, definition=dict(spec.definition, description=_rewrite(
                spec.definition["description"], _INFORMATION_TEXT)))
        result.append(spec)
    return result


def _overlay_handler(runtime):
    def invoke(context, arguments, correlation):
        from ....core.tool_output import ToolResponse
        from ....runtime.actions.inspection import contact_overlay
        offset = center_offset_m(runtime)

        def renderer(camera, image, **options):
            return render_overlay(camera, image, offset_m=offset, **options)
        content = contact_overlay(runtime, arguments, correlation, structured=True, renderer=renderer)
        return ToolResponse(content, data=deepcopy(content[0].value), data_projection="contact_overlay")
    return invoke


# ------------------------------------------------------------------ overlay

COLORS = {"gripper_center": (30, 220, 250), "closed_fingertip": (240, 170, 30), "closed_pad_proximal": (90, 210, 70),
          "open_fingertip": (200, 200, 200), "selected": (255, 255, 255), "requested": (210, 60, 240)}
LABELS = {"gripper_center": "center", "closed_fingertip": "closed-jaw tip", "closed_pad_proximal": "closed-jaw pad base"}


def resolve_selection(selection):
    """``{contact_region, contact_depth_m}`` for one arm; gripper_center by default."""
    if not isinstance(selection, dict) or set(selection) - {"contact_region", "contact_depth_m"}:
        raise ValueError("contact_overlay_invalid_contact_selection")
    if len(selection) > 1:
        raise ValueError("contact_region_and_contact_depth_m_are_mutually_exclusive")
    if "contact_region" in selection:
        region = selection["contact_region"]
        if not isinstance(region, str) or region not in CONTACT_REGIONS:
            raise ValueError("invalid_contact_region")
        return dict(contact_region=region, contact_depth_m=CONTACT_REGIONS[region])
    if "contact_depth_m" in selection:
        depth = selection["contact_depth_m"]
        if type(depth) not in (int, float) or not math.isfinite(depth):
            raise ValueError("invalid_contact_depth_m: requires a finite number")
        if not MIN_CONTACT_DEPTH_M <= depth <= MAX_CONTACT_DEPTH_M:
            raise ValueError("invalid_contact_depth_m: outside the closed-jaw finger-pad span")
        return dict(contact_region="custom", contact_depth_m=float(depth))
    return dict(contact_region="gripper_center", contact_depth_m=0.)


def _synchronized(observation, frame, state):
    """Same formal capture: equal sim_step/domain, or (G2, no physics step) equal capture_id."""
    step, domain = observation.get("sim_step"), observation.get("step_domain")
    if step is not None:
        return bool(domain) and all(value.get("sim_step") == step and value.get("step_domain") == domain
                                    for value in (frame, state))
    capture = observation.get("capture_id")
    return capture is not None and all(value.get("capture_id") == capture for value in (frame, state))


def render_overlay(camera, image_bgr, *, offset_m, arms=("left", "right"), selections=None, targets=None):
    """Return ``(new_bgr_image, metadata)`` for a registered G2; inputs stay unchanged."""
    from ....perception.overlays.contact_overlay import _vector, draw_references
    from ...model.geometry import array, transform
    if (not isinstance(arms, (tuple, list)) or not 1 <= len(arms) <= 2
            or any(not isinstance(arm, str) or arm not in ("left", "right") for arm in arms) or len(set(arms)) != len(arms)):
        raise ValueError("contact_overlay_requires_unique_left_right_arms")
    selections = {} if selections is None else selections
    targets = {} if targets is None else targets
    if any(not isinstance(value, dict) or set(value) - set(arms) for value in (selections, targets)):
        raise ValueError("contact_overlay_options_require_selected_arms")
    observation, frame, state = camera["observation"], camera["frame"], camera["state"]
    if observation.get("world_kind") != "observed":
        raise ValueError("contact_overlay_requires_observed_image")
    if not _synchronized(observation, frame, state):
        raise ValueError("contact_overlay_requires_synchronized_proprioception")
    if frame.get("pixel_transform", "identity") != "identity":
        raise ValueError("contact_overlay_requires_original_image_coordinates")
    width, height = camera["width"], camera["height"]
    if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0
            or not isinstance(image_bgr, np.ndarray) or image_bgr.dtype != np.uint8
            or image_bgr.shape != (height, width, 3)):
        raise ValueError("contact_overlay_original_rgb_size_mismatch")
    transform(camera["T"])
    intrinsic = array(camera["K"], (3, 3))
    if intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0 or not np.allclose(intrinsic[2], [0, 0, 1]):
        raise ValueError("contact_overlay_invalid_intrinsics")
    reference_frame = camera["reference_frame_id"]
    output = image_bgr.copy()
    points, lines, result_arms = [], [], {}

    def add(arm, name, position, source, color, label=None, marker="circle"):
        points.append(dict(arm=arm, reference=name, position_m=np.asarray(position, dtype=float).tolist(),
                           source_kind=source, label=label, marker=marker, color_bgr=color))
        return len(points) - 1

    measured = "derived_from_measured_flange_pose"
    closed_jaw = "measured_flange_pose_with_closed_jaw_geometry"
    for arm in arms:
        spec = resolve_selection(selections.get(arm, {}))
        gripper = measured_gripper(state, arm, reference_frame)
        if gripper is None:
            raise ValueError("contact_overlay_requires_measured_g2_flange_pose:" + arm)
        flange, rotation, jaw = gripper
        approach, jaw_axis = rotation[:, 2], rotation[:, 0]
        center = flange + offset_m * approach
        prefix = "L" if arm == "left" else "R"
        references = {}
        for region, depth in CONTACT_REGIONS.items():
            position = center - depth * approach
            source = measured if region == "gripper_center" else closed_jaw
            index = add(arm, region, position, source, COLORS[region], f"{prefix} {LABELS[region]}")
            references[region] = dict(contact_depth_m=depth, position_m=position.tolist(), point_index=index,
                                      source_kind=source)
        tips = {}
        for finger, local in OPEN_FINGERTIPS_M.items():
            position = center + rotation @ np.asarray(local)
            tips[finger] = add(arm, "open_fingertip_" + finger, position, "registered_open_jaw_geometry",
                               COLORS["open_fingertip"])
        lines.append(dict(arm=arm, kind="jaw_axis_open_fingertips", start=tips["x_negative_finger"],
                          end=tips["x_positive_finger"], source_kind="registered_open_jaw_geometry",
                          color_bgr=COLORS["open_fingertip"]))
        selected = center - spec["contact_depth_m"] * approach
        selected_source = measured if spec["contact_depth_m"] == 0. else closed_jaw
        current_index = add(arm, "selected", selected, selected_source, COLORS["selected"],
                            f'{prefix} selected ({spec["contact_region"]})', "ring")
        current_end = add(arm, "actual_approach_end", selected + APPROACH_ARROW_M * approach, measured, COLORS["selected"])
        lines.append(dict(arm=arm, kind="actual_approach", start=current_index, end=current_end,
                          source_kind=measured, color_bgr=COLORS["selected"]))
        entry = dict(selected_contact=spec, measured_flange_position_m=flange.tolist(),
                     gripper_center_position_m=center.tolist(), measured_jaw_q_rad=jaw,
                     jaw_references_q_rad=dict(closed=0., fully_open=OPEN_MEASURED_Q_RAD),
                     actual_references=references, actual_selected_position_m=selected.tolist(),
                     actual_selected_point_index=current_index, actual_approach_axis_world=approach.tolist(),
                     jaw_axis_world=jaw_axis.tolist(),
                     open_fingertip_point_indices=[tips["x_negative_finger"], tips["x_positive_finger"]])
        if arm in targets:
            target = targets[arm]
            if (not isinstance(target, dict) or "position_m" not in target
                    or set(target) - {"position_m", "approach_axis_world"}):
                raise ValueError("contact_overlay_invalid_requested_target")
            wanted = _vector(target["position_m"], 3, "requested_position")
            target_index = add(arm, "requested_selected", wanted, "caller_request", COLORS["requested"],
                               f"{prefix} REQUESTED selected", "cross")
            entry.update(requested_selected_position_m=wanted.tolist(), requested_point_index=target_index,
                         selected_position_error_m=float(np.linalg.norm(selected - wanted)),
                         target_semantics="caller requested selected reference; not a measured object or arrival claim")
            if "approach_axis_world" in target:
                wanted_axis = _vector(target["approach_axis_world"], 3, "requested_approach")
                norm = float(np.linalg.norm(wanted_axis))
                if norm <= 1e-9:
                    raise ValueError("contact_overlay_requested_approach_must_be_nonzero")
                wanted_axis = wanted_axis / norm
                target_end = add(arm, "requested_approach_end", wanted + APPROACH_ARROW_M * wanted_axis,
                                 "caller_request", COLORS["requested"])
                lines.append(dict(arm=arm, kind="requested_approach", start=target_index, end=target_end,
                                  source_kind="caller_request", color_bgr=COLORS["requested"]))
                entry["requested_approach_axis_world"] = wanted_axis.tolist()
        result_arms[arm] = entry
    draw_references(camera, output, points, lines, {arm: result_arms[arm]["actual_selected_point_index"] for arm in arms})
    metadata = dict(world_kind="observed", observation_id=observation["observation_id"],
        camera_id=frame["camera_id"], frame_id=reference_frame, image_frame_id=frame.get("frame_id"),
        sim_step=observation.get("sim_step"), step_domain=observation.get("step_domain"),
        original_rgb_ref=deepcopy(frame.get("rgb_ref")), width=width, height=height,
        original_image_coordinates=True, image_resized=False,
        source_kind="derived_from_permitted_measured_robot_pose_registered_g2_geometry_and_disclosed_camera_calibration",
        camera_pose_source=camera.get("pose_source"), arms=result_arms, points=points, arrows=lines, approach_arrow_length_m=APPROACH_ARROW_M,
        physics_advanced=False, executed_native_steps=0, executed_control_steps=0,
        semantics="gripper_center and the jaw/approach axes use the same-capture measured flange pose (formal FK "
                  "of measured joints); closed-jaw references are where the pads are at q 0 and open-fingertip "
                  "points where the tips are at the fully open q, so at any other measured_jaw_q_rad the fingers lie "
                  "on neither; requested labels use only caller inputs",
        limitation="Projection does not infer objects, certify contact/retention/free space, or resolve visual "
                   "occlusion. In-image means camera frustum only.")
    return output, metadata


# ------------------------------------------------------ geometry_query hook

def _round(vector):
    return [round(float(x), 5) for x in vector]


def attach_gripper_relative(runtime, request, result):
    """Add ``gripper_relative`` beside each ``flange_relative`` entry (geometry_query hook).

    The owner (robot/model/geometry.py) is untouched: its sha256 is every geometry
    result's ``implementation_digest``. The flange entry already holds the point
    (``flange_position_m`` + ``point_minus_flange_reference_m``); the pose comes from
    the same observation's permitted state.
    """
    if not registered(runtime):
        return result
    if request.get("kind") == "help":
        if isinstance(result.get("relative_coordinates"), str):
            result = dict(result, relative_coordinates=(
                "G2 results add gripper_relative from the registered gripper geometry: grasp_position_m is gripper_center "
                f"(flange + [0, 0, {_fmt(center_offset_m(runtime))}] m in flange axes), jaw_midplane_normal the jaw "
                "closing axis (flange x), approach_axis flange +z, point_in_gripper_frame_m the point in the gripper "
                "frame (flange axes at gripper_center). flange_relative keeps the native flange: flange_position_m and "
                "point_minus_flange_reference_m in the calibrated reference frame, point_in_flange_frame_m in flange axes. "
                "All are metres. The references do not certify contact or clearance."))
        return result
    value = result.get("value")
    if not isinstance(value, dict) or not isinstance(value.get("flange_relative"), dict) or "gripper_relative" in value:
        return result
    ids = request.get("observation_ids") or [request.get("observation_id")]
    try:
        camera = runtime.geometry.camera(runtime.identity, ids[0], request["camera_id"])
    except (KeyError, TypeError, ValueError, IndexError):
        return result
    offset = center_offset_m(runtime)
    relative, flanges = {}, dict(value["flange_relative"])
    for arm, entry in value["flange_relative"].items():
        # The same pose source kinds the owner accepts for flange_relative.
        gripper = measured_gripper(camera["state"], arm, result.get("frame_id"),
                                   ("measurement", "forward_kinematics", "estimate"))
        if gripper is None or entry.get("flange_position_m") is None:
            continue
        flange, rotation, _ = gripper
        if not np.allclose(flange, entry["flange_position_m"], atol=1e-9):
            continue
        center = flange + offset * rotation[:, 2]
        item = dict(grasp_position_m=_round(center), jaw_midplane_normal=_round(rotation[:, 0]),
                    approach_axis=_round(rotation[:, 2]))
        delta = entry.get("point_minus_flange_reference_m")
        if delta is not None:
            point = flange + np.asarray(delta, dtype=float)
            world = point - center
            item.update(point_minus_grasp_world_m=_round(world), point_in_gripper_frame_m=_round(rotation.T @ world),
                        distance_from_grasp_m=round(float(np.linalg.norm(world)), 5))
        relative[arm] = item
        if "contact_geometry" in entry:
            flanges[arm] = dict(entry, contact_geometry="registered_see_gripper_relative")
    if not relative:
        return result
    value = dict(value, flange_relative=flanges, gripper_relative=relative)
    return dict(result, value=value)


# --------------------------------------------------------- depth_query hooks

def depth_help(kind, result, runtime):
    """depth_query help/skill_help on a registered G2 (DepthRuntime.query hook)."""
    if kind == "skill_help":
        return dict(result, status="unsupported", enabled=False,
                    reason="depth_skills_use_arx_motion_tools_unavailable_on_g2")
    queries = dict(result.get("queries", {}))
    queries.update(
        grasp_candidates=("region fields (observation_id, camera_id, roi or target_id), optional count 1..3, "
                          "max_opening_m (default open_jaw_gap_m at grasp_depth_m, see contact_model), clearance_m, "
                          "grasp_depth_m, approach_height_m; returns top-down G2 gripper_center poses"),
        place_candidates=("region fields, held_dimensions_m, grasp_offset_m (object centre to gripper_center), "
                          "optional yaw_deg (jaw axis), count, margin_m, support_gap_m; returns top-down G2 poses"))
    unsupported = {key: value for key, value in dict(result.get("unsupported_queries", {})).items()
                   if key not in CANDIDATE_KINDS}
    unsupported["skill_help"] = "depth_skills_use_arx_motion_tools_unavailable_on_g2"
    return dict(result, queries=queries, unsupported_queries=unsupported,
                contact_model=model_record(center_offset_m(runtime)),
                limits=("Visible geometry only; no raw point clouds, contact or task truth. Candidate poses are top-down "
                        "hypotheses from the registered G2 gripper geometry for the queried observation."))


def g2_pose(center, yaw_deg, offset_m):
    """Top-down G2 pose whose jaw axis (flange x) points at ``yaw_deg`` about base_link +z."""
    yaw = math.radians(yaw_deg)
    x = np.array([math.cos(yaw), math.sin(yaw), 0.])
    z = np.array([0., 0., -1.])
    rotation = np.column_stack((x, np.cross(z, x), z))
    center = np.asarray(center, dtype=float)
    return dict(grasp_position_m=center.tolist(), quaternion_xyzw=_quaternion_xyzw(rotation),
                tool_offset_local_m=[0., 0., float(offset_m)],
                flange_position_m=(center - offset_m * z).tolist(),
                jaw_axis_world=x.tolist(), approach_axis_world=z.tolist())


def contact_model(runtime):
    """The registered-G2 contact model (DepthRuntime._engine_for_scene hook)."""
    return G2ContactModel(center_offset_m(runtime))


class G2ContactModel:
    """``DepthGeometryTools.contact_model`` for G2 observations.

    The owner keeps request validation, the section search, the footprint search,
    the cache and the result shape; this model only answers which observations it
    serves, the G2 ``max_opening_m`` bound and default, and the G2 pose of each
    candidate the owner found.
    """

    def __init__(self, offset_m):
        self.offset_m = float(offset_m)

    @staticmethod
    def supports(camera):
        from .contract import FRAME, ROBOT, TCP
        return (camera["observation"].get("robot_model_id") == ROBOT and camera["reference_frame_id"] == FRAME
                and camera["state"].get("tcp_config_id") == TCP)

    @staticmethod
    def parameter(request, name):
        from ....perception.depth import depth_geometry as owner
        if name != "max_opening_m":
            return owner._parameter(request, name)
        return owner._number(request[name], name, MAX_OPENING_SCHEMA["minimum"], MAX_OPENING_SCHEMA["maximum"])

    def grasp(self, request, region, owner_grasp):
        from ....perception.depth import depth_geometry as owner
        gap = open_jaw_gap_m(owner._parameter(request, "grasp_depth_m"))
        requested = "max_opening_m" in request
        opening = self.parameter(request, "max_opening_m") if requested else gap
        value = owner_grasp(request, region, opening=opening)
        value["candidates"] = [_g2_grasp(candidate, self.offset_m) for candidate in value["candidates"]]
        value.update(max_opening_m=opening, max_opening_source="request" if requested else "open_jaw_gap_m",
                     open_jaw_gap_m=gap)
        value["assumptions"].append(
            "gripper_center is placed grasp_depth_m below the visible section; open_jaw_gap_m is the narrowest "
            "fully open finger gap beside it (registered open-gap profile). The closed pads span "
            f"{_fmt(CLOSED_PAD_Z_M[0])}..+{_fmt(CLOSED_PAD_Z_M[1])} m along the approach axis about gripper_center.")
        value["pose_convention"] = POSE_CONVENTION
        return value

    def place(self, value):
        value["candidates"] = [_g2_place(candidate, self.offset_m) for candidate in value["candidates"]]
        value["pose_convention"] = POSE_CONVENTION
        return value


POSE_CONVENTION = (
    "grasp_position_m is gripper_center in base_link metres; quaternion_xyzw is the top-down native flange "
    "orientation (approach +z points down, jaw axis flange x along jaw_axis_world); flange_position_m = "
    "grasp_position_m - R*tool_offset_local_m. robot_action accepts grasp_position_m with tool_offset_local_m, "
    "or the flange position_m. Rotating 180 deg about the approach axis gives the same jaw line.")


def _g2_grasp(candidate, offset_m):
    yaw = candidate["angles_deg"][2]
    pose = g2_pose(candidate["grasp_position_m"], yaw, offset_m)
    approach = np.asarray(candidate["approach_position_m"], dtype=float)
    return dict(**pose, approach_position_m=approach.tolist(),
                approach_flange_position_m=(approach + [0., 0., offset_m]).tolist(),
                jaw_yaw_deg=yaw, observed_width_m=candidate["observed_width_m"],
                opening_margin_m=candidate["opening_margin_m"])


def _g2_place(candidate, offset_m):
    yaw = candidate["angles_deg"][2]
    pose = g2_pose(candidate["grasp_position_m"], yaw, offset_m)
    return dict(**pose, object_center_m=candidate["object_center_m"], jaw_yaw_deg=yaw,
                support_gap_m=candidate["support_gap_m"], footprint_margin_m=candidate["footprint_margin_m"])
