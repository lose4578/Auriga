"""Profile-aware actor boundary: robot calibration is public; task truth is not."""

from copy import deepcopy
import math

from .contracts import finite_vector

LEGACY_ACTOR_PROFILE = "rgb_proprio_v1"
ACTOR_PROFILE = "rgb_proprio_calibrated_v1"
DEPTH_ACTOR_PROFILE = "rgbd_proprio_calibrated_v1"
ACTOR_PROFILES = (ACTOR_PROFILE, LEGACY_ACTOR_PROFILE, DEPTH_ACTOR_PROFILE)
ACTOR_POLICY = "robodojo-calibrated-rgb-proprio-no-task-truth-v1"
DEPTH_ACTOR_POLICY = "robodojo-calibrated-rgbd-proprio-no-task-truth-v1"
LEGACY_ACTOR_POLICY = "robodojo-rgb-proprio-no-privilege-v1"
DEVELOPMENT_TOOLS = {"geometry_query"}
CALIBRATION_FIELDS = {"camera_calibration", "camera_pose_sample", "camera_poses", "calibration_ref",
                      "pose_sample_ref", "K", "T_world_camera", "T_link_camera", "T_world_link",
                      "T_world_base", "robot_model", "robot_model_ref"}
DEPTH_STORAGE_FIELDS = {"depth_path", "depth_ref", "depth_kind", "depth_unit", "depth_clip_m", "depth_shape",
                        "depth_available", "depth_unavailable_reason"}
DEPTH_DERIVED_FIELDS = {"depth_derived", "depth_feedback"}
PERMITTED_DEPTH_FIELDS = DEPTH_STORAGE_FIELDS | DEPTH_DERIVED_FIELDS
DEPTH_FIELDS = PERMITTED_DEPTH_FIELDS | {"depth", "approximate_depth", "distance_to_image_plane",
    "distance_to_camera", "depth_valid_ref", "depth_validity_ref", "depth_mask_ref"}
# scene_truth: analysis-only ground-truth log (auriga/scene_truth.py); never actor-facing.
PRIVILEGED_FIELDS = {"native_usd_pose_diagnostic", "object_poses", "scene_truth",
                     "reward", "score", "task_state", "scene_graph", "planning_diagnostics",
                     "contact_forces", "contact_points", "object_contacts", "evaluator_state"}
# Native evaluator outputs: success flags and success predicates, task progress, the terminal verdict and the step it
# was reached at, its semantics, and reward. Under a compliant condition (robocasa.compliance) none of these keys may
# appear at any depth in what the actor or its programs read (reject_evaluator_fields); unlike PRIVILEGED_FIELDS the
# list includes "success", which the parity condition's receipts still carry inside task_progress.
EVALUATOR_FIELDS = frozenset({"task_progress", "success", "task_success", "success_criteria", "terminated",
                              "robocasa_terminated", "first_success_step", "success_step", "native_success",
                              "success_semantics", "reward"})
# The one error a rejected value raises; it names no field, so the refusal itself carries no evaluator detail.
EVALUATOR_FIELD_ERROR = "evaluator_field_not_permitted_for_actor"
# The fail-closed profiles of core/config.py ROBOCASA_COMPLIANCE_PROFILES other than "none" (this module imports no
# configuration code; test_config checks the two agree).
COMPLIANCE_PROFILES = ("policy_observations_v2",)


def has_calibration(profile):
    return profile in (ACTOR_PROFILE, DEPTH_ACTOR_PROFILE)


def allows_depth(profile):
    return profile == DEPTH_ACTOR_PROFILE


def actor_policy(profile=ACTOR_PROFILE):
    if profile not in ACTOR_PROFILES:
        raise ValueError("actor_requires_supported_observation_profile")
    if allows_depth(profile):
        return DEPTH_ACTOR_POLICY
    return ACTOR_POLICY if has_calibration(profile) else LEGACY_ACTOR_POLICY


# What a backend's read-only queries can disclose beyond the profile's formal observations: world points computed
# from rendered depth ('world_map') and task predicates ('privileged_task'). The backend class declares which of its
# queries disclose what (RobotBackend.query_disclosure, read through robot/backends/factory.py backend_class); the
# capabilities say which queries a run declares (capabilities.backend_queries).
DISCLOSURE_KINDS = ("world_map", "privileged_task")


def actor_information_disclosure(capabilities, query_disclosure=None):
    """The declared queries behind run_actor_policy, grouped by what the backend declares they disclose
    (``query_disclosure``: {query name: a DISCLOSURE_KINDS value}, in the backend's order; a query it does not name
    discloses nothing more). None for a backend that declares no environment and queries."""
    declared = dict(query_disclosure or {})
    unknown = set(declared.values()) - set(DISCLOSURE_KINDS)
    if unknown:
        raise ValueError("unknown_query_disclosure:" + ",".join(sorted(map(str, unknown))))
    if not isinstance(capabilities, dict) or not isinstance(capabilities.get("environment"), str):
        return None
    queries = capabilities.get("backend_queries")
    if not isinstance(queries, (list, tuple)):
        return None

    def named(kind):
        return [name for name, value in declared.items() if value == kind and name in queries]
    return dict(privileged_task_queries=named("privileged_task"), world_map_queries=named("world_map"))


def run_actor_policy(profile=ACTOR_PROFILE, capabilities=None, query_disclosure=None):
    """The actor_information_policy a run records. A backend that declares its own queries (capabilities.environment
    and backend_queries) gets a label naming its environment and what those queries disclose by the backend's
    ``query_disclosure`` (e.g. robocasa-rgb-proprio-world-map-privileged-task-predicates-v1); every other run keeps
    actor_policy(profile)."""
    base = actor_policy(profile)
    disclosure = actor_information_disclosure(capabilities, query_disclosure)
    if disclosure is None:
        return base
    return (f"{capabilities['environment']}-{'calibrated-' if has_calibration(profile) else ''}rgb-proprio"
            f"{'-depth' if allows_depth(profile) else ''}{'-world-map' if disclosure['world_map_queries'] else ''}"
            f"-{'privileged-task-predicates' if disclosure['privileged_task_queries'] else 'no-task-truth'}-v1")


def compliance_profile(config):
    """The fail-closed information profile the run's condition declares (``robocasa.compliance``, one of
    ``COMPLIANCE_PROFILES``), or None: every other condition, including the RoboCasa parity condition and RoboDojo.
    Tolerates configuration objects without the section (older snapshots, test doubles)."""
    value = getattr(getattr(config, "robocasa", None), "compliance", None)
    return value if value in COMPLIANCE_PROFILES else None


def evaluator_field_path(value, fields=EVALUATOR_FIELDS):
    """Keys and list indices leading to the first mapping key in ``fields`` at any depth of ``value`` (a tuple), or
    None when there is none. Only keys are inspected: a string value such as a stage reason is never a field."""
    stack = [((), value)]
    while stack:
        path, item = stack.pop()
        if isinstance(item, dict):
            for key in item:
                if key in fields:
                    return path + (key,)
            stack.extend((path + (key,), part) for key, part in reversed(list(item.items())))
        elif isinstance(item, (list, tuple)):
            stack.extend((path + (index,), part) for index, part in reversed(list(enumerate(item))))
    return None


def reject_evaluator_fields(value, fields=EVALUATOR_FIELDS):
    """Raise ``ValueError(EVALUATOR_FIELD_ERROR)`` when ``value`` carries a key of ``fields`` (default
    ``EVALUATOR_FIELDS``) at any depth (``evaluator_field_path``); return None otherwise. Callers record where the
    field was in observer evidence; the error itself names nothing."""
    if evaluator_field_path(value, fields) is not None:
        raise ValueError(EVALUATOR_FIELD_ERROR)


def reject_privileged(value, profile=ACTOR_PROFILE, *, stage_ids=None):
    actor_policy(profile)
    forbidden = PRIVILEGED_FIELDS | (CALIBRATION_FIELDS if profile == LEGACY_ACTOR_PROFILE else set())
    forbidden |= DEPTH_FIELDS - (PERMITTED_DEPTH_FIELDS if allows_depth(profile) else set())
    if isinstance(value, dict):
        if forbidden.intersection(value):
            raise ValueError("privileged_data_not_permitted_for_actor")
        feedback = value.get("contact_feedback")
        if feedback is not None and feedback != "unavailable":
            raise ValueError("contact_truth_not_permitted_for_actor")
        for key, item in value.items():
            if stage_ids is not None and key in {"stage_results", "stages", "stage_costs", "checkpoint_reasons"}:
                if not isinstance(item, dict) or not item.keys() <= set(stage_ids):
                    raise ValueError("action_stage_map_does_not_match_request")
                expected = str if key == "checkpoint_reasons" else dict
                if any(not isinstance(stage, expected) for stage in item.values()):
                    raise ValueError("invalid_action_stage_map_value")
                # Only this action-owned map has label keys; nested data has no exemption.
                for stage in item.values():
                    reject_privileged(stage, profile)
            elif stage_ids is not None and key == "checkpoints" and isinstance(item, list):
                for marker in item:
                    if isinstance(marker, dict) and "reasons" in marker:
                        marker = dict(marker, checkpoint_reasons=marker["reasons"])
                        del marker["reasons"]
                        reject_privileged(marker, profile, stage_ids=stage_ids)
                    else:
                        reject_privileged(marker, profile)
            else:
                reject_privileged(item, profile)
    elif isinstance(value, list):
        for item in value:
            reject_privileged(item, profile)


def reject_recorded_action_privileged(value, store, profile=ACTOR_PROFILE):
    """Bind archived action label maps to the owner's saved request, never the artifact's claim."""
    if not isinstance(value, dict):
        return reject_privileged(value, profile)
    claimed = value.get("request")
    identifier = value.get("action_id") or (claimed.get("action_id") if isinstance(claimed, dict) else None)
    if isinstance(identifier, str):
        request = store.read("action_request", identifier)
        receipt = store.read("action_receipt", identifier)
        if claimed is not None and claimed != request:
            raise ValueError("archived_action_request_mismatch")
        stage_ids = ([stage["id"] for stage in request["stages"]]
                     if request.get("type") == "BatchAction" and receipt.get("status") != "rejected" else None)
    elif isinstance(value.get("plan_id"), str):
        plan_record = store.read("unified_action_plan", value["plan_id"])
        request = plan_record.get("action", {})
        stage_ids = [stage["id"] for stage in request.get("stages", [])] if request.get("type") == "BatchAction" else None
    else:
        return reject_privileged(value, profile)
    outer = {key: item for key, item in value.items() if key != "receipt"}
    # A request's stages are a list, not the display's stage-label map.
    if "request" in outer:
        reject_privileged(outer.pop("request"), profile)
    reject_privileged(outer, profile, stage_ids=stage_ids)
    if "receipt" in value:
        reject_privileged(value["receipt"], profile, stage_ids=stage_ids)


def require_actor_observation(value, profile=None):
    declared = value.get("observation_profile", profile or ACTOR_PROFILE)
    expected = profile or declared
    actor_policy(expected)
    if declared != expected:
        raise ValueError("actor_requires_matching_observation_profile")
    if expected == LEGACY_ACTOR_PROFILE and value.get("calibration_id"):
        raise ValueError("actor_requires_unprivileged_rgb_proprio")
    reject_privileged(value, expected)
    if allows_depth(expected):
        from .contracts import validate_depth_metadata
        for camera in value.get("cameras", []):
            validate_depth_metadata(camera, "depth_path" if "depth_path" in camera else "depth_ref")


def actor_robot_state(value, profile=ACTOR_PROFILE):
    """Project robot proprioception without exposing object/contact/evaluator truth."""
    reject_privileged(value, profile)

    def fields(item, allowed):
        if not isinstance(item, dict) or set(item) - set(allowed):
            raise ValueError("non_actor_robot_state_field")
        return deepcopy(item)

    result = fields(value, ("arms", "mobile_base", "torso", "frame_id", "tcp_config_id", "sim_step", "step_domain",
                            "data_origin", "source_kind", "waist", "head", "chassis", "capture_id"))
    if "mobile_base" in result:
        # Measured pose of a mobile manipulator's base (RoboCasa PandaOmron) in the state frame; fixed-base
        # robots omit it. Never an object, fixture or map pose.
        base = fields(result["mobile_base"], ("position_m", "quaternion_xyzw", "frame_id", "source_kind"))
        finite_vector(base.get("position_m"), 3, "position_m")
        finite_vector(base.get("quaternion_xyzw"), 4, "quaternion_xyzw")
        result["mobile_base"] = base
    if "torso" in result:
        # Measured lift height of a prismatic torso joint (RoboCasa PandaOmron), metres along the joint axis.
        torso = fields(result["torso"], ("height_m", "joint_names", "source_kind"))
        finite_vector([torso.get("height_m")], 1, "torso_height_m")
        if profile == LEGACY_ACTOR_PROFILE:
            torso.pop("joint_names", None)
        result["torso"] = torso
    for name, size in (("waist", 5), ("head", 3), ("chassis", 3)):
        if name in result:
            allowed = ("q_rad", "joint_names", "source_kind", "pose_xyyaw")
            if name == 'chassis':
                allowed += ('reference_frame', 'measured_odometry_available')
            else:
                allowed += ('units',)  # Season II robots with a prismatic waist joint (per-joint 'rad'/'m')
            group = fields(result[name], allowed)
            if 'measured_odometry_available' in group and type(group['measured_odometry_available']) is not bool:
                raise ValueError('invalid_chassis_measurement_availability')
            measurement = "pose_xyyaw" if name == "chassis" else "q_rad"
            if name != "chassis" and isinstance(group.get("joint_names"), list) and group["joint_names"]:
                size = len(group["joint_names"])  # the robot's own waist/head size (G2: 5 and 3)
            if "units" in group and (not isinstance(group["units"], list) or len(group["units"]) != size
                                     or set(group["units"]) - {"rad", "m"}):
                raise ValueError("invalid_" + name + "_units")
            finite_vector(group.get(measurement), size, measurement)
            result[name] = group
    if not isinstance(result.get("arms"), dict) or set(result["arms"]) - {"left", "right"}:
        raise ValueError("invalid_actor_robot_arms")
    for name, state in result["arms"].items():
        state = fields(state, ("joint_names", "q_rad", "qdot_rad_s", "source_kind", "ee_pose", "gripper", "pinch_point"))
        if profile == LEGACY_ACTOR_PROFILE:
            state.pop("qdot_rad_s", None)
            state.pop("joint_names", None)
        elif "qdot_rad_s" in state:
            finite_vector(state["qdot_rad_s"], len(state.get("q_rad", [])), "qdot_rad_s")
        if "q_rad" in state:
            finite_vector(state["q_rad"], len(state["q_rad"]), "q_rad")
        pose = fields(state.get("ee_pose", {}), ("position_m", "quaternion_xyzw", "frame_id", "tcp_config_id", "source_kind"))
        finite_vector(pose.get("position_m"), 3, "position_m")
        finite_vector(pose.get("quaternion_xyzw"), 4, "quaternion_xyzw")
        state["ee_pose"] = pose
        if "pinch_point" in state:  # robocoliseum.pinch_point: forward kinematics of the measured flange pose
            pinch = fields(state["pinch_point"], ("position_m", "offset_local_m", "frame_id", "source_kind"))
            finite_vector(pinch.get("position_m"), 3, "position_m")
            finite_vector(pinch.get("offset_local_m"), 3, "offset_local_m")
            state["pinch_point"] = pinch
        if "gripper" in state:
            gripper = fields(state["gripper"], ("goal_normalized", "goal_source_kind", "command_normalized",
                "command_source_kind", "joint_names", "position_m", "position_source_kind", "opening_m",
                "opening_source_kind", "q_rad", "contact_feedback", "contact_feedback_reason"))
            if gripper.get("contact_feedback") is not None:
                raise ValueError("contact_truth_not_permitted_for_actor")
            if "opening_m" in gripper:
                # Measured distance between the jaws in metres; never a grasp, object or contact claim.
                opening = gripper["opening_m"]
                if type(opening) not in (int, float) or not math.isfinite(opening) or opening < 0:
                    raise ValueError("invalid_gripper_opening_m")
            allowed = ("goal_normalized", "goal_source_kind", "command_normalized", "command_source_kind",
                       "opening_m", "opening_source_kind", "q_rad")
            if "q_rad" in gripper:
                finite_vector(gripper["q_rad"], len(gripper["q_rad"]), "gripper_q_rad")
            if has_calibration(profile):
                allowed += ("joint_names", "position_m", "position_source_kind")
                if "position_m" in gripper:
                    finite_vector(gripper["position_m"], len(gripper["position_m"]), "position_m")
            state["gripper"] = {key: gripper[key] for key in allowed if key in gripper}
        result["arms"][name] = state
    return result
