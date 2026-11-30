"""Pure G2 command validation shared by preview and execution.

Arm poses use metres and xyzw quaternions; joint and gripper coordinates are
radians. These are native flange targets, never ARX grasp-centre coordinates.
"""
from copy import deepcopy
import math

ROBOT = "G2_omnipicker"
FRAME = "base_link"
TCP = "G2_omnipicker/native-eef"
ACTION_TYPE = "RoboColiseumAction"
CHASSIS_UNAVAILABLE_REASON = "g2_chassis_control_unverified"
# robocoliseum.chassis_control only: the wheels field text of the robot_action command schema.
CHASSIS_WHEELS_DESCRIPTION = (
    "Base move [forward_m, left_m, yaw_rad]: one pose delta relative to the base pose at the start of this chunk, in "
    "that base_link frame (yaw counter-clockwise). The simulator follows only the last row, so every row must carry "
    "the same full delta (it is not split per row); the compiled chunk is padded with hold rows to the rows the move "
    "needs, and a move that cannot fit in 256 rows is refused. Allowed only with JOINT_ABS arm rows (holding the "
    "arms, carrying or pushing); EEF_ABS targets are refused with wheels, and settling is unavailable. Omitting "
    "wheels keeps the base at its last commanded pose. Base_link coordinates from before a move refer to the old "
    "base pose. robot_base_move builds this chunk for you.")
CAMERAS = ("head", "hand_left", "hand_right")
MAX_HORIZON = 256
GRIPPER_MIN_RAD = -.785
DEFAULT_OPTIONS = {
    "position_tolerance_m": .01,
    "orientation_tolerance_rad": math.radians(5),
    "joint_tolerance_rad": .02,
    "max_joint_step_rad": .15,
    "ik_iterations": 60,
    "gripper_tolerance_rad": None,
    "max_settle_rows": 0,
}


def wait_definition(default_timeout_s, description=None):
    """G2 wait is counted in official control rows, never a guessed duration.

    ``description`` is the tool description (wait_contract.wait_definition passes the one of the run's
    configuration); None takes the default description of the private check_wait module."""
    if description is None:
        from .check_wait import WAIT_DESCRIPTION as description
    return dict(type='function', name='robot_wait', description=description,
        inputSchema=dict(type='object', additionalProperties=False, required=['observation_id', 'native_steps'], properties={
            'observation_id': dict(type='string', description='Current formal observation reference; a stale reference is rejected before motion.'),
            'native_steps': dict(type='integer', minimum=1, maximum=MAX_HORIZON,
                description='Number of native control rows to consume, 1–256; required, no default. May end early at the official terminal signal.'),
            'timeout_s': dict(type='number', minimum=.1, maximum=300, default=default_timeout_s,
                description=f'Per-action wait deadline in seconds, default {default_timeout_s:g}. A timeout preserves uncertain execution and does not retry.'),
            'action_id': dict(type='string', description='Optional action identity for immutable replay; omission assigns one from the tool invocation.'),
        }))


def option_schema():
    """Shared public numeric knobs; defaults are also consumed by options()."""
    descriptions = {
        "position_tolerance_m": "Maximum measured flange position error in metres; default 0.01. Also bounds IK admission. No collision guarantee.",
        "orientation_tolerance_rad": "Maximum measured flange orientation error in radians; default 0.0872665 (5 degrees). Also bounds IK admission.",
        "joint_tolerance_rad": "Maximum per-joint measured arrival error in radians; default 0.02. A missed target stops later command rows.",
        "max_joint_step_rad": "Maximum joint-target increment per native action in radians; default 0.15. Targets are linearly interpolated in joint space, not Cartesian space.",
        "ik_iterations": "Maximum local vendor IK solves per EEF target; default 60, range 1–1000. Computation only; unreachable targets move nothing.",
        "gripper_tolerance_rad": "Optional maximum absolute measured gripper error in radians at the final request target; null (default) reports error without requiring gripper arrival. Closing on an object may prevent reaching zero: choose null when contact is intended.",
        "max_settle_rows": "Maximum additional confirmed native rows holding the final request targets until joint_tolerance_rad and, when set, gripper_tolerance_rad are met; default 0 (no added rows), range 0–255. Applies only after the complete requested route, not between stages. Earlier row errors still stop execution. Planned rows plus this allowance must not exceed 256. Every added row consumes the native task budget and the same action timeout; terminal/unknown/stop ends the action immediately. Relative wheels deltas are never replayed; settling is unavailable with wheels commands.",
    }
    schema = {name: dict(type="integer" if name == "ik_iterations" else "number",
                      **({"minimum": 1, "maximum": 1000} if name == "ik_iterations" else {"exclusiveMinimum": 0}),
                      default=value, description=descriptions[name]) for name, value in DEFAULT_OPTIONS.items()
              if name not in {"gripper_tolerance_rad", "max_settle_rows"}}
    schema['gripper_tolerance_rad'] = dict(type=['number','null'], exclusiveMinimum=0,
        default=None, description=descriptions['gripper_tolerance_rad'])
    schema['max_settle_rows'] = dict(type='integer', minimum=0, maximum=MAX_HORIZON-1,
        default=0, description=descriptions['max_settle_rows'])
    return schema


def command_schema(spec=None):
    """The model and backend share this single native command declaration.

    ``spec`` (a Season II EmbodimentSpec, robocoliseum.embodiment_profile) sizes the arm
    rows and body fields for that robot; None is the G2 declaration below."""
    if spec is not None:
        return _spec_command_schema(spec)
    def rows(size):
        return dict(type="array", minItems=1, maxItems=MAX_HORIZON,
                    items=dict(type="array", minItems=size, maxItems=size, items=dict(type="number")))
    arm = dict(type="object", additionalProperties=False, required=["kind", "values"], properties={
        "kind": dict(type="string", enum=["JOINT_ABS", "EEF_ABS"], description="Absolute seven-joint radians or native flange pose [x,y,z,qx,qy,qz,qw] in metres and unit xyzw. Both arms must use the same kind."),
        "base_link": dict(type="string", enum=[FRAME, "arm_base_link"], default=FRAME, description="EEF pose coordinate frame. Ignored for joint targets; both EEF arms must share it."),
        "values": dict(**rows(7), description="One absolute target per row. Both arms and grippers must have identical row counts, 1–256. Read measured residuals; dispatch is not arrival."),
    })
    jaw = rows(1)
    jaw["items"]["items"].update(minimum=GRIPPER_MIN_RAD, maximum=0)
    jaw["description"] = "Signed native gripper target radians per row: -0.785 open, 0 close. Keep the previous command to maintain a grasp; a measured aperture is not a commanded goal."
    props = {"left_arm": deepcopy(arm), "right_arm": deepcopy(arm),
             "left_effector": deepcopy(jaw), "right_effector": deepcopy(jaw)}
    for name, size, kind, description in (
        ("waist", 5, "JOINT_ABS", "Five absolute waist joint targets in radians, native observed joint order; omitted means retain current targets. EEF commands cannot simultaneously move the waist."),
        ("head", 3, "JOINT_ABS", "Three absolute head joint targets in radians, native observed joint order; omitted means retain current targets."),
        ("wheels", 3, "POSE_DELTA", "Per-row base delta [forward_m,left_m,yaw_rad], relative to the start of that native row. Currently unavailable: this adapter has no verified native chassis-controller binding. A chassis_states command-reference field does not establish motor/controller availability. Omit this field; any wheels request is rejected before dispatch."),
    ):
        props[name] = dict(type="object", additionalProperties=False, required=["values"], description=description,
                           properties=dict(kind=dict(type="string", const=kind, default=kind), values=rows(size)))
    return dict(type="object", additionalProperties=False,
                required=["left_arm", "right_arm", "left_effector", "right_effector"], properties=props)


_COUNT_WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven"}


def _rows(size, low=None):
    low = size if low is None else low
    return dict(type="array", minItems=1, maxItems=MAX_HORIZON,
                items=dict(type="array", minItems=low, maxItems=size, items=dict(type="number")))


def _body_description(name, joints, units, retain):
    """Waist/head field text from the spec's joint names and units."""
    count = _COUNT_WORDS.get(len(joints), str(len(joints)))
    if all(unit == "rad" for unit in units):
        text = f"{count} absolute {name} joint targets in radians, native observed joint order; {retain}"
    else:
        order = ", ".join(f"{joint} ({unit})" for joint, unit in zip(joints, units))
        text = f"{count} absolute {name} targets in native order: {order}; {retain}"
    return text


def _spec_command_schema(spec):
    """command_schema for an EmbodimentSpec; for the G2 specs it equals the G2 declaration."""
    dof = spec.arm_dof
    word = _COUNT_WORDS.get(dof, str(dof)).lower()
    values = "One absolute target per row. Both arms and grippers must have identical row counts, 1–256. Read measured residuals; dispatch is not arrival."
    if dof != 7:
        values += f" JOINT_ABS rows have {dof} values (one per arm joint); EEF_ABS rows have 7 (x, y, z, qx, qy, qz, qw)."
    arm = dict(type="object", additionalProperties=False, required=["kind", "values"], properties={
        "kind": dict(type="string", enum=["JOINT_ABS", "EEF_ABS"], description=f"Absolute {word}-joint radians or native flange pose [x,y,z,qx,qy,qz,qw] in metres and unit xyzw. Both arms must use the same kind."),
        "base_link": dict(type="string", enum=[FRAME, "arm_base_link"], default=FRAME, description="EEF pose coordinate frame. Ignored for joint targets; both EEF arms must share it."),
        "values": dict(**_rows(max(dof, 7), min(dof, 7)), description=values),
    })
    jaw = _rows(1)
    jaw["items"]["items"].update(minimum=GRIPPER_MIN_RAD, maximum=0)
    jaw["description"] = "Signed native gripper target radians per row: -0.785 open, 0 close. Keep the previous command to maintain a grasp; a measured aperture is not a commanded goal."
    props = {"left_arm": deepcopy(arm), "right_arm": deepcopy(arm),
             "left_effector": deepcopy(jaw), "right_effector": deepcopy(jaw)}
    fields = []
    if spec.waist_joints:
        fields.append(("waist", len(spec.waist_joints), "JOINT_ABS", _body_description(
            "waist", spec.waist_joints, spec.waist_units,
            "omitted means retain current targets. EEF commands cannot simultaneously move the waist.")))
    if spec.head_joints:
        fields.append(("head", len(spec.head_joints), "JOINT_ABS", _body_description(
            "head", spec.head_joints, ("rad",)*len(spec.head_joints), "omitted means retain current targets.")))
    if spec.chassis:
        fields.append(("wheels", 3, "POSE_DELTA", "Per-row base delta [forward_m,left_m,yaw_rad], relative to the start of that native row. Currently unavailable: this adapter has no verified native chassis-controller binding. A chassis_states command-reference field does not establish motor/controller availability. Omit this field; any wheels request is rejected before dispatch."))
    for name, size, kind, description in fields:
        props[name] = dict(type="object", additionalProperties=False, required=["values"], description=description,
                           properties=dict(kind=dict(type="string", const=kind, default=kind), values=_rows(size)))
    return dict(type="object", additionalProperties=False,
                required=["left_arm", "right_arm", "left_effector", "right_effector"], properties=props)


def vector(value, size, name):
    if (not isinstance(value, (list, tuple)) or len(value) != size
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in value)):
        raise ValueError("invalid_g2_" + name)
    return [float(x) for x in value]


def options(arguments):
    result = {name: arguments.get(name, default) for name, default in DEFAULT_OPTIONS.items()}
    for name in DEFAULT_OPTIONS.keys() - {"ik_iterations", "max_settle_rows"}:
        value = result[name]
        if name == 'gripper_tolerance_rad' and value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("invalid_g2_" + name)
    if type(result["ik_iterations"]) is not int or not 1 <= result["ik_iterations"] <= 1000:
        raise ValueError("invalid_g2_ik_iterations")
    if type(result['max_settle_rows']) is not int or not 0 <= result['max_settle_rows'] < MAX_HORIZON:
        raise ValueError('invalid_g2_max_settle_rows')
    return result


def validate_command(command, spec=None):
    """Clean copy of a native command; ``spec`` (EmbodimentSpec) sizes rows and body fields."""
    if spec is not None:
        return _validate_spec_command(command, spec)
    required = {"left_arm", "right_arm", "left_effector", "right_effector"}
    if not isinstance(command, dict) or not required <= command.keys() or command.keys() - required - {"waist", "head", "wheels"}:
        raise ValueError("invalid_g2_command_fields")
    clean = deepcopy(command)
    horizon = None
    kinds, frames = set(), set()
    for name in ("left_arm", "right_arm"):
        block = clean[name]
        if not isinstance(block, dict) or set(block) - {"kind", "base_link", "values"}:
            raise ValueError("invalid_g2_arm_fields")
        kind, frame = block.get("kind"), block.get("base_link", FRAME)
        if kind not in ("JOINT_ABS", "EEF_ABS") or frame not in (FRAME, "arm_base_link"):
            raise ValueError("invalid_g2_arm_kind_or_frame")
        rows = block.get("values")
        if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_HORIZON:
            raise ValueError("invalid_g2_horizon")
        if horizon is not None and len(rows) != horizon:
            raise ValueError("g2_row_count_mismatch")
        horizon = len(rows)
        block["values"] = [vector(row, 7, name) for row in rows]
        if kind == "EEF_ABS" and any(abs(sum(x*x for x in row[3:]) - 1) > 1e-4 for row in rows):
            raise ValueError("g2_quaternion_must_be_unit_xyzw")
        block["base_link"] = frame
        kinds.add(kind)
        frames.add(frame)
    if len(kinds) != 1 or ("EEF_ABS" in kinds and len(frames) != 1):
        raise ValueError("g2_dual_arm_kind_or_frame_mismatch")
    for name in ("left_effector", "right_effector"):
        rows = clean[name]
        if not isinstance(rows, list) or len(rows) != horizon:
            raise ValueError("g2_row_count_mismatch")
        clean[name] = [vector(row, 1, name) for row in rows]
        if any(not GRIPPER_MIN_RAD <= row[0] <= 0 for row in rows):
            raise ValueError("g2_gripper_target_out_of_range")
    for name, size in (("waist", 5), ("head", 3), ("wheels", 3)):
        if name not in clean:
            continue
        block = clean[name]
        kind = "POSE_DELTA" if name == "wheels" else "JOINT_ABS"
        if not isinstance(block, dict) or set(block) - {"kind", "values"} or block.get("kind", kind) != kind:
            raise ValueError("invalid_g2_" + name)
        rows = block.get("values")
        if not isinstance(rows, list) or len(rows) != horizon:
            raise ValueError("g2_row_count_mismatch")
        block["kind"] = kind
        block["values"] = [vector(row, size, name) for row in rows]
    return clean


def _spec_body_sizes(spec):
    sizes = {}
    if spec.waist_joints:
        sizes["waist"] = len(spec.waist_joints)
    if spec.head_joints:
        sizes["head"] = len(spec.head_joints)
    if spec.chassis:
        sizes["wheels"] = 3
    return sizes


def _validate_spec_command(command, spec):
    """validate_command for an EmbodimentSpec: JOINT_ABS rows have arm_dof values, EEF_ABS rows 7;
    a body field the robot lacks is rejected as g2_<field>_not_on_this_robot."""
    required = {"left_arm", "right_arm", "left_effector", "right_effector"}
    sizes = _spec_body_sizes(spec)
    if isinstance(command, dict):
        for name in ("waist", "head", "wheels"):
            if name in command and name not in sizes:
                raise ValueError("g2_" + name + "_not_on_this_robot")
    if not isinstance(command, dict) or not required <= command.keys() or command.keys() - required - set(sizes):
        raise ValueError("invalid_g2_command_fields")
    clean = deepcopy(command)
    horizon = None
    kinds, frames = set(), set()
    for name in ("left_arm", "right_arm"):
        block = clean[name]
        if not isinstance(block, dict) or set(block) - {"kind", "base_link", "values"}:
            raise ValueError("invalid_g2_arm_fields")
        kind, frame = block.get("kind"), block.get("base_link", FRAME)
        if kind not in ("JOINT_ABS", "EEF_ABS") or frame not in (FRAME, "arm_base_link"):
            raise ValueError("invalid_g2_arm_kind_or_frame")
        rows = block.get("values")
        if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_HORIZON:
            raise ValueError("invalid_g2_horizon")
        if horizon is not None and len(rows) != horizon:
            raise ValueError("g2_row_count_mismatch")
        horizon = len(rows)
        block["values"] = [vector(row, spec.arm_dof if kind == "JOINT_ABS" else 7, name) for row in rows]
        if kind == "EEF_ABS" and any(abs(sum(x*x for x in row[3:]) - 1) > 1e-4 for row in rows):
            raise ValueError("g2_quaternion_must_be_unit_xyzw")
        block["base_link"] = frame
        kinds.add(kind)
        frames.add(frame)
    if len(kinds) != 1 or ("EEF_ABS" in kinds and len(frames) != 1):
        raise ValueError("g2_dual_arm_kind_or_frame_mismatch")
    for name in ("left_effector", "right_effector"):
        rows = clean[name]
        if not isinstance(rows, list) or len(rows) != horizon:
            raise ValueError("g2_row_count_mismatch")
        clean[name] = [vector(row, 1, name) for row in rows]
        if any(not GRIPPER_MIN_RAD <= row[0] <= 0 for row in rows):
            raise ValueError("g2_gripper_target_out_of_range")
    for name, size in sizes.items():
        if name not in clean:
            continue
        block = clean[name]
        kind = "POSE_DELTA" if name == "wheels" else "JOINT_ABS"
        if not isinstance(block, dict) or set(block) - {"kind", "values"} or block.get("kind", kind) != kind:
            raise ValueError("invalid_g2_" + name)
        rows = block.get("values")
        if not isinstance(rows, list) or len(rows) != horizon:
            raise ValueError("g2_row_count_mismatch")
        block["kind"] = kind
        block["values"] = [vector(row, size, name) for row in rows]
    return clean


def validate_action(action, spec=None, chassis=False):
    if not isinstance(action, dict) or action.get("type") != ACTION_TYPE:
        raise ValueError("unsupported_g2_action_type")
    for field in ("action_id", "based_on_observation_id"):
        if not isinstance(action.get(field), str) or not action[field]:
            raise ValueError("missing_" + field)
    if action.get("mode") != "absolute" or action.get("frame_id") != FRAME or action.get("tcp_config_id") != TCP:
        raise ValueError("unsupported_g2_frame_tcp_or_mode")
    timeout = action.get("timeout_s")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("invalid_g2_timeout_s")
    options(action)
    if chassis:  # robocoliseum.chassis_control (Season II wbc robot)
        return require_supported_controls(validate_command(action.get("command"), spec), chassis=True)
    if spec is not None:
        return require_supported_controls(validate_command(action.get("command"), spec))
    return require_supported_controls(validate_command(action.get("command")))


def require_supported_controls(command, chassis=False):
    """Keep wire syntax separate from confirmed native execution capabilities.

The current G2 binding supplies arm/body limits but no proof that the native
wheelParking controller and its feedback are initialized. Chassis reference
coordinates, robot joint presence, caller flags and nominal USD geometry cannot
enable that control port. A future chassis implementation needs its own native
controller evidence; there is deliberately no operator boolean override.

``chassis`` is True only under robocoliseum.chassis_control, which the config
admits only for the Season II G2_crsB_90d_wbc robot (Genie 3.6 wheel-parking
pose servo, corobotpolicy.py _parse_result / pi_env.py _submit_chassis_target).
"""
    if "wheels" in command and not chassis:
        raise ValueError(CHASSIS_UNAVAILABLE_REASON)
    return command


def row_command(command, index):
    """Extract exactly one CoRobot action row without changing any coordinate."""
    result = {}
    for key, value in command.items():
        result[key] = ({**value, "values": [deepcopy(value["values"][index])]}
                       if isinstance(value, dict) else [deepcopy(value[index])])
    return result
