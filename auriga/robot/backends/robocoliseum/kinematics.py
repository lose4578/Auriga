"""Read-only vendor G2 IK/FK and joint-target compilation.

Only robot URDF/solver files and formal proprioception are inputs. No scene,
collision state, object pose, or evaluator is consulted. The vendor solver is
iterated explicitly up to the caller's ik_iterations and its result is verified
with FK rather than accepting the solver's best-effort answer as success.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import threading
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .contract import DEFAULT_OPTIONS, MAX_HORIZON, options, require_supported_controls, validate_command, vector

ARM_JOINTS = {
    "left": [f"idx{20+i}_arm_l_joint{i}" for i in range(1, 8)],
    "right": [f"idx{60+i}_arm_r_joint{i}" for i in range(1, 8)],
}
BODY_JOINTS = [f"idx0{i}_body_joint{i}" for i in range(1, 6)]
HEAD_JOINTS = [f"idx{10+i}_head_joint{i}" for i in range(1, 4)]


def pose_matrix(pose):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


def pose_vector(matrix):
    return [*matrix[:3, 3].tolist(), *Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist()]


def residual(actual, target):
    return {
        "position_error_m": float(np.linalg.norm(np.asarray(actual[:3])-target[:3])),
        "orientation_error_rad": float((Rotation.from_quat(actual[3:]).inv()*Rotation.from_quat(target[3:])).magnitude()),
    }


def flange_target(grasp_position_m, quaternion_xyzw, tool_offset_local_m):
    """Flange position for a caller-calibrated tool contact point.

All positions/offsets are metres. ``tool_offset_local_m`` is the vector FROM
the native flange TO the desired contact point, expressed in flange axes.
``quaternion_xyzw`` rotates flange axes into base_link. No robot-specific
offset is assumed: standard jaws and mounted scoops require their own data.
"""
    position = vector(grasp_position_m, 3, "grasp_position_m")
    quat = vector(quaternion_xyzw, 4, "grasp_quaternion_xyzw")
    offset = vector(tool_offset_local_m, 3, "tool_offset_local_m")
    if abs(sum(x*x for x in quat)-1) > 1e-4:
        raise ValueError("g2_quaternion_must_be_unit_xyzw")
    return (np.asarray(position)-Rotation.from_quat(quat).apply(offset)).tolist()


def frame_transform(observation):
    """T_base_link_from_arm_base_link measured via both published flange frames."""
    poses = observation["states"]["end_pose"]
    transforms = []
    for side in ("left_arm", "right_arm"):
        outer = poses.get("base_link", {}).get(side)
        inner = poses.get("arm_base_link", {}).get(side)
        if outer is None or inner is None:
            raise ValueError("g2_both_eef_frames_required_for_ik")
        transforms.append(pose_matrix(outer["position"]+outer["orientation"])
                          @ np.linalg.inv(pose_matrix(inner["position"]+inner["orientation"])))
    if not np.allclose(transforms[0], transforms[1], atol=1e-5, rtol=0):
        raise ValueError("g2_arm_frame_transform_disagreement")
    return transforms[0]


class VendorKinematics:
    def __init__(self, sdk, solver_config=None, *, control_binding=None,
                 native_robot_config=None, native_urdf=None, native_robot_usd=None, spec=None, ik_urdf=None):
        # spec: Season II EmbodimentSpec (robocoliseum.embodiment_profile); None is the G2 layout.
        if spec is not None:
            self._init_spec(sdk, solver_config, control_binding, native_robot_config, native_urdf,
                            native_robot_usd, spec, ik_urdf)
            return
        self.spec = None
        self.arm_dof = 7
        self.sdk = Path(sdk)
        self.urdf_path = self.sdk / "G2_NO_GRIPPER.urdf"
        self.config_path = Path(solver_config) if solver_config else self.sdk / "g2_solver.yaml"
        if not self.urdf_path.is_file() or not self.config_path.is_file():
            raise ValueError("g2_vendor_urdf_and_solver_config_required")
        if not control_binding or not native_urdf or not native_robot_config:
            raise ValueError('g2_native_control_binding_required')
        binding = json.loads(Path(control_binding).read_text())
        if (binding.get('version') != 1 or binding.get('robot_config') != native_robot_config
                or binding.get('robot_usd') != native_robot_usd):
            raise ValueError('g2_native_control_binding_variant_mismatch')
        self.native_urdf_path = Path(native_urdf)
        self._xml = ET.parse(self.native_urdf_path).getroot()
        groups = dict(arms=ARM_JOINTS['left']+ARM_JOINTS['right'], waist=BODY_JOINTS, head=HEAD_JOINTS)
        if binding.get('joint_groups') != groups:
            raise ValueError('g2_native_control_joint_order_mismatch')
        declared, public_joints = {}, []
        for joint in binding.get('joints', []):
            name = joint.get('name')
            if name in declared:
                raise ValueError('g2_native_control_duplicate_joint')
            lo, hi = joint.get('lower_rad'), joint.get('upper_rad')
            if (type(lo) not in (int,float) or type(hi) not in (int,float)
                    or not math.isfinite(lo+hi) or lo > hi):
                raise ValueError('g2_invalid_native_joint_limits')
            declared[name] = (lo,hi)
            public_joints.append({key: deepcopy(joint[key]) for key in
                ('name','lower_rad','upper_rad','axis','parent','child')})
        if set(declared) != {name for group in groups.values() for name in group}:
            raise ValueError('g2_native_control_joint_set_mismatch')
        self._native_limits = declared
        self.control_binding = dict(robot_variant=Path(native_robot_config).stem, joint_groups=groups,
            joints=public_joints, units='rad', source_kind='native_robot_joint_definition',
            scope='Control coordinates, not the separate arm IK reference chain.')
        self.arm_limits = [declared[name] for side in ("left", "right") for name in ARM_JOINTS[side]]
        self.body_limits = [declared[name] for name in BODY_JOINTS]
        self.head_limits = [declared[name] for name in HEAD_JOINTS]
        self._solvers = {}
        self._lock = threading.Lock()
        self.objective = "explicit_pose_goal_configuration" if solver_config else "vendor_motion_regularized_configuration"

    def _init_spec(self, sdk, solver_config, control_binding, native_robot_config, native_urdf,
                   native_robot_usd, spec, ik_urdf):
        """The spec layout: joint groups, arm size and IK URDF come from the EmbodimentSpec;
        binding joints may be prismatic (lower_m/upper_m, metres)."""
        self.spec = spec
        self.arm_dof = spec.arm_dof
        self.sdk = Path(sdk)
        self.urdf_path = Path(ik_urdf) if ik_urdf else self.sdk / "G2_NO_GRIPPER.urdf"
        self.config_path = Path(solver_config) if solver_config else self.sdk / "g2_solver.yaml"
        if not self.urdf_path.is_file() or not self.config_path.is_file():
            raise ValueError("g2_vendor_urdf_and_solver_config_required")
        if not control_binding or not native_urdf or not native_robot_config:
            raise ValueError('g2_native_control_binding_required')
        binding = json.loads(Path(control_binding).read_text())
        if (binding.get('version') != 1 or binding.get('robot_config') != native_robot_config
                or binding.get('robot_usd') != native_robot_usd):
            raise ValueError('g2_native_control_binding_variant_mismatch')
        self.native_urdf_path = Path(native_urdf)
        self._xml = ET.parse(self.native_urdf_path).getroot()
        groups = dict(arms=spec.arm_joint_names, waist=list(spec.waist_joints), head=list(spec.head_joints))
        if binding.get('joint_groups') != groups:
            raise ValueError('g2_native_control_joint_order_mismatch')
        declared, public_joints, prismatic = {}, [], False
        for joint in binding.get('joints', []):
            name = joint.get('name')
            if name in declared:
                raise ValueError('g2_native_control_duplicate_joint')
            linear = joint.get('type') == 'prismatic'
            if joint.get('type', 'revolute') not in ('revolute', 'prismatic'):
                raise ValueError('g2_native_control_joint_type_unsupported')
            lo, hi = (joint.get('lower_m'), joint.get('upper_m')) if linear else (joint.get('lower_rad'), joint.get('upper_rad'))
            if (type(lo) not in (int,float) or type(hi) not in (int,float)
                    or not math.isfinite(lo+hi) or lo > hi):
                raise ValueError('g2_invalid_native_joint_limits')
            declared[name] = (lo,hi)
            prismatic |= linear
            keys = (('name','type','lower_m','upper_m','axis','parent','child') if linear else
                    ('name','lower_rad','upper_rad','axis','parent','child'))
            public_joints.append({key: deepcopy(joint[key]) for key in keys})
        if set(declared) != {name for group in groups.values() for name in group}:
            raise ValueError('g2_native_control_joint_set_mismatch')
        self._native_limits = declared
        self.control_binding = dict(robot_variant=Path(native_robot_config).stem, joint_groups=groups,
            joints=public_joints, units='rad (prismatic joints: m)' if prismatic else 'rad',
            source_kind='native_robot_joint_definition',
            scope='Control coordinates, not the separate arm IK reference chain.')
        self.arm_limits = [declared[name] for name in spec.arm_joint_names]
        self.body_limits = [declared[name] for name in spec.waist_joints]
        self.head_limits = [declared[name] for name in spec.head_joints]
        self._solvers = {}
        self._lock = threading.Lock()
        self.objective = "explicit_pose_goal_configuration" if solver_config else "vendor_motion_regularized_configuration"

    def _solver(self, side):
        if side not in self._solvers:
            import ik_solver
            part = ik_solver.RobotPart.LEFT_ARM if side == "left" else ik_solver.RobotPart.RIGHT_ARM
            solver = ik_solver.Solver(part=part, urdf_path=str(self.urdf_path), config_path=str(self.config_path))
            solver.set_debug_mode(False)
            self._solvers[side] = solver
        return self._solvers[side]

    def solve(self, side, target, seed, iterations):
        with self._lock:
            solver = self._solver(side)
            q = np.asarray(seed, dtype=np.float64)
            target = np.asarray(target, dtype=np.float64)
            for _ in range(iterations):
                solver.sync_target_with_joints(q)
                solver.update_target_quat(target[:3], target[3:])
                candidate = np.asarray(solver.solve(), dtype=np.float64)
                if candidate.shape != (getattr(self, "arm_dof", 7),) or not np.isfinite(candidate).all():
                    raise ValueError("g2_ik_invalid_solution")
                delta = float(np.max(np.abs(candidate-q)))
                q = candidate
                if delta <= 1e-7:
                    break
            achieved = np.asarray(solver.compute_fk(q), dtype=np.float64).reshape(4, 4)
            return q.tolist(), pose_vector(achieved)

    def robot_model(self):
        """Public robot-only tree, suitable for the existing geometry artifact."""
        joints = []
        for node in self._xml.findall("joint"):
            origin = node.find("origin")
            xyz = [float(x) for x in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
            rpy = [float(x) for x in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
            matrix = np.eye(4)
            matrix[:3, 3] = xyz
            matrix[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            axis = node.find("axis")
            item = dict(name=node.get("name"), type=node.get("type"),
                        parent=node.find("parent").get("link"), child=node.find("child").get("link"),
                        T_parent_joint=matrix.tolist(),
                        axis=[float(x) for x in (axis.get("xyz", "1 0 0") if axis is not None else "1 0 0").split()])
            limit = node.find("limit")
            if limit is not None:
                item["limits"] = {k: float(v) for k, v in limit.attrib.items()}
            if node.get('name') in self._native_limits:
                lo,hi = self._native_limits[node.get('name')]
                item.setdefault('limits',{}).update(lower=lo,upper=hi)
            mimic = node.find('mimic')
            if mimic is not None:
                item['mimic'] = dict(joint=mimic.get('joint'),
                    multiplier=float(mimic.get('multiplier','1')),offset=float(mimic.get('offset','0')))
            joints.append(item)
        spec = getattr(self, "spec", None)
        if spec is not None:
            # EmbodimentSpec: the model is rooted at spec.urdf_root; joints above it are dropped.
            joints = [joint for joint in joints if joint["name"] not in spec.urdf_above_base]
        # URDF declaration order isn't topological (the chassis children precede
        # their fixed parent). The public FK helper consumes parent-first rows.
        pending, ordered, known = joints, [], {spec.urdf_root if spec is not None else "base_link"}
        while pending:
            ready = [joint for joint in pending if joint["parent"] in known]
            if not ready:
                raise ValueError("g2_robot_model_disconnected_from_base_link")
            for joint in ready:
                ordered.append(joint)
                known.add(joint["child"])
                pending.remove(joint)
        if spec is not None:
            return dict(robot_id=spec.robot_id, base_link=spec.urdf_root, frame_id="base_link", joints=ordered,
                        limitations=["Native robot reference URDF with control limits from the mounted robot USD; the arm IK solver uses a separate vendor reference. No scene geometry or collision guarantees. Camera transforms come from formal sensor calibration."])
        return dict(robot_id="G2_omnipicker", base_link="base_link", frame_id="base_link", joints=ordered,
                    limitations=["Native robot reference URDF with control limits from the mounted robot USD; the arm IK solver uses a separate vendor reference. No scene geometry or collision guarantees. Camera transforms come from formal sensor calibration."])


def _inside(target, limits):
    return len(target) == len(limits) and all(lo <= q <= hi for q, (lo, hi) in zip(target, limits))


def validate_joint_route(command, observation, kinematics):
    """Check the reviewed route without inserting rows or invoking IK."""
    spec = getattr(kinematics, "spec", None)
    chassis = getattr(kinematics, "chassis", None)  # robocoliseum.chassis_control (wbc robot), else None
    if chassis is not None:
        command = require_supported_controls(validate_command(command, spec), chassis=True)
    else:
        command = require_supported_controls(validate_command(command, spec) if spec is not None else validate_command(command))
    if command["left_arm"]["kind"] != "JOINT_ABS":
        raise ValueError("g2_cached_route_requires_joint_targets")
    if chassis is not None and "wheels" in command:
        chassis.check_route(command)
    for left, right in zip(command["left_arm"]["values"], command["right_arm"]["values"]):
        if not _inside(left+right, kinematics.arm_limits):
            raise ValueError("g2_arm_target_out_of_limits")
    for name, state_key, limits in (("waist", "waist_joint_states", kinematics.body_limits),
                                    ("head", "head_joint_states", kinematics.head_limits)):
        if name in command:
            if not observation["states"].get(state_key):
                raise ValueError("g2_"+name+"_proprioception_unavailable")
            if any(not _inside(row, limits) for row in command[name]["values"]):
                raise ValueError("g2_"+name+"_target_out_of_limits")
    return command


def preview(command, observation, kinematics, arguments=None):
    spec = getattr(kinematics, "spec", None)  # EmbodimentSpec: arm_dof joints per arm
    dof = spec.arm_dof if spec is not None else 7
    chassis = getattr(kinematics, "chassis", None)  # robocoliseum.chassis_control (wbc robot), else None
    if chassis is not None:
        command = require_supported_controls(validate_command(command, spec), chassis=True)
    else:
        command = require_supported_controls(validate_command(command, spec) if spec is not None else validate_command(command))
    knobs = options(arguments or {})
    if knobs['max_settle_rows'] and 'wheels' in command:
        raise ValueError('g2_settling_with_relative_base_command_unavailable')
    seed = list(observation["states"]["arm_joint_states"])
    body_seed = {name: list(observation["states"].get(field, []))
                 for name, field in (("waist", "waist_joint_states"), ("head", "head_joint_states"))}
    eef = command["left_arm"]["kind"] == "EEF_ABS"
    if chassis is not None and eef and "wheels" in command:
        # The IK frame (base_link) moves with the base: arm targets and a base move are separate actions.
        raise ValueError("g2_base_move_with_eef_targets_requires_separate_action")
    frame = command["left_arm"]["base_link"]
    transform = frame_transform(observation) if eef and frame == "base_link" else np.eye(4)
    if eef and "waist" in command:
        current = observation["states"].get("waist_joint_states")
        if any(row != current for row in command["waist"]["values"]):
            raise ValueError("g2_eef_with_moving_waist_requires_separate_action")
    for name, state_key, limits in (("waist", "waist_joint_states", kinematics.body_limits),
                                    ("head", "head_joint_states", kinematics.head_limits)):
        if name in command and not observation["states"].get(state_key):
            raise ValueError("g2_" + name + "_proprioception_unavailable")
        if name in command and any(not _inside(row, limits) for row in command[name]["values"]):
            raise ValueError("g2_" + name + "_target_out_of_limits")
    compiled = {key: ({**deepcopy(value), "values": []} if isinstance(value, dict) else [])
                for key, value in command.items()}
    for side in ("left", "right"):
        compiled[side+"_arm"].update(kind="JOINT_ABS", base_link="base_link")
    rows, joint_targets = [], []
    for index in range(len(command["left_arm"]["values"])):
        target, errors = [], {}
        for offset, side in ((0, "left"), (dof, "right")):
            value = command[side+"_arm"]["values"][index]
            if eef:
                local = pose_vector(np.linalg.inv(transform) @ pose_matrix(value))
                candidate, got = kinematics.solve(side, local, seed[offset:offset+dof], knobs["ik_iterations"])
                errors[side] = residual(got, local)
                target.extend(candidate)
            else:
                target.extend(value)
        valid = _inside(target, kinematics.arm_limits)
        valid &= all(error["position_error_m"] <= knobs["position_tolerance_m"]
                     and error["orientation_error_rad"] <= knobs["orientation_tolerance_rad"] for error in errors.values())
        item = dict(index=index, admissible=bool(valid), joint_limits_satisfied=_inside(target, kinematics.arm_limits), residuals=errors)
        rows.append(item)
        joint_targets.append(target)
        if not valid:
            break
        # Each public row is a target; subdividing the joint path is transparent
        # in native_rows and in the returned compiled command.
        largest_change = max(abs(a-b) for a, b in zip(target, seed))
        for name in ("waist", "head"):
            if name in command:
                largest_change = max(largest_change, max(abs(a-b) for a, b in zip(body_seed[name], command[name]["values"][index])))
        count = max(1, math.ceil(largest_change/knobs["max_joint_step_rad"]))
        for step in range(1, count+1):
            q = [a+(b-a)*step/count for a, b in zip(seed, target)]
            compiled["left_arm"]["values"].append(q[:dof])
            compiled["right_arm"]["values"].append(q[dof:])
            for name in ("left_effector", "right_effector"):
                compiled[name].append(deepcopy(command[name][index]))
            for name in ("waist", "head", "wheels"):
                if name in command:
                    # Relative base deltas are per emitted native row; split
                    # rather than repeat the full intended displacement.
                    value = command[name]["values"][index]
                    compiled[name]["values"].append(list(value) if name == "wheels" and chassis is not None else
                        [x/count for x in value] if name == "wheels" else
                        [a+(b-a)*step/count for a, b in zip(body_seed[name], value)])
        item["native_rows"] = count
        seed = target
        for name in body_seed:
            if name in command:
                body_seed[name] = command[name]["values"][index]
    native_rows = len(compiled["left_arm"]["values"])
    accepted = len(rows) == len(command["left_arm"]["values"]) and all(row["admissible"] for row in rows)
    base_move = None
    if chassis is not None and "wheels" in command:
        # Genie 3.6 follows the last wheels row from the chunk start: all rows carry it, padded to the move's rows.
        base_move = chassis.plan(command["wheels"]["values"][-1], native_rows)
        if not base_move["admissible"]:
            accepted = False
        elif accepted:
            compiled = chassis.pad(compiled, base_move["rows"])
            native_rows = len(compiled["left_arm"]["values"])
    if native_rows + knobs['max_settle_rows'] > MAX_HORIZON:
        accepted = False
    if base_move is not None:
        return dict(status="admissible" if accepted else "rejected", rows=rows, joint_targets=joint_targets,
                    command=compiled if accepted else None, native_rows=native_rows,
                    max_native_rows=native_rows+knobs['max_settle_rows'],
                    settling=dict(scope='final_request_target_only',allowed_native_rows=knobs['max_settle_rows'],
                                  gripper_tolerance_rad=knobs['gripper_tolerance_rad']),
                    rejection_reason=base_move["rejection_reason"], base_move=base_move,
                    physical_steps_executed=0, collision_check="not_available", effective_tolerances=knobs,
                    ik_objective=getattr(kinematics, "objective", "injected_kinematic_model"))
    return dict(status="admissible" if accepted else "rejected", rows=rows, joint_targets=joint_targets,
                command=compiled if accepted else None, native_rows=native_rows,
                max_native_rows=native_rows+knobs['max_settle_rows'],
                settling=dict(scope='final_request_target_only',allowed_native_rows=knobs['max_settle_rows'],
                              gripper_tolerance_rad=knobs['gripper_tolerance_rad']),
                rejection_reason="compiled_and_settle_horizon_exceeds_256" if native_rows+knobs['max_settle_rows'] > MAX_HORIZON else None,
                physical_steps_executed=0, collision_check="not_available", effective_tolerances=knobs,
                ik_objective=getattr(kinematics, "objective", "injected_kinematic_model"))
