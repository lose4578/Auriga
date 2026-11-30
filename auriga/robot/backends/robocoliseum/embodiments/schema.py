"""Season II embodiment profile schema (``robocoliseum.embodiment_profile``).

An :class:`EmbodimentSpec` states everything the RoboColiseum consumers need to
know about one Genie 3.6 robot: wire identity (``robot_type``/``ee_type``), arm
size and joint names, waist/head/chassis presence, the end-effector wire mapping,
IK model files, the default tool offset and the model-visible note.

The two legacy profiles (``g2_omnipicker``, ``g2_crsb_90d``) never reach a
consumer through a spec: :func:`..embodiments.active_spec` returns None for them
and every consumer then runs its unchanged code. Their specs (``g2.py``) exist
for the equivalence tests and as the base for derived G2 profiles.

The module is named ``schema`` (not ``spec``) so that importing it never replaces the
package function :func:`..embodiments.spec`.

This module is not part of ``actor_source.SOURCE_FILES``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

EFFECTOR_KINDS = ("jaw", "hand_synergy")
WAIST_UNITS = ("rad", "m")
END_POSE_POLICIES = ("required", "local_fk")
# Motion-extension switches a spec may list in opt_in_motion_switches: they read only the robot's own IK solver,
# joint limits, measured joints and FK (motion_extensions.seed_set, SeededKinematics, _alternatives, _variant).
OPT_IN_MOTION_SWITCHES = ("ik_seeds", "ik_alternatives")


@dataclass(frozen=True)
class EffectorSpec:
    """End effector on the wire.

    ``wire_width`` is the number of values per side in ``gripper_states`` and in each
    ``left_effector``/``right_effector`` reply row. ``wire`` None passes one value per
    side through unchanged; otherwise it has ``width``, ``states(values) -> [left, right]``
    (Auriga gripper radians), ``reply(result) -> result`` (rows in native units) and
    ``describe()``. Policy-side effector rows are always ``[[rad]]`` per side in Auriga
    gripper radians (-0.785 open, 0 closed); mapping happens only at the wire.
    """
    kind: str
    wire_width: int
    wire: object | None

    def __post_init__(self):
        if self.kind not in EFFECTOR_KINDS:
            raise ValueError("embodiment_effector_kind_unknown")
        if type(self.wire_width) is not int or self.wire_width < 1:
            raise ValueError("embodiment_effector_wire_width_invalid")
        if self.wire is None and self.wire_width != 1:
            raise ValueError("embodiment_effector_passthrough_requires_width_1")
        if self.wire is not None and getattr(self.wire, "width", None) != self.wire_width:
            raise ValueError("embodiment_effector_wire_width_mismatch")


def _no_note(rc):
    return None


def _no_check(rc):
    return None


@dataclass(frozen=True, kw_only=True)
class EmbodimentSpec:
    profile: str
    robot_id: str                    # capabilities.robot_model_id, robot_model()['robot_id']
    display_name: str
    robot_types: tuple               # accepted params.robot_type values
    ee_type: str                     # params.ee_type Genie must name when it sends one
    native_robot_configs: tuple      # allowed robocoliseum.native_robot_config basenames
    arm_dof: int                     # joints per arm (7 or 6)
    arm_joints: dict                 # {'left': (...), 'right': (...)} native names in wire order
    waist_joints: tuple = ()         # native order of waist_joint_states; () when absent
    waist_units: tuple = ()          # per waist joint: 'rad' | 'm'
    head_joints: tuple = ()
    chassis: bool = False            # the wire may carry chassis_states (control stays unavailable)
    cameras: tuple = ("head", "hand_left", "hand_right")
    effector: EffectorSpec
    ik_urdf: str                     # 'sdk:<file>' (IK-SDK dir) | 'native' (robot_cfg URDF of the native config)
    ik_solver_config: str | None = None  # 'sdk:<file>' | None (robocoliseum.ik_solver_config or sdk g2_solver.yaml)
    urdf_root: str = "base_link"     # robot_model() root link
    urdf_above_base: tuple = ()      # joints above urdf_root dropped from robot_model()
    tool_offset_m: tuple             # flange -> grasp centre, flange axes, metres
    approach_axis: tuple             # flange axis the jaw/fingers point along
    omnipicker_geometry: bool = False  # contact_geometry='registered', tcp_contract, gripper_center_reference allowed
    motion_features: bool = False    # motion extensions, motion-report switches, insert_primitive,
                                     # gripper_until_still, ik_jaw_symmetry, pinch_point allowed
    opt_in_motion_switches: tuple = ()  # with motion_features False: motion-extension switches allowed only when the
                                        # profile's opt-in option is on (G1: robocoliseum.g1_motion_extensions)
    crsemb_prefix: str | None = None  # Genie task prefix of this robot's crsemb tasks
    crsemb_note_skip: tuple = ()     # '<kind>:<skill>' or '<kind>:*' notes not mapped (see embodiments.notes_task)
    end_pose_policy: str = "required"  # 'required': base_link end_pose must be sent; B4 adds 'local_fk'
    note: Callable = field(default=_no_note)        # rc -> robot_information note or None
    check_config: Callable = field(default=_no_check)  # rc -> None; raises ConfigError

    def __post_init__(self):
        if type(self.arm_dof) is not int or not 1 <= self.arm_dof <= 7:
            raise ValueError("embodiment_arm_dof_invalid")
        if set(self.arm_joints) != {"left", "right"} or any(
                len(self.arm_joints[side]) != self.arm_dof for side in ("left", "right")):
            raise ValueError("embodiment_arm_joints_mismatch")
        if len(self.waist_units) != len(self.waist_joints) or set(self.waist_units) - set(WAIST_UNITS):
            raise ValueError("embodiment_waist_units_mismatch")
        if not self.robot_types or not self.native_robot_configs:
            raise ValueError("embodiment_identity_required")
        if not (self.ik_urdf == "native" or self.ik_urdf.startswith("sdk:")):
            raise ValueError("embodiment_ik_urdf_reference_invalid")
        if self.ik_solver_config is not None and not self.ik_solver_config.startswith("sdk:"):
            raise ValueError("embodiment_ik_solver_reference_invalid")
        if len(self.tool_offset_m) != 3 or len(self.approach_axis) != 3:
            raise ValueError("embodiment_tool_geometry_invalid")
        if self.end_pose_policy not in END_POSE_POLICIES:
            raise ValueError("embodiment_end_pose_policy_unknown")
        if self.motion_features and self.opt_in_motion_switches:
            raise ValueError("embodiment_opt_in_motion_switches_need_motion_features_off")
        if not set(self.opt_in_motion_switches) <= set(OPT_IN_MOTION_SWITCHES):
            raise ValueError("embodiment_opt_in_motion_switch_unsupported")
        for entry in self.crsemb_note_skip:
            if not isinstance(entry, str) or entry.count(":") != 1:
                raise ValueError("embodiment_crsemb_note_skip_invalid")

    @property
    def arm_joint_names(self):
        return list(self.arm_joints["left"]) + list(self.arm_joints["right"])
