"""The two legacy G2 profiles as EmbodimentSpecs, built from the existing constants.

Production never consumes these (``active_spec`` is None for both profiles, so the
unchanged code runs); the equivalence tests push them through the generic spec
path and require the legacy output, and derived G2 profiles (wbc, Wuji) start
from them.
"""
from __future__ import annotations

from dataclasses import replace

from ..contract import ROBOT
from ..embodiment import EE_TYPES, NATIVE_ROBOT_CONFIGS, GripperWire, model_note
from ..kinematics import ARM_JOINTS, BODY_JOINTS, HEAD_JOINTS
from ..protocol import ROBOT_TYPES
from .schema import EffectorSpec, EmbodimentSpec

G2_OMNIPICKER = EmbodimentSpec(
    profile="g2_omnipicker", robot_id=ROBOT, display_name="G2 OmniPicker", robot_types=tuple(ROBOT_TYPES),
    ee_type=EE_TYPES["g2_omnipicker"], native_robot_configs=("G2_omnipicker.json", "G2_omnipicker_scoop.json"),
    arm_dof=7, arm_joints={side: tuple(names) for side, names in ARM_JOINTS.items()},
    waist_joints=tuple(BODY_JOINTS), waist_units=("rad",)*len(BODY_JOINTS), head_joints=tuple(HEAD_JOINTS),
    chassis=True, effector=EffectorSpec(kind="jaw", wire_width=1, wire=None),
    ik_urdf="sdk:G2_NO_GRIPPER.urdf", ik_solver_config=None, tool_offset_m=(0., 0., .14845),
    approach_axis=(0., 0., 1.), omnipicker_geometry=True, motion_features=True, crsemb_prefix="g2op_crsemb_",
    note=model_note)

G2_CRSB_90D = replace(
    G2_OMNIPICKER, profile="g2_crsb_90d", display_name="G2 crsB CTEK 90d", ee_type=EE_TYPES["g2_crsb_90d"],
    native_robot_configs=NATIVE_ROBOT_CONFIGS["g2_crsb_90d"],
    effector=EffectorSpec(kind="jaw", wire_width=1, wire=GripperWire(0., -.91)),
    ik_urdf="native", tool_offset_m=(0., 0., .185), omnipicker_geometry=False, crsemb_prefix=None)

SPECS = {spec.profile: spec for spec in (G2_OMNIPICKER, G2_CRSB_90D)}
