"""Genie G1 with the OmniPicker jaw (profile ``g1_omnipicker``; crsemb ``g1_crsemb_*``).

Facts (Genie Sim 3.6 at 083793f, assets-v36 G1 USD read with pxr; no simulator run):

- Genie config ``G1_omnipicker.json`` (``utils/name_utils.py`` ROBOT_CONFIGS['G1_omnipicker']): wire
  ``robot_type`` 'a2d_sim', ``ee_type`` 'zhiyuan_gripper_omnipicker', gripper scale -1 / limit 0.785, so the
  gripper wire is the G2 OmniPicker convention (-0.785 open, 0 closed) and passes through unchanged.
- Wire states: 14 arm joints with the G2 names (idx21..27 left, idx61..67 right), 2 grippers, waist
  ``[idx02_body_joint2, idx01_body_joint1]`` = [pitch rad 0..1.5708, lift m 0..0.55 (prismatic)], head
  ``[idx11_head_joint1, idx12_head_joint2]``; no chassis. Hand cameras 848x480, head 640x400.
- Initial body state (``robot_init_states.py`` G1_DEFAULT_STATES): head [0, 0.4363], waist [0.8727 rad,
  0.42 m]; ``arm_base_link`` hangs off the waist pitch link (``idx10_arm_base_joint``), so it is tilted and
  moves with both waist joints.
- end_pose is the flange (``arm_{l,r}_end_link``); ``gripper_*_center_link`` = flange + (0, 0, 0.14308) m
  (G2 OmniPicker: 0.14845, it has a 5.37 mm spacer). The right centre frame is turned 180 degrees about
  flange z relative to the left one (the jaw line is the same).
- The USD arm limits are +-180 degrees; the binding (``native-control-G1_omnipicker.json``) is generated
  with ``--limits urdf_and_usd`` so the URDF ranges bound JOINT_ABS targets.
- IK: Auriga's ``ik_solver`` path on the native ``G1_omnipicker.urdf`` with ``third_party/robocoliseum/
  g2_goal.yaml`` (active joints idx21..27/idx61..67, targets ``arm_{l,r}_end_link``, base ``arm_base_link``)
  matched the vendor ``G1_NO_GRIPPER.urdf`` + ``g1_solver.yaml`` FK at the initial pose to 0.01 mm and
  round-tripped IK to 0.13 mm (CPU only).

OmniPicker contact geometry, the TCP contract and the motion extensions were calibrated on the G2 (14845
offset, spacer, unmirrored right jaw) and stay unavailable here (``omnipicker_geometry`` and
``motion_features`` False; ``embodiments.validate`` fails closed).

Exception (``robocoliseum.g1_motion_extensions``, default off): ``ik_seeds='multi'`` and ``ik_alternatives``
(``opt_in_motion_switches``) carry no G2 calibration. ``motion_extensions.seed_set`` reads the measured 14 arm
joints, the episode-start joints and ``kinematics.arm_limits`` (here the G1 URDF/binding ranges);
``SeededKinematics`` and ``_alternatives`` call only this robot's ``kinematics.solve`` on 7-joint arms and judge
by those limits and the request's tolerances; ``_variant`` moves the requested pose in its own command frame. The
reference-point offset is used only with ``eef_reference``, which needs ``gripper_center_reference`` or
``pinch_point`` (both unavailable here), so the flange is searched. ``contact_geometry`` stays unavailable.
"""
from __future__ import annotations

from ..kinematics import ARM_JOINTS
from .schema import EffectorSpec, EmbodimentSpec

PROFILE = "g1_omnipicker"
NATIVE_ROBOT_CONFIG = "G1_omnipicker.json"
TOOL_OFFSET_M = 0.14308
WAIST_JOINTS = ("idx02_body_joint2", "idx01_body_joint1")
WAIST_UNITS = ("rad", "m")
HEAD_JOINTS = ("idx11_head_joint1", "idx12_head_joint2")

COMPLIANT_NOTE = (
    "Robot: Genie G1 with the OmniPicker jaw (Genie robot config G1_omnipicker.json). Tool texts and error codes "
    "say 'G2'; they mean this robot. Arms are 7+7 joints with the same names as on G2 (idx21..27 left, idx61..67 "
    "right) and the same gripper scale (-0.785 open, 0 closed). Waist = 2 values in native order: idx02_body_joint2 "
    "pitch in radians (0..1.571) and idx01_body_joint1 lift in metres (0..0.55; a prismatic joint, so that value is "
    "metres, not radians). The waist starts at about 0.873 rad pitch and 0.42 m lift; arm_base_link hangs off the "
    "pitched waist link, so it is tilted and raised relative to base_link and moves with both waist joints. Do not "
    "reuse G2 joint presets or G2 waist values. Head = 2 values in radians (idx11_head_joint1 -1.571..1.571, "
    "idx12_head_joint2 -0.349..0.524). Gripper centre (gripper_*_center_link) = "
    "flange (arm_*_end_link) + [0, 0, 0.14308] m along flange +z (on G2 it is 0.14845). The right gripper-centre "
    "frame is turned 180 degrees about flange z relative to the left one: the jaw closing line is the same, but "
    "asymmetric finger or wrist-camera details are mirrored. No mobile base: there is no wheels control.")


# COMPLIANT_NOTE is the note a robocoliseum.submission_compliance run shows; without compliance the private
# checker_texts module adds which link the task checks use (G1_CHECKER_NOTE).


def __getattr__(name):
    if name == "NOTE":
        from ..checker_texts import G1_CHECKER_NOTE
        return G1_CHECKER_NOTE
    raise AttributeError(name)


def note(rc):
    if getattr(rc, "submission_compliance", False):
        return COMPLIANT_NOTE
    from ..checker_texts import G1_CHECKER_NOTE
    return G1_CHECKER_NOTE


def check_config(rc):
    """robocoliseum checks for the G1 profile (after embodiments.validate's generic ones)."""
    from .....core.config import ConfigError
    if abs(float(rc.gripper_center_offset_m) - TOOL_OFFSET_M) > 1e-9:
        # The stage tool's tool_offset_local_m default and every gripper-centre text use this option.
        raise ConfigError("g1_omnipicker_requires_gripper_center_offset_m_0.14308")


G1_OMNIPICKER = EmbodimentSpec(
    profile=PROFILE, robot_id="G1_omnipicker", display_name="G1 OmniPicker", robot_types=("a2d_sim",),
    ee_type="zhiyuan_gripper_omnipicker", native_robot_configs=(NATIVE_ROBOT_CONFIG,),
    arm_dof=7, arm_joints={side: tuple(names) for side, names in ARM_JOINTS.items()},
    waist_joints=WAIST_JOINTS, waist_units=WAIST_UNITS, head_joints=HEAD_JOINTS, chassis=False,
    effector=EffectorSpec(kind="jaw", wire_width=1, wire=None),
    ik_urdf="native", ik_solver_config=None, urdf_root="base_link", urdf_above_base=(),
    tool_offset_m=(0., 0., TOOL_OFFSET_M), approach_axis=(0., 0., 1.),
    omnipicker_geometry=False, motion_features=False, opt_in_motion_switches=("ik_seeds", "ik_alternatives"),
    crsemb_prefix="g1_crsemb_", crsemb_note_skip=(),
    note=note, check_config=check_config)

SPECS = {G1_OMNIPICKER.profile: G1_OMNIPICKER}
