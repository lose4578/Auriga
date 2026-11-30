"""ARX-One and Agilex (Aloha) dual 6-DOF arms (profiles ``arx``, ``agilex``; crsemb
``arxone_crsemb_*``, ``agilex_crsemb_*``). Branch ``s2-emb-arx_agilex``.

Facts (Genie Sim 3.6.0 checkout 083793f, ``PKG = source/geniesim_benchmark/src/geniesim_benchmark``):

- Wire identity: ``robot_type`` ``arx_sim`` / ``agilex_sim``, ``ee_type`` ``arx_gripper`` /
  ``agilex_gripper`` (``utils/name_utils.py:326-357``, ``benchmark/policy/corobotpolicy.py:102-107``).
- Both robots are dual-arm on the wire even though ``app/robot_cfg/{arx,agilex}.json`` say
  ``"arm": "right"``: ``pi_env.step`` writes every JOINT_ABS reply row to ``cfg["arm_joints"]``, which is
  ``arm_l_joint1..6 + arm_r_joint1..6`` (arx) or ``arm_fl_joint1..6 + arm_fr_joint1..6`` (agilex)
  (``benchmark/envs/pi_env.py:1061-1074``, ``name_utils.py:147-185``), and both USD arms carry position
  drives. The task layouts use the left arm (hang even ids, pour/scrape per instance, the trash pedal).
- State: ``arm_joint_states`` 12 values (left 6, right 6), ``gripper_states`` [left, right],
  waist/head empty, no chassis. ``end_pose`` is FK of ``arm_{l,r}_end_link`` / ``arm_f{l,r}_end_link``
  in ``base_link`` and ``arm_base_link`` (arx: identity transform; agilex: ``arm_base_link`` =
  ``base_link`` - 0.15 m z).
- Gripper: one prismatic finger joint per side (mimic partner), 0 closed .. 0.044 m (arx) / 0.04 m
  (agilex) open; the wire value is ``q * scale`` with scale -3.5/stroke (``label_state_crsb``), and the
  reply is ``clip(v / scale, 0, stroke)`` (``benchmark/utils/infer_post_process.py:63-95``). So the
  wire reads -3.5 open and 0 closed on both robots; ``GripperWire(-3.5, 0)`` maps that linearly onto the
  Auriga convention (-0.785 open, 0 closed). Auriga 0 sends wire 0, the full position error of the
  finger drive, i.e. full grip force.
- IK: IK-SDK ``ARX.urdf`` + ``arx_solver.yaml`` (base ``base_link``, targets ``arm_{l,r}_end_link``) and
  ``Aloha.urdf`` + ``agilex_solver.yaml`` (base ``arm_base_link``, targets ``arm_f{l,r}_end_link``);
  ``ik_solver.Solver`` returns 6-vectors for both (checked with the vendor solver, CPU only).
- Native URDF roots: arx ``base_link``; agilex ``base_footprint`` (``base_joint`` +0.15 z to ``base_link``),
  so the agilex model is re-rooted at ``base_link`` and ``base_joint`` dropped.
- Gripper centre (``gripper_{l,r}_center[_link]``): arx flange + (0.15, 0, 0), fingers approach along
  flange +x and close along flange y; agilex flange + (0, 0, 0.14), approach +z, fingers close along
  flange x (``app/robot_cfg/{arx/arx,agilex/agilex}.urdf``).
- The crsemb task assets (cup tree and cups, keycap puller and fixture, scraper, trash can, jug and
  graduated cylinder) are the ones the ``g2op_crsemb_*`` instances use, and StepOuts are equal, so the
  g2op notes apply unchanged with ``robocoliseum.s2_robot_notes_scope='all'``; ``crsemb_note_skip`` is empty.

Robot ids avoid ``arx-x5``: that id selects the RoboDojo ARX X5 action compilers and contact geometry.
OmniPicker geometry and the motion extensions/reports stay unavailable (``omnipicker_geometry`` and
``motion_features`` False; ``embodiments.validate`` fails closed on those switches).
"""
from __future__ import annotations

from ..embodiment import GripperWire
from .schema import EffectorSpec, EmbodimentSpec

# Native gripper wire values (both robots): -3.5 = fully open (q = stroke), 0 = closed.
WIRE_OPEN = -3.5
WIRE_CLOSED = 0.
# Initial arm joints of every crsemb sub_task (benchmark/config/robot_init_states.py ARX_DEFAULT_STATES /
# AGILEX_DEFAULT_STATES), per arm; documentation and tests only.
INIT_ARM_Q = {
    "arx": (-0.0002, 0.9588, 0.8536, -0.5804, -0.0002, 0.0044),
    "agilex": {"left": (-0.18, 1.35, -0.84, 0., 0., 0.), "right": (0.18, 1.35, -0.84, 0., 0., 0.)},
}
# Season II crsemb task folders (benchmark/config/llm_task/<sub_task>) per profile and skill.
CRSEMB_SKILLS = ("hang_cups_on_cup_tree", "keyboard_keycap_swap", "open_short_trash_can_and_throw_garbage",
                 "pour_50ml_into_graduated_cylinder", "scrape_chicken_bone_into_bin",
                 "write_uppercase_letter_with_pen")
SUB_TASK_SUFFIX = {"arx": "arxone", "agilex": "agilex"}
SHARED_SUB_TASKS = {"open_short_trash_can_and_throw_garbage": "open_short_trash_can_and_throw_garbage_multi_robot"}


def sub_task(profile, skill):
    """llm_task folder of ``<prefix><skill>`` for ``profile`` ('arx' or 'agilex')."""
    if skill not in CRSEMB_SKILLS:
        raise ValueError("arx_agilex_crsemb_skill_unknown:" + str(skill))
    return SHARED_SUB_TASKS.get(skill) or f"{skill}_{SUB_TASK_SUFFIX[profile]}"


def _joints(prefix):
    return {side: tuple(f"arm_{prefix[side]}_joint{i}" for i in range(1, 7)) for side in ("left", "right")}


def _note(name, offset, approach, closing, extra=""):
    def note(rc):
        return (f"This robot is the {name}, not a G2: tool texts that say 'G2' mean this robot, and the warning "
                f"about 'ARX conventions' refers to a different ARX X5 arm, so use these values. It has two 6-DOF "
                f"arms and both are driven; tasks may need either arm or both. JOINT_ABS rows and stage q_rad have "
                f"6 values per arm (joint names in robot_information embodiment.arm_joint_names); EEF_ABS rows stay "
                f"a 7-value flange pose (xyz + quaternion xyzw). A 6-DOF wrist cannot reach every orientation: if "
                f"IK rejects a pose, keep the position and change the orientation about the approach axis, or "
                f"tilt the approach slightly. The gripper uses the same scale as every tool here (-0.785 fully "
                f"open, 0 closed; the adapter maps it to the native -3.5..0); commanding 0 gives the full grip "
                f"force, and a jaw stopped on an object reads between the two. Gripper centre = flange + "
                f"{list(offset)} m in flange axes: the fingers point along flange {approach} and close along "
                f"flange {closing}. There is no waist, head or mobile-base control.{extra}")
    return note


def _check(rc):
    from .....core.config import ConfigError
    # The gripper_wire_* options calibrate the CTEK 90d jaw; this wire is fixed by the spec.
    if (float(rc.gripper_wire_open_rad), float(rc.gripper_wire_closed_rad)) != (0., -.91):
        raise ConfigError("gripper_wire_options_are_g2_crsb_90d_only")


def _spec(profile, *, robot_id, display_name, robot_type, ee_type, native, prefix, joint_prefix, ik_urdf, ik_solver,
          urdf_above_base, offset, approach, approach_text, closing_text, extra=""):
    return EmbodimentSpec(
        profile=profile, robot_id=robot_id, display_name=display_name, robot_types=(robot_type,), ee_type=ee_type,
        native_robot_configs=(native,), arm_dof=6, arm_joints=_joints(joint_prefix),
        effector=EffectorSpec(kind="jaw", wire_width=1, wire=GripperWire(WIRE_OPEN, WIRE_CLOSED)),
        ik_urdf=ik_urdf, ik_solver_config=ik_solver, urdf_root="base_link", urdf_above_base=urdf_above_base,
        tool_offset_m=offset, approach_axis=approach, omnipicker_geometry=False, motion_features=False,
        crsemb_prefix=prefix, crsemb_note_skip=(),
        note=_note(display_name, offset, approach_text, closing_text, extra), check_config=_check)


ARX = _spec("arx", robot_id="ARX_one", display_name="ARX-One dual-arm robot", robot_type="arx_sim",
            ee_type="arx_gripper", native="arx.json", prefix="arxone_crsemb_",
            joint_prefix={"left": "l", "right": "r"}, ik_urdf="sdk:ARX.urdf", ik_solver="sdk:arx_solver.yaml",
            urdf_above_base=(), offset=(.15, 0., 0.), approach=(1., 0., 0.), approach_text="+x", closing_text="y",
            extra=" The base stands on a pedestal (base_link about 0.95 m above the floor); base_link and "
                  "arm_base_link are the same frame here.")
AGILEX = _spec("agilex", robot_id="Agilex_aloha", display_name="Agilex (Aloha) dual-arm robot",
               robot_type="agilex_sim", ee_type="agilex_gripper", native="agilex.json", prefix="agilex_crsemb_",
               joint_prefix={"left": "fl", "right": "fr"}, ik_urdf="sdk:Aloha.urdf",
               ik_solver="sdk:agilex_solver.yaml", urdf_above_base=("base_joint",), offset=(0., 0., .14),
               approach=(0., 0., 1.), approach_text="+z", closing_text="x",
               extra=" The front arms are the driven ones; the two rear arms never move. The mobile base stands "
                     "on the floor and is not commanded.")

SPECS = {spec.profile: spec for spec in (ARX, AGILEX)}
