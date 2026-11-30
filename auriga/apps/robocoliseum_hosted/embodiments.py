"""Hosted embodiment table: one Auriga ``robocoliseum`` overlay per simulator robot configuration.

The overlays are the ones the Season II local runs used (the per-robot entries
``embodiments.d/<name>.json`` of the operator-side RC2 launcher, which is not part of this repository),
copied here so the hosted mode renders the same per-robot configuration from one
base config. Semantics are those of that launcher:

1. the base config's ``robocoliseum`` section (the experiment switches);
2. the G2 OmniPicker deployment defaults below where the base config sets none
   (``control_binding``, ``ik_solver_config``, ``ik_sdk``);
3. the entry's ``rc`` overlay, whose strings may name ``{dev}`` (this Auriga checkout),
   ``{pkg}`` (the Genie package directory under the native root) and ``{sdk}`` (the
   effective ``ik_sdk``);
4. the base keys named in ``keep_overrides`` are re-applied.

``runtime`` is the simulator behind the socket (``robocoliseum.native_runtime``),
``arm_dof``/``effector_width`` size the relay's own hold rows (values per side), and
``task_prefixes`` are the Genie preset-name prefixes whose ``sub_task_name`` (or native
``task_name``) may name this robot's task. None of this is model input.
"""
from __future__ import annotations

from copy import deepcopy

# Applied before an overlay when the base config leaves the key unset (rc2_smoke.py sets them for every lane).
DEFAULTS = {
    "control_binding": "{dev}/third_party/robocoliseum/native-control-G2_omnipicker.json",
    "ik_solver_config": "{dev}/third_party/robocoliseum/g2_goal.yaml",
    "ik_sdk": "{pkg}/utils/IK-SDK",
}

# OmniPicker-only geometry and the G2 motion extensions/reports, forced off on the other arms.
_NO_G2_MOTION = {
    "contact_geometry": "off", "tcp_contract": False, "gripper_center_reference": False, "ik_seeds": "single",
    "ik_alternatives": False, "cartesian_line_path": False, "pinch_point": False, "insert_primitive": False,
    "gripper_until_still": False, "grasp_settle_rows": 0, "grasp_outcome_receipts": False,
    "motion_risk_report": False, "ik_jaw_symmetry": "off", "jaw_axis_report": False,
    "blocked_contact_receipts": False,
}
_CTEK = {
    "embodiment_profile": "g2_crsb_90d", "ik_urdf": "{pkg}/app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf",
    "gripper_center_offset_m": 0.185, "contact_geometry": "off", "tcp_contract": False,
    "gripper_center_reference": False,
}
_CTEK_KEEP = ["gripper_wire_open_rad", "gripper_wire_closed_rad", "contact_geometry"]
_WBC_KEEP = _CTEK_KEEP + ["chassis_engage_hold", "chassis_speed_mps", "chassis_accel_mps2", "chassis_yaw_rate_rps",
                          "chassis_yaw_accel_rps2", "chassis_margin_s"]
_WUJI = {
    "embodiment_profile": "g2_crsb_wuji", "native_robot_config": "G2_crsB_wuji.json",
    "control_binding": "{dev}/third_party/robocoliseum/native-control-G2_crsB_wuji.json",
    "ik_urdf": "{pkg}/app/robot_cfg/G2_crsB_wuji/G2_crsB_wuji.urdf", **_NO_G2_MOTION,
    "s2_robot_notes_scope": "all", "hand_synergy_preset": "power",
}
_WUJI_KEEP = ["s2_robot_notes_scope", "hand_synergy_preset", "hand_grasp_q"]
_WUJI_ARMS = "{dev}/third_party/robocoliseum/native-control-G2_crsB_wuji-arms.json"


def _entry(rc, keep, runtime, prefixes, arm_dof=7, effector_width=1):
    return {"rc": rc, "keep_overrides": keep, "runtime": runtime, "task_prefixes": prefixes,
            "arm_dof": arm_dof, "effector_width": effector_width}


EMBODIMENTS = {
    # Genie G2_omnipicker / G2_crsB_omnipicker (g2a_sim + zhiyuan_gripper_omnipicker): the base config unchanged.
    "g2_omnipicker": _entry({}, [], "isaac", ("g2op_",)),
    # G2_crsB_90d finemanip (g2a_sim + zhiyuan_gripper_ctek90d).
    "g2_crsb_90d": _entry({**_CTEK, "native_robot_config": "G2_crsB_90d.json",
                           "control_binding": "{dev}/third_party/robocoliseum/native-control-G2_crsB_90d.json"},
                          _CTEK_KEEP, "isaac", ("g2crsb90d_finemanip_", "g2crsb90d_sandbox_")),
    # G2_crsB_90d_wbc, arms only (no wheels are ever sent); chosen only by --wbc-embodiment g2_crsb_90d_wbc.
    # The model is told base motion is unavailable and stages that need the base cannot pass: as the earlier
    # default, the model never called robot_base_move under it.
    "g2_crsb_90d_wbc": _entry({**_CTEK, "native_robot_config": "G2_crsB_90d_wbc.json",
                               "control_binding": "{dev}/third_party/robocoliseum/native-control-G2_crsB_90d_wbc.json",
                               "chunk_dispatch": True, "forward_segments": True, "s2_robot_notes_scope": "all"},
                              _WBC_KEEP, "isaac", ("g2crsb90d_wbc_",)),
    # G2_crsB_90d_wbc with base control (robot_base_move, POSE_DELTA wheels): the hosted default, as every local
    # wbc run (runner) and calibration used.
    "g2_crsb_90d_wbc_chassis": _entry({**_CTEK, "native_robot_config": "G2_crsB_90d_wbc.json",
                                       "control_binding": "{dev}/third_party/robocoliseum/native-control-G2_crsB_90d_wbc.json",
                                       "chunk_dispatch": True, "forward_segments": True, "s2_robot_notes_scope": "all",
                                       "chassis_control": True, "chassis_engage_hold": True},
                                      _WBC_KEEP, "isaac", ("g2crsb90d_wbc_",)),
    # G1_omnipicker (a2d_sim + zhiyuan_gripper_omnipicker).
    "g1_omnipicker": _entry({"embodiment_profile": "g1_omnipicker", "native_robot_config": "G1_omnipicker.json",
                             "control_binding": "{dev}/third_party/robocoliseum/native-control-G1_omnipicker.json",
                             "ik_urdf": "{pkg}/app/robot_cfg/G1_omnipicker/G1_omnipicker.urdf",
                             "gripper_center_offset_m": 0.14308, **_NO_G2_MOTION, "s2_robot_notes_scope": "all"},
                            ["s2_robot_notes_scope"], "isaac", ("g1_", "g1op_")),
    # ARX-One (arx_sim + arx_gripper) and Agilex Aloha (agilex_sim + agilex_gripper): dual 6-DOF arms.
    "arx": _entry({"embodiment_profile": "arx", "native_robot_config": "arx.json",
                   "control_binding": "{dev}/third_party/robocoliseum/native-control-arx.json",
                   "ik_urdf": "{sdk}/ARX.urdf", "ik_solver_config": "{sdk}/arx_solver.yaml", **_NO_G2_MOTION,
                   "s2_robot_notes_scope": "all"}, ["s2_robot_notes_scope"], "isaac", ("arxone_",), arm_dof=6),
    "agilex": _entry({"embodiment_profile": "agilex", "native_robot_config": "agilex.json",
                      "control_binding": "{dev}/third_party/robocoliseum/native-control-agilex.json",
                      "ik_urdf": "{sdk}/Aloha.urdf", "ik_solver_config": "{sdk}/agilex_solver.yaml", **_NO_G2_MOTION,
                      "s2_robot_notes_scope": "all"}, ["s2_robot_notes_scope"], "isaac", ("agilex_",), arm_dof=6),
    # G2_crsB_wuji (g2a_sim + wuji): the Isaac table tasks and the three native runtimes.
    "g2_crsb_wuji": _entry({**_WUJI, "native_runtime": "isaac"}, _WUJI_KEEP, "isaac",
                           ("g2crsbwuji_dexmanip_",), effector_width=20),
    "g2_crsb_wuji_libuipc": _entry({**_WUJI, "native_runtime": "libuipc", "native_episode_rows": 2400,
                                    "keepalive_hold_s": 100.0, "chunk_dispatch": True, "startup_timeout_s": 1800.0},
                                   _WUJI_KEEP, "libuipc", ("g2crsbwuji_dexmanip_",), effector_width=20),
    "g2_crsb_wuji_newton": _entry({**_WUJI, "control_binding": _WUJI_ARMS, "native_runtime": "newton",
                                   "native_episode_rows": 600, "keepalive_hold_s": 110.0, "chunk_dispatch": True,
                                   "startup_timeout_s": 1800.0},
                                  _WUJI_KEEP, "newton", ("g2crsbwuji_dexmanip_",), effector_width=20),
    "g2_crsb_wuji_mujoco": _entry({**_WUJI, "control_binding": _WUJI_ARMS, "native_runtime": "mujoco",
                                   "native_episode_rows": 900, "keepalive_hold_s": 45.0, "chunk_dispatch": True},
                                  _WUJI_KEEP, "mujoco", ("g2crsbwuji_dexmanip_",), effector_width=20),
}
WBC_EMBODIMENTS = ("g2_crsb_90d_wbc", "g2_crsb_90d_wbc_chassis")
DEFAULT_WBC_EMBODIMENT = "g2_crsb_90d_wbc_chassis"
WUJI_BY_RUNTIME = {"isaac": "g2_crsb_wuji", "libuipc": "g2_crsb_wuji_libuipc",
                   "newton": "g2_crsb_wuji_newton", "mujoco": "g2_crsb_wuji_mujoco"}


def entry(name):
    """A deep copy of one table entry; KeyError for an unknown name."""
    return deepcopy(EMBODIMENTS[name])


def fill(value, *, dev, pkg, sdk):
    return value.format(dev=dev, pkg=pkg, sdk=sdk) if isinstance(value, str) else value


def overlay_rc(base_rc, explicit_rc, name, *, dev, pkg):
    """The ``robocoliseum`` section of one embodiment (steps 2-4 of the module doc).

    ``base_rc`` is the resolved base section, ``explicit_rc`` the keys the base file set
    (only those are re-applied by ``keep_overrides``)."""
    found = entry(name)
    rc = dict(base_rc)
    for key, value in DEFAULTS.items():
        if not rc.get(key):
            rc[key] = fill(value, dev=dev, pkg=pkg, sdk="")
    sdk = rc["ik_sdk"]
    rc.update({key: fill(value, dev=dev, pkg=pkg, sdk=sdk) for key, value in found["rc"].items()})
    rc.update({key: explicit_rc[key] for key in found["keep_overrides"] if key in explicit_rc})
    return rc
