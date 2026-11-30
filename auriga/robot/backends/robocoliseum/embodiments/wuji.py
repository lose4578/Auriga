"""G2 crsB with Wuji 20-joint hands (profile ``g2_crsb_wuji``; dexmanip ``g2crsbwuji_dexmanip_*``).

Genie 3.6 (083793f) facts this module relies on:

- Every Wuji request names ``robot_type='g2a_sim'`` and ``ee_type='wuji'``
  (``utils/name_utils.py:291-308``). Arms are the G2 7+7 joints, waist 5, head 3.
- ``gripper_states`` carries 40 native hand radians, left 20 then right 20, each hand in
  the order thumb, index, middle, ring, pinky and joint1..4 within a finger
  (``name_utils.py:128-135``). Values pass through unscaled in both directions
  (``infer_post_process.py:75, 98``); replies carry ``left_effector``/``right_effector``
  rows of 20 values.
- The checkers' ``left_gripper``/``right_gripper`` are ``hand_{l,r}_index_link4``
  (``plugins/ader/action/common_actions.py:302-303``): the index fingertip must touch.
- Joint limits below are ``app/robot_cfg/G2_crsB_wuji/G2_crsB_wuji.urdf`` (both hands equal).

Auriga keeps one scalar per hand in its usual gripper convention (-0.785 open, 0 closed).
:class:`HandSynergyWire` maps it at the wire to a 20-joint synergy
``open + s*(grasp - open)`` with ``s = 1 + g/0.785`` and projects the measured 20 joints
back to ``g`` by least squares onto ``grasp - open``. The presets are offline URDF
forward-kinematics poses (no live grip-force calibration):

- ``power``: four fingers wrap toward the palm (flange +y on the left hand, -y on the right)
  with the thumb closing across; fingertip pads end near flange [0, +-0.065, 0.107].
- ``pinch``: thumb and index pads meet near flange [0.01, +-0.087, 0.143]; other fingers
  slightly curled.
- ``ring``: thumb and index curled as for scissor handles; experimental.

Native runtimes (``robocoliseum.native_runtime``; the default ``isaac`` is the CoRobot
Isaac client used by the five table tasks):

- ``newton`` (wok_flip): requests carry ``end_pose: null`` (``newton/runner.py:118-130``),
  so the base_link and arm_base_link flange poses are computed locally from the native
  URDF (end_pose_policy 'local_fk'); waist/head may only repeat the scene-initial hold, so
  they are not commandable here; a result ``{episode_done: true}`` without actions ends
  the episode (``newton/corobot.py:204-208``).
- ``mujoco`` (Rubik): nonempty head/waist/wheels are rejected
  (``backends/mujoco/rubik/policy.py:89``); a terminal-only reply is accepted.
- ``libuipc`` (fold_cloth, cloth_hanger, drawstring_bag): arms are required in every reply,
  so a terminal-only reply is refused (``libuipc/adapter.py:72-130``); finalization sends
  one hold chunk covering the remaining ``native_episode_rows`` instead.
- None of them sends ``episode_done=true`` to the policy: the episode ends when the native
  process closes the connection (max_steps, stop_on_success or a failure), and the bridge
  treats that clean close as the episode end.

The registry calls :func:`bind` for every active spec, so the synergy preset and the
runtime rules follow the configuration. This module is not part of
``actor_source.SOURCE_FILES``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from ..contract import GRIPPER_MIN_RAD
from ..kinematics import ARM_JOINTS, BODY_JOINTS, HEAD_JOINTS
from .schema import EffectorSpec, EmbodimentSpec

PROFILE = "g2_crsb_wuji"
ROBOT_ID = "G2_crsB_wuji"
NATIVE_ROBOT_CONFIG = "G2_crsB_wuji.json"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
HAND_WIDTH = 20
RUNTIMES = ("isaac", "libuipc", "newton", "mujoco")
NATIVE_RUNTIMES = RUNTIMES[1:]
PRESETS_AVAILABLE = ("power", "pinch", "ring")
# Wall-clock reply limit of each native runtime (seconds): libuipc infer_timeout, newton
# inference_timeout_s, Rubik inference_timeout_seconds (g2crsbwuji_dexmanip_*.yaml).
REPLY_TIMEOUT_S = {"libuipc": 120., "newton": 660., "mujoco": 60.}
KEEPALIVE_MARGIN_S = 5.


def hand_joint_names(side):
    """Native names of one hand (side 'l' or 'r') in gripper_states order."""
    return [f"hand_{side}_{finger}_joint{index}" for finger in FINGERS for index in range(1, 5)]


_THUMB_LIMITS = ((.0475, 1.6033), (-.1387, .9324), (-.4642, 1.5623), (-.4699, 1.5568))
_FINGER_LIMITS = {
    "index": ((-.1585, 1.5604), (-.37, .37), (-.4777, 1.5485), (-.4683, 1.5753)),
    "middle": ((-.1644, 1.5516), (-.37, .37), (-.4739, 1.5512), (-.4684, 1.5745)),
    "ring": ((-.1554, 1.5585), (-.37, .37), (-.4765, 1.5487), (-.4777, 1.5634)),
    "pinky": ((-.1626, 1.5585), (-.37, .37), (-.4768, 1.549), (-.4683, 1.5735)),
}
# URDF limits of one hand (lower, upper) in gripper_states order; both hands are equal.
HAND_LIMITS = _THUMB_LIMITS + tuple(limit for finger in FINGERS[1:] for limit in _FINGER_LIMITS[finger])

# Open hand: the URDF zero pose with the thumb opposition joint at its lower limit
# (the robot_cfg default and the per-task init_hand are within a few hundredths of it).
OPEN_HAND = (.0475, 0., 0., 0.) + (0., 0., 0., 0.)*4
# Closed synergy targets per preset (one hand, gripper_states order). Abduction (joint2 of the
# four fingers) stays 0, so the same vector serves both hands (the hands are mirror images).
PRESETS = {
    "power": (1.2, .5, .6, .5) + (1.2, 0., 1.0, .8)*4,
    "pinch": (1.311, 0., .339, .079) + (1.196, 0., .348, .4) + (.15, 0., .15, .15)*3,
    "ring": (1.3, 0., .8, .6) + (1.2, 0., .9, .8) + (.15, 0., .15, .15)*3,
}


def _inside_limits(values, tolerance=1e-9):
    return all(lo - tolerance <= value <= hi + tolerance for value, (lo, hi) in zip(values, HAND_LIMITS))


@dataclass(frozen=True)
class HandSynergyWire:
    """Auriga gripper radians <-> 20 native Wuji hand joints along one synergy per hand.

    ``open_q``/``grasp_q`` are 40 values (left 20, right 20). Auriga -0.785 is ``open_q``
    and 0 is ``grasp_q``; a measured hand reads as its least-squares closure along
    ``grasp_q - open_q`` (clamped), so a hand stopped on an object reads between the two.
    """
    open_q: tuple
    grasp_q: tuple
    preset: str = "power"
    width = HAND_WIDTH  # native values per side (EffectorSpec.wire_width)

    def __post_init__(self):
        for name in ("open_q", "grasp_q"):
            values = getattr(self, name)
            if len(values) != 2*HAND_WIDTH or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in values):
                raise ValueError("wuji_hand_synergy_requires_40_finite_values")
            if not all(_inside_limits(values[i*HAND_WIDTH:(i+1)*HAND_WIDTH]) for i in (0, 1)):
                raise ValueError("wuji_hand_synergy_outside_urdf_limits")
        for side in (0, 1):
            if self._norm2(side) < 1e-6:
                raise ValueError("wuji_hand_synergy_open_equals_grasp")

    @classmethod
    def from_preset(cls, preset="power", grasp_q=None):
        if grasp_q is None:
            if preset not in PRESETS:
                raise ValueError("wuji_hand_synergy_preset_unknown:" + str(preset))
            grasp_q = PRESETS[preset]*2
        return cls(open_q=tuple(float(x) for x in OPEN_HAND*2), grasp_q=tuple(float(x) for x in grasp_q), preset=preset)

    def _side(self, values, side):
        return values[side*HAND_WIDTH:(side+1)*HAND_WIDTH]

    def _norm2(self, side):
        return sum((g - o)**2 for o, g in zip(self._side(self.open_q, side), self._side(self.grasp_q, side)))

    def closure(self, side, hand):
        """Least-squares closure fraction s in [0, 1] of 20 measured joints of one hand (0 left, 1 right)."""
        opened, grasp = self._side(self.open_q, side), self._side(self.grasp_q, side)
        dot = sum((float(m) - o)*(g - o) for m, o, g in zip(hand, opened, grasp))
        return min(1., max(0., dot / self._norm2(side)))

    def to_internal(self, side, hand):
        """20 native joints of one hand -> Auriga radians (-0.785 open, 0 closed)."""
        return GRIPPER_MIN_RAD * (1. - self.closure(side, hand))

    def to_wire(self, side, internal):
        """Auriga radians -> 20 native joint targets of one hand (0 left, 1 right)."""
        fraction = min(1., max(0., 1. - float(internal) / GRIPPER_MIN_RAD))
        return [o + fraction*(g - o) for o, g in zip(self._side(self.open_q, side), self._side(self.grasp_q, side))]

    def residual(self, side, hand):
        """Largest per-joint distance (rad) of a measured hand from its projection on the synergy."""
        target = self.to_wire(side, self.to_internal(side, hand))
        return max(abs(float(m) - t) for m, t in zip(hand, target))

    def states(self, values):
        """Native 40-value gripper_states -> [left, right] Auriga radians (EffectorSpec wire interface)."""
        return [self.to_internal(side, self._side(values, side)) for side in (0, 1)]

    def reply(self, reply):
        """A reply dict with each effector row mapped to 20 native joints; other keys unchanged."""
        mapped = dict(reply)
        for side, key in enumerate(("left_effector", "right_effector")):
            if key in mapped:
                mapped[key] = [self.to_wire(side, row[0]) for row in mapped[key]]
        return mapped

    def describe(self):
        return dict(mapping="hand_synergy", preset=self.preset, values_per_hand=HAND_WIDTH,
                    joint_order=hand_joint_names("l") + hand_joint_names("r"),
                    open_q=list(self.open_q), grasp_q=list(self.grasp_q),
                    auriga_open_rad=GRIPPER_MIN_RAD, auriga_closed_rad=0.,
                    measured_reading="least-squares closure along grasp_q - open_q, clamped")


@dataclass(frozen=True, kw_only=True)
class WujiSpec(EmbodimentSpec):
    """EmbodimentSpec plus the native runtime this configuration drives."""
    native_runtime: str = "isaac"
    # Request state fields Genie sends that this configuration observes but never commands;
    # the payload drops them instead of refusing them (formal_payload).
    observed_only_states: tuple = ()


def _parse_grasp_q(rc):
    text = getattr(rc, "hand_grasp_q", None)
    if text is None:
        return None
    from .....core.config import ConfigError
    try:
        values = json.loads(text)
    except ValueError as error:
        raise ConfigError("hand_grasp_q_not_json") from error
    if (not isinstance(values, list) or len(values) != 2*HAND_WIDTH
            or not all(type(x) in (int, float) and math.isfinite(x) for x in values)):
        raise ConfigError("hand_grasp_q_requires_40_numbers")
    return tuple(float(x) for x in values)


def wire_for(rc):
    """The HandSynergyWire of a configuration (robocoliseum.hand_synergy_preset / hand_grasp_q)."""
    grasp = _parse_grasp_q(rc)
    preset = getattr(rc, "hand_synergy_preset", "power")
    wire = HandSynergyWire.from_preset(preset, grasp)
    return wire if grasp is None else replace(wire, preset="custom")


def runtime_of(rc):
    return getattr(rc, "native_runtime", "isaac") or "isaac"


def bind(found, rc):
    """The spec for this configuration: synergy wire, runtime, commandable body groups, end-pose policy."""
    runtime = runtime_of(rc)
    changes = dict(effector=replace(found.effector, wire=wire_for(rc)), native_runtime=runtime)
    if runtime in ("newton", "mujoco"):
        # Newton accepts waist/head only at their initial hold and Rubik rejects them: not commandable.
        changes.update(waist_joints=(), waist_units=(), head_joints=(),
                       observed_only_states=("waist_joint_states", "head_joint_states"))
    if runtime == "newton":
        changes["end_pose_policy"] = "local_fk"
    return replace(found, **changes)


# --- local forward kinematics (Newton sends end_pose: null) -------------------------------------------

def _rpy(roll, pitch, yaw):
    import numpy as np
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
                              math.cos(yaw), math.sin(yaw))
    return np.array([[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
                     [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
                     [-sp, cp*sr, cp*cr]])


def _axis_angle(axis, angle):
    import numpy as np
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle)*k + (1 - math.cos(angle))*k @ k


def _quaternion_xyzw(matrix):
    """Unit xyzw quaternion of a rotation matrix (Shepperd), w >= 0."""
    m = matrix
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = math.sqrt(trace + 1.) * 2
        q = [(m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, .25*s]
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1. + m[0][0] - m[1][1] - m[2][2]) * 2
        q = [.25*s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s]
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1. + m[1][1] - m[0][0] - m[2][2]) * 2
        q = [(m[0][1] + m[1][0]) / s, .25*s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s]
    else:
        s = math.sqrt(1. + m[2][2] - m[0][0] - m[1][1]) * 2
        q = [(m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, .25*s, (m[1][0] - m[0][1]) / s]
    norm = math.sqrt(sum(x*x for x in q))
    q = [x / norm for x in q]
    return [-x for x in q] if q[3] < 0 else q


class UrdfChainFK:
    """Forward kinematics of the native G2 crsB Wuji URDF from base_link to both flanges.

    ``end_pose(states)`` returns the formal ``end_pose`` dict (``base_link`` and
    ``arm_base_link`` frames, ``left_arm``/``right_arm`` flange ``arm_{l,r}_end_link`` poses,
    xyzw quaternions) from the native waist (5, idx01..idx05) and arm (14) joint states.
    """
    ROOT, ARM_BASE = "base_link", "arm_base_link"
    FLANGES = {"left_arm": "arm_l_end_link", "right_arm": "arm_r_end_link"}

    def __init__(self, urdf_path):
        import numpy as np
        self._np = np
        self.urdf_path = Path(urdf_path)
        root = ET.parse(self.urdf_path).getroot()
        self._joints = {}
        for node in root.findall("joint"):
            origin, axis = node.find("origin"), node.find("axis")
            self._joints[node.find("child").get("link")] = dict(
                name=node.get("name"), type=node.get("type"), parent=node.find("parent").get("link"),
                xyz=[float(x) for x in ((origin.get("xyz") if origin is not None else None) or "0 0 0").split()],
                rpy=[float(x) for x in ((origin.get("rpy") if origin is not None else None) or "0 0 0").split()],
                axis=[float(x) for x in ((axis.get("xyz") if axis is not None else None) or "1 0 0").split()])
        for link in (self.ARM_BASE, *self.FLANGES.values()):
            self._chain(link, self.ROOT)  # fail at construction when the URDF lacks a frame

    def _chain(self, link, root):
        chain = []
        while link != root:
            joint = self._joints.get(link)
            if joint is None:
                raise ValueError("wuji_local_fk_link_not_below_root:" + link)
            chain.append(joint)
            link = joint["parent"]
        return list(reversed(chain))

    def transform(self, link, positions, root="base_link"):
        np = self._np
        result = np.eye(4)
        for joint in self._chain(link, root):
            step = np.eye(4)
            step[:3, :3], step[:3, 3] = _rpy(*joint["rpy"]), joint["xyz"]
            if joint["type"] in ("revolute", "continuous"):
                motion = np.eye(4)
                motion[:3, :3] = _axis_angle(joint["axis"], float(positions.get(joint["name"], 0.)))
                step = step @ motion
            elif joint["type"] == "prismatic":
                motion = np.eye(4)
                motion[:3, 3] = np.asarray(joint["axis"]) * float(positions.get(joint["name"], 0.))
                step = step @ motion
            result = result @ step
        return result

    def end_pose(self, states):
        np = self._np
        arm = list(states.get("arm_joint_states") or [])
        waist = list(states.get("waist_joint_states") or [])
        if len(arm) != 14 or len(waist) != len(BODY_JOINTS):
            raise ValueError("wuji_local_fk_requires_arm_and_waist_states")
        positions = dict(zip(ARM_JOINTS["left"] + ARM_JOINTS["right"], arm))
        positions.update(zip(BODY_JOINTS, waist))
        arm_base = self.transform(self.ARM_BASE, positions)
        inverse = np.linalg.inv(arm_base)
        result = {"base_link": {}, "arm_base_link": {}}
        for side, link in self.FLANGES.items():
            outer = self.transform(link, positions)
            for frame, matrix in (("base_link", outer), ("arm_base_link", inverse @ outer)):
                result[frame][side] = {"position": [float(x) for x in matrix[:3, 3]],
                                       "orientation": _quaternion_xyzw(matrix[:3, :3].tolist())}
        return result


def configure_native_runtime(backend, rc):
    """RobotBackend hook for a native runtime (spec.native_runtime != 'isaac').

    - The bridge treats the native process closing the connection as the episode end.
    - newton: the bridge fills end_pose by local forward kinematics on the native URDF.
    - newton, mujoco: finalization replies ``{episode_done: true}`` without actions.
    - libuipc: finalization sends one hold chunk covering the remaining native_episode_rows.
    """
    runtime = backend.spec.native_runtime
    bridge = backend.bridge
    bridge.disconnect_ends_episode = True
    if runtime in ("newton", "mujoco"):
        bridge.hold_terminal_only = True
    if runtime == "libuipc":
        backend.hold_to_end_rows = int(rc.native_episode_rows)
    if backend.spec.end_pose_policy == "local_fk":
        root = getattr(getattr(backend.config, "backend", None), "root", None)
        if not root:
            raise ValueError("wuji_local_fk_requires_backend_root")
        from . import native_robot_files
        bridge.end_pose_fk = UrdfChainFK(native_robot_files(root, rc.native_robot_config)[1]).end_pose


# --- configuration checks and model text ---------------------------------------------------------------

def check_config(rc):
    """EmbodimentSpec.check_config: synergy, runtime, keepalive and finalization rules (fail closed)."""
    from .....core.config import ConfigError
    try:
        wire_for(rc)
    except ValueError as error:
        raise ConfigError(str(error)) from error
    runtime = runtime_of(rc)
    rows = getattr(rc, "native_episode_rows", None)
    if runtime == "isaac":
        if rows is not None:
            raise ConfigError("native_episode_rows_requires_native_runtime")
        return
    if rows is None:
        raise ConfigError("native_runtime_requires_native_episode_rows:" + runtime)
    if not getattr(rc, "chunk_dispatch", False):
        # One reply per row would spend the episode's dispatch budget on single rows.
        raise ConfigError("native_runtime_requires_chunk_dispatch:" + runtime)
    keepalive = float(getattr(rc, "keepalive_hold_s", 0.))
    limit = REPLY_TIMEOUT_S[runtime] - KEEPALIVE_MARGIN_S
    if keepalive >= limit or runtime in ("libuipc", "mujoco") and keepalive <= 0:
        raise ConfigError(f"keepalive_hold_s_must_be_below_native_reply_timeout:{runtime}:{limit:g}")


# robocoliseum.submission_compliance: the note leaves out the checker's gripper link, the native episode length and
# the dispatch-score sentence; without compliance the private wuji_notes module adds them (checker_clauses).


# The grasp-point sentence of the robot note per synergy preset ('custom', a hand_grasp_q, keeps the power sentence
# as before). URDF forward kinematics of G2_crsB_wuji (Genie v37 robot_cfg, flange arm_*_end_link; 2026-11-27): power
# fingertip pads near [0, +-0.065, 0.107] (thumb [-0.011, +-0.036, 0.153]); pinch thumb pad [0.01, +-0.081, 0.145]
# and index pad [0.01, +-0.089, 0.145], while the middle, ring and little pads stay near [0..-0.05, +-0.01,
# 0.21-0.225]; ring has no measured contact point.
GRASP_POINT_SENTENCES = {
    "power": ("For a power grasp the object centre sits about flange + [0, +0.04, 0.125] m (left) or "
              "[0, -0.04, 0.125] m (right): use that tool_offset_local_m with grasp_position_m, and approach so the "
              "palm faces the object."),
    "pinch": ("For this pinch synergy the thumb and index fingertip pads meet about flange + [0.01, +0.085, 0.145] m "
              "(left) or [0.01, -0.085, 0.145] m (right): use that tool_offset_local_m with grasp_position_m on a "
              "rim, wall, edge, handle or cloth corner, with the thumb on one side of it and the index finger on the "
              "other, and approach so the palm faces the object. The middle, ring and little fingers stay almost "
              "straight, their tips about 0.21-0.225 m along flange +z (about 0.08 m beyond the pinch point), so keep "
              "them clear of the table and of neighbouring objects; they add no hold. A pinch holds by two "
              "fingertips; squeeze a wide or heavy object between both palms instead."),
    "ring": ("For this ring synergy the thumb and index finger curl into loops, as for scissor handles, and the "
             "other fingers stay almost straight; no contact point is calibrated for it, so measure the hand against "
             "the object in a fresh view before closing."),
}


def note(rc):
    """robot_information text for the Wuji profile."""
    wire = wire_for(rc)
    runtime = runtime_of(rc)
    compliant = getattr(rc, "submission_compliance", False)
    text = ("This G2 carries Wuji five-finger hands with 20 joints each (Genie robot G2_crsB_wuji). Tool texts say "
            "'gripper' and 'jaw'; here they mean the hand. Each hand is driven by one closure value in the usual "
            f"gripper convention (-0.785 open, 0 fully closed) along the '{wire.preset}' synergy: the adapter sends "
            "open + s*(grasp - open) to all 20 joints with s = 1 + value/0.785, and reads the measured hand back as "
            "its closest point on that synergy, so a hand stopped on an object reads between -0.785 and 0. "
            "Commanding 0 squeezes with the fingers' full drive force. The palm faces flange +y on the left hand and "
            "flange -y on the right hand; the fingers extend along flange +z (open fingertips about 0.22 m from the "
            "flange) and curl toward the palm. " + GRASP_POINT_SENTENCES.get(wire.preset, GRASP_POINT_SENTENCES["power"])
            + ("" if compliant else _clause("gripper", rc))
            + " The arms are G2 arms; IK uses this robot's own URDF.")
    if runtime == "isaac":
        return text
    text += {
        "newton": (" This episode runs on the native Newton simulator: waist and head are fixed (not commandable), "
                   "flange poses are computed locally from the measured joints, and physics pauses while you think."),
        "mujoco": (" This episode runs on the native MuJoCo simulator: waist and head are fixed (not commandable), "
                   f"every reply must arrive within {REPLY_TIMEOUT_S['mujoco']:g} s or the episode is invalid, and "
                   "each control row lasts 2/30 s of simulated time."),
        "libuipc": (" This episode runs on the native libuipc (cloth/IPC) simulator: waist and head are welded, and "
                    "physics advances only while a chunk executes."),
    }[runtime]
    if compliant:
        return text + " The simulator never sends an episode_done request."
    return text + _clause("episode", rc)


def _clause(kind, rc):
    from .wuji_notes import checker_clause
    return checker_clause(kind, rc)


# --- notes (robocoliseum.s2_robot_notes_scope='all', a forbidden option under submission_compliance) ----------
# The dexmanip checker and mechanism notes live in the private wuji_notes module.
_NOTE_NAMES = {"_EVALUATOR": "EVALUATOR", "_EVALUATOR_V2": "EVALUATOR_V2", "_EVALUATOR_GRIPPER": "EVALUATOR_GRIPPER",
               "_TASK_KEYS": "TASK_KEYS", "_episode_baseline": "episode_baseline"}


def __getattr__(name):
    if name in _NOTE_NAMES:
        from . import wuji_notes
        return getattr(wuji_notes, _NOTE_NAMES[name])
    raise AttributeError(name)


def _task_key(task):
    prefix = "g2crsbwuji_dexmanip_"
    if not isinstance(task, str) or not task.startswith(prefix):
        return None
    key = task[len(prefix):]
    return {"stack_bowls": "stack_bowls_wuji"}.get(key, key)


def evaluator_notes(task, rc):
    """Genie 3.6 checker notes for a dexmanip task (robocoliseum.s2_robot_notes_scope='all'), or None."""
    from .wuji_notes import evaluator_notes as notes
    return notes(task, rc)


def mechanism_notes(task, rc):
    """Curated mechanism notes for a dexmanip task (robocoliseum.s2_robot_notes_scope='all'), or None."""
    if _task_key(task) is None:
        return None
    from .wuji_notes import mechanism_notes as notes
    return notes(task, rc)


G2_CRSB_WUJI = WujiSpec(
    profile=PROFILE, robot_id=ROBOT_ID, display_name="G2 crsB Wuji", robot_types=("g2a_sim",), ee_type="wuji",
    native_robot_configs=(NATIVE_ROBOT_CONFIG,), arm_dof=7,
    arm_joints={side: tuple(names) for side, names in ARM_JOINTS.items()},
    waist_joints=tuple(BODY_JOINTS), waist_units=("rad",)*len(BODY_JOINTS), head_joints=tuple(HEAD_JOINTS),
    chassis=False,
    effector=EffectorSpec(kind="hand_synergy", wire_width=HAND_WIDTH, wire=HandSynergyWire.from_preset("power")),
    ik_urdf="native", ik_solver_config=None, tool_offset_m=(0., 0., .125), approach_axis=(0., 0., 1.),
    omnipicker_geometry=False, motion_features=False, crsemb_prefix=None, note=note, check_config=check_config)

SPECS = {PROFILE: G2_CRSB_WUJI}
