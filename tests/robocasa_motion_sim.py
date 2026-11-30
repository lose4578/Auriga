"""CPU stand-ins for the physics behind the RoboCasa MotionExecutor (no MuJoCo, robosuite or RPent).

The real ``MotionExecutor`` code runs on them: its ``step()`` builds the 12-D native action and hands it to
``env_client.step``, which these classes implement. ``SimArm`` moves the grip site a fixed share of the commanded
OSC delta per control step (the controller's delta semantics: position delta x POS_SCALE m, rotation delta x ROT_SCALE
rad) and plays scripted finger openings; ``SimBase`` drives a holonomic base under the mobile-base controller's command
convention. ``sim_executor`` builds an executor on either, recording for every control step whether it carried an arm
command ('arm') or not ('hold') in ``sim.kinds`` (only steps that ran: a cancellation is checked before a step).
"""
import math
from types import SimpleNamespace
from unittest import mock

import numpy as np

from auriga.robot.backends.robocasa import motion as M
from auriga.robot.backends.robocasa.termination import NativeEpisodeOver

SPLIT = dict(right=(0, 6), right_gripper=(6, 7), base=(7, 10), torso=(10, 11))


class SimArm:
    """Grip site that moves ``gain`` of each commanded OSC delta per control step (``turn_gain`` of the rotation; 0 never
    turns). ``widths``: finger openings, one consumed per control step (the last one stays). ``end_at``: the worker's
    step wrapper ends the episode right after that many control steps (NativeEpisodeOver after the step)."""

    def __init__(self, p0=(1.0, 0.0, 1.0), gain=0.5, turn_gain=0.5, widths=(0.078,), end_at=None):
        self.p, self.R = np.array(p0, float), np.eye(3)
        self.gain, self.turn_gain, self.widths, self.end_at = gain, turn_gain, list(widths), end_at
        self.steps, self.kinds, self.next_kind = 0, [], None

    @property
    def width(self):
        return self.widths[0]

    def step(self, action):
        a = np.asarray(action, float)
        self.steps += 1
        self.kinds.append(self.next_kind)
        self.p = self.p + self.gain * a[0:3] * M.POS_SCALE
        self.R = M.rot_from_vec(self.turn_gain * a[3:6] * M.ROT_SCALE) @ self.R
        if len(self.widths) > 1:
            self.widths.pop(0)
        if self.end_at is not None and self.steps >= self.end_at:
            raise NativeEpisodeOver("native_success")


def quat_of_yaw(heading):
    return [0.0, 0.0, math.sin(heading / 2.0), math.cos(heading / 2.0)]


class SimBase:
    """Holonomic base under the mobile-base controller convention the calibration probe measured on the simulator:
    (forward, lateral, yaw) commands act in the current base frame (x forward, y left); +forward drives along +x,
    +lateral strafes left (+y; ``lateral_sign`` -1 flips it, the reversed lateral sign of an earlier constant map, for a
    negative control), +yaw turns counter-clockwise (``yaw_sign_model`` -1 flips it). ``coupling`` adds the cross-talk
    of a real drive (up to about 3% in the probes measured on the simulator); speeds are per unit command."""

    def __init__(self, heading=0.0, xy=(0.0, 0.0), lateral_sign=1.0, yaw_sign_model=1.0, coupling=0.03, speed=0.74,
                 yaw_rate=1.33, dt=0.05, width=0.078):
        self.xy, self.heading = np.array(xy, float), float(heading)
        self.lateral_sign, self.yaw_sign_model, self.coupling = lateral_sign, yaw_sign_model, coupling
        self.speed, self.yaw_rate, self.dt, self.width = speed, yaw_rate, dt, width
        self.steps, self.kinds, self.next_kind = 0, [], None

    @property
    def current_raw_obs(self):
        return {"robot0_base_pos": [float(self.xy[0]), float(self.xy[1]), 0.0], "robot0_base_quat": quat_of_yaw(self.heading),
                "robot0_gripper_qpos": [self.width / 2.0, -self.width / 2.0]}

    def step(self, action):
        a = np.asarray(action, float)
        self.steps += 1
        self.kinds.append(self.next_kind)
        forward, lateral, yaw = a[7:10]
        v_base = self.speed * np.array([forward - self.coupling * lateral,
                                        self.lateral_sign * lateral + self.coupling * forward])
        c, s = math.cos(self.heading), math.sin(self.heading)
        self.xy = self.xy + self.dt * np.array([c * v_base[0] - s * v_base[1], s * v_base[0] + c * v_base[1]])
        self.heading = math.atan2(math.sin(self.heading + self.dt * self.yaw_sign_model * self.yaw_rate * yaw),
                                  math.cos(self.heading + self.dt * self.yaw_sign_model * self.yaw_rate * yaw))


def sim_executor(sim, q_goal=None, pose=None, gripper_cmd=-1.0, **attributes):
    """The real MotionExecutor on ``sim`` (SimArm or SimBase): every target is reachable (IK returns ``q_goal``),
    ``pose(q)`` is the scratch kinematics of joint-path waypoints, and the finger opening is ``sim.width``."""
    ex = M.MotionExecutor.__new__(M.MotionExecutor)
    ex.env_client, ex.split, ex.dim, ex.dt = sim, dict(SPLIT), 12, 0.05
    ex.gripper_cmd, ex.grasp_width, ex.drop_count, ex.grip_shifts, ex.check_cancelled = gripper_cmd, None, 0, [], None
    ex.grip_target, ex.guard_override, ex.guard = "object", None, M.grip_guard_defaults("object")
    ex.base_map, ex.handle_releases = None, []
    ex.kin = mock.Mock(solve=lambda *a, **k: (np.zeros(7) if q_goal is None else np.asarray(q_goal, float), 0.0, 0.0),
                       qadr=np.arange(7), pose=pose)
    ex.env = SimpleNamespace(sim=SimpleNamespace(data=SimpleNamespace(_data=SimpleNamespace(qpos=np.zeros(9)))))
    ex.arm = SimpleNamespace(origin_ori=np.eye(3), initial_joint=None)
    if isinstance(sim, SimArm):
        ex.tcp = lambda: (sim.p.copy(), sim.R.copy())
        ex.gripper_width = lambda: sim.width
    real_step = M.MotionExecutor.step

    def step(arm=None, **kwargs):
        sim.next_kind = "hold" if arm is None else "arm"   # recorded by sim.step, i.e. only for a step that ran
        return real_step(ex, arm=arm, **kwargs)
    ex.step = step
    for name, value in attributes.items():
        setattr(ex, name, value)
    return ex
