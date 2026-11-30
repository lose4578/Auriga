"""One-episode CoRobot rendezvous with conservative action acknowledgement.

The stock client consumes one response row before sending its next request. On
one uninterrupted, sequential WebSocket connection that next request confirms
consumption of the previous row. It does not prove target arrival or expose an
Isaac physics-step counter. Disconnects never replay an unacknowledged row.

A deadline or cancellation with a row on the wire still makes the action unknown
and closes motion admission, but the native session is deferred, not failed:
finalization may answer the remaining native requests with a hold row until the
official episode reports its terminal request. An optional acknowledgement
grace (``robocoliseum.ack_grace_s``) first waits that long past the deadline for
the claimed row's confirming request; nothing new is dispatched meanwhile.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass
import threading
import time

from .contract import CAMERAS, ROBOT, vector


# Genie 1c925cde sends the config key; Genie 3.6 (RoboColiseum 2.0) sends "g2a_sim" plus ee_type.
ROBOT_TYPES = (ROBOT, ROBOT + "_sim", "G2_omnipicker_scoop", "g2a_sim")
EE_TYPE = "zhiyuan_gripper_omnipicker"
# robocoliseum.hosted_keepalive_control: the one text frame the hosted relay
# (auriga/apps/robocoliseum_hosted) may send on the loopback socket.
HOSTED_KEEPALIVE_MESSAGE = "auriga-hosted/keepalive"


# robocoliseum.forward_segments: bounds on the public step texts kept from params.segments.
MAX_SEGMENTS = 16
MAX_SEGMENT_CHARS = 400


def public_segments(request):
    """Genie 3.6 public subtask step texts (``params.segments``) or None.

    ``benchmark/policy/corobotpolicy.py:503-505`` adds them as optional context for model
    adapters; ``benchmark/instruction_segments.py:8-21`` returns only authored instruction
    strings, without checker or budget fields. Anything other than a bounded list of non-empty
    strings is ignored (None); this never raises and never changes the formal payload.
    """
    params = request.get("params") if isinstance(request, dict) else None
    segments = params.get("segments") if isinstance(params, dict) else None
    if not isinstance(segments, list) or not 0 < len(segments) <= MAX_SEGMENTS:
        return None
    if not all(isinstance(text, str) and text.strip() and len(text) <= MAX_SEGMENT_CHARS for text in segments):
        return None
    return [" ".join(text.split()) for text in segments]


class BridgeError(RuntimeError):
    pass


class ExecutionUnknown(BridgeError):
    """A row was claimed by the transport but no subsequent request confirmed it."""


class EpisodeEnded(BridgeError):
    pass


class ActionCancelled(BridgeError):
    pass


def formal_payload(request, *, ee_type=EE_TYPE, gripper_wire=None, spec=None, end_pose_fk=None):
    """Select only formal robot observations; never retain evaluator/progress fields.

    ``ee_type`` is the end effector Genie 3.6 must name when it sends one. A
    ``gripper_wire`` (:class:`.embodiment.GripperWire`, robocoliseum.embodiment_profile)
    maps the measured native jaw angles to Auriga gripper radians; None keeps them.
    ``spec`` (a Season II EmbodimentSpec) replaces both and sizes every state field.
    ``end_pose_fk`` (spec only; end_pose_policy 'local_fk') computes a missing end_pose
    from the native states.
    """
    if spec is not None:
        return _spec_payload(request, spec, end_pose_fk)
    if not isinstance(request, dict) or request.get("method") != "infer":
        raise ValueError("g2_requires_infer_request")
    params = request.get("params")
    if not isinstance(params, dict) or params.get("robot_type") not in ROBOT_TYPES:
        raise ValueError("g2_robot_type_mismatch")
    if "ee_type" in params and params["ee_type"] != ee_type:
        # Genie 3.6 names the end effector; other G2 grippers (e.g. the CTEK 90d) have other geometry.
        raise ValueError("g2_end_effector_mismatch")
    if type(params.get("episode_done", False)) is not bool:
        raise ValueError("invalid_g2_episode_done")
    if not isinstance(params.get("task_name"), str) or type(params.get("episode_idx")) is not int:
        raise ValueError("invalid_g2_episode_identity")
    if not isinstance(params.get("prompt"), str):
        raise ValueError("invalid_g2_instruction")
    states = params.get("states")
    if not isinstance(states, dict):
        raise ValueError("g2_states_missing")
    clean_states = {
        "arm_joint_states": vector(states.get("arm_joint_states"), 14, "arm_state"),
        "gripper_states": vector(states.get("gripper_states"), 2, "gripper_state"),
    }
    if gripper_wire is not None:
        clean_states["gripper_states"] = [gripper_wire.to_internal(x) for x in clean_states["gripper_states"]]
    for key, count in (("waist_joint_states", 5), ("head_joint_states", 3), ("chassis_states", 3)):
        if states.get(key):
            clean_states[key] = vector(states[key], count, key)
    end_pose = {}
    for frame in ("base_link", "arm_base_link"):
        source = (states.get("end_pose") or {}).get(frame)
        if not isinstance(source, dict):
            continue
        end_pose[frame] = {}
        for side in ("left_arm", "right_arm"):
            pose = source.get(side)
            if not isinstance(pose, dict):
                raise ValueError("g2_eef_state_missing")
            position = vector(pose.get("position"), 3, "eef_position")
            quat = vector(pose.get("orientation"), 4, "eef_quaternion")
            if abs(sum(x*x for x in quat)-1) > 1e-4:
                raise ValueError("g2_eef_quaternion_not_unit")
            end_pose[frame][side] = {"position": position, "orientation": quat}
    if "base_link" not in end_pose:
        raise ValueError("g2_base_link_eef_missing")
    clean_states["end_pose"] = end_pose
    images = params.get("images")
    if not isinstance(images, dict):
        raise ValueError("g2_images_missing")
    clean_images = {}
    for name in CAMERAS:
        rgb = images.get(name)
        if not isinstance(rgb, dict):
            raise ValueError("g2_camera_missing:" + name)
        clean_images[name] = {key: deepcopy(rgb[key]) for key in
            ("image_data", "encoding", "width", "height", "snapshot_id", "calibration") if key in rgb}
        depth = images.get(name + "_depth")
        if isinstance(depth, dict):
            clean_images[name + "_depth"] = {key: deepcopy(depth[key]) for key in
                ("image_data", "encoding", "width", "height", "snapshot_id") if key in depth}
    return dict(robot_type=params["robot_type"], task_name=params["task_name"],
                episode_idx=params["episode_idx"], episode_done=params.get("episode_done", False),
                prompt=params["prompt"], states=clean_states, images=clean_images)


def _spec_payload(request, spec, end_pose_fk=None):
    """formal_payload for an EmbodimentSpec: robot_type/ee_type from the spec, 2*arm_dof arm joints,
    2*wire_width native effector values mapped to [left, right] Auriga radians by the effector wire
    (the raw vector kept as hand_joint_states when wider than 1), waist/head sized by the spec (a
    robot without them accepts only an empty list), chassis_states kept only when spec.chassis."""
    if not isinstance(request, dict) or request.get("method") != "infer":
        raise ValueError("g2_requires_infer_request")
    params = request.get("params")
    if not isinstance(params, dict) or params.get("robot_type") not in spec.robot_types:
        raise ValueError("g2_robot_type_mismatch")
    if "ee_type" in params and params["ee_type"] != spec.ee_type:
        raise ValueError("g2_end_effector_mismatch")
    if type(params.get("episode_done", False)) is not bool:
        raise ValueError("invalid_g2_episode_done")
    if not isinstance(params.get("task_name"), str) or type(params.get("episode_idx")) is not int:
        raise ValueError("invalid_g2_episode_identity")
    if not isinstance(params.get("prompt"), str):
        raise ValueError("invalid_g2_instruction")
    states = params.get("states")
    if not isinstance(states, dict):
        raise ValueError("g2_states_missing")
    width = spec.effector.wire_width
    raw_grippers = vector(states.get("gripper_states"), 2*width, "gripper_state")
    clean_states = {
        "arm_joint_states": vector(states.get("arm_joint_states"), 2*spec.arm_dof, "arm_state"),
        "gripper_states": raw_grippers if spec.effector.wire is None else spec.effector.wire.states(raw_grippers),
    }
    if width > 1:
        clean_states["hand_joint_states"] = raw_grippers
    for key, joints in (("waist_joint_states", spec.waist_joints), ("head_joint_states", spec.head_joints)):
        if states.get(key):
            if not joints:
                if key in getattr(spec, "observed_only_states", ()):
                    continue  # sent by Genie, not commandable in this configuration (wuji native runtimes)
                raise ValueError("g2_" + key + "_not_on_this_robot")
            clean_states[key] = vector(states[key], len(joints), key)
    if spec.chassis and states.get("chassis_states"):
        clean_states["chassis_states"] = vector(states["chassis_states"], 3, "chassis_states")
    end_pose = {}
    for frame in ("base_link", "arm_base_link"):
        source = (states.get("end_pose") or {}).get(frame)
        if not isinstance(source, dict):
            continue
        end_pose[frame] = {}
        for side in ("left_arm", "right_arm"):
            pose = source.get(side)
            if not isinstance(pose, dict):
                raise ValueError("g2_eef_state_missing")
            position = vector(pose.get("position"), 3, "eef_position")
            quat = vector(pose.get("orientation"), 4, "eef_quaternion")
            if abs(sum(x*x for x in quat)-1) > 1e-4:
                raise ValueError("g2_eef_quaternion_not_unit")
            end_pose[frame][side] = {"position": position, "orientation": quat}
    if "base_link" not in end_pose and spec.end_pose_policy == "local_fk" and end_pose_fk is not None:
        end_pose = end_pose_fk(states)
    if "base_link" not in end_pose:
        raise ValueError("g2_base_link_eef_missing")
    clean_states["end_pose"] = end_pose
    images = params.get("images")
    if not isinstance(images, dict):
        raise ValueError("g2_images_missing")
    clean_images = {}
    for name in spec.cameras:
        rgb = images.get(name)
        if not isinstance(rgb, dict):
            raise ValueError("g2_camera_missing:" + name)
        clean_images[name] = {key: deepcopy(rgb[key]) for key in
            ("image_data", "encoding", "width", "height", "snapshot_id", "calibration") if key in rgb}
        depth = images.get(name + "_depth")
        if isinstance(depth, dict):
            clean_images[name + "_depth"] = {key: deepcopy(depth[key]) for key in
                ("image_data", "encoding", "width", "height", "snapshot_id") if key in depth}
    return dict(robot_type=params["robot_type"], task_name=params["task_name"],
                episode_idx=params["episode_idx"], episode_done=params.get("episode_done", False),
                prompt=params["prompt"], states=clean_states, images=clean_images)


@dataclass
class _Row:
    command: dict
    claimed: bool = False
    sent: bool = False
    acknowledged: bool = False
    result: dict | None = None
    hold: bool = False
    keepalive: bool = False
    rows: int = 1  # native rows in this reply (chunk_dispatch sends more than one)


def _command_rows(command):
    return len(command["left_arm"]["values"])


def _last_grippers(command):
    """Last row's [left, right] gripper command, or None when the reply has no usable effector rows."""
    try:
        values = [command[side + "_effector"][-1][0] for side in ("left", "right")]
    except (KeyError, IndexError, TypeError):
        return None
    return values if all(type(value) in (int, float) for value in values) else None


class Bridge:
    """A single simulator connection; read-only operations never enqueue actions."""

    def __init__(self):
        self._condition = threading.Condition()
        self._current = None
        self._episode_key = None
        self._pending = self._inflight = None
        self._request_open = False
        self._ever_connected = self._connected = False
        self._closed = False
        self.failure = None
        self.terminal = None
        self.confirmed_rows = 0
        self.requests = 0
        self.on_episode_end = None
        self.last_activity_at = time.monotonic()
        # Finalization-only state. Normal episodes never set either mode.
        self._deferred = self._holding = False
        self._hold_current = self._hold_row = None
        self._hold_max = self._hold_dispatched = 0
        self.hold_status = None
        self.hold_rows = self.late_acknowledged_rows = 0
        # Native replies to hold rows that still carried a depth image (audit only).
        self.hold_depth_replies = 0
        # robocoliseum.terminal_hold_need_depth (W2): need_depth of hold replies.
        self.hold_need_depth = True
        # robocoliseum.keepalive_hold_s: 0 keeps the no-filler contract.
        self.keepalive_hold_s = 0.
        self.keepalive_rows = 0
        # Replies carrying actions to non-terminal requests: Genie 3.6 policy_dispatch_count.
        self.dispatches = 0
        # finalize_episode_done: hold replies also carry episode_done=True.
        self.hold_episode_done = False
        # robocoliseum.forward_segments: first valid params.segments of the episode (read-only
        # audit state; only the workbench uses it, and only when the switch is on).
        self.public_segments = None
        # robocoliseum.keepalive_hold_gripper: 'commanded' holds the last actor gripper values.
        self.keepalive_hold_gripper = "measured"
        self._last_actor_grippers = None
        # robocoliseum.embodiment_profile: accepted Genie 3.6 ee_type and the native
        # gripper mapping (None passes gripper values through unchanged).
        self.ee_type = EE_TYPE
        self.gripper_wire = None
        # Season II EmbodimentSpec (robocoliseum.embodiment_profile beyond the two G2 profiles):
        # sizes the payload and hold rows; None keeps the G2 code paths.
        self.spec = None
        # Wuji native runtimes (embodiments/wuji.py configure_native_runtime); all off otherwise.
        # end_pose_fk: states -> end_pose for requests without one (Newton).
        self.end_pose_fk = None
        # A clean close by the native process ends the episode (natives never send episode_done=true).
        self.disconnect_ends_episode = False
        # Finalization holds reply {episode_done: true} without actions (Newton, Rubik).
        self.hold_terminal_only = False
        # robocoliseum.hosted_keepalive_control: the hosted relay may ask for the keepalive
        # hold of the open request now (request_keepalive); off, nothing can set the flag.
        self.hosted_keepalive_control = False
        self._keepalive_now = False
        self.hosted_keepalive_requests = 0

    def _wire(self, response):
        """Reply in native gripper units; without a gripper_wire the same object."""
        if self.gripper_wire is None:
            return response
        return {**response, "result": self.gripper_wire.reply(response["result"])}

    def _end_deferred(self):
        """A fatal transport fault ends deferred/hold service; caller holds the lock."""
        if self._deferred or self._holding:
            self._deferred = self._holding = False
            self._condition.notify_all()

    def connect(self):
        with self._condition:
            if self._ever_connected or self._closed:
                raise BridgeError("g2_reconnect_or_second_client_refused")
            self._ever_connected = self._connected = True
            self.last_activity_at = time.monotonic()

    def disconnect(self, reason="g2_client_disconnected"):
        ended = None
        with self._condition:
            self._connected = False
            self._end_deferred()
            if (self.disconnect_ends_episode and reason == "g2_client_disconnected" and self.terminal is None
                    and self.failure is None and not self._closed and self._current is not None):
                ended = self._native_close_terminal()
            if self.terminal is None and not self._closed:
                self.failure = reason
            self.last_activity_at = time.monotonic()
            self._condition.notify_all()
        if ended is not None and self.on_episode_end is not None:
            self.on_episode_end(ended)

    def _native_close_terminal(self):
        """disconnect_ends_episode: a clean close by the native process is the episode end. A row still
        on the wire is acknowledged with the last frame (its executed rows are an upper bound); caller
        holds the lock."""
        self.terminal = dict(ended=True, reason="native_episode_ended", source="native_connection_closed",
                             native_action_count=self.confirmed_rows)
        row = self._inflight
        if row is not None and row.sent and not row.acknowledged:
            final = deepcopy(self._hold_current or self._current)
            final["episode_done"] = True
            row.acknowledged, row.result = True, final
            self.confirmed_rows += row.rows
            if row.keepalive:
                self.keepalive_rows += row.rows
            elif row.hold:
                self.hold_rows += row.rows
            self._inflight = None
            self.terminal.update(native_action_count=self.confirmed_rows, native_action_count_is_upper_bound=True)
        self._request_open = False
        return deepcopy(self.terminal)

    def receive(self, request):
        """Publish a received native request and acknowledge at most one prior row."""
        # A malformed/session-mismatched request cannot acknowledge a row.
        params = request.get("params", {}) if isinstance(request, dict) else {}
        key = (params.get("task_name"), params.get("episode_idx"))
        with self._condition:
            if self._closed or self.failure and not self._deferred:
                raise BridgeError(self.failure or "g2_bridge_closed")
            if self._request_open:
                self._end_deferred()
                raise BridgeError("g2_overlapping_inference_requests")
            if self._inflight is not None and not self._inflight.sent:
                self._end_deferred()
                raise BridgeError("g2_observation_before_action_sent")
            if self._episode_key is not None and key != self._episode_key:
                self._end_deferred()
                self.failure = "g2_unexpected_new_episode"
                self._condition.notify_all()
                raise BridgeError(self.failure)
        try:
            if self.spec is None:
                observation = formal_payload(request, ee_type=self.ee_type, gripper_wire=self.gripper_wire)
            else:
                observation = formal_payload(request, spec=self.spec, end_pose_fk=self.end_pose_fk)
        except ValueError:
            with self._condition:
                self._end_deferred()
            raise
        segments = public_segments(request)
        with self._condition:
            if self.public_segments is None and segments is not None:
                self.public_segments = segments
            self.requests += 1
            observation["capture_id"] = f"corobot-capture-{self.requests}"
            self._episode_key = key
            self._keepalive_now = False
            if self._deferred or self._holding:
                # Finalization frames are private: the actor keeps the frame it
                # last saw and no receipt is rewritten by a late acknowledgement.
                self._hold_current = observation
            else:
                self._current = observation
            self.last_activity_at = time.monotonic()
            if self._inflight is not None:
                self._inflight.acknowledged = True
                self._inflight.result = deepcopy(observation)
                rows = self._inflight.rows
                self.confirmed_rows += rows
                if self._inflight.keepalive:
                    self.keepalive_rows += rows
                elif self._inflight.hold:
                    self.hold_rows += rows
                    if any(name.endswith("_depth") for name in observation["images"]):
                        self.hold_depth_replies += 1
                elif self._deferred:
                    self.late_acknowledged_rows += 1
                # Genie drops the rest of a chunk when the checker ends the episode mid-chunk.
                partial = observation["episode_done"] and rows > 1
                self._inflight = None
            else:
                partial = False
            if observation["episode_done"]:
                self.terminal = dict(ended=True, reason="native_episode_ended", source="official_episode_done",
                                     native_action_count=self.confirmed_rows)
                if partial:
                    self.terminal["native_action_count_is_upper_bound"] = True
            else:
                self._request_open = True
            self._condition.notify_all()
        if observation["episode_done"] and self.on_episode_end is not None:
            self.on_episode_end(deepcopy(self.terminal))
        return not observation["episode_done"]

    def next_command(self):
        """Wait for execute() or a finalization hold to supply a row.

        Without ``keepalive_hold_s`` there is no timeout or filler. With it, a request left
        without an actor row for that long gets one hold row of the measured joints. With
        ``hosted_keepalive_control`` the hosted relay may ask for that same row earlier
        (:meth:`request_keepalive`); an actor row already pending still goes first.
        """
        with self._condition:
            ready = lambda: (self._pending is not None or self._closed or self._holding
                             or self.failure and not self._deferred or self._keepalive_now)
            woke = self._condition.wait_for(ready, timeout=self.keepalive_hold_s or None)
            forced = (woke and self._keepalive_now and self._pending is None and not self._holding
                      and not self._closed and not (self.failure and not self._deferred))
            self._keepalive_now = False
            if not woke or forced:
                row = _Row(self._keepalive_row(), claimed=True, keepalive=True)
                self._inflight = row
                self._request_open = False
                self.dispatches += 1
                self.last_activity_at = time.monotonic()
                self._condition.notify_all()
                return self._wire({"result": {**deepcopy(row.command), "need_depth": True}})
            if self._holding and not self._closed:
                if self._hold_dispatched >= self._hold_max:
                    self._holding = False
                    self.hold_status = "terminal_hold_cap_reached"
                    self._condition.notify_all()
                    raise BridgeError(self.hold_status)
                self._hold_dispatched += 1
                if self.hold_terminal_only:
                    # Terminal-only reply: no actions, so no dispatch and no row on the wire.
                    self._request_open = False
                    self.last_activity_at = time.monotonic()
                    self._condition.notify_all()
                    return {"result": {"episode_done": True}}
                row = _Row(deepcopy(self._hold_row), claimed=True, hold=True, rows=_command_rows(self._hold_row))
                self._inflight = row
                self._request_open = False
                self.dispatches += 1
                self.last_activity_at = time.monotonic()
                reply = {**deepcopy(row.command), "need_depth": self.hold_need_depth}
                if self.hold_episode_done:
                    reply["episode_done"] = True
                return self._wire({"result": reply})
            if self._closed or self.failure:
                raise BridgeError(self.failure or "g2_bridge_closed")
            row = self._pending
            self._pending = None
            row.claimed = True
            self._last_actor_grippers = _last_grippers(row.command)
            self._inflight = row
            self._request_open = False
            self.dispatches += 1
            self.last_activity_at = time.monotonic()
            return self._wire({"result": {**deepcopy(row.command), "need_depth": True}})

    def request_keepalive(self):
        """hosted_keepalive_control: answer the open request with its keepalive hold row now.

        Only while a request is open with no actor row pending or on the wire; returns
        whether the request was taken. Counted like any keepalive (one row, one dispatch)."""
        with self._condition:
            if (not self.hosted_keepalive_control or not self._request_open or self._pending is not None
                    or self._inflight is not None or self._closed or self._holding):
                return False
            self._keepalive_now = True
            self.hosted_keepalive_requests += 1
            self._condition.notify_all()
            return True

    def mark_sent(self):
        with self._condition:
            if self._inflight is not None:
                self._inflight.sent = True

    def check_request_arrival(self):
        with self._condition:
            if self._request_open or self._inflight is not None and not self._inflight.sent:
                raise BridgeError("g2_request_arrived_before_previous_response")

    def _measured_hold_row(self):
        """One row holding the last measured arm and gripper joints; caller holds the lock."""
        state = (self._hold_current or self._current)["states"]
        if self.spec is not None:
            dof = self.spec.arm_dof
            return {"left_arm": {"kind": "JOINT_ABS", "values": [state["arm_joint_states"][:dof]]},
                    "right_arm": {"kind": "JOINT_ABS", "values": [state["arm_joint_states"][dof:]]},
                    "left_effector": [[state["gripper_states"][0]]],
                    "right_effector": [[state["gripper_states"][1]]]}
        return {"left_arm": {"kind": "JOINT_ABS", "values": [state["arm_joint_states"][:7]]},
                "right_arm": {"kind": "JOINT_ABS", "values": [state["arm_joint_states"][7:]]},
                "left_effector": [[state["gripper_states"][0]]],
                "right_effector": [[state["gripper_states"][1]]]}

    def _keepalive_row(self):
        """The keepalive hold row; caller holds the lock. 'commanded' (robocoliseum.keepalive_hold_gripper)
        repeats the last actor gripper values instead of the measured opening, which for a held object is
        the contact width and would release the squeeze; arms stay at the measured joints."""
        row = self._measured_hold_row()
        if self.keepalive_hold_gripper == "commanded" and self._last_actor_grippers is not None:
            row["left_effector"] = [[self._last_actor_grippers[0]]]
            row["right_effector"] = [[self._last_actor_grippers[1]]]
        return row

    def terminal_reply(self):
        """Protocol-only terminal response; official loop does not execute this row."""
        with self._condition:
            return self._wire({"result": {**self._measured_hold_row(), "need_depth": True}})

    def observation(self, timeout_s=600):
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while self._current is None:
                if self.failure or self._closed:
                    raise BridgeError(self.failure or "g2_bridge_closed")
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("g2_initial_observation_timeout")
                self._condition.wait(remaining)
            return deepcopy(self._current)

    def request_open_idle(self):
        """Whether the native loop is blocked on an open request with no row pending or on the wire."""
        with self._condition:
            return (self._request_open and self._pending is None and self._inflight is None
                    and self._connected and not self._closed and self.failure is None and self.terminal is None)

    def step(self, command, *, timeout_s, cancel_flag=None, ack_grace_s=0):
        deadline = time.monotonic()+timeout_s
        row = _Row(deepcopy(command), rows=_command_rows(command))
        with self._condition:
            if self.terminal:
                raise EpisodeEnded("native_episode_ended")
            if self.failure or self._closed:
                raise BridgeError(self.failure or "g2_bridge_closed")
            # A keepalive hold on the wire is acknowledged by the next request; wait for it.
            self._condition.wait_for(lambda: not (self._inflight is not None and self._inflight.keepalive)
                                     or self.failure or self._closed or self.terminal,
                                     timeout=max(0., deadline-time.monotonic()))
            if self.terminal:
                raise EpisodeEnded("native_episode_ended")
            if self.failure or self._closed:
                raise BridgeError(self.failure or "g2_bridge_closed")
            if self._pending is not None or self._inflight is not None or not self._request_open:
                raise BridgeError("g2_action_writer_busy_or_no_request")
            if cancel_flag is not None and cancel_flag.is_set():
                raise ActionCancelled("g2_cancelled_before_dispatch")
            self._pending = row
            self._condition.notify_all()
            while not row.acknowledged:
                cancelled = cancel_flag is not None and cancel_flag.is_set()
                remaining = deadline-time.monotonic()
                if self.failure or self._closed or cancelled or remaining <= 0:
                    if not row.claimed:
                        self._pending = None
                        raise ActionCancelled("g2_cancelled_before_dispatch" if cancelled else "g2_dispatch_not_started")
                    grace = deadline+ack_grace_s-time.monotonic()
                    if (ack_grace_s and grace > 0 and not cancelled and self.failure is None
                            and not self._closed and self._connected):
                        # Deadline with the row on the wire: no further row is
                        # dispatched; the next request may still confirm this one.
                        self._condition.wait(min(grace, .05) if cancel_flag is not None else grace)
                        continue
                    # Close admission permanently: a late observation must not
                    # turn an unknown action into permission to replay it.
                    if self.failure is None and not self._closed and self._connected:
                        # The sequential session itself is intact; keep it only
                        # for finalization holds, never for actor motion.
                        self._deferred = True
                    self.failure = self.failure or "g2_unacknowledged_action"
                    self._condition.notify_all()
                    raise ExecutionUnknown(self.failure)
                self._condition.wait(min(remaining, .05) if cancel_flag is not None else remaining)
            return deepcopy(row.result)

    def _hold_ok(self):
        return (not self._closed and self._connected and self.terminal is None
                and (self.failure is None or self._deferred))

    def hold_available(self):
        """Whether finalization may still serve holds on this native session."""
        with self._condition:
            return self._hold_ok()

    def hold_observation(self):
        with self._condition:
            return deepcopy(self._hold_current or self._current)

    def begin_hold(self, row, max_rows):
        """Answer each later native request with ``row`` (at most ``max_rows`` replies;
        a multi-row ``row`` is one chunk per reply)."""
        with self._condition:
            if not self._hold_ok():
                return False
            self._hold_row, self._hold_max = deepcopy(row), max_rows
            self._holding, self.hold_status = True, "holding"
            self._condition.notify_all()
            return True

    def wait_hold(self, should_stop, idle_timeout_s, poll_s=.05):
        """Block until the hold ends; returns completed, cap_reached, transport_failed,
        aborted_signal or idle_timeout. Idle time counts from the later of hold
        start and the last native request/reply."""
        started = time.monotonic()
        with self._condition:
            while True:
                if self.terminal is not None:
                    status = "completed"
                elif self.hold_status == "terminal_hold_cap_reached":
                    status = "cap_reached"
                elif self._closed or not self._connected or self.failure and not self._deferred:
                    status = "transport_failed"
                elif should_stop():
                    status = "aborted_signal"
                elif time.monotonic() - max(started, self.last_activity_at) >= idle_timeout_s:
                    status = "idle_timeout"
                else:
                    self._condition.wait(poll_s)
                    continue
                if self._holding:
                    self._holding = False
                    self._condition.notify_all()
                if self.hold_status == "holding":
                    self.hold_status = status
                return status

    def close(self):
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify_all()


class Server:
    """One aiohttp WebSocket listener in an owned thread, no simulator access."""

    def __init__(self, bridge, host="127.0.0.1", port=8999):
        self.bridge, self.host, self.port = bridge, host, port
        self._loop = self._runner = None
        self._sockets = set()
        self._ready = threading.Event()
        self.error = None
        self._thread = threading.Thread(target=self._run, name="auriga-corobot", daemon=True)

    def start(self):
        self._thread.start()
        if not self._ready.wait(10):
            raise TimeoutError("g2_server_start_timeout")
        if self.error:
            raise RuntimeError("g2_server_start_failed") from self.error
        return self.port

    async def _handle(self, request):
        from aiohttp import web, WSMsgType
        import msgpack
        socket = web.WebSocketResponse(autoping=True, max_msg_size=64*1024*1024)
        await socket.prepare(request)
        try:
            self.bridge.connect()
        except BridgeError:
            await socket.close(code=1008, message=b"one connection per episode")
            return socket
        self._sockets.add(socket)
        incoming = asyncio.Queue(maxsize=1)
        async def read_messages():
            try:
                async for message in socket:
                    if message.type == WSMsgType.BINARY:
                        if message.data:
                            self.bridge.check_request_arrival()
                        if incoming.full():
                            raise BridgeError("g2_overlapping_inference_requests")
                        incoming.put_nowait(message.data)
                    elif (message.type == WSMsgType.TEXT and self.bridge.hosted_keepalive_control
                          and message.data == HOSTED_KEEPALIVE_MESSAGE):
                        self.bridge.request_keepalive()
            finally:
                self.bridge.disconnect()
                if not incoming.full():
                    incoming.put_nowait(None)
        reader = asyncio.create_task(read_messages())
        try:
            while True:
                data = await incoming.get()
                if data is None:
                    break
                if not data:
                    await socket.send_bytes(b"")
                    continue
                decoded = msgpack.unpackb(data, raw=False)
                if self.bridge.receive(decoded):
                    response = await asyncio.to_thread(self.bridge.next_command)
                else:
                    response = self.bridge.terminal_reply()
                await socket.send_bytes(msgpack.packb(response, use_bin_type=True))
                self.bridge.mark_sent()
        except Exception as error:
            self.bridge.disconnect(type(error).__name__ + ": " + str(error))
            await socket.close(code=1011, message=b"CoRobot session failed")
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            self._sockets.discard(socket)
            self.bridge.disconnect()
        return socket

    async def _start(self):
        from aiohttp import web
        app = web.Application()
        app.router.add_get("/", self._handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]

    def _run(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._start())
        except BaseException as error:
            self.error = error
            self._ready.set()
            self._loop.close()
            return
        self._ready.set()
        try:
            self._loop.run_forever()
        finally:
            self._loop.run_until_complete(self._runner.cleanup())
            self._loop.run_until_complete(self._loop.shutdown_default_executor())
            self._loop.close()

    def close(self):
        self.bridge.close()
        if self._loop is not None and self._loop.is_running():
            async def stop():
                for socket in tuple(self._sockets):
                    await socket.close(code=1001, message=b"episode owner closed")
            future = asyncio.run_coroutine_threadsafe(stop(), self._loop)
            try:
                future.result(timeout=5)
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=10)
        return {"server_exit_confirmed": not self._thread.is_alive(), "reader_exit_confirmed": not self._thread.is_alive()}
