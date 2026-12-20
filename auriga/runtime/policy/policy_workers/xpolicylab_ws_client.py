"""Generic XPolicyLab websocket policy client, plus the WallX (WALL-OSS) session on top of it.

Run in an interpreter that has ``numpy``, ``msgpack`` and ``websockets`` (>=12,
sync client). Harness launches it by file path with ``--stdio`` and exchanges
one JSON object per line; this module never loads a model, never touches the
simulator and never executes actions. Execution stays with Harness.

Wire protocol (XPolicyLab ``client_server/ws``; see docs/design/policy-delegation.md):

* one websocket binary message per frame, msgpack map with ``message_type``,
  ``message_id``, ``evaluation_id``, ``action_case_id``, ``trial_id``,
  ``repeat_index``, ``step``, ``sent_at`` and ``payload``;
* numpy arrays use the msgpack-numpy map ``{nd, type, kind, shape, data}``;
* request/response pairs ``hello``/``hello_ack``, ``reset``/``reset_result``,
  ``call``/``call_result``, ``trial_end``/``trial_end_ack``; failures arrive as
  ``error`` with ``{code, message, details}``.

WallX is driven exactly like its official ``deploy.eval_one_episode``: ``reset``
returns the client-held keyframe-memory state; each request is a ``call`` of
``infer`` whose observation carries ``vision``/``state``/``instruction`` plus the
``kfmem_client_state_v1`` memory fields; the response returns the full action
chunk and the updated ``kfmem_state``.

StellarVLA-Atom (``--adapter atom``; wall_x ``serving/robodojo/serve.py`` with an atom-memory checkpoint) is driven
like its own evaluation worker: each request is an ``infer`` message whose ``observation`` carries the same
``vision``/``state`` plus the task levels (``instruction`` = L3, optional ``sub_tasks`` = L2, optional ``atom_task``
= per-arm L1), ``sim_frame``, ``atom_index`` and the client-held ``atom_memory_v1`` frames; the response returns the
full action chunk and the ``atom_memory_v1`` frames to send back next time. See ``AtomSession`` for the memory.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import time
import traceback
from urllib.parse import urlsplit
import uuid

RESPONSES = {"hello": "hello_ack", "reset": "reset_result", "call": "call_result",
             "infer": "infer_result", "trial_end": "trial_end_ack", "heartbeat": "heartbeat_ack"}
POLICY_CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
STATE_KEYS = ("left_ee_pose", "right_ee_pose", "left_ee_joint_state", "right_ee_joint_state")
ACTION_DIMENSIONS = {"left_ee_pose": 7, "right_ee_pose": 7, "left_ee_joint_state": 1, "right_ee_joint_state": 1}
#: Raw head frames the WallX memory window may read (memory_client.RING_FRAMES).
RING_FRAMES = 60
#: Frames one request may advance (wall_x memory_protocol.MAX_ADVANCE).
MAX_ADVANCE = 48
_CONTEXT_KEY = re.compile(r"[A-Za-z0-9_-]{1,128}")


class PolicyServerError(RuntimeError):
    """An ``error`` frame from the policy server: ``code`` is the XPolicyLab ErrorCode."""

    def __init__(self, code, message, details=None):
        super().__init__(f"policy_server_error:{code}: {message}")
        self.code, self.details = code, details or {}


# --------------------------------------------------------------------------- codec
def _encode_numpy(value):
    import numpy as np

    if isinstance(value, np.ndarray):
        if value.dtype.kind in "OV":
            raise TypeError("object/structured numpy arrays are not supported")
        return {b"nd": True, b"type": value.dtype.str, b"kind": b"", b"shape": list(value.shape),
                b"data": np.ascontiguousarray(value).tobytes()}
    if isinstance(value, (np.bool_, np.number)):
        return {b"nd": False, b"type": value.dtype.str, b"data": value.tobytes()}
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _decode_numpy(value):
    import numpy as np

    if value.get(b"nd") is True:
        if value.get(b"kind") not in (b"", None, ""):
            raise ValueError("object/structured numpy arrays are not supported")
        return np.frombuffer(value[b"data"], dtype=np.dtype(value[b"type"])).reshape(value[b"shape"]).copy()
    if value.get(b"nd") is False and b"data" in value:
        return np.frombuffer(value[b"data"], dtype=np.dtype(value[b"type"]))[0]
    return value


def pack_frame(frame):
    import msgpack
    return msgpack.packb(frame, default=_encode_numpy, use_bin_type=True)


def unpack_frame(data):
    import msgpack
    value = msgpack.unpackb(data, raw=False, strict_map_key=False, object_hook=_decode_numpy)
    if not isinstance(value, dict):
        raise ValueError("policy_frame_must_be_map")
    return value


# --------------------------------------------------------------------------- transport
class XPolicyLabClient:
    """Synchronous single-request-in-flight client for the XPolicyLab ws server.

    No automatic reconnect or resend: a timeout or transport failure closes the
    connection, so a late response can never be attributed to a later request.
    """

    def __init__(self, url, *, evaluation_id, trial_id, action_case_id=None, timeout_s=60.0,
                 connect=None):
        parts = urlsplit(url)
        if parts.scheme not in {"ws", "wss"} or not parts.hostname:
            raise ValueError("policy_server_requires_websocket_url")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("policy_timeout_must_be_positive_and_finite")
        if connect is None:
            from websockets.sync.client import connect
        self.url, self.timeout_s = url, float(timeout_s)
        self.evaluation_id, self.trial_id, self.action_case_id = evaluation_id, trial_id, action_case_id
        self.closed = False
        self.connection = connect(url, compression=None, max_size=None, open_timeout=self.timeout_s,
                                  close_timeout=min(self.timeout_s, 5.0))
        try:
            self.hello = self.request("hello", {})["payload"]
            self.server_instance_id = self.hello.get("server_instance_id")
            self.capabilities = frozenset(str(c) for c in (self.hello.get("capabilities") or ()))
            raw_meta = self.hello.get("policy_meta")
            self.policy_meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        except BaseException:
            self.close()
            raise

    def request(self, message_type, payload, *, step=0, timeout_s=None):
        if self.closed:
            raise RuntimeError("policy_server_connection_closed")
        expected = RESPONSES[message_type]
        message_id = uuid.uuid4().hex
        frame = dict(message_type=message_type, message_id=message_id, evaluation_id=self.evaluation_id,
                     action_case_id=self.action_case_id, trial_id=self.trial_id, repeat_index=None,
                     step=int(step), sent_at=datetime.now(timezone.utc).isoformat(), payload=payload)
        deadline = time.monotonic() + (self.timeout_s if timeout_s is None else timeout_s)
        try:
            self.connection.send(pack_frame(frame))
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"policy_server_timeout_waiting_for_{expected}")
                try:
                    raw = self.connection.recv(timeout=remaining)
                except TimeoutError as error:
                    raise TimeoutError(f"policy_server_timeout_waiting_for_{expected}") from error
                if not isinstance(raw, (bytes, bytearray)):
                    raise ValueError("policy_server_sent_text_frame")
                response = unpack_frame(bytes(raw))
                if response.get("message_id") != message_id:
                    # Only one request is ever in flight on this connection.
                    raise ValueError("policy_server_response_id_mismatch")
                if response.get("message_type") == "error":
                    error = response.get("payload") or {}
                    raise PolicyServerError(error.get("code", "internal"), error.get("message", ""), error.get("details"))
                if response.get("message_type") != expected:
                    raise ValueError(f"policy_server_expected_{expected}_got_{response.get('message_type')}")
                if not isinstance(response.get("payload"), dict):
                    raise ValueError("policy_server_payload_must_be_map")
                return response
        except BaseException:
            self.close()
            raise

    def reset(self):
        return self.request("reset", {"trial_id": self.trial_id})["payload"].get("result")

    def call(self, func_name, obs=None, *, step=0):
        payload = {"func_name": func_name}
        if obs is not None:
            payload["obs"] = obs
        return self.request("call", payload, step=step)["payload"].get("result")

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.connection.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- WallX keyframe memory
def needed_ring_frames(plan, now, last_select_frame):
    """Ring frames the server reads at ``now`` (XPolicyLab policy/WallX/memory_client.py)."""
    oldest = max(0, now - int(plan["span"]))
    needed = {now}
    if plan["selection"] and now - last_select_frame >= int(plan["select_stride"]):
        start = max(0, now - int(plan["window"]))
        span = max(1, now - start)
        count = int(plan["num_candidates"])
        needed.update(min(max(start + int((i + 0.5) * span / count), oldest), now) for i in range(count))
    taps, stride = (int(v) for v in plan["short_term"])
    needed.update(max(oldest, now - k * stride) for k in range(taps, 0, -1))
    return sorted(needed)


def _ring_plan(value):
    keys = {"span", "window", "num_candidates", "select_stride", "short_term", "selection"}
    if not isinstance(value, dict) or set(value) != keys or not isinstance(value["selection"], bool):
        raise ValueError("invalid_ring_plan")
    if not isinstance(value["short_term"], (list, tuple)) or len(value["short_term"]) != 2:
        raise ValueError("invalid_ring_plan")
    numbers = [value[k] for k in ("span", "window", "num_candidates", "select_stride")] + list(value["short_term"])
    if any(type(v) is not int or v < 0 for v in numbers) or value["span"] > RING_FRAMES:
        raise ValueError("invalid_ring_plan")
    return dict(value)


class KeyframeMemoryState:
    """Client-held WallX memory for one delegation (``kfmem_client_state_v1``).

    Mirrors XPolicyLab ``policy/WallX/memory_client.KFMemClientState``: raw head
    frames are kept here, each request ships the frames the server will read and
    the server returns the retained memory frame ids.
    """

    def __init__(self, context_key, *, capacity=22):
        if not isinstance(context_key, str) or not _CONTEXT_KEY.fullmatch(context_key):
            raise ValueError("invalid_context_key")
        self.context_key, self.capacity = context_key, capacity
        self.frames, self.ring_plan = {}, None
        self.mem_frame_ids, self.mem_boxes = [], {}
        self.prev_sim_frame, self.rng_state = None, None
        self.last_sel_frame = self.consec_skip = self.dump_count = 0

    def reset(self, state):
        if (not isinstance(state, dict) or state.get("version") != 1 or state.get("prev_sim_frame") is not None
                or state.get("mem_frame_ids") != []):
            raise ValueError("invalid_kfmem_reset_state")
        self.__init__(self.context_key, capacity=self.capacity)
        self.rng_state = state.get("rng_state")

    def record_frame(self, frame, image):
        import numpy as np

        image = np.asarray(image)
        if type(frame) is not int or frame < 0:
            raise ValueError("frame_must_be_nonnegative_integer")
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) <= 0:
            raise ValueError("frame_image_must_be_uint8_hwc3")
        self.frames[frame] = np.ascontiguousarray(image).copy()

    def request_state(self, now):
        if type(now) is not int or now < 0 or (self.prev_sim_frame is not None and now <= self.prev_sim_frame):
            raise ValueError("request_frame_must_advance")
        sparse = self.ring_plan is not None
        ring = (needed_ring_frames(self.ring_plan, now, self.last_sel_frame) if sparse
                else list(range(max(0, now - RING_FRAMES), now + 1)))
        if any(frame not in self.frames for frame in ring + self.mem_frame_ids):
            raise ValueError("dense_raw_frames_or_memory_frames_missing")
        state = {"version": 1, "prev_sim_frame": self.prev_sim_frame,
                 "ring": [{"sim_frame": f, "face_view": self.frames[f]} for f in ring],
                 "mem": [{"sim_frame": f, "face_view": self.frames[f]} for f in self.mem_frame_ids],
                 "mem_boxes": {str(f): list(box) for f, box in self.mem_boxes.items()},
                 "last_sel_frame": self.last_sel_frame, "consec_skip": self.consec_skip,
                 "dump_count": self.dump_count, "rng_state": self.rng_state, "context_key": self.context_key}
        if sparse:
            state["ring_sparse"] = True
        return state

    def history(self, now):
        if self.ring_plan is not None:
            return []
        first = 1 if self.prev_sim_frame is None else self.prev_sim_frame + 1
        first = max(first, now - MAX_ADVANCE + 1)
        return [{"sim_frame": f, "face_view": self.frames[f]} for f in range(first, now + 1)]

    def accept_result(self, state):
        if not isinstance(state, dict) or state.get("version") != 1:
            raise ValueError("invalid_kfmem_state_version")
        now, ids = state.get("prev_sim_frame"), state.get("mem_frame_ids")
        if type(now) is not int or now not in self.frames or (self.prev_sim_frame is not None and now <= self.prev_sim_frame):
            raise ValueError("invalid_kfmem_response_anchor")
        if (not isinstance(ids, list) or len(ids) > self.capacity or len(set(ids)) != len(ids)
                or any(type(f) is not int or f not in self.frames or f >= now for f in ids)):
            raise ValueError("invalid_causal_memory_frame_ids")
        boxes = {}
        for key, box in (state.get("mem_boxes") or {}).items():
            if not isinstance(key, str) or not key.isdecimal() or int(key) not in ids:
                raise ValueError("memory_box_must_reference_retained_frame")
            if (not isinstance(box, (list, tuple)) or len(box) != 4 or any(type(x) is not int or not 0 <= x <= 1000 for x in box)
                    or box[0] >= box[2] or box[1] >= box[3]):
                raise ValueError("invalid_memory_box")
            boxes[int(key)] = list(box)
        counters = {}
        for name in ("last_sel_frame", "consec_skip", "dump_count"):
            value = state.get(name)
            if type(value) is not int or value < 0 or (name == "last_sel_frame" and value > now):
                raise ValueError("invalid_kfmem_counter:" + name)
            counters[name] = value
        rng = state.get("rng_state")
        if rng is not None and (not isinstance(rng, bytes) or not 0 < len(rng) <= 1 << 20):
            raise ValueError("invalid_rng_state")
        if state.get("ring_plan") is not None:
            self.ring_plan = _ring_plan(state["ring_plan"])
        self.prev_sim_frame, self.mem_frame_ids, self.mem_boxes, self.rng_state = now, list(ids), boxes, rng
        for name, value in counters.items():
            setattr(self, name, value)
        keep = set(ids) | set(range(max(0, now - RING_FRAMES), now + 1))
        self.frames = {f: image for f, image in self.frames.items() if f in keep}


def validate_actions(actions, *, minimum):
    """The WallX chunk: dicts of native EE keys, finite, at least ``minimum`` rows."""
    import numpy as np

    if not isinstance(actions, (list, tuple)) or len(actions) < minimum:
        raise ValueError(f"policy_chunk_requires_at_least_{minimum}_actions")
    rows = []
    for action in actions:
        if not isinstance(action, dict) or set(action) != set(ACTION_DIMENSIONS):
            raise ValueError("policy_action_keys_mismatch")
        row = {}
        for key, size in ACTION_DIMENSIONS.items():
            value = np.asarray(action[key], dtype=np.float64).reshape(-1)
            if value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError("policy_action_invalid_entry:" + key)
            row[key] = [float(x) for x in value]
        rows.append(row)
    return rows


class WallXSession:
    """One delegation's WallX episode: reset once, then infer at each replan boundary.

    Frames are numbered from 0 at the delegation start; every executed native
    step adds one head frame, matching the official per-step ``record_frame``.
    """

    def __init__(self, client, *, replan_steps=16, memory_capacity=22):
        if type(replan_steps) is not int or not 1 <= replan_steps <= MAX_ADVANCE:
            raise ValueError("replan_steps_must_be_1_to_48")
        self.client, self.replan_steps, self.memory_capacity = client, replan_steps, memory_capacity
        self.memory, self.task_id, self.frame, self.inferences = None, None, -1, 0

    def reset(self, *, task_id, context_key):
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("wallx_requires_task_id")
        self.memory = KeyframeMemoryState(context_key, capacity=self.memory_capacity)
        self.memory.reset(self.client.reset())
        self.task_id, self.frame, self.inferences = task_id, -1, 0

    def add_frames(self, heads, sim_steps=None):
        """``sim_steps`` is accepted for a uniform bridge call and ignored."""
        if self.memory is None:
            raise RuntimeError("wallx_session_not_reset")
        for image in heads:
            self.frame += 1
            self.memory.record_frame(self.frame, image)

    def infer(self, images, state, instruction, task_instruction=None, task_levels=None):
        """``task_instruction`` / ``task_levels`` are accepted for a uniform bridge call and ignored: WallX reads one
        instruction."""
        import numpy as np

        if self.memory is None or self.frame < 0:
            raise RuntimeError("wallx_infer_requires_recorded_frames")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("wallx_requires_nonempty_instruction")
        now = self.frame
        observation = {
            "vision": {camera: {"color": np.ascontiguousarray(images[camera], dtype=np.uint8)} for camera in POLICY_CAMERAS},
            "state": {key: np.asarray(state[key], dtype=np.float64).reshape(-1) for key in STATE_KEYS},
            "instruction": instruction, "task_id": self.task_id, "sim_frame": now,
            "kfmem_client_state_v1": self.memory.request_state(now), "kfmem_history": self.memory.history(now)}
        started = time.perf_counter()
        result = self.client.call("infer", observation, step=self.inferences)
        elapsed = time.perf_counter() - started
        if not isinstance(result, dict) or not isinstance(result.get("kfmem_state"), dict):
            raise ValueError("wallx_infer_must_return_actions_and_kfmem_state")
        rows = validate_actions(result.get("actions"), minimum=self.replan_steps)
        self.memory.accept_result(result["kfmem_state"])
        self.inferences += 1
        return dict(actions=rows, chunk_length=len(rows), sim_frame=now, inference_seconds=elapsed,
                    memory_frame_ids=list(self.memory.mem_frame_ids))


# --------------------------------------------------------------------------- StellarVLA-Atom (atom memory)
#: Short-term memory before the first response names it (wall_x.model.core.atom_memory SHORT_TERM_MAX / _STRIDE), and
#: the long-term capacity of the served checkpoint (LONG_TERM_MAX; the server shows the latest this many).
ATOM_SHORT_TERM, ATOM_STRIDE, ATOM_LONG_TERM = 15, 4, 10
INSTRUCTION_LEVELS = ("l3", "l3_l2", "model_choice")
ATOM_MEMORY = ("delegation", "episode")
GLOBAL_TASK = ("send", "omit")
ATOM_RECENT_MODES = ("auto", "explicit", "strict")


def _same_text(a, b):
    return " ".join(str(a).split()).rstrip(".").casefold() == " ".join(str(b).split()).rstrip(".").casefold()


def atom_task_levels(instruction, task_instruction, levels):
    """The Atom task levels of the fixed mappings: ``(L3 text, [L2 texts])``; L1 is never sent.

    ``l3``: the delegated instruction is the global task (L3) and nothing else is sent.
    ``l3_l2``: the episode's native task instruction is L3 and the delegated instruction is the one current
    subtask (L2); when the two are the same text (or the native text is unknown) only L3 is sent.
    """
    if levels not in ("l3", "l3_l2"):
        raise ValueError("unsupported_instruction_levels:" + str(levels))
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("atom_requires_nonempty_instruction")
    instruction = instruction.strip()
    if levels == "l3":
        return instruction, []
    if not isinstance(task_instruction, str) or not task_instruction.strip() or _same_text(instruction, task_instruction):
        return instruction, []
    return task_instruction.strip(), [instruction]


def chosen_task_levels(task_levels):
    """model_choice: ``(L3 text, [L2 text] or [], atom dict or None)`` from the gateway's ``task_levels``.

    ``atom`` requires ``left`` and ``right`` (str or None) and accepts optional boolean ``left_described`` /
    ``right_described`` flags forwarded verbatim in ``observation["atom_task"]``.
    """
    if not isinstance(task_levels, dict):
        raise ValueError("model_choice_requires_task_levels")
    global_task, sub_task, atom = task_levels.get("global_task"), task_levels.get("sub_task"), task_levels.get("atom")
    if not isinstance(global_task, str) or not global_task.strip():
        raise ValueError("atom_requires_nonempty_global_task")
    if sub_task is not None and (not isinstance(sub_task, str) or not sub_task.strip()):
        raise ValueError("invalid_sub_task")
    if atom is not None:
        allowed = {"left", "right", "left_described", "right_described"}
        if (not isinstance(atom, dict) or not {"left", "right"} <= set(atom) or not set(atom) <= allowed):
            raise ValueError("invalid_atom_task")
        for side in ("left", "right"):
            v = atom[side]
            if v is not None and (not isinstance(v, str) or not v.strip()):
                raise ValueError("invalid_atom_task")
        out_atom = {"left": atom["left"], "right": atom["right"]}
        for flag in ("left_described", "right_described"):
            if flag in atom:
                if type(atom[flag]) is not bool:
                    raise ValueError("invalid_atom_task")
                out_atom[flag] = atom[flag]
        atom = out_atom
    return global_task.strip(), ([sub_task.strip()] if sub_task else []), atom


class AtomSession:
    """StellarVLA-Atom over the XPolicyLab v1 ``infer`` message (wall_x.serving.robodojo), client-held memory.

    The Atom server (``AtomMemoryRoboDojoPolicy``) keeps no episode state. Each request carries head frames as
    ``atom_memory_v1``: ``recent`` must hold every frame ``sim_frame - stride*k`` (k = 1..15, from frame 0 on), and
    ``atoms`` lists atom first frames; the server shows as long-term memory the latest 10 of ``atoms[:-1]`` older than
    the earliest recent frame (``atoms[-1]`` is the current atom's start). Frame numbers never reach the model's prompt
    (``inject_memory(frame=None)``), so this client is free to number them; what matters is which images are shown.

    The client keeps its own clock over the head frames the policy has seen (one per executed native step) and a list
    of atom starts. A new atom starts at every call (``reset``) and whenever the gateway's ``atom_key`` changes.

    ``memory`` (per reset):

    * ``delegation``: every call is a fresh Atom episode (empty long-term memory, frames from 0) -- the earlier behaviour;
    * ``episode``: consecutive calls with the same ``episode_key`` continue one Atom episode. A call that starts on the
      native step where the previous one ended continues the same *segment*: the recent window keeps real frames and
      the previous call's atoms become long-term memory, exactly as in training. When the native step jumped (the actor
      moved the robot in between) a new segment starts: there are no real recent frames for the jump, so none are
      shown, and the frame where the previous call ended is recorded as one more atom start (the start of the actor's
      own motion). Each request then shows the ``R = min(15, frames since the segment start // 4)`` real recent frames
      of the segment and the latest earlier atom starts. With ``R < 15`` the stock server demands every frame
      ``now - 4k >= 0``, so the request is renumbered: ``now = 4R + 3``, recent frames at ``3..4R-1``, at most
      ``3 - d`` earlier atom starts (``d`` = frames since the segment start mod 4) at ``0..``; with ``R = 15`` the
      clock numbers are sent unchanged and up to 10 earlier atom starts are shown. Training draws 0..15 recent and
      0..10 long-term frames independently (``atom_dataset``), so both cases are inside its distribution.
    """

    def __init__(self, client, *, replan_steps=16, instruction_levels="l3_l2", global_task="send",
                 recent_mode="auto", allow_legacy_server=False, long_term_max=None):
        if type(replan_steps) is not int or not 1 <= replan_steps <= MAX_ADVANCE:
            raise ValueError("replan_steps_must_be_1_to_48")
        if long_term_max is not None and (type(long_term_max) is not int or not 0 <= long_term_max <= ATOM_LONG_TERM):
            raise ValueError("atom_long_term_max_must_be_0_to_10:" + str(long_term_max))
        # wall_oss.atom_long_term_max (explicit recent mode only; None = up to the server capacity, see ``plan``).
        self.long_term_max = long_term_max
        if instruction_levels not in INSTRUCTION_LEVELS:
            raise ValueError("unsupported_instruction_levels:" + str(instruction_levels))
        if global_task not in GLOBAL_TASK or (global_task == "omit" and instruction_levels != "model_choice"):
            raise ValueError("atom_global_task_omit_requires_instruction_levels_model_choice:" + str(global_task))
        if recent_mode not in ATOM_RECENT_MODES:
            raise ValueError("unsupported_atom_recent_mode:" + str(recent_mode))
        self.client, self.replan_steps, self.instruction_levels = client, replan_steps, instruction_levels
        hello = getattr(client, "hello", None)
        self._has_hello = isinstance(hello, dict)
        raw_caps = getattr(client, "capabilities", None)
        if raw_caps is None and self._has_hello:
            raw_caps = hello.get("capabilities")
        self.server_capabilities = frozenset(str(c) for c in (raw_caps or ()))
        raw_meta = getattr(client, "policy_meta", None)
        if raw_meta is None and self._has_hello:
            raw_meta = hello.get("policy_meta")
        self.policy_meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        self.recent_mode_requested = recent_mode
        self.allow_legacy_server = bool(allow_legacy_server)
        if self._has_hello and not self.allow_legacy_server:
            if global_task == "omit" and "omit_global_task" not in self.server_capabilities:
                raise ValueError("policy_server_missing_capability:omit_global_task")
            if recent_mode == "explicit" and "explicit_recent_v1" not in self.server_capabilities:
                raise ValueError("policy_server_missing_capability:explicit_recent_v1")
        if recent_mode == "explicit":
            self.effective_recent_mode = "explicit"
        elif recent_mode == "strict":
            self.effective_recent_mode = "strict"
        else:
            self.effective_recent_mode = "explicit" if "explicit_recent_v1" in self.server_capabilities else "strict"
        # 'omit': the request still carries the native text as its instruction (the server rejects an empty one) and
        # adds omit_global_task, so the server leaves the Global Task line out of the model's prompt.
        self.omit_global_task = global_task == "omit"
        self.task_id, self.episode_key, self.memory_mode, self.inferences = None, None, "delegation", 0
        self.short_term = int(self.policy_meta.get("short_term", ATOM_SHORT_TERM))
        self.stride = int(self.policy_meta.get("stride", ATOM_STRIDE))
        self.capacity = int(self.policy_meta.get("capacity", ATOM_LONG_TERM))
        self._fresh()

    def _fresh(self):
        self.frames = {}            # clock -> head image (pruned to what a later request can show)
        self.clock = -1             # clock of the latest head frame
        self.last_sim = None        # native step of the latest head frame (None: unknown)
        self.segment_start = None   # clock where the current contiguous segment began
        self.atom_starts = []       # clocks of atom first frames, oldest first; the last is the current atom
        self.atom_index = -1
        self.atom_key = None
        self.new_call = False
        self.continued = False
        self.call_frames = 0
        self.handback = None        # explicit mode: clock where a continued call handed the robot back (one start)
        self.step_ticks = None      # explicit mode: simulator ticks per frame id of the latest capture (None: 1)
        self._last_infer_snapshot = None  # non-mutating counterfactual probe snapshot of the latest normal infer

    def reset(self, *, task_id, context_key=None, memory="delegation", episode_key=None):
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("atom_requires_task_id")
        if memory not in ATOM_MEMORY:
            raise ValueError("unsupported_atom_memory:" + str(memory))
        state = self.client.reset()
        if (not isinstance(state, dict) or state.get("version") != 1 or state.get("atom_index") is not None
                or state.get("atoms") != [] or state.get("recent") != []):
            raise ValueError("invalid_atom_reset_state")
        keep = (memory == "episode" and isinstance(episode_key, str) and episode_key
                and self.memory_mode == "episode" and episode_key == self.episode_key and task_id == self.task_id
                and self.clock >= 0)
        if not keep:
            self._fresh()
            self.short_term = int(self.policy_meta.get("short_term", ATOM_SHORT_TERM))
            self.stride = int(self.policy_meta.get("stride", ATOM_STRIDE))
            self.capacity = int(self.policy_meta.get("capacity", ATOM_LONG_TERM))
        self.task_id, self.episode_key, self.memory_mode, self.inferences = task_id, episode_key, memory, 0
        self.new_call, self.atom_key, self.continued, self.call_frames = True, None, bool(keep), 0
        # Explicit mode: the last frame of the previous call (its true last frame once the harness has merged the final
        # chunk's frames with ``add_tail_frames``) is where the policy handed the robot back. If this call delivers a
        # newer frame before its first inference, the robot moved without the policy and that frame becomes one atom
        # start (see ``infer``; captures without step_ticks keep the gap rule in ``add_frames``).
        self.handback = self.clock if keep else None
        self._last_infer_snapshot = None

    def add_frames(self, heads, sim_steps=None, *, history=False, step_ticks=None):
        """Head frames of executed steps; ``sim_steps`` (native step of each frame) when known.

        ``history=True`` marks head-only ring-buffer prefix captures (already-recorded steps <= ``self.last_sim`` are
        skipped rather than treated as new executed frames).

        ``step_ticks`` (explicit mode): simulator ticks per policy/control step of ``sim_steps`` (RoboDojo counts
        physics ticks, 10 per control step). Frame ids are ``sim_step // step_ticks``, the unit of the server's recent
        stride; None behaves as 1. With ``step_ticks`` given, a frame whose id is not newer than the latest recorded
        one is skipped (stale ring frames); without it such frames keep the synthetic renumbering below.
        """
        import numpy as np

        if self.task_id is None:
            raise RuntimeError("atom_session_not_reset")
        if sim_steps is not None and len(sim_steps) != len(heads):
            raise ValueError("capture_sim_steps_length_mismatch")
        explicit = self.effective_recent_mode == "explicit"
        ticks = None
        if step_ticks is not None:
            if isinstance(step_ticks, bool) or int(step_ticks) != step_ticks or int(step_ticks) < 1:
                raise ValueError("capture_step_ticks_must_be_positive_int")
            ticks = int(step_ticks)
            if explicit:
                self.step_ticks = ticks
        for index, image in enumerate(heads):
            image = np.asarray(image)
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) <= 0:
                raise ValueError("frame_image_must_be_uint8_hwc3")
            step = None if sim_steps is None else int(sim_steps[index])
            # Tick-unit fix (A), commit 0aad5c5. RoboDojo's sim_step counts physics ticks, 10 per control step, while
            # the continuity test below and plan()'s `now - stride*k` lookup count control steps. In the smoke run of
            # 2026-12-05 (Auriga abbb13b, Atom server 9a7cbcb, hang_mugs l0 / organize_table l1) every frame was
            # therefore a gap: the Recent view was empty on 33 of 33 inferences and the long-term list held the 10
            # frames right before the current one (at sim_step 160 the memory ids were 50..150). The unit test of the
            # time spaced frames 1 tick apart, so it could not see this. With ids in control steps, replaying the same
            # sequences gives 15 recent frames at the first inference of a call after actor motion and 4/8/12/15
            # recent frames inside a call.
            if explicit and step is not None and ticks is not None:
                step //= ticks  # simulator ticks -> policy/control steps (the frame id unit)
            first_of_continued_call = self.continued and self.call_frames == 0
            if history and step is not None and self.last_sim is not None and step <= self.last_sim:
                continue
            # Tick-unit fix (B), commit 0aad5c5: with step_ticks known, a frame whose id is not newer than the latest
            # held one is a stale ring frame (the worker and harness rings keep frames the session already holds, e.g.
            # control steps 57..119 at a call starting after 152 in the unit test); it is skipped. Without step_ticks
            # (relative sim_steps 0..N-1 of other backends) the synthetic renumbering below is kept unchanged.
            if explicit and ticks is not None and step is not None and self.clock >= 0 and step <= self.clock:
                continue  # stale frame (already held or older than the latest): never given a made-up id
            self.call_frames += 1
            if explicit and step is not None:
                if first_of_continued_call and self.last_sim is not None and step == self.last_sim:
                    continue
                if self.clock < 0:
                    self.segment_start = step
                    self.clock = step
                elif step > self.clock:
                    if step > self.clock + self.stride:
                        # Real discontinuity (no frame on the stride grid in between): begin a new contiguous segment
                        # at the real step id (the Recent view never bridges it). A gap never creates an atom start
                        # by itself when the capture carries step_ticks: the hand-back start is added explicitly in
                        # ``infer``. Evidence (2026-12-05 smoke): with the tick-unit conversion alone, each sparse
                        # history frame (the harness ring holds one per ~5 control steps) opened a gap and became an
                        # atom start (hang_mugs second call: ticks 930, 980, 1080 ... 1380); commit 0aad5c5 then
                        # limited it to the frame the previous call ended on, once per call, which still depended on
                        # a gap (organize_table third call: no gap, so no hand-back start although the actor moved).
                        # Captures without step_ticks keep that 0aad5c5 gap rule unchanged.
                        if ticks is None:
                            handback, self.handback = self.handback, None
                            if handback is not None and self.atom_starts and self.atom_starts[-1] < handback:
                                self.atom_starts.append(handback)
                        self.segment_start = step
                    self.clock = step
                else:
                    # Synthetic capture with relative/reset sim_steps (e.g. 0..N-1) within the same call.
                    self.clock += 1
                if self.segment_start is None:
                    self.segment_start = self.clock
                self.frames[self.clock] = np.ascontiguousarray(image).copy()
                self.last_sim = step
                continue
            if first_of_continued_call:
                # Within a call the captures are consecutive executed steps; only where a continued call starts can
                # the robot have moved without the policy. Compare native steps there (unknown counts as a jump).
                known = step is not None and self.last_sim is not None
                if known and step == self.last_sim:
                    continue  # the call starts on the native step the previous one ended on: the same frame
                if not (known and step == self.last_sim + 1):
                    # A new segment; the last frame the policy saw starts the actor's own motion.
                    if self.atom_starts and self.atom_starts[-1] != self.clock:
                        self.atom_starts.append(self.clock)
                    self.segment_start = self.clock + 1
            self.clock += 1
            if self.segment_start is None:
                self.segment_start = self.clock
            self.frames[self.clock] = np.ascontiguousarray(image).copy()
            self.last_sim = step

    def add_tail_frames(self, heads, sim_steps, *, step_ticks):
        """Head frames of the rows a call executed after its last inference (the final chunk), merged at the call end.

        Explicit mode with ``step_ticks`` only, and only after an inference of the current call; otherwise nothing is
        recorded (strict/legacy sessions and captures without step_ticks behave exactly as before). Returns the number
        of new frames.
        """
        if (self.effective_recent_mode != "explicit" or step_ticks is None or sim_steps is None
                or self.task_id is None or self.inferences == 0):
            return 0
        before = self.clock
        self.add_frames(heads, sim_steps, step_ticks=step_ticks)
        return sum(1 for clock in self.frames if clock > before)

    def _levels(self, instruction, task_instruction, task_levels):
        if self.instruction_levels == "model_choice":
            return chosen_task_levels(task_levels)
        global_task, sub_tasks = atom_task_levels(instruction, task_instruction, self.instruction_levels)
        return global_task, sub_tasks, None

    def plan(self):
        """``(sim_frame, recent [(id, clock)], long_term [(id, clock)], current (id, clock))`` for the next request."""
        now, start = self.clock, self.segment_start
        current = self.atom_starts[-1]
        if self.effective_recent_mode == "explicit":
            # Explicit mode (explicit_recent_v1): real monotonic frame IDs, exact stride-spaced recent chain within
            # the current contiguous segment, and full long-term capacity (up to self.capacity) without fake 4R+3
            # renumbering or modulo-4 [M_j] vanishing.
            recent = []
            for k in range(1, self.short_term + 1):
                candidate = now - self.stride * k
                if candidate < start or candidate not in self.frames:
                    break
                recent.append(candidate)
            recent.reverse()
            boundary = recent[0] if recent else now
            earlier = [c for c in self.atom_starts[:-1] if c < boundary]
            if self.long_term_max is None:
                shown = earlier[-self.capacity:]
            else:
                # wall_oss.atom_long_term_max: at most this many long-term frames (earlier atom starts and hand-back
                # frames), the most recent ones; the current atom start (``current``) and the Recent view are not
                # counted and always sent. Evidence (2026-12-05, 180-case benchmark in which only the Atom policy moves
                # the arms, harness 0c08a93 vs the previous harness): 70/180 solved vs 79 and 80, with equal grasp
                # rates; the loss came after the grasp, in later calls of an episode. In 13.4% of later calls (40/298)
                # the arm told to move travelled < 3 cm in the first 32 policy steps (4.8% and 2.1% in the two
                # previous-harness runs), and within the 0c08a93 run that rate rose with the long-term frames sent at
                # the call start: 1 frame 2.9%, 2-3 frames 11%, 4 or more 27.6%. This client sends every earlier atom
                # start plus hand-back frames up to the server capacity (10); the previous client effectively sent
                # about 3. The cap bounds that number without changing which frames are eligible.
                limit = min(self.capacity, self.long_term_max)
                shown = earlier[max(0, len(earlier) - limit):] if limit > 0 else []
            return (now, [(c, c) for c in recent], [(c, c) for c in shown], (current, current))
        count = min(self.short_term, (now - start) // self.stride)
        recent = [now - self.stride * k for k in range(count, 0, -1)]
        boundary = recent[0] if recent else now
        earlier = [c for c in self.atom_starts[:-1] if c < boundary]
        if count == self.short_term or not earlier:
            # Clock numbers already satisfy the server: every frame now - stride*k >= 0 it demands is in the segment
            # (a full window, or a fresh episode whose segment starts at clock 0).
            if count < self.short_term and start != 0:
                offset = start  # no earlier atom to show: renumber the segment from 0
            else:
                offset = 0
            shown = earlier[-self.capacity:] if offset == 0 else []
            ids = {c: c - offset for c in shown}
        else:
            # Partial window after a segment start: now -> stride*count + (stride-1); room for stride-1-d older frames.
            d = (now - start) - self.stride * count
            offset = now - (self.stride * count + self.stride - 1)
            slots = max(0, self.stride - 1 - d)
            shown = earlier[-slots:] if slots else []
            ids = {c: i for i, c in enumerate(shown)}
        place = lambda c: c - offset  # noqa: E731
        return (place(now), [(place(c), c) for c in recent], [(ids[c], c) for c in shown], (place(current), current))

    def infer(self, images, state, instruction, task_instruction=None, task_levels=None, *, mc_remaining_steps=None,
              mc_prompt=None, counterfactual=False):
        import numpy as np

        if self.task_id is None or self.clock < 0:
            raise RuntimeError("atom_infer_requires_recorded_frames")
        if mc_prompt not in (None, "l2_only", "as_sent"):
            raise ValueError("invalid_atom_mc_prompt")
        if mc_prompt is not None and mc_remaining_steps is None:
            raise ValueError("atom_mc_prompt_requires_mc_remaining_steps")
        per_call_omit = task_levels.get("omit_global_task") if isinstance(task_levels, dict) else None
        if per_call_omit is not None and type(per_call_omit) is not bool:
            raise ValueError("invalid_omit_global_task")
        omit = self.omit_global_task if per_call_omit is None else per_call_omit
        if mc_remaining_steps is None:
            global_task, sub_tasks, atom = self._levels(instruction, task_instruction, task_levels)
        elif mc_prompt == "as_sent":
            # wall_oss.atom_mc_prompt = as_sent: score the request exactly as it is sent without scoring (levels and
            # per-call omit flag untouched, current L1 included). The server's judge takes the current L2 from the
            # one-element sub_tasks, so a request without one is refused here.
            if type(mc_remaining_steps) is not int or mc_remaining_steps <= 0:
                raise ValueError("invalid_mc_native_budget")
            global_task, sub_tasks, atom = self._levels(instruction, task_instruction, task_levels)
            if (not isinstance(sub_tasks, (list, tuple)) or len(sub_tasks) != 1 or not isinstance(sub_tasks[0], str)
                    or not sub_tasks[0].strip()):
                raise ValueError("atom_l2_mc_requires_current_subtask")
        else:
            if type(mc_remaining_steps) is not int or mc_remaining_steps <= 0:
                raise ValueError("invalid_mc_native_budget")
            # The judge reads the same KV as the candidate. Give that forward
            # exactly the current Sub Task, including in the required wire text.
            subtask = None
            if self.instruction_levels == "model_choice" and isinstance(task_levels, dict):
                if task_levels.get("atom") is not None:
                    raise ValueError("atom_l2_mc_requires_l2_only_prompt")
                subtask = task_levels.get("sub_task")
            elif self.instruction_levels == "l3_l2":
                _, subtasks = atom_task_levels(instruction, task_instruction, self.instruction_levels)
                if subtasks:
                    subtask = subtasks[0]
            if not isinstance(subtask, str) or not subtask.strip():
                raise ValueError("atom_l2_mc_requires_current_subtask")
            global_task, sub_tasks, atom, omit = subtask.strip(), [subtask.strip()], None, True
        if omit and self._has_hello and not self.allow_legacy_server and "omit_global_task" not in self.server_capabilities:
            raise ValueError("policy_server_missing_capability:omit_global_task")
        if omit and not sub_tasks and atom is None:
            raise ValueError("atom_omit_global_task_requires_a_sub_task_or_atom_task")
        if counterfactual:
            # Non-mutating counterfactual probe (e.g. Chunk-0 arm-swap arbitration): reuse the exact pre-pruning
            # memory & atom_index snapshot from the primary inference at this frame without mutating session state.
            snap = self._last_infer_snapshot
            if snap is not None:
                now = snap["now"]
                atom_idx = snap["atom_index"]
                atoms = snap["atoms"]
                recent_payload = snap["recent"]
                recent_ids = list(snap["recent_ids"])
                long_term_clocks = list(snap["long_term_clocks"])
                eff_recent_mode = snap["effective_recent_mode"]
                ep_continued = snap["continued"]
            else:
                if not self.atom_starts:
                    now = self.clock
                    atom_idx = max(0, self.atom_index)
                    if self.clock not in self.frames:
                        raise ValueError("atom_memory_frames_missing")
                    atoms = [{"sim_frame": now, "face_view": self.frames[self.clock]}]
                    recent_payload = []
                    recent_ids = []
                    long_term_clocks = []
                else:
                    now, recent, long_term, current = self.plan()
                    if any(clock not in self.frames for _, clock in recent + long_term + [current]):
                        raise ValueError("atom_memory_frames_missing")
                    atom_idx = max(0, self.atom_index)
                    atoms = [{"sim_frame": i, "face_view": self.frames[c]} for i, c in long_term + [current]]
                    recent_payload = [{"sim_frame": i, "face_view": self.frames[c]} for i, c in recent]
                    recent_ids = [i for i, _ in recent]
                    long_term_clocks = [c for _, c in long_term]
                eff_recent_mode = self.effective_recent_mode
                ep_continued = self.continued
        else:
            key = task_levels.get("atom_key") if isinstance(task_levels, dict) else None
            if self.new_call and self.handback is not None and self.step_ticks is not None:
                # Explicit hand-back start (explicit mode, captures with step_ticks). The call's frames delivered before
                # its first inference include one newer than the frame the previous call ended on: the robot moved without
                # the policy, so that last frame starts one atom (the actor's own motion). Nothing is added when the call
                # starts on that same frame. Evidence (2026-12-05 smoke, organize_table l1): the final chunk's frames never
                # reached the session, so the third call began with 11 recent frames instead of 15 (control steps 228 and
                # 232 missing) and the gap-based rule of 0aad5c5 recorded no hand-back start although the actor had moved.
                # With the final chunk merged at the call end (``add_tail_frames``) the session knows the true last frame.
                handback, self.handback = self.handback, None
                if self.clock > handback and self.atom_starts and self.atom_starts[-1] < handback:
                    self.atom_starts.append(handback)
            if self.new_call or (key is not None and key != self.atom_key):
                if not self.atom_starts or self.atom_starts[-1] != self.clock:
                    self.atom_starts.append(self.clock)
                self.atom_index += 1
                self.new_call, self.atom_key = False, key
            now, recent, long_term, current = self.plan()
            if any(clock not in self.frames for _, clock in recent + long_term + [current]):
                raise ValueError("atom_memory_frames_missing")
            atom_idx = self.atom_index
            atoms = [{"sim_frame": i, "face_view": self.frames[c]} for i, c in long_term + [current]]
            recent_payload = [{"sim_frame": i, "face_view": self.frames[c]} for i, c in recent]
            recent_ids = [i for i, _ in recent]
            long_term_clocks = [c for _, c in long_term]
            eff_recent_mode = self.effective_recent_mode
            ep_continued = self.continued
        memory = {"version": 1, "atom_index": atom_idx, "atoms": atoms, "recent": recent_payload}
        if eff_recent_mode == "explicit":
            memory["recent_mode"] = "explicit"
        if not counterfactual:
            self._last_infer_snapshot = dict(
                now=now, atom_index=atom_idx, atoms=atoms, recent=recent_payload,
                recent_ids=recent_ids, long_term_clocks=long_term_clocks,
                effective_recent_mode=eff_recent_mode, continued=ep_continued,
            )
        observation = {
            "vision": {camera: {"color": np.ascontiguousarray(images[camera], dtype=np.uint8)} for camera in POLICY_CAMERAS},
            "state": {key: np.asarray(state[key], dtype=np.float64).reshape(-1) for key in STATE_KEYS},
            "instruction": global_task, "task_id": self.task_id, "sim_frame": now, "atom_index": atom_idx,
            "atom_memory_v1": memory}
        if sub_tasks:
            observation["sub_tasks"] = list(sub_tasks)
        if atom is not None:
            observation["atom_task"] = dict(atom)
        if omit:
            observation["omit_global_task"] = True
        if mc_remaining_steps is not None:
            observation["atom_l2_mc_v1"] = {"remaining_steps": mc_remaining_steps}
            if mc_prompt == "as_sent":
                observation["atom_l2_mc_v1"]["prompt"] = "as_sent"
        started = time.perf_counter()
        result = self.client.request("infer", {"observation": observation}, step=self.inferences)["payload"]
        elapsed = time.perf_counter() - started
        returned = result.get("atom_memory_v1")
        if not isinstance(returned, dict) or returned.get("version") != 1 or returned.get("atom_index") != atom_idx:
            raise ValueError("atom_infer_must_return_actions_and_atom_memory_v1")
        sent = {item["sim_frame"] for item in atoms}
        ids, count, stride = returned.get("atom_frame_ids"), returned.get("recent_frames"), returned.get("recent_stride")
        if not isinstance(ids, list) or len(set(ids)) != len(ids) or any(type(f) is not int or f not in sent for f in ids):
            raise ValueError("invalid_atom_frame_ids")
        if type(count) is not int or type(stride) is not int or not 0 <= count <= 64 or not 1 <= stride <= 16:
            raise ValueError("invalid_atom_recent_window")
        rows = validate_actions(result.get("actions"), minimum=self.replan_steps)
        mc_score = {}
        if mc_remaining_steps is not None:
            q = result.get("q_l2")
            if type(q) not in (int, float) or not 0 <= q <= 1:
                raise ValueError("missing_or_invalid_atom_q_l2")
            mc_score["q_l2"] = float(q)
            if mc_prompt == "as_sent":
                # What the scored forward read: whether the Global Task line was in the prompt (l2_only: never).
                mc_score["l3_sent"] = not omit
            ode_cv = result.get("ode_vel_cv")
            if ode_cv is None and isinstance(result.get("atom_mc"), dict):
                ode_cv = result["atom_mc"].get("ode_vel_cv")
            if type(ode_cv) in (int, float) and math.isfinite(ode_cv):
                mc_score["ode_vel_cv"] = float(ode_cv)
        if not counterfactual:
            self.short_term, self.stride = count, stride
            self.inferences += 1
            # Keep what a later request (clock > now) can still show: the latest atom starts and the recent window.
            keep = set(self.atom_starts[-(self.capacity + 2):])
            self.atom_starts = self.atom_starts[-(self.capacity + 2):]
            oldest = self.clock - count * stride
            self.frames = {c: image for c, image in self.frames.items() if c in keep or c > oldest}
        levels = dict(l3=global_task, l2=list(sub_tasks), l1=atom)
        if omit:
            # The server omits the Global Task line from the model's prompt.
            levels.update(l3=None, global_task_omitted=True, instruction_sent=global_task)
        # Explicit mode: frame ids (sim_frame, recent_frame_ids, long_term_frames) are in units of step_ticks
        # simulator ticks; multiply by it to get the simulator step. Reported since commit 0aad5c5 so that recorded
        # inferences can be audited (before it, recorded ids were ticks while the server stride was control steps).
        ticks = dict(step_ticks=self.step_ticks or 1) if eff_recent_mode == "explicit" else {}
        # wall_oss.atom_long_term_max set: the cap applied to this request (None in strict mode, where it is unused).
        cap = dict(long_term_max=self.effective_long_term_max()) if self.long_term_max is not None else {}
        cf_flag = dict(counterfactual=True) if counterfactual else {}
        return dict(actions=rows, chunk_length=len(rows), sim_frame=now, inference_seconds=elapsed,
                    memory_frame_ids=list(ids), recent_frame_ids=recent_ids, atom_index=atom_idx,
                    long_term_frames=long_term_clocks, episode_continued=ep_continued,
                    recent_mode=eff_recent_mode, task_levels=levels, **ticks, **cap, **mc_score, **cf_flag)

    def effective_long_term_max(self):
        """The long-term frame cap in force: min(wall_oss.atom_long_term_max, server capacity) in explicit mode; None
        when no cap is set or in strict mode (the cap applies to the explicit mode only)."""
        if self.long_term_max is None or self.effective_recent_mode != "explicit":
            return None
        return min(self.capacity, self.long_term_max)


# --------------------------------------------------------------------------- stdio bridge
def load_capture(path, *, with_step_ticks=False):
    """Read one worker capture npz: head frames and (for full captures) the final three-camera RGB + EE state.

    ``with_step_ticks=True`` appends the capture's ``step_ticks`` (simulator ticks per control step; None when the
    capture does not carry it) to the returned tuple.
    """
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        heads = list(data["head"])
        has_final = ("final_" + POLICY_CAMERAS[0]) in data.files and ("state_" + STATE_KEYS[0]) in data.files
        images = {camera: data["final_" + camera] for camera in POLICY_CAMERAS} if has_final else None
        state = {key: data["state_" + key] for key in STATE_KEYS} if has_final else None
        sim_steps = [int(step) for step in data["sim_steps"]] if "sim_steps" in data.files else None
        step_ticks = int(data["step_ticks"]) if "step_ticks" in data.files else None
    if with_step_ticks:
        return heads, images, state, sim_steps, step_ticks
    return heads, images, state, sim_steps


def serve(session, client, lines, emit):
    for line in lines:
        request = json.loads(line)
        operation = request.get("op")
        if operation == "reset":
            extra = {key: request[key] for key in ("memory", "episode_key") if request.get(key) is not None}
            session.reset(task_id=request["task_id"], context_key=request["context_key"], **extra)
            emit(dict(status="reset", server_instance_id=client.server_instance_id))
        elif operation == "infer":
            images = state = None
            is_counterfactual = bool(request.get("counterfactual"))
            for path in request["capture_paths"]:
                # step_ticks travels with every capture (commit 0aad5c5): without it the session compared tick ids
                # with a control-step stride (2026-12-05 smoke: Recent view empty on 33 of 33 inferences).
                heads, cap_images, cap_state, sim_steps, step_ticks = load_capture(path, with_step_ticks=True)
                is_history = cap_images is None or cap_state is None
                if not is_counterfactual:
                    if isinstance(session, AtomSession):
                        session.add_frames(heads, sim_steps, history=is_history, step_ticks=step_ticks)
                    else:
                        session.add_frames(heads, sim_steps)
                if not is_history:
                    images, state = cap_images, cap_state
            if images is None:
                raise ValueError("wallx_infer_requires_a_capture")
            mc = {key: request[key] for key in ("mc_remaining_steps", "mc_prompt") if key in request}
            if is_counterfactual and isinstance(session, AtomSession):
                mc["counterfactual"] = True
            emit(dict(status="inference_completed", **session.infer(images, state, request["instruction"],
                                                                     request.get("task_instruction"),
                                                                     request.get("task_levels"), **mc)))
        elif operation == "tail_frames":
            # Call end (Atom, explicit mode): merge the head frames of the final chunk, whose capture is otherwise
            # discarded, so the next call finds now - 4, now - 8, ... and the true hand-back frame. Best effort: a
            # failure is reported in the reply and never ends the bridge.
            added, error = 0, None
            try:
                if isinstance(session, AtomSession) and session.effective_recent_mode == "explicit":
                    for path in request["capture_paths"]:
                        heads, _, _, sim_steps, step_ticks = load_capture(path, with_step_ticks=True)
                        added += session.add_tail_frames(heads, sim_steps, step_ticks=step_ticks)
            except Exception as failure:
                error = f"{type(failure).__name__}: {failure}"[:300]
            reply = dict(status="tail_frames_added", added=added, last_frame=getattr(session, "clock", None))
            if error is not None:
                reply["error"] = error
            emit(reply)
        elif operation == "close":
            emit(dict(status="closed"))
            return
        else:
            raise ValueError(f"unsupported_operation:{operation}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--replan-steps", type=int, default=16)
    parser.add_argument("--memory-capacity", type=int, default=22)
    parser.add_argument("--evaluation-id", default="auriga")
    parser.add_argument("--trial-id", default="auriga-delegation")
    parser.add_argument("--adapter", choices=("wallx", "atom"), default="wallx")
    parser.add_argument("--instruction-levels", choices=INSTRUCTION_LEVELS, default="l3_l2",
                        help="atom adapter: how the delegated text maps onto the task levels (model_choice: the "
                             "gateway sends L3/L2/L1 with every request)")
    parser.add_argument("--atom-global-task", choices=GLOBAL_TASK, default="send",
                        help="atom adapter, model_choice only: 'omit' marks every infer request omit_global_task, so "
                             "the server leaves the Global Task (L3) out of the prompt; the native text is still sent "
                             "as the request's instruction")
    parser.add_argument("--atom-recent-mode", choices=ATOM_RECENT_MODES, default="auto",
                        help="atom adapter: 'explicit' requires explicit_recent_v1 capability, 'auto' uses explicit "
                             "when advertised else strict, 'strict' forces legacy strict mode")
    parser.add_argument("--atom-long-term-max", type=int, default=None,
                        help="atom adapter, explicit recent mode: send at most this many long-term memory frames (0..10, "
                             "the most recent ones; the current atom start is always sent); default: the server capacity")
    parser.add_argument("--allow-legacy-server", action="store_true", default=False,
                        help="allow running against legacy servers missing v2 hello_ack capabilities")
    parser.add_argument("--stdio", action="store_true", required=True)
    args = parser.parse_args(argv)
    out = sys.stdout

    def emit(value):
        out.write(json.dumps(value, allow_nan=False) + "\n")
        out.flush()

    client = None
    try:
        sys.stdout = sys.stderr  # third-party prints must never corrupt the JSON channel
        client = XPolicyLabClient(args.server_url, evaluation_id=args.evaluation_id, trial_id=args.trial_id,
                                  timeout_s=args.timeout)
        if args.adapter == "atom":
            session = AtomSession(client, replan_steps=args.replan_steps, instruction_levels=args.instruction_levels,
                                  global_task=args.atom_global_task, recent_mode=args.atom_recent_mode,
                                  allow_legacy_server=args.allow_legacy_server, long_term_max=args.atom_long_term_max)
            extra = dict(instruction_levels=args.instruction_levels, recent_mode=session.effective_recent_mode)
            if args.atom_global_task != "send":
                extra["atom_global_task"] = args.atom_global_task
            if args.atom_long_term_max is not None:
                # Only when set, so the default ready line stays unchanged: the requested cap and the one in force.
                extra.update(atom_long_term_max=args.atom_long_term_max,
                             long_term_max=session.effective_long_term_max())
        else:
            session = WallXSession(client, replan_steps=args.replan_steps, memory_capacity=args.memory_capacity)
            extra = {}
        emit(dict(status="ready", protocol="xpolicylab-ws", policy_adapter="Atom" if args.adapter == "atom" else "WallX",
                  server=client.hello.get("server"), server_instance_id=client.server_instance_id,
                  capabilities=sorted(getattr(client, "capabilities", ())),
                  policy_meta=dict(getattr(client, "policy_meta", {})),
                  replan_steps=args.replan_steps, **extra))
        serve(session, client, sys.stdin, emit)
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        emit(dict(status="error", error=f"{type(error).__name__}: {error}",
                  code=getattr(error, "code", None)))
        return 1
    finally:
        sys.stdout = out
        if client is not None:
            client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
