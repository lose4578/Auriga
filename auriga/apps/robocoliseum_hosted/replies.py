"""The relay's own CoRobot replies: hold rows and terminal replies, never an error envelope.

These are used only when the episode's Auriga process cannot answer a request in time
or at all (startup, a refused robot, a dead or stalled process). Shapes follow
``challenge-route-inference`` ``references/protocol.md``:

- hold (section 4): one ``JOINT_ABS`` row per arm holding the measured joints, and per
  effector the last effector row the episode itself sent (else the measured values;
  holding the measured opening of a held object would release the squeeze). No waist,
  head or wheels channel, so Rubik and fixed-base runtimes accept it.
  ``need_depth: true`` keeps the main Isaac client's depth on for the next request.
- hold-only (``hosted_hold_only`` in a robot's profile, :func:`.episode.hold_only_profiles`): the same hold
  repeated over ``hosted_hold_rows`` rows, the agent's whole answer for every frame of such a session (pinned to the
  episode's first frame by the session, :func:`arm_distance` decides a re-anchor).
- first-stage carry limit (``--newton-first-stage``, :func:`limit_carry_speed`): the episode's own chunk with the arm
  rows of a side whose hand is closed slowed to at most ``CARRY_MAX_STEP_RAD`` per row (same row count).
- terminal (section 6): main Isaac accepts only the agent2act no-action termination
  (``protocol_version`` 1, no action channel keys); native Newton and MuJoCo Rubik accept
  a terminal-only ``{episode_done: true}``; libuipc requires actions, so it gets a hold.
"""
from __future__ import annotations

import math

import msgpack

TERMINAL_ONLY_RUNTIMES = ("newton", "mujoco")


def _vector(value):
    if not isinstance(value, (list, tuple)) or not value:
        return None
    if not all(type(item) in (int, float) and math.isfinite(item) for item in value):
        return None
    return [float(item) for item in value]


def _last_effector(reply, side, width):
    result = reply.get("result") if isinstance(reply, dict) else None
    rows = result.get(side + "_effector") if isinstance(result, dict) else None
    if not isinstance(rows, list) or not rows:
        return None
    row = _vector(rows[-1])
    return row if row is not None and len(row) == width else None


def hold(request, *, arm_dof=None, effector_width=None, last_reply=None, rows=1):
    """A hold reply for ``request`` (a decoded CoRobot request), or None without a usable state.

    ``rows`` (int, default 1): how many identical rows each channel carries; the hold-only policy
    (``hold_only``) sends a long chunk so the simulator advances many physics steps per request."""
    if type(rows) is not int or rows < 1:
        raise ValueError("hold_rows_must_be_a_positive_integer")
    params = request.get("params") if isinstance(request, dict) else None
    states = params.get("states") if isinstance(params, dict) else None
    if not isinstance(states, dict):
        return None
    arms, grippers = _vector(states.get("arm_joint_states")), _vector(states.get("gripper_states"))
    if arms is None or grippers is None or len(arms) % 2 or len(grippers) % 2:
        return None
    dof = arm_dof or len(arms) // 2
    width = effector_width or len(grippers) // 2
    if len(arms) != 2 * dof or len(grippers) != 2 * width:
        return None
    result = {"left_arm": {"kind": "JOINT_ABS", "values": [list(arms[:dof]) for _ in range(rows)]},
              "right_arm": {"kind": "JOINT_ABS", "values": [list(arms[dof:]) for _ in range(rows)]}}
    for index, side in enumerate(("left", "right")):
        row = _last_effector(last_reply, side, width) or grippers[index * width:(index + 1) * width]
        result[side + "_effector"] = [list(row) for _ in range(rows)]
    result["need_depth"] = True
    return {"result": result}


def arm_distance(first, second):
    """Max absolute joint difference (rad) between the arm rows of two hold replies, or None if they differ in shape."""
    total = 0.
    for side in ("left_arm", "right_arm"):
        rows = [reply["result"][side]["values"][0] for reply in (first, second)]
        if len(rows[0]) != len(rows[1]):
            return None
        total = max([total] + [abs(a - b) for a, b in zip(*rows)])
    return total


# --newton-first-stage (session.py, Newton first-stage policy): the carry speed limit. A hand counts as closed when
# the mean absolute value of its joints (measured in the request, or commanded in an effector row) exceeds
# CARRY_CLOSED_MEAN_RAD (Wuji hands read about 0.002 open and 0.70-0.74 closed on a wok handle in a recorded hosted job);
# while it is, consecutive arm rows of that side move at most CARRY_MAX_STEP_RAD per joint and row (the whole step
# vector is scaled, so the path keeps its direction). That job's wok episode carried the wok at up to 0.075 rad/row
# and swung it at 0.039 rad/row while opening the hand (the toss before the engine's task progress latched failed).
CARRY_CLOSED_MEAN_RAD = .3
CARRY_MAX_STEP_RAD = .02


def hand_closed(values, threshold=CARRY_CLOSED_MEAN_RAD):
    """True when a hand's joint vector reads closed (mean absolute joint value above ``threshold``)."""
    row = _vector(values)
    return row is not None and sum(abs(item) for item in row) / len(row) > threshold


ACTION_KEYS = ("left_arm", "right_arm", "left_effector", "right_effector", "waist", "head", "wheels")


def pinned_hold(reply, *, rows):
    """A hold repeating the last row of every arm and effector channel of an episode reply (the targets the robot
    was last commanded to, so a held object stays squeezed and the arms do not sag), or None without both arms and
    both effectors."""
    result = reply.get("result") if isinstance(reply, dict) else None
    if not isinstance(result, dict) or type(rows) is not int or rows < 1:
        return None
    held = {}
    for side in ("left", "right"):
        channel = result.get(side + "_arm")
        values = channel.get("values") if isinstance(channel, dict) and channel.get("kind") == "JOINT_ABS" else None
        arm = _vector(values[-1]) if isinstance(values, list) and values else None
        effector = result.get(side + "_effector")
        hand = _vector(effector[-1]) if isinstance(effector, list) and effector else None
        if arm is None or hand is None:
            return None
        held[side + "_arm"] = {"kind": "JOINT_ABS", "values": [list(arm) for _ in range(rows)]}
        held[side + "_effector"] = [list(hand) for _ in range(rows)]
    held["need_depth"] = True
    return {"result": held}


def limit_carry_speed(reply, request, *, arm_dof, effector_width, max_step=CARRY_MAX_STEP_RAD,
                      threshold=CARRY_CLOSED_MEAN_RAD):
    """(reply, limited rows) with the arm rows of a carrying side slowed to ``max_step`` rad per row.

    A side carries for the whole chunk when the request measures its hand closed (it may hold an object whatever the
    chunk commands), else from the first row whose effector row is closed. When a hand measured closed is opened by
    the chunk, that arm keeps its position from the opening row to the end of the chunk (a release never happens
    while the arm moves). Its arm rows are rebuilt from the measured
    joints, each step scaled down to at most ``max_step`` on every joint; the row count is unchanged, so the arm ends
    the chunk short of a fast target (the next request measures where it is). Rows of a side that does not carry, and
    a reply or request without usable rows, are returned unchanged; the input reply is never modified."""
    result = reply.get("result") if isinstance(reply, dict) else None
    params = request.get("params") if isinstance(request, dict) else None
    states = params.get("states") if isinstance(params, dict) else None
    if not isinstance(result, dict) or not isinstance(states, dict):
        return reply, 0
    arms, grippers = _vector(states.get("arm_joint_states")), _vector(states.get("gripper_states"))
    if arms is None or grippers is None or len(arms) != 2 * arm_dof or len(grippers) != 2 * effector_width:
        return reply, 0
    limited, changed = 0, {}
    for index, side in enumerate(("left", "right")):
        channel = result.get(side + "_arm")
        rows = channel.get("values") if isinstance(channel, dict) and channel.get("kind") == "JOINT_ABS" else None
        if not isinstance(rows, list) or not rows or not all(_vector(row) is not None and len(row) == arm_dof
                                                             for row in rows):
            continue
        effector = result.get(side + "_effector")
        effector = effector if isinstance(effector, list) and len(effector) == len(rows) else None
        held = hand_closed(grippers[index * effector_width:(index + 1) * effector_width], threshold)
        carrying, released = held, False
        previous = arms[index * arm_dof:(index + 1) * arm_dof]
        output, side_limited = [], 0
        for number, row in enumerate(rows):
            target = [float(item) for item in row]
            closed = effector is not None and hand_closed(effector[number], threshold)
            carrying = carrying or closed
            # A hand measured closed that the chunk opens releases what it holds: the arm stays where it is for the
            # rest of the chunk, so nothing is let go while the arm moves (no throw).
            released = released or (held and effector is not None and not closed)
            if released:
                if target != previous:
                    side_limited += 1
                target = list(previous)
            elif carrying:
                step = max(abs(a - b) for a, b in zip(target, previous))
                if step > max_step:
                    scale = max_step / step
                    target = [b + (a - b) * scale for a, b in zip(target, previous)]
                    side_limited += 1
            output.append(target)
            previous = target
        if side_limited:
            changed[side + "_arm"] = {**channel, "values": output}
            limited += side_limited
    if not changed:
        return reply, 0
    return {**reply, "result": {**result, **changed}}, limited


def termination(reason):
    """The main Isaac agent2act no-action termination (no action channel keys at all)."""
    return {"result": {"episode_done": True, "agent2act": {
        "protocol_version": 1, "status": "planning_exhausted", "termination_reason": "no_valid_hold",
        "action_issued": False, "episode_terminal": True, "error": str(reason) or "hosted_policy_unavailable"}}}


def terminal(request, runtime, reason, **dims):
    """End the episode without actions where the runtime allows it; libuipc gets a hold instead."""
    if runtime in TERMINAL_ONLY_RUNTIMES:
        return {"result": {"episode_done": True}}
    if runtime == "libuipc":
        return hold(request, **dims) or termination(reason)
    return termination(reason)


def pack(reply):
    return msgpack.packb(reply, use_bin_type=True)


TERMINATION_BYTES = pack(termination("hosted_request_unreadable"))
