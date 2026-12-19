"""Trajectory fusion v0 for Atom delegations (wall_oss.fusion_mode): a brake tail at the policy -> actor hand-back,
plus shadow records of every executed chunk.

Why a brake tail. A delegation ends (supervisor takeover or done, step budget, last motion done) after a chunk has
been executed at full speed, and the actor's next motion starts from rest, so the end effector's speed jumps at the
hand-back. Offline, on 90 active-arm hand-backs of the B0 RoboDojo 10x5 runs (analysis/offline2), the commanded speed
jump had median 7.4 mm/step (p90 15.9); re-timing the next k = 4 predicted rows of the policy's own chunk to decelerate
to rest gave median 1.7 (p90 10.7) for 2-3 extra native steps and no path deviation. The jump was not associated with
later failure in those runs (AUROC 0.54), so the expected effect is smoothness, not success.

What the brake executes. The rows the policy predicted after the last executed row (the chunk holds 32 rows and at
most replan_steps of them are executed) define the path; the brake follows that path from the last executed pose
with per-step lengths falling linearly from the last commanded step length v0 (v0, v0 (k-1)/k, ..., v0/k, so the
speed left at the hand-back is v0/k instead of v0), interpolating orientation along the
same path, and keeps each gripper at its last executed opening. The rows go through the native IK interface like any
policy chunk (no cuRobo plan, no new admission path). It is skipped when nothing is moving, when no predicted rows
remain, and for stops after which the arm must not move (episode end, IK safety stop, failed or unknown chunks,
cancelled runs, policy errors).

Modes: off = nothing (default); shadow = the brake is computed and recorded, never executed, and every executed chunk
gets a geometric summary; exec = as shadow, and the brake is executed. Records go to the observer side of a
delegation and to the event store (fusion.chunk, fusion.brake); the planner-facing receipt is unchanged in every mode.
"""
import math

SIDES = ("left", "right")
# Stops after which the policy hands back while the arm may still be moving.
BRAKE_STOP_REASONS = ("monitor_takeover", "monitor_done", "max_policy_steps", "motions_done")
# Below this last commanded step length (metres) an arm counts as already at rest.
STILL_STEP_M = 0.001


def _pos(row, side):
    return [float(v) for v in row[side + "_ee_pose"][:3]]


def _quat(row, side):
    return [float(v) for v in row[side + "_ee_pose"][3:7]]


def _dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _normalize(q):
    n = math.sqrt(sum(v * v for v in q))
    return [v / n for v in q]


def _slerp(q0, q1, t):
    """Shortest-arc spherical interpolation of unit quaternions (w, x, y, z)."""
    dot = sum(a * b for a, b in zip(q0, q1))
    if dot < 0:
        q1, dot = [-v for v in q1], -dot
    if dot > 0.9995:
        return _normalize([a + t * (b - a) for a, b in zip(q0, q1)])
    theta = math.acos(min(1.0, dot))
    s0, s1 = math.sin((1 - t) * theta) / math.sin(theta), math.sin(t * theta) / math.sin(theta)
    return _normalize([s0 * a + s1 * b for a, b in zip(q0, q1)])


def _along(points, quats, distance):
    """Pose at arc length ``distance`` along the polyline ``points`` (orientation interpolated per segment)."""
    for i in range(1, len(points)):
        seg = _dist(points[i - 1], points[i])
        if distance <= seg and seg > 0:
            t = distance / seg
            return ([a + t * (b - a) for a, b in zip(points[i - 1], points[i])], _slerp(quats[i - 1], quats[i], t))
        distance -= seg
    return list(points[-1]), list(quats[-1])


def chunk_summary(rows):
    """Per-arm geometry of executed policy rows: start / end position, path length, mean and last step length
    (metres per native step), gripper first / last opening."""
    out = {}
    for side in SIDES:
        points = [_pos(row, side) for row in rows]
        steps = [_dist(a, b) for a, b in zip(points, points[1:])]
        grip = [float(row[side + "_ee_joint_state"][0]) for row in rows]
        out[side] = dict(start=points[0], end=points[-1], path_m=sum(steps),
                         mean_step_m=(sum(steps) / len(steps)) if steps else 0.0,
                         last_step_m=steps[-1] if steps else 0.0, gripper_first=grip[0], gripper_last=grip[-1])
    return dict(rows=len(rows), arms=out)


def brake_rows(predicted, executed, k=4):
    """Brake tail after ``executed`` rows of the predicted chunk ``predicted``.

    Returns (rows, info). ``rows`` is None when no brake applies (info["skipped"] names why). Per arm the step lengths
    are v0 * (k - i) / k for i = 0..k-1 with v0 the last commanded step length, so the tail covers v0 * (k + 1) / 2
    of the predicted path (less when the path is shorter: the arm then stops at its end)."""
    if executed < 1 or executed > len(predicted):
        return None, dict(skipped="no_executed_rows")
    future = predicted[executed:executed + k]
    if not future:
        return None, dict(skipped="no_predicted_rows")
    last = predicted[executed - 1]
    prev = predicted[executed - 2] if executed >= 2 else None
    info = dict(k=k, predicted_rows_used=len(future), arms={})
    moving = False
    plans = {}
    for side in SIDES:
        v0 = _dist(_pos(prev, side), _pos(last, side)) if prev is not None else 0.0
        points = [_pos(last, side)] + [_pos(row, side) for row in future]
        quats = [_quat(last, side)] + [_quat(row, side) for row in future]
        path = sum(_dist(a, b) for a, b in zip(points, points[1:]))
        plans[side] = (v0, points, quats)
        info["arms"][side] = dict(v0_m=v0, predicted_path_m=path)
        moving = moving or v0 >= STILL_STEP_M
    if not moving:
        return None, dict(info, skipped="already_still")
    rows = []
    covered = {side: 0.0 for side in SIDES}
    for i in range(k):
        row = {}
        for side in SIDES:
            v0, points, quats = plans[side]
            covered[side] += v0 * (k - i) / k
            position, orientation = _along(points, quats, covered[side])
            row[side + "_ee_pose"] = position + orientation
            row[side + "_ee_joint_state"] = [float(last[side + "_ee_joint_state"][0])]
        rows.append(row)
    for side in SIDES:
        info["arms"][side]["brake_path_m"] = min(covered[side], info["arms"][side]["predicted_path_m"])
    return rows, info


def brake_applies(mode, stop_reason, *, brake_on_takeover=True):
    if mode not in ("shadow", "exec") or stop_reason not in BRAKE_STOP_REASONS:
        return False
    if stop_reason == "monitor_takeover" and not brake_on_takeover:
        return False
    return True


# Grasp snap (wall_oss.atom_grasp_snap): link6 is TCP_OFFSET_M behind the grasp centre along the gripper's +x axis.
TCP_OFFSET_M = 0.1501
SNAP_MAX_SHIFT_M = 0.10


def _rotate(q, v):
    """Rotate v by the unit quaternion q = (w, x, y, z)."""
    w, x, y, z = q
    return [(1 - 2 * (y * y + z * z)) * v[0] + 2 * (x * y - z * w) * v[1] + 2 * (x * z + y * w) * v[2],
            2 * (x * y + z * w) * v[0] + (1 - 2 * (x * x + z * z)) * v[1] + 2 * (y * z - x * w) * v[2],
            2 * (x * z - y * w) * v[0] + 2 * (y * z + x * w) * v[1] + (1 - 2 * (x * x + y * y)) * v[2]]


def grasp_row(predicted, side):
    """(k, source): the row where the policy's gripper command starts closing (< 0.8 after >= 0.9), else the last row."""
    armed = False
    for k, row in enumerate(predicted):
        g = float(row[side + "_ee_joint_state"][0])
        if g >= 0.9:
            armed = True
        elif armed and g < 0.8:
            return k, "predicted_close"
    return len(predicted) - 1, "last_row"


def snap_rows(predicted, rows, side, grasp_point, max_shift=SNAP_MAX_SHIFT_M):
    """Shift the ``side`` arm positions of ``rows`` (a prefix of the predicted chunk) so that the predicted grasp row k
    reaches the actor's grasp centre ``grasp_point``: row i moves by min(1, i / k) * delta, with delta = (link6 target
    for that grasp centre at row k's orientation) - (row k's link6), capped at ``max_shift`` metres. Orientation and
    gripper commands are unchanged. Returns (new rows, info)."""
    k, source = grasp_row(predicted, side)
    pose = predicted[k][side + "_ee_pose"]
    q = _normalize([float(v) for v in pose[3:7]])
    offset = _rotate(q, [TCP_OFFSET_M, 0.0, 0.0])
    target = [float(grasp_point[i]) - offset[i] for i in range(3)]
    delta = [target[i] - float(pose[i]) for i in range(3)]
    norm = math.sqrt(sum(d * d for d in delta))
    scale = min(1.0, max_shift / norm) if norm > 0 else 1.0
    applied = [d * scale for d in delta]
    out = []
    for i, row in enumerate(rows):
        weight = 1.0 if k == 0 else min(1.0, i / k)
        new = dict(row)
        p = list(row[side + "_ee_pose"])
        new[side + "_ee_pose"] = [p[j] + weight * applied[j] for j in range(3)] + p[3:7]
        out.append(new)
    return out, dict(arm=side, k=k, k_source=source, delta_m=delta, delta_norm_m=norm, applied_m=applied,
                     capped=scale < 1.0, grasp_point=[float(v) for v in grasp_point])
