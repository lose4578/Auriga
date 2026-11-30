"""Multi-chunk insert/hang primitive geometry (``robocoliseum.insert_primitive``, default off; round 2).

Under ``chunk_dispatch`` a chunk cannot stop early: tracking is checked only after the whole chunk has
run (``dispatch_budget.py``). The primitive therefore compiles four *separate* phases, each executed as
its own robot action (one chunk = one dispatch, plus at most one settle chunk), and the tool checks the
receipt of each phase before it sends the next:

1. ``approach``: one move to the standoff point, ``standoff_m`` before the entry point along the
   insertion axis, in the requested orientation (joint-space interpolation, like a robot_action move);
2. ``insert``: straight-line waypoints (at most ``line_step_m`` apart) from the standoff point through
   the entry point to the goal, at constant orientation;
3. ``release``: the arm holds its measured joints while the gripper is commanded fully open for
   ``release_hold_rows`` rows (Hang needs every nearby jaw at >= 90% of open, so the command is the
   full open value, never the threshold);
4. ``retreat``: straight-line waypoints from the measured reference point by ``retreat_m`` along the
   retreat direction (default: back along the insertion axis), gripper kept open. ``retreat_m`` is a
   clearance choice, not a checker rule: Hang only needs open, still jaws near the object.

This module is pure geometry on base_link poses ([x, y, z] and xyzw quaternions); it reads no scene,
object or evaluator state. The reference point is the flange plus ``offset_local_m`` in flange axes.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

GRIPPER_OPEN_RAD = -.785
OPEN_FRACTION_REQUIRED = 0.9   # Hang: every nearby jaw joint at >= 90% of its open value (hang.py:87)
DEFAULTS = dict(standoff_m=0.04, line_step_m=0.005, release_hold_rows=60, retreat_m=0.06,
                approach_settle_rows=30, insert_settle_rows=30, timeout_s=60.)
SKIP_APPROACH_M = 0.005
SKIP_APPROACH_RAD = math.radians(3.)
MIN_INSERT_M = 0.005
MAX_INSERT_M = 0.3


def unit_quaternion(value):
    q = np.asarray(value, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or abs(float(q @ q) - 1) > 1e-4:
        raise ValueError("g2_quaternion_must_be_unit_xyzw")
    return q / np.linalg.norm(q)


def point(value, name):
    p = np.asarray(value, dtype=np.float64)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError("invalid_g2_insert_" + name)
    return p


def flange_from_reference(position, quaternion, offset):
    return (np.asarray(position) - Rotation.from_quat(quaternion).apply(offset)).tolist()


def reference_from_flange(position, quaternion, offset):
    return (np.asarray(position) + Rotation.from_quat(quaternion).apply(offset)).tolist()


def line(start, end, step):
    """Waypoints after ``start`` up to and including ``end``, at most ``step`` apart."""
    start, end = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
    count = max(1, math.ceil(float(np.linalg.norm(end - start)) / step - 1e-9))
    return [(start + (end - start) * i / count).tolist() for i in range(1, count + 1)]


def geometry(entry, goal, standoff_m):
    """Insertion axis, length and standoff point (all base_link)."""
    entry, goal = point(entry, "entry_position_m"), point(goal, "goal_position_m")
    axis = goal - entry
    length = float(np.linalg.norm(axis))
    if not MIN_INSERT_M <= length <= MAX_INSERT_M:
        raise ValueError(f"g2_insert_length_must_be_{MIN_INSERT_M:g}_to_{MAX_INSERT_M:g}_m")
    axis = axis / length
    return dict(axis=axis.tolist(), length_m=length, standoff=(entry - axis * standoff_m).tolist(),
                entry=entry.tolist(), goal=goal.tolist())


def approach_needed(reference_now, quaternion_now, standoff, quaternion):
    distance = float(np.linalg.norm(np.asarray(reference_now) - np.asarray(standoff)))
    turn = (Rotation.from_quat(quaternion_now).inv() * Rotation.from_quat(quaternion)).magnitude()
    return distance > SKIP_APPROACH_M or turn > SKIP_APPROACH_RAD


def move_stages(arm, references, quaternion, offset, gripper_rad=None):
    stages = []
    for reference in references:
        stage = dict(arm=arm, kind="move", position_m=flange_from_reference(reference, quaternion, offset),
                     quaternion_xyzw=list(map(float, quaternion)))
        if gripper_rad is not None:
            stage["gripper_rad"] = gripper_rad
        stages.append(stage)
    return stages


def retreat_vector(axis, direction, retreat_m):
    vector = -np.asarray(axis, dtype=np.float64) if direction is None else point(direction, "retreat_direction")
    norm = float(np.linalg.norm(vector))
    if norm < 1e-6:
        raise ValueError("invalid_g2_insert_retreat_direction")
    return (vector / norm * retreat_m).tolist()


def depth_report(reference, entry, axis, goal_length):
    """Achieved depth of the reference point past the entry point along the axis, and its lateral offset."""
    delta = np.asarray(reference) - np.asarray(entry)
    depth = float(delta @ np.asarray(axis))
    lateral = float(np.linalg.norm(delta - depth * np.asarray(axis)))
    return dict(achieved_depth_m=round(depth, 4), requested_depth_m=round(goal_length, 4),
                lateral_offset_m=round(lateral, 4), measured_reference_m=[round(x, 4) for x in reference])


def jaw_report(measured_rad):
    fraction = abs(float(measured_rad)) / abs(GRIPPER_OPEN_RAD)
    return dict(measured_rad=round(float(measured_rad), 4), open_fraction=round(fraction, 3),
                required_open_fraction=OPEN_FRACTION_REQUIRED, fully_open=fraction >= OPEN_FRACTION_REQUIRED)
