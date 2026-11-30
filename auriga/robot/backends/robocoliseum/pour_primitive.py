"""Pivot-pour geometry (``robocoliseum.pour_primitive``, default off; Season II p2b).

Pure geometry on base_link points ([x, y, z] metres) and xyzw quaternions; no scene, object or evaluator state
is read. The held object (jug) is modelled as rigid with the flange from the start of the call: every point the
caller names (spout lip, optional extra points on the object) keeps its flange-frame coordinates, so its planned
position at a flange pose is ``flange + R * local``. That is an assumption, not a measurement; the tool states it
in every receipt.

Path (all spout positions; every waypoint is one public row, i.e. at least one native row):

1. ``lift``: straight up to the carry height ``mouth_z + approach_height_m`` (skipped when already there or higher);
2. ``transfer``: straight, horizontal, to above the mouth centre at the carry height, orientation unchanged;
3. ``descend``: straight down to the pivot point ``P = mouth + [0, 0, rim_offset_m]`` while the object tilts from
   0 to ``descent_tilt_deg`` about the pour axis (a container's body hangs below its spout, so lowering it upright
   beside the rim can sweep the body into the receiver; the tilt lifts the body away);
4. ``tilt``: rotation about the horizontal pour axis through ``P`` (axis = world z x pour direction, i.e. the top of
   the object turns toward the pour direction) from ``descent_tilt_deg`` to ``tilt_deg``, the spout fixed at ``P``,
   at most ``max_tilt_deg_per_row`` per row;
5. ``hold``: ``hold_rows`` rows at ``tilt_deg``;
6. ``untilt``: the same pivot back to ``descent_tilt_deg`` at most ``return_deg_per_row`` per row;
7. ``ascend``: the reverse of ``descend``;
8. ``retreat``: horizontal, along minus the pour direction, until the spout is ``retreat_clearance_m`` from the
   mouth axis; then, with ``end_spout_position_m``, horizontally to above that point and straight down to it.

Keep-out: a vertical cylinder around the mouth axis of radius ``keepout_radius_m`` whose top is
``mouth_z + clearance_m``; a tracked point inside that radius must stay at or above that top. Only the tracked
points are checked (spout, flange, gripper centre and the caller's ``held_points_m``, at least one of which is
required so the held object's body is always checked); arm links and the rest of the object are not. Each point is
checked at every waypoint and at ``KEEPOUT_SUBSTEPS`` Cartesian samples between consecutive waypoints, and its
margin is reduced by the planned IK residual at that point (position residual + orientation residual x its distance
from the flange).

Recovery (``recovery_waypoints``): when a direct call stops with the object tilted or below the carry height over
the receiver, the tool plans from the measured flange pose: pivot back about the measured spout point to at most
``descent_tilt_deg``, rise straight to the carry height while undoing that tilt, then move horizontally against the
pour direction until ``retreat_clearance_m`` from the mouth axis.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

DEFAULTS = dict(rim_offset_m=0.015, approach_height_m=0.10, descent_tilt_deg=0.0, max_tilt_deg_per_row=0.5,
                hold_rows=30, keepout_radius_m=0.04, clearance_m=0.005, retreat_clearance_m=0.07, line_step_m=0.01,
                spout_tolerance_m=0.005, orientation_tolerance_rad=math.radians(3.), approach_settle_rows=30,
                timeout_s=120., pour_chunks="single")
TILT_RANGE_DEG = (1., 135.)
SEGMENTS = ("lift", "transfer", "descend", "tilt", "hold", "untilt", "ascend", "retreat")
RECOVERY_SEGMENTS = ("recover_untilt", "recover_ascend", "recover_retreat")
KEEPOUT_SUBSTEPS = 4
# Dispatch groups: the tool checks measured state between groups and stops before the pivot tilt when the approach
# missed (descent_tilt_deg is reached during the approach, so liquid may already flow then).
GROUPS = (("approach", ("lift", "transfer", "descend")), ("pour", ("tilt", "hold", "untilt")),
          ("exit", ("ascend", "retreat")))
MIN_SEGMENT_M = 0.001


def point(value, name):
    p = np.asarray(value, dtype=np.float64)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError("invalid_robocoliseum_pour_" + name)
    return p


def unit_quaternion(value):
    q = np.asarray(value, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or abs(float(q @ q) - 1) > 1e-4:
        raise ValueError("g2_quaternion_must_be_unit_xyzw")
    return q / np.linalg.norm(q)


def pour_direction(value, spout, gripper_center):
    """Unit horizontal pour direction ([dx, dy, 0]) and its source.

    ``value`` (a 2-vector) wins; otherwise the horizontal direction from the gripper centre to the spout, which is
    the pour direction when the hand holds the side opposite the spout (e.g. the handle)."""
    if value is not None:
        v = np.asarray(value, dtype=np.float64)
        if v.shape != (2,) or not np.all(np.isfinite(v)):
            raise ValueError("invalid_robocoliseum_pour_pour_direction_xy")
        source = "pour_direction_xy"
    else:
        v = (np.asarray(spout) - np.asarray(gripper_center))[:2]
        source = "gripper_center_to_spout"
    norm = float(np.linalg.norm(v))
    # A derived direction needs the spout at least 5 mm (horizontally) from the gripper centre to be meaningful.
    if norm < (1e-6 if source == "pour_direction_xy" else 0.005):
        raise ValueError("robocoliseum_pour_direction_undetermined_pass_pour_direction_xy")
    return np.array([v[0] / norm, v[1] / norm, 0.]), source


def pour_axis(direction):
    """Horizontal axis z x direction: a positive rotation about it turns the object's +z toward ``direction``."""
    return np.cross([0., 0., 1.], direction)


class HeldFrame:
    """Flange pose at the start and the rigid flange-frame coordinates of tracked points."""

    def __init__(self, flange_position, flange_quaternion, spout, axis):
        self.f0 = np.asarray(flange_position, dtype=np.float64)
        self.r0 = Rotation.from_quat(unit_quaternion(flange_quaternion))
        self.axis = np.asarray(axis, dtype=np.float64)
        self.spout_local = self.local(spout)

    def local(self, p):
        return self.r0.inv().apply(np.asarray(p, dtype=np.float64) - self.f0)

    def rotation(self, tilt_deg):
        return Rotation.from_rotvec(self.axis * math.radians(tilt_deg)) * self.r0

    def flange(self, spout, tilt_deg):
        """Flange (position, xyzw) that puts the spout at ``spout`` with the object tilted by ``tilt_deg``."""
        rotation = self.rotation(tilt_deg)
        return np.asarray(spout, dtype=np.float64) - rotation.apply(self.spout_local), rotation.as_quat()

    def place(self, local, flange_position, flange_quaternion):
        """Base_link position of a flange-frame point at a flange pose."""
        return np.asarray(flange_position, dtype=np.float64) + Rotation.from_quat(flange_quaternion).apply(local)

    def measured(self, flange_position, flange_quaternion):
        """Spout point, tilt about the pour axis and off-axis rotation (deg) of a measured flange pose, rigid model."""
        spout = self.place(self.spout_local, flange_position, flange_quaternion)
        delta = (Rotation.from_quat(flange_quaternion) * self.r0.inv()).as_rotvec()
        about = float(delta @ self.axis)
        off = float(np.linalg.norm(delta - about * self.axis))
        return spout, math.degrees(about), math.degrees(off)


def _line(start, end, step):
    """Points after ``start`` up to and including ``end``, at most ``step`` apart ([] for a zero-length line)."""
    start, end = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
    length = float(np.linalg.norm(end - start))
    if length < MIN_SEGMENT_M:
        return []
    count = max(1, math.ceil(length / step - 1e-9))
    return [start + (end - start) * i / count for i in range(1, count + 1)]


def _ramp(start, end, step):
    """Values after ``start`` up to and including ``end``, at most ``step`` apart."""
    count = max(1, math.ceil(abs(end - start) / step - 1e-9))
    return [start + (end - start) * i / count for i in range(1, count + 1)]


def waypoints(frame, spout, mouth, direction, args):
    """[(segment, spout point, tilt_deg)] for the whole path; ``args`` holds the DEFAULTS keys plus tilt_deg,
    return_deg_per_row and end_spout_position_m (or None)."""
    spout, mouth = np.asarray(spout, dtype=np.float64), np.asarray(mouth, dtype=np.float64)
    pivot = mouth + [0., 0., args["rim_offset_m"]]
    carry_z = max(float(spout[2]), float(mouth[2]) + args["approach_height_m"])
    entry = np.array([pivot[0], pivot[1], carry_z])
    step, rate, back = args["line_step_m"], args["max_tilt_deg_per_row"], args["return_deg_per_row"]
    d_tilt, tilt = args["descent_tilt_deg"], args["tilt_deg"]
    rows = []
    lifted = np.array([spout[0], spout[1], carry_z])
    rows += [("lift", p, 0.) for p in _line(spout, lifted, step)]
    rows += [("transfer", p, 0.) for p in _line(lifted, entry, step)]
    drop = float(np.linalg.norm(entry - pivot))
    count = max(math.ceil(drop / step - 1e-9), math.ceil(d_tilt / rate - 1e-9), 1)
    descend = [("descend", entry + (pivot - entry) * i / count, d_tilt * i / count) for i in range(1, count + 1)]
    rows += descend
    rows += [("tilt", pivot, angle) for angle in _ramp(d_tilt, tilt, rate)]
    rows += [("hold", pivot, tilt) for _ in range(args["hold_rows"])]
    rows += [("untilt", pivot, angle) for angle in _ramp(tilt, d_tilt, back)]
    ascend = [(p, a) for _, p, a in reversed(descend)][1:] + [(entry, 0.)]
    rows += [("ascend", p, a) for p, a in ascend]
    out = np.array([mouth[0], mouth[1], carry_z]) - direction * args["retreat_clearance_m"]
    retreat = _line(entry, out, step)
    end = args.get("end_spout_position_m")
    if end is not None:
        end = np.asarray(end, dtype=np.float64)
        above = np.array([end[0], end[1], carry_z])
        retreat += _line(out, above, step) + _line(above, end, step)
    rows += [("retreat", p, 0.) for p in retreat]
    return [(name, np.asarray(p, dtype=np.float64), float(a)) for name, p, a in rows], pivot, entry


def keepout_margin(position, mouth, radius, clearance):
    """Signed clearance in metres of one point from the keep-out cylinder (negative = inside)."""
    p, m = np.asarray(position, dtype=np.float64), np.asarray(mouth, dtype=np.float64)
    horizontal = float(np.hypot(p[0] - m[0], p[1] - m[1]))
    return max(horizontal - radius, float(p[2]) - (float(m[2]) + clearance))


def keepout_report(frame, rows, tracked, mouth, radius, clearance, start=None, residuals=None,
                   substeps=KEEPOUT_SUBSTEPS):
    """Per tracked point: the minimum keep-out margin along the path and where it occurs.

    ``start`` = (spout point, tilt_deg) of the pose before ``rows[0]``: with it, and between consecutive rows,
    ``substeps`` samples interpolated linearly in spout position and tilt are checked as well as the rows.
    ``residuals`` = {row index: (position_error_m, orientation_error_rad)} of the compiled IK solution; the margin
    at a sample is reduced by the larger allowance of its two rows (position + orientation x point-flange distance)."""
    locals_ = {name: frame.local(p) for name, p in tracked.items()}
    levers = {name: float(np.linalg.norm(local)) for name, local in locals_.items()}
    residuals = residuals or {}
    report = {}
    previous = None if start is None else (np.asarray(start[0], dtype=np.float64), float(start[1]))
    for index, (segment, spout, tilt) in enumerate(rows):
        spout = np.asarray(spout, dtype=np.float64)
        if previous is None or substeps <= 1:
            samples = [(spout, tilt)]
        else:
            samples = [(previous[0] + (spout - previous[0]) * k / substeps, previous[1] + (tilt - previous[1]) * k
                        / substeps) for k in range(1, substeps + 1)]
        errors = [residuals.get(i) for i in (index - 1, index) if residuals.get(i) is not None]
        for sample, angle in samples:
            position, quaternion = frame.flange(sample, angle)
            for name, local in locals_.items():
                allowance = max([p + o * levers[name] for p, o in errors], default=0.)
                margin = keepout_margin(frame.place(local, position, quaternion), mouth, radius, clearance) - allowance
                entry = report.get(name)
                if entry is None or margin < entry["min_margin_m"]:
                    report[name] = dict(min_margin_m=round(margin, 4), ik_residual_allowance_m=round(allowance, 4),
                                        segment=segment, tilt_deg=round(float(angle), 2), row=index)
        previous = (spout, float(tilt))
    return report


def recovery_waypoints(spout, tilt, mouth, direction, carry_z, args):
    """[(segment, spout point, tilt_deg)] from a measured spout point and tilt back to upright and clear of the
    receiver: pivot about the spout to at most ``descent_tilt_deg``, rise to ``carry_z`` while undoing that tilt,
    then horizontally against ``direction`` until ``retreat_clearance_m`` from the mouth axis."""
    spout, mouth = np.asarray(spout, dtype=np.float64), np.asarray(mouth, dtype=np.float64)
    tilt = float(tilt)
    level = min(tilt, args["descent_tilt_deg"]) if tilt > 0 else tilt
    rows = [("recover_untilt", spout, a) for a in _ramp(tilt, level, args["return_deg_per_row"])] \
        if tilt - level > 1e-6 else []
    top = np.array([spout[0], spout[1], max(float(carry_z), float(spout[2]))])
    rise = float(top[2] - spout[2])
    if rise >= MIN_SEGMENT_M or abs(level) > 1e-6:
        count = max(math.ceil(rise / args["line_step_m"] - 1e-9),
                    math.ceil(abs(level) / args["max_tilt_deg_per_row"] - 1e-9), 1)
        rows += [("recover_ascend", spout + (top - spout) * i / count, level * (1 - i / count))
                 for i in range(1, count + 1)]
    if float(np.hypot(*(top - mouth)[:2])) < args["retreat_clearance_m"]:
        out = np.array([mouth[0], mouth[1], top[2]]) - np.asarray(direction, dtype=np.float64) * \
            args["retreat_clearance_m"]
        rows += [("recover_retreat", p, 0.) for p in _line(top, out, args["line_step_m"])]
    return [(name, np.asarray(p, dtype=np.float64), float(a)) for name, p, a in rows]


def spout_error(measured, planned):
    """Lateral (horizontal), vertical and 3D error in metres of a measured spout point from its planned point."""
    delta = np.asarray(measured, dtype=np.float64) - np.asarray(planned, dtype=np.float64)
    return dict(lateral_m=round(float(np.hypot(delta[0], delta[1])), 4), vertical_m=round(float(delta[2]), 4),
                distance_m=round(float(np.linalg.norm(delta)), 4))


def chunk_slices(count, limit):
    """Initial [start, stop) slices of ``count`` rows with at most ``limit`` rows each."""
    return [(start, min(count, start + limit)) for start in range(0, count, limit)]
