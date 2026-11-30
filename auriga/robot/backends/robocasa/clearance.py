"""Clearance evidence of the PandaOmron gripper and wrist against observed world maps (features.clearance_evidence).

Evidence only: nothing here commands the robot, vetoes a motion or changes a stage outcome. The obstacle cloud is
the observed surfaces of the latest MAPS_USED RPent world maps of each actor camera (``<camera>_world.npz``, the
same maps back_project_batch reads), with the robot's own collision geometry at each map's capture removed. Body
points are spheres about the gripper and wrist collision geoms (robocasa_motion.BODY_POINTS); a body point's
clearance is its distance to the nearest cloud point minus its radius (negative: the sphere overlaps an observed
surface). Occluded and unobserved geometry is invisible, and the maps predate any motion inside the current
program. Field meanings, constants and cost: docs/development/robocasa-geometry-evidence.md (section C).
"""
from __future__ import annotations

import math
import time

import numpy as np

from .map_quality import valid_world
from .motion import (BASE_FOOTPRINT_GEOM, CLEARANCE_MIN_MOVE_M, CLEARANCE_SAMPLE_M, joint_path_count,
                              rot_from_vec, rotvec)

# The v1 camera table (the RPent record's cameras); ClearanceMaps takes the run's own table.
CAMERAS = ("agentview", "wrist", "navview")
# Each map's far-plane range comes from the depth_far RPent writes in <camera>_metadata.json; navview has no metadata
# file, so it uses agentview's (one scene-wide value: model.vis.map.zfar x model extent).
METADATA_CAMERA = dict(agentview="agentview", wrist="wrist", navview="agentview")


def metadata_cameras(cameras):
    """camera -> the camera whose <camera>_metadata.json holds its depth_far: navview reads agentview's (the RPent
    record writes no navview metadata); every other camera, the official ones included, has its own."""
    return {camera: METADATA_CAMERA.get(camera, camera) for camera in cameras}
MAPS_USED = 3                 # latest world-map dumps in the cloud
FAR_RANGE_FRACTION = 0.99     # points at or beyond this fraction of depth_far (range to the camera centre) are dropped
SELF_EXCLUSION_M = 0.03       # points within this of a robot collision box at the map's capture pose are dropped
VOXEL_M = 0.01                # voxel downsampling of the cloud (one point per voxel, newest map first)
CONFLICT_THRESHOLD_M = 0.02   # default program-level clearance.conflict_threshold_m
CONFLICT_THRESHOLD_MAX_M = 0.10
PROBE_STEP_M = 0.03           # stall_evidence: probe displacement of the body points
BASE_RING_POINTS = 24         # base stall_evidence: points evenly spaced on the footprint box's horizontal outline
BASE_RING_Z_M = 0.30          # their height above the base origin, which is at floor level (footprint box top: 0.38 m)
SCOPE = ("observed surfaces in the latest 3 world maps only; occluded and unobserved geometry is invisible; maps predate "
         "motion inside this program; the target and a held object appear as conflicts by design")
PATH_MODELS = dict(joint="joint_interpolated",
                   cartesian=("cartesian_ik_samples (approximate: OSC tracks the line at the held or interpolated "
                              "orientation; IK seeded per sample)"))
PROBE_METHOD = "max clearance over 26 unit probe directions of the grip site at probe_step_m"
BASE_PROBE_METHOD = (f"max clearance over 16 horizontal unit probe directions of {BASE_RING_POINTS} points on the "
                     f"live outline of {BASE_FOOTPRINT_GEOM} at probe_step_m")


def _unit_directions():
    dirs = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], float)
    return dirs / np.linalg.norm(dirs, axis=1, keepdims=True)


PROBE_DIRECTIONS = _unit_directions()
BASE_PROBE_DIRECTIONS = np.array([(math.cos(a), math.sin(a), 0.0) for a in np.arange(16) * (2 * math.pi / 16)])


def _r(v, digits=4):
    return [round(float(x), digits) for x in v]


def near_boxes(points, boxes, margin):
    """Mask of ``points`` within ``margin`` of any oriented box (centre, rotation, half extents)."""
    near = np.zeros(len(points), bool)
    for centre, R, half in boxes:
        rough = np.flatnonzero(np.linalg.norm(points - centre, axis=1) <= float(np.linalg.norm(half)) + margin)
        if rough.size:
            local = (points[rough] - centre) @ R  # coordinates in the box frame
            outside = np.linalg.norm(np.maximum(np.abs(local) - half, 0.0), axis=1)
            near[rough[outside <= margin]] = True
    return near


def voxel_first(points, voxel):
    """Indices of the first point in each ``voxel``-sized cell (in input order)."""
    if not len(points):
        return np.zeros(0, int)
    cells = np.floor(points / voxel).astype(np.int64) + (1 << 20)
    keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
    return np.sort(np.unique(keys, return_index=True)[1])


class ClearanceMaps:
    """Obstacle cloud of the latest world maps plus the evaluators that read it.

    ``state`` is the record of world maps (``load(name, step=)``: RPent's EnvState or the worker's observation
    record), ``ring`` the worker's map-capture record {step_idx: {sim_step, cam_pos {camera: xyz}, robot
    (robocasa_motion.robot_snapshot)}}, ``kin`` provides body_point_specs() and robot_boxes(snapshot), ``clock``
    returns the current control step and ``cameras`` are the run's actor cameras whose maps form the cloud."""

    def __init__(self, state, ring, kin, clock=None, cameras=CAMERAS):
        self.state, self.ring, self.kin, self.clock = state, ring, kin, clock
        self.cameras, self.metadata_camera = tuple(cameras), metadata_cameras(cameras)
        self.conflict_threshold_m = CONFLICT_THRESHOLD_M  # set per program by the stage runner, echoed everywhere
        self._key, self._cloud = None, None

    # ---- cloud ----
    def cloud(self):
        """The cached cloud of the latest MAPS_USED dumps; rebuilt only when a new dump appears."""
        key = tuple(sorted(self.ring)[-MAPS_USED:])
        if key != self._key:
            self._cloud, self._key = self._build(key), key
        return self._cloud

    def _build(self, steps):
        start = time.perf_counter()
        chunks, labels, maps = [], [], []
        for step in reversed(steps):  # newest first: a voxel keeps the newest map's point
            entry = self.ring[step]
            boxes = self.kin.robot_boxes(entry["robot"])
            for camera in self.cameras:
                world = np.asarray(self.state.load(f"{camera}_world.npz", step=step), float)[..., :3].reshape(-1, 3)
                points = world[valid_world(world)]
                depth_far = float(self.state.load(f"{self.metadata_camera[camera]}_metadata.json", step=step)["depth_far"])
                far = FAR_RANGE_FRACTION * depth_far
                keep = np.linalg.norm(points - np.asarray(entry["cam_pos"][camera], float), axis=1) < far
                valid, points = len(points), points[keep]
                robot = near_boxes(points, boxes, SELF_EXCLUSION_M)
                maps.append(dict(camera=camera, step_idx=int(step), sim_step=int(entry["sim_step"]),
                                 far_range_m=round(far, 3), points_valid=int(valid), far_dropped=int(valid - keep.sum()),
                                 self_excluded=int(robot.sum())))
                chunks.append(points[~robot])
                labels.append(np.full(int((~robot).sum()), len(maps) - 1, np.int16))
        points = np.concatenate(chunks) if chunks else np.zeros((0, 3))
        labels = np.concatenate(labels) if labels else np.zeros(0, np.int16)
        keep = voxel_first(points, VOXEL_M)
        points, labels = points[keep], labels[keep]
        for k, item in enumerate(maps):
            item["points_used"] = int((labels == k).sum())
        tree = None
        if len(points):
            from scipy.spatial import cKDTree
            tree = cKDTree(points)
        newest = max((item["sim_step"] for item in maps), default=None)
        return dict(points=points, labels=labels, maps=maps, tree=tree, newest_sim_step=newest,
                    build_ms=round((time.perf_counter() - start) * 1000.0, 1))

    def _clearances(self, points, radii):
        """(clearance per point = nearest-cloud distance - radius, nearest cloud index)."""
        cloud = self.cloud()
        flat = np.asarray(points, float).reshape(-1, 3)
        distance, index = cloud["tree"].query(flat)
        return distance.reshape(np.shape(points)[:-1]) - radii, index.reshape(np.shape(points)[:-1])

    def _source(self, index):
        cloud = self.cloud()
        item = cloud["maps"][int(cloud["labels"][index])]
        return _r(cloud["points"][index]), item["camera"], item["sim_step"]

    def _map_age(self):
        newest = self.cloud()["newest_sim_step"]
        return None if self.clock is None or newest is None else int(self.clock() - newest)

    def _specs(self):
        specs = self.kin.body_point_specs()
        return [name for name, _r, _s in specs], np.array([radius for _n, radius, _s in specs], float)

    def settings(self):
        """Program-level constants of the evidence (echoed once per preview/execute result)."""
        cloud = self.cloud()
        return dict(evidence_only=True, conflict_threshold_m=self.conflict_threshold_m,
                    body_points=[dict(name=name, radius_m=round(radius, 4), radius_source=source)
                                 for name, radius, source in self.kin.body_point_specs()],
                    self_exclusion_m=SELF_EXCLUSION_M, voxel_m=VOXEL_M, far_range_fraction=FAR_RANGE_FRACTION,
                    maps=cloud["maps"], cloud_build_ms=cloud["build_ms"],
                    base_ring=dict(footprint_geom=BASE_FOOTPRINT_GEOM, outline="live pose, model collision box",
                                   height_above_base_origin_m=BASE_RING_Z_M, points=BASE_RING_POINTS),
                    scope=SCOPE)

    # ---- evaluators ----
    def evaluate_path(self, body_samples, grip_points, threshold=None, path_model=PATH_MODELS["joint"]):
        """path_clearance of a sampled path: ``body_samples`` (samples x BODY_POINTS x 3) and the grip-site point of
        each sample (samples x 3), in path order."""
        threshold = self.conflict_threshold_m if threshold is None else float(threshold)
        samples = np.asarray(body_samples, float)
        grips = np.asarray(grip_points, float)
        steps = np.linalg.norm(np.diff(grips, axis=0), axis=1) if len(grips) > 1 else np.zeros(0)
        out = dict(evidence_only=True, conflict_threshold_m=threshold, samples=int(len(samples)),
                   sample_spacing_m=round(float(steps.max()), 4) if steps.size else 0.0, path_model=path_model,
                   map_age_steps=self._map_age())
        if self.cloud()["tree"] is None:
            return dict(out, status="no_observed_points", min_clearance_m=None, conflict_count=0, first_conflict=None)
        names, radii = self._specs()
        clearance, index = self._clearances(samples, radii)
        s, b = np.unravel_index(int(np.argmin(clearance)), clearance.shape)
        travelled = np.concatenate([[0.0], np.cumsum(steps)])
        obstacle, camera, sim_step = self._source(index[s, b])
        below = (clearance < threshold).any(axis=1)
        first = None
        if below.any():
            k = int(np.argmax(below))
            first = dict(sample_index=k, waypoint_m=_r(grips[k]), body=names[int(np.argmin(clearance[k]))])
        return dict(out, min_clearance_m=round(float(clearance[s, b]), 4),
                    min_clearance_at=dict(sample_index=int(s),
                                          path_fraction=round(float(travelled[s] / travelled[-1]), 3) if travelled[-1] > 0 else 0.0,
                                          body=names[b], point_m=_r(samples[s, b]), obstacle_point_m=obstacle,
                                          map_camera=camera, map_sim_step=sim_step),
                    conflict_count=int(below.sum()), first_conflict=first)

    def _probe(self, points, names, radii, directions, method):
        if self.cloud()["tree"] is None:
            return dict(status="no_observed_points", probe_step_m=PROBE_STEP_M, method=method)
        clearance, index = self._clearances(points, radii)
        k = int(np.argmin(clearance))
        obstacle, camera, sim_step = self._source(index[k])
        shifted = np.asarray(points, float)[None] + PROBE_STEP_M * directions[:, None]
        worst = self._clearances(shifted, radii)[0].min(axis=1)
        best = int(np.argmax(worst))
        return dict(nearest_obstacle_point_m=obstacle, nearest_distance_m=round(float(clearance[k]), 4),
                    nearest_body=names[k], map_camera=camera, map_sim_step=sim_step,
                    free_space_direction=_r(directions[best], 3), free_space_clearance_m=round(float(worst[best]), 4),
                    probe_step_m=PROBE_STEP_M, method=method, map_age_steps=self._map_age())

    def stall_evidence(self, points, names, radii):
        """Nearest observed surface to the body points and the probe direction that clears them most."""
        return self._probe(points, names, radii, PROBE_DIRECTIONS, PROBE_METHOD)

    def base_stall_evidence(self, footprint, base_origin):
        """The same around the base: BASE_RING_POINTS points evenly spaced along the horizontal outline of the
        footprint box ``footprint`` (centre, rotation, half extents; BASE_FOOTPRINT_GEOM at the live pose),
        BASE_RING_Z_M above the base origin ``base_origin``."""
        centre, R, half = (np.asarray(v, float) for v in footprint)
        hx, hy = float(half[0]), float(half[1])
        corners = np.array([[hx, -hy], [hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
        edges = np.linalg.norm(np.diff(corners, axis=0), axis=1)
        local = []
        for s_k in np.arange(BASE_RING_POINTS) * (float(edges.sum()) / BASE_RING_POINTS):
            e = min(int(np.searchsorted(np.cumsum(edges), s_k, side="right")), 3)
            t = (s_k - float(np.concatenate([[0.0], np.cumsum(edges)])[e])) / float(edges[e])
            local.append(corners[e] + t * (corners[e + 1] - corners[e]))
        origin = np.asarray(base_origin, float)
        ring = centre + np.column_stack([np.asarray(local), np.zeros(BASE_RING_POINTS)]) @ R.T
        ring[:, 2] = origin[2] + BASE_RING_Z_M
        names = [f"base_perimeter_{round(math.degrees(math.atan2(y - origin[1], x - origin[0])))}deg" for x, y, _z in ring]
        out = self._probe(ring, names, np.zeros(BASE_RING_POINTS), BASE_PROBE_DIRECTIONS, BASE_PROBE_METHOD)
        return dict(out, footprint_geom=BASE_FOOTPRINT_GEOM, footprint_half_extents_m=_r(half[:2]),
                    footprint_centre_m=_r(centre))


def path_samples(kin, q_from, q_goal, p_from, R_from, target, rotation, path_kind, step_m):
    """(arm configurations along the path, path_model, extra receipt fields). 'joint': q_from and every q_k exactly as
    move() streams them. 'cartesian': IK samples every CLEARANCE_SAMPLE_M along the straight grip-site line, each
    seeded with the previous sample, through the target itself. The orientation target of every sample is the one
    the OSC tracks: the rotation interpolated about one axis, or R_from held when rotation is None (move() then
    sends a zero rotation delta). The line's last sample is that warm-started solve at the target, not q_goal (the
    best of several IK seeds, possibly another branch); goal_branch_jump_rad reports max |q_line_end - q_goal|."""
    q_from, q_goal = np.asarray(q_from, float), np.asarray(q_goal, float)
    if path_kind == "joint":
        n = joint_path_count(q_from, q_goal, p_from, target, step_m)
        return [q_from + (q_goal - q_from) * (k / n) for k in range(n + 1)], PATH_MODELS["joint"], {}
    p_from, target, R_from = np.asarray(p_from, float), np.asarray(target, float), np.asarray(R_from, float)
    m = max(1, int(math.ceil(float(np.linalg.norm(target - p_from)) / CLEARANCE_SAMPLE_M)))
    turn = rotvec(np.asarray(rotation) @ R_from.T) if rotation is not None else np.zeros(3)
    qs, q, worst = [q_from], q_from, 0.0
    for k in range(1, m + 1):
        f = k / m
        q, pos_err, _rot_err = kin._solve_from(p_from + (target - p_from) * f, rot_from_vec(turn * f) @ R_from, q)
        worst = max(worst, float(pos_err))
        qs.append(q)
    return qs, PATH_MODELS["cartesian"], dict(orientation_model="held" if rotation is None else "interpolated",
                                              ik_max_position_error_m=round(worst, 4),
                                              goal_branch_jump_rad=round(float(np.max(np.abs(q - q_goal))), 4))


def evaluate_motion(maps, kin, q_from, q_goal, p_from, R_from, target, rotation, path_kind, step_m):
    """path_clearance of one arm motion (scratch kinematics only), with its evaluation time clearance_eval_ms."""
    start = time.perf_counter()
    if path_kind == "cartesian" and float(np.linalg.norm(np.asarray(target, float) - np.asarray(p_from, float))) < CLEARANCE_MIN_MOVE_M:
        return dict(evidence_only=True, skipped="short_move", min_move_m=CLEARANCE_MIN_MOVE_M)
    qs, model, extra = path_samples(kin, q_from, q_goal, p_from, R_from, target, rotation, path_kind, step_m)
    bodies, grips = [], []
    for q in qs:
        bodies.append(kin.body_points(q))
        grips.append(kin.grip_site())
    out = dict(maps.evaluate_path(np.array(bodies), np.array(grips), path_model=model), **extra)
    out["clearance_eval_ms"] = round((time.perf_counter() - start) * 1000.0, 1)
    return out
