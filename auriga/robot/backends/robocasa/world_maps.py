"""World maps of the RoboCasa actor cameras from rendered depth and camera parameters, and the two read-only queries
on them (robocasa.state_record='observation_v1'; pure numpy, imported inside the worker's functions).

A world map is HxWx3 world metres, pixel-aligned with the published image (row 0 = top), computed from the camera's
rendered metric depth (distance along the optical axis), its intrinsics ``K`` and its pose ``T_world_camera`` at the
same render (robosuite's camera convention: x right, y down, z forward):

    p_camera = ((col - K[0][2]) * z / K[0][0], (row - K[1][2]) * z / K[1][1], z),  p_world = R p_camera + t

at integer pixel indices, the convention of the world maps RPent records for the v1 condition. Nothing here reads
object, fixture or task state.

``back_project_batch`` and ``query_world_map`` answer with the reply shapes of RPent's tools of the same name
(RLinf/RPent ``robots/robocasa/tools.py``, Apache-2.0), whose frozen contracts the actor's tool definitions carry:
the same per-pixel validity rule, rounding, median summary, clustering grid and limits.
"""
from __future__ import annotations

import math

MAX_PIXELS = 50                    # back_project_batch: pixels per call
MAX_CLUSTERS = 20                  # query_world_map: clusters returned, largest first
CLUSTER_SAMPLE_STRIDE = 5          # query_world_map: every 5th matching pixel (row-major) is clustered
BACK_PROJECT_ARGUMENTS = ("pixels", "step", "camera", "resolution")
QUERY_ARGUMENTS = ("z_min", "z_max", "x_range", "y_range", "camera", "resolution", "min_cluster_size")


def world_map(depth_m, intrinsic, cam2world):
    """HxWx3 float32 world xyz (m) of every pixel of a top-down depth image ``depth_m`` (HxW, metres along the optical
    axis), from the 3x3 ``intrinsic`` and the 4x4 camera-to-world pose ``cam2world`` of the same render."""
    import numpy as np
    depth = np.asarray(depth_m, np.float64)
    K, T = np.asarray(intrinsic, np.float64), np.asarray(cam2world, np.float64)
    rows, cols = np.meshgrid(np.arange(depth.shape[0], dtype=np.float64), np.arange(depth.shape[1], dtype=np.float64),
                             indexing="ij")
    camera = np.stack([(cols - K[0, 2]) * depth / K[0, 0], (rows - K[1, 2]) * depth / K[1, 1], depth], axis=-1)
    return (camera @ T[:3, :3].T + T[:3, 3]).astype(np.float32)


def valid_point(xyz):
    """RPent's validity rule for one world-map entry: finite and not the all-zero placeholder."""
    import numpy as np
    return bool(np.isfinite(xyz).all() and abs(float(xyz.sum())) > 1e-6)


def _r4(values):
    return [round(float(value), 4) for value in values]


def _unexpected(arguments, allowed):
    unknown = sorted(set(arguments) - set(allowed))
    if unknown:
        raise ValueError("unexpected_world_map_arguments:" + ",".join(unknown))


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"invalid_world_map_argument:{name}")
    return float(value)


def _range(value, name):
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"invalid_world_map_argument:{name}")
    return [_number(item, name) for item in value]


def back_project_batch(world, pixels, step, camera, resolution):
    """RPent's back_project_batch reply on ``world`` (the map of record ``step``): every [row, col] of ``pixels`` with
    its world xyz rounded to 0.1 mm or why it has none, and the per-axis median of the valid ones."""
    import numpy as np
    results, valid = [], []
    h, w = world.shape[:2]
    for pixel in pixels:
        if not isinstance(pixel, (list, tuple)) or len(pixel) != 2:
            results.append({"pixel": pixel, "world_xyz": None, "valid": False, "error": "pixel must be [row, col]"})
            continue
        row, col = int(pixel[0]), int(pixel[1])
        if row < 0 or row >= h or col < 0 or col >= w:
            results.append({"pixel": pixel, "world_xyz": None, "valid": False,
                            "error": f"pixel ({row},{col}) out of bounds ({h}x{w})"})
            continue
        xyz = world[row, col, :3]
        if not valid_point(xyz):
            results.append({"pixel": pixel, "world_xyz": None, "valid": False, "error": "invalid world xyz at pixel"})
            continue
        results.append({"pixel": [row, col], "world_xyz": _r4(xyz), "valid": True, "error": None})
        valid.append([float(xyz[0]), float(xyz[1]), float(xyz[2])])
    summary = {"valid_count": len(valid), "total_count": len(pixels)}
    if valid:
        summary["median_xyz"] = _r4(np.median(valid, axis=0))
    return {"results": results, "summary": summary, "step": step, "camera": camera, "resolution": resolution}


def query_world_map(world, z_min=0.85, z_max=0.95, x_range=None, y_range=None, min_cluster_size=10):
    """RPent's query_world_map reply on ``world``: pixels with z_min <= z <= z_max (m; optional x/y ranges), every
    CLUSTER_SAMPLE_STRIDE-th of them binned on a coarse image grid; each bin with at least ``min_cluster_size`` samples
    is a cluster (median centre, bounding box, one sample pixel), at most MAX_CLUSTERS, largest first."""
    import numpy as np
    z = world[:, :, 2]
    mask = (z >= z_min) & (z <= z_max) & np.isfinite(z)
    if x_range:
        mask &= (world[:, :, 0] >= x_range[0]) & (world[:, :, 0] <= x_range[1])
    if y_range:
        mask &= (world[:, :, 1] >= y_range[0]) & (world[:, :, 1] <= y_range[1])
    ys, xs = np.where(mask)
    total = len(ys)
    if total < min_cluster_size:
        return {"clusters": [], "summary": {"total_clusters": 0, "total_pixels_matched": 0}}
    h, w = world.shape[:2]
    grid = max(8, min(32, h // 32))
    cell_h, cell_w = max(1, h // grid), max(1, w // grid)
    cells = {}
    for i in range(0, total, CLUSTER_SAMPLE_STRIDE):
        y, x = int(ys[i]), int(xs[i])
        cell = cells.setdefault((y // cell_h, x // cell_w), {"pixels": [], "points": []})
        cell["pixels"].append((y, x))
        cell["points"].append(world[y, x, :3])
    clusters = []
    for cell in cells.values():
        if len(cell["pixels"]) < min_cluster_size:
            continue
        points = np.array(cell["points"])
        clusters.append({"center_xyz": _r4(np.median(points, axis=0)), "pixel_count": len(cell["pixels"]),
                         "bbox_xyz": {"min": _r4(points.min(axis=0)), "max": _r4(points.max(axis=0))},
                         "sample_pixels": [list(cell["pixels"][len(cell["pixels"]) // 2])]})
    clusters.sort(key=lambda cluster: -cluster["pixel_count"])
    return {"clusters": clusters[:MAX_CLUSTERS],
            "summary": {"total_clusters": len(clusters[:MAX_CLUSTERS]), "total_pixels_matched": total}}


def answer(name, arguments, record, cameras):
    """The reply to world-map query ``name`` with the actor's ``arguments`` on the observation record ``record``.

    ``cameras``: the run's actor camera ids. An argument the query does not take, a camera the run does not publish
    or a malformed value is a ValueError (the call is refused); a map the record does not hold is an error reply, as
    RPent answers: only the actor-resolution ('low') map is recorded."""
    arguments = dict(arguments or {})
    camera = arguments.get("camera") or "agentview"
    if camera not in cameras:
        raise ValueError(f"invalid_camera:{camera}")
    resolution = arguments.get("resolution") or "low"
    if resolution not in ("low", "high"):
        raise ValueError("invalid_world_map_argument:resolution")
    if name == "back_project_batch":
        _unexpected(arguments, BACK_PROJECT_ARGUMENTS)
        pixels, step = arguments.get("pixels"), arguments.get("step")
        if not isinstance(pixels, list) or not 1 <= len(pixels) <= MAX_PIXELS:
            raise ValueError("invalid_world_map_argument:pixels")
        if step is not None and (type(step) is not int or step < 0):
            raise ValueError("invalid_world_map_argument:step")
    elif name == "query_world_map":
        _unexpected(arguments, QUERY_ARGUMENTS)
        step = None                                    # RPent's query reads the latest map
        z_min = _number(arguments.get("z_min", 0.85), "z_min")
        z_max = _number(arguments.get("z_max", 0.95), "z_max")
        x_range, y_range = _range(arguments.get("x_range"), "x_range"), _range(arguments.get("y_range"), "y_range")
        size = arguments.get("min_cluster_size", 10)
        if type(size) is not int or size < 1:
            raise ValueError("invalid_world_map_argument:min_cluster_size")
    else:
        raise ValueError(f"backend_query_unavailable:{name}")
    if resolution == "high":
        return {"error": f"{camera} has no high-resolution world map"}
    index = record.latest_step if step is None else step
    world = record.world(camera, index) if index is not None else None
    if world is None:
        return {"error": f"{camera} low-resolution world map not recorded for step {index}"}
    if name == "back_project_batch":
        return back_project_batch(world, pixels, index, camera, resolution)
    return query_world_map(world, z_min, z_max, x_range, y_range, size)
