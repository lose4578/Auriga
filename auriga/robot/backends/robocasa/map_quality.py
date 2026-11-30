"""Per-pixel quality numbers of RPent world-map back-projection (features.world_map_quality).

Pure numpy: the worker passes the world map RPent's back_project_batch read (HxWx3 world metres, row 0 = top of
the published image), the camera centre and robot pose recorded when that map was captured, and the [row, col]
pixels. Every value is a measurement on that map; nothing here applies a threshold, vetoes or rewrites a pixel.
Field meanings, formulas and units: docs/development/robocasa-geometry-evidence.md.
"""
from __future__ import annotations

import numpy as np

from .motion import BASE_BODY_RADIUS_M

DISCONTINUITY_WINDOW_PX = 5     # default k of the k x k window around each pixel
QUALITY_WINDOWS_PX = (3, 5, 7)  # back_project_batch quality_window_px choices
PIXEL_ORDER = "[row, col], row 0 = top of the published image"
# The 4 lines through the centre pixel (column, row and both diagonals) along which the second difference is taken.
AXES = ((0, 1), (1, 0), (1, 1), (1, -1))
DISCONTINUITY_METHOD = ("max |r(c+n*a) - 2 r(c) + r(c-n*a)| over the 4 axes a (row, column, 2 diagonals) and offsets "
                        "n = 1..k//2 of the k x k window, r = range to the camera centre; a pair is skipped when either "
                        "end is outside the image or invalid")


def valid_world(world):
    """RPent's validity rule for a world-map entry: finite and not the all-zero placeholder."""
    world = np.asarray(world, float)
    return np.isfinite(world).all(axis=-1) & (np.abs(world.sum(axis=-1)) > 1e-6)


def inside_boxes(point, boxes):
    """Whether ``point`` lies inside any oriented box (centre, rotation, half extents)."""
    for centre, R, half in boxes:
        local = (np.asarray(point, float) - np.asarray(centre, float)) @ np.asarray(R, float)
        if np.all(np.abs(local) <= np.asarray(half, float)):
            return True
    return False


def pixel_quality(world_hw3, cam_pos, pixels_rc, window, grip_site, base_xy, base_radius_m=BASE_BODY_RADIUS_M,
                  base_boxes=None):
    """Quality of each [row, col] in ``pixels_rc``; None where the pixel is out of bounds or its map entry is invalid
    (RPent reports those with an error of its own).

    depth_discontinuity_m: DISCONTINUITY_METHOD (None when no pair is usable). A second difference cancels the range
    gradient of a planar surface, so oblique table and floor pixels stay near 0 while a depth edge inside the
    window reads about the jump. window_pairs_used/_outside_image/_invalid count the 4 * (k//2) pairs.
    range_to_camera_m: ||W - cam_pos||. dist_to_grip_site_m: ||W - grip_site||. dist_to_base_axis_m: horizontal
    distance of W from the base origin; inside_base_body_radius: dist_to_base_axis_m <= base_radius_m (horizontal
    only; the circle circumscribes the offset base box). inside_base_collision_box (only with ``base_boxes``, the
    base's collision boxes at capture): W lies inside one of them in 3-D.
    """
    if window not in QUALITY_WINDOWS_PX:
        raise ValueError(f"invalid_quality_window_px:{window}")
    world = np.asarray(world_hw3, float)[..., :3]
    h, w = world.shape[:2]
    cam, grip, base = np.asarray(cam_pos, float), np.asarray(grip_site, float), np.asarray(base_xy, float)[:2]
    valid = valid_world(world)
    rng = np.linalg.norm(world - cam, axis=-1)
    half = window // 2
    out = []
    for pixel in pixels_rc:
        row, col = int(pixel[0]), int(pixel[1])
        if not (0 <= row < h and 0 <= col < w) or not valid[row, col]:
            out.append(None)
            continue
        seconds, outside, invalid = [], 0, 0
        for dr, dc in AXES:
            for n in range(1, half + 1):
                ends = ((row + n * dr, col + n * dc), (row - n * dr, col - n * dc))
                if not all(0 <= r < h and 0 <= c < w for r, c in ends):
                    outside += 1
                elif not all(valid[r, c] for r, c in ends):
                    invalid += 1
                else:
                    seconds.append(abs(rng[ends[0]] - 2.0 * rng[row, col] + rng[ends[1]]))
        point = world[row, col]
        base_distance = float(np.linalg.norm(point[:2] - base))
        item = dict(depth_discontinuity_m=round(float(max(seconds)), 4) if seconds else None,
                    window_pairs_used=len(seconds), window_pairs_outside_image=outside, window_pairs_invalid=invalid,
                    range_to_camera_m=round(float(rng[row, col]), 4),
                    dist_to_grip_site_m=round(float(np.linalg.norm(point - grip)), 4),
                    dist_to_base_axis_m=round(base_distance, 4),
                    inside_base_body_radius=bool(base_distance <= base_radius_m))
        if base_boxes is not None:
            item["inside_base_collision_box"] = inside_boxes(point, base_boxes)
        out.append(item)
    return out
