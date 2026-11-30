"""Lift a 2-D object mask to 3-D on one RPent world map (features.robocasa_object_table; pure numpy).

The worker passes the world map RPent wrote for the observation the mask was segmented on (HxWx3 world metres,
pixel-aligned with the published image, row 0 = top), the camera centre recorded at that map's capture, the robot's
own collision boxes at that capture (used only to drop robot pixels) and the mask. Everything returned is measured on
the visible surface the map recorded: occluded parts of an object are missing, so extents are lower bounds and
bottom_z is the lowest *visible* point. Nothing here reads object or fixture state.
Field meanings and formulas: docs/development/robocasa-geometry-evidence.md (section D).
"""
from __future__ import annotations

import base64
import math

import numpy as np

from .map_quality import PIXEL_ORDER, valid_world

RING_PX_RANGE = (2, 12)              # ring_px bounds (px)
RING_PX_DEFAULT = 4
SELF_EXCLUSION_RANGE_M = (0.0, 0.05)  # self_exclusion_m bounds (m); default robocasa_clearance.SELF_EXCLUSION_M
TOP_PERCENTILE, BOTTOM_PERCENTILE = 98.0, 2.0  # top_z / bottom_z and the p98-p2 footprint spans
METHOD = ("points = world-map entries of the mask pixels that are valid, nearer than far_range_m to the camera and "
          "farther than self_exclusion_m from every robot collision box at map capture; centre_m = per-axis median; "
          "top_z/bottom_z = p98/p2 of z; length/width = p98-p2 spans along the major/minor horizontal principal axes; "
          "yaw_deg = major-axis heading in the world xy plane, in (-90, 90]; ring_z_m = median z of the same kind of "
          "points in a ring_px square (Chebyshev) dilation ring around the mask")


def encode_mask(mask):
    """{shape [H, W], bbox [r0, c0, r1, c1] inclusive, mask_b64 = packbits of the bbox crop, row-major}; an empty
    mask has bbox None and no bits."""
    mask = np.asarray(mask, bool)
    rows, cols = np.nonzero(mask)
    if not rows.size:
        return dict(shape=list(mask.shape), bbox=None, mask_b64="")
    r0, r1, c0, c1 = int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())
    crop = mask[r0:r1 + 1, c0:c1 + 1]
    return dict(shape=list(mask.shape), bbox=[r0, c0, r1, c1],
                mask_b64=base64.b64encode(np.packbits(crop.reshape(-1)).tobytes()).decode("ascii"))


def decode_mask(item):
    """Inverse of encode_mask; ValueError('invalid_mask') on a malformed entry."""
    try:
        h, w = (int(v) for v in item["shape"])
        mask = np.zeros((h, w), bool)
        if item.get("bbox") is None:
            return mask
        r0, c0, r1, c1 = (int(v) for v in item["bbox"])
        if not (0 <= r0 <= r1 < h and 0 <= c0 <= c1 < w):
            raise ValueError
        n = (r1 - r0 + 1) * (c1 - c0 + 1)
        bits = np.unpackbits(np.frombuffer(base64.b64decode(item["mask_b64"]), np.uint8))
        if bits.size < n:
            raise ValueError
        mask[r0:r1 + 1, c0:c1 + 1] = bits[:n].reshape(r1 - r0 + 1, c1 - c0 + 1).astype(bool)
        return mask
    except (KeyError, TypeError, ValueError):
        raise ValueError("invalid_mask") from None


def dilate(mask, radius):
    """Square (Chebyshev) dilation by ``radius`` px, image borders not wrapped."""
    out = np.asarray(mask, bool).copy()
    for _ in range(int(radius)):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        grown[1:, 1:] |= out[:-1, :-1]
        grown[:-1, :-1] |= out[1:, 1:]
        grown[1:, :-1] |= out[:-1, 1:]
        grown[:-1, 1:] |= out[1:, :-1]
        out = grown
    return out


def _near_boxes(points, boxes, margin):
    if not boxes or not len(points):
        return np.zeros(len(points), bool)
    from .clearance import near_boxes
    return near_boxes(points, [tuple(np.asarray(v, float) for v in box) for box in boxes], float(margin))


def _r(value, digits=4):
    return None if value is None else round(float(value), digits)


def lift_mask(world, mask, cam_pos, robot_boxes, far_range, ring_px=RING_PX_DEFAULT, self_exclusion_m=0.03):
    """3-D measurements of one mask on one world map (see METHOD). ``robot_boxes``: [(centre, rotation, half extents)].

    Pixel counts: n_mask_px = mask pixels; invalid_px = invalid map entries; far_px = at/after far_range;
    robot_excluded_px = within self_exclusion_m of a robot box; n_points = what remains (every 3-D field uses only
    these). pixel_bbox = [r0, c0, r1, c1] of the mask (inclusive); centroid_px = the kept pixel nearest the mean
    [row, col] of the kept pixels (a pixel whose map point is part of the measurement, usable as target_px).
    status 'no_points' when nothing remains (3-D fields null)."""
    world = np.asarray(world, float)[..., :3]
    mask = np.asarray(mask, bool)
    if mask.shape != world.shape[:2]:
        raise ValueError("mask_shape_mismatch")
    valid = valid_world(world)
    cam = np.asarray(cam_pos, float)
    region = dilate(mask, ring_px)
    usable = np.zeros(mask.shape, bool)
    rr, cc = np.nonzero(region & valid)
    points = world[rr, cc]
    near = np.linalg.norm(points - cam, axis=1) < float(far_range)
    robot = _near_boxes(points, robot_boxes, self_exclusion_m)
    usable[rr, cc] = near & ~robot
    far_map = np.zeros(mask.shape, bool)
    far_map[rr, cc] = ~near
    robot_map = np.zeros(mask.shape, bool)
    robot_map[rr, cc] = near & robot
    kept = mask & usable
    rows, cols = np.nonzero(mask)
    out = dict(n_mask_px=int(mask.sum()), invalid_px=int((mask & ~valid).sum()), far_px=int((mask & far_map).sum()),
               robot_excluded_px=int((mask & robot_map).sum()), n_points=int(kept.sum()),
               pixel_bbox=[int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max())] if rows.size else None)
    ring = region & ~mask & usable
    out["ring_points"] = int(ring.sum())
    out["ring_z_m"] = _r(np.median(world[ring][:, 2])) if out["ring_points"] else None
    if not out["n_points"]:
        return dict(out, status="no_points", centroid_px=None, centre_m=None, top_z=None, bottom_z=None, length=None,
                    width=None, yaw_deg=None)
    kr, kc = np.nonzero(kept)
    mean = np.array([kr.mean(), kc.mean()])
    k = int(np.argmin((kr - mean[0]) ** 2 + (kc - mean[1]) ** 2))
    pts = world[kr, kc]
    centre = np.median(pts, axis=0)
    z = pts[:, 2]
    xy = pts[:, :2] - centre[:2]
    yaw = length = width = None
    if len(pts) >= 3:
        evals, evecs = np.linalg.eigh(np.cov(xy.T))
        major = evecs[:, int(np.argmax(evals))]
        minor = np.array([-major[1], major[0]])
        along, across = xy @ major, xy @ minor
        length = float(np.percentile(along, TOP_PERCENTILE) - np.percentile(along, BOTTOM_PERCENTILE))
        width = float(np.percentile(across, TOP_PERCENTILE) - np.percentile(across, BOTTOM_PERCENTILE))
        yaw = math.degrees(math.atan2(major[1], major[0]))
        if yaw <= -90.0:
            yaw += 180.0
        elif yaw > 90.0:
            yaw -= 180.0
    return dict(out, status="measured", centroid_px=[int(kr[k]), int(kc[k])], centre_m=[_r(v) for v in centre],
                top_z=_r(np.percentile(z, TOP_PERCENTILE)), bottom_z=_r(np.percentile(z, BOTTOM_PERCENTILE)),
                length=_r(length), width=_r(width), yaw_deg=None if yaw is None else round(yaw, 1))


__all__ = ["PIXEL_ORDER", "METHOD", "decode_mask", "dilate", "encode_mask", "lift_mask"]
