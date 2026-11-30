"""World maps of the RoboCasa actor cameras computed by the worker (world_maps.py; robocasa.state_record=
'observation_v1'): the back-projection formula of the world maps RPent records for the v1 condition, and the
back_project_batch / query_world_map replies of RPent's tools on the same map.

CPU only. The reference functions below are the bodies of RPent's tools (RLinf/RPent robots/robocasa/tools.py,
Apache-2.0) applied to an in-memory map.
"""
import unittest

import numpy as np

from auriga.robot.backends.robocasa.world_maps import back_project_batch, query_world_map, world_map


def rpent_back_project_batch(world_map, pixels):
    """RPent's back_project_batch body (robots/robocasa/tools.py, Apache-2.0) on an in-memory map, as the reference."""
    results, valid_xyzs = [], []
    for pixel in pixels:
        if not isinstance(pixel, (list, tuple)) or len(pixel) != 2:
            results.append({"pixel": pixel, "world_xyz": None, "valid": False, "error": "pixel must be [row, col]"})
            continue
        row, col = int(pixel[0]), int(pixel[1])
        h, w = world_map.shape[:2]
        if row < 0 or row >= h or col < 0 or col >= w:
            results.append({"pixel": pixel, "world_xyz": None, "valid": False,
                            "error": f"pixel ({row},{col}) out of bounds ({h}x{w})"})
            continue
        xyz = world_map[row, col, :3]
        if not np.isfinite(xyz).all() or abs(float(xyz.sum())) <= 1e-6:
            results.append({"pixel": pixel, "world_xyz": None, "valid": False, "error": "invalid world xyz at pixel"})
            continue
        results.append({"pixel": [row, col], "world_xyz": [round(float(xyz[0]), 4), round(float(xyz[1]), 4),
                                                           round(float(xyz[2]), 4)], "valid": True, "error": None})
        valid_xyzs.append([float(xyz[0]), float(xyz[1]), float(xyz[2])])
    summary = {"valid_count": len(valid_xyzs), "total_count": len(pixels)}
    if valid_xyzs:
        median = np.median(valid_xyzs, axis=0)
        summary["median_xyz"] = [round(float(median[0]), 4), round(float(median[1]), 4), round(float(median[2]), 4)]
    return {"results": results, "summary": summary}


def rpent_query_world_map(world_map, z_min=0.85, z_max=0.95, x_range=None, y_range=None, min_cluster_size=10):
    """RPent's query_world_map body (robots/robocasa/tools.py, Apache-2.0) on an in-memory map, as the reference."""
    z = world_map[:, :, 2]
    mask = (z >= z_min) & (z <= z_max) & np.isfinite(z)
    if x_range:
        x = world_map[:, :, 0]
        mask &= (x >= x_range[0]) & (x <= x_range[1])
    if y_range:
        y = world_map[:, :, 1]
        mask &= (y >= y_range[0]) & (y <= y_range[1])
    ys, xs = np.where(mask)
    total_pixels = len(ys)
    if total_pixels < min_cluster_size:
        return {"clusters": [], "summary": {"total_clusters": 0, "total_pixels_matched": 0}}
    h, w = world_map.shape[:2]
    grid_cells = max(8, min(32, h // 32))
    cell_h, cell_w = max(1, h // grid_cells), max(1, w // grid_cells)
    cells = {}
    for i in range(0, len(ys), 5):
        y, x = int(ys[i]), int(xs[i])
        key = (y // cell_h, x // cell_w)
        if key not in cells:
            cells[key] = {"pixels": [], "world_pts": []}
        cells[key]["pixels"].append((y, x))
        cells[key]["world_pts"].append(world_map[y, x, :3])
    clusters = []
    for data in cells.values():
        if len(data["pixels"]) < min_cluster_size:
            continue
        pts = np.array(data["world_pts"])
        center, bbox_min, bbox_max = np.median(pts, axis=0), pts.min(axis=0), pts.max(axis=0)
        clusters.append({"center_xyz": [round(float(v), 4) for v in center], "pixel_count": len(data["pixels"]),
                         "bbox_xyz": {"min": [round(float(v), 4) for v in bbox_min],
                                      "max": [round(float(v), 4) for v in bbox_max]},
                         "sample_pixels": [list(data["pixels"][len(data["pixels"]) // 2])]})
    clusters.sort(key=lambda c: -c["pixel_count"])
    return {"clusters": clusters[:20], "summary": {"total_clusters": len(clusters[:20]),
                                                   "total_pixels_matched": total_pixels}}


class RPentReplyEquivalenceTests(unittest.TestCase):
    """The worker's own world-map queries give RPent's replies on the same map (a kitchen-like 256 x 256 map)."""

    def setUp(self):
        rng = np.random.default_rng(7)
        rows, cols = np.mgrid[0:256, 0:256]
        world = np.stack([0.5 + rows * 0.004, -0.5 + cols * 0.004, np.full((256, 256), 0.0)], axis=-1)
        world[40:120, 30:200, 2] = 0.9 + rng.normal(0, 0.01, (80, 170))      # a counter top
        world[60:80, 60:90, 2] = 1.02                                         # an object on it
        world[200:, :, 2] = 0.05 + rng.normal(0, 0.02, (56, 256))             # floor
        world[0, 0] = [0.0, 0.0, 0.0]                                         # the all-zero placeholder
        world[1, 1] = [np.nan, 0.0, 1.0]
        self.world = world.astype(np.float32)

    def test_back_project_batch_equals_rpent(self):
        pixels = [[70, 70], [0, 0], [1, 1], [300, 2], [-1, 0], [5], "x", [100, 150], [210, 10]]
        reference = rpent_back_project_batch(self.world, pixels)
        self.assertEqual(back_project_batch(self.world, pixels, 3, "agentview", "low"),
                         dict(reference, step=3, camera="agentview", resolution="low"))

    def test_query_world_map_equals_rpent(self):
        for kwargs in ({}, {"z_min": 0.0, "z_max": 0.12}, {"z_min": 1.0, "z_max": 1.1, "min_cluster_size": 3},
                       {"x_range": [0.6, 0.8], "y_range": [-0.3, 0.2]}, {"z_min": 5.0}):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(query_world_map(self.world, **kwargs), rpent_query_world_map(self.world, **kwargs))


class WorldMapFormulaTests(unittest.TestCase):
    def test_the_formula_of_rpents_world_maps(self):
        """RPent: world = T_pixel_to_world @ [col z, row z, z, 1], T_pixel_to_world = inverse(K_exp @ inverse(T_world_camera))
        with the depth image flipped to row 0 = top; here the depth is already top-down."""
        rng = np.random.default_rng(3)
        size = 16
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rotation *= np.sign(np.linalg.det(rotation))
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = rotation, [0.4, -0.2, 1.3]
        intrinsic = [[14.0, 0.0, size / 2], [0.0, 14.0, size / 2], [0.0, 0.0, 1.0]]
        depth = rng.uniform(0.2, 2.0, (size, size)).astype(np.float32)
        K = np.eye(4)
        K[:3, :3] = intrinsic
        pixel_to_world = np.linalg.inv(K @ np.linalg.inv(pose))
        rows, cols = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
        homogeneous = np.stack([cols * depth, rows * depth, depth, np.ones_like(depth)], axis=-1)
        world = world_map(depth, intrinsic, pose)
        self.assertEqual((world.shape, world.dtype), ((size, size, 3), np.float32))
        np.testing.assert_allclose(world, (homogeneous @ pixel_to_world.T)[..., :3], atol=1e-5)
        # The pixel at the principal point lies on the optical axis (the pose's z column) at its depth.
        np.testing.assert_allclose(world[size // 2, size // 2], pose[:3, 3] + depth[size // 2, size // 2] * rotation[:, 2],
                                   atol=1e-5)


if __name__ == "__main__":
    unittest.main()
