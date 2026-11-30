"""Per-pixel world-map quality numbers (map_quality.py; v1 features.world_map_quality, off in the parity condition).

CPU only: a synthetic world map (planar table plus a box) stands in for an RPent world map.
"""
import unittest

import numpy as np

from auriga.robot.backends.robocasa.map_quality import DISCONTINUITY_WINDOW_PX, pixel_quality
from auriga.robot.backends.robocasa.motion import BASE_BODY_RADIUS_M

SIZE, PITCH, TABLE_Z, BOX_Z = 256, 0.005, 0.9, 1.1
BOX = (100, 150, 100, 150)  # rows [100, 150), cols [100, 150)
CAMERA = np.array([0.0, 0.0, 2.0])


def world_map():
    """Top-down synthetic map: x = (col - 128) * PITCH, y = (row - 128) * PITCH, z = table or box top."""
    rows, cols = np.mgrid[0:SIZE, 0:SIZE]
    world = np.stack([(cols - 128) * PITCH, (rows - 128) * PITCH, np.full((SIZE, SIZE), TABLE_Z)], axis=-1)
    r0, r1, c0, c1 = BOX
    world[r0:r1, c0:c1, 2] = BOX_Z
    world[5, 5] = 0.0  # RPent's invalid placeholder
    return world.astype(np.float32)


def xyz(row, col):
    z = BOX_Z if BOX[0] <= row < BOX[1] and BOX[2] <= col < BOX[3] else TABLE_Z
    return np.array([(col - 128) * PITCH, (row - 128) * PITCH, z])


class PixelQualityTests(unittest.TestCase):
    def quality(self, pixels, window=DISCONTINUITY_WINDOW_PX, grip=(5.0, 5.0, 5.0), base=(5.0, 5.0)):
        return pixel_quality(world_map(), CAMERA, pixels, window, grip, base)

    def test_plane_is_continuous_and_a_box_edge_jumps_by_its_height(self):
        plane, edge, top = self.quality([[60, 60], [100, 125], [125, 125]])
        self.assertLess(plane["depth_discontinuity_m"], 0.01)
        self.assertAlmostEqual(edge["depth_discontinuity_m"], BOX_Z - TABLE_Z, delta=0.02)
        self.assertLess(top["depth_discontinuity_m"], 0.01)
        self.assertEqual((plane["window_pairs_used"], plane["window_pairs_outside_image"],
                          plane["window_pairs_invalid"]), (8, 0, 0))

    def test_oblique_planes_stay_near_zero_and_an_edge_still_jumps(self):
        """A floor seen at grazing angles: range grows fast across the image, but its second difference does not."""
        cam = np.array([0.0, 0.0, 1.0])
        rows, cols = np.mgrid[0:SIZE, 0:SIZE]
        # Rays of a pinhole looking 80 deg off nadir (f = 128 px) hit the floor z = 0.
        f, tilt = 128.0, np.radians(80.0)
        d_cam = np.stack([(cols - 128) / f, (rows - 128) / f, np.ones((SIZE, SIZE))], axis=-1)
        R = np.array([[1, 0, 0], [0, -np.cos(tilt), np.sin(tilt)], [0, -np.sin(tilt), -np.cos(tilt)]])
        rays = d_cam @ R.T
        t = -cam[2] / np.minimum(rays[..., 2], -1e-3)
        floor = cam + t[..., None] * rays
        floor[rays[..., 2] > -0.05] = 0.0  # above the horizon: invalid
        world = floor.copy()
        world[150:, 120:, 2] = 0.3  # a raised patch: its border is a depth edge
        pixels = [[250, 60], [200, 60], [170, 60], [140, 60], [150, 120]]
        q = pixel_quality(world, cam, pixels, 5, [9, 9, 9], [9, 9])
        rng = np.linalg.norm(floor - cam, axis=-1)
        first = [np.abs(rng[r - 2:r + 3, c - 2:c + 3] - rng[r, c]).max() for r, c in pixels[:4]]
        # Incidence 49, 35, 25 deg (ranges 1.3-2.4 m): the first-difference spread is 0.015-0.08 m, the metric < 0.01 m.
        for item, spread in zip(q[:3], first[:3]):
            self.assertLess(item["depth_discontinuity_m"], 0.01)
            self.assertLess(item["depth_discontinuity_m"], spread / 5)
        # Grazing (13.5 deg, 4.3 m): curvature leaves a residual of a few cm, still well under the first difference.
        self.assertLess(q[3]["depth_discontinuity_m"], first[3] / 5)
        self.assertGreater(q[3]["depth_discontinuity_m"], 0.01)
        edge = q[4]
        self.assertGreater(edge["depth_discontinuity_m"], 0.1)

    def test_range_is_the_distance_to_the_camera_centre(self):
        for row, col in ((40, 40), (125, 125), (255, 3)):
            quality, = self.quality([[row, col]])
            self.assertAlmostEqual(quality["range_to_camera_m"], float(np.linalg.norm(xyz(row, col) - CAMERA)), places=3)

    def test_robot_distances_and_the_base_radius_flag(self):
        near, far = pixel_quality(world_map(), CAMERA, [[128, 128], [128, 250]], 5, grip_site=xyz(128, 128) + [0, 0, 0.01],
                                  base_xy=[0.0, 0.0])
        self.assertAlmostEqual(near["dist_to_grip_site_m"], 0.01, places=4)
        self.assertEqual(near["dist_to_base_axis_m"], 0.0)
        self.assertTrue(near["inside_base_body_radius"])
        self.assertAlmostEqual(far["dist_to_base_axis_m"], 122 * PITCH, places=4)
        self.assertEqual(far["inside_base_body_radius"], 122 * PITCH <= BASE_BODY_RADIUS_M)
        self.assertFalse(pixel_quality(world_map(), CAMERA, [[128, 0]], 5, xyz(0, 0), [0.0, 0.0],
                                       base_radius_m=0.1)[0]["inside_base_body_radius"])
        self.assertNotIn("inside_base_collision_box", near)
        # A box about the table point (95, 95); the box-top point (105, 105) is over it but above it: 3-D containment.
        boxes = [(xyz(95, 95), np.eye(3), [0.1, 0.1, 0.05])]
        on_box, beside, above = pixel_quality(world_map(), CAMERA, [[95, 95], [95, 130], [105, 105]], 5,
                                              xyz(0, 0), [0.0, 0.0], base_boxes=boxes)
        self.assertEqual((on_box["inside_base_collision_box"], beside["inside_base_collision_box"],
                          above["inside_base_collision_box"]), (True, False, False))
        self.assertTrue(above["inside_base_body_radius"])

    def test_window_bounds_at_corners_and_invalid_pixels(self):
        corner, last, beside_invalid, invalid, outside = self.quality([[0, 0], [255, 255], [6, 6], [5, 5], [256, 0]])
        self.assertEqual((corner["window_pairs_outside_image"], corner["window_pairs_used"]), (8, 0))
        self.assertIsNone(corner["depth_discontinuity_m"])  # no usable pair at an image corner
        self.assertEqual(last["window_pairs_outside_image"], 8)
        self.assertEqual((beside_invalid["window_pairs_invalid"], beside_invalid["window_pairs_used"]), (1, 7))
        self.assertIsNone(invalid)
        self.assertIsNone(outside)
        edge_row, = self.quality([[0, 60]])
        self.assertEqual((edge_row["window_pairs_used"], edge_row["window_pairs_outside_image"]), (2, 6))
        seven, = self.quality([[0, 0]], window=7)
        self.assertEqual(seven["window_pairs_outside_image"], 12)
        with self.assertRaisesRegex(ValueError, "invalid_quality_window_px"):
            self.quality([[0, 0]], window=4)


PIXELS = [[100, 125], [125, 125], [5, 5]]


if __name__ == "__main__":
    unittest.main()
