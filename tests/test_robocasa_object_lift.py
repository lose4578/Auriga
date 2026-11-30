"""Object-table mask lifting: SAM 3.1 text masks lifted to 3-D on RoboCasa world maps (object_lift.py).

CPU only: a synthetic top-down world map (table plane plus a box) and fake robot boxes stand in for the kitchen; the
worker's lift_masks query on the same maps is covered in test_robocasa_worker.
"""
import unittest

import numpy as np

from auriga.robot.backends.robocasa.object_lift import decode_mask, dilate, encode_mask, lift_mask

SIZE, PITCH, TABLE_Z, BOX_Z = 256, 0.005, 0.9, 1.1
BOX = (110, 130, 90, 170)  # rows [110, 130), cols [90, 170): 0.40 m along x, 0.10 m along y
CAMERA = np.array([0.0, 0.0, 2.0])
FAR = 10.0


def world_map():
    rows, cols = np.mgrid[0:SIZE, 0:SIZE]
    world = np.stack([(cols - 128) * PITCH, (rows - 128) * PITCH, np.full((SIZE, SIZE), TABLE_Z)], axis=-1)
    r0, r1, c0, c1 = BOX
    world[r0:r1, c0:c1, 2] = BOX_Z
    return world.astype(np.float32)


def xyz(row, col):
    z = BOX_Z if BOX[0] <= row < BOX[1] and BOX[2] <= col < BOX[3] else TABLE_Z
    return np.array([(col - 128) * PITCH, (row - 128) * PITCH, z])


def box_mask():
    mask = np.zeros((SIZE, SIZE), bool)
    r0, r1, c0, c1 = BOX
    mask[r0:r1, c0:c1] = True
    return mask


class LiftMaskTests(unittest.TestCase):
    def test_box_on_a_plane(self):
        out = lift_mask(world_map(), box_mask(), CAMERA, [], FAR, ring_px=4, self_exclusion_m=0.03)
        self.assertEqual(out["status"], "measured")
        self.assertEqual((out["n_mask_px"], out["n_points"], out["invalid_px"], out["far_px"], out["robot_excluded_px"]),
                         (1600, 1600, 0, 0, 0))
        np.testing.assert_allclose(out["centre_m"], [0.0075, -0.0425, BOX_Z], atol=0.003)
        self.assertAlmostEqual(out["top_z"], BOX_Z, places=3)
        self.assertAlmostEqual(out["bottom_z"], BOX_Z, places=3)
        self.assertAlmostEqual(out["length"], 0.40, delta=0.03)
        self.assertAlmostEqual(out["width"], 0.10, delta=0.02)
        self.assertAlmostEqual(abs(out["yaw_deg"]), 0.0, delta=1.0)
        self.assertAlmostEqual(out["ring_z_m"], TABLE_Z, places=3)
        self.assertEqual(out["pixel_bbox"], [110, 90, 129, 169])
        row, col = out["centroid_px"]
        self.assertTrue(box_mask()[row, col])
        self.assertLessEqual(abs(row - 119.5) + abs(col - 129.5), 1.0)

    def test_rotated_footprint_reports_its_yaw(self):
        rows, cols = np.mgrid[0:SIZE, 0:SIZE]
        mask = (np.abs((rows - 128) - (cols - 128)) <= 3) & (np.abs(rows - 128) <= 30)  # a strip along x = y
        out = lift_mask(world_map(), mask, CAMERA, [], FAR)
        self.assertAlmostEqual(out["yaw_deg"], 45.0, delta=3.0)
        self.assertGreater(out["length"], 3 * out["width"])

    def test_invalid_far_and_robot_pixels_are_excluded_and_counted(self):
        world = world_map()
        world[115, 100] = 0.0                        # RPent invalid placeholder
        world[115, 101] = [50.0, 50.0, 50.0]         # beyond far_range from the camera
        robot = [(xyz(120, 150), np.eye(3), np.array([0.012, 0.012, 0.05]))]
        out = lift_mask(world, box_mask(), CAMERA, robot, FAR, ring_px=4, self_exclusion_m=0.0)
        self.assertEqual((out["invalid_px"], out["far_px"]), (1, 1))
        self.assertGreater(out["robot_excluded_px"], 0)
        self.assertEqual(out["n_points"], 1600 - 2 - out["robot_excluded_px"])
        wider = lift_mask(world, box_mask(), CAMERA, robot, FAR, ring_px=4, self_exclusion_m=0.03)
        self.assertGreater(wider["robot_excluded_px"], out["robot_excluded_px"])
        self.assertAlmostEqual(out["top_z"], BOX_Z, places=3)

    def test_no_points_and_shape_mismatch(self):
        world = world_map()
        world[box_mask()] = 0.0
        out = lift_mask(world, box_mask(), CAMERA, [], FAR)
        self.assertEqual((out["status"], out["n_points"], out["centre_m"], out["centroid_px"]), ("no_points", 0, None, None))
        with self.assertRaisesRegex(ValueError, "mask_shape_mismatch"):
            lift_mask(world_map(), np.zeros((10, 10), bool), CAMERA, [], FAR)

    def test_mask_codec_round_trip_and_dilation(self):
        mask = box_mask()
        encoded = encode_mask(mask)
        self.assertEqual((encoded["shape"], encoded["bbox"]), ([256, 256], [110, 90, 129, 169]))
        np.testing.assert_array_equal(decode_mask(encoded), mask)
        empty = encode_mask(np.zeros((4, 5), bool))
        self.assertFalse(decode_mask(empty).any())
        with self.assertRaisesRegex(ValueError, "invalid_mask"):
            decode_mask(dict(encoded, bbox=[0, 0, 300, 10]))
        point = np.zeros((9, 9), bool)
        point[4, 4] = True
        self.assertEqual(int(dilate(point, 2).sum()), 25)


# ---------------------------------------------------------------- harness handler against a fake SAM service


if __name__ == "__main__":
    unittest.main()
