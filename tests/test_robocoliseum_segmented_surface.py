"""SAM masks use the actual stored lens model without altering image pixels."""
import unittest

import cv2
import numpy as np

from auriga.perception.depth.segmented_surface import lift_mask


class SegmentedLensTests(unittest.TestCase):
    def test_distorted_mask_pixel_roundtrips_through_measured_lens(self):
        k = np.array([[300., 0., 320.], [0., 305., 240.], [0., 0., 1.]])
        d = np.array([.15, -.04, .003, -.002, .005, .001, -.002, .001, .0003, -.0002, .0001, .0002])
        mask = np.zeros((480, 640), bool)
        mask[120, 500] = True
        result = lift_mask(mask, np.full(mask.shape, .8), np.ones(mask.shape, bool), k, np.eye(4), d)
        point = np.array(result['centre_m'])
        projected, _ = cv2.projectPoints(point.reshape(1, 3), np.zeros(3), np.zeros(3), k, d)
        np.testing.assert_allclose(projected.reshape(2), [500., 120.], atol=.01)
        self.assertAlmostEqual(point[2], .8)
        naive = np.linalg.inv(k) @ [500., 120., 1.] * .8
        self.assertGreater(float(np.linalg.norm(point-naive)), .01)
        self.assertEqual(result['point_count'], 1)

    def test_zero_depth_and_invalid_mask_samples_are_not_fabricated(self):
        result = lift_mask(np.ones((2, 2), bool), np.zeros((2, 2)), np.ones((2, 2), bool), np.eye(3), np.eye(4), np.zeros(12))
        self.assertFalse(result['available'])
        self.assertEqual(result['point_count'], 0)

    def test_unknown_lens_vector_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unsupported_or_nonfinite'):
            lift_mask(np.ones((2, 2), bool), np.ones((2, 2)), np.ones((2, 2), bool), np.eye(3), np.eye(4), [1., 2.])


if __name__ == '__main__':
    unittest.main()
