"""Independent renderer projection regressions with CPU matrices, never Isaac."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from auriga.apps.robocoliseum.native_diagnostics import (
    install_api_diagnostics, projection_check, read_gripper_limits, read_tcp_links, record_bundle,
)


def sensor_fixture():
    projection = np.asarray([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, -.1], [0, 0, -1, 0]], dtype=float)
    renderer = {"cameraModel": "pinhole", "cameraProjection": projection.T.tolist(),
                "cameraViewTransform": np.eye(4).tolist(), "renderProductResolution": [640, 400],
                "metersPerSceneUnit": 1.0}
    calibration = {"available": True, "snapshot_id": "native-capture-23", "model": "pinhole",
                   "width": 640, "height": 400, "fx": 320.0, "fy": 200.0, "cx": 320.0, "cy": 200.0,
                   "optical_to_frame": np.diag([1., -1., -1., 1.]).tolist()}
    return renderer, calibration


class ProjectionTests(unittest.TestCase):
    def test_independent_renderer_projection_matches_known_geometry(self):
        renderer, calibration = sensor_fixture()
        result = projection_check(renderer, calibration, np.eye(4).tolist(), clock_aligned=True)
        self.assertTrue(result["passed"])
        self.assertLess(result["max_error_px"], 1e-10)

    def test_wrong_vertical_focal_length_reproduces_old_aspect_bug(self):
        renderer, calibration = sensor_fixture()
        calibration["fy"] = 320.0
        result = projection_check(renderer, calibration, np.eye(4).tolist(), clock_aligned=True)
        self.assertFalse(result["passed"])
        self.assertGreater(result["max_error_px"], 2)

    def test_wrong_camera_pose_is_not_hidden_by_correct_intrinsics(self):
        renderer, calibration = sensor_fixture()
        calibration["optical_to_frame"][0][3] = .01
        result = projection_check(renderer, calibration, np.eye(4).tolist(), clock_aligned=True)
        self.assertFalse(result["passed"])

    def test_unbound_clock_and_unsupported_lens_remain_unknown(self):
        renderer, calibration = sensor_fixture()
        result = projection_check(renderer, calibration, np.eye(4).tolist(), clock_aligned=False)
        self.assertIsNone(result["passed"])
        calibration["model"] = "opencv_pinhole"
        result = projection_check(renderer, calibration, np.eye(4).tolist(), clock_aligned=True)
        self.assertIsNone(result["passed"])
        self.assertEqual(result["reason"], "independent_active_opencv_lens_unavailable")


class PrivateDiagnosticTests(unittest.TestCase):
    def test_sidecar_binds_native_snapshot_without_changing_bundle(self):
        renderer, calibration = sensor_fixture()
        properties = np.asarray([(0., .5), (-.6, 0.)], dtype=[("lower", float), ("upper", float)])
        articulation = SimpleNamespace(dof_names=["idx31_gripper_l_inner_joint1", "idx71_gripper_r_inner_joint1"],
            dof_properties=properties, get_joint_positions=lambda: np.asarray([.2, -.3]))
        interface = SimpleNamespace(_articulation=articulation,
            camera_param_annotators={"camera": SimpleNamespace(get_data=lambda: renderer)},
            reference_time_annotators={"camera": SimpleNamespace(get_data=lambda: {"referenceTimeNumerator": 8, "referenceTimeDenominator": 30})})
        api = SimpleNamespace(robot_interface=interface)
        bundle = {"simulation_time": 1.2, "calibration": {"head": calibration},
            "images": {"head": np.zeros((4, 6, 3), dtype=np.uint8)},
            "camera_samples": {"head": {"reference_time_numerator": 8, "reference_time_denominator": 30}}}
        original_keys = set(bundle)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "private/diagnostics.jsonl"
            record_bundle(api, bundle, {"head": "camera"}, path, base_reader=lambda _: np.eye(4).tolist())
            result = json.loads(path.read_text())
            self.assertEqual(result["cameras"]["head"]["native_snapshot_id"], "native-capture-23")
            self.assertTrue(result["cameras"]["head"]["clock_aligned"])
            self.assertEqual(result["gripper"]["joints"]["idx31_gripper_l_inner_joint1"]["upper_rad"], .5)
            self.assertFalse(result["policy_payload_modified"])
        self.assertEqual(set(bundle), original_keys)
        self.assertIs(bundle["calibration"]["head"], calibration)

    def test_tcp_readback_reports_centre_in_end_link_frame_in_metres(self):
        # End link rotated 90 deg about x: a flange +z offset points along world -y.
        end = np.eye(4); end[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]; end[:3, 3] = [.5, .2, 1.]
        centre = end.copy(); centre[:3, 3] = end[:3, 3] + end[:3, :3] @ [0, 0, .14845]
        poses = {"base_link": np.eye(4), "arm_l_end_link": end, "arm_r_end_link": end,
                 "gripper_l_center_link": centre, "gripper_r_center_link": centre}
        result = read_tcp_links(None, link_reader=lambda _, name: poses[name].tolist(), unit_reader=lambda: 1.)
        self.assertEqual(result["status"], "available")
        np.testing.assert_allclose(result["offsets"]["left"]["position_m"], [0, 0, .14845], atol=1e-12)
        self.assertLess(result["offsets"]["right"]["rotation_deg"], 1e-6)
        centimetres = {name: (np.diag([1, 1, 1, 1]) @ value) for name, value in poses.items()}
        for value in centimetres.values():
            value[:3, 3] *= 100
        result = read_tcp_links(None, link_reader=lambda _, name: centimetres[name].tolist(), unit_reader=lambda: .01)
        np.testing.assert_allclose(result["offsets"]["left"]["position_m"], [0, 0, .14845], atol=1e-12)

    def test_tcp_readback_failure_is_unavailable_not_a_number(self):
        def missing(_, name):
            raise RuntimeError("prim_missing")
        result = read_tcp_links(None, link_reader=missing, unit_reader=lambda: 1.)
        self.assertEqual(result, {"status": "unavailable", "reason": "tcp_link_readback_unavailable",
                                  "error_type": "RuntimeError"})

    def test_missing_mechanical_limits_are_unavailable(self):
        self.assertEqual(read_gripper_limits(SimpleNamespace(robot_interface=SimpleNamespace()))["status"], "unavailable")

    def test_api_hook_returns_exact_original_observation_and_only_reads_once(self):
        calls, bundle = [], {"images": {"head": "formal"}}
        class Core:
            def _get_obs_bundle(self, *args):
                calls.append(args)
                return bundle
        install_api_diagnostics(SimpleNamespace(APICore=Core), Path("/unused/private.jsonl"))
        with patch("auriga.apps.robocoliseum.native_diagnostics.record_bundle") as record:
            returned = Core()._get_obs_bundle({"head": "camera"}, None, (), True)
            self.assertIs(returned, bundle)
            self.assertEqual(len(calls), 1)
            record.assert_called_once()
            self.assertEqual(bundle, {"images": {"head": "formal"}})


if __name__ == "__main__":
    unittest.main()
