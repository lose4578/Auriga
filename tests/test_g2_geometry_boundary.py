"""G2 geometry must not inherit ARX contact offsets or a stationary world base."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from auriga.core.contracts import canonical, digest
from auriga.core.storage.store import Store
from auriga.perception.depth.depth_geometry import DepthGeometryTools
from auriga.perception.depth.depth_runtime import DepthRuntime
from auriga.perception.scene.store import SceneStore
from auriga.robot.model.geometry import GeometryTools
from depth_fixture import IDENTITY, observation


class G2GeometryBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = Store(Path(self.temporary.name)/"artifacts", IDENTITY)
        self.addCleanup(self.store.close)
        self.scene = SceneStore(Path(self.temporary.name)/"scene", self.store.resolve_artifact, self.store.put_artifact)
        self.geometry = GeometryTools(self.scene)
        self.depth = DepthGeometryTools(self.scene)

    def add(self, number=0, *, stereo=False):
        item = observation(self.store, number=number)
        item["robot_model_id"] = "G2_omnipicker"
        item["calibration_id"] = "g2-formal-calibration"
        camera = item["cameras"][0]
        _, data = self.store.resolve_artifact(camera["calibration_ref"])
        calibration = json.loads(data)
        calibration["reference_frame_id"] = "base_link"
        _, data = self.store.resolve_artifact(item["robot_state_ref"])
        state = json.loads(data)
        state.update(frame_id="base_link", tcp_config_id="G2_omnipicker/native-eef",
            arms={"left": dict(source_kind="measurement", q_rad=[0.]*7,
                ee_pose=dict(position_m=[0., 0., 1.], quaternion_xyzw=[0., 0., 0., 1.], frame_id="base_link",
                             tcp_config_id="G2_omnipicker/native-eef", source_kind="forward_kinematics"),
                gripper=dict(q_rad=[-.5], position_source_kind="measurement"))})
        if stereo:
            calibration["cameras"]["right"] = deepcopy(calibration["cameras"]["head"])
            second = deepcopy(camera)
            second.update(camera_id="right", frame_id=camera["frame_id"]+"-right")
            item["cameras"].append(second)
            pose = np.eye(4)
            pose[0, 3] = .1
            state["camera_poses"]["right"] = dict(T_world_camera=pose.tolist(), frame_id=second["frame_id"],
                sim_step=number, step_domain="control_step", source_kind="measurement")
        reference = self.store.put_artifact(canonical(calibration).encode(), "calibration", "application/json")
        for camera in item["cameras"]:
            camera["calibration_ref"] = reference
        item["robot_state_ref"] = self.store.put_artifact(canonical(state).encode(), "robot_state", "application/json")
        self.scene.import_observation(item)
        return item

    def test_plane_point_is_relative_to_native_flange_without_arx_offset(self):
        item = self.add()
        result = self.geometry.execute(dict(**IDENTITY, kind="pixel_plane", observation_id=item["observation_id"],
            camera_id="head", pixel=[80., 60.], plane_origin_m=[0., 0., 2.], plane_normal=[0., 0., 1.]))
        self.assertEqual(result["status"], "conditional", result)
        self.assertEqual(result["frame_id"], "base_link")
        self.assertNotIn("gripper_relative", result["value"])
        native = result["value"]["flange_relative"]["left"]
        self.assertEqual(native["flange_position_m"], [0., 0., 1.])
        np.testing.assert_allclose(native["point_minus_flange_reference_m"], [0., 0., 1.])
        self.assertNotIn("jaw_midplane_normal", native)
        self.assertNotIn("grasp_position_m", native)

    def test_same_capture_stereo_remains_supported(self):
        item = self.add(stereo=True)
        result = self.geometry.execute(dict(**IDENTITY, kind="triangulate",
            observation_ids=[item["observation_id"]]*2, camera_id="head", camera_id_b="right",
            pixels_a=[[80., 60.]], pixels_b=[[60., 60.]]))
        self.assertEqual(result["status"], "conditional", result)
        np.testing.assert_allclose(result["value"]["points_m"], [[0., 0., 1.]], atol=1e-8)

    def test_static_scene_assertion_does_not_align_moving_robot_base(self):
        before, after = self.add(), self.add(1)
        result = self.geometry.execute(dict(**IDENTITY, kind="triangulate",
            observation_ids=[before["observation_id"], after["observation_id"]], camera_id="head",
            pixels_a=[[80., 60.]], pixels_b=[[60., 60.]], static_scene_assumption=True))
        self.assertIsNone(result["value"])
        self.assertEqual(result["reason"], "cross_observation_base_frame_requires_global_alignment")

    def test_g2_depth_points_and_regions_use_base_link(self):
        item = self.add()
        for kind, extra in (("depth_points", dict(pixels=[[80., 60.]])),
                            ("region_geometry", dict(roi=[30, 25, 90, 65], rgb_tolerance=255.))):
            result = self.depth.execute(dict(**IDENTITY, kind=kind, observation_id=item["observation_id"], camera_id="head", **extra))
            self.assertIn(result["status"], ("supported", "partial"))
            self.assertEqual(result["frame_id"], "base_link")

    def test_candidate_queries_do_not_run_arx_geometry_for_g2(self):
        item = self.add()
        with patch.object(self.depth, "_grasp", side_effect=AssertionError("ARX grasp must not run")), \
                patch.object(self.depth, "_place", side_effect=AssertionError("ARX place must not run")):
            for kind, extra in (("grasp_candidates", {}),
                                ("place_candidates", dict(held_dimensions_m=[.1]*3, grasp_offset_m=[0.]*3))):
                result = self.depth.execute(dict(**IDENTITY, kind=kind, observation_id=item["observation_id"],
                    camera_id="head", roi=[30, 25, 90, 65], **extra))
                self.assertEqual(result["status"], "unsupported")
                self.assertIsNone(result["value"])
                self.assertEqual(result["reason"], "depth_contact_geometry_unavailable_for_robot")

    def runtime(self, item):
        # A G2 harness belongs to a RoboColiseum run (its backend declares per_robot_frames: the per-robot-frame help).
        return DepthRuntime(SimpleNamespace(identity=IDENTITY, store=self.store, scene=self.scene,
            config=SimpleNamespace(backend=SimpleNamespace(environment="robocoliseum")),
            capabilities=dict(robot_model_id="G2_omnipicker", frame_id="base_link", tcp_config_id="G2_omnipicker/native-eef"),
            observation_profile="rgbd_proprio_calibrated_v1", latest=item, depth_skills=True))

    def test_g2_help_and_skill_catalogue_do_not_offer_arx_contract(self):
        runtime = self.runtime(self.add())
        help_result = runtime.query(dict(kind="help"))
        self.assertEqual(help_result["frame_id"], "base_link")
        self.assertNotIn("grasp_candidates", help_result["queries"])
        self.assertIn("grasp_candidates", help_result["unsupported_queries"])
        skills = runtime.query(dict(kind="skill_help"))
        self.assertEqual(skills["status"], "unsupported")
        self.assertFalse(skills["enabled"])

    def test_persisted_pre_fix_candidate_result_cannot_bypass_robot_gate(self):
        item = self.add()
        runtime = self.runtime(item)
        request = dict(kind="grasp_candidates", observation_id=item["observation_id"], camera_id="head", roi=[30, 25, 90, 65])
        key = "depth-"+digest({**request, **IDENTITY, "schema_version": "0.1"})
        self.store.set_state("depth_measurement", key, dict(measurement_id="old", status="supported",
            value=dict(candidates=[dict(angles_deg=[0, 0, 0])])) )
        result = runtime.query(request)
        self.assertEqual(result["status"], "unsupported")
        self.assertNotEqual(result["measurement_id"], "old")

    def test_temporal_depth_does_not_report_robot_motion_as_object_motion(self):
        before, after = self.add(), self.add(1)
        result = self.depth.execute(dict(**IDENTITY, kind="compare_regions", camera_id="head",
            before_observation_id=before["observation_id"], after_observation_id=after["observation_id"], roi=[30, 25, 90, 65]))
        self.assertEqual(result["status"], "unsupported")
        self.assertIsNone(result["value"])
        self.assertEqual(result["reason"], "cross_observation_base_frame_requires_global_alignment")


if __name__ == "__main__":
    unittest.main()
