"""robocoliseum.contact_geometry: G2 gripper contact geometry (default off, model-visible when on)."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from auriga.core.config import Config
from auriga.core.storage.store import Store
from auriga.perception.depth.depth_runtime import DepthRuntime
from auriga.perception.scene.store import SceneStore
from auriga.robot.backends.robocoliseum import RobotBackend
from auriga.robot.backends.robocoliseum import contact_geometry as cg
from auriga.robot.backends.robocoliseum.protocol import Bridge
from auriga.robot.model.roboprobe_pose import quat_to_matrix
from auriga.runtime.harness import Harness
from auriga.runtime.tools.definitions import _with_input_guide
from depth_fixture import HEIGHT, IDENTITY, WIDTH, observation
from test_robocoliseum_backend import Kinematics
from test_robocoliseum_gripper_wait import config
from test_robocoliseum_protocol import request

OFFSET = 0.14845
W, H, F = 64, 48, 40.
# Rotated flange poses (xyzw) so that x, y and z all matter.
LEFT = dict(position=[.05, .03, .6], orientation=[0., 0., .3826834323650898, .9238795325112867])   # yaw 45 deg
RIGHT = dict(position=[-.06, -.02, .55], orientation=[.25881904510252074, 0., 0., .9659258262890683])  # roll 30 deg


def g2_request():
    """One formal G2 request with a 64x48 camera at the base_link origin looking along +z."""
    value = request()
    buffer = BytesIO()
    Image.new("RGB", (W, H), (90, 90, 90)).save(buffer, format="JPEG")
    for name in ("head", "hand_left", "hand_right"):
        image = value["params"]["images"][name]
        image.update(image_data=buffer.getvalue(), width=W, height=H)
        image["calibration"].update(fx=F, fy=F, cx=W/2, cy=H/2, distortion=[0.]*8)
        value["params"]["images"][name+"_depth"].update(
            image_data=np.full((H, W), 1000, dtype="<u2").tobytes(), width=W, height=H)
    value["params"]["states"]["end_pose"] = {frame: dict(left_arm=deepcopy(LEFT), right_arm=deepcopy(RIGHT))
                                            for frame in ("base_link", "arm_base_link")}
    value["params"]["states"]["gripper_states"] = [-.7777, 0.]
    return value


def expected_center(pose):
    x, y, z, w = pose["orientation"]
    rotation = quat_to_matrix(np.array([w, x, y, z]))
    return np.asarray(pose["position"]) + OFFSET * rotation[:, 2], rotation


def pixel(point):
    return [F*point[0]/point[2] + W/2, F*point[1]/point[2] + H/2]


class Case(unittest.TestCase):
    def harness(self, **robocoliseum):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        selected = config(**robocoliseum)
        bridge = Bridge(); bridge.connect(); bridge.receive(g2_request())
        backend = RobotBackend(config=selected, run_dir=Path(directory.name)/"robot", bridge=bridge,
                               kinematics=Kinematics())
        store = Store(Path(directory.name)/"store", dict(run_id="r", episode_id="ep", env_instance_id="env",
                                                         env_generation=1))
        self.addCleanup(store.close); self.addCleanup(backend.close)
        harness = Harness(store, backend, config=selected)
        harness.start()
        return harness

    def catalogue(self, harness):
        return {item["name"]: item for item in harness.tool_registry.catalog(harness, role="actor")}

    def latest(self, harness):
        return harness.latest["observation_id"]


class SwitchOffTests(Case):
    def test_off_never_calls_the_hooks_and_keeps_the_dead_overlay(self):
        with patch.object(cg, "adjust_specs", side_effect=AssertionError("called")), \
                patch.object(cg, "attach_gripper_relative", side_effect=AssertionError("called")), \
                patch.object(cg, "depth_help", side_effect=AssertionError("called")), \
                patch.object(cg, "contact_model", side_effect=AssertionError("called")), \
                patch.object(cg, "robot_information_result", side_effect=AssertionError("called")):
            harness = self.harness()
            catalogue = self.catalogue(harness)
            self.assertIn("robot_contact_overlay", catalogue)
            self.assertIn("pad_center (default), finger_middle or fingertip", json.dumps(catalogue["robot_contact_overlay"]))
            # v3 behaviour: the ARX overlay needs a physics step and a link6 pose; G2 has neither.
            with self.assertRaisesRegex(ValueError, "contact_overlay_requires_synchronized_proprioception"):
                harness.invoke("robot_contact_overlay", dict(observation_id=self.latest(harness), camera_id="head"),
                               {"tool_call_id": "o"}, role="actor")
            plane = harness.invoke("geometry_query", dict(request=dict(kind="pixel_plane",
                observation_id=self.latest(harness), camera_id="head", pixel=[32., 24.],
                plane_origin_m=[0., 0., .7], plane_normal=[0., 0., 1.])), {"tool_call_id": "p"}, role="actor")
            skills = harness.invoke("depth_query", dict(request=dict(kind="skill_help")), {"tool_call_id": "s"},
                                    role="actor")
        self.assertNotIn("gripper_relative", plane.data["value"])
        self.assertIn("flange_relative", plane.data["value"])
        self.assertEqual(skills.data["reason"], "depth_contact_geometry_unavailable_for_robot")
        self.assertEqual(plane.data["value"]["flange_relative"]["left"]["contact_geometry"],
                         "unavailable_without_registered_tool_transform")

    def test_mode_is_off_outside_robocoliseum(self):
        selected = Config.from_dict({"robocoliseum": {"contact_geometry": "registered"}})
        self.assertEqual(cg.mode(selected), "off")
        self.assertEqual(cg.mode(config(contact_geometry="registered")), "registered")
        with self.assertRaises(Exception):
            config(contact_geometry="arx")

    def test_hide_overlay_removes_only_the_dead_tool(self):
        off, hidden = self.catalogue(self.harness()), self.catalogue(self.harness(contact_geometry="hide_overlay"))
        self.assertNotIn("robot_contact_overlay", hidden)
        self.assertEqual({key: value for key, value in off.items() if key != "robot_contact_overlay"}, hidden)
        self.assertEqual(list(hidden), [name for name in off if name != "robot_contact_overlay"])


class CatalogueTests(Case):
    def test_registered_rewrites_three_tools_and_regenerates_their_guides(self):
        off, on = self.catalogue(self.harness()), self.catalogue(self.harness(contact_geometry="registered"))
        changed = {name for name in off if off[name] != on.get(name)}
        self.assertEqual(changed, {"robot_contact_overlay", "depth_query", "robot_information"})
        self.assertEqual(list(on), list(off))
        for name in changed - {"robot_information"}:
            head, marker, _ = on[name]["description"].partition(cg.GUIDE_MARKER)
            self.assertTrue(marker)
            self.assertEqual(_with_input_guide(dict(deepcopy(on[name]), description=head)), on[name])
        overlay = on["robot_contact_overlay"]["description"]
        for phrase in ("gripper_center", "[0, 0, 0.14845]", "closed_fingertip", "closed_pad_proximal",
                       "contact_depth_m=-0.0105..0.0095", "base_link", "measured jaw q"):
            self.assertIn(phrase, overlay)
        for phrase in ("link6", "env_origin", "pad_center", "finger_middle"):
            self.assertNotIn(phrase, overlay)
        depth = on["depth_query"]
        self.assertNotIn("G2 returns unsupported", depth["description"])
        self.assertIn("registered G2 gripper geometry", depth["description"])
        grasp = next(branch for branch in depth["inputSchema"]["properties"]["request"]["oneOf"]
                     if branch["properties"]["kind"].get("const") == "grasp_candidates")
        opening = grasp["properties"]["max_opening_m"]
        # The bound is the widest open-finger gap and the default depends on grasp_depth_m, so no fixed default.
        self.assertEqual(opening["maximum"], max(gap for _, gap in cg.OPEN_GAP_PROFILE_M))
        self.assertNotIn("default", opening)
        self.assertIn("grasp_depth_m", opening["description"])
        information = on["robot_information"]["description"]
        self.assertNotIn("does not provide calibrated", information)
        self.assertIn("contact_geometry", information)

    def test_offset_follows_the_single_config_value(self):
        on = self.catalogue(self.harness(contact_geometry="registered", gripper_center_offset_m=.15))
        self.assertIn("[0, 0, 0.15]", on["robot_contact_overlay"]["description"])


class OverlayTests(Case):
    def test_references_project_at_the_known_poses(self):
        harness = self.harness(contact_geometry="registered")
        reply = harness.invoke("robot_contact_overlay", dict(observation_id=self.latest(harness), camera_id="head",
            selections=dict(right=dict(contact_region="closed_fingertip")),
            targets=dict(left=dict(position_m=[.1, .05, .8], approach_axis_world=[0, 0, 2]))),
            {"tool_call_id": "o"}, role="actor")
        self.assertEqual(reply.kind, "data", reply.data)
        data = reply.data
        self.assertEqual(data["frame_id"], "base_link")
        points = data["points"]
        for arm, pose in (("left", LEFT), ("right", RIGHT)):
            center, rotation = expected_center(pose)
            entry = data["arms"][arm]
            np.testing.assert_allclose(entry["gripper_center_position_m"], center, atol=1e-12)
            np.testing.assert_allclose(entry["jaw_axis_world"], rotation[:, 0], atol=1e-12)
            np.testing.assert_allclose(entry["actual_approach_axis_world"], rotation[:, 2], atol=1e-12)
            references = entry["actual_references"]
            np.testing.assert_allclose(references["closed_fingertip"]["position_m"],
                                       center + cg.CLOSED_PAD_Z_M[1]*rotation[:, 2], atol=1e-12)
            np.testing.assert_allclose(references["closed_pad_proximal"]["position_m"],
                                       center + cg.CLOSED_PAD_Z_M[0]*rotation[:, 2], atol=1e-12)
            # Jaw-dependent references say they are the closed jaw; only the centre is jaw independent.
            self.assertEqual({name: item["source_kind"] for name, item in references.items()},
                             dict(gripper_center="derived_from_measured_flange_pose",
                                  closed_fingertip="measured_flange_pose_with_closed_jaw_geometry",
                                  closed_pad_proximal="measured_flange_pose_with_closed_jaw_geometry"))
            labels = [points[item["point_index"]]["label"] for item in references.values()]
            self.assertTrue(all("actual tip" not in label for label in labels), labels)
            self.assertTrue(any("closed-jaw tip" in label for label in labels), labels)
            centre_point = points[references["gripper_center"]["point_index"]]
            np.testing.assert_allclose(centre_point["pixel_xy"], pixel(center), atol=1e-9)
            self.assertTrue(centre_point["in_image"])
            tips = [points[index]["position_m"] for index in entry["open_fingertip_point_indices"]]
            np.testing.assert_allclose(tips[0], center + rotation @ cg.OPEN_FINGERTIPS_M["x_negative_finger"], atol=1e-12)
            np.testing.assert_allclose(tips[1], center + rotation @ cg.OPEN_FINGERTIPS_M["x_positive_finger"], atol=1e-12)
        self.assertEqual(data["arms"]["left"]["measured_jaw_q_rad"], -.7777)
        self.assertEqual(data["arms"]["left"]["jaw_references_q_rad"], dict(closed=0., fully_open=cg.OPEN_MEASURED_Q_RAD))
        self.assertEqual(data["arms"]["right"]["selected_contact"],
                         dict(contact_region="closed_fingertip", contact_depth_m=-cg.CLOSED_PAD_Z_M[1]))
        self.assertEqual(points[data["arms"]["right"]["actual_selected_point_index"]]["source_kind"],
                         "measured_flange_pose_with_closed_jaw_geometry")
        np.testing.assert_allclose(data["arms"]["left"]["requested_approach_axis_world"], [0, 0, 1])
        self.assertFalse(data["physics_advanced"])

    def test_invalid_selections_fail_explicitly(self):
        harness = self.harness(contact_geometry="registered")
        for selection in (dict(contact_region="pad_center"), dict(contact_region="fingertip"), dict(contact_depth_m=.02),
                          dict(contact_region="closed_fingertip", contact_depth_m=0.)):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                harness.invoke("robot_contact_overlay", dict(observation_id=self.latest(harness),
                    camera_id="head", arms=["left"], selections=dict(left=selection)), {"tool_call_id": str(selection)},
                    role="actor")

    def test_unsynchronized_or_non_g2_pose_is_rejected(self):
        camera = dict(observation=dict(world_kind="observed", observation_id="o", sim_step=None, capture_id="c1"),
                      frame=dict(camera_id="head", capture_id="c2"), state=dict(capture_id="c1", arms={}),
                      width=W, height=H, K=np.eye(3), D=np.zeros(5), T=np.eye(4), reference_frame_id="base_link")
        image = np.zeros((H, W, 3), np.uint8)
        with self.assertRaisesRegex(ValueError, "synchronized"):
            cg.render_overlay(camera, image, offset_m=OFFSET)
        camera["frame"]["capture_id"] = "c1"
        camera["state"]["arms"]["left"] = dict(ee_pose=dict(position_m=[0, 0, 1], quaternion_xyzw=[0, 0, 0, 1],
            frame_id="base_link", tcp_config_id="arx-x5-link6-v1", source_kind="measurement"))
        with self.assertRaisesRegex(ValueError, "measured_g2_flange_pose:left"):
            cg.render_overlay(camera, image, offset_m=OFFSET, arms=["left"])


class GripperRelativeTests(Case):
    def test_plane_point_gets_gripper_frame_coordinates(self):
        harness = self.harness(contact_geometry="registered")
        reply = harness.invoke("geometry_query", dict(request=dict(kind="pixel_plane",
            observation_id=self.latest(harness), camera_id="head", pixel=[32., 24.],
            plane_origin_m=[0., 0., .7], plane_normal=[0., 0., 1.])), {"tool_call_id": "p"}, role="actor")
        value = reply.data["value"]
        point = np.array([0., 0., .7])
        for arm, pose in (("left", LEFT), ("right", RIGHT)):
            center, rotation = expected_center(pose)
            entry = value["gripper_relative"][arm]
            np.testing.assert_allclose(entry["grasp_position_m"], center, atol=1e-5)
            np.testing.assert_allclose(entry["jaw_midplane_normal"], rotation[:, 0], atol=1e-5)
            np.testing.assert_allclose(entry["point_minus_grasp_world_m"], point - center, atol=1e-5)
            np.testing.assert_allclose(entry["point_in_gripper_frame_m"], rotation.T @ (point - center), atol=1e-5)
            # flange_relative is unchanged and consistent with gripper_relative.
            flange = value["flange_relative"][arm]
            np.testing.assert_allclose(np.asarray(flange["point_in_flange_frame_m"]) - [0, 0, OFFSET],
                                       entry["point_in_gripper_frame_m"], atol=1e-5)
            # The reply no longer says the geometry is both registered and unavailable.
            self.assertEqual(flange["contact_geometry"], "registered_see_gripper_relative")
        self.assertNotIn("unavailable_without_registered_tool_transform", json.dumps(reply.data))

    def test_owner_accepted_quaternion_tolerance_gets_gripper_relative(self):
        """A pose 5e-4 off unit norm: the owner accepts it (1e-3), so gripper_relative must too."""
        state = dict(arms=dict(left=dict(ee_pose=dict(position_m=[0., 0., .5], quaternion_xyzw=[0., 0., 0., 1.0005],
            frame_id="base_link", tcp_config_id="G2_omnipicker/native-eef", source_kind="forward_kinematics"))))
        gripper = cg.measured_gripper(state, "left", "base_link")
        self.assertIsNotNone(gripper)
        np.testing.assert_allclose(gripper[1], np.eye(3), atol=1e-12)
        state["arms"]["left"]["ee_pose"]["quaternion_xyzw"] = [0., 0., 0., 1.002]
        self.assertIsNone(cg.measured_gripper(state, "left", "base_link"))

    def test_help_describes_the_registered_reference(self):
        harness = self.harness(contact_geometry="registered")
        reply = harness.invoke("geometry_query", dict(request=dict(kind="help")), {"tool_call_id": "h"}, role="actor")
        text = json.dumps(reply.data)
        self.assertIn("gripper_center", text)
        self.assertNotIn("No gripper centre", text)


class DepthTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = Store(Path(self.temporary.name)/"artifacts", IDENTITY)
        self.addCleanup(self.store.close)
        self.scene = SceneStore(Path(self.temporary.name)/"scene", self.store.resolve_artifact, self.store.put_artifact)
        self.config = config(contact_geometry="registered")
        from auriga.perception.depth.depth_geometry import DepthGeometryTools
        self.engine = DepthGeometryTools(self.scene)
        self.engine.contact_model = cg.contact_model(self.config)

    def add(self, **kwargs):
        """A G2 RGB-D observation (test_g2_geometry_boundary layout)."""
        from auriga.core.contracts import canonical
        item = observation(self.store, **kwargs)
        item["robot_model_id"] = "G2_omnipicker"
        camera = item["cameras"][0]
        _, data = self.store.resolve_artifact(camera["calibration_ref"])
        calibration = json.loads(data)
        calibration["reference_frame_id"] = "base_link"
        _, data = self.store.resolve_artifact(item["robot_state_ref"])
        state = json.loads(data)
        state.update(frame_id="base_link", tcp_config_id="G2_omnipicker/native-eef")
        camera["calibration_ref"] = self.store.put_artifact(canonical(calibration).encode(), "calibration", "application/json")
        item["robot_state_ref"] = self.store.put_artifact(canonical(state).encode(), "robot_state", "application/json")
        self.scene.import_observation(item)
        return item

    def query(self, item, kind, **kwargs):
        return self.engine.execute({**IDENTITY, "kind": kind, "observation_id": item["observation_id"],
                                    "camera_id": "head", **kwargs})

    def block(self, columns):
        depth = np.ones((HEIGHT, WIDTH), np.float32)
        depth[44:76, columns[0]:columns[1]] = .8  # 4 mm per pixel at 0.8 m (f = 200 px)
        return self.add(depth=depth, image=np.full((HEIGHT, WIDTH, 3), 100, np.uint8))

    def test_grasp_candidates_are_top_down_g2_poses(self):
        item = self.block((73, 87))
        result = self.query(item, "grasp_candidates", roi=[60, 35, 40, 50])
        self.assertEqual(result["status"], "partial", result)
        self.assertEqual(result["frame_id"], "base_link")
        value = result["value"]
        self.assertEqual((value["max_opening_source"], value["max_opening_m"]),
                         ("open_jaw_gap_m", cg.open_jaw_gap_m(.01)))
        for candidate in value["candidates"]:
            x, y, z, w = candidate["quaternion_xyzw"]
            rotation = quat_to_matrix(np.array([w, x, y, z]))
            np.testing.assert_allclose(rotation[:, 2], [0, 0, -1], atol=1e-12)
            np.testing.assert_allclose(rotation[:, 0], candidate["jaw_axis_world"], atol=1e-12)
            self.assertAlmostEqual(abs(candidate["jaw_axis_world"][0]), 1.)  # the 14-px wide section is along x
            np.testing.assert_allclose(candidate["flange_position_m"],
                                       np.asarray(candidate["grasp_position_m"]) + [0, 0, OFFSET], atol=1e-12)
            self.assertEqual(candidate["tool_offset_local_m"], [0., 0., OFFSET])
            self.assertAlmostEqual(candidate["observed_width_m"] + 2*.005 + candidate["opening_margin_m"],
                                   value["max_opening_m"], places=12)
            self.assertNotIn("angles_deg", candidate)
        narrow = self.query(item, "grasp_candidates", roi=[60, 35, 40, 50], max_opening_m=.03)
        self.assertEqual(narrow["value"]["candidates"], [])
        self.assertEqual(narrow["value"]["max_opening_source"], "request")
        with self.assertRaises(ValueError):
            self.query(item, "grasp_candidates", roi=[60, 35, 40, 50], max_opening_m=cg.OPEN_TIP_GAP_M + .001)

    def test_open_gap_follows_grasp_depth_and_the_model_may_override_it(self):
        """A ~0.096 m section: wider than the ARX jaw (0.0888 m) and the 0.082 m knuckle gap."""
        from auriga.perception.depth.depth_geometry import MAX_OPENING_M
        item = self.block((68, 92))
        shallow = self.query(item, "grasp_candidates", roi=[60, 35, 40, 50], grasp_depth_m=.005)
        self.assertTrue(shallow["value"]["candidates"], shallow)
        width = shallow["value"]["candidates"][0]["observed_width_m"]
        self.assertGreater(width, MAX_OPENING_M)
        self.assertGreater(width + 2*.005, min(gap for _, gap in cg.OPEN_GAP_PROFILE_M))
        # Deeper grasps put narrower parts of the open fingers beside the object.
        gaps = [self.query(item, "grasp_candidates", roi=[60, 35, 40, 50], grasp_depth_m=depth)["value"]["open_jaw_gap_m"]
                for depth in (0., .005, .01, .02, .04)]
        self.assertEqual(gaps, sorted(gaps, reverse=True))
        deep = self.query(item, "grasp_candidates", roi=[60, 35, 40, 50], grasp_depth_m=.04)
        self.assertLess(deep["value"]["open_jaw_gap_m"], width + 2*.005)
        self.assertEqual(deep["value"]["candidates"], [])
        self.assertEqual(deep["reason"], "no_observed_section_fits_requested_aperture")
        chosen = self.query(item, "grasp_candidates", roi=[60, 35, 40, 50], grasp_depth_m=.04, max_opening_m=.12)
        self.assertTrue(chosen["value"]["candidates"])
        self.assertEqual((chosen["value"]["max_opening_m"], chosen["value"]["max_opening_source"]), (.12, "request"))
        self.assertEqual(chosen["value"]["open_jaw_gap_m"], deep["value"]["open_jaw_gap_m"])

    def test_open_jaw_gap_rule(self):
        profile = dict(cg.OPEN_GAP_PROFILE_M)
        # No open finger reaches an object whose top is at gripper_center: the fingertip slice gap.
        self.assertEqual(cg.open_jaw_gap_m(0.), cg.OPEN_TIP_GAP_M)
        self.assertEqual(cg.OPEN_TIP_GAP_M, profile[max(profile)])
        for depth in (.003, .0105, .025, .04):
            beside = [gap for z, gap in cg.OPEN_GAP_PROFILE_M if z + cg.OPEN_GAP_SLICE_HALF_M >= -depth]
            self.assertEqual(cg.open_jaw_gap_m(depth), min(beside))
        # The profile spans the narrowest open gap up to the open fingertips.
        tips = np.array(list(cg.OPEN_FINGERTIPS_M.values()))
        self.assertLessEqual(abs(max(profile) - tips[:, 2].mean()), cg.OPEN_GAP_SLICE_HALF_M)
        self.assertAlmostEqual(profile[max(profile)], tips[1, 0] - tips[0, 0], delta=.002)
        self.assertEqual(min(profile.values()), profile[min(profile)])

    def test_owner_execute_is_the_only_candidate_path(self):
        """The contact model adds poses to the owner's result; validation and caching stay the owner's."""
        item = self.block((73, 87))
        with patch.object(type(self.engine), "_grasp", wraps=type(self.engine)._grasp) as owner:
            first = self.query(item, "grasp_candidates", roi=[60, 35, 40, 50])
            again = self.query(item, "grasp_candidates", roi=[60, 35, 40, 50])
        self.assertEqual(owner.call_count, 1)
        self.assertEqual(first, again)
        with self.assertRaises(ValueError):
            self.query(item, "grasp_candidates", roi=[60, 35, 40, 50], clearance_m=1.)

    def test_place_candidates_keep_the_footprint_and_add_the_g2_pose(self):
        item = self.add(image=np.full((HEIGHT, WIDTH, 3), 100, np.uint8))
        result = self.query(item, "place_candidates", roi=[40, 30, 80, 60], held_dimensions_m=[.08, .08, .05],
                            grasp_offset_m=[0, 0, .03], yaw_deg=90.)
        self.assertEqual(result["status"], "partial", result)
        for candidate in result["value"]["candidates"]:
            self.assertAlmostEqual(candidate["object_center_m"][2], 1.028, places=6)
            self.assertAlmostEqual(candidate["grasp_position_m"][2], 1.058, places=6)
            np.testing.assert_allclose(candidate["jaw_axis_world"], [0, 1, 0], atol=1e-12)
            self.assertEqual(candidate["jaw_yaw_deg"], 90.)

    def test_non_g2_observation_keeps_the_owner_answer(self):
        item = observation(self.store, 3)
        self.scene.import_observation(item)
        result = self.query(item, "grasp_candidates", roi=[30, 25, 90, 65])
        self.assertNotIn("quaternion_xyzw", json.dumps(result))

    def test_runtime_help_and_skill_help(self):
        from types import SimpleNamespace
        item = self.add()
        runtime = DepthRuntime(SimpleNamespace(identity=IDENTITY, store=self.store, scene=self.scene, config=self.config,
            capabilities=dict(robot_model_id="G2_omnipicker", frame_id="base_link", tcp_config_id="G2_omnipicker/native-eef"),
            observation_profile="rgbd_proprio_calibrated_v1", latest=item, depth_skills=True))
        help_result = runtime.query(dict(kind="help"))
        self.assertIn("grasp_candidates", help_result["queries"])
        self.assertNotIn("grasp_candidates", help_result["unsupported_queries"])
        self.assertIn("skill_help", help_result["unsupported_queries"])
        skills = runtime.query(dict(kind="skill_help"))
        self.assertEqual((skills["status"], skills["enabled"]), ("unsupported", False))
        candidate = runtime.query(dict(kind="grasp_candidates", observation_id=item["observation_id"], camera_id="head",
                                       roi=[30, 25, 90, 65]))
        self.assertIn("pose_convention", candidate["value"])


class GeometryRecordTests(unittest.TestCase):
    def test_top_down_rotation_round_trips(self):
        rotation = np.column_stack(([0, 1, 0], [1, 0, 0], [0, 0, -1]))
        x, y, z, w = cg._quaternion_xyzw(rotation)
        np.testing.assert_allclose(quat_to_matrix(np.array([w, x, y, z])), rotation, atol=1e-12)

    def test_model_record_states_every_registered_number(self):
        record = cg.model_record(OFFSET)
        self.assertEqual(record["open_gap_profile_m"], [list(row) for row in cg.OPEN_GAP_PROFILE_M])
        self.assertEqual(record["closed_pad_z_m"], list(cg.CLOSED_PAD_Z_M))
        text = json.dumps(record)
        self.assertIn("grasp_depth_m", text)
        self.assertNotIn("sha256", text)


class RobotInformationTests(Case):
    def test_registered_robot_information_states_the_geometry(self):
        off = self.harness().robot_information()
        on_harness = self.harness(contact_geometry="registered")
        on = on_harness.robot_information()
        self.assertIn("not calibrated", off["geometry_scope"])
        self.assertNotIn("contact_geometry", off)
        self.assertNotIn("Gripper/scoop contact geometry is not calibrated", on["geometry_scope"])
        self.assertIn("registered", on["geometry_scope"])
        self.assertEqual(on["contact_geometry"], cg.model_record(OFFSET))
        reply = on_harness.invoke("robot_information", dict(section="kinematics"), {"tool_call_id": "k"}, role="actor")
        self.assertNotIn("contact_geometry", reply.data)
        self.assertNotIn("Gripper/scoop contact geometry is not calibrated", json.dumps(reply.data))
        self.assertEqual(self.harness(contact_geometry="hide_overlay").robot_information(), off)

    def test_v4b_wording_is_rewritten_too(self):
        """v4b base_contract wording (geometry_scope and the robot_information definition)."""
        for text in ("Native robot joint reference. Finger/scoop contact surfaces and task-object collision geometry "
                     "are not modelled.",
                     "TCP; finger/scoop contact surfaces and task-object collision geometry are not modelled."):
            rewritten = cg._rewrite(text, cg._INFORMATION_TEXT)
            self.assertNotIn("contact surfaces and task-object collision geometry are not modelled", rewritten.replace(
                "scoop contact surfaces and task-object collision geometry are not modelled", ""))
            self.assertIn("registered", rewritten)


@unittest.skipUnless(hasattr(Config().robocoliseum, "geometry_contract"), "needs the v4b geometry_contract switch")
class WithGeometryContractTests(Case):
    """contact_geometry='registered' composed with v4b tcp_contract + geometry_contract (after the v4 merge)."""

    def test_both_switches_compose(self):
        harness = self.harness(contact_geometry="registered", tcp_contract=True, geometry_contract=True)
        information = harness.robot_information()
        self.assertNotIn("contact surfaces and task-object collision geometry are not modelled",
                         information["geometry_scope"].replace("scoop contact surfaces and task-object collision "
                                                               "geometry are not modelled", ""))
        self.assertIn("contact_geometry", information)
        catalogue = self.catalogue(harness)
        for name in ("depth_query", "robot_information"):
            text = json.dumps(catalogue[name])
            self.assertNotIn("no gripper contact geometry is registered", text)
            self.assertNotIn("G2 returns unsupported", text)
        plane = harness.invoke("geometry_query", dict(request=dict(kind="pixel_plane",
            observation_id=self.latest(harness), camera_id="head", pixel=[32., 24.],
            plane_origin_m=[0., 0., .7], plane_normal=[0., 0., 1.])), {"tool_call_id": "p"}, role="actor")
        self.assertIn("gripper_relative", plane.data["value"])
        self.assertEqual(plane.data["value"]["flange_relative"]["left"]["contact_geometry"],
                         "registered_see_gripper_relative")
        engine = harness.depth._engine_for_scene()
        self.assertIsInstance(engine.contact_model, cg.G2ContactModel)
        self.assertTrue(engine.max_depth_spread_parameter)


if __name__ == "__main__":
    unittest.main()
