"""v4b G2 base contract: tcp_contract, urdf_on_request and geometry_contract (default-off switches)."""
from copy import deepcopy
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ElementTree

from auriga.core.config import Config
from auriga.core.storage.store import Store
from auriga.robot.backends.robocoliseum import RobotBackend, base_contract
from auriga.robot.backends.robocoliseum.kinematics import VendorKinematics
from auriga.robot.backends.robocoliseum.protocol import Bridge
from auriga.robot.model.robot_information import robot_information_text
from auriga.runtime.actions.robocoliseum import definition as action_definition
from auriga.runtime.harness import Harness
from auriga.runtime.tools.definitions import _with_input_guide
from auriga.runtime.tools.output_contracts import CONTRACTS
from test_robocoliseum_backend import Kinematics
from test_robocoliseum_gripper_wait import config
from test_robocoliseum_protocol import request

URDF = """<robot name="G2">
  <joint name="idx51_ee_l_joint" type="fixed"><origin xyz="0 0 0"/></joint>
  <joint name="idx52_gripper_l_center_joint" type="fixed">
    <origin rpy="0 0 -1.5707963267948966" xyz="0.0 0.0 0.14308"/>
  </joint>
  <joint name="idx92_gripper_r_center_joint" type="fixed">
    <origin rpy="0 0 -1.5707963267948966" xyz="0.0 0.0 0.14308"/>
  </joint>
</robot>"""
TREE_URDF = """<robot name="G2"><link name="base_link"/>
  <joint name="idx52_gripper_l_center_joint" type="fixed"><parent link="base_link"/><child link="gripper_l_center_link"/>
    <origin rpy="0 0 -1.5707963267948966" xyz="0.0 0.0 0.14308"/></joint>
  <joint name="idx92_gripper_r_center_joint" type="fixed"><parent link="base_link"/><child link="gripper_r_center_link"/>
    <origin rpy="0 0 -1.5707963267948966" xyz="0.0 0.0 0.14308"/></joint>
</robot>"""
FORBIDDEN = ("ARX", "env_origin", "cam_head", "link6", "cam_right_wrist")


class VendorFake(Kinematics, VendorKinematics):
    """Injected kinematics that the backend treats as the vendor model (native URDF on disk)."""

    def __init__(self, urdf_path):
        self.native_urdf_path = Path(urdf_path)
        self.control_binding = dict(robot="G2_omnipicker")
        self.objective = "position_and_orientation"


class Case(unittest.TestCase):
    def harness(self, vendor=False, **robocoliseum):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        selected = config(**robocoliseum)
        bridge = Bridge(); bridge.connect(); bridge.receive(request())
        kinematics = Kinematics()
        if vendor:
            path = Path(directory.name) / "G2_omnipicker.urdf"
            path.write_text(URDF)
            kinematics = VendorFake(path)
        backend = RobotBackend(config=selected, run_dir=Path(directory.name)/"robot", bridge=bridge, kinematics=kinematics)
        store = Store(Path(directory.name)/"store", dict(run_id="r", episode_id="ep", env_instance_id="env", env_generation=1))
        self.addCleanup(store.close); self.addCleanup(backend.close)
        harness = Harness(store, backend, config=selected)
        harness.start()
        return harness

    def catalogue(self, harness):
        return {item["name"]: item for item in harness.tool_registry.catalog(harness, role="actor")}


class SwitchOffTests(Case):
    def test_off_never_imports_or_rewrites(self):
        with patch.object(base_contract, "rewrite_definition", side_effect=AssertionError("called")), \
                patch.object(base_contract, "geometry_result", side_effect=AssertionError("called")):
            harness = self.harness(vendor=True)
            reply = harness.invoke("geometry_query", dict(request=dict(kind="help")), {"tool_call_id": "h"}, role="actor")
        self.assertIsNone(reply.data["frame_id"])  # the unrepaired contract (result_schema_mismatch live)
        information = harness.robot_information()
        self.assertEqual(information["urdf"], URDF)
        self.assertNotIn("tcp", information)
        self.assertIn("not calibrated", information["geometry_scope"])
        self.assertEqual(harness.robot.robot_information("urdf")["available"], False)

    def test_action_definition_unchanged_when_off(self):
        rc = config().robocoliseum
        self.assertEqual(action_definition(rc), action_definition(None))

    def test_guide_regeneration_is_identity_without_rewrites(self):
        harness = self.harness()
        for name, item in self.catalogue(harness).items():
            head, marker, _ = item["description"].partition(base_contract.GUIDE_MARKER)
            if not marker or name == "robot_action":
                continue
            with self.subTest(tool=name):
                self.assertEqual(_with_input_guide(dict(deepcopy(item), description=head)), item)


class TcpContractTests(Case):
    def test_tcp_alone_keeps_the_urdf_inline_and_annotated(self):
        harness = self.harness(vendor=True, tcp_contract=True)
        default = harness.robot_information()
        self.assertEqual(default["urdf"], URDF)
        self.assertIn("5.37 mm flange spacer", default["urdf_note"])
        self.assertEqual(default["tcp"]["tool_offset_local_m"], [0.0, 0.0, 0.14845])
        self.assertNotIn("source", default["tcp"])  # no provenance in model-visible text
        self.assertNotIn("urdf_on_request", default)
        self.assertIn("Robot URDF", robot_information_text(default))
        self.assertEqual(harness.robot.robot_information("urdf")["available"], False)
        description = self.catalogue(harness)["robot_information"]
        self.assertNotIn("urdf", description["inputSchema"]["properties"]["section"]["enum"])
        self.assertIn("default supplies the IK URDF, interface conventions and the TCP", description["description"])

    def test_kinematics_section_annotates_the_parsed_centre_joints(self):
        harness = self.harness(vendor=True, tcp_contract=True)
        # The real URDF parser turns the centre joints into T_parent_joint z=0.14308.
        parser = VendorKinematics.__new__(VendorKinematics)
        parser._xml = ElementTree.fromstring(TREE_URDF)
        parser._native_limits = {}
        harness.robot._model = parser.robot_model()
        self.assertEqual(base_contract.model_center_joints(harness.robot._model),
                         {"idx52_gripper_l_center_joint": 0.14308, "idx92_gripper_r_center_joint": 0.14308})
        kinematics = harness.robot_information("kinematics")
        self.assertEqual(kinematics["tcp"]["tool_offset_local_m"], [0.0, 0.0, 0.14845])
        self.assertIn("z 0.14308 m", kinematics["robot_model_note"])
        self.assertIn("5.37 mm flange spacer", kinematics["robot_model_note"])
        self.assertIn("not the TCP", kinematics["robot_model_note"])
        everything = harness.robot_information("all")
        self.assertIn("robot_model_note", everything)
        self.assertIn("urdf_note", everything)

    def test_robot_information_states_one_tcp_and_serves_urdf_on_request(self):
        harness = self.harness(vendor=True, tcp_contract=True, urdf_on_request=True)
        default = harness.robot_information()
        self.assertNotIn("urdf", default)
        self.assertEqual(default["tcp"]["tool_offset_local_m"], [0.0, 0.0, 0.14845])
        self.assertIn("[0, 0, 0.14845] m", default["geometry_scope"])
        self.assertNotIn("not calibrated", default["geometry_scope"])
        text = robot_information_text(default)
        self.assertNotIn("Robot URDF", text)
        self.assertNotIn("<robot", text)
        self.assertIn("section='urdf'", text)
        urdf = harness.robot_information("urdf")
        self.assertTrue(urdf["available"])
        self.assertEqual(urdf["urdf"], URDF)
        self.assertIn("idx52_gripper_l_center_joint/idx92_gripper_r_center_joint", urdf["urdf_note"])
        self.assertIn("z 0.14308 m", urdf["urdf_note"])
        self.assertIn("5.37 mm flange spacer", urdf["urdf_note"])
        self.assertIn("not the TCP", urdf["urdf_note"])
        everything = harness.robot_information("all")
        self.assertEqual((everything["urdf"], everything["urdf_note"]), (URDF, urdf["urdf_note"]))
        reply = harness.invoke("robot_information", dict(section="urdf"), {"tool_call_id": "u"}, role="actor")
        self.assertTrue(reply.success, reply.data)
        self.assertEqual(reply.data["urdf"], URDF)

    def test_offset_follows_the_single_config_value(self):
        harness = self.harness(vendor=True, tcp_contract=True, urdf_on_request=True, gripper_center_offset_m=0.15)
        self.assertEqual(harness.robot_information()["tcp"]["tool_offset_local_m"], [0.0, 0.0, 0.15])
        self.assertIn("6.92 mm", harness.robot_information("urdf")["urdf_note"])

    def test_urdf_on_request_alone_does_not_state_a_tcp(self):
        harness = self.harness(vendor=True, urdf_on_request=True)
        default = harness.robot_information()
        self.assertNotIn("urdf", default)
        self.assertNotIn("tcp", default)
        self.assertIn("not calibrated", default["geometry_scope"])
        urdf = harness.robot_information("urdf")
        self.assertEqual((urdf["urdf"], "urdf_note" in urdf), (URDF, False))
        self.assertEqual(harness.robot_information("all")["urdf"], URDF)
        description = self.catalogue(harness)["robot_information"]["description"]
        self.assertIn("default supplies interface conventions; urdf returns", description)
        self.assertIn("does not provide calibrated", description)

    def test_catalogue_texts(self):
        harness = self.harness(tcp_contract=True, urdf_on_request=True)
        tools = self.catalogue(harness)
        info = tools["robot_information"]
        self.assertIn("urdf", info["inputSchema"]["properties"]["section"]["enum"])
        self.assertIn("[0, 0, 0.14845] m", info["description"])
        self.assertNotIn("does not provide calibrated", info["description"])
        stage = tools["robot_action"]["inputSchema"]["properties"]["stages"]["items"]["properties"]
        self.assertIn("[0, 0, 0.14845]", stage["tool_offset_local_m"]["description"])
        self.assertIn("TCP", stage["grasp_position_m"]["description"])
        # Every number the model sees for the TCP is the same one.
        catalogue = json.dumps(list(tools.values()))
        self.assertNotIn("0.14308", catalogue)
        self.assertEqual(set(re.findall(r"0\.14\d+", catalogue)), {"0.14845"})
        # Geometry wording is a separate switch.
        self.assertIn("env_origin", json.dumps(tools["geometry_query"]))

    def test_tcp_targets_the_documented_point(self):
        harness = self.harness(tcp_contract=True)
        observation = harness.latest["observation_id"]
        stage = dict(kind="move", arm="right", grasp_position_m=[0.4, -0.2, 0.9],
                     tool_offset_local_m=[0, 0, 0.14845], quaternion_xyzw=[0, 0, 0, 1])
        data = harness.invoke("robot_action", dict(observation_id=observation, stages=[stage]),
                              {"tool_call_id": "p"}, role="actor").data
        plan = harness.store.read_state("g2_plan", data["plan_id"])
        target = plan["actions"][0]["target_command"]["right_arm"]["values"][-1]
        self.assertAlmostEqual(target[2], 0.9 - 0.14845, places=9)


class GeometryContractTests(Case):
    def test_help_is_schema_valid_with_the_calibration_frame(self):
        harness = self.harness(geometry_contract=True)
        reply = harness.invoke("geometry_query", dict(request=dict(kind="help")), {"tool_call_id": "h"}, role="actor")
        self.assertTrue(reply.success, reply.data)
        self.assertNotIn("output_contract_error", json.dumps(reply.data))
        self.assertEqual(reply.data["frame_id"], "base_link")
        text = json.dumps(reply.data)
        for word in ("ARX", "env_origin"):
            self.assertNotIn(word, text)

    def test_help_mismatch_is_reproduced_when_off(self):
        from jsonschema import validators
        harness = self.harness()
        data = harness.invoke("geometry_query", dict(request=dict(kind="help")), {"tool_call_id": "h"}, role="actor").data
        schema = CONTRACTS["geometry_query"]["data"]
        self.assertTrue(any(True for _ in validators.validator_for(schema)(schema).iter_errors(
            {key: value for key, value in data.items() if key != "output_contract_error"})))

    def test_batch_and_failed_results_use_the_observation_frame(self):
        for on in (False, True):
            harness = self.harness(geometry_contract=on)
            observation = harness.latest["observation_id"]
            reply = harness.invoke("geometry_query", dict(request=dict(queries=[
                dict(kind="pixel_ray", observation_id=observation, camera_id="head", pixel=[10, 10]),
                dict(kind="pixel_ray", observation_id=observation, camera_id="no_such_camera", pixel=[10, 10])])),
                {"tool_call_id": "b"}, role="actor")
            with self.subTest(on=on):
                self.assertEqual(reply.data["frame_id"], "base_link" if on else "env_origin")
                self.assertNotIn("frame_id", json.dumps(reply.data["value"]))
            single = harness.invoke("geometry_query", dict(request=dict(kind="pixel_ray", observation_id=observation,
                camera_id="no_such_camera", pixel=[10, 10])), {"tool_call_id": "s"}, role="actor").data
            with self.subTest(on=on, single=True):
                self.assertIsNone(single.get("value"))
                self.assertEqual(single["frame_id"], "base_link" if on else "env_origin")

    def test_mixed_frame_batch_is_labelled_mixed_with_item_frames(self):
        result = dict(frame_id="env_origin", value=dict(batch_results=[dict(status="supported"),
                                                                         dict(status="supported"), dict(status="x")]))
        base_contract.batch_frame(result, ["base_link", "head_optical", None], "base_link")
        self.assertEqual(result["frame_id"], "mixed")
        self.assertEqual([item.get("frame_id") for item in result["value"]["batch_results"]],
                         ["base_link", "head_optical", None])
        single = dict(frame_id="env_origin", value=dict(batch_results=[dict(), dict()]))
        base_contract.batch_frame(single, [None, None], "base_link")
        self.assertEqual(single["frame_id"], "base_link")
        self.assertNotIn("frame_id", single["value"]["batch_results"][0])

    def test_geometry_and_depth_texts_have_no_arx_or_robodojo_frames(self):
        off = self.catalogue(self.harness())
        on = self.catalogue(self.harness(geometry_contract=True))
        self.assertEqual(on.keys(), off.keys())
        for name in ("geometry_query", "depth_query", "robot_observe", "history_view_observation", "vision_compare"):
            text = json.dumps(on[name])
            with self.subTest(tool=name):
                for word in FORBIDDEN:
                    self.assertNotIn(word, text)
        self.assertEqual(on["robot_contact_overlay"], off["robot_contact_overlay"])
        self.assertEqual(on["robot_action"], off["robot_action"])
        examples = on["geometry_query"]["inputSchema"]["examples"]
        self.assertEqual(examples[0]["request"]["camera_id"], "head")
        # The field guide is regenerated from the rewritten schema, never patched separately.
        for name in ("geometry_query", "depth_query"):
            head = on[name]["description"].partition(base_contract.GUIDE_MARKER)[0]
            self.assertEqual(_with_input_guide(dict(deepcopy(on[name]), description=head)), on[name])
        branches = on["depth_query"]["inputSchema"]["properties"]["request"]["oneOf"]
        points = next(b for b in branches if b["properties"]["kind"].get("const") == "depth_points")
        spread = points["properties"]["max_depth_spread_m"]
        self.assertEqual((spread["default"], spread["minimum"], spread["maximum"]), (0.015, 0.0005, 0.15))
        self.assertIn("metres", spread["description"])
        self.assertIn("request.max_depth_spread_m: depth_points only", on["depth_query"]["description"])
        self.assertEqual(points["properties"]["frame_id"]["enum"], ["base_link"])
        self.assertNotIn("max_depth_spread_m", json.dumps(off["depth_query"]))

    def test_depth_points_threshold_is_a_request_parameter(self):
        import numpy as np
        import depth_fixture
        import test_g2_geometry_boundary
        from depth_fixture import HEIGHT, WIDTH, IDENTITY
        boundary = test_g2_geometry_boundary.G2GeometryBoundaryTests("test_same_capture_stereo_remains_supported")
        boundary.setUp()
        self.addCleanup(boundary.doCleanups)
        # A 10 mm/pixel ramp: every 3x3 neighbourhood spans 20 mm, above the 15 mm default.
        ramp = (1.0 + .01*np.arange(WIDTH, dtype=np.float32))[None, :].repeat(HEIGHT, 0)
        with patch.object(test_g2_geometry_boundary, "observation",
                          lambda store, number=0: depth_fixture.observation(store, number=number, depth=ramp)):
            item = boundary.add()
        base = dict(**IDENTITY, kind="depth_points", observation_id=item["observation_id"], camera_id="head",
                    pixels=[[80, 60]])
        # Off: the field is rejected as before and the receipt carries no new keys.
        with self.assertRaisesRegex(ValueError, "unsupported_depth_query_fields"):
            boundary.depth.execute(dict(base, max_depth_spread_m=.05))
        off = boundary.depth.execute(dict(base))
        self.assertEqual(off["status"], "uncertain")
        self.assertEqual(set(off["quality"]), {"accepted", "requested"})
        self.assertAlmostEqual(off["value"]["points"][0]["quality"]["depth_spread_m"], .02, places=5)
        boundary.depth.max_depth_spread_parameter = True
        boundary.depth._cache.clear()
        default = boundary.depth.execute(dict(base))
        self.assertEqual(default["value"], off["value"])
        self.assertEqual(default["quality"], dict(off["quality"], radius_px=1, max_depth_spread_m=.015))
        loose = boundary.depth.execute(dict(base, max_depth_spread_m=.025))
        self.assertEqual(loose["status"], "supported")
        self.assertEqual(loose["quality"]["max_depth_spread_m"], .025)
        self.assertAlmostEqual(loose["value"]["points"][0]["depth_m"], 1.8, places=5)
        narrow = boundary.depth.execute(dict(base, radius_px=0, max_depth_spread_m=.0005))
        self.assertEqual((narrow["status"], narrow["quality"]["radius_px"]), ("supported", 0))
        with self.assertRaisesRegex(ValueError, "invalid_max_depth_spread_m"):
            boundary.depth.execute(dict(base, max_depth_spread_m=.2))
        region = {key: value for key, value in base.items() if key != "pixels"}
        with self.assertRaisesRegex(ValueError, "unsupported_depth_query_fields"):
            boundary.depth.execute(dict(region, kind="region_geometry", roi=[70, 50, 20, 20], max_depth_spread_m=.05))

    def test_depth_runtime_sets_the_engine_switch_and_help(self):
        harness = self.harness(geometry_contract=True)
        help_on = harness.depth.query(dict(kind="help"))
        self.assertIn("max_depth_spread_m", help_on["queries"]["depth_points"])
        self.assertNotIn("ARX", json.dumps(help_on))
        self.assertTrue(harness.depth._engine_for_scene().max_depth_spread_parameter)
        harness_off = self.harness()
        self.assertFalse(harness_off.depth._engine_for_scene().max_depth_spread_parameter)
        self.assertIn("ARX", json.dumps(harness_off.depth.query(dict(kind="help"))))


if __name__ == "__main__":
    unittest.main()
