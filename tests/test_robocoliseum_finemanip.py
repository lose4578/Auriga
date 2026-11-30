"""Season II finemanip embodiment (robocoliseum.embodiment_profile='g2_crsb_90d', CTEK 90d jaw)."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from auriga.core.config import Config, ConfigError
from auriga.robot.backends.robocoliseum import embodiment
from auriga.robot.backends.robocoliseum.backend import RobotBackend
from auriga.robot.backends.robocoliseum.protocol import Bridge, formal_payload
from test_robocoliseum_protocol import command, request

REPO = Path(__file__).resolve().parents[1]
BINDING = REPO / "third_party/robocoliseum/native-control-G2_crsB_90d.json"
CRSB = dict(embodiment_profile="g2_crsb_90d", native_robot_config="G2_crsB_90d.json")
WIRE = embodiment.GripperWire(0., -.91)


def request90(*, gripper=(0., -.91), chassis=True, **kwargs):
    payload = request(**kwargs)
    payload["params"].update(robot_type="g2a_sim", ee_type="zhiyuan_gripper_ctek90d")
    payload["params"]["states"]["gripper_states"] = list(gripper)
    if chassis:
        payload["params"]["states"]["chassis_states"] = [0., 0., 0.]
    return payload


def crsb_bridge():
    bridge = Bridge()
    bridge.ee_type, bridge.gripper_wire = "zhiyuan_gripper_ctek90d", WIRE
    return bridge


class GripperWireTests(unittest.TestCase):
    def test_affine_map_endpoints_and_round_trip(self):
        self.assertEqual(WIRE.to_wire(-.785), 0.)
        self.assertAlmostEqual(WIRE.to_wire(0.), -.91)
        self.assertAlmostEqual(WIRE.to_internal(0.), -.785)
        self.assertAlmostEqual(WIRE.to_internal(-.91), 0.)
        self.assertAlmostEqual(WIRE.to_internal(-.455), -.3925)
        for internal in (-.785, -.6, -.3, -.05, 0.):
            self.assertAlmostEqual(WIRE.to_internal(WIRE.to_wire(internal)), internal, places=12)

    def test_measurements_outside_the_joint_range_are_clamped(self):
        self.assertEqual(WIRE.to_internal(.01), -.785)
        self.assertEqual(WIRE.to_internal(-.95), 0.)

    def test_reply_maps_only_effector_rows(self):
        reply = {**command(2), "need_depth": True, "episode_done": True}
        reply["left_effector"], reply["right_effector"] = [[-.785], [0.]], [[0.], [-.785]]
        wire = WIRE.reply(reply)
        self.assertEqual(wire["left_effector"][0], [0.])
        self.assertAlmostEqual(wire["left_effector"][1][0], -.91)
        self.assertAlmostEqual(wire["right_effector"][0][0], -.91)
        self.assertEqual(wire["left_arm"], reply["left_arm"])
        self.assertEqual((wire["need_depth"], wire["episode_done"]), (True, True))
        self.assertEqual(reply["left_effector"], [[-.785], [0.]])  # input untouched


class PayloadTests(unittest.TestCase):
    def test_default_still_refuses_the_ctek_jaw(self):
        with self.assertRaisesRegex(ValueError, "g2_end_effector_mismatch"):
            formal_payload(request90())

    def test_profile_accepts_ctek_maps_grippers_and_keeps_chassis(self):
        observation = formal_payload(request90(gripper=(0., -.455)), ee_type="zhiyuan_gripper_ctek90d",
                                     gripper_wire=WIRE)
        self.assertEqual(observation["robot_type"], "g2a_sim")
        self.assertNotIn("ee_type", observation)
        self.assertEqual(observation["states"]["gripper_states"][0], -.785)
        self.assertAlmostEqual(observation["states"]["gripper_states"][1], -.3925)
        self.assertEqual(observation["states"]["chassis_states"], [0., 0., 0.])
        self.assertEqual(len(observation["states"]["arm_joint_states"]), 14)
        self.assertEqual(len(observation["states"]["waist_joint_states"]), 5)
        self.assertEqual(len(observation["states"]["head_joint_states"]), 3)

    def test_profile_refuses_the_omnipicker(self):
        payload = request90()
        payload["params"]["ee_type"] = "zhiyuan_gripper_omnipicker"
        with self.assertRaisesRegex(ValueError, "g2_end_effector_mismatch"):
            formal_payload(payload, ee_type="zhiyuan_gripper_ctek90d", gripper_wire=WIRE)


class BridgeTests(unittest.TestCase):
    def test_default_reply_is_unmapped(self):
        bridge = Bridge()
        self.assertIsNone(bridge.gripper_wire)
        response = {"result": {"left_effector": [[-.5]]}}
        self.assertIs(bridge._wire(response), response)

    def test_actor_row_goes_out_in_native_units_and_ack_is_internal(self):
        bridge = crsb_bridge()
        bridge.connect()
        bridge.receive(request90())
        self.addCleanup(bridge.close)
        row = command()
        row["left_effector"], row["right_effector"] = [[-.785]], [[0.]]
        with ThreadPoolExecutor() as pool:
            result = pool.submit(bridge.step, row, timeout_s=2)
            wire = bridge.next_command()["result"]
            self.assertEqual(wire["left_effector"], [[0.]])
            self.assertAlmostEqual(wire["right_effector"][0][0], -.91)
            self.assertEqual(wire["left_arm"], row["left_arm"])
            bridge.mark_sent()
            bridge.receive(request90(gripper=(0., -.6)))
            observed = result.result(timeout=1)
        self.assertAlmostEqual(observed["states"]["gripper_states"][1], -.785 * (1 - .6 / .91))

    def test_keepalive_and_terminal_rows_hold_the_measured_native_jaw(self):
        bridge = crsb_bridge()
        bridge.keepalive_hold_s = .05
        bridge.connect()
        bridge.receive(request90(gripper=(-.3, -.6)))
        self.addCleanup(bridge.close)
        wire = bridge.next_command()["result"]
        self.assertAlmostEqual(wire["left_effector"][0][0], -.3, places=12)
        self.assertAlmostEqual(wire["right_effector"][0][0], -.6, places=12)
        bridge.mark_sent()
        bridge.receive(request90(gripper=(-.2, -.7), done=True))
        terminal = bridge.terminal_reply()["result"]
        self.assertAlmostEqual(terminal["left_effector"][0][0], -.2, places=12)
        self.assertAlmostEqual(terminal["right_effector"][0][0], -.7, places=12)

    def test_finalization_hold_chunk_is_mapped(self):
        bridge = crsb_bridge()
        bridge.connect()
        bridge.receive(request90())
        self.addCleanup(bridge.close)
        hold = command(3)
        hold["left_effector"] = hold["right_effector"] = [[0.]] * 3
        self.assertTrue(bridge.begin_hold(hold, 2))
        wire = bridge.next_command()["result"]
        self.assertEqual(len(wire["left_effector"]), 3)
        self.assertTrue(all(abs(row[0] + .91) < 1e-12 for row in wire["left_effector"] + wire["right_effector"]))


class ConfigTests(unittest.TestCase):
    def test_defaults_keep_the_omnipicker(self):
        rc = Config().robocoliseum
        self.assertEqual((rc.embodiment_profile, rc.ik_urdf), ("g2_omnipicker", None))
        self.assertEqual((rc.gripper_wire_open_rad, rc.gripper_wire_closed_rad), (0., -.91))
        self.assertIsNone(embodiment.gripper_wire(rc))
        self.assertIsNone(embodiment.model_note(rc))
        self.assertEqual(embodiment.ee_type(rc), "zhiyuan_gripper_omnipicker")

    def test_profile_requires_its_robot_config_and_refuses_omnipicker_geometry(self):
        ok = Config().with_overrides({"robocoliseum": dict(CRSB, gripper_center_offset_m=.185)}).robocoliseum
        self.assertEqual(embodiment.gripper_wire(ok), WIRE)
        self.assertIn("flange + [0, 0, 0.185]", embodiment.model_note(ok))
        for change, error in (({"native_robot_config": "G2_omnipicker.json"}, "native_robot_config_mismatch"),
                              ({"contact_geometry": "registered"}, "contact_geometry_registered"),
                              ({"tcp_contract": True}, "tcp_contract"),
                              ({"gripper_wire_open_rad": -.3, "gripper_wire_closed_rad": -.3}, "open_equals_closed")):
            with self.subTest(error=error), self.assertRaisesRegex(ConfigError, error):
                Config().with_overrides({"robocoliseum": {**CRSB, **change}})
        Config().with_overrides({"robocoliseum": {**CRSB, "contact_geometry": "hide_overlay"}})


def _genie_root(root, binding_robot_config="G2_crsB_90d.json"):
    """A fake Genie checkout with the files backend.start() resolves (no solver is built)."""
    package = root / "source/geniesim_benchmark/src/geniesim_benchmark"
    cfg = package / "app/robot_cfg"
    (cfg / "G2_crsB_90D").mkdir(parents=True)
    (cfg / "G2_crsB_90D/G2_crsB_90D.urdf").write_text('<robot name="crsb"/>\n')
    (cfg / "G2_crsB_90d.json").write_text(json.dumps({"robot": {
        "urdf_name": "/G2_crsB_90D/G2_crsB_90D.urdf", "robot_usd": "robot/G2_crsB_90d/robot_fix.usda"}}))
    sdk = package / "utils/IK-SDK"
    sdk.mkdir(parents=True)
    (sdk / "G2_NO_GRIPPER.urdf").write_text('<robot name="sdk"/>\n')
    (sdk / "g2_solver.yaml").write_text("solver: vendor\n")
    binding = json.loads((REPO / "third_party/robocoliseum/native-control-G2_omnipicker.json").read_text())
    binding.update(robot_config=binding_robot_config, robot_usd="robot/G2_crsB_90d/robot_fix.usda")
    (root / "binding.json").write_text(json.dumps(binding))
    return package


class BackendTests(unittest.TestCase):
    def backend(self, **rc):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        package = _genie_root(root)
        config = Config().with_overrides({"backend": {"root": str(root)}, "robocoliseum": {
            **CRSB, "control_binding": str(root / "binding.json"), "gripper_center_offset_m": .185, **rc}})
        bridge = Bridge()
        backend = RobotBackend(config=config, run_dir=str(root / "run"), bridge=bridge,
                               observation_profile="rgbd_proprio_calibrated_v1")
        self.addCleanup(backend.close)
        bridge.connect()
        bridge.receive(request90(gripper=(0., -.91)))
        return backend, package

    def test_start_uses_the_native_urdf_for_ik_and_reports_the_wire(self):
        backend, package = self.backend()
        capabilities = backend.start()
        self.assertEqual(backend.kinematics.urdf_path, (package / "app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf").resolve())
        self.assertEqual(capabilities["robot_model_id"], "G2_omnipicker")
        self.assertEqual(capabilities["robot_variant"], "G2_crsB_90d")
        self.assertEqual(capabilities["gripper"]["native_wire"]["ee_type"], "zhiyuan_gripper_ctek90d")
        self.assertEqual(capabilities["gripper"]["native_wire"]["native_closed_rad"], -.91)
        observation = backend.observe()
        self.assertEqual([arm["gripper"]["q_rad"] for arm in observation["robot_state"]["arms"].values()],
                         [[-.785], [0.]])
        self.assertIn("chassis", observation["robot_state"])
        information = backend.robot_information()
        self.assertIn("CTEK", information["gripper_note"])
        self.assertEqual(information["robot_variant"], "G2_crsB_90d")

    def test_explicit_ik_urdf_wins(self):
        backend, package = self.backend()
        explicit = package / "explicit.urdf"
        explicit.write_text('<robot name="explicit"/>\n')
        backend.ik_urdf = str(explicit)
        backend.start()
        self.assertEqual(backend.kinematics.urdf_path, explicit)

    def test_default_profile_keeps_the_sdk_urdf_and_ee_type(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        package = _genie_root(root, "G2_omnipicker.json")
        cfg = package / "app/robot_cfg"
        (cfg / "G2_omnipicker.json").write_text((cfg / "G2_crsB_90d.json").read_text())
        config = Config().with_overrides({"backend": {"root": str(root)}, "robocoliseum": {
            "control_binding": str(root / "binding.json")}})
        bridge = Bridge()
        backend = RobotBackend(config=config, run_dir=str(root / "run"), bridge=bridge)
        self.addCleanup(backend.close)
        self.assertEqual((bridge.ee_type, bridge.gripper_wire), ("zhiyuan_gripper_omnipicker", None))
        bridge.connect()
        bridge.receive(request())
        capabilities = backend.start()
        self.assertEqual(backend.kinematics.urdf_path, package / "utils/IK-SDK/G2_NO_GRIPPER.urdf")
        self.assertNotIn("native_wire", capabilities["gripper"])
        self.assertNotIn("gripper_note", backend.robot_information())


class ControlFileTests(unittest.TestCase):
    def test_auriga_control_files_pin_the_ik_urdf(self):
        from auriga.apps.robocoliseum.protocol import auriga_control_files
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = _genie_root(root)
            base = {"control_binding": str(root / "binding.json"), "ik_sdk": str(package / "utils/IK-SDK")}
            case = {"native": {"root": str(root)}, "policy": {"config_snapshot": {"robocoliseum": base}}}
            self.assertEqual(auriga_control_files(case)["ik_urdf"], package / "utils/IK-SDK/G2_NO_GRIPPER.urdf")
            case["policy"]["config_snapshot"]["robocoliseum"] = {**base, **CRSB}
            self.assertEqual(auriga_control_files(case)["ik_urdf"],
                             package / "app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf")
            case["policy"]["config_snapshot"]["robocoliseum"] = {**base, **CRSB, "ik_urdf": str(root / "x.urdf")}
            self.assertEqual(auriga_control_files(case)["ik_urdf"], root / "x.urdf")


class BindingFileTests(unittest.TestCase):
    def test_crsb_binding_names_its_robot_and_crsb_limits(self):
        binding = json.loads(BINDING.read_text())
        self.assertEqual((binding["robot_config"], binding["robot_usd"]),
                         ("G2_crsB_90d.json", "robot/G2_crsB_90d/robot_fix.usda"))
        omni = json.loads((REPO / "third_party/robocoliseum/native-control-G2_omnipicker.json").read_text())
        self.assertEqual(binding["joint_groups"], omni["joint_groups"])
        limits = {joint["name"]: (joint["lower_rad"], joint["upper_rad"]) for joint in binding["joints"]}
        self.assertAlmostEqual(limits["idx27_arm_l_joint7"][1], 1.5359, places=3)
        self.assertAlmostEqual(limits["idx24_arm_l_joint4"][0], -2.4959, places=3)


def _chain_fk(urdf, tip, q):
    """arm_base_link -> tip transform from URDF joint origins (revolute about axis)."""
    joints = {node.find("child").get("link"): node for node in ET.parse(urdf).getroot().findall("joint")}
    chain, link = [], tip
    while link != "arm_base_link":
        chain.append(joints[link])
        link = joints[link].find("parent").get("link")
    transform, index = np.eye(4), 0
    for node in reversed(chain):
        origin = node.find("origin")
        step = np.eye(4)
        step[:3, 3] = [float(x) for x in origin.get("xyz", "0 0 0").split()]
        step[:3, :3] = Rotation.from_euler("xyz", [float(x) for x in origin.get("rpy", "0 0 0").split()]).as_matrix()
        transform = transform @ step
        if node.get("type") in ("revolute", "continuous"):
            axis = [float(x) for x in node.find("axis").get("xyz").split()]
            motion = np.eye(4)
            motion[:3, :3] = Rotation.from_rotvec(np.asarray(axis) * q[index]).as_matrix()
            transform, index = transform @ motion, index + 1
    assert index == len(q)
    return transform


@unittest.skipUnless(os.environ.get("AURIGA_GENIE36_ROOT"), "set AURIGA_GENIE36_ROOT to a Genie Sim 3.6 checkout")
class Genie36KinematicsTests(unittest.TestCase):
    def test_crsb_urdf_ik_matches_its_chain_and_the_sdk_model_does_not(self):
        try:
            import ik_solver
        except ImportError:
            self.skipTest("vendor ik_solver not importable")
        package = Path(os.environ["AURIGA_GENIE36_ROOT"]) / "source/geniesim_benchmark/src/geniesim_benchmark"
        crsb = package / "app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf"
        sdk = package / "utils/IK-SDK/G2_NO_GRIPPER.urdf"
        goal = REPO / "third_party/robocoliseum/g2_goal.yaml"
        q = np.asarray([.3, -.6, .2, -1.3, .1, .4, .2])
        for part, tip in ((ik_solver.RobotPart.LEFT_ARM, "arm_l_end_link"), (ik_solver.RobotPart.RIGHT_ARM, "arm_r_end_link")):
            expected = _chain_fk(crsb, tip, q)
            got = {}
            for name, urdf in (("crsb", crsb), ("sdk", sdk)):
                solver = ik_solver.Solver(part=part, urdf_path=str(urdf), config_path=str(goal))
                solver.set_debug_mode(False)
                got[name] = np.asarray(solver.compute_fk(q), dtype=float).reshape(4, 4)
            with self.subTest(tip=tip):
                self.assertLess(np.linalg.norm(got["crsb"][:3, 3] - expected[:3, 3]), 1e-6)
                self.assertGreater(np.linalg.norm(got["sdk"][:3, 3] - expected[:3, 3]), .02)
        # The TCP the profile documents: centre link = end link + (0, 0, 0.185).
        joints = {node.get("name"): node for node in ET.parse(crsb).getroot().findall("joint")}
        for name in ("idx52_gripper_l_center_joint", "idx92_gripper_r_center_joint"):
            self.assertEqual([float(x) for x in joints[name].find("origin").get("xyz").split()], [0., 0., .185])


if __name__ == "__main__":
    unittest.main()
