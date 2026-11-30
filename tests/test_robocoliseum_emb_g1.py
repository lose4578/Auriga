"""Season II G1 OmniPicker profile (robocoliseum.embodiment_profile='g1_omnipicker', branch s2-emb-g1).

CPU-only: payload parsing (a2d_sim, waist [pitch rad, lift m], 2-joint head, 848x480 hand cameras),
command schema and validation, preview of waist rows, the backend with a fake kinematics, config
checks, control-file resolution and the committed binding. With a Genie 3.6 checkout
(``AURIGA_GENIE36_ROOT``, or ``genie_sim_v36`` next to ``AURIGA_GENIE_ROOT``) the binding is loaded
against the native G1 URDF, and with the vendor ``ik_solver`` module the IK round trip on that URDF
is checked; both are skipped otherwise.
"""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
BINDING = REPO / "third_party/robocoliseum/native-control-G1_omnipicker.json"
GOAL_YAML = REPO / "third_party/robocoliseum/g2_goal.yaml"
G1_INIT = {"left": [-1.0751, 0.6109, 0.2793, -1.2846, 0.7295, 1.4957, -0.1868],
           "right": [1.0734, -0.6109, -0.2793, 1.2846, -0.7313, -1.4957, 0.1868]}
# Every robocoliseum switch the G1 profile requires (the launcher entry embodiments.d/g1_omnipicker.json).
G1_RC = {"embodiment_profile": "g1_omnipicker", "native_robot_config": "G1_omnipicker.json",
         "gripper_center_offset_m": 0.14308, "contact_geometry": "off"}
# Genie G1_omnipicker.json camera sizes (head 640x400, wrists 848x480).
G1_CAMERAS = {"head": (640, 400), "hand_left": (848, 480), "hand_right": (848, 480)}


def genie36_root():
    explicit = os.environ.get("AURIGA_GENIE36_ROOT")
    if explicit:
        return Path(explicit)
    season1 = os.environ.get("AURIGA_GENIE_ROOT")
    return Path(season1).parent / "genie_sim_v36" if season1 else None


def g1_request(*, arms=None, waist=(.8727, .42), head=(0., .4363), grippers=(-.785, -.785), done=False):
    """A Genie 3.6 CoRobot request as G1_omnipicker sends it (a2d_sim, 2 waist, 2 head, 848x480 wrists)."""
    from test_robocoliseum_protocol import request
    payload = request(done=done)
    params = payload["params"]
    params.update(robot_type="a2d_sim", ee_type="zhiyuan_gripper_omnipicker",
                  task_name="g1_crsemb_hang_cups_on_cup_tree")
    params["states"].update(arm_joint_states=list(arms or G1_INIT["left"] + G1_INIT["right"]),
                            gripper_states=list(grippers), waist_joint_states=list(waist),
                            head_joint_states=list(head))
    for name, (width, height) in G1_CAMERAS.items():
        rgb, depth = params["images"][name], params["images"][name + "_depth"]
        buffer = BytesIO()
        Image.new("RGB", (width, height), "red").save(buffer, format="JPEG")
        rgb.update(image_data=buffer.getvalue(), width=width, height=height)
        rgb["calibration"].update(cx=width / 2, cy=height / 2)
        depth.update(image_data=np.full((height, width), 1000, dtype="<u2").tobytes(), width=width, height=height)
    return payload


def g1_command(count=1, *, waist=None, head=None, left=None, right=None):
    command = dict(left_arm=dict(kind="JOINT_ABS", values=[list(left or G1_INIT["left"]) for _ in range(count)]),
                   right_arm=dict(kind="JOINT_ABS", values=[list(right or G1_INIT["right"]) for _ in range(count)]),
                   left_effector=[[-.785] for _ in range(count)], right_effector=[[-.785] for _ in range(count)])
    if waist is not None:
        command["waist"] = dict(kind="JOINT_ABS", values=[list(waist) for _ in range(count)])
    if head is not None:
        command["head"] = dict(kind="JOINT_ABS", values=[list(head) for _ in range(count)])
    return command


class G1Kinematics:
    """Fake kinematics with the committed G1 binding limits (no URDF, no IK)."""

    def __init__(self, spec):
        binding = json.loads(BINDING.read_text())
        limits = {joint["name"]: ((joint["lower_m"], joint["upper_m"]) if joint.get("type") == "prismatic"
                                  else (joint["lower_rad"], joint["upper_rad"])) for joint in binding["joints"]}
        self.spec = spec
        self.arm_limits = [limits[name] for name in spec.arm_joint_names]
        self.body_limits = [limits[name] for name in spec.waist_joints]
        self.head_limits = [limits[name] for name in spec.head_joints]

    def robot_model(self):
        return dict(robot_id=self.spec.robot_id, frame_id="base_link", base_link="base_link", joints=[])

    def solve(self, side, target, seed, iterations):
        return list(seed), list(target)


def _identity():
    return dict(run_id="run", episode_id="episode", env_instance_id="env", env_generation=1)


class G1SpecTests(unittest.TestCase):
    def spec(self):
        from auriga.robot.backends.robocoliseum.embodiments import spec
        return spec("g1_omnipicker")

    def test_spec_values(self):
        from auriga.robot.backends.robocoliseum.kinematics import ARM_JOINTS
        spec = self.spec()
        self.assertEqual((spec.robot_id, spec.robot_types, spec.ee_type), (
            "G1_omnipicker", ("a2d_sim",), "zhiyuan_gripper_omnipicker"))
        self.assertEqual(spec.native_robot_configs, ("G1_omnipicker.json",))
        self.assertEqual(spec.arm_dof, 7)
        self.assertEqual({side: list(names) for side, names in spec.arm_joints.items()}, ARM_JOINTS)
        self.assertEqual(spec.waist_joints, ("idx02_body_joint2", "idx01_body_joint1"))
        self.assertEqual(spec.waist_units, ("rad", "m"))
        self.assertEqual(spec.head_joints, ("idx11_head_joint1", "idx12_head_joint2"))
        self.assertFalse(spec.chassis)
        self.assertEqual((spec.effector.kind, spec.effector.wire_width, spec.effector.wire), ("jaw", 1, None))
        self.assertEqual((spec.ik_urdf, spec.ik_solver_config, spec.urdf_root), ("native", None, "base_link"))
        self.assertEqual((spec.tool_offset_m, spec.approach_axis), ((0., 0., .14308), (0., 0., 1.)))
        self.assertFalse(spec.omnipicker_geometry or spec.motion_features)
        self.assertEqual(spec.crsemb_prefix, "g1_crsemb_")

    def test_config_accepts_the_g1_switches_and_fails_closed(self):
        from auriga.core.config import Config, ConfigError
        from auriga.robot.backends.robocoliseum import embodiment
        rc = Config.from_dict({"robocoliseum": G1_RC}).robocoliseum
        self.assertIs(embodiment.active_spec(rc), self.spec())
        self.assertEqual(embodiment.ee_type(rc), "zhiyuan_gripper_omnipicker")
        self.assertIsNone(embodiment.gripper_wire(rc))
        self.assertIn("0.14308", embodiment.model_note(rc))
        for change, reason in (({"gripper_center_offset_m": 0.14845}, "gripper_center_offset_m_0.14308"),
                               ({"native_robot_config": "G2_omnipicker.json"}, "native_robot_config_mismatch"),
                               ({"contact_geometry": "registered"}, "contact_geometry_requires_omnipicker_geometry"),
                               ({"tcp_contract": True}, "tcp_contract_requires_omnipicker_geometry"),
                               ({"ik_seeds": "multi"}, "ik_seeds_unavailable_on_profile"),
                               ({"ik_alternatives": True}, "ik_alternatives_unavailable_on_profile"),
                               ({"pinch_point": True}, "pinch_point")):
            with self.subTest(change=change), self.assertRaisesRegex(ConfigError, reason):
                Config.from_dict({"robocoliseum": {**G1_RC, **change}})

    def test_season2_final_crsemb_config_with_the_launcher_entry(self):
        """Config F (crsemb) + the G1 launcher entry builds; F alone on G1 fails closed."""
        import importlib.util
        from auriga.core.config import Config, ConfigError
        loader = importlib.util.spec_from_file_location("s2_render", REPO / "scripts/s2_identity_render.py")
        module = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(module)
        entry = {**G1_RC, "tcp_contract": False, "gripper_center_reference": False, "ik_seeds": "single",
                 "ik_alternatives": False, "s2_robot_notes_scope": "all"}
        rc = Config.from_dict({"robocoliseum": {**module.F_CRSEMB, **entry}}).robocoliseum
        self.assertEqual(rc.embodiment_profile, "g1_omnipicker")
        with self.assertRaises(ConfigError):
            Config.from_dict({"robocoliseum": {**module.F_CRSEMB, **G1_RC, "contact_geometry": "registered"}})

    def test_notes_map_to_the_g2op_crsemb_texts(self):
        from auriga.core.config import Config
        from auriga.robot.backends.robocoliseum.embodiments import notes_task
        on = Config.from_dict({"robocoliseum": {**G1_RC, "s2_robot_notes_scope": "all"}}).robocoliseum
        off = Config.from_dict({"robocoliseum": G1_RC}).robocoliseum
        for skill in ("hang_cups_on_cup_tree", "keyboard_keycap_swap", "open_short_trash_can_and_throw_garbage",
                      "pour_50ml_into_graduated_cylinder", "scrape_chicken_bone_into_bin",
                      "write_uppercase_letter_with_pen"):
            for kind in ("evaluator", "mechanism", "hang_grasp_hint", "hang_thread_protocol"):
                self.assertEqual(notes_task("g1_crsemb_" + skill, kind, on), "g2op_crsemb_" + skill)
                self.assertEqual(notes_task("g1_crsemb_" + skill, kind, off), "g1_crsemb_" + skill)


class G1WireTests(unittest.TestCase):
    def setUp(self):
        from auriga.robot.backends.robocoliseum.embodiments import spec
        self.spec = spec("g1_omnipicker")

    def test_payload(self):
        from auriga.robot.backends.robocoliseum.observation import robot_state
        from auriga.robot.backends.robocoliseum.protocol import formal_payload
        payload = formal_payload(g1_request(), spec=self.spec)
        states = payload["states"]
        self.assertEqual(payload["robot_type"], "a2d_sim")
        self.assertEqual(states["arm_joint_states"], G1_INIT["left"] + G1_INIT["right"])
        self.assertEqual(states["gripper_states"], [-.785, -.785])  # OmniPicker convention: passthrough
        self.assertEqual((states["waist_joint_states"], states["head_joint_states"]), ([.8727, .42], [0., .4363]))
        self.assertNotIn("chassis_states", states)
        self.assertNotIn("hand_joint_states", states)
        self.assertEqual({name: (payload["images"][name]["width"], payload["images"][name]["height"])
                          for name in G1_CAMERAS}, G1_CAMERAS)
        payload["capture_id"] = "c"
        state = robot_state(payload, [-.785, 0.], spec=self.spec)
        self.assertEqual(state["arms"]["right"]["q_rad"], G1_INIT["right"])
        self.assertEqual(state["arms"]["left"]["joint_names"][0], "idx21_arm_l_joint1")
        self.assertEqual(state["waist"]["joint_names"], ["idx02_body_joint2", "idx01_body_joint1"])
        self.assertEqual(state["waist"]["units"], ["rad", "m"])
        self.assertEqual(state["head"]["joint_names"], ["idx11_head_joint1", "idx12_head_joint2"])
        self.assertNotIn("units", state["head"])
        self.assertEqual(state["arms"]["right"]["gripper"]["command_normalized"], 0.)

    def test_payload_rejections(self):
        from auriga.robot.backends.robocoliseum.protocol import formal_payload
        for mutate, reason in (
                (lambda p: p["params"].update(robot_type="G2_omnipicker"), "g2_robot_type_mismatch"),
                (lambda p: p["params"].update(ee_type="arx_gripper"), "g2_end_effector_mismatch"),
                (lambda p: p["params"]["states"].update(waist_joint_states=[0.]*5), "waist"),
                (lambda p: p["params"]["states"].update(head_joint_states=[0.]*3), "head"),
                (lambda p: p["params"]["states"].update(arm_joint_states=[0.]*12), "arm_state")):
            payload = g1_request()
            mutate(payload)
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                formal_payload(payload, spec=self.spec)
        # The default (G2) path still rejects the G1 robot type: nothing changes without the profile.
        with self.assertRaisesRegex(ValueError, "g2_robot_type_mismatch"):
            formal_payload(g1_request())

    def test_command_schema(self):
        from auriga.robot.backends.robocoliseum.contract import command_schema
        properties = command_schema(self.spec)["properties"]
        self.assertNotIn("wheels", properties)
        waist = properties["waist"]
        self.assertTrue(waist["description"].startswith(
            "Two absolute waist targets in native order: idx02_body_joint2 (rad), idx01_body_joint1 (m);"))
        self.assertEqual([waist["properties"]["values"]["items"][key] for key in ("minItems", "maxItems")], [2, 2])
        head = properties["head"]
        self.assertTrue(head["description"].startswith("Two absolute head joint targets in radians"))
        self.assertEqual([head["properties"]["values"]["items"][key] for key in ("minItems", "maxItems")], [2, 2])
        arm = properties["left_arm"]["properties"]
        self.assertEqual([arm["values"]["items"][key] for key in ("minItems", "maxItems")], [7, 7])
        self.assertIn("Absolute seven-joint radians", arm["kind"]["description"])

    def test_tool_definition(self):
        from auriga.core.config import Config
        from auriga.runtime.actions.robocoliseum import definition
        properties = definition(Config.from_dict({"robocoliseum": G1_RC}).robocoliseum)["inputSchema"]["properties"]
        stage = properties["stages"]["items"]["properties"]
        self.assertEqual((stage["q_rad"]["minItems"], stage["q_rad"]["maxItems"]), (7, 7))
        self.assertIn("[0.0, 0.0, 0.14308]", stage["tool_offset_local_m"]["description"])
        command = properties["command"]["properties"]
        self.assertIn("idx01_body_joint1 (m)", command["waist"]["description"])
        self.assertNotIn("wheels", command)

    def test_validate_command(self):
        from auriga.robot.backends.robocoliseum.contract import validate_action, validate_command
        clean = validate_command(g1_command(2, waist=(.9, .3), head=(0., .2)), self.spec)
        self.assertEqual(clean["waist"], dict(kind="JOINT_ABS", values=[[.9, .3], [.9, .3]]))
        self.assertEqual(clean["head"]["values"], [[0., .2]]*2)
        eef = g1_command()
        eef["left_arm"] = dict(kind="EEF_ABS", values=[[.4, .3, .1, 0, 0, 0, 1]])
        eef["right_arm"] = dict(kind="EEF_ABS", values=[[.4, -.3, .1, 0, 0, 0, 1]])
        validate_command(eef, self.spec)
        for command, reason in ((g1_command(waist=(0.,)*5), "waist"), (g1_command(head=(0.,)*3), "head"),
                                (dict(g1_command(), wheels=dict(kind="POSE_DELTA", values=[[0., 0., 0.]])),
                                 "g2_wheels_not_on_this_robot"),
                                (g1_command(left=[0.]*6), "left_arm")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                validate_command(command, self.spec)
        action = dict(type="RoboColiseumAction", action_id="a", based_on_observation_id="o", timeout_s=2.,
                      mode="absolute", frame_id="base_link", tcp_config_id="G2_omnipicker/native-eef",
                      command=g1_command(waist=(.9, .3)))
        self.assertEqual(validate_action(action, spec=self.spec)["waist"]["values"], [[.9, .3]])

    def test_preview_interpolates_and_bounds_the_waist(self):
        from auriga.robot.backends.robocoliseum.kinematics import preview, validate_joint_route
        from auriga.robot.backends.robocoliseum.protocol import formal_payload
        payload = formal_payload(g1_request(), spec=self.spec)
        kinematics = G1Kinematics(self.spec)
        result = preview(g1_command(waist=(.8727, .32)), payload, kinematics, {})
        self.assertEqual(result["status"], "admissible", result)
        waist_rows = result["command"]["waist"]["values"]
        self.assertEqual(waist_rows[-1], [.8727, .32])
        self.assertTrue(all(len(row) == 2 for row in waist_rows))
        self.assertTrue(all(.32 - 1e-12 <= row[1] <= .42 + 1e-12 for row in waist_rows))
        for waist in ((.8727, .6), (1.7, .42), (-.1, .42)):  # lift above 0.55 m; pitch outside 0..1.571
            with self.subTest(waist=waist), self.assertRaisesRegex(ValueError, "g2_waist_target_out_of_limits"):
                preview(g1_command(waist=waist), payload, kinematics, {})
        with self.assertRaisesRegex(ValueError, "g2_head_target_out_of_limits"):
            validate_joint_route(g1_command(head=(0., .6)), payload, kinematics)  # idx12 upper 0.5236
        # URDF arm limits (the USD says +-180 degrees): left joint 2 is limited to [-2.09, 1.48].
        left = list(G1_INIT["left"])
        left[1] = 1.6
        result = preview(g1_command(left=left), payload, kinematics, {})
        self.assertEqual(result["status"], "rejected")
        self.assertFalse(result["rows"][0]["joint_limits_satisfied"])


class G1BindingTests(unittest.TestCase):
    def test_committed_binding(self):
        from auriga.robot.backends.robocoliseum.embodiments import spec
        g1 = spec("g1_omnipicker")
        binding = json.loads(BINDING.read_text())
        self.assertEqual((binding["version"], binding["robot_config"], binding["robot_usd"]),
                         (1, "G1_omnipicker.json", "robot/G1_omnipicker/robot.usda"))
        self.assertEqual(binding["joint_groups"], dict(arms=g1.arm_joint_names, waist=list(g1.waist_joints),
                                                       head=list(g1.head_joints)))
        joints = {joint["name"]: joint for joint in binding["joints"]}
        lift = joints["idx01_body_joint1"]
        self.assertEqual((lift["type"], lift["lower_m"], round(lift["upper_m"], 6)), ("prismatic", 0., .55))
        self.assertNotIn("lower_rad", lift)
        pitch = joints["idx02_body_joint2"]
        self.assertEqual((round(pitch["lower_rad"], 4), round(pitch["upper_rad"], 4)), (0., 1.5708))
        # urdf_and_usd: no arm joint keeps the USD's +-180 degrees.
        for name in g1.arm_joint_names:
            self.assertLess(joints[name]["upper_rad"], 3.1416, name)
        self.assertEqual((joints["idx22_arm_l_joint2"]["lower_rad"], joints["idx22_arm_l_joint2"]["upper_rad"]),
                         (-2.09, 1.48))
        self.assertEqual((joints["idx62_arm_r_joint2"]["lower_rad"], joints["idx62_arm_r_joint2"]["upper_rad"]),
                         (-1.48, 2.09))

    def genie(self):
        root = genie36_root()
        if root is None or not (root / "source/geniesim_benchmark").is_dir():
            self.skipTest("Genie Sim 3.6 checkout not available (AURIGA_GENIE36_ROOT / AURIGA_GENIE_ROOT)")
        return root

    def kinematics(self, root):
        from auriga.robot.backends.robocoliseum.embodiments import native_robot_files, spec
        from auriga.robot.backends.robocoliseum.kinematics import VendorKinematics
        native, urdf = native_robot_files(root, "G1_omnipicker.json")
        sdk = root / "source/geniesim_benchmark/src/geniesim_benchmark/utils/IK-SDK"
        return VendorKinematics(sdk, str(GOAL_YAML), control_binding=str(BINDING),
                                native_robot_config="G1_omnipicker.json", native_urdf=urdf,
                                native_robot_usd=native["robot"]["robot_usd"], spec=spec("g1_omnipicker"),
                                ik_urdf=str(urdf))

    def test_binding_loads_against_the_native_urdf(self):
        root = self.genie()
        kinematics = self.kinematics(root)
        self.assertEqual(kinematics.arm_dof, 7)
        self.assertEqual(kinematics.body_limits[1], (0., kinematics.body_limits[1][1]))
        self.assertAlmostEqual(kinematics.body_limits[1][1], .55, places=6)
        self.assertEqual(kinematics.control_binding["units"], "rad (prismatic joints: m)")
        model = kinematics.robot_model()
        self.assertEqual((model["robot_id"], model["base_link"]), ("G1_omnipicker", "base_link"))
        names = {joint["name"]: joint for joint in model["joints"]}
        self.assertEqual(names["idx01_body_joint1"]["parent"], "base_link")
        self.assertIn("idx10_arm_base_joint", names)
        from auriga.core.config import Config
        from auriga.robot.backends.robocoliseum.embodiments import control_files
        rc = Config.from_dict({"robocoliseum": {**G1_RC, "ik_solver_config": str(GOAL_YAML)}}).robocoliseum
        files = control_files(rc, root)
        self.assertEqual(files["ik_urdf"], kinematics.urdf_path)
        self.assertEqual(files["ik_solver_config"], GOAL_YAML)

    def test_ik_round_trip_on_the_g1_urdf(self):
        root = self.genie()
        try:
            import ik_solver  # noqa: F401
        except ImportError:
            self.skipTest("vendor ik_solver module not installed")
        import numpy as np
        from auriga.robot.backends.robocoliseum.kinematics import pose_vector
        kinematics = self.kinematics(root)
        expected = {"left": (0.34399, 0.29994, 0.03904), "right": (0.34425, -0.30209, 0.0382)}
        for side in ("left", "right"):
            solver = kinematics._solver(side)
            target = pose_vector(np.asarray(solver.compute_fk(np.asarray(G1_INIT[side])), dtype=np.float64).reshape(4, 4))
            np.testing.assert_allclose(target[:3], expected[side], atol=2e-5)  # arm_base_link frame
            for offset in (0., .05):
                seed = [q + offset for q in G1_INIT[side]]
                q, got = kinematics.solve(side, target, seed, 60)
                self.assertLess(float(np.linalg.norm(np.subtract(got[:3], target[:3]))), 1e-3, (side, offset))
                self.assertEqual(len(q), 7)


@unittest.skipUnless(os.environ.get("AURIGA_USD_PYTHON") and os.environ.get("AURIGA_GENIE36_ROOT")
                     and os.environ.get("AURIGA_ASSETS36_ROOT"),
                     "set AURIGA_USD_PYTHON (an interpreter with pxr), AURIGA_GENIE36_ROOT and AURIGA_ASSETS36_ROOT")
class G1BindingRegenerationTests(unittest.TestCase):
    def test_g1_binding_regenerates_byte_for_byte(self):
        """The committed binding is the generator's --limits urdf_and_usd output for G1_omnipicker.json."""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "binding.json"
            subprocess.run([os.environ["AURIGA_USD_PYTHON"], str(REPO / "scripts/robocoliseum_native_control_binding.py"),
                            "--genie-root", os.environ["AURIGA_GENIE36_ROOT"],
                            "--assets-root", os.environ["AURIGA_ASSETS36_ROOT"], "--robot-config", "G1_omnipicker.json",
                            "--limits", "urdf_and_usd", "--output", str(output),
                            "--provenance", str(Path(directory) / "provenance.json")], check=True, capture_output=True)
            self.assertEqual(output.read_bytes(), BINDING.read_bytes())


class G1BackendTests(unittest.TestCase):
    def test_backend_runs_a_g1_action_with_a_waist_row(self):
        from auriga.core.config import Config
        from auriga.core.contracts import validate_action as validate_common
        from auriga.robot.backends.robocoliseum.backend import RobotBackend
        from auriga.robot.backends.robocoliseum.embodiments import spec
        from auriga.robot.backends.robocoliseum.protocol import Bridge
        g1 = spec("g1_omnipicker")
        config = Config.from_dict({"robocoliseum": G1_RC})
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        bridge = Bridge()
        backend = RobotBackend(config=config, run_dir=temporary.name, bridge=bridge, kinematics=G1Kinematics(g1),
                               observation_profile="rgbd_proprio_calibrated_v1")
        self.addCleanup(backend.close)
        self.assertIs(bridge.spec, g1)
        bridge.connect()
        bridge.receive(g1_request())
        capabilities = backend.start()
        self.assertEqual(capabilities["robot_model_id"], "G1_omnipicker")
        self.assertEqual(capabilities["robocoliseum_action"]["embodiment_profile"], "g1_omnipicker")
        self.assertEqual((capabilities["body_control"]["waist"], capabilities["body_control"]["head"]), (True, True))
        self.assertEqual(capabilities["body_control"]["waist_units"], ["rad", "m"])
        self.assertEqual(capabilities["body_control"]["chassis_unavailable_reason"], "no_mobile_base")
        self.assertEqual(capabilities["gripper"]["native_wire"]["mapping"], "passthrough")
        information = backend.robot_information()
        self.assertEqual(information["robot_id"], "G1_omnipicker")
        self.assertIn("idx01_body_joint1 lift in metres", information["gripper_note"])
        self.assertEqual(information["embodiment"]["gripper_center_offset_local_m"], [0., 0., .14308])
        observation = backend.observe()
        self.assertEqual(observation["robot_state"]["waist"]["q_rad"], [.8727, .42])
        hold = backend._hold_row()
        self.assertEqual(hold["left_arm"]["values"], [G1_INIT["left"]])
        self.assertNotIn("waist", hold)
        action = dict(schema_version="0.1", type="RoboColiseumAction", action_id="g1", based_on_observation_id="o",
                      mode="absolute", frame_id="base_link", tcp_config_id="G2_omnipicker/native-eef", timeout_s=2.,
                      command=g1_command(waist=(.8727, .41)), **_identity())
        validate_common(action, _identity(), "o", capabilities)
        backend.validate_action(action)
        with ThreadPoolExecutor() as pool:
            output = pool.submit(backend.execute, action)
            wire = bridge.next_command()
            bridge.mark_sent()
            bridge.receive(g1_request(waist=(.8727, .41)))
            receipt = output.result(timeout=5)
        self.assertEqual(wire["result"]["waist"]["values"][-1], [.8727, .41])
        self.assertEqual(wire["result"]["left_effector"], [[-.785]])  # passthrough jaw
        self.assertEqual(receipt["status"], "completed", receipt.get("reason"))
        self.assertEqual(len(receipt["before_state"]["arms"]["left"]["q_rad"]), 7)


if __name__ == "__main__":
    unittest.main()
