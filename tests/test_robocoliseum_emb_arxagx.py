"""ARX-One and Agilex (Aloha) embodiment profiles (robocoliseum.embodiment_profile 'arx' / 'agilex').

CPU tests run everywhere. Tests marked with AURIGA_GENIE36_ROOT need a Genie Sim 3.6 checkout (robot configs,
URDFs, IK-SDK) and the vendor ``ik_solver`` module (installed in the Auriga environment).
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
BINDINGS = REPO / "third_party/robocoliseum"
PROFILES = {"arx": dict(native="arx.json", binding="native-control-arx.json", robot_type="arx_sim",
                        ee_type="arx_gripper", sides=("l", "r"), sdk_urdf="ARX.urdf", solver="arx_solver.yaml",
                        usd="robot/arx/robot.usda", task="arxone_crsemb_"),
            "agilex": dict(native="agilex.json", binding="native-control-agilex.json", robot_type="agilex_sim",
                           ee_type="agilex_gripper", sides=("fl", "fr"), sdk_urdf="Aloha.urdf",
                           solver="agilex_solver.yaml", usd="robot/aloha/robot.usda", task="agilex_crsemb_")}
# The rc block of the launcher entries embodiments.d/{arx,agilex}.json of the operator-side RC2 launcher (applied
# after RC2_RC_OVERRIDES); templates resolved as the launcher does. Kept in step with that launcher's entries.
LAUNCHER_RC = dict(contact_geometry="off", tcp_contract=False, gripper_center_reference=False, ik_seeds="single",
                   ik_alternatives=False, cartesian_line_path=False, pinch_point=False, insert_primitive=False,
                   gripper_until_still=False, grasp_settle_rows=0, grasp_outcome_receipts=False,
                   motion_risk_report=False, ik_jaw_symmetry="off", jaw_axis_report=False,
                   blocked_contact_receipts=False, s2_robot_notes_scope="all")
GENIE36 = os.environ.get("AURIGA_GENIE36_ROOT")
PACKAGE = Path(GENIE36 or "/nonexistent") / "source/geniesim_benchmark/src/geniesim_benchmark"


def _rc(profile, **extra):
    from auriga.core.config import Config
    return Config.from_dict({"robocoliseum": {"embodiment_profile": profile,
                                              "native_robot_config": PROFILES[profile]["native"], **extra}}).robocoliseum


def _spec(profile):
    from auriga.robot.backends.robocoliseum.embodiments import spec
    return spec(profile)


def request12(profile, arms=None, grippers=(-3.5, 0.), poses=None):
    """A Genie 3.6 infer request as arx/agilex send it: 12 arm joints, [l, r] wire gripper, empty waist/head."""
    from test_robocoliseum_protocol import request
    payload = request()
    entry = PROFILES[profile]
    payload["params"].update(robot_type=entry["robot_type"], ee_type=entry["ee_type"],
                             task_name=entry["task"] + "hang_cups_on_cup_tree")
    states = payload["params"]["states"]
    states.update(arm_joint_states=list(arms or [.1]*6 + [-.1]*6), gripper_states=list(grippers),
                  waist_joint_states=[], head_joint_states=[])
    if poses is not None:
        states["end_pose"] = poses
    return payload


def command12(count=1, value=0., grip=-.5):
    return dict(left_arm=dict(kind="JOINT_ABS", values=[[value]*6 for _ in range(count)]),
                right_arm=dict(kind="JOINT_ABS", values=[[value]*6 for _ in range(count)]),
                left_effector=[[grip] for _ in range(count)], right_effector=[[grip] for _ in range(count)])


class Stub6Kinematics:
    arm_limits = [(-3., 3.5)]*12
    body_limits = []
    head_limits = []

    def __init__(self, spec):
        self.spec = spec

    def robot_model(self):
        return dict(robot_id=self.spec.robot_id, frame_id="base_link", base_link="base_link", joints=[])

    def solve(self, side, target, seed, iterations):
        return list(seed), list(target)


class SpecTests(unittest.TestCase):
    def test_specs_are_registered_and_active(self):
        from auriga.robot.backends.robocoliseum import embodiment
        for profile, entry in PROFILES.items():
            with self.subTest(profile=profile):
                spec = _spec(profile)
                rc = _rc(profile)
                self.assertIs(embodiment.active_spec(rc), spec)
                self.assertEqual((spec.arm_dof, spec.robot_types, spec.ee_type, spec.native_robot_configs),
                                 (6, (entry["robot_type"],), entry["ee_type"], (entry["native"],)))
                self.assertEqual(spec.arm_joint_names, [f"arm_{side}_joint{i}" for side in entry["sides"]
                                                        for i in range(1, 7)])
                self.assertEqual((spec.waist_joints, spec.head_joints, spec.chassis), ((), (), False))
                self.assertEqual((spec.ik_urdf, spec.ik_solver_config),
                                 ("sdk:" + entry["sdk_urdf"], "sdk:" + entry["solver"]))
                self.assertFalse(spec.omnipicker_geometry or spec.motion_features)
                self.assertEqual(spec.crsemb_prefix, entry["task"])
                self.assertEqual(embodiment.ee_type(rc), entry["ee_type"])
                self.assertIs(embodiment.gripper_wire(rc), spec.effector.wire)
                self.assertNotIn(spec.robot_id, ("arx-x5", "G2_omnipicker"))
        self.assertEqual((_spec("arx").tool_offset_m, _spec("arx").approach_axis), ((.15, 0., 0.), (1., 0., 0.)))
        self.assertEqual((_spec("agilex").tool_offset_m, _spec("agilex").approach_axis), ((0., 0., .14), (0., 0., 1.)))
        self.assertEqual((_spec("arx").urdf_above_base, _spec("agilex").urdf_above_base), ((), ("base_joint",)))

    def test_sub_task_folders(self):
        from auriga.robot.backends.robocoliseum.embodiments.arx_agilex import CRSEMB_SKILLS, sub_task
        self.assertEqual(sub_task("arx", "hang_cups_on_cup_tree"), "hang_cups_on_cup_tree_arxone")
        self.assertEqual(sub_task("agilex", "write_uppercase_letter_with_pen"), "write_uppercase_letter_with_pen_agilex")
        for profile in PROFILES:
            self.assertEqual(sub_task(profile, "open_short_trash_can_and_throw_garbage"),
                             "open_short_trash_can_and_throw_garbage_multi_robot")
        self.assertEqual(len(CRSEMB_SKILLS), 6)
        with self.assertRaises(ValueError):
            sub_task("arx", "fold_cloth")

    def test_config_fails_closed(self):
        from auriga.core.config import ConfigError
        for profile in PROFILES:
            with self.subTest(profile=profile):
                for change, error in (({"native_robot_config": "G2_omnipicker.json"}, "native_robot_config_mismatch"),
                                      ({"gripper_wire_open_rad": .1}, "gripper_wire_options_are_g2_crsb_90d_only"),
                                      ({"contact_geometry": "registered"}, "requires_omnipicker_geometry"),
                                      ({"ik_seeds": "multi"}, "ik_seeds_unavailable"),
                                      ({"pinch_point": True}, "pinch_point_unavailable")):
                    with self.subTest(change=change), self.assertRaisesRegex(ConfigError, error):
                        _rc(profile, **change)
        with self.assertRaisesRegex(ConfigError, "native_robot_config_mismatch"):
            _rc("arx", native_robot_config="agilex.json")

    def test_launcher_overrides_validate_over_config_f(self):
        """Config F crsemb (scripts/s2_identity_render.py) plus the launcher entry validates on both robots;
        config F alone does not (OmniPicker geometry, multi-seed IK)."""
        from auriga.core.config import ConfigError
        spec = importlib.util.spec_from_file_location("s2_identity_render_arxagx", REPO / "scripts/s2_identity_render.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for profile in PROFILES:
            with self.subTest(profile=profile):
                rc = _rc(profile, **{**module.F_CRSEMB, **LAUNCHER_RC})
                self.assertEqual((rc.chunk_dispatch, rc.hang_thread_protocol, rc.s2_robot_notes_scope),
                                 (True, True, "all"))
                with self.assertRaises(ConfigError):
                    _rc(profile, **module.F_CRSEMB)

    def test_defaults_unchanged(self):
        from auriga.core.config import Config
        from auriga.robot.backends.robocoliseum import embodiment
        rc = Config().robocoliseum
        self.assertEqual(rc.embodiment_profile, "g2_omnipicker")
        self.assertIsNone(embodiment.active_spec(rc))


class WireTests(unittest.TestCase):
    def test_gripper_mapping(self):
        for profile in PROFILES:
            wire = _spec(profile).effector.wire
            with self.subTest(profile=profile):
                self.assertAlmostEqual(wire.to_wire(-.785), -3.5)
                self.assertAlmostEqual(wire.to_wire(0.), 0.)
                self.assertAlmostEqual(wire.to_wire(-.3925), -1.75)
                self.assertAlmostEqual(wire.to_internal(-3.5), -.785)
                self.assertAlmostEqual(wire.to_internal(0.), 0.)
                self.assertAlmostEqual(wire.to_internal(-1.75), -.3925)
                # Readings beyond the stroke clamp to the Auriga range.
                self.assertAlmostEqual(wire.to_internal(-3.6), -.785)
                self.assertAlmostEqual(wire.to_internal(.2), 0.)
                self.assertEqual(wire.reply({"left_effector": [[-.785], [0.]], "right_effector": [[0.]], "x": 1}),
                                 {"left_effector": [[-3.5], [0.]], "right_effector": [[0.]], "x": 1})
                # Hang needs every jaw at >= 90% of open: Auriga -0.785 commands the full native open value.
                self.assertGreaterEqual(-wire.to_wire(-.785) / 3.5, .9)

    def test_payload_parsing(self):
        from auriga.robot.backends.robocoliseum.protocol import formal_payload
        for profile in PROFILES:
            spec = _spec(profile)
            with self.subTest(profile=profile):
                payload = formal_payload(request12(profile, grippers=(-3.5, -1.75)), spec=spec)
                self.assertEqual(payload["robot_type"], PROFILES[profile]["robot_type"])
                self.assertEqual(payload["states"]["arm_joint_states"], [.1]*6 + [-.1]*6)
                self.assertEqual(payload["states"]["gripper_states"], [-.785, -.3925])
                self.assertNotIn("waist_joint_states", payload["states"])
                self.assertNotIn("head_joint_states", payload["states"])
                self.assertNotIn("hand_joint_states", payload["states"])
                self.assertEqual(set(payload["states"]["end_pose"]), {"base_link", "arm_base_link"})
                chassis = request12(profile)
                chassis["params"]["states"]["chassis_states"] = [0., 0., 0.]
                self.assertNotIn("chassis_states", formal_payload(chassis, spec=spec)["states"])
                for mutate, error in ((lambda s: s["params"].update(ee_type="zhiyuan_gripper_omnipicker"),
                                       "g2_end_effector_mismatch"),
                                      (lambda s: s["params"].update(robot_type="g2a_sim"), "g2_robot_type_mismatch"),
                                      (lambda s: s["params"]["states"].update(arm_joint_states=[0.]*14), "arm_state"),
                                      (lambda s: s["params"]["states"].update(gripper_states=[0.]), "gripper_state"),
                                      (lambda s: s["params"]["states"].update(head_joint_states=[0., 0.]),
                                       "head_joint_states_not_on_this_robot")):
                    wrong = request12(profile)
                    mutate(wrong)
                    with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                        formal_payload(wrong, spec=spec)
        # The other robot's identity is rejected.
        with self.assertRaisesRegex(ValueError, "g2_robot_type_mismatch"):
            formal_payload(request12("agilex"), spec=_spec("arx"))
        # The legacy G2 path still rejects these robots.
        with self.assertRaisesRegex(ValueError, "robot_type_mismatch"):
            formal_payload(request12("arx"))

    def test_hold_keepalive_and_terminal_rows(self):
        from auriga.robot.backends.robocoliseum.protocol import Bridge
        for profile in PROFILES:
            spec = _spec(profile)
            with self.subTest(profile=profile):
                bridge = Bridge()
                bridge.spec, bridge.ee_type, bridge.gripper_wire = spec, spec.ee_type, spec.effector.wire
                bridge.connect()
                bridge.receive(request12(profile, arms=[.2]*6 + [-.3]*6, grippers=(-3.5, 0.)))
                hold = bridge._measured_hold_row()
                self.assertEqual((hold["left_arm"]["values"], hold["right_arm"]["values"]), ([[.2]*6], [[-.3]*6]))
                self.assertEqual((hold["left_effector"], hold["right_effector"]), ([[-.785]], [[0.]]))
                keepalive = bridge._keepalive_row()
                self.assertEqual(len(keepalive["left_arm"]["values"][0]), 6)
                terminal = bridge.terminal_reply()["result"]
                self.assertEqual((terminal["left_effector"], terminal["right_effector"]), ([[-3.5]], [[0.]]))
                self.assertEqual(len(terminal["right_arm"]["values"][0]), 6)
                bridge.close()


class CommandTests(unittest.TestCase):
    def test_schema_and_validation(self):
        from auriga.robot.backends.robocoliseum.contract import command_schema, validate_command
        for profile in PROFILES:
            spec = _spec(profile)
            with self.subTest(profile=profile):
                schema = command_schema(spec)
                self.assertEqual(set(schema["properties"]), {"left_arm", "right_arm", "left_effector", "right_effector"})
                clean = validate_command(command12(2, .3), spec)
                self.assertEqual([len(row) for row in clean["left_arm"]["values"]], [6, 6])
                eef = dict(command12(), left_arm=dict(kind="EEF_ABS", values=[[.3, .2, .3, 0, 0, 0, 1]]),
                           right_arm=dict(kind="EEF_ABS", values=[[.3, -.2, .3, 0, 0, 0, 1]]))
                self.assertEqual(len(validate_command(eef, spec)["left_arm"]["values"][0]), 7)
                seven = command12()
                seven["left_arm"]["values"] = [[0.]*7]
                with self.assertRaisesRegex(ValueError, "invalid_g2_left_arm"):
                    validate_command(seven, spec)
                for name in ("waist", "head", "wheels"):
                    with self.assertRaisesRegex(ValueError, f"g2_{name}_not_on_this_robot"):
                        validate_command(dict(command12(), **{name: dict(values=[[0.]*2])}), spec)

    def test_preview_compiles_six_joint_rows(self):
        from auriga.robot.backends.robocoliseum.kinematics import preview
        from auriga.robot.backends.robocoliseum.protocol import formal_payload
        for profile in PROFILES:
            spec = _spec(profile)
            with self.subTest(profile=profile):
                payload = formal_payload(request12(profile), spec=spec)
                result = preview(command12(1, .5, grip=-.785), payload, Stub6Kinematics(spec), {})
                self.assertEqual(result["status"], "admissible")
                rows = result["command"]
                self.assertTrue(all(len(row) == 6 for row in rows["left_arm"]["values"] + rows["right_arm"]["values"]))
                self.assertEqual(rows["right_arm"]["values"][-1], [.5]*6)
                self.assertEqual(rows["left_effector"][-1], [-.785])

    def test_tool_definition_and_information(self):
        from auriga.runtime.actions.robocoliseum import definition
        for profile, offset, axis in (("arx", "[0.15, 0.0, 0.0]", "+x"), ("agilex", "[0.0, 0.0, 0.14]", "+z")):
            rc = _rc(profile)
            with self.subTest(profile=profile):
                properties = definition(rc)["inputSchema"]["properties"]
                stage = properties["stages"]["items"]["properties"]
                self.assertEqual((stage["q_rad"]["minItems"], stage["q_rad"]["maxItems"]), (6, 6))
                self.assertIn(f"flange + {offset} m (approach along flange {axis})",
                              stage["tool_offset_local_m"]["description"])
                self.assertEqual(set(properties["command"]["properties"]),
                                 {"left_arm", "right_arm", "left_effector", "right_effector"})
                note = _spec(profile).note(rc)
                self.assertIn(f"Gripper centre = flange + {offset} m", note)
                self.assertIn("6 values per arm", note)
                self.assertIn("-0.785 fully open, 0 closed", note)
        self.assertIn("pedestal", _spec("arx").note(None))
        self.assertIn("rear arms never move", _spec("agilex").note(None))

    def test_backend_executes_and_maps_grippers(self):
        from auriga.core.config import Config
        from auriga.core.contracts import validate_action as validate_common
        from auriga.robot.backends.robocoliseum.backend import RobotBackend
        from auriga.robot.backends.robocoliseum.protocol import Bridge
        identity = dict(run_id="run", episode_id="episode", env_instance_id="env", env_generation=1)
        for profile in PROFILES:
            spec = _spec(profile)
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as directory:
                config = Config.from_dict({"robocoliseum": {"embodiment_profile": profile,
                                                            "native_robot_config": PROFILES[profile]["native"]}})
                bridge = Bridge()
                backend = RobotBackend(config=config, run_dir=directory, bridge=bridge, kinematics=Stub6Kinematics(spec),
                                       observation_profile="rgbd_proprio_calibrated_v1")
                try:
                    self.assertIs(bridge.spec, spec)
                    bridge.connect()
                    bridge.receive(request12(profile))
                    capabilities = backend.start()
                    self.assertEqual(capabilities["robot_model_id"], spec.robot_id)
                    self.assertEqual(capabilities["robocoliseum_action"]["arm_dof"], 6)
                    self.assertEqual((capabilities["body_control"]["waist"], capabilities["body_control"]["head"]),
                                     (False, False))
                    self.assertEqual(capabilities["gripper"]["native_wire"]["native_open_rad"], -3.5)
                    observation = backend.observe()
                    self.assertEqual(observation["robot_state"]["arms"]["left"]["joint_names"],
                                     list(spec.arm_joints["left"]))
                    information = backend.robot_information()
                    self.assertEqual(information["embodiment"]["gripper_center_offset_local_m"], list(spec.tool_offset_m))
                    action = dict(schema_version="0.1", type="RoboColiseumAction", action_id="a", based_on_observation_id="o",
                                  mode="absolute", frame_id="base_link", tcp_config_id="G2_omnipicker/native-eef",
                                  timeout_s=2., command=command12(1, .1, grip=-.785), **identity)
                    validate_common(action, identity, "o", capabilities)
                    backend.validate_action(action)
                    with ThreadPoolExecutor() as pool:
                        output = pool.submit(backend.execute, action)
                        wire = bridge.next_command()
                        bridge.mark_sent()
                        bridge.receive(request12(profile, arms=[.1]*12, grippers=(-3.5, -3.5)))
                        receipt = output.result(timeout=5)
                    self.assertEqual(wire["result"]["left_arm"]["values"], [[.1]*6])
                    self.assertEqual((wire["result"]["left_effector"], wire["result"]["right_effector"]), ([[-3.5]], [[-3.5]]))
                    self.assertEqual(receipt["status"], "completed", receipt.get("reason"))
                finally:
                    backend.close()

    def test_notes_mapping(self):
        from auriga.robot.backends.robocoliseum.embodiments import notes_task
        on, off = _rc("arx", s2_robot_notes_scope="all"), _rc("arx")
        for profile, entry in PROFILES.items():
            for kind in ("evaluator", "mechanism", "hang_grasp_hint", "hang_thread_protocol"):
                task = entry["task"] + "hang_cups_on_cup_tree"
                self.assertEqual(notes_task(task, kind, on), "g2op_crsemb_hang_cups_on_cup_tree")
                self.assertEqual(notes_task(task, kind, off), task)


def render_session(profile, task, robocoliseum):
    """Tools and instructions of a benchmark session start (as scripts/s2_identity_render.py, with this robot's
    payload and a 6-joint stub kinematics)."""
    import asyncio
    from auriga.apps.gateway.workbench import Workbench
    from auriga.core.config import Config
    from auriga.robot.backends.robocoliseum import RobotBackend
    from auriga.robot.backends.robocoliseum.protocol import Bridge

    class Reached(Exception):
        pass
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config = Config.from_dict({"backend": {"environment": "robocoliseum", "robot_model_id": _spec(profile).robot_id},
            "run": {"task": task, "benchmark": True, "run_dir": str(root / "run")},
            "features": {"observation_profile": "rgbd_proprio_calibrated_v1", "external_perception": False,
                         "self_briefing": False, "object_table": False, "scene3d": False,
                         "completion_guidance": "none", "default_task_notes": False},
            "robocoliseum": {"embodiment_profile": profile, "native_robot_config": PROFILES[profile]["native"],
                             **robocoliseum}})
        payload = request12(profile)
        payload["params"]["prompt"] = "Complete the task."
        bridge = Bridge()
        bridge.connect()
        backend = RobotBackend(config=config, run_dir=root / "robot", bridge=bridge, kinematics=Stub6Kinematics(_spec(profile)))
        bridge.receive(payload)
        workbench = Workbench(root / "run", robot=backend, config=config)
        captured = {}

        def session_start(tools, instructions, *rest):
            captured.update(tools=tools, instructions=instructions)
            raise Reached()
        workbench.session.start = session_start
        try:
            try:
                asyncio.run(workbench.start("", benchmark=True))
            except Reached:
                pass
            captured["prompt"] = [item for item in workbench.store.records("configuration") if "prompt" in item][0]["prompt"]
        finally:
            workbench.store.close()
            backend.close()
        return captured


class SessionRenderTests(unittest.TestCase):
    def test_config_f_session_renders_with_g2op_notes(self):
        from auriga.robot.backends.robocoliseum.task_mechanism_notes import HANG_GRASP_HINT, HANG_THREAD_PROTOCOL
        spec = importlib.util.spec_from_file_location("s2_identity_render_arxagx2", REPO / "scripts/s2_identity_render.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for profile in PROFILES:
            task = PROFILES[profile]["task"] + "hang_cups_on_cup_tree"
            with self.subTest(profile=profile):
                captured = render_session(profile, task, {**module.F_CRSEMB, **LAUNCHER_RC})
                instructions = captured["prompt"] + "\n" + captured["instructions"]
                self.assertIn(HANG_THREAD_PROTOCOL, instructions)
                self.assertIn(HANG_GRASP_HINT, instructions)
                self.assertIn("Hang judges the named object", instructions)
                tools = json.dumps(captured["tools"], default=repr)
                self.assertIn("robot_action", tools)
                off = render_session(profile, task, {**module.F_CRSEMB, **LAUNCHER_RC, "s2_robot_notes_scope": "g2op"})
                self.assertNotIn(HANG_THREAD_PROTOCOL, off["prompt"] + off["instructions"])
                self.assertIn(HANG_THREAD_PROTOCOL, render_session(profile, "g2op_crsemb_hang_cups_on_cup_tree",
                                                                   {**module.F_CRSEMB, **LAUNCHER_RC})["prompt"])


class BindingTests(unittest.TestCase):
    def test_committed_bindings_match_specs(self):
        for profile, entry in PROFILES.items():
            spec = _spec(profile)
            binding = json.loads((BINDINGS / entry["binding"]).read_text())
            with self.subTest(profile=profile):
                self.assertEqual((binding["version"], binding["robot_config"], binding["robot_usd"]),
                                 (1, entry["native"], entry["usd"]))
                self.assertEqual(binding["joint_groups"], dict(arms=spec.arm_joint_names, waist=[], head=[]))
                self.assertEqual([joint["name"] for joint in binding["joints"]], spec.arm_joint_names)
                for joint in binding["joints"]:
                    self.assertLess(joint["lower_rad"], joint["upper_rad"])
        arx = {joint["name"]: joint for joint in json.loads((BINDINGS / "native-control-arx.json").read_text())["joints"]}
        # --limits urdf_and_usd: the intersection of the USD drive limits and the URDF limits.
        for value, expected in zip((arx["arm_l_joint2"]["lower_rad"], arx["arm_l_joint2"]["upper_rad"]), (-.05, 3.5)):
            self.assertAlmostEqual(value, expected, places=6)
        agilex = {joint["name"]: joint for joint in json.loads((BINDINGS / "native-control-agilex.json").read_text())["joints"]}
        for value, expected in zip((agilex["arm_fr_joint3"]["lower_rad"], agilex["arm_fr_joint3"]["upper_rad"]), (-2.697, 0.)):
            self.assertAlmostEqual(value, expected, places=6)


@unittest.skipUnless(os.environ.get("AURIGA_USD_PYTHON") and GENIE36 and os.environ.get("AURIGA_ASSETS36_ROOT"),
                     "set AURIGA_USD_PYTHON (an interpreter with pxr), AURIGA_GENIE36_ROOT and AURIGA_ASSETS36_ROOT")
class BindingRegenerationTests(unittest.TestCase):
    def test_bindings_regenerate_byte_for_byte(self):
        import subprocess
        for profile, entry in PROFILES.items():
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "binding.json"
                subprocess.run([os.environ["AURIGA_USD_PYTHON"], str(REPO / "scripts/robocoliseum_native_control_binding.py"),
                                "--genie-root", GENIE36, "--assets-root", os.environ["AURIGA_ASSETS36_ROOT"],
                                "--robot-config", entry["native"], "--limits", "urdf_and_usd", "--output", str(output),
                                "--provenance", str(Path(directory) / "provenance.json")], check=True, capture_output=True)
                self.assertEqual(output.read_bytes(), (BINDINGS / entry["binding"]).read_bytes())


@unittest.skipUnless(GENIE36, "set AURIGA_GENIE36_ROOT to a Genie Sim 3.6 checkout")
class Genie36Tests(unittest.TestCase):
    def kinematics(self, profile):
        from auriga.robot.backends.robocoliseum.embodiments import control_files, native_robot_files
        from auriga.robot.backends.robocoliseum.kinematics import VendorKinematics
        from auriga.core.config import Config
        entry = PROFILES[profile]
        rc = Config.from_dict({"robocoliseum": {"embodiment_profile": profile, "native_robot_config": entry["native"],
                                                "control_binding": str(BINDINGS / entry["binding"])}}).robocoliseum
        files = control_files(rc, GENIE36)
        sdk = PACKAGE / "utils/IK-SDK"
        self.assertEqual((files["ik_urdf"], files["ik_solver_config"]), (sdk / entry["sdk_urdf"], sdk / entry["solver"]))
        native, urdf = native_robot_files(GENIE36, entry["native"])
        self.assertEqual(native["robot"]["robot_usd"], entry["usd"])
        return VendorKinematics(sdk, solver_config=str(files["ik_solver_config"]), control_binding=str(files["control_binding"]),
                                native_robot_config=entry["native"], native_urdf=urdf,
                                native_robot_usd=native["robot"]["robot_usd"], spec=_spec(profile),
                                ik_urdf=str(files["ik_urdf"]))

    def test_native_config_identity(self):
        for profile, entry in PROFILES.items():
            native = json.loads((PACKAGE / "app/robot_cfg" / entry["native"]).read_text())
            with self.subTest(profile=profile):
                self.assertEqual(native["robot"]["dof_nums"], 6)
                self.assertEqual(native["gripper"]["gripper_name"]["left"], entry["ee_type"])
                cameras = sorted(name.rsplit("/", 1)[1] for name in native["camera"])
                self.assertEqual(cameras, ["hand_left_camera", "hand_right_camera", "head_camera"])

    def test_robot_model(self):
        for profile in PROFILES:
            model = self.kinematics(profile).robot_model()
            names = {joint["name"] for joint in model["joints"]}
            with self.subTest(profile=profile):
                self.assertEqual((model["robot_id"], model["base_link"]), (_spec(profile).robot_id, "base_link"))
                self.assertLessEqual(set(_spec(profile).arm_joint_names), names)
                self.assertNotIn("base_joint", names)
                self.assertFalse(any(joint["child"] == "base_link" for joint in model["joints"]))
        agilex = {joint["name"]: joint for joint in self.kinematics("agilex").robot_model()["joints"]}
        self.assertEqual(agilex["arm_base_joint"]["T_parent_joint"][2][3], -.15)

    @unittest.skipUnless(importlib.util.find_spec("ik_solver"), "vendor ik_solver not installed")
    def test_ik_solves_both_arms(self):
        import numpy as np
        from auriga.robot.backends.robocoliseum.embodiments.arx_agilex import INIT_ARM_Q
        from auriga.robot.backends.robocoliseum.kinematics import pose_vector, residual
        seeds = {"arx": {"left": INIT_ARM_Q["arx"], "right": INIT_ARM_Q["arx"]}, "agilex": INIT_ARM_Q["agilex"]}
        for profile in PROFILES:
            kinematics = self.kinematics(profile)
            for side in ("left", "right"):
                seed = list(seeds[profile][side])
                with self.subTest(profile=profile, side=side):
                    start = pose_vector(np.asarray(kinematics._solver(side).compute_fk(np.asarray(seed)),
                                                   dtype=np.float64).reshape(4, 4))
                    target = list(start)
                    target[2] -= .03
                    q, got = kinematics.solve(side, target, seed, 60)
                    self.assertEqual(len(q), 6)
                    error = residual(got, np.asarray(target))
                    self.assertLess(error["position_error_m"], 1e-3)
                    self.assertLess(error["orientation_error_rad"], 1e-2)
                    if profile == "arx":
                        expected = (.175, .25 if side == "left" else -.25, .25)
                        self.assertTrue(np.allclose(start[:3], expected, atol=.01), start)

    @unittest.skipUnless(importlib.util.find_spec("ik_solver"), "vendor ik_solver not installed")
    def test_eef_preview_compiles_through_vendor_ik(self):
        import numpy as np
        from auriga.robot.backends.robocoliseum.embodiments.arx_agilex import INIT_ARM_Q
        from auriga.robot.backends.robocoliseum.kinematics import pose_vector, preview
        from auriga.robot.backends.robocoliseum.protocol import formal_payload
        seeds = {"arx": {"left": INIT_ARM_Q["arx"], "right": INIT_ARM_Q["arx"]}, "agilex": INIT_ARM_Q["agilex"]}
        for profile in PROFILES:
            spec, kinematics = _spec(profile), self.kinematics(profile)
            arms = list(seeds[profile]["left"]) + list(seeds[profile]["right"])
            # Genie's arm_base_link end poses (the IK frame) and base_link = arm_base_link + offset.
            shift = np.eye(4)
            shift[2, 3] = 0. if profile == "arx" else -.15
            poses = {"arm_base_link": {}, "base_link": {}}
            for side in ("left", "right"):
                fk = np.asarray(kinematics._solver(side).compute_fk(np.asarray(seeds[profile][side])),
                                dtype=np.float64).reshape(4, 4)
                for frame, matrix in (("arm_base_link", fk), ("base_link", shift @ fk)):
                    vector = pose_vector(matrix)
                    poses[frame][side + "_arm"] = dict(position=vector[:3], orientation=vector[3:])
            payload = formal_payload(request12(profile, arms=arms, poses=poses), spec=spec)
            command = command12()
            for side in ("left", "right"):
                pose = poses["base_link"][side + "_arm"]
                command[side + "_arm"] = dict(kind="EEF_ABS", base_link="base_link",
                                              values=[pose["position"][:2] + [pose["position"][2] - .02] + pose["orientation"]])
            with self.subTest(profile=profile):
                result = preview(command, payload, kinematics, {})
                self.assertEqual(result["status"], "admissible", result)
                self.assertTrue(all(len(row) == 6 for row in result["command"]["left_arm"]["values"]))


if __name__ == "__main__":
    unittest.main()
