"""Season II embodiment base (robocoliseum.embodiment_profile registry, s2-emb-base).

Three groups:
- Golden: the legacy profiles (g2_omnipicker, g2_crsb_90d) render exactly what main e61cdd7 rendered
  (tests/fixtures/robocoliseum_embodiment_base/golden.json, written by running this file with
  ``--write-golden`` against the main tree: ``PYTHONPATH=<main>/tests:<main> python <this file> --write-golden``).
- Equivalence: the G2 specs pushed through the generic spec code give the legacy output.
- Generic: a 6-DOF test spec (no waist/head/base, a -3.5..0 jaw) through schema, validation, payload,
  hold rows, observation, preview, backend and the core action check; stub profiles fail closed.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "tests/fixtures/robocoliseum_embodiment_base/golden.json"


def _render_configs():
    spec = importlib.util.spec_from_file_location("s2_identity_render_configs", REPO / "scripts/s2_identity_render.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {"defaults": {}, "f_crsemb": module.F_CRSEMB, "f_finemanip": module.F_FINEMANIP,
            "crsb90d_defaults": {"embodiment_profile": "g2_crsb_90d", "native_robot_config": "G2_crsB_90d.json"}}


def canonical(value):
    """JSON-comparable form: bytes as their sha256, tuples as lists."""
    if isinstance(value, bytes):
        return {"sha256": hashlib.sha256(value).hexdigest()}
    if isinstance(value, dict):
        return {str(key): canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical(item) for item in value]
    return value


def request90(**kwargs):
    from test_robocoliseum_protocol import request
    payload = request(**kwargs)
    payload["params"].update(robot_type="g2a_sim", ee_type="zhiyuan_gripper_ctek90d")
    payload["params"]["states"]["gripper_states"] = [0., -.91]
    payload["params"]["states"]["chassis_states"] = [0., 0., 0.]
    return payload


def _commands():
    joint = dict(left_arm=dict(kind="JOINT_ABS", values=[[.1]*7, [.3]*7]),
                 right_arm=dict(kind="JOINT_ABS", values=[[-.1]*7, [-.2]*7]),
                 left_effector=[[-.5], [-.2]], right_effector=[[-.7], [0.]],
                 waist=dict(values=[[0.]*5, [.1]*5]), head=dict(kind="JOINT_ABS", values=[[0.]*3, [.2]*3]))
    eef = dict(left_arm=dict(kind="EEF_ABS", values=[[.4, .2, .9, 0, 0, 0, 1]]),
               right_arm=dict(kind="EEF_ABS", base_link="base_link", values=[[.4, -.2, .9, 0, 0, 0, 1]]),
               left_effector=[[-.785]], right_effector=[[0.]])
    return {"joint": joint, "eef": eef}


def render_golden():
    """Everything the legacy profiles render through APIs that exist at main e61cdd7."""
    from auriga.core.config import Config
    from auriga.robot.backends.robocoliseum.backend import RobotBackend
    from auriga.robot.backends.robocoliseum.contract import command_schema, validate_command
    from auriga.robot.backends.robocoliseum.embodiment import GripperWire
    from auriga.robot.backends.robocoliseum.kinematics import preview
    from auriga.robot.backends.robocoliseum.observation import robot_state
    from auriga.robot.backends.robocoliseum.protocol import Bridge, formal_payload
    from auriga.runtime.actions.robocoliseum import definition
    from test_robocoliseum_backend import Kinematics
    from test_robocoliseum_protocol import request

    out = {"command_schema": command_schema(), "definition": {}, "capabilities": {}, "robot_information": {},
           "rows": {}, "wait": {}}
    for name, rc in _render_configs().items():
        config = Config.from_dict({"robocoliseum": rc})
        out["definition"][name] = definition(config.robocoliseum)
        with tempfile.TemporaryDirectory() as directory:
            bridge = Bridge()
            backend = RobotBackend(config=config, run_dir=directory, bridge=bridge, kinematics=Kinematics(),
                                   observation_profile="rgbd_proprio_calibrated_v1")
            bridge.connect()
            bridge.receive(request90() if rc.get("embodiment_profile") == "g2_crsb_90d" else request())
            try:
                out["capabilities"][name] = backend.start()
                out["robot_information"][name] = backend.robot_information()
            except Exception as error:  # recorded and compared like any field
                out["robot_information"][name] = dict(error=f"{type(error).__name__}: {error}")
            out["rows"][name] = dict(hold=bridge._measured_hold_row(), keepalive=bridge._keepalive_row(),
                                     terminal=bridge.terminal_reply())
            wait = backend.compile_action("wait", dict(native_steps=2, observation_id="obs-1", action_id="wait-1"),
                                          dict(environment_generation=0), None)
            out["wait"][name] = wait["command"]
            backend.close()
    payload = formal_payload(request())
    payload90 = formal_payload(request90(), ee_type="zhiyuan_gripper_ctek90d", gripper_wire=GripperWire(0., -.91))
    out["payload"] = {"omnipicker": payload, "crsb90d": payload90}
    payload["capture_id"] = payload90["capture_id"] = "capture-1"
    out["robot_state"] = {"omnipicker": robot_state(payload, [-.5, -.2]), "crsb90d": robot_state(payload90)}
    out["validate"] = {name: validate_command(command) for name, command in _commands().items()}
    out["preview"] = {name: preview(command, payload, Kinematics(), {"max_settle_rows": 2})
                      for name, command in _commands().items()}
    return canonical(out)


def _identity():
    return dict(run_id="run", episode_id="episode", env_instance_id="env", env_generation=1)


class GoldenTests(unittest.TestCase):
    """Legacy profiles render what main e61cdd7 rendered."""

    def test_legacy_profiles_match_main(self):
        expected = json.loads(GOLDEN.read_text())
        actual = json.loads(json.dumps(render_golden(), sort_keys=True))
        for key in sorted(set(expected) | set(actual)):
            with self.subTest(key=key):
                self.assertEqual(actual.get(key), expected.get(key))


def _arx_like():
    """A 6-DOF dual-arm test spec (ARX-like names; no waist, head or base; jaw -3.5 open .. 0 closed)."""
    from auriga.robot.backends.robocoliseum.embodiment import GripperWire
    from auriga.robot.backends.robocoliseum.embodiments.schema import EffectorSpec, EmbodimentSpec
    return EmbodimentSpec(
        profile="arx", robot_id="ARX_one_test", display_name="ARX test", robot_types=("arx_sim",),
        ee_type="arx_gripper", native_robot_configs=("arx.json",), arm_dof=6,
        arm_joints={"left": tuple(f"arm_l_joint{i}" for i in range(1, 7)),
                    "right": tuple(f"arm_r_joint{i}" for i in range(1, 7))},
        effector=EffectorSpec(kind="jaw", wire_width=1, wire=GripperWire(-3.5, 0.)),
        ik_urdf="sdk:ARX.urdf", ik_solver_config="sdk:arx_solver.yaml", tool_offset_m=(.15, 0., 0.),
        approach_axis=(1., 0., 0.), crsemb_prefix="arxone_crsemb_",
        crsemb_note_skip=("hang_thread_protocol:hang_cups_on_cup_tree",),
        note=lambda rc: "ARX test note: dual 6-DOF arms.")


def _g1_like():
    """A G1-like spec: G2 arm names, 2-joint waist [rad, m], 2-joint head, passthrough jaw."""
    from auriga.robot.backends.robocoliseum.embodiments.g2 import G2_OMNIPICKER
    return replace(G2_OMNIPICKER, profile="g1_omnipicker", robot_id="G1_omnipicker", robot_types=("a2d_sim",),
                   native_robot_configs=("G1_omnipicker.json",), waist_joints=("idx02_body_joint2", "idx01_body_joint1"),
                   waist_units=("rad", "m"), head_joints=("idx11_head_joint1", "idx12_head_joint2"), chassis=False,
                   ik_urdf="native", omnipicker_geometry=False, motion_features=False, crsemb_prefix="g1_crsemb_",
                   note=lambda rc: "G1 test note.")


def request6(arms=None, **kwargs):
    from test_robocoliseum_protocol import request
    payload = request(**kwargs)
    payload["params"].update(robot_type="arx_sim", ee_type="arx_gripper")
    states = payload["params"]["states"]
    states.update(arm_joint_states=list(arms or [.1]*6 + [-.1]*6), gripper_states=[-3.5, 0.])
    del states["waist_joint_states"], states["head_joint_states"]
    return payload


def command6(count=1, value=0.):
    return dict(left_arm=dict(kind="JOINT_ABS", values=[[value]*6 for _ in range(count)]),
                right_arm=dict(kind="JOINT_ABS", values=[[value]*6 for _ in range(count)]),
                left_effector=[[-.5] for _ in range(count)], right_effector=[[-.5] for _ in range(count)])


class SixDofKinematics:
    arm_limits = [(-2., 2.)]*12
    body_limits = []
    head_limits = []

    def __init__(self, spec):
        self.spec = spec

    def robot_model(self):
        return dict(robot_id=self.spec.robot_id, frame_id="base_link", base_link="base_link", joints=[])

    def solve(self, side, target, seed, iterations):
        return list(seed), list(target)


class _Registered:
    """Registers test specs as the arx/g1 profiles for one test."""

    def setUp(self):
        from auriga.robot.backends.robocoliseum.embodiments import arx_agilex, g1
        self.arx, self.g1 = _arx_like(), _g1_like()
        for patch in (mock.patch.dict(arx_agilex.SPECS, {"arx": self.arx}),
                      mock.patch.dict(g1.SPECS, {"g1_omnipicker": self.g1})):
            patch.start()
            self.addCleanup(patch.stop)


class EquivalenceTests(unittest.TestCase):
    """The G2 specs through the generic spec code give the legacy output."""

    def setUp(self):
        from auriga.robot.backends.robocoliseum.embodiments.g2 import G2_CRSB_90D, G2_OMNIPICKER
        self.op, self.crsb = G2_OMNIPICKER, G2_CRSB_90D

    def test_command_schema(self):
        from auriga.robot.backends.robocoliseum.contract import command_schema
        self.assertEqual(json.dumps(command_schema(self.op)), json.dumps(command_schema()))

    def test_validate_command(self):
        from auriga.robot.backends.robocoliseum.contract import validate_command
        for name, command in _commands().items():
            with self.subTest(name=name):
                self.assertEqual(validate_command(command, self.op), validate_command(command))
        bad = deepcopy(_commands()["joint"])
        bad["left_arm"]["values"][0] = [0.]*6
        for spec in (None, self.op):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, "invalid_g2_left_arm"):
                validate_command(bad, spec)

    def test_payload_rows_and_state(self):
        from auriga.robot.backends.robocoliseum.observation import robot_state
        from auriga.robot.backends.robocoliseum.protocol import Bridge, formal_payload
        from test_robocoliseum_protocol import request
        from auriga.robot.backends.robocoliseum.embodiment import GripperWire
        self.assertEqual(formal_payload(request(), spec=self.op), formal_payload(request()))
        self.assertEqual(formal_payload(request90(), spec=self.crsb),
                         formal_payload(request90(), ee_type="zhiyuan_gripper_ctek90d", gripper_wire=GripperWire(0., -.91)))
        payload = formal_payload(request())
        payload["capture_id"] = "c"
        self.assertEqual(robot_state(payload, [-.5, 0.], spec=self.op), robot_state(payload, [-.5, 0.]))
        rows = []
        for spec, wire in ((None, None), (self.crsb, None), (None, GripperWire(0., -.91))):
            bridge = Bridge()
            bridge.ee_type = "zhiyuan_gripper_ctek90d"
            bridge.gripper_wire, bridge.spec = wire or (spec.effector.wire if spec else None), spec
            bridge.connect()
            bridge.receive(request90())
            rows.append((bridge._measured_hold_row(), bridge._keepalive_row(), bridge.terminal_reply()))
        self.assertEqual(rows[1], rows[2])

    def test_preview(self):
        from auriga.robot.backends.robocoliseum.kinematics import preview
        from auriga.robot.backends.robocoliseum.protocol import formal_payload
        from test_robocoliseum_backend import Kinematics
        from test_robocoliseum_protocol import request
        payload = formal_payload(request())
        spec_kinematics = Kinematics()
        spec_kinematics.spec = self.op
        for name, command in _commands().items():
            with self.subTest(name=name):
                self.assertEqual(preview(command, payload, spec_kinematics, {"max_settle_rows": 2}),
                                 preview(command, payload, Kinematics(), {"max_settle_rows": 2}))

    def test_legacy_control_files_are_unchanged(self):
        from auriga.apps.robocoliseum.protocol import auriga_control_files
        from test_robocoliseum_finemanip import CRSB, _genie_root
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = _genie_root(root)
            sdk = package / "utils/IK-SDK"
            base = {"control_binding": str(root / "binding.json"), "ik_sdk": str(sdk)}
            case = {"native": {"root": str(root)}, "policy": {"config_snapshot": {"robocoliseum": base}}}
            self.assertEqual(auriga_control_files(case), {"control_binding": root / "binding.json",
                             "ik_solver_config": sdk / "g2_solver.yaml", "ik_urdf": sdk / "G2_NO_GRIPPER.urdf"})
            case["policy"]["config_snapshot"]["robocoliseum"] = {**base, **CRSB, "ik_solver_config": str(root / "s.yaml")}
            self.assertEqual(auriga_control_files(case), {"control_binding": root / "binding.json",
                             "ik_solver_config": root / "s.yaml",
                             "ik_urdf": package / "app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf"})

    def test_legacy_profiles_are_never_active_specs(self):
        from auriga.core.config import Config
        from auriga.robot.backends.robocoliseum import embodiment, embodiments
        for rc in ({}, {"embodiment_profile": "g2_crsb_90d", "native_robot_config": "G2_crsB_90d.json"}):
            config = Config.from_dict({"robocoliseum": rc}).robocoliseum
            self.assertIsNone(embodiment.active_spec(config))
            self.assertIsNone(embodiments.active_spec(config))
        self.assertIsNone(embodiment.active_spec(None))

    @unittest.skipUnless(os.environ.get("AURIGA_GENIE36_ROOT"), "set AURIGA_GENIE36_ROOT to a Genie Sim 3.6 checkout")
    def test_vendor_kinematics_spec_layout_equals_g2(self):
        from auriga.robot.backends.robocoliseum.kinematics import VendorKinematics
        package = Path(os.environ["AURIGA_GENIE36_ROOT"]) / "source/geniesim_benchmark/src/geniesim_benchmark"
        sdk = package / "utils/IK-SDK"
        for spec, config, binding in ((self.op, "G2_omnipicker.json", "native-control-G2_omnipicker.json"),
                                      (self.crsb, "G2_crsB_90d.json", "native-control-G2_crsB_90d.json")):
            native = json.loads((package / "app/robot_cfg" / config).read_text())["robot"]
            kwargs = dict(control_binding=str(REPO / "third_party/robocoliseum" / binding), native_robot_config=config,
                          native_urdf=package / "app/robot_cfg" / native["urdf_name"].lstrip("/"),
                          native_robot_usd=native["robot_usd"])
            legacy = VendorKinematics(sdk, **kwargs)
            generic = VendorKinematics(sdk, **kwargs, spec=spec, ik_urdf=str(sdk / "G2_NO_GRIPPER.urdf"))
            with self.subTest(config=config):
                for name in ("control_binding", "arm_limits", "body_limits", "head_limits", "urdf_path", "objective"):
                    self.assertEqual(getattr(generic, name), getattr(legacy, name), name)
                self.assertEqual(generic.robot_model(), legacy.robot_model())
                self.assertEqual((generic.arm_dof, legacy.arm_dof), (7, 7))


class StubAndConfigTests(_Registered, unittest.TestCase):
    def test_stub_profiles_fail_closed(self):
        from auriga.core.config import Config, ConfigError
        from auriga.robot.backends.robocoliseum.embodiments import arx_agilex, g1, wuji
        with mock.patch.dict(arx_agilex.SPECS, clear=True), mock.patch.dict(g1.SPECS, clear=True), \
                mock.patch.dict(wuji.SPECS, clear=True):
            for profile in ("g1_omnipicker", "arx", "agilex", "g2_crsb_wuji"):
                with self.subTest(profile=profile), self.assertRaisesRegex(
                        ConfigError, "embodiment_profile_not_available:" + profile):
                    Config.from_dict({"robocoliseum": {"embodiment_profile": profile}})

    def test_profile_checks(self):
        from auriga.core.config import Config, ConfigError
        ok = {"embodiment_profile": "arx", "native_robot_config": "arx.json"}
        Config.from_dict({"robocoliseum": ok})
        Config.from_dict({"robocoliseum": {**ok, "contact_geometry": "hide_overlay", "chunk_dispatch": True,
                                           "grasp_outcome_receipts": True, "motion_reports_scope": "g2_crsb_90d"}})
        for change, error in (({"native_robot_config": "G2_omnipicker.json"}, "native_robot_config_mismatch"),
                              ({"contact_geometry": "registered"}, "contact_geometry_requires_omnipicker_geometry"),
                              ({"tcp_contract": True}, "tcp_contract_requires"),
                              ({"gripper_center_reference": True}, "gripper_center_reference_requires"),
                              ({"ik_seeds": "multi"}, "ik_seeds_unavailable"),
                              ({"ik_alternatives": True}, "ik_alternatives_unavailable"),
                              ({"pinch_point": True}, "pinch_point_unavailable"),
                              ({"chunk_dispatch": True, "insert_primitive": True}, "insert_primitive_unavailable"),
                              ({"gripper_until_still": True}, "gripper_until_still_unavailable"),
                              ({"grasp_settle_rows": 60}, "grasp_settle_rows_unavailable"),
                              ({"ik_jaw_symmetry": "report"}, "ik_jaw_symmetry_unavailable")):
            with self.subTest(error=error), self.assertRaisesRegex(ConfigError, error):
                Config.from_dict({"robocoliseum": {**ok, **change}})

    def test_spec_check_config_runs(self):
        from auriga.core.config import Config, ConfigError
        from auriga.robot.backends.robocoliseum.embodiments import arx_agilex

        def check(rc):
            if rc.gripper_center_offset_m != .15:
                raise ConfigError("arx_test_offset")
        with mock.patch.dict(arx_agilex.SPECS, {"arx": replace(self.arx, check_config=check)}):
            with self.assertRaisesRegex(ConfigError, "arx_test_offset"):
                Config.from_dict({"robocoliseum": {"embodiment_profile": "arx", "native_robot_config": "arx.json"}})
            Config.from_dict({"robocoliseum": {"embodiment_profile": "arx", "native_robot_config": "arx.json",
                                               "gripper_center_offset_m": .15}})

    def test_defaults_are_unchanged(self):
        from auriga.core.config import Config
        rc = Config().robocoliseum
        self.assertEqual((rc.embodiment_profile, rc.s2_robot_notes_scope), ("g2_omnipicker", "g2op"))

    def test_spec_validation(self):
        from auriga.robot.backends.robocoliseum.embodiments.schema import EffectorSpec
        with self.assertRaisesRegex(ValueError, "arm_joints_mismatch"):
            replace(self.arx, arm_dof=7)
        with self.assertRaisesRegex(ValueError, "waist_units_mismatch"):
            replace(self.g1, waist_units=("rad",))
        with self.assertRaisesRegex(ValueError, "wire_width_mismatch"):
            EffectorSpec(kind="hand_synergy", wire_width=20, wire=self.arx.effector.wire)
        from auriga.robot.backends.robocoliseum.embodiments import specs
        # Robot branches add their own profiles (s2-emb-arx_agilex: agilex), so require a subset.
        self.assertLessEqual({"g2_omnipicker", "g2_crsb_90d", "arx", "g1_omnipicker", "g2_crsb_wuji"}, set(specs()))


class GenericSpecTests(_Registered, unittest.TestCase):
    def test_command_schema_and_validation(self):
        from auriga.robot.backends.robocoliseum.contract import command_schema, validate_action, validate_command
        schema = command_schema(self.arx)
        self.assertEqual(set(schema["properties"]), {"left_arm", "right_arm", "left_effector", "right_effector"})
        values = schema["properties"]["left_arm"]["properties"]["values"]
        self.assertEqual((values["items"]["minItems"], values["items"]["maxItems"]), (6, 7))
        self.assertIn("JOINT_ABS rows have 6 values", values["description"])
        self.assertIn("Absolute six-joint", schema["properties"]["left_arm"]["properties"]["kind"]["description"])
        g1 = command_schema(self.g1)["properties"]
        self.assertNotIn("wheels", g1)
        self.assertIn("idx02_body_joint2 (rad), idx01_body_joint1 (m)", g1["waist"]["description"])
        self.assertEqual(g1["waist"]["properties"]["values"]["items"]["maxItems"], 2)
        self.assertEqual(g1["head"]["properties"]["values"]["items"]["maxItems"], 2)
        clean = validate_command(command6(2, .2), self.arx)
        self.assertEqual(len(clean["left_arm"]["values"][0]), 6)
        with self.assertRaisesRegex(ValueError, "invalid_g2_left_arm"):
            validate_command(command6(), None)
        seven = command6()
        seven["left_arm"]["values"] = [[0.]*7]
        seven["right_arm"]["values"] = [[0.]*7]
        with self.assertRaisesRegex(ValueError, "invalid_g2_left_arm"):
            validate_command(seven, self.arx)
        eef = dict(command6(), left_arm=dict(kind="EEF_ABS", values=[[.3, .2, .9, 0, 0, 0, 1]]),
                   right_arm=dict(kind="EEF_ABS", values=[[.3, -.2, .9, 0, 0, 0, 1]]))
        self.assertEqual(len(validate_command(eef, self.arx)["right_arm"]["values"][0]), 7)
        for name in ("waist", "head", "wheels"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, f"g2_{name}_not_on_this_robot"):
                validate_command(dict(command6(), **{name: dict(values=[[0.]*3])}), self.arx)
        action = dict(type="RoboColiseumAction", action_id="a", based_on_observation_id="o", mode="absolute",
                      frame_id="base_link", tcp_config_id="G2_omnipicker/native-eef", timeout_s=2., command=command6())
        self.assertEqual(len(validate_action(action, spec=self.arx)["left_arm"]["values"][0]), 6)

    def test_payload_rows_and_state(self):
        from auriga.core.observation_policy import actor_robot_state
        from auriga.robot.backends.robocoliseum.observation import robot_state
        from auriga.robot.backends.robocoliseum.protocol import Bridge, formal_payload
        payload = formal_payload(request6(), spec=self.arx)
        self.assertEqual(len(payload["states"]["arm_joint_states"]), 12)
        self.assertEqual(payload["states"]["gripper_states"], [-.785, 0.])
        self.assertNotIn("waist_joint_states", payload["states"])
        wrong = request6()
        wrong["params"]["states"]["waist_joint_states"] = [0.]*5
        with self.assertRaisesRegex(ValueError, "waist_joint_states_not_on_this_robot"):
            formal_payload(wrong, spec=self.arx)
        wrong = request6()
        wrong["params"]["robot_type"] = "g2a_sim"
        with self.assertRaisesRegex(ValueError, "robot_type_mismatch"):
            formal_payload(wrong, spec=self.arx)
        chassis = request6()
        chassis["params"]["states"]["chassis_states"] = [0., 0., 0.]
        self.assertNotIn("chassis_states", formal_payload(chassis, spec=self.arx)["states"])
        bridge = Bridge()
        bridge.spec, bridge.ee_type, bridge.gripper_wire = self.arx, self.arx.ee_type, self.arx.effector.wire
        bridge.connect()
        bridge.receive(request6())
        hold = bridge._measured_hold_row()
        self.assertEqual(hold["left_arm"]["values"], [[.1]*6])
        self.assertEqual(hold["right_arm"]["values"], [[-.1]*6])
        terminal = bridge.terminal_reply()["result"]
        self.assertEqual((terminal["left_effector"], terminal["right_effector"]), ([[-3.5]], [[0.]]))
        payload["capture_id"] = "c"
        state = robot_state(payload, [-.785, 0.], spec=self.arx)
        self.assertEqual(state["arms"]["right"]["q_rad"], [-.1]*6)
        self.assertEqual(state["arms"]["left"]["joint_names"], list(self.arx.arm_joints["left"]))
        actor_robot_state(state)
        g1 = request6()
        g1["params"].update(robot_type="a2d_sim", ee_type="zhiyuan_gripper_omnipicker")
        g1["params"]["states"].update(arm_joint_states=[0.]*14, gripper_states=[-.5, -.5],
                                      waist_joint_states=[.873, .42], head_joint_states=[0., .1])
        payload = formal_payload(g1, spec=self.g1)
        payload["capture_id"] = "c"
        state = robot_state(payload, None, spec=self.g1)
        self.assertEqual(state["waist"]["units"], ["rad", "m"])
        self.assertEqual(state["waist"]["joint_names"], ["idx02_body_joint2", "idx01_body_joint1"])
        self.assertEqual(actor_robot_state(state)["waist"]["q_rad"], [.873, .42])
        state["waist"]["units"] = ["rad"]
        with self.assertRaisesRegex(ValueError, "invalid_waist_units"):
            actor_robot_state(state)

    def test_preview_compiles_six_joint_rows(self):
        from auriga.robot.backends.robocoliseum.kinematics import preview, validate_joint_route
        from auriga.robot.backends.robocoliseum.protocol import formal_payload
        payload = formal_payload(request6(), spec=self.arx)
        result = preview(command6(2, .5), payload, SixDofKinematics(self.arx), {})
        self.assertEqual(result["status"], "admissible")
        self.assertTrue(all(len(row) == 6 for row in result["command"]["left_arm"]["values"]))
        self.assertEqual(result["command"]["right_arm"]["values"][-1], [.5]*6)
        eef = dict(command6(), left_arm=dict(kind="EEF_ABS", values=[[.3, .2, .9, 0, 0, 0, 1]]),
                   right_arm=dict(kind="EEF_ABS", values=[[.3, -.2, .9, 0, 0, 0, 1]]))
        result = preview(eef, payload, SixDofKinematics(self.arx), {})
        self.assertEqual(result["command"]["left_arm"]["values"][-1], [.1]*6)
        validate_joint_route(command6(1, .3), payload, SixDofKinematics(self.arx))

    def test_tool_definition(self):
        from auriga.core.config import Config
        from auriga.runtime.actions.robocoliseum import definition
        rc = Config.from_dict({"robocoliseum": {"embodiment_profile": "arx", "native_robot_config": "arx.json"}}).robocoliseum
        properties = definition(rc)["inputSchema"]["properties"]
        stage = properties["stages"]["items"]["properties"]
        self.assertEqual((stage["q_rad"]["minItems"], stage["q_rad"]["maxItems"]), (6, 6))
        self.assertIn("six joint angles", stage["kind"]["description"])
        self.assertIn("flange + [0.15, 0.0, 0.0] m (approach along flange +x)", stage["tool_offset_local_m"]["description"])
        self.assertNotIn("waist", properties["command"]["properties"])

    def test_backend_runs_a_six_joint_action(self):
        from auriga.core.config import Config
        from auriga.core.contracts import validate_action as validate_common
        from auriga.robot.backends.robocoliseum.backend import RobotBackend
        from auriga.robot.backends.robocoliseum.protocol import Bridge
        config = Config.from_dict({"robocoliseum": {"embodiment_profile": "arx", "native_robot_config": "arx.json"}})
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        bridge = Bridge()
        backend = RobotBackend(config=config, run_dir=temporary.name, bridge=bridge,
                               kinematics=SixDofKinematics(self.arx), observation_profile="rgbd_proprio_calibrated_v1")
        self.addCleanup(backend.close)
        self.assertIs(bridge.spec, self.arx)
        bridge.connect()
        bridge.receive(request6())
        capabilities = backend.start()
        self.assertEqual(capabilities["robot_model_id"], "ARX_one_test")
        self.assertEqual(capabilities["robocoliseum_action"]["embodiment_profile"], "arx")
        self.assertEqual(capabilities["body_control"]["waist"], False)
        self.assertEqual(capabilities["gripper"]["native_wire"]["native_open_rad"], -3.5)
        observation = backend.observe()
        self.assertEqual(observation["robot_state"]["arms"]["left"]["q_rad"], [.1]*6)
        information = backend.robot_information()
        self.assertEqual((information["robot_id"], information["gripper_note"]), ("ARX_one_test", "ARX test note: dual 6-DOF arms."))
        self.assertEqual(information["embodiment"]["arm_dof"], 6)
        wait = backend.compile_action("wait", dict(native_steps=2, observation_id="o"), _identity(), capabilities)
        self.assertEqual(wait["command"]["left_arm"]["values"], [[.1]*6]*2)
        action = dict(schema_version="0.1", type="RoboColiseumAction", action_id="a6", based_on_observation_id="o",
                      mode="absolute", frame_id="base_link", tcp_config_id="G2_omnipicker/native-eef", timeout_s=2.,
                      command=command6(1, .1), **_identity())
        validate_common(action, _identity(), "o", capabilities)
        backend.validate_action(action)
        with ThreadPoolExecutor() as pool:
            output = pool.submit(backend.execute, action)
            wire = bridge.next_command()
            bridge.mark_sent()
            bridge.receive(request6([.1]*12))
            receipt = output.result(timeout=5)
        self.assertEqual(wire["result"]["left_arm"]["values"], [[.1]*6])
        self.assertAlmostEqual(wire["result"]["left_effector"][0][0], -3.5 + 3.5*(1 - .5/.785))
        self.assertEqual(receipt["status"], "completed", receipt.get("reason"))
        self.assertEqual(receipt["joint_residuals"], {"left": 0., "right": 0.})
        self.assertEqual(receipt["endpoint_residuals"]["right"]["max_joint_error_rad"], 0.)
        self.assertEqual(len(receipt["before_state"]["arms"]["left"]["q_rad"]), 6)
        hold = backend._hold_row()
        self.assertEqual(hold["right_arm"]["values"], [[.1]*6])

    def test_spec_kinematics_resolve_files(self):
        from auriga.core.config import Config
        from auriga.robot.backends.robocoliseum.backend import RobotBackend
        from auriga.robot.backends.robocoliseum.embodiments import control_files
        from auriga.robot.backends.robocoliseum.protocol import Bridge
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "source/geniesim_benchmark/src/geniesim_benchmark"
            (package / "app/robot_cfg/arx").mkdir(parents=True)
            (package / "app/robot_cfg/arx/arx.urdf").write_text('<robot name="arx"/>\n')
            (package / "app/robot_cfg/arx.json").write_text(json.dumps({"robot": {
                "urdf_name": "/arx/arx.urdf", "robot_usd": "robot/arx/robot.usda"}}))
            sdk = package / "utils/IK-SDK"
            sdk.mkdir(parents=True)
            for name in ("ARX.urdf", "arx_solver.yaml"):
                (sdk / name).write_text("x\n")
            joints = [dict(name=name, lower_rad=-2., upper_rad=2., axis="Z", parent="p", child="c")
                      for name in self.arx.arm_joint_names]
            (root / "binding.json").write_text(json.dumps(dict(version=1, robot_config="arx.json",
                robot_usd="robot/arx/robot.usda", joint_groups=dict(arms=self.arx.arm_joint_names, waist=[], head=[]),
                joints=joints)))
            config = Config().with_overrides({"backend": {"root": str(root)}, "robocoliseum": {
                "embodiment_profile": "arx", "native_robot_config": "arx.json", "control_binding": str(root / "binding.json")}})
            files = control_files(config.robocoliseum, root)
            self.assertEqual((files["ik_urdf"], files["ik_solver_config"]), (sdk / "ARX.urdf", sdk / "arx_solver.yaml"))
            bridge = Bridge()
            backend = RobotBackend(config=config, run_dir=str(root / "run"), bridge=bridge)
            self.addCleanup(backend.close)
            bridge.connect()
            bridge.receive(request6())
            backend.start()
            kinematics = backend.kinematics
            self.assertEqual((kinematics.urdf_path, kinematics.config_path), (sdk / "ARX.urdf", sdk / "arx_solver.yaml"))
            self.assertEqual((kinematics.arm_dof, len(kinematics.arm_limits), kinematics.body_limits), (6, 12, []))
            self.assertEqual(backend._model["robot_id"], "ARX_one_test")
            from auriga.apps.robocoliseum.protocol import auriga_control_files
            case = {"native": {"root": str(root)}, "policy": {"config_snapshot": config.to_dict()}}
            self.assertEqual(auriga_control_files(case)["ik_urdf"], sdk / "ARX.urdf")

    def test_prismatic_binding_joint(self):
        from auriga.robot.backends.robocoliseum.kinematics import VendorKinematics
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("ik.urdf", "solver.yaml"):
                (root / name).write_text("x\n")
            (root / "native.urdf").write_text('<robot name="g1"><joint name="base_joint" type="fixed"><parent link="world"/>'
                                              '<child link="base_link"/></joint></robot>\n')
            joints = [dict(name=name, lower_rad=-2., upper_rad=2., axis="Z", parent="p", child="c")
                      for name in self.g1.arm_joint_names + list(self.g1.head_joints)]
            joints += [dict(name="idx02_body_joint2", lower_rad=0., upper_rad=1.571, axis="Y", parent="p", child="c"),
                       dict(name="idx01_body_joint1", type="prismatic", lower_m=0., upper_m=.55, axis="Z", parent="p", child="c")]
            binding = dict(version=1, robot_config="G1_omnipicker.json", robot_usd="robot/G1_omnipicker/robot.usda",
                           joint_groups=dict(arms=self.g1.arm_joint_names, waist=list(self.g1.waist_joints),
                                             head=list(self.g1.head_joints)), joints=joints)
            (root / "binding.json").write_text(json.dumps(binding))
            spec = replace(self.g1, urdf_above_base=("base_joint",))
            kinematics = VendorKinematics(root, str(root / "solver.yaml"), control_binding=str(root / "binding.json"),
                                          native_robot_config="G1_omnipicker.json", native_urdf=root / "native.urdf",
                                          native_robot_usd="robot/G1_omnipicker/robot.usda", spec=spec,
                                          ik_urdf=str(root / "ik.urdf"))
            self.assertEqual(kinematics.body_limits, [(0., 1.571), (0., .55)])
            self.assertEqual(kinematics.control_binding["units"], "rad (prismatic joints: m)")
            self.assertEqual(kinematics.control_binding["joints"][-1]["type"], "prismatic")
            model = kinematics.robot_model()
            self.assertEqual((model["robot_id"], model["joints"]), ("G1_omnipicker", []))
            with self.assertRaisesRegex(ValueError, "g2_native_control_binding_required|invalid_native_joint_limits"):
                broken = dict(binding, joints=joints[:-1] + [dict(joints[-1], lower_m=None)])
                (root / "binding.json").write_text(json.dumps(broken))
                VendorKinematics(root, str(root / "solver.yaml"), control_binding=str(root / "binding.json"),
                                 native_robot_config="G1_omnipicker.json", native_urdf=root / "native.urdf",
                                 native_robot_usd="robot/G1_omnipicker/robot.usda", spec=spec, ik_urdf=str(root / "ik.urdf"))

    def test_notes_scope(self):
        from auriga.core.config import Config
        from auriga.robot.backends.robocoliseum.embodiments import family_notes, notes_task
        off = Config().robocoliseum
        on = Config.from_dict({"robocoliseum": {"s2_robot_notes_scope": "all"}}).robocoliseum
        task = "arxone_crsemb_hang_cups_on_cup_tree"
        self.assertEqual(notes_task(task, "evaluator", off), task)
        self.assertEqual(notes_task(task, "evaluator", on), "g2op_crsemb_hang_cups_on_cup_tree")
        self.assertEqual(notes_task(task, "hang_thread_protocol", on), task)
        self.assertEqual(notes_task("g1_crsemb_scrape_chicken_bone_into_bin", "mechanism", on),
                         "g2op_crsemb_scrape_chicken_bone_into_bin")
        self.assertEqual(notes_task("g2op_crsemb_scrape_chicken_bone_into_bin", "mechanism", on),
                         "g2op_crsemb_scrape_chicken_bone_into_bin")
        # The wbc and dexmanip families are filled by s2-emb-wbc / s2-emb-wuji; off they stay None.
        self.assertIsNone(family_notes("g2crsb90d_wbc_open_the_door", "evaluator", off))
        self.assertIsNone(family_notes("g2crsbwuji_dexmanip_fold_cloth", "mechanism", off))
        with self.assertRaises(ValueError):
            notes_task(task, "unknown", on)


@unittest.skipUnless(os.environ.get("AURIGA_USD_PYTHON") and os.environ.get("AURIGA_GENIE36_ROOT")
                     and os.environ.get("AURIGA_ASSETS36_ROOT"),
                     "set AURIGA_USD_PYTHON (an interpreter with pxr), AURIGA_GENIE36_ROOT and AURIGA_ASSETS36_ROOT")
class BindingRegenerationTests(unittest.TestCase):
    def test_crsb_binding_regenerates_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "binding.json"
            subprocess.run([os.environ["AURIGA_USD_PYTHON"], str(REPO / "scripts/robocoliseum_native_control_binding.py"),
                            "--genie-root", os.environ["AURIGA_GENIE36_ROOT"],
                            "--assets-root", os.environ["AURIGA_ASSETS36_ROOT"], "--robot-config", "G2_crsB_90d.json",
                            "--output", str(output), "--provenance", str(Path(directory) / "provenance.json")],
                           check=True, capture_output=True)
            self.assertEqual(output.read_bytes(),
                             (REPO / "third_party/robocoliseum/native-control-G2_crsB_90d.json").read_bytes())


if __name__ == "__main__":
    if "--write-golden" in sys.argv:
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(render_golden(), sort_keys=True, indent=1) + "\n")
        print("wrote", GOLDEN)
    else:
        unittest.main()
