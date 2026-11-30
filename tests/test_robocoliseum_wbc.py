"""Season II wbc robot (G2_crsB_90d_wbc.json, branch s2-emb-wbc; embodiments/wbc.py).

- Arms only (no switch): the wbc binding pins the full-body USD with the 90d limits, the payload with
  chassis_states passes, wheels stay refused, and the wbc config builds a backend.
- robocoliseum.chassis_control: config validation, wheels compile (every row the final delta, padded to the
  move's rows, horizon refusal, EEF refusal), execution guard, receipts with commanded odometry and base epoch,
  robot_base_move, the core action check and the tool texts.
- robocoliseum.chassis_engage_hold: the first actor reply carries wheels [0, 0, 0], later ones none.
- robocoliseum.s2_robot_notes_scope='all': wbc evaluator and mechanism notes; anchors against Genie 3.6.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

from auriga.core.config import Config, ConfigError
from auriga.robot.backends.robocoliseum.backend import RobotBackend
from auriga.robot.backends.robocoliseum.contract import (CHASSIS_UNAVAILABLE_REASON, CHASSIS_WHEELS_DESCRIPTION, FRAME,
                                                         TCP, validate_action)
from auriga.robot.backends.robocoliseum.embodiments import family_notes
from auriga.robot.backends.robocoliseum.embodiments import wbc
from auriga.robot.backends.robocoliseum.kinematics import preview, validate_joint_route
from auriga.robot.backends.robocoliseum.protocol import Bridge, formal_payload
from test_robocoliseum_backend import Kinematics
from test_robocoliseum_protocol import request

REPO = Path(__file__).resolve().parents[1]
WBC_BINDING = REPO / "third_party/robocoliseum/native-control-G2_crsB_90d_wbc.json"
CRSB_BINDING = REPO / "third_party/robocoliseum/native-control-G2_crsB_90d.json"
WBC = {"embodiment_profile": "g2_crsb_90d", "native_robot_config": "G2_crsB_90d_wbc.json"}
CHASSIS = {**WBC, "chunk_dispatch": True, "chassis_control": True}
TASKS = ("clean_the_blackboard", "deliver_tissues", "match_and_pick_from_conveyor", "open_the_door",
         "open_the_roller_shutter", "pick_up_trash", "put_the_plates_on_the_shelf", "transport_cartons_to_table")


def request_wbc(**kwargs):
    payload = request(**kwargs)
    payload["params"].update(robot_type="g2a_sim", ee_type="zhiyuan_gripper_ctek90d")
    payload["params"]["states"]["gripper_states"] = [0., -.91]
    payload["params"]["states"]["chassis_states"] = [0., 0., 0.]
    return payload


def hold(count=1, delta=None):
    command = dict(left_arm=dict(kind="JOINT_ABS", values=[[0.]*7 for _ in range(count)]),
                   right_arm=dict(kind="JOINT_ABS", values=[[0.]*7 for _ in range(count)]),
                   left_effector=[[-.5] for _ in range(count)], right_effector=[[-.5] for _ in range(count)])
    if delta is not None:
        command["wheels"] = dict(kind="POSE_DELTA", values=[list(delta) for _ in range(count)])
    return command


def action(command, action_id="action-wbc"):
    return dict(type="RoboColiseumAction", action_id=action_id, based_on_observation_id="obs-test", mode="absolute",
                frame_id=FRAME, tcp_config_id=TCP, command=command, timeout_s=2.)


def backend(test, **rc):
    temporary = tempfile.TemporaryDirectory()
    test.addCleanup(temporary.cleanup)
    bridge = Bridge()
    robot = RobotBackend(config=Config.from_dict({"robocoliseum": rc}), run_dir=temporary.name, bridge=bridge,
                         kinematics=Kinematics(), observation_profile="rgbd_proprio_calibrated_v1")
    test.addCleanup(robot.close)
    bridge.connect()
    bridge.receive(request_wbc())  # after the backend set the CTEK ee_type and jaw wire
    robot.start()
    return robot


def serve(robot, replies):
    wires = []
    for _ in range(replies):
        wires.append(robot.bridge.next_command()["result"])
        robot.bridge.mark_sent()
        robot.bridge.receive(request_wbc())
    return wires


def run(robot, value, replies=1):
    with ThreadPoolExecutor() as pool:
        output = pool.submit(robot.execute, value)
        wires = serve(robot, replies)
        return output.result(timeout=5), wires


class ArmsOnlyTests(unittest.TestCase):
    def test_binding_pins_the_full_body_usd_with_the_90d_limits(self):
        binding, crsb = json.loads(WBC_BINDING.read_text()), json.loads(CRSB_BINDING.read_text())
        self.assertEqual((binding["robot_config"], binding["robot_usd"]),
                         ("G2_crsB_90d_wbc.json", "robot/G2_crsB_90d/robot_full_body_collision.usda"))
        self.assertEqual({k: v for k, v in binding.items() if k not in ("robot_config", "robot_usd")},
                         {k: v for k, v in crsb.items() if k not in ("robot_config", "robot_usd")})

    def test_payload_with_chassis_states_passes_on_the_90d_wire(self):
        robot = backend(self, **WBC)
        observation = robot.observe()
        self.assertEqual(observation["robot_state"]["chassis"]["pose_xyyaw"], [0., 0., 0.])
        self.assertEqual([arm["gripper"]["q_rad"] for arm in observation["robot_state"]["arms"].values()],
                         [[-.785], [0.]])
        value = formal_payload(request_wbc(), ee_type="zhiyuan_gripper_ctek90d")
        self.assertEqual(value["states"]["chassis_states"], [0., 0., 0.])

    def test_wheels_stay_refused_without_chassis_control(self):
        robot = backend(self, **WBC, chunk_dispatch=True)
        receipt = robot.execute(action(hold(2, [.5, 0., 0.])))
        self.assertEqual((receipt["status"], receipt["reason"]), ("rejected", CHASSIS_UNAVAILABLE_REASON))
        self.assertEqual(robot.bridge.dispatches, 0)
        with self.assertRaisesRegex(ValueError, CHASSIS_UNAVAILABLE_REASON):
            preview(hold(2, [.5, 0., 0.]), robot.bridge.observation(), robot.kinematics)
        capabilities = robot.capabilities["body_control"]
        self.assertEqual((capabilities["chassis"], capabilities["chassis_unavailable_reason"]),
                         (False, CHASSIS_UNAVAILABLE_REASON))
        result, wires = run(robot, action(hold(3)))
        self.assertNotIn("wheels", wires[0])
        self.assertNotIn("chassis_hold_engaged", result)

    def test_wbc_config_builds_a_backend_on_the_wbc_binding(self):
        from test_robocoliseum_finemanip import _genie_root
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        package = _genie_root(root)
        cfg = package / "app/robot_cfg"
        (cfg / "G2_crsB_90d_wbc.json").write_text(json.dumps({"robot": {
            "urdf_name": "/G2_crsB_90D/G2_crsB_90D.urdf",
            "robot_usd": "robot/G2_crsB_90d/robot_full_body_collision.usda"}}))
        config = Config().with_overrides({"backend": {"root": str(root)}, "robocoliseum": {
            **WBC, "control_binding": str(WBC_BINDING), "gripper_center_offset_m": .185}})
        bridge = Bridge()
        robot = RobotBackend(config=config, run_dir=str(root / "run"), bridge=bridge,
                             observation_profile="rgbd_proprio_calibrated_v1")
        self.addCleanup(robot.close)
        bridge.connect()
        bridge.receive(request_wbc())
        capabilities = robot.start()
        self.assertEqual(capabilities["robot_variant"], "G2_crsB_90d_wbc")
        self.assertEqual(robot.kinematics.urdf_path, (cfg / "G2_crsB_90D/G2_crsB_90D.urdf").resolve())
        self.assertNotIn("base_note", robot.robot_information())
        # The finemanip binding names robot_fix.usda: refused for the wbc robot USD.
        config = Config().with_overrides({"backend": {"root": str(root)}, "robocoliseum": {
            **WBC, "control_binding": str(CRSB_BINDING)}})
        other = RobotBackend(config=config, run_dir=str(root / "run2"), bridge=Bridge())
        self.addCleanup(other.close)
        other.bridge.connect()
        other.bridge.receive(request_wbc())
        with self.assertRaisesRegex(ValueError, "g2_native_control_binding_variant_mismatch"):
            other.start()


class ConfigTests(unittest.TestCase):
    def test_defaults_are_off(self):
        rc = Config().robocoliseum
        self.assertEqual((rc.chassis_control, rc.chassis_engage_hold), (False, False))

    def test_chassis_switches_need_the_wbc_robot_and_chunk_dispatch(self):
        Config().with_overrides({"robocoliseum": CHASSIS})
        Config().with_overrides({"robocoliseum": {**WBC, "chassis_engage_hold": True}})
        for change, error in (({**WBC, "chassis_control": True}, "chassis_control_requires_chunk_dispatch"),
                              ({**CHASSIS, "native_robot_config": "G2_crsB_90d.json"},
                               "chassis_control_requires_g2_crsb_90d_wbc"),
                              ({"chunk_dispatch": True, "chassis_control": True},
                               "chassis_control_requires_g2_crsb_90d_wbc"),
                              ({"chassis_engage_hold": True}, "chassis_control_requires_g2_crsb_90d_wbc")):
            with self.subTest(change=change), self.assertRaisesRegex(ConfigError, error):
                Config().with_overrides({"robocoliseum": change})


class ChassisPlanTests(unittest.TestCase):
    def setUp(self):
        self.chassis = wbc.Chassis(Config().with_overrides({"robocoliseum": CHASSIS}).robocoliseum)

    def test_row_budget(self):
        self.assertEqual(self.chassis.required_rows([0., 0., 0.]), 1)
        # 1 m: 1/1.0 + 1.0/1.05 s (cruise) + 1 s margin = 2.952 s -> 89 rows.
        self.assertEqual(self.chassis.required_rows([1., 0., 0.]), math.ceil(30*(1 + 1/1.05 + 1)))
        # 0.2 m (no cruise): 2*sqrt(0.2/1.05) + 1 s.
        self.assertEqual(self.chassis.required_rows([0., .2, 0.]), math.ceil(30*(2*math.sqrt(.2/1.05) + 1)))
        turn = self.chassis.required_rows([0., 0., math.pi/2])
        # pi/2 > 1.57**2/3.3: cruise at 1.57 rad/s.
        self.assertEqual(turn, math.ceil(30*((math.pi/2)/1.57 + 1.57/3.3 + 1)))
        plan = self.chassis.plan([6., 0., 0.], 1)
        self.assertEqual((plan["admissible"], plan["rejection_reason"]), (False, "g2_base_move_delta_out_of_range"))
        plan = self.chassis.plan([4.5, 0., math.pi], 1)
        self.assertEqual((plan["admissible"], plan["rejection_reason"]), (False, "g2_base_move_exceeds_horizon"))

    def test_odometry_composes_commanded_moves(self):
        first = self.chassis.record([1., 0., math.pi/2], 90)
        self.assertEqual((first["base_epoch"], first["measured"]), (1, False))
        second = self.chassis.record([1., 0., 0.], 60)
        x, y, yaw = second["odometry"]["commanded_pose_xyyaw"]
        self.assertAlmostEqual(x, 1., places=5)
        self.assertAlmostEqual(y, 1., places=5)
        self.assertAlmostEqual(yaw, math.pi/2, places=5)
        self.assertEqual(second["odometry"]["source_kind"], "commanded_not_measured")
        # A point 2 m ahead before a 1 m forward move is 1 m ahead afterwards.
        change = wbc.frame_change([1., 0., 0.])
        self.assertEqual(change["translation_old_m"], [1., 0., 0.])
        self.chassis.mark_uncertain()
        self.assertEqual((self.chassis.epoch, self.chassis.odometry()["uncertain"]), (3, True))


class ChassisControlTests(unittest.TestCase):
    def test_preview_pads_to_the_move_and_repeats_the_final_delta(self):
        robot = backend(self, **CHASSIS)
        command = hold(2, [.5, 0., 0.])
        command["wheels"]["values"][0] = [.1, 0., 0.]
        result = preview(command, robot.bridge.observation(), robot.kinematics)
        needed = robot._chassis.required_rows([.5, 0., 0.])
        self.assertEqual((result["status"], result["native_rows"], result["base_move"]["required_rows"]),
                         ("admissible", needed, needed))
        self.assertEqual(result["base_move"]["padded_rows"], needed-2)
        self.assertEqual({tuple(row) for row in result["command"]["wheels"]["values"]}, {(.5, 0., 0.)})
        self.assertEqual(len(result["command"]["right_effector"]), needed)
        validate_joint_route(result["command"], robot.bridge.observation(), robot.kinematics)
        with self.assertRaisesRegex(ValueError, "g2_base_move_rows_below_required"):
            validate_joint_route(hold(2, [.5, 0., 0.]), robot.bridge.observation(), robot.kinematics)
        with self.assertRaisesRegex(ValueError, "g2_base_move_rows_must_repeat_the_final_delta"):
            validate_joint_route(command, robot.bridge.observation(), robot.kinematics)
        far = preview(hold(1, [4.5, 0., 3.]), robot.bridge.observation(), robot.kinematics)
        self.assertEqual((far["status"], far["rejection_reason"], far["command"]),
                         ("rejected", "g2_base_move_exceeds_horizon", None))

    def test_eef_targets_and_settling_are_refused_with_wheels(self):
        robot = backend(self, **CHASSIS)
        command = hold(1, [.2, 0., 0.])
        for side in ("left_arm", "right_arm"):
            command[side] = dict(kind="EEF_ABS", values=[[.4, 0., .8, 0., 0., 0., 1.]])
        with self.assertRaisesRegex(ValueError, "g2_base_move_with_eef_targets_requires_separate_action"):
            preview(command, robot.bridge.observation(), robot.kinematics)
        with self.assertRaisesRegex(ValueError, "g2_settling_with_relative_base_command_unavailable"):
            preview(hold(1, [.2, 0., 0.]), robot.bridge.observation(), robot.kinematics, {"max_settle_rows": 5})

    def test_base_move_is_one_chunk_with_odometry_in_the_receipt(self):
        robot = backend(self, **CHASSIS)
        rows = robot._chassis.required_rows([.3, .1, .2])
        receipt, wires = run(robot, action(hold(rows, [.3, .1, .2])))
        self.assertEqual(len(wires[0]["wheels"]["values"]), rows)
        self.assertEqual(wires[0]["wheels"]["kind"], "POSE_DELTA")
        self.assertEqual((receipt["status"], receipt["dispatches_used"]), ("completed", 1))
        self.assertEqual(receipt["base_move"]["base_epoch"], 1)
        self.assertEqual(receipt["base_move"]["commanded_delta_xyyaw"], [.3, .1, .2])
        self.assertEqual(robot.base_odometry()["base_moves"], 1)
        # A chunk without wheels leaves the servo target alone and does not change the base epoch.
        receipt, wires = run(robot, action(hold(3), "action-arms"))
        self.assertNotIn("wheels", wires[0])
        self.assertNotIn("base_move", receipt)
        self.assertEqual(robot.base_odometry()["base_epoch"], 1)
        capabilities = robot.capabilities["body_control"]
        self.assertEqual((capabilities["chassis"], capabilities["chassis_state_source"]), (True, "chunk_anchor_zero"))
        self.assertNotIn("chassis_unavailable_reason", capabilities)
        self.assertEqual(robot.robot_information()["body_control"]["base_odometry"]["base_epoch"], 1)

    def test_base_move_action_holds_arms_and_grippers(self):
        robot = backend(self, **CHASSIS)
        identity = dict(run_id="run", episode_id="episode", env_instance_id="env", env_generation=1)
        value = robot.compile_base_move(dict(observation_id="obs-test", forward_m=.5), identity)
        rows = robot._chassis.required_rows([.5, 0., 0.])
        self.assertEqual(value.pop("base_move_request"), dict(delta_xyyaw=[.5, 0., 0.], rows=rows, required_rows=rows))
        self.assertEqual((value["hold_native_steps"], len(value["command"]["left_arm"]["values"])), (rows, rows))
        self.assertEqual(value["command"]["left_effector"][0], [-.785])  # measured native 0 = open
        validate_action(value, chassis=True)
        with self.assertRaisesRegex(ValueError, CHASSIS_UNAVAILABLE_REASON):
            validate_action(value)
        for args, error in ((dict(observation_id="o"), "nonzero_delta"),
                            (dict(observation_id="o", forward_m=1., native_steps=5), "rows_below_required"),
                            (dict(observation_id="o", left_m=9.), "delta_out_of_range"),
                            (dict(observation_id="o", forward_m=1., extra=1), "invalid_g2_base_move_fields")):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, error):
                robot.compile_base_move(args, identity)
        off = backend(self, **WBC)
        with self.assertRaisesRegex(ValueError, "g2_chassis_control_off"):
            off.compile_base_move(dict(observation_id="o", forward_m=1.), identity)

    def test_core_action_check_follows_the_chassis_capability(self):
        from auriga.core.contracts import validate_action as validate_core
        robot = backend(self, **CHASSIS)
        identity = dict(run_id="run", episode_id="episode", env_instance_id="env", env_generation=1)
        value = robot.compile_base_move(dict(observation_id="obs-1", forward_m=.5), identity)
        value.pop("base_move_request")
        self.assertIs(validate_core(value, identity, "obs-1", robot.capabilities), value)
        capabilities = dict(robot.capabilities, body_control=dict(robot.capabilities["body_control"], chassis=False))
        with self.assertRaisesRegex(ValueError, CHASSIS_UNAVAILABLE_REASON):
            validate_core(value, identity, "obs-1", capabilities)

    def test_tool_texts(self):
        from auriga.runtime.actions.robocoliseum import definition
        on = Config().with_overrides({"robocoliseum": CHASSIS}).robocoliseum
        off = Config().with_overrides({"robocoliseum": {**WBC, "chunk_dispatch": True}}).robocoliseum
        self.assertEqual(definition(on)["inputSchema"]["properties"]["command"]["properties"]["wheels"]["description"],
                         CHASSIS_WHEELS_DESCRIPTION)
        self.assertEqual(definition(off), definition(Config().with_overrides({"robocoliseum": {
            "embodiment_profile": "g2_crsb_90d", "native_robot_config": "G2_crsB_90d.json",
            "chunk_dispatch": True}}).robocoliseum))
        tool = wbc.tool_definition(on)
        self.assertEqual(tool["name"], "robot_base_move")
        self.assertEqual(tool["inputSchema"]["required"], ["observation_id"])
        self.assertIn("one dispatch", wbc.instructions(on))
        self.assertIn("held in place", wbc.instructions(Config().with_overrides({"robocoliseum": {
            **CHASSIS, "chassis_engage_hold": True}}).robocoliseum))
        self.assertIn("unavailable", wbc.robot_note(off))
        self.assertIn("robot_base_move", wbc.robot_note(on))

    def test_registry_offers_robot_base_move_only_when_on(self):
        from types import SimpleNamespace
        from auriga.runtime.tools.builtins import create_registry
        on = Config().with_overrides({"backend": {"environment": "robocoliseum"}, "robocoliseum": CHASSIS})
        off = Config().with_overrides({"backend": {"environment": "robocoliseum"}, "robocoliseum": {
            **WBC, "chunk_dispatch": True}})
        names = {key: set(create_registry(runtime=SimpleNamespace(config=config))._specs)
                 for key, config in (("on", on), ("off", off))}
        self.assertIn("robot_base_move", names["on"])
        self.assertNotIn("robot_base_move", names["off"])
        self.assertEqual(names["on"] - names["off"], {"robot_base_move"})


class EngageHoldTests(unittest.TestCase):
    def test_first_actor_reply_engages_the_base_servo_once(self):
        robot = backend(self, **WBC, chunk_dispatch=True, chassis_engage_hold=True)
        receipt, wires = run(robot, action(hold(4)))
        self.assertEqual(wires[0]["wheels"], dict(kind="POSE_DELTA", values=[[0., 0., 0.]]*4))
        self.assertTrue(receipt["chassis_hold_engaged"])
        self.assertNotIn("wheels", receipt["planned_trace"]["command"])
        receipt, wires = run(robot, action(hold(2), "second"))
        self.assertNotIn("wheels", wires[0])
        self.assertNotIn("chassis_hold_engaged", receipt)

    def test_row_mode_engages_on_the_first_row(self):
        robot = backend(self, **WBC, chassis_engage_hold=True)
        receipt, wires = run(robot, action(hold(2)), replies=2)
        self.assertEqual(wires[0]["wheels"]["values"], [[0., 0., 0.]])
        self.assertNotIn("wheels", wires[1])

    def test_a_base_move_first_is_its_own_engagement(self):
        robot = backend(self, **CHASSIS, chassis_engage_hold=True)
        rows = robot._chassis.required_rows([.2, 0., 0.])
        receipt, wires = run(robot, action(hold(rows, [.2, 0., 0.])))
        self.assertEqual(wires[0]["wheels"]["values"][-1], [.2, 0., 0.])
        self.assertEqual(receipt["base_move"]["base_epoch"], 1)


# The motion switches of the p2val wbc runs: ik_seeds='multi' routes every preview through
# motion_extensions.plan and ik_jaw_symmetry through motion_report.jaw_symmetry.
LIVE_MOTION = dict(ik_seeds="multi", ik_alternatives=True, ik_jaw_symmetry="report",
                   ik_jaw_symmetry_after_preview=True, motion_risk_report=True)


class ActorEntryTests(unittest.TestCase):
    """registry -> Harness -> backend.preview_motion -> execute, as the live actor calls robot_base_move and
    robot_action (p2val-wbc-tissues-i0-rr: every wheels request failed g2_chassis_control_unverified)."""

    def harness(self, **rc):
        from auriga.core.storage.store import Store
        from auriga.runtime.harness import Harness
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = Config.from_dict({"backend": {"environment": "robocoliseum", "robot_model_id": "G2_omnipicker"},
            "features": {"observation_profile": "rgbd_proprio_calibrated_v1", "external_perception": False,
                         "object_table": False, "scene3d": False, "completion_guidance": "none",
                         "default_task_notes": False},
            "robocoliseum": rc})
        bridge = Bridge()
        robot = RobotBackend(config=config, run_dir=Path(directory.name)/"robot", bridge=bridge,
                             kinematics=Kinematics())
        bridge.connect()
        bridge.receive(request_wbc())
        store = Store(Path(directory.name)/"store",
                      dict(run_id="r", episode_id="ep", env_instance_id="env", env_generation=1))
        self.addCleanup(store.close)
        self.addCleanup(robot.close)
        harness = Harness(store, robot, config=config)
        robot.on_episode_end = harness._native_progress
        harness.start()
        return harness

    def call(self, harness, name, arguments, replies=1):
        # The fake native loop runs on a daemon thread: a call refused before dispatch raises here
        # instead of leaving the test waiting for a row that never comes.
        import threading
        wires = []

        def native():
            for _ in range(replies):
                wires.append(harness.robot.bridge.next_command()["result"])
                harness.robot.bridge.mark_sent()
                harness.robot.bridge.receive(request_wbc())
        threading.Thread(target=native, daemon=True).start()
        result = harness.invoke(name, arguments, {"tool_call_id": name}, role="actor")
        return result, wires

    def test_robot_base_move_dispatches_wheels_under_the_live_motion_switches(self):
        for motion in ({}, LIVE_MOTION):
            with self.subTest(motion=sorted(motion)):
                harness = self.harness(**CHASSIS, chassis_engage_hold=True, **motion)
                rows = harness.robot._chassis.required_rows([.5, 0., 0.])
                result, wires = self.call(harness, "robot_base_move",
                                          dict(observation_id=harness.latest["observation_id"], forward_m=.5))
                receipt = result.data["receipt"]
                self.assertEqual((result.kind, receipt["status"]), ("action", "completed"))
                self.assertEqual(receipt["base_move"]["commanded_delta_xyyaw"], [.5, 0., 0.])
                self.assertEqual(wires[0]["wheels"]["values"], [[.5, 0., 0.]]*rows)
                self.assertEqual(harness.robot.base_odometry()["base_moves"], 1)

    def test_robot_action_admits_wheels_under_the_live_motion_switches(self):
        harness = self.harness(**CHASSIS, **LIVE_MOTION)
        rows = harness.robot._chassis.required_rows([.2, 0., 0.])
        plan = harness.invoke("robot_action", dict(mode="preview", observation_id=harness.latest["observation_id"],
                                                   command=hold(1, [.2, 0., 0.])),
                              {"tool_call_id": "preview"}, role="actor").data
        self.assertEqual(plan["status"], "planned")
        result, wires = self.call(harness, "robot_action", dict(mode="execute", plan_id=plan["plan_id"]))
        self.assertEqual(result.data["receipt"]["status"], "completed")
        self.assertEqual(wires[0]["wheels"]["values"], [[.2, 0., 0.]]*rows)
        command = hold(1, [.2, 0., 0.])
        for side in ("left_arm", "right_arm"):
            command[side] = dict(kind="EEF_ABS", values=[[.4, 0., .8, 0., 0., 0., 1.]])
        with self.assertRaisesRegex(ValueError, "g2_base_move_with_eef_targets_requires_separate_action"):
            harness.invoke("robot_action", dict(mode="preview", observation_id=harness.latest["observation_id"],
                                                command=command), {"tool_call_id": "eef"}, role="actor")

    def test_wheels_stay_refused_without_chassis_control(self):
        harness = self.harness(**WBC, chunk_dispatch=True, **LIVE_MOTION)
        with self.assertRaisesRegex(ValueError, CHASSIS_UNAVAILABLE_REASON):
            harness.invoke("robot_action", dict(mode="preview", observation_id=harness.latest["observation_id"],
                                                command=hold(1, [.2, 0., 0.])), {"tool_call_id": "preview"}, role="actor")
        self.assertNotIn("robot_base_move", harness.tool_registry.names)


class NotesTests(unittest.TestCase):
    def test_family_notes_need_scope_all(self):
        off = Config().with_overrides({"robocoliseum": WBC}).robocoliseum
        on = Config().with_overrides({"robocoliseum": {**WBC, "s2_robot_notes_scope": "all"}}).robocoliseum
        for task in TASKS:
            name = "g2crsb90d_wbc_" + task
            self.assertIsNone(family_notes(name, "evaluator", off))
            self.assertIsNone(family_notes(name, "mechanism", off))
            evaluator = family_notes(name, "evaluator", on)
            self.assertIn("RobotNearObject passes once, at 5 consecutive evaluations", evaluator)
            self.assertIn("ChassisAtTarget", evaluator)
            mechanism = family_notes(name, "mechanism", on)
            self.assertTrue(mechanism.startswith(wbc.MECHANISM_HEADER), task)
            self.assertIn("base motion is unavailable", mechanism)
        chassis = Config().with_overrides({"robocoliseum": {**CHASSIS, "s2_robot_notes_scope": "all"}}).robocoliseum
        self.assertNotIn("unavailable", family_notes("g2crsb90d_wbc_open_the_door", "mechanism", chassis))
        self.assertIsNone(family_notes("g2crsb90d_wbc_unknown", "mechanism", on))
        self.assertIsNone(wbc.evaluator_notes("g2crsb90d_finemanip_insert_coin", on))

    def test_v4a_profile_drops_the_start_note(self):
        rc = Config().with_overrides({"robocoliseum": {**WBC, "s2_robot_notes_scope": "all", "w34_profile": "v4a",
                                                       "stage_budget": "checks"}}).robocoliseum
        text = wbc.evaluator_notes("g2crsb90d_wbc_open_the_door", rc)
        self.assertNotIn("When a stage starts", text)


def _genie36():
    root = os.environ.get("AURIGA_GENIE36_ROOT")
    if not root and os.environ.get("AURIGA_GENIE_ROOT"):
        root = str(Path(os.environ["AURIGA_GENIE_ROOT"]).parent / "genie_sim_v36")
    return Path(root) / "source/geniesim_benchmark/src/geniesim_benchmark" if root else None


@unittest.skipUnless(_genie36() is not None and _genie36().is_dir(), "set AURIGA_GENIE36_ROOT to a Genie Sim 3.6 checkout")
class Genie36SourceTests(unittest.TestCase):
    def test_note_anchors(self):
        for key, (_, sources) in wbc.WBC_NOTES.items():
            for path, first, last, anchor in sources:
                lines = (_genie36() / path).read_text().splitlines()[first-1:last]
                with self.subTest(key=key, path=path):
                    self.assertIn(anchor, "\n".join(lines))

    def test_every_wbc_entry_and_robot_config(self):
        package = _genie36()
        for task in TASKS:
            self.assertTrue((package / f"config/g2crsb90d_wbc_{task}.yaml").is_file(), task)
        config = json.loads((package / "app/robot_cfg/G2_crsB_90d_wbc.json").read_text())
        binding = json.loads(WBC_BINDING.read_text())
        self.assertEqual(config["robot"]["robot_usd"], binding["robot_usd"])
        self.assertEqual(config["robot"]["urdf_name"], json.loads(
            (package / "app/robot_cfg/G2_crsB_90d.json").read_text())["robot"]["urdf_name"])

    def test_wheels_wire_contract(self):
        policy = (_genie36() / "benchmark/policy/corobotpolicy.py").read_text()
        self.assertIn('chassis_vals = np.repeat(chassis_vals[-1:], chunk, axis=0)', policy)
        self.assertIn('if chassis_kind != "POSE_DELTA":', policy)
        env = (_genie36() / "benchmark/envs/pi_env.py").read_text()
        self.assertIn("[ax + ca * delta[0] - sa * delta[1], ay + sa * delta[0] + ca * delta[1], "
                      "_normalize_angle(ayaw + delta[2])]", env)
        self.assertIn("_MAX_LINEAR_SPEED = 1.0", env)


if __name__ == "__main__":
    unittest.main()
