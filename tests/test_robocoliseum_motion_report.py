"""Season II round 1 receipt/kinematics switches (robot/backends/robocoliseum/motion_report.py)."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import math
import os
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from auriga.core.config import Config, ConfigError
from auriga.robot.backends.robocoliseum import motion_extensions, motion_report
from auriga.robot.backends.robocoliseum.backend import RobotBackend
from auriga.robot.backends.robocoliseum.contract import FRAME, TCP
from auriga.robot.backends.robocoliseum.kinematics import ARM_JOINTS, BODY_JOINTS
from auriga.robot.backends.robocoliseum.protocol import Bridge
from auriga.robot.model.geometry import fk as geometry_fk
from test_robocoliseum_finemanip import CRSB, crsb_bridge, request90
from test_robocoliseum_protocol import request

NEW_KEYS = {"grasp_settle", "grasp_outcome", "motion_risk", "jaw_symmetry", "jaw_symmetry_target_command",
            "pinch_point", "jaw_axes", "contact_tracking"}
OPEN, CLOSED = -.785, 0.


def _joint(name, kind, parent, child, xyz=(0., 0., 0.), axis=(0., 0., 1.), rpy=(0., 0., 0.)):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    matrix[:3, 3] = xyz
    return dict(name=name, type=kind, parent=parent, child=child, T_parent_joint=matrix.tolist(), axis=list(axis))


def arm_model():
    """A small public robot tree: waist yaw at the base, two 7-joint planar arms whose flange z points up."""
    joints = [_joint(BODY_JOINTS[0], "revolute", "base_link", "body_link1", (0., 0., .5))]
    for name in BODY_JOINTS[1:]:
        joints.append(_joint(name, "revolute", "body_link1" if name == BODY_JOINTS[1] else "body_tail", "body_tail"
                             if name == BODY_JOINTS[1] else "body_tail_" + name, axis=(1., 0., 0.)))
    for side, y in (("left", .2), ("right", -.2)):
        parent = "body_link1"
        letter = side[0]
        joints.append(_joint(f"arm_{letter}_base_joint", "fixed", parent, f"arm_{letter}_base_link", (0., y, .3)))
        parent = f"arm_{letter}_base_link"
        for index, name in enumerate(ARM_JOINTS[side]):
            child = f"arm_{letter}_link{index+1}"
            joints.append(_joint(name, "revolute", parent, child, (.1 if index else 0., 0., 0.)))
            parent = child
        joints.append(_joint(f"arm_{letter}_end_joint", "fixed", parent, f"arm_{letter}_end_link"))
    return dict(robot_id="G2_omnipicker", frame_id=FRAME, base_link=FRAME, joints=joints)


class ModelKinematics:
    arm_limits = [(-4., 4.)]*14
    body_limits = [(-3., 3.)]*5
    head_limits = [(-3., 3.)]*3

    def robot_model(self):
        return arm_model()

    def solve(self, side, target, seed, iterations):
        return list(seed), list(target)


class YawKinematics(ModelKinematics):
    """q[:3] = flange position, q[3] = yaw nearest the seed's q[3]; exact FK."""

    def robot_model(self):
        return dict(robot_id="G2_omnipicker", frame_id=FRAME, base_link=FRAME, joints=[])

    def solve(self, side, target, seed, iterations):
        yaw = Rotation.from_quat(target[3:]).as_euler("zyx")[0]
        yaw += 2*math.pi*round((seed[3] - yaw)/(2*math.pi))
        return [*target[:3], yaw, 0., 0., 0.], list(target)


def make_backend(test, kinematics=None, payload=None, bridge=None, **rc):
    temporary = tempfile.TemporaryDirectory()
    test.addCleanup(temporary.cleanup)
    config = Config.from_dict({"robocoliseum": rc})
    bridge = bridge or Bridge()
    bridge.connect()
    bridge.receive(payload or request())
    robot = RobotBackend(config=config, run_dir=temporary.name, bridge=bridge,
                         kinematics=kinematics or ModelKinematics(), observation_profile="rgbd_proprio_calibrated_v1")
    test.addCleanup(robot.close)
    robot.start()
    return robot


def joint_command(left_rows, grips, right=None, waist=None, right_grip=OPEN):
    right = right or [[0.]*7]*len(left_rows)
    command = dict(left_arm=dict(kind="JOINT_ABS", values=[list(row) for row in left_rows]),
                   right_arm=dict(kind="JOINT_ABS", values=[list(row) for row in right]),
                   left_effector=[[value] for value in grips], right_effector=[[right_grip] for _ in grips])
    if waist is not None:
        command["waist"] = dict(kind="JOINT_ABS", values=[list(row) for row in waist])
    return command


def action_for(command, action_id="action-report", **extra):
    return dict(type="RoboColiseumAction", action_id=action_id, based_on_observation_id="obs-test", mode="absolute",
                frame_id=FRAME, tcp_config_id=TCP, command=command, timeout_s=2., **extra)


def serve(robot, replies, payload=None):
    for _ in range(replies):
        robot.bridge.next_command()
        robot.bridge.mark_sent()
        robot.bridge.receive(deepcopy(payload) if payload is not None else request())


def execute(robot, action, replies=1, payload=None):
    with ThreadPoolExecutor() as pool:
        output = pool.submit(robot.execute, action)
        serve(robot, replies, payload)
        return output.result(timeout=5)


class DefaultsTests(unittest.TestCase):
    def test_defaults_are_off_and_add_nothing(self):
        self.assertFalse(motion_report.Settings(Config().robocoliseum).active)
        self.assertFalse(motion_report.Settings(None).active)
        robot = make_backend(self, chunk_dispatch=True)
        command = joint_command([[0.]*7]*3, [OPEN, CLOSED, CLOSED])
        preview = robot.preview_motion(action_for(command))
        self.assertFalse(NEW_KEYS & set(preview))
        receipt = execute(robot, action_for(preview["command"]))
        self.assertFalse(NEW_KEYS & set(receipt))
        self.assertNotIn("pinch_point", robot.observe()["robot_state"]["arms"]["left"])
        self.assertFalse({"pinch_point", "jaw_axes"} & set(robot.robot_information()))

    def test_pinch_point_is_ctek_only_and_gap_band_is_ordered(self):
        with self.assertRaisesRegex(ConfigError, "pinch_point_is_g2_crsb_90d_only"):
            Config.from_dict({"robocoliseum": {"pinch_point": True}})
        Config.from_dict({"robocoliseum": {**CRSB, "pinch_point": True}})
        with self.assertRaisesRegex(ConfigError, "grasp_thin_gap_rad_below"):
            Config.from_dict({"robocoliseum": {"grasp_empty_gap_rad": .1, "grasp_thin_gap_rad": .05}})

    def test_eef_reference_schema_is_unchanged_without_pinch_point(self):
        rc = Config.from_dict({"robocoliseum": {"gripper_center_reference": True}}).robocoliseum
        props = motion_extensions.schema_properties(rc)
        self.assertEqual(props["eef_reference"]["enum"], ["flange", "gripper_center"])
        self.assertNotIn("pinch", props["eef_reference"]["description"])


class ForwardKinematicsTests(unittest.TestCase):
    def test_chain_matches_the_full_tree_fk(self):
        model = arm_model()
        chain = motion_report.ChainFK(model)
        self.assertTrue(chain.available)
        q = [.3, -.2, .5, .1, -.4, .2, .7]
        waist = [.25, 0., 0., 0., 0.]
        values = motion_report.joint_values("left", q, waist)
        names = [joint["name"] for joint in model["joints"] if joint["type"] != "fixed"]
        state = dict(joint_names=names, q_rad=[values.get(name, 0.) for name in names], source_kind="measurement")
        expected = geometry_fk(model, state)["arm_l_end_link"]
        np.testing.assert_allclose(chain.flange("left", values), expected, atol=1e-12)

    def test_models_without_the_arm_chain_are_unavailable(self):
        self.assertFalse(motion_report.ChainFK(dict(base_link=FRAME, joints=[])).available)
        self.assertFalse(motion_report.ChainFK(None).available)


class GraspSettleTests(unittest.TestCase):
    def test_close_on_a_stationary_row_is_held_inside_the_route(self):
        robot = make_backend(self, grasp_settle_rows=20)
        rows = [[0.]*7]*7 + [[.1] + [0.]*6]*3
        grips = [-.5, -.5] + [CLOSED]*8
        preview = robot.preview_motion(action_for(joint_command(rows, grips, right_grip=-.5)))
        compiled = preview["command"]
        self.assertEqual(preview["native_rows"], 25)
        self.assertEqual(len(compiled["left_arm"]["values"]), 25)
        self.assertEqual([row[0] for row in compiled["left_effector"][2:22]], [CLOSED]*20)
        self.assertEqual(compiled["left_arm"]["values"][21], [0.]*7)       # still standing at row 21
        self.assertEqual(compiled["left_arm"]["values"][22][0], .1)        # the lift starts after the hold
        self.assertEqual(preview["grasp_settle"]["inserted"], [dict(row=2, arms=["left"], held_rows=5, added_rows=15)])
        self.assertEqual(sum(row["native_rows"] for row in preview["rows"]), 25)

    def test_changes_during_motion_or_long_holds_add_nothing_and_horizon_caps(self):
        command = joint_command([[.0]*7, [.1] + [0.]*6], [-.5, CLOSED])
        result, report = motion_report.insert_settle_rows(command, [0.]*14, [-.5, OPEN], 60, 200)
        self.assertIs(result, command)
        self.assertEqual(report, [])
        command = joint_command([[0.]*7]*3, [CLOSED]*3)
        result, report = motion_report.insert_settle_rows(command, [0.]*14, [-.5, -.5], 60, 10)
        self.assertEqual(len(result["left_arm"]["values"]), 13)
        self.assertTrue(report[0]["truncated_by_horizon"])

    def test_chunk_dispatch_sends_the_held_close_in_one_reply(self):
        robot = make_backend(self, grasp_settle_rows=60, chunk_dispatch=True, grasp_outcome_receipts=True)
        preview = robot.preview_motion(action_for(joint_command([[0.]*7]*2, [CLOSED, CLOSED])))
        receipt = execute(robot, action_for(preview["command"]))
        self.assertEqual((receipt["completed_native_steps"], receipt["dispatches_used"]), (60, 1))
        left = receipt["grasp_outcome"]["arms"]["left"]
        # The fake jaw stays at -0.5: settled half a radian short of the close target.
        self.assertEqual((left["outcome"], left["label"], left["rows_at_command"]),
                         ("stalled_holding_at", "stalled_holding_at -0.500", 60))
        self.assertFalse(left["thin_object_ambiguous"])


class GraspOutcomeTests(unittest.TestCase):
    settings = motion_report.Settings(Config.from_dict({"robocoliseum": {"grasp_outcome_receipts": True}}).robocoliseum)

    def outcome(self, grips, measured, before=(-.785, -.785), executed=None, trace=None):
        latest = request()
        latest["params"]["states"]["gripper_states"] = [measured, -.785]
        command = joint_command([[0.]*7]*len(grips), grips)
        report = motion_report.grasp_outcomes(self.settings, command, executed or len(grips), list(before),
                                              latest["params"], trace)
        return None if report is None else report["arms"].get("left")

    def test_labels(self):
        self.assertEqual(self.outcome([CLOSED]*60, -.01)["outcome"], "closed_to_limit_empty")
        held = self.outcome([CLOSED]*60, -.15)
        self.assertEqual((held["label"], held["thin_object_ambiguous"]), ("stalled_holding_at -0.150", False))
        self.assertTrue(self.outcome([CLOSED]*60, -.05)["thin_object_ambiguous"])
        self.assertEqual(self.outcome([CLOSED]*20, -.3)["outcome"], "still_moving")
        self.assertEqual(self.outcome([CLOSED]*20, -.3, executed=80)["outcome"], "stalled_holding_at")  # settle rows
        self.assertEqual(self.outcome([OPEN]*60, -.76, before=(0., 0.))["outcome"], "opened")
        self.assertEqual(self.outcome([OPEN]*60, -.3, before=(0., 0.))["label"], "opening_blocked_at -0.300")
        self.assertEqual(self.outcome([OPEN]*10, -.3, before=(0., 0.))["outcome"], "still_moving")
        # An unchanged open command is not a grasp; an unchanged close is reported (held since earlier).
        self.assertIsNone(self.outcome([OPEN]*5, -.785))
        carried = self.outcome([CLOSED]*5, -.2, before=(0., 0.))
        self.assertEqual((carried["outcome"], carried["rows_at_command"]), ("stalled_holding_at", None))

    def test_consecutive_measurements_decide_motion(self):
        def sample(row, q):
            return dict(control_row=row, state=dict(arms=dict(left=dict(gripper=dict(q_rad=[q])))))
        moving = self.outcome([CLOSED]*80, -.2, trace=[sample(10, -.25), sample(11, -.2)])
        self.assertEqual(moving["outcome"], "still_moving")
        still = self.outcome([CLOSED]*5, -.2, trace=[sample(10, -.2001), sample(11, -.2)])
        self.assertEqual(still["outcome"], "stalled_holding_at")


class MotionRiskTests(unittest.TestCase):
    def settings(self, **rc):
        return motion_report.Settings(Config.from_dict({"robocoliseum": {"motion_risk_report": True, **rc}}).robocoliseum)

    def test_wrist_flip_near_the_target_height_and_while_closed_warns(self):
        settings, chain = self.settings(), motion_report.ChainFK(arm_model())
        rows = [[0.]*6 + [3.*k/20] for k in range(1, 21)]
        report = motion_report.route_risk(settings, chain, joint_command(rows, [CLOSED]*20), request()["params"])
        left = report["arms"]["left"]
        self.assertAlmostEqual(left["joint_travel_rad"], 3.)
        self.assertAlmostEqual(left["flange_rotation_deg"], math.degrees(3.), places=1)
        kinds = {(item["arm"], item["kind"]) for item in report["warnings"]}
        self.assertEqual(kinds, {("left", "large_motion_near_contact"), ("left", "large_motion_with_closed_gripper")})
        report = motion_report.route_risk(settings, chain, joint_command(rows[:5], [OPEN]*5), request()["params"])
        self.assertEqual(report["warnings"], [])  # 0.75 rad, 43 degrees

    def test_worked_height_reference_needs_a_real_descent(self):
        settings, chain = self.settings(), motion_report.ChainFK(arm_model())
        rows = [[0.]*6 + [2.] for _ in range(3)]
        report = motion_report.route_risk(settings, chain, joint_command(rows, [OPEN]*3), request()["params"],
                                          heights={"left": [1.0, .95]})
        self.assertEqual(list(report["arms"]["left"]["near_contact"]["reference_z_m"]), ["route_end"])
        report = motion_report.route_risk(settings, chain, joint_command(rows, [OPEN]*3), request()["params"],
                                          heights={"left": [1.3, .9]})
        self.assertIn("lowest_this_episode", report["arms"]["left"]["near_contact"]["reference_z_m"])

    def test_joint_target_reused_under_a_new_waist_is_flagged(self):
        settings, chain = self.settings(), motion_report.ChainFK(arm_model())
        q = [.2, .1, 0., 0., 0., 0., 0.]
        solved = [dict(side="left", q=list(q), waist=[0.]*5)]
        command = joint_command([q], [OPEN], waist=[[.3, 0., 0., 0., 0.]])
        report = motion_report.route_risk(settings, chain, command, request()["params"], solved=solved)
        [warning] = [item for item in report["warnings"] if item["kind"] == "stale_waist_joint_target"]
        self.assertGreater(warning["displacement_m"], .05)
        self.assertIn("predicted_final_gripper_center_m", report)
        same = joint_command([q], [OPEN], waist=[[0.]*5])
        self.assertFalse([item for item in motion_report.route_risk(settings, chain, same, request()["params"],
                          solved=solved)["warnings"] if item["kind"] == "stale_waist_joint_target"])

    def test_backend_remembers_eef_solutions_and_reports_in_previews_and_receipts(self):
        robot = make_backend(self, motion_risk_report=True)
        pose = [.4, .2, .7, 0., 0., 0., 1.]
        eef = dict(left_arm=dict(kind="EEF_ABS", values=[pose]), right_arm=dict(kind="EEF_ABS", values=[[.4, -.2, .8, 0, 0, 0, 1]]),
                   left_effector=[[OPEN]], right_effector=[[OPEN]])
        preview = robot.preview_motion(action_for(eef))
        self.assertEqual(preview["status"], "admissible")
        self.assertIn("motion_risk", preview)
        self.assertTrue(robot._solved_targets)
        receipt = execute(robot, action_for(preview["command"]))
        self.assertIn("motion_risk", receipt)


class ContactTrackingTests(unittest.TestCase):
    def test_flange_short_of_its_joint_target_is_blocked(self):
        robot = make_backend(self, blocked_contact_receipts=True, chunk_dispatch=True)
        q = [0., 0., 0., 0., 0., 0., .05]
        command = joint_command([q], [OPEN])
        chain = robot._fk()
        target = chain.flange("left", motion_report.joint_values("left", q, [0.]*5))
        stopped = request()
        poses = stopped["params"]["states"]["end_pose"]["base_link"]
        poses["left_arm"]["position"] = (target[:3, 3] + [0., 0., .08]).tolist()
        poses["right_arm"]["position"] = chain.flange("right", motion_report.joint_values("right", [0.]*7, [0.]*5))[:3, 3].tolist()
        receipt = execute(robot, action_for(command), payload=stopped)
        tracking = receipt["contact_tracking"]
        self.assertEqual(tracking["arms"]["left"]["label"], "blocked_by_contact_target_not_reached")
        self.assertAlmostEqual(tracking["arms"]["left"]["final_flange_residual_m"], .08, places=4)
        self.assertNotIn("right", tracking["arms"])  # the right arm did not move


class JawSymmetryTests(unittest.TestCase):
    YAW = 3.2 - math.pi  # 2.94 rad from the seed's 3.0; its jaw-equivalent (3.2) is 0.2 rad away

    def payload(self):
        payload = request()
        payload["params"]["states"]["arm_joint_states"] = [.4, .2, .8, 3., 0., 0., 0., .4, -.2, .8, 0., 0., 0., 0.]
        return payload

    def eef(self):
        quat = Rotation.from_euler("z", self.YAW).as_quat().tolist()
        return dict(left_arm=dict(kind="EEF_ABS", values=[[.4, .2, .7, *quat]]*2),
                    right_arm=dict(kind="EEF_ABS", values=[[.4, -.2, .8, 0., 0., 0., 1.]]*2),
                    left_effector=[[OPEN]]*2, right_effector=[[OPEN]]*2)

    def test_report_keeps_the_request_and_lists_both_candidates(self):
        robot = make_backend(self, YawKinematics(), self.payload(), ik_jaw_symmetry="report")
        preview = robot.preview_motion(action_for(self.eef()))
        [entry] = preview["jaw_symmetry"]["rows"]  # the idle right arm is not listed
        self.assertEqual((entry["arm"], entry["chosen"]), ("left", "requested"))
        self.assertAlmostEqual(entry["requested"]["max_joint_change_rad"], math.pi - .2, places=3)
        self.assertAlmostEqual(entry["flipped"]["max_joint_change_rad"], .2, places=3)
        self.assertTrue(entry["flipped"]["admissible"])
        self.assertNotIn("jaw_symmetry_target_command", preview)
        self.assertAlmostEqual(preview["command"]["left_arm"]["values"][-1][3], self.YAW, places=6)

    def test_nearest_executes_the_flipped_pose(self):
        robot = make_backend(self, YawKinematics(), self.payload(), ik_jaw_symmetry="nearest")
        preview = robot.preview_motion(action_for(self.eef()))
        self.assertEqual(preview["jaw_symmetry"]["flipped_rows"], 1)
        self.assertAlmostEqual(preview["command"]["left_arm"]["values"][-1][3], 3.2, places=6)
        target = preview["jaw_symmetry_target_command"]["left_arm"]["values"]
        self.assertEqual(target[0], target[1])
        self.assertAlmostEqual(abs((Rotation.from_quat(target[0][3:]).as_euler("zyx")[0] - 3.2 + math.pi)
                                   % (2*math.pi) - math.pi), 0., places=9)
        self.assertEqual(preview["jaw_symmetry_target_command"]["right_arm"]["values"], self.eef()["right_arm"]["values"])

    def test_runtime_binds_the_flipped_target_as_the_reviewed_target(self):
        from test_robocoliseum_motion_extensions import IntegrationCase
        harness = IntegrationCase.make_harness(self, YawKinematics(), self.payload(), ik_jaw_symmetry="nearest")
        quat = Rotation.from_euler("z", self.YAW).as_quat().tolist()
        data = IntegrationCase.invoke(harness, dict(observation_id=harness.latest["observation_id"], stages=[
            dict(kind="move", arm="left", position_m=[.4, .2, .7], quaternion_xyzw=quat)])).data
        self.assertEqual(data["status"], "planned")
        self.assertNotIn("jaw_symmetry_target_command", data["preview"])
        stored = harness.store.read_state("g2_plan", data["plan_id"])["actions"][0]
        yaw = Rotation.from_quat(stored["target_command"]["left_arm"]["values"][0][3:]).as_euler("zyx")[0]
        self.assertAlmostEqual(abs((yaw - 3.2 + math.pi) % (2*math.pi) - math.pi), 0., places=6)


class PinchPointAndJawAxisTests(unittest.TestCase):
    def backend(self, **rc):
        return make_backend(self, payload=request90(gripper=(0., -.91)), bridge=crsb_bridge(),
                            **CRSB, gripper_center_offset_m=.185, **rc)

    def test_observation_preview_receipt_and_information(self):
        robot = self.backend(pinch_point=True, jaw_axis_report=True, chunk_dispatch=True)
        arm = robot.observe()["robot_state"]["arms"]["left"]
        self.assertEqual(arm["pinch_point"]["position_m"], [.4, .2, round(.8 + .2095, 4)])
        preview = robot.preview_motion(action_for(joint_command([[0.]*7], [OPEN])))
        flange = robot._fk().flange("left", motion_report.joint_values("left", [0.]*7, [0.]*5))
        np.testing.assert_allclose(preview["pinch_point"]["arms"]["left"]["position_m"],
                                   flange[:3, 3] + flange[:3, 2]*.2095, atol=1e-4)
        np.testing.assert_allclose(preview["jaw_axes"]["arms"]["left"]["closing_axis_base"], flange[:3, 1], atol=1e-4)
        receipt = execute(robot, action_for(preview["command"]), payload=request90(gripper=(0., -.91)))
        self.assertEqual(receipt["jaw_axes"]["arms"]["right"]["closing_axis_base"], [0., 1., 0.])  # 90d: flange y
        self.assertEqual(receipt["pinch_point"]["arms"]["right"]["position_m"], [.4, -.2, round(.8 + .2095, 4)])
        information = robot.robot_information()
        self.assertEqual(information["pinch_point"]["offset_local_m"], [0., 0., .2095])
        self.assertEqual(information["jaw_axes"]["closing_axis_flange"], [0., 1., 0.])

    def test_omnipicker_jaw_closes_along_flange_x(self):
        robot = make_backend(self, jaw_axis_report=True)
        preview = robot.preview_motion(action_for(joint_command([[0.]*7], [OPEN])))
        flange = robot._fk().flange("left", motion_report.joint_values("left", [0.]*7, [0.]*5))
        np.testing.assert_allclose(preview["jaw_axes"]["arms"]["left"]["closing_axis_base"], flange[:3, 0], atol=1e-4)

    def test_pinch_point_eef_reference(self):
        rc = Config.from_dict({"robocoliseum": {**CRSB, "pinch_point": True}}).robocoliseum
        props = motion_extensions.schema_properties(rc)
        self.assertEqual(props["eef_reference"]["enum"], ["flange", "pinch_point"])
        stage = dict(kind="move", arm="left", position_m=[.4, .2, .5], quaternion_xyzw=[0., 0., 0., 1.])
        clean, extension = motion_extensions.prepare(rc, dict(stages=[stage], eef_reference="pinch_point"), "preview")
        self.assertEqual(extension["eef_reference"], dict(point="pinch_point", offset_local_m=[0., 0., .2095]))
        self.assertAlmostEqual(clean["stages"][0]["position_m"][2], .5 - .2095)
        with self.assertRaisesRegex(ValueError, "invalid_g2_eef_reference"):
            motion_extensions.prepare(rc, dict(stages=[stage], eef_reference="gripper_center"), "preview")


@unittest.skipUnless(os.environ.get("AURIGA_GENIE36_ROOT"), "set AURIGA_GENIE36_ROOT to a Genie Sim 3.6 checkout")
class Genie36GeometryTests(unittest.TestCase):
    def test_ctek_fingers_move_along_flange_y_and_the_pinch_point_is_beyond_the_centre(self):
        package = Path(os.environ["AURIGA_GENIE36_ROOT"]) / "source/geniesim_benchmark/src/geniesim_benchmark"
        urdf = package / "app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf"
        joints = {node.get("name"): node for node in ET.parse(urdf).getroot().findall("joint")}

        def origin(name):
            node = joints[name].find("origin")
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_euler("xyz", [float(x) for x in node.get("rpy", "0 0 0").split()]).as_matrix()
            matrix[:3, 3] = [float(x) for x in node.get("xyz", "0 0 0").split()]
            return matrix
        # end link -> gripper base -> outer finger joint -> support (finger pad) link, jaw open (q = 0).
        pads = [origin("idx51_ee_l_joint") @ origin(outer) @ origin(support)
                for outer, support in (("idx32_gripper_l_outer_joint1", "idx33_gripper_l_left_support_joint"),
                                       ("idx35_gripper_l_outer_joint2", "idx36_gripper_l_right_support_joint"))]
        gap = pads[0][:3, 3] - pads[1][:3, 3]
        self.assertAlmostEqual(abs(gap[1]), .141, places=3)       # open jaw: 0.141 m between the pads
        self.assertLess(abs(gap[0]) + abs(gap[2]), 1e-3)          # ... and only along flange y
        self.assertEqual(motion_report.JAW_AXIS_LOCAL["g2_crsb_90d"], (0., 1., 0.))
        self.assertGreater(Config().robocoliseum.pinch_point_offset_m, .185)


if __name__ == "__main__":
    unittest.main()


class PinchPointActorStateTests(unittest.TestCase):
    """Regression: r1 finemanip episodes died at harness start (non_actor_robot_state_field)."""

    def test_actor_projection_keeps_the_pinch_point(self):
        from types import SimpleNamespace
        from auriga.core.observation_policy import actor_robot_state
        from auriga.robot.backends.robocoliseum.motion_report import observation_pinch_point
        from test_robocoliseum_backend import CoRobotBackendTests
        case = CoRobotBackendTests("test_calibration_depth_alignment_and_gripper_units")
        case.setUp()
        self.addCleanup(case.doCleanups)
        robot_state = case.backend().observe()["robot_state"]
        observation_pinch_point(SimpleNamespace(pinch_offset_m=0.2095), robot_state)
        actor = actor_robot_state(robot_state, "rgbd_proprio_calibrated_v1")
        for side in ("left", "right"):
            self.assertEqual(actor["arms"][side]["pinch_point"]["offset_local_m"], [0., 0., 0.2095])
            self.assertEqual(len(actor["arms"][side]["pinch_point"]["position_m"]), 3)
        robot_state["arms"]["left"]["pinch_point"]["contact"] = True
        with self.assertRaisesRegex(ValueError, "non_actor_robot_state_field"):
            actor_robot_state(robot_state, "rgbd_proprio_calibrated_v1")
