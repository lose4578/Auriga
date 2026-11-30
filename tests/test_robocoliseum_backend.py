"""G2 observation, preview, measured residual and failure contract regressions."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from auriga.core.config import Config
from auriga.core.presentation.feedback_delivery import execution_unconfirmed
from auriga.robot.backends.robocoliseum.backend import RobotBackend
from auriga.robot.backends.robocoliseum.contract import FRAME, TCP, validate_action, validate_command
from auriga.robot.backends.robocoliseum.kinematics import VendorKinematics, flange_target, frame_transform, preview, validate_joint_route
from auriga.robot.backends.robocoliseum.protocol import Bridge
from test_robocoliseum_protocol import command, request


class Kinematics:
    arm_limits = [(-2., 2.)]*14
    body_limits = [(-3., 3.)]*5
    head_limits = [(-3., 3.)]*3
    calls = 0
    unreachable = False

    def robot_model(self):
        return dict(robot_id="G2_omnipicker", frame_id=FRAME, base_link=FRAME, joints=[])

    def solve(self, side, target, seed, iterations):
        self.calls += 1
        achieved = list(target)
        if self.unreachable:
            achieved[0] += 1
        return list(seed), achieved


class CoRobotBackendTests(unittest.TestCase):
    def backend(self, incoming=None):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        bridge = Bridge()
        bridge.connect()
        bridge.receive(incoming or request())
        backend = RobotBackend(config=Config(), run_dir=temporary.name, bridge=bridge,
                               kinematics=Kinematics(), observation_profile="rgbd_proprio_calibrated_v1")
        self.addCleanup(backend.close)
        backend.start()
        return backend

    def action(self, count=1):
        return dict(type="RoboColiseumAction", action_id="action-test", based_on_observation_id="obs-test",
                    mode="absolute", frame_id=FRAME, tcp_config_id=TCP, command=command(count), timeout_s=2.)

    def run_action(self, backend, action, *, actual=None, terminal=False, callback=None):
        with ThreadPoolExecutor() as pool:
            output = pool.submit(backend.execute, action, callback)
            wire = backend.bridge.next_command()
            backend.bridge.mark_sent()
            incoming = request(done=terminal)
            if actual is not None:
                incoming["params"]["states"]["arm_joint_states"] = list(actual)
            backend.bridge.receive(incoming)
            return output.result(timeout=2), wire

    def test_calibration_depth_alignment_and_gripper_units(self):
        backend = self.backend()
        observation = backend.observe()
        self.assertIsNone(observation["sim_step"])
        self.assertEqual(observation["capture_id"], observation["robot_state"]["capture_id"])
        self.assertEqual(observation["robot_state"]["arms"]["left"]["gripper"]["q_rad"], [-.5])
        self.assertNotIn("position_m", observation["robot_state"]["arms"]["left"]["gripper"])
        for camera in observation["cameras"]:
            self.assertTrue(camera["depth_available"])
            self.assertTrue(Path(camera["depth_path"]).is_file())
            self.assertEqual(camera["capture_id"], observation["camera_pose_sample"]["capture_id"])

    def test_camera_quality_degrades_without_fabricated_calibration_or_depth(self):
        backend = self.backend(request(calibrated=False))
        observation = backend.observe()
        self.assertEqual(observation["observation_profile"], "rgbd_proprio_calibrated_v1")
        for camera in observation["cameras"]:
            self.assertFalse(camera["depth_available"])
            self.assertNotIn("depth_path", camera)
            self.assertNotIn("K", observation["camera_calibration"]["cameras"][camera["camera_id"]])

    def test_chassis_zero_is_a_command_reference_not_measured_odometry(self):
        incoming = request()
        incoming['params']['states']['chassis_states'] = [0.,0.,0.]
        backend = self.backend(incoming)
        chassis = backend.observe()['robot_state']['chassis']
        self.assertEqual(chassis['source_kind'],'command_reference')
        self.assertEqual(chassis['reference_frame'],'native_chunk_start')
        self.assertFalse(chassis['measured_odometry_available'])
        self.assertFalse(backend.capabilities['body_control']['chassis_odometry_available'])
        self.assertFalse(backend.capabilities['body_control']['chassis'])
        self.assertEqual(backend.capabilities['body_control']['chassis_unavailable_reason'], 'g2_chassis_control_unverified')

    def run_state_sequence(self, backend, action, states, *, terminal=False):
        wires=[]
        with ThreadPoolExecutor() as pool:
            future=pool.submit(backend.execute,action)
            for index,state in enumerate(states):
                wire=backend.bridge.next_command()['result']
                wires.append(wire)
                backend.bridge.mark_sent()
                incoming=request(done=terminal and index==len(states)-1)
                incoming['params']['states'].update(state)
                backend.bridge.receive(incoming)
            receipt=future.result(timeout=2)
        self.assertIsNone(backend.bridge._pending)
        return receipt,wires

    def test_explicit_gripper_settling_confirms_arrival_and_counts_extra_rows(self):
        backend=self.backend()
        action=self.action()
        for side in ('left','right'):
            action['command'][side+'_effector']=[[0.]]
        action.update(gripper_tolerance_rad=.05,max_settle_rows=4)
        receipt,wires=self.run_state_sequence(backend,action,[
            {'gripper_states':[-.1,-.12]},{'gripper_states':[-.06,-.07]},
            {'gripper_states':[-.04,-.045]}])
        self.assertEqual(receipt['status'],'completed')
        self.assertEqual(receipt['executed_control_steps'],3)
        self.assertEqual(receipt['settling']['executed_native_rows'],2)
        self.assertEqual([row['phase'] for row in receipt['dispatched_trace']],
                         ['requested_route','settling','settling'])
        self.assertTrue(all(wire==wires[0] for wire in wires))
        self.assertAlmostEqual(receipt['endpoint_residuals']['right']['gripper_error_rad'],-.045)

    def test_settle_budget_exhaustion_keeps_measured_gripper_failure(self):
        backend=self.backend()
        action=self.action()
        action.update(gripper_tolerance_rad=.05,max_settle_rows=1)
        receipt,_=self.run_state_sequence(backend,action,[{'gripper_states':[-.1,-.1]}]*2)
        self.assertEqual(receipt['status'],'partial')
        self.assertEqual(receipt['reason'],'gripper_tracking_error')
        self.assertEqual(receipt['executed_control_steps'],2)
        self.assertEqual(receipt['settling']['executed_native_rows'],1)
        self.assertAlmostEqual(receipt['endpoint_residuals']['left']['gripper_error_rad'],.4)

    def test_default_gripper_call_does_not_add_implicit_rows(self):
        backend=self.backend()
        receipt,wires=self.run_state_sequence(backend,self.action(),[{'gripper_states':[-.1,-.1]}])
        self.assertEqual(len(wires),1)
        self.assertEqual(receipt['settling']['executed_native_rows'],0)
        self.assertIsNone(receipt['settling']['gripper_tolerance_rad'])
        self.assertAlmostEqual(receipt['endpoint_residuals']['left']['gripper_error_rad'],.4)

    def test_settle_options_reject_nonfinite_boolean_and_negative_values(self):
        backend=self.backend()
        for field,value in (('gripper_tolerance_rad',True),('gripper_tolerance_rad',0),
                ('gripper_tolerance_rad',float('inf')),('max_settle_rows',True),
                ('max_settle_rows',-1),('max_settle_rows',256),('max_settle_rows',1.5)):
            with self.subTest(field=field,value=value),self.assertRaises(ValueError):
                backend.preview_motion(dict(self.action(),**{field:value}))

    def test_native_terminal_during_settling_stops_without_another_row(self):
        backend=self.backend()
        action=self.action()
        action.update(gripper_tolerance_rad=.05,max_settle_rows=9)
        receipt,_=self.run_state_sequence(backend,action,[{'gripper_states':[-.1,-.1]}]*2,terminal=True)
        self.assertEqual(receipt['status'],'partial')
        self.assertEqual(receipt['executed_control_steps'],2)
        self.assertTrue(receipt['episode_terminal']['ended'])

    def test_settling_does_not_skip_later_requested_gripper_targets(self):
        backend=self.backend()
        action=self.action(2)
        action.update(gripper_tolerance_rad=.05,max_settle_rows=4)
        for side in ('left','right'):
            action['command'][side+'_effector']=[[0.],[-.5]]
        receipt,wires=self.run_state_sequence(backend,action,[
            {'gripper_states':[0.,0.]},{'gripper_states':[-.5,-.5]}])
        self.assertEqual(receipt['status'],'completed')
        self.assertEqual(len(wires),2)
        self.assertEqual(receipt['settling']['executed_native_rows'],0)

    def test_final_waist_target_settles_with_existing_joint_tolerance(self):
        backend=self.backend()
        action=self.action()
        action.update(max_settle_rows=3)
        action['command']['waist']=dict(kind='JOINT_ABS',values=[[0.,0.,0.,0.,.04]])
        receipt,wires=self.run_state_sequence(backend,action,[
            {'waist_joint_states':[0.,0.,0.,0.,.005]},
            {'waist_joint_states':[0.,0.,0.,0.,.03]}])
        self.assertEqual(receipt['status'],'completed')
        self.assertEqual(receipt['settling']['executed_native_rows'],1)
        self.assertAlmostEqual(receipt['joint_residuals']['waist'],.01)
        self.assertAlmostEqual(receipt['endpoint_residuals']['waist']['max_joint_error_rad'],.01)
        self.assertEqual(wires[0]['waist'],wires[1]['waist'])

    def test_settling_does_not_override_intermediate_joint_failure(self):
        backend=self.backend()
        action=self.action(2)
        action.update(max_settle_rows=3)
        receipt,_=self.run_state_sequence(backend,action,[{'arm_joint_states':[.1]*14}])
        self.assertEqual(receipt['reason'],'joint_tracking_error')
        self.assertEqual(receipt['completed_native_steps'],1)
        self.assertEqual(receipt['settling']['executed_native_rows'],0)

    def test_settling_admission_counts_full_allowance_and_rejects_relative_base(self):
        backend=self.backend()
        action=self.action(255)
        action.update(max_settle_rows=2)
        preview=backend.preview_motion(action)
        self.assertEqual(preview['status'],'rejected')
        self.assertEqual(preview['max_native_rows'],257)
        self.assertEqual(backend.execute(action)['status'],'rejected')
        incoming=request()
        incoming['params']['states']['chassis_states']=[0.,0.,0.]
        backend=self.backend(incoming)
        action=self.action()
        action.update(max_settle_rows=2)
        action['command']['wheels']=dict(kind='POSE_DELTA',values=[[.01,0.,0.]])
        with self.assertRaisesRegex(ValueError,'chassis_control_unverified'):
            backend.preview_motion(action)
        self.assertEqual(backend.execute(action)['status'],'rejected')
        self.assertIsNone(backend.bridge._pending)

    def test_formal_pour_wheels_request_is_rejected_before_any_dispatch(self):
        incoming = request()
        incoming['params']['states']['chassis_states'] = [0., 0., 0.]
        backend = self.backend(incoming)
        action = self.action()
        # Actual failed formal pour shape: a relative base move accompanying
        # unchanged arm targets; the reference zeros do not authorize wheels.
        action['command']['wheels'] = dict(kind='POSE_DELTA', values=[[.1, -.08, 0.]])
        self.assertEqual(validate_command(action['command'])['wheels']['values'], [[.1, -.08, 0.]])
        with self.assertRaisesRegex(ValueError, 'g2_chassis_control_unverified'):
            validate_action(action)
        with self.assertRaisesRegex(ValueError, 'g2_chassis_control_unverified'):
            validate_joint_route(action['command'], backend.bridge.observation(), backend.kinematics)
        # Even a caller-mutated display capability must not enable a native
        # controller for which the binding has no affirmative evidence.
        backend.capabilities['body_control']['chassis'] = True
        with patch.object(backend.bridge, 'step', side_effect=AssertionError('must not dispatch')) as step:
            with self.assertRaisesRegex(ValueError, 'g2_chassis_control_unverified'):
                backend.preview_motion(action)
            receipt = backend.execute(action)
            step.assert_not_called()
        self.assertEqual(receipt['status'], 'rejected')
        self.assertEqual(receipt['executed_steps'], 0)
        self.assertFalse(receipt['physics_advanced'])
        self.assertEqual(backend.bridge.confirmed_rows, 0)
        self.assertIsNone(backend.bridge._pending)

    def test_video_export_is_unavailable_without_model_motion_or_native_access(self):
        backend = self.backend()
        before = backend.bridge.observation()
        with patch.object(backend.bridge, 'step', side_effect=AssertionError('must not dispatch')), \
                patch.object(backend.bridge, 'observation', side_effect=AssertionError('must not capture')):
            result = backend.save_video()
        self.assertEqual(result['status'], 'unavailable')
        self.assertEqual(result['reason'], 'native_runner_owned')
        self.assertEqual(result['recording_owner'], 'native_case_runner')
        self.assertEqual(result['videos'], [])
        self.assertFalse(result['export_requested'])
        self.assertEqual(before, backend.bridge.observation())
        self.assertFalse(backend.capabilities['observer_video'])

    def test_mismatched_snapshot_disables_geometry(self):
        incoming = request()
        incoming["params"]["images"]["hand_left_depth"]["snapshot_id"] = "other"
        observation = self.backend(incoming).observe()
        wrist = next(c for c in observation["cameras"] if c["camera_id"] == "hand_left")
        self.assertFalse(wrist["depth_available"])
        self.assertEqual(wrist["depth_unavailable_reason"], "formal_rgb_depth_snapshot_mismatch")

    def test_preview_checks_limits_and_does_not_dispatch(self):
        backend = self.backend()
        action = self.action()
        action["command"]["left_arm"]["values"][0][0] = .3
        result = backend.preview_motion(action)
        self.assertEqual(result["status"], "admissible")
        self.assertEqual(result["native_rows"], 2)
        self.assertEqual(backend.bridge.confirmed_rows, 0)
        self.assertIsNone(backend.bridge._pending)
        action["command"]["left_arm"]["values"][0][0] = 3.
        self.assertEqual(backend.preview_motion(action)["status"], "rejected")

    def test_cached_route_executes_once_without_resolving_ik(self):
        backend = self.backend()
        receipt, wire = self.run_action(backend, self.action())
        self.assertEqual(receipt["status"], "completed")
        self.assertEqual(receipt["executed_steps"], 1)
        self.assertEqual(backend.kinematics.calls, 0)
        self.assertEqual(len(wire["result"]["left_arm"]["values"]), 1)
        self.assertIsNone(receipt["physics_steps"])

    def test_measured_miss_stops_following_rows(self):
        backend = self.backend()
        receipt, _ = self.run_action(backend, self.action(count=2), actual=[.1]*14)
        self.assertEqual(receipt["status"], "partial")
        self.assertEqual(receipt["reason"], "joint_tracking_error")
        self.assertEqual(receipt["completed_native_steps"], 1)
        self.assertIsNone(backend.bridge._pending)

    def test_presentation_error_preserves_confirmed_execution(self):
        backend = self.backend()
        def fail_on_frame(progress):
            if "observation" in progress:
                raise RuntimeError("display failed")
        receipt, _ = self.run_action(backend, self.action(), callback=fail_on_frame)
        self.assertEqual(receipt["status"], "completed")
        self.assertEqual(receipt["completed_native_steps"], 1)
        self.assertFalse(receipt["delivery_error"]["action_replay_permitted"])

    def test_terminal_before_end_of_chunk_preserves_partial_count(self):
        backend = self.backend()
        receipt, _ = self.run_action(backend, self.action(count=2), terminal=True)
        self.assertEqual(receipt["status"], "partial")
        self.assertEqual(receipt["executed_steps"], 1)
        self.assertTrue(receipt["episode_terminal"]["ended"])

    def test_ik_rejects_unreachable_without_native_actions(self):
        backend = self.backend()
        backend.kinematics.unreachable = True
        action = self.action()
        for side in ("left", "right"):
            pose = backend.bridge.observation()["states"]["end_pose"][FRAME][side+"_arm"]
            action["command"][side+"_arm"] = dict(kind="EEF_ABS", base_link=FRAME,
                                                  values=[pose["position"]+pose["orientation"]])
        receipt = backend.execute(action)
        self.assertEqual(receipt["status"], "rejected")
        self.assertFalse(receipt["physics_advanced"])
        self.assertEqual(backend.bridge.confirmed_rows, 0)

    def test_dual_arm_frame_disagreement_refuses_ik(self):
        backend = self.backend()
        payload = backend.bridge.observation()
        payload["states"]["end_pose"]["arm_base_link"]["right_arm"]["position"][0] += .01
        with self.assertRaisesRegex(ValueError, "disagreement"):
            frame_transform(payload)

    def test_wait_compilation_retains_last_gripper_command(self):
        backend = self.backend()
        backend._last_grippers = [0., -.785]
        action = backend.compile_action("wait", dict(native_steps=3, observation_id="obs-1"), {}, backend.capabilities)
        self.assertEqual(action["command"]["left_effector"], [[0.]]*3)
        self.assertEqual(action["command"]["right_effector"], [[-.785]]*3)
        self.assertEqual(action["hold_native_steps"], 3)

    def test_explicit_contact_offset_rotates_in_flange_axes(self):
        import math
        got = flange_target([1., 2., 3.], [0., math.sin(math.pi/4), 0., math.cos(math.pi/4)], [0., 0., .15])
        self.assertAlmostEqual(got[0], .85)
        self.assertAlmostEqual(got[1], 2.)
        self.assertAlmostEqual(got[2], 3.)
        with self.assertRaises(TypeError):
            flange_target([1., 2., 3.], [0., 0., 0., 1.])

    def test_body_joint_interpolation_respects_public_step_bound(self):
        backend = self.backend()
        action = self.action()
        action["command"]["waist"] = dict(kind="JOINT_ABS", values=[[0., 0., 0., 0., .3]])
        result = backend.preview_motion(action)
        self.assertEqual(result["native_rows"], 2)
        self.assertEqual(result["command"]["waist"]["values"], [[0., 0., 0., 0., .15], [0., 0., 0., 0., .3]])

    def test_native_control_binding_accepts_real_initial_waist_without_clipping(self):
        source=Path(__file__).resolve().parents[1]/'third_party/robocoliseum'
        for variant in ('G2_omnipicker','G2_omnipicker_scoop'):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                binding=json.loads((source/('native-control-'+variant+'.json')).read_text())
                # The vendor arm solver's whole-body limits have the opposite
                # first-two waist ranges. They must never validate native q.
                sdk=root/'sdk';sdk.mkdir()
                (sdk/'G2_NO_GRIPPER.urdf').write_text('<robot name="IK-only"/>')
                (sdk/'g2_solver.yaml').write_text('{}')
                native=root/'native.urdf'
                tree=ET.Element('robot',name='native')
                for joint in binding['joints']:
                    node=ET.SubElement(tree,'joint',name=joint['name'],type='revolute')
                    ET.SubElement(node,'parent',link='base_link')
                    ET.SubElement(node,'child',link=joint['name']+'_link')
                    ET.SubElement(node,'origin',xyz='0 0 0',rpy='0 0 0')
                    ET.SubElement(node,'axis',xyz='0 0 1')
                    ET.SubElement(node,'limit',lower='-9',upper='9')
                native.write_text(ET.tostring(tree,encoding='unicode'))
                kin=VendorKinematics(sdk,control_binding=source/('native-control-'+variant+'.json'),
                    native_robot_config=variant+'.json',native_robot_usd=binding['robot_usd'],native_urdf=native)
                self.assertEqual(kin.control_binding['robot_variant'],variant)
                self.assertNotIn('robot_config',kin.control_binding)
                self.assertNotIn('robot_usd',kin.control_binding)
                initial=[-.8342216610908508,1.2172036170959473,.10025083273649216,
                         3.0726271527115046e-10,-1.4778216428368296e-9]
                incoming=request()
                incoming['params']['states']['waist_joint_states']=initial
                payload=self.backend(incoming).bridge.observation()
                target=command()
                target['waist']=dict(kind='JOINT_ABS',values=[initial[:4]+[initial[4]+.04]])
                plan=preview(target,payload,kin)
                self.assertEqual(plan['status'],'admissible')
                self.assertEqual(plan['command']['waist']['values'][0][:4],initial[:4])
                self.assertLess(kin.body_limits[0][0],initial[0])
                self.assertGreater(kin.body_limits[1][1],initial[1])
                # Native head yaw is ±1.57, even though the reference URDF
                # declares a wider range. USD limits govern admission.
                target['head']=dict(kind='JOINT_ABS',values=[[2.,0.,0.]])
                with self.assertRaisesRegex(ValueError,'head_target_out_of_limits'):
                    preview(target,payload,kin)
                with self.assertRaisesRegex(ValueError,'variant_mismatch'):
                    VendorKinematics(sdk,control_binding=source/('native-control-'+variant+'.json'),
                        native_robot_config='different.json',native_robot_usd=binding['robot_usd'],native_urdf=native)

    def test_formal_distortion_is_preserved(self):
        incoming = request()
        incoming["params"]["images"]["head"]["calibration"].update(model="opencv_pinhole", distortion=[.1, -.2, .01, 0., .03])
        result = self.backend(incoming).observe()
        self.assertEqual(result["camera_calibration"]["cameras"]["head"]["distortion"]["coefficients"], [.1, -.2, .01, 0., .03])

    def test_cancel_does_not_invent_a_native_stop_acknowledgement(self):
        backend = self.backend()
        stop = threading.Event()
        stop.set()
        receipt = backend.execute(self.action(), cancel_flag=stop)
        self.assertEqual(receipt["status"], "stopped")
        self.assertEqual(receipt["completed_native_steps"], 0)
        self.assertIsNone(receipt["stop_confirmed"])
        self.assertFalse(receipt["stop_confirmation"]["confirmed"])
        self.assertIsNone(backend.bridge._pending)


class TerminalHoldBackendTests(unittest.TestCase):
    """Finalization holds after the policy stopped issuing actions."""

    def backend(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        bridge = Bridge()
        bridge.connect()
        bridge.receive(request())
        backend = RobotBackend(config=Config(), run_dir=temporary.name, bridge=bridge,
                               kinematics=Kinematics(), observation_profile="rgbd_proprio_calibrated_v1")
        self.addCleanup(backend.close)
        backend.start()
        return backend

    @staticmethod
    def native(bridge, rows, arm=.4):
        """Fake native loop: consume ``rows`` hold replies, then send episode_done."""
        wires = []
        for index in range(rows + 1):
            wires.append(bridge.next_command()["result"])
            bridge.mark_sent()
            incoming = request(done=index == rows)
            incoming["params"]["states"]["arm_joint_states"] = [arm]*14
            bridge.receive(incoming)
        return wires

    def test_unknown_action_holds_last_dispatched_targets_until_native_terminal(self):
        backend = self.backend()
        ended = []
        backend.on_episode_end = ended.append
        action = dict(type="RoboColiseumAction", action_id="action-hold", based_on_observation_id="obs-test",
                      mode="absolute", frame_id=FRAME, tcp_config_id=TCP, command=command(), timeout_s=.3)
        action["command"]["left_arm"]["values"] = [[.05]*7]
        action["command"]["right_effector"] = [[-.2]]
        with ThreadPoolExecutor() as pool:
            output = pool.submit(backend.execute, action)
            backend.bridge.next_command()
            backend.bridge.mark_sent()
            self.assertEqual(output.result(timeout=2)["status"], "unknown")
            late = request()
            late["params"]["states"]["arm_joint_states"] = [.3]*14
            self.assertTrue(backend.bridge.receive(late))
            self.assertTrue(backend.can_hold_until_native_terminal())
            hold = pool.submit(backend.hold_until_native_terminal, lambda: False, 5)
            wires = self.native(backend.bridge, 3)
            result = hold.result(timeout=2)
        self.assertEqual({key: result[key] for key in ("status", "hold_rows", "late_acknowledged_rows", "native_terminal", "max_rows",
                                                       "hold_need_depth")},
                         dict(status="completed", hold_rows=4, late_acknowledged_rows=1, native_terminal=True, max_rows=20000,
                              hold_need_depth=True))
        self.assertLessEqual(result["hold_depth_replies"], result["hold_rows"])
        self.assertTrue(result["started_wall"] and result["ended_wall"])
        for wire in wires[:-1]:
            self.assertEqual((wire["left_arm"]["values"], wire["right_arm"]["values"]), ([[.05]*7], [[0.]*7]))
            self.assertEqual((wire["left_effector"], wire["right_effector"]), ([[-.5]], [[-.2]]))
            self.assertNotIn("waist", wire)
            self.assertNotIn("head", wire)
        self.assertEqual(len(ended), 1)
        self.assertEqual(ended[0]["native_action_count"], 5)
        # The actor-visible frame is the pre-failure one.
        self.assertEqual(backend.bridge.observation()["states"]["arm_joint_states"], [0.]*14)

    def test_healthy_stop_without_motion_holds_measured_state(self):
        backend = self.backend()
        with ThreadPoolExecutor() as pool:
            hold = pool.submit(backend.hold_until_native_terminal, lambda: False, 5, max_rows=10)
            wires = self.native(backend.bridge, 1)
            result = hold.result(timeout=2)
        self.assertEqual((result["status"], result["hold_rows"], result["late_acknowledged_rows"]), ("completed", 2, 0))
        self.assertEqual(wires[0]["left_arm"]["values"], [[0.]*7])
        self.assertEqual(wires[0]["left_effector"], [[-.5]])

    def test_hold_is_skipped_while_motion_owns_the_operation_lock(self):
        backend = self.backend()
        owned, release = threading.Event(), threading.Event()
        def motion():
            with backend.operation_lock:
                owned.set()
                release.wait(5)
        thread = threading.Thread(target=motion)
        thread.start()
        try:
            owned.wait(2)
            result = backend.hold_until_native_terminal(lambda: False, 5, lock_timeout_s=.1)
        finally:
            release.set()
            thread.join()
        self.assertEqual((result["status"], result["reason"], result["hold_rows"]), ("skipped", "active_motion", 0))
        self.assertIsNone(backend.bridge.hold_status)

    def test_shutdown_signal_and_idle_timeout_end_the_hold(self):
        backend = self.backend()
        self.assertEqual(backend.hold_until_native_terminal(lambda: True, 5)["status"], "aborted_signal")
        backend = self.backend()
        result = backend.hold_until_native_terminal(lambda: False, .2)
        self.assertEqual((result["status"], result["native_terminal"]), ("idle_timeout", False))
        self.assertEqual(backend.bridge.hold_status, "idle_timeout")

    def test_fatal_transport_failure_cannot_hold(self):
        backend = self.backend()
        backend.bridge.disconnect()
        self.assertFalse(backend.can_hold_until_native_terminal())
        self.assertEqual(backend.hold_until_native_terminal(lambda: False, 5)["status"], "transport_failed")


class DeadlineHandlingTests(unittest.TestCase):
    """robocoliseum.ack_grace_s / confirm_loop_head_stop; defaults keep unknown/unconfirmed outcomes."""

    def backend(self, **robocoliseum):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        bridge = Bridge()
        bridge.connect()
        bridge.receive(request())
        backend = RobotBackend(config=Config.from_dict({"robocoliseum": robocoliseum}), run_dir=temporary.name,
                               bridge=bridge, kinematics=Kinematics(), observation_profile="rgbd_proprio_calibrated_v1")
        self.addCleanup(backend.close)
        backend.start()
        return backend

    @staticmethod
    def action(count, timeout_s, identifier="action-deadline"):
        return dict(type="RoboColiseumAction", action_id=identifier, based_on_observation_id="obs-test",
                    mode="absolute", frame_id=FRAME, tcp_config_id=TCP, command=command(count), timeout_s=timeout_s)

    @staticmethod
    def native(bridge, delays):
        """Fake native loop: confirm each claimed row after its delay (None leaves it unacknowledged)."""
        wires = []
        for delay in delays:
            wires.append(bridge.next_command()["result"])
            bridge.mark_sent()
            if delay is None:
                return wires
            time.sleep(delay)
            bridge.receive(request())
        return wires

    def follow_up_completes(self, backend):
        with ThreadPoolExecutor() as pool:
            output = pool.submit(backend.execute, self.action(1, 2., "action-next"))
            self.native(backend.bridge, [0])
            return output.result(timeout=3)["status"] == "completed"

    def test_ack_inside_grace_is_confirmed_partial_with_exact_rows(self):
        backend = self.backend(ack_grace_s=2.)
        with ThreadPoolExecutor() as pool:
            output = pool.submit(backend.execute, self.action(3, .3))
            wires = self.native(backend.bridge, [0, .5])
            receipt = output.result(timeout=4)
        self.assertEqual(len(wires), 2)
        self.assertEqual((receipt["status"], receipt["reason"]), ("partial", "execution_deadline"))
        self.assertEqual((receipt["completed_native_steps"], receipt["executed_native_steps"]), (2, 2))
        self.assertEqual([row["row"] for row in receipt["dispatched_trace"]], [0, 1])
        self.assertFalse(receipt["execution_uncertain"])
        self.assertFalse(execution_unconfirmed(receipt))
        self.assertIsNone(backend.bridge.failure)
        self.assertEqual((backend.bridge.confirmed_rows, backend.bridge.late_acknowledged_rows), (2, 0))
        self.assertTrue(self.follow_up_completes(backend))

    def test_ack_after_grace_stays_unknown_and_deferred(self):
        backend = self.backend(ack_grace_s=.2)
        with ThreadPoolExecutor() as pool:
            output = pool.submit(backend.execute, self.action(2, .2))
            self.native(backend.bridge, [None])
            started = time.monotonic()
            receipt = output.result(timeout=3)
        self.assertGreaterEqual(time.monotonic() - started, .25)
        self.assertEqual((receipt["status"], receipt["reason"]), ("unknown", "g2_unacknowledged_action"))
        self.assertTrue(execution_unconfirmed(receipt))
        self.assertTrue(backend.bridge.receive(request()))
        self.assertEqual(backend.bridge.late_acknowledged_rows, 1)
        self.assertEqual(backend.bridge.failure, "g2_unacknowledged_action")
        # The bridge refuses actor motion; the Harness gate stays closed as before.
        again = backend.execute(self.action(1, .2, "action-after-unknown"))
        self.assertEqual((again["status"], again["reason"]), ("unknown", "g2_unacknowledged_action"))
        self.assertEqual(backend.bridge.confirmed_rows, 1)

    def test_loop_head_deadline_with_open_request_is_a_confirmed_stop(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                backend = self.backend(confirm_loop_head_stop=enabled)
                slow = lambda update: time.sleep(.4) if update["phase"] == "progress" else None
                with ThreadPoolExecutor() as pool:
                    output = pool.submit(backend.execute, self.action(3, .3), slow)
                    wires = self.native(backend.bridge, [0])
                    receipt = output.result(timeout=3)
                self.assertEqual(len(wires), 1)
                self.assertEqual((receipt["status"], receipt["reason"], receipt["completed_native_steps"]),
                                 ("stopped", "execution_deadline", 1))
                self.assertIsNone(backend.bridge._pending)
                self.assertIs(receipt["stop_confirmation"]["confirmed"], enabled)
                self.assertIs(execution_unconfirmed(receipt), not enabled)
                if enabled:
                    self.assertIs(receipt["stop_confirmed"], True)
                    self.assertTrue(self.follow_up_completes(backend))
                else:
                    self.assertIsNone(receipt["stop_confirmed"])

    def test_loop_head_stop_never_confirms_a_row_on_the_wire(self):
        backend = self.backend(confirm_loop_head_stop=True)
        with ThreadPoolExecutor() as pool:
            output = pool.submit(backend.execute, self.action(1, .2))
            self.native(backend.bridge, [None])
            receipt = output.result(timeout=3)
        self.assertEqual(receipt["status"], "unknown")
        self.assertFalse(backend.bridge.request_open_idle())


if __name__ == "__main__":
    unittest.main()
