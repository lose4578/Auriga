"""Acceptance probes use the real Harness writer and do not certify themselves."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import numpy as np

from auriga.apps.robocoliseum_acceptance import drain_to_native_terminal, hold_to_native_terminal, run_validation
from auriga.core.config import Config
from auriga.core.contracts import new_id
from auriga.core.storage.store import Store
from auriga.robot.backends.robocoliseum.backend import RobotBackend
from auriga.robot.backends.robocoliseum.protocol import Bridge, BridgeError
from auriga.runtime.harness import Harness
from test_robocoliseum_backend import Kinematics
from test_robocoliseum_protocol import request


class AcceptanceTests(unittest.TestCase):
    def setup_harness(self, *, end_after=5, calibrated=True, gripper_decay=0.):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        config = Config().with_overrides({"backend": {"environment": "robocoliseum", "robot_model_id": "G2_omnipicker"},
            "features": {"observation_profile": "rgbd_proprio_calibrated_v1", "completion_guidance": "none"}})
        bridge = Bridge()
        bridge.connect()
        payload = request(calibrated=calibrated)
        bridge.receive(payload)
        backend = RobotBackend(config=config, run_dir=root/"robot", bridge=bridge, kinematics=Kinematics())
        identity = dict(run_id="acceptance-test", episode_id=new_id("ep"), env_instance_id=new_id("env"), env_generation=1)
        store = Store(root, identity)
        self.addCleanup(store.close)
        harness = Harness(store, backend, config=config, task_plan_required=False)
        backend.on_episode_end = harness._native_progress
        received = []
        def simulate():
            try:
                while True:
                    wire = bridge.next_command()["result"]
                    received.append(wire)
                    bridge.mark_sent()
                    state = payload["params"]["states"]
                    state["arm_joint_states"] = wire["left_arm"]["values"][0]+wire["right_arm"]["values"][0]
                    goals=[wire["left_effector"][0][0],wire["right_effector"][0][0]]
                    state["gripper_states"] = [goal+(before-goal)*gripper_decay
                                              for before,goal in zip(state['gripper_states'],goals)]
                    if "waist" in wire:
                        state["waist_joint_states"] = wire["waist"]["values"][0]
                    payload["params"]["episode_done"] = len(received) >= end_after
                    bridge.receive(deepcopy(payload))
                    if payload["params"]["episode_done"]:
                        break
            except BridgeError:
                return
        thread = threading.Thread(target=simulate, daemon=True)
        thread.start()
        def cleanup():
            backend.close()
            thread.join(timeout=2)
        self.addCleanup(cleanup)
        harness.start()
        return harness, received

    def test_motion_and_finish_all_pass_through_harness(self):
        harness, received = self.setup_harness()
        report = run_validation(harness, {"mode": "camera"})
        self.assertEqual(report["model_calls"], 0)
        self.assertEqual(report["model_call_scope"], "controller_only")
        self.assertEqual(report["control_model_calls"], 0)
        self.assertIsNone(report["evaluator_model_calls"])
        self.assertEqual(report["checks"]["motion"]["status"], "passed")
        finish = drain_to_native_terminal(harness)
        self.assertEqual(finish["status"], "native_terminal_received")
        actions = harness.store.records("action_request")
        self.assertEqual(len(actions), 3)  # outward, return, terminal hold
        self.assertEqual(len(received), 5)
        self.assertTrue(all(action["type"] == "RoboColiseumAction" for action in actions))
        self.assertIsNone(report["task_success"])

    def test_same_producer_calibration_is_never_independent_accuracy(self):
        harness, _ = self.setup_harness()
        report = run_validation(harness, {"mode": "camera"})
        projection = report["checks"]["sensors"]["independent_projection"]
        self.assertEqual(projection["status"], "unverified")
        self.assertIsNone(projection["maximum_error_px"])

    def test_camera_quality_keeps_rgb_and_reports_missing_depth(self):
        harness, _ = self.setup_harness(calibrated=False)
        report = run_validation(harness, {"mode": "image_quality"})
        self.assertEqual(report["checks"]["sensors"]["camera_count"], 3)
        self.assertEqual(report["checks"]["sensors"]["depth_available_cameras"], [])
        self.assertEqual(len(report["checks"]["sensors"]["unavailable"]), 3)

    def test_pause_not_certified_from_request_count(self):
        harness, received = self.setup_harness()
        report = run_validation(harness, {"mode": "pause"})
        self.assertEqual(report["checks"]["physics_pause"]["status"], "unverified")
        self.assertEqual(received, [])

    def test_gripper_reference_is_required_for_endstop_claim(self):
        harness, _ = self.setup_harness(end_after=100)
        report = run_validation(harness, {"mode": "gripper"})
        self.assertEqual(report["checks"]["gripper"]["status"], "unverified")
        self.assertEqual(len(report["checks"]["gripper"]["measurements"]), 2)

    def test_terminal_hold_finish_uses_backend_hold_with_configured_need_depth(self):
        harness, received = self.setup_harness(end_after=4)
        harness.robot.bridge.hold_need_depth = False  # what robocoliseum.terminal_hold_need_depth=false sets
        result = hold_to_native_terminal(harness, idle_timeout_s=5)
        self.assertEqual((result["status"], result["finish"], result["hold_rows"]), ("completed", "terminal_hold", 4))
        self.assertIs(result["hold_need_depth"], False)
        self.assertTrue(harness.episode_done.is_set())
        self.assertEqual([row["need_depth"] for row in received], [False]*4)

    def test_finish_refuses_unknown_gate_without_extra_actions(self):
        harness, received = self.setup_harness()
        harness.accepting = False
        with self.assertRaisesRegex(RuntimeError, "cannot_drain_unknown"):
            drain_to_native_terminal(harness)
        self.assertEqual(received, [])

    def tcp_record(self, offset, *, snapshot="native-snapshot-4"):
        links = {"base_link": np.eye(4).tolist()}
        for side, y in (("l", .2), ("r", -.2)):
            end = np.eye(4); end[:3, 3] = [.4, y, .8]
            centre = end.copy(); centre[2, 3] += offset
            links[f"arm_{side}_end_link"], links[f"gripper_{side}_center_link"] = end.tolist(), centre.tolist()
        offsets = {side: dict(position_m=[0., 0., offset], rotation_deg=0.) for side in ("left", "right")}
        return dict(cameras={"head": dict(native_snapshot_id=snapshot)},
                    tcp=dict(status="available", meters_per_unit=1., links_world=links, offsets=offsets))

    def test_tcp_offset_check_measures_simulator_centre_against_configured_offset(self):
        harness, _ = self.setup_harness()
        path = harness.store.root/"tcp.jsonl"
        path.write_text(json.dumps(self.tcp_record(.14845))+"\n"+json.dumps(self.tcp_record(.14845, snapshot="old"))+"\n")
        report = run_validation(harness, {"mode": "pause"}, diagnostics_path=path)
        check = report["checks"]["gripper_center_offset"]
        self.assertEqual(check["status"], "passed")
        self.assertEqual(check["observations"], 2)
        self.assertEqual(check["flange_vs_formal"]["status"], "checked")
        self.assertLess(check["flange_vs_formal"]["left"]["position_error_m"], 1e-12)
        path.write_text(json.dumps(self.tcp_record(.14308))+"\n")
        check = run_validation(harness, {"mode": "pause"}, diagnostics_path=path)["checks"]["gripper_center_offset"]
        self.assertEqual(check["status"], "failed")
        self.assertAlmostEqual(check["sides"]["left"]["mean_position_m"][2], .14308)
        path.write_text("{}\n")
        check = run_validation(harness, {"mode": "pause"}, diagnostics_path=path)["checks"]["gripper_center_offset"]
        self.assertEqual(check["status"], "unverified")

    def diagnostic_file(self, harness, *, mechanical_upper=.45):
        root = harness.store.root
        projection = np.asarray([[2, 0, 0, 0], [0, 8/3, 0, 0], [0, 0, -1, -.1], [0, 0, -1, 0]], dtype=float)
        renderer = dict(cameraModel="pinhole", cameraProjection=projection.T.tolist(),
            cameraViewTransform=np.diag([1., -1., -1., 1.]).tolist(), renderProductResolution=[4, 3], metersPerSceneUnit=1.)
        record = dict(base_world_fabric=np.eye(4).tolist(), cameras={name: dict(native_snapshot_id="native-snapshot-4",
            clock_aligned=True, renderer=renderer) for name in ("head", "left_hand", "right_hand")},
            gripper=dict(joints={name: dict(lower_rad=0., upper_rad=mechanical_upper)
                for name in ("idx41_gripper_l_outer_joint1", "idx81_gripper_r_outer_joint1")}))
        path = root/"private-readback.jsonl"
        path.write_text(json.dumps(record)+"\n")
        return path

    def test_independent_readback_checks_actual_stored_auriga_projection(self):
        harness, _ = self.setup_harness()
        path = self.diagnostic_file(harness)
        report = run_validation(harness, {"mode": "pause"}, diagnostics_path=path)
        check = report["checks"]["sensors"]["independent_projection"]
        self.assertEqual(check["status"], "passed")
        self.assertLess(check["maximum_error_px"], 1e-10)
        camera = harness.latest["cameras"][0]
        _, original = harness.store.resolve_artifact(camera["calibration_ref"])
        changed = json.loads(original)
        changed["cameras"][camera["camera_id"]]["K"][1][1] = 400.
        camera["calibration_ref"] = harness.store.put_artifact(json.dumps(changed).encode(), "camera_calibration", "application/json")
        report = run_validation(harness, {"mode": "pause"}, diagnostics_path=path)
        self.assertEqual(report["checks"]["sensors"]["independent_projection"]["status"], "failed")

    def test_gripper_targets_use_native_mechanical_limits_not_wire_max(self):
        harness, received = self.setup_harness(end_after=100)
        path = self.diagnostic_file(harness, mechanical_upper=.45)
        report = run_validation(harness, {"mode": "gripper"}, diagnostics_path=path)
        check = report["checks"]["gripper"]
        self.assertEqual(check["status"], "passed")
        self.assertAlmostEqual(check["travel_rad"]["left"], .45)
        self.assertTrue(any(row["left_effector"] == [[-.45]] for row in received))

    def test_native_gripper_lag_requires_explicit_settling_not_a_relaxed_gate(self):
        # Real native8 close/open retained ~92% residual per row. Thirty rows
        # are not a physical endstop guarantee, even with arms already still.
        harness,received=self.setup_harness(end_after=220,gripper_decay=.92)
        path=self.diagnostic_file(harness,mechanical_upper=.7853981852531433)
        report=run_validation(harness,{'mode':'gripper'},diagnostics_path=path)
        check=report['checks']['gripper']
        self.assertEqual(check['status'],'passed')
        self.assertTrue(all(max(errors)<=.05 for errors in check['errors_rad'].values()))
        opening=report['actions'][1]['receipt']
        self.assertGreater(opening['settling']['executed_native_rows'],0)
        self.assertEqual(opening['settling']['gripper_tolerance_rad'],.05)
        self.assertEqual(opening['settling']['allowed_native_rows'],90)
        self.assertEqual(sum(action['receipt']['executed_control_steps'] for action in report['actions']),len(received))

    def test_body_probe_requires_measured_motion_and_reports_all_joint_residuals(self):
        harness,_=self.setup_harness(end_after=100)
        report=run_validation(harness,{'mode':'body'})
        check=report['checks']['body']
        self.assertEqual(check['status'],'passed')
        self.assertAlmostEqual(check['requested_delta_rad'],.04)
        self.assertAlmostEqual(check['measured_travel_rad'],.04)
        self.assertAlmostEqual(check['return_error_rad'],0.)
        self.assertEqual(report['actions'][0]['receipt']['settling']['allowed_native_rows'],90)
        self.assertIn('waist',report['actions'][0]['receipt']['endpoint_residuals'])

    def test_independent_lens_check_receives_stored_distortion_not_formal_copy(self):
        harness,_=self.setup_harness(end_after=100)
        path=self.diagnostic_file(harness)
        camera=harness.latest['cameras'][0]
        _,raw=harness.store.resolve_artifact(camera['calibration_ref'])
        calibration=json.loads(raw)
        calibration['cameras']['head']['distortion']['coefficients']=[.25,0,0,0]
        # Store a new permitted artifact; do not replace or alter the original.
        ref=harness.store.put_artifact(json.dumps(calibration).encode(),'camera_calibration','application/json')
        camera['calibration_ref']=ref
        from auriga.apps.robocoliseum_acceptance import _sensor_check
        with patch('auriga.apps.robocoliseum.native_diagnostics.projection_check',
                   return_value={'status':'checked','passed':True,'max_error_px':0.}) as check:
            _sensor_check(harness,path)
        self.assertEqual(check.call_args_list[0].args[1]['distortion'],[.25,0,0,0])

    def test_pause_probe_waits_without_sending_a_physical_row(self):
        harness, received = self.setup_harness(end_after=100)
        with patch('auriga.apps.robocoliseum_acceptance.time.sleep') as wait:
            report = run_validation(harness, {'mode': 'pause'})
        wait.assert_called_once_with(1.0)
        self.assertEqual(received, [])
        self.assertEqual(report['checks']['physics_pause']['status'], 'unverified')


if __name__ == "__main__":
    unittest.main()
