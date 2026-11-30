"""Exercise the actual registry -> Harness -> G2 bridge -> stored feedback path."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from auriga.core.config import Config
from auriga.core.storage.store import Store
from auriga.core.sample_alignment import same_sample
from auriga.perception.depth.segmented_surface import lift_mask
from auriga.robot.backends.robocoliseum import RobotBackend
from auriga.robot.backends.robocoliseum.protocol import Bridge
from auriga.runtime.harness import Harness
from test_robocoliseum_backend import Kinematics
from test_robocoliseum_protocol import request, command


class IntegrationTests(unittest.TestCase):
    def harness(self, calibrated=True, chassis=False):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
            'features': {'observation_profile': 'rgbd_proprio_calibrated_v1', 'external_perception': False,
                         'object_table': False, 'scene3d': False, 'completion_guidance': 'none', 'default_task_notes': False}})
        payload = request(calibrated=calibrated)
        if chassis:
            payload['params']['states']['chassis_states'] = [0., 0., 0.]
        bridge = Bridge(); bridge.connect(); bridge.receive(payload)
        backend = RobotBackend(config=config, run_dir=Path(directory.name)/'robot', bridge=bridge, kinematics=Kinematics())
        store = Store(Path(directory.name)/'store', dict(run_id='r', episode_id='ep', env_instance_id='env', env_generation=1))
        self.addCleanup(store.close); self.addCleanup(backend.close)
        harness = Harness(store, backend, config=config)
        backend.on_episode_end = harness._native_progress
        harness.start()
        return harness

    def invoke(self, harness, args, identifier='preview', role='actor'):
        return harness.invoke('robot_action', args, {'tool_call_id': identifier}, role=role)

    def test_formal_rgbd_survives_storage_and_geometry_uses_base_frame(self):
        harness = self.harness()
        camera = harness.geometry.camera(harness.identity, harness.latest['observation_id'], 'head')
        self.assertEqual(camera['reference_frame_id'], 'base_link')
        self.assertIsNone(harness.latest['sim_step'])
        self.assertEqual(camera['state']['arms']['left']['gripper']['q_rad'], [-.5])
        result = harness.depth._engine_for_scene().execute(dict(harness.identity,
            kind='depth_points', observation_id=harness.latest['observation_id'], camera_id='head', pixels=[[1,1]]))
        self.assertEqual(result['frame_id'], 'base_link')

    def test_withheld_camera_geometry_remains_explicitly_unavailable(self):
        harness = self.harness(calibrated=False)
        self.assertEqual(len(harness.latest['cameras']), 3)
        for camera in harness.latest['cameras']:
            self.assertFalse(camera['depth_available'])
            self.assertNotIn('depth_ref', camera)
        with self.assertRaisesRegex(ValueError, 'camera_calibration_unavailable'):
            harness.geometry.camera(harness.identity, harness.latest['observation_id'], 'head')

    def test_chassis_zero_is_command_reference_after_harness_projection(self):
        import json
        harness = self.harness(chassis=True)
        _, data = harness.store.resolve_artifact(harness.latest['robot_state_ref'])
        state = json.loads(data)
        self.assertEqual(state['chassis']['source_kind'], 'command_reference')
        self.assertFalse(state['chassis']['measured_odometry_available'])
        self.assertEqual(state['chassis']['reference_frame'], 'native_chunk_start')

    def test_actor_and_program_cannot_dispatch_unverified_chassis(self):
        harness = self.harness(chassis=True)
        native_command = command()
        native_command['wheels'] = dict(kind='POSE_DELTA', values=[[.1, -.08, 0.]])
        self.assertFalse(harness.capabilities['body_control']['chassis'])
        for role in ('actor', 'program'):
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, 'g2_chassis_control_unverified'):
                self.invoke(harness, dict(mode='direct', observation_id=harness.latest['observation_id'],
                            command=native_command), identifier='wheels-'+role, role=role)
        self.assertEqual(harness.store.records('action_request'), [])
        self.assertEqual(harness.robot.bridge.confirmed_rows, 0)
        self.assertIsNone(harness.robot.bridge._pending)

    def test_gateway_observer_video_retains_score_and_prior_stop_diagnostic(self):
        from auriga.apps.gateway.workbench import Workbench
        from auriga.apps.evaluation.episode import observer_summary, record_evaluation
        harness = self.harness()
        score = dict(task_success=True, normalized_score=1., valid_episode=True)
        evidence = record_evaluation(harness.store, harness.identity, score)
        _, original = harness.store.resolve_artifact(evidence['result_ref'], allowed_scopes=('observer',))
        harness.wait_stop_reason = 'runtime_inactivity_timeout'
        workbench = SimpleNamespace(harness=harness, store=harness.store, identity=harness.identity,
                                    robot=harness.robot, require_observer_idle=lambda: None)
        result = Workbench.observer_video(workbench)
        self.assertEqual(result['status'], 'unavailable')
        self.assertEqual(result['reason'], 'native_runner_owned')
        self.assertEqual(result['videos'], [])
        self.assertEqual(observer_summary(harness.store, harness.identity, 'completed'), score)
        _, after = harness.store.resolve_artifact(evidence['result_ref'], allowed_scopes=('observer',))
        self.assertEqual(after, original)
        self.assertEqual(harness.wait_stop_reason, 'runtime_inactivity_timeout')
        events = harness.store.events_by_type(('observer.video_exported',), limit=5)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['payload']['status'], 'unavailable')
        self.assertEqual(harness.robot.bridge.confirmed_rows, 0)

    def test_preview_program_and_actor_share_contract_without_movement(self):
        harness = self.harness()
        for role in ('actor', 'program'):
            result = self.invoke(harness, dict(mode='preview', observation_id=harness.latest['observation_id'], command=command()), role, role)
            self.assertEqual(result.kind, 'plan')
            self.assertEqual(result.data['status'], 'planned')
        self.assertEqual(harness.robot.bridge.confirmed_rows, 0)
        self.assertIsNone(harness.robot.bridge._pending)

    def test_execute_cached_plan_replay_never_dispatches_twice(self):
        harness = self.harness()
        plan = self.invoke(harness, dict(mode='preview', observation_id=harness.latest['observation_id'], command=command())).data
        pool = ThreadPoolExecutor()
        try:
            future = pool.submit(self.invoke, harness, dict(mode='execute', plan_id=plan['plan_id']), 'execute')
            wire = harness.robot.bridge.next_command()
            self.assertEqual(len(wire['result']['left_arm']['values']), 1)
            harness.robot.bridge.mark_sent()
            harness.robot.bridge.receive(request())
            result = future.result(timeout=5)
            self.assertEqual(result.kind, 'action')
            self.assertEqual(result.data['receipt']['status'], 'completed')
            replay = self.invoke(harness, dict(mode='execute', plan_id=plan['plan_id']), 'replay')
            self.assertEqual(replay.data['request']['action_id'], result.data['request']['action_id'])
            self.assertEqual(harness.robot.bridge.confirmed_rows, 1)
            self.assertEqual(harness.action_budget()['native_steps_used'], 1)
            self.assertIsNone(harness.action_budget()['native_steps_limit'])
            self.assertIsNone(harness.robot.bridge._pending)
        finally:
            harness.robot.close(); pool.shutdown(wait=True)

    def test_observation_change_invalidates_unexecuted_plan(self):
        harness = self.harness()
        plan = self.invoke(harness, dict(mode='preview', observation_id=harness.latest['observation_id'], command=command())).data
        harness.observe()
        with self.assertRaisesRegex(ValueError, 'stale_observation'):
            self.invoke(harness, dict(mode='execute', plan_id=plan['plan_id']), 'stale')
        self.assertEqual(harness.robot.bridge.confirmed_rows, 0)

    def test_lost_ack_invalidates_previous_budget_without_replaying(self):
        harness = self.harness()
        harness.native_budget_known, harness.native_action_count = True, 10
        plan = self.invoke(harness, dict(mode='preview', observation_id=harness.latest['observation_id'], command=command())).data
        pool = ThreadPoolExecutor()
        try:
            future = pool.submit(self.invoke, harness, dict(mode='execute', plan_id=plan['plan_id']), 'uncertain')
            harness.robot.bridge.next_command()
            harness.robot.bridge.mark_sent()
            harness.robot.bridge.disconnect()
            result = future.result(timeout=5)
            self.assertEqual(result.data['receipt']['status'], 'unknown')
            self.assertIsNone(result.data['receipt']['action_budget']['native_steps_used'])
            self.assertFalse(harness.accepting)
        finally:
            harness.robot.close(); pool.shutdown(wait=True)

    def test_multiple_ergonomic_stages_are_one_reviewed_sequence(self):
        harness = self.harness()
        result = self.invoke(harness, dict(observation_id=harness.latest['observation_id'], stages=[
            dict(kind='gripper', arm='right', gripper_rad=0, hold_steps=3),
            dict(kind='gripper', arm='right', gripper_rad=-.5, hold_steps=2)]))
        self.assertEqual(result.data['preview']['native_rows'], 5)
        self.assertEqual(result.data['preview']['command']['right_effector'], [[0]]*3+[[-.5]]*2)

    def test_capture_identity_does_not_fabricate_physics_time(self):
        self.assertFalse(same_sample({'sim_step': None}, {'sim_step': None}))
        self.assertTrue(same_sample({'capture_id': 'formal1'}, {'capture_id': 'formal1'}))
        self.assertFalse(same_sample({'capture_id': 'formal1'}, {'capture_id': 'formal2'}))
        self.assertFalse(same_sample({'sim_step': 2, 'step_domain': 'physics', 'capture_id': 'x'},
                                     {'sim_step': 3, 'step_domain': 'physics', 'capture_id': 'x'}))

    def test_g2_wait_contract_and_program_default_share_actual_units(self):
        import time
        from auriga.runtime.programs.runner import ProgramRunner
        harness = self.harness()
        spec = harness.tool_registry.spec('robot_wait', role='program')
        self.assertNotIn('25 Hz', spec.definition['description'])
        self.assertIn('30 control rows', spec.definition['description'])
        self.assertEqual(spec.definition['inputSchema']['properties']['native_steps']['maximum'], 256)
        runner = ProgramRunner(harness.program_services())
        entry = dict(deadline=time.monotonic()+1000)
        arguments = runner._action_timeout(entry, 'robot_wait', {'native_steps': 30})
        self.assertEqual(arguments['timeout_s'], harness.config.robocoliseum.action_timeout_s)
        self.assertEqual(harness.robot.bridge.confirmed_rows, 0)

    def test_mask_measurement_only_uses_valid_visible_depth(self):
        mask = np.ones((2,2), bool); valid = np.array([[True,False],[False,False]])
        result = lift_mask(mask, np.ones((2,2)), valid, np.eye(3), np.eye(4))
        self.assertEqual(result['point_count'], 1)
        self.assertEqual(result['centre_m'], [0,0,1])
        self.assertEqual(result['extent_m'], [0,0,0])


class DeadlinePolicyIntegrationTests(unittest.TestCase):
    """Harness admission and model-visible timeout switches for robocoliseum deadlines."""

    def harness(self, **robocoliseum):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
            'features': {'observation_profile': 'rgbd_proprio_calibrated_v1', 'external_perception': False,
                         'object_table': False, 'scene3d': False, 'completion_guidance': 'none', 'default_task_notes': False},
            'robocoliseum': robocoliseum})
        bridge = Bridge(); bridge.connect(); bridge.receive(request())
        backend = RobotBackend(config=config, run_dir=Path(directory.name)/'robot', bridge=bridge, kinematics=Kinematics())
        store = Store(Path(directory.name)/'store', dict(run_id='r', episode_id='ep', env_instance_id='env', env_generation=1))
        self.addCleanup(store.close); self.addCleanup(backend.close)
        harness = Harness(store, backend, config=config)
        backend.on_episode_end = harness._native_progress
        harness.start()
        return harness

    def program(self, harness, remaining_s):
        import threading, time
        from auriga.runtime.programs.runner import ProgramRunner
        harness.programs = ProgramRunner(harness.program_services())
        harness.programs.entries['job-test'] = dict(deadline=time.monotonic()+remaining_s, cancel=threading.Event())
        return harness.programs

    def invoke(self, harness, args, identifier, program_id=None):
        correlation = {'tool_call_id': identifier, **({'program_id': program_id} if program_id else {})}
        return harness.invoke('robot_action', args, correlation, role='program' if program_id else 'actor')

    def preview(self, harness, rows=1, identifier='preview', program_id=None, **extra):
        args = dict(mode='preview', observation_id=harness.latest['observation_id'], command=command(rows), **extra)
        return self.invoke(harness, args, identifier, program_id).data

    def stored(self, harness, plan):
        return harness.store.read_state('g2_plan', plan['plan_id'])['actions'][0]

    def execute(self, harness, plan, delays, identifier='execute', **extra):
        """Execute a cached plan while a fake native loop confirms rows after ``delays``."""
        import time
        with ThreadPoolExecutor() as pool:
            future = pool.submit(self.invoke, harness, dict(mode='execute', plan_id=plan['plan_id'], **extra), identifier)
            for delay in delays:
                harness.robot.bridge.next_command()
                harness.robot.bridge.mark_sent()
                time.sleep(delay)
                harness.robot.bridge.receive(request())
            return future.result(timeout=10).data

    def test_grace_confirmed_deadline_keeps_admission_open(self):
        for grace in (0., 3.):
            with self.subTest(ack_grace_s=grace):
                harness = self.harness(ack_grace_s=grace)
                plan = self.preview(harness, rows=3, timeout_s=1.)
                if grace:
                    receipt = self.execute(harness, plan, [0, 1.4])['receipt']
                    self.assertEqual((receipt['status'], receipt['reason'], receipt['executed_native_steps']),
                                     ('partial', 'execution_deadline', 2))
                    self.assertTrue(harness.accepting)
                    self.assertEqual(harness.action_budget()['native_steps_used'], 2)
                    follow = self.preview(harness, identifier='preview-2')
                    self.assertEqual(self.execute(harness, follow, [0], 'execute-2')['receipt']['status'], 'completed')
                else:
                    with ThreadPoolExecutor() as pool:
                        future = pool.submit(self.invoke, harness, dict(mode='execute', plan_id=plan['plan_id']), 'execute')
                        harness.robot.bridge.next_command(); harness.robot.bridge.mark_sent()
                        harness.robot.bridge.receive(request())
                        harness.robot.bridge.next_command(); harness.robot.bridge.mark_sent()
                        receipt = future.result(timeout=10).data['receipt']
                    self.assertEqual(receipt['status'], 'unknown')
                    self.assertFalse(harness.accepting)
                    harness.robot.bridge.receive(request())  # late acknowledgement never reopens admission
                    self.assertEqual(harness.robot.bridge.late_acknowledged_rows, 1)
                    harness.observe()
                    follow = self.preview(harness, identifier='preview-2')
                    receipt = self.invoke(harness, dict(mode='execute', plan_id=follow['plan_id']), 'execute-2').data['receipt']
                    self.assertEqual((receipt['status'], receipt['reason']), ('rejected', 'run_stopping_or_reconciliation_required'))

    def test_execute_timeout_ignore_apply_reject(self):
        for policy, expected in (('ignore', .5), ('apply', 40), ('reject', None)):
            with self.subTest(execute_timeout=policy):
                harness = self.harness(execute_timeout=policy)
                plan = self.preview(harness, timeout_s=.5)
                if policy == 'reject':
                    with self.assertRaisesRegex(ValueError, 'g2_execute_timeout_differs_from_plan'):
                        self.invoke(harness, dict(mode='execute', plan_id=plan['plan_id'], timeout_s=40), 'execute')
                    self.assertEqual(harness.store.read_state('g2_plan', plan['plan_id'])['status'], 'planned')
                    self.assertIsNone(harness.robot.bridge._pending)
                    expected = .5  # the previewed value itself is accepted
                result = self.execute(harness, plan, [0], 'execute-ok', timeout_s=expected if policy == 'reject' else 40)
                self.assertEqual(result['request']['timeout_s'], expected)
                self.assertEqual(result['receipt']['status'], 'completed')
                self.assertEqual(self.stored(harness, plan)['timeout_s'], .5)
        harness = self.harness(execute_timeout='apply')
        plan = self.preview(harness, timeout_s=.5)
        with self.assertRaises(ValueError):  # schema bound 300 s, before plan consumption
            self.invoke(harness, dict(mode='execute', plan_id=plan['plan_id'], timeout_s=301), 'too-long')
        self.assertEqual(harness.store.read_state('g2_plan', plan['plan_id'])['status'], 'planned')
        self.assertIsNone(harness.robot.bridge._pending)
        self.program(harness, 30)
        receipt = self.invoke(harness, dict(mode='execute', plan_id=plan['plan_id'], timeout_s=100),
                              'program-execute', 'job-test').data['receipt']
        self.assertEqual((receipt['status'], receipt['reason']), ('rejected', 'program_time_insufficient_for_action'))
        self.assertEqual(harness.robot.bridge.confirmed_rows, 0)

    def test_rows_timeout_policy_preview_and_program_default(self):
        harness = self.harness(default_timeout_policy='rows')
        description = harness.tool_registry.spec('robot_action', role='actor').definition['inputSchema']['properties']['timeout_s']['description']
        self.assertIn('3 s per planned native row', description)
        for rows, settle, timeout in ((1, 0, 60), (30, 0, 90), (30, 5, 105), (120, 0, 300)):
            plan = self.preview(harness, rows=rows, identifier=f'rows-{rows}-{settle}', max_settle_rows=settle)
            self.assertEqual(plan['preview']['estimated_wall_s'], (rows+settle)*3.)
            self.assertEqual(self.stored(harness, plan)['timeout_s'], timeout)
        explicit = self.preview(harness, rows=30, identifier='explicit', timeout_s=5)
        self.assertEqual(self.stored(harness, explicit)['timeout_s'], 5)
        runner = self.program(harness, 1000)
        arguments = runner._action_timeout(runner.entries['job-test'], 'robot_action',
            dict(mode='preview', observation_id=harness.latest['observation_id'], command=command(30)))
        self.assertEqual(arguments['timeout_s'], 300)
        plan = self.invoke(harness, arguments, 'program-preview', 'job-test').data
        self.assertEqual(self.stored(harness, plan)['timeout_s'], 90)
        runner.entries['job-test']['deadline'] -= 950  # ~50 s left: the program cap wins
        arguments = runner._action_timeout(runner.entries['job-test'], 'robot_action',
            dict(mode='preview', observation_id=harness.latest['observation_id'], command=command(30)))
        plan = self.invoke(harness, arguments, 'program-capped', 'job-test').data
        self.assertLess(self.stored(harness, plan)['timeout_s'], 45)
        self.assertEqual(self.stored(harness, plan)['timeout_s'], round(arguments['timeout_s'], 3))
        explicit = dict(mode='preview', observation_id=harness.latest['observation_id'], command=command(30), timeout_s=7)
        explicit = runner._action_timeout(runner.entries['job-test'], 'robot_action', explicit)
        plan = self.invoke(harness, explicit, 'program-explicit', 'job-test').data
        self.assertEqual(self.stored(harness, plan)['timeout_s'], 7)

    def test_fixed_policy_has_no_estimate_and_program_default_stays_60(self):
        harness = self.harness()
        plan = self.preview(harness, rows=30)
        self.assertNotIn('estimated_wall_s', plan['preview'])
        self.assertEqual(self.stored(harness, plan)['timeout_s'], 60)
        runner = self.program(harness, 1000)
        arguments = runner._action_timeout(runner.entries['job-test'], 'robot_action', dict(mode='preview'))
        self.assertEqual(arguments['timeout_s'], 60)


if __name__ == '__main__':
    unittest.main()
