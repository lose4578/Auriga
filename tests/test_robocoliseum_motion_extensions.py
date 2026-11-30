"""W3 G2 motion switches: multi-seed IK, reachable alternatives, gripper-centre
reference and straight-line paths. Every switch is off by default and must then
leave the catalogue, previews and receipts unchanged."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from auriga.core.config import Config, ConfigError
from auriga.core.storage.store import Store
from auriga.robot.backends.robocoliseum import RobotBackend, motion_extensions as mx
from auriga.robot.backends.robocoliseum.contract import FRAME, TCP
from auriga.robot.backends.robocoliseum.kinematics import preview
from auriga.robot.backends.robocoliseum.protocol import Bridge
from auriga.runtime.actions import robocoliseum as g2_tool
from auriga.runtime.harness import Harness
from test_robocoliseum_protocol import request

ALL_ON = dict(ik_seeds='multi', ik_alternatives=True, gripper_center_reference=True, cartesian_line_path=True)
D = 0.14845


def observed(left=(.4, .2, .8), right=(.4, -.2, .8), quat=(0., 0., 0., 1.), done=False):
    payload = request(done=done)
    poses = {'left_arm': dict(position=list(left), orientation=list(quat)),
             'right_arm': dict(position=list(right), orientation=list(quat))}
    states = payload['params']['states']
    rotvec = Rotation.from_quat(quat).as_rotvec().tolist()
    states['arm_joint_states'] = [*left, *rotvec, 0., *right, *rotvec, 0.]
    states['end_pose'] = {'base_link': deepcopy(poses), 'arm_base_link': deepcopy(poses)}
    return payload


class CartesianKinematics:
    """q[:3] is the flange position, q[3:6] its rotation vector, q[6] redundant.

    ``reachable(side, target, seed)`` decides whether the solver converges; a
    non-converging solve returns its seed. ``flip`` optionally rewrites the
    redundant joint per solve to emulate a branch change that FK reveals only
    between waypoints (``bulge_m`` shifts the flange along x by bulge_m*sin(pi*q6)).
    """
    arm_limits = [(-2., 2.)]*14
    body_limits = [(-3., 3.)]*5
    head_limits = [(-3., 3.)]*3
    objective = 'injected_kinematic_model'

    def __init__(self, reachable=None, flip=None, bulge_m=0., forward=True):
        self.reachable = reachable or (lambda side, target, seed: True)
        self.flip = flip
        self.bulge_m = bulge_m
        self.calls = []
        if not forward:
            self.forward = None

    def robot_model(self):
        return dict(robot_id='G2_omnipicker', frame_id=FRAME, base_link=FRAME, joints=[])

    def forward(self, side, q):
        position = np.asarray(q[:3], dtype=np.float64) + [self.bulge_m*math.sin(math.pi*q[6]), 0., 0.]
        return [*position.tolist(), *Rotation.from_rotvec(q[3:6]).as_quat().tolist()]

    def solve(self, side, target, seed, iterations):
        self.calls.append((side, list(target), list(seed)))
        if not self.reachable(side, target, seed):
            return list(seed), self.forward(side, seed) if callable(self.forward) else list(target[:3])+[.5]*4
        q = [*target[:3], *Rotation.from_quat(target[3:]).as_rotvec().tolist(), seed[6]]
        if self.flip is not None:
            q[6] = self.flip(side, target, seed)
        position = np.asarray(q[:3]) + [self.bulge_m*math.sin(math.pi*q[6]), 0., 0.]
        return q, [*position.tolist(), *list(target[3:])]


def eef_command(left_rows, right_rows=None, gripper=-.5, frame=FRAME):
    right_rows = right_rows or [[.4, -.2, .8, 0., 0., 0., 1.]]*len(left_rows)
    return dict(left_arm=dict(kind='EEF_ABS', base_link=frame, values=[list(r) for r in left_rows]),
                right_arm=dict(kind='EEF_ABS', base_link=frame, values=[list(r) for r in right_rows]),
                left_effector=[[gripper]]*len(left_rows), right_effector=[[gripper]]*len(left_rows))


class BackendCase(unittest.TestCase):
    def backend(self, kinematics, payload=None, **robocoliseum):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        bridge = Bridge(); bridge.connect(); bridge.receive(payload or observed())
        backend = RobotBackend(config=Config.from_dict({'robocoliseum': robocoliseum}), run_dir=temporary.name,
                               bridge=bridge, kinematics=kinematics, observation_profile='rgbd_proprio_calibrated_v1')
        self.addCleanup(backend.close)
        backend.start()
        return backend

    @staticmethod
    def action(command, **extra):
        return dict(type='RoboColiseumAction', action_id='action-test', based_on_observation_id='obs-test',
                    mode='absolute', frame_id=FRAME, tcp_config_id=TCP, command=command, timeout_s=2., **extra)


class SwitchOffIdentityTests(BackendCase):
    def test_defaults_add_no_schema_properties_and_prepare_is_identity(self):
        config = Config()
        self.assertEqual(mx.schema_properties(config.robocoliseum), {})
        self.assertEqual(json.dumps(g2_tool.definition(config.robocoliseum)), json.dumps(g2_tool.definition(None)))
        self.assertFalse(set(mx.EXTENSION_FIELDS) & set(g2_tool.definition(config.robocoliseum)['inputSchema']['properties']))
        arguments = dict(mode='preview', observation_id='obs', stages=[dict(kind='gripper', arm='left', gripper_rad=0)])
        prepared, extension = mx.prepare(config.robocoliseum, arguments, 'preview')
        self.assertIs(prepared, arguments)
        self.assertIsNone(extension)
        # ik_seeds=multi is model-visible (with a per-call opt-out) and only through ik_seeds.
        seeds_only = Config.from_dict({'robocoliseum': {'ik_seeds': 'multi'}}).robocoliseum
        self.assertEqual(list(mx.schema_properties(seeds_only)), ['ik_seeds'])
        self.assertIsNone(g2_tool._motion_extensions(config.robocoliseum))

    def test_default_backend_preview_equals_plain_kinematics_preview(self):
        kinematics = CartesianKinematics(reachable=lambda side, target, seed: target[2] >= .85)
        backend = self.backend(kinematics)
        for rows in ([[.4, .2, .9, 0, 0, 0, 1]], [[.4, .2, .8, 0, 0, 0, 1]]):
            action = self.action(eef_command(rows))
            expected = preview(action['command'], backend.bridge.observation(), kinematics, action)
            self.assertEqual(backend.preview_motion(action), expected)
            self.assertNotIn('alternatives', expected)
            self.assertNotIn('ik_seeding', expected)

    def test_off_switch_options_are_rejected_by_the_registry_schema(self):
        harness = IntegrationCase.make_harness(self)
        for extra in (dict(path='line'), dict(eef_reference='gripper_center'), dict(max_alternatives=1)):
            with self.assertRaises(Exception):
                harness.invoke('robot_action', dict(mode='preview', observation_id=harness.latest['observation_id'],
                               command=eef_command([[.4, .2, .8, 0, 0, 0, 1]]), **extra), {'tool_call_id': 'p'}, role='actor')

    def test_config_lists_are_validated_and_json_lists_load(self):
        config = Config.from_dict({'robocoliseum': {'ik_alternative_z_offsets_m': [0.02, -0.02]}})
        self.assertEqual(config.robocoliseum.ik_alternative_z_offsets_m, (0.02, -0.02))
        for bad in ([0.0], [1.0], [0.01]*9):
            with self.assertRaises(ConfigError):
                Config.from_dict({'robocoliseum': {'ik_alternative_z_offsets_m': bad}})
        with self.assertRaises(ConfigError):
            Config.from_dict({'robocoliseum': {'ik_seeds': 'many'}})


class SeedTests(BackendCase):
    def test_multi_rescues_a_refusal_from_the_joint_limit_centre_seed(self):
        # The fake solver converges only within 0.6 m (y) of its seed.
        basin = lambda side, target, seed: abs(seed[1]-target[1]) < .6
        rows = [[.4, -.5, .8, 0, 0, 0, 1]]
        single = self.backend(CartesianKinematics(basin))
        self.assertEqual(single.preview_motion(self.action(eef_command(rows)))['status'], 'rejected')
        multi = self.backend(CartesianKinematics(basin), ik_seeds='multi')
        result = multi.preview_motion(self.action(eef_command(rows)))
        self.assertEqual(result['status'], 'admissible')
        [rescued] = result['ik_seeding']['rows_from_alternate_seed']
        change = rescued.pop('max_joint_change_rad')
        self.assertEqual(rescued, dict(row=0, arm='left', seed='joint_limit_center', principal_branch=True))
        self.assertAlmostEqual(change, .7)  # joint 1 (y) moves from the chain seed's 0.2 to -0.5
        # Opting out per call restores the single-seed refusal.
        self.assertEqual(multi.preview_motion(self.action(eef_command(rows), motion_extension=dict(ik_seeds='single')))['status'],
                         'rejected')
        self.assertEqual(result['ik_seeding']['seed_order'], list(mx.SEED_ORDER))
        self.assertEqual(result['physical_steps_executed'], 0)

    def test_multi_never_changes_a_target_single_admits(self):
        rows = [[.4, .2, .75, 0, 0, 0, 1], [.45, .2, .75, 0, 0, 0, 1]]
        single = self.backend(CartesianKinematics())
        multi_kin = CartesianKinematics()
        multi = self.backend(multi_kin, ik_seeds='multi')
        a = single.preview_motion(self.action(eef_command(rows)))
        b = multi.preview_motion(self.action(eef_command(rows)))
        seeding = b.pop('ik_seeding')
        self.assertEqual(a, b)
        self.assertEqual(seeding['ik_target_solves'], 4)
        self.assertEqual(len(multi_kin.calls), 4)
        self.assertEqual(seeding['rows_from_alternate_seed'], [])

    def test_criterion_prefers_admissible_then_smallest_joint_change(self):
        knobs = dict(position_tolerance_m=.01, orientation_tolerance_rad=.1)
        target = [0., 0., 0., 0., 0., 0., 1.]

        class Base:
            arm_limits = [(-2., 2.)]*14
            def solve(self, side, target, seed, iterations):
                # Chain seed fails; other seeds converge to themselves plus their j7.
                if seed[6] == 9.:
                    return list(seed), [1., 0., 0., 0., 0., 0., 1.]
                return list(seed), list(target)
        chain = [0.]*6+[9.]
        seeds = [('measured', [0.]*6+[-1.5]+[0.]*7), ('episode_start', [0.]*6+[.2]+[0.]*7),
                 ('joint_limit_center', [0.]*6+[-.1]+[0.]*7)]
        proxy = mx.SeededKinematics(Base(), knobs, seeds)
        q, got = proxy.solve('left', target, chain, 1)
        self.assertEqual(q[6], .2)  # smallest max-joint change from the chain seed among admissible
        self.assertEqual(proxy.records[-1]['tried'], ['chain', 'measured', 'episode_start', 'joint_limit_center'])
        # Out-of-limit admissible-looking solutions lose to an in-limit one.
        seeds = [('measured', [0.]*6+[3.]+[0.]*7), ('episode_start', [0.]*6+[1.9]+[0.]*7)]
        proxy = mx.SeededKinematics(Base(), knobs, seeds)
        self.assertEqual(proxy.solve('left', target, chain, 1)[0][6], 1.9)


class SecondarySolverTests(BackendCase):
    def test_extra_solves_never_touch_the_primary_solver(self):
        # Fault model: a stateful vendor solver. Alternate seeds and the
        # alternatives search must run on the secondary instance so the primary
        # sees exactly the single-seed call sequence.
        never = lambda side, target, seed: target[2] >= .95
        primary, secondary, plain = CartesianKinematics(never), CartesianKinematics(never), CartesianKinematics(never)
        backend = self.backend(plain)
        action = self.action(eef_command([[.4, .2, .78, 0, 0, 0, 1]]), motion_extension=dict(max_alternatives=4))
        observation = backend.bridge.observation()
        preview(action['command'], observation, plain, action)
        settings = mx.Settings(Config.from_dict({'robocoliseum': {'ik_seeds': 'multi', 'ik_alternatives': True}}).robocoliseum)
        result = mx.plan(action['command'], observation, primary, action, settings, [0.]*14, secondary)
        self.assertEqual(result['status'], 'rejected')
        self.assertEqual(primary.calls, plain.calls)
        self.assertGreater(len(secondary.calls), 0)

    def test_vendor_secondary_is_a_fresh_solver_set(self):
        import threading

        class Vendor:
            def __init__(self):
                self._solvers, self._lock = {'left': object()}, threading.Lock()
        base = Vendor()
        shadow = mx.secondary_kinematics(base)
        self.assertIsNot(shadow, base)
        self.assertEqual(shadow._solvers, {})
        self.assertIsNot(shadow._lock, base._lock)
        self.assertEqual(list(base._solvers), ['left'])
        fake = CartesianKinematics()
        self.assertIs(mx.secondary_kinematics(fake), fake)


class AlternativeTests(BackendCase):
    def test_refusal_reports_first_reachable_pose_per_family_without_moving(self):
        kinematics = CartesianKinematics(reachable=lambda side, target, seed: target[2] >= .83)
        backend = self.backend(kinematics, ik_alternatives=True)
        action = self.action(eef_command([[.4, .2, .78, 0, 0, 0, 1]]), motion_extension=dict(max_alternatives=4))
        result = backend.preview_motion(action)
        self.assertEqual(result['status'], 'rejected')
        self.assertIsNone(backend.bridge._pending)
        [report] = result['alternatives']
        self.assertEqual((report['row'], report['arm'], report['reference']), (0, 'left', 'flange'))
        self.assertEqual([(item['family'], item['value']) for item in report['reachable']], [('base_z_offset_m', .06)])
        self.assertAlmostEqual(report['reachable'][0]['position_m'][2], .84)
        self.assertEqual(report['searched']['ik_target_solves'], 2+4+4+4)  # z stops at its first reachable value
        self.assertEqual(report['searched']['families']['base_z_offset_m'], [.03, .06, -.03])

    def test_rotations_turn_about_the_gripper_centre_and_max_limits_count(self):
        # Gripper centre fixed at z=0.8: tilting raises the flange (z = 0.8 - d cos(tilt)).
        need = .8 - D*math.cos(math.radians(30)) - 1e-9
        kinematics = CartesianKinematics(reachable=lambda side, target, seed: side == 'right' or target[2] >= need)
        backend = self.backend(kinematics, ik_alternatives=True)
        offset = np.array([0., 0., D])
        flange = mx._flange_from_reference([.4, .2, .8, 0, 0, 0, 1], offset)
        extension = dict(max_alternatives=2, eef_reference=dict(point='gripper_center', offset_local_m=[0., 0., D]))
        result = backend.preview_motion(self.action(eef_command([flange]), motion_extension=extension))
        [report] = result['alternatives']
        self.assertEqual(report['reference'], 'gripper_center')
        self.assertEqual(report['requested']['position_m'], [.4, .2, .8])
        families = [(item['family'], item['value']) for item in report['reachable']]
        self.assertEqual(families, [('base_z_offset_m', .03), ('tilt_about_flange_x_deg', 30.)])
        tilted = report['reachable'][1]
        self.assertTrue(np.allclose(tilted['position_m'], [.4, .2, .8]))  # same centre point
        self.assertAlmostEqual(Rotation.from_quat(tilted['quaternion_xyzw']).magnitude(), math.radians(30))
        self.assertEqual(result['eef_reference']['point'], 'gripper_center')

    def test_zero_alternatives_and_joint_targets_skip_the_search(self):
        kinematics = CartesianKinematics(reachable=lambda side, target, seed: False)
        backend = self.backend(kinematics, ik_alternatives=True)
        result = backend.preview_motion(self.action(eef_command([[.4, .2, .8, 0, 0, 0, 1]]),
                                                    motion_extension=dict(max_alternatives=0)))
        self.assertNotIn('alternatives', result)
        self.assertEqual(len(kinematics.calls), 2)


class LineTests(BackendCase):
    def test_line_waypoints_follow_the_segment_and_report_planned_deviation(self):
        kinematics = CartesianKinematics()
        backend = self.backend(kinematics, cartesian_line_path=True)
        extension = dict(path='line', line_max_step_m=.025, line_max_step_rad=.14)
        result = backend.preview_motion(self.action(eef_command([[.4, .2, .7, 0, 0, 0, 1]]), motion_extension=extension))
        self.assertEqual(result['status'], 'admissible')
        self.assertEqual(result['line_path']['waypoints_per_row'], [4])
        self.assertLess(max(result['line_path']['planned_max_line_deviation_m'].values()), 1e-9)
        lefts = [q[2] for q in result['command']['left_arm']['values']]
        self.assertTrue(np.allclose(lefts, [.775, .75, .725, .7]))
        self.assertEqual(result['command']['left_arm']['values'][-1][:3], [.4, .2, .7])

    def test_branch_flip_between_waypoints_is_refused_with_measured_planned_deviation(self):
        # Fault injection: the third waypoint switches the redundant joint 0 -> 1,
        # so joint interpolation passes q6=0.5 where FK bulges 3 cm sideways off the line.
        flip = lambda side, target, seed: 1. if side == 'left' and target[2] <= .7501 else seed[6]
        kinematics = CartesianKinematics(flip=flip, bulge_m=.03)
        backend = self.backend(kinematics, cartesian_line_path=True)
        extension = dict(path='line', line_max_step_m=.025, line_max_step_rad=.14)
        action = self.action(eef_command([[.4, .2, .7, 0, 0, 0, 1]]), motion_extension=extension,
                             max_joint_step_rad=.15)
        result = backend.preview_motion(action)
        self.assertEqual(result['status'], 'rejected')
        self.assertEqual(result['rejection_reason'], 'line_deviation_exceeds_line_max_deviation_m')
        self.assertIsNone(result['command'])
        self.assertGreater(result['line_path']['planned_max_line_deviation_m']['left'], .01)

    def test_line_horizon_joint_targets_and_missing_fk_are_explicit(self):
        backend = self.backend(CartesianKinematics(), cartesian_line_path=True)
        far = self.action(eef_command([[.4, .2, .5, 0, 0, 0, 1]]),
                          motion_extension=dict(path='line', line_max_step_m=.001, line_max_step_rad=.1))
        result = backend.preview_motion(far)
        self.assertEqual((result['status'], result['rejection_reason']), ('rejected', 'line_waypoints_exceed_256'))
        joint = self.action(dict(left_arm=dict(kind='JOINT_ABS', values=[[0.]*7]), right_arm=dict(kind='JOINT_ABS', values=[[0.]*7]),
                                 left_effector=[[-.5]], right_effector=[[-.5]]),
                            motion_extension=dict(path='line', line_max_step_m=.025, line_max_step_rad=.1))
        with self.assertRaisesRegex(ValueError, 'g2_line_path_requires_eef_targets'):
            backend.preview_motion(joint)
        blind = self.backend(CartesianKinematics(forward=False), cartesian_line_path=True)
        result = blind.preview_motion(self.action(eef_command([[.4, .2, .75, 0, 0, 0, 1]]),
                                      motion_extension=dict(path='line', line_max_step_m=.025, line_max_step_rad=.1)))
        self.assertEqual(result['status'], 'admissible')
        self.assertIsNone(result['line_path']['planned_max_line_deviation_m'])
        self.assertEqual(result['line_path']['planned_deviation_unavailable_reason'], 'kinematic_model_has_no_forward_kinematics')

    def test_unreachable_intermediate_waypoint_names_the_row_without_alternatives(self):
        kinematics = CartesianKinematics(reachable=lambda side, target, seed: not (.74 < target[2] < .76))
        backend = self.backend(kinematics, cartesian_line_path=True, ik_alternatives=True)
        result = backend.preview_motion(self.action(eef_command([[.4, .2, .7, 0, 0, 0, 1]]),
            motion_extension=dict(path='line', line_max_step_m=.025, line_max_step_rad=.1, max_alternatives=4)))
        self.assertEqual(result['status'], 'rejected')
        self.assertEqual(result['alternatives'], [dict(row=0, unavailable_reason='line_waypoint_unreachable',
            detail="Only requested target rows are searched; path='joint' may still reach this row.")])


class IntegrationCase(unittest.TestCase):
    @staticmethod
    def make_harness(test, kinematics=None, payload=None, **robocoliseum):
        directory = tempfile.TemporaryDirectory()
        test.addCleanup(directory.cleanup)
        config = Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
            'features': {'observation_profile': 'rgbd_proprio_calibrated_v1', 'external_perception': False,
                         'object_table': False, 'scene3d': False, 'completion_guidance': 'none', 'default_task_notes': False},
            'robocoliseum': robocoliseum})
        bridge = Bridge(); bridge.connect(); bridge.receive(payload or observed())
        backend = RobotBackend(config=config, run_dir=Path(directory.name)/'robot', bridge=bridge,
                               kinematics=kinematics or CartesianKinematics())
        store = Store(Path(directory.name)/'store', dict(run_id='r', episode_id='ep', env_instance_id='env', env_generation=1))
        test.addCleanup(store.close); test.addCleanup(backend.close)
        harness = Harness(store, backend, config=config)
        backend.on_episode_end = harness._native_progress
        harness.start()
        return harness

    @staticmethod
    def invoke(harness, args, identifier='p'):
        return harness.invoke('robot_action', args, {'tool_call_id': identifier}, role='actor')

    @staticmethod
    def execute(harness, plan_id, payloads):
        with ThreadPoolExecutor() as pool:
            future = pool.submit(IntegrationCase.invoke, harness, dict(mode='execute', plan_id=plan_id), 'x')
            for payload in payloads:
                harness.robot.bridge.next_command()
                harness.robot.bridge.mark_sent()
                harness.robot.bridge.receive(payload)
            return future.result(timeout=10).data


class GripperCentreIntegrationTests(IntegrationCase):
    def test_schema_conversion_receipts_and_conflict(self):
        harness = self.make_harness(self, **ALL_ON)
        properties = harness.tool_registry.spec('robot_action', role='actor').definition['inputSchema']['properties']
        description = properties['eef_reference']['description']
        self.assertIn('0.14845', description)
        # Physical meaning only: no evaluator internals and no provenance in the schema.
        for word in ('official', 'check', 'USD', 'URDF', 'pending', 'confirmation'):
            self.assertNotIn(word, description)
        obs = harness.latest['observation_id']
        stage = dict(kind='move', arm='left', position_m=[.4, .2, .8], quaternion_xyzw=[0, 0, 0, 1])
        result = self.invoke(harness, dict(observation_id=obs, eef_reference='gripper_center', stages=[stage])).data
        self.assertEqual(result['status'], 'planned')
        reference = result['preview']['eef_reference']
        self.assertEqual({k: reference[k] for k in ('point', 'offset_local_m')}, dict(point='gripper_center', offset_local_m=[0., 0., D]))
        self.assertLess(max(v['position_error_m'] for v in reference['planned_reference_point_residuals'].values()), 1e-9)
        action = harness.store.read_state('g2_plan', result['plan_id'])['actions'][0]
        self.assertTrue(np.allclose(action['target_command']['left_arm']['values'][0][:3], [.4, .2, .8-D]))
        # The idle right arm keeps its measured flange pose, untouched by the conversion.
        self.assertEqual(action['target_command']['right_arm']['values'][0][:3], [.4, -.2, .8])
        # Measured flange lands 2 mm short in z: reference residual reported at the centre.
        receipt = self.execute(harness, result['plan_id'], [observed(left=(.4, .2, .8-D+.002))])['receipt']
        self.assertEqual(receipt['eef_reference']['point'], 'gripper_center')
        self.assertAlmostEqual(receipt['reference_point_residuals']['left']['position_error_m'], .002)
        # The idle arm's retained flange pose has its gripper centre exactly where it was.
        self.assertAlmostEqual(receipt['reference_point_residuals']['right']['position_error_m'], 0.)
        with self.assertRaisesRegex(Exception, 'conflicts_with_grasp_position_m'):
            bad = dict(kind='move', arm='left', grasp_position_m=[.4, .2, .8], tool_offset_local_m=[0, 0, .1],
                       quaternion_xyzw=[0, 0, 0, 1])
            data = self.invoke(harness, dict(observation_id=harness.latest['observation_id'],
                                             eef_reference='gripper_center', stages=[bad])).data
            raise AssertionError(json.dumps(data)[:400])

    def test_extension_options_are_rejected_on_execute(self):
        harness = self.make_harness(self, cartesian_line_path=True)
        planned = self.invoke(harness, dict(observation_id=harness.latest['observation_id'],
                                            command=eef_command([[.4, .2, .8, 0, 0, 0, 1]]))).data
        with self.assertRaisesRegex(ValueError, 'g2_motion_options_apply_only_when_creating_a_plan'):
            self.invoke(harness, dict(mode='execute', plan_id=planned['plan_id'], path='line'))
        self.assertIsNone(harness.robot.bridge._pending)


class AlternativeIntegrationTests(IntegrationCase):
    def test_stage_refusal_names_stage_row_and_reachable_pose(self):
        kinematics = CartesianKinematics(reachable=lambda side, target, seed: target[2] >= .83)
        harness = self.make_harness(self, kinematics, ik_alternatives=True, ik_seeds='multi')
        stages = [dict(kind='gripper', arm='left', gripper_rad=0, hold_steps=2),
                  dict(kind='move', arm='left', position_m=[.4, .2, .78], quaternion_xyzw=[0, 0, 0, 1])]
        data = self.invoke(harness, dict(observation_id=harness.latest['observation_id'], stages=stages,
                                         max_alternatives=1)).data
        self.assertEqual((data['status'], data['physics_advanced'], data['executed_native_steps']), ('failed', False, 0))
        [report] = data['alternatives']
        self.assertEqual((report['row'], report['stage'], report['arm']), (2, 1, 'left'))
        self.assertEqual([(item['family'], item['value']) for item in report['reachable']], [('base_z_offset_m', .06)])
        self.assertEqual(data['ik_seeding']['refused_after_seeds'][0]['row'], 2)
        self.assertIsNone(harness.robot.bridge._pending)


class ForwardKinematicsFallbackTests(unittest.TestCase):
    def test_vendor_solver_fk_is_used_under_its_lock(self):
        import threading

        class Solver:
            def compute_fk(self, q):
                matrix = np.eye(4); matrix[:3, 3] = q[:3]
                return matrix.reshape(-1).tolist()

        class Vendor:
            _lock = threading.Lock()
            def _solver(self, side):
                assert self._lock.locked()
                return Solver()
        self.assertEqual(mx._fk(Vendor(), 'left', [.1, .2, .3, 0, 0, 0, 0]), [.1, .2, .3, 0., 0., 0., 1.])
        self.assertIsNone(mx._fk(object(), 'left', [0.]*7))


class LineIntegrationTests(IntegrationCase):
    def test_line_execution_reports_measured_deviation(self):
        harness = self.make_harness(self, cartesian_line_path=True)
        planned = self.invoke(harness, dict(observation_id=harness.latest['observation_id'], path='line',
                                            line_max_step_m=.05, command=eef_command([[.4, .2, .7, 0, 0, 0, 1]]))).data
        self.assertEqual(planned['preview']['line_path']['waypoints_per_row'], [2])
        self.assertEqual(planned['preview']['native_rows'], 2)
        payloads = [observed(left=(.4, .215, .75)), observed(left=(.4, .2, .7))]  # 1.5 cm off the line mid-way
        receipt = self.execute(harness, planned['plan_id'], payloads)['receipt']
        self.assertEqual(receipt['line_tracking']['samples'], 2)
        self.assertAlmostEqual(receipt['line_tracking']['measured_max_line_deviation_m']['left'], .015)
        self.assertEqual(receipt['line_tracking']['measured_max_line_deviation_m']['right'], 0.)
        self.assertEqual(receipt['eef_reference'] if 'eef_reference' in receipt else None, None)


class ActorSandboxImportTests(unittest.TestCase):
    def test_published_tool_module_imports_from_the_actor_snapshot(self):
        # The actor reads the RoboColiseum snapshot only (published_files); motion_extensions.py
        # is not published, so the published tool module must not import it while
        # the switches are off.
        import subprocess
        import sys
        from auriga.cortex.session.actor_source import published_files, snapshot_actor_source
        self.assertNotIn('robot/backends/robocoliseum/motion_extensions.py', published_files('robocoliseum'))
        with tempfile.TemporaryDirectory() as directory:
            snapshot_actor_source(Path(directory) / 'snapshot', 'robocoliseum')
            script = ("import sys, json, types; sys.path.insert(0, sys.argv[1]); "
                      "import auriga.runtime.actions.robocoliseum as m; "
                      "rc = types.SimpleNamespace(ik_seeds='single', ik_alternatives=False, gripper_center_reference=False, "
                      "cartesian_line_path=False, default_timeout_policy='fixed', execute_timeout='ignore'); "
                      "print(json.dumps([len(m.definition()['inputSchema']['properties']), m.definition(rc) == m.definition(None), "
                      "'auriga.robot.backends.robocoliseum.motion_extensions' in sys.modules]))")
            done = subprocess.run([sys.executable, '-I', '-c', script, str(Path(directory) / 'snapshot')],
                                  capture_output=True, text=True, cwd=directory, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            count, same, imported = json.loads(done.stdout.strip().splitlines()[-1])
            self.assertEqual(count, len(g2_tool.definition(None)['inputSchema']['properties']))
            self.assertTrue(same)
            self.assertFalse(imported)


class BookkeepingTests(IntegrationCase):
    def test_unused_options_leave_action_preview_and_reply_unchanged(self):
        harness = self.make_harness(self, ik_alternatives=True, gripper_center_reference=True, cartesian_line_path=True)
        stage = dict(kind='move', arm='left', position_m=[.4, .2, .78], quaternion_xyzw=[0, 0, 0, 1])
        data = self.invoke(harness, dict(observation_id=harness.latest['observation_id'], stages=[stage])).data
        self.assertEqual(data['status'], 'planned')
        for key in ('eef_reference', 'line_path', 'alternatives', 'ik_seeding'):
            self.assertNotIn(key, data['preview'])
        action = harness.store.read_state('g2_plan', data['plan_id'])['actions'][0]
        self.assertNotIn('motion_extension', action)
        result = self.execute(harness, data['plan_id'], [observed(left=(.4, .2, .78))])
        self.assertNotIn('motion_extension', json.dumps(result))

    def test_gripper_centre_action_keeps_only_execution_entries(self):
        harness = self.make_harness(self, **ALL_ON)
        stages = [dict(kind='gripper', arm='left', gripper_rad=0),
                  dict(kind='move', arm='left', position_m=[.4, .2, .8], quaternion_xyzw=[0, 0, 0, 1])]
        data = self.invoke(harness, dict(observation_id=harness.latest['observation_id'], stages=stages,
                                         eef_reference='gripper_center', ik_seeds='single', max_alternatives=2)).data
        self.assertEqual(data['status'], 'planned')
        action = harness.store.read_state('g2_plan', data['plan_id'])['actions'][0]
        self.assertEqual(action['motion_extension'], dict(eef_reference=dict(point='gripper_center', offset_local_m=[0., 0., D])))
        self.assertNotIn('ik_seeding', data['preview'])  # explicit per-call opt-out


def transformed(transform, left=(.4, .2, .8), right=(.4, -.2, .8), quat=(0., 0., 0., 1.)):
    """``observed`` with base_link = transform · arm_base_link (CartesianKinematics works in arm_base_link)."""
    payload = observed(left, right, quat)
    poses = payload['params']['states']['end_pose']
    for side in ('left_arm', 'right_arm'):
        inner = poses['arm_base_link'][side]
        outer = mx.pose_vector(transform @ mx.pose_matrix(inner['position'] + inner['orientation']))
        poses['base_link'][side] = dict(position=outer[:3], orientation=outer[3:])
    return payload


class FrameTests(BackendCase):
    T = mx.pose_matrix([.1, -.05, .3, *Rotation.from_euler('xyz', [10, -5, 35], degrees=True).as_quat()])

    def test_line_and_gripper_centre_in_a_rotated_base_frame(self):
        # base_link differs from arm_base_link by a rotation and a translation, so
        # a frame mistake in densify/_planned_deviation/_planned_reference_residuals shows up.
        tilt = Rotation.from_euler('xy', [20, -15], degrees=True).as_quat().tolist()
        backend = self.backend(CartesianKinematics(), payload=transformed(self.T, quat=tilt), cartesian_line_path=True,
                               gripper_center_reference=True)
        offset = np.array([0., 0., D])
        start = mx._reference_from_flange(transformed(self.T, quat=tilt)['params']['states']['end_pose']['base_link']['left_arm']['position']
                                          + tilt, offset)
        goal = [start[0]+.05, start[1]-.04, start[2]-.06, *Rotation.from_euler('z', 25, degrees=True).as_quat().tolist()]
        right = transformed(self.T, quat=tilt)['params']['states']['end_pose']['base_link']['right_arm']
        command = eef_command([mx._flange_from_reference(goal, offset)], [right['position'] + right['orientation']])
        extension = dict(path='line', line_max_step_m=.02, line_max_step_rad=.1,
                         eef_reference=dict(point='gripper_center', offset_local_m=[0., 0., D]))
        result = backend.preview_motion(self.action(command, motion_extension=extension))
        self.assertEqual(result['status'], 'admissible', result.get('rejection_reason'))
        self.assertGreater(result['line_path']['waypoints_per_row'][0], 3)
        self.assertLess(max(result['line_path']['planned_max_line_deviation_m'].values()), 1e-9)
        self.assertLess(max(v['position_error_m'] for v in result['eef_reference']['planned_reference_point_residuals'].values()), 1e-9)
        # The same target expressed in arm_base_link plans the same joints.
        inverse = np.linalg.inv(self.T)
        local = eef_command([mx.pose_vector(inverse @ mx.pose_matrix(row)) for row in command['left_arm']['values']],
                            [mx.pose_vector(inverse @ mx.pose_matrix(row)) for row in command['right_arm']['values']],
                            frame='arm_base_link')
        other = backend.preview_motion(self.action(local, motion_extension=extension))
        self.assertEqual(other['status'], 'admissible')
        self.assertTrue(np.allclose(other['command']['left_arm']['values'][-1], result['command']['left_arm']['values'][-1]))

    def test_alternative_tilt_keeps_the_centre_point_in_a_rotated_frame(self):
        need = lambda side, target, seed: side == 'right' or abs(Rotation.from_quat(target[3:]).magnitude()-0.) > .2
        backend = self.backend(CartesianKinematics(reachable=need), payload=transformed(self.T), ik_alternatives=True)
        goal = [.5, .1, .7, *Rotation.from_matrix(self.T[:3, :3]).as_quat().tolist()]  # local identity orientation: refused
        offset = np.array([0., 0., D])
        right = transformed(self.T)['params']['states']['end_pose']['base_link']['right_arm']
        command = eef_command([mx._flange_from_reference(goal, offset)], [right['position'] + right['orientation']])
        extension = dict(max_alternatives=4, eef_reference=dict(point='gripper_center', offset_local_m=[0., 0., D]))
        result = backend.preview_motion(self.action(command, motion_extension=extension))
        [report] = result['alternatives']
        tilted = [item for item in report['reachable'] if item['family'].startswith('tilt')]
        self.assertTrue(tilted)
        for item in tilted:
            self.assertTrue(np.allclose(item['position_m'], goal[:3]))


class ReviewFixTests(BackendCase):
    def test_principal_branch_preferred_over_smaller_joint_change(self):
        knobs = dict(position_tolerance_m=.01, orientation_tolerance_rad=.1)

        class Base:
            arm_limits = [(-7., 7.)]*14
            def solve(self, side, target, seed, iterations):
                if seed[6] == 9.:
                    return list(seed), [1., 0., 0., 0., 0., 0., 1.]
                return list(seed), list(target)
        seeds = [('measured', [0.]*6+[4.]+[0.]*7), ('episode_start', [0.]*6+[-1.]+[0.]*7)]
        proxy = mx.SeededKinematics(Base(), knobs, seeds)
        q, _ = proxy.solve('left', [0.]*6+[1.], [0.]*6+[9.], 1)
        self.assertEqual(q[6], -1.)
        self.assertEqual((proxy.records[-1]['seed'], proxy.records[-1]['principal_branch']), ('episode_start', True))
        self.assertEqual(proxy.records[-1]['max_joint_change_rad'], 10.)

    def test_alternative_solves_count_every_seeded_solve_and_per_call_values(self):
        kinematics = CartesianKinematics(reachable=lambda side, target, seed: target[2] >= .83)
        backend = self.backend(kinematics, ik_alternatives=True, ik_seeds='multi')
        extension = dict(max_alternatives=1, alternative_z_offsets_m=[-.01, -.02, .05])
        result = backend.preview_motion(self.action(eef_command([[.4, .2, .78, 0, 0, 0, 1]]), motion_extension=extension))
        [report] = result['alternatives']
        self.assertEqual([(item['family'], item['value']) for item in report['reachable']], [('base_z_offset_m', .05)])
        self.assertEqual(report['searched']['families']['base_z_offset_m'], [-.01, -.02, .05])
        self.assertEqual(report['searched']['candidate_poses'], 3)
        # Two unreachable candidates each try chain + joint_limit_center (the measured and
        # episode-start seeds equal the chain seed here and are skipped); the reachable one solves once.
        self.assertEqual(report['searched']['ik_target_solves'], 2+2+1)
        self.assertEqual(report['searched']['max_alternatives'], 1)

    def test_per_call_option_validation(self):
        rc = Config.from_dict({'robocoliseum': {'ik_alternatives': True, 'cartesian_line_path': True}}).robocoliseum
        base = dict(mode='preview', observation_id='o', command=eef_command([[.4, .2, .8, 0, 0, 0, 1]]))
        for extra, reason in ((dict(alternative_tilt_deg=[0.]), 'invalid_g2_alternative_tilt_deg'),
                              (dict(alternative_yaw_deg=[10.]*9), 'invalid_g2_alternative_yaw_deg'),
                              (dict(max_alternatives=0, alternative_z_offsets_m=[.01]), 'requires_max_alternatives_above_0'),
                              (dict(line_max_deviation_m=.01), 'requires_path_line'),
                              (dict(path='line', line_max_deviation_m=0.), 'invalid_g2_line_max_deviation_m'),
                              (dict(ik_seeds='single'), 'g2_ik_seeds_unavailable')):
            with self.assertRaisesRegex(ValueError, reason):
                mx.prepare(rc, dict(base, **extra), 'preview')
        clean, extension = mx.prepare(rc, dict(base, path='line', line_max_deviation_m=.002), 'preview')
        self.assertEqual(extension, dict(path='line', line_max_step_m=.025, line_max_step_rad=rc.line_max_step_rad,
                                         line_max_deviation_m=.002))
        self.assertNotIn('path', clean)
        self.assertIsNone(mx.prepare(rc, dict(base), 'preview')[1])

    def test_explicit_line_deviation_bound_is_enforced_and_reported(self):
        flip = lambda side, target, seed: 1. if side == 'left' and target[2] <= .7501 else seed[6]
        backend = self.backend(CartesianKinematics(flip=flip, bulge_m=.03), cartesian_line_path=True)
        extension = dict(path='line', line_max_step_m=.025, line_max_step_rad=.14, line_max_deviation_m=.05)
        result = backend.preview_motion(self.action(eef_command([[.4, .2, .7, 0, 0, 0, 1]]), motion_extension=extension,
                                                    max_joint_step_rad=.15))
        self.assertEqual(result['status'], 'admissible')
        self.assertEqual(result['line_path']['max_deviation_m'], .05)
        self.assertGreater(result['line_path']['planned_max_line_deviation_m']['left'], .01)
        self.assertEqual(sum(result['line_path']['native_rows_per_target_row']), result['native_rows'])


class LShapeTests(IntegrationCase):
    def test_measured_deviation_uses_the_segment_of_the_executing_row(self):
        harness = self.make_harness(self, cartesian_line_path=True)
        rows = [[.4, .2, .7, 0, 0, 0, 1], [.4, .3, .7, 0, 0, 0, 1]]
        planned = self.invoke(harness, dict(observation_id=harness.latest['observation_id'], path='line',
                                            line_max_step_m=.2, command=eef_command(rows))).data
        per_row = planned['preview']['line_path']['native_rows_per_target_row']
        action = harness.store.read_state('g2_plan', planned['plan_id'])['actions'][0]
        self.assertEqual(action['motion_extension']['native_rows_per_target_row'], per_row)
        self.assertEqual(per_row, [1, 1])
        # While row 0 (straight down) executes, the flange swings toward row 1's
        # segment: 1.5 cm from its own segment, only 1 cm from the next one.
        payloads = [observed(left=(.4, .215, .71))] + [observed(left=(.4, .2, .7))]*(per_row[0]-1)
        payloads += [observed(left=(.4, .3, .7))]*per_row[1]
        receipt = self.execute(harness, planned['plan_id'], payloads)['receipt']
        self.assertAlmostEqual(receipt['line_tracking']['measured_max_line_deviation_m']['left'], .015)


class FrameExecutionTests(IntegrationCase):
    def test_arm_base_link_line_receipt_is_measured_in_the_same_frame(self):
        T = FrameTests.T
        harness = self.make_harness(self, payload=transformed(T), cartesian_line_path=True, gripper_center_reference=True)
        # Gripper-centre goal in arm_base_link, identity orientation there (rotated in base_link).
        goal = [.4+.03, .2, .8-.04+D, 0., 0., 0., 1.]
        command = eef_command([goal], [[.4, -.2, .8+D, 0., 0., 0., 1.]], frame='arm_base_link')
        planned = self.invoke(harness, dict(observation_id=harness.latest['observation_id'], path='line', line_max_step_m=.02,
                                            eef_reference='gripper_center', command=command)).data
        self.assertEqual(planned['status'], 'planned', json.dumps(planned)[:600])
        action = harness.store.read_state('g2_plan', planned['plan_id'])['actions'][0]
        rows = action['command']['left_arm']['values']
        self.assertTrue(np.allclose(rows[-1][:3], [.43, .2, .76]))
        # The robot tracks every compiled row exactly: both measured residuals must be zero.
        payloads = [transformed(T, left=tuple(q[:3])) for q in rows]
        receipt = self.execute(harness, planned['plan_id'], payloads)['receipt']
        self.assertLess(receipt['line_tracking']['measured_max_line_deviation_m']['left'], 1e-9)
        self.assertLess(receipt['reference_point_residuals']['left']['position_error_m'], 1e-9)


if __name__ == '__main__':
    unittest.main()
