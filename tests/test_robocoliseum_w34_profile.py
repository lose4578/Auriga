"""robocoliseum.w34_profile='v4a': slimmer W3/W4 model-visible text, inert while the W3/W4 switches are off.

Run with PYTHONPATH=tests (imports sibling fixtures by bare name).
"""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from auriga.apps.gateway.workbench import Workbench
from auriga.core.config import Config, ConfigError, RoboColiseumConfig
from auriga.robot.backends.robocoliseum import RobotBackend, check_wait, motion_extensions as mx
from auriga.robot.backends.robocoliseum.evaluator_notes import FAMILIES, NOTES, V4A_OMIT, V4A_TEXT, notes_text
from auriga.robot.backends.robocoliseum.protocol import Bridge
from auriga.robot.backends.robocoliseum.stage_budget import instructions as stage_instructions
from auriga.runtime.actions import robocoliseum as g2_tool
from auriga.runtime.harness import Harness
from auriga.runtime.stage_budget_harness import StageBudgetHarness, harness_class
from test_robocoliseum_backend import Kinematics
from test_robocoliseum_gripper_wait import HarnessCase
from test_robocoliseum_motion_extensions import BackendCase, CartesianKinematics, IntegrationCase, eef_command
from test_robocoliseum_protocol import request

V3_ON = dict(ik_seeds='multi', ik_alternatives=True, gripper_center_reference=True, cartesian_line_path=True,
             gripper_until_still=True, wait_until_check=True, stage_budget='official_step_limits',
             stage_step_limits='[200,200]', evaluator_semantics_notes=True)
V4A = dict(V3_ON, gripper_center_reference=False, cartesian_line_path=False, gripper_until_still=False,
           w34_profile='v4a')


def rc(**values):
    return Config.from_dict({'robocoliseum': values}).robocoliseum


def g2_config(**robocoliseum):
    return Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
        'features': {'observation_profile': 'rgbd_proprio_calibrated_v1', 'external_perception': False,
                     'object_table': False, 'scene3d': False, 'completion_guidance': 'none', 'default_task_notes': False},
        'robocoliseum': robocoliseum})


class ProfileSwitchTests(unittest.TestCase):
    def test_default_is_v3_and_choice_is_validated(self):
        self.assertEqual(RoboColiseumConfig().w34_profile, 'v3')
        with self.assertRaises(ConfigError):
            rc(w34_profile='v4')

    def test_v4a_alone_changes_no_catalogue_text_notes_or_harness(self):
        off, alone = g2_config(), g2_config(w34_profile='v4a')
        self.assertEqual(json.dumps(g2_tool.definition(alone.robocoliseum)), json.dumps(g2_tool.definition(None)))
        self.assertEqual(check_wait.wait_definition(alone), check_wait.wait_definition(off))
        self.assertEqual(harness_class(alone), (Harness, {}))
        self.assertEqual(mx.schema_properties(alone.robocoliseum), {})

    def test_settings_defaults_come_from_the_config_only(self):
        default, none = mx.Settings(RoboColiseumConfig()), mx.Settings(None)
        self.assertEqual(vars(default), vars(none))
        custom = mx.Settings(rc(ik_alternatives=True, ik_alternative_yaw_deg=[10.0]))
        self.assertEqual(custom.alternative_values['yaw_about_frame_z_deg'], (10.0,))


class CheckWaitTests(HarnessCase):
    def test_plan_omits_static_cadence_fields_only_under_v4a(self):
        full, slim = check_wait.plan(7, 2), check_wait.plan(7, 2, slim=True)
        self.assertEqual(set(full) - set(slim), {'check_interval_native_steps', 'counter_source'})
        self.assertEqual({key: full[key] for key in slim}, slim)
        self.assertEqual(check_wait.report(slim, 60, 53)['checks_completed'], 2)

    def test_receipt_is_slim_and_rows_are_unchanged(self):
        receipts = {}
        for profile in ('v3', 'v4a'):
            harness = self.harness(wait_until_check=True, w34_profile=profile)
            result, wires = self.drive(harness, 'robot_wait', dict(observation_id=harness.latest['observation_id'],
                                       checks=1), 'c1')
            receipts[profile] = (result.data['receipt']['check_wait'], wires)
        (v3, wires3), (v4a, wires4) = receipts['v3'], receipts['v4a']
        self.assertEqual(wires3, wires4)
        self.assertIn('counter_source', v3)
        self.assertEqual({key: v3[key] for key in v4a}, v4a)
        self.assertNotIn('counter_source', v4a)
        self.assertNotIn('check_interval_native_steps', v4a)
        self.assertEqual((v4a['rows_waited'], v4a['checks_completed']), (30, 1))


class AlternativesTests(BackendCase):
    def test_schema_keeps_only_max_alternatives_with_config_values(self):
        props = mx.schema_properties(rc(ik_alternatives=True, w34_profile='v4a', ik_alternative_tilt_deg=[12.0, -12.0]))
        self.assertEqual(list(props), ['max_alternatives'])
        text = props['max_alternatives']['description']
        self.assertIn('[0.03, 0.06, -0.03] m', text)
        self.assertIn('[12, -12] deg', text)
        self.assertIn('[20, -20, 40, -40] deg', text)
        v3 = mx.schema_properties(rc(ik_alternatives=True))
        self.assertEqual(set(v3), {'max_alternatives', *mx.ALTERNATIVE_FIELDS})
        self.assertLess(len(json.dumps(props)), len(json.dumps(v3)))

    def test_per_call_values_are_unavailable(self):
        settings = rc(ik_alternatives=True, w34_profile='v4a')
        base = dict(mode='preview', observation_id='o', command=eef_command([[.4, .2, .8, 0, 0, 0, 1]]))
        for name in mx.ALTERNATIVE_FIELDS:
            with self.assertRaisesRegex(ValueError, 'g2_' + name + '_unavailable'):
                mx.prepare(settings, dict(base, max_alternatives=2, **{name: [.01]}), 'preview')
        self.assertEqual(mx.prepare(settings, dict(base, max_alternatives=2), 'preview')[1]['max_alternatives'], 2)

    def test_receipt_drops_searched_families_and_keeps_the_rest(self):
        results = {}
        for profile in ('v3', 'v4a'):
            backend = self.backend(CartesianKinematics(reachable=lambda side, target, seed: target[2] >= .83),
                                   ik_alternatives=True, w34_profile=profile)
            results[profile] = backend.preview_motion(self.action(eef_command([[.4, .2, .78, 0, 0, 0, 1]]),
                                                                  motion_extension=dict(max_alternatives=4)))
        [v3], [v4a] = results['v3']['alternatives'], results['v4a']['alternatives']
        families = v3['searched'].pop('families')
        self.assertEqual(families['base_z_offset_m'], [.03, .06, -.03])
        self.assertEqual(v3, v4a)
        self.assertEqual(v4a['reachable'][0]['family'], 'base_z_offset_m')


class SeedTests(BackendCase):
    BASIN = staticmethod(lambda side, target, seed: abs(seed[1]-target[1]) < .6)
    ROWS = [[.4, -.5, .8, 0, 0, 0, 1]]

    def test_schema_is_a_short_opt_out_plus_the_bound(self):
        v4a, v3 = mx.schema_properties(rc(ik_seeds='multi', w34_profile='v4a')), mx.schema_properties(rc(ik_seeds='multi'))
        self.assertEqual(list(v4a), ['ik_seeds', mx.SEED_BOUND_FIELD])
        self.assertEqual(v4a['ik_seeds']['enum'], v3['ik_seeds']['enum'])
        self.assertEqual(v4a['ik_seeds']['default'], 'multi')
        self.assertLess(len(v4a['ik_seeds']['description']), len(v3['ik_seeds']['description']) * 2 // 3)
        self.assertIn("previous row's solution", v4a['ik_seeds']['description'])
        bound = v4a[mx.SEED_BOUND_FIELD]
        self.assertEqual((bound['minimum'], 'default' in bound), (mx.SEED_BOUND_RANGE[0], False))
        self.assertIn('rad', bound['description'])

    def test_without_bound_multi_behaves_as_in_v3(self):
        results = [self.backend(CartesianKinematics(self.BASIN), ik_seeds='multi', w34_profile=profile)
                   .preview_motion(self.action(eef_command(self.ROWS))) for profile in ('v3', 'v4a')]
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[1]['status'], 'admissible')

    def test_bound_refuses_a_larger_rescue_and_reports_it(self):
        backend = self.backend(CartesianKinematics(self.BASIN), ik_seeds='multi', w34_profile='v4a')
        # The only rescue (joint_limit_center) changes joint 1 by 0.7 rad.
        tight = backend.preview_motion(self.action(eef_command(self.ROWS),
                                                   motion_extension={mx.SEED_BOUND_FIELD: .5}))
        self.assertEqual(tight['status'], 'rejected')
        [refused] = tight['ik_seeding']['refused_after_seeds']
        self.assertEqual(refused['over_max_joint_change'], ['joint_limit_center'])
        self.assertEqual(tight['ik_seeding']['rows_from_alternate_seed'], [])
        loose = backend.preview_motion(self.action(eef_command(self.ROWS), motion_extension={mx.SEED_BOUND_FIELD: 1.}))
        self.assertEqual(loose['status'], 'admissible')
        self.assertAlmostEqual(loose['ik_seeding']['rows_from_alternate_seed'][0]['max_joint_change_rad'], .7)

    def test_bound_changes_the_chosen_seed_and_the_rescue_reports_it(self):
        # Wide limits so a solution can be inside the limits but outside the principal branch [-pi, pi].
        class Base:
            arm_limits = [(-4., 4.)]*14

            def solve(self, side, target, seed, iterations):
                if seed[0] == 2.9:  # chain seed: not converged (residual too large)
                    return list(seed), [9., 9., 9., 0., 0., 0., 1.]
                # 'far' lands on the principal branch (change 2.9); 'near' just outside it (change 0.4).
                q = [0.] + [0.]*6 if seed[0] == 1. else [3.3] + [0.]*6
                return q, list(target)
        knobs = dict(position_tolerance_m=.01, orientation_tolerance_rad=.05)
        seeds = [('far', [1.] + [0.]*13), ('near', [3.] + [0.]*13)]
        target, chain = [.4, 0., .8, 0., 0., 0., 1.], [2.9] + [0.]*6
        free = mx.SeededKinematics(Base(), knobs, seeds)
        free.solve('left', target, chain, 1)
        self.assertEqual(free.records[0]['seed'], 'far')
        bounded = mx.SeededKinematics(Base(), knobs, seeds, max_joint_change=1.)
        q, _ = bounded.solve('left', target, chain, 1)
        self.assertEqual((bounded.records[0]['seed'], q[0]), ('near', 3.3))
        [rescued] = mx._seeding_report(bounded.records, bounded.solves)['rows_from_alternate_seed']
        self.assertEqual((rescued['seed'], rescued['over_max_joint_change']), ('near', ['far']))
        [unbounded] = mx._seeding_report(free.records, free.solves)['rows_from_alternate_seed']
        self.assertNotIn('over_max_joint_change', unbounded)

    def test_bound_validation(self):
        base = dict(mode='preview', observation_id='o', command=eef_command(self.ROWS))
        for settings, extra, reason in (
                (rc(ik_seeds='multi'), {mx.SEED_BOUND_FIELD: .5}, 'unavailable'),
                (rc(ik_alternatives=True, w34_profile='v4a'), {mx.SEED_BOUND_FIELD: .5}, 'unavailable'),
                (rc(ik_seeds='multi', w34_profile='v4a'), {mx.SEED_BOUND_FIELD: 0.}, 'invalid_g2_ik_seed'),
                (rc(ik_seeds='multi', w34_profile='v4a'), {mx.SEED_BOUND_FIELD: .5, 'ik_seeds': 'single'},
                 'requires_ik_seeds_multi')):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, reason):
                mx.prepare(settings, dict(base, **extra), 'preview')
        clean, extension = mx.prepare(rc(ik_seeds='multi', w34_profile='v4a'), dict(base, **{mx.SEED_BOUND_FIELD: .5}),
                                      'preview')
        self.assertEqual(extension, {mx.SEED_BOUND_FIELD: .5})
        self.assertNotIn(mx.SEED_BOUND_FIELD, clean)

    def test_bound_passes_the_registry_schema_and_is_not_kept_for_execution(self):
        harness = IntegrationCase.make_harness(self, CartesianKinematics(self.BASIN), ik_seeds='multi', w34_profile='v4a')
        result = IntegrationCase.invoke(harness, dict(mode='preview', observation_id=harness.latest['observation_id'],
                                        command=eef_command(self.ROWS), **{mx.SEED_BOUND_FIELD: 1.}))
        self.assertEqual(result.data['preview']['status'], 'admissible')
        self.assertNotIn('motion_extension', json.dumps(result.data))


class StageBudgetTests(unittest.TestCase):
    def test_v4a_keeps_the_base_harness_and_states_limits_once(self):
        config = g2_config(stage_budget='official_step_limits', stage_step_limits='[{"limit_steps":600,"stages":[200,400]}]',
                           w34_profile='v4a')
        self.assertEqual(harness_class(config), (Harness, {}))
        self.assertIs(harness_class(g2_config(stage_budget='checks'))[0], StageBudgetHarness)
        text = stage_instructions('official_step_limits', 'v4a', config.robocoliseum.stage_step_limits)
        self.assertEqual(text.count('[{"limit_steps":600,"stages":[200,400]}]'), 1)
        for word in ('next_check_step', 'last_check_step', 'action_budget.stage_budget'):
            self.assertNotIn(word, text)
        self.assertIn('30*(floor(n/30)+1)', text)
        self.assertIn('not supplied by the runner', stage_instructions('official_step_limits', 'v4a', None))
        self.assertNotIn('stage step limits', stage_instructions('checks', 'v4a', None))
        with self.assertRaises(ValueError):
            stage_instructions('official_step_limits', 'v4a', '[0]')
        self.assertEqual(stage_instructions('checks'), stage_instructions('checks', 'v3', '[1]'))

    def test_v4a_refuses_invalid_limits_at_harness_selection(self):
        for limits in ('[200, 200]', '[]', 'x'):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                harness_class(g2_config(stage_budget='official_step_limits', stage_step_limits=limits,
                                        w34_profile='v4a'))
        self.assertEqual(harness_class(g2_config(stage_budget='official_step_limits', w34_profile='v4a')),
                         (Harness, {}))

    def test_receipts_and_observations_carry_no_block(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        from auriga.core.storage.store import Store
        config = g2_config(stage_budget='official_step_limits', stage_step_limits='[200,200]', w34_profile='v4a')
        bridge = Bridge(); bridge.connect(); bridge.receive(request())
        backend = RobotBackend(config=config, run_dir=Path(directory.name)/'robot', bridge=bridge, kinematics=Kinematics())
        store = Store(Path(directory.name)/'store', dict(run_id='r', episode_id='ep', env_instance_id='env', env_generation=1))
        self.addCleanup(store.close); self.addCleanup(backend.close)
        kind, extra = harness_class(config)
        harness = kind(store, backend, config=config, **extra)
        harness.start()
        self.assertNotIn('stage_budget', harness.action_budget())
        self.assertNotIn('stage_budget', harness.latest['action_budget'])


class EvaluatorNotesTests(unittest.TestCase):
    def test_v4a_notes_drop_duplicates_and_internals(self):
        for task in ('g2op_if_pick_block_color', 'g2op_spatial_sort_number', 'g2op_manip_sorting_packages'):
            v3, v4a = notes_text(task), notes_text(task, 'v4a')
            self.assertLess(len(v4a), len(v3))
            self.assertNotIn(NOTES['cadence'][0], notes_text(task, 'v4a', 'official_step_limits'))
            # With stage_budget off no other channel states the s-1 rule, so the note stays.
            self.assertIn(NOTES['cadence'][0], v4a)
            self.assertNotIn(NOTES['start'][0], v4a)
            for word in ('240', 'T + 210', 'local +Y', 'n = 10', 'three times'):
                self.assertNotIn(word, v4a)
            self.assertTrue(v4a.startswith(notes_text(task).split('\n')[0]))
        manip = notes_text('g2op_manip_sorting_packages', 'v4a')
        self.assertIn(V4A_TEXT['vlm'], manip)
        self.assertIn(NOTES['inside'][0], manip)
        self.assertEqual(notes_text('g2op_crsemb_hang_cups_on_cup_tree', 'v4a'), '')
        self.assertTrue(set(V4A_OMIT) <= set(FAMILIES['manip']))
        self.assertTrue(set(V4A_TEXT) <= set(NOTES))


class _Reached(Exception):
    pass


class WorkbenchTests(unittest.TestCase):
    def start(self, robocoliseum, self_briefing=False):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        config = Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
            'run': {'task': 'g2op_manip_sorting_packages', 'benchmark': True, 'run_dir': str(root / 'run')},
            'features': {'observation_profile': 'rgbd_proprio_calibrated_v1', 'external_perception': False,
                         'self_briefing': self_briefing, 'object_table': False, 'scene3d': False,
                         'completion_guidance': 'none', 'default_task_notes': False},
            'robocoliseum': robocoliseum})
        payload = request()
        payload['params']['prompt'] = 'Sort packages'
        bridge = Bridge(); bridge.connect(); bridge.receive(payload)
        backend = RobotBackend(config=config, run_dir=root / 'robot', bridge=bridge, kinematics=Kinematics())
        self.addCleanup(backend.close)
        workbench = Workbench(root / 'run', robot=backend, config=config)
        self.addCleanup(workbench.store.close)
        captured = {}

        def session_start(tools, instructions, *rest):
            captured['instructions'] = instructions
            if not self_briefing:
                raise _Reached()
            return 'thread'

        def generate(agent, store, observation, task_text, **kwargs):
            captured['briefing'] = task_text
            raise _Reached()
        workbench.session.start = session_start
        with mock.patch('auriga.cortex.context.self_briefing.generate', generate), \
                mock.patch('auriga.cortex.session.codex_evidence_agent.CodexEvidenceAgent', mock.MagicMock()), \
                self.assertRaises(_Reached):
            asyncio.run(workbench.start("", benchmark=True))
        [record] = [record for record in workbench.store.records("configuration") if "prompt" in record]
        return record, captured

    def test_v4a_budget_line_instructions_and_self_briefing(self):
        settings = dict(evaluator_semantics_notes=True, stage_budget='official_step_limits',
                        stage_step_limits='[600,300,900,900,900]')
        v3, cap3 = self.start(settings, self_briefing=True)
        v4a, cap4 = self.start(dict(settings, w34_profile='v4a'), self_briefing=True)
        self.assertIn('"stage_step_limits":[600,300,900,900,900]', v3['prompt'])
        self.assertNotIn('stage_budget', v4a['prompt'])
        self.assertIn('[600,300,900,900,900]', cap4['instructions'])
        self.assertNotIn('next_check_step', cap4['instructions'])
        self.assertIn('Official evaluator semantics', v4a['prompt'])
        self.assertIn('Official evaluator semantics', cap3['briefing'])
        self.assertNotIn('Official evaluator semantics', cap4['briefing'])
        self.assertIn('Sort packages', cap4['briefing'])
        self.assertEqual((v4a['evaluator_semantics_notes']['profile'], v4a['evaluator_semantics_notes']['self_briefing']),
                         ('v4a', False))
        self.assertNotIn('profile', v3['evaluator_semantics_notes'])
        self.assertLess(len(v4a['prompt']), len(v3['prompt']))


if __name__ == "__main__":
    unittest.main()
