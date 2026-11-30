"""configs/robocasa-horizon.json, the Phase-2 condition, with its motion switches.

The file is the compliant condition with the official horizon, the per-stage step receipts, the preview step estimates
and both motion switches on (robocasa.speed_control, robocasa.step_economy; their plumbing is tested in
test_robocasa_motion_switches, the file's difference from configs/robocasa.json in test_config
RoboCasaConfigFileTests). Here: the worker receives the horizon and all four switches, the catalogue publishes the
speed fields, the step economy, the step parts and the estimates without prose gaps, and a program runs through the
Workbench on the fixture kitchen under the official horizon with effective_speed, final_hold_steps and per-stage
native steps in the receipt. CPU only.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from auriga.robot.backends.robocasa import termination, worker
from test_config import robocasa_file
CONDITION = 'robocasa-horizon.json'


class Phase2ConditionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_the_worker_receives_the_horizon_and_the_four_switches(self):
        from auriga.robot.backends.factory import create_backend
        config = robocasa_file(CONDITION, self.root).with_overrides(
            {'backend': {'root': str(self.root), 'python': sys.executable}, 'run': {'task': 'OpenDrawer', 'seed': 2}})
        command = create_backend(config=config, run_dir=self.root / 'w').command()
        self.assertEqual(command[command.index('--horizon') + 1], 'official')
        self.assertEqual(command[-4:], ['--stage-step-receipts', '--preview-step-estimates', '--speed-control',
                                        '--step-economy'])
        parsed = worker.parse_args(command[command.index('-m') + 2:])
        self.assertEqual((parsed.horizon, parsed.stage_step_receipts, parsed.preview_step_estimates,
                          parsed.speed_control, parsed.step_economy), ('official', True, True, True, True))

    def test_the_catalogue_publishes_the_phase2_contract_without_prose_gaps(self):
        from auriga.apps.gateway.workbench import _robocasa_tool_specs
        from auriga.robot.backends.robocasa import motion, step_costs
        from auriga.runtime.tools.plugins import robocasa as plugin
        from test_tool_registry_prose_bounds import gaps
        config = robocasa_file(CONDITION, self.root)
        specs = _robocasa_tool_specs(config, None)
        self.assertEqual([spec.name for spec in specs], ['back_project_batch', 'query_world_map', 'robot_action',
                                                          'object_table'])
        problems = ['%s%s %s=%r' % (spec.name, path, keyword, value)
                    for spec in specs for path, keyword, value in gaps(spec.definition)]
        self.assertEqual(problems, [], '\n' + '\n'.join(problems))
        action = next(spec for spec in specs if spec.name == 'robot_action').definition
        fields = action['inputSchema']['properties']['stages']['items']['properties']
        self.assertTrue({'speed_preset', 'speed_scale'} <= set(fields))
        description = action['description']
        self.assertIn('Step economy is on', description)
        # The step parts and the cost model as the motion switches change them.
        self.assertIn(plugin.stage_steps_text(True, True), description)
        self.assertIn(step_costs.contract_text(True, True), description)
        self.assertIn(plugin.STEP_LIMIT_TEXT, description)
        # The constant base command map replaces the probe until a drive contradicts it (fail closed).
        self.assertIn('base_calibration: ' + motion.step_parts(True, True)['base_calibration'], description)
        self.assertIn(plugin.constant_map_check_text(), description)
        self.assertEqual(next(spec for spec in specs if spec.name == 'robot_action').api_version, '2.1')
        compliant = _robocasa_tool_specs(robocasa_file('robocasa.json', self.root), None)
        self.assertNotIn('speed_preset', json.dumps([spec.definition for spec in compliant]))
        self.assertEqual(next(spec for spec in compliant if spec.name == 'robot_action').api_version, '2.0')


class Phase2WorkbenchTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # The fixture kitchen has no RoboCasa install: a pinned table and registry that agree on its task's horizon.
        for patcher in (mock.patch.object(termination, 'pinned_horizons', lambda: {'OpenDrawer': 40}),
                        mock.patch.object(worker.RoboCasaAdapter, 'horizon_registry', staticmethod(lambda task: 40))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def workbench(self, *args, **kwargs):
        from test_robocasa_workbench import WorkbenchHookTests
        return WorkbenchHookTests.workbench(self, *args, **kwargs)

    async def test_a_program_runs_with_its_speed_and_the_final_hold_under_the_official_horizon(self):
        from test_robocasa_workbench import WorkbenchHookTests
        workbench, session, _, _ = await WorkbenchHookTests.start(self, CONDITION)
        harness = workbench.harness
        self.assertEqual(harness.capabilities['action_budget'], {'native_step_limit': 40,
                                                                 'source': 'robocasa_dataset_registry_horizon'})
        correlation = dict(thread_id='thread', turn_id='turn', tool_call_id='plan')
        self.assertTrue(harness.invoke('task_plan', {'operation': 'submit', 'plan': 'move', 'ledger': []}, correlation,
                                       role='actor').success)
        stages = [{'kind': 'move_relative', 'delta_m': [0.0, 0.0, 0.05], 'speed_preset': 'fast'},
                  {'kind': 'wait', 'steps': 2}]
        response = harness.invoke('robot_action', {'stages': stages}, dict(correlation, tool_call_id='act'), role='actor')
        receipt = response.data['receipt']
        self.assertEqual(receipt['status'], 'completed')
        result = receipt['primitive_result']
        self.assertEqual(result['stages'][0]['effective_speed']['speed_preset'], 'fast')
        self.assertNotIn('effective_speed', result['stages'][1])
        self.assertEqual(result['final_hold_steps'], 0)          # the fixture executor owes no hold
        self.assertEqual(sum(row['native_steps'] for row in result['stages']), receipt['executed_native_steps'])
        schema = next(tool for tool in workbench.actor_tools() if tool['name'] == 'robot_action')
        self.assertIn('speed_preset', json.dumps(schema))


if __name__ == '__main__':
    unittest.main()
