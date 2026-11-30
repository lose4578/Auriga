"""configs/robocasa-dev.json, the development condition: the Phase-2 condition with the version 2 public task rules and
carry safety; the early stop of failing motions (robocasa.motion_early_stop) stays off.

Each package has its own tests (test_robocasa_task_rules, test_robocasa_carry_safety, test_robocasa_early_stop), the
file's difference from configs/robocasa-horizon.json is pinned in test_config RoboCasaConfigFileTests and its startup
payload in test_robocasa_identity_render DevPayloadTests. Here: the worker receives the horizon and every executor
switch of the condition and no --motion-early-stop, and the robot_action contract states carry safety after the step
economy (api_version 2.2) and neither the early stop nor its stage field; carry safety and the early stop together on
the real MotionExecutor and StageRunner, as a single-switch arm on top of the condition would combine them (a twist on a
held object reports carry safety's decision and no ratchet plan, in preview and execute, while a twist on a fixture
handle ratchets and reports its plan; a creeping motion with an object in the jaws stops early, backs off with the jaws
closed and keeps reporting the grasp, while a slow held motion that arrives is left alone at normal and faster speed);
and a program with carry safety's stage field through the Workbench on the fixture kitchen under the official horizon
and the version 2 rules, where the early stop's stage field is refused. CPU only.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from auriga.robot.backends.robocasa import stages as S
from auriga.robot.backends.robocasa import worker
from auriga.robot.backends.robocasa.stages import StageRunner
from robocasa_motion_sim import sim_executor
from test_config import robocasa_file
from test_robocasa_carry_safety import CLOSE, CLOSE_STAGE, GRASP, CarrySim, executor, run

CONDITION = 'robocasa-dev.json'
EXECUTOR_FLAGS = ['--stage-step-receipts', '--preview-step-estimates', '--speed-control', '--step-economy',
                  '--carry-safety']


class DevConditionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_the_worker_receives_the_horizon_and_every_executor_switch(self):
        from auriga.robot.backends.factory import create_backend
        config = robocasa_file(CONDITION, self.root).with_overrides(
            {'backend': {'root': str(self.root), 'python': sys.executable}, 'run': {'task': 'OpenDrawer', 'seed': 2}})
        command = create_backend(config=config, run_dir=self.root / 'w').command()
        self.assertEqual(command[command.index('--horizon') + 1], 'official')
        self.assertEqual(command[-len(EXECUTOR_FLAGS):], EXECUTOR_FLAGS)
        self.assertNotIn('--motion-early-stop', command)
        parsed = worker.parse_args(command[command.index('-m') + 2:])
        self.assertEqual((parsed.horizon, parsed.stage_step_receipts, parsed.preview_step_estimates,
                          parsed.speed_control, parsed.step_economy, parsed.carry_safety, parsed.motion_early_stop),
                         ('official', True, True, True, True, True, False))

    def test_the_contract_states_carry_safety_after_the_step_economy_and_no_early_stop(self):
        from auriga.apps.gateway.workbench import _robocasa_tool_specs
        from auriga.runtime.tools.plugins import robocasa as plugin
        action = next(spec for spec in _robocasa_tool_specs(robocasa_file(CONDITION, self.root), None)
                      if spec.name == 'robot_action')
        self.assertEqual(action.api_version, '2.2')
        description = action.definition['description']
        positions = [description.index(text) for text in ('Step economy is on', plugin.carry_safety_description())]
        self.assertEqual(positions, sorted(positions))
        self.assertNotIn(plugin.early_stop_text(), description)
        self.assertNotIn('Early stop is on.', description)
        # The step parts as speed control, step economy and carry safety change them.
        self.assertIn(plugin.stage_steps_text(True, True, True), description)
        fields = action.definition['inputSchema']['properties']['stages']['items']['properties']
        self.assertLessEqual({'speed_preset', 'speed_scale', 'accept_insecure_grasp'}, set(fields))
        self.assertNotIn('slow_progress', fields['stall_guard']['properties'])
        # chunk_deg: carry safety's rule for a held object, without the early stop's ratchet cost.
        chunk = fields['chunk_deg']['description']
        self.assertIn('Carry safety: a twist that starts', chunk)
        self.assertNotIn(plugin.ratchet_cost_text(), chunk)


class CreepCarrySim(CarrySim):
    """CarrySim whose grip site moves ``creep`` of each commanded delta (half of it before) once past world x
    ``creep_from``: an object carried slowly along something."""

    def __init__(self, widths, creep_from, creep):
        super().__init__(widths)
        self.creep_from, self.creep = creep_from, creep

    def step(self, action):
        a = np.asarray(action, float).copy()
        if self.p[0] >= self.creep_from:
            a[0:6] *= self.creep / 0.5
        super().step(a)


class BothSwitchesTests(unittest.TestCase):
    """robocasa.carry_safety and robocasa.motion_early_stop on the same executor: no condition file sets both, but the
    early stop remains a switch that an arm on top of the development condition can turn on."""

    def held(self, grip_target='object', widths=(GRASP,) * 2000):
        ex, sim = executor(CLOSE + list(widths), motion_early_stop=True)
        run(ex, dict(CLOSE_STAGE, grip_target=grip_target))
        return ex, sim

    def test_a_held_twist_reports_carry_safetys_decision_and_a_handle_twist_its_ratchet_plan(self):
        ex, sim = self.held()
        before = len(sim.grippers)
        stage = run(ex, {'kind': 'twist', 'angle_deg': 120})['stages'][0]
        self.assertTrue(all(command > 0 for command in sim.grippers[before:]))       # the jaws never opened
        self.assertEqual(stage['ratchet'], dict(applied=False, reason='object_held', chunk_deg=S.TWIST_CHUNK_DEG,
                                                chunk_deg_given=False, turn='continuous', finger_opening_m=GRASP))
        self.assertNotIn('rounds_deg', stage)
        ex, sim = self.held('fixture_handle')
        before = len(sim.grippers)
        stage = run(ex, {'kind': 'twist', 'angle_deg': 120})['stages'][0]
        self.assertTrue(any(command < 0 for command in sim.grippers[before:]))       # the ratchet opened on the knob
        self.assertIn('rounds_deg', stage)
        self.assertEqual((stage['ratchet']['chunks'], stage['ratchet']['chunk_deg']), (2, S.TWIST_CHUNK_DEG))
        self.assertNotIn('applied', stage['ratchet'])

    def test_the_preview_marks_a_held_twist_and_prices_the_ratchet_plan_of_a_handle_twist(self):
        from test_robocasa_stages import _PreviewKinematics
        ex, _ = self.held(widths=(GRASP,) * 20)
        ex.kin = _PreviewKinematics()
        runner = StageRunner(ex)
        runner.step_estimates = True
        rows = runner.preview([{'kind': 'twist', 'angle_deg': 120},
                               dict(CLOSE_STAGE, grip_target='fixture_handle'),
                               {'kind': 'twist', 'angle_deg': 120}])['stages']
        self.assertEqual(rows[0]['ratchet'], dict(applied=False, reason='object_held', turn='continuous',
                                                  predicted=True))
        self.assertNotIn('chunks', rows[0]['estimate_terms'][0])                     # priced as one turn
        plan = rows[2]['ratchet']
        self.assertEqual((plan['chunks'], plan['chunk_deg']), (2, S.TWIST_CHUNK_DEG))
        self.assertEqual((plan['estimated_native_steps'], plan['estimated_native_steps_range']),
                         (rows[2]['estimated_native_steps'], rows[2]['estimated_native_steps_range']))

    def test_a_creeping_motion_with_an_object_in_the_jaws_stops_early_and_keeps_reporting_the_grasp(self):
        def move(early_stop):
            sim = CreepCarrySim(CLOSE + [GRASP] * 2000, creep_from=0.6, creep=0.008)
            ex = sim_executor(sim, carry_safety=True, motion_early_stop=early_stop,
                              pose=lambda q: (sim.p.copy(), sim.R.copy()))
            ex.tcp = lambda: (sim.p.copy(), sim.R.copy())
            self.assertTrue(run(ex, CLOSE_STAGE)['stages'][0]['holding_likely'])
            before = len(sim.grippers)
            stage = run(ex, {'kind': 'move_relative', 'delta_m': [0.3, 0.0, 0.0]})['stages'][0]
            return stage, sim.grippers[before:]
        plain, grippers = move(False)
        self.assertEqual((plain['reason'], plain['steps']), ('step_limit', 300))
        stopped, grippers = move(True)
        self.assertEqual((stopped['reason'], stopped['stall_guard']['fired_by']),
                         ('blocked_or_stalled', 'slow_progress'))
        self.assertEqual(stopped['steps'], stopped['stall_guard']['overdue_after_steps'])
        self.assertIn('backoff', stopped)
        self.assertTrue(all(command > 0 for command in grippers))                     # the jaws stayed closed
        for row in (plain, stopped):
            self.assertEqual((row['grip']['finger_opening_m'], row['grip']['loss_reports']), (GRASP, 0))

    def test_a_slow_held_motion_that_arrives_is_not_stopped_at_normal_or_faster_speed(self):
        # A held 0.3 m move_relative that creeps after its first 0.1 m arrives after 257 to 271 control steps without
        # the early stop. Bounded by 1 / speed_scale, 'faster' would stop it at 84 steps (125 x 0.667); projected to a
        # zero residual instead of the tolerance, normal speed would stop the slower one at 125. The residual the guide
        # states (Early stop of failing motions): a motion arriving within about 30 steps of its 300-step cap can still
        # be stopped, not monotonically in its arrival (at 'faster' creep 0.0223 arrives after 271 steps and is
        # stopped, 0.0225 after 268 and is not).
        def move(creep, early_stop, preset):
            sim = CreepCarrySim(CLOSE + [GRASP] * 3000, creep_from=0.6, creep=creep)
            ex = sim_executor(sim, carry_safety=True, motion_early_stop=early_stop,
                              pose=lambda q: (sim.p.copy(), sim.R.copy()))
            ex.tcp = lambda: (sim.p.copy(), sim.R.copy())
            ex.speed_control = True
            run(ex, CLOSE_STAGE)
            return run(ex, {'kind': 'move_relative', 'delta_m': [0.3, 0.0, 0.0], 'speed_preset': preset})['stages'][0]
        for preset in ('normal', 'faster'):
            for creep in (0.0225, 0.0235):
                with self.subTest(preset=preset, creep=creep):
                    plain = move(creep, False, preset)
                    self.assertTrue(plain['ok'])
                    self.assertGreater(plain['steps'], 250)
                    self.assertEqual(move(creep, True, preset), plain)
        for preset, creep, arrives in (('normal', 0.0205, 298), ('faster', 0.0223, 271)):
            with self.subTest(residual=preset, creep=creep):
                plain, stopped = move(creep, False, preset), move(creep, True, preset)
                self.assertEqual((plain['ok'], plain['steps']), (True, arrives))
                self.assertEqual((stopped['ok'], stopped['stall_guard']['fired_by']), (False, 'slow_progress'))


class Python310WorkerTests(unittest.TestCase):
    """The worker subprocess under the RoboCasa interpreter (Python 3.10) with the condition's executor switches, behind
    the real backend and Harness: the flags reach it, and carry safety's stage field passes its check."""

    @classmethod
    def setUpClass(cls):
        from test_robocasa_backend import python310
        cls.python, reason = python310()
        if reason:
            raise unittest.SkipTest(reason)

    def test_the_executor_switches_reach_the_worker(self):
        from test_robocasa_backend import FixtureWorker, stage_action
        switches = dict(stage_step_receipts=True, preview_step_estimates=True, speed_control=True, step_economy=True,
                        carry_safety=True)
        fixture = FixtureWorker(self, python=self.python, robocasa=switches)
        harness = fixture.harness()
        self.assertEqual((fixture.command[0], fixture.command[-len(EXECUTOR_FLAGS):]), (self.python, EXECUTOR_FLAGS))
        receipt = harness.execute(stage_action(harness, "py310-dev", [
            {"kind": "move_relative", "delta_m": [0.0, 0.0, 0.05]},
            {"kind": "wait", "steps": 2, "accept_insecure_grasp": True}]))["receipt"]
        self.assertEqual(receipt["status"], "completed")
        result = receipt["primitive_result"]
        self.assertEqual(result["ignored_fields"], [dict(stage=1, field="accept_insecure_grasp",
                                                         reason="applies only to base")])
        self.assertEqual(sum(row["native_steps"] for row in result["stages"]), receipt["executed_native_steps"])


class DevWorkbenchTests(unittest.IsolatedAsyncioTestCase):
    def workbench(self, *args, **kwargs):
        from test_robocasa_workbench import WorkbenchHookTests
        return WorkbenchHookTests.workbench(self, *args, **kwargs)

    async def test_a_program_with_carry_safetys_field_runs_under_the_horizon_and_the_version_2_rules(self):
        from auriga.cortex.context.public_task_rules import robocasa_public_task_rules
        from test_robocasa_workbench import WorkbenchHookTests
        workbench, _, prompt, manifest = await WorkbenchHookTests.start(self, CONDITION)
        harness = workbench.harness
        rules = robocasa_public_task_rules('OpenDrawer', 'v2')
        self.assertEqual(prompt.count(rules['text']), 1)
        self.assertEqual(manifest['public_task_rules'], rules)
        self.assertEqual(harness.capabilities['action_budget']['native_step_limit'], 750)
        self.assertEqual(harness.robot.command[-len(EXECUTOR_FLAGS):], EXECUTOR_FLAGS)
        tools = {tool['name']: tool for tool in manifest['tool_catalog']['tools']}
        self.assertEqual(tools['robot_action']['api_version'], '2.2')
        correlation = dict(thread_id='thread', turn_id='turn', tool_call_id='plan')
        self.assertTrue(harness.invoke('task_plan', {'operation': 'submit', 'plan': 'move', 'ledger': []}, correlation,
                                       role='actor').success)
        # The early stop is off: the tool schema refuses its stage field stall_guard.slow_progress before anything
        # moves.
        from auriga.core.tool_errors import ToolInputError
        with self.assertRaises(ToolInputError) as raised:
            harness.invoke('robot_action', {'stages': [{'kind': 'move_relative', 'delta_m': [0.0, 0.0, 0.05],
                                                        'stall_guard': {'slow_progress': False}}]},
                           dict(correlation, tool_call_id='refused'), role='actor')
        self.assertEqual(raised.exception.code, 'invalid_tool_arguments')
        self.assertIn('/stages/0/stall_guard', raised.exception.field_path)
        self.assertEqual(harness.robot.adapter.native_steps, 0)
        # Carry safety's stage field passes the tool schema, the handler and the worker: accept_insecure_grasp ignored
        # on a wait, as on any stage kind it does not act on.
        stages = [{'kind': 'move_relative', 'delta_m': [0.0, 0.0, 0.05]},
                  {'kind': 'wait', 'steps': 2, 'accept_insecure_grasp': True}]
        receipt = harness.invoke('robot_action', {'stages': stages}, dict(correlation, tool_call_id='act'),
                                 role='actor').data['receipt']
        self.assertEqual(receipt['status'], 'completed')
        result = receipt['primitive_result']
        self.assertEqual(result['ignored_fields'], [dict(stage=1, field='accept_insecure_grasp',
                                                         reason='applies only to base')])
        self.assertEqual(sum(row['native_steps'] for row in result['stages']), receipt['executed_native_steps'])
        self.assertEqual(receipt['action_budget']['native_steps_remaining'], 750 - receipt['executed_native_steps'])


if __name__ == '__main__':
    unittest.main()
