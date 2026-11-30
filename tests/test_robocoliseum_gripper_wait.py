"""W3 G2 gripper until-still verdicts and official-check waits (default-off switches)."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import tempfile
import time
import unittest

from auriga.core.config import Config
from auriga.core.storage.store import Store
from auriga.robot.backends.robocoliseum import RobotBackend
from auriga.robot.backends.robocoliseum.check_wait import check_steps, plan, report, rows_until_check
from auriga.robot.backends.robocoliseum.contract import wait_definition as base_wait_definition
from auriga.robot.backends.robocoliseum.protocol import Bridge
from auriga.runtime.actions.robocoliseum import definition
from auriga.runtime.harness import Harness
from test_robocoliseum_backend import Kinematics
from test_robocoliseum_protocol import command, request


def config(**robocoliseum):
    return Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
        'features': {'observation_profile': 'rgbd_proprio_calibrated_v1', 'external_perception': False,
                     'object_table': False, 'scene3d': False, 'completion_guidance': 'none', 'default_task_notes': False},
        'robocoliseum': robocoliseum})


class CheckCadenceTests(unittest.TestCase):
    def test_rows_follow_native_step_counter(self):
        # PiEnv.step checks when current_step % 30 == 0, before that row is applied.
        for confirmed, checks, rows in ((0, 1, 30), (1, 1, 29), (29, 1, 1), (30, 1, 30), (31, 1, 29),
                                        (0, 2, 60), (59, 2, 31), (17, 8, 223)):
            with self.subTest(confirmed=confirmed, checks=checks):
                self.assertEqual(rows_until_check(confirmed, checks), rows)
        self.assertEqual(check_steps(31, 3), [60, 90, 120])
        for bad in ((-1, 1), (0, 0), (0, 9), (1.0, 1), (0, True)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_steps(*bad)

    def test_report_counts_only_checks_whose_row_was_confirmed(self):
        planned = plan(7, 2)
        self.assertEqual((planned['planned_rows'], planned['check_native_steps']), (53, [30, 60]))
        self.assertEqual(report(planned, 59, 52)['checks_completed'], 1)
        self.assertEqual(report(planned, 60, 53)['checks_completed'], 2)
        self.assertEqual(report(planned, 29, 22)['checks_completed'], 0)


class HarnessCase(unittest.TestCase):
    def harness(self, **robocoliseum):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        selected = config(**robocoliseum)
        bridge = Bridge(); bridge.connect(); bridge.receive(request())
        backend = RobotBackend(config=selected, run_dir=Path(directory.name)/'robot', bridge=bridge, kinematics=Kinematics())
        store = Store(Path(directory.name)/'store', dict(run_id='r', episode_id='ep', env_instance_id='env', env_generation=1))
        self.addCleanup(store.close); self.addCleanup(backend.close)
        harness = Harness(store, backend, config=selected)
        backend.on_episode_end = harness._native_progress
        harness.start()
        return harness

    def drive(self, harness, tool, args, identifier, right_jaw=lambda row: -.5, terminal_at=None, stop_at=None):
        """Run one tool call while a fake native loop confirms rows; row k (1-based) reports right_jaw(k)."""
        bridge, wires = harness.robot.bridge, []
        with ThreadPoolExecutor() as pool:
            future = pool.submit(harness.invoke, tool, args, {'tool_call_id': identifier}, role='actor')
            while not future.done():
                if bridge._pending is None:
                    time.sleep(.0005)
                    continue
                wires.append(bridge.next_command()['result'])
                bridge.mark_sent()
                if stop_at is not None and len(wires) == stop_at:
                    break  # Leave this row unacknowledged (fault injection).
                incoming = request(done=terminal_at is not None and len(wires) == terminal_at)
                incoming['params']['states']['gripper_states'] = [-.5, right_jaw(len(wires))]
                bridge.receive(incoming)
            return future.result(timeout=20), wires


def trace(harness, receipt):
    import json
    return json.loads(harness.store.resolve_artifact(receipt['dispatched_trace_ref'])[1])


class SwitchOffTests(HarnessCase):
    def test_catalogue_is_unchanged_when_off(self):
        harness = self.harness()
        wait = harness.tool_registry.spec('robot_wait', role='actor').definition
        self.assertEqual(wait, base_wait_definition(harness.config.robocoliseum.action_timeout_s))
        action = harness.tool_registry.spec('robot_action', role='actor').definition
        self.assertEqual(action, definition(harness.config.robocoliseum))
        self.assertEqual(action, definition(None))
        self.assertNotIn('until_still', action['inputSchema']['properties']['stages']['items']['properties'])
        self.assertNotIn('checks', wait['inputSchema']['properties'])

    def test_on_switch_inputs_are_rejected_when_off_without_rows(self):
        harness = self.harness()
        with self.assertRaises(ValueError):
            harness.invoke('robot_action', dict(mode='direct', observation_id=harness.latest['observation_id'],
                stages=[dict(kind='gripper', arm='right', gripper_rad=0, until_still={})]), {'tool_call_id': 'x'}, role='actor')
        with self.assertRaises(ValueError):
            harness.invoke('robot_wait', dict(observation_id=harness.latest['observation_id'], checks=1),
                           {'tool_call_id': 'y'}, role='actor')
        with self.assertRaisesRegex(ValueError, 'g2_wait_checks_not_enabled'):
            harness.robot.compile_action('wait', dict(observation_id='o', checks=1), {}, harness.capabilities)
        self.assertEqual(harness.robot.bridge.confirmed_rows, 0)
        self.assertIsNone(harness.robot.bridge._pending)

    def test_plain_stages_preview_identically_with_switch_on(self):
        stages = [dict(kind='gripper', arm='right', gripper_rad=0, hold_steps=3),
                  dict(kind='gripper', arm='right', gripper_rad=-.5, hold_steps=2)]
        previews = []
        for on in (False, True):
            harness = self.harness(gripper_until_still=on, wait_until_check=on)
            data = harness.invoke('robot_action', dict(observation_id=harness.latest['observation_id'], stages=deepcopy(stages)),
                                  {'tool_call_id': 'p'}, role='actor').data
            previews.append({key: value for key, value in data['preview'].items()})
            self.assertNotIn('gripper_until_still', harness.store.read_state('g2_plan', data['plan_id'])['actions'][0])
        self.assertEqual(previews[0], previews[1])


class GripperUntilStillTests(HarnessCase):
    def run_stages(self, stages, jaw, **kwargs):
        harness = self.harness(gripper_until_still=True)
        result, wires = self.drive(harness, 'robot_action', dict(mode='direct', observation_id=harness.latest['observation_id'],
                                   stages=stages), 'direct', right_jaw=jaw, **kwargs)
        return harness, result, wires

    def test_schema_documents_every_field(self):
        harness = self.harness(gripper_until_still=True)
        schema = harness.tool_registry.spec('robot_action', role='actor').definition
        fields = schema['inputSchema']['properties']['stages']['items']['properties']['until_still']['properties']
        self.assertEqual(set(fields), {'max_rows', 'min_rows', 'still_tolerance_rad', 'holding_min_gap_rad',
                                       'holding_max_gap_rad', 'stop_unless_holding', 'hold_checks_if_holding'})
        for name, field in fields.items():
            self.assertIn('default', field, name)
            self.assertGreater(len(field['description']), 40, name)

    def test_close_stops_when_jaw_is_still_and_reports_holding(self):
        jaw = {1: -.3, 2: -.2, 3: -.199}
        harness, result, wires = self.run_stages([
            dict(kind='gripper', arm='right', gripper_rad=0, until_still={}),
            dict(kind='gripper', arm='right', gripper_rad=-.785, hold_steps=2)], lambda k: jaw.get(k, -.6))
        receipt = result.data['receipt']
        self.assertEqual(receipt['status'], 'completed')
        self.assertEqual(len(wires), 5)  # 3 close rows, 17 skipped, then the 2-row open stage
        self.assertEqual([w['right_effector'][0][0] for w in wires], [0, 0, 0, -.785, -.785])
        verdict = receipt['gripper_until_still'][0]
        self.assertEqual((verdict['verdict'], verdict['rows_used'], verdict['still']), ('holding', 3, True))
        self.assertAlmostEqual(verdict['measured_rad'], -.199)
        self.assertAlmostEqual(verdict['gap_rad'], .199)
        self.assertIsNone(verdict['aperture_m'])
        self.assertEqual(verdict['effective']['holding_min_gap_rad'], .05)
        self.assertEqual([item['row'] for item in trace(harness, receipt)], [0, 1, 2, 20, 21])
        self.assertEqual(result.data['request']['gripper_until_still'][0]['native_rows'], [0, 20])
        self.assertEqual(harness.robot.bridge.confirmed_rows, 5)

    def test_empty_close_and_model_requested_stop(self):
        jaw = {1: -.2, 2: -.01, 3: -.008}
        for stop in (False, True):
            with self.subTest(stop_unless_holding=stop):
                _, result, wires = self.run_stages([
                    dict(kind='gripper', arm='right', gripper_rad=0, until_still=dict(stop_unless_holding=stop)),
                    dict(kind='gripper', arm='right', gripper_rad=-.785, hold_steps=2)], lambda k: jaw.get(k, -.7))
                receipt = result.data['receipt']
                self.assertEqual(receipt['gripper_until_still'][0]['verdict'], 'empty')
                if stop:
                    self.assertEqual((receipt['status'], receipt['reason'], len(wires)), ('partial', 'gripper_not_holding', 3))
                else:
                    self.assertEqual((receipt['status'], len(wires)), ('completed', 5))

    def test_thresholds_are_respected_exactly(self):
        jaw = {1: -.2, 2: -.03, 3: -.03}
        _, result, _ = self.run_stages([dict(kind='gripper', arm='right', gripper_rad=0,
                                             until_still=dict(holding_min_gap_rad=.02))], lambda k: jaw[k])
        self.assertEqual(result.data['receipt']['gripper_until_still'][0]['verdict'], 'holding')
        jaw = {1: -.6, 2: -.6}
        _, result, _ = self.run_stages([dict(kind='gripper', arm='right', gripper_rad=0,
                                             until_still=dict(holding_max_gap_rad=.4))], lambda k: jaw[k])
        verdict = result.data['receipt']['gripper_until_still'][0]
        self.assertEqual((verdict['verdict'], verdict['verdict_reason']), ('unknown', 'gap_above_holding_max_gap_rad'))
        _, result, wires = self.run_stages([dict(kind='gripper', arm='right', gripper_rad=0,
                                                 until_still=dict(max_rows=3, still_tolerance_rad=.001))],
                                           lambda k: -.5 + .1*k)
        verdict = result.data['receipt']['gripper_until_still'][0]
        self.assertEqual((verdict['verdict'], verdict['verdict_reason'], len(wires)),
                         ('unknown', 'jaw_still_moving_at_max_rows', 3))
        _, result, _ = self.run_stages([dict(kind='gripper', arm='right', gripper_rad=-.785, until_still={})],
                                       lambda k: -.7)
        self.assertEqual(result.data['receipt']['gripper_until_still'][0]['verdict_reason'], 'not_a_closing_command')
        _, result, wires = self.run_stages([dict(kind='gripper', arm='right', gripper_rad=0,
                                                 until_still=dict(min_rows=5))], lambda k: -.2)
        self.assertEqual((result.data['receipt']['gripper_until_still'][0]['rows_used'], len(wires)), (5, 5))

    def test_hold_until_check_after_holding(self):
        jaw = {1: -.3, 2: -.2, 3: -.2}
        harness, result, wires = self.run_stages([
            dict(kind='gripper', arm='right', gripper_rad=0, until_still=dict(hold_checks_if_holding=1)),
            dict(kind='gripper', arm='right', gripper_rad=0, hold_steps=1)], lambda k: jaw.get(k, -.2))
        receipt = result.data['receipt']
        hold = receipt['gripper_until_still'][0]['check_hold']
        self.assertEqual((hold['start_native_step'], hold['target_native_step'], hold['rows_waited'],
                          hold['checks_completed']), (3, 30, 27, 1))
        self.assertEqual(len(wires), 31)
        self.assertEqual([item['phase'] for item in trace(harness, receipt)].count('check_hold'), 27)
        self.assertEqual(receipt['status'], 'completed')
        self.assertEqual(result.data['plan_id'] and harness.robot.bridge.confirmed_rows, 31)

    def test_interruptions_keep_an_unknown_verdict(self):
        _, result, wires = self.run_stages([dict(kind='gripper', arm='right', gripper_rad=0, until_still={})],
                                           lambda k: -.5 + .1*k, terminal_at=2)
        verdict = result.data['receipt']['gripper_until_still'][0]
        self.assertEqual((result.data['receipt']['reason'], verdict['verdict'], verdict['verdict_reason'], verdict['rows_used']),
                         ('native_episode_ended', 'unknown', 'stage_interrupted', 2))
        # Fault injection: the second row is claimed but never confirmed before the deadline.
        harness = self.harness(gripper_until_still=True)
        result, wires = self.drive(harness, 'robot_action', dict(mode='direct', observation_id=harness.latest['observation_id'],
            timeout_s=.3, stages=[dict(kind='gripper', arm='right', gripper_rad=0, until_still={})]),
            'direct', right_jaw=lambda k: -.4, stop_at=2)
        receipt = result.data['receipt']
        self.assertEqual(receipt['status'], 'unknown')
        verdict = receipt['gripper_until_still'][0]
        self.assertEqual((verdict['verdict'], verdict['measured_rad'], verdict['rows_used']), ('unknown', None, 1))
        self.assertFalse(harness.accepting)

    def test_invalid_requests_and_horizon_move_nothing(self):
        harness = self.harness(gripper_until_still=True)
        observation = harness.latest['observation_id']
        for stage, error in ((dict(kind='gripper', arm='right', gripper_rad=0, hold_steps=2, until_still={}), 'hold_steps'),
                             (dict(kind='gripper', arm='right', gripper_rad=0, until_still=dict(min_rows=9, max_rows=3)), 'rows'),
                             (dict(kind='move', arm='right', position_m=[.4, -.2, .8], quaternion_xyzw=[0, 0, 0, 1],
                                   until_still={}), 'gripper_stage')):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                harness.invoke('robot_action', dict(observation_id=observation, stages=[stage]), {'tool_call_id': error}, role='actor')
        data = harness.invoke('robot_action', dict(observation_id=observation, stages=[dict(kind='gripper', arm='right',
            gripper_rad=0, until_still=dict(max_rows=250, hold_checks_if_holding=1))]), {'tool_call_id': 'h'}, role='actor').data
        self.assertEqual((data['status'], data['rejection_reason']),
                         ('failed', 'compiled_settle_and_check_hold_horizon_exceeds_256'))
        self.assertEqual(harness.robot.bridge.confirmed_rows, 0)
        self.assertIsNone(harness.robot.bridge._pending)


class ReviewFollowUpTests(HarnessCase):
    def drive_follow(self, harness, args, jaw):
        """Like drive, but the fake arm reaches each commanded joint row (joint stages track)."""
        bridge, wires = harness.robot.bridge, []
        with ThreadPoolExecutor() as pool:
            future = pool.submit(harness.invoke, 'robot_action', args, {'tool_call_id': 'f'}, role='actor')
            while not future.done():
                if bridge._pending is None:
                    time.sleep(.0005)
                    continue
                row = bridge.next_command()['result']
                wires.append(row)
                bridge.mark_sent()
                incoming = request()
                states = incoming['params']['states']
                states['arm_joint_states'] = list(row['left_arm']['values'][0]) + list(row['right_arm']['values'][0])
                states['gripper_states'] = [-.5, jaw(len(wires))]
                bridge.receive(incoming)
            return future.result(timeout=20), wires

    def test_segment_between_interpolated_stages_binds_native_rows(self):
        harness = self.harness(gripper_until_still=True)
        stages = [dict(kind='joint', arm='right', q_rad=[.6] + [0.]*6),
                  dict(kind='gripper', arm='right', gripper_rad=0, until_still={}),
                  dict(kind='joint', arm='right', q_rad=[0.]*7)]
        preview = harness.invoke('robot_action', dict(observation_id=harness.latest['observation_id'],
                                 stages=deepcopy(stages)), {'tool_call_id': 'p'}, role='actor').data['preview']
        start, end = preview['gripper_until_still'][0]['native_rows']
        self.assertGreater(start, 1)  # the first joint stage compiles to several native rows
        self.assertEqual(end - start, 20)
        result, wires = self.drive_follow(harness, dict(mode='direct', observation_id=harness.latest['observation_id'],
                                          stages=stages), lambda k: {start + 1: -.3, start + 2: -.2}.get(k, -.2))
        receipt = result.data['receipt']
        self.assertEqual(receipt['status'], 'completed')
        self.assertEqual(receipt['gripper_until_still'][0]['verdict'], 'holding')
        rows = [item['row'] for item in trace(harness, receipt)]
        used = receipt['gripper_until_still'][0]['rows_used']
        self.assertEqual(rows[:start + used], list(range(start + used)))
        self.assertEqual(rows[start + used], end)  # the skipped remainder is not sent
        self.assertEqual(rows[start + used:], list(range(end, end + len(rows) - start - used)))

    def test_settling_rows_are_numbered_like_the_ordinary_loop(self):
        harness = self.harness(gripper_until_still=True)
        result, _ = self.drive(harness, 'robot_action', dict(mode='direct',
            observation_id=harness.latest['observation_id'], max_settle_rows=2, gripper_tolerance_rad=.01,
            stages=[dict(kind='gripper', arm='right', gripper_rad=0, until_still=dict(max_rows=4))]),
            'settle', right_jaw=lambda k: -.2)
        receipt = result.data['receipt']
        phases = [(item['row'], item['phase']) for item in trace(harness, receipt)]
        self.assertEqual(phases, [(0, 'requested_route'), (1, 'requested_route'), (4, 'settling'), (5, 'settling')])

    def test_check_hold_reserve_counts_in_rows_timeout_policy(self):
        harness = self.harness(gripper_until_still=True, default_timeout_policy='rows')
        data = harness.invoke('robot_action', dict(observation_id=harness.latest['observation_id'], stages=[
            dict(kind='gripper', arm='right', gripper_rad=0, until_still=dict(hold_checks_if_holding=2))]),
            {'tool_call_id': 'p'}, role='actor').data
        preview = data['preview']
        self.assertEqual(preview['check_hold_reserve_rows'], 60)
        rows = 20 + 60
        self.assertEqual(preview['estimated_wall_s'], round(rows*harness.config.robocoliseum.timeout_s_per_row, 3))
        self.assertEqual(harness.store.read_state('g2_plan', data['plan_id'])['actions'][0]['timeout_s'],
                         min(300, max(60, rows*harness.config.robocoliseum.timeout_s_per_row)))

    def test_published_action_module_imports_from_actor_snapshot(self):
        import subprocess, sys
        from auriga.cortex.session.actor_source import snapshot_actor_source
        with tempfile.TemporaryDirectory() as directory:
            snapshot_actor_source(Path(directory) / 'snapshot', 'robocoliseum')
            code = ("import sys; sys.path.insert(0, sys.argv[1]); import auriga.runtime.actions.robocoliseum as m; "
                    "assert m.__file__.startswith(sys.argv[1]); m.definition(None)")
            done = subprocess.run([sys.executable, '-I', '-c', code, str(Path(directory) / 'snapshot')],
                                  capture_output=True, text=True, cwd=directory)
            self.assertEqual(done.returncode, 0, done.stderr)

    def test_until_still_schema_has_no_evaluator_internals(self):
        harness = self.harness(gripper_until_still=True)
        schema = harness.tool_registry.spec('robot_action', role='actor').definition
        text = str(schema['inputSchema']['properties']['stages']['items']['properties']['until_still']).lower()
        for word in ('pick-up', 'pickup', 'stage-start height', 'lift'):
            self.assertNotIn(word, text)


class WaitUntilCheckTests(HarnessCase):
    def test_wait_holds_until_next_check_from_confirmed_rows(self):
        harness = self.harness(wait_until_check=True)
        schema = harness.tool_registry.spec('robot_wait', role='actor').definition['inputSchema']
        self.assertEqual(schema['required'], ['observation_id'])
        self.assertEqual(schema['properties']['checks']['maximum'], 8)
        _, wires = self.drive(harness, 'robot_wait', dict(observation_id=harness.latest['observation_id'], native_steps=7), 'w7')
        self.assertEqual(len(wires), 7)
        for checks, rows, end in ((1, 23, 30), (2, 60, 90)):
            result, wires = self.drive(harness, 'robot_wait', dict(observation_id=harness.latest['observation_id'],
                                       checks=checks), f'c{checks}')
            report = result.data['receipt']['check_wait']
            self.assertEqual((len(wires), report['rows_waited'], report['end_native_step'], report['checks_completed']),
                             (rows, rows, end, checks))
            self.assertEqual(result.data['request']['hold_native_steps'], rows)
        self.assertEqual(harness.robot.bridge.confirmed_rows, 90)

    def test_terminal_ends_wait_with_honest_counts(self):
        harness = self.harness(wait_until_check=True)
        result, wires = self.drive(harness, 'robot_wait', dict(observation_id=harness.latest['observation_id'], checks=1),
                                   'c', terminal_at=12)
        report = result.data['receipt']['check_wait']
        self.assertEqual((report['rows_waited'], report['checks_completed'], report['end_native_step']), (12, 0, 12))

    def test_stale_counter_and_exclusive_arguments_are_rejected_before_motion(self):
        harness = self.harness(wait_until_check=True)
        backend = harness.robot
        with self.assertRaisesRegex(ValueError, 'not_both'):
            backend.compile_action('wait', dict(observation_id='o', checks=1, native_steps=3), {}, harness.capabilities)
        action = backend.compile_action('wait', dict(observation_id='o', checks=1), {}, harness.capabilities)
        self.assertEqual(action['check_wait']['planned_rows'], 30)
        self.drive(harness, 'robot_wait', dict(observation_id=harness.latest['observation_id'], native_steps=1), 'one')
        receipt = backend.execute(action)
        self.assertEqual((receipt['status'], receipt['reason']), ('rejected', 'g2_check_wait_counter_changed'))
        self.assertEqual(backend.bridge.confirmed_rows, 1)
        self.assertIsNone(backend.bridge._pending)


if __name__ == '__main__':
    unittest.main()
