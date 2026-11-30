"""Cross-branch regressions for the W3 motion, W3 gripper/wait and W4 budget switches.

Each switch is its own condition, but a config may enable several; these tests
pin the places where two switches touch the same request: the gripper
until-still lowering against the motion extensions' stage row map and line
waypoints, and the until-still execution loop against the motion receipts.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import time
import unittest

from auriga.robot.backends.robocoliseum.contract import wait_definition as base_wait_definition
from auriga.runtime.actions import robocoliseum as g2_tool
from test_robocoliseum_motion_extensions import D, CartesianKinematics, IntegrationCase, observed

ALL_ON = dict(ik_seeds='multi', ik_alternatives=True, gripper_center_reference=True, cartesian_line_path=True,
              gripper_until_still=True, wait_until_check=True, stage_budget='checks', evaluator_semantics_notes=True)
QUAT = [0, 0, 0, 1]


def drive(harness, args, left_position, identifier='x'):
    """Run one robot_action while a fake native loop confirms every row at a fixed left flange position."""
    bridge = harness.robot.bridge
    rows = []
    with ThreadPoolExecutor() as pool:
        future = pool.submit(harness.invoke, 'robot_action', args, {'tool_call_id': identifier}, role='actor')
        while not future.done():
            if bridge._pending is None:
                time.sleep(.0005)
                continue
            rows.append(bridge.next_command()['result'])
            bridge.mark_sent()
            bridge.receive(observed(left=left_position))
        return future.result(timeout=20).data, rows


class CatalogueTests(IntegrationCase):
    def test_all_switches_off_keep_both_tool_definitions(self):
        harness = self.make_harness(self)
        action = harness.tool_registry.spec('robot_action', role='actor').definition
        wait = harness.tool_registry.spec('robot_wait', role='actor').definition
        self.assertEqual(action, g2_tool.definition(None))
        self.assertEqual(wait, base_wait_definition(harness.config.robocoliseum.action_timeout_s))

    def test_all_switches_on_expose_every_option_once(self):
        harness = self.make_harness(self, **ALL_ON)
        schema = harness.tool_registry.spec('robot_action', role='actor').definition['inputSchema']
        for name in ('ik_seeds', 'max_alternatives', 'alternative_z_offsets_m', 'alternative_tilt_deg',
                     'alternative_yaw_deg', 'eef_reference', 'path', 'line_max_step_m', 'line_max_step_rad',
                     'line_max_deviation_m'):
            self.assertIn(name, schema['properties'])
        self.assertIn('until_still', schema['properties']['stages']['items']['properties'])
        wait = harness.tool_registry.spec('robot_wait', role='actor').definition['inputSchema']
        self.assertIn('checks', wait['properties'])


class UntilStillWithMotionTests(IntegrationCase):
    def test_line_waypoints_shift_the_until_still_segment_to_its_compiled_rows(self):
        harness = self.make_harness(self, cartesian_line_path=True, gripper_until_still=True)
        stages = [dict(kind='move', arm='left', position_m=[.4, .2, .7], quaternion_xyzw=QUAT),
                  dict(kind='gripper', arm='left', gripper_rad=0, until_still=dict(max_rows=5))]
        data = g2_tool_invoke(harness, dict(observation_id=harness.latest['observation_id'], path='line',
                                            line_max_step_m=.025, stages=stages))
        self.assertEqual(data['status'], 'planned')
        self.assertGreater(data['preview']['line_path']['waypoints_per_row'][0], 1)
        jaw = [row[0] for row in data['preview']['command']['left_effector']]
        closing = [index for index, value in enumerate(jaw) if value == 0]
        # The segment covers exactly the compiled rows that carry the close target.
        self.assertEqual(data['preview']['gripper_until_still'][0]['native_rows'], [closing[0], closing[-1] + 1])
        self.assertEqual(len(closing), 5)

    def test_until_still_rows_count_in_the_alternatives_stage_map(self):
        kinematics = CartesianKinematics(reachable=lambda side, target, seed: target[2] >= .83)
        harness = self.make_harness(self, kinematics, ik_alternatives=True, gripper_until_still=True)
        stages = [dict(kind='gripper', arm='left', gripper_rad=0, until_still=dict(max_rows=3)),
                  dict(kind='move', arm='left', position_m=[.4, .2, .78], quaternion_xyzw=QUAT)]
        data = g2_tool_invoke(harness, dict(observation_id=harness.latest['observation_id'], stages=stages,
                                            max_alternatives=1))
        self.assertEqual((data['status'], data['physics_advanced']), ('failed', False))
        [report] = data['alternatives']
        self.assertEqual((report['row'], report['stage'], report['arm']), (3, 1, 'left'))
        self.assertIsNone(harness.robot.bridge._pending)

    def test_until_still_execution_keeps_the_gripper_centre_receipt(self):
        harness = self.make_harness(self, gripper_center_reference=True, gripper_until_still=True)
        stages = [dict(kind='move', arm='left', position_m=[.4, .2, .8], quaternion_xyzw=QUAT),
                  dict(kind='gripper', arm='left', gripper_rad=0, until_still={})]
        args = dict(mode='direct', observation_id=harness.latest['observation_id'], eef_reference='gripper_center',
                    stages=deepcopy(stages))
        # The flange settles 2 mm short of the converted target; the jaw never moves (-0.5 rad measured).
        data, rows = drive(harness, args, (.4, .2, .8 - D + .002))
        receipt = data['receipt']
        self.assertEqual(receipt['gripper_until_still'][0]['verdict'], 'holding')
        self.assertLess(len(rows), len(data['request']['command']['left_arm']['values']))  # unused rows skipped
        self.assertEqual(receipt['eef_reference']['point'], 'gripper_center')
        self.assertAlmostEqual(receipt['reference_point_residuals']['left']['position_error_m'], .002)


def g2_tool_invoke(harness, args):
    return harness.invoke('robot_action', args, {'tool_call_id': 'p'}, role='actor').data


if __name__ == '__main__':
    unittest.main()
