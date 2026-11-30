"""robocoliseum.chunk_dispatch: Season II counts one policy dispatch per reply carrying actions."""
from concurrent.futures import ThreadPoolExecutor
import tempfile
import unittest

from auriga.core.config import Config
from auriga.robot.backends.robocoliseum.backend import RobotBackend
from auriga.robot.backends.robocoliseum import dispatch_budget
from auriga.robot.backends.robocoliseum.contract import FRAME, TCP
from auriga.robot.backends.robocoliseum.protocol import Bridge, BridgeError
from test_robocoliseum_backend import Kinematics
from test_robocoliseum_protocol import command, request


def backend(test, **options):
    temporary = tempfile.TemporaryDirectory()
    test.addCleanup(temporary.cleanup)
    config = Config.from_dict({"robocoliseum": options})
    bridge = Bridge()
    bridge.connect()
    bridge.receive(request())
    robot = RobotBackend(config=config, run_dir=temporary.name, bridge=bridge,
                         kinematics=Kinematics(), observation_profile="rgbd_proprio_calibrated_v1")
    test.addCleanup(robot.close)
    robot.start()
    return robot


def action(count, settle=0):
    value = dict(type="RoboColiseumAction", action_id="action-chunk", based_on_observation_id="obs-test",
                 mode="absolute", frame_id=FRAME, tcp_config_id=TCP, command=command(count), timeout_s=2.)
    if settle:
        value["max_settle_rows"] = settle
    return value


def serve(robot, replies, *, actual=None, done_on=None):
    """Fake native loop: answer ``replies`` requests; the reply index ``done_on`` ends the episode."""
    wires = []
    for index in range(replies):
        wires.append(robot.bridge.next_command()["result"])
        robot.bridge.mark_sent()
        incoming = request(done=index == done_on)
        if actual is not None:
            incoming["params"]["states"]["arm_joint_states"] = list(actual)
        robot.bridge.receive(incoming)
    return wires


class ChunkDispatchTests(unittest.TestCase):
    def test_default_sends_one_row_per_reply_and_counts_each_dispatch(self):
        robot = backend(self)
        with ThreadPoolExecutor() as pool:
            output = pool.submit(robot.execute, action(3))
            wires = serve(robot, 3)
            receipt = output.result(timeout=2)
        self.assertEqual([len(wire["left_arm"]["values"]) for wire in wires], [1, 1, 1])
        self.assertEqual((receipt["status"], receipt["completed_native_steps"]), ("completed", 3))
        self.assertNotIn("dispatches_used", receipt)
        self.assertEqual((robot.bridge.dispatches, robot.bridge.confirmed_rows), (3, 3))

    def test_route_is_one_reply_and_one_dispatch(self):
        robot = backend(self, chunk_dispatch=True)
        with ThreadPoolExecutor() as pool:
            output = pool.submit(robot.execute, action(40))
            wires = serve(robot, 1)
            receipt = output.result(timeout=2)
        self.assertEqual(len(wires[0]["left_arm"]["values"]), 40)
        self.assertEqual(len(wires[0]["right_effector"]), 40)
        self.assertEqual((receipt["status"], receipt["completed_native_steps"], receipt["dispatches_used"]),
                         ("completed", 40, 1))
        self.assertEqual(receipt["stop_granularity"], "chunk")
        self.assertEqual(receipt["dispatched_chunks"], [dict(first_row=0, rows=40, phase="requested_route", acknowledged=True)])
        self.assertEqual(robot.bridge.confirmed_rows, 40)

    def test_settle_rows_follow_as_one_hold_chunk_only_when_targets_missed(self):
        robot = backend(self, chunk_dispatch=True)
        with ThreadPoolExecutor() as pool:
            output = pool.submit(robot.execute, action(10, settle=20))
            wires = serve(robot, 2, actual=[.5]*14)  # far from the 0 rad target
            receipt = output.result(timeout=2)
        self.assertEqual([len(wire["left_arm"]["values"]) for wire in wires], [10, 20])
        self.assertEqual((receipt["dispatches_used"], receipt["settling"]["executed_native_rows"]), (2, 20))
        self.assertEqual(receipt["status"], "partial")
        robot = backend(self, chunk_dispatch=True)
        with ThreadPoolExecutor() as pool:
            output = pool.submit(robot.execute, action(10, settle=20))
            serve(robot, 1)
            receipt = output.result(timeout=2)
        self.assertEqual((receipt["status"], receipt["dispatches_used"]), ("completed", 1))

    def test_episode_end_mid_chunk_reports_an_upper_bound(self):
        robot = backend(self, chunk_dispatch=True)
        ended = []
        robot.on_episode_end = ended.append
        with ThreadPoolExecutor() as pool:
            output = pool.submit(robot.execute, action(30))
            serve(robot, 1, done_on=0)
            receipt = output.result(timeout=2)
        self.assertEqual((receipt["status"], receipt["reason"]), ("partial", "native_episode_ended"))
        self.assertTrue(receipt["native_rows_are_upper_bound"])
        self.assertTrue(ended[0]["native_action_count_is_upper_bound"])

    def test_gripper_until_still_is_refused(self):
        robot = backend(self, chunk_dispatch=True)
        value = action(2)
        value["gripper_until_still"] = dict(stages=[])
        receipt = robot.execute(value)
        self.assertEqual(receipt["reason"], "g2_gripper_until_still_unavailable_with_chunk_dispatch")
        self.assertEqual(robot.bridge.dispatches, 0)


class ChunkHoldTests(unittest.TestCase):
    def test_finalization_hold_is_chunked_and_capped_in_dispatches(self):
        robot = backend(self, chunk_dispatch=True, hold_chunk_rows=50)
        with ThreadPoolExecutor() as pool:
            hold = pool.submit(robot.hold_until_native_terminal, lambda: False, 5, max_rows=120)
            wires = serve(robot, 3)
            with self.assertRaisesRegex(BridgeError, "terminal_hold_cap_reached"):
                robot.bridge.next_command()
            result = hold.result(timeout=2)
        self.assertEqual([len(wire["left_arm"]["values"]) for wire in wires[:3]], [50, 50, 50])
        self.assertTrue(all("episode_done" not in wire for wire in wires))
        self.assertEqual((result["status"], result["max_rows"], robot.bridge.dispatches), ("cap_reached", 120, 3))

    def test_finalize_episode_done_asks_genie_to_end_after_one_hold_chunk(self):
        robot = backend(self, chunk_dispatch=True, hold_chunk_rows=60, finalize_episode_done=True)
        with ThreadPoolExecutor() as pool:
            hold = pool.submit(robot.hold_until_native_terminal, lambda: False, 5)
            wires = serve(robot, 1, done_on=0)
            result = hold.result(timeout=2)
        self.assertTrue(wires[0]["episode_done"])
        self.assertEqual(len(wires[0]["left_arm"]["values"]), 60)
        self.assertEqual((result["status"], result["hold_rows"], robot.bridge.dispatches), ("completed", 60, 1))

    def test_finalize_episode_done_needs_chunk_dispatch(self):
        robot = backend(self, finalize_episode_done=True)
        self.assertFalse(robot.bridge.hold_episode_done)
        self.assertEqual(len(robot._hold_row()["left_arm"]["values"]), 1)


class DispatchBudgetTextTests(unittest.TestCase):
    def test_baseline_matches_genie_policy_budget(self):
        # hang_cups_on_cup_tree (Genie 3.6 evaluate_ret): StepOut 450 -> 12, 750 -> 20.
        self.assertEqual([dispatch_budget.baseline(step) for step in (450, 750, 29, 1500)], [12, 20, 1, 40])

    def test_paragraph_lists_baselines_only_when_limits_are_supplied(self):
        self.assertNotIn("this episode", dispatch_budget.instructions(None))
        self.assertIn("in stage order: 12, 20.", dispatch_budget.instructions("[450,750]"))
        self.assertIn("in stage order: 12.", dispatch_budget.instructions('[{"limit_steps":450,"stages":[300,150]}]'))


if __name__ == "__main__":
    unittest.main()
