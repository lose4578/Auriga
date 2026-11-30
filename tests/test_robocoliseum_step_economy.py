"""robocoliseum.step_economy (iteration 2, F4): settle allowance in parts under chunk dispatch, the fewer-rows text."""
from concurrent.futures import ThreadPoolExecutor
import re
import unittest

from auriga.core.config import Config
from auriga.robot.backends.robocoliseum import step_economy
from auriga.runtime.actions import robocoliseum as actions
from test_robocoliseum_chunk_dispatch import action, backend
from test_robocoliseum_protocol import request


def serve(robot, actuals):
    """Fake native loop: one reply per entry of ``actuals`` (the measured arm joints after that chunk)."""
    wires = []
    for actual in actuals:
        wires.append(robot.bridge.next_command()["result"])
        robot.bridge.mark_sent()
        incoming = request()
        incoming["params"]["states"]["arm_joint_states"] = list(actual)
        robot.bridge.receive(incoming)
    return wires


FAR, NEAR = [.5] * 14, [0.] * 14


class SettlePartsTests(unittest.TestCase):
    def test_split(self):
        self.assertEqual(step_economy.settle_parts(20, 2), [10, 10])
        self.assertEqual(step_economy.settle_parts(21, 2), [11, 10])
        self.assertEqual(step_economy.settle_parts(3, 8), [1, 1, 1])
        self.assertEqual(step_economy.settle_parts(0, 2), [])
        self.assertEqual(step_economy.settle_parts(30, 1), [30])

    def test_config_defaults_off(self):
        rc = Config().robocoliseum
        self.assertEqual((rc.step_economy, rc.step_economy_settle_parts), ("off", 2))
        with self.assertRaises(Exception):
            Config.from_dict({"robocoliseum": {"step_economy": "v2"}})
        with self.assertRaises(Exception):
            Config.from_dict({"robocoliseum": {"step_economy_settle_parts": 0}})


class ChunkSettleTests(unittest.TestCase):
    def run_action(self, actuals, **options):
        robot = backend(self, chunk_dispatch=True, **options)
        with ThreadPoolExecutor() as pool:
            output = pool.submit(robot.execute, action(10, settle=20))
            wires = serve(robot, actuals)
            receipt = output.result(timeout=2)
        return robot, wires, receipt

    def test_off_sends_the_whole_allowance_as_one_chunk(self):
        _, wires, receipt = self.run_action([FAR, NEAR])
        self.assertEqual([len(wire["left_arm"]["values"]) for wire in wires], [10, 20])
        self.assertNotIn("economy", receipt["settling"])
        self.assertEqual(receipt["status"], "completed")

    def test_on_stops_after_the_first_part_that_arrives(self):
        robot, wires, receipt = self.run_action([FAR, NEAR], step_economy="v1")
        self.assertEqual([len(wire["left_arm"]["values"]) for wire in wires], [10, 10])
        self.assertEqual(receipt["status"], "completed")
        self.assertEqual(receipt["settling"]["executed_native_rows"], 10)
        self.assertEqual(receipt["settling"]["economy"], dict(parts=[10, 10], sent_parts=1, sent_rows=10,
                                                              unsent_rows=10, stopped_because="targets_arrived"))
        self.assertEqual((receipt["dispatches_used"], robot.bridge.confirmed_rows), (2, 20))
        self.assertEqual([item["phase"] for item in receipt["dispatched_chunks"]], ["requested_route", "settling"])
        self.assertEqual(receipt["dispatched_chunks"][1]["first_row"], 10)

    def test_on_sends_every_part_when_targets_stay_missed(self):
        _, wires, receipt = self.run_action([FAR, FAR, FAR], step_economy="v1")
        self.assertEqual([len(wire["left_arm"]["values"]) for wire in wires], [10, 10, 10])
        self.assertEqual(receipt["settling"]["executed_native_rows"], 20)
        self.assertEqual(receipt["settling"]["economy"]["stopped_because"], "allowance_sent")
        self.assertEqual((receipt["dispatches_used"], receipt["status"]), (3, "partial"))
        self.assertEqual([item["first_row"] for item in receipt["dispatched_chunks"]], [0, 10, 20])

    def test_on_sends_no_settle_chunk_when_the_route_arrived(self):
        robot, wires, receipt = self.run_action([NEAR], step_economy="v1")
        self.assertEqual(len(wires), 1)
        self.assertEqual(receipt["settling"]["economy"]["unsent_rows"], 20)
        self.assertEqual(robot.bridge.dispatches, 1)

    def run_gripper_action(self, actuals, **options):
        robot = backend(self, chunk_dispatch=True, step_economy="v1")
        value = action(10, settle=20)
        for side in ("left", "right"):
            value["command"][side + "_effector"] = [[-.1] for _ in range(10)]  # a new gripper target
        value.update(options)
        with ThreadPoolExecutor() as pool:
            output = pool.submit(robot.execute, value)
            wires = serve(robot, actuals)
            receipt = output.result(timeout=2)
        return wires, receipt

    def test_a_new_gripper_target_without_tolerance_keeps_the_whole_allowance(self):
        # The arrival test cannot see the grippers here: the remaining part is sent as with economy off.
        wires, receipt = self.run_gripper_action([FAR, NEAR, NEAR])
        self.assertEqual([len(wire["left_arm"]["values"]) for wire in wires], [10, 10, 10])
        self.assertEqual(receipt["settling"]["executed_native_rows"], 20)
        economy = receipt["settling"]["economy"]
        self.assertEqual((economy["stopped_because"], economy["unsent_rows"]), ("allowance_sent", 0))
        self.assertEqual(economy["early_stop"], "off:gripper_target_without_tolerance")

    def test_a_new_gripper_target_with_tolerance_stops_early_once_arrived(self):
        wires, receipt = self.run_gripper_action([FAR, NEAR], gripper_tolerance_rad=.5)
        self.assertEqual([len(wire["left_arm"]["values"]) for wire in wires], [10, 10])
        self.assertEqual(receipt["settling"]["economy"]["stopped_because"], "targets_arrived")

    def test_parts_option(self):
        _, wires, receipt = self.run_action([FAR, FAR, NEAR], step_economy="v1", step_economy_settle_parts=4)
        self.assertEqual([len(wire["left_arm"]["values"]) for wire in wires], [10, 5, 5])
        self.assertEqual(receipt["settling"]["economy"]["unsent_rows"], 10)


class TextTests(unittest.TestCase):
    def test_text_has_no_number_limit_budget_or_checker(self):
        text = step_economy.TEXT
        self.assertIsNone(re.search(r"\d", text))
        for word in ("budget", "limit", "checker", "check", "score", "stage", "stepout", "dispatch"):
            self.assertNotIn(word, text.lower())

    def test_settle_description_only_with_the_switch_and_chunk_dispatch(self):
        def description(**options):
            rc = Config.from_dict({"robocoliseum": options}).robocoliseum
            schema = actions.definition(rc)["inputSchema"]["properties"]
            return schema["max_settle_rows"]["description"]
        base = description(chunk_dispatch=True)
        self.assertEqual(description(), base)
        self.assertEqual(description(chunk_dispatch=False, step_economy="v1"), base)
        self.assertEqual(description(chunk_dispatch=True, step_economy="v1"),
                         base + step_economy.SETTLE_DESCRIPTION_SUFFIX.format(parts=2))


if __name__ == "__main__":
    unittest.main()
