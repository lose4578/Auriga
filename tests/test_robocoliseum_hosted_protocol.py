"""Genie 3.6 / RoboColiseum 2.0 request compatibility and the keepalive hold row."""
from concurrent.futures import ThreadPoolExecutor
import time
import unittest

from auriga.robot.backends.robocoliseum.protocol import Bridge, formal_payload
from test_robocoliseum_protocol import command, request


def request36(**kwargs):
    payload = request(**kwargs)
    payload["params"].update(robot_type="g2a_sim", ee_type="zhiyuan_gripper_omnipicker")
    return payload


class HostedPayloadTests(unittest.TestCase):
    def test_genie36_robot_and_omnipicker_are_accepted_without_retaining_ee_type(self):
        observation = formal_payload(request36())
        self.assertEqual(observation["robot_type"], "g2a_sim")
        self.assertNotIn("ee_type", observation)

    def test_other_g2_end_effectors_are_refused(self):
        payload = request36()
        payload["params"]["ee_type"] = "zhiyuan_gripper_ctek90d"
        with self.assertRaisesRegex(ValueError, "g2_end_effector_mismatch"):
            formal_payload(payload)


class KeepaliveTests(unittest.TestCase):
    def bridge(self, keepalive):
        bridge = Bridge()
        bridge.keepalive_hold_s = keepalive
        bridge.connect()
        bridge.receive(request36())
        self.addCleanup(bridge.close)
        return bridge

    def test_off_still_waits_without_filler(self):
        bridge = self.bridge(0.)
        with ThreadPoolExecutor() as pool:
            wire = pool.submit(bridge.next_command)
            time.sleep(.2)
            self.assertFalse(wire.done())
            bridge.close()

    def test_idle_request_gets_one_measured_hold_row_counted_as_keepalive(self):
        bridge = self.bridge(.05)
        wire = bridge.next_command()["result"]
        self.assertEqual(wire["left_arm"], {"kind": "JOINT_ABS", "values": [[0.]*7]})
        self.assertEqual(wire["right_effector"], [[-.5]])
        bridge.mark_sent()
        bridge.receive(request36())
        self.assertEqual((bridge.confirmed_rows, bridge.keepalive_rows, bridge.hold_rows), (1, 1, 0))

    def test_actor_row_waits_for_the_keepalive_acknowledgement_then_dispatches(self):
        bridge = self.bridge(.05)
        bridge.next_command()          # keepalive row on the wire
        bridge.mark_sent()
        with ThreadPoolExecutor() as pool:
            result = pool.submit(bridge.step, command(), timeout_s=2)
            time.sleep(.1)
            self.assertFalse(result.done())
            bridge.receive(request36())  # acknowledges the keepalive, reopens the request
            wire = bridge.next_command()["result"]
            self.assertEqual(len(wire["left_arm"]["values"]), 1)
            bridge.mark_sent()
            bridge.receive(request36())
            result.result(timeout=1)
        self.assertEqual((bridge.confirmed_rows, bridge.keepalive_rows), (2, 1))

    def test_ready_actor_row_is_sent_before_any_keepalive(self):
        bridge = self.bridge(5.)
        with ThreadPoolExecutor() as pool:
            result = pool.submit(bridge.step, command(), timeout_s=2)
            started = time.monotonic()
            bridge.next_command()
            self.assertLess(time.monotonic() - started, 1)
            bridge.mark_sent()
            bridge.receive(request36())
            result.result(timeout=1)
        self.assertEqual(bridge.keepalive_rows, 0)


if __name__ == "__main__":
    unittest.main()
