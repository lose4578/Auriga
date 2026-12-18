"""wall_oss.shadow_grasp (runtime/policy/shadow_grasp.py): shadow Atom inference before the actor's grasps / releases.
CPU only: event detection, config validation, and one shadow run against the delegation test fixture."""
import json
import unittest

from auriga.core.config import Config, ConfigError
from auriga.runtime.policy import shadow_grasp
from test_atom_l1_gripper import GRIP, GripperPolicy
from test_policy_delegation import CameraRobot, DelegationFixture, temporary


def state(left=1.0, right=1.0):
    return {"arms": {"left": {"gripper": {"command_normalized": left}}, "right": {"gripper": {"command_normalized": right}}}}


def batch(*stages):
    return dict(type="BatchAction", action_id="a-1", stages=list(stages))


def grip(arm, goal, sid="g"):
    return dict(id=sid, kind="gripper", arm=arm, action=dict(gripper_events=[dict(arm=arm, goal_normalized=goal)]))


MOVE = dict(id="m", kind="move", arm="left", action=dict(path=dict(waypoints=[])))


class EventCheck(unittest.TestCase):
    def test_close_and_open_from_the_current_gripper(self):
        self.assertEqual(shadow_grasp.gripper_events(batch(MOVE, grip("left", 0.0)), state()), [("left", "close", "g")])
        self.assertEqual(shadow_grasp.gripper_events(batch(grip("right", 1.0)), state(right=0.0)), [("right", "open", "g")])
        # No change of state, a partial goal, or not a BatchAction: nothing.
        self.assertEqual(shadow_grasp.gripper_events(batch(grip("left", 0.0)), state(left=0.0)), [])
        self.assertEqual(shadow_grasp.gripper_events(batch(grip("left", 0.5)), state()), [])
        self.assertEqual(shadow_grasp.gripper_events(dict(type="EEChunkAction"), state()), [])
        self.assertEqual(shadow_grasp.gripper_events(batch(grip("left", 0.0)), None), [])
        # First event per arm only; both arms are reported.
        two = batch(grip("left", 0.0, "a"), grip("left", 1.0, "b"), grip("right", 0.0, "c"))
        self.assertEqual(shadow_grasp.gripper_events(two, state()), [("left", "close", "a"), ("right", "close", "c")])

    def test_config(self):
        self.assertFalse(Config.from_dict({}).wall_oss.shadow_grasp)
        Config.from_dict(dict(wall_oss=dict(GRIP, shadow_grasp=True, shadow_grasp_seeds=3)))
        with self.assertRaises(ConfigError):
            Config.from_dict(dict(wall_oss=dict(adapter="wallx", shadow_grasp=True)))


class ShadowRunCheck(DelegationFixture):
    def test_shadow_run_records_and_executes_nothing(self):
        delegate = GripperPolicy([])
        harness, robot = self.harness(temporary(self), delegate, wall_oss=dict(GRIP, shadow_grasp=True),
                                      robot_class=CameraRobot)
        shadow = GripperPolicy([])
        shadow.metadata = dict(recent_mode="strict")
        harness.shadow_policy = shadow
        payloads = shadow_grasp.run(harness, batch(MOVE, grip("left", 0.0)), {}, state())
        self.assertEqual(len(payloads), 1)
        p = payloads[0]
        self.assertNotIn("error", p, p.get("error"))
        self.assertEqual((p["arm"], p["event_type"], len(p["predictions"])), ("left", "close", 2))
        self.assertEqual(len(p["predictions"][0]), 32)
        self.assertEqual(p["task_levels"]["atom"], dict(left="Grasp the object on the table.", right=None))
        self.assertTrue(p["instruction"].startswith("Global Task: "))
        # Two fresh sessions (one per seed), the delegation's policy untouched, nothing executed.
        self.assertEqual(len(shadow.calls), 2)
        self.assertEqual(delegate.calls, [])
        self.assertEqual(robot.received, [])
        # The capture is kept under private/shadow_captures; one event and one observer artifact.
        self.assertTrue(all((harness.store.root / path).exists() for path in p["captures"]))
        events = [e["payload"] for e in harness.store.events(limit=500) if e["type"] == "fusion.shadow_grasp"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["seeds"], 2)
        self.assertNotIn("predictions", events[0])

    def test_no_shadow_client_or_no_event_does_nothing(self):
        harness, robot = self.harness(temporary(self), GripperPolicy([]), wall_oss=GRIP, robot_class=CameraRobot)
        self.assertEqual(shadow_grasp.run(harness, batch(MOVE, grip("left", 0.0)), {}, state()), [])
        harness.shadow_policy = GripperPolicy([])
        self.assertEqual(shadow_grasp.run(harness, batch(MOVE), {}, state()), [])


if __name__ == "__main__":
    unittest.main()
