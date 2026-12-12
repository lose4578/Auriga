"""Confidence and PR #10 memory/cadence integration, without a simulator or model."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

SUBTASK = "Put the red apple into the basket."
NATIVE = "Put all the fruits into the basket."
HAVE_WIRE = all(importlib.util.find_spec(name) for name in ("msgpack", "msgpack_numpy", "websockets"))
HAVE_HARNESS = importlib.util.find_spec("fcntl") is not None
if HAVE_HARNESS:
    from test_policy_delegation import DelegationFixture, FakePolicy, temporary
else:
    DelegationFixture = unittest.TestCase
    FakePolicy = object


class ScoredTailPolicy(FakePolicy):
    def __init__(self, scores):
        super().__init__()
        self.scores = iter(scores)
        self.budgets, self.tails = [], []
        self.metadata["recent_mode"] = "explicit"

    def infer(self, capture_paths, instruction, task_instruction, *, mc_remaining_steps):
        self.budgets.append(mc_remaining_steps)
        return dict(super().infer(capture_paths, instruction), q_l2=next(self.scores),
                    step_ticks=10, long_term_max=2)

    def add_tail_frames(self, paths):
        assert all(Path(path).exists() for path in paths)
        self.tails.append(list(paths))
        return dict(added=16, last_frame=16)


@unittest.skipUnless(HAVE_HARNESS, "Harness scene storage requires Linux fcntl")
class ConfidenceTailIntegrationTests(DelegationFixture):
    def test_l2_keeps_16_row_prefix_and_merges_tail_after_scored_execution(self):
        policy = ScoredTailPolicy([0.75])
        harness, robot = self.harness(temporary(self), policy,
                                      wall_oss=dict(adapter="atom", atom_mc_l2_id_lock=False, atom_mc_min_probability=0.5))
        response = self.delegate(harness, instruction=SUBTASK, max_policy_steps=16)
        self.assertTrue(response.success, response.data)
        self.assertEqual(response.data["request"]["replan_steps"], 16)
        self.assertEqual(response.data["receipt"]["policy_steps_used"], 16)
        self.assertEqual(len(robot.received), 1)
        self.assertEqual(policy.budgets, [robot.step_limit])
        self.assertEqual(len(policy.tails), 1)
        event = next(event for event in harness.store.events(limit=1000)
                     if event["type"] == "policy_delegation.finished")["payload"]
        self.assertEqual(event["tail_frames"], dict(captures=1, added=16, last_frame=16))
        inference = event["inferences"][0]
        self.assertEqual((inference["step_ticks"], inference["long_term_max"]), (10, 2))

    def test_low_or_invalid_score_never_executes_or_merges_unexecuted_tail(self):
        for score in (0.49, None, True, float("nan"), float("inf")):
            with self.subTest(score=score):
                policy = ScoredTailPolicy([score])
                harness, robot = self.harness(temporary(self), policy,
                                              wall_oss=dict(adapter="atom", atom_mc_l2_id_lock=False, atom_mc_min_probability=0.5))
                receipt = self.delegate(harness, instruction=SUBTASK, max_policy_steps=16).data["receipt"]
                expected = "atom_low_confidence" if score == 0.49 else "policy_error"
                self.assertEqual(receipt["stop_reason"], expected)
                self.assertEqual(receipt["policy_steps_used"], 0)
                self.assertEqual((robot.received, policy.tails), ([], []))


@unittest.skipUnless(HAVE_WIRE, "msgpack, msgpack_numpy and websockets required")
class ConfidenceBridgeIntegrationTests(unittest.TestCase):
    def test_stdio_score_survives_tick_conversion_tail_handoff_and_memory_cap(self):
        import numpy as np
        from auriga.runtime.policy.delegate_policy import XPolicyLabProcessPolicy
        from test_xpolicylab_client import STATE, images
        from xpolicylab_fake_server import FakeAtomServer

        server = FakeAtomServer()
        self.addCleanup(server.close)
        with tempfile.TemporaryDirectory() as directory:
            def capture(name, steps):
                path = Path(directory) / f"{name}.npz"
                np.savez(path, head=np.stack([images(step)["cam_head"] for step in steps]),
                         sim_steps=np.array(steps) * 10, step_ticks=10,
                         **{"final_" + camera: value for camera, value in images().items()},
                         **{"state_" + key: value for key, value in STATE.items()})
                return path

            policy = XPolicyLabProcessPolicy(server.url, python=sys.executable, timeout_s=5,
                                             log_path=Path(directory) / "client.log", adapter="atom",
                                             atom_recent_mode="explicit", atom_long_term_max=2)
            try:
                policy.reset(task_id="classify_objects", context_key="first", memory="episode", episode_key="ep")
                first = policy.infer([capture("first", [0])], SUBTASK, NATIVE, mc_remaining_steps=300)
                self.assertEqual((first["q_l2"], first["step_ticks"], first["long_term_max"]), (0.75, 10, 2))
                tail = policy.add_tail_frames([capture("tail", list(range(1, 17)))])
                self.assertEqual((tail["added"], tail["last_frame"]), (16, 16))
                policy.reset(task_id="classify_objects", context_key="next", memory="episode", episode_key="ep")
                second = policy.infer([capture("next", list(range(17, 101)))], SUBTASK, NATIVE,
                                      mc_remaining_steps=200)
                self.assertEqual(second["q_l2"], 0.75)
                self.assertEqual(second["recent_frame_ids"], list(range(40, 100, 4)))
                self.assertIn(16, second["long_term_frames"])
                obs = server.observations[-1]
                self.assertEqual(obs["instruction"], SUBTASK)
                self.assertEqual(obs["sub_tasks"], [SUBTASK])
                self.assertTrue(obs["omit_global_task"])
                self.assertEqual(obs["atom_l2_mc_v1"], dict(remaining_steps=200))
                self.assertEqual(server.errors, [])
            finally:
                policy.close()


if __name__ == "__main__":
    unittest.main()
