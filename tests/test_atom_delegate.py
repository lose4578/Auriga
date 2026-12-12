"""wall_oss.adapter = atom in the delegation loop and the configuration (CPU only, no policy-client dependencies)."""
import unittest

from auriga.core.config import Config, ConfigError
from auriga.runtime.policy import delegation
from test_policy_delegation import DelegationFixture, FakePolicy, temporary

STEP = "Put the red apple into the basket."


class ConfigKeyCheck(unittest.TestCase):
    def test_adapter_and_instruction_levels(self):
        settings = Config().wall_oss
        self.assertEqual((settings.adapter, settings.instruction_levels), ("wallx", "l3_l2"))
        atom = Config.from_dict(dict(wall_oss=dict(adapter="atom", instruction_levels="l3"))).wall_oss
        self.assertEqual((atom.adapter, atom.instruction_levels), ("atom", "l3"))
        for bad in (dict(adapter="pi05"), dict(instruction_levels="l1")):
            with self.assertRaises(ConfigError):
                Config.from_dict(dict(wall_oss=bad))


class RecordingPolicy(FakePolicy):
    def infer(self, capture_paths, instruction, task_instruction="<not passed>"):
        self.task_instructions = getattr(self, "task_instructions", []) + [task_instruction]
        return super().infer(capture_paths, instruction)


class AtomDelegationCheck(DelegationFixture):
    def test_task_threshold_rechecks_each_chunk_and_hands_the_l2_to_actor(self):
        class Policy(RecordingPolicy):
            scores = iter((0.898, 0.88))

            def infer(self, *args, mc_remaining_steps, mc_prompt):
                self.prompt = mc_prompt
                return dict(super().infer(*args), q_l2=next(self.scores))

        policy = Policy()
        harness, robot = self.harness(temporary(self), policy, wall_oss=dict(
            adapter="atom", replan_steps=16, atom_mc_l2_id_lock=False, atom_mc_min_probability=0.852, atom_mc_prompt="as_sent",
            atom_mc_task_thresholds={"pack_objects_into_box": 0.898}))
        harness.config = harness.config.with_overrides(dict(run=dict(task="pack_objects_into_box")))
        response = self.delegate(harness, instruction=STEP, max_policy_steps=48)
        receipt = response.data["receipt"]
        self.assertEqual(policy.prompt, "as_sent")
        self.assertEqual((receipt["stop_reason"], receipt["policy_steps_used"]), ("atom_low_confidence", 16))
        self.assertTrue(response.data["result_observation_is_current"])
        inferences = next(event["payload"]["inferences"] for event in harness.store.events(limit=1000)
                          if event["type"] == "policy_delegation.finished")
        self.assertEqual([(i["q_l2"], i["threshold"], i["executed_rows"]) for i in inferences],
                         [(0.898, 0.898, 16), (0.88, 0.898, 0)])
        with self.assertRaisesRegex(ValueError, "atom_l2_handed_back"):
            self.delegate(harness, call="retry", instruction=STEP, max_policy_steps=48)
        self.assertEqual(len(robot.received), 1)

    def test_mc_gate_drops_low_candidate_and_reports_only_executed_native_steps(self):
        class ScoredPolicy(RecordingPolicy):
            scores = iter((0.5, 0.49))

            def infer(self, *args, mc_remaining_steps):
                self.remaining = getattr(self, "remaining", []) + [mc_remaining_steps]
                return dict(super().infer(*args), q_l2=next(self.scores))

        policy = ScoredPolicy()
        harness, robot = self.harness(temporary(self), policy, wall_oss=dict(
            adapter="atom", replan_steps=16, atom_mc_l2_id_lock=False, atom_mc_min_probability=0.5))
        receipt = self.delegate(harness, instruction=STEP, max_policy_steps=48).data["receipt"]
        self.assertEqual((receipt["stop_reason"], receipt["inference_calls"]), ("atom_low_confidence", 2))
        self.assertEqual((receipt["policy_steps_used"], len(receipt["chunk_action_ids"])), (16, 1))
        self.assertEqual(policy.remaining, [robot.step_limit, robot.step_limit - 16])

    def test_enabled_mc_gate_rejects_unscored_chunk_before_execution(self):
        class UnscoredPolicy(RecordingPolicy):
            def infer(self, *args, mc_remaining_steps):
                return super().infer(*args)

        harness, _ = self.harness(temporary(self), UnscoredPolicy(),
                                  wall_oss=dict(adapter="atom", atom_mc_l2_id_lock=False, atom_mc_min_probability=0.5))
        receipt = self.delegate(harness, instruction=STEP, max_policy_steps=16).data["receipt"]
        self.assertEqual((receipt["stop_reason"], receipt["chunk_action_ids"]), ("policy_error", []))

    def test_atom_adapter_forwards_native_task_text_and_keeps_actor_record_unchanged(self):
        policy = RecordingPolicy()
        harness, _ = self.harness(temporary(self), policy, wall_oss=dict(adapter="atom", replan_steps=24))
        response = self.delegate(harness, instruction=STEP, max_policy_steps=48)
        self.assertTrue(response.success, response.data)
        native = harness.actor_presentation.present_text(harness.latest["task_instruction"]).strip()
        self.assertEqual(policy.task_instructions, [native, native])
        public = response.data["request"]
        self.assertNotIn("policy_task_instruction", public)
        self.assertNotIn("instruction_levels", public)
        record = harness.store.read("policy_delegation_request", public["delegation_id"])
        self.assertEqual(record["policy"], delegation.ATOM_POLICY_IDENTITY)
        self.assertEqual(record["policy_task_levels"], dict(instruction_levels="l3_l2", task_instruction=native))

    def test_wallx_adapter_call_is_unchanged(self):
        policy = RecordingPolicy()
        harness, _ = self.harness(temporary(self), policy)
        response = self.delegate(harness, instruction=STEP, max_policy_steps=16)
        self.assertTrue(response.success, response.data)
        self.assertEqual(policy.task_instructions, ["<not passed>"])
        record = harness.store.read("policy_delegation_request", response.data["request"]["delegation_id"])
        self.assertEqual(record["policy"], delegation.POLICY_IDENTITY)
        self.assertNotIn("policy_task_levels", record)


if __name__ == "__main__":
    unittest.main()
