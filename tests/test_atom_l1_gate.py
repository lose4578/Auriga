"""Gate atom_l1_v1: the actor plans and hands every simple arm motion to StellarVLA-Atom, one motion per call.

CPU only: config validation, the published tool contract and text, and the delegation loop with a fake policy bridge.
"""
import json
import re
import unittest

from auriga.core.config import Config, ConfigError
from auriga.cortex.context import atom_delegation_gate, delegation_gate
from auriga.runtime.policy import atom_levels, delegation
from auriga.runtime.tools.definitions import public_definitions
from test_atom_levels import LevelPolicy
from test_policy_delegation import CameraRobot, DelegationFixture, FakeMonitor, PickPlaceV9Check, temporary

L1 = dict(adapter="atom", gate="atom_l1_v1", instruction_levels="model_choice", replan_steps=24, monitor_every_chunks=3,
          call_budget_max_steps=144, monitor_base_url="http://monitor.invalid/v1", monitor_key_file="/nonexistent/key")
LEFT = "Grasp the red apple on the table."
SUB = "Put the red apple into the basket."


class ConfigCheck(unittest.TestCase):
    def test_combinations(self):
        settings = Config.from_dict(dict(wall_oss=L1)).wall_oss
        self.assertEqual((settings.gate, settings.instruction_levels, settings.atom_l1_monitor_every_chunks),
                         ("atom_l1_v1", "model_choice", None))
        self.assertEqual(delegation_gate.atom_l1_monitor_every_chunks(settings), 2)
        Config.from_dict(dict(wall_oss=dict(L1, atom_memory="episode")))
        for bad in (dict(L1, instruction_levels="l3_l2"), dict(L1, instruction_levels="l3"), dict(L1, adapter="wallx"),
                    dict(L1, atom_level_updates="supervisor")):
            with self.subTest(bad=bad), self.assertRaises((ConfigError, ValueError)):
                Config.from_dict(dict(wall_oss=bad))
        with self.assertRaisesRegex(ValueError, "monitor_requires_http_base_url"):
            Config.from_dict(dict(features=dict(wall_oss=True), wall_oss=dict(L1, server_url="ws://h:1",
                                                                               monitor_base_url=None)))


class TextCheck(unittest.TestCase):
    def definition(self, **kwargs):
        return {entry["name"]: entry for entry in public_definitions(wall_oss_gate="atom_l1_v1", **kwargs)}[
            "robot_policy_delegate"]

    def test_contract(self):
        item = self.definition(wall_oss_call_budget=144, wall_oss_monitor=(72, 1, 0.8),
                               wall_oss_atom=(24, "episode", "fixed"))
        schema = item["inputSchema"]
        self.assertEqual(schema["required"], ["observation_id", "sub_task"])
        for name in ("instruction", "max_policy_steps"):
            self.assertNotIn(name, schema["properties"])
        for name in atom_delegation_gate.L1_FIELDS:
            self.assertEqual(schema["properties"][name]["maxLength"], 300)
        self.assertTrue(schema["properties"]["sub_task"]["description"].startswith("Required. The step in progress"))
        for name in ("left_arm_motion", "right_arm_motion"):
            self.assertIn("Give at least one of the two arm fields", schema["properties"][name]["description"])
        text = item["description"]
        for phrase in ("StellarVLA-Atom", "for one arm motion", "three text levels", "Every call sends all three levels",
                       "you give sub_task, the step this motion belongs to", "typically 70 to 210 policy steps",
                       "Keep the sub_task wording unchanged across the calls of one step", "about 3 motions",
                       "typically 30 to 75 policy steps", "'Grasp the <object> on the <place>.' (approach and close)",
                       "'Keep still'", "You plan and the policy executes",
                       "Hand over every motion that is simple or clearly defined",
                       "a single trajectory that needs no reasoning once you have named the object and the place",
                       "one whose target must be computed or given as exact numbers",
                       "you may re-issue the same motion once in the same wording",
                       "One call is one motion per arm", "carried over from earlier calls",
                       "every 24 policy steps", "(and at most 144 steps)", "monitor_done", "monitor_takeover",
                       "you do not choose a budget", "The supervisor judges the arm motions you gave, not the whole step."):
            self.assertIn(phrase, text)
        for phrase in ("Global Task", "probability 0.2", "WALL-OSS", "does not read text", "two text levels",
                       "only for a single motion your own tools are not enough for", "needs no call"):
            self.assertNotIn(phrase, text)
        self.assertEqual(delegation_gate.examples("atom_l1_v1")[0]["left_arm_motion"], "<the motion of the left arm>")

    def test_shared_procedure_is_verbatim_from_pickplace_v9(self):
        v9 = delegation_gate.pickplace_v9(144, 24, 1, 0.8)
        text = atom_delegation_gate.tool_description_l1(144, 24, 1, 0.8, "episode")
        for part in (atom_delegation_gate.TASK_RULE.strip(),
                     atom_delegation_gate.STOPPING.replace("{every}", "24").replace("{streak}", "1")
                     .replace("{fraction}", "80").replace("{steps}", "144")):
            self.assertIn(part, v9)
            self.assertIn(part, text)

    def test_guidance_and_no_benchmark_nouns(self):
        config = Config.from_dict(dict(features=dict(wall_oss=True), wall_oss=dict(L1, server_url="ws://h:1",
                                                                                   atom_memory="episode")))
        guidance = delegation_gate.developer_instructions(config)
        for phrase in ("## Arm motions by a learned policy (StellarVLA-Atom)",
                       "You plan and the policy executes", "Hand over every motion that is simple or clearly defined",
                       "after one retry in the same wording", "Every call gives the step the motion belongs to (sub_task",
                       "all three levels it was trained on",
                       "carries head-camera images from earlier calls", "(at most 144 steps)"):
            self.assertIn(phrase, guidance)
        blob = " ".join((self.definition()["description"], guidance, json.dumps(delegation_gate.field_help("atom_l1_v1")),
                         json.dumps(delegation_gate.examples("atom_l1_v1"))))
        for noun in PickPlaceV9Check.NOUNS:
            self.assertIsNone(re.search(rf"\b{noun}(e?s)?\b", blob, re.I), noun)
        for name in ("RoboDojo", "stack_bowls", "max_policy_steps", "instruction_levels"):
            self.assertNotIn(name, blob)

    def test_levels_gate_unchanged(self):
        levels = {entry["name"]: entry for entry in public_definitions(wall_oss_gate="atom_levels_v1")}[
            "robot_policy_delegate"]
        self.assertIn("sub_task", levels["inputSchema"]["properties"])
        self.assertIn("Sub Task", levels["description"])


class DelegationCheck(DelegationFixture):
    def run_l1(self, monitor=None, call="l1", **args):
        policy = LevelPolicy()
        harness, robot = self.harness(temporary(self), policy, wall_oss=dict(L1, atom_l1_monitor_every_chunks=1),
                                      robot_class=CameraRobot)
        from auriga.runtime.tools.builtins import create_registry
        harness.tool_registry = create_registry((), runtime=harness)
        harness.delegate_monitor = monitor or FakeMonitor([])
        response = self.delegate(harness, call=call, **args)
        return harness, policy, response

    def test_motion_reaches_the_policy_under_the_native_task(self):
        harness, policy, response = self.run_l1(FakeMonitor(["normal", "done"]), sub_task=SUB, left_arm_motion=LEFT)
        self.assertTrue(response.success, response.data)
        native = harness.actor_presentation.present_text(harness.latest["task_instruction"]).strip()
        wired = dict(global_task=native, sub_task=SUB, atom=dict(left=LEFT, right=None))
        self.assertEqual(policy.levels, [wired, wired])
        receipt = response.data["receipt"]
        self.assertEqual(receipt["instruction"], atom_levels.render(wired))
        self.assertEqual(receipt["instruction"].splitlines()[1:],
                         ["Sub Task: Put the red apple into the basket.",
                          "Atom Task: Left arm: Grasp the red apple on the table; right arm: Keep still."])
        self.assertEqual((receipt["instruction_source"], receipt["stop_reason"]), ("actor_levels", "monitor_done"))
        # Checked after every chunk; the supervisor judges the arm motions.
        self.assertEqual(receipt["policy_steps_used"], 48)
        judged = harness.delegate_monitor.calls[0][0]["instruction"]
        self.assertTrue(judged.startswith("Arm motions: Left arm: " + LEFT[:-1]))
        self.assertIn("(within the step: Put the red apple into the basket.)", judged)

    def test_omit_global_task_sends_the_same_levels_and_records_the_omission(self):
        policy = LevelPolicy()
        harness, robot = self.harness(temporary(self), policy,
                                      wall_oss=dict(L1, atom_global_task="omit", atom_l1_monitor_every_chunks=1),
                                      robot_class=CameraRobot)
        from auriga.runtime.tools.builtins import create_registry
        harness.tool_registry = create_registry((), runtime=harness)
        description = harness.tool_registry.spec("robot_policy_delegate", role="actor").definition["description"]
        self.assertIn("Every call sends two levels.", description)
        self.assertNotIn("Every call sends all three levels.", description)
        harness.delegate_monitor = FakeMonitor(["normal", "done"])
        response = self.delegate(harness, call="l1", sub_task=SUB, left_arm_motion=LEFT)
        self.assertTrue(response.success, response.data)
        native = harness.actor_presentation.present_text(harness.latest["task_instruction"]).strip()
        wired = dict(global_task=native, sub_task=SUB, atom=dict(left=LEFT, right=None))
        # The bridge still gets the native text (the client sends it as the request's instruction).
        self.assertEqual(policy.levels, [wired, wired])
        receipt = response.data["receipt"]
        self.assertEqual(receipt["instruction"].splitlines(),
                         ["Sub Task: Put the red apple into the basket.",
                          "Atom Task: Left arm: Grasp the red apple on the table; right arm: Keep still."])
        record = harness.store.read("policy_delegation_request", receipt["delegation_id"])
        self.assertEqual(record["policy_task_levels"], dict(instruction_levels="model_choice", task_instruction=native,
                                                            wire=wired, atom_global_task="omit"))
        finished = [e["payload"]["gate_log"] for e in harness.store.events(limit=1000)
                    if e["type"] == "policy_delegation.finished"]
        self.assertEqual(finished[-1]["atom_global_task"], "omit")

    def test_send_records_are_unchanged(self):
        harness, policy, response = self.run_l1(FakeMonitor(["normal", "done"]), sub_task=SUB, left_arm_motion=LEFT)
        receipt = response.data["receipt"]
        record = harness.store.read("policy_delegation_request", receipt["delegation_id"])
        self.assertEqual(set(record["policy_task_levels"]), {"instruction_levels", "task_instruction", "wire"})
        finished = [e["payload"]["gate_log"] for e in harness.store.events(limit=1000)
                    if e["type"] == "policy_delegation.finished"]
        self.assertNotIn("atom_global_task", finished[-1])
        self.assertTrue(receipt["instruction"].startswith("Global Task: "))

    def test_budget_is_capped_by_the_run(self):
        harness, policy, response = self.run_l1(FakeMonitor(["normal"] * 20), sub_task=SUB, left_arm_motion=LEFT)
        self.assertLessEqual(response.data["receipt"]["policy_steps_used"], 144)

    def test_rejections(self):
        settings = Config.from_dict(dict(wall_oss=L1)).wall_oss
        with self.assertRaisesRegex(ValueError, "sub_task_required"):
            delegation._request(dict(observation_id="o", left_arm_motion=LEFT), settings, 1000)
        with self.assertRaisesRegex(ValueError, "arm_motion_required"):
            delegation._request(dict(observation_id="o", sub_task=SUB), settings, 1000)
        with self.assertRaisesRegex(ValueError, "instruction_not_used_at_this_gate: give sub_task and left_arm_motion"):
            delegation._request(dict(observation_id="o", instruction="Do the task.", sub_task=SUB, left_arm_motion=LEFT),
                                settings, 1000)
        request = delegation._request(dict(observation_id="o", sub_task=SUB, right_arm_motion=LEFT), settings, 1000)
        self.assertEqual((request["max_policy_steps"], request["sub_task"], request["right_arm_motion"],
                          request["left_arm_motion"]), (144, SUB, LEFT, None))
        with self.assertRaisesRegex(ValueError, "arm_motion_required|invalid_tool_arguments"):
            self.run_l1(call="none", sub_task=SUB)
        with self.assertRaisesRegex(ValueError, "sub_task_required|invalid_tool_arguments"):
            self.run_l1(call="nosub", left_arm_motion=LEFT)


if __name__ == "__main__":
    unittest.main()
