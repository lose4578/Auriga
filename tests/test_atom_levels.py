"""Gate atom_levels_v1 / instruction_levels model_choice: the actor chooses StellarVLA-Atom's task levels (and, with
atom_level_updates = supervisor, the supervisor advances the arm motions); gate atom_l3l2_v1: one instruction as the
Sub Task.

CPU only, no policy-client dependencies: config validation, the published tool contract and text, and the delegation
loop with a fake policy bridge and a scripted supervisor.
"""
import json
import re
import unittest

from auriga.core.config import Config, ConfigError
from auriga.cortex.context import atom_delegation_gate, delegation_gate
from auriga.runtime.policy import atom_levels, delegation, progress_monitor
from auriga.runtime.tools.definitions import public_definitions
from test_policy_delegation import CameraRobot, DelegationFixture, FakeMonitor, FakePolicy, PickPlaceV9Check, temporary

GATE = dict(adapter="atom", gate="atom_levels_v1", instruction_levels="model_choice", replan_steps=24,
            monitor_every_chunks=3, monitor_base_url="http://monitor.invalid/v1", monitor_key_file="/nonexistent/key")
SUB = "Put the red apple into the basket"
LEFT = "Move the left arm towards the red apple"
NEXT = "Grasp the red apple on the table."
L3L2 = dict(adapter="atom", gate="atom_l3l2_v1", instruction_levels="l3_l2", replan_steps=24, monitor_every_chunks=3,
            monitor_base_url="http://monitor.invalid/v1", monitor_key_file="/nonexistent/key")


class MotionMonitor(FakeMonitor):
    """Scripted (verdict, next_motion) answers, then normal without a proposal."""

    def __init__(self, script):
        super().__init__([verdict for verdict, _ in script])
        self.proposals = [proposal for _, proposal in script]

    def check(self, context, images):
        result = super().check(context, images)
        index = len(self.calls) - 1
        if index < len(self.proposals) and self.proposals[index] is not None:
            result["next_motion"] = self.proposals[index]
        return result


class LevelPolicy(FakePolicy):
    def reset(self, *, task_id, context_key, **memory):
        self.memory = getattr(self, "memory", []) + [memory]
        return super().reset(task_id=task_id, context_key=context_key)

    def infer(self, capture_paths, instruction, task_instruction=None, task_levels=None):
        self.levels = getattr(self, "levels", []) + [task_levels]
        return super().infer(capture_paths, instruction)


class ConfigCheck(unittest.TestCase):
    def test_combinations(self):
        settings = Config.from_dict(dict(wall_oss=GATE)).wall_oss
        self.assertEqual((settings.gate, settings.instruction_levels, settings.atom_memory,
                          settings.atom_l1_monitor_every_chunks, settings.atom_level_updates),
                         ("atom_levels_v1", "model_choice", "delegation", None, "fixed"))
        self.assertEqual(delegation_gate.atom_l1_monitor_every_chunks(settings), 2)
        Config.from_dict(dict(wall_oss=dict(GATE, atom_memory="episode")))
        Config.from_dict(dict(wall_oss=dict(GATE, atom_level_updates="supervisor")))
        Config.from_dict(dict(wall_oss=dict(L3L2, atom_memory="episode")))
        Config.from_dict(dict(wall_oss=dict(adapter="atom", gate="pickplace_v9", atom_memory="episode")))
        for bad in (dict(GATE, instruction_levels="l3_l2"), dict(GATE, adapter="wallx"),
                    dict(adapter="atom", gate="pickplace_v9", instruction_levels="model_choice"),
                    dict(atom_memory="episode"), dict(GATE, atom_memory="call"), dict(GATE, atom_l1_monitor_every_chunks=0),
                    dict(GATE, atom_level_updates="always"), dict(L3L2, atom_level_updates="supervisor"),
                    dict(adapter="atom", gate="pickplace_v9", atom_level_updates="supervisor"),
                    dict(L3L2, instruction_levels="model_choice"), dict(L3L2, instruction_levels="l3"),
                    dict(L3L2, adapter="wallx")):
            with self.subTest(bad=bad), self.assertRaises((ConfigError, ValueError)):
                Config.from_dict(dict(wall_oss=bad))
        with self.assertRaisesRegex(ValueError, "monitor_requires_http_base_url"):
            Config.from_dict(dict(features=dict(wall_oss=True), wall_oss=dict(GATE, server_url="ws://h:1",
                                                                               monitor_base_url=None)))


class TextCheck(unittest.TestCase):
    def definition(self, **kwargs):
        return {entry["name"]: entry for entry in public_definitions(wall_oss_gate="atom_levels_v1", **kwargs)}[
            "robot_policy_delegate"]

    def test_contract(self):
        item = self.definition(wall_oss_call_budget=2000, wall_oss_monitor=(72, 1, 0.8), wall_oss_atom=(24, "episode"))
        schema = item["inputSchema"]
        self.assertEqual(schema["required"], ["observation_id"])
        self.assertNotIn("instruction", schema["properties"])
        self.assertNotIn("max_policy_steps", schema["properties"])
        for name in atom_levels.FIELDS:
            self.assertEqual(schema["properties"][name]["maxLength"], 300)
            self.assertTrue(schema["properties"][name]["description"].startswith("Optional"))
        text = item["description"]
        for phrase in ("StellarVLA-Atom", "Global Task", "Sub Task", "Atom Task", "'Keep still'", "probability 0.2",
                       "Your texts stay fixed until the call returns", "carried over from earlier calls",
                       "every 72 policy steps", "checks every 24 policy steps when you give an arm motion",
                       "at most 80% of", "(and at most 2000 steps)", "monitor_done", "monitor_takeover",
                       "you do not choose a budget", "geometry_query"):
            self.assertIn(phrase, text)
        fresh = self.definition(wall_oss_atom=(48, "delegation", "fixed"))["description"]
        self.assertIn("it is empty at every call start", fresh)
        self.assertIn("checks every 48 policy steps", fresh)
        # The label conventions the text is grounded in: motion style without the arm, idle arm, durations.
        for phrase in ("'Grasp the <object> on the <place>.' (approach and close)", "without naming the arm",
                       "typically 30 to 75 policy steps", "typically 70 to 210 policy steps", "median 4",
                       "about 3 motions", "'Move the empty gripper away from the <object>.'"):
            self.assertIn(phrase, text)
        self.assertNotIn("Move the left arm towards", text)
        updating = self.definition(wall_oss_atom=(24, "episode", "supervisor"))["description"]
        self.assertNotIn("Your texts stay fixed until the call returns", updating)
        for phrase in ("Your Sub Task stays fixed until the call returns",
                       "the supervisor may replace the arm motions with the next motions of that step",
                       "listed in the receipt", "but the Sub Task when you give both"):
            self.assertIn(phrase, updating)

    def test_l3l2_contract(self):
        item = {entry["name"]: entry for entry in public_definitions(
            wall_oss_gate="atom_l3l2_v1", wall_oss_monitor=(72, 1, 0.8), wall_oss_atom=(24, "episode", "fixed"))}[
            "robot_policy_delegate"]
        schema = item["inputSchema"]
        self.assertEqual(schema["required"], ["observation_id", "instruction"])
        self.assertFalse(set(atom_levels.FIELDS) & set(schema["properties"]))
        self.assertNotIn("max_policy_steps", schema["properties"])
        self.assertTrue(schema["properties"]["instruction"]["description"].startswith("Required. The step in progress"))
        text = item["description"]
        for phrase in ("StellarVLA-Atom", "your instruction as the step in progress", "probability 0.2",
                       "the task instruction itself sends the task alone", "carried over from earlier calls",
                       "every 72 policy steps", "monitor_done", "geometry_query"):
            self.assertIn(phrase, text)
        # Nothing of the WALL-OSS policy facts that are false for Atom.
        for phrase in ("does not read text", "memory is empty at every call.", "WALL-OSS", "Atom Task", "arm_motion"):
            self.assertNotIn(phrase, text)
        config = Config.from_dict(dict(features=dict(wall_oss=True), wall_oss=dict(L3L2, server_url="ws://h:1",
                                                                                   atom_memory="episode")))
        guidance = delegation_gate.developer_instructions(config)
        self.assertIn("## Policy delegation (StellarVLA-Atom)", guidance)
        self.assertIn("carries head-camera images from earlier calls", guidance)
        with self.assertRaisesRegex(ValueError, "write the step in progress"):
            delegation._request(dict(observation_id="o"), config.wall_oss, 1000)

    def test_shared_procedure_is_verbatim_from_pickplace_v9(self):
        v9 = delegation_gate.pickplace_v9(2000, 72, 1, 0.8)
        texts = (atom_delegation_gate.tool_description(2000, 72, 1, 0.8, 24, "episode"),
                 atom_delegation_gate.tool_description(2000, 72, 1, 0.8, 24, "episode", "supervisor"),
                 atom_delegation_gate.tool_description_l3l2(2000, 72, 1, 0.8, "episode"))
        for part in (atom_delegation_gate.TASK_RULE.strip(),
                     atom_delegation_gate.STOPPING.replace("{every}", "72").replace("{streak}", "1")
                     .replace("{fraction}", "80").replace("{steps}", "2000")):
            self.assertIn(part, v9)
            for atom in texts:
                self.assertIn(part, atom)

    def test_no_benchmark_nouns_or_task_names(self):
        config = Config.from_dict(dict(features=dict(wall_oss=True), wall_oss=dict(GATE, server_url="ws://h:1",
                                                                                   atom_memory="episode")))
        guidance = delegation_gate.developer_instructions(config)
        self.assertIn("Policy delegation with task levels", guidance)
        self.assertIn("carries head-camera images from earlier calls", guidance)
        l3l2 = Config.from_dict(dict(features=dict(wall_oss=True), wall_oss=dict(L3L2, server_url="ws://h:1")))
        updating = Config.from_dict(dict(features=dict(wall_oss=True), wall_oss=dict(
            GATE, server_url="ws://h:1", atom_level_updates="supervisor")))
        blob = " ".join((self.definition()["description"], guidance,
                         self.definition(wall_oss_atom=(24, "episode", "supervisor"))["description"],
                         delegation_gate.developer_instructions(updating), delegation_gate.developer_instructions(l3l2),
                         delegation_gate.tool_description("atom_l3l2_v1"),
                         atom_delegation_gate.supervisor_motions("Left arm: x; right arm: Keep still."),
                         json.dumps(delegation_gate.field_help("atom_levels_v1")),
                         json.dumps(delegation_gate.examples("atom_levels_v1")),
                         json.dumps(delegation_gate.field_help("atom_l3l2_v1")),
                         json.dumps(delegation_gate.examples("atom_l3l2_v1"))))
        for noun in PickPlaceV9Check.NOUNS:
            self.assertIsNone(re.search(rf"\b{noun}(e?s)?\b", blob, re.I), noun)
        for name in ("RoboDojo", "stack_bowls", "max_policy_steps", "instruction_levels"):
            self.assertNotIn(name, blob)

    def test_other_gates_unchanged(self):
        v9 = {entry["name"]: entry for entry in public_definitions(wall_oss_gate="pickplace_v9")}["robot_policy_delegate"]
        self.assertEqual(v9["inputSchema"]["required"], ["observation_id", "instruction"])
        self.assertFalse(set(atom_levels.FIELDS) & set(v9["inputSchema"]["properties"]))
        self.assertTrue(v9["description"].startswith(delegation_gate.pickplace_v9(2000, 64, 1, 0.8)))


class RenderCheck(unittest.TestCase):
    def test_render_matches_atom_task_block_format(self):
        wired = atom_levels.wire(" Do the task. ", atom_levels.normalize(dict(sub_task=SUB + ".", left_arm_motion=LEFT)))
        self.assertEqual(wired, dict(global_task="Do the task.", sub_task=SUB + ".", atom=dict(left=LEFT, right=None)))
        self.assertEqual(atom_levels.render(wired), "Global Task: Do the task.\nSub Task: " + SUB + ".\n"
                         "Atom Task: Left arm: " + LEFT + "; right arm: Keep still.")
        self.assertEqual(atom_levels.supervisor_instruction(wired),
                         "Arm motions: Left arm: " + LEFT + "; right arm: Keep still. (within the step: " + SUB + ".)")
        still = atom_levels.wire("T.", atom_levels.normalize(dict(left_arm_motion="keep still.", right_arm_motion="Lift it")))
        self.assertEqual(still["atom"], dict(left=None, right="Lift it"))
        # Supervisor updates: only a call with a Sub Task and arm motions advances; it is then judged on the Sub Task.
        self.assertTrue(atom_levels.advances(wired, "supervisor"))
        self.assertFalse(atom_levels.advances(wired, "fixed") or atom_levels.advances(still, "supervisor"))
        self.assertEqual(atom_levels.supervisor_instruction(wired, "supervisor"), SUB + ".")
        self.assertEqual(atom_levels.next_atom(wired["atom"], dict(left=NEXT, right=None)), dict(left=NEXT, right=None))
        self.assertEqual(atom_levels.next_atom(wired["atom"], dict(right="Keep still", left=" " + NEXT)),
                         dict(left=NEXT, right=None))
        for bad, error in ((dict(left=None, right=None), "both_still"), (dict(left=LEFT + ".", right=None), "unchanged"),
                           (dict(left=3), "malformed"), (dict(up="x"), "malformed"), ("x", "malformed"),
                           (dict(left="x" * 301), "invalid_left_arm_motion")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, error):
                atom_levels.next_atom(wired["atom"], bad)
        line = atom_levels.atom_line(wired["atom"])
        addendum = atom_delegation_gate.supervisor_motions(line)
        self.assertIn("one current motion per arm (the sub-instruction above is the step it belongs to): " + line, addendum)
        self.assertIn('"next_motion": {"left": "<sentence>" | null, "right": "<sentence>" | null}', addendum)
        parsed = progress_monitor.parse_verdict(
            '{"verdict": "normal", "reason": "r", "next_motion": {"left": "Grasp the pear.", "right": null}}')
        self.assertEqual(parsed["next_motion"], dict(left="Grasp the pear.", right=None))
        self.assertNotIn("next_motion", progress_monitor.parse_verdict('{"verdict": "normal", "next_motion": "x"}'))
        only = atom_levels.wire("T.", atom_levels.normalize({}))
        self.assertEqual((atom_levels.render(only), atom_levels.supervisor_instruction(only)), ("Global Task: T.", "T."))
        for bad in (dict(sub_task=" "), dict(sub_task="."), dict(left_arm_motion=3), dict(sub_task="x" * 301)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                atom_levels.normalize(bad)


class DelegationCheck(DelegationFixture):
    def run_levels(self, monitor=None, call="lv", wall_oss=None, **args):
        policy = LevelPolicy()
        harness, robot = self.harness(temporary(self), policy,
                                      wall_oss=dict(GATE, atom_l1_monitor_every_chunks=1, **(wall_oss or {})),
                                      robot_class=CameraRobot)
        # The fixture applies the gate after the Harness built its registry; rebuild it so the published schema (and
        # the argument validation) is the atom_levels_v1 one, as in a run configured from the start.
        from auriga.runtime.tools.builtins import create_registry
        harness.tool_registry = create_registry((), runtime=harness)
        harness.delegate_monitor = monitor or FakeMonitor([])
        response = self.delegate(harness, call=call, **args)
        return harness, policy, response

    def test_levels_reach_the_policy_and_the_receipt(self):
        harness, policy, response = self.run_levels(FakeMonitor(["normal", "done"]), sub_task=SUB, left_arm_motion=LEFT)
        self.assertTrue(response.success, response.data)
        native = harness.actor_presentation.present_text(harness.latest["task_instruction"]).strip()
        wired = dict(global_task=native, sub_task=SUB, atom=dict(left=LEFT, right=None))
        self.assertEqual(policy.levels, [wired, wired])
        receipt = response.data["receipt"]
        self.assertEqual(receipt["instruction"], atom_levels.render(wired))
        self.assertEqual((receipt["instruction_source"], receipt["stop_reason"]), ("actor_levels", "monitor_done"))
        # An Atom Task call is checked after every chunk; the supervisor judges the arm motions.
        self.assertEqual(receipt["policy_steps_used"], 48)
        context = harness.delegate_monitor.calls[0][0]
        self.assertTrue(context["instruction"].startswith("Arm motions: Left arm: " + LEFT))
        record = harness.store.read("policy_delegation_request", receipt["delegation_id"])
        self.assertEqual(record["policy_task_levels"]["wire"], wired)
        self.assertEqual(record["request"]["left_arm_motion"], LEFT)
        self.assertEqual(policy.memory, [{}])

    def test_sub_task_only_uses_the_regular_cadence_and_l3_only_is_allowed(self):
        harness, policy, response = self.run_levels(FakeMonitor(["normal", "done"]), sub_task=SUB)
        self.assertEqual(response.data["receipt"]["policy_steps_used"], 6 * 24)
        self.assertEqual(harness.delegate_monitor.calls[0][0]["instruction"], SUB + ".")
        self.assertIsNone(policy.levels[0]["atom"])
        harness, policy, response = self.run_levels(FakeMonitor(["done"]), call="l3")
        self.assertTrue(response.success, response.data)
        self.assertEqual((policy.levels[0]["sub_task"], policy.levels[0]["atom"]), (None, None))
        self.assertEqual(response.data["receipt"]["instruction"].count("\n"), 0)

    def test_episode_memory_passes_the_episode_key(self):
        harness, policy, response = self.run_levels(FakeMonitor(["done"]), wall_oss=dict(atom_memory="episode"),
                                                    sub_task=SUB)
        self.assertTrue(response.success, response.data)
        self.assertEqual(policy.memory, [dict(memory="episode", episode_key=delegation.episode_key(harness))])
        self.assertEqual(delegation.episode_key(harness), "delegation-fixture/ep/1")

    def test_supervisor_advances_the_arm_motions(self):
        monitor = MotionMonitor([("normal", dict(left=NEXT, right=None)), ("normal", None), ("done", None)])
        harness, policy, response = self.run_levels(monitor, wall_oss=dict(atom_level_updates="supervisor"),
                                                    sub_task=SUB, left_arm_motion=LEFT)
        self.assertTrue(response.success, response.data)
        receipt = response.data["receipt"]
        native = harness.actor_presentation.present_text(harness.latest["task_instruction"]).strip()
        first = dict(global_task=native, sub_task=SUB, atom=dict(left=LEFT, right=None))
        second = dict(first, atom=dict(left=NEXT, right=None), atom_key=1)
        # Checked after every chunk; the update reaches the policy from the next chunk on, with a new atom_key.
        self.assertEqual(policy.levels, [first, second, second])
        self.assertEqual((receipt["stop_reason"], receipt["policy_steps_used"]), ("monitor_done", 72))
        self.assertEqual(receipt["instruction"], atom_levels.render(first))
        self.assertEqual(receipt["atom_updates"], [dict(policy_steps=24, atom_key=1,
                                                        atom_task="Left arm: Grasp the red apple on the table; right arm: "
                                                                  "Keep still.", supervisor_reason="scripted normal")])
        contexts = [call[0] for call in monitor.calls]
        # The supervisor judges the Sub Task for done and sees the current motions in its addendum.
        self.assertEqual([context["instruction"] for context in contexts], [SUB + "."] * 3)
        self.assertIn("Left arm: " + LEFT + "; right arm: Keep still.", contexts[0]["addendum"])
        self.assertIn("Left arm: Grasp the red apple on the table; right arm: Keep still.", contexts[1]["addendum"])
        events = [event["payload"] for event in harness.store.events(limit=1000)
                  if event["type"] == "policy_delegation.atom_update"]
        self.assertEqual([(event["applied"], event["atom_key"]) for event in events], [(True, 1)])

    def test_updates_are_ignored_unless_allowed(self):
        # A proposal with done, an unchanged or all-still proposal: not applied (the last two logged as such).
        monitor = MotionMonitor([("normal", dict(left=LEFT, right=None)), ("normal", dict(left=None, right=None)),
                                 ("done", dict(left=NEXT, right=None))])
        harness, policy, response = self.run_levels(monitor, wall_oss=dict(atom_level_updates="supervisor"),
                                                    sub_task=SUB, left_arm_motion=LEFT)
        self.assertEqual(response.data["receipt"]["atom_updates"], [])
        self.assertTrue(all("atom_key" not in levels for levels in policy.levels))
        events = [event["payload"] for event in harness.store.events(limit=1000)
                  if event["type"] == "policy_delegation.atom_update"]
        self.assertEqual([(event["applied"], event["error"]) for event in events],
                         [(False, "next_motion_unchanged"), (False, "next_motion_both_still")])
        # Fixed texts (the default) or no Sub Task: no addendum, proposals ignored, no atom_updates in the receipt.
        for wall_oss, args in ((None, dict(sub_task=SUB, left_arm_motion=LEFT)),
                               (dict(atom_level_updates="supervisor"), dict(left_arm_motion=LEFT))):
            monitor = MotionMonitor([("normal", dict(left=NEXT, right=None)), ("done", None)])
            harness, policy, response = self.run_levels(monitor, call="fx", wall_oss=wall_oss, **args)
            receipt = response.data["receipt"]
            self.assertNotIn("atom_updates", receipt)
            self.assertEqual(len({json.dumps(levels, sort_keys=True) for levels in policy.levels}), 1)
            self.assertTrue(all("addendum" not in call[0] for call in monitor.calls))
            self.assertTrue(monitor.calls[0][0]["instruction"].startswith("Arm motions: Left arm: " + LEFT))

    def test_rejections(self):
        with self.assertRaisesRegex(ValueError, "instruction_not_used_at_this_gate|invalid_tool_arguments"):
            self.run_levels(instruction="Do the task.")
        with self.assertRaisesRegex(ValueError, "invalid_sub_task|invalid_tool_arguments"):
            self.run_levels(call="blank", sub_task="  ")
        settings = Config.from_dict(dict(wall_oss=dict(adapter="atom", gate="pickplace_v9"))).wall_oss
        with self.assertRaisesRegex(ValueError, "task_level_fields_unavailable_at_this_gate"):
            delegation._request(dict(observation_id="o", instruction="x", sub_task=SUB), settings, 1000)


if __name__ == "__main__":
    unittest.main()
