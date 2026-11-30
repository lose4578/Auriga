"""scripts/robocasa_identity_render.py: the archived-payload reader, the difference report, the startup payload of
two cells of the 2026-11-18 baseline run (tests/fixtures/robocasa_baseline_payload.json), the compliant condition's
startup payload (tests/fixtures/robocasa_compliant_startup.json) with its scan for task truth, the episode end and
episode identity, the same payload with the public task rules (tests/fixtures/robocasa_compliant_rules_startup.json),
which adds exactly the cell's rules and their one guidance sentence, the same with catalogue version 2
(tests/fixtures/robocasa_compliant_rules_v2_startup.json), which differs from it in the cell's rules alone, the
Phase-2 condition's startup payload (tests/fixtures/robocasa_horizon_startup.json) with the same scan, and the
development condition's (tests/fixtures/robocasa_dev_startup.json), which adds the cell's version 2 rules, their
guidance sentence and the robot_action contract of carry safety and the early stop to the Phase-2 payload."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/fixtures/robocasa_v1_startup.json"
BASELINE = ROOT / "tests/fixtures/robocasa_baseline_payload.json"
COMPLIANT = ROOT / "tests/fixtures/robocasa_compliant_startup.json"
COMPLIANT_RULES = ROOT / "tests/fixtures/robocasa_compliant_rules_startup.json"
COMPLIANT_RULES_V2 = ROOT / "tests/fixtures/robocasa_compliant_rules_v2_startup.json"
HORIZON = ROOT / "tests/fixtures/robocasa_horizon_startup.json"
DEV = ROOT / "tests/fixtures/robocasa_dev_startup.json"
GROUP = ROOT / "benchmarks/robocasa365-target50-dev/group.json"
# What no model-visible startup text of the compliant condition may contain: the privileged task predicates and their
# tools, the success check, any statement of the episode end (also as the v1 budget label), the v1 continuation text,
# the non-official camera, the v1 prompt defect, and the episode identity as JSON keys (task class names are checked
# separately).
FORBIDDEN = ("task_progress", "success_criteria", "_check_success", "terminal condition", "ends automatically",
             "ignore_done", "任务还没完成", "navview", "not available for this backend", '"seed"', '"split"')
# Memory offered across tasks or episodes: also forbidden under the profile, whose operation memory is the episode's own.
PROFILE_FORBIDDEN = FORBIDDEN + ("cross-task", "across tasks", "across episodes")
# Every model-visible startup field of a render: the task prompt, the developer instructions (they carry the startup
# capabilities), the registry catalogue, the Codex dynamic tools, the complete thread/start and first turn/start
# parameters, and a full robot_capabilities read.
VISIBLE = ("prompt", "developer_instructions", "catalog", "dynamic_tools", "thread_start", "first_turn",
           "capabilities_full")


def load_script():
    spec = importlib.util.spec_from_file_location("robocasa_identity_render", ROOT / "scripts/robocasa_identity_render.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


render = load_script()


def visible_strings(payload):
    """(field, string) for every string of the model-visible fields of a render, object keys included."""
    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                yield key
                yield from walk(item)
        elif isinstance(value, list):
            for item in value:
                yield from walk(item)
        elif isinstance(value, str):
            yield value
    return [(field, text) for field in VISIBLE for text in walk(payload[field])]


def leaks(payload, task_names, forbidden=PROFILE_FORBIDDEN):
    """Every forbidden substring, task class name and identity key found in the model-visible fields of a render."""
    found = set()
    for field, text in visible_strings(payload):
        found.update((field, word) for word in forbidden + tuple(task_names) if word in text)
        found.update((field, f"key:{text}") for key in ("seed", "split", "task") if text == key)
    return sorted(found)


def tool(name, description="d", defer=False):
    value = dict(type="function", name=name, description=description, inputSchema={"type": "object"})
    if defer:
        value["deferLoading"] = True
    return value


class ArchivedPayloadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, records):
        path = self.root / "codex-raw.jsonl"
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
        return path

    def test_the_first_sent_thread_start_and_turn_start_are_the_reference_with_the_run_scrubbed(self):
        run = "/runs/t340/OpenDrawer-s2"
        tools = [tool("robot_action"), dict(type="namespace", name="auriga", description="n",
                                              tools=[tool("robot_capabilities", defer=True)])]
        path = self.write([
            dict(direction="received", message=dict(method="thread/start", params=dict(developerInstructions="no"))),
            dict(direction="sent", message=dict(id=1, method="thread/start", params=dict(
                cwd=run + "/actor", developerInstructions=f"Read {run}/private/actor-source.", dynamicTools=tools,
                model="gpt-6-astra", config=dict(model_reasoning_effort="high")))),
            dict(direction="sent", message=dict(id=2, method="turn/start", params=dict(threadId="t", input=[
                dict(type="text", text="Complete the following native RoboCasa365 task: Open the drawer."),
                dict(type="image", url="data:")]))),
            dict(direction="sent", message=dict(id=3, method="turn/start", params=dict(threadId="t", input=[
                dict(type="text", text="later turn")]))),
            dict(direction="sent", message=dict(id=4, method="thread/start", params=dict(developerInstructions="helper")))])
        payload = render.archived_payload(path)
        self.assertEqual(payload["developer_instructions"], "Read <root>/run/private/actor-source.")
        self.assertEqual(payload["dynamic_tools"], tools)
        self.assertEqual(payload["prompt"], "Complete the following native RoboCasa365 task: Open the drawer.")
        self.assertEqual(payload["thread_settings"], dict(model="gpt-6-astra", effort="high"))
        self.assertEqual(payload["thread_start"]["cwd"], "<root>/run/actor")
        self.assertEqual(payload["thread_start"]["dynamicTools"], tools)
        self.assertEqual(payload["first_turn"], dict(input=[
            dict(type="text", text="Complete the following native RoboCasa365 task: Open the drawer."),
            dict(type="image", url="data:")]))                         # the per-run threadId is not compared

    def test_a_log_without_a_sent_thread_start_is_refused(self):
        with self.assertRaises(SystemExit):
            render.archived_payload(self.write([dict(direction="received", message=dict(method="turn/started"))]))


class DifferenceTests(unittest.TestCase):
    def test_every_text_tool_and_order_difference_is_reported(self):
        reference = dict(prompt="task\nbudget", developer_instructions="a\nb\nc",
                         thread_settings=dict(model="gpt-6-astra", effort="high"),
                         dynamic_tools=[tool("x"), tool("y"), dict(type="namespace", name="auriga", description="n",
                                                                   tools=[tool("z", defer=True)])],
                         catalog=[tool("x"), tool("z", defer=True), tool("y")])
        same = json.loads(json.dumps(reference))
        self.assertEqual(render.differences(same, reference), [])
        changed = json.loads(json.dumps(reference))
        changed["developer_instructions"] = "a\nB\nc"
        changed["thread_settings"]["effort"] = "xhigh"
        changed["dynamic_tools"][2]["tools"][0]["description"] = "changed"
        changed["catalog"] = [tool("x"), tool("y"), tool("z", defer=True)]
        found = render.differences(changed, reference)
        self.assertEqual(len(found), 4, found)
        self.assertTrue(found[0].startswith("thread_settings: render"))
        self.assertTrue(found[1].startswith("developer_instructions: text differs") and "-b" in found[1] and "+B" in found[1])
        self.assertTrue(found[2].startswith("dynamic_tools: auriga/z.description differs"))
        self.assertTrue(found[3].startswith("catalog: tool order/names differ"))
        # Only the fields a reference carries are compared (a catalogue has no instructions).
        self.assertEqual(render.differences(changed, dict(catalog=changed["catalog"])), [])

    def test_archived_references_ignore_key_order_but_not_list_order(self):
        rendered = dict(thread_start=dict(model="m", config=dict(a=1, b=2)),
                        dynamic_tools=[dict(name="x", inputSchema=dict(type="object", properties={}))])
        archived = dict(thread_start=dict(config=dict(b=2, a=1), model="m"),
                        dynamic_tools=[dict(inputSchema=dict(properties={}, type="object"), name="x")])
        self.assertEqual(render.differences(rendered, archived, ordered=False), [])
        found = render.differences(rendered, archived)
        self.assertEqual(len(found), 2, found)                      # against a render, key order counts
        archived["dynamic_tools"].append(dict(name="y"))
        self.assertTrue(render.differences(rendered, archived, ordered=False)[0].startswith(
            "dynamic_tools: tool order/names differ"))
        # A v1 render has no complete thread/start: only the fields both sides carry are compared.
        self.assertEqual(render.differences(dict(prompt="p"), dict(prompt="p", thread_start={})), [])

    def test_compare_exits_one_on_any_difference(self):
        with tempfile.TemporaryDirectory() as directory:
            left, right = Path(directory, "left.json"), Path(directory, "right.json")
            left.write_text(json.dumps(dict(prompt="p", developer_instructions="i", dynamic_tools=[tool("x")])))
            right.write_text(json.dumps(dict(prompt="p", developer_instructions="i", dynamic_tools=[tool("x")])))
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(render.main(["compare", str(left), "--render", str(right)]), 0)
            self.assertIn("0 difference(s)", output.getvalue())
            right.write_text(json.dumps(dict(prompt="q", developer_instructions="i", dynamic_tools=[tool("x")])))
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(render.main(["compare", str(left), "--render", str(right)]), 1)
            self.assertIn("prompt: text differs", output.getvalue())


class V1GoldenTests(unittest.TestCase):
    def test_the_v1_startup_golden_is_a_v1_render_of_the_fixture_cell(self):
        golden = json.loads(GOLDEN.read_text())
        self.assertEqual((golden["tree"], golden["config"]), ("v1", "configs/robocasa.json"))
        self.assertEqual(golden["cell"], dict(task="OpenDrawer", seed=2, instruction="Open the drawer.",
                                              map_window_steps=25))
        names = [item["name"] for item in golden["catalog"]]
        self.assertEqual(names[-6:], ["back_project_batch", "query_world_map", "robot_action", "success_criteria",
                                      "task_progress", "object_table"])
        self.assertIn("robot_action is not available for this backend.", golden["developer_instructions"])
        self.assertEqual(golden["thread_settings"], dict(model="gpt-6-astra", effort="high"))
        self.assertNotIn("<root>", golden["developer_instructions"])
        self.assertEqual(golden["first_turn"]["input"], [dict(type="text", text=golden["prompt"])])
        self.assertIsNone(golden["local_config"])


class BaselinePayloadTests(unittest.TestCase):
    """The parity condition renders exactly what two cells of the 2026-11-18 baseline run sent to Codex: every
    thread/start parameter (developer instructions, every dynamic tool's name, description and input schema in the
    archived order, model, effort, provider, approval, sandbox, fallback, cwd) and the first turn/start (task text,
    model, effort). The only normalisation is the run's own directory in cwd (<root>/run): the port names run
    directories differently. The archive was written with sorted object keys, so key order is compared against the
    v1 render instead (tests/test_robocasa_workbench.py)."""

    def test_the_parity_condition_renders_the_baseline_payload_of_both_cells(self):
        document = json.loads(BASELINE.read_text())
        self.assertEqual(sorted(document["cases"]), ["ArrangeTea_s2", "CloseFridge_s2"])
        for case in document["cases"]:
            with self.subTest(case=case):
                cell, reference = render.baseline_payload(BASELINE, case)
                rendered = render.render_payload(task=cell["task"], seed=cell["seed"], instruction=cell["instruction"],
                                                 map_window_steps=cell["map_window_steps"], ignore_local_config=True)
                self.assertEqual(rendered["config"], "configs/robocasa-v1-parity.json")
                self.assertEqual(render.differences(rendered, reference, ordered=False), [])
                # Nothing is left uncompared: the complete sent parameters of both requests.
                self.assertEqual(set(rendered["thread_start"]), set(reference["thread_start"]))
                self.assertEqual(set(rendered["first_turn"]), set(reference["first_turn"]))
                names = [tool["name"] for tool in reference["dynamic_tools"]]
                self.assertEqual(names[-1], "auriga")                  # the deferred-tool namespace, last
                self.assertIn("robot_action", names)

    def test_the_fixture_carries_no_run_identity(self):
        text = BASELINE.read_text()
        document = json.loads(text)
        for record in document["cases"].values():
            self.assertEqual(record["thread_start"]["cwd"], "<root>/run/actor")
            self.assertNotIn("threadId", record["first_turn"])
            self.assertNotIn("dynamicTools", record["thread_start"])   # stored once, shared by both cells


if __name__ == "__main__":
    unittest.main()


class CompliantPayloadTests(unittest.TestCase):
    """The compliant condition (configs/robocasa.json) renders its golden startup payload, and none of its
    model-visible startup text names task predicates, the success check, the episode end, the v1 camera or continuation
    text, a task class name or the episode's seed and split. The same scan finds them in the parity payload, so the scan
    itself is shown to detect what it looks for."""

    @classmethod
    def setUpClass(cls):
        cls.tasks = json.loads(GROUP.read_text())["tasks"]

    def test_the_compliant_condition_renders_its_golden_payload(self):
        golden = json.loads(COMPLIANT.read_text())
        self.assertEqual((golden["tree"], golden["config"], golden["local_config"]), ("port", "configs/robocasa.json", None))
        rendered = render.render_payload(condition="compliant", ignore_local_config=True)
        self.assertEqual(render.differences(rendered, golden), [])         # a render: key order counts
        self.assertEqual(set(rendered), set(golden))

    def test_no_model_visible_startup_text_names_task_truth_the_episode_end_or_its_identity(self):
        self.assertEqual(len(self.tasks), 50)
        self.assertEqual(leaks(json.loads(COMPLIANT.read_text()), self.tasks), [])
        cells = (("CloseFridge", 2, "Close the fridge door."), ("ArrangeTea", 7, "Place the tea bag in the mug."))
        for task, seed, instruction in cells:
            with self.subTest(task=task):
                rendered = render.render_payload(condition="compliant", task=task, seed=seed, instruction=instruction,
                                                 ignore_local_config=True)
                self.assertEqual(leaks(rendered, self.tasks), [])
                self.assertIn(instruction, rendered["prompt"])         # the language instruction is the task given
        # The condition publishes the world-point reads and object_table (their current tool texts, their
        # observation-contract sentence and guidance rules); the same contract without them (a development arm outside
        # the profile, which requires the observation record) is clean too.
        names = [tool["name"] for tool in json.loads(COMPLIANT.read_text())["catalog"]]
        self.assertLessEqual({"back_project_batch", "query_world_map", "object_table"}, set(names))
        with tempfile.TemporaryDirectory() as directory:
            document = json.loads((ROOT / "configs/robocasa.json").read_text())
            document["robocasa"].update(compliance="none", state_record="none", object_table=False)
            path = Path(directory) / "robocasa-without-world-points.json"
            path.write_text(json.dumps(document))
            rendered = render.render_payload(config=path, ignore_local_config=True)
        names = [tool["name"] for tool in rendered["catalog"]]
        self.assertFalse({"back_project_batch", "query_world_map", "object_table"} & set(names))
        self.assertNotIn("World points", rendered["developer_instructions"])
        self.assertEqual(leaks(rendered, self.tasks, FORBIDDEN), [])                # outside the profile: shared memory
        self.assertIn("cross-task", rendered["developer_instructions"])

    def test_the_horizon_condition_renders_its_golden_payload(self):
        """configs/robocasa-horizon.json (Phase 2) against its golden: a change to any model-visible startup text of the
        Phase-2 condition regenerates it deliberately. Against the Phase-1 golden it differs only in the native step
        budget (the prompt's budget line, capabilities.action_budget and the first turn that carries the prompt) and in
        the robot_action contract (the step receipts, the estimates, the remaining steps, the speed fields and the step
        economy); every other tool is the Phase-1 one."""
        golden = json.loads(HORIZON.read_text())
        self.assertEqual((golden["tree"], golden["config"], golden["local_config"]),
                         ("port", "configs/robocasa-horizon.json", None))
        rendered = render.render_payload(condition="horizon", ignore_local_config=True)
        self.assertEqual(render.differences(rendered, golden), [])         # a render: key order counts
        self.assertEqual(set(rendered), set(golden))
        self.assertEqual(leaks(golden, self.tasks), [])
        phase1 = json.loads(COMPLIANT.read_text())
        self.assertEqual({field for field in golden if golden[field] != phase1[field]},
                         {"config", "prompt", "developer_instructions", "dynamic_tools", "catalog", "thread_start",
                          "first_turn", "capabilities_full"})
        self.assertEqual([tool for tool in golden["catalog"] if tool["name"] != "robot_action"],
                         [tool for tool in phase1["catalog"] if tool["name"] != "robot_action"])
        prompt = [line for line in golden["prompt"].splitlines() if not line.startswith("Current native execution")]
        self.assertEqual(prompt, [line for line in phase1["prompt"].splitlines()
                                  if not line.startswith("Current native execution")])
        action = next(tool for tool in golden["catalog"] if tool["name"] == "robot_action")
        fields = action["inputSchema"]["properties"]["stages"]["items"]["properties"]
        self.assertLessEqual({"speed_preset", "speed_scale"}, set(fields))
        for text in ("native_step_parts", "estimated_native_steps", "native_steps_remaining", "Step economy is on"):
            self.assertIn(text, action["description"])

    def test_the_horizon_condition_states_its_native_step_budget_and_nothing_else_of_the_episode(self):
        """configs/robocasa-horizon.json (Phase 2): the same scan is clean, and the declared native step limit (the
        task's pinned registry horizon, 750 for OpenDrawer) reaches the prompt's budget line and the capabilities."""
        rendered = render.render_payload(condition="horizon", ignore_local_config=True)
        self.assertEqual(rendered["config"], "configs/robocasa-horizon.json")
        self.assertEqual(leaks(rendered, self.tasks), [])
        line = next(line for line in rendered["prompt"].splitlines()
                    if line.startswith("Current native execution budget: "))
        budget = json.loads(line.split(": ", 1)[1])
        self.assertEqual({key: budget[key] for key in ("native_steps_limit", "native_steps_remaining",
                                                       "native_steps_used")},
                         dict(native_steps_limit=750, native_steps_remaining=750, native_steps_used=0))
        self.assertIn('"action_budget":{"native_step_limit":750,', rendered["developer_instructions"])
        self.assertIn('"current_action_budget":{"native_steps_limit":750,"native_steps_remaining":750,'
                      '"native_steps_used":0', rendered["developer_instructions"])
        self.assertIn('"action_budget":{"native_step_limit":750,', rendered["capabilities_full"])
        # The Phase-1 golden declares no limit.
        golden = json.loads(COMPLIANT.read_text())
        self.assertIn('"native_steps_limit":null', golden["prompt"])

    def test_the_scan_finds_what_the_parity_payload_discloses(self):
        found = {word for _, word in leaks(render.render_payload(ignore_local_config=True), self.tasks)}
        self.assertLessEqual({"task_progress", "success_criteria", "_check_success", "terminal condition",
                              "ends automatically", "ignore_done", "navview", "not available for this backend",
                              "cross-task", '"seed"', '"split"', "OpenDrawer"}, found)

    def test_an_unknown_condition_is_refused(self):
        with self.assertRaises(SystemExit):
            render.render_payload(condition="unknown")


class CompliantRulesPayloadTests(unittest.TestCase):
    """configs/robocasa-rules.json (the compliant condition with robocasa.public_task_rules) renders its golden startup
    payload: the compliant payload with the cell's public task rules after the task text and one sentence of guidance,
    and nothing else changed. The rules name no internals, and the whole payload passes the compliant scan."""

    @classmethod
    def setUpClass(cls):
        cls.tasks = json.loads(GROUP.read_text())["tasks"]

    def test_the_rules_condition_renders_its_golden_payload(self):
        golden = json.loads(COMPLIANT_RULES.read_text())
        self.assertEqual((golden["tree"], golden["config"], golden["local_config"]),
                         ("port", "configs/robocasa-rules.json", None))
        rendered = render.render_payload(condition="compliant-rules", ignore_local_config=True)
        self.assertEqual(render.differences(rendered, golden), [])         # a render: key order counts
        self.assertEqual(set(rendered), set(golden))

    def test_only_the_rules_and_their_guidance_sentence_are_added(self):
        from auriga.cortex.context.public_task_rules import robocasa_public_task_rules
        from auriga.cortex.context.robocasa_guidance import task_rules_rule
        compliant, golden = json.loads(COMPLIANT.read_text()), json.loads(COMPLIANT_RULES.read_text())
        rules = robocasa_public_task_rules("OpenDrawer")["text"]
        sentence = task_rules_rule(object_table=True, world_points=True)
        anchor = "Do not read simulator files or evaluator state."
        self.assertEqual(golden["prompt"], compliant["prompt"].replace(anchor, anchor + "\n" + rules))
        self.assertEqual(golden["prompt"].count(rules), 1)
        before, separator, after = compliant["developer_instructions"].partition("\nRobot runtime capabilities\n")
        self.assertEqual(golden["developer_instructions"], before + sentence + separator + after)
        self.assertIn("(object_table, back_project_batch and the measured robot state)", sentence)
        self.assertEqual(golden["thread_start"], dict(compliant["thread_start"],
                                                      developerInstructions=golden["developer_instructions"]))
        self.assertEqual(golden["first_turn"], dict(compliant["first_turn"],
                                                    input=[dict(type="text", text=golden["prompt"])]))
        for field in ("catalog", "dynamic_tools", "capabilities_full", "thread_settings", "cell"):
            with self.subTest(field=field):
                self.assertEqual(golden[field], compliant[field])

    def test_no_model_visible_startup_text_names_task_truth_the_episode_end_or_its_identity(self):
        from test_robocasa_task_rules import EPISODE_END, internal_names
        self.assertEqual(leaks(json.loads(COMPLIANT_RULES.read_text()), self.tasks), [])
        cells = (("CloseFridge", 2, "Close the fridge door."), ("ArrangeTea", 7, "Place the tea bag in the mug."))
        for task, seed, instruction in cells:
            with self.subTest(task=task):
                rendered = render.render_payload(condition="compliant-rules", task=task, seed=seed,
                                                 instruction=instruction, ignore_local_config=True)
                self.assertEqual(leaks(rendered, self.tasks), [])
                # The cell's own rules, and only the guidance sentence beside them, on top of the compliant text.
                rules = rendered["prompt"].split("Do not read simulator files or evaluator state.\n", 1)[1]
                rules = rules.split("\nCurrent native execution budget: ", 1)[0]
                self.assertTrue(rules.startswith("Task success conditions:\n- "))
                self.assertEqual(internal_names(rules, self.tasks), [])
                self.assertEqual([word for word in EPISODE_END if word in rules], [])
                self.assertIn("Before ending a turn as complete, check every listed task success condition",
                              rendered["developer_instructions"])


class CompliantRulesV2PayloadTests(unittest.TestCase):
    """configs/robocasa-rules-v2.json (the rules condition with robocasa.public_task_rules_catalog=v2) renders its
    golden startup payload: the rules condition's payload with the cell's version 2 rules in place of version 1's and
    the guidance sentence naming the camera images among its evidence, and nothing else changed, and it passes the
    compliant scan; so do cells whose version 2 rules describe a fixture."""

    @classmethod
    def setUpClass(cls):
        cls.tasks = json.loads(GROUP.read_text())["tasks"]

    def test_the_rules_v2_condition_renders_its_golden_payload(self):
        golden = json.loads(COMPLIANT_RULES_V2.read_text())
        self.assertEqual((golden["tree"], golden["config"], golden["local_config"]),
                         ("port", "configs/robocasa-rules-v2.json", None))
        rendered = render.render_payload(condition="compliant-rules-v2", ignore_local_config=True)
        self.assertEqual(render.differences(rendered, golden), [])         # a render: key order counts
        self.assertEqual(set(rendered), set(golden))

    def test_only_the_rules_text_and_the_evidence_of_their_sentence_differ_from_the_rules_condition(self):
        from auriga.cortex.context.public_task_rules import robocasa_public_task_rules
        from auriga.cortex.context.robocasa_guidance import task_rules_rule
        rules, golden = json.loads(COMPLIANT_RULES.read_text()), json.loads(COMPLIANT_RULES_V2.read_text())
        v1, v2 = robocasa_public_task_rules("OpenDrawer")["text"], robocasa_public_task_rules("OpenDrawer", "v2")["text"]
        self.assertNotEqual(v1, v2)
        self.assertEqual(golden["prompt"], rules["prompt"].replace(v1, v2))
        self.assertEqual(golden["prompt"].count(v2), 1)
        self.assertEqual(golden["first_turn"], dict(rules["first_turn"], input=[dict(type="text", text=golden["prompt"])]))
        # Version 2 states visible evidence (the water stream, the flames, the coffee stream): its sentence lists the
        # camera images first; the version 1 sentence is unchanged.
        first = task_rules_rule(object_table=True, world_points=True)
        second = task_rules_rule(object_table=True, world_points=True, camera_images=True)
        self.assertIn("measured evidence (object_table, back_project_batch and the measured robot state)", first)
        self.assertIn("measured evidence (camera images, object_table, back_project_batch and the measured robot "
                      "state)", second)
        self.assertEqual((rules["developer_instructions"].count(first), golden["developer_instructions"].count(second)),
                         (1, 1))
        self.assertEqual(golden["developer_instructions"], rules["developer_instructions"].replace(first, second))
        self.assertEqual(golden["thread_start"], dict(rules["thread_start"],
                                                      developerInstructions=golden["developer_instructions"]))
        for field in ("catalog", "dynamic_tools", "capabilities_full", "thread_settings", "cell"):
            with self.subTest(field=field):
                self.assertEqual(golden[field], rules[field])

    def test_no_model_visible_startup_text_names_task_truth_the_episode_end_or_its_identity(self):
        from test_robocasa_task_rules import EPISODE_END, internal_names
        self.assertEqual(leaks(json.loads(COMPLIANT_RULES_V2.read_text()), self.tasks), [])
        cells = (("TurnOnSinkFaucet", 2, "Turn on the sink faucet."), ("TurnOffStove", 2, "Turn off the front left burner."),
                 ("CloseFridge", 2, "Close the fridge door."))
        for task, seed, instruction in cells:
            with self.subTest(task=task):
                rendered = render.render_payload(condition="compliant-rules-v2", task=task, seed=seed,
                                                 instruction=instruction, ignore_local_config=True)
                self.assertEqual(leaks(rendered, self.tasks), [])
                rules = rendered["prompt"].split("Do not read simulator files or evaluator state.\n", 1)[1]
                rules = rules.split("\nCurrent native execution budget: ", 1)[0]
                self.assertTrue(rules.startswith("Task success conditions:\n- "))
                self.assertEqual(internal_names(rules, self.tasks), [])
                self.assertEqual([word for word in EPISODE_END if word in rules], [])
                self.assertIn("travel", rules)


class DevPayloadTests(unittest.TestCase):
    """configs/robocasa-dev.json (the Phase-2 condition with the version 2 public task rules and carry safety) renders
    its golden startup payload: the Phase-2 payload with the cell's version 2 rules after the task text, their one
    guidance sentence and the robot_action contract with carry safety and without the early stop, and nothing else
    changed. It passes the compliant scan, and so do cells whose version 2 rules describe a fixture."""

    @classmethod
    def setUpClass(cls):
        cls.tasks = json.loads(GROUP.read_text())["tasks"]

    def test_the_dev_condition_renders_its_golden_payload(self):
        golden = json.loads(DEV.read_text())
        self.assertEqual((golden["tree"], golden["config"], golden["local_config"]),
                         ("port", "configs/robocasa-dev.json", None))
        rendered = render.render_payload(condition="dev", ignore_local_config=True)
        self.assertEqual(render.differences(rendered, golden), [])         # a render: key order counts
        self.assertEqual(set(rendered), set(golden))

    def test_only_the_rules_their_sentence_and_the_robot_action_contract_differ_from_the_horizon_condition(self):
        from auriga.cortex.context.public_task_rules import robocasa_public_task_rules
        from auriga.cortex.context.robocasa_guidance import task_rules_rule
        from auriga.runtime.tools.plugins.robocasa import RoboCasaToolPort, make_robocasa_tools
        horizon, golden = json.loads(HORIZON.read_text()), json.loads(DEV.read_text())
        rules = robocasa_public_task_rules("OpenDrawer", "v2")["text"]
        anchor = "Do not read simulator files or evaluator state."
        self.assertEqual(golden["prompt"], horizon["prompt"].replace(anchor, anchor + "\n" + rules))
        self.assertEqual(golden["prompt"].count(rules), 1)
        before, separator, after = horizon["developer_instructions"].partition("\nRobot runtime capabilities\n")
        self.assertEqual(golden["developer_instructions"],
                         before + task_rules_rule(object_table=True, world_points=True, camera_images=True) + separator
                         + after)
        self.assertEqual(golden["thread_start"], dict(horizon["thread_start"],
                                                      developerInstructions=golden["developer_instructions"],
                                                      dynamicTools=golden["dynamic_tools"]))
        self.assertEqual(golden["first_turn"], dict(horizon["first_turn"],
                                                    input=[dict(type="text", text=golden["prompt"])]))
        for field in ("capabilities_full", "thread_settings", "cell"):
            with self.subTest(field=field):
                self.assertEqual(golden[field], horizon[field])
        # Every other tool is the Phase-2 one; robot_action is the Phase-2 contract with carry safety (no early stop).
        for field in ("catalog", "dynamic_tools"):
            with self.subTest(field=field):
                self.assertEqual([tool for tool in golden[field] if tool.get("name") != "robot_action"],
                                 [tool for tool in horizon[field] if tool.get("name") != "robot_action"])
        action = next(tool for tool in golden["catalog"] if tool["name"] == "robot_action")
        expected = make_robocasa_tools(RoboCasaToolPort(None, None, None),
                                       cameras=("agentview", "agentview_right", "wrist"), world_maps=True,
                                       stage_steps=True, step_limit=True, step_estimates=True, speed_control=True,
                                       step_economy=True, carry_safety=True, motion_early_stop=False)[-1]
        self.assertEqual(json.dumps(action), json.dumps(expected.definition))        # key order counts
        self.assertEqual(expected.api_version, "2.2")
        for text in ("Step economy is on", "Carry safety is on."):
            self.assertIn(text, action["description"])
        self.assertNotIn("Early stop is on.", action["description"])
        self.assertNotIn("slow_progress", json.dumps(action["inputSchema"]))

    def test_no_model_visible_startup_text_names_task_truth_the_episode_end_or_its_identity(self):
        from auriga.cortex.context.public_task_rules import robocasa_public_task_rules
        from test_robocasa_task_rules import EPISODE_END, internal_names
        self.assertEqual(leaks(json.loads(DEV.read_text()), self.tasks), [])
        cells = (("TurnOnSinkFaucet", 2, "Turn on the sink faucet."),
                 ("TurnOffStove", 2, "Turn off the front left burner."), ("CloseFridge", 2, "Close the fridge door."))
        for task, seed, instruction in cells:
            with self.subTest(task=task):
                rendered = render.render_payload(condition="dev", task=task, seed=seed, instruction=instruction,
                                                 ignore_local_config=True)
                self.assertEqual(leaks(rendered, self.tasks), [])
                rules = rendered["prompt"].split("Do not read simulator files or evaluator state.\n", 1)[1]
                rules = rules.split("\nCurrent native execution budget: ", 1)[0]
                self.assertEqual(rules, robocasa_public_task_rules(task, "v2")["text"])
                self.assertEqual(internal_names(rules, self.tasks), [])
                self.assertEqual([word for word in EPISODE_END if word in rules], [])
