"""RoboCasa workbench hooks through the real Workbench, Harness and RoboCasa worker adapter (fixture kitchen).

Covered: the parity startup payload against the v1 render (gate C2: prompt, developer instructions, Codex
dynamicTools and catalogue byte for byte), the tool wiring per robocasa switch, the prompt hooks (benchmark name, no RoboDojo rule
catalogues or overrides, ARX notes withheld, the actor-source sentence, guidance, observation contract), the RoboCasa
startup contract of the compliant condition (no ARX execution text, handoff policy, robot-information briefing or
episode-end sentence; capabilities without the ARX handoff and batch records), the manifest fields read from
capabilities and config, and the resume guard for any Auriga backend worker.
"""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from auriga.apps.evaluation.episode import BENCHMARK_CONTINUATION, NEUTRAL_CONTINUATION, ContinuationPolicy
from auriga.apps.gateway.workbench import Workbench
from auriga.core.config import Config
from auriga.core.contracts import IDENTITY
from auriga.core.observation_policy import actor_policy
from auriga.core.storage.store import Store
from auriga.core.presentation.actor_output import ARX_STAGE_EXECUTION
from auriga.cortex.context import robocasa_guidance
from auriga.cortex.context.actor_instructions import NO_PACKAGE_INSTALL_SENTENCE
from auriga.cortex.context.robocasa_guidance import LEGACY_OBSERVATION_CONTRACT
from auriga.cortex.supervision import recovery_guidance
from auriga.runtime.tools.plugins import robocasa as robocasa_plugin
from robocasa_fixture import InProcessRobot
from support.fake_agent import FakeAgentSession

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/fixtures/robocasa_v1_startup.json"
BUDGET_LINE = ("- Budget: the episode has {} model requests in total and every tool call costs one. Spend them on "
               "robot_action programs that change the scene.")
TERMINAL_SENTENCE = "The environment ends execution automatically on its terminal condition. "


def load_render():
    spec = importlib.util.spec_from_file_location("robocasa_identity_render", ROOT / "scripts/robocasa_identity_render.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config_document(name):
    return json.loads((ROOT / "configs" / name).read_text())


class ParityPayloadTests(unittest.TestCase):
    """Gate C2 on the fixture cell: the port's model-visible startup payload is the v1 payload."""

    def test_parity_startup_payload_is_the_v1_payload(self):
        render = load_render()
        port = render.render_payload(ignore_local_config=True)
        self.assertEqual((port["tree"], port["local_config"]), ("port", None))
        self.assertEqual(render.differences(port, json.loads(GOLDEN.read_text())), [])


class WorkbenchHookTests(unittest.IsolatedAsyncioTestCase):
    async def start(self, name, features=None, start_options=None, task="OpenDrawer", **robocasa):
        workbench, created = self.workbench(name, features, task, **robocasa)
        await workbench.start("", benchmark=True, **(start_options or {}))
        session, = created
        prompt = next(call for call in session.calls if call[0] == "run_turn")[1]
        manifest = json.loads((workbench.root / "manifest.json").read_text())
        return workbench, session, prompt, manifest

    def workbench(self, name, features=None, task="OpenDrawer", **robocasa):
        """A Workbench of the configs/<name> condition on the fixture kitchen, and the sessions it creates."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        document = config_document(name)
        document["robocasa"] = dict(document.get("robocasa", {}), **robocasa)
        document["backend"].update(root=str(root), python=sys.executable)
        document.setdefault("run", {}).update(task=task, seed=2, benchmark=True)
        document["features"].update(grasp_memory_dir=str(root / "memory"), terminal=False, **(features or {}))
        source = root / "config.json"
        source.write_text(json.dumps(document))
        with patch("auriga.core.config.LOCAL_CONFIG_PATH", root / "no-local-config.json"):
            config = Config.load(source, environ={}, overrides={"model": {"codex_home": str(root / "codex-home")}})
        robot = InProcessRobot(root / "robot", config)
        self.addCleanup(robot.close)
        created = []

        def create(config, run_dir, store, tool_handler, *, price_card=None, task_planning=None):
            session = FakeAgentSession(run_dir, store, tool_handler, price_card=price_card)
            native_start = session.start

            def start(tools, instructions, resume_thread_id=None):
                session.instructions = instructions               # what the session receives at start
                return native_start(tools, instructions, resume_thread_id)
            session.start = start
            created.append(session)
            return session
        with patch("auriga.apps.gateway.workbench.create_session", side_effect=create):
            workbench = Workbench(root / "run", robot=robot, config=config)
        self.addAsyncCleanup(workbench.close)
        return workbench, created

    @staticmethod
    def task_prompt(workbench):
        record, = [item for item in workbench.store.records("configuration") if "prompt" in item]
        return record

    async def test_parity_run_prompt_tools_and_manifest(self):
        workbench, session, prompt, manifest = await self.start("robocasa-v1-parity.json")
        self.assertTrue(prompt.startswith("Complete the following native RoboCasa365 task: Open the drawer.\n"))
        self.assertNotIn("RoboDojo", prompt)
        self.assertNotIn("Task notes:", prompt)
        self.assertIn(TERMINAL_SENTENCE, prompt)                             # v1 text, kept for parity
        instructions = session.instructions
        self.assertIn("## Observation contract\n" + LEGACY_OBSERVATION_CONTRACT, instructions)
        self.assertNotIn("Read the public Harness implementation under", instructions)
        self.assertIn(BUDGET_LINE.format(100), instructions)
        # The v1 startup text carried the ARX execution text, handoff policy and robot-information briefing.
        for kept in ("Robot physical information\n", "\n\nHarness instructions\n", "## Motion planning",
                     "## Run handoff policy", "geometry_image is an optional illustrative drawing"):
            self.assertIn(kept, instructions)
        capabilities = workbench.harness.capabilities
        self.assertIn("handoff_policy", capabilities)
        self.assertFalse(workbench.harness.operation_memory.episode_scope)    # the parity texts, as v1
        self.assertIn('"stage_execution":' + json.dumps(ARX_STAGE_EXECUTION), instructions)
        catalog = [tool["name"] for tool in workbench.actor_tools()]
        self.assertEqual(catalog[-6:], ["back_project_batch", "query_world_map", "robot_action", "success_criteria",
                                        "task_progress", "object_table"])
        self.assertEqual(catalog.count("robot_action"), 1)
        tools = {tool["name"]: tool for tool in manifest["tool_catalog"]["tools"]}
        self.assertEqual((tools["robot_action"]["api_version"], tools["robot_action"]["parallel"]), ("2.0", False))
        self.assertEqual((manifest["data_origin"], manifest["runtime_protocol"], manifest["model_request_limit"]),
                         ("robocasa_runtime", "robocasa-native-v1", 100))
        self.assertEqual((manifest["tracking_guard"]["enabled"], manifest["joint_replan"]["enabled"]), (False, False))
        self.assertEqual(manifest["actor_information_policy"],
                         "robocasa-rgb-proprio-world-map-privileged-task-predicates-v1")
        self.assertEqual(manifest["actor_information_disclosure"]["privileged_task_queries"],
                         ["success_criteria", "task_progress"])
        self.assertEqual((manifest["public_task_rules"], manifest["task_instruction_override"]), (None, None))
        self.assertEqual(manifest["task_notes_config"]["default_withheld"],
                         dict(configured=True, reason="arx_operation_notes_not_applicable_to_backend"))
        self.assertFalse(manifest["task_notes_config"]["default_enabled"])
        self.assertIsNone(manifest["task_notes"])
        # The continuation the run will send is fixed at start and recorded as sent: the v1 text and the recovery
        # wording without native-step budgets.
        self.assertEqual(workbench.continuation_policy, ContinuationPolicy(BENCHMARK_CONTINUATION, True))
        guidance = self.task_prompt(workbench)["completion_guidance"]
        self.assertEqual((guidance["continuation_prompt"], guidance["recovery_guidance"]),
                         (BENCHMARK_CONTINUATION, dict(version=recovery_guidance.EVIDENCE_VERSION,
                                                       instructions=recovery_guidance.UNBUDGETED_EVIDENCE_INSTRUCTIONS,
                                                       context="current actor observation; measured home status")))

    async def test_the_compliant_condition_states_the_robocasa_contract_and_only_what_the_run_supports(self):
        workbench, session, prompt, manifest = await self.start("robocasa.json")
        self.assertEqual(workbench.config.robocasa.compliance, "policy_observations_v2")
        self.assertTrue(prompt.startswith("Complete the following native RoboCasa365 task: Open the drawer.\n"))
        self.assertIn("Use permitted RGB, measured state and tools; inspect actual feedback. Do not read simulator files "
                      "or evaluator state.\nCurrent native execution budget: ", prompt)
        self.assertNotIn(TERMINAL_SENTENCE, prompt)
        instructions = session.instructions
        self.assertTrue(instructions.startswith(robocasa_guidance.TASK_INSTRUCTIONS))
        self.assertIn("## Observation contract\nYour observation contract is RGB from the agentview, agentview_right and "
                      "wrist cameras, the measured end-effector pose, mobile-base pose, torso height and gripper finger "
                      "opening", instructions)
        self.assertIn("they reach you only through back_project_batch, query_world_map, robot_action target_px and "
                      "object_table, and the depth images and camera parameters are not delivered", instructions)
        self.assertIn("robot_action is the only physical tool", instructions)
        self.assertIn("\n\n" + robocasa_guidance.guidance(request_limit=100, object_table=True, world_points=True)
                      + "\nRobot runtime capabilities\n", instructions)
        for absent in ("navview", "success_criteria", "task_progress", "robot_action is not available",
                       "Read the public Harness implementation", "Robot physical information", "Harness instructions",
                       "## Motion planning", "## Run handoff policy", "link6", "ARX", "geometry_image", "handoff",
                       "stage_execution", "terminal condition", "ends automatically", "/harness", "python3 -m pip"):
            self.assertNotIn(absent, instructions)
        capabilities = workbench.harness.capabilities
        self.assertNotIn("handoff_policy", capabilities)
        for key in ("task", "split", "seed", "native_evaluator"):           # the instruction identifies the episode
            self.assertNotIn(key, capabilities)
        # Memory is the episode's own and the startup text says so; the budget label names no episode-end rule.
        self.assertTrue(workbench.harness.operation_memory.episode_scope)
        self.assertIn("\n## Episode memory\n", instructions)
        self.assertEqual(capabilities["action_budget"], {"native_step_limit": None, "source": "unbounded"})
        events = [event for event in workbench.store.events(limit=500) if event["type"] == "robot_information.initialized"]
        self.assertEqual(events[0]["payload"]["order"], ["harness_instructions", "task", "task_notes"])
        # The condition runs sandboxed without package egress, and the instructions say so.
        self.assertIn("files and memory inside your sandbox.\n" + NO_PACKAGE_INSTALL_SENTENCE, instructions)
        self.assertEqual(workbench.harness.program_services().sandbox_enabled, True)
        # The world-point reads and object_table on the official cameras; no privileged task query.
        names = [tool["name"] for tool in workbench.actor_tools()]
        self.assertEqual(names[-4:], ["back_project_batch", "query_world_map", "robot_action", "object_table"])
        self.assertFalse({"success_criteria", "task_progress"} & workbench.harness.tool_registry.names)
        self.assertEqual([camera["camera_id"] for camera in workbench.harness.latest["cameras"]],
                         ["agentview", "agentview_right", "wrist"])
        self.assertEqual(manifest["capabilities"]["observer_video"], True)          # the current worker contract
        self.assertEqual(manifest["actor_information_policy"], "robocasa-rgb-proprio-world-map-no-task-truth-v1")
        self.assertEqual(manifest["actor_information_disclosure"],
                         dict(privileged_task_queries=[], world_map_queries=["back_project_batch", "query_world_map"]))
        self.assertEqual(manifest["grasp_memory_check"],
                         dict(grasp_memory_dir=workbench.config.features.grasp_memory_dir, state="absent",
                              policy="fresh_per_episode"))
        self.assertEqual(workbench.continuation_policy, ContinuationPolicy(NEUTRAL_CONTINUATION, neutral_recovery=True))
        guidance = self.task_prompt(workbench)["completion_guidance"]
        self.assertEqual((guidance["continuation_prompt"], guidance["recovery_guidance"]["instructions"],
                          guidance["recovery_guidance"]["context"], guidance["recovery_guidance"]["wording"]),
                         (NEUTRAL_CONTINUATION, recovery_guidance.NEUTRAL_EVIDENCE_INSTRUCTIONS,
                          "current actor observation and native budget; measured home status", "neutral"))
        self.assertEqual(manifest["benchmark_terminal_policy"], "native_terminal_and_task_limits_v3")
        # No public task rules unless robocasa.public_task_rules (configs/robocasa-rules.json) lists them.
        self.assertEqual((manifest["public_task_rules"], self.task_prompt(workbench)["public_task_rules"]), (None, None))
        self.assertNotIn("Task success conditions", prompt)
        self.assertNotIn(robocasa_guidance.task_rules_rule(object_table=True, world_points=True), instructions)

    async def test_the_rules_condition_lists_and_archives_the_task_rules_with_one_guidance_sentence(self):
        """configs/robocasa-rules.json: the compliant condition plus the episode task's public success conditions after
        the task text (archived in the manifest and the task-prompt record with their provenance) and the one guidance
        sentence; the prompt and instructions are otherwise the compliant condition's."""
        from auriga.cortex.context.public_task_rules import robocasa_public_task_rules
        _, compliant_session, compliant_prompt, _ = await self.start("robocasa.json")
        workbench, session, prompt, manifest = await self.start("robocasa-rules.json")
        self.assertEqual((workbench.config.robocasa.compliance, workbench.config.robocasa.public_task_rules),
                         ("policy_observations_v2", True))
        rules = robocasa_public_task_rules("OpenDrawer")
        anchor = "Do not read simulator files or evaluator state."
        self.assertEqual(prompt, compliant_prompt.replace(anchor, anchor + "\n" + rules["text"]))
        self.assertIn(anchor + "\nTask success conditions:\n- The drawer is the top drawer", prompt)
        self.assertEqual(manifest["public_task_rules"], rules)
        self.assertEqual(self.task_prompt(workbench)["public_task_rules"], rules)
        self.assertEqual(manifest["public_task_rules"]["derived_from"]["version"], "1.0.1")
        self.assertIsNone(manifest["task_instruction_override"])               # the RoboDojo overrides never apply
        self.assertIn("cortex/context/robocasa_task_rules.json", manifest["source_sha256"])
        sentence = robocasa_guidance.task_rules_rule(object_table=True, world_points=True)
        self.assertEqual(session.instructions.count(sentence), 1)
        self.assertEqual(session.instructions.replace(sentence, ""), compliant_session.instructions)
        # Provenance stays in the archive: the actor reads neither the source lines nor the RoboCasa commit.
        for item in (*rules["source_lines"], rules["derived_from"]["commit"], rules["catalog_sha256"]):
            self.assertNotIn(item, prompt + session.instructions)

    async def test_the_rules_v2_condition_lists_and_archives_the_version_2_rules(self):
        """configs/robocasa-rules-v2.json: the rules condition with catalogue version 2. The prompt is the rules
        condition's with the task's version 2 rules in place of version 1's, the instructions are the rules
        condition's with the guidance sentence naming the camera images among its evidence, and the manifest and
        task-prompt record archive the version 2 record with its fixture-model provenance, none of which reaches the
        actor."""
        from auriga.cortex.context.public_task_rules import robocasa_public_task_rules
        for task in ("OpenDrawer", "TurnOnSinkFaucet"):
            with self.subTest(task=task):
                _, rules_session, rules_prompt, _ = await self.start("robocasa-rules.json", task=task)
                workbench, session, prompt, manifest = await self.start("robocasa-rules-v2.json", task=task)
                self.assertEqual(workbench.config.robocasa.public_task_rules_catalog, "v2")
                v1, v2 = robocasa_public_task_rules(task), robocasa_public_task_rules(task, "v2")
                self.assertNotEqual(v1["text"], v2["text"])
                self.assertEqual(prompt, rules_prompt.replace(v1["text"], v2["text"]))
                self.assertEqual(prompt.count(v2["text"]), 1)
                first = robocasa_guidance.task_rules_rule(object_table=True, world_points=True)
                second = robocasa_guidance.task_rules_rule(object_table=True, world_points=True, camera_images=True)
                self.assertEqual(session.instructions.count(second), 1)
                self.assertEqual(session.instructions, rules_session.instructions.replace(first, second))
                self.assertEqual(manifest["public_task_rules"], v2)
                self.assertEqual(self.task_prompt(workbench)["public_task_rules"], v2)
                self.assertEqual(manifest["public_task_rules"]["version"], 2)
                self.assertIn("cortex/context/robocasa_task_rules_v2.json", manifest["source_sha256"])
                fixtures = v2["derived_from"]["fixture_models"]
                for item in (*v2["source_lines"], v2["derived_from"]["commit"], v2["catalog_sha256"],
                             *(value["model_files_sha256"] for value in fixtures["categories"].values())):
                    self.assertNotIn(item, prompt + session.instructions)

    async def test_a_task_without_public_rules_is_refused_before_the_robot_starts(self):
        workbench, created = self.workbench("robocasa-rules.json", task="NotATarget50Task")
        starts = []
        workbench.robot.start = lambda: starts.append("start")
        with self.assertRaisesRegex(ValueError, "^robocasa_public_task_rules_unavailable:NotATarget50Task"):
            await workbench.start("", benchmark=True)
        self.assertEqual(starts, [])
        self.assertEqual([call[0] for session in created for call in session.calls], [])
        self.assertFalse((workbench.root / "manifest.json").exists())

    async def test_the_compliant_condition_ends_at_the_first_success_without_evaluator_fields(self):
        """configs/robocasa.json end to end on the fixture kitchen: the success latched at native step 7 stops the
        stage program there, the ended terminal reaches the Harness before the receipt, the verdict is recorded, and
        nothing the actor receives carries an evaluator field."""
        workbench, _, _, _ = await self.start("robocasa.json")
        harness, robot = workbench.harness, workbench.harness.robot
        robot.adapter.kitchen.env.success_after_steps = 7
        correlation = dict(thread_id="thread", turn_id="turn", tool_call_id="plan")
        self.assertTrue(harness.invoke("task_plan", {"operation": "submit", "plan": "wait", "ledger": []}, correlation,
                                       role="actor").success)
        stages = [{"kind": "wait", "steps": 5}, {"kind": "wait", "steps": 5}, {"kind": "wait", "steps": 5}]
        response = harness.invoke("robot_action", {"stages": stages}, dict(correlation, tool_call_id="act"), role="actor")
        receipt = response.data["receipt"]
        self.assertEqual((receipt["status"], receipt["executed_native_steps"]), ("stopped", 7))
        # The stage the latch stopped reads like any stopped stage: no receipt text names the episode end.
        self.assertEqual([stage.get("reason") for stage in receipt["primitive_result"]["stages"]], [None, "stopped"])
        from auriga.core.observation_policy import EVALUATOR_FIELDS, evaluator_field_path
        self.assertIsNone(evaluator_field_path(response.data, EVALUATOR_FIELDS))
        from test_robocasa_compliant_worker import actor_visible_leaks
        presented = harness.actor_output.present(response, tool="robot_action")
        self.assertEqual(actor_visible_leaks([receipt, presented["contentItems"]]), [])
        self.assertEqual((robot.adapter.native_steps, robot.adapter.kitchen.native_success_checks), (7, 7))
        self.assertTrue(harness.episode_done.is_set())
        self.assertEqual({key: harness.episode_terminal[key] for key in ("ended", "reason", "success", "first_success_step")},
                         dict(ended=True, reason="native_success", success=True, first_success_step=7))
        self.assertEqual(workbench.store.read_state("runtime", "native_verdict")["success"], True)
        self.assertIsNone(harness.boundary_violation)
        late = harness.invoke("robot_action", {"stages": [{"kind": "wait", "steps": 1}]},
                              dict(correlation, tool_call_id="late"), role="actor")
        self.assertEqual(late.data["receipt"]["status"], "rejected")
        self.assertEqual((robot.adapter.native_steps, len(robot.executions)), (7, 1))       # nothing stepped after it
        # A later observation or world-point read is refused with the neutral code; nothing renders.
        from auriga.core.tool_errors import error_payload
        from auriga.robot.backends.robodojo.robot_process import NativeEpisodeEnded
        refusals = []
        for name, arguments in (("robot_observe", {}), ("back_project_batch", {"pixels": [[1, 1]]})):
            with self.assertRaises(NativeEpisodeEnded) as raised:
                harness.invoke(name, arguments, dict(correlation, tool_call_id="late-" + name), role="actor")
            refusals.append(error_payload(raised.exception, tool=name, arguments=arguments))
        self.assertEqual([item["error"] for item in refusals], ["ValueError: robot_request_refused"] * 2)
        self.assertEqual(actor_visible_leaks([late.data["receipt"], refusals]), [])
        self.assertEqual(harness.episode_terminal["first_success_step"], 7)                # unchanged by the refusals

    async def test_the_phase_1_condition_shows_no_step_budget_stage_steps_or_estimates(self):
        """configs/robocasa.json declares no native step limit and leaves the Phase-2 switches off: the execute display
        names no remaining steps, no stage row carries native_steps and a preview carries no estimate."""
        workbench, _, _, _ = await self.start("robocasa.json")
        harness = workbench.harness
        correlation = dict(thread_id="thread", turn_id="turn", tool_call_id="plan")
        self.assertTrue(harness.invoke("task_plan", {"operation": "submit", "plan": "wait", "ledger": []}, correlation,
                                       role="actor").success)
        stages = [{"kind": "wait", "steps": 3}]
        preview = harness.invoke("robot_action", {"mode": "preview", "stages": stages},
                                 dict(correlation, tool_call_id="preview"), role="actor").data
        response = harness.invoke("robot_action", {"stages": stages}, dict(correlation, tool_call_id="act"),
                                  role="actor")
        display = json.loads(harness.actor_output.present(response)["contentItems"][0]["text"])
        self.assertEqual(display["executed_native_steps"], 3)
        self.assertNotIn("native_steps_remaining", display)
        self.assertNotIn('"native_steps"', json.dumps(response.data))
        self.assertNotIn("estimated_native_steps", json.dumps(preview))
        description = harness.tool_registry.spec("robot_action", role="actor").definition["description"]
        for text in (robocasa_plugin.STEP_LIMIT_TEXT, robocasa_plugin.stage_steps_text(), "estimated_native_steps"):
            self.assertNotIn(text, description)

    async def test_the_horizon_condition_carries_its_native_step_budget_end_to_end(self):
        """configs/robocasa-horizon.json on the fixture kitchen: the declared limit (the pinned registry horizon,
        750 for OpenDrawer) reaches the prompt's budget line, the capabilities, the recovery guidance record, every
        receipt's action_budget, the observation bundles and what the actor reads with an action result; the per-stage
        native steps sum to the executed steps; a preview estimates a program against the remaining steps and marks it
        without refusing it; and the episode ends after exactly 750 native steps without an evaluator field reaching
        the actor."""
        workbench, session, prompt, manifest = await self.start("robocasa-horizon.json")
        harness, robot = workbench.harness, workbench.harness.robot
        line = next(line for line in prompt.splitlines() if line.startswith("Current native execution budget: "))
        budget = json.loads(line.split(": ", 1)[1])
        self.assertEqual((budget["native_steps_limit"], budget["native_steps_remaining"], budget["native_steps_used"]),
                         (750, 750, 0))
        self.assertEqual(harness.capabilities["action_budget"]["native_step_limit"], 750)   # the declared limit
        guidance = self.task_prompt(workbench)["completion_guidance"]["recovery_guidance"]
        self.assertEqual((guidance["wording"], guidance["instructions"]),
                         ("neutral_budgeted", recovery_guidance.NEUTRAL_BUDGETED_EVIDENCE_INSTRUCTIONS))
        correlation = dict(thread_id="thread", turn_id="turn", tool_call_id="plan")
        self.assertTrue(harness.invoke("task_plan", {"operation": "submit", "plan": "wait", "ledger": []}, correlation,
                                       role="actor").success)
        stages = [{"kind": "wait", "steps": 5}, {"kind": "wait", "steps": 5}]
        response = harness.invoke("robot_action", {"stages": stages}, dict(correlation, tool_call_id="act"),
                                  role="actor")
        receipt = response.data["receipt"]
        self.assertEqual((receipt["status"], receipt["executed_native_steps"]), ("completed", 10))
        self.assertEqual({key: receipt["action_budget"][key] for key in ("native_steps_used", "native_steps_limit",
                                                                         "native_steps_remaining")},
                         dict(native_steps_used=10, native_steps_limit=750, native_steps_remaining=740))
        self.assertEqual([row["native_steps"] for row in receipt["primitive_result"]["stages"]], [5, 5])
        bundle = workbench.store.read("observation", receipt["result_observation_id"])
        self.assertEqual(bundle["action_budget"]["native_steps_remaining"], 740)
        # What the actor reads with the result: native_steps_remaining next to executed_native_steps, and the attached
        # observation's current budget.
        texts = [json.loads(item["text"]) for item in harness.actor_output.present(response)["contentItems"]
                 if item.get("type") == "inputText" and item["text"].startswith("{")]
        display, observation = texts[0], next(text for text in texts if "current_action_budget" in text)
        self.assertEqual((display["status"], display["executed_native_steps"], display["native_steps_remaining"]),
                         ("completed", 10, 740))
        self.assertEqual((observation["current_action_budget"]["native_steps_remaining"],
                          observation["current_action_budget"]["native_steps_limit"]), (740, 750))
        self.assertIn(robocasa_plugin.STEP_LIMIT_TEXT, workbench.harness.tool_registry.spec(
            "robot_action", role="actor").definition["description"])
        # The preview estimates the program against the remaining steps and marks it; executing it is not refused.
        long_program = [{"kind": "wait", "steps": 100}] * 8
        preview = harness.invoke("robot_action", {"mode": "preview", "stages": long_program},
                                 dict(correlation, tool_call_id="preview"), role="actor").data
        self.assertEqual((preview["estimated_native_steps"], preview["native_steps_remaining"],
                          preview["estimate_exceeds_remaining"]), (800, 740, True))
        self.assertEqual(robot.adapter.native_steps, 10)
        # Run into the horizon: the program stops at native step 750, and the ended terminal reaches the Harness.
        late = harness.invoke("robot_action", {"stages": long_program},
                              dict(correlation, tool_call_id="horizon"), role="actor")
        receipt = late.data["receipt"]
        self.assertEqual((receipt["status"], receipt["executed_native_steps"], robot.adapter.native_steps),
                         ("stopped", 740, 750))
        self.assertEqual(sum(row["native_steps"] for row in receipt["primitive_result"]["stages"]), 740)
        self.assertTrue(harness.episode_done.is_set())
        self.assertEqual({key: harness.episode_terminal[key] for key in ("ended", "reason", "success")},
                         dict(ended=True, reason="native_step_limit", success=False))
        self.assertEqual(receipt["action_budget"]["native_steps_remaining"], 0)
        from auriga.core.observation_policy import EVALUATOR_FIELDS, evaluator_field_path
        self.assertIsNone(evaluator_field_path(late.data, EVALUATOR_FIELDS))
        self.assertIsNone(harness.boundary_violation)

    async def test_sandboxed_run_names_no_harness_source_and_its_package_policy(self):
        # The RoboCasa backend publishes no Harness source (no /harness mount, no pointer); the sandbox paragraph says
        # whether the shell can install packages (features.sandbox_package_egress). Package egress is outside the
        # compliance profile, so both runs drop the profile.
        for egress in (True, False):
            with self.subTest(egress=egress):
                _, session, _, manifest = await self.start(
                    "robocasa.json", features={"sandbox_enabled": True, "sandbox_package_egress": egress},
                    compliance="none")
                instructions = session.instructions
                self.assertIn("files and memory inside your sandbox.\n", instructions)
                for absent in ("/harness", "Harness implementation", "actor-source"):
                    self.assertNotIn(absent, instructions)
                self.assertEqual("Install Python packages with python3 -m pip;" in instructions, egress)
                self.assertEqual(NO_PACKAGE_INSTALL_SENTENCE in instructions, not egress)
                self.assertEqual(manifest["effective_config"]["features"]["sandbox_package_egress"], egress)

    async def test_switches_wire_only_their_tools(self):
        # The RPent record and navview with the current texts: a development arm outside the compliance profile, on the
        # v1 camera set and success check those switches need.
        workbench, session, _, _ = await self.start("robocasa.json", compliance="none", success_check="action_end",
                                                    cameras="rpent_v1", state_record="none", legacy_world_maps=True,
                                                    legacy_navview_camera=True, object_table=True)
        names = [tool["name"] for tool in workbench.actor_tools()]
        self.assertEqual(names[-4:], ["back_project_batch", "query_world_map", "robot_action", "object_table"])
        tools = {tool["name"]: tool for tool in workbench.actor_tools()}
        camera = tools["robot_action"]["inputSchema"]["properties"]["stages"]["items"]["properties"]["target_px"]
        # The current contracts: every published camera in the run's order (the v1 enum order is parity only).
        self.assertEqual(camera["properties"]["camera"]["enum"], ["agentview", "wrist", "navview"])
        self.assertEqual(tools["object_table"]["inputSchema"]["properties"]["camera"]["enum"],
                         ["agentview", "wrist", "navview"])
        self.assertNotIn("step", tools["back_project_batch"]["inputSchema"]["properties"])
        # The contract text names exactly the published world-point reads, and the guidance their rules.
        self.assertIn("they reach you only through back_project_batch, query_world_map, robot_action target_px and "
                      "object_table", session.instructions)
        self.assertIn(robocasa_guidance.WORLD_POINT_RULE, session.instructions)
        self.assertIn(robocasa_guidance.OBJECT_TABLE_RULE, session.instructions)

    async def test_official_cameras_and_the_observation_record_wire_world_points_on_every_camera(self):
        """The catalogue follows robocasa.cameras and either world-point record (RoboCasaConfig.world_points), not the
        compliance profile: the official cameras with the worker's own observation record publish the world-point
        reads, and every camera enum is the run's three cameras, as the worker publishes and answers them."""
        workbench, session, _, manifest = await self.start("robocasa.json", compliance="none", success_check="action_end",
                                                           cameras="official_v1", state_record="observation_v1",
                                                           object_table=True)
        official = ["agentview", "agentview_right", "wrist"]
        self.assertEqual([camera["camera_id"] for camera in workbench.harness.latest["cameras"]], official)
        tools = {tool["name"]: tool for tool in workbench.actor_tools()}
        self.assertLessEqual({"back_project_batch", "query_world_map", "robot_action", "object_table"}, set(tools))
        stage = tools["robot_action"]["inputSchema"]["properties"]["stages"]["items"]["properties"]
        for enum in (stage["target_px"]["properties"]["camera"]["enum"],
                     tools["back_project_batch"]["inputSchema"]["properties"]["camera"]["enum"],
                     tools["query_world_map"]["inputSchema"]["properties"]["camera"]["enum"],
                     tools["object_table"]["inputSchema"]["properties"]["camera"]["enum"]):
            self.assertEqual(enum, official)
        self.assertIn("Your observation contract is RGB from the agentview, agentview_right and wrist cameras",
                      session.instructions)
        self.assertIn("they reach you only through back_project_batch, query_world_map, robot_action target_px and "
                      "object_table", session.instructions)
        self.assertEqual(manifest["actor_information_policy"], "robocasa-rgb-proprio-world-map-no-task-truth-v1")
        self.assertEqual(manifest["capabilities"]["object_table"]["cameras"], official)
        # A world-point read on the right agent view, answered from the observation record of the initial observation.
        response = workbench.harness.invoke("back_project_batch", {"pixels": [[4, 4]], "camera": "agentview_right"},
                                            dict(thread_id="thread", turn_id="turn", tool_call_id="right"),
                                            role="actor")
        self.assertTrue(response.success, response)
        self.assertEqual((response.data["camera"], response.data["summary"]["valid_count"]), ("agentview_right", 1))

    async def test_compliant_profile_starts_only_with_a_fresh_episode_grasp_memory(self):
        """The memory rule of the compliant profile (configs/robocasa.json): the Workbench refuses a used or the shared
        grasp-memory directory before any run state exists and records the check in the manifest."""
        workbench, _, _, manifest = await self.start("robocasa.json")
        memory = Path(workbench.config.features.grasp_memory_dir)
        self.assertEqual(manifest["grasp_memory_check"],
                         dict(grasp_memory_dir=str(memory), state="absent", policy="fresh_per_episode"))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        used = root / "used-memory"
        used.mkdir()
        (used / "events.sqlite").write_bytes(b"")
        from auriga.core.config import default_grasp_memory_dir
        for directory, error in ((used, "robocasa_compliance_requires_empty_grasp_memory_dir:.*grasp_memory_dir_not_empty"),
                                 (default_grasp_memory_dir(), "robocasa_compliance_requires_own_grasp_memory_dir")):
            with self.subTest(memory=str(directory)):
                config = workbench.config.with_overrides({"features": {"grasp_memory_dir": str(directory)},
                                                          "run": {"run_dir": None}})
                run = root / f"run-{directory.name}"
                with self.assertRaisesRegex(ValueError, error):
                    Workbench(run, robot=object(), config=config)
                self.assertFalse(run.exists())                       # refused before any run state exists
        # Without the profile the shared store keeps working as before.
        _, _, _, manifest = await self.start("robocasa.json", compliance="none")
        self.assertNotIn("grasp_memory_check", manifest)


    async def test_compliant_profile_refuses_operator_task_notes_at_launch(self):
        # No operator text reaches a compliant actor: notes passed to the run are refused before any actor thread
        # (the profile also refuses them, self-briefing, a visual review model and a resume in every configuration).
        from auriga.core.config import ConfigError
        notes = dict(task_notes="Pull the handle twice.", task_notes_source="operator")
        with self.assertRaisesRegex(ConfigError, r"^robocasa_compliance_violation:policy_observations_v2: "
                                                 r"run\.task_notes=\"Pull the handle twice\.\""):
            await self.start("robocasa.json", start_options=notes)
        _, _, prompt, _ = await self.start("robocasa.json", start_options=notes, compliance="none")
        self.assertIn("Task notes:\nPull the handle twice.", prompt)           # outside the profile as before


class ResumeGuardTests(unittest.TestCase):
    def test_a_live_robocasa_worker_of_the_run_blocks_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            identity = dict(run_id="run", episode_id="ep", env_instance_id="env", env_generation=1)
            store = Store(root, identity)
            worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "-m",
                                       "auriga.robot.backends.robocasa.worker", "--run-dir", str(root / "private/robot")])
            self.addCleanup(worker.wait)
            self.addCleanup(worker.kill)
            store.set_state("runtime", "robot", {"pid": worker.pid, "run_dir": str(root / "private/robot")})
            store.close()
            config = Config.from_dict({"features": {"observation_profile": "rgb_proprio_v1"}})
            (root / "manifest.json").write_text(json.dumps(dict(
                {key: identity[key] for key in IDENTITY}, observation_profile="rgb_proprio_v1",
                actor_information_policy=actor_policy("rgb_proprio_v1"), effective_config=config.to_dict())))
            with self.assertRaisesRegex(ValueError, "resume_requires_previous_owned_robot_worker_exit"):
                Workbench(root, resume=True, config=config, robot=object())


if __name__ == "__main__":
    unittest.main()
