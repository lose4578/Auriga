"""RoboCasa tools (runtime/tools/plugins/robocasa.py) through the real registry, Harness and program broker.

The robot is the real RoboCasa worker adapter in process on the fixture kitchen (tests/robocasa_fixture.py
InProcessRobot), configured from the real backend's worker command line. Covered: the v1 model-visible definitions,
the current contracts (the run's cameras in every enum, target_px only with world points, no task predicate, the
world-point queries' arguments), robot_action replacing the built-in, execute through ToolContext.execute and Harness.execute (one action; a repeated
call identity is never re-sent; the receipt survives a presentation failure), a stage preview that never steps physics,
stage programs
rejected before the worker, query tools from the actor and program entry points, availability that follows the
worker's declarations, and arrival-order dispatch of every RoboCasa tool.
"""
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest

from auriga.core.config import Config
from auriga.core.storage.store import Store
from auriga.core.tool_errors import ToolInputError
from auriga.robot.backends.robocasa.binding import get_robocasa_robot
from auriga.runtime.harness import Harness
from auriga.runtime.programs.runner import ProgramRunner
from auriga.runtime.tools.builtins import create_registry
from auriga.runtime.tools.plugins import robocasa as plugin
from auriga.runtime.tools.plugins.robocasa import RoboCasaToolPort, make_robocasa_tools
from robocasa_fixture import InProcessRobot

PARITY = dict(object_table=True, legacy_worker_contract=True, legacy_task_queries=True, legacy_navview_camera=True,
              legacy_world_maps=True, legacy_observation_contract=True)
# The camera ids of the official RoboCasa365 policy cameras (robot0_agentview_left, robot0_agentview_right,
# robot0_eye_in_hand) as a compliant run publishes them.
OFFICIAL_CAMERAS = ("agentview", "agentview_right", "wrist")
STARTUP_GOLDEN = Path(__file__).with_name("fixtures") / "robocasa_v1_startup.json"
# v1 catalogue order of the plugin's tools (object_table follows them, robocasa_object_table.py).
ROBOCASA_TOOLS = ("back_project_batch", "query_world_map", "robot_action", "success_criteria", "task_progress")


def robocasa_config(root, **robocasa):
    return Config.from_dict({"backend": {"environment": "robocasa", "robot_model_id": "panda-omron", "root": str(root),
                                         "python": sys.executable},
                             "run": {"task": "OpenDrawer", "seed": 2},
                             "features": {"observation_profile": "rgb_proprio_v1", "completion_guidance": "none",
                                          "external_perception": False},
                             "robocasa": robocasa})


def response_observation(store, sim_step):
    """The id of the stored observation taken at ``sim_step`` (the one an action was based on)."""
    return next(record["observation_id"] for record in store.records("observation") if record["sim_step"] == sim_step)


def v1_definitions():
    """The v1 RoboCasa tool definitions as the v1 tree sent them (tests/fixtures/robocasa_v1_startup.json)."""
    tools = {}
    for tool in json.loads(STARTUP_GOLDEN.read_text())["dynamic_tools"]:
        for item in tool.get("tools", [tool]) if tool.get("type") == "namespace" else [tool]:
            tools[item["name"]] = item
    return tools


class RoboCasaToolHarness(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def harness(self, robocasa=PARITY, port=None, **factory):
        config = robocasa_config(self.root, **robocasa)
        robot = InProcessRobot(self.root / f"robot-{len(list(self.root.iterdir()))}", config)
        self.addCleanup(robot.close)
        store = Store(self.root / f"run-{len(list(self.root.iterdir()))}", dict(
            run_id="robocasa-tools", episode_id="ep", env_instance_id="env", env_generation=1))
        self.addCleanup(store.close)
        holder = {}
        # As the Workbench wires them (_robocasa_tool_specs): the run's camera set and either world-point record.
        cameras = get_robocasa_robot().camera_ids(config.robocasa.legacy_navview_camera, config.robocasa.cameras)
        options = dict(cameras=cameras, world_maps=config.robocasa.world_points,
                       task_queries=config.robocasa.legacy_task_queries,
                       legacy_text=config.robocasa.legacy_observation_contract)
        options.update(factory)
        specs = make_robocasa_tools(port or RoboCasaToolPort.bind(lambda: holder["harness"]), **options)
        harness = Harness(store, robot, observation_profile="rgb_proprio_v1", motion_review=False, config=config,
                          tool_specs=specs)
        holder["harness"] = harness
        harness.thread_id = "thread"
        harness.start()
        return harness, robot, store

    def call(self, harness, tool, arguments, call_id="call"):
        return harness.handle_tool(dict(threadId="thread", turnId="turn", callId=call_id, tool=tool, arguments=arguments))

    def program(self, harness, source, call_id="program"):
        runner = ProgramRunner(harness.program_services())
        self.addCleanup(runner.close)
        return runner.run(dict(source="from auriga_client import AurigaClient\nclient = AurigaClient()\n" + source),
                          dict(thread_id="thread", turn_id="turn", tool_call_id=call_id))


class DefinitionTests(RoboCasaToolHarness):
    def test_parity_definitions_are_the_v1_bytes_and_robot_action_replaces_the_builtin(self):
        specs = make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=("agentview", "wrist", "navview"),
                                    world_maps=True, task_queries=True, legacy_text=True)
        self.assertEqual([spec.name for spec in specs], list(ROBOCASA_TOOLS))
        golden = v1_definitions()
        for spec in specs:
            with self.subTest(tool=spec.name):
                self.assertEqual(json.dumps(spec.definition), json.dumps(golden[spec.name]))
        registry = create_registry(specs)
        self.assertEqual(registry.spec("robot_action", role="actor").api_version, "2.0")
        self.assertEqual(list(registry._specs)[-len(specs):], [spec.name for spec in specs])
        self.assertEqual((specs[2].replaces_builtin, specs[2].roles), (True, frozenset({"actor"})))
        self.assertEqual([spec.roles for spec in specs if spec.name != "robot_action"],
                         [frozenset({"actor", "program"})] * 4)

    def test_switches_select_the_tools_and_cameras(self):
        plain = make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=("agentview", "wrist"), legacy_text=True)
        self.assertEqual([spec.name for spec in plain], ["robot_action"])
        camera = plain[0].definition["inputSchema"]["properties"]["stages"]["items"]["properties"]["target_px"][
            "properties"]["camera"]
        self.assertEqual(camera["enum"], ["agentview", "wrist"])     # the v1 enum restricted to the published cameras
        self.assertEqual(get_robocasa_robot().camera_ids(), ("agentview", "wrist"))
        self.assertEqual(get_robocasa_robot().camera_ids(True), ("agentview", "wrist", "navview"))

    def test_the_current_contracts_name_the_run_cameras_and_publish_target_px_only_with_world_points(self):
        def stage_fields(specs):
            action = next(spec for spec in specs if spec.name == "robot_action")
            return action.definition["inputSchema"]["properties"]["stages"]["items"]["properties"]
        without = make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=OFFICIAL_CAMERAS)
        self.assertEqual([spec.name for spec in without], ["robot_action"])
        self.assertNotIn("target_px", stage_fields(without))       # nothing would resolve it
        specs = make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=OFFICIAL_CAMERAS, world_maps=True)
        self.assertEqual([spec.name for spec in specs], ["back_project_batch", "query_world_map", "robot_action"])
        definitions = {spec.name: spec.definition for spec in specs}
        enums = [stage_fields(specs)["target_px"]["properties"]["camera"]["enum"],
                 definitions["back_project_batch"]["inputSchema"]["properties"]["camera"]["enum"],
                 definitions["query_world_map"]["inputSchema"]["properties"]["camera"]["enum"]]
        self.assertEqual(enums, [list(OFFICIAL_CAMERAS)] * 3)        # every camera, in the run's order
        # The world-point queries take only arguments every world-point source answers: no RPent record index or
        # high-resolution map.
        self.assertEqual(set(definitions["back_project_batch"]["inputSchema"]["properties"]), {"pixels", "camera"})
        self.assertEqual(set(definitions["query_world_map"]["inputSchema"]["properties"]),
                         {"z_min", "z_max", "x_range", "y_range", "camera", "min_cluster_size"})
        text = json.dumps(list(definitions.values()))
        for absent in ("task_progress", "success", "navview", "_check_success", "terminal"):
            self.assertNotIn(absent, text)
        # task_progress is named among the receipt fields only when the run's receipts carry it.
        privileged = make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=OFFICIAL_CAMERAS, task_queries=True)
        self.assertIn("task_progress (live task predicates)", privileged[0].definition["description"])
        self.assertEqual([spec.name for spec in privileged], ["robot_action", "success_criteria", "task_progress"])

    def test_native_steps_remaining_is_documented_only_with_a_declared_step_limit(self):
        def description(**options):
            return make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=OFFICIAL_CAMERAS,
                                       **options)[0].definition["description"]
        plain, limited = description(), description(step_limit=True)
        self.assertNotIn("native_steps_remaining", plain)
        self.assertEqual(limited.replace(plugin.STEP_LIMIT_TEXT, ""), plain)
        self.assertIn("executed_native_steps (control steps run), native_steps_remaining (control steps left",
                      limited)
        for word in ("success", "terminal", "ends", "episode"):
            self.assertNotIn(word, plugin.STEP_LIMIT_TEXT)
        with self.assertRaisesRegex(ValueError, "robocasa_step_limit_display_requires_the_current_tool_contract"):
            make_robocasa_tools(RoboCasaToolPort(None, None, None), legacy_text=True, step_limit=True)

    def test_the_current_stage_contract_keeps_the_v1_schema(self):
        def bounds(schema):
            if isinstance(schema, dict):
                return {key: bounds(value) for key, value in schema.items() if key not in ("description", "enum")}
            if isinstance(schema, list):
                return [bounds(value) for value in schema]
            return schema
        current = make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=OFFICIAL_CAMERAS,
                                      world_maps=True)[-1].definition
        v1 = make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=OFFICIAL_CAMERAS, world_maps=True,
                                 legacy_text=True)[-1].definition
        # Only texts and the camera enum differ: every type, bound, required field and stage kind is the executor's.
        self.assertEqual(bounds(current["inputSchema"]), bounds(v1["inputSchema"]))
        stage = current["inputSchema"]["properties"]["stages"]["items"]["properties"]
        self.assertEqual(stage["kind"]["enum"], v1["inputSchema"]["properties"]["stages"]["items"]["properties"]["kind"]["enum"])

    def test_every_robocasa_tool_runs_in_arrival_order(self):
        # No v1 RoboCasa tool was in the former parallel-read allowlist; queries share the worker and its robot lock.
        specs = make_robocasa_tools(RoboCasaToolPort(None, None, None), world_maps=True, task_queries=True)
        registry = create_registry(specs)
        for spec in specs:
            with self.subTest(tool=spec.name):
                self.assertIs(spec.parallel, False)
                self.assertFalse(registry.parallel_safe(spec.name, {"stages": [{"kind": "wait"}], "pixels": [[1, 1]]}))


class RobotActionTests(RoboCasaToolHarness):
    def test_execute_runs_one_stage_program_through_the_harness_and_never_resends_a_call(self):
        harness, robot, store = self.harness()
        catalog = {tool["name"]: tool for tool in harness.tool_registry.catalog(harness)}
        self.assertEqual(json.dumps(catalog["robot_action"]), json.dumps(v1_definitions()["robot_action"]))
        before = harness.latest["sim_step"]
        response = self.call(harness, "robot_action", {"stages": [{"kind": "wait", "steps": 3}]})
        self.assertTrue(response["success"])
        display = json.loads(response["contentItems"][0]["text"])
        self.assertEqual((display["status"], display["executed_native_steps"]), ("completed", 3))
        self.assertEqual(display["task_progress"]["success"], False)            # legacy parity receipt field
        self.assertTrue(any(item["type"] == "inputImage" for item in response["contentItems"][1:]))
        self.assertEqual(len(robot.executions), 1)
        action = robot.executions[0]
        self.assertEqual((action["type"], action["primitive"], action["timeout_s"]),
                         ("BackendPrimitiveAction", "robot_stages", plugin.NATIVE_STAGE_TIMEOUT_S))
        self.assertEqual(action["args"], {"stages": [{"kind": "wait", "steps": 3}], "continue_on_failure": False})
        self.assertEqual(action["based_on_observation_id"], response_observation(store, before))
        self.assertEqual(harness.latest["sim_step"], before + 3)
        # The same call identity after the world moved is a different request under the same action id: refused,
        # never re-sent (Harness.execute idempotency through ToolContext.execute's deterministic action ids).
        with self.assertRaisesRegex(ValueError, "action_id_content_conflict"):
            self.call(harness, "robot_action", {"stages": [{"kind": "wait", "steps": 3}]})
        self.assertEqual(len(robot.executions), 1)
        self.assertEqual(harness.latest["sim_step"], before + 3)
        self.assertEqual([record["primitive"] for record in store.records("action_request")], ["robot_stages"])

    def test_preview_is_a_read_only_query_recorded_for_recovery_evidence(self):
        harness, robot, store = self.harness()
        before = harness.latest["sim_step"]
        response = self.call(harness, "robot_action", {"mode": "preview", "stages": [{"kind": "wait"}]})
        result = json.loads(response["contentItems"][0]["text"])
        self.assertEqual(result["status"], "planned")
        self.assertEqual((robot.executions, harness.latest["sim_step"]), ([], before))
        self.assertEqual([name for name, _ in robot.queries], ["preview_stages"])
        events = {event["type"]: event for event in store.events(limit=500)}
        self.assertEqual(events["backend.query"]["payload"]["name"], "preview_stages")
        preview = events["action.stage_preview"]
        self.assertEqual((preview["world_kind"], preview["payload"]["status"], preview["payload"]["stages"][0]["kind"]),
                         ("internal", "planned", "wait"))
        self.assertEqual(store.records("action_request"), [])

    def test_invalid_programs_are_rejected_before_the_worker(self):
        harness, robot, store = self.harness()
        for index, stages in enumerate(([{"kind": "move"}], [{"kind": "grasp"}])):
            with self.subTest(stages=stages):
                result = json.loads(self.call(harness, "robot_action", {"stages": stages},
                                              call_id=f"invalid-{index}")["contentItems"][0]["text"])
                self.assertEqual((result["status"], result["physics_advanced"]), ("rejected", False))
                self.assertTrue(result["reason"].startswith("invalid_stage_program:"))
        for index, stages in enumerate(([{"kind": "wait", "plan_id": "p"}], [{"kind": "probe_articulation"}])):
            with self.subTest(stages=stages), self.assertRaises(ToolInputError):     # the schema refuses these
                self.call(harness, "robot_action", {"stages": stages}, call_id=f"schema-{index}")
        self.assertEqual((robot.executions, robot.queries), ([], []))
        self.assertEqual(store.records("action_request"), [])

    def test_presentation_failure_keeps_the_executed_receipt_without_replay(self):
        holder = {}
        bound = RoboCasaToolPort.bind(lambda: holder["harness"])

        def broken(observation_id, correlation):
            raise RuntimeError("image delivery failed")
        harness, robot, _ = self.harness(port=replace(bound, present_observation=broken))
        holder["harness"] = harness
        response = harness.invoke("robot_action", {"stages": [{"kind": "wait", "steps": 2}]},
                                  dict(thread_id="thread", turn_id="turn", tool_call_id="broken"), role="actor")
        self.assertFalse(response.success)
        self.assertEqual(response.kind, "action")
        self.assertEqual(response.data["receipt"]["status"], "completed")
        self.assertEqual(response.contract_error["reason"], "action_feedback_unavailable")
        self.assertEqual(len(robot.executions), 1)

    def test_programs_cannot_call_robot_action(self):
        harness, robot, _ = self.harness()
        result = self.program(harness, "try:\n    client.call('robot_action', {'stages': [{'kind': 'wait'}]})\n"
                                       "except RuntimeError as error:\n    print(error)")
        self.assertEqual(result["status"], "succeeded", result)
        self.assertEqual(result["stdout_text"].strip(), "program_tool_not_permitted")
        self.assertEqual(result["call_summary"]["calls"], 0)                     # refused by the broker, never invoked
        self.assertEqual(robot.executions, [])
        with self.assertRaisesRegex(ToolInputError, "tool_not_permitted_for_role"):
            harness.tool_registry.validate("robot_action", {"stages": [{"kind": "wait"}]}, role="program")


class QueryToolTests(RoboCasaToolHarness):
    def test_world_map_and_task_queries_answer_both_entry_points_without_stepping(self):
        harness, robot, _ = self.harness()
        before = harness.latest["sim_step"]
        result = json.loads(self.call(harness, "back_project_batch", {"pixels": [[1, 2], [3, 4]]})["contentItems"][0]["text"])
        self.assertEqual((result["summary"]["valid_count"], result["camera"]), (2, "agentview"))
        progress = json.loads(self.call(harness, "task_progress", {}, call_id="progress")["contentItems"][0]["text"])
        self.assertEqual(progress["success"], False)
        criteria = json.loads(self.call(harness, "success_criteria", {}, call_id="criteria")["contentItems"][0]["text"])
        self.assertIn("_check_success", criteria["text"])
        program = self.program(harness, "r = client.call('query_world_map', {'z_min': 0.8, 'z_max': 1.0})\n"
                                        "assert r['success'] and r['kind'] == 'data', r\nprint(len(r['data']['clusters']))")
        self.assertEqual(program["status"], "succeeded", program)
        self.assertEqual(program["call_summary"]["failed_calls"], 0)
        self.assertEqual([name for name, _ in robot.queries],
                         ["back_project_batch", "task_progress", "success_criteria", "query_world_map"])
        self.assertEqual((robot.executions, harness.latest["sim_step"]), ([], before))

    def test_availability_follows_the_worker_declarations_and_the_switches(self):
        plain = dict(PARITY, object_table=False, legacy_task_queries=False, legacy_world_maps=False,
                     legacy_observation_contract=False)
        harness, robot, _ = self.harness(robocasa=plain, world_maps=True, task_queries=True)
        catalog = {tool["name"] for tool in harness.tool_registry.catalog(harness)}
        self.assertIn("robot_action", catalog)
        self.assertFalse(catalog & {"back_project_batch", "query_world_map", "success_criteria", "task_progress"})
        manifest = {tool["name"]: tool for tool in harness.tool_registry.manifest(harness)["tools"]}
        self.assertEqual(manifest["task_progress"]["unavailable_reason"], "backend_does_not_declare:task_progress")
        with self.assertRaises(ToolInputError) as raised:
            self.call(harness, "task_progress", {})
        self.assertEqual(raised.exception.code, "backend_does_not_declare:task_progress")
        self.assertEqual(robot.queries, [])
        unregistered, _, _ = self.harness(robocasa=plain)
        self.assertFalse({"back_project_batch", "query_world_map", "success_criteria", "task_progress"}
                         & unregistered.tool_registry.names)

    def test_a_query_reply_forbidden_to_the_actor_is_never_returned(self):
        harness, robot, _ = self.harness()
        # The worker drops evaluator fields itself; a depth array is not, and rgb_proprio_v1 forbids it.
        robot.kitchen.world_map_query = lambda name, args: {"clusters": [], "depth": [[0.9]]}
        with self.assertRaisesRegex(ValueError, "privileged_data_not_permitted_for_actor"):
            self.call(harness, "query_world_map", {})
        self.assertEqual([name for name, _ in robot.queries], ["query_world_map"])


if __name__ == "__main__":
    unittest.main()
