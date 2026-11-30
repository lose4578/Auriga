"""RoboCasa object_table: SAM 3.1 text masks of an actor image lifted on the worker's world maps.

A loopback fake of the SAM 3.1 /segment service answers fixed masks; the robot is the real RoboCasa worker adapter
in process on the fixture kitchen (tests/robocasa_fixture.py InProcessRobot, 16 x 16 images to match its world
maps). Covered through the real registry, Harness and program broker: the v1 definition, a measured table with its
overlay and request body, the per-run memo, service and lift failures reported as 'unavailable' (never raised),
the program entry point, availability from the worker's declaration and arrival-order dispatch.
"""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

import numpy as np

from auriga.core.config import Config
from auriga.core.storage.store import Store
from auriga.core.tool_errors import ToolInputError
from auriga.perception.external.robocasa_object_table import (COLUMNS, ObjectTableSettings, ObjectTableState, SOURCE,
                                                               handle)
from auriga.runtime.harness import Harness
from auriga.runtime.programs.runner import ProgramRunner
from auriga.runtime.tools.builtins import create_registry
from auriga.runtime.tools.plugins.robocasa_object_table import make_robocasa_object_table_tool
from robocasa_fixture import V1_INPUTS, InProcessRobot

PARITY = dict(object_table=True, legacy_worker_contract=True, legacy_task_queries=True, legacy_navview_camera=True,
              legacy_world_maps=True)
GOLDEN = Path(__file__).with_name("fixtures") / "robocasa_v1_startup.json"
SIZE = 16   # the fixture kitchen's world maps are 16 x 16; the rendered images must match


def packed(mask):
    return base64.b64encode(np.packbits(np.asarray(mask, bool).reshape(-1)).tobytes()).decode("ascii")


class FakeSam:
    """Loopback POST /segment: one mask per phrase (rows 4-7, columns 4-9), or a configured failure."""

    def __init__(self, test):
        self.requests, self.status = [], 200
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(dict(path=self.path, body=body))
                mask = np.zeros((SIZE, SIZE), bool)
                mask[4:8, 4:10] = True
                answer = dict(status="ok", image_size=[SIZE, SIZE], version="fake-sam-1", cache_hit=False,
                              phrases=[dict(phrase=phrase, instances=[dict(score=0.9 - 0.1 * index,
                                                                           mask_b64=packed(mask))])
                                       for index, phrase in enumerate(body["phrases"])])
                data = json.dumps(answer if fake.status == 200 else dict(status="error", error="gpu busy")).encode()
                self.send_response(fake.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        test.addCleanup(self.server.server_close)
        test.addCleanup(self.server.shutdown)
        self.endpoint = f"http://127.0.0.1:{self.server.server_address[1]}"


class ObjectTableTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sam = FakeSam(self)

    def harness(self, robocasa=PARITY, endpoint=None, timeout_s=5.0):
        config = Config.from_dict({"backend": {"environment": "robocasa", "robot_model_id": "panda-omron",
                                               "root": str(self.root), "python": sys.executable},
                                   "run": {"task": "OpenDrawer", "seed": 2},
                                   "features": {"observation_profile": "rgb_proprio_v1", "external_perception": False},
                                   "robocasa": robocasa})
        robot = InProcessRobot(self.root / f"robot-{len(list(self.root.iterdir()))}", config, dict(V1_INPUTS, size=SIZE))
        self.addCleanup(robot.close)
        store = Store(self.root / f"run-{len(list(self.root.iterdir()))}", dict(
            run_id="robocasa-object-table", episode_id="ep", env_instance_id="env", env_generation=1))
        self.addCleanup(store.close)
        cameras = ("agentview", "wrist", "navview")
        settings = ObjectTableSettings(endpoint or self.sam.endpoint, timeout_s, 20, cameras)
        state, holder = ObjectTableState(), {}
        spec = make_robocasa_object_table_tool(
            lambda arguments, correlation: handle(holder["harness"], state, settings, arguments, correlation),
            cameras=cameras)
        harness = Harness(store, robot, observation_profile="rgb_proprio_v1", motion_review=False, config=config,
                          tool_specs=[spec])
        holder["harness"] = harness
        harness.thread_id = "thread"
        harness.start()
        return harness, robot, store

    def call(self, harness, arguments, call_id="table"):
        response = harness.handle_tool(dict(threadId="thread", turnId="turn", callId=call_id, tool="object_table",
                                            arguments=arguments))
        return response, json.loads(response["contentItems"][0]["text"])

    def test_definition_is_the_v1_bytes_and_runs_in_arrival_order(self):
        spec = make_robocasa_object_table_tool(lambda arguments, correlation: None,
                                               cameras=("agentview", "wrist", "navview"), legacy_text=True)
        golden = next(item for item in json.loads(GOLDEN.read_text())["catalog"] if item["name"] == "object_table")
        self.assertEqual(json.dumps(spec.definition), json.dumps(golden))
        self.assertEqual((spec.roles, spec.effect, spec.parallel), (frozenset({"actor", "program"}), "read", False))
        self.assertFalse(create_registry([spec]).parallel_safe("object_table", {"labels": ["mug"]}))
        plain = make_robocasa_object_table_tool(lambda arguments, correlation: None, cameras=("agentview", "wrist"),
                                                legacy_text=True)
        self.assertEqual(plain.definition["inputSchema"]["properties"]["camera"]["enum"], ["agentview", "wrist"])

    def test_the_current_definition_names_the_run_cameras_in_order_and_keeps_the_v1_schema_bounds(self):
        cameras = ("agentview", "agentview_right", "wrist")
        spec = make_robocasa_object_table_tool(lambda arguments, correlation: None, cameras=cameras)
        v1 = make_robocasa_object_table_tool(lambda arguments, correlation: None, cameras=cameras, legacy_text=True)
        camera = spec.definition["inputSchema"]["properties"]["camera"]
        self.assertEqual(camera["enum"], list(cameras))                    # the run's order, every camera kept
        self.assertIn("agentview, agentview_right or wrist (default agentview)", camera["description"])
        self.assertEqual(v1.definition["inputSchema"]["properties"]["camera"]["enum"], ["agentview", "wrist"])
        text = json.dumps(spec.definition)
        for absent in ("navview", "world-map", "task_progress", "success"):
            self.assertNotIn(absent, text)

        def bounds(schema):
            if isinstance(schema, dict):
                return {key: bounds(value) for key, value in schema.items() if key not in ("description", "enum")}
            return schema
        # Only the texts and the camera enum differ: every type, bound and required field is the v1 schema's.
        self.assertEqual(bounds(spec.definition["inputSchema"]), bounds(v1.definition["inputSchema"]))

    def test_labels_are_segmented_lifted_and_memoised_for_the_run(self):
        harness, robot, store = self.harness()
        response, table = self.call(harness, {"labels": ["drawer handle", "mug"]})
        self.assertEqual((table["status"], table["source"], table["columns"]), ("ok", SOURCE, COLUMNS))
        self.assertEqual([row[:3] for row in table["rows"]], [["o1", "drawer handle", 0.9], ["o2", "mug", 0.8]])
        centre = table["rows"][0][COLUMNS.index("centre_m")]
        self.assertAlmostEqual(centre[2], 0.9, places=3)                      # the fixture world map is the z=0.9 plane
        self.assertEqual([label["status"] for label in table["labels"]], ["found", "found"])
        self.assertEqual((table["latest_observation"], table["cache_hit"], table["effective_params"]["max_rows"]),
                         (True, False, 20))
        self.assertTrue(any(item["type"] == "inputImage" for item in response["contentItems"][1:]))   # overlay
        request = self.sam.requests[0]
        self.assertEqual((request["path"], request["body"]["phrases"], request["body"]["threshold"],
                          request["body"]["max_per_phrase"]), ("/segment", ["drawer handle", "mug"], 0.5, 5))
        self.assertLessEqual(request["body"]["max_queue_s"], 5.0)
        self.assertEqual([name for name, _ in robot.queries], ["lift_masks"])
        _, again = self.call(harness, {"labels": ["drawer handle", "mug"], "overlay": False}, call_id="again")
        self.assertEqual((again["cache_hit"], again["rows"]), (True, table["rows"]))
        self.assertEqual((len(self.sam.requests), len(robot.queries)), (1, 1))  # memoised: no second request or lift
        events = [event["payload"] for event in store.events(limit=500) if event["type"] == "robocasa.object_table"]
        self.assertEqual([(event.get("status"), event["cache_hit"]) for event in events], [("ok", False), (None, True)])
        self.assertEqual(robot.executions, [])

    def test_service_and_lift_failures_are_reported_unavailable(self):
        self.sam.status = 503
        harness, robot, _ = self.harness()
        _, table = self.call(harness, {"labels": ["mug"]})
        self.assertEqual((table["status"], table["reason"]), ("unavailable", "sam_service_unavailable:gpu busy"))
        refused, _, _ = self.harness(endpoint="http://127.0.0.1:9")    # nothing listens on the discard port
        _, table = self.call(refused, {"labels": ["mug"]}, call_id="refused")
        self.assertEqual(table["status"], "unavailable")
        self.assertTrue(table["reason"].startswith("sam_service_unavailable:URLError"))
        self.sam.status = 200
        robot.adapter._maps.clear()                                     # the observation's world map was pruned
        _, table = self.call(harness, {"labels": ["mug"]}, call_id="pruned")
        self.assertEqual((table["status"], table["reason"]),
                         ("unavailable", "world_map_not_recorded_for_observation_step"))

    def test_program_entry_point_and_availability_from_the_worker_declaration(self):
        harness, _, _ = self.harness()
        runner = ProgramRunner(harness.program_services())
        self.addCleanup(runner.close)
        result = runner.run(dict(source="from auriga_client import AurigaClient\n"
                                        "r = AurigaClient().call('object_table', {'labels': ['mug'], 'overlay': False})\n"
                                        "assert r['success'] and r['data']['status'] == 'ok', r\nprint(r['data']['rows'][0][0])"),
                            dict(thread_id="thread", turn_id="turn", tool_call_id="program-table"))
        self.assertEqual(result["status"], "succeeded", result)
        self.assertEqual(result["stdout_text"].strip(), "o1")
        undeclared, _, _ = self.harness(robocasa=dict(PARITY, object_table=False))
        self.assertNotIn("object_table", {tool["name"] for tool in undeclared.tool_registry.catalog(undeclared)})
        with self.assertRaises(ToolInputError) as raised:
            self.call(undeclared, {"labels": ["mug"]}, call_id="undeclared")
        self.assertEqual(raised.exception.code, "backend_does_not_declare:object_table")
        with self.assertRaises(ToolInputError):                          # a camera this run does not publish
            self.call(harness, {"labels": ["mug"], "camera": "robot0_agentview_right"}, call_id="camera")


if __name__ == "__main__":
    unittest.main()
