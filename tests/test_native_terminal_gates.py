from program_fixture import program_services
from tool_fixture import install_registry
"""CPU regression evidence for native termination and delayed policy admission."""

import asyncio
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from tool_fixture import install_registry

from auriga.apps.gateway.workbench import Workbench
from auriga.runtime.harness import Harness
from auriga.runtime.programs.runner import ProgramRunner, model_wait, program_remaining
from auriga.core.storage.store import Store
from test_harness import FixtureRobot
from auriga.robot.backends.robodojo.robodojo import FRAME_ID, TCP_CONFIG_ID


IDENTITY = dict(run_id="native-gate-fixture", episode_id="ep", env_instance_id="env", env_generation=1)
TERMINAL = dict(ended=True, success=True, reason="native_success", native_action_count=1, native_step_limit=200)


class JointRobot(FixtureRobot):
    def execute(self, action, progress_callback=None, cancel_flag=None):
        self.executions += 1
        return dict(status="completed", terminal_observation=self.observe(), executed_steps=len(action["actions"]))


class Policy:
    def __init__(self, before_return=None):
        self.calls = 0
        self.before_return = before_return

    def infer(self, *args, **kwargs):
        self.calls += 1
        if self.before_return:
            self.before_return()
        return dict(actions=[[0.0] * 14 for _ in range(50)])


class NativeTerminalGateCheck(unittest.TestCase):
    def harness(self, directory):
        store = Store(Path(directory) / "store", dict(IDENTITY))
        self.addCleanup(store.close)
        robot = JointRobot(directory)
        harness = Harness(store, robot)
        harness.start()
        return harness, robot

    def test_policy_retry_reuses_prediction_and_receipt_after_observation_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            harness, robot = self.harness(directory)
            harness.action_policy = Policy()
            args = dict(observation_id=harness.latest["observation_id"], action_id="same-id", prefix=1,
                        prompt="Close the gripper around the selected object.")
            with self.assertRaisesRegex(ValueError, "invalid_tool_arguments"):
                harness.dispatch("robot_policy_step", {key:value for key,value in args.items() if key != "prompt"},
                                 dict(tool_call_id="missing-local-intent"))
            self.assertEqual(harness.action_policy.calls, 0)
            first = harness.dispatch("robot_policy_step", args, dict(tool_call_id="first"))
            repeated = harness.dispatch("robot_policy_step", args, dict(tool_call_id="repeat"))
            # Idempotency preserves the request/receipt and saved RGB. Static
            # observation conventions may be referenced on the second model
            # delivery instead of retransmitted verbatim.
            self.assertEqual(first["success"], repeated["success"])
            self.assertEqual(first["contentItems"][0], repeated["contentItems"][0])
            self.assertEqual([item for item in first["contentItems"] if item["type"] == "inputImage"],
                             [item for item in repeated["contentItems"] if item["type"] == "inputImage"])
            observations = [next(json.loads(item["text"]) for item in reply["contentItems"]
                if item["type"] == "inputText" and "robot_state" in json.loads(item["text"]))
                for reply in (first, repeated)]
            for field in ("current_observation_id", "observation_is_current"):
                self.assertEqual(observations[0][field], observations[1][field])
            self.assertEqual(observations[0]["bundle"]["observation_id"], observations[1]["bundle"]["observation_id"])
            self.assertEqual(observations[0]["robot_state"]["arms"], observations[1]["robot_state"]["arms"])
            for field in ("native_steps_used", "native_steps_limit", "native_steps_remaining"):
                self.assertEqual(observations[0]["current_action_budget"][field],
                                 observations[1]["current_action_budget"][field])
            self.assertEqual(harness.action_policy.calls, 1)
            self.assertEqual(robot.executions, 1)
            with self.assertRaisesRegex(ValueError, "action_id_content_conflict"):
                harness.dispatch("robot_policy_step", {**args, "prefix": 2}, dict(tool_call_id="changed"))
            self.assertEqual(harness.action_policy.calls, 1)

    def test_delayed_inference_cannot_outlive_program_or_observation(self):
        for interruption in ("cancel", "deadline", "stale_observation", "native_terminal"):
            with self.subTest(interruption=interruption), tempfile.TemporaryDirectory() as directory:
                harness, robot = self.harness(directory)
                runner = ProgramRunner(program_services(harness))
                harness.programs = runner
                entry = dict(job_id="program-fixture", cancel=threading.Event(), deadline=time.monotonic() + 30,
                             call_lock=threading.Lock(), calls=0, max_calls=3,
                             correlation=dict(thread_id="thread", turn_id="turn", tool_call_id="outer"))
                runner.entries[entry["job_id"]] = entry
                harness.store.set_state("program", entry["job_id"], dict(job_id=entry["job_id"], status="running"))

                def interrupt():
                    if interruption == "cancel":
                        runner.cancel(entry["job_id"])
                    elif interruption == "deadline":
                        entry["deadline"] = time.monotonic() - 1
                    elif interruption == "stale_observation":
                        harness.observe()
                    else:
                        harness._native_progress(dict(TERMINAL))

                harness.action_policy = Policy(interrupt)
                # Exercise the retained backend gate directly. The actor program
                # broker now rejects legacy policy motion before inference.
                result = harness.dispatch("robot_policy_step",
                    dict(observation_id=harness.latest["observation_id"], prefix=1,
                         prompt="Make a short local grasp adjustment."),
                    dict(program_id=entry['job_id'],tool_call_id='one'))
                receipt = json.loads(result["contentItems"][0]["text"])["receipt"]
                self.assertEqual(receipt["status"], "rejected")
                self.assertEqual(robot.executions, 0)
                self.assertEqual(harness.action_count, 0)
                self.assertEqual(harness.action_policy.calls, 1)

    def test_program_reserves_action_time_before_starting_motion(self):
        for remaining, expected in ((4, "rejected"), (20, "completed")):
            with self.subTest(remaining=remaining), tempfile.TemporaryDirectory() as directory:
                harness, robot = self.harness(directory)
                runner = ProgramRunner(program_services(harness))
                harness.programs = runner
                identifier = "program-fixture"
                runner.entries[identifier] = dict(job_id=identifier, cancel=threading.Event(),
                    deadline=time.monotonic() + remaining)
                harness.action_policy = Policy()
                result = harness.dispatch("robot_policy_step", dict(observation_id=harness.latest["observation_id"],
                    prefix=1, timeout_s=5, prompt="Make a short local grasp adjustment."),
                    dict(program_id=identifier, tool_call_id="bounded"))
                receipt = json.loads(result["contentItems"][0]["text"])["receipt"]
                self.assertEqual(receipt["status"], expected)
                self.assertEqual(robot.executions, int(expected == "completed"))
                if expected == "rejected":
                    self.assertEqual(receipt["reason"], "program_time_insufficient_for_action")

    def test_next_action_reserves_original_remaining_time_after_own_sol_wait(self):
        with tempfile.TemporaryDirectory() as directory:
            harness, robot = self.harness(directory)
            runner = harness.programs = ProgramRunner(program_services(harness))
            entry = dict(job_id="program-fixture", cancel=threading.Event(), deadline=120.0)
            runner.entries[entry["job_id"]] = entry
            harness.action_policy = Policy()
            clock = [100.0]
            with patch("auriga.runtime.programs.runner.time.monotonic", side_effect=lambda: clock[0]):
                with model_wait(entry):
                    clock[0] += 1000
                self.assertEqual(program_remaining(entry), 20.0)
                result = harness.dispatch("robot_policy_step", dict(observation_id=harness.latest["observation_id"],
                    prefix=1, timeout_s=5, prompt="Make a short local grasp adjustment."),
                    dict(program_id=entry["job_id"], tool_call_id="after-sol"))
            receipt = json.loads(result["contentItems"][0]["text"])["receipt"]
            self.assertEqual(receipt["status"], "completed")
            self.assertEqual(robot.executions, 1)

    def test_native_success_survives_actor_interrupt_failure_and_can_be_evaluated(self):
        with tempfile.TemporaryDirectory() as directory:
            harness, robot = self.harness(directory)
            harness._native_progress(dict(TERMINAL))
            workbench = Workbench.__new__(Workbench)
            workbench.harness, workbench.store, workbench.robot = harness, harness.store, robot
            workbench.session = SimpleNamespace(state="running", interrupt=Mock(side_effect=RuntimeError("synthetic interrupt failure")), close=Mock())
            workbench.control_responses, workbench.status, workbench.starting = {}, "running", False
            workbench.identity, workbench.replay = dict(IDENTITY), False
            robot.evaluate = Mock(return_value=dict(task_success=True, normalized_score=1.0))
            response = asyncio.run(workbench.stop("native-stop"))
            self.assertEqual(response["status"], "stopped")
            workbench.session.close.assert_called_once()
            self.assertTrue(workbench.observer_evaluate()["result"]["task_success"])
            self.assertFalse(harness.accepting)

    def test_native_stop_waits_for_cancelled_program_cleanup_before_scoring(self):
        for interrupt_error in (False, True):
            with self.subTest(interrupt_error=interrupt_error), tempfile.TemporaryDirectory() as directory:
                harness, robot = self.harness(directory)
                harness._native_progress(dict(TERMINAL))
                entries = {"program": dict(job_id="program")}
                cleanup = threading.Event()
                def cancel(identifier):
                    def finish():
                        entries.pop(identifier, None)
                        cleanup.set()
                    threading.Timer(.05, finish).start()
                harness.programs = SimpleNamespace(
                    cancel_all=lambda: [cancel(identifier) for identifier in list(entries)],
                    unresolved_jobs=lambda: [],
                    snapshot=lambda: dict(active_jobs=list(entries), unresolved_jobs=[], pending_reviews=[]))
                workbench = Workbench.__new__(Workbench)
                workbench.harness, workbench.store, workbench.robot = harness, harness.store, robot
                workbench.session = SimpleNamespace(state="completed", close=Mock(),
                    interrupt=Mock(side_effect=RuntimeError("interrupt failed") if interrupt_error else None))
                workbench.control_responses, workbench.status, workbench.starting = {}, "running", False
                workbench.identity, workbench.replay = dict(IDENTITY), False
                robot.evaluate = Mock(return_value=dict(task_success=True, normalized_score=1.0))
                response = asyncio.run(workbench.stop("drain-program"))
                self.assertEqual(response["status"], "stopped")
                self.assertTrue(cleanup.is_set())
                self.assertFalse(entries)
                self.assertTrue(workbench.observer_evaluate()["result"]["task_success"])

    def test_terminal_during_first_turn_start_preserves_worker_and_manifest(self):
        from auriga.core.config import Config
        with tempfile.TemporaryDirectory() as directory:
            store = Store(directory, dict(IDENTITY))
            self.addCleanup(store.close)
            workbench = Workbench.__new__(Workbench)
            workbench.config = Config()
            harness = SimpleNamespace(accepting=True, episode_terminal=None, start=Mock(), capabilities={},
                latest=dict(observation_profile="rgb_proprio_v1"), scene=SimpleNamespace(capabilities=lambda: {}))
            install_registry(harness, workbench.config)
            workbench.harness, workbench.root, workbench.store = harness, Path(directory), store
            workbench.identity, workbench.replay, workbench.resume = dict(IDENTITY), False, False
            workbench.pi05_enabled, workbench.visual_review_model = False, None
            workbench.enable_wait, workbench.tracking_guard = False, False
            workbench.joint_replan = False
            workbench.completion_guidance = "none"
            workbench.observation_profile = "rgb_proprio_v1"
            workbench.motion_review = False
            workbench.vision_compare = True
            workbench.grasp_memory_store = None
            workbench.actor_payload_profile = "full_v1"
            workbench.robot = SimpleNamespace(close=Mock())
            workbench.terminal, workbench.starting = None, True
            workbench.task, workbench.seed, workbench.layout_id = "fixture", 0, 0
            workbench.source_hashes, workbench.source_ref = {}, None

            def first_turn(prompt):
                harness.episode_terminal, harness.accepting = dict(TERMINAL), False

            workbench.session = SimpleNamespace(start=Mock(return_value="thread"), run_turn=first_turn,
                close=Mock(), thread_id="thread", actor_dir=Path(directory) / "actor", env={}, socket_path="unused",
                cli_executable=Path("/fixture/native/codex"), command_prefix=["fixture-sandbox"],
                model="fixture", provider="fixture", effort="high", price_card=None, process=SimpleNamespace(pid=1))
            terminal = SimpleNamespace(start=AsyncMock(), close=AsyncMock(), session_id="terminal", process=SimpleNamespace(pid=2))
            with patch("auriga.apps.gateway.workbench.Terminal", return_value=terminal) as create_terminal:
                asyncio.run(workbench.start("synthetic startup"))
            self.assertEqual(create_terminal.call_args.kwargs["command_prefix"][:2], ["fixture-sandbox", "/fixture/native/codex"])
            workbench.robot.close.assert_not_called()
            workbench.session.close.assert_not_called()
            self.assertTrue((Path(directory) / "manifest.json").is_file())
            self.assertFalse(workbench.starting)
            self.assertTrue(harness.episode_terminal["success"])



class CompliantTerminalRelayCheck(unittest.IsolatedAsyncioTestCase):
    """End to end on CPU: under the compliant condition a native success latched in the middle of a stage program,
    with another model call in flight and a compaction and a subagent request still to come, admits no model
    request after the latch, and the episode finishes as a scored success with no infrastructure error, also when
    the native evaluation is missing afterwards. Real Harness, Store, ModelRequestProxy and gateway finalization; a
    loopback fake upstream; a fake RoboCasa-shaped robot; no model, simulator or GPU."""

    PROFILE = "policy_observations_v2"
    ENDED = dict(ended=True, success=True, reason="native_success", native_action_count=7, native_step_limit=None,
                 first_success_step=7)

    def setUp(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.upstream_requests, self.entered, self.release = [], threading.Event(), threading.Event()
        owner = self

        class Upstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                owner.upstream_requests.append((self.path, json.loads(body)))
                owner.entered.set()
                owner.release.wait(5)                   # the in-flight call: still open when the episode ends
                payload = ("data: " + json.dumps(dict(type="response.completed", response=dict(
                    id="resp", model="fixture", status="completed", output=[],
                    usage=dict(input_tokens=1, output_tokens=1)))) + "\n\n").encode()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(payload)
                except OSError:
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .02}, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.release.set)

    def post(self, proxy, path, thread_id, body=None):
        from urllib.error import HTTPError
        from urllib.request import Request, urlopen
        data = json.dumps(body or dict(model="fixture", input=[])).encode()
        try:
            with urlopen(Request(proxy.base_url + path, data=data, headers={
                    "Content-Type": "application/json", "thread-id": thread_id}), timeout=10) as response:
                return response.status
        except HTTPError as error:
            return error.code

    def episode(self, directory):
        """One compliant episode up to the native terminal, as the Codex actor would drive it."""
        from auriga.cortex.session.model_proxy import ModelRequestProxy
        from test_harness import BoundaryRobot
        store = Store(directory, dict(run_id="c0123456789ab", episode_id="ep", env_instance_id="env",
                                      env_generation=1))
        robot = BoundaryRobot(directory / "robot", progress=[
            dict(phase="started", executed_steps=0),
            dict(phase="progress", executed_steps=4, stage_index=1),
            dict(phase="progress", executed_steps=7, stage_index=2, episode_terminal=dict(self.ENDED))],
            receipt=dict(status="stopped", reason="stage_2_stopped", stop_confirmed=True, executed_native_steps=7,
                         physics_advanced=True), terminals=[dict(self.ENDED)])
        harness = Harness(store, robot)
        harness.compliance = self.PROFILE
        harness.start()
        proxy = ModelRequestProxy("http://127.0.0.1:%d/v1" % self.server.server_port).start()
        self.addCleanup(proxy.close)
        harness.model_proxy = proxy
        # A parallel tool call's model request (a subagent) is in flight when the program starts.
        in_flight = []
        parallel = threading.Thread(target=lambda: in_flight.append(self.post(proxy, "/responses", "subagent")))
        parallel.start()
        self.assertTrue(self.entered.wait(5))
        action = dict(schema_version="0.1", **harness.identity, world_kind="observed", action_id="stage-program",
                      based_on_observation_id=harness.latest["observation_id"], frame_id=FRAME_ID,
                      tcp_config_id=TCP_CONFIG_ID, mode="absolute", limits_profile="simulation-slow-v1",
                      timeout_s=30, path=dict(kind="backend_free", orientation="backend_free", blend_radius_m=0,
                                              position_tolerance_m=0.005, waypoints=[dict(left=dict(
                                                  position_m=[0.01, 0, 1], quaternion_xyzw=[0, 0, 0, 1]))]),
                      gripper_events=[])
        receipt = harness.execute(action, dict(tool_call_id="robot-action"))["receipt"]
        parallel.join(5)
        # After the tool result the actor's next request, an automatic compaction and a subagent request follow.
        late = [self.post(proxy, path, thread) for path, thread in
                (("/responses", "actor"), ("/responses/compact", "actor"), ("/responses", "subagent"))]
        return store, robot, harness, proxy, receipt, in_flight, late

    def test_no_request_is_admitted_after_the_latch(self):
        store, robot, harness, proxy, receipt, in_flight, late = self.episode(self.root / "run")
        self.addCleanup(store.close)
        self.assertEqual((receipt["status"], receipt["executed_native_steps"]), ("stopped", 7))
        self.assertTrue(harness.episode_done.is_set())
        self.assertEqual(in_flight, [502])                              # cancelled at the latch, never delivered
        self.assertEqual(late, [409, 409, 409])                         # episode closed
        self.assertEqual(len(self.upstream_requests), 1)               # only the call already in flight
        with proxy.lock:
            kinds = [event["kind"] for event in proxy.events]
        closed = kinds.index("model_admission_closed")
        self.assertNotIn("model_call_started", kinds[closed:])
        self.assertEqual((proxy.request_count, proxy.admission_refusals), (0, 3))
        self.assertEqual(harness.model_admission_closure,
                         dict(reason="native_episode_ended", cancelled_calls=1, status="closed"))
        self.assertFalse(proxy.transport_blocked)

    async def test_the_failed_turn_is_an_expected_stop_and_the_episode_scores_success(self):
        from contextlib import redirect_stdout
        import io
        from aiohttp import web
        from auriga.apps.evaluation.episode import record_evaluation
        from auriga.apps.gateway.server import serve
        for evaluation in ("recorded", "missing"):
            with self.subTest(evaluation=evaluation):
                self.entered.clear()
                directory = self.root / evaluation
                store, robot, harness, proxy, _, _, late = await asyncio.to_thread(self.episode, directory)
                self.assertEqual(late, [409, 409, 409])
                done = threading.Event()
                done.set()
                session = SimpleNamespace(
                    thread_id="thread", state="failed", turn_done=done, model_proxy=proxy,
                    turn_result={"status": "failed", "error": {"message": "unexpected status 409: episode closed"}},
                    model="fixture", provider="fixture", price_card=None)

                def evaluate():
                    if evaluation == "missing":
                        raise RuntimeError("robot worker disconnected (exit=1)")
                    return record_evaluation(store, harness.identity, dict(
                        task_success=True, normalized_score=1.0, valid_episode=True,
                        success_authority="robocasa env._check_success"))

                def close():
                    store.close()
                    return {"steps": {"robot": "completed"}, "errors": [],
                            "robot": {"native_close_acknowledged": True, "process_exit_confirmed": True,
                                      "reader_exit_confirmed": True, "returncode": 0}}
                workbench = SimpleNamespace(
                    store=store, identity=harness.identity, session=session, harness=harness, status="running",
                    app=web.Application, snapshot=lambda: {"status": "running"}, start=AsyncMock(), stop=AsyncMock(),
                    close=AsyncMock(side_effect=close), current_unknown_actions=lambda: False,
                    control_lock=asyncio.Lock(), has_active_programs=lambda: False,
                    observer_evaluate=Mock(side_effect=evaluate), observer_video=Mock(return_value={}))
                args = SimpleNamespace(
                    run_dir=str(directory), resume=False, replay=False, price_card=None, category="benchmark",
                    task="fixture", title="fixture", tag=[], gpu=0, max_actions=None,
                    observation_profile="rgb_proprio_v1", seed=0, layout_id=0, port=0, prompt=None, task_notes=None,
                    task_notes_source=None, wall_budget_s=None, exit_after_turn=False, benchmark=True)
                with patch("auriga.apps.gateway.server.Workbench", return_value=workbench), \
                        redirect_stdout(io.StringIO()):
                    if evaluation == "missing":
                        with self.assertRaisesRegex(RuntimeError, "worker disconnected"):
                            await serve(args)
                    else:
                        await serve(args)
                summary = json.loads((directory / "summary.json").read_text())
                self.assertEqual((summary["primary_outcome"], summary["task_success"], summary["normalized_score"]),
                                 ("scored_success", True, 1.0))
                self.assertEqual(summary["termination_reason"], "native_episode_ended")
                self.assertEqual(summary["model_admission"], dict(reason="native_episode_ended", cancelled_calls=1,
                                                                  status="closed", refused_requests=3))
                if evaluation == "recorded":
                    self.assertIsNone(summary["infrastructure_error"])
                    self.assertEqual(summary["status"], "completed")
                    self.assertNotIn("score_basis", summary)
                else:
                    # The evaluation itself failed after the verdict: recorded, but the verdict decides.
                    self.assertIn("worker disconnected", summary["infrastructure_error"])
                    self.assertEqual(summary["score_basis"], "native_terminal_verdict")
                from auriga.core.storage.store import open_read_store
                with open_read_store(directory) as reread:
                    stops = [event for event in reread.events(limit=2000)
                             if event["type"] == "codex.expected_native_terminal_stop"]
                self.assertEqual(len(stops), 1)
                self.assertEqual(stops[0]["payload"]["model_admission"]["refused_requests"], 3)

    async def test_a_relay_that_cannot_close_stops_the_episode_as_an_infrastructure_failure(self):
        """Fail closed: when the relay does not confirm the closure at the native terminal, the Harness stops the run
        at once and the episode is an unscored infrastructure failure, although it ended natively."""
        from contextlib import redirect_stdout
        import io
        from aiohttp import web
        from auriga.apps.evaluation.episode import record_evaluation
        from auriga.apps.gateway.server import serve
        from test_harness import BoundaryRobot, ClosingProxy
        directory = self.root / "close-failed"
        store = Store(directory, dict(run_id="c0123456789ab", episode_id="ep", env_instance_id="env", env_generation=1))
        robot = BoundaryRobot(directory / "robot", receipt=dict(status="stopped", reason="stage_0_not_achieved",
                                                              stop_confirmed=True, executed_native_steps=7,
                                                              physics_advanced=True), terminals=[dict(self.ENDED)])
        harness = Harness(store, robot)
        harness.compliance = self.PROFILE
        harness.start()
        harness.model_proxy = ClosingProxy(error=RuntimeError("relay unavailable"))
        action = dict(schema_version="0.1", **harness.identity, world_kind="observed", action_id="stage-program",
                      based_on_observation_id=harness.latest["observation_id"], frame_id=FRAME_ID,
                      tcp_config_id=TCP_CONFIG_ID, mode="absolute", limits_profile="simulation-slow-v1",
                      timeout_s=30, path=dict(kind="backend_free", orientation="backend_free", blend_radius_m=0,
                                              position_tolerance_m=0.005, waypoints=[dict(left=dict(
                                                  position_m=[0.01, 0, 1], quaternion_xyzw=[0, 0, 0, 1]))]),
                      gripper_events=[])
        harness.execute(action, dict(tool_call_id="robot-action"))
        self.assertTrue(harness.episode_done.is_set() and harness.cancel.is_set() and not harness.accepting)
        done = threading.Event()
        done.set()
        session = SimpleNamespace(thread_id="thread", state="completed", turn_done=done, model_proxy=None,
                                  turn_result={"status": "completed"}, model="fixture", provider="fixture",
                                  price_card=None)

        def close():
            store.close()
            return {"steps": {"robot": "completed"}, "errors": [],
                    "robot": {"native_close_acknowledged": True, "process_exit_confirmed": True,
                              "reader_exit_confirmed": True, "returncode": 0}}
        workbench = SimpleNamespace(
            store=store, identity=harness.identity, session=session, harness=harness, status="running",
            app=web.Application, snapshot=lambda: {"status": "running"}, start=AsyncMock(), stop=AsyncMock(),
            close=AsyncMock(side_effect=close), current_unknown_actions=lambda: False, control_lock=asyncio.Lock(),
            has_active_programs=lambda: False, observer_video=Mock(return_value={}),
            observer_evaluate=Mock(side_effect=lambda: record_evaluation(store, harness.identity, dict(
                task_success=True, normalized_score=1.0, valid_episode=True,
                success_authority="robocasa env._check_success"))))
        args = SimpleNamespace(
            run_dir=str(directory), resume=False, replay=False, price_card=None, category="benchmark", task="fixture",
            title="fixture", tag=[], gpu=0, max_actions=None, observation_profile="rgb_proprio_v1", seed=0,
            layout_id=0, port=0, prompt=None, task_notes=None, task_notes_source=None, wall_budget_s=None,
            exit_after_turn=False, benchmark=True)
        with patch("auriga.apps.gateway.server.Workbench", return_value=workbench), redirect_stdout(io.StringIO()):
            await serve(args)
        summary = json.loads((directory / "summary.json").read_text())
        self.assertEqual((summary["primary_outcome"], summary["scored_episode"], summary["task_success"]),
                         ("unscored_infrastructure", False, None))
        self.assertEqual(summary["infrastructure_error"], "model_admission_not_closed: close_failed")
        self.assertEqual(summary["model_admission"]["status"], "close_failed")
        self.assertEqual(summary["native_verdict"]["success"], True)          # the verdict stays recorded evidence


if __name__ == "__main__":
    unittest.main()
