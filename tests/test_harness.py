"""CPU synthetic fixture: mamba run -n Auriga python -m unittest discover -s tests -p test_harness.py -v."""

from copy import deepcopy
import asyncio
import hashlib
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
import zlib

from auriga.runtime.harness import Harness
from auriga.apps.gateway.workbench import Workbench
from auriga.robot.backends.robodojo.robodojo import FRAME_ID, TCP_CONFIG_ID
from auriga.core.storage.store import Store


class FixtureRobot:
    """Deterministic protocol fixture; no physics, IK, task state, or GPU."""

    def __init__(self, root, outcome="completed"):
        self.executions = 0
        self.outcome = outcome
        self.path = Path(root) / "synthetic-rgb.png"
        self.path.parent.mkdir(parents=True, exist_ok=True)

        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        self.path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
                             + chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00")) + chunk(b"IEND", b""))

    def start(self):
        return dict(data_origin="synthetic_fixture", frame_id=FRAME_ID, tcp_config_id=TCP_CONFIG_ID,
                    path_kinds=["backend_free"], max_waypoints=1, dual_arm=False, gripper_after_motion=True)

    def observe(self):
        return dict(data_origin="synthetic_fixture", world_kind="observed", sim_step=self.executions,
                    step_domain="adapter_control_step", sim_time_s=None, captured_at="2026-09-30T00:00:00Z",
                    cameras=[dict(camera_id="fixture_camera", png_path=str(self.path), width=1, height=1)],
                    robot_state=dict(data_origin="synthetic_fixture", source_kind="measurement",
                                     arms=dict(left=dict(q_rad=[0.0], ee_pose=dict(position_m=[0.009, 0, 1],
                                               quaternion_xyzw=[0, 0, 0, 1], source_kind="measurement")))))

    def execute(self, action, progress_callback=None, cancel_flag=None):
        self.executions += 1
        if progress_callback:
            progress_callback(dict(phase="started", sim_step=self.executions, data_origin="synthetic_fixture"))
        return dict(status=self.outcome, reason="synthetic_fixture", data_origin="synthetic_fixture",
                    terminal_observation=self.observe(), planned_trace=dict(data_origin="synthetic_fixture", targets=action["path"]),
                    dispatched_trace=dict(data_origin="synthetic_fixture", steps=1),
                    actual_trace=[dict(data_origin="synthetic_fixture", measured_fixture_state=self.observe()["robot_state"])])


class HarnessCheck(unittest.TestCase):
    def test_execution_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            identity = dict(run_id="synthetic-harness", episode_id="fixture-episode", env_instance_id="fixture-env", env_generation=1)
            store = Store(Path(temporary) / "store", identity)
            self.addCleanup(store.close)
            robot = FixtureRobot(temporary)
            harness = Harness(store, robot, max_actions=2)
            initial = harness.start()
            self.assertEqual(initial["data_origin"], "synthetic_fixture")
            instructed = harness.publish_observation(dict(robot.observe(), instruction="Pick up the visible target by 10 cm."))
            self.assertEqual(store.read("observation", instructed["observation_id"])["task_instruction"], "Pick up the visible target by 10 cm.")

            def candidate(identifier, **updates):
                action = dict(schema_version="0.1", **identity, world_kind="observed", action_id=identifier,
                              based_on_observation_id=harness.latest["observation_id"], frame_id=FRAME_ID,
                              tcp_config_id=TCP_CONFIG_ID, mode="absolute", limits_profile="simulation-slow-v1", timeout_s=10,
                              path=dict(kind="backend_free", orientation="backend_free", blend_radius_m=0,
                                        position_tolerance_m=0.005, waypoints=[dict(left=dict(position_m=[0.01, 0, 1], quaternion_xyzw=[0, 0, 0, 1]))]),
                              gripper_events=[])
                action.update(updates)
                return action

            action = candidate("fixture-action-1")
            first = harness.execute(action)
            self.assertEqual(first["receipt"]["status"], "completed")
            self.assertEqual(harness.execute(deepcopy(action)), first)
            self.assertEqual(robot.executions, 1)
            with self.assertRaisesRegex(ValueError, "action_id_content_conflict"):
                harness.execute(dict(action, timeout_s=11))
            terminal = store.read("observation", first["receipt"]["result_observation_id"])
            self.assertEqual(terminal["last_action_id"], action["action_id"])
            self.assertEqual(terminal["data_origin"], "synthetic_fixture")
            info, image = store.artifact(terminal["cameras"][0]["rgb_ref"])
            self.assertTrue(terminal["cameras"][0]["rgb_ref"].startswith("artifact:"))
            self.assertEqual(info["mime_type"], "image/jpeg")
            self.assertEqual(info["sha256"], hashlib.sha256(image.read_bytes()).hexdigest())
            delivered = harness.observation_content(terminal, dict(tool_call_id="fixture-call"))
            self.assertTrue(delivered[1]["imageUrl"].startswith("data:image/webp;base64,"))
            for identifier, updates, reason in [
                ("stale", dict(env_generation=2), "stale_environment_identity"),
                ("internal", dict(world_kind="internal"), "internal_action_cannot_execute_observed_world"),
                ("unsupported", dict(path=dict(kind="linear", waypoints=action["path"]["waypoints"])), "unsupported_capability"),
            ]:
                rejected = harness.execute(candidate(identifier, **updates))["receipt"]
                self.assertEqual(rejected["status"], "rejected")
                self.assertIn(reason, rejected["reason"])
            harness.request_stop()
            rejected = harness.execute(candidate("after-stop"))["receipt"]
            self.assertEqual(rejected["status"], "rejected")
            self.assertIn("run_stopping", rejected["reason"])
            self.assertEqual(robot.executions, 1)

            # A normally returned unknown acknowledgement must close admission too.
            unknown_store = Store(Path(temporary) / "unknown-store", identity)
            self.addCleanup(unknown_store.close)
            unknown_robot = FixtureRobot(Path(temporary) / "unknown-robot", outcome="unknown")
            unknown = Harness(unknown_store, unknown_robot)
            unknown.start()
            unresolved = candidate("unknown")
            unresolved["based_on_observation_id"] = unknown.latest["observation_id"]
            self.assertEqual(unknown.execute(unresolved)["receipt"]["status"], "unknown")
            self.assertFalse(unknown.accepting)
            followup = candidate("after-unknown")
            followup["based_on_observation_id"] = unknown.latest["observation_id"]
            self.assertEqual(unknown.execute(followup)["receipt"]["status"], "rejected")
            self.assertEqual(unknown_robot.executions, 1)
            # Supervision fixture: no Codex process. Clearing active_action is not
            # a stop confirmation when the last worker acknowledgement is unknown.
            supervisor = Workbench.__new__(Workbench)
            supervisor.harness, supervisor.store = unknown, unknown_store
            supervisor.session = SimpleNamespace(state="completed", interrupt=lambda: None)
            supervisor.control_responses = {}
            supervisor.status = "running"
            supervisor.starting = False
            response = asyncio.run(supervisor.stop("fixture-stop"))
            self.assertEqual(response["status"], "unknown")
            self.assertEqual(asyncio.run(supervisor.stop("fixture-stop")), response)
            supervisor.replay = False
            supervisor.robot = unknown_robot
            for operation in (supervisor.observer_evaluate, supervisor.observer_video):
                with self.assertRaisesRegex(ValueError, "observer_operation_requires_idle_run"):
                    operation()
            self.assertFalse(any(event["type"] == "observer.evaluated" for event in unknown_store.events()))


if __name__ == "__main__":
    unittest.main()

class RecoveryBudgetCheck(unittest.TestCase):
    def test_accepted_without_receipt_survives_fresh_generation_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            identity=dict(run_id='recovery',episode_id='old',env_instance_id='env',env_generation=1)
            store=Store(Path(temporary)/'store',identity)
            try:
                old=dict(schema_version='0.1',**identity,world_kind='observed',action_id='lost')
                store.save('action_request','lost',old)
                store.event('action.accepted',{},dict(action_id='lost'))
                identity.update(episode_id='fresh',env_generation=2)
                robot=FixtureRobot(temporary)
                harness=Harness(store,robot,max_actions=1)
                harness.accepting=True  # Explicitly loaded fresh physical generation.
                harness.start()
                self.assertEqual(harness.action_count,1)
                harness.capabilities.update(bounded_wait=dict(max_native_steps=50),path_kinds=['backend_free','hold'])
                result=harness.dispatch('robot_wait',dict(observation_id=harness.latest['observation_id'],native_steps=5),dict(tool_call_id='new'))
                receipt=__import__('json').loads(result['contentItems'][0]['text'])['receipt']
                self.assertEqual(receipt['status'],'rejected')
                self.assertIn('action_budget_exhausted',receipt['reason'])
                self.assertEqual(robot.executions,0)
                supervisor=Workbench.__new__(Workbench)
                supervisor.identity,supervisor.harness,supervisor.store=identity,harness,store
                self.assertFalse(supervisor.current_unknown_actions())
                self.assertEqual(harness.states['lost']['status'],'unknown')
            finally:store.close()

class ResetSafetyCheck(unittest.TestCase):
    def test_preflight_and_stop_during_reset(self):
        import threading
        with tempfile.TemporaryDirectory() as temp:
            identity=dict(run_id='reset-check',episode_id='old',env_instance_id='env',env_generation=1)
            store=Store(Path(temp)/'store',identity)
            robot=FixtureRobot(temp)
            entered,release=threading.Event(),threading.Event()
            try:
                harness=Harness(store,robot);harness.start();harness.capabilities['reset']=True
                def validate(seed,layout):
                    if layout==999:raise ValueError('reset_layout_unavailable')
                robot.validate_reset=validate
                with self.assertRaisesRegex(ValueError,'reset_layout_unavailable'):harness.reset(layout_id=999)
                self.assertTrue(harness.accepting);self.assertEqual(identity['env_generation'],1)
                def reset(seed=0,layout_id=0):
                    entered.set();release.wait(3);return {'observation':robot.observe()}
                robot.reset=reset
                results=[]
                thread=threading.Thread(target=lambda:results.append(harness.reset()))
                thread.start();self.assertTrue(entered.wait(2));harness.request_stop();release.set();thread.join(3)
                self.assertFalse(thread.is_alive());self.assertFalse(harness.accepting);self.assertTrue(harness.cancel.is_set())
                self.assertEqual(results[0]['env_generation'],2)
            finally:release.set();store.close()


class QueryRobot(FixtureRobot):
    """FixtureRobot with a read-only query port; ``replies`` maps a query name to its reply."""

    def __init__(self, root, replies, declared):
        super().__init__(root)
        self.replies, self.declared, self.queries, self.lock_held = replies, declared, [], []
        self.harness = None

    def start(self):
        return dict(super().start(), backend_queries=list(self.declared))

    def query(self, name, args=None):
        self.lock_held.append(self.harness.robot_lock.locked())
        self.queries.append((name, deepcopy(args)))
        args["mutated"] = True           # the caller's arguments and the recorded event keep their own copy
        return deepcopy(self.replies[name])


class BackendQueryCheck(unittest.TestCase):
    """Harness.backend_query: declared names only, robot_lock held, replies checked at the actor boundary."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def harness(self, replies, declared, profile=None, robot=None):
        store = Store(self.root / f"store-{len(list(self.root.iterdir()))}", dict(run_id="query-check", episode_id="ep",
                                                                                 env_instance_id="env", env_generation=1))
        self.addCleanup(store.close)
        robot = robot or QueryRobot(self.root, replies, declared)
        harness = Harness(store, robot, observation_profile=profile)
        robot.harness = harness
        if profile in (None, "rgb_proprio_v1"):
            harness.start()
        else:  # the fixture publishes no calibration; only the declared capabilities matter here
            harness.capabilities = dict(robot.start())
        return harness, robot, store

    def query_events(self, store):
        return [event["payload"] for event in store.events(limit=500) if event["type"] == "backend.query"]

    def test_declared_query_is_answered_under_the_robot_lock_and_recorded(self):
        reply = {"summary": {"median_xyz": [0.5, 0.1, 0.9]}, "step": 2}
        harness, robot, store = self.harness({"fixture_map": reply}, ["fixture_map"])
        arguments = {"pixels": [[1, 2]]}
        executions = robot.executions
        self.assertEqual(harness.backend_query("fixture_map", arguments, {"tool_call_id": "call-1"}), reply)
        self.assertEqual(arguments, {"pixels": [[1, 2]]})
        self.assertEqual(robot.queries, [("fixture_map", {"pixels": [[1, 2]]})])
        self.assertEqual(robot.lock_held, [True])
        self.assertFalse(harness.robot_lock.locked())
        self.assertEqual(robot.executions, executions)                     # a query never executes an action
        events = [event for event in store.events(limit=500) if event["type"] == "backend.query"]
        self.assertEqual([event["payload"] for event in events],
                         [{"name": "fixture_map", "arguments": {"pixels": [[1, 2]]}, "status": "answered"}])
        self.assertEqual((events[0]["world_kind"], events[0]["correlation"]), ("internal", {"tool_call_id": "call-1"}))

    def test_undeclared_names_and_backends_without_a_query_port_are_refused_before_the_robot(self):
        harness, robot, store = self.harness({"fixture_map": {}}, ["fixture_map"])
        for name in ("other", None, ["fixture_map"]):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "^backend_query_unavailable:"):
                harness.backend_query(name, {})
        plain, _, _ = self.harness({}, [], robot=FixtureRobot(self.root / "plain"))
        plain.capabilities["backend_queries"] = ["fixture_map"]          # declared, but no query port
        with self.assertRaisesRegex(ValueError, "^backend_query_unavailable:fixture_map$"):
            plain.backend_query("fixture_map", {})
        self.assertEqual(robot.queries, [])
        self.assertEqual(self.query_events(store), [])

    def test_a_reply_with_fields_forbidden_to_the_actor_raises_instead_of_returning(self):
        replies = {"truth": {"rows": [{"object_poses": {"mug": [0, 0, 0]}}]}, "calibration": {"K": [[1, 0, 0]]},
                   "clean": {"rows": [{"centre_m": [0.4, 0.0, 0.9]}]}}
        harness, robot, store = self.harness(replies, list(replies), profile="rgb_proprio_v1")
        with self.assertRaisesRegex(ValueError, "^privileged_data_not_permitted_for_actor$"):
            harness.backend_query("truth", {})
        with self.assertRaisesRegex(ValueError, "^privileged_data_not_permitted_for_actor$"):
            harness.backend_query("calibration", {})                      # calibration is not public under the legacy profile
        self.assertEqual(harness.backend_query("clean", {}), replies["clean"])
        self.assertEqual([(event["name"], event["status"]) for event in self.query_events(store)],
                         [("truth", "rejected"), ("calibration", "rejected"), ("clean", "answered")])
        calibrated, _, _ = self.harness({"calibration": {"K": [[1, 0, 0]]}}, ["calibration"],
                                        profile="rgb_proprio_calibrated_v1")
        self.assertEqual(calibrated.backend_query("calibration", {}), {"K": [[1, 0, 0]]})


class BoundaryRobot(QueryRobot):
    """QueryRobot whose capabilities, observations, progress values, receipts and native terminals carry what a test
    plants; a failing progress callback is logged and reading continues, as RobotProcess does."""

    def __init__(self, root, replies=None, declared=(), *, capabilities=None, observation=None, progress=(),
                 receipt=None, terminals=()):
        super().__init__(root, replies or {}, list(declared))
        self.extra_capabilities, self.extra_observation = capabilities or {}, observation or {}
        self.progress_values, self.extra_receipt, self.terminals = list(progress), receipt or {}, list(terminals)
        self.callback_errors = []

    def start(self):
        return dict(super().start(), **deepcopy(self.extra_capabilities))

    def observe(self):
        return dict(super().observe(), **deepcopy(self.extra_observation))

    def execute(self, action, progress_callback=None, cancel_flag=None):
        self.executions += 1
        for value in self.progress_values:
            try:
                progress_callback(deepcopy(value))
            except Exception as error:
                self.callback_errors.append(str(error))
        receipt = {**dict(status="completed", reason="synthetic_fixture", data_origin="synthetic_fixture",
                          terminal_observation=self.observe()), **deepcopy(self.extra_receipt)}
        if self.terminals:
            receipt["episode_terminal"] = self.terminals.pop(0)
        return receipt


class ClosingProxy:
    """The relay surface the Harness uses at the native terminal; records each close and the episode state then."""

    def __init__(self, harness=None, error=None):
        self.harness, self.error, self.closes = harness, error, []

    def close_admission(self, reason):
        self.closes.append((reason, self.harness.episode_done.is_set() if self.harness else None))
        if self.error:
            raise self.error
        return dict(reason=reason, cancelled_calls=1)


class EvaluatorBoundaryCheck(unittest.TestCase):
    """Compliant condition (Harness.compliance): evaluator fields fail closed on every actor- and program-readable
    channel, a running terminal carries no success, and the ended terminal closes model admission first."""

    PROFILE = "policy_observations_v2"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def harness(self, robot, compliance=PROFILE, start=True):
        store = Store(self.root / f"store-{len(list(self.root.iterdir()))}",
                      dict(run_id="boundary-check", episode_id="ep", env_instance_id="env", env_generation=1))
        self.addCleanup(store.close)
        harness = Harness(store, robot)
        harness.compliance = compliance
        robot.harness = harness
        if start:
            harness.start()
        return harness, store

    @staticmethod
    def action(harness, identifier):
        return dict(schema_version="0.1", **harness.identity, world_kind="observed", action_id=identifier,
                    based_on_observation_id=harness.latest["observation_id"], frame_id=FRAME_ID,
                    tcp_config_id=TCP_CONFIG_ID, mode="absolute", limits_profile="simulation-slow-v1", timeout_s=10,
                    path=dict(kind="backend_free", orientation="backend_free", blend_radius_m=0,
                              position_tolerance_m=0.005,
                              waypoints=[dict(left=dict(position_m=[0.01, 0, 1], quaternion_xyzw=[0, 0, 0, 1]))]),
                    gripper_events=[])

    @staticmethod
    def events(store, kind):
        return [event["payload"] for event in store.events(limit=1000) if event["type"] == kind]

    def test_without_a_profile_nothing_is_inspected(self):
        from auriga.core.observation_policy import compliance_profile
        reply = {"rows": [{"task_progress": {"x": 1}, "success": True}]}
        robot = BoundaryRobot(self.root / "parity", {"task_progress": reply}, ["task_progress"],
                              receipt={"task_progress": {"predicates": {}, "success": False}},
                              terminals=[dict(ended=False, success=False, reason=None, native_action_count=2,
                                              native_step_limit=None)])
        harness, store = self.harness(robot, compliance=None)
        self.assertIsNone(compliance_profile(harness.config))
        self.assertEqual(harness.backend_query("task_progress", {}), reply)
        receipt = harness.execute(self.action(harness, "parity-action"))["receipt"]
        self.assertEqual((receipt["status"], receipt["task_progress"]["success"]), ("completed", False))
        self.assertEqual(store.read_state("runtime", "native_episode")["success"], False)
        self.assertEqual(self.events(store, "actor_boundary.violation"), [])
        self.assertIsNone(harness.boundary_violation)
        self.assertTrue(harness.accepting)

    def test_backend_query_reply_with_an_evaluator_field_is_refused_and_closes_admission(self):
        from auriga.core.observation_policy import EVALUATOR_FIELD_ERROR
        replies = {"lift": {"rows": [{"centre_m": [0, 0, 1], "task_progress": {"open": True}}]},
                   "clean": {"rows": [{"centre_m": [0.4, 0.0, 0.9]}]}}
        harness, store = self.harness(BoundaryRobot(self.root / "query", replies, list(replies)))
        self.assertEqual(harness.backend_query("clean", {}), replies["clean"])
        with self.assertRaisesRegex(ValueError, f"^{EVALUATOR_FIELD_ERROR}$"):
            harness.backend_query("lift", {})
        self.assertEqual([(item["name"], item["status"], item.get("reason")) for item in self.events(store, "backend.query")],
                         [("clean", "answered", None), ("lift", "rejected", EVALUATOR_FIELD_ERROR)])
        self.assertEqual(self.events(store, "actor_boundary.violation"),
                         [dict(location="backend_query:lift", path=["rows", "0", "task_progress"], profile=self.PROFILE)])
        self.assertEqual(harness.boundary_violation, dict(location="backend_query:lift", path=["rows", "0", "task_progress"]))
        rejected = harness.execute(self.action(harness, "after-violation"))["receipt"]
        self.assertEqual((rejected["status"], rejected["reason"]), ("rejected", "run_stopping_or_reconciliation_required"))

    def test_receipt_with_an_evaluator_field_keeps_only_the_execution_acknowledgement(self):
        from auriga.core.observation_policy import EVALUATOR_FIELD_ERROR, evaluator_field_path
        robot = BoundaryRobot(self.root / "receipt", receipt={
            "executed_native_steps": 4, "primitive_result": {"stages": [{"index": 0, "ok": True, "success": True}]}})
        harness, store = self.harness(robot)
        receipt = harness.execute(self.action(harness, "leaking-receipt"))["receipt"]
        self.assertEqual((receipt["status"], receipt["executed_native_steps"]), ("completed", 4))
        self.assertEqual(receipt["post_execution_error"]["message"], EVALUATOR_FIELD_ERROR)
        self.assertNotIn("primitive_result", receipt)
        self.assertIsNone(evaluator_field_path(store.read("action_receipt", "leaking-receipt")))
        self.assertEqual(self.events(store, "actor_boundary.violation")[0]["path"],
                         ["primitive_result", "stages", "0", "success"])
        self.assertFalse(harness.accepting)

    def test_progress_value_with_an_evaluator_field_is_never_published(self):
        robot = BoundaryRobot(self.root / "progress", progress=[
            dict(phase="started", executed_steps=0),
            dict(phase="progress", executed_steps=2, stage=dict(index=0, task_progress={"open": False}))])
        harness, store = self.harness(robot)
        receipt = harness.execute(self.action(harness, "leaking-progress"))["receipt"]
        self.assertEqual(receipt["status"], "completed")
        self.assertEqual(robot.callback_errors, [])                  # refused quietly; the worker keeps reading
        published = self.events(store, "action.started") + self.events(store, "action.progress")
        self.assertEqual(published, [dict(phase="started", executed_steps=0)])
        self.assertEqual(self.events(store, "actor_boundary.violation")[0]["location"], "action_progress")

    def test_a_running_terminal_with_success_in_a_progress_message_is_dropped(self):
        robot = BoundaryRobot(self.root / "progress-terminal", progress=[
            dict(phase="progress", executed_steps=2, episode_terminal=dict(ended=False, success=False,
                                                                            native_action_count=2, native_step_limit=None))])
        harness, store = self.harness(robot)
        receipt = harness.execute(self.action(harness, "running-terminal"))["receipt"]
        self.assertEqual((receipt["status"], robot.callback_errors), ("completed", []))
        self.assertIsNone(store.read_state("runtime", "native_episode"))
        self.assertEqual(self.events(store, "action.progress"), [])
        self.assertEqual(self.events(store, "actor_boundary.violation")[0]["location"], "native_terminal")
        self.assertFalse(harness.accepting)

    def test_capabilities_and_observations_with_an_evaluator_field_fail_closed(self):
        from auriga.core.observation_policy import EVALUATOR_FIELD_ERROR
        for name, extra, location in (("capabilities", dict(capabilities={"success_semantics": "first"}), "capabilities"),
                                      ("observation", dict(observation={"extras": [{"terminated": False}]}), "observation")):
            with self.subTest(channel=name):
                harness, store = self.harness(BoundaryRobot(self.root / name, **extra), start=False)
                with self.assertRaisesRegex(ValueError, f"^{EVALUATOR_FIELD_ERROR}$"):
                    harness.start()
                self.assertEqual(self.events(store, "actor_boundary.violation")[0]["location"], location)
                self.assertEqual(store.records("observation"), [])
        harness, store = self.harness(BoundaryRobot(self.root / "bundle"))
        with self.assertRaisesRegex(ValueError, f"^{EVALUATOR_FIELD_ERROR}$"):
            harness.observation_content(dict(harness.latest, reward=0.0), dict(tool_call_id="read"))
        self.assertEqual(self.events(store, "actor_boundary.violation")[0]["location"], "observation_bundle")

    def test_running_terminal_carries_no_success_and_the_ended_terminal_closes_admission_first(self):
        from auriga.core.observation_policy import EVALUATOR_FIELD_ERROR
        harness, store = self.harness(BoundaryRobot(self.root / "running"))
        with self.assertRaisesRegex(ValueError, f"^{EVALUATOR_FIELD_ERROR}$"):
            harness._native_progress(dict(ended=False, success=False, native_action_count=3, native_step_limit=None))
        self.assertIsNone(store.read_state("runtime", "native_episode"))
        self.assertEqual(self.events(store, "actor_boundary.violation")[0]["location"], "native_terminal")

        harness, store = self.harness(BoundaryRobot(self.root / "ended"))
        proxy = harness.model_proxy = ClosingProxy(harness)
        harness._native_progress(dict(ended=False, native_action_count=3, native_step_limit=None))
        self.assertEqual(store.read_state("runtime", "native_episode")["native_action_count"], 3)
        ended = dict(ended=True, success=True, reason="native_success", native_action_count=5, native_step_limit=None,
                     first_success_step=5)
        harness._native_progress(ended)
        harness._native_progress(dict(ended))                     # a repeated terminal closes nothing again
        self.assertEqual(proxy.closes, [("native_episode_ended", False)])   # closed before episode_done was set
        self.assertTrue(harness.episode_done.is_set())
        self.assertEqual(harness.model_admission_closure,
                         dict(reason="native_episode_ended", cancelled_calls=1, status="closed"))
        self.assertIsNone(harness.admission_failure)
        self.assertFalse(harness.cancel.is_set())
        self.assertEqual(store.read_state("runtime", "native_verdict"),
                         dict(success=True, reason="native_success", native_action_count=5, score_scale="binary",
                              source="native_terminal", profile=self.PROFILE))
        self.assertEqual(len([event for event in store.events(limit=500) if event["type"] == "environment.ended"]), 1)

        # A closure the relay does not confirm fails closed: the run stops at once and is an infrastructure failure.
        for proxy, expected in ((None, dict(status="no_relay")),
                                (ClosingProxy(error=RuntimeError("closed")), dict(status="close_failed",
                                                                                 error_type="RuntimeError"))):
            with self.subTest(proxy=proxy):
                harness, store = self.harness(BoundaryRobot(self.root / f"proxy-{len(list(self.root.iterdir()))}"))
                harness.model_proxy = proxy
                revision = harness.stop_revision
                harness._native_progress(dict(ended))
                self.assertEqual(harness.model_admission_closure, expected)
                self.assertTrue(harness.episode_done.is_set())
                self.assertEqual((harness.accepting, harness.cancel.is_set(), harness.stop_revision),
                                 (False, True, revision + 1))
                self.assertEqual(harness.admission_failure, "model_admission_not_closed: " + expected["status"])
                self.assertEqual(store.read_state("runtime", "native_verdict")["success"], True)   # still evidence

    def test_parity_terminal_never_closes_the_relay_or_records_a_verdict(self):
        harness, store = self.harness(BoundaryRobot(self.root / "parity-terminal"), compliance=None)
        proxy = harness.model_proxy = ClosingProxy(harness)
        harness._native_progress(dict(ended=True, success=True, reason="native_success", native_action_count=5,
                                      native_step_limit=None))
        self.assertTrue(harness.episode_done.is_set())
        self.assertEqual(proxy.closes, [])
        self.assertIsNone(harness.model_admission_closure)
        self.assertIsNone(store.read_state("runtime", "native_verdict"))
        self.assertIsNone(harness.admission_failure)
        self.assertFalse(harness.cancel.is_set())

    def test_program_artifact_reads_refuse_evaluator_fields_except_a_tool_reply_status(self):
        import json
        import threading
        import time
        from auriga.core.observation_policy import EVALUATOR_FIELD_ERROR
        from auriga.runtime.programs.runner import ProgramRunner
        for compliance in (self.PROFILE, None):
            with self.subTest(compliance=compliance):
                harness, store = self.harness(BoundaryRobot(self.root / f"programs-{compliance}"),
                                              compliance=compliance)
                runner = ProgramRunner(harness.program_services())
                self.addCleanup(runner.close)
                entry = dict(cancel=threading.Event(), deadline=time.monotonic() + 30, call_lock=threading.RLock())

                def artifact(value, kind="computed"):
                    return dict(artifact_ref=store.put_artifact(json.dumps(value).encode(), kind, "application/json"))
                reply = {"success": True, "contentItems": [{"type": "inputText", "text": "{}"}]}
                self.assertIn("data_base64", runner.dispatch(entry, artifact({"rows": [{"centre_m": [0, 0, 1]}]})))
                self.assertIn("data_base64", runner.dispatch(entry, artifact(reply, "program_action_reply")))
                leaking = (artifact({"rows": [{"task_success": True}]}),
                           artifact(dict(reply, extra={"first_success_step": 3}), "program_visual_reply"))
                for value in leaking:
                    if compliance:
                        with self.assertRaisesRegex(ValueError, f"^{EVALUATOR_FIELD_ERROR}$"):
                            runner.dispatch(entry, value)
                    else:
                        self.assertIn("data_base64", runner.dispatch(entry, value))
                locations = [item["location"] for item in self.events(store, "actor_boundary.violation")]
                self.assertEqual(locations, ["program_artifact:computed", "program_artifact:program_visual_reply"]
                                 if compliance else [])

    def test_a_compliant_program_result_carries_no_task_success_marker(self):
        # The action summary's constant task_success marker is an evaluator-named key: a compliant run leaves it out.
        from auriga.runtime.programs.runner import ProgramRunner
        for compliance in (self.PROFILE, None):
            with self.subTest(compliance=compliance):
                harness, _ = self.harness(BoundaryRobot(self.root / f"summary-{compliance}"), compliance=compliance)
                self.assertIs(harness.program_services().withhold_evaluator_fields(), compliance is not None)
                runner = ProgramRunner(harness.program_services())
                self.addCleanup(runner.close)
                result = runner.run(dict(source="print('done')"),
                                    dict(thread_id="thread", turn_id="turn", tool_call_id=f"summary-{compliance}"))
                self.assertEqual(result["status"], "succeeded", result)
                self.assertEqual("task_success" in result["action_summary"], compliance is None)
                self.assertIsNone(harness.boundary_violation)
