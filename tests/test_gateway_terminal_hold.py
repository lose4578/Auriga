"""Policy stops before the native terminal: serve() holds until the evaluator ends the episode."""
import asyncio
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import web

from auriga.apps.gateway.server import serve
from auriga.runtime.supervision import INACTIVITY_REASON
from auriga.core.storage.store import Store
from auriga.cortex.supervision.actor_stall import ACTOR_PROGRESS_REASON

TERMINAL = {"ended": True, "reason": "native_episode_ended", "source": "official_episode_done", "native_action_count": 7}


class TerminalHoldServeTest(unittest.IsolatedAsyncioTestCase):
    async def run_serve(self, *, reason, finished=False, unknown=False, limit=False, signal=False,
                        oom=False, holdable=True, native_first=False, hold_status="completed", robot=True,
                        late_callback=False, turn_failed=None):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            identity = dict(run_id="fixture", episode_id="episode", env_instance_id="env", env_generation=1)
            store = Store(root, identity)
            turn = threading.Event()
            turn.set()
            status = "failed" if (finished if turn_failed is None else turn_failed) else "completed"
            session = SimpleNamespace(thread_id="fixture-thread", state=status, turn_done=turn,
                turn_result={"status": status, "error": {"message": "turn failed"} if status == "failed" else None},
                model="fixture", provider="fixture", price_card=None,
                model_proxy=SimpleNamespace(limit_notified=limit))
            episode_done = threading.Event()
            harness = SimpleNamespace(action_count=0, active_action=None, episode_done=episode_done,
                episode_terminal=None, native_action_count=0, started_at=time.monotonic())

            def end_native():
                harness.episode_terminal = dict(TERMINAL)
                store.set_state("runtime", "native_episode", dict(TERMINAL))
                episode_done.set()

            if native_first:
                end_native()

            def hold(should_stop, idle_timeout_s):
                self.assertFalse(should_stop())
                self.assertEqual(idle_timeout_s, 1800)
                if hold_status == "completed":
                    if late_callback:
                        # The bridge latches terminal before the server thread
                        # runs the harness callback.
                        threading.Timer(.2, end_native).start()
                    else:
                        end_native()
                return dict(status=hold_status, hold_rows=3, late_acknowledged_rows=1 if unknown else 0,
                            started_wall="2026-11-08T00:00:00Z", ended_wall="2026-11-08T00:00:02Z",
                            native_terminal=hold_status == "completed", max_rows=20000)

            backend = SimpleNamespace(failure="robot_gpu_out_of_memory: fixture" if oom else None,
                                      can_hold_until_native_terminal=lambda: holdable,
                                      hold_until_native_terminal=Mock(side_effect=hold))
            harness.robot = backend

            def evaluate():
                evaluation = {**identity, "result": {"task_success": False, "normalized_score": 0, "valid_episode": True}}
                ref = store.put_artifact(json.dumps(evaluation).encode(), "evaluation", "application/json", "observer")
                store.event("observer.evaluated", {"result_ref": ref})
                return evaluation

            cleanup = {"steps": {"robot": "completed"}, "errors": [],
                       "robot": {"native_close_acknowledged": True, "process_exit_confirmed": True}}

            def close():
                store.close()
                return cleanup

            workbench = SimpleNamespace(store=store, identity=identity, session=session, status="running",
                harness=harness, app=web.Application, snapshot=lambda: {"status": "running"},
                start=AsyncMock(), stop=AsyncMock(), close=AsyncMock(side_effect=close),
                current_unknown_actions=lambda: unknown, control_lock=asyncio.Lock(),
                has_active_programs=lambda: False,
                observer_evaluate=Mock(side_effect=evaluate), observer_video=Mock(return_value={}))
            if robot:
                workbench.robot = backend

            async def wait(bench, shutdown):
                harness.wait_stop_reason = reason
                if signal:
                    shutdown.set()
                return finished

            args = SimpleNamespace(run_dir=str(root), resume=False, replay=False, price_card=None,
                category="diagnostic", task="fixture", title="fixture", tag=[],
                gpu=0, max_actions=1, observation_profile="rgb_proprio_v1", seed=0, layout_id=0,
                port=0, prompt="fixture", task_notes=None, task_notes_source=None,
                wall_budget_s=1, exit_after_turn=True, benchmark=True)
            with (patch("auriga.apps.gateway.server.Workbench", return_value=workbench),
                  patch("auriga.apps.gateway.server.wait_benchmark", AsyncMock(side_effect=wait)),
                  redirect_stdout(io.StringIO())):
                await serve(args)
            summary = json.loads((root / "summary.json").read_text())
            return summary, workbench, backend.hold_until_native_terminal

    async def test_policy_stop_holds_until_native_terminal_and_keeps_policy_reason(self):
        for reason, unknown, limit in (("harness_stop_before_continuation", True, False),
                                       (ACTOR_PROGRESS_REASON, False, False),
                                       ("model_request_limit", False, True)):
            with self.subTest(reason=reason):
                summary, workbench, hold = await self.run_serve(reason=reason, unknown=unknown, limit=limit)
                hold.assert_called_once()
                workbench.stop.assert_awaited_once_with(reason)
                self.assertEqual(summary["termination_reason"], reason)
                self.assertEqual(summary["termination_detail"], "policy_stopped_holding_until_native_terminal")
                self.assertEqual(summary["terminal_hold"]["status"], "completed")
                self.assertEqual(summary["terminal_hold"]["hold_rows"], 3)
                self.assertEqual(summary["native_episode"]["ended"], True)
                # An unknown receipt stays unknown; the case runner reads the official score.
                self.assertEqual(summary["status"], "unknown" if unknown else "completed")
                self.assertEqual(workbench.observer_evaluate.call_count, 0 if unknown else 1)

    async def test_late_terminal_callback_is_awaited_after_the_hold(self):
        summary, _, hold = await self.run_serve(reason=ACTOR_PROGRESS_REASON, late_callback=True)
        hold.assert_called_once()
        self.assertEqual(summary["native_episode"]["ended"], True)
        self.assertEqual(summary["status"], "completed")

    async def test_finished_turn_is_stopped_before_the_hold(self):
        summary, workbench, hold = await self.run_serve(reason=None, finished=True, turn_failed=False)
        workbench.stop.assert_awaited_once_with("policy_finished_before_native_terminal")
        hold.assert_called_once()
        self.assertEqual(summary["termination_detail"], "policy_stopped_holding_until_native_terminal")
        self.assertEqual(summary["status"], "completed")

    async def test_cap_or_abort_is_recorded_without_a_native_terminal(self):
        for status, detail in (("cap_reached", "_cap_reached"), ("idle_timeout", "_aborted")):
            with self.subTest(status=status):
                summary, _, _ = await self.run_serve(reason=ACTOR_PROGRESS_REASON, hold_status=status)
                self.assertEqual(summary["termination_detail"], "policy_stopped_holding_until_native_terminal" + detail)
                self.assertIsNone(summary["native_episode"])
                self.assertEqual(summary["termination_reason"], ACTOR_PROGRESS_REASON)

    async def test_shutdown_oom_or_failed_transport_never_hold(self):
        for options in (dict(signal=True), dict(holdable=False)):
            with self.subTest(**options):
                summary, _, hold = await self.run_serve(reason="harness_stop_before_continuation", unknown=True, **options)
                hold.assert_not_called()
                self.assertNotIn("termination_detail", summary)
                self.assertNotIn("terminal_hold", summary)

    async def test_infrastructure_stops_skip_the_hold_and_stay_unscored(self):
        for options, skipped, error in (
                (dict(reason=INACTIVITY_REASON), INACTIVITY_REASON, INACTIVITY_REASON),
                (dict(reason=None, finished=True), "codex_turn_failed", "codex_turn_failed: turn failed"),
                (dict(reason="harness_stop_before_continuation", oom=True), "robot_gpu_out_of_memory",
                 "robot_gpu_out_of_memory: fixture")):
            with self.subTest(skipped=skipped):
                summary, workbench, hold = await self.run_serve(**options)
                hold.assert_not_called()
                self.assertEqual(summary["terminal_hold"], {"status": "skipped", "skipped_reason": skipped})
                self.assertNotIn("termination_detail", summary)
                self.assertEqual(summary["infrastructure_error"], error)
                self.assertIsNone(summary["native_episode"])
                self.assertIsNone(summary["normalized_score"])
                if options.get("finished"):
                    # A failed turn is not stopped for a hold, as before the hold existed.
                    workbench.stop.assert_not_awaited()

    async def test_failed_turn_from_the_model_budget_still_holds(self):
        summary, workbench, hold = await self.run_serve(reason=None, finished=True, limit=True)
        hold.assert_called_once()
        workbench.stop.assert_awaited_once_with("policy_finished_before_native_terminal")
        self.assertEqual(summary["termination_detail"], "policy_stopped_holding_until_native_terminal")
        self.assertIsNone(summary["infrastructure_error"])
        self.assertEqual(summary["native_episode"]["ended"], True)

    async def test_native_terminal_episode_is_unchanged(self):
        with_robot, workbench, hold = await self.run_serve(reason="native_episode_ended", native_first=True)
        hold.assert_not_called()
        workbench.stop.assert_awaited_once_with("native_episode_ended")
        without_robot, _, _ = await self.run_serve(reason="native_episode_ended", native_first=True, robot=False)
        for summary in (with_robot, without_robot):
            for key in ("elapsed_wall_s", "finished_at"):
                summary.pop(key)
        self.assertEqual(json.dumps(with_robot, sort_keys=True), json.dumps(without_robot, sort_keys=True))
        self.assertNotIn("termination_detail", with_robot)
        self.assertEqual(with_robot["status"], "completed")


if __name__ == "__main__":
    unittest.main()
