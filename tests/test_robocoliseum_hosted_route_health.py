"""Hosted mode: model-route breaker, MODEL_SILENT, failed-launch sealing, native row timeouts (2026-11-22 live job).

CPU only, loopback only: the probe runs against a local HTTP stand-in, never a model provider or the platform.
The render test needs a Genie 3.6 checkout (AURIGA_GENIE36_ROOT).
"""
import asyncio
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import random
import sqlite3
import stat
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from auriga.apps.robocoliseum_hosted.agent import _run_until_drain_or_pause
from auriga.apps.robocoliseum_hosted.episode import Settings
from auriga.apps.robocoliseum_hosted.route_health import (PAUSE_EXIT_CODE, RouteHealth, episode_transport_report,
                                                          responses_probe)
from auriga.apps.robocoliseum_hosted.session import episode_model
from auriga.apps.robocoliseum_hosted.routing import TaskIndex
from auriga.apps.robocoliseum_hosted.session import SILENT_WINDOW, HostedBackend
from test_robocoliseum_hosted_mode import FAKE, g2_request, pack, unpack

ROOT = Path(__file__).resolve().parents[1]
GENIE = os.environ.get("AURIGA_GENIE36_ROOT")
KEY = "sk-test-not-a-real-key"


class _Provider(BaseHTTPRequestHandler):
    """A Responses stand-in: ``mode`` selects 503, 400, an SSE stream with output, or one that fails."""
    mode = "ok"
    seen = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body,
                                "user_agent": self.headers.get("User-Agent")})
        if self.mode in ("503", "400", "429"):
            self.send_response(int(self.mode))
            self.end_headers()
            self.wfile.write(b'{"error": {"message": "model unavailable"}}')
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        events = [{"type": "response.created"}]
        events.append({"type": "response.failed"} if self.mode == "failed" else {"type": "response.output_item.added"})
        for event in events:
            self.wfile.write(b"event: " + event["type"].encode() + b"\ndata: " + json.dumps(event).encode() + b"\n\n")
            self.wfile.flush()


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Provider)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        _Provider.seen = []

    def probe(self, mode):
        _Provider.mode = mode
        return responses_probe(self.base, KEY, "gpt-6.2-astra", "high", timeout_s=10.)

    def test_the_probe_uses_the_episode_model_and_effort_and_classifies_the_route(self):
        ok = self.probe("ok")
        self.assertEqual((ok["ok"], ok["http_status"], ok["event"]), (True, 200, "response.output_item.added"))
        sent = _Provider.seen[-1]
        self.assertEqual(sent["path"], "/v1/responses")
        self.assertEqual((sent["body"]["model"], sent["body"]["reasoning"], sent["body"]["stream"]),
                         ("gpt-6.2-astra", {"effort": "high"}, True))
        # MUZE answers urllib's default User-Agent (Python-urllib/3.x) with 403 (2026-11-23).
        self.assertFalse(sent["user_agent"].startswith("Python-urllib"))
        down = self.probe("503")  # the live failure: MUZE 503 for gpt-6.2-astra
        self.assertEqual((down["ok"], down["http_status"]), (False, 503))
        self.assertEqual(self.probe("failed")["ok"], False)
        self.assertIsNone(self.probe("400")["ok"])  # the probe's request shape refused: inconclusive
        for result in (ok, down):
            self.assertNotIn(KEY, json.dumps(result))

    def test_a_rate_limited_probe_is_inconclusive(self):
        # 429: the shared key is rate limited; the episodes retry that themselves, so it says nothing about the route.
        self.assertIsNone(self.probe("429")["ok"])

    def test_the_probe_ignores_environment_proxies_like_the_episode_model_proxy(self):
        dead = "http://127.0.0.1:9"  # nothing listens: a probe through this proxy would fail
        environ = {key: value for key, value in os.environ.items()
                   if key.lower() not in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")}
        environ.update(HTTP_PROXY=dead, http_proxy=dead, HTTPS_PROXY=dead, https_proxy=dead)
        with mock.patch.dict(os.environ, environ, clear=True):
            self.assertIs(self.probe("ok")["ok"], True)

    def test_an_unreachable_route_fails(self):
        self.server.shutdown()
        self.server.server_close()
        result = responses_probe(self.base, KEY, "m", "high", timeout_s=3.)
        self.assertIs(result["ok"], False)
        self.assertTrue(result["error"])


class Clock:
    def __init__(self):
        self.now = 1000.

    def __call__(self):
        return self.now


def scripted(results):
    results = list(results)
    return lambda: results.pop(0)


class BreakerTests(unittest.TestCase):
    def health(self, results, **kw):
        clock = Clock()
        kw.setdefault("failures", 2)
        health = RouteHealth(scripted(results), model="gpt-6.2-astra", effort="high", clock=clock, **kw)
        return health, clock

    def test_consecutive_failures_open_the_breaker_and_one_success_closes_it(self):
        fail, ok = {"ok": False, "http_status": 503}, {"ok": True, "http_status": 200}
        health, clock = self.health([fail, ok, fail, {"ok": None, "http_status": 400}, fail, ok])
        with self.assertLogs("auriga.robocoliseum_hosted", logging.WARNING) as logs:
            health.run_probe("startup")
            self.assertFalse(health.down)            # one failure is not an outage
            health.run_probe()
            self.assertFalse(health.down)
            health.run_probe()
            health.run_probe()                       # inconclusive: no change, no count
            self.assertEqual(health.consecutive_failures, 1)
            health.run_probe()
            self.assertTrue(health.down)
            clock.now += 120
            self.assertEqual(health.due(), 0.)       # down: probed every down_interval_s (60 s)
            health.run_probe()
            self.assertFalse(health.down)
        text = "\n".join(logs.output)
        self.assertIn("MODEL_ROUTE_DOWN", text)
        self.assertIn("MODEL_ROUTE_UP", text)
        record = health.record()
        self.assertEqual(record["probes"], {"total": 6, "ok": 2, "failed": 3, "inconclusive": 1})
        self.assertEqual([item["state"] for item in record["transitions"]], ["down", "up"])
        self.assertEqual(len(record["history"]), 6)
        self.assertEqual((record["model"], record["effort"]), ("gpt-6.2-astra", "high"))

    def test_an_episode_report_confirmed_by_one_failed_probe_opens_it_at_once(self):
        health, _ = self.health([{"ok": False, "http_status": 503}], failures=3)
        health.suspect("episode:model_transport_recovery_scheduled")
        self.assertTrue(health.wake.is_set())
        with self.assertLogs("auriga.robocoliseum_hosted", logging.ERROR):
            entry = health.run_probe("episode:model_transport_recovery_scheduled")
        self.assertTrue(health.down)
        self.assertEqual(entry["suspected"], "episode:model_transport_recovery_scheduled")

    def test_a_first_failure_brings_the_confirming_probe_forward(self):
        fail, ok = {"ok": False, "http_status": 503}, {"ok": True, "http_status": 200}
        health, clock = self.health([ok, fail, fail], interval_s=300., down_interval_s=60.)
        health.run_probe("startup")
        self.assertEqual(health.due(), 300.)
        with self.assertLogs("auriga.robocoliseum_hosted", logging.WARNING):
            health.run_probe()
        self.assertFalse(health.down)
        self.assertEqual(health.due(), 60.)          # not 300 s: the outage is confirmed a minute later
        clock.now += 60
        with self.assertLogs("auriga.robocoliseum_hosted", logging.ERROR):
            health.run_probe()
        self.assertTrue(health.down)

    def test_episode_reports_never_probe_more_often_than_the_down_interval(self):
        ok = {"ok": True, "http_status": 200}
        health, clock = self.health([ok, ok], interval_s=300., down_interval_s=60.)
        health.run_probe("startup")
        for _ in range(5):                           # model_request_retry etc. carry a new wall_time every tick
            health.suspect("episode:model_request_retry")
            clock.now += 15
            if health.due() <= 0:
                health.run_probe(health.pending)
        self.assertEqual(health.probes["total"], 2)  # the startup probe and one report probe at +60 s
        self.assertEqual(health.history[-1]["suspected"], "episode:model_request_retry")
        self.assertEqual(health.due(), 45.)          # the report after that probe waits for the down interval
        health.pending = None
        self.assertEqual(health.due(), 285.)         # no report waiting: back to the up interval

    def test_a_running_episode_that_completes_model_calls_overrules_failed_probes(self):
        fail = {"ok": False, "http_status": 503}
        health, clock = self.health([fail] * 4, failures=1, pause_after_s=900., episode_ok_window_s=600.)
        health.episode_served(age_s=30.)
        with self.assertLogs("auriga.robocoliseum_hosted", logging.WARNING) as logs:
            entry = health.run_probe("episode:model_call_failed")
        self.assertFalse(health.down)                # a probe false negative: no breaker, no pause
        self.assertEqual(entry["episode_ok_s_ago"], 30.)
        self.assertIn("breaker unchanged", "\n".join(logs.output))
        clock.now += 600                             # the episode's last success is now 630 s old
        with self.assertLogs("auriga.robocoliseum_hosted", logging.ERROR):
            health.run_probe()
        self.assertTrue(health.down)
        clock.now += 901
        self.assertTrue(health.pause_due())
        health.episode_served()                      # the episode answers again: up at once, no pause
        self.assertFalse(health.down)
        self.assertFalse(health.pause_due())
        record = health.record()
        self.assertEqual(record["transitions"][-1]["by"], "episode")
        self.assertEqual(record["policy"]["episode_ok_window_s"], 600.)

    def test_the_default_pause_waits_for_the_episode_transport_recovery_cap(self):
        settings = Settings(base_config=Path("."), native_root=Path("."), runs_root=Path("."))
        self.assertGreaterEqual(settings.route_down_pause_s, settings.transport_recovery_max_episode_delay_s)
        self.assertEqual(RouteHealth(lambda: {}, model="m", effort="high").pause_after_s,
                         settings.route_down_pause_s)

    def test_pause_only_after_the_threshold_and_only_when_enabled(self):
        fail = {"ok": False, "http_status": 503}
        health, clock = self.health([fail, fail], failures=1, pause_after_s=600.)
        with self.assertLogs("auriga.robocoliseum_hosted", logging.ERROR):
            health.run_probe()
        self.assertFalse(health.pause_due())
        clock.now += 599
        self.assertFalse(health.pause_due())
        clock.now += 2
        self.assertTrue(health.pause_due())
        health.pause_enabled = False
        self.assertFalse(health.pause_due())
        self.assertEqual(PAUSE_EXIT_CODE, 3)

    def test_the_agent_loop_returns_paused_when_asked_and_keeps_drain_otherwise(self):
        class Forever:
            cancelled = False

            async def run(self):
                try:
                    await asyncio.sleep(3600)
                except asyncio.CancelledError:
                    type(self).cancelled = True
                    raise

        class Drains:
            async def run(self):
                await asyncio.sleep(.05)

        pause = threading.Event()
        threading.Timer(.3, pause.set).start()
        self.assertEqual(asyncio.run(_run_until_drain_or_pause(Forever(), pause, poll_s=.05)), "paused")
        self.assertTrue(Forever.cancelled)
        self.assertIsNone(asyncio.run(_run_until_drain_or_pause(Drains(), threading.Event(), poll_s=.05)))


def write_model_requests(policy, value):
    policy.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(policy / "events.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS state (kind TEXT, id TEXT, body TEXT, PRIMARY KEY(kind,id))")
        db.execute("INSERT OR REPLACE INTO state VALUES ('runtime', 'model_requests', ?)", (json.dumps(value),))


class EpisodeReportTests(unittest.TestCase):
    def test_transport_trouble_is_read_from_the_episode_run_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = Path(tmp) / "policy"
            self.assertIsNone(episode_transport_report(policy))  # no store yet
            write_model_requests(policy, {"transport_blocked": False,
                                          "last_event": {"kind": "model_call_completed", "wall_time": 1.}})
            self.assertIsNone(episode_transport_report(policy))
            write_model_requests(policy, {"transport_blocked": False,
                                          "last_event": {"kind": "model_transport_recovery_scheduled",
                                                         "wall_time": 2.}})
            self.assertEqual(episode_transport_report(policy), (2., "model_transport_recovery_scheduled"))
            write_model_requests(policy, {"transport_blocked": True, "last_event": {"kind": "x", "wall_time": 3.}})
            self.assertEqual(episode_transport_report(policy), (3., "model_transport_blocked"))


class StubHealth:
    """route_down() reads ``down``; ``suspects`` collects the relay's reports."""

    def __init__(self, down):
        self.down, self.suspects = down, []
        self.wake = threading.Event()

    def suspect(self, reason):
        self.suspects.append(reason)


def chmod_open(root):
    """Give every sealed (mode 0) path under ``root`` back to its owner so the temporary tree can be removed."""
    root = Path(root)
    stack = [root]
    while stack:
        directory = stack.pop()
        os.chmod(directory, 0o700)
        for path in directory.iterdir():
            if path.is_symlink():
                continue
            os.chmod(path, 0o700)
            if path.is_dir():
                stack.append(path)


class SessionTests(unittest.TestCase):
    def backend(self, mode="act", renderer=None, **kw):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(chmod_open, tmp.name)
        self.runs = Path(tmp.name)
        command = (sys.executable, str(FAKE), "--port", "{port}", "--record", "{run_dir}/fake.json",
                   "--mode", mode, *kw.pop("fake_args", ()))
        settings = Settings(base_config=Path(tmp.name), native_root=Path(tmp.name), runs_root=self.runs,
                            slot="auriga_t", port=random.randint(20000, 40000), port_span=50,
                            answer_budget_s=kw.pop("answer_budget_s", 20.), min_answer_s=.2, hard_grace_s=1.,
                            startup_timeout_s=30., exit_grace_s=5., episode_command=command, **kw)
        from test_robocoliseum_hosted_mode import fake_renderer
        backend = HostedBackend(settings, tasks=TaskIndex(), renderer=renderer or fake_renderer)
        self.addCleanup(backend.close, 30)
        return backend

    def sessions(self):
        return sorted((self.runs / "auriga_t").iterdir())

    def record(self, directory):
        return json.loads((directory / "hosted-session.json").read_text())

    def wait_for(self, predicate, timeout=20):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(.05)
        self.fail("condition not reached")

    def test_no_episode_starts_while_the_route_is_down_and_one_starts_once_it_is_up(self):
        backend = self.backend("act", fake_args=("--steps", "3"))
        backend.route_health = StubHealth(down=True)
        with self.assertLogs("auriga.robocoliseum_hosted", logging.ERROR) as logs:
            for stamp in (1, 2, 3):
                result = unpack(backend("s", pack(g2_request(stamp))))["result"]
                self.assertIn("left_arm", result)          # the startup hold, never a terminal reply
                self.assertNotIn("agent2act", result)
        self.assertIn("MODEL_ROUTE_DOWN", "\n".join(logs.output))
        directory = self.sessions()[-1]
        self.assertEqual(backend._episodes, [])
        self.assertFalse((directory / "fake.json").exists())
        backend.route_health.down = False
        unpack(backend("s", pack(g2_request(4))))                 # launches; may still be a startup hold
        self.wait_for(lambda: backend._current.state == "linked")
        unpack(backend("s", pack(g2_request(5))))
        backend.on_session_close("s")
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None, 60)
        record = self.record(directory)
        self.assertEqual(record["counts"]["route_down_holds"], 3)
        self.assertGreaterEqual(record["counts"]["startup_holds"], 3)
        self.assertGreaterEqual(record["counts"]["forwarded"], 1)
        self.assertEqual(record["counts"]["episodes"], 1)
        self.assertEqual([event["kind"] for event in record["events"]][:2], ["route_down_wait", "route_up_launch"])
        self.assertTrue((directory / "fake.json").exists())

    def test_route_wait_holds_of_the_next_episode_never_carry_the_previous_episode_s_effector(self):
        backend = self.backend("act", fake_args=("--steps", "50"))
        backend.route_health = StubHealth(down=False)
        unpack(backend("s", pack(g2_request(1, episode_idx=0))))
        self.wait_for(lambda: backend._current.state == "linked")
        unpack(backend("s", pack(g2_request(2, episode_idx=0))))
        session = backend._current
        # The previous episode's last answer closed both grippers (a held object).
        session.last_episode_reply = {"result": {"left_effector": [[.77]], "right_effector": [[.66]]}}
        backend.route_health.down = True
        request = g2_request(3, episode_idx=1)      # the next episode of the session, on a reset robot
        with self.assertLogs("auriga.robocoliseum_hosted", logging.ERROR):
            result = unpack(backend("s", pack(request)))["result"]
        self.assertEqual(session.state, "route_wait")
        grippers = request["params"]["states"]["gripper_states"]
        self.assertEqual((result["left_effector"], result["right_effector"]),
                         ([[float(grippers[0])]], [[float(grippers[1])]]))
        self.assertNotIn([.77], result["left_effector"])
        directory = self.sessions()[-1]
        backend.on_session_close("s")
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None, 60)
        self.assertEqual(self.record(directory)["counts"]["route_down_holds"], 1)

    def test_model_silent_is_logged_when_most_recent_answers_are_keepalive_holds(self):
        backend = self.backend("stall", answer_budget_s=.3)
        backend.route_health = StubHealth(down=False)
        unpack(backend("s", pack(g2_request(1))))
        self.wait_for(lambda: backend._current.state == "linked")
        with self.assertLogs("auriga.robocoliseum_hosted", logging.WARNING) as logs:
            for stamp in range(2, 2 + SILENT_WINDOW + 3):
                unpack(backend("s", pack(g2_request(stamp))))
        self.assertEqual(sum("MODEL_SILENT" in line for line in logs.output), 1)  # once per silent stretch
        self.assertEqual(backend.route_health.suspects, ["model_silent"])
        directory = self.sessions()[-1]
        backend.on_session_close("s")
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None, 60)
        self.assertEqual(self.record(directory)["counts"]["model_silent_warnings"], 1)

    def test_a_failed_launch_is_sealed_so_the_next_launch_of_the_session_passes_the_host_guard(self):
        # Regression (2026-11-22 live job): a failed launch left its files open, every later launch's host guard
        # refused them, and the refused paths grew 7 -> 25. The renderer stands in for render_config: it writes the
        # episode's files and refuses while an earlier episode's file in this session is still readable.
        calls = []

        def renderer(settings, embodiment, runtime, task, session_dir, port):
            session = backend._current
            readable = [path for path in Path(session.directory).rglob("*")
                        if path.is_file() and not path.name.startswith(("hosted-session", ".hosted-session"))
                        and Path(session_dir) not in path.parents and os.access(path, os.R_OK)]
            calls.append(len(readable))
            if readable:
                raise ValueError(f"submission_host_guard_refused:{len(readable)}")
            (Path(session_dir) / "private").mkdir(exist_ok=True)
            (Path(session_dir) / "private" / "provider.toml").write_text("x\n")
            if len(calls) == 1:
                raise RuntimeError("first launch fails after writing its files")
            return {"fake": True}, {"embodiment": embodiment, "runtime": runtime, "task": task, "port": port}

        backend = self.backend("act", renderer=renderer, fake_args=("--steps", "2"), host_file_guard=True)
        unpack(backend("s", pack(g2_request(1, episode_idx=0))))
        self.wait_for(lambda: backend._current.state == "degraded")
        directory = self.sessions()[-1]
        first = self.record(directory)["episodes"][0]
        self.assertIn("RuntimeError", first["launch"]["error"])
        self.assertEqual(first["sealed"], {"paths": ["private"]})
        self.assertEqual(stat.S_IMODE((directory / "private").stat().st_mode), 0)
        # The next episode of the same session (a new episode key) launches and passes the guard.
        unpack(backend("s", pack(g2_request(2, episode_idx=1))))
        self.wait_for(lambda: backend._current.state == "linked")
        unpack(backend("s", pack(g2_request(3, episode_idx=1))))
        backend.on_session_close("s")
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None, 60)
        record = self.record(directory)
        self.assertEqual(calls, [0, 0])
        second = record["episodes"][1]
        self.assertNotIn("error", second["launch"])
        self.assertEqual(second["sealed"], {"paths": ["episode-002"]})
        self.assertEqual(record["episodes"][0]["sealed"], {"paths": ["private"]})  # sealed once, not again
        self.assertEqual(record["counts"]["episodes"], 2)


class RouteMonitorTests(unittest.TestCase):
    """start_route_monitor end to end: the episode config's model on the episodes' route, the episode's run state."""

    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Provider)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        _Provider.seen, _Provider.mode = [], "ok"
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        environ = {"AURIGA_TEST_ROUTE_URL": f"http://127.0.0.1:{self.server.server_address[1]}/v1",
                   "AURIGA_TEST_ROUTE_KEY": KEY}
        patcher = mock.patch.dict(os.environ, environ)
        patcher.start()
        self.addCleanup(patcher.stop)

    def backend(self, **kw):
        settings = Settings(base_config=ROOT / "configs/robocoliseum-submission-s2.json", native_root=self.tmp,
                            runs_root=self.tmp / "runs", endpoint_env="AURIGA_TEST_ROUTE_URL",
                            api_key_env="AURIGA_TEST_ROUTE_KEY", **kw)
        backend = HostedBackend(settings, tasks=TaskIndex())
        self.addCleanup(backend.close, 5)
        return backend

    def wait_for(self, predicate, timeout=20):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(.05)
        self.fail("condition not reached")

    def test_the_monitor_probes_the_episode_config_model_and_effort_on_the_episode_route(self):
        backend = self.backend()
        self.assertEqual(episode_model(backend.settings), ("gpt-6.2-astra", "high"))
        updates = []
        backend.on_route_update = lambda: updates.append(backend.route_health.record())
        health = backend.start_route_monitor(tick_s=.1)
        self.wait_for(lambda: updates)
        sent = _Provider.seen[0]
        self.assertEqual(sent["path"], "/v1/responses")
        self.assertEqual(sent["auth"], "Bearer " + KEY)
        self.assertEqual((sent["body"]["model"], sent["body"]["reasoning"]), ("gpt-6.2-astra", {"effort": "high"}))
        self.assertEqual(updates[0]["history"][0]["reason"], "startup")
        self.assertEqual((health.model, health.effort, backend.route_probe), ("gpt-6.2-astra", "high", {"enabled": True}))
        self.assertNotIn(KEY, json.dumps(updates))

    def test_an_episode_report_opens_the_breaker_and_the_episode_s_own_success_closes_it(self):
        backend = self.backend(route_probe_failures=3, route_probe_down_interval_s=.3, route_down_pause_s=3600.)
        policy = self.tmp / "episode" / "policy"
        backend._current = type("S", (), {"episode": type("E", (), {"session_dir": self.tmp / "episode"})()})()
        self.addCleanup(setattr, backend, "_current", None)  # a stand-in, never finalized
        write_model_requests(policy, {"completed_calls": 4, "transport_blocked": False,
                                      "last_event": {"kind": "model_request_retry", "wall_time": time.time()}})
        _Provider.mode = "503"
        with self.assertLogs("auriga.robocoliseum_hosted", logging.WARNING) as logs:
            health = backend.start_route_monitor(tick_s=.1)
            self.wait_for(lambda: health.down)    # one failed probe after the episode's report (failures=3)
            self.assertEqual(health.transitions[0]["suspected"], "episode:model_request_retry")
            # The running episode completes a model call (the probe still fails): the breaker closes.
            write_model_requests(policy, {"completed_calls": 5, "transport_blocked": False,
                                          "last_event": {"kind": "model_call_started", "wall_time": time.time()}})
            self.wait_for(lambda: not health.down)
            self.assertFalse(backend.pause_requested.is_set())
        self.assertIn("MODEL_ROUTE_UP", "\n".join(logs.output))
        self.assertEqual(health.transitions[-1]["by"], "episode")
        self.assertLess(health.record()["episode_ok_s_ago"], 10.)

    def test_a_route_down_with_no_episode_success_pauses_the_agent(self):
        backend = self.backend(route_probe_failures=1, route_probe_down_interval_s=.2, route_down_pause_s=.5)
        _Provider.mode = "503"
        with self.assertLogs("auriga.robocoliseum_hosted", logging.ERROR) as logs:
            backend.start_route_monitor(tick_s=.1)
            self.assertTrue(backend.pause_requested.wait(10))
        self.assertIn("pausing this agent", "\n".join(logs.output))


class NativeRowTimeoutTests(unittest.TestCase):
    """Newton (~1.27 s/row online) and MuJoCo (~0.6 s/row) chunks get a row-scaled action timeout."""

    def rc(self, profile):
        from auriga.core.config import Config
        base_path = ROOT / "configs/robocoliseum-submission-s2.json"
        document = json.loads(base_path.read_text())
        profiles = json.loads((ROOT / "configs/robocoliseum-submission-s2-profiles.json").read_text())["profiles"]
        document["robocoliseum"] = {**document["robocoliseum"], **profiles[profile]["robocoliseum"]}
        return Config.from_dict(document, base=base_path.parent).robocoliseum

    def test_a_93_row_newton_chunk_at_1_3_s_per_row_does_not_time_out(self):
        from auriga.runtime.actions.robocoliseum import _rows_timeout
        rc = self.rc("g2_crsb_wuji_newton")
        self.assertEqual(rc.default_timeout_policy, "rows")
        timeout = _rows_timeout(rc, 93)
        self.assertGreater(timeout, 93 * 1.3 + 5.)   # wall time at the online rate plus the acknowledgement grace
        self.assertLessEqual(timeout, 300.)
        self.assertEqual(_rows_timeout(rc, 10), 60.)  # short chunks keep the 60 s floor
        self.assertEqual(_rows_timeout(rc, 1000), 300.)

    def test_a_defaulted_robot_action_preview_gets_the_newton_row_timeout(self):
        # The robot_action path: preview rows (left_arm values + settle) -> estimated_wall_s -> defaulted timeout_s,
        # with the Newton profile's timeout_s_per_row. The row count comes from the planned left_arm values, which
        # every embodiment's command carries.
        import test_robocoliseum_integration as integration
        helper = integration.DeadlinePolicyIntegrationTests("test_rows_timeout_policy_preview_and_program_default")
        rc = self.rc("g2_crsb_wuji_newton")
        harness = helper.harness(default_timeout_policy=rc.default_timeout_policy,
                                 timeout_s_per_row=rc.timeout_s_per_row)
        self.addCleanup(helper.doCleanups)
        plan = helper.preview(harness, rows=93, identifier="newton-93")
        self.assertEqual(plan["preview"]["estimated_wall_s"], 186.)
        self.assertEqual(helper.stored(harness, plan)["timeout_s"], 186.)
        explicit = helper.preview(harness, rows=93, identifier="newton-explicit", timeout_s=40)
        self.assertEqual(helper.stored(harness, explicit)["timeout_s"], 40)

    def test_mujoco_chunks_scale_too_and_isaac_profiles_keep_the_fixed_default(self):
        from auriga.runtime.actions.robocoliseum import _rows_timeout
        rc = self.rc("g2_crsb_wuji_mujoco")
        self.assertEqual(rc.default_timeout_policy, "rows")
        self.assertGreater(_rows_timeout(rc, 200), 200 * .6 * 1.5)
        for profile in ("g2_omnipicker", "g2_crsb_90d", "g2_crsb_wuji", "g2_crsb_wuji_libuipc"):
            self.assertEqual(self.rc(profile).default_timeout_policy, "fixed", profile)


@unittest.skipUnless(GENIE, "needs AURIGA_GENIE36_ROOT (Genie 3.6 checkout)")
class HostedRenderTests(unittest.TestCase):
    def test_hosted_newton_episodes_render_row_timeouts_and_a_bounded_transport_recovery(self):
        from auriga.apps.robocoliseum_hosted.episode import render_config
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(base_config=ROOT / "configs/robocoliseum-submission-s2.json",
                                profiles=ROOT / "configs/robocoliseum-submission-s2-profiles.json",
                                native_root=Path(GENIE), runs_root=Path(tmp), allow_unsandboxed_actor=True)
            config, record = render_config(settings, "g2_crsb_wuji_newton", "newton",
                                           "g2crsbwuji_dexmanip_wok_flip", Path(tmp), 47999)
            self.assertEqual((config["robocoliseum"]["default_timeout_policy"],
                              config["robocoliseum"]["timeout_s_per_row"]), ("rows", 2.0))
            self.assertEqual(config["model"]["transport_recovery"]["max_episode_delay_s"], 900.)
            self.assertEqual(record["model"], {"name": "gpt-6.2-astra", "effort": "high",
                                               "transport_recovery_max_episode_delay_s": 900.})
            config, _ = render_config(replace(settings, transport_recovery_max_episode_delay_s=None),
                                      "g2_crsb_wuji_newton", "newton", "g2crsbwuji_dexmanip_wok_flip", Path(tmp),
                                      47999)
            self.assertEqual(config["model"]["transport_recovery"]["max_episode_delay_s"], 3600.)


if __name__ == "__main__":
    unittest.main()
