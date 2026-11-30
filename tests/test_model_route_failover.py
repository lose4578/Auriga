"""In-episode model-route failover (model.route_failover, iteration 2, F1) and the hosted flags around it.

Fault injection: a primary upstream that answers HTTP 503 / 429 or drops the stream, an alternate that serves. The
logical call completes on the alternate inside the same call, every switch is a model_route_switched event, the
alternate gets its own key, and through the hosted relay no frame needs a keepalive hold.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import random
import socket
import sys
import tempfile
import threading
import time
import unittest
from urllib.request import Request, urlopen

from auriga.core.config import Config, ConfigError
from auriga.cortex.session.model_proxy import ModelRequestProxy
from auriga.apps.robocoliseum_hosted.episode import Settings
from auriga.apps.robocoliseum_hosted.route_health import RouteHealth
from auriga.apps.robocoliseum_hosted.routing import TaskIndex
from auriga.apps.robocoliseum_hosted.session import HostedBackend


class Upstream:
    """A fake Responses upstream: ``mode`` 'ok', '503', '429' or 'drop' (close before any response byte)."""

    def __init__(self, mode="ok"):
        self.mode, self.requests = mode, []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                owner.requests.append(dict(body=body, authorization=self.headers.get("Authorization")))
                if owner.mode == "drop":
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                if owner.mode in ("503", "429"):
                    payload = json.dumps({"error": {"message": "unavailable", "type": "server_error"}}).encode()
                    self.send_response(int(owner.mode))
                    self.send_header("Content-Type", "application/json")
                    if owner.mode == "429":
                        self.send_header("Retry-After", "60")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                events = [dict(type="response.created"), dict(type="response.completed", response=dict(
                    id="r", model="fixture", status="completed",
                    output=[dict(type="message", content=[dict(type="output_text", text="ok")])],
                    usage=dict(input_tokens=1, output_tokens=1)))]
                payload = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def call(proxy, number=1):
    body = json.dumps(dict(model="fixture", input=[], n=number)).encode()
    with urlopen(Request(proxy.base_url + "/responses", data=body, headers={"Content-Type": "application/json"}),
                 timeout=60) as response:
        return response.read()


class ProxyFailoverTests(unittest.TestCase):
    def upstreams(self, primary_mode):
        primary, alternate = Upstream(primary_mode), Upstream("ok")
        self.addCleanup(primary.close)
        self.addCleanup(alternate.close)
        return primary, alternate

    def proxy(self, primary, alternate, **overrides):
        config = dict(dict(routes=[dict(name="alternate", url=alternate.url, headers={"Authorization": "Bearer alt-key"})],
                           failures=2, primary_name="primary", probe_interval_s=3600., retry_delay_cap_s=.2), **overrides)
        proxy = ModelRequestProxy(primary.url, upstream_auth_headers={"Authorization": "Bearer primary-key"},
                                  max_retries=12, route_failover=config).start()
        self.addCleanup(proxy.close)
        return proxy

    def events(self, proxy, kind):
        return [event for event in proxy.events if event["kind"] == kind]

    def check_switch(self, mode):
        primary, alternate = self.upstreams(mode)
        proxy = self.proxy(primary, alternate)
        started = time.monotonic()
        self.assertIn(b"response.completed", call(proxy))
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 10.)  # far below the 85 s keepalive and the 120 s reply limit
        # 503/429: two consecutive failures; a dropped stream gets no same-route retry, so it switches at once.
        self.assertEqual(len(primary.requests), 1 if mode == "drop" else 2)
        self.assertEqual(len(alternate.requests), 1)
        self.assertEqual(primary.requests[0]["body"], alternate.requests[0]["body"])
        self.assertEqual(alternate.requests[0]["authorization"], "Bearer alt-key")
        self.assertEqual({item["authorization"] for item in primary.requests}, {"Bearer primary-key"})
        switched = self.events(proxy, "model_route_switched")
        self.assertEqual(len(switched), 1)
        self.assertEqual((switched[0]["from_route"], switched[0]["to_route"], switched[0]["reason"]),
                         ("primary", "alternate", "consecutive_failures"))
        self.assertEqual(switched[0]["logical_call_index"], 1)  # inside the same logical call
        self.assertNotIn("alt-key", json.dumps(proxy.events))
        self.assertNotIn(alternate.url, json.dumps(proxy.events))
        self.assertEqual([event.get("route") for event in self.events(proxy, "model_request_started")],
                         ["primary"] * len(primary.requests) + ["alternate"])
        self.assertEqual(proxy.request_count, 1)
        # The next call stays on the alternate.
        call(proxy, 2)
        self.assertEqual(len(alternate.requests), 2)
        self.assertEqual(len(primary.requests), 1 if mode == "drop" else 2)
        return proxy, switched[0]

    def test_503_switches_inside_the_call(self):
        _, switched = self.check_switch("503")
        self.assertEqual(switched["http_status"], 503)

    def test_sustained_429_counts_as_down_and_retry_after_is_capped(self):
        proxy, switched = self.check_switch("429")
        self.assertEqual(switched["http_status"], 429)
        retries = self.events(proxy, "model_request_retry")
        self.assertTrue(retries and all(item["delay_s"] <= .2 for item in retries))

    def test_dropped_stream_switches(self):
        self.check_switch("drop")

    def test_primary_probe_switches_back(self):
        primary, alternate = self.upstreams("503")
        probes = []

        def probe(url, headers):
            probes.append((url, headers.get("Authorization")))
            return {"ok": True}
        proxy = self.proxy(primary, alternate, probe=probe, probe_interval_s=.3)
        call(proxy)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and len(self.events(proxy, "model_route_switched")) < 2:
            time.sleep(.05)
        back = self.events(proxy, "model_route_switched")[-1]
        self.assertEqual((back["to_route"], back["reason"]), ("primary", "primary_probe_ok"))
        self.assertEqual(probes[0], (primary.url, "Bearer primary-key"))
        primary.mode = "ok"
        call(proxy, 2)
        self.assertEqual(len(primary.requests), 3)

    def test_start_route_and_a_request_shape_error_never_switches(self):
        primary, alternate = self.upstreams("ok")
        proxy = self.proxy(primary, alternate, start=1)
        call(proxy)
        self.assertEqual((len(primary.requests), len(alternate.requests)), (0, 1))
        self.assertEqual(self.events(proxy, "model_route_switched")[0]["reason"], "start_route")
        from auriga.cortex.session.model_proxy import RouteFailover
        state = dict(cancel=threading.Event(), failure_evidence=dict(http_status=400))
        failure = type("Failure", (), {"status": 400})()
        self.assertFalse(RouteFailover.route_failure(state, failure))

    def test_an_alternate_failing_after_a_start_on_it_never_sends_to_the_down_primary(self):
        primary, alternate = self.upstreams("ok")
        alternate.mode = "503"
        proxy = self.proxy(primary, alternate, start=1)
        body = json.dumps(dict(model="fixture", input=[])).encode()
        from urllib.error import HTTPError
        with self.assertRaises(HTTPError):
            urlopen(Request(proxy.base_url + "/responses", data=body, headers={"Content-Type": "application/json"}),
                    timeout=60).read()
        self.assertEqual(len(primary.requests), 0)
        self.assertGreater(len(alternate.requests), 2)
        self.assertEqual([event["reason"] for event in self.events(proxy, "model_route_switched")], ["start_route"])
        self.assertEqual(len(self.events(proxy, "model_route_switch_skipped")), 1)
        self.assertEqual({event["route"] for event in self.events(proxy, "model_request_retry")}, {"alternate"})

    def test_off_sends_only_to_the_configured_upstream(self):
        primary, alternate = self.upstreams("ok")
        proxy = ModelRequestProxy(primary.url, max_retries=0).start()
        self.addCleanup(proxy.close)
        call(proxy)
        self.assertIsNone(proxy.failover)
        self.assertEqual((len(primary.requests), len(alternate.requests)), (1, 0))
        self.assertNotIn("route", self.events(proxy, "model_request_started")[0])


class RouteChoiceTests(unittest.TestCase):
    """RouteFailover alone (no HTTP): only routes not known down are chosen; a failure counts against the route
    its attempt went to."""

    def failover(self, names=("alt",), **config):
        from types import SimpleNamespace
        from auriga.cortex.session.model_proxy import RouteFailover
        self.recorded = []
        proxy = SimpleNamespace(upstream_url="http://127.0.0.1:1/v1", _upstream_auth_headers={"Authorization": "Bearer P"},
                                _record=lambda kind, **fields: self.recorded.append(dict(kind=kind, **fields)))
        routes = [dict(name=name, url=f"http://127.0.0.1:{2 + index}/v1", headers={"Authorization": "Bearer " + name})
                  for index, name in enumerate(names)]
        value = RouteFailover(proxy, dict(dict(routes=routes, failures=2, primary_name="primary", probe_interval_s=3600.,
                                               probe=lambda url, headers: {"ok": False}), **config))
        self.addCleanup(value.stop)
        return value

    @staticmethod
    def attempt(failover):
        state = dict(cancel=threading.Event(), identity={}, failure_evidence={"http_status": 503})
        state["route_index"] = failover.current({})[3]
        return state

    FAIL = type("Failure", (), {"status": 503})()

    def switched(self):
        return [(item["from_route"], item["to_route"], item["reason"]) for item in self.recorded
                if item["kind"] == "model_route_switched"]

    def test_start_on_the_alternate_never_returns_to_the_down_primary(self):
        failover = self.failover(start=1)
        results = [failover.failed(self.attempt(failover), self.FAIL) for _ in range(6)]
        self.assertEqual(results, [False] * 6)
        self.assertEqual(failover.name, "alt")
        self.assertEqual(self.switched(), [("primary", "alt", "start_route")])
        skipped = [item for item in self.recorded if item["kind"] == "model_route_switch_skipped"]
        self.assertEqual(len(skipped), 1)  # once per all-down spell
        self.assertEqual(skipped[0]["reason"], "all_routes_down")
        self.assertEqual(failover.record()["down"], ["primary", "alt"])

    def test_two_routes_do_not_ping_pong(self):
        failover = self.failover()
        self.assertFalse(failover.failed(self.attempt(failover), self.FAIL))
        self.assertTrue(failover.failed(self.attempt(failover), self.FAIL))   # primary -> alt
        self.assertFalse(failover.failed(self.attempt(failover), self.FAIL))
        self.assertFalse(failover.failed(self.attempt(failover), self.FAIL))  # alt down too: stays
        self.assertEqual(self.switched(), [("primary", "alt", "consecutive_failures")])
        self.assertEqual(failover.name, "alt")
        # A served attempt on the current route clears its down mark and the count.
        state = self.attempt(failover)
        failover.succeeded(state)
        self.assertEqual(failover.record()["down"], ["primary"])
        self.assertEqual(failover.record()["served"], {"primary": 0, "alt": 1})

    def test_three_routes_skip_the_down_one(self):
        failover = self.failover(names=("alt1", "alt2"))
        for _ in range(2):
            failover.failed(self.attempt(failover), self.FAIL)
        for _ in range(2):
            failover.failed(self.attempt(failover), self.FAIL)
        self.assertEqual(self.switched(), [("primary", "alt1", "consecutive_failures"),
                                           ("alt1", "alt2", "consecutive_failures")])

    def test_a_stale_failure_resends_on_the_current_route_and_counts_nothing(self):
        failover = self.failover(failures=1)
        early = self.attempt(failover)          # sent to the primary
        late = self.attempt(failover)           # sent to the primary too (a concurrent call)
        self.assertTrue(failover.failed(early, self.FAIL))   # primary -> alt
        self.assertTrue(failover.failed(late, self.FAIL))    # stale: resend at once, no switch
        self.assertEqual(self.switched(), [("primary", "alt", "consecutive_failures")])
        self.assertEqual((failover.name, failover.record()["consecutive_failures"]), ("alt", 0))

    def test_current_returns_one_routes_url_headers_and_index(self):
        failover = self.failover(start=1)
        url, headers, name, index = failover.current({"Authorization": "Bearer client", "X": "1"})
        self.assertEqual((url, headers, name, index),
                         ("http://127.0.0.1:2/v1", {"X": "1", "Authorization": "Bearer alt"}, "alt", 1))

    def test_probes_bring_a_down_route_back(self):
        probes = []

        def probe(url, headers):
            probes.append(url)
            return {"ok": url.endswith(":2/v1")}  # the alternate serves again, the primary not
        failover = self.failover(start=1, probe=probe, probe_interval_s=.05)
        for _ in range(2):
            failover.failed(self.attempt(failover), self.FAIL)
        self.assertEqual(failover.record()["down"], ["primary", "alt"])
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and "alt" in failover.record()["down"]:
            time.sleep(.02)
        self.assertEqual(failover.record()["down"], ["primary"])
        self.assertEqual(failover.name, "alt")


class ConfigTests(unittest.TestCase):
    def test_default_off_and_validation(self):
        settings = Config().model.route_failover
        self.assertEqual(settings.routes, ())
        config = Config.from_dict({"model": {"route_failover": {"routes": ["micu:MICU_API_BASE_URL:MICU_GPT_API_KEY"],
                                                                "primary": "muze"}}})
        self.assertEqual(config.model.route_failover.parsed(),
                         [dict(name="micu", endpoint_env="MICU_API_BASE_URL", api_key_env="MICU_GPT_API_KEY")])
        for routes, primary in ((["micu:only-two"], "muze"), (["muze:A:B"], "muze"), (["a b:A:B"], "muze")):
            with self.assertRaises(ConfigError):
                Config.from_dict({"model": {"route_failover": {"routes": routes, "primary": primary}}})
        with self.assertRaises(ConfigError):
            Config.from_dict({"model": {"route_failover": {"routes": ["micu:A:B"], "start_route": 2}}})

    def test_codex_reads_the_alternates_from_the_environment(self):
        from unittest import mock
        from auriga.cortex.session.codex import _route_failover
        model = Config.from_dict({"model": {"route_failover": {"routes": ["micu:F_BASE:F_API_KEY"],
                                                               "primary": "muze", "start_route": 1}}}).model
        with mock.patch.dict("os.environ", {"F_BASE": "http://127.0.0.1:9/v1/", "F_API_KEY": "k"}):
            value = _route_failover(model, "gpt-x", "high")
        self.assertEqual(value["routes"], [dict(name="micu", url="http://127.0.0.1:9/v1",
                                                headers={"Authorization": "Bearer k"})])
        self.assertEqual((value["primary_name"], value["start"], value["failures"]), ("muze", 1, 2))
        with mock.patch.dict("os.environ", {"F_BASE": "http://127.0.0.1:9/v1"}, clear=True):
            with self.assertRaisesRegex(ValueError, "route_failover_api_key_missing:micu"):
                _route_failover(model, "gpt-x", "high")


class BreakerTests(unittest.TestCase):
    def test_429_stays_inconclusive_by_default(self):
        health = RouteHealth(lambda: {"ok": None, "http_status": 429}, model="m", effort="high")
        for _ in range(5):
            health.run_probe()
        self.assertFalse(health.down)

    def test_sustained_429_opens_the_breaker_with_the_flag(self):
        health = RouteHealth(lambda: {"ok": None, "http_status": 429}, model="m", effort="high",
                             failures=2, rate_limit_failures=2)
        health.run_probe()
        self.assertFalse(health.down)
        entry = health.run_probe()
        self.assertEqual(entry["error"], "sustained_rate_limit")
        self.assertFalse(health.down)  # one failed probe; the breaker needs `failures` of them
        health.run_probe()
        self.assertTrue(health.down)
        self.assertEqual(health.record()["policy"]["rate_limit_failures"], 2)

    def test_a_served_probe_resets_the_429_count(self):
        results = iter([{"ok": None, "http_status": 429}, {"ok": True, "http_status": 200},
                        {"ok": None, "http_status": 429}])
        health = RouteHealth(lambda: next(results), model="m", effort="high", rate_limit_failures=2)
        for _ in range(3):
            health.run_probe()
        self.assertEqual(health.consecutive_failures, 0)


FAKE = Path(__file__).with_name("robocoliseum_hosted_fake_episode.py")


def fake_renderer(settings, embodiment, runtime, task, session_dir, port):
    return {"fake": True}, {"embodiment": embodiment, "runtime": runtime, "task": task, "port": port,
                            "failover_start_route": settings.failover_start_route}


class HostedFaultInjectionTests(unittest.TestCase):
    """The hosted relay in front of a fake episode whose model calls go through the real proxy."""

    def backend(self, upstreams, **kw):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name)
        command = (sys.executable, str(FAKE), "--port", "{port}", "--record", "{run_dir}/fake.json",
                   "--mode", "model", "--steps", "4", "--upstreams", upstreams)
        settings = Settings(base_config=Path(tmp.name), native_root=Path(tmp.name), runs_root=self.runs,
                            slot="auriga_t", port=random.randint(20000, 40000), port_span=50,
                            answer_budget_s=20., min_answer_s=.2, hard_grace_s=1., startup_timeout_s=30.,
                            exit_grace_s=5., episode_command=command, **kw)
        backend = HostedBackend(settings, tasks=TaskIndex(), renderer=fake_renderer)
        self.addCleanup(backend.close, 30)
        return backend

    def test_a_failing_primary_mid_episode_switches_without_keepalive_holds(self):
        import msgpack
        from test_robocoliseum_hosted_mode import g2_request
        primary, alternate = Upstream("ok"), Upstream("ok")
        self.addCleanup(primary.close)
        self.addCleanup(alternate.close)
        backend = self.backend(f"{primary.url},{alternate.url}", failover_routes=("alternate:A_BASE:A_API_KEY",))
        pack = lambda value: msgpack.packb(value, use_bin_type=True)  # noqa: E731
        backend("s", pack(g2_request(1)))  # may be a startup hold
        directory = sorted((self.runs / "auriga_t").iterdir())[-1]
        record = lambda: json.loads((directory / "hosted-session.json").read_text())  # noqa: E731
        deadline = time.monotonic() + 30
        while (record().get("launch") or {}).get("seconds") is None and time.monotonic() < deadline:
            time.sleep(.05)
        answers = []
        for stamp in (2, 3, 4):
            if stamp == 3:
                primary.mode = "503"  # the primary fails mid-episode
            started = time.monotonic()
            backend("s", pack(g2_request(stamp)))
            answers.append(time.monotonic() - started)
        backend("s", pack(g2_request(9, done=True)))
        backend.on_session_close("s")
        deadline = time.monotonic() + 30
        while record()["closed_at"] is None and time.monotonic() < deadline:
            time.sleep(.05)
        fake = json.loads((directory / "fake.json").read_text())
        counts = record()["counts"]
        # Frames 1-4 are each answered by an actor row after one model call (frame 1 may be a startup hold);
        # the primary fails from frame 3 on and the episode switches inside that call.
        self.assertGreaterEqual(fake["steps_done"], 3)
        self.assertEqual(counts["keepalive_requests"], 0)
        self.assertEqual(counts["relay_holds"], 0)
        self.assertEqual(fake["hosted_keepalive_requests"], 0)
        self.assertLess(max(answers), 15.)
        switched = [event for event in fake["model_events"] if event["kind"] == "model_route_switched"]
        self.assertEqual([(event["from_route"], event["to_route"]) for event in switched], [("primary", "alternate")])
        self.assertEqual(switched[0]["http_status"], 503)
        self.assertEqual(len(alternate.requests), fake["steps_done"] - 2)  # the calls from frame 3 on

    def test_with_failover_a_down_breaker_launches_only_on_a_served_alternate(self):
        backend = self.backend("http://127.0.0.1:9/v1,http://127.0.0.1:9/v1",
                               failover_routes=("alt1:A_BASE:A_API_KEY", "alt2:B_BASE:B_API_KEY"))
        self.assertEqual(backend.failover_start(), 0)  # breaker up: the episodes' own route
        backend.route_health = RouteHealth(lambda: {"ok": False}, model="m", effort="high", failures=1,
                                           pause_after_s=0.)
        backend.route_health.run_probe()
        self.assertTrue(backend.route_down())
        # No alternate probed yet, then every alternate down: launches wait and the pause applies as without failover.
        self.assertTrue(backend.launch_blocked())
        self.assertIsNone(backend.failover_start())
        results = {"alt1": {"ok": False, "http_status": 503}, "alt2": {"ok": None, "http_status": 429}}
        backend.probe_alternates(probe=lambda label, endpoint_env, key_env: results[label])
        self.assertTrue(backend.launch_blocked())
        self.assertTrue(backend.route_health.pause_due())
        self.assertTrue(backend.route_health.pause_enabled)
        # The second alternate serves: launches start on it (index 2 into own route + alternates).
        results["alt2"] = {"ok": True, "http_status": 200}
        backend.probe_alternates(probe=lambda label, endpoint_env, key_env: results[label])
        self.assertFalse(backend.launch_blocked())
        self.assertEqual(backend.failover_start(), 2)
        self.assertEqual(backend.alternates["alt2"]["ok"], True)
        no_failover = self.backend("x,y")
        no_failover.route_health = backend.route_health
        self.assertTrue(no_failover.launch_blocked())
        self.assertIsNone(no_failover.failover_start())

    def test_breaker_counts_only_what_the_episodes_own_route_served(self):
        from auriga.apps.robocoliseum_hosted.route_health import episode_success_mark, episode_transport_report
        failover = lambda served, route="alt": dict(primary="muze", route=route, switches=1,  # noqa: E731
                                                    served=dict(muze=served, alt=7))
        on_alt = dict(completed_calls=9, route_failover=failover(2),
                      last_event=dict(kind="model_call_completed", wall_time=100., route="alt"))
        self.assertEqual(episode_success_mark(on_alt), (2, None))
        on_primary = dict(completed_calls=10, route_failover=failover(3, "muze"),
                          last_event=dict(kind="model_call_completed", wall_time=101., route="muze"))
        self.assertEqual(episode_success_mark(on_primary), (3, 101.))
        trouble_alt = dict(route_failover=failover(2), last_event=dict(kind="model_request_retry", wall_time=5.,
                                                                       route="alt"))
        self.assertIsNone(episode_transport_report(None, trouble_alt))
        trouble_primary = dict(route_failover=failover(2), last_event=dict(kind="model_request_retry", wall_time=6.,
                                                                           route="muze"))
        self.assertEqual(episode_transport_report(None, trouble_primary), (6., "model_request_retry"))
        # Without failover the marks are unchanged.
        plain = dict(completed_calls=4, last_event=dict(kind="model_call_completed", wall_time=7.))
        self.assertEqual(episode_success_mark(plain), (4, 7.))

    def test_monitor_reports_alternate_successes_not_as_route_up(self):
        from unittest import mock
        backend = self.backend("x,y", failover_routes=("alt:A_BASE:A_API_KEY",))
        backend.route_health = RouteHealth(lambda: {"ok": False}, model="m", effort="high", failures=1)
        backend.route_health.run_probe()
        session = type("S", (), {})()
        session.episode = type("E", (), {"session_dir": str(self.runs / "e1")})()
        backend._current = session
        self.addCleanup(setattr, backend, "_current", None)  # runs before backend.close (no session to finalize)
        states = iter([
            dict(completed_calls=1, route_failover=dict(primary="primary", route="alt", switches=1,
                                                        served=dict(primary=0, alt=1),
                                                        last_switch=dict(from_route="primary", to_route="alt")),
                 last_event=dict(kind="model_call_completed", wall_time=time.time(), route="alt")),
            dict(completed_calls=5, route_failover=dict(primary="primary", route="alt", switches=1,
                                                        served=dict(primary=0, alt=5)),
                 last_event=dict(kind="model_call_completed", wall_time=time.time(), route="alt"))])
        with mock.patch("auriga.apps.robocoliseum_hosted.route_health.episode_model_requests",
                        side_effect=lambda policy: next(states)):
            with self.assertLogs("auriga.robocoliseum_hosted", "WARNING") as logs:
                backend._episode_reports()
                backend._episode_reports()
        self.assertTrue(backend.route_health.down)  # the alternate's calls never close the breaker
        self.assertEqual(sum("MODEL_ROUTE_SWITCHED" in line for line in logs.output), 1)


class RenderTests(unittest.TestCase):
    def test_render_config_adds_route_failover_only_with_the_flag(self):
        from unittest import mock
        from test_robocoliseum_hosted_mode import GENIE  # noqa: F401  (the hosted render tests' environment)
        from auriga.apps.robocoliseum_hosted import episode
        root = Path(__file__).resolve().parents[1]
        if not GENIE:
            self.skipTest("AURIGA_GENIE36_ROOT unset")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("os.environ", {
                "P_BASE": "http://127.0.0.1:9/v1", "P_API_KEY": "p", "A_BASE": "http://127.0.0.1:8/v1",
                "A_API_KEY": "a"}):
            # configs/robocoliseum.json with the guard waived, as the hosted render tests do.
            settings = Settings(base_config=root / "configs/robocoliseum.json", native_root=Path(GENIE),
                                runs_root=Path(tmp), endpoint_env="P_BASE", api_key_env="P_API_KEY", model_route="muze",
                                require_submission_compliance=False, allow_unsandboxed_actor=True)
            (Path(tmp) / "off").mkdir()
            (Path(tmp) / "on").mkdir()
            off, record_off = episode.render_config(settings, "g2_omnipicker", "isaac", "g2op_crsemb_hang_cups_on_cup_tree",
                                                    Path(tmp) / "off", 47900)
            from dataclasses import replace
            on, record_on = episode.render_config(replace(settings, failover_routes=("alternate:A_BASE:A_API_KEY",),
                                                          failover_start_route=1),
                                                  "g2_omnipicker", "isaac", "g2op_crsemb_hang_cups_on_cup_tree",
                                                  Path(tmp) / "on", 47901)
        self.assertEqual(off["model"]["route_failover"]["routes"], [])
        self.assertNotIn("route_failover", record_off["model"])
        self.assertEqual(on["model"]["route_failover"]["routes"], ["alternate:A_BASE:A_API_KEY"])
        self.assertEqual((on["model"]["route_failover"]["primary"], on["model"]["route_failover"]["start_route"]),
                         ("muze", 1))
        self.assertEqual(record_on["model"]["route_failover"], {"routes": ["alternate"], "start_route": 1})
        self.assertNotIn('"a"', json.dumps(on))


if __name__ == "__main__":
    unittest.main()
