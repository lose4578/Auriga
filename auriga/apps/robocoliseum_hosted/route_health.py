"""Model-route health of one hosted agent: a periodic probe of the episodes' own model route and a breaker.

Why (a live job): the MUZE relay answered HTTP 503 for ``gpt-6.2-astra`` for hours while
``gpt-6-astra`` answered. Episodes spent about an hour in transport recovery and exited 1, later episodes answered
almost every frame with the 85 s keepalive hold, and every case scored 0 while the platform kept dispatching cases.

- **Probe** (:func:`responses_probe`): one streamed ``POST <base>/responses`` with the model and reasoning effort of
  the episode config (``model.name``/``model.effort``), through the same endpoint and key variables the episodes use
  (``--endpoint-env``/``--api-key-env``). The connection is closed at the first output event, so a healthy probe
  costs a few tokens. The prompt is a fixed ping; no task, robot or episode data is sent.
- **Breaker** (:class:`RouteHealth`): the route is down after ``failures`` consecutive failed probes, or after one
  failed probe that follows a report from the running episode (model transport errors in its run state, or the
  relay's ``MODEL_SILENT`` warning). While it is down the agent starts no new episode (the session's frames get the
  relay's startup hold) and logs ``MODEL_ROUTE_DOWN``; one successful probe ends it (``MODEL_ROUTE_UP``). A running
  episode is left alone: its own transport recovery keeps working.
- **Episode evidence** (:meth:`RouteHealth.episode_served`): a model call the running episode completed is direct
  evidence that the route serves its model. Within ``episode_ok_window_s`` of one, a failed probe never opens the
  breaker (it is counted and recorded with ``episode_ok_s_ago``) and no pause is due; one reported while the route
  is down closes the breaker (transition ``up``, ``by: episode``). A probe false negative therefore cannot pause an
  agent whose episode is talking to its model.
- **Cadence**: every ``interval_s`` while the route is up and no probe has failed; every ``down_interval_s`` after a
  failed probe (so the second, confirming probe comes ``down_interval_s`` later), while the route is down, and while
  an episode report waits for its probe. Reports therefore never probe more often than every ``down_interval_s``.
- **Pause** (``pause_after_s``, ``--pause-on-route-down``): after the route has been down that long (default 900 s,
  the episodes' own transport-recovery cap, so a running episode's recovery runs out first), the agent asks to exit
  with :data:`PAUSE_EXIT_CODE`. With no agent connected the platform keeps the job's cases queued instead of
  dispatching them to an agent that cannot act; a disconnect costs the case that is in flight one of its retries.

A probe result is ``ok`` True (route served), False (route failed: 5xx, 401/403/404/408, a transport error, a
timeout, a ``response.failed``/``error`` event) or None (inconclusive: 429, the shared key is rate limited and the
episodes retry it themselves; 400/422, the endpoint refused this probe's request shape; or the probe is not
configured); None never changes the breaker, except that with ``rate_limit_failures`` (``--route-probe-429-down``)
that many consecutive 429 results count as one failed probe (error ``sustained_rate_limit``). The probe never uses an environment proxy (``HTTP(S)_PROXY``): the
episodes' model proxy connects directly too. No key, header or response text is recorded: only the HTTP status, the
error class and the first event type.
"""
from __future__ import annotations

from collections import deque
import json
import logging
import threading
import time
import urllib.error
import urllib.request

LOG = logging.getLogger("auriga.robocoliseum_hosted")
PAUSE_EXIT_CODE = 3
PROBE_PROMPT = "Route health check. Reply with the single word OK."
# Event types of a model that is producing output (the probe stops reading there) and of a finished response.
_PRODUCING = ("response.output_item.", "response.output_text.", "response.reasoning", "response.content_part.",
              "response.reasoning_summary")
_FINISHED = ("response.completed", "response.incomplete", "response.done")
_FAILED = ("response.failed", "error")
# HTTP statuses that mean the route cannot serve this model (as opposed to rejecting the probe's request shape or
# rate limiting it: 429 is inconclusive).
_ROUTE_FAILURE_STATUS = (401, 403, 404, 408)
# Episode run-state events (runtime/model_requests.last_event.kind) that report model transport trouble.
EPISODE_TROUBLE_EVENTS = frozenset({
    "model_request_transport_error", "model_request_retry", "model_transport_recovery_scheduled",
    "model_transport_blocked", "model_transport_recovery_denied", "model_call_failed"})
# Episode run-state events that show the route serving the episode's model (a streamed answer arrived).
EPISODE_SUCCESS_EVENTS = frozenset({"model_call_completed", "model_response_first_byte",
                                    "model_response_terminal_received"})
# The episodes' model proxy (cortex/session/model_proxy.py) uses http.client directly: no environment proxy.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# urllib's default User-Agent (Python-urllib/3.x) is refused with HTTP 403 by the MUZE relay (2026-11-23), while the
# episodes' own client is served: a probe sent with it reported a healthy route as down.
PROBE_USER_AGENT = "auriga-route-probe/1"


def responses_probe(base_url, api_key, model, effort, timeout_s=90.):
    """One streamed Responses request on the episodes' route; returns the result record (never raises)."""
    started = time.monotonic()
    body = {"model": model, "instructions": "Answer briefly.", "stream": True, "store": False,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": PROBE_PROMPT}]}]}
    if effort and effort != "none":
        body["reasoning"] = {"effort": effort}
    request = urllib.request.Request(base_url.rstrip("/") + "/responses", data=json.dumps(body).encode(),
                                     method="POST", headers={"Authorization": "Bearer " + api_key,
                                                             "Content-Type": "application/json",
                                                             "Accept": "text/event-stream",
                                                             "User-Agent": PROBE_USER_AGENT})
    result = {"ok": False, "http_status": None, "error": None, "event": None}
    try:
        with _OPENER.open(request, timeout=timeout_s) as response:
            result["http_status"] = response.status
            while True:
                if time.monotonic() - started > timeout_s:
                    result["error"] = "probe_timeout"
                    break
                line = response.readline()
                if not line:
                    result["error"] = "stream_ended_without_output"
                    break
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    result["error"] = "stream_ended_without_output"
                    break
                try:
                    kind = json.loads(data).get("type")
                except (ValueError, AttributeError):
                    continue
                if not isinstance(kind, str):
                    continue
                if kind in _FAILED:
                    result.update(event=kind, error="response_failed")
                    break
                if kind.startswith(_PRODUCING) or kind in _FINISHED:
                    result.update(ok=True, event=kind)
                    break
    except urllib.error.HTTPError as error:
        result["http_status"] = error.code
        result["error"] = "http_status"
        if error.code in (400, 422):
            result["ok"] = None  # the endpoint refused this request shape: says nothing about the route
        elif error.code < 500 and error.code not in _ROUTE_FAILURE_STATUS:
            result["ok"] = None
    except TimeoutError:
        result["error"] = "probe_timeout"
    except (OSError, ValueError) as error:  # URLError, connection reset, invalid URL
        result["error"] = type(getattr(error, "reason", None) or error).__name__
    result["seconds"] = round(time.monotonic() - started, 3)
    return result


def episode_model_requests(policy_dir):
    """The running episode's ``runtime/model_requests`` state (dict), or None.

    Written by ``cortex/session/codex.py`` on every model event; read here read-only. An unreadable or absent store is
    None (a sealed directory is mode 0)."""
    import sqlite3
    from pathlib import Path
    database = Path(policy_dir) / "events.sqlite"
    try:
        if database.is_symlink() or not database.is_file():
            return None
        connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=1.)
        try:
            connection.execute("PRAGMA query_only=ON")
            row = connection.execute("SELECT body FROM state WHERE kind='runtime' AND id='model_requests'").fetchone()
        finally:
            connection.close()
        value = json.loads(row[0]) if row else None
    except (OSError, ValueError, sqlite3.Error):
        return None
    return value if isinstance(value, dict) else None


def episode_transport_report(policy_dir, value=None):
    """``(wall_time, kind)`` of the episode's latest model transport trouble, or None (``value``: a state already
    read by :func:`episode_model_requests`)."""
    value = episode_model_requests(policy_dir) if value is None else value
    if not isinstance(value, dict):
        return None
    event = value.get("last_event") if isinstance(value.get("last_event"), dict) else {}
    kind = event.get("kind")
    failover = value.get("route_failover")
    if isinstance(failover, dict) and event.get("route") not in (None, failover.get("primary")):
        # model.route_failover: trouble of an alternate route says nothing about the episodes' own route.
        return None
    if value.get("transport_blocked"):
        return (event.get("wall_time"), "model_transport_blocked")
    if kind in EPISODE_TROUBLE_EVENTS:
        return (event.get("wall_time"), kind)
    return None


def episode_success_mark(value):
    """``(completed_calls, wall_time of the last success event or None)`` of a model_requests state, or None.

    The monitor compares two marks of the same episode: a higher ``completed_calls`` (calls completed between two
    reads, whatever the latest event is) or a new success-event wall time means the route served the episode. With
    ``route_failover`` in the state, the count is the attempts the episodes' own route (its ``primary``) served and
    only a success event of that route has a wall time."""
    if not isinstance(value, dict):
        return None
    calls = value.get("completed_calls")
    calls = calls if type(calls) is int else None
    event = value.get("last_event") if isinstance(value.get("last_event"), dict) else {}
    wall = event.get("wall_time") if event.get("kind") in EPISODE_SUCCESS_EVENTS else None
    failover = value.get("route_failover")
    if isinstance(failover, dict):
        # model.route_failover: only what the episodes' own route served counts (the breaker probes that route);
        # calls served by an alternate must not report it up.
        primary = failover.get("primary")
        served = (failover.get("served") or {}).get(primary) if isinstance(failover.get("served"), dict) else None
        calls = served if type(served) is int else None
        if event.get("route") != primary:
            wall = None
    return (calls, wall if type(wall) in (int, float) else None)


class RouteHealth:
    """Breaker state of the episodes' model route. Thread-safe; ``clock`` is monotonic seconds (a test hook)."""

    def __init__(self, probe, *, model, effort, interval_s=300., down_interval_s=60., failures=2,
                 pause_after_s=900., pause_enabled=True, episode_ok_window_s=600., history=60, clock=time.monotonic,
                 rate_limit_failures=0):
        self.probe, self.model, self.effort = probe, model, effort
        self.interval_s, self.down_interval_s, self.failures = interval_s, down_interval_s, max(1, int(failures))
        self.pause_after_s, self.pause_enabled = pause_after_s, pause_enabled
        self.episode_ok_window_s = episode_ok_window_s
        self.episode_ok_at = None            # clock() of the latest model call a running episode completed
        self.clock = clock
        self.lock = threading.Lock()
        self.wake = threading.Event()        # set by suspect(): probe now
        self.history = deque(maxlen=history)
        self.transitions = []
        self.consecutive_failures = 0
        self.down_since = None               # clock() when the route went down
        self.down_since_utc = None
        self.last_probe_at = None
        self.pending = None                  # the latest episode report not yet followed by a probe
        self.probes = dict(total=0, ok=0, failed=0, inconclusive=0)
        # rate_limit_failures > 0 (--route-probe-429-down): that many consecutive HTTP 429 probes count as a failed
        # probe (sustained rate limiting serves no episode); 0 keeps 429 inconclusive.
        self.rate_limit_failures = max(0, int(rate_limit_failures))
        self.consecutive_rate_limited = 0

    @property
    def down(self):
        return self.down_since is not None

    def down_for_s(self):
        return 0. if self.down_since is None else self.clock() - self.down_since

    def due(self):
        """Seconds until the next probe (0: due now): ``down_interval_s`` after a failed probe, while down and while
        a report waits (so reports never probe more often than that), else ``interval_s``."""
        if self.last_probe_at is None:
            return 0.
        quick = self.down or self.consecutive_failures > 0 or self.pending is not None
        interval = self.down_interval_s if quick else self.interval_s
        return max(0., self.last_probe_at + interval - self.clock())

    def suspect(self, reason):
        """A report from the running episode or the relay: probe soon (within ``down_interval_s`` of the last
        probe); a failure then opens the breaker at once."""
        with self.lock:
            self.pending = reason
        self.wake.set()

    def episode_ok_s_ago(self):
        return None if self.episode_ok_at is None else self.clock() - self.episode_ok_at

    def episode_recent(self):
        ago = self.episode_ok_s_ago()
        return ago is not None and ago <= self.episode_ok_window_s

    def episode_served(self, age_s=0.):
        """The running episode completed a model call ``age_s`` ago: the route serves its model."""
        with self.lock:
            at = self.clock() - max(0., float(age_s or 0.))
            if self.episode_ok_at is None or at > self.episode_ok_at:
                self.episode_ok_at = at
            if self.down and self.episode_recent():
                down_s = round(self.down_for_s(), 1)
                self.down_since = self.down_since_utc = None
                self.consecutive_failures = 0
                self._transition("up", down_s=down_s, by="episode")
                LOG.warning("MODEL_ROUTE_UP model=%s effort=%s after %.0f s down: the running episode completed a "
                            "model call; new episodes launch again", self.model, self.effort, down_s)

    def run_probe(self, reason="periodic"):
        try:
            result = dict(self.probe())
        except Exception as error:  # noqa: BLE001  (a probe bug is inconclusive, never a route failure)
            result = {"ok": None, "error": "probe_exception:" + type(error).__name__}
        return self.observe(result, reason)

    def observe(self, result, reason="periodic"):
        from .session import utc_now
        if self.rate_limit_failures:
            if result.get("http_status") == 429 and result.get("ok") is None:
                self.consecutive_rate_limited += 1
                if self.consecutive_rate_limited >= self.rate_limit_failures:
                    result = dict(result, ok=False, error="sustained_rate_limit")
            else:
                self.consecutive_rate_limited = 0
        with self.lock:
            suspected, self.pending = self.pending, None
            self.last_probe_at = self.clock()
            entry = {"at": utc_now(), "reason": reason, **{key: result.get(key) for key in
                                                          ("ok", "http_status", "error", "event", "seconds")}}
            if suspected:
                entry["suspected"] = suspected
            self.history.append(entry)
            self.probes["total"] += 1
            ok = result.get("ok")
            if ok is None:
                self.probes["inconclusive"] += 1
                LOG.warning("model route probe inconclusive (%s %s): breaker unchanged", result.get("http_status"),
                            result.get("error"))
                return entry
            if ok:
                self.probes["ok"] += 1
                self.consecutive_failures = 0
                if self.down:
                    down_s = round(self.down_for_s(), 1)
                    self.down_since = self.down_since_utc = None
                    self._transition("up", down_s=down_s)
                    LOG.warning("MODEL_ROUTE_UP model=%s effort=%s after %.0f s down: new episodes launch again",
                                self.model, self.effort, down_s)
                return entry
            self.probes["failed"] += 1
            self.consecutive_failures += 1
            if self.episode_recent():
                # The running episode's own model calls succeed: a probe false negative (rate limit, a slow first
                # event, a route-side hiccup) must not stop launches or pause the agent.
                entry["episode_ok_s_ago"] = round(self.episode_ok_s_ago(), 1)
                LOG.warning("model route probe failed (%d) http_status=%s error=%s, but the running episode completed "
                            "a model call %.0f s ago: breaker unchanged", self.consecutive_failures,
                            result.get("http_status"), result.get("error"), self.episode_ok_s_ago())
                return entry
            if not self.down and (self.consecutive_failures >= self.failures or suspected):
                self.down_since, self.down_since_utc = self.clock(), utc_now()
                self._transition("down", failures=self.consecutive_failures, suspected=suspected)
            if self.down:
                LOG.error("MODEL_ROUTE_DOWN model=%s effort=%s http_status=%s error=%s down_for=%.0fs: no new "
                          "episode starts; new sessions get startup holds", self.model, self.effort,
                          result.get("http_status"), result.get("error"), self.down_for_s())
            else:
                LOG.warning("model route probe failed (%d/%d) http_status=%s error=%s", self.consecutive_failures,
                            self.failures, result.get("http_status"), result.get("error"))
            return entry

    def _transition(self, state, **detail):
        from .session import utc_now
        if len(self.transitions) < 200:
            self.transitions.append({"at": utc_now(), "state": state, **detail})

    def pause_due(self):
        return bool(self.pause_enabled and self.down and self.down_for_s() >= self.pause_after_s
                    and not self.episode_recent())

    def record(self):
        """The ``route_health`` entry of agent.json (no key, URL or response text)."""
        with self.lock:
            return {"model": self.model, "effort": self.effort, "down": self.down, "down_since": self.down_since_utc,
                    "consecutive_failures": self.consecutive_failures, "probes": dict(self.probes),
                    "episode_ok_s_ago": (None if self.episode_ok_at is None else round(self.episode_ok_s_ago(), 1)),
                    "policy": {"interval_s": self.interval_s, "down_interval_s": self.down_interval_s,
                               "failures": self.failures, "pause_enabled": self.pause_enabled,
                               **({"rate_limit_failures": self.rate_limit_failures} if self.rate_limit_failures else {}),
                               "pause_after_s": self.pause_after_s, "episode_ok_window_s": self.episode_ok_window_s},
                    "transitions": list(self.transitions), "history": list(self.history)}


def main(argv=None):
    """``python -m auriga.apps.robocoliseum_hosted.route_health --base URL --key-file F [--config C]``: one probe of
    the config's model and effort (the episodes' Responses request shape), for an operator supervisor choosing a
    route. Prints the result record (no key, URL or response text); exit 0 served, 1 failed, 2 inconclusive."""
    import argparse
    import os
    import stat
    from pathlib import Path
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--base", required=True, help="the route's base URL (…/v1)")
    parser.add_argument("--key-file", required=True, help="file of mode 0600 holding the route's key")
    parser.add_argument("--config", default="configs/robocoliseum-submission-s2.json")
    parser.add_argument("--timeout-s", type=float, default=90.)
    args = parser.parse_args(argv)
    key_path = Path(args.key_file)
    if stat.S_IMODE(key_path.stat().st_mode) & 0o077:
        raise SystemExit("key_file_must_be_mode_0600")
    from auriga.core.config import Config
    config = Path(args.config).resolve()
    model = Config.from_dict(json.loads(config.read_text()), base=config.parent).model
    result = responses_probe(args.base, key_path.read_text().strip(), model.name, model.effort, args.timeout_s)
    result.update(model=model.name, effort=model.effort)
    print(json.dumps(result))
    os.sys.stdout.flush()
    return 0 if result.get("ok") else 2 if result.get("ok") is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
