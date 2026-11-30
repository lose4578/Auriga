"""Session lifecycle and the per-answer time budget of the hosted relay.

:class:`HostedBackend` is the frame handler given to the official ``TunnelClient``
(``on_frame(session_id, payload) -> bytes``, run in a worker thread) together with its
``on_session_close`` hook (run on the tunnel's event loop, so it never blocks).

Contract with the tunnel (``challenge-run-agent`` appendix, A.3-A.6):

- an empty payload (the warmup round trip) returns ``b""`` at once;
- every non-empty payload gets one binary CoRobot reply with a ``result`` and never a
  top-level ``error``; the handler never raises (the official client would then leave
  the frame unanswered until the simulator's 120 s timeout);
- one session at a time per tunnel; a frame for a new ``session_id`` starts a fresh
  episode, ``session_close`` (or a newer session id) finalizes the old one; a later episode
  inside the same session (see :class:`Session`) gets its own fresh episode process;
- a robot this agent does not serve gets its runtime's terminal reply (protocol.md section 6);
- a byte-identical repeat of the previous request is the simulator resending a request
  whose answer was lost (reconnect window): it gets the same answer again and is not
  forwarded, so the episode's acknowledgement ledger stays exact.

Per frame, measured from its arrival here: at ``soft`` the relay asks the episode for its
keepalive hold (``robocoliseum.hosted_keepalive_control``; one row, one dispatch, in the
episode's own ledger); at ``hard`` it stops waiting, answers its own hold and abandons the
episode (the loopback socket is closed, so the episode ends; later requests get a
terminal reply). Both stay below the reply limit (120 s, MuJoCo 60 s) minus the download
reserve (main Isaac 35 s, native runtimes without depth 15 s). Frames that arrive while the
episode process is still starting (or waiting for the previous episode process of this agent
to exit) get the relay's hold (counted in the session record) and are not forwarded.

Replay export (:mod:`.replay`, ``--replay-export``): each frame's request state, the exact reply and its kind are
kept in the agent's memory per episode. Once the episode process has stopped (retirement or session finalization)
the package is built in memory (log tail and model-call counters read first), the episode's files are sealed, the
retiring thread connects to the host-side collector (``replay.CONNECT_TIMEOUT_S`` at most; the next episode of this
agent starts only after that), and the upload runs in its own thread, bounded by ``--replay-timeout-s`` and never
waited for by a launch. An export failure is recorded in the session record and changes nothing else.

Simulator clock (``--sim-stamp-deadline`` on by default, ``--stale-frame-hold`` off by default): the simulator's
120 s answer limit runs from when it sent the request. Each request carries ``params.timestamps.states``, the
simulator's capture time of the request's state in integer nanoseconds since the UNIX epoch (its wall clock). The
frame's delay is our receive time (this host's wall clock) minus that stamp (:func:`frame_clock`). It is not a pure
download time: it includes whatever the simulator did between the capture and the send (libuipc renders after its
snapshot), and a resend of the same payload keeps the original stamp although the simulator restarts its timer. It
needs both wall clocks synchronized (NTP): with the inference host on chrony, recorded replay packages put the first
frame of every session at -0.3..+0.6 s, so the two clocks agree within about 1 s.

A stamp is used only when the delay lies in [-``sim_stamp_future_tolerance_s``, ``sim_stamp_max_delay_s``) (a slightly
negative delay counts as 0); a missing, non-integer, future or implausible stamp is ignored (the static deadlines
apply). A simulator clock behind ours looks like a constant delay on every frame, so the agent also ignores every
stamp while none of its last ``sim_stamp_skew_window`` stamped frames arrived within ``sim_stamp_skew_s`` of its stamp
(:class:`SkewGuard`, status ``skewed``). Ignored stamps are counted in the session record's ``frame_delay``.

With a usable delay, :func:`deadlines` only moves the keepalive request earlier, so that the episode's keepalive
answer can leave ``sim_stamp_margin_s`` + ``sim_stamp_keepalive_s`` before the simulator's limit; the relay's own hold
keeps the static ``hard_grace_s`` after it (never later than the static deadlines, never a shorter grace). A delay so
large that not even ``sim_stamp_floor_s`` would be left (a resend with the original stamp, or a frame the simulator
already gave up on) changes nothing: the static deadlines apply. Small delays (up to 27 s on the 120 s runtimes, 7 s
on MuJoCo Rubik) change nothing either.

``--stale-frame-hold`` (opt-in; unverified that the simulator really gave up on such frames): a frame whose delay
already reaches the limit gets the relay's hold at once: no model call, no forward, no episode launch
(``stale_holds``). A done notice is still forwarded. The hold of a frame that would start the next episode carries no
effector rows of the previous episode.

Every frame's delay and size go into the session record (``frame_notes``, ``frame_delay``) and the replay package;
delays above ``frame_late_s`` log ``FRAME_LATE`` (rate-limited); ``agent.json`` carries the agent's ``frame_delay``
summary (max and p95 delay).

Model route (:mod:`.route_health`): while the agent's breaker reports the episodes' model route down, a new episode
is not launched; its frames get the same startup hold (also counted as ``route_down_holds``) until the route is up
again. A running episode whose answers were keepalive holds for more than half of its last
``SILENT_WINDOW`` frames gets a ``MODEL_SILENT`` warning (and the breaker probes at once).

Hold-only policy (``hosted_hold_only: true`` in a robot's profile, :func:`.episode.hold_only_profiles`): a session
routed to such a robot (and, with ``hosted_hold_tasks``, naming one of those tasks; otherwise event
``hold_only_task_mismatch`` and the session is served as usual) launches no Auriga episode and calls no model. Every
frame is answered at once with a hold of the arm and effector joints measured on the episode's first frame, repeated
over ``hosted_hold_rows`` rows (``hold_only_replies``, reply kind ``hold_only``; event ``hold_only_policy``); the hold
is pinned, not re-taken per frame (re-anchoring on the measured joints would sag under gravity), except when the arms
moved more than ``HOLD_REANCHOR_RAD`` (``hold_only_reanchors``). A stale frame gets the same pinned hold. Episode
boundaries, the session record's ``episodes`` entries and the replay packages work as for launched episodes. It
exists for Newton ``wok_flip`` (a failed hosted job): while the robot held the wok, the engine's task progress
(``wok_evaluation_ros.WokEvaluationProducer``) turned terminal-failed mid-chunk and stayed failed after every reset of
the shared engine (its observer error latch is sticky across resets by design), so every later layout of the shared
Newton batch ended at its first frame without a policy request, recorded no observer frame, and the batch's
finalization failed the whole case (``layout 1 has no recorded observer frames``). A robot held still never touches
the wok (inferred: the engine log naming the latched error is not available): the score stays 0 and every episode
reaches its step limit; the episode scores 0 but the case completes. This is the policy declining to act, using only
the request's public joint state.

First-stage policy (``--newton-first-stage``; replaces the hold-only policy of the Newton robots, default off): the
episode launches as usual with ``robocoliseum.first_segment_only`` (the model is asked for step 1 of the public step
descriptions only, then stillness). Every chunk the episode sends is passed through ``replies.limit_carry_speed``: a
side whose hand is closed (measured, or commanded in the chunk) moves its arm at most ``CARRY_MAX_STEP_RAD`` per row,
and an arm whose closed hand the chunk opens stays put from that row on (``first_stage_limited_replies``/``_rows``,
reply kind ``episode:carry_limited``). When the episode ends its own work
(its terminal ``{episode_done: true}``, no action keys) the agent does not forward that end: it answers this and every
later frame of the layout with a pinned hold of the episode's last commanded rows, arms and hands, over
``FIRST_STAGE_HOLD_ROWS`` rows (state ``first_stage_hold``, event ``first_stage_hold``, ``first_stage_holds``), so a
held object stays held and the layout runs to the simulator's own end. Why (Genie v37 newton ``wok_evaluation``,
``wok_evaluation_ros``; the platform log of that job): the wok scorer's first milestone (lift with the
hand on the handle and no support contact, held) is latched once earned within the layout, while its producer's
scoring-error latch is sticky across the shared engine's resets; that job's latch followed a 170-row chunk that swung
the right arm about 1.4 rad while opening the hand that held the wok (a toss). Slow carry, step 1 only and a still
hold afterwards keep the robot out of that pattern.
"""
from __future__ import annotations

from collections import deque
import contextlib
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
import time
import traceback

import msgpack

from . import replies
from .embodiments import EMBODIMENTS
from .episode import EpisodeProcess, free_port, hold_only_profiles, render_config, reply_limit_s
from .route_health import PAUSE_EXIT_CODE
from .routing import TaskIndex, classify, refine_by_task, route

LOG = logging.getLogger("auriga.robocoliseum_hosted")
PROBE_SESSION = "__route_probe__"  # route_inference.Relay.warmup's session id
SILENT_WINDOW = 20                 # frames of a running episode the MODEL_SILENT warning looks back on
# Hold-only: the measured arms moved this far (max abs, rad) from the pinned hold means the robot was reset (a new
# episode the key did not show) or pushed; the hold is re-taken there. The steady-state sag is far below it.
HOLD_REANCHOR_RAD = .25
FIRST_STAGE_HOLD_ROWS = 75         # rows per first-stage hold (the longest chunk already tunnelled, as hold-only)
FRAME_NOTES = 3000                 # per-frame delay/size notes kept in a session record (later ones are counted)
_SAFE = re.compile(r"[^A-Za-z0-9_-]")


def utc_now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Deadlines:
    soft: float           # monotonic time to ask the episode for its keepalive hold
    hard: float           # monotonic time to answer the relay's own hold
    download_s: float     # download time subtracted (0 unless an estimate is enabled)
    limit_s: float        # the reply limit of this runtime
    remaining_s: float | None = None  # s from arrival until the answer must leave by the simulator's stamp (None: unused)
    capped: bool = False  # the simulator's stamp moved the keepalive request earlier than the static deadline


@dataclass(frozen=True)
class FrameClock:
    """How late a frame reached this agent by the simulator's own stamp (module docstring: clock assumptions).

    ``status``: ``ok`` (``delay_s`` usable), ``missing`` (no integer ``params.timestamps.states``), ``future`` (the
    stamp is ahead of this host by more than the tolerance: clock skew), ``implausible`` (older than
    ``sim_stamp_max_delay_s``: not a wall-clock stamp, or a skewed clock), ``skewed`` (:class:`SkewGuard`: no recent
    frame arrived close to its stamp). ``raw_s`` is the unclamped difference (None when missing); ``delay_s`` is it
    clamped at 0, or None unless ``ok``."""
    status: str
    delay_s: float | None = None
    raw_s: float | None = None


def sim_stamp_ns(params):
    """``params.timestamps.states`` (int ns since the UNIX epoch on the simulator's wall clock), or None."""
    stamps = params.get("timestamps") if isinstance(params, dict) else None
    stamp = stamps.get("states") if isinstance(stamps, dict) else None
    return stamp if type(stamp) is int else None


def frame_clock(settings, params, received_wall):
    """The frame's delay: this host's wall-clock receive time (s) minus the simulator's stamp, guarded."""
    stamp = sim_stamp_ns(params)
    if stamp is None:
        return FrameClock("missing")
    raw = received_wall - stamp / 1e9
    if raw < -settings.sim_stamp_future_tolerance_s:
        return FrameClock("future", raw_s=round(raw, 3))
    if raw >= settings.sim_stamp_max_delay_s:
        return FrameClock("implausible", raw_s=round(raw, 3))
    return FrameClock("ok", delay_s=round(max(0., raw), 3), raw_s=round(raw, 3))


class SkewGuard:
    """A simulator clock behind ours by X s makes every frame look X s late. The agent's clocks are trusted only while
    at least one of its last ``sim_stamp_skew_window`` stamped frames arrived within ``sim_stamp_skew_s`` of its stamp
    (the first frame of a session does, on a healthy link); otherwise every stamp is ignored (``skewed``) until one
    does. A link that stays slow for the whole window is treated the same way: the static deadlines, as before the
    stamp was used. Frame thread only (under the backend's frame lock)."""

    def __init__(self, settings):
        self.threshold = settings.sim_stamp_skew_s
        self.raws = deque(maxlen=max(1, int(settings.sim_stamp_skew_window)))

    def check(self, clock):
        if clock.status != "ok" or not self.threshold:
            return clock
        self.raws.append(clock.raw_s)
        if min(self.raws) > self.threshold:
            return FrameClock("skewed", raw_s=clock.raw_s)
        return clock


def is_stale(settings, clock, limit):
    """--stale-frame-hold: the frame's delay alone reached the reply limit."""
    return bool(settings.stale_frame_hold and clock is not None and clock.delay_s is not None
                and clock.delay_s >= limit)


def deadlines(settings, runtime, received_at, frame_bytes, params, wall_now=None, clock=None):
    """Per-frame deadlines (monotonic). ``clock`` (:func:`frame_clock`) defaults to one taken at ``wall_now``
    (else now).

    With ``sim_stamp_deadline`` and a usable stamp, ``remaining`` = limit - delay - ``sim_stamp_margin_s`` is the
    time left (from arrival here) before the answer must leave. The keepalive request moves to
    ``remaining - sim_stamp_keepalive_s`` when that is earlier than the static ``soft``; the relay's own hold keeps
    the static distance after it (``hard - soft``, the episode's whole grace for its keepalive answer). Both deadlines
    are thus never later than the static ones. When ``remaining - sim_stamp_keepalive_s`` is below
    ``sim_stamp_floor_s`` the stamp cannot be met (or the frame is a resend with its first stamp, which the simulator
    times afresh): the static deadlines apply unchanged, as they do without a usable stamp."""
    limit = reply_limit_s(runtime)
    if clock is None:
        clock = frame_clock(settings, params, time.time() if wall_now is None else wall_now)
    download = 0.
    if settings.downlink_mbps:
        download = frame_bytes * 8 / (settings.downlink_mbps * 1e6)
    if settings.capture_clock and clock.delay_s is not None and clock.delay_s < limit:
        download = max(download, clock.delay_s)
    reserve = settings.download_reserve(runtime)
    soft = max(settings.min_answer_s, min(settings.answer_budget_s, limit - reserve) - download)
    hard = max(soft, min(soft + settings.hard_grace_s, limit - download - settings.reply_margin_s))
    remaining, capped = None, False
    if settings.sim_stamp_deadline and clock.delay_s is not None:
        left = limit - clock.delay_s - settings.sim_stamp_margin_s
        target = left - settings.sim_stamp_keepalive_s
        if target >= settings.sim_stamp_floor_s:
            remaining = left
            if target < soft:
                soft, hard, capped = target, target + (hard - soft), True
    return Deadlines(received_at + soft, received_at + hard, round(download, 3), limit,
                     None if remaining is None else round(remaining, 3), capped)


class FrameDelayStats:
    """Frame delays by the simulator's stamp (:func:`frame_clock`) and frame sizes: one per session record and one per
    agent (``agent.json``). Thread-safe; keeps the last ``keep`` delays for the percentile."""

    def __init__(self, keep=20000):
        self.lock = threading.Lock()
        self.delays = deque(maxlen=keep)
        self.counts = dict(frames=0, stamped=0, stamp_missing=0, stamp_future=0, stamp_implausible=0,
                           stamp_skewed=0, late=0, stale=0, capped=0)
        self.max_delay_s = self.min_raw_s = self.max_skew_s = None
        self.max_frame_bytes = 0

    def add(self, clock, frame_bytes, *, late=False, stale=False, capped=False):
        with self.lock:
            self.counts["frames"] += 1
            self.max_frame_bytes = max(self.max_frame_bytes, int(frame_bytes))
            if clock.status != "ok":
                self.counts["stamp_" + clock.status] += 1
                if clock.raw_s is not None:  # the skew of an ignored stamp (future: negative; implausible: huge)
                    self.max_skew_s = clock.raw_s if self.max_skew_s is None or abs(clock.raw_s) > abs(
                        self.max_skew_s) else self.max_skew_s
                return
            self.counts["stamped"] += 1
            self.counts["late"] += bool(late)
            self.counts["stale"] += bool(stale)
            self.counts["capped"] += bool(capped)
            self.delays.append(clock.delay_s)
            self.max_delay_s = clock.delay_s if self.max_delay_s is None else max(self.max_delay_s, clock.delay_s)
            self.min_raw_s = clock.raw_s if self.min_raw_s is None else min(self.min_raw_s, clock.raw_s)

    def summary(self):
        """max/p95 delay (s), the most negative accepted difference (``min_raw_s``: clock skew within the tolerance),
        the largest ignored one (``ignored_skew_s``), counts and the largest frame (bytes)."""
        with self.lock:
            ordered = sorted(self.delays)
            p95 = ordered[min(len(ordered) - 1, int(math.ceil(.95 * len(ordered))) - 1)] if ordered else None
            return {**self.counts, "max_delay_s": self.max_delay_s, "p95_delay_s": p95,
                    "min_raw_s": self.min_raw_s, "ignored_skew_s": self.max_skew_s,
                    "max_frame_bytes": self.max_frame_bytes}


def episode_model(settings):
    """(model.name, model.effort) the episodes run: the base config's model section (profiles change only
    ``robocoliseum``), with the config defaults."""
    from auriga.core.config import Config
    base = Path(settings.base_config).resolve()
    model = Config.from_dict(json.loads(base.read_text()), base=base.parent).model
    return model.name, model.effort


def episode_key(params):
    """The Bridge's episode identity of a request (protocol.Bridge.receive): (task_name, episode_idx)."""
    return [params.get("task_name"), params.get("episode_idx")]


class Session:
    """One platform session: one or more episodes in sequence, each its own episode process, never reused.

    A session normally carries one episode (one case). Official protocol section 6 keeps ``episode_idx``,
    ``episode_start``, ``episode_done`` and the session lifecycle distinct, so a later episode inside the same
    session is served too: a request that is not an ``episode_done`` notice starts the next episode when the
    previous one ended (``episode_done`` was forwarded), when its ``(task_name, episode_idx)`` differs from the
    running episode's, or when it carries ``episode_start: true`` after the running episode already got a request.
    The previous episode process is stopped first (as at session close); the next one gets its own directory."""

    def __init__(self, backend, session_id, sequence):
        self.backend, self.session_id, self.sequence = backend, session_id, sequence
        settings = backend.settings
        name = f"{sequence:04d}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{_SAFE.sub('_', session_id)[:40]}"
        self.directory = Path(settings.runs_root) / settings.slot / name
        self.directory.mkdir(parents=True, exist_ok=False)
        self.lock = threading.Lock()          # one frame (or the finalizer) at a time
        self.ready = threading.Event()        # no launch in progress (cleared while starting)
        self.ready.set()
        self.state = "new"                    # new|route_wait|starting|linked|degraded|refused|ended|closed
        self.route = None
        self.refused_runtime = None           # runtime of a refused robot (its terminal reply)
        self.episode = None
        self.episode_number = 0               # episodes started in this session (1-based)
        self.episode_key = None
        self.episode_forwarded = 0            # requests of the current episode that reached its process
        self.entry = None                     # the current episode's entry in record["episodes"]
        self.retiring = []                    # threads stopping earlier episodes of this session
        self.dims = {}
        self.last_digest = self.last_reply = None
        self.last_episode_reply = None        # decoded, for the effector rows of the relay's holds
        self.cancelled = False
        self.hold_only = None                 # {"rows", "reason", "tasks"} when the routed robot's profile is hold-only
        self.hold_anchor = None               # the hold-only reply of the episode's first usable frame (pinned)
        self.first_stage = False              # --newton-first-stage: this session's robot runs the first-stage policy
        self.first_stage_hold = None          # its pinned hold once the episode ended its own work (this layout)
        self.recent_holds = deque(maxlen=SILENT_WINDOW)  # per frame of the running episode: answered by a hold
        self.silent_warned = False
        self.unavailable_reported = False     # --failover-route: this episode's first hosted_policy_unavailable seen
        self._seal_lock = threading.Lock()
        self.reply_kind = None                # what answered the current frame (replay package)
        self.recorder = backend.new_recorder() if hasattr(backend, "new_recorder") else None
        self.frame_delay = FrameDelayStats()
        self.record = {"version": 2, "session_id": session_id, "slot": settings.slot, "sequence": sequence,
                       "opened_at": utc_now(), "closed_at": None, "route": None, "task_resolution": None,
                       "launch": None, "counts": dict(frames=0, forwarded=0, episode_replies=0, keepalive_requests=0,
                                                      relay_holds=0, startup_holds=0, terminal_replies=0,
                                                      resends=0, refused_replies=0, unreadable=0, episodes=0,
                                                      route_down_holds=0, model_silent_warnings=0, stale_holds=0,
                                                      hold_only_replies=0, hold_only_reanchors=0,
                                                      hold_only_pinned_unusable=0),
                       "max_answer_s": 0., "events": [], "process": None, "episodes": [],
                       "frame_delay": None, "frame_notes": [], "frame_notes_dropped": 0,
                       "model_route": settings.model_route,
                       "source": getattr(backend, "source", None)}

    # --- bookkeeping -----------------------------------------------------------------------------------

    def event(self, kind, **detail):
        if len(self.record["events"]) < 200:
            self.record["events"].append({"at": utc_now(), "kind": kind, **detail})

    def save(self):
        """Atomic: readers never see a partial record (frame, launch and finalizer threads all save)."""
        try:
            self.record["frame_delay"] = self.frame_delay.summary()  # here, not per frame (it sorts the delays)
            for _ in range(3):
                try:
                    text = json.dumps(self.record, indent=1, default=str) + "\n"
                    break
                except RuntimeError:  # another thread added a key mid-dump
                    continue
            else:
                return
            tmp = self.directory / f".hosted-session.{threading.get_ident()}.tmp"
            tmp.write_text(text)
            os.replace(tmp, self.directory / "hosted-session.json")
        except (OSError, TypeError, ValueError):
            LOG.exception("cannot write the session record")

    # --- launch ----------------------------------------------------------------------------------------

    def begin(self, request):
        """Route the session's first request and start its first episode in the background."""
        settings = self.backend.settings
        params = request.get("params") if isinstance(request, dict) else {}
        found = classify(request, wbc_embodiment=settings.wbc_embodiment)
        found = refine_by_task(found, params.get("task_name") if isinstance(params, dict) else None, self.backend.tasks,
                               wbc_embodiment=settings.wbc_embodiment)
        served = found is not None and (settings.enabled is None or found.embodiment in settings.enabled)
        if not served:
            # Every native runtime is g2a_sim + wuji, which always classifies: an unknown robot is main Isaac.
            self.refused_runtime = found.runtime if found is not None else "isaac"
            self.state = "refused"
            self.record["route"] = {"refused": True, "robot_type": params.get("robot_type"),
                                    "ee_type": params.get("ee_type"), "runtime": self.refused_runtime,
                                    "embodiment": found.embodiment if found is not None else None}
            self.ready.set()
            return
        self.route = found
        entry = EMBODIMENTS[self.route.embodiment]
        self.dims = {"arm_dof": entry["arm_dof"], "effector_width": entry["effector_width"]}
        self.record["route"] = {"embodiment": self.route.embodiment, "runtime": self.route.runtime,
                                "basis": self.route.basis}
        hold = (getattr(self.backend, "hold_only", None) or {}).get(self.route.embodiment)
        task_name = params.get("task_name") if isinstance(params, dict) else None
        if hold is not None and hold.get("tasks") is not None and task_name not in hold["tasks"]:
            # Another task of a hold-only robot (or a session routed to it by mistake): served as usual.
            self.event("hold_only_task_mismatch", embodiment=self.route.embodiment,
                       task_name=task_name if isinstance(task_name, str) else None)
            hold = None
        if hold is not None:
            # Needs neither an episode process nor the model route (module docstring: hold-only policy).
            self.hold_only = dict(hold)
            self.record["route"]["hold_only"] = dict(hold)
            self.event("hold_only_policy", embodiment=self.route.embodiment, runtime=self.route.runtime,
                       rows=hold["rows"])
            LOG.info("HOLD_ONLY session %s: %s (%s) is answered with %d-row holds; no episode is launched",
                     self.session_id, self.route.embodiment, self.route.runtime, hold["rows"])
            self._start_hold_only(request)
            return
        if self.route.embodiment in (getattr(self.backend, "first_stage", None) or ()):
            # --newton-first-stage (module docstring: first-stage policy).
            self.first_stage = True
            self.record["route"]["first_stage"] = True
            self.record["counts"].update(first_stage_limited_replies=0, first_stage_limited_rows=0,
                                         first_stage_holds=0)
            self.event("first_stage_policy", embodiment=self.route.embodiment, runtime=self.route.runtime)
        if self.backend.launch_blocked():
            self._wait_route()
            return
        self._start_episode(request)

    def _wait_route(self):
        """The model route is down: launch nothing; reply() starts the episode once the route is up again."""
        self.state = "route_wait"
        self.entry = None
        self.episode_key = None
        # The holds meanwhile belong to the next episode: never the previous episode's last effector rows (a closed
        # gripper or a grasping hand on a robot the simulator has just reset).
        self.last_episode_reply = None
        self.recent_holds.clear()
        self.silent_warned = False
        self.event("route_down_wait", episode=self.episode_number + 1)
        LOG.error("MODEL_ROUTE_DOWN session %s: episode %d not launched; its frames get startup holds",
                  self.session_id, self.episode_number + 1)
        self.ready.set()

    def _open_entry(self, request, *, make_directory=True):
        """Count the next episode of this session and open its record entry; returns (task, directory)."""
        params = request.get("params") or {}
        self.episode_number += 1
        self.record["counts"]["episodes"] = self.episode_number
        self.episode_key = episode_key(params)
        self.episode_forwarded = 0
        self.last_episode_reply = None
        self.hold_anchor = None
        self.first_stage_hold = None
        self.recent_holds.clear()
        self.silent_warned = False
        directory = self.directory if self.episode_number == 1 else self.directory / f"episode-{self.episode_number:03d}"
        if make_directory:
            directory.mkdir(parents=True, exist_ok=True)
        task_name = params.get("task_name")
        mapped = self.backend.settings.task_map.get(task_name) if isinstance(task_name, str) else None
        task, status = (mapped, "task_map") if mapped else self.backend.tasks.resolve(task_name, self.route.embodiment)
        resolution = {"request_task_name": task_name, "task": task, "status": status}
        if status in ("ambiguous", "ambiguous_base"):
            resolution["candidates"] = self.backend.tasks.candidates(task_name, self.route.embodiment)
        self.entry = {"number": self.episode_number, "key": self.episode_key,
                      "model_route": self.backend.settings.model_route,
                      "directory": directory.name if self.episode_number > 1 else ".", "opened_at": utc_now(),
                      "task_resolution": resolution, "launch": None, "process": None, "final_state": None}
        if self.hold_only is not None:
            self.entry["policy"] = "hold_only"
        elif self.first_stage:
            self.entry["policy"] = "first_stage"
        self.record["episodes"].append(self.entry)
        self.record.update(task_resolution=resolution, launch=None, process=None)
        return task, directory

    def _start_hold_only(self, request):
        """The next episode of a hold-only session: a record entry, nothing launched (no directory either)."""
        self._open_entry(request, make_directory=False)
        self.state = "hold_only"
        self.ready.set()

    def _start_episode(self, request):
        task, directory = self._open_entry(request)
        self.unavailable_reported = False
        self.state = "starting"
        self.ready.clear()
        threading.Thread(target=self._launch, args=(task, directory, self.entry, list(self.retiring)),
                         name="hosted-launch", daemon=True).start()

    def _launch(self, task, directory, entry, retiring):
        settings = self.backend.settings
        started = time.monotonic()
        launch = {}
        episode = None
        try:
            # One episode process per agent GPU at a time: wait for the previous episode (this session's or the
            # previous session's) to exit. Frames meanwhile get startup holds.
            waited = self.backend.wait_previous_exits(self, retiring, started + settings.previous_exit_wait_s)
            launch.update(previous_exit_wait_s=round(time.monotonic() - started, 3), previous_still_running=waited)
            if self.cancelled:
                raise RuntimeError("hosted_session_closed_before_launch")
            port = free_port(settings.port, settings.port_span)
            # The host guard scan in the render runs under the spawn lock too: an export's connect (which opens the
            # sealed collector socket directory for a moment) never overlaps it.
            if settings.failover_routes:
                # --failover-route: a launch while the breaker has the episodes' own route down starts on the first
                # alternate the agent's probes found serving (model.route_failover.start_route; the routes before it
                # begin as down); the episode probes them and switches back.
                from dataclasses import replace
                start = self.backend.failover_start()
                start = 1 if start is None else start  # the breaker went down after the launch was allowed
                settings = replace(settings, failover_start_route=start)
                launch["failover_start_route"] = start
            with getattr(self.backend, "spawn_lock", None) or contextlib.nullcontext():
                config, record = self.backend.renderer(settings, self.route.embodiment, self.route.runtime, task,
                                                       directory, port)
            episode = EpisodeProcess(settings, directory, config, port)
            self.backend.register(episode)
            self.episode = episode
            episode.start(time.monotonic() + settings.startup_timeout_s,
                          spawn_lock=getattr(self.backend, "spawn_lock", None))
            launch.update(record, seconds=round(time.monotonic() - started, 3), command=episode.command())
            if not self.cancelled and self.entry is entry:
                self.state = "linked"
        except Exception as error:  # noqa: BLE001  (any launch failure degrades the session, never the tunnel)
            launch.update(error=type(error).__name__ + ": " + str(error), seconds=round(time.monotonic() - started, 3))
            self.event("launch_failed", error=type(error).__name__, episode=entry["number"])
            LOG.error("episode launch failed: %s", traceback.format_exc())
            # The failed episode is over: stop what it started and seal its files now. Left open, its directory
            # makes the host guard refuse every later launch of this agent (2026-11-22: refused paths 7 -> 25).
            # The state stays "starting" meanwhile, so no frame starts the next episode before this one is sealed.
            if episode is not None:
                try:
                    entry["process"] = episode.stop(settings.exit_grace_s)
                except Exception as stop_error:  # noqa: BLE001
                    entry["process"] = {"stop_error": type(stop_error).__name__}
                    try:  # never seal the files of a process that may still be alive
                        entry["process"]["killed"] = bool(episode.kill())
                    except Exception as kill_error:  # noqa: BLE001
                        entry["process"]["kill_error"] = type(kill_error).__name__
                if self.episode is episode:
                    self.episode = None
            try:
                self._seal(entry)
            except Exception:  # noqa: BLE001
                LOG.exception("cannot seal a failed episode")
            if self.state == "starting" and self.entry is entry:
                self.state = "degraded"
        finally:
            entry["launch"] = launch
            if self.entry is entry:
                self.record["launch"] = launch
            self.ready.set()
            self.save()

    def _next_episode(self, request, reason):
        """Retire the running episode and start the next one of this session (frame thread, session lock held)."""
        previous, entry = self.episode, self.entry
        entry["final_state"] = self.state
        entry["end_reason"] = "next_episode:" + reason
        self.event("next_episode", reason=reason, previous=entry["number"], key=episode_key(request["params"]))
        self.episode = None
        recorder, self.recorder = self.recorder, self.backend.new_recorder()
        if previous is not None or recorder is not None:
            # A failed launch has no process (_launch sealed it already; _seal is idempotent): the thread only
            # builds and sends its package then, off the frame thread.
            thread = threading.Thread(target=self._retire, args=(previous, entry, recorder), name="hosted-retire",
                                      daemon=True)
            self.retiring.append(thread)
            thread.start()
        else:
            self._seal(entry)
        if self.hold_only is not None:
            self._start_hold_only(request)
            return
        if self.backend.launch_blocked():
            self._wait_route()
            return
        self._start_episode(request)

    def _retire(self, episode, entry, recorder=None):
        if episode is not None:
            try:
                entry["process"] = episode.stop(self.backend.settings.exit_grace_s)
            except Exception as error:  # noqa: BLE001
                entry["process"] = {"stop_error": type(error).__name__}
        prepared = self._export_prepare(entry, recorder)
        self._seal(entry)
        self.save()
        self._export_dispatch(entry, prepared)

    def _export_prepare(self, entry, recorder):
        """--replay-export: build the finished episode's package in memory, before its files are sealed.

        Returns (package, frames) or None (no export, or the failure is recorded); never raises."""
        if recorder is None or recorder.exported or not len(recorder) or getattr(self.backend, "replay", None) is None:
            return None
        recorder.exported = True
        try:
            from .replay import build_package, log_tail
            from .route_health import episode_model_requests
            directory = None
            if entry is not None:
                directory = self.directory if entry["directory"] == "." else self.directory / entry["directory"]
            requests = episode_model_requests(directory / "policy") if directory is not None else None
            route = self.record.get("route") or {}
            outcome = {"final_state": entry.get("final_state") if entry else self.state,
                       "end_reason": (entry or {}).get("end_reason") or self.record.get("close_reason"),
                       "launched": bool(entry and (entry.get("launch") or {}).get("command")),
                       "launch_error": ((entry or {}).get("launch") or {}).get("error"),
                       "process": (entry or {}).get("process"),
                       "model_requests": None if not isinstance(requests, dict) else {
                           "completed_calls": requests.get("completed_calls"),
                           "last_event": (requests.get("last_event") or {}).get("kind")
                           if isinstance(requests.get("last_event"), dict) else None},
                       "log_tail": log_tail(directory / "policy-process.log") if directory is not None else None}
            settings = self.backend.settings
            meta = {"job_uuid": getattr(self.backend, "job_uuid", None), "slot": settings.slot,
                    "session_id": self.session_id, "session_sequence": self.sequence,
                    "episode_number": (entry or {}).get("number") or self.episode_number + 1,
                    "session_directory": self.directory.name,
                    "routing": {**{key: route.get(key) for key in ("embodiment", "runtime", "basis", "refused")},
                                **((entry or {}).get("task_resolution") or {})},
                    "model": ((entry or {}).get("launch") or {}).get("model"), "model_route": settings.model_route,
                    "source": self.record.get("source")}
            return build_package(recorder, meta=meta, outcome=outcome), len(recorder)
        except Exception as error:  # noqa: BLE001  (an export never affects the episode)
            self._export_done(entry, {"status": "failed", "error": "package:" + type(error).__name__}, len(recorder))
            return None

    def _export_dispatch(self, entry, prepared):
        """Connect to the collector now (bounded by replay.CONNECT_TIMEOUT_S, before the next episode may start: the
        sealed socket directory opens only while no episode process lives), then upload in a background thread that no
        launch waits for (bounded by --replay-timeout-s). Never raises."""
        if prepared is None:
            return
        document, frames = prepared
        try:
            handle, result = self.backend.replay.connect()
        except Exception as error:  # noqa: BLE001
            handle, result = None, {"status": "failed", "error": "connect:" + type(error).__name__}
        if handle is None:
            self._export_done(entry, result, frames)
            self.save()
            return
        self._export_done(entry, {**result, "status": "sending"}, frames, final=False)

        def upload():
            try:
                done = self.backend.replay.post(handle, document, result)
            except Exception as error:  # noqa: BLE001
                done = {"status": "failed", "error": "post:" + type(error).__name__}
            self._export_done(entry, done, frames)
            self.save()

        thread = threading.Thread(target=upload, name="hosted-export", daemon=True)
        track = getattr(self.backend, "track_export", None)
        if track is not None:
            track(thread)
        thread.start()

    def _export_done(self, entry, result, frames, final=True):
        result = {**result, "frames": frames}
        with self._seal_lock:
            if entry is not None:
                entry["replay_export"] = result
            else:
                exports = self.record.setdefault("replay_exports", [])
                if exports and exports[-1].get("status") == "sending":
                    exports[-1] = result
                else:
                    exports.append(result)
            if not final:
                return
            key = "replay_exports_" + ("stored" if result.get("status") == "stored" else "failed")
            self.record["counts"][key] = self.record["counts"].get(key, 0) + 1
        if result.get("status") != "stored":
            LOG.warning("replay export of session %s episode %s: %s %s", self.session_id,
                        (entry or {}).get("number"), result.get("status"), result.get("error"))

    def _seal(self, entry):
        """--host-file-guard: close a finished episode's files to later actors (mode 0; the owner can chmod back).

        The next launch's host guard refuses while any of them is reachable (submission_host_guard_runs_root).
        The first episode lives in the session directory itself, so its entries are closed one by one and the
        session record and later episode directories stay; a later episode's directory is closed as a whole.

        Idempotent: an entry is sealed once (launch failure, retirement or finalization, whichever comes first)."""
        if not self.backend.settings.host_file_guard or entry is None:
            return
        with self._seal_lock:
            if entry.get("sealed") is None:
                entry["sealed"] = self._seal_paths(entry)

    def _seal_paths(self, entry):
        directory = self.directory if entry["directory"] == "." else self.directory / entry["directory"]
        if not directory.is_dir():
            return {"paths": []}
        targets = ([path for path in directory.iterdir() if path.name != "hosted-session.json"
                    and not path.name.startswith(".hosted-session.")
                    and not (path.is_dir() and path.name.startswith("episode-"))]
                   if entry["directory"] == "." else [directory])
        sealed, failed = [], []
        for path in sorted(targets):
            if path.is_symlink():  # a mode change would follow it; the guard reports what it reaches
                failed.append(f"{path.name}:symbolic_link")
                continue
            try:
                os.chmod(path, 0)
                sealed.append(path.relative_to(self.directory).as_posix())
            except OSError as error:
                failed.append(f"{path.name}:{type(error).__name__}")
        return {"paths": sealed, **({"failed": failed} if failed else {})}

    # --- frames ----------------------------------------------------------------------------------------

    def _is_next_episode(self, params, done):
        """The reason a request starts the next episode of this session, or None."""
        if done or self.route is None or self.state not in ("linked", "ended", "degraded", "hold_only", "first_stage_hold"):
            return None
        if self.state == "ended":
            return "after_episode_done"
        if episode_key(params) != self.episode_key:
            return "episode_key_changed"
        if params.get("episode_start") is True and self.episode_forwarded > 0:
            return "episode_start"
        return None

    def reply(self, request, payload, limits):
        params = request.get("params") if isinstance(request.get("params"), dict) else {}
        done = params.get("episode_done") is True
        self.reply_kind = None
        reason = self._is_next_episode(params, done)
        if reason is not None:
            self._next_episode(request, reason)
        if self.hold_only is not None and self.state in ("hold_only", "ended"):
            return self._hold_only_reply(request, done)
        if self.state == "first_stage_hold":
            return self._first_stage_hold_reply(done)
        if self.state == "route_wait":
            if done or self.backend.launch_blocked():
                self.record["counts"]["startup_holds"] += 1
                self.record["counts"]["route_down_holds"] += 1
                return self._hold(request, "model_route_down")
            self.event("route_up_launch", episode=self.episode_number + 1)
            self._start_episode(request)
        if self.state == "starting":
            self.ready.wait(max(0., limits.soft - time.monotonic()))
            if self.state == "starting":
                self.record["counts"]["startup_holds"] += 1
                return self._hold(request, "episode_starting")
        if self.state == "linked":
            counts = self.record["counts"]
            before = counts["keepalive_requests"], counts["relay_holds"]
            reply = self._forward(request, payload, limits)
            held = (counts["keepalive_requests"], counts["relay_holds"]) != before
            if held and self.reply_kind == "episode":
                self.reply_kind = "episode:keepalive"
            if not (held and limits.capped):
                # A hold after a keepalive request the simulator's stamp moved earlier says the frame arrived late,
                # not that the model is silent: it stays out of the MODEL_SILENT window.
                self._note_hold(held)
            if done and self.state == "linked":
                self.state = "ended"
            return reply
        if self.state == "refused":
            # The robot is known not to be served here: end the episode now where its runtime allows it
            # (libuipc needs actions: a hold), instead of holding every frame until the step limit.
            self.record["counts"]["refused_replies"] += 1
            self.record["counts"]["terminal_replies"] += 1
            self.reply_kind = "terminal:embodiment_not_served"
            return replies.pack(replies.terminal(request, self.refused_runtime, "embodiment_not_served"))
        if done or self.state == "new":
            return self._hold(request, "episode_done_notice")
        # degraded / ended: nothing can act any more; end the episode where the runtime allows it.
        self.record["counts"]["terminal_replies"] += 1
        self.reply_kind = "terminal:hosted_policy_unavailable"
        if self.backend.settings.failover_routes and not self.unavailable_reported:
            # --failover-route: one hosted_policy_unavailable makes the breaker probe the episodes' route now; a
            # failed probe opens it and the next episode starts on a serving alternate (failover_start).
            self.unavailable_reported = True
            self.backend.route_suspect("hosted_policy_unavailable")
        runtime = self.route.runtime if self.route else "isaac"
        return replies.pack(replies.terminal(request, runtime, "hosted_policy_unavailable",
                                             last_reply=self.last_episode_reply, **self.dims))

    def _hold_only_reply(self, request, done):
        """The hold-only policy's answer: the episode's first measured arms and effectors over ``rows`` rows.

        The hold is pinned to the episode's first usable frame (the simulator's reset pose), not re-taken from every
        request: a joint target set to the measured joints sags by the controller's steady-state error under gravity
        on every re-anchor. It is re-taken only when the measured arms moved more than HOLD_REANCHOR_RAD from it (a
        reset the episode key did not show). A frame without a usable state gets the pinned hold; only a first frame
        without one falls back to the relay's hold (terminal where the runtime allows it)."""
        current = replies.hold(request, rows=self.hold_only["rows"], **self.dims)
        anchor = self.hold_anchor
        if current is not None and anchor is not None:
            moved = replies.arm_distance(anchor, current)
            if moved is None or moved > HOLD_REANCHOR_RAD:
                self.record["counts"]["hold_only_reanchors"] += 1
                self.event("hold_only_reanchor", episode=self.episode_number,
                           moved_rad=None if moved is None else round(moved, 4))
                anchor = None
        if anchor is None:
            if current is None:
                self.event("hold_unavailable", reason="hold_only")
                return self._hold(request, "hold_only_state_unusable", last_reply=None)
            self.hold_anchor = anchor = current
        elif current is None:
            self.record["counts"]["hold_only_pinned_unusable"] += 1
        reply = anchor
        self.record["counts"]["hold_only_replies"] += 1
        self.episode_forwarded += 1
        self.reply_kind = "hold_only"
        if done:
            self.state = "ended"
        return replies.pack(reply)

    def _note_hold(self, held):
        """MODEL_SILENT: more than half of the running episode's last SILENT_WINDOW answers were holds."""
        self.recent_holds.append(bool(held))
        holds = sum(self.recent_holds)
        if len(self.recent_holds) == SILENT_WINDOW and holds * 2 > SILENT_WINDOW:
            if not self.silent_warned:
                self.silent_warned = True
                self.record["counts"]["model_silent_warnings"] += 1
                self.event("model_silent", holds=holds, window=SILENT_WINDOW, episode=self.episode_number)
                LOG.warning("MODEL_SILENT session %s episode %d: %d of the last %d answers were keepalive holds",
                            self.session_id, self.episode_number, holds, SILENT_WINDOW)
                self.backend.route_suspect("model_silent")
        elif holds * 2 <= SILENT_WINDOW:
            self.silent_warned = False  # re-armed once the episode answers again

    def _hold(self, request, reason, last_reply=...):
        self.record["counts"]["relay_holds"] += 1
        last_reply = self.last_episode_reply if last_reply is ... else last_reply
        reply = replies.hold(request, last_reply=last_reply, **self.dims)
        if reply is None:
            self.event("hold_unavailable", reason=reason)
            self.record["counts"]["terminal_replies"] += 1
            self.reply_kind = "terminal:" + reason
            runtime = self.route.runtime if self.route else "isaac"
            return replies.pack(replies.terminal(request, runtime, reason, **self.dims))
        self.reply_kind = "relay_hold:" + reason
        return replies.pack(reply)

    def stale_hold(self, request, clock):
        """--stale-frame-hold: the frame's delay reached the reply limit: the relay's hold at once. Nothing is
        forwarded or launched and the MODEL_SILENT window is not touched (the model was never asked). reply() did not
        run, so a frame that would start the next episode (or one after the episode's done notice) gets a hold without
        the previous episode's effector rows: the simulator has just reset that robot."""
        self.reply_kind = None
        self.record["counts"]["stale_holds"] += 1
        params = request.get("params") if isinstance(request.get("params"), dict) else {}
        if self.hold_only is not None and self.state in ("hold_only", "ended"):
            # A hold-only session answers every frame at once anyway: the same pinned hold (and episode boundaries),
            # never the relay's one-row hold.
            self.event("stale_frame", delay_s=clock.delay_s, state=self.state, episode=self.episode_number,
                       hold_only=True)
            return self.reply(request, None, None)
        if self.state == "first_stage_hold" and self._is_next_episode(params, False) is None:
            self.event("stale_frame", delay_s=clock.delay_s, state=self.state, episode=self.episode_number)
            return self._first_stage_hold_reply(params.get("episode_done") is True)
        fresh = self.state not in ("linked", "degraded") or self._is_next_episode(params, False) is not None
        self.event("stale_frame", delay_s=clock.delay_s, state=self.state, episode=self.episode_number,
                   next_episode=fresh)
        return self._hold(request, "stale_frame", last_reply=None if fresh else self.last_episode_reply)

    def note_frame(self, params, reply, kind, received, frame_bytes, resend=False, clock=None, late=False,
                   stale=False, capped=False):
        """This frame's delay and size (session record ``frame_notes``/``frame_delay``) and, with --replay-export, its
        request state and the exact reply (replay package)."""
        clock = clock or FrameClock("missing")
        now = time.monotonic()
        try:
            self.frame_delay.add(clock, frame_bytes, late=late, stale=stale, capped=capped)
            notes = self.record["frame_notes"]
            if len(notes) < FRAME_NOTES:
                notes.append({"at": round(time.time() - (now - received), 3), "episode": self.episode_number,
                              "delay_s": clock.delay_s, "bytes": int(frame_bytes),
                              "answer_s": round(now - received, 3), "kind": kind,
                              **({"stamp": clock.status, "raw_s": clock.raw_s} if clock.status != "ok" else {}),
                              **({"capped": True} if capped else {})})
            else:
                self.record["frame_notes_dropped"] += 1
        except Exception:  # noqa: BLE001  (recording never affects the answer)
            LOG.exception("frame note failed")
        recorder = self.recorder
        if recorder is None:
            return
        try:
            recorder.add(params, reply, kind=kind, received_wall=time.time() - (now - received),
                         answer_s=now - received, frame_bytes=frame_bytes, resend=resend, delay_s=clock.delay_s,
                         stamp_status=clock.status)
        except Exception:  # noqa: BLE001  (recording never affects the answer)
            LOG.exception("replay recording failed")

    def _degrade(self, reason):
        self.event("degraded", reason=reason, episode=self.episode_number)
        self.state = "degraded"
        if self.episode is not None:
            self.episode.close_link()

    def _forward(self, request, payload, limits):
        from websockets.exceptions import ConnectionClosed
        from auriga.robot.backends.robocoliseum.protocol import HOSTED_KEEPALIVE_MESSAGE
        link = self.episode.link
        counts = self.record["counts"]
        try:
            link.send(payload)
            counts["forwarded"] += 1
            self.episode_forwarded += 1
            try:
                raw = link.recv(timeout=max(0., limits.soft - time.monotonic()))
            except TimeoutError:
                raw = None
            while raw is None:
                remaining = limits.hard - time.monotonic()
                if remaining <= 0:
                    self._degrade("answer_deadline")
                    return self._hold(request, "answer_deadline")
                # Repeated each second: a text frame read before the episode opened the request is
                # ignored there, and a repeat after the hold went out is refused (row on the wire).
                link.send(HOSTED_KEEPALIVE_MESSAGE)
                counts["keepalive_requests"] += 1
                try:
                    raw = link.recv(timeout=min(1., remaining))
                except TimeoutError:
                    raw = None
        except (ConnectionClosed, OSError) as error:
            self._degrade("episode_link_closed:" + type(error).__name__)
            return self._after_loss(request)
        decoded = None
        if isinstance(raw, bytes) and raw:
            try:
                decoded = msgpack.unpackb(raw, raw=False)
            except Exception:  # noqa: BLE001
                decoded = None
        if not isinstance(decoded, dict) or not isinstance(decoded.get("result"), dict) or decoded.get("error"):
            self._degrade("episode_reply_invalid")
            return self._after_loss(request)
        counts["episode_replies"] += 1
        if self.first_stage:
            return self._first_stage_answer(request, decoded, raw)
        self.last_episode_reply = decoded
        self.reply_kind = "episode"
        return raw

    # --- first-stage policy (--newton-first-stage) ---------------------------------------------------------

    def _first_stage_answer(self, request, decoded, raw):
        """The episode's own answer under the first-stage policy: its chunk with a closed hand's arm slowed
        (replies.limit_carry_speed); its terminal answer (``{episode_done: true}``, no action keys: the episode
        ended its own work) becomes a hold of the last commanded rows for the rest of this layout."""
        result = decoded["result"]
        if result.get("episode_done") is True and not any(key in result for key in replies.ACTION_KEYS):
            source = self.last_episode_reply
            hold = replies.pinned_hold(source, rows=FIRST_STAGE_HOLD_ROWS) if source is not None else None
            if hold is None:
                hold = replies.hold(request, rows=FIRST_STAGE_HOLD_ROWS, last_reply=source, **self.dims)
            if hold is None:
                # No usable rows to hold: the episode's own terminal answer ends the layout.
                self.event("first_stage_hold_unavailable", episode=self.episode_number)
                self.last_episode_reply = decoded
                self.reply_kind = "episode"
                return raw
            self.first_stage_hold = hold
            self.state = "first_stage_hold"
            self.event("first_stage_hold", episode=self.episode_number,
                       anchor="last_commanded_rows" if source is not None else "measured")
            LOG.info("FIRST_STAGE session %s episode %d: the episode ended its work; holding still until the "
                     "simulator ends the layout", self.session_id, self.episode_number)
            return self._first_stage_hold_reply(False)
        limited, rows = replies.limit_carry_speed(decoded, request, **self.dims)
        self.last_episode_reply = limited
        self.reply_kind = "episode"
        if not rows:
            return raw
        self.record["counts"]["first_stage_limited_replies"] += 1
        self.record["counts"]["first_stage_limited_rows"] += rows
        self.reply_kind = "episode:carry_limited"
        return replies.pack(limited)

    def _first_stage_hold_reply(self, done):
        """The pinned first-stage hold (the same rows every frame, never re-taken: no sag); a done notice ends it."""
        self.record["counts"]["first_stage_holds"] += 1
        self.reply_kind = "first_stage_hold"
        if done:
            self.state = "ended"
        return replies.pack(self.first_stage_hold)

    def _after_loss(self, request):
        """The episode is gone in the middle of a request: hold this one (the simulator expects an answer)."""
        return self._hold(request, "episode_lost")

    # --- finalization ----------------------------------------------------------------------------------

    def finalize(self, reason):
        """Run in a background thread: wait for an in-flight frame, then stop the episode process."""
        settings = self.backend.settings
        self.cancelled = True
        with self.lock:
            self.ready.wait(settings.previous_exit_wait_s + settings.startup_timeout_s + 5)
            previous, self.state = self.state, "closed"
            self.record.update(closed_at=utc_now(), close_reason=reason, final_state=previous)
            if self.entry is not None:
                self.entry["final_state"] = previous
            if self.episode is not None:
                try:
                    process = self.episode.stop(settings.exit_grace_s)
                except Exception as error:  # noqa: BLE001
                    process = {"stop_error": type(error).__name__}
                self.record["process"] = process
                if self.entry is not None:
                    self.entry["process"] = process
            for thread in self.retiring:
                thread.join(settings.stop_bound_s())
            if self.entry is not None and not self.entry.get("end_reason"):
                self.entry["end_reason"] = "session:" + reason
            prepared = self._export_prepare(self.entry, self.recorder)
            self._seal(self.entry)
            self.save()
            entry = self.entry
        # Outside the session lock: the connect is bounded and the upload runs in its own thread.
        self._export_dispatch(entry, prepared)
        update = getattr(self.backend, "on_frame_delay_update", None)  # agent.json: the agent's frame_delay summary
        if update is not None:
            try:
                update()
            except Exception:  # noqa: BLE001
                LOG.exception("cannot write the agent record")


class HostedBackend:
    """Frame handler + session-close hook for one tunnel (one agent process)."""

    def __init__(self, settings, *, tasks=None, renderer=render_config):
        self.settings = settings
        self.renderer = renderer  # (settings, embodiment, runtime, task, session_dir, port) -> (config, record)
        self.tasks = tasks if tasks is not None else TaskIndex.from_native_root(settings.native_root)
        self._frame_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._current = None
        self._closed_ids = deque(maxlen=256)
        self.tunnel = None       # the official TunnelClient (its active_sessions tells a reused session id apart)
        self._finalizers = []
        self._episodes = []      # every EpisodeProcess this agent started (kill_remaining at exit)
        self._sequence = 0
        from .episode import source_record
        self.source = source_record(settings.repo_root)  # recorded in agent.json and every session record
        self._shutdown = False
        # Model-route breaker (route_health.RouteHealth; start_route_monitor). None: no probe, never down.
        self.route_health = None
        self.route_probe = {"enabled": False, "reason": "not_started"}
        self.pause_requested = threading.Event()  # agent: exit with route_health.PAUSE_EXIT_CODE
        self.on_route_update = None               # agent: rewrite agent.json after each probe
        self._monitor = None
        self._monitor_stop = threading.Event()
        self._trouble_seen = None                 # (policy dir, wall_time) of the last episode report acted on
        self._success_seen = None                 # (policy dir, route_health.episode_success_mark) last read
        self._switch_seen = None                  # (policy dir, switch count) of the last route switch logged
        # --failover-route: the agent's own probes of the alternates while the breaker has the episodes' route down
        # ({label: {"ok": True|False|None, "at": monotonic s}}; probe_alternates). A launch starts on the first
        # alternate whose latest probe was served; with none, launches wait and the agent may pause as without
        # failover.
        self.alternates = {}
        # --replay-export (replay.Exporter): the spawn lock is held by every episode launch around its Popen and by
        # an export around its connect, so the sealed collector socket is never open while an episode process lives.
        self.spawn_lock = threading.Lock()
        self.job_uuid = None                      # agent: recorded in replay packages
        self.replay = None
        self._exports = []                        # upload threads (Session._export_dispatch); close() waits for them
        self.frame_delay = FrameDelayStats()      # every frame of this agent (agent.json frame_delay)
        # {embodiment: {"rows", "reason"}}: robots answered by the hold-only policy (Session docstring); ConfigError
        # on an invalid profile value, so the agent refuses to start.
        self.hold_only = hold_only_profiles(getattr(settings, "profiles", None))
        # --newton-first-stage: the Newton robots run the first-stage policy instead of a hold-only profile.
        self.first_stage = tuple(sorted(name for name, entry in EMBODIMENTS.items() if entry["runtime"] == "newton")
                                 ) if getattr(settings, "newton_first_stage", False) else ()
        for name in self.first_stage:
            self.hold_only.pop(name, None)
        self.skew = SkewGuard(settings)           # stamps ignored while no recent frame arrived close to its stamp
        self.on_frame_delay_update = None         # agent: rewrite agent.json (after each session)
        self._late_logged_at = None               # monotonic time of the last FRAME_LATE line
        self._late_suppressed = 0                 # late frames since that line
        if getattr(settings, "replay_export", None):
            from .replay import Exporter
            self.replay = Exporter(settings.replay_export, timeout_s=settings.replay_timeout_s,
                                   seal_dir=settings.replay_seal_dir, lock=self.spawn_lock,
                                   alive=lambda: any(episode.group_alive() for episode in list(self._episodes)))

    def track_export(self, thread):
        self._exports = [item for item in self._exports if item.is_alive()] + [thread]

    def new_recorder(self):
        """A fresh per-episode recorder, or None without --replay-export."""
        if self.replay is None:
            return None
        from .replay import EpisodeRecorder
        return EpisodeRecorder(thumbnails=self.settings.replay_thumbnails)

    # --- official TunnelClient interface ---------------------------------------------------------------

    def __call__(self, session_id, payload):
        if not payload:
            return b""  # warmup round trip (appendix A.3)
        received = time.monotonic()
        received_wall = time.time()
        with self._frame_lock:
            if session_id == PROBE_SESSION:
                # route_inference.Relay.warmup only: a misconfiguration must fail the manager's warmup, so
                # this path raises instead of answering a hold.
                return self.probe(payload)
            try:
                return self._frame(session_id, payload, received, received_wall)
            except Exception:  # noqa: BLE001  (the no-error guarantee)
                LOG.error("hosted frame failed: %s", traceback.format_exc())
                return self._safe(payload)

    def on_session_close(self, session_id):
        """Never blocks: the official client calls this on its event loop."""
        with self._state_lock:
            session = self._current if self._current is not None and self._current.session_id == session_id else None
            if session is not None:
                self._current = None
            self._closed_ids.append(session_id)
        if session is not None:
            self._finalize_async(session, "session_close")

    def close(self, timeout_s=None):
        """Agent shutdown: finalize the open session and wait for every finalizer."""
        self._monitor_stop.set()
        if self.route_health is not None:
            self.route_health.wake.set()
        with self._state_lock:
            self._shutdown = True
            session, self._current = self._current, None
        if session is not None:
            self._finalize_async(session, "agent_shutdown")
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        for thread in list(self._finalizers):
            thread.join(None if deadline is None else max(0., deadline - time.monotonic()))
        for thread in list(self._exports):  # uploads started by the finalizers (each bounded by replay_timeout_s)
            thread.join(None if deadline is None else max(0., deadline - time.monotonic()))
        return not any(thread.is_alive() for thread in self._finalizers + self._exports)

    def kill_remaining(self):
        """Agent exit after close(): SIGKILL the process group of every episode that is still alive.

        The episodes run in their own sessions (start_new_session), so they would outlive the agent.
        Returns the PIDs of the groups signalled (the episodes' own Popen PIDs, never a computed list)."""
        killed = []
        for episode in list(self._episodes):
            try:
                if episode.kill():
                    killed.append(episode.process.pid)
            except Exception:  # noqa: BLE001
                LOG.exception("cannot kill an episode group")
        return killed

    # --- model route ----------------------------------------------------------------------------------

    def route_down(self):
        health = self.route_health
        return health is not None and health.down

    def launch_blocked(self):
        """A new episode waits for the route: the breaker is down and no --failover-route alternate was found
        serving by the agent's latest probe of it."""
        return self.route_down() and self.failover_start() is None

    def failover_start(self):
        """Index into the episodes' route + --failover-route alternates where a new episode starts: 0 while the
        breaker has the episodes' own route up, else the first alternate whose latest probe was served; None when
        there is none (or no --failover-route)."""
        if not self.route_down():
            return 0
        for index, entry in enumerate(self.settings.failover_routes, start=1):
            if (self.alternates.get(entry.split(":")[0]) or {}).get("ok") is True:
                return index
        return None

    def probe_alternates(self, probe=None, now=None):
        """Probe every --failover-route alternate once (monitor thread, while the breaker is down; at most every
        route_probe_down_interval_s). ``probe``: callable(label, endpoint_env, api_key_env) -> result (a test hook;
        default route_health.responses_probe with the episodes' model). A change is logged as
        MODEL_ALTERNATE_UP / MODEL_ALTERNATE_DOWN; an inconclusive result (429, 400) keeps no alternate usable."""
        from .route_health import responses_probe
        now = time.monotonic() if now is None else now
        model = effort = None
        if probe is None:
            model, effort = episode_model(self.settings)
        for entry in self.settings.failover_routes:
            label, endpoint_env, key_env = entry.split(":")[:3]
            try:
                if probe is not None:
                    result = dict(probe(label, endpoint_env, key_env))
                else:
                    from auriga.apps.robocoliseum.runner import _endpoint
                    base = _endpoint({"endpoint_env": endpoint_env, "api_key_env": key_env}, os.environ)
                    result = responses_probe(base, os.environ[key_env], model, effort,
                                             self.settings.route_probe_timeout_s)
            except Exception as error:  # noqa: BLE001  (a probe bug is inconclusive)
                result = {"ok": None, "error": "probe_exception:" + type(error).__name__}
            previous = (self.alternates.get(label) or {}).get("ok")
            ok = result.get("ok")
            self.alternates[label] = {"ok": ok, "at": now, "http_status": result.get("http_status"),
                                      "error": result.get("error")}
            if (ok is True) != (previous is True):
                (LOG.warning if ok is True else LOG.error)(
                    "MODEL_ALTERNATE_%s route %s (http_status=%s, error=%s)", "UP" if ok is True else "DOWN", label,
                    result.get("http_status"), result.get("error"))
        return dict(self.alternates)

    def route_suspect(self, reason):
        if self.route_health is not None:
            self.route_health.suspect(reason)

    def start_route_monitor(self, tick_s=15.):
        """Agent only: probe the episodes' model route (route_health) in a background thread.

        Needs the environment-bound route (--endpoint-env, --api-key-env) and route_probe_interval_s > 0; otherwise
        the breaker stays off (recorded in ``route_probe``) and episodes launch as before."""
        settings = self.settings
        if not (settings.endpoint_env and settings.api_key_env):
            self.route_probe = {"enabled": False, "reason": "no_environment_model_route"}
            return None
        if not settings.route_probe_interval_s or settings.route_probe_interval_s <= 0:
            self.route_probe = {"enabled": False, "reason": "route_probe_interval_s=0"}
            return None
        from .route_health import RouteHealth, responses_probe
        model, effort = episode_model(settings)

        def probe():
            from auriga.apps.robocoliseum.runner import _endpoint
            policy = {"endpoint_env": settings.endpoint_env, "api_key_env": settings.api_key_env}
            base = _endpoint(policy, os.environ)
            return responses_probe(base, os.environ[settings.api_key_env], model, effort,
                                   settings.route_probe_timeout_s)

        self.route_health = RouteHealth(probe, model=model, effort=effort,
                                        interval_s=settings.route_probe_interval_s,
                                        down_interval_s=settings.route_probe_down_interval_s,
                                        failures=settings.route_probe_failures,
                                        pause_after_s=settings.route_down_pause_s,
                                        # With --failover-route the pause also needs every alternate down
                                        # (_monitor_loop).
                                        pause_enabled=settings.pause_on_route_down,
                                        episode_ok_window_s=settings.route_episode_ok_window_s,
                                        rate_limit_failures=settings.route_probe_rate_limit_failures)
        self.route_probe = {"enabled": True}
        self._monitor = threading.Thread(target=self._monitor_loop, args=(tick_s,), name="hosted-route-monitor",
                                         daemon=True)
        self._monitor.start()
        return self.route_health

    def _monitor_loop(self, tick_s):
        health = self.route_health
        while not self._monitor_stop.is_set():
            try:
                trouble = self._episode_reports()
                if trouble is not None:
                    health.suspect(trouble)
                if health.due() <= 0:
                    # A report probes at most every down_interval_s (RouteHealth.due); it stays pending until then.
                    health.run_probe(health.pending or ("startup" if health.last_probe_at is None else "periodic"))
                    if self.on_route_update is not None:
                        self.on_route_update()
                if self.settings.failover_routes and health.down and self._alternates_due(health.down_interval_s):
                    # --failover-route: the alternates new episodes could start on (launch_blocked, failover_start).
                    self.probe_alternates()
                if (health.pause_due() and not self.pause_requested.is_set()
                        and (not self.settings.failover_routes or self.failover_start() is None)):
                    LOG.error("MODEL_ROUTE_DOWN for %.0f s (limit %.0f s): pausing this agent (exit %d); the "
                              "platform keeps the job's cases queued while no agent is connected",
                              health.down_for_s(), health.pause_after_s, PAUSE_EXIT_CODE)
                    self.pause_requested.set()
                    if self.on_route_update is not None:
                        self.on_route_update()
            except Exception:  # noqa: BLE001  (the monitor never takes the agent down)
                LOG.exception("route monitor iteration failed")
            health.wake.wait(max(.5, min(tick_s, health.due())))
            health.wake.clear()

    def _alternates_due(self, interval_s):
        times = [entry.get("at") for entry in self.alternates.values()]
        return (len(times) < len(self.settings.failover_routes) or any(at is None for at in times)
                or time.monotonic() - min(times) >= interval_s)

    def _episode_reports(self):
        """Read the running episode's model state: report a completed model call to the breaker
        (``RouteHealth.episode_served``) and return its latest model-transport trouble not acted on yet as a suspect
        reason (else None)."""
        from .route_health import episode_model_requests, episode_success_mark, episode_transport_report
        with self._state_lock:
            session = self._current
        episode = session.episode if session is not None else None
        if episode is None:
            return None
        policy = Path(episode.session_dir) / "policy"
        value = episode_model_requests(policy)
        if value is None:
            return None
        mark = episode_success_mark(value)
        previous = self._success_seen[1] if self._success_seen and self._success_seen[0] == str(policy) else None
        if mark is not None and mark != previous:
            calls_up = (mark[0] is not None and previous is not None and previous[0] is not None
                        and mark[0] > previous[0])
            new_event = mark[1] is not None and (previous is None or mark[1] != previous[1])
            if calls_up or new_event:
                age = max(0., time.time() - mark[1]) if new_event else 0.
                self.route_health.episode_served(age)
            self._success_seen = (str(policy), mark)
        failover = value.get("route_failover") if isinstance(value.get("route_failover"), dict) else {}
        switches = failover.get("switches")
        seen = self._switch_seen[1] if self._switch_seen and self._switch_seen[0] == str(policy) else 0
        if type(switches) is int and switches > seen:
            # model.route_failover: the running episode moved to another route (every switch is in its own ledger;
            # the count says how many happened since the last read, the latest one is named).
            self._switch_seen = (str(policy), switches)
            last = failover.get("last_switch") if isinstance(failover.get("last_switch"), dict) else {}
            LOG.warning("MODEL_ROUTE_SWITCHED episode %s: %d switch(es), latest %s -> %s (%s, http_status=%s); "
                        "now on %s", policy.parent.name, switches - seen, last.get("from_route"), last.get("to_route"),
                        last.get("reason"), last.get("http_status"), failover.get("route"))
        report = episode_transport_report(policy, value)
        if report is None or (str(policy), report[0]) == self._trouble_seen:
            return None
        self._trouble_seen = (str(policy), report[0])
        return "episode:" + report[1]

    # --- internals -------------------------------------------------------------------------------------

    def register(self, episode):
        self._episodes = [item for item in self._episodes if item.group_alive()] + [episode]

    def wait_previous_exits(self, session, retiring, deadline):
        """Wait until earlier episodes on this agent exited (``retiring``: the session's own earlier episodes;
        plus the finalizers of other sessions); True when one is still running at the deadline."""
        others = [thread for thread in list(self._finalizers) if getattr(thread, "hosted_session", None) is not session]
        for thread in list(retiring) + others:
            thread.join(max(0., deadline - time.monotonic()))
        return any(episode.group_alive() for episode in list(self._episodes))

    def _finalize_async(self, session, reason):
        thread = threading.Thread(target=session.finalize, args=(reason,), name="hosted-finalize", daemon=True)
        thread.hosted_session = session
        self._finalizers = [item for item in self._finalizers if item.is_alive()] + [thread]
        thread.start()

    def _session_for(self, session_id):
        with self._state_lock:
            current = self._current
            if current is not None and current.session_id == session_id:
                return current, None
            if self._shutdown:
                return None, None
            if session_id in self._closed_ids:
                # The platform reuses a session id for the agent's next case: session_close, then a new
                # session_open with the same id. The official client re-adds the id to active_sessions on that
                # session_open, so a closed id that is active again is a new session; otherwise the frame is a
                # late frame of the closed one.
                if session_id not in getattr(self.tunnel, "active_sessions", ()):
                    return None, None
                self._closed_ids = deque((item for item in self._closed_ids if item != session_id),
                                         maxlen=self._closed_ids.maxlen)
            self._sequence += 1
            fresh = Session(self, session_id, self._sequence)
            self._current = fresh
        return fresh, current

    def frame_delay_summary(self):
        return {**self.frame_delay.summary(), "late_threshold_s": self.settings.frame_late_s}

    def _note_late(self, session, clock, frame_bytes):
        """FRAME_LATE: a frame arrived more than frame_late_s after the simulator stamped it (one log line per
        frame_late_log_interval_s; the frames in between are counted in it). The delay includes the simulator's own
        work after the stamp (libuipc renders after its snapshot), not only the download.

        Returns (late, logged): whether this frame is late, and whether it got the log line."""
        threshold = self.settings.frame_late_s
        if not threshold or clock.delay_s is None or clock.delay_s <= threshold:
            return False, False
        now = time.monotonic()
        if self._late_logged_at is not None and now - self._late_logged_at < self.settings.frame_late_log_interval_s:
            self._late_suppressed += 1
            return True, False
        LOG.warning("FRAME_LATE session %s: a %.1f MB frame arrived %.1f s after the simulator stamped it "
                    "(reply limit counts from the stamp; %d more late frames since the last line)", session.session_id,
                    frame_bytes / 1e6, clock.delay_s, self._late_suppressed)
        session.event("frame_late", delay_s=clock.delay_s, frame_bytes=int(frame_bytes),
                      suppressed=self._late_suppressed)
        self._late_logged_at, self._late_suppressed = now, 0
        return True, True

    def _runtime_of(self, session, request):
        """The runtime of a session's robot; for a session not routed yet, what its first request classifies as
        (nothing is launched); main Isaac when unknown."""
        if session.route is not None:
            return session.route.runtime
        found = classify(request, wbc_embodiment=self.settings.wbc_embodiment)
        return found.runtime if found is not None else "isaac"

    def _frame(self, session_id, payload, received, received_wall=None):
        if received_wall is None:
            received_wall = time.time() - (time.monotonic() - received)
        session, replaced = self._session_for(session_id)
        if replaced is not None:
            # A newer session id without a session_close: the old session is over.
            self._finalize_async(replaced, "superseded")
        try:
            request = msgpack.unpackb(payload, raw=False)
        except Exception:  # noqa: BLE001
            request = None
        if session is None:
            # A late frame of a closed session: answer, never start an episode for it.
            if not isinstance(request, dict):
                return replies.TERMINATION_BYTES
            return replies.pack(replies.hold(request) or replies.termination("hosted_session_closed"))
        with session.lock:
            counts = session.record["counts"]
            counts["frames"] += 1
            if not isinstance(request, dict) or not isinstance(request.get("params"), dict):
                counts["unreadable"] += 1
                session.event("request_unreadable")
                return replies.TERMINATION_BYTES
            params = request["params"]
            clock = self.skew.check(frame_clock(self.settings, params, received_wall))
            late, logged = self._note_late(session, clock, len(payload))
            digest = hashlib.sha256(payload).digest()
            if digest == session.last_digest and session.last_reply is not None:
                # The simulator resending a request whose answer was lost: the same answer again, whatever its age.
                counts["resends"] += 1
                self.frame_delay.add(clock, len(payload), late=late)
                session.note_frame(params, session.last_reply, "resend", received, len(payload), resend=True,
                                   clock=clock, late=late)
                return session.last_reply
            runtime = self._runtime_of(session, request) if session.state == "new" else (
                session.route.runtime if session.route else "isaac")
            stale = is_stale(self.settings, clock, reply_limit_s(runtime)) and params.get("episode_done") is not True
            capped = False
            if stale:
                LOG.warning("STALE_FRAME session %s: arrived %.1f s after the simulator stamped it (limit %.0f s); "
                            "answered the relay's hold at once", session_id, clock.delay_s, reply_limit_s(runtime))
                reply = session.stale_hold(request, clock)
            else:
                if session.state == "new":
                    session.begin(request)
                runtime = session.route.runtime if session.route else "isaac"
                limits = deadlines(self.settings, runtime, received, len(payload), params, clock=clock)
                capped = limits.capped
                reply = session.reply(request, payload, limits)
            self.frame_delay.add(clock, len(payload), late=late, stale=stale, capped=capped)
            session.note_frame(params, reply, session.reply_kind or "relay", received, len(payload), clock=clock,
                               late=late, stale=stale, capped=capped)
            elapsed = time.monotonic() - received
            session.record["max_answer_s"] = max(session.record["max_answer_s"], round(elapsed, 3))
            session.last_digest, session.last_reply = digest, reply
            # A stale hold and a FRAME_LATE line (rate-limited) are written at once; other late frames are not, so a
            # link that is late on every frame does not rewrite the whole record each time.
            if counts["frames"] <= 3 or counts["frames"] % 50 == 0 or stale or logged:
                session.save()
            return reply

    def _safe(self, payload):
        try:
            request = msgpack.unpackb(payload, raw=False)
            reply = replies.hold(request)
            if reply is not None:
                return replies.pack(reply)
        except Exception:  # noqa: BLE001
            pass
        return replies.TERMINATION_BYTES

    def probe(self, payload):
        """route_inference.Relay.warmup: route and render the fixture's configuration, start nothing."""
        request = msgpack.unpackb(payload, raw=False)
        found = route(request, wbc_embodiment=self.settings.wbc_embodiment, enabled=self.settings.enabled)
        if found is None:
            raise ValueError("hosted_probe_embodiment_not_served")
        self.check(names=(found.embodiment,))
        reply = replies.hold(request, arm_dof=EMBODIMENTS[found.embodiment]["arm_dof"],
                             effector_width=EMBODIMENTS[found.embodiment]["effector_width"])
        if reply is None:
            raise ValueError("hosted_probe_fixture_has_no_state")
        return replies.pack(reply)

    def check(self, names=None):
        """Render (never start) each served embodiment's configuration; raises on the first invalid one."""
        import tempfile
        from .episode import check_control_files
        results, guard = {}, None
        for name in names or (self.settings.enabled or tuple(EMBODIMENTS)):
            if name in ("g2_crsb_90d_wbc", "g2_crsb_90d_wbc_chassis") and name != self.settings.wbc_embodiment:
                continue
            runtime = EMBODIMENTS[name]["runtime"]
            with tempfile.TemporaryDirectory(prefix="hosted-check-") as tmp:
                config, record = render_config(self.settings, name, runtime, EMBODIMENTS[name]["task_prefixes"][0]
                                               + "check", Path(tmp), self.settings.port, host_guard=guard)
                guard = record["submission_guard"].get("host_guard", guard)  # one host scan for every robot
                check_control_files(config, self.settings.native_root)
            results[name] = record
        return results
