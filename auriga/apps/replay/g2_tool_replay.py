"""Offline G2 (RoboColiseum CoRobot) replay of a recorded run against a source tree.

A recorded Auriga RoboColiseum run is replayed without a simulator, model,
GPU, SAM service or network. The tree under test runs its own gateway path:
``Workbench.start`` (via ``runtime.supervision.start_with_shutdown``),
``evaluation.episode.wait_benchmark``, ``CodexSession``/``RecordedClient``,
``Harness``, ``RobotBackend`` and ``Bridge``. This file only plays the two
peers the tree talks to:

* the Codex app-server: every recorded ``codex-raw.jsonl`` message is fed to
  the tree's own ``RecordedClient`` reader in recorded order and at its
  recorded time (notifications, ``item/tool/call`` requests), and each request
  the tree sends (``initialize``, ``thread/start``, ``turn/start``, ...) gets
  the recorded response. Everything the tree sends (developer instructions,
  tool catalogue, task prompt, self-briefing input, continuation prompts, tool
  replies) is captured and compared;
* the native CoRobot client: one ``infer`` request per recorded capture,
  rebuilt from the recorded formal observations (robot state, archived RGB,
  exact uint16 depth, calibration, camera pose, ``episode_done``).
  ``end_pose.arm_base_link`` is not archived; it is reconstructed as vendor
  ``ik_solver`` FK of the 7 recorded arm joints with ``G2_NO_GRIPPER.urdf``.

``program_run`` sources run as real subprocesses of the tree's own
``ProgramRunner``. A virtual clock follows recorded timestamps. The transport
stops at the first outgoing row that differs from the recording (open loop).

Two comparisons are made. ``vs_recording`` compares with the recorded run
after the few normalisations listed in ``NORMALISATION``. ``compare`` (replay X
vs replay Y) compares raw digests with no normalisation at all, because two
replays share the virtual clock. Usage and guarantees:
docs/development/g2-tool-replay.md.

This module deliberately imports nothing from ``auriga`` at module level: the
driver may run from one checkout while the worker imports another tree.
"""
from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time as _real_time
import traceback
import types
import uuid as _real_uuid

SCHEMA = "auriga-g2-tool-replay-receipt-v2"
# Every stream is compared raw between two replays; see NORMALISATION for the
# recording comparison.
STREAMS = ("tool_replies", "codex_sent", "actions", "rows", "row_flags", "storage_encoding",
           "deadline_check", "egress")
# The only transformations applied before comparing with the *recording*.
# Replay-vs-replay comparison (``compare``) applies none of them.
NORMALISATION = {
    "program_finished_at": "top-level finished_at of a canonical JSON text item in a program_run reply -> '<utc>'; "
                           "the program's own compute time is real, not virtual.",
    "program_review_wait_s": "top-level review_wait_s of a canonical JSON text item in a program_run reply -> "
                             "'<duration>'; the recorded review start/end are only known to event resolution.",
    "client_request_id": "the id of a JSON-RPC request the tree sends to the app-server (SDK uuid4) -> "
                         "'<client-request>'; responses are matched by order.",
}
PROGRAM_VOLATILE_KEYS = {"finished_at": "<utc>", "review_wait_s": "<duration>"}
CAMERAS = ("head", "hand_left", "hand_right")
DEFAULT_CALL_TIMEOUT_S = 900.0
DEFAULT_EXPECT_TIMEOUT_S = 180.0
UNROUTABLE_ENDPOINT = "http://127.0.0.1:9"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def parse_utc(value):
    """Recorded ``utc_now()`` string -> POSIX seconds."""
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


# --------------------------------------------------------------------------
# Normalisation and comparison (pure; shared by driver, worker and tests)
# --------------------------------------------------------------------------

def normalise_reply(tool, reply):
    """Recording comparison of one tool reply: only NORMALISATION's program_run fields change.

    A text item is rewritten only when it is a JSON object serialised exactly
    canonically, so any change of key order, spacing or number formatting
    still differs.
    """
    if tool != "program_run" or not isinstance(reply, dict) or not isinstance(reply.get("contentItems"), list):
        return reply
    items = []
    for item in reply["contentItems"]:
        text = item.get("text") if isinstance(item, dict) else None
        if isinstance(text, str) and text[:1] == "{":
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict) and canonical(parsed) == text:
                parsed = {key: (PROGRAM_VOLATILE_KEYS[key] if key in PROGRAM_VOLATILE_KEYS and value is not None
                                else value) for key, value in parsed.items()}
                item = dict(item, text=canonical(parsed))
        items.append(item)
    return dict(reply, contentItems=items)


def normalise_sent(message):
    """Recording comparison of a client message: only the SDK request id changes."""
    if isinstance(message, dict) and "method" in message and "id" in message:
        return dict(message, id="<client-request>")
    return message


def json_diff(left, right, path="", ordered=True):
    """First differing JSON path with both values (truncated), or None; ``ordered`` also reports key order."""
    if type(left) is not type(right) and not (isinstance(left, (int, float)) and isinstance(right, (int, float))
                                              and type(left) is not bool and type(right) is not bool):
        return dict(path=path or "/", left=_clip(left), right=_clip(right), reason="type")
    if isinstance(left, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                return dict(path=f"{path}/{key}", left=_clip(left.get(key, "<absent>")),
                            right=_clip(right.get(key, "<absent>")), reason="key")
            found = json_diff(left[key], right[key], f"{path}/{key}", ordered)
            if found:
                return found
        if ordered and list(left) != list(right):
            return dict(path=path or "/", left=_clip(list(left)), right=_clip(list(right)), reason="key_order")
        return None
    if isinstance(left, list):
        for index, (a, b) in enumerate(zip(left, right)):
            found = json_diff(a, b, f"{path}/{index}", ordered)
            if found:
                return found
        if len(left) != len(right):
            return dict(path=path or "/", left=f"<list len {len(left)}>", right=f"<list len {len(right)}>", reason="length")
        return None
    if isinstance(left, str) and isinstance(right, str) and left != right:
        prefix = os.path.commonprefix([left, right])
        start = max(0, len(prefix) - 40)
        return dict(path=path or "/", left=_clip(left[start:]), right=_clip(right[start:]),
                    reason="text", common_prefix_chars=len(prefix))
    if left != right or type(left) is not type(right):
        return dict(path=path or "/", left=_clip(left), right=_clip(right), reason="value")
    return None


def _clip(value, limit=240):
    text = value if isinstance(value, str) else json.dumps(value)
    return text if len(text) <= limit else text[:limit] + f"...<{len(text)} chars>"


def max_numeric_difference(left, right):
    """Largest absolute difference between aligned numbers (None if shapes differ)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return 0.0 if left == right else None
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right))
    if isinstance(left, dict) and isinstance(right, dict) and set(left) == set(right):
        values = [max_numeric_difference(left[key], right[key]) for key in left]
    elif isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        values = [max_numeric_difference(a, b) for a, b in zip(left, right)]
    else:
        return 0.0 if left == right else None
    if any(value is None for value in values):
        return None
    return max(values, default=0.0)


def exact(value):
    """Byte-exact serialisation: key order, int/float and string bytes all count."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def first_divergence(left, right, *, limit=None, labels=None, ordered=True):
    """Compare two streams item by item and stop at the first difference.

    ``ordered`` (replay vs replay) compares the exact serialisation, so key
    order counts. The recording stores JSON-RPC messages and store bodies with
    sorted keys, so the recording comparison uses ``ordered=False``: object key
    order is ignored, while strings (including JSON text inside tool replies)
    still compare byte for byte.
    """
    serialise = exact if ordered else canonical
    count = min(len(left), len(right)) if limit is None else min(len(left), len(right), limit)
    for index in range(count):
        if serialise(left[index]) != serialise(right[index]):
            report = dict(index=index, diff=json_diff(left[index], right[index], ordered=ordered))
            delta = max_numeric_difference(left[index], right[index])
            if delta is not None:
                report["max_abs_numeric_difference"] = delta
            if labels is not None and index < len(labels):
                report["label"] = labels[index]
            return dict(matched=index, compared=count, identical=False, first_divergence=report,
                        left_count=len(left), right_count=len(right))
    complete = limit is None and len(left) == len(right)
    result = dict(matched=count, compared=count, identical=complete, first_divergence=None,
                  left_count=len(left), right_count=len(right))
    if limit is None and len(left) != len(right):
        result["first_divergence"] = dict(index=count, reason="stream_length", left_count=len(left), right_count=len(right))
    return result


def _key_order(value):
    """Every dict key path in document order (for detecting reordered but equal JSON)."""
    if isinstance(value, dict):
        for key, part in value.items():
            yield key
            yield from _key_order(part)
    elif isinstance(value, list):
        for part in value:
            yield from _key_order(part)


def stream_digests(items):
    return [hashlib.sha256(exact(item).encode()).hexdigest() for item in items]


# --------------------------------------------------------------------------
# Recording access (stdlib only; numpy only for depth reconstruction)
# --------------------------------------------------------------------------

class Recording:
    """Read-only view of one recorded case (policy store + codex-raw.jsonl).

    This mirrors ``core.storage.store.open_read_store`` (a sealed archive may
    still hold committed records in its WAL, so a private copy is read) without
    importing ``auriga``: the driver and the tree under test may differ.
    """

    def __init__(self, run_dir, case=None):
        self.run_dir = Path(run_dir).resolve()
        self.policy = self.run_dir / "policy" if (self.run_dir / "policy" / "events.sqlite").exists() else self.run_dir
        case_path = Path(case) if case else self.run_dir / "case.json"
        self.case = json.loads(case_path.read_text()) if case_path.exists() else {}
        self.manifest = json.loads((self.policy / "manifest.json").read_text())
        effective = self.policy / "effective_config.json"
        self.effective_config = (json.loads(effective.read_text()) if effective.exists()
                                 else self.manifest.get("effective_config"))
        self._copy = tempfile.TemporaryDirectory(prefix="g2-replay-recording-")
        for name in ("events.sqlite", "events.sqlite-wal"):
            source = self.policy / name
            if source.is_symlink():
                raise ValueError("database_symlink_denied")
            if source.exists():
                shutil.copyfile(source, Path(self._copy.name) / name)
        self.db = sqlite3.connect(Path(self._copy.name) / "events.sqlite")
        self.blobs = self.policy / "blobs"
        self._codex = None
        self._entries = None

    def close(self):
        self.db.close()
        self._copy.cleanup()

    # -- store tables ------------------------------------------------------
    def records(self, kind):
        return [(identifier, json.loads(body)) for identifier, body in self.db.execute(
            "SELECT id, body FROM records WHERE kind=? ORDER BY rowid", (kind,))]

    def record(self, kind, identifier):
        row = self.db.execute("SELECT body FROM records WHERE kind=? AND id=?", (kind, identifier)).fetchone()
        return json.loads(row[0]) if row else None

    def states(self, kind):
        return [(identifier, json.loads(body)) for identifier, body in self.db.execute(
            "SELECT id, body FROM state WHERE kind=? ORDER BY rowid", (kind,))]

    def state(self, kind, identifier, default=None):
        row = self.db.execute("SELECT body FROM state WHERE kind=? AND id=?", (kind, identifier)).fetchone()
        return json.loads(row[0]) if row else default

    def events(self, types=None):
        rows = self.db.execute("SELECT body FROM events ORDER BY seq")
        for (body,) in rows:
            event = json.loads(body)
            if types is None or event.get("type") in types:
                yield event

    def blob(self, reference):
        identifier = reference.removeprefix("artifact:")
        row = self.db.execute("SELECT body FROM artifacts WHERE id=?", (identifier,)).fetchone()
        if row is None:
            raise KeyError(reference)
        info = json.loads(row[0])
        data = (self.blobs / info["storage_key"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != info["sha256"]:
            raise ValueError("recorded_artifact_digest_mismatch:" + reference)
        return data

    def json_blob(self, reference):
        return json.loads(self.blob(reference))

    def elisions(self):
        """Recorded ``storage_elision`` rows (storage.progress_frames='exposed_only'), by observation id."""
        return {identifier: body for identifier, body in self.states("storage_elision")}

    def elided_artifacts(self):
        """Declared elided artifacts whose file is absent (a record may over-declare after a failed unlink)."""
        declared = {item.get("artifact_id") for body in self.elisions().values() for item in body.get("artifacts") or []}
        missing = set()
        for identifier in declared:
            row = self.db.execute("SELECT body FROM artifacts WHERE id=?", (identifier,)).fetchone()
            if row is not None and not (self.blobs / json.loads(row[0])["storage_key"]).exists():
                missing.add(identifier)
        return missing

    def elided_observations(self):
        """Observations with a ``storage_elision`` row, plus every observation whose RGB or
        depth artifact is elided (looked up by artifact, so one shared artifact cannot
        hide a reader of another observation from the substitution guard)."""
        result = set(self.elisions())
        elided = self.elided_artifacts()
        if elided:
            for identifier, bundle in self.records("observation"):
                if any((camera.get(key) or "").removeprefix("artifact:") in elided
                       for camera in bundle.get("cameras") or [] for key in ("rgb_ref", "depth_ref")):
                    result.add(bundle.get("observation_id") or identifier)
        return result

    # -- codex -----------------------------------------------------------
    def entries(self):
        """Every codex-raw.jsonl message, in recorded order, with its POSIX time."""
        if self._entries is None:
            self._entries = []
            with (self.policy / "codex-raw.jsonl").open() as stream:
                for line in stream:
                    entry = json.loads(line)
                    self._entries.append(dict(direction=entry.get("direction"), at=parse_utc(entry["received_at"]),
                                              message=entry.get("message") or {}))
        return self._entries

    def codex(self):
        """Recorded actor tool calls (arrival order), their sent replies, file edits and epoch marks."""
        if self._codex is not None:
            return self._codex
        thread = self.manifest.get("thread_id")
        calls, replies, marks, edits = [], {}, [], []
        with (self.policy / "codex-raw.jsonl").open() as stream:
            for line in stream:
                entry = json.loads(line)
                message = entry.get("message") or {}
                method = message.get("method")
                if entry.get("direction") == "received" and method == "item/tool/call":
                    calls.append(dict(rpc_id=message.get("id"), received_at=entry["received_at"],
                                      params=message["params"]))
                elif entry.get("direction") == "sent" and "result" in message and "method" not in message:
                    replies.setdefault(message.get("id"), message["result"])
                elif (entry.get("direction") == "received" and method == "item/completed"
                      and isinstance((message.get("params") or {}).get("item"), dict)
                      and message["params"]["item"].get("type") == "fileChange"
                      and message["params"]["item"].get("status") == "completed"):
                    for change in message["params"]["item"].get("changes") or []:
                        edits.append(dict(at=entry["received_at"], **change))
        raw = self.raw_tool_arguments()
        ordered = {}
        for call in calls:
            text = raw.get(call["params"].get("callId"))
            if text is None:
                continue
            try:
                value = json.loads(text)
            except ValueError:
                continue
            # codex-raw.jsonl is canonical (sorted keys); the handler saw the
            # model's key order, which error replies can echo.
            if (canonical(value) == canonical(call["params"].get("arguments"))
                    and list(_key_order(value)) != list(_key_order(call["params"]["arguments"]))):
                call["params"] = dict(call["params"], arguments=value)
                ordered[call["params"].get("callId")] = value
        call_ids = {call["rpc_id"] for call in calls}
        for event in self.events({"model.model_call_started", "codex.request_response_unknown"}):
            payload = event.get("payload") or {}
            if event["type"] == "model.model_call_started" and payload.get("endpoint") == "/responses/compact":
                marks.append(dict(at=event["occurred_at"], kind="responses_compact",
                                  value=payload.get("logical_call_id")))
            elif event["type"] == "codex.request_response_unknown" and payload.get("rpc_id") in call_ids:
                marks.append(dict(at=event["occurred_at"], kind="tool_reply_delivery_uncertain",
                                  value=payload.get("rpc_id")))
        self._codex = dict(calls=calls, replies=replies, marks=marks, thread_id=thread, edits=edits,
                           ordered_arguments=ordered, argument_order_restored=len(ordered))
        return self._codex

    def raw_tool_arguments(self):
        """Model-generated argument text per call id from the Codex rollout (key order kept)."""
        result = {}
        sessions = self.policy / "private" / "codex-home" / "sessions"
        for path in sorted(sessions.rglob("rollout-*.jsonl")) if sessions.is_dir() else ():
            with path.open(errors="replace") as stream:
                for line in stream:
                    if '"function_call"' not in line:
                        continue
                    try:
                        payload = (json.loads(line).get("payload") or {})
                    except ValueError:
                        continue
                    if payload.get("type") == "function_call" and isinstance(payload.get("arguments"), str):
                        result.setdefault(payload.get("call_id"), payload["arguments"])
        return result

    # -- native timeline --------------------------------------------------
    def bundles_by_capture(self):
        """Every recorded observation bundle per native capture (record order)."""
        captures = {}
        for _, bundle in self.records("observation"):
            if bundle.get("capture_id"):
                captures.setdefault(bundle["capture_id"], []).append(bundle)
        return captures

    def observations_by_capture(self):
        """First recorded observation bundle per native capture, in capture order."""
        captures = {}
        for _, bundle in self.records("observation"):
            capture = bundle.get("capture_id")
            if capture and capture not in captures:
                captures[capture] = bundle
        return sorted(captures.items(), key=lambda item: int(item[0].rsplit("-", 1)[1]))

    def native_request_times(self):
        """Native send time of every CoRobot request (``Sending payload`` lines), POSIX s.

        The native log is in the container's local time at millisecond
        resolution; its offset to UTC is the whole quarter hour that aligns the
        first request with the first published observation.
        """
        log = self.run_dir / "native-process.log"
        if not log.exists():
            return None
        pattern = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3})\S*\s.*Sending payload to server")
        stamps = []
        with log.open(errors="replace") as stream:
            for line in stream:
                match = pattern.match(line)
                if match:
                    naive = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                    stamps.append(naive.timestamp() + int(match.group(2)) / 1000)
        return stamps

    def capture_times(self):
        """Earliest observation.available wall time (POSIX s) per capture id."""
        capture_of = {identifier: body.get("capture_id") for identifier, body in self.records("observation")}
        times = {}
        for event in self.events({"observation.available"}):
            capture = capture_of.get((event.get("payload") or {}).get("observation_id"))
            if capture and capture not in times:
                times[capture] = parse_utc(event["occurred_at"])
        return times

    def recorded_rows(self):
        """Outgoing rows in dispatch order (row j answered native request j)."""
        rows, labels = [], []
        for action_id, receipt in self.records("action_receipt"):
            reference = receipt.get("dispatched_trace_ref")
            if not reference:
                continue
            for sample in self.json_blob(reference):
                rows.append(sample["command"])
                labels.append(dict(action_id=action_id, action_row=sample.get("row"), phase=sample.get("phase")))
        return rows, labels

    def native_action_count(self):
        for event in self.events({"environment.ended"}):
            reference = (event.get("payload") or {}).get("result_ref")
            if reference:
                return self.json_blob(reference).get("native_action_count")
        return None

    def program_timing(self):
        """Recorded wall times that set program and action clocks, plus admitted timeouts.

        Returns ``starts`` (program id -> program.started time), ``calls``
        (program call id -> first program.call_started time), ``actions``
        (tool_call_id -> first action.requested time), ``started``
        (tool_call_id -> first action.started), ``progress`` ((tool_call_id,
        executed_steps) -> action.progress time) and ``admissions`` (program
        call id -> timeout_s that ProgramRunner._action_timeout defaulted from
        the then remaining program wall time).
        """
        starts, calls, actions, defaulted, requested, started, progress = {}, {}, {}, {}, {}, {}, {}
        for event in self.events({"program.started", "program.call_started", "action.requested", "action.started",
                                  "action.progress"}):
            correlation, payload = event.get("correlation") or {}, event.get("payload") or {}
            at = parse_utc(event["occurred_at"])
            if event["type"] == "program.started":
                starts.setdefault(payload.get("job_id"), at)
            elif event["type"] == "program.call_started":
                identifier = correlation.get("tool_call_id")
                calls.setdefault(identifier, at)
                arguments = payload.get("arguments") or {}
                tool = payload.get("tool")
                if (identifier and "timeout_s" not in arguments and (tool == "robot_wait" or (
                        tool == "robot_action" and arguments.get("mode", "preview") in {"preview", "direct", "execute_if_clean"}))):
                    defaulted[identifier] = arguments.get("mode", "preview") if tool == "robot_action" else "wait"
            elif event["type"] == "action.started":
                started.setdefault(correlation.get("tool_call_id"), at)
            elif event["type"] == "action.progress":
                progress.setdefault((correlation.get("tool_call_id"), payload.get("executed_steps")), at)
            else:
                identifier = correlation.get("tool_call_id")
                actions.setdefault(identifier, at)
                requested.setdefault(identifier, (payload.get("request") or {}).get("timeout_s"))
        aliases = {identifier: body.get("original") for identifier, body in self.states("actor_id")}
        admissions = {}
        for identifier, mode in defaulted.items():
            value = None
            if mode == "preview":
                record = self.state("program_call", identifier) or {}
                for item in (record.get("result") or {}).get("contentItems", []):
                    match = re.search(r'"plan_id":"(plan_[0-9]+)"', item.get("text", ""))
                    if match:
                        plan = self.state("g2_plan", aliases.get(match.group(1)) or "") or {}
                        value = ((plan.get("actions") or [{}])[0]).get("timeout_s")
                        break
            else:
                value = requested.get(identifier)
            if type(value) in (int, float):
                admissions[identifier] = value
        return dict(starts=starts, calls=calls, actions=actions, started=started, progress=progress,
                    admissions=admissions)

    def post_terminal_stop(self):
        """The gateway's stop request id when it stopped motion/programs after the native terminal, else None.

        The benchmark loop calls ``Workbench.stop`` (``request_stop`` plus
        ``programs.cancel_all`` and the actor interrupt) once ``episode_done``
        is latched while a program or action is still active; it leaves
        ``action.stop_requested`` or ``program.cancelled`` after
        ``environment.ended``, and a ``run.stopped``/``run.unknown`` event
        naming the request id.
        """
        ended = stopped = False
        for event in self.events({"environment.ended", "action.stop_requested", "program.cancelled",
                                  "run.stopped", "run.unknown"}):
            if event["type"] == "environment.ended":
                ended = True
            elif ended and event["type"] in ("action.stop_requested", "program.cancelled"):
                stopped = True
            elif ended and stopped and event["type"] in ("run.stopped", "run.unknown"):
                return (event.get("payload") or {}).get("request_id") or "native_episode_ended"
        return "native_episode_ended" if stopped else None

    def actions(self):
        """Action requests with their receipts, in request order."""
        return [dict(action_id=action_id, request=request, receipt=self.record("action_receipt", action_id))
                for action_id, request in self.records("action_request")]

    def id_oracle(self):
        """Recorded uuid ids replayed for the prefixes that key caches, paths or the run identity.

        ``obs`` ids key the SAM ``segmented_surface`` cache, ``ep``/``env`` form
        the run identity and ``self-briefing`` names the helper's workspace
        (visible in its ``thread/start`` cwd). Every other ``new_id`` prefix is
        replaced by a deterministic counter.
        """
        briefing = [(event.get("payload") or {}).get("request_id") for event in self.events({"self_briefing.started"})]
        return {"ep": [self.manifest["episode_id"]], "env": [self.manifest["env_instance_id"]],
                "obs": [identifier for identifier, _ in self.records("observation")],
                "self-briefing": [value for value in briefing if value]}


def actor_source_digest(root):
    """sha256 over sorted (relative path, file sha256) of an actor-source snapshot, plus per-file digests."""
    root = Path(root)
    if not root.is_dir():
        return None
    entries = sorted((path.relative_to(root).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest())
                     for path in root.rglob("*") if path.is_file())
    return dict(sha256=sha256_text(canonical(entries)), files=len(entries), file_sha256=dict(entries))


# --------------------------------------------------------------------------
# Native request reconstruction (numpy; FK is injected)
# --------------------------------------------------------------------------

def depth_scale(clip_m):
    """The unique depth_scale_m whose ``float(65535*scale)`` equals the recorded clip."""
    candidates = [clip_m / 65535, round(clip_m / 65535, 12), 0.001, 0.0001]
    for scale in candidates:
        if float(65535 * scale) == clip_m:
            return scale
    raise ValueError("depth_scale_not_recoverable")


def raw_depth(npz_bytes, scale):
    """Recorded float32 depth npz -> the native little-endian uint16 bytes (exact or error)."""
    import numpy as np
    with np.load(io.BytesIO(npz_bytes)) as archive:
        depth, valid = archive["depth"], archive["valid"]
    raw = np.rint(depth.astype(np.float64) / scale)
    if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 65535:
        raise ValueError("depth_out_of_uint16_range")
    raw = raw.astype("<u2")
    forward = raw.astype(np.float32) * scale
    if forward.dtype != depth.dtype or not np.array_equal(forward, depth) or not np.array_equal(
            np.isfinite(forward) & (forward > 0), valid):
        raise ValueError("depth_inversion_not_exact")
    return raw.tobytes(), depth.shape


class VendorFK:
    """Native ``IKFKSolver.compute_eef``: vendor FK of float32 arm joints, arm_base_link frame."""

    def __init__(self, sdk_dir):
        import ik_solver
        sdk = Path(sdk_dir)
        urdf, config = sdk / "G2_NO_GRIPPER.urdf", sdk / "g2_solver.yaml"
        if not urdf.is_file() or not config.is_file():
            raise ValueError("g2_vendor_fk_files_missing")
        self.urdf_sha256 = hashlib.sha256(urdf.read_bytes()).hexdigest()
        self.solvers = []
        for part in (ik_solver.RobotPart.LEFT_ARM, ik_solver.RobotPart.RIGHT_ARM):
            solver = ik_solver.Solver(part=part, urdf_path=str(urdf), config_path=str(config))
            solver.set_debug_mode(False)
            self.solvers.append(solver)
        self.version = getattr(ik_solver, "__version__", None)

    def __call__(self, joints):
        import numpy as np
        from scipy.spatial.transform import Rotation
        result = {}
        for index, side in enumerate(("left_arm", "right_arm")):
            q = np.asarray(joints[7*index:7*(index+1)], dtype=np.float32)
            matrix = np.asarray(self.solvers[index].compute_fk(q), dtype=np.float64).reshape(4, 4)
            wxyz = Rotation.from_matrix(matrix[:3, :3]).as_quat()[[3, 0, 1, 2]]
            result[side] = dict(position=np.asarray(matrix[:3, 3], dtype=np.float64).tolist(),
                                orientation=np.asarray([wxyz[1], wxyz[2], wxyz[3], wxyz[0]], dtype=np.float64).tolist())
        return result


def _pose_matrix(pose):
    import numpy as np
    from scipy.spatial.transform import Rotation
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(pose["orientation"]).as_matrix()
    matrix[:3, 3] = pose["position"]
    return matrix


def fk_frame_check(requests):
    """Self-check: base_link @ inv(FK) must give one transform for both arms per capture."""
    import numpy as np
    worst_pair = worst_spread = 0.0
    first = None
    failures = []
    for index, request in enumerate(requests):
        poses = request["params"]["states"]["end_pose"]
        if "arm_base_link" not in poses:
            return dict(available=False, reason="arm_base_link_not_reconstructed")
        transforms = [_pose_matrix(poses["base_link"][side]) @ np.linalg.inv(_pose_matrix(poses["arm_base_link"][side]))
                      for side in ("left_arm", "right_arm")]
        pair = float(np.max(np.abs(transforms[0] - transforms[1])))
        worst_pair = max(worst_pair, pair)
        if not np.allclose(transforms[0], transforms[1], atol=1e-5, rtol=0):
            failures.append(index + 1)
        first = transforms[0] if first is None else first
        worst_spread = max(worst_spread, float(np.max(np.abs(transforms[0] - first))))
    return dict(available=True, captures=len(requests), max_left_right_transform_difference=worst_pair,
                max_transform_spread_across_captures=worst_spread, kinematics_tolerance=1e-5,
                captures_failing_tolerance=failures[:20], failing_count=len(failures))


def _calibration(recorded_cal, recorded_pose, name, camera, snapshot, scale):
    """Inverse of observation.convert's calibration checks for one camera."""
    entry = (recorded_cal or {}).get("cameras", {}).get(name)
    if camera.get("calibration_available") is False or entry is None or not entry.get("available"):
        reason = camera.get("calibration_unavailable_reason") or (entry or {}).get("unavailable_reason")
        if reason == "formal_rgb_calibration_snapshot_mismatch":
            return dict(available=True, snapshot_id=snapshot + "-calibration")
        if reason == "formal_calibration_invalid":
            return dict(available=True, snapshot_id=snapshot, fx=-1.0, fy=1.0, cx=0.0, cy=0.0,
                        optical_to_frame=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        if reason in (None, "formal_calibration_unavailable"):
            return {}
        return dict(available=False, reason=reason)
    k = entry["K"]
    value = dict(available=True, fx=k[0][0], fy=k[1][1], cx=k[0][2], cy=k[1][2],
                 distortion=list(entry.get("distortion", {}).get("coefficients", [])),
                 optical_to_frame=recorded_pose["cameras"][name]["T_world_camera"],
                 snapshot_id=snapshot, frame="base_link")
    if scale is not None:
        value["depth_scale_m"] = scale
    return value


def _retained_pixels(recording, captures):
    """Per capture index and camera: the first bundle camera whose RGB / depth was retained.

    Several bundles can share one capture (the terminal observation re-converts
    the last progress payload), so an elided progress frame is often rebuilt
    exactly from its terminal twin. Only a capture with no retained bundle for a
    camera needs a substitute (see ``_substitute``).
    """
    elided = recording.elided_artifacts()
    if not elided:
        return None
    every = recording.bundles_by_capture()
    retained = []
    for capture, _ in captures:
        cameras = {}
        for bundle in every.get(capture, []):
            for camera in bundle.get("cameras") or []:
                slot = cameras.setdefault(camera["camera_id"], {})
                for key in ("rgb_ref", "depth_ref"):
                    reference = camera.get(key)
                    if reference and key not in slot and reference.removeprefix("artifact:") not in elided:
                        slot[key] = camera
        retained.append(cameras)
    return dict(elided=elided, retained=retained)


def _substitute(retention, index, name, key, match):
    """Nearest capture (earlier first on ties) whose retained ``key`` of camera ``name`` satisfies ``match``."""
    retained = retention["retained"]
    for distance in range(1, len(retained)):
        for position in (index - distance, index + distance):
            if 0 <= position < len(retained):
                camera = retained[position].get(name, {}).get(key)
                if camera is not None and match(camera):
                    return position, camera
    return None, None


def build_requests(recording, fk=None):
    """One CoRobot ``infer`` request per recorded capture 1..N+1, plus diagnostics.

    A recording made with ``storage.progress_frames='exposed_only'`` lacks the
    pixels of elided progress frames. Each such capture is rebuilt from a
    retained bundle of the same capture when one exists (exact), otherwise from
    the nearest retained frame of the same camera and size (RGB) or of the same
    shape and clip (depth), and with zero depth when none exists; robot state,
    calibration and pose are always the recorded ones. These substitutions are
    listed in ``request_reconstruction.substituted`` and the worker fails closed
    on any read of an elided observation (``substituted_frames``).
    """
    captures = recording.observations_by_capture()
    total = len(captures)
    numbers = [int(capture.rsplit("-", 1)[1]) for capture, _ in captures]
    if numbers != list(range(1, total + 1)):
        raise ValueError("recorded_captures_not_contiguous")
    task_name = recording.case.get("task_name") or recording.manifest.get("task") or "replay"
    requests, diagnostics = [], dict(captures=total, depth_inversions=0, depth_unavailable=0,
                                     calibration_unavailable=0, rgb_encodings={})
    encodings = diagnostics["rgb_encodings"]
    retention = _retained_pixels(recording, captures)
    substituted = dict(rgb_exact=0, rgb_nearest=0, depth_exact=0, depth_nearest=0, depth_zero=0,
                       captures=[]) if retention else None
    for index, (capture, bundle) in enumerate(captures, start=1):
        state = recording.json_blob(bundle["robot_state_ref"])
        cameras = {camera["camera_id"]: camera for camera in bundle["cameras"]}
        first = bundle["cameras"][0]
        calibration = recording.json_blob(first["calibration_ref"]) if first.get("calibration_ref") else None
        pose = recording.json_blob(first["pose_sample_ref"]) if first.get("pose_sample_ref") else None
        arms = state["arms"]
        states = dict(arm_joint_states=list(arms["left"]["q_rad"]) + list(arms["right"]["q_rad"]),
                      gripper_states=[arms["left"]["gripper"]["q_rad"][0], arms["right"]["gripper"]["q_rad"][0]])
        for field, key, part in (("waist_joint_states", "waist", "q_rad"), ("head_joint_states", "head", "q_rad"),
                                 ("chassis_states", "chassis", "pose_xyyaw")):
            if key in state:
                states[field] = list(state[key][part])
        end_pose = dict(base_link={side + "_arm": dict(position=list(arms[side]["ee_pose"]["position_m"]),
                                                      orientation=list(arms[side]["ee_pose"]["quaternion_xyzw"]))
                                   for side in ("left", "right")})
        if fk is not None:
            end_pose["arm_base_link"] = fk(states["arm_joint_states"])
        states["end_pose"] = end_pose
        images = {}
        snapshot = f"replay-snapshot-{index}"
        changed = []
        for name in CAMERAS:
            camera = cameras[name]
            source = camera
            if retention and camera["rgb_ref"].removeprefix("artifact:") in retention["elided"]:
                source = retention["retained"][index - 1].get(name, {}).get("rgb_ref")
                if source is not None:
                    substituted["rgb_exact"] += 1
                else:
                    position, source = _substitute(retention, index - 1, name, "rgb_ref",
                        lambda other: (other["width"], other["height"]) == (camera["width"], camera["height"]))
                    if source is None:
                        raise ValueError("elided_rgb_without_retained_frame:" + capture + ":" + name)
                    substituted["rgb_nearest"] += 1
                    changed.append(dict(camera=name, kind="rgb", source_capture=captures[position][0]))
            rgb = recording.blob(source["rgb_ref"])
            encodings[hashlib.sha256(rgb).hexdigest()] = source.get("image_encoding")
            scale = depth_scale(camera["depth_clip_m"][1]) if camera.get("depth_clip_m") else None
            images[name] = dict(image_data=rgb, encoding="JPEG", width=camera["width"], height=camera["height"],
                                snapshot_id=snapshot,
                                calibration=_calibration(calibration, pose, name, camera, snapshot, scale))
            if not images[name]["calibration"].get("available"):
                diagnostics["calibration_unavailable"] += 1
            if camera.get("depth_ref") and retention and camera["depth_ref"].removeprefix("artifact:") in retention["elided"]:
                source = retention["retained"][index - 1].get(name, {}).get("depth_ref")
                if source is not None:
                    substituted["depth_exact"] += 1
                else:
                    position, source = _substitute(retention, index - 1, name, "depth_ref",
                        lambda other: (other.get("depth_shape"), other.get("depth_clip_m"))
                        == (camera.get("depth_shape"), camera.get("depth_clip_m")))
                if source is not None:
                    data, shape = raw_depth(recording.blob(source["depth_ref"]), scale)
                    if source is not retention["retained"][index - 1].get(name, {}).get("depth_ref"):
                        substituted["depth_nearest"] += 1
                        changed.append(dict(camera=name, kind="depth", source_capture=captures[position][0]))
                else:
                    shape = tuple(camera["depth_shape"])
                    data = bytes(2 * shape[0] * shape[1])
                    substituted["depth_zero"] += 1
                    changed.append(dict(camera=name, kind="depth", source_capture=None))
                images[name + "_depth"] = dict(image_data=data, encoding="RAW_UINT16", width=shape[1],
                                               height=shape[0], snapshot_id=snapshot)
                diagnostics["depth_inversions"] += 1
            elif camera.get("depth_ref"):
                data, shape = raw_depth(recording.blob(camera["depth_ref"]), scale)
                images[name + "_depth"] = dict(image_data=data, encoding="RAW_UINT16", width=shape[1],
                                               height=shape[0], snapshot_id=snapshot)
                diagnostics["depth_inversions"] += 1
            elif camera.get("depth_available") is False:
                diagnostics["depth_unavailable"] += 1
                reason = camera.get("depth_unavailable_reason")
                if reason == "formal_rgb_depth_snapshot_mismatch":
                    images[name + "_depth"] = dict(image_data=b"", encoding="RAW_UINT16", width=camera["width"],
                                                   height=camera["height"], snapshot_id=snapshot + "-depth")
                elif reason == "formal_rgb_depth_dimensions_mismatch":
                    images[name + "_depth"] = dict(image_data=b"", encoding="RAW_UINT16", width=camera["width"] + 1,
                                                   height=camera["height"], snapshot_id=snapshot)
                elif reason == "formal_depth_bytes_or_scale_invalid":
                    images[name + "_depth"] = dict(image_data=b"", encoding="RAW_UINT16", width=camera["width"],
                                                   height=camera["height"], snapshot_id=snapshot)
        params = dict(robot_type="G2_omnipicker", task_name=task_name, episode_idx=0,
                      episode_done=index == total, prompt=bundle.get("task_instruction") or "",
                      states=states, images=images)
        requests.append(dict(method="infer", params=params))
        if changed:
            substituted["captures"].append(dict(capture=capture, cameras=changed))
    if substituted is not None:
        substituted["captures_substituted"] = len(substituted["captures"])
        substituted["captures"] = substituted["captures"][:20]
        diagnostics["substituted"] = substituted
    return requests, diagnostics




# --------------------------------------------------------------------------
# Worker: virtual clock, deterministic ids, transport, clock seams
# --------------------------------------------------------------------------

class VirtualClock:
    """Recorded wall time; ``monotonic`` is wall time offset, never decreasing."""

    def __init__(self, start):
        self.lock = threading.Lock()
        self.base = self.now = float(start)

    def set(self, value):
        with self.lock:
            if value > self.now:
                self.now = float(value)

    def time(self):
        with self.lock:
            return self.now

    def monotonic(self):
        with self.lock:
            return 10000.0 + (self.now - self.base)

    def utc_now(self):
        return datetime.fromtimestamp(self.time(), timezone.utc).isoformat().replace("+00:00", "Z")


class TimeShim(types.ModuleType):
    """``time`` module whose clocks read the virtual clock; sleeps stay real."""

    def __init__(self, clock):
        super().__init__("time")
        self._clock = clock
        self.monotonic = clock.monotonic
        self.perf_counter = clock.monotonic
        self.time = clock.time
        self.monotonic_ns = lambda: int(clock.monotonic() * 1e9)
        self.perf_counter_ns = self.monotonic_ns
        self.time_ns = lambda: int(clock.time() * 1e9)

    def __getattr__(self, name):
        return getattr(_real_time, name)


class DeterministicIds:
    """``new_id`` replacement: recorded ids for oracle prefixes, then a counter digest."""

    def __init__(self, oracle=None, seed="w5-g2-replay"):
        self.lock = threading.Lock()
        self.oracle = {key: list(value) for key, value in (oracle or {}).items()}
        self.counters = {}
        self.seed = seed

    def __call__(self, prefix):
        with self.lock:
            count = self.counters.get(prefix, 0)
            self.counters[prefix] = count + 1
            queue = self.oracle.get(prefix, ())
            if count < len(queue):
                return queue[count]
            return f"{prefix}-{hashlib.sha256(f'{self.seed}|{prefix}|{count}'.encode()).hexdigest()[:32]}"



class UuidShim(types.ModuleType):
    """``uuid`` module whose ``uuid1/uuid4`` are deterministic counters; everything else is real."""

    def __init__(self, seed="w5-g2-replay-uuid"):
        super().__init__("uuid")
        self._lock = threading.Lock()
        self._count = 0
        self._seed = seed
        self.uuid4 = self._next
        self.uuid1 = self._next

    def _next(self, *_args, **_kwargs):
        with self._lock:
            self._count += 1
            count = self._count
        return _real_uuid.UUID(bytes=hashlib.sha256(f"{self._seed}|{count}".encode()).digest()[:16], version=4)

    def __getattr__(self, name):
        return getattr(_real_uuid, name)


class Patches:
    """Rebind clock, id and uuid helpers in every loaded ``auriga`` module of the tree under test.

    Both module references (``import time``, ``import uuid``) and function
    references (``from time import monotonic``, ``from uuid import uuid4``)
    are rebound; ``core.contracts.new_id``/``utc_now`` references are rebound
    wherever they were imported.
    """

    def __init__(self, clock, ids):
        self.shim, self.clock, self.ids = TimeShim(clock), clock, ids
        self.uuid = UuidShim()
        self.originals = None
        self.functions = {id(_real_time.monotonic): self.shim.monotonic, id(_real_time.time): self.shim.time,
                          id(_real_time.perf_counter): self.shim.perf_counter,
                          id(_real_time.monotonic_ns): self.shim.monotonic_ns, id(_real_time.time_ns): self.shim.time_ns,
                          id(_real_uuid.uuid4): self.uuid.uuid4, id(_real_uuid.uuid1): self.uuid.uuid1}
        self.rebound = dict(modules=0, functions=0)

    def apply(self):
        contracts = sys.modules["auriga.core.contracts"]
        if self.originals is None:
            self.originals = (contracts.new_id, contracts.utc_now)
        new_id, utc_now = self.originals
        for name, module in list(sys.modules.items()):
            if not (name == "auriga" or name.startswith("auriga.")) or module is None:
                continue
            values = vars(module)
            if values is globals():
                continue  # this replay module itself (e.g. when the tree under test contains it)
            for attribute, value in list(values.items()):
                if value is _real_time:
                    setattr(module, attribute, self.shim)
                    self.rebound["modules"] += 1
                elif value is _real_uuid:
                    setattr(module, attribute, self.uuid)
                    self.rebound["modules"] += 1
                elif value is new_id:
                    setattr(module, attribute, self.ids)
                elif value is utc_now:
                    setattr(module, attribute, self.clock.utc_now)
                elif callable(value) and id(value) in self.functions and value in (
                        _real_time.monotonic, _real_time.time, _real_time.perf_counter, _real_time.monotonic_ns,
                        _real_time.time_ns, _real_uuid.uuid4, _real_uuid.uuid1):
                    setattr(module, attribute, self.functions[id(value)])
                    self.rebound["functions"] += 1


def import_tree_modules(tree):
    """Import every auriga module of the tree once so lazy imports are patched too."""
    package = Path(tree) / "auriga"
    failures = []
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(Path(tree)).with_suffix("")
        parts = relative.parts
        if parts[-1] == "__main__" or "tests" in parts:
            continue
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        if name.startswith("auriga.apps.replay.g2_tool_replay"):
            continue
        try:
            __import__(name)
        except BaseException as error:  # optional integrations may be absent offline
            failures.append(dict(module=name, error=type(error).__name__))
    return failures


class ReplayTransport(threading.Thread):
    """Plays the native CoRobot client: one recorded request per answered row."""

    def __init__(self, bridge, requests, times, recorded_rows, clock):
        super().__init__(name="g2-replay-transport", daemon=True)
        self.bridge, self.requests, self.times = bridge, requests, times
        self.recorded_rows, self.clock = recorded_rows, clock
        self.rows, self.flags, self.consumed = [], [], 0
        self.divergence = self.error = None
        self.finished = None
        self.on_terminal = None
        self.done = threading.Event()

    def run(self):
        from_bridge = sys.modules["auriga.robot.backends.robocoliseum.protocol"]
        try:
            # One sequential connection per episode, as Server._handle opens it.
            self.bridge.connect()
            for index, request in enumerate(self.requests):
                self.clock.set(self.times[index])
                more = self.bridge.receive(request)
                self.consumed = index + 1
                if not more:
                    self.bridge.terminal_reply()
                    self.finished = "native_terminal_request_consumed"
                    if self.on_terminal is not None:
                        self.on_terminal()
                    return
                try:
                    reply = self.bridge.next_command()
                except from_bridge.BridgeError as error:
                    self.finished = "bridge_closed_while_waiting:" + str(error)
                    return
                result = reply["result"]
                # need_depth is not in the recorded dispatch trace: it is its
                # own stream (row_flags), compared between replays.
                row = {key: value for key, value in result.items() if key != "need_depth"}
                self.flags.append({"need_depth": result.get("need_depth", "<absent>")})
                self.rows.append(row)
                position = len(self.rows) - 1
                if position >= len(self.recorded_rows):
                    self.divergence = dict(row_index=position, reason="row_beyond_recorded_rows")
                elif canonical(row) != canonical(self.recorded_rows[position]):
                    # The dispatch trace is stored with sorted keys: key order is
                    # not recorded (replays compare it in the rows stream).
                    self.divergence = dict(row_index=position, reason="row_differs",
                                           diff=json_diff(self.recorded_rows[position], row, ordered=False),
                                           max_abs_numeric_difference=max_numeric_difference(
                                               self.recorded_rows[position], row))
                if self.divergence is not None:
                    # Later recorded observations no longer follow from this row.
                    self.finished = "stopped_at_first_row_divergence"
                    self.bridge.close()
                    return
                self.bridge.mark_sent()
            self.finished = "recorded_requests_exhausted"
        except BaseException as error:
            self.error = f"{type(error).__name__}: {error}"
            self.finished = "transport_error"
        finally:
            self.done.set()


def remaining_for_admission(timeout_s, reserve=5.0):
    """Remaining program time R that makes 48603cc's admission yield exactly ``timeout_s``.

    ``ProgramRunner._action_timeout`` returns ``min(default, R - reserve - margin)``
    with ``margin = 6 if R >= 20 else 1``. Inverting the recorded value
    ulp-exactly reproduces it whether or not the declared default clipped it.
    """
    import math
    for margin in (6.0, 1.0):
        guess = timeout_s + reserve + margin
        if (guess >= 20.0) != (margin == 6.0):
            continue
        candidates = [guess]
        up = down = guess
        for _ in range(16):
            up, down = math.nextafter(up, math.inf), math.nextafter(down, -math.inf)
            candidates += [up, down]
        for value in candidates:
            if (value >= 20.0) == (margin == 6.0) and value - reserve - margin == timeout_s:
                return value
    return None



def install_program_clock(clock, timing, emit):
    """Class-level seams on the tree's ProgramRunner/Harness/Store: recorded program and action times.

    * ``ProgramRunner.run`` starts each program at its recorded program.started time;
    * ``ProgramRunner.dispatch`` advances to each inner call's recorded start;
    * ``ProgramRunner._action_timeout`` sees the recorded remaining program time
      when the recording shows that the timeout was defaulted from it. The
      tree's own remaining time at that moment is emitted to ``deadline_check``
      (compared raw between replays), so deadline and review-wait accounting
      changes stay visible;
    * ``Harness.execute`` starts each action at its recorded action.requested time, and
      ``RobotBackend.execute`` (which takes its deadline before emitting
      action.started) at the recorded action.started time;
    * ``Harness.publish_observation`` publishes each capture at its recorded first
      observation.available time, and ``Store.event('action.progress')`` happens at
      its recorded time: the backend's loop-head deadline check follows it directly.
    The clock never moves backwards. The returned ``hits`` count how often each
    seam matched a recorded time; a seam with recorded times and no hit means
    the tree changed the identity formula it relies on (receipt
    ``clock_hooks_unmatched``).
    """
    runner = sys.modules["auriga.runtime.programs.runner"]
    harness_module = sys.modules["auriga.runtime.harness"]
    digest = sys.modules["auriga.core.contracts"].digest
    local = threading.local()
    lock = threading.Lock()
    hits = dict(program_start=0, program_call=0, admission=0, action_requested=0, action_started=0,
                publication=0, progress=0)
    expected = dict(program_start=len(timing["starts"]), program_call=len(timing["calls"]),
                    admission=len(timing["admissions"]), action_requested=len(timing["actions"]),
                    action_started=len(timing.get("started") or {}), publication=len(timing.get("publications") or {}),
                    progress=len(timing.get("progress") or {}))

    def hit(name):
        with lock:
            hits[name] += 1
    remaining = {key: remaining_for_admission(value) for key, value in timing["admissions"].items()}
    remaining = {key: value for key, value in remaining.items() if value is not None}
    Runner, Harness = runner.ProgramRunner, harness_module.Harness
    original_run, original_dispatch = Runner.run, Runner.dispatch
    original_timeout, original_remaining = Runner._action_timeout, runner.program_remaining
    original_execute, original_publish = Harness.execute, Harness.publish_observation
    Backend = sys.modules["auriga.robot.backends.robocoliseum.backend"].RobotBackend
    original_backend_execute = Backend.execute
    Store = sys.modules["auriga.core.storage.store"].Store
    original_event = Store.event
    progress = timing.get("progress") or {}
    publications = timing.get("publications") or {}

    def run(self, arguments, correlation):
        if isinstance(arguments, dict) and arguments.get("operation", "start") == "start" and not correlation.get("program_id"):
            try:
                identifier = "program-" + digest([correlation["thread_id"], correlation["turn_id"], correlation["tool_call_id"]])[:24]
            except KeyError:
                identifier = None
            if identifier in timing["starts"]:
                hit("program_start")
                clock.set(timing["starts"][identifier])
        return original_run(self, arguments, correlation)

    def dispatch(self, entry, value):
        operation = value.get("operation_id") if isinstance(value, dict) else None
        local.call = None
        if isinstance(operation, str) and operation:
            local.call = entry["job_id"] + "-" + digest(operation)[:16]
            if local.call in timing["calls"]:
                hit("program_call")
                clock.set(timing["calls"][local.call])
        return original_dispatch(self, entry, value)

    def action_timeout(self, entry, tool, arguments):
        call = getattr(local, "call", None)
        override = remaining.get(call)
        if override is None or "timeout_s" in arguments:
            return original_timeout(self, entry, tool, arguments)
        hit("admission")
        try:
            own = original_remaining(entry)
        except Exception as error:  # the tree's own accounting is reported, never guessed
            own = "error:" + type(error).__name__
        emit("deadline_check", dict(call=call, tool=tool, injected_remaining_s=override, tree_remaining_s=own))
        local.remaining = override
        try:
            return original_timeout(self, entry, tool, arguments)
        finally:
            local.remaining = None

    def program_remaining(entry):
        override = getattr(local, "remaining", None)
        return override if override is not None else original_remaining(entry)

    def execute(self, action, correlation=None, **kwargs):
        call = (correlation or {}).get("tool_call_id")
        at = timing["actions"].get(call)
        if at is not None:
            hit("action_requested")
            clock.set(at)
        local.action_started = timing.get("started", {}).get(call)
        try:
            return original_execute(self, action, correlation, **kwargs)
        finally:
            local.action_started = None

    def backend_execute(self, action, *args, **kwargs):
        at = getattr(local, "action_started", None)
        if at is not None:
            hit("action_started")
            clock.set(at)
        return original_backend_execute(self, action, *args, **kwargs)

    def publish_observation(self, raw, *args, **kwargs):
        at = publications.get((raw or {}).get("capture_id")) if isinstance(raw, dict) else None
        if at is not None:
            hit("publication")
            clock.set(at)
        return original_publish(self, raw, *args, **kwargs)

    def event(self, event_type, payload, correlation=None, *args, **kwargs):
        if event_type == "action.progress" and isinstance(payload, dict):
            at = progress.get(((correlation or {}).get("tool_call_id"), payload.get("executed_steps")))
            if at is not None:
                hit("progress")
                clock.set(at)
        return original_event(self, event_type, payload, correlation, *args, **kwargs)

    Runner.run, Runner.dispatch, Runner._action_timeout = run, dispatch, action_timeout
    runner.program_remaining = program_remaining
    Harness.execute, Harness.publish_observation = execute, publish_observation
    Backend.execute = backend_execute
    Store.event = event
    return dict(expected=expected, hits=hits, admissions_inverted=len(remaining))


def install_storage_encoding(passthrough, emit):
    """Run the tree's storage re-encode on every archived frame, but store the archived bytes.

    The native JPEG was re-encoded once (``storage=True``) before archival, so
    the archive holds that output, not the native input. The harness's own
    ``publish_observation`` still decides to re-encode and calls the tree's
    ``encode_image``; its output digest and metadata go to the
    ``storage_encoding`` stream (compared between replays, and its parameters
    with the recorded ``image_encoding``), while the archived bytes and their
    recorded metadata are stored, so later model-visible images stay
    comparable with the recording.
    """
    harness_module = sys.modules["auriga.runtime.harness"]
    images_module = sys.modules["auriga.core.storage.images"]
    holder = harness_module if callable(vars(harness_module).get("encode_image")) else images_module
    original = holder.encode_image
    counts = dict(passthrough=0, other=0)

    def encode_image(source, settings, *, storage=False, **kwargs):
        key = hashlib.sha256(source).hexdigest() if storage and isinstance(source, bytes) else None
        if key in passthrough:
            data, metadata = original(source, settings, storage=storage, **kwargs)
            counts["passthrough"] += 1
            emit("storage_encoding", dict(source_sha256=key, output_sha256=hashlib.sha256(data).hexdigest(),
                                          output_metadata=metadata))
            return source, deepcopy(passthrough[key])
        counts["other"] += 1
        return original(source, settings, storage=storage, **kwargs)
    holder.encode_image = encode_image
    return dict(module=holder.__name__, counts=counts)


def install_substitution_guard(elided):
    """Fail closed on reads of observations whose pixels the recording did not retain.

    A recording made with ``storage.progress_frames='exposed_only'`` keeps the
    pixels of every frame its tree exposed (aliased for the actor) before the
    frame's action had ended. If the tree under test reads an elided frame - its
    observation record, its scene-store import, ``Harness.current_observation``
    returning it, or the actor scrubber aliasing its id - it would see rebuilt
    pixels, so every such read is counted (receipt ``substituted_frames``,
    ``vs_recording.replay_substituted_frame_read``) instead of passing silently.
    """
    Store = sys.modules["auriga.core.storage.store"].Store
    Harness = sys.modules["auriga.runtime.harness"].Harness
    Presentation = sys.modules["auriga.core.presentation.actor_presentation"].ActorPresentation
    Scene = sys.modules["auriga.perception.scene.store"].SceneStore
    report = dict(observations=len(elided), reads=0, first_reads=[])
    lock = threading.Lock()

    def seen(via, identifier):
        if identifier in elided:
            with lock:
                report["reads"] += 1
                if len(report["first_reads"]) < 10:
                    report["first_reads"].append(dict(via=via, observation_id=identifier))
    original_read, original_current = Store.read, Harness.current_observation
    original_alias, original_scene = Presentation._id_alias, Scene.observation

    def read(self, kind, identifier):
        if kind == "observation":
            seen("store_read", identifier)
        return original_read(self, kind, identifier)

    def current_observation(self):
        bundle = original_current(self)
        seen("current_observation", (bundle or {}).get("observation_id"))
        return bundle

    def id_alias(self, value, *args, **kwargs):
        seen("actor_alias", value)
        return original_alias(self, value, *args, **kwargs)

    def scene_observation(self, identity, observation_id):
        seen("scene_observation", observation_id)
        return original_scene(self, identity, observation_id)
    Store.read, Harness.current_observation = read, current_observation
    Presentation._id_alias, Scene.observation = id_alias, scene_observation
    return report


def install_sam_oracle(recorded):
    """Serve recorded SAM results in their recorded first-computation order, never ahead of it.

    ``recorded`` is the ordered list of (key, result) of the recorded
    ``segmented_surface`` cache. A key is served when it is the next one the
    recording computed, or was already served (a later cache hit). Anything
    else misses the cache and reaches the unroutable SAM endpoint, so it shows
    as a divergence instead of a hit from the future.
    """
    Store = sys.modules["auriga.core.storage.store"].Store
    original = Store.read_state
    values = dict(recorded)
    pending = [key for key, _ in recorded]
    served, report = set(), dict(served=0, repeated=0, out_of_order=0, unknown=0)
    lock = threading.Lock()

    def read_state(self, kind, identifier, default=None):
        if kind != "segmented_surface":
            return original(self, kind, identifier, default)
        with lock:
            if identifier in served:
                report["repeated"] += 1
                return deepcopy(values[identifier])
            if pending and pending[0] == identifier:
                pending.pop(0)
                served.add(identifier)
                report["served"] += 1
                return deepcopy(values[identifier])
            report["out_of_order" if identifier in values else "unknown"] += 1
        return original(self, kind, identifier, default)
    Store.read_state = read_state
    return report


def remap_config(document, *, recorded_tree, tree, recorded_genie, genie, run_root, memory_root):
    """Recorded deployment paths -> replay paths; services -> unroutable; nothing else changes."""
    replacements = [(prefix, target) for prefix, target in ((recorded_tree, tree), (recorded_genie, genie)) if prefix]
    replacements.sort(key=lambda item: -len(item[0]))

    def walk(value):
        if isinstance(value, dict):
            return {key: walk(part) for key, part in value.items()}
        if isinstance(value, list):
            return [walk(part) for part in value]
        if isinstance(value, str):
            for prefix, target in replacements:
                if value == prefix or value.startswith(prefix.rstrip("/") + "/"):
                    return str(target) + value[len(prefix.rstrip("/")):]
        return value
    result = walk(deepcopy(document))
    result.setdefault("run", {}).update(run_dir=str(run_root), resume=False, replay=False)
    result.setdefault("features", {})["grasp_memory_dir"] = str(memory_root)
    rc = result.setdefault("robocoliseum", {})
    if rc.get("sam_endpoint"):
        rc["sam_endpoint"] = UNROUTABLE_ENDPOINT
    for key in ("vggt_endpoint",):
        if result["features"].get(key):
            result["features"][key] = UNROUTABLE_ENDPOINT
    return result


def deep_merge(base, overrides):
    result = deepcopy(base)
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def request_arrival_times(published, native):
    """Per-capture request arrival: native send time when the log covers every capture.

    Publication (observation.available) happens after decoding and archival,
    tens of ms after the request arrived. A deadline inside that window is
    only reproducible with the native send time, which is never later than
    publication; it is clamped to it and kept non-decreasing.
    """
    known = [value for value in published if value is not None]
    if native and len(native) == len(published) and published[0] is not None:
        offset = round((published[0] - native[0]) / 900.0) * 900.0
        times, last = [], None
        for send, publish in zip(native, published):
            value = send + offset
            if publish is not None:
                value = min(value, publish)
            if last is not None:
                value = max(value, last)
            times.append(value)
            last = value
        leads = [publish - value for value, publish in zip(times, published) if publish is not None]
        return times, dict(source="native_log_send_time", utc_offset_s=offset,
                           max_publication_lead_s=round(max(leads, default=0.0), 6))
    times, last = [], min(known) if known else 0.0
    for value in published:
        last = value if value is not None and value >= last else last
        times.append(last)
    return times, dict(source="observation_available", native_log_requests=len(native) if native else None,
                       captures=len(published))


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def apply_unified_diff(text, diff):
    """Apply a Codex fileChange ``update`` diff (bare unified hunks) exactly, or raise."""
    lines = text.splitlines(keepends=True)
    hunks, current = [], None
    for raw in diff.splitlines(keepends=True):
        header = _HUNK.match(raw)
        if header:
            current = dict(start=int(header.group(1)), old=[], new=[])
            hunks.append(current)
        elif current is None or raw.startswith("\\"):
            continue
        elif raw[:1] == " ":
            current["old"].append(raw[1:])
            current["new"].append(raw[1:])
        elif raw[:1] == "-":
            current["old"].append(raw[1:])
        elif raw[:1] == "+":
            current["new"].append(raw[1:])
        elif raw in ("\n", ""):
            current["old"].append("\n")
            current["new"].append("\n")
    if not hunks:
        raise ValueError("diff_without_hunks")
    result, cursor = [], 0
    for hunk in hunks:
        old = hunk["old"]
        candidates = [hunk["start"] - 1] + [index for index in range(cursor, len(lines) + 1)]
        normalised = [line.rstrip("\n") for line in old]
        for index in candidates:
            if index < cursor or index + len(old) > len(lines):
                continue
            if [line.rstrip("\n") for line in lines[index:index + len(old)]] == normalised:
                break
        else:
            raise ValueError("diff_context_mismatch")
        result.extend(lines[cursor:index])
        result.extend(hunk["new"])
        cursor = index + len(old)
    result.extend(lines[cursor:])
    return "".join(result)


class WorkspaceHistory:
    """Actor-workspace files as of each recorded tool call, rebuilt from fileChange items.

    Codex ``fileChange`` items carry full content for ``add`` and unified
    hunks for ``update``. Files first created by ``add`` are replayed forward
    from that content; files only updated are rebuilt backwards from their
    end-of-run version. Shell writes (commandExecution) are not reproducible,
    so those files keep their end-of-run version; reconstruction failures
    are reported, never guessed.
    """

    def __init__(self, edits, root):
        self.root = Path(root)
        self.edits = [edit for edit in edits if str(edit.get("path", "")).startswith(str(self.root) + "/")]
        self.position = 0
        self.failures = []
        self.files = {}
        for path in sorted({edit["path"] for edit in self.edits}):
            changes = [edit for edit in self.edits if edit["path"] == path]
            kind = (changes[0].get("kind") or {}).get("type")
            if kind == "add":
                self.files[path] = None  # absent before its recorded creation
            else:
                try:
                    content = Path(path).read_text()
                    for change in reversed(changes):
                        if (change.get("kind") or {}).get("type") != "update":
                            raise ValueError("unsupported_change_kind")
                        content = apply_unified_diff(content, _reverse_diff(change["diff"]))
                    self.files[path] = content
                except (OSError, ValueError, UnicodeDecodeError) as error:
                    self.failures.append(dict(path=Path(path).name, phase="initial", reason=str(error)))
                    self.files.pop(path, None)

    def start(self):
        for path, content in self.files.items():
            self._write(path, content)

    def advance(self, until):
        """Apply every edit completed before ``until`` (POSIX s)."""
        while self.position < len(self.edits) and parse_utc(self.edits[self.position]["at"]) < until:
            edit = self.edits[self.position]
            self.position += 1
            path, kind = edit["path"], (edit.get("kind") or {}).get("type")
            if path not in self.files:
                continue
            try:
                if kind == "add":
                    content = edit.get("diff") or ""
                elif kind == "delete":
                    content = None
                else:
                    content = apply_unified_diff(self.files[path] or "", edit.get("diff") or "")
                self.files[path] = content
                self._write(path, content)
            except (OSError, ValueError) as error:
                self.failures.append(dict(path=Path(path).name, phase="replay", reason=str(error)))
                self.files.pop(path, None)

    @staticmethod
    def _write(path, content):
        target = Path(path)
        if content is None:
            if target.exists():
                target.unlink()
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)

    def summary(self):
        return dict(edits=len(self.edits), files=len(self.files), failures=self.failures)


def _reverse_diff(diff):
    out = []
    for raw in diff.splitlines(keepends=True):
        header = _HUNK.match(raw)
        if header:
            old_start, old_count, new_start, new_count = header.groups()
            out.append(f"@@ -{new_start}{',' + new_count if new_count is not None else ''} "
                       f"+{old_start}{',' + old_count if old_count is not None else ''} @@\n")
        elif raw[:1] == "-":
            out.append("+" + raw[1:])
        elif raw[:1] == "+":
            out.append("-" + raw[1:])
        else:
            out.append(raw)
    return "".join(out)



class WorkspaceSeeder:
    """End-of-run actor-workspace files that no replayed step recreates, released at their mtime.

    Files written by shell commands (``commandExecution``) are not
    reproducible. Each recorded end-of-run file not covered by a ``fileChange``
    history is copied into the replay workspace once the virtual clock passes
    its recorded modification time, and only if the replay has not written it
    by then (replayed programs recreate their own outputs). A file is thus
    never visible before its recorded last write: programs that probe for
    future files fail as they would have, and files later rewritten outside
    the replay (e.g. the 2026-11-09 incident rewrite of one case's actor
    files, mtime after the run) are never used as input.
    """

    def __init__(self, source, target, exclude=()):
        self.source, self.target = Path(source), Path(target)
        excluded = {str(path) for path in exclude}
        self.files = []
        if self.source.is_dir():
            for path in self.source.rglob("*"):
                if path.is_symlink() or not path.is_file():
                    continue
                relative = path.relative_to(self.source)
                if str(self.target / relative) in excluded:
                    continue
                self.files.append((path.stat().st_mtime, relative.as_posix()))
        self.files.sort()
        self.position = 0
        self.report = dict(files=len(self.files), seeded=0, already_written=0, failures=[])

    def advance(self, until):
        while self.position < len(self.files) and self.files[self.position][0] <= until:
            _, relative = self.files[self.position]
            self.position += 1
            destination = self.target / relative
            try:
                if destination.exists():
                    self.report["already_written"] += 1
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.source / relative, destination)
                self.report["seeded"] += 1
            except OSError as error:
                self.report["failures"].append(dict(path=relative, reason=type(error).__name__))

    def summary(self):
        return dict(self.report, never_released=len(self.files) - self.position)


LANDLOCK_WRITE_RIGHTS = sum(1 << bit for bit in (1, 4, 5, 6, 7, 8, 9, 10, 11, 12))  # ABI 1 write/create/remove


def write_guard(paths):
    """Landlock: this process and its children (program subprocesses) may write only under ``paths``.

    Reads stay unrestricted. ABI 1 mediates writes, creation, removal and
    renames, but not ``truncate(2)``, ``utime``, ``chmod`` or xattrs; the
    read-only bind mounts of the private namespace cover those for the
    recorded archive. Returns ``active=False`` with ``reason`` when the kernel
    has no Landlock (``available=False``) or when setting it up failed
    (``available=True``); the worker refuses to run in the second case.
    """
    import ctypes
    import platform
    if platform.machine() not in ("x86_64", "aarch64"):
        return dict(active=False, available=False, reason="unsupported_architecture")
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 1:
        return dict(active=False, available=False, reason="landlock_unavailable")

    class Ruleset(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]
    ruleset = libc.syscall(444, ctypes.byref(Ruleset(LANDLOCK_WRITE_RIGHTS)), ctypes.sizeof(Ruleset), 0)
    if ruleset < 0:
        return dict(active=False, available=True, reason="landlock_ruleset_failed")
    try:
        for item in paths:
            path = Path(item)
            if not path.exists():
                continue
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                allowed = LANDLOCK_WRITE_RIGHTS if path.is_dir() else 1 << 1
                if libc.syscall(445, ruleset, 1, ctypes.byref(PathRule(allowed, fd)), 0) < 0:
                    return dict(active=False, available=True, reason="landlock_rule_failed:" + str(path))
            finally:
                os.close(fd)
        if libc.prctl(38, 1, 0, 0, 0) < 0 or libc.syscall(446, ruleset, 0) < 0:
            return dict(active=False, available=True, reason="landlock_restrict_failed")
    finally:
        os.close(ruleset)
    return dict(active=True, available=True, abi=abi, writable_roots=len(paths))


def guard_verdict(guard, namespace):
    """Fail closed: a namespace is required, and Landlock must be active wherever the kernel has it."""
    if not namespace:
        return "write_protection_requires_private_namespace"
    if not guard.get("active") and guard.get("available", True):
        return "landlock_available_but_not_active:" + str(guard.get("reason"))
    return None



# --------------------------------------------------------------------------
# Codex app-server playback (the tree's own CodexSession/RecordedClient run)
# --------------------------------------------------------------------------

class FakeAppServerProcess:
    """Stands in for the native app-server process; nothing is started."""

    def __init__(self, *args, **kwargs):
        self.args, self.pid, self.returncode = (args[0] if args else None), 0, None
        self.stdin = self.stdout = self.stderr = None

    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0

    def terminate(self):
        return None

    kill = terminate

    def send_signal(self, _signal):
        return None


class SubprocessShim(types.ModuleType):
    """``subprocess`` for the tree's codex module: only ``Popen`` (the app-server launch) is faked."""

    def __init__(self):
        super().__init__("subprocess")
        self.Popen = FakeAppServerProcess

    def __getattr__(self, name):
        return getattr(subprocess, name)


class OfflineModelProxy:
    """Fallback when the tree's ModelRequestProxy cannot be built offline (reported, no egress probe)."""
    transport_id = "g2-replay-offline-proxy"
    image_context_epoch = None
    model_wait_seconds = 0.0
    transport_blocked = False
    blocked_error = None
    limit_notified = False
    request_count = attempt_count = 0
    last_activity_at = None
    request_context = request_projection = None

    def register_thread(self, *_args, **_kwargs):
        return None

    unregister_thread = cancel_thread = cancel_pending = close = register_thread


class ReplayTerminal:
    """``features.terminal`` attaches a TUI to the app-server; it is not model-visible and is not started."""

    def __init__(self, *_args, **_kwargs):
        self.session_id = "g2-replay-terminal"
        self.process = types.SimpleNamespace(pid=0)
        self.thread_id = None

    async def start(self, *_args, **_kwargs):
        return None

    async def close(self):
        return None

    def status(self):
        return dict(state="g2_replay_not_started")


class ReplayAppServer:
    """Recorded codex-raw.jsonl played to every RecordedClient the tree creates.

    Each request a client sends gets the recorded response of the recorded
    request at the same position (all clients, in order); a different method
    is a divergence. Notifications and server requests are fed by the driver.
    """

    def __init__(self, entries, emit):
        self.emit = emit
        self.requests = [entry["message"] for entry in entries
                         if entry["direction"] == "sent" and "method" in entry["message"] and "id" in entry["message"]]
        self.responses = {}
        for entry in entries:
            message = entry["message"]
            if entry["direction"] == "received" and "method" not in message and "id" in message:
                self.responses.setdefault(message["id"], message)
        self.cond = threading.Condition()
        self.sent, self.clients, self.replies = [], [], {}
        self.request_count = 0
        self.thread_owner, self.request_owner = {}, {}
        self.divergence = None
        self.tool_calls = 0
        self.on_client_message = self.on_tool_reply = None
        self.transport = None

    def register(self, client):
        with self.cond:
            self.clients.append(client)
            self.cond.notify_all()
            return len(self.clients) - 1

    def fail(self, report):
        with self.cond:
            if self.divergence is None:
                self.divergence = report
            self.cond.notify_all()

    def client_wrote(self, client, payload):
        index = client._replay_index
        if "method" not in payload:
            with self.cond:
                self.replies[(index, payload.get("id"))] = deepcopy(payload)
            return
        with self.cond:
            self.sent.append(dict(client=index, message=deepcopy(payload)))
            self.cond.notify_all()
        if self.on_client_message is not None:
            self.on_client_message(client, payload)
        if "id" not in payload:
            return
        with self.cond:
            position = self.request_count
            self.request_count += 1
        recorded = self.requests[position] if position < len(self.requests) else None
        response = None
        if recorded is not None and recorded.get("method") == payload.get("method"):
            answer = self.responses.get(recorded.get("id"))
            if answer is not None:
                self.request_owner[recorded["id"]] = index
                response = dict(deepcopy(answer), id=payload["id"])
                result = answer.get("result")
                thread = (result.get("thread") or {}).get("id") if isinstance(result, dict) and isinstance(result.get("thread"), dict) else None
                if thread:
                    self.thread_owner[thread] = index
        if response is None:
            self.fail(dict(reason="client_request_without_recorded_response", request_index=position,
                           method=payload.get("method"), recorded_method=(recorded or {}).get("method")))
            response = dict(id=payload["id"], error=dict(code=-32603, message="g2_replay_no_recorded_response"))
        client._router.route_response(response)

    def tool_call(self, client, message):
        params = message.get("params") or {}
        transport = self.transport
        before = len(transport.rows) if transport else None
        client._reply_request(message)
        with self.cond:
            reply = self.replies.pop((client._replay_index, message.get("id")), None)
            self.tool_calls += 1
        entry = dict(rpc_id=message.get("id"), client=client._replay_index, tool=params.get("tool"),
                     call_id=params.get("callId"), reply=(reply or {}).get("result"), delivered=reply is not None,
                     rows=[before, len(transport.rows) if transport else None])
        if transport is not None and (transport.divergence is not None or transport.error is not None):
            entry["during_row_divergence"] = True
        self.emit("tool_reply", entry)
        if self.on_tool_reply is not None and reply is not None:
            self.on_tool_reply(client, message, reply.get("result"))

    def wait_sent(self, count, timeout):
        deadline = _real_time.monotonic() + timeout
        with self.cond:
            while len(self.sent) < count and self.divergence is None:
                left = deadline - _real_time.monotonic()
                if left <= 0:
                    return False
                self.cond.wait(min(left, 1.0))
            return len(self.sent) >= count

    def summary(self):
        return dict(clients=len(self.clients), client_messages_sent=len(self.sent), requests_sent=self.request_count,
                    requests_recorded=len(self.requests), tool_calls=self.tool_calls, divergence=self.divergence)


def replay_client_class(base, server):
    """Subclass of the tree's RecordedClient whose transport is the recorded app-server."""

    class ReplayClient(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._replay_cond = threading.Condition()
            self._replay_inbox = []
            self._replay_waiting = False
            self._replay_closed = False
            self._replay_index = server.register(self)

        def start(self):
            if self._reader_thread is None:
                self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True,
                                                       name=f"g2-replay-codex-reader-{self._replay_index}")
                self._reader_thread.start()

        def close(self):
            self._runtime_version = None
            with self._replay_cond:
                self._replay_closed = True
                self._replay_cond.notify_all()

        def _submit_request(self, message):
            # Serialised in recorded order; the live client runs pure read
            # tools concurrently.
            if message.get("method") == "item/tool/call":
                return server.tool_call(self, message)
            return self._reply_request(message)

        def _replay_next(self):
            with self._replay_cond:
                self._replay_waiting = True
                self._replay_cond.notify_all()
                while not self._replay_inbox and not self._replay_closed:
                    self._replay_cond.wait()
                if not self._replay_inbox:
                    raise ConnectionError("g2_replay_client_closed")
                message = self._replay_inbox.pop(0)
                self._replay_waiting = False
            return message

        def replay_feed(self, message, timeout):
            """Deliver one message and wait until the reader has fully handled it."""
            deadline = _real_time.monotonic() + timeout
            with self._replay_cond:
                self._replay_inbox.append(message)
                self._replay_waiting = False
                self._replay_cond.notify_all()
                while self._replay_inbox or not self._replay_waiting:
                    reader = self._reader_thread
                    if reader is not None and not reader.is_alive():
                        return False
                    left = deadline - _real_time.monotonic()
                    if left <= 0:
                        return False
                    self._replay_cond.wait(min(left, 0.5))
            return True
    return ReplayClient


def install_codex_replay(server, codex_module, evidence_module):
    base = codex_module.RecordedClient
    client_class = replay_client_class(base, server)
    sdk = codex_module.CodexClient
    original_write, original_read = sdk._write_message, sdk._read_message

    def write(self, payload):
        if isinstance(self, client_class):
            return server.client_wrote(self, payload)
        return original_write(self, payload)

    def read(self):
        if isinstance(self, client_class):
            return self._replay_next()
        return original_read(self)
    sdk._write_message, sdk._read_message = write, read
    # The pinned SDK names its requests with uuid4; a counter makes the sent
    # stream comparable between replays (the recording comparison drops them).
    sdk_module = sys.modules.get(sdk.__module__)
    if sdk_module is not None and getattr(sdk_module, "uuid", None) is _real_uuid:
        sdk_module.uuid = UuidShim(seed="w5-g2-replay-sdk-request")
    codex_module.RecordedClient = client_class
    if evidence_module is not None and getattr(evidence_module, "RecordedClient", None) is base:
        evidence_module.RecordedClient = client_class
    codex_module.require_codex_version = lambda: None
    codex_module.subprocess = SubprocessShim()
    return client_class


def replay_prepare(codex_module, provider, listeners, report):
    """``CodexSession._prepare`` without credentials, provider config or processes.

    It publishes the same pre-request ledgers, builds the tree's
    ModelRequestProxy with the same projection/context hooks (never started:
    nothing is forwarded), snapshots the actor source like the live run and
    binds the app-server socket path so ``start`` proceeds. A tree whose
    CodexSession has the shared builders (``_model_proxy_arguments``,
    ``_publish_actor_source``) gets its relay arguments and snapshot from
    them, with no upstream, credentials, route failover, ledger callback or
    metrics file; an older tree gets the arguments its own ``_prepare`` passed.
    """
    def legacy_proxy_arguments(self, limit, recovery):
        # Trees from before CodexSession._model_proxy_arguments: what their live _prepare passed.
        return dict(
            upstream_auth_headers=None, max_requests=limit, request_timeout_s=None,
            max_retries=codex_module.DEFAULT_MAX_RETRIES, on_event=None,
            image_reuse=self.image_settings["reuse_exact_images"],
            image_trim=self.image_settings["trim_oversized_requests"],
            max_inline_images=self.image_settings["trim_max_inline_images"],
            transport_recovery=recovery, recovery_gate=self._transport_recovery_block,
            request_context=self._task_decision_context, request_projection=self._present_model_request,
            **(dict(request_repair=self._repair_tool_namespaces)
               if getattr(self.config.model, "compaction_tool_namespaces", False) else {}),
            # The backend's relay options (factory.model_relay_options); a tree from before them has none.
            **getattr(self, "relay_options", {}),
            on_limit=lambda _event: self.model_limit_reached.set(), metrics_path=None)

    def prepare(self, expected_identity=None):
        self._prepare_ipc()
        for path in (self.actor_dir, self.codex_home, self.private / "tmp"):
            path.mkdir(parents=True, exist_ok=True)
        self.private.chmod(0o700)
        limit = self.config.model.max_completed_responses
        recovery = self.config.model.transport_recovery.to_dict()
        self.model_limit_reached.clear()
        self.store.set_state("runtime", "model_requests", dict(
            completed_calls=0, http_attempt_count=0, counting=getattr(codex_module, "MODEL_COMPLETION_COUNTING", None),
            limit=limit, transport_recovery=dict(policy=recovery)))
        self.store.set_state("runtime", "model_image_policy", dict(
            enabled=self.image_settings["reuse_exact_images"], policy=getattr(codex_module, "IMAGE_REUSE_POLICY", None),
            compaction="unchanged", oversized_trim=self.image_settings["trim_oversized_requests"],
            max_inline_images=self.image_settings["trim_max_inline_images"]))
        try:
            shared = getattr(self, "_model_proxy_arguments", None)
            arguments = (shared(remaining=limit, recovery=recovery, on_event=None, upstream_auth_headers=None,
                                route_failover=None, metrics_path=None)
                         if shared is not None else legacy_proxy_arguments(self, limit, recovery))
            self.model_proxy = codex_module.ModelRequestProxy(UNROUTABLE_ENDPOINT, **arguments)
            report["model_proxy"] = "tree_model_request_proxy_not_started"
        except Exception as error:
            self.model_proxy = OfflineModelProxy()
            report["model_proxy"] = "offline_fallback:" + type(error).__name__ + ":" + str(error)[:200]
        self.native_config = {}
        self.cli_executable = Path("/nonexistent/g2-replay-codex")
        self.env = {"PATH": os.defpath, "LANG": "C.UTF-8", "HOME": str(self.actor_dir),
                    "CODEX_HOME": str(self.codex_home), "TMPDIR": str(self.private / "tmp")}
        self.account_ca_bytes = None
        publish = getattr(self, "_publish_actor_source", None)
        if publish is not None:
            publish()
        else:
            codex_module.snapshot_actor_source(self.private / "actor-source")
        self.command_prefix, self.command = [], ["g2-replay-app-server"]
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(self.socket_path))
        listener.listen(1)
        listeners.append(listener)
        return provider
    return prepare


class EgressProbe:
    """X-vs-Y check of the tree's model-request egress (Responses projection, decision context, image reuse/trim).

    Request bodies are not archived (only their digests), so a synthetic
    Responses request is assembled after every actor turn start and tool
    reply from what the tree itself sent (developer instructions, tool
    catalogue, turn input, the model's tool calls and the replayed replies)
    and pushed through the tree's own proxy pipeline (``request_context`` ->
    ``request_projection`` -> ``_prepare_responses_body``). The digests are
    compared between replays only.
    """

    def __init__(self, emit):
        self.emit, self.session = emit, None
        self.history, self.tools, self.count = [], [], 0

    def _actor(self, client):
        return self.session is not None and getattr(self.session, "client", None) is client

    def on_client_message(self, client, payload):
        if not self._actor(client):
            return
        method, params = payload.get("method"), payload.get("params") or {}
        if method in ("thread/start", "thread/resume"):
            text = params.get("developerInstructions")
            self.history = ([dict(type="message", role="developer", content=[dict(type="input_text", text=text)])]
                            if isinstance(text, str) else [])
            self.tools = self._wire_tools(params.get("dynamicTools") or [])
        elif method == "turn/start":
            for item in params.get("input") or []:
                if isinstance(item, dict) and item.get("type") == "text":
                    self.history.append(dict(type="message", role="user",
                                             content=[dict(type="input_text", text=item.get("text"))]))
            self.compute("/responses")

    def on_tool_reply(self, client, message, result):
        if not self._actor(client):
            return
        params = message.get("params") or {}
        call = dict(type="function_call", name=params.get("tool"), call_id=params.get("callId"),
                    arguments=json.dumps(params.get("arguments"), ensure_ascii=False))
        if params.get("namespace"):
            call["namespace"] = params["namespace"]
        output = []
        for item in (result or {}).get("contentItems") or []:
            if item.get("type") == "inputText":
                output.append(dict(type="input_text", text=item.get("text")))
            elif item.get("type") == "inputImage":
                output.append(dict(type="input_image", image_url=item.get("imageUrl")))
            else:
                output.append(deepcopy(item))
        self.history += [call, dict(type="function_call_output", call_id=params.get("callId"), output=output)]
        self.compute("/responses")

    @staticmethod
    def _wire_tools(dynamic):
        tools = [dict(type="function", name=tool.get("name"), description=tool.get("description", ""), strict=False,
                      parameters=deepcopy(tool.get("inputSchema", {})))
                 for tool in dynamic if tool.get("type") != "namespace"]
        for entry in dynamic:
            if entry.get("type") == "namespace":
                tools.append(dict(type="namespace", name=entry.get("name"), description=entry.get("description"),
                                  tools=[dict(type="function", name=tool.get("name"),
                                              description=tool.get("description", ""), strict=False,
                                              defer_loading=True, parameters=deepcopy(tool.get("inputSchema", {})))
                                         for tool in entry.get("tools", [])]))
        return tools

    def compute(self, endpoint):
        session = self.session
        proxy = getattr(session, "model_proxy", None)
        self.count += 1
        record = dict(index=self.count, endpoint=endpoint, input_items=len(self.history))
        if not hasattr(proxy, "_prepare_responses_body"):
            record["error"] = "model_proxy_unavailable"
            self.emit("egress", record)
            return
        identity = dict(native_thread_id=session.thread_id, source="actor", endpoint=endpoint,
                        logical_call_id=f"g2-replay-egress:{self.count}")
        try:
            request = dict(model=session.model, instructions="", input=self.history, tools=self.tools,
                           tool_choice="auto", parallel_tool_calls=True, store=False, stream=True)
            if proxy.request_context is not None:
                request = proxy.request_context(request, dict(identity))
            if proxy.request_projection is not None:
                request = proxy.request_projection(request)
            body = json.dumps(request, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
            if endpoint == "/responses":
                _, body = proxy._prepare_responses_body(dict(identity=identity), request, body)
            record.update(sha256=hashlib.sha256(body).hexdigest(), body_bytes=len(body))
        except Exception as error:
            record["error"] = type(error).__name__ + ":" + str(error)[:200]
        self.emit("egress", record)


# --------------------------------------------------------------------------
# Worker: runs inside the tree under test, in the private namespace
# --------------------------------------------------------------------------

def _readonly(path):
    try:
        return bool(os.statvfs(path).f_flag & os.ST_RDONLY)
    except OSError:
        return False


def reset_inherited_signals():
    """Undo signal dispositions inherited from the launcher.

    Older util-linux ``unshare --fork`` ignores SIGINT/SIGTERM before forking,
    and ignored dispositions survive ``exec``: every program subprocess would
    then ignore the SIGTERM that ProgramRunner sends on cancellation (and be
    SIGKILLed 2 s later instead). Returns the signals that were ignored.
    """
    import signal
    ignored = []
    for name, handler in (("SIGTERM", signal.SIG_DFL), ("SIGINT", signal.default_int_handler),
                          ("SIGHUP", signal.SIG_DFL), ("SIGQUIT", signal.SIG_DFL)):
        number = getattr(signal, name)
        if signal.getsignal(number) == signal.SIG_IGN:
            ignored.append(name)
            signal.signal(number, handler)
    return ignored


def worker_main(spec_path):
    inherited_ignored = reset_inherited_signals()
    spec = json.loads(Path(spec_path).read_text())
    tree = Path(spec["tree"]).resolve()
    out = Path(spec["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    scratch = Path(spec["scratch"])
    scratch.mkdir(parents=True, exist_ok=True)
    # Never write bytecode into the tree under test (it may be a frozen checkout).
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    # SQLite picks the first *accessible* of /var/tmp, /usr/tmp, /tmp for its
    # temp files; Landlock does not mediate access(2), so pin it to the writable one.
    os.environ["SQLITE_TMPDIR"] = tempfile.gettempdir()
    # Short private socket directory for CodexSession (sockaddr_un length).
    xdg = Path(tempfile.mkdtemp(prefix="g2x-", dir="/tmp"))
    xdg.chmod(0o700)
    os.environ["XDG_RUNTIME_DIR"] = str(xdg)
    writable = [out, scratch, Path(tempfile.gettempdir()), Path("/dev"), xdg]
    for key in ("replay_root", "memory_root"):
        if spec.get(key):
            # Bind-mounted scratch directories at the recorded paths (private namespace).
            writable.append(Path(spec[key]))
    guard = write_guard(writable)
    protected = spec.get("protected") or []
    summary = dict(status="running", inherited_ignored_signals_reset=inherited_ignored, write_guard=dict(guard, isolation=spec.get("isolation"), protected=len(protected),
                                                      protected_readonly=sum(_readonly(path) for path in protected)))
    lock = threading.Lock()
    stream = (out / "streams.jsonl").open("w")

    def emit(kind, value):
        line = exact(dict(stream=kind, value=value)) + "\n"
        with lock:
            stream.write(line)
            stream.flush()

    def finish(status, **extra):
        summary.update(status=status, **extra)
        with lock:
            stream.close()
        (out / "worker.json").write_text(canonical(summary) + "\n")

    refusal = guard_verdict(guard, spec.get("namespace"))
    if refusal is None and summary["write_guard"]["protected_readonly"] != len(protected):
        refusal = "protected_paths_not_readonly"
    if refusal is not None:
        finish("refused", error=refusal)
        return 4

    watchdog = {"deadline": None, "label": None}

    def watch():
        while True:
            _real_time.sleep(1)
            deadline = watchdog["deadline"]
            if deadline is not None and _real_time.monotonic() > deadline:
                try:
                    finish("replay_hang", hang_at=watchdog["label"], threads=sorted(t.name for t in threading.enumerate()))
                finally:
                    # PID 1 of the private PID namespace: every program
                    # subprocess dies with it.
                    os._exit(3)
    threading.Thread(target=watch, name="g2-replay-watchdog", daemon=True).start()

    sys.path.insert(0, str(tree))
    import auriga
    if not Path(auriga.__file__).resolve().is_relative_to(tree):
        raise RuntimeError("tree_under_test_not_imported:" + auriga.__file__)
    recording = Recording(spec["run_dir"], spec.get("case"))
    listeners = []
    try:
        codex = recording.codex()
        entries = recording.entries()
        recorded_policy = Path(spec["recorded_policy"])
        actor_dir = str(recorded_policy / "actor")
        summary["argument_order_restored"] = codex.get("argument_order_restored", 0)
        summary["programs_reading_actor_workspace"] = [
            call["rpc_id"] for call in codex["calls"] if call["params"].get("tool") == "program_run"
            and actor_dir in json.dumps(call["params"].get("arguments"))]
        captures = recording.observations_by_capture()
        capture_times = recording.capture_times()
        published = [capture_times.get(capture) for capture, _ in captures]
        times, summary["capture_clock"] = request_arrival_times(published, recording.native_request_times())
        clock = VirtualClock(min(times[:1] + [entry["at"] for entry in entries[:1]]))
        ids = DeterministicIds(recording.id_oracle())
        import_failures = import_tree_modules(tree)
        patches = Patches(clock, ids)
        patches.apply()
        summary["module_import_failures"] = import_failures

        fk = None
        if spec.get("ik_sdk") and not spec.get("no_fk"):
            fk = VendorFK(spec["ik_sdk"])
            summary["fk"] = dict(urdf_sha256=fk.urdf_sha256, ik_solver_version=fk.version)
        requests, diagnostics = build_requests(recording, fk)
        rgb_encodings = diagnostics.pop("rgb_encodings")
        summary["request_reconstruction"] = diagnostics
        summary["fk_frame_check"] = fk_frame_check(requests)
        recorded_rows, _ = recording.recorded_rows()

        from auriga.core.config import Config
        from auriga.robot.backends.robocoliseum import protocol as protocol_module
        from auriga.robot.backends.robocoliseum import backend as backend_module
        from auriga.apps.gateway import workbench as workbench_module
        from auriga.cortex.session import codex as codex_module
        from auriga.runtime import harness as harness_module
        try:
            from auriga.cortex.session import codex_evidence_agent as evidence_module
        except ImportError:
            evidence_module = None
        from auriga.runtime.supervision import start_with_shutdown
        from auriga.apps.evaluation.episode import wait_benchmark

        root = Path(spec["replay_root"])
        memory = Path(spec["memory_root"]) if spec.get("memory_root") else scratch / "memory"
        document = remap_config(recording.effective_config, recorded_tree=spec.get("recorded_tree"), tree=tree,
                                recorded_genie=spec.get("recorded_genie"), genie=spec.get("genie_root"),
                                run_root=root, memory_root=memory)
        document = deep_merge(document, spec.get("overrides") or {})
        config = Config.from_dict(document)

        summary["storage_encoding"] = install_storage_encoding(
            {key: value for key, value in rgb_encodings.items() if value}, emit)
        elided_observations = recording.elided_observations()
        if elided_observations:
            summary["substituted_frames"] = install_substitution_guard(elided_observations)
        timing = recording.program_timing()
        timing["publications"] = capture_times
        clock_hooks = install_program_clock(clock, timing, emit)
        sam = install_sam_oracle(recording.states("segmented_surface"))
        server = ReplayAppServer(entries, emit)
        probe = EgressProbe(emit)
        server.on_client_message, server.on_tool_reply = probe.on_client_message, probe.on_tool_reply
        install_codex_replay(server, codex_module, evidence_module)
        workbench_module.Terminal = ReplayTerminal
        recorded_codex_state = recording.state("runtime", "codex") or {}

        bridge = protocol_module.Bridge()
        transport = ReplayTransport(bridge, requests, times, recorded_rows, clock)
        server.transport = transport
        transport.start()
        run = config.run
        backend = backend_module.RobotBackend(config=config, run_dir=root / "private" / "robot", task=run.task,
                                              seed=run.seed, layout_id=run.layout_id, gpu_id=run.gpu,
                                              observation_profile=config.features.observation_profile, bridge=bridge)
        workbench = workbench_module.Workbench(root, robot=backend, config=config)
        harness = workbench.harness
        workbench.session._prepare = types.MethodType(
            replay_prepare(codex_module, recorded_codex_state.get("provider"), listeners, summary), workbench.session)
        probe.session = workbench.session
        patches.apply()
        gateway = dict(started=threading.Event(), finished=None, error=None, loop=None, done=None, stop=None,
                       emulated_stop=None)
        stop_reason = recording.post_terminal_stop()
        if stop_reason:
            # The gateway stops the policy (server.py: Workbench.stop) once the
            # benchmark wait sees the native terminal; live, that is a 50 ms
            # poll after it. The replay runs the tree's own Workbench.stop at
            # the fixed point where the terminal request has been consumed, and
            # holds the transport until its synchronous part (request_stop,
            # programs.cancel_all) has run, so program cancellation races are
            # the same in every replay.
            # Live, the stop always ran before the terminal capture was
            # published (the native side answers ~100 ms later) and a
            # cancelled program was killed before its in-flight call
            # returned. The replay publishes the terminal capture only after
            # the stop and the kill, so its receipts are those of the recording.
            terminal_capture = captures[-1][0] if captures else None
            published_gate = threading.Event()
            inner_publish = harness_module.Harness.publish_observation

            def gated_publish(self, raw, *args, **kwargs):
                if (isinstance(raw, dict) and raw.get("capture_id") == terminal_capture
                        and threading.current_thread() is not transport):
                    published_gate.wait(30)
                return inner_publish(self, raw, *args, **kwargs)
            harness_module.Harness.publish_observation = gated_publish

            def stop_after_terminal():
                try:
                    loop = gateway["loop"]
                    if loop is None:
                        return
                    ready = threading.Event()

                    async def emulate():
                        task = asyncio.ensure_future(workbench.stop(stop_reason))
                        await asyncio.sleep(0)
                        ready.set()
                        return await task
                    gateway["emulated_stop"] = asyncio.run_coroutine_threadsafe(emulate(), loop)
                    ready.wait(30)
                    programs = getattr(harness, "programs", None)
                    entries = list(getattr(programs, "entries", {}).values()) if programs is not None else []
                    deadline = _real_time.monotonic() + 5
                    for entry in entries:
                        process = entry.get("process") if isinstance(entry, dict) else None
                        while (process is not None and process.poll() is None and entry["cancel"].is_set()
                               and _real_time.monotonic() < deadline):
                            _real_time.sleep(0.005)
                finally:
                    published_gate.set()
            transport.on_terminal = stop_after_terminal
            summary["post_terminal_stop_emulated"] = stop_reason

        # Actor workspace: fileChange history plus mtime-gated end-of-run files.
        history = WorkspaceHistory(codex["edits"], recorded_policy / "actor")
        edited = {edit["path"] for edit in history.edits}
        seeder = WorkspaceSeeder(recording.policy / "actor", recorded_policy / "actor", exclude=edited)
        history.start()

        # The gateway's benchmark path, unmodified, in its own event loop.

        def gateway_main():
            async def main():
                gateway["loop"], gateway["done"] = asyncio.get_running_loop(), asyncio.Event()
                server_module = sys.modules.get("auriga.apps.gateway.server")
                await start_with_shutdown(workbench, gateway["done"], prompt=run.prompt or getattr(server_module, "DEFAULT_PROMPT", ""),
                                          benchmark=run.benchmark, task_notes=run.task_notes,
                                          task_notes_source=run.task_notes_source, wall_budget_s=run.wall_budget_s)
                gateway["started"].set()
                if run.benchmark:
                    finished = gateway["finished"] = await wait_benchmark(workbench, gateway["done"])
                    # gateway.server after the benchmark wait: stop a policy that
                    # ended (native terminal, stall) or left programs running. A
                    # replay shutdown (done set by the driver) is not a recorded stop.
                    if gateway["emulated_stop"] is not None:
                        gateway["stop"] = await asyncio.wrap_future(gateway["emulated_stop"])
                    elif not gateway["done"].is_set() and (not finished or workbench.has_active_programs()):
                        reason = ("actor_finished_with_active_programs" if finished else
                                  getattr(workbench.harness, "wait_stop_reason", None) or "wall-budget")
                        gateway["stop"] = await workbench.stop(reason)
            try:
                asyncio.run(main())
            except BaseException as error:
                gateway["error"] = f"{type(error).__name__}: {error}"[:400]
            finally:
                gateway["started"].set()
        gateway_thread = threading.Thread(target=gateway_main, name="g2-replay-gateway", daemon=True)
        watchdog.update(deadline=_real_time.monotonic() + spec["call_timeout_s"], label="startup")
        gateway_thread.start()

        marks = sorted(((parse_utc(mark["at"]), position, mark) for position, mark in enumerate(codex["marks"])),
                       key=lambda item: item[:2])
        mark_position = expected = fed = 0
        last_client = None
        stop = None
        ordered = codex.get("ordered_arguments") or {}

        def apply_mark(mark):
            if mark["kind"] == "responses_compact":
                harness.store.set_state("runtime", "image_context_epoch", mark["value"])
                proxy = getattr(workbench.session, "model_proxy", None)
                if proxy is not None:
                    proxy.image_context_epoch = mark["value"]
                probe.compute("/responses/compact")
            elif mark["kind"] == "tool_reply_delivery_uncertain":
                harness.store.set_state("runtime", "image_context_epoch", dict(
                    source="tool_reply_delivery_uncertain", rpc_id=mark["value"], marker=ids("image-delivery-failure")))
            emit("mark", dict(kind=mark["kind"]))

        for entry in entries:
            if transport.divergence is not None or transport.error is not None:
                stop = dict(reason="row_divergence" if transport.divergence is not None else "transport_error")
                break
            if server.divergence is not None:
                stop = dict(reason="codex_request_divergence")
                break
            message = entry["message"]
            method = message.get("method")
            if entry["direction"] == "sent":
                if method is None:
                    continue  # a tool reply: produced when its call was fed
                watchdog.update(deadline=_real_time.monotonic() + spec["call_timeout_s"],
                                label=dict(expect=method, index=expected))
                if not server.wait_sent(expected + 1, spec["expect_timeout_s"]):
                    stop = dict(reason="codex_request_divergence" if server.divergence else
                                "expected_client_message_not_sent", recorded_method=method, index=expected)
                    break
                last_client = server.sent[expected]["client"]
                expected += 1
                continue
            if method is None:  # a response: delivered when the tree sent the request
                owner = server.request_owner.get(message.get("id"))
                last_client = owner if owner is not None else last_client
                continue
            params = message.get("params") if isinstance(message.get("params"), dict) else {}
            thread = params.get("threadId") or ((params.get("thread") or {}).get("id")
                                                if isinstance(params.get("thread"), dict) else None)
            owner = server.thread_owner.get(thread) if thread else None
            if owner is None:
                owner = last_client if last_client is not None else (len(server.clients) - 1 if server.clients else None)
            if owner is None:
                stop = dict(reason="no_client_for_recorded_message", method=method)
                break
            last_client = owner
            at = entry["at"]
            while mark_position < len(marks) and marks[mark_position][0] <= at:
                apply_mark(marks[mark_position][2])
                mark_position += 1
            clock.set(at)
            history.advance(at)
            seeder.advance(at)
            patches.apply()
            label = dict(method=method)
            if method == "item/tool/call":
                if not gateway["started"].wait(spec["expect_timeout_s"]):
                    stop = dict(reason="gateway_start_not_finished_before_tool_call")
                    break
                if params.get("callId") in ordered:
                    message = dict(message, params=dict(params, arguments=ordered[params["callId"]]))
                label = dict(rpc_id=message.get("id"), tool=params.get("tool"))
            watchdog.update(deadline=_real_time.monotonic() + spec["call_timeout_s"], label=label)
            if not server.clients[owner].replay_feed(message, spec["call_timeout_s"]):
                stop = dict(reason="client_did_not_handle_message", method=method)
                break
            fed += 1
        if stop is None and (transport.divergence is not None or transport.error is not None):
            stop = dict(reason="row_divergence" if transport.divergence is not None else "transport_error")
        watchdog.update(deadline=_real_time.monotonic() + 300, label="shutdown")
        # Let the benchmark loop settle on the last fed state, then shut it down.
        gateway_thread.join(10)
        if gateway["loop"] is not None and gateway["done"] is not None and gateway_thread.is_alive():
            gateway["loop"].call_soon_threadsafe(gateway["done"].set)
        gateway_thread.join(60)
        for message in list(server.sent):
            emit("codex_sent", message)
        for action in harness.store.records("action_request"):
            identifier = action["action_id"]
            try:
                receipt = harness.store.read("action_receipt", identifier)
            except KeyError:
                receipt = None
            emit("action", dict(action_id=identifier, request=action, receipt=receipt))
        if getattr(harness, "programs", None) is not None:
            harness.programs.close()
        backend.close()
        transport.done.wait(30)
        for index, row in enumerate(transport.rows):
            emit("row", dict(index=index, row=row))
        for index, flags in enumerate(transport.flags):
            emit("row_flags", dict(index=index, **flags))
        unmatched = sorted(name for name, count in clock_hooks["expected"].items()
                           if count and not clock_hooks["hits"][name])
        finish("completed" if stop is None else "stopped_at_divergence",
               tool_calls_recorded=len(codex["calls"]), tool_calls_replayed=server.tool_calls,
               driver=dict(stop=stop, entries=len(entries), messages_fed=fed, client_messages_matched=expected),
               codex_server=server.summary(),
               gateway=dict(started=gateway["started"].is_set(), finished=gateway["finished"], error=gateway["error"],
                            stop=gateway["stop"],
                            alive=gateway_thread.is_alive()),
               program_timing=dict(clock_hooks, unmatched=unmatched), sam_oracle=sam,
               actor_workspace_history=history.summary(), actor_workspace_seeding=seeder.summary(),
               actor_source=actor_source_digest(root / "private" / "actor-source"), patches=patches.rebound,
               transport=dict(finished=transport.finished, error=transport.error, divergence=transport.divergence,
                              requests_consumed=transport.consumed, requests_available=len(requests),
                              rows_sent=len(transport.rows), rows_recorded=len(recorded_rows)),
               replay_root=str(root), recorded_root=str(recorded_policy))
    except BaseException as error:
        finish("worker_error", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc()[-4000:])
        raise
    finally:
        recording.close()
        for listener in listeners:
            listener.close()
        shutil.rmtree(xdg, ignore_errors=True)



# --------------------------------------------------------------------------
# Driver: spawn the worker in the tree under test and build the receipt
# --------------------------------------------------------------------------

_BOOT = ("import importlib.util,sys;"
         "spec=importlib.util.spec_from_file_location('_auriga_g2_tool_replay_worker',sys.argv[1]);"
         "module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);"
         "raise SystemExit(module.worker_main(sys.argv[2]))")
_READONLY_CHECK = ("import json,os,sys;"
                   "bad=[p for p in json.loads(sys.argv[1]) if not os.statvfs(p).f_flag & os.ST_RDONLY];"
                   "print(json.dumps(bad));raise SystemExit(1 if bad else 0)")


def protected_paths(recording, tree, extra=(), keep_writable=(), as_run=None):
    """Directories made read-only in the worker's namespace.

    The archive siblings of the recorded case (``runs/``, ``benchmark/``,
    ``worktrees/``, ``source/`` of the archive root, or the case's batch
    directory), the recorded source tree and the tree under test, plus any
    ``--protect``. A directory holding the replay's own output or scratch is
    never protected (its writable children would be read-only too).
    """
    candidates = []
    for run in [recording.run_dir] + ([Path(as_run).resolve()] if as_run else []):
        if run.parent.parent.name == "runs":
            archive = run.parent.parent.parent
            candidates += [archive / name for name in ("runs", "benchmark", "worktrees", "source")]
        else:
            candidates.append(run.parent)
    recorded_tree = (recording.case.get("policy") or {}).get("root")
    if recorded_tree:
        candidates.append(Path(recorded_tree))
    candidates += [Path(tree), *map(Path, extra)]
    writable = [Path(path).resolve() for path in keep_writable]
    result = []
    for candidate in candidates:
        path = candidate.resolve()
        if not path.is_dir() or any(item == path or item.is_relative_to(path) for item in writable):
            continue
        if any(path == item or path.is_relative_to(item) for item in result):
            continue
        result = [item for item in result if not item.is_relative_to(path)] + [path]
    return result


def isolation_prefix(recording, scratch, protect, python, as_run=None):
    """``unshare`` user+mount+PID namespace prefix; refuses (raises) when it cannot be verified.

    * every ``protect`` directory and the recorded case are bind-mounted read-only;
    * the recorded case is visible read-only at a view path, from which the worker reads it;
    * an empty scratch directory is bind-mounted *at the recorded policy path*
      (and one at the recorded grasp-memory path), so the replay runs at the
      recorded absolute paths and nothing recorded can be written;
    * the worker is PID 1 of a private PID namespace, so a watchdog exit also
      ends every program subprocess.

    ``as_run`` (``--as-run``) replays a relocated copy of a case at the case's
    original absolute paths: the live scratch is mounted at ``as_run``'s policy
    path instead (an existing directory, covered only inside the namespace).
    """
    if not shutil.which("unshare"):
        raise RuntimeError("isolation_namespace_unavailable: unshare not found")
    view, live, livemem = scratch / "recorded-view", scratch / "live-policy", scratch / "live-memory"
    for path in (view, live, livemem):
        path.mkdir(parents=True, exist_ok=True)
    memory = str((recording.effective_config.get("features") or {}).get("grasp_memory_dir") or "")
    if not memory or not Path(memory).is_dir():
        memory = ""
    q = shlex.quote
    flags = ("remount,bind,ro,nodev,nosuid,relatime", "remount,bind,ro,nodev,nosuid", "remount,bind,ro")

    def readonly(path):
        attempts = " || ".join(f"mount -o {option} {q(str(path))} 2>/dev/null" for option in flags)
        return [f"mount --bind {q(str(path))} {q(str(path))}", f"{{ {attempts}; }}"]
    lines = ["set -e"]
    for path in protect:
        lines += readonly(path)
    relative = recording.policy.relative_to(recording.run_dir)
    target = Path(as_run).resolve() / relative if as_run else recording.policy
    if not target.is_dir():
        raise RuntimeError("isolation_namespace_failed: as-run policy path is not a directory: " + str(target))
    lines += [f"mount --bind {q(str(recording.run_dir))} {q(str(view))}", *readonly(view)[1:],
              *readonly(recording.run_dir), f"mount --bind {q(str(live))} {q(str(target))}"]
    if memory:
        lines.append(f"mount --bind {q(str(livemem))} {q(memory)}")
    lines.append('exec "$@"')
    prefix = ["unshare", "-rm", "--pid", "--fork", "--propagation", "private", "sh", "-c", "\n".join(lines), "sh"]
    checked = [str(path) for path in protect] + [str(recording.run_dir), str(view)]
    probe = subprocess.run(prefix + [python, "-c", _READONLY_CHECK, json.dumps(checked)], capture_output=True, text=True)
    if probe.returncode != 0:
        raise RuntimeError("isolation_namespace_failed: " + (probe.stdout + probe.stderr).strip()[-600:])
    return prefix, dict(isolation="private_user_mount_pid_namespace", namespace=True, run_dir=str(view),
                        replay_root=str(target), memory_root=memory or None,
                        recorded_policy=str(target), view_policy=str(view / relative),
                        protected=checked)


def _git_revision(tree):
    try:
        return subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=20).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _resolve_genie(recording, explicit):
    """Native robot files: explicit root, else the recorded backend root when present."""
    recorded = (recording.effective_config.get("backend") or {}).get("root")
    for candidate in (explicit, os.environ.get("AURIGA_GENIE_ROOT"), recorded):
        if candidate and (Path(candidate) / "source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg").is_dir():
            return str(Path(candidate).resolve())
    raise ValueError("genie_root_required: pass --genie-root with the native robot_cfg and IK-SDK")


def load_streams(path):
    result = {kind: [] for kind in ("tool_reply", "codex_sent", "action", "row", "row_flags", "storage_encoding",
                                    "deadline_check", "egress", "mark")}
    with Path(path).open() as stream:
        for line in stream:
            item = json.loads(line)
            result.setdefault(item["stream"], []).append(item["value"])
    return result


def replay_streams(raw):
    """Raw comparison payloads of a replay, one list per STREAMS entry."""
    return dict(tool_replies=[dict(tool=item["tool"], rpc_id=item["rpc_id"], reply=item["reply"],
                                   delivered=item.get("delivered")) for item in raw["tool_reply"]],
                codex_sent=raw["codex_sent"], actions=[dict(request=item["request"], receipt=item["receipt"])
                                                         for item in raw["action"]],
                rows=[item["row"] for item in raw["row"]], row_flags=raw["row_flags"],
                storage_encoding=raw["storage_encoding"], deadline_check=raw["deadline_check"], egress=raw["egress"])


def recorded_streams(recording):
    codex = recording.codex()
    replies = [dict(rpc_id=call["rpc_id"], tool=call["params"].get("tool"), reply=codex["replies"].get(call["rpc_id"]))
               for call in codex["calls"]]
    sent = [entry["message"] for entry in recording.entries()
            if entry["direction"] == "sent" and "method" in entry["message"]]
    rows, labels = recording.recorded_rows()
    return dict(tool_replies=replies, codex_sent=sent, actions=recording.actions(), rows=rows, row_labels=labels)


def run_replay(args):
    # The worker runs with cwd=--tree: every path handed to it must be absolute.
    if os.sep in args.python:
        args.python = os.path.abspath(args.python)
    args.case = os.path.abspath(args.case) if args.case else None
    recording = Recording(args.run, args.case)
    try:
        tree = Path(args.tree).resolve()
        genie = _resolve_genie(recording, args.genie_root)
        recorded_tree = (recording.case.get("policy") or {}).get("root") or recording.case.get("cwd")
        recorded_genie = (recording.effective_config.get("backend") or {}).get("root")
        ik_sdk = str(Path(genie) / "source/geniesim_benchmark/src/geniesim_benchmark/utils/IK-SDK")
        # Inline JSON is recognised by its leading '{' before any filesystem call: a long inline
        # value passed to Path.is_file() raised ENAMETOOLONG.
        if not args.overrides:
            overrides = {}
        elif args.overrides.lstrip().startswith("{") or not Path(args.overrides).is_file():
            overrides = json.loads(args.overrides)
        else:
            overrides = json.loads(Path(args.overrides).read_text())
        out = Path(args.out).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        scratch_parent = Path(args.scratch).resolve() if args.scratch else None
        if scratch_parent is not None:
            scratch_parent.mkdir(parents=True, exist_ok=True)
        scratch = Path(tempfile.mkdtemp(prefix="g2-replay-", dir=scratch_parent))
        worker_dir = scratch / "worker"
        as_run = getattr(args, "as_run", None)
        protect = protected_paths(recording, tree, args.protect or (), keep_writable=(scratch, out.parent), as_run=as_run)
        prefix, plan = isolation_prefix(recording, scratch, protect, args.python, as_run=as_run)
        case = args.case or str(recording.run_dir / "case.json")
        spec = dict(tree=str(tree), case=case, out_dir=str(worker_dir), scratch=str(scratch / "run"),
                    overrides=overrides, recorded_tree=recorded_tree, recorded_genie=recorded_genie, genie_root=genie,
                    ik_sdk=ik_sdk, no_fk=args.no_fk, call_timeout_s=args.call_timeout,
                    expect_timeout_s=args.expect_timeout, **plan)
        spec_path = scratch / "spec.json"
        spec_path.write_text(canonical(spec))
        started = _real_time.time()
        environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        process = subprocess.run(prefix + [args.python, "-c", _BOOT, str(Path(__file__).resolve()), str(spec_path)],
                                 cwd=str(tree), env=environment, capture_output=True, text=True)
        worker_file = worker_dir / "worker.json"
        worker = json.loads(worker_file.read_text()) if worker_file.exists() else dict(status="worker_missing")
        receipt = build_receipt(recording, worker, worker_dir / "streams.jsonl", overrides=overrides)
        out.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
        streams_copy = out.with_suffix(".streams.jsonl")
        if (worker_dir / "streams.jsonl").exists():
            shutil.copyfile(worker_dir / "streams.jsonl", streams_copy)
        meta = dict(tree=str(tree), tree_revision=_git_revision(tree), genie_root=genie, run_dir=str(recording.run_dir),
                    case=args.case, python=args.python, overrides=overrides, scratch=str(scratch),
                    replay_root=worker.get("replay_root"), streams=str(streams_copy), protected=[str(p) for p in protect],
                    started_at=datetime.fromtimestamp(started, timezone.utc).isoformat(),
                    wall_s=round(_real_time.time() - started, 3), worker_returncode=process.returncode,
                    worker_stderr_tail=process.stderr[-4000:], fk=worker.get("fk"),
                    module_import_failures=worker.get("module_import_failures"))
        out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
        if not args.keep:
            shutil.rmtree(scratch, ignore_errors=True)
        return 0 if worker.get("status") in ("completed", "stopped_at_divergence") else 2
    finally:
        recording.close()


def _strip(metadata, keys=("sha256", "byte_size")):
    return {key: value for key, value in (metadata or {}).items() if key not in keys}


def build_receipt(recording, worker, streams_path, *, overrides):
    """Deterministic receipt: raw stream digests plus the replay-vs-recording comparison."""
    receipt = dict(schema=SCHEMA, normalisation=NORMALISATION,
                   case=dict(case_id=recording.case.get("case_id"), task=recording.case.get("task"),
                             track=recording.case.get("track"), layout_id=recording.case.get("layout_id"),
                             instruction_index=recording.case.get("instruction_index")),
                   recorded=dict(effective_config_sha256=sha256_text(canonical(recording.effective_config)),
                                 actor_source=actor_source_digest(recording.policy / "private" / "actor-source"),
                                 native_action_count=recording.native_action_count()),
                   overrides=overrides, worker_status=worker.get("status"))
    for key in ("error", "hang_at"):
        if worker.get(key):
            receipt["worker_" + key] = worker[key]
    for key in ("request_reconstruction", "fk_frame_check", "actor_source", "transport", "driver", "codex_server",
                "gateway", "post_terminal_stop_emulated", "program_timing", "capture_clock", "write_guard",
                "argument_order_restored", "actor_workspace_history", "actor_workspace_seeding",
                "programs_reading_actor_workspace", "sam_oracle", "storage_encoding", "model_proxy", "patches",
                "substituted_frames",
                "inherited_ignored_signals_reset",
                "tool_calls_recorded", "tool_calls_replayed"):
        if key in worker:
            receipt[key] = worker[key]
    if worker.get("module_import_failures") is not None:
        receipt["module_import_failures"] = len(worker["module_import_failures"])
    receipt["clock_hooks_unmatched"] = (worker.get("program_timing") or {}).get("unmatched")
    if receipt.get("actor_source") and receipt["recorded"]["actor_source"]:
        receipt["actor_source_matches_recording"] = receipt["actor_source"]["sha256"] == receipt["recorded"]["actor_source"]["sha256"]
    if not Path(streams_path).exists():
        return receipt
    raw = load_streams(streams_path)
    left = replay_streams(raw)
    receipt["streams"] = {name: stream_digests(left[name]) for name in STREAMS}
    receipt["tool_reply_index"] = [dict(rpc_id=item["rpc_id"], tool=item["tool"], delivered=item.get("delivered"),
                                        rows=item.get("rows"), during_row_divergence=item.get("during_row_divergence", False))
                                   for item in raw["tool_reply"]]
    recorded = recorded_streams(recording)
    divergence = (worker.get("transport") or {}).get("divergence")
    stopped = worker.get("status") != "completed"
    # Open loop: only calls completed before the first row divergence are valid.
    valid_calls = len(raw["tool_reply"]) - (1 if raw["tool_reply"] and raw["tool_reply"][-1].get("during_row_divergence") else 0)
    replies = [dict(tool=item["tool"], reply=normalise_reply(item["tool"], item["reply"])) for item in raw["tool_reply"]]
    recorded_replies = [dict(tool=item["tool"], reply=normalise_reply(item["tool"], item["reply"]))
                        for item in recorded["tool_replies"]]
    sent = [normalise_sent(item["message"]) for item in raw["codex_sent"]]
    recorded_sent = [normalise_sent(message) for message in recorded["codex_sent"]]
    shadow = raw["storage_encoding"]
    encodings = {}
    for _, bundle in recording.observations_by_capture():
        for camera in bundle.get("cameras") or []:
            if camera.get("image_encoding"):
                encodings.setdefault(camera["image_encoding"].get("sha256"), camera["image_encoding"])
    parameters = first_divergence([_strip(item["output_metadata"]) for item in shadow],
                                  [_strip(encodings.get(item["source_sha256"])) for item in shadow], ordered=False)
    valid_rows = divergence["row_index"] if divergence else None
    receipt["vs_recording"] = dict(
        tool_replies=first_divergence(replies, recorded_replies, limit=valid_calls if stopped else None, ordered=False,
                                      labels=[dict(rpc_id=item["rpc_id"], tool=item["tool"]) for item in recorded["tool_replies"]]),
        codex_sent=first_divergence(sent, recorded_sent, limit=len(sent) if stopped else None, ordered=False,
                                    labels=[item.get("method") for item in recorded["codex_sent"]]),
        actions=first_divergence(left["actions"], [dict(request=item["request"], receipt=item["receipt"])
                                                   for item in recorded["actions"]],
                                 limit=None if not stopped else sum(
                                     1 for item in raw["action"] if item.get("receipt") is not None
                                     and item["receipt"].get("status") not in ("unknown",)), ordered=False),
        rows=first_divergence(left["rows"], recorded["rows"], limit=valid_rows, labels=recorded["row_labels"], ordered=False),
        storage_encoding_parameters=parameters,
        open_loop_stop=dict(row_index=valid_rows, reason=divergence.get("reason")) if divergence else None)
    checked = ["tool_replies", "codex_sent", "actions", "rows", "storage_encoding_parameters"]
    if "substituted_frames" in worker:
        reads = worker["substituted_frames"].get("reads")
        receipt["vs_recording"]["replay_substituted_frame_read"] = dict(
            identical=reads == 0, reads=reads, first_reads=worker["substituted_frames"].get("first_reads"))
        checked.append("replay_substituted_frame_read")
    receipt["vs_recording"]["identical"] = all(receipt["vs_recording"][name]["identical"] for name in checked)
    return receipt


INTEGRITY_KEYS = ("worker_status", "transport", "driver", "codex_server", "gateway", "clock_hooks_unmatched",
                  "sam_oracle", "actor_workspace_seeding", "actor_workspace_history", "storage_encoding",
                  "post_terminal_stop_emulated", "model_proxy", "request_reconstruction", "fk_frame_check",
                  "substituted_frames")


def compare_receipts(left_path, right_path):
    """Replay X vs replay Y: raw stream digests (no normalisation), integrity facts, actor-source files.

    ``identical`` requires every stream and every integrity fact to match and
    both replays to have run write-protected. Actor-source differences are
    listed, not judged: a candidate changes its own source by definition, and
    the reviewer checks that the listed files are exactly the intended ones.
    """
    left, right = (json.loads(Path(path).read_text()) for path in (left_path, right_path))
    result = dict(schema=SCHEMA + "/compare", left=str(left_path), right=str(right_path),
                  byte_identical=Path(left_path).read_bytes() == Path(right_path).read_bytes(), streams={})
    details = {}
    for path, side in ((left_path, "left"), (right_path, "right")):
        streams = Path(path).with_suffix(".streams.jsonl")
        if streams.exists():
            details[side] = replay_streams(load_streams(streams))
    for name in STREAMS:
        a, b = (left.get("streams") or {}).get(name), (right.get("streams") or {}).get(name)
        if a is None or b is None:
            result["streams"][name] = dict(identical=False, reason="stream_missing")
            continue
        report = first_divergence(a, b)
        found = report.get("first_divergence")
        if found and "index" in found and len(details) == 2 and found.get("reason") != "stream_length":
            index = found["index"]
            found["diff"] = json_diff(details["left"][name][index], details["right"][name][index])
        result["streams"][name] = report
    result["identical_streams"] = all(report["identical"] for report in result["streams"].values())
    result["integrity_differences"] = [key for key in INTEGRITY_KEYS if exact(left.get(key)) != exact(right.get(key))]
    guards = [side.get("write_guard") or {} for side in (left, right)]
    result["write_protected"] = all(guard.get("isolation") == "private_user_mount_pid_namespace" and
                                    (guard.get("active") or not guard.get("available", True)) for guard in guards)
    files = [((side.get("actor_source") or {}).get("file_sha256") or {}) for side in (left, right)]
    result["actor_source_changed_files"] = sorted(path for path in set(files[0]) | set(files[1])
                                                  if files[0].get(path) != files[1].get(path))
    result["identical"] = result["identical_streams"] and not result["integrity_differences"] and result["write_protected"]
    return result


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["compare"]:
        parser = argparse.ArgumentParser(prog="g2_tool_replay compare", description="Compare two replay receipts.")
        parser.add_argument("left")
        parser.add_argument("right")
        parser.add_argument("--out")
        args = parser.parse_args(argv[1:])
        result = compare_receipts(args.left, args.right)
        text = json.dumps(result, indent=1, sort_keys=True)
        if args.out:
            Path(args.out).write_text(text + "\n")
        print(text)
        return 0 if result["identical"] else 1
    parser = argparse.ArgumentParser(prog="g2_tool_replay", description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True, help="Recorded case directory (holds policy/ and case.json).")
    parser.add_argument("--case", help="Case JSON (default <run>/case.json); its policy.root is remapped to --tree.")
    parser.add_argument("--tree", required=True, help="Repository checkout under test (contains auriga/).")
    parser.add_argument("--overrides", help="JSON object (or file) deep-merged into the recorded effective config.")
    parser.add_argument("--out", required=True, help="Receipt path; .streams.jsonl and .meta.json are written beside it.")
    parser.add_argument("--genie-root", help="Native Genie checkout with app/robot_cfg and utils/IK-SDK.")
    parser.add_argument("--python", default=sys.executable, help="Interpreter for the worker (Auriga env).")
    parser.add_argument("--scratch", help="Parent directory for the temporary replay run.")
    parser.add_argument("--keep", action="store_true", help="Keep the scratch replay run directory.")
    parser.add_argument("--no-fk", action="store_true", help="Do not reconstruct arm_base_link (EEF previews then fail).")
    parser.add_argument("--protect", action="append", help="Extra directory to mount read-only for the worker (repeatable).")
    parser.add_argument("--as-run", help="Replay a relocated copy of a case at this original case directory's absolute "
                                         "paths (its policy/ must exist; it is only covered inside the namespace).")
    parser.add_argument("--call-timeout", type=float, default=DEFAULT_CALL_TIMEOUT_S,
                        help="Real seconds one fed message (e.g. a tool call) may take before the replay aborts as hung.")
    parser.add_argument("--expect-timeout", type=float, default=DEFAULT_EXPECT_TIMEOUT_S,
                        help="Real seconds to wait for a client message the recording shows the tree sending.")
    return run_replay(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
