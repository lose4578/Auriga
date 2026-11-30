"""W2 run-storage wiring: scene blob links and progress-frame retention (default off).

``install`` is called by the Workbench right after it builds the Harness; the
Harness itself (model-readable source) is not changed. With every switch off it
does nothing.

``storage.progress_frames='exposed_only'`` keeps publication exactly as it is:
every progress frame of a motion is converted, archived, imported into the
scene store and can be read while the action runs. Once a *later* action has
ended (or the run stops), the RGB and depth files of each progress-only frame
of the earlier action are removed, unless any of these holds:

* it is a wait frame of the action (``wait_observation_ids``) or the harness's
  current ``latest`` observation;
* its observation id, or one of its artifact references, was aliased by the
  shared actor scrubber (``actor_id`` / ``actor_reference`` state) - i.e. a
  reply, a program response or a text artifact ever carried it;
* it is evidence of a scene version (``observation_ids`` of any scene head),
  or, with ``features.held_perception``, a holding-streak closure frame or a
  frame held in the held-perception memory (these ids can reach a later object
  table's held-row metadata);
* its executed native row count is a multiple of
  ``storage.progress_frame_keep_every_rows`` (when that is positive);
* the same artifact is referenced by any observation that is not removed, or
  another artifact row shares its blob.

The progress frames of each action are collected from the store's own
``action.accepted`` / ``action.started`` / ``action.progress`` events and the
action's terminal event (its receipt carries ``action_budget``), through
``Store.event_listener``.

Pruning holds the harness ``robot_lock`` (acquired without waiting; when a
capture is being published the prune is deferred to the next trigger), so no
observation can be published while files are removed. Every removal is first
declared, then performed: one ``storage_elision`` state row per observation that
references a removed artifact (keyed by observation id, listing each removed
camera artifact: id, kind, camera, sha256, byte size) is written for all
affected observations in one database transaction, and only then are the files
unlinked. A fault before the write removes nothing; a fault while unlinking
leaves a record that may list an artifact whose file still exists (an
over-declaration, corrected best-effort), never a missing file without a record.
Audits report verified, reconstructed and elided artifacts separately.

Pruning is deferred by one action so that a reply which read a progress frame
concurrently with the motion has a whole further action to be presented (and
thereby aliased) before the frame becomes a candidate. Nothing here reads or
changes a model-visible byte.
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time

ELISION_KIND = "storage_elision"
ELISION_REASON = "progress_frame_not_exposed"
_PIXEL_KEYS = (("rgb_ref", "rgb"), ("depth_ref", "depth"))
_NOT_TERMINAL = frozenset(("action.accepted", "action.started", "action.progress",
                           "action.evidence_publication_failed"))


def install(harness, config=None):
    """Apply the W2 storage switches to a constructed Harness; returns the retention policy or None."""
    config = config if config is not None else harness.config
    storage = getattr(config, "storage", None)
    if getattr(storage, "scene_blob_links", False):
        harness.scene.artifact_file = harness.store.artifact_file
    retention = None
    if getattr(storage, "progress_frames", "full") == "exposed_only":
        features = getattr(config, "features", None)
        retention = ProgressFrameRetention(
            harness.store, harness.scene.root, keep_every_rows=storage.progress_frame_keep_every_rows,
            latest=lambda: (harness.latest or {}).get("observation_id"), exclusive=harness.robot_lock,
            held_memory=(lambda: getattr(harness, "_held_perception", None))
            if getattr(features, "held_perception", False) else None)
        harness.store.event_listener = retention.on_event
    harness.frame_retention = retention
    return retention


class ProgressFrameRetention:
    def __init__(self, store, scene_root, *, keep_every_rows=0, latest=None, exclusive=None, held_memory=None):
        self.store = store
        self.scene_root = Path(scene_root)
        self.scene_blobs = self.scene_root / "resolved_blobs"
        self.keep_every_rows = keep_every_rows
        self.latest = latest
        self.exclusive = exclusive          # harness.robot_lock: no capture is published while pruning
        self.held_memory = held_memory      # features.held_perception: the tracker's memory, else None
        self.lock = threading.RLock()
        self._running = {}         # action_id -> [(observation_id, executed_steps)] (from events)
        self._pending = []         # [(action_id, [(observation_id, executed_steps)], kept ids)]
        self._cursor = 0           # observation record rowid already indexed
        self._frames = {}          # observation_id -> (capture_id, [(camera_id, kind, reference)])
        self._users = {}           # artifact_id -> {observation ids referencing it}
        self._elided = set()       # observations whose pixels may go (removed or waiting on a shared artifact)
        self._action_of = {}       # elided observation id -> its action id
        self._deleted = set()      # artifact ids whose files were removed
        self._held = dict(step=None, arms={}, closures=set())  # mirror of held_perception.track streaks
        self._scene_cache = {}     # head path -> (scene_version, observation ids)
        self.report = dict(actions=0, candidates=0, kept_exposed=0, kept_cadence=0, kept_latest=0,
                           kept_evidence=0, deferred=0, elided_observations=0, elided_artifacts=0,
                           elided_bytes=0, shared_artifacts=0, prune_seconds=0.0, prune_max_seconds=0.0,
                           prune_cpu_seconds=0.0, prune_max_cpu_seconds=0.0)

    # -- store hook ---------------------------------------------------------
    def on_event(self, event):
        """Store.event_listener: collect progress frames, prune when an action's terminal event arrives."""
        kind = event.get("type") or ""
        if not kind.startswith("action."):
            return
        try:
            payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
            action_id = (event.get("correlation") or {}).get("action_id")
            if action_id is None:
                return
            with self.lock:
                if kind == "action.accepted":
                    self._running[action_id] = []
                    return
                if action_id not in self._running:
                    return
                if kind in ("action.started", "action.progress"):
                    if payload.get("observation_id"):
                        self._running[action_id].append((payload["observation_id"], payload.get("executed_steps", 0)))
                    return
                if kind in _NOT_TERMINAL or "action_budget" not in payload:
                    return
                frames = self._running.pop(action_id)
            self.action_finished(action_id, frames, payload.get("wait_observation_ids") or ())
        except Exception as error:
            self._failed(None, error)

    # -- triggers -----------------------------------------------------------
    def action_finished(self, action_id, frames, kept=()):
        """Queue this action's progress frames; prune every earlier queued action.

        The robot lock is only tried, never waited for: when a capture is being
        published the queued actions wait for the next trigger.
        """
        with self.lock:
            self._pending.append((action_id, list(frames), set(kept)))
            self.report["actions"] += 1
            if len(self._pending) < 2:
                return
            if self.exclusive is not None and not self.exclusive.acquire(blocking=False):
                self.report["deferred"] += 1
                return
            try:
                self._prune_ready(self._pending[:-1])
            finally:
                if self.exclusive is not None:
                    self.exclusive.release()

    def flush(self, timeout=0):
        """Prune every queued action (run stop/close: no action is running any more).

        ``timeout`` (s) bounds the wait for the robot lock; 0 only tries it.
        The robot lock is taken before the retention lock, so a progress event
        of a publishing thread never waits on a flush that waits on it.
        """
        exclusive = self.exclusive
        acquired = exclusive is None or (exclusive.acquire(timeout=timeout) if timeout > 0
                                         else exclusive.acquire(blocking=False))
        try:
            with self.lock:
                if not acquired:
                    if self._pending:
                        self.report["deferred"] += 1
                else:
                    self._prune_ready(list(self._pending))
                report = dict(self.report)
        finally:
            if acquired and exclusive is not None:
                exclusive.release()
        try:
            self.store.set_state("storage_retention", "report", report)
        except Exception:
            pass
        return report

    def _prune_ready(self, ready):
        """Caller holds self.lock and the robot lock."""
        self._pending = self._pending[len(ready):]
        # Wall time (monotonic; virtual inside a replay) and this thread's CPU time (also in a replay).
        started, started_cpu = time.monotonic(), time.thread_time()
        for batch in ready:
            try:
                self._prune(*batch)
            except Exception as error:
                self._failed(batch[0], error)
        for key, elapsed in (("prune", time.monotonic() - started), ("prune_cpu", time.thread_time() - started_cpu)):
            self.report[key + "_seconds"] = round(self.report[key + "_seconds"] + elapsed, 6)
            self.report["prune_max" + key[5:] + "_seconds"] = round(max(self.report["prune_max" + key[5:] + "_seconds"], elapsed), 6)

    def _failed(self, action_id, error, observation_ids=()):
        # A storage fault never reaches the action reply: undeclared files simply stay.
        self.report["failures"] = self.report.get("failures", 0) + 1
        try:
            self.store.event("storage.frame_retention_failed", {
                "action_id": action_id, "error_type": type(error).__name__,
                **({"observation_ids": sorted(observation_ids)} if observation_ids else {})})
        except Exception:
            pass

    # -- internals ----------------------------------------------------------
    def _index(self):
        while True:
            page = self.store.record_page("observation", after=self._cursor, limit=1000)
            for entry in page["entries"]:
                bundle = entry["value"]
                identifier = bundle.get("observation_id") or entry["id"]
                pixels = []
                for camera in bundle.get("cameras") or []:
                    for key, kind in _PIXEL_KEYS:
                        reference = camera.get(key)
                        if isinstance(reference, str) and reference:
                            pixels.append((camera.get("camera_id"), kind, reference))
                            self._users.setdefault(reference.removeprefix("artifact:"), set()).add(identifier)
                self._frames[identifier] = (bundle.get("capture_id"), pixels)
                if self.held_memory is not None:
                    self._track_holding(identifier, bundle)
            self._cursor = page["cursor"]
            if not page["has_more"]:
                return

    def _track_holding(self, identifier, bundle):
        """Same streak rule as held_perception.track: the first holding frame of a streak is its closure."""
        from ...perception.external.held_perception import _holding, _num
        step = bundle.get("sim_step")
        held = self._held
        if not _num(step) or (held["step"] is not None and step <= held["step"]):
            return
        try:
            _, data = self.store.resolve_artifact(bundle["robot_state_ref"], allowed_scopes=("actor",))
            arms = json.loads(data).get("arms") or {}
        except Exception:
            return
        held["step"] = step
        for arm in ("left", "right"):
            state = arms.get(arm)
            if not isinstance(state, dict):
                continue
            holding = bool(_holding(state))
            if holding and not held["arms"].get(arm, False):
                held["closures"].add(identifier)
            held["arms"][arm] = holding

    def _protected(self):
        """Observation ids that are scene evidence or held-perception references."""
        protected = set()
        for head_path in self.scene_root.glob("*/head.json"):
            try:
                version = json.loads(head_path.read_text()).get("scene_version")
                cached = self._scene_cache.get(head_path)
                if cached is None or cached[0] != version:
                    scene = json.loads((head_path.parent / "versions" / f"{version:012}.json").read_text())
                    cached = self._scene_cache[head_path] = (version, set(scene.get("observation_ids") or []))
                protected |= cached[1]
            except (OSError, ValueError, TypeError):
                raise ValueError("scene_evidence_unreadable")  # fail closed: this prune removes nothing
        if self.held_memory is not None:
            protected |= self._held["closures"]
            memory = self.held_memory() or {}
            for table in memory.get("tables") or []:
                protected.add(table.get("observation_id"))
            for carried in (memory.get("carried") or {}).values():
                if isinstance(carried, dict):
                    protected.update((carried.get("observation_id"), carried.get("closure_observation_id")))
            for streak in (memory.get("arms") or {}).values():
                closure = streak.get("closure") if isinstance(streak, dict) else None
                if isinstance(closure, dict):
                    protected.add(closure.get("observation_id"))
        return protected

    def _shares_blob(self, artifact_id, sha256):
        """Another artifact row (other kind/scope) stored under the same blob file."""
        with self.store.lock:
            rows = self.store.db.execute("SELECT id FROM artifacts WHERE id>=? AND id<?",
                                         (sha256 + "-", sha256 + ".")).fetchall()
        return any(row[0] != artifact_id for row in rows)

    def _prune(self, action_id, frames, kept):
        with self.store.lock:
            self._index()
            aliased = {record.get("original") for record in self.store.states("actor_id")}
            referenced = {record.get("reference") for record in self.store.states("actor_reference")}
            latest = self.latest() if self.latest is not None else None
            protected = self._protected()
            candidates = []
            for observation_id, steps in frames:
                if observation_id in kept or observation_id in self._elided or observation_id not in self._frames:
                    continue
                self.report["candidates"] += 1
                pixels = self._frames[observation_id][1]
                if observation_id == latest:
                    self.report["kept_latest"] += 1
                elif observation_id in aliased or any(reference in referenced for _, _, reference in pixels):
                    self.report["kept_exposed"] += 1
                elif observation_id in protected:
                    self.report["kept_evidence"] += 1
                elif self.keep_every_rows and type(steps) is int and steps % self.keep_every_rows == 0:
                    self.report["kept_cadence"] += 1
                else:
                    candidates.append(observation_id)
            doomed = self._elided | set(candidates)
            # 1. plan: artifacts every user of which is doomed, unshared and still on disk
            plan = {}
            for observation_id in candidates:
                for _, _, reference in self._frames[observation_id][1]:
                    try:
                        info, path = self.store.artifact(reference)
                    except KeyError:
                        continue
                    identifier = info["artifact_id"]
                    if identifier in plan or identifier in self._deleted:
                        continue
                    if not self._users.get(identifier, set()) <= doomed or self._shares_blob(identifier, info["sha256"]):
                        self.report["shared_artifacts"] += 1
                        continue
                    if path.exists():
                        plan[identifier] = (info, path)
            for observation_id in candidates:
                self._action_of[observation_id] = action_id
            # 2. declare: a record for every observation referencing a planned artifact, one transaction
            records, new = {}, set()
            for identifier in plan:
                for observation_id in self._users[identifier]:
                    record = records.get(observation_id)
                    if record is None:
                        record = self.store.read_state(ELISION_KIND, observation_id)
                        if record is None:
                            new.add(observation_id)
                            record = dict(observation_id=observation_id, capture_id=self._frames[observation_id][0],
                                          action_id=self._action_of.get(observation_id, action_id),
                                          reason=ELISION_REASON, artifacts=[])
                        records[observation_id] = record = dict(record, artifacts=list(record.get("artifacts") or []))
                    listed = {(item.get("camera_id"), item.get("kind")) for item in record["artifacts"]}
                    for camera_id, kind, reference in self._frames[observation_id][1]:
                        if reference.removeprefix("artifact:") == identifier and (camera_id, kind) not in listed:
                            info = plan[identifier][0]
                            record["artifacts"].append(dict(camera_id=camera_id, kind=kind, artifact_id=identifier,
                                                            sha256=info["sha256"], byte_size=info["byte_size"],
                                                            mime_type=info["mime_type"]))
            if records:
                self.store.set_states(ELISION_KIND, records)
            self._elided |= set(candidates)
            # 3. remove
            try:
                for identifier, (info, path) in plan.items():
                    self._remove(info, path)
                    self._deleted.add(identifier)
                    self.report["elided_artifacts"] += 1
                    self.report["elided_bytes"] += info["byte_size"]
            except Exception:
                self._correct(plan, records)
                raise
            self.report["elided_observations"] += len(new)

    def _remove(self, info, path):
        """Unlink one declared artifact's blob and its scene copy (a hard link with scene_blob_links)."""
        path.unlink(missing_ok=True)
        (self.scene_blobs / info["sha256"]).unlink(missing_ok=True)

    def _correct(self, plan, records):
        """After a failed unlink, drop entries whose file is still present (best effort)."""
        still = {identifier for identifier, (_, path) in plan.items() if path.exists()}
        corrected = {observation_id: dict(record, artifacts=[item for item in record["artifacts"]
                                                             if item["artifact_id"] not in still])
                     for observation_id, record in records.items()}
        try:
            self.store.set_states(ELISION_KIND, corrected)
        except Exception:
            pass  # over-declared (record lists a present file); never under-declared


def elided_artifacts(store):
    """artifact_id -> elision record (observation, kind, camera, sha256, byte size, reason)."""
    result = {}
    for record in store.states(ELISION_KIND):
        for item in record.get("artifacts") or []:
            result[item["artifact_id"]] = dict(item, observation_id=record.get("observation_id"),
                                               reason=record.get("reason"))
    return result
