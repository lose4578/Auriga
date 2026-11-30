"""Retroactive W2 progress-frame pruning of finished RoboColiseum run stores (offline, CPU only).

``python -m auriga.apps.robocoliseum.retro_prune --run <case dir> [--batch <dir>] [--apply] [--out DIR]``

Applies the live ``storage.progress_frames='exposed_only'`` keep rules
(:mod:`auriga.core.storage.frame_retention`) to a run that was recorded with
every progress frame kept, and removes the RGB and depth files of the
progress-only frames that no rule keeps. Without ``--apply`` it only reports
what it would remove (``--dry-run`` is the default and may be given explicitly).

How a run is decided (one run at a time, fail closed):

1. Refusals: a path under a batch whose name starts with a ``--exclude-prefix``
   (none by default), a baseline-framework case (``case.json`` ``condition``
   ``agent2act`` or ``pyrualean``: their run layout is not an Auriga store and
   was never shown safe to prune), a case without an Auriga policy store
   (``policy/events.sqlite``), a
   policy ``runtime.json`` that is not terminal (status completed/stopped/failed,
   ``finished_at`` set, process gone - a live pid that started after
   ``finished_at`` is a reused pid; status ``unknown`` or a left-over
   ``active_action`` - a motion the native terminal interrupted - only when the
   case ``runtime.json`` is finished), a case ``runtime.json`` that is present
   but not finished, and a held ``policy/gateway.lock``.
2. The store's database (and WAL) is copied to a private temporary directory,
   as :func:`auriga.core.storage.store.open_read_store` does; artifacts stay at
   their source and are never opened for writing.
3. Everything needed to decide is read and checked first; any failure removes
   nothing for the run: every observation record and the artifact row of each
   camera's ``rgb_ref``/``depth_ref``, each ``robot_state_ref`` (holding-streak
   closures), every scene ``head.json``, version and snapshot file, the events,
   state rows, records and ``codex-raw.jsonl``.
4. The recorded ``action.*`` events are fed, in order, to the live
   ``ProgressFrameRetention`` running on that copy (one action deferral, wait
   frames, latest, aliased ids and artifact references, scene evidence,
   holding-streak closures, cadence from the recorded
   ``storage.progress_frame_keep_every_rows``, shared artifacts and shared
   blobs), then flushed as a run stop does. Retroactively, more is known than
   live, so more is kept: the final alias state (every reply the run ever made),
   ``latest`` = the run's last observation, every holding-streak closure (also
   when ``features.held_perception`` was off), the evidence of every scene
   version (not only the heads), every observation whose pixels a scene
   snapshot lists, and every observation id that appears anywhere outside its
   own publication (any event other than ``action.started``/``action.progress``/
   ``observation.available``, any state row or record other than the
   observation itself, ``codex-raw.jsonl``). A retention fault fails closed.
   On the copy the planner declares as live does, and only records what it
   would unlink.
5. ``--apply``: with ``policy/gateway.lock`` held and the database unchanged
   since the copy, every new or changed ``storage_elision`` row (the live
   schema, reason ``progress_frame_not_exposed``) is written in one transaction,
   then the blob and its ``scene/resolved_blobs`` copy are unlinked (a hard link
   to the blob after ``scene_blob_links`` or the runs dedupe, or a separate copy:
   both names go, so the inode is freed unless linked elsewhere). A failed
   unlink is corrected as live does (records may over-declare, never
   under-declare). A ``*.lnk-tmp`` file in ``resolved_blobs`` (a dedupe in
   progress) refuses the run.

Kept untouched: bundles, robot state, calibration, pose samples, traces,
events, scores, evaluation files, native media and every other file.
Idempotent: a second ``--apply`` finds nothing and writes nothing.

Report: printed as JSON (one entry per run), written to ``--out`` when given,
and, when files were removed, stored in the run as ``storage_retention``/
``retro`` state and ``policy/storage-retention-retro.json`` (every pass
appended): counts, kept reasons, removed artifacts by kind, logical bytes,
bytes freed (allocated blocks of inodes whose last link went) and bytes still
held by links outside the run.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from ...core.contracts import utc_now
from ...core.storage.frame_retention import ELISION_KIND, ProgressFrameRetention, _PIXEL_KEYS
from ...core.storage.store import Store, _file_identity

EXCLUDED_PREFIXES = ()
# Baseline frameworks (case.json condition); never pruned.
BASELINE_CONDITIONS = frozenset(("agent2act", "pyrualean"))
TERMINAL = frozenset(("completed", "stopped", "failed"))
REPORT_NAME = "storage-retention-retro.json"
OBSERVATION_ID = re.compile(r"obs-[0-9a-f]{32}")
# Events that only publish a frame or report motion progress; a mention there is not an exposure.
PUBLICATION_EVENTS = frozenset(("action.started", "action.progress", "observation.available"))
UNSCANNED_STATES = frozenset((ELISION_KIND, "storage_retention"))


class Refused(Exception):
    """This run is not pruned; nothing was changed."""


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise Refused(f"unreadable:{Path(path).name}") from error


def _process_started_at(pid):
    """Start time (UTC epoch s) of a live process from /proc, or None when it cannot be read."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        boot = next(float(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                    if line.startswith("btime "))
        return boot + int(fields[19]) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def _alive(pid, finished_at=None):
    """The recorded process still runs. A live pid that started after ``finished_at`` is a reused pid."""
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    started = _process_started_at(pid)
    try:
        finished = datetime.fromisoformat(finished_at.replace("Z", "+00:00")).timestamp()
    except (AttributeError, TypeError, ValueError):
        return True
    return started is None or started <= finished


def _source_revision():
    root = Path(__file__).resolve().parents[3]
    try:
        revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                  timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return dict(revision=revision, dirty=bool(dirty))


def check_run(run_dir, excluded=EXCLUDED_PREFIXES):
    """Refusal checks that need no lock; returns (run_dir, policy store root, policy runtime)."""
    given = Path(run_dir)
    run_dir = given.resolve()
    for part in (*given.absolute().parts, *run_dir.parts):
        if any(part.startswith(prefix) for prefix in excluded):
            raise Refused("excluded_batch")
    if (run_dir / "case.json").exists() and _read_json(run_dir / "case.json").get("condition") in BASELINE_CONDITIONS:
        raise Refused("baseline_framework")
    root = run_dir / "policy"
    if not (root / "events.sqlite").is_file():
        raise Refused("no_auriga_policy_store")
    for path in (root / "events.sqlite", root / "events.sqlite-wal", root / "blobs"):
        if path.is_symlink():
            raise Refused("store_symlink_denied")
    runtime = _read_json(root / "runtime.json")
    case = _read_json(run_dir / "runtime.json") if (run_dir / "runtime.json").exists() else None
    if case is not None and (case.get("status") not in TERMINAL or not case.get("finished_at") or _alive(case.get("pid"), case.get("finished_at"))):
        raise Refused("case_runtime_not_finished")
    # A gateway whose last receipt was unknown ends with status 'unknown', and one stopped by the
    # native terminal during a motion keeps that action in 'active_action'; such a gateway is finished
    # only when the case runner recorded the case as finished too. The interrupted action has no
    # terminal event, so its progress frames are never candidates.
    status = runtime.get("status")
    if ((status not in TERMINAL and not (status == "unknown" and case is not None)) or not runtime.get("finished_at")
            or (runtime.get("active_action") is not None and case is None) or _alive(runtime.get("pid"), runtime.get("finished_at"))):
        raise Refused("policy_runtime_not_terminal")
    return run_dir, root, runtime


class _Planner(ProgressFrameRetention):
    """The live keep rules on a private copy of the database; removals are only recorded."""

    def __init__(self, store, scene_root, *, keep_every_rows, latest, protected):
        super().__init__(store, scene_root, keep_every_rows=keep_every_rows, latest=lambda: latest,
                         exclusive=None, held_memory=lambda: {})
        self.extra_protected = frozenset(protected)
        self.removed = []

    def _protected(self):
        return super()._protected() | self.extra_protected

    def _remove(self, info, path):
        self.removed.append((info, path))


def _scene_evidence(scene_root, sha_observations):
    """Observation ids of every scene version and of every snapshot's pixels; any unreadable file fails closed."""
    protected, versions, snapshots = set(), 0, 0
    for namespace in sorted(path for path in scene_root.glob("*") if path.is_dir()):
        try:
            if (namespace / "head.json").exists():
                json.loads((namespace / "head.json").read_text())["scene_version"]
            for path in sorted((namespace / "versions").glob("*.json")):
                protected.update(json.loads(path.read_text()).get("observation_ids") or [])
                versions += 1
            for path in sorted((namespace / "snapshots").glob("*.json")):
                for metadata in (json.loads(path.read_text()).get("resolved_artifacts") or {}).values():
                    protected.update(sha_observations.get(metadata["sha256"], ()))
                snapshots += 1
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            raise Refused("scene_evidence_unreadable") from error
    return protected, dict(scene_versions=versions, scene_snapshots=snapshots)


def _scan(text, wanted, found):
    for match in OBSERVATION_ID.findall(text):
        if match in wanted:
            found.add(match)


def _collect(store, root):
    """Read and check everything a decision needs (fail closed); returns the planner inputs."""
    observations = store.record_items("observation")
    sha_observations, ids = {}, []
    for identifier, bundle in observations.items():
        name = bundle.get("observation_id") or identifier
        if not isinstance(name, str) or not OBSERVATION_ID.fullmatch(name):
            raise Refused("observation_id_format_unknown")
        ids.append(name)
        try:
            if bundle.get("robot_state_ref"):
                store.resolve_artifact(bundle["robot_state_ref"], allowed_scopes=("actor",))
            for camera in bundle.get("cameras") or []:
                for key, _ in _PIXEL_KEYS:
                    if camera.get(key):
                        info, _ = store.artifact(camera[key])
                        sha_observations.setdefault(info["sha256"], set()).add(name)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise Refused("observation_evidence_unreadable") from error
    wanted, mentioned, actions, after = set(ids), set(), [], 0
    try:
        while True:
            page = store.events(after=after, limit=1000)
            if not page:
                break
            for event in page:
                kind = event.get("type") or ""
                if kind.startswith("action."):
                    actions.append(event)
                if kind not in PUBLICATION_EVENTS:
                    _scan(json.dumps(event), wanted, mentioned)
            after = page[-1]["server_seq"]
        with store.lock:
            for kind, body in store.db.execute("SELECT kind, body FROM state"):
                if kind not in UNSCANNED_STATES:
                    _scan(body, wanted, mentioned)
            for kind, body in store.db.execute("SELECT kind, body FROM records WHERE kind != 'observation'"):
                _scan(body, wanted, mentioned)
        raw = root / "codex-raw.jsonl"
        if raw.exists():
            with raw.open(errors="replace") as stream:
                for line in stream:
                    _scan(line, wanted, mentioned)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Refused("run_evidence_unreadable") from error
    evidence, scene = _scene_evidence(root / "scene", sha_observations)
    return dict(ids=ids, actions=actions, mentioned=mentioned, evidence=evidence, scene=scene)


def _links(plan, scene_blobs):
    """Allocated bytes per inode of each planned name (blob and scene copy), and which inodes would be freed."""
    inodes, names = {}, []
    for info, path in plan:
        for name, role in ((path, "blob"), (scene_blobs / info["sha256"], "scene")):
            try:
                stat = os.lstat(name)
            except FileNotFoundError:
                continue
            key = (stat.st_dev, stat.st_ino)
            entry = inodes.setdefault(key, dict(blocks=stat.st_blocks * 512, nlink=stat.st_nlink, names=0, roles=set()))
            entry["names"] += 1
            entry["roles"].add(role)
            names.append((name, role, key))
    freed = [entry for entry in inodes.values() if entry["names"] >= entry["nlink"]]
    held = [entry for entry in inodes.values() if entry["names"] < entry["nlink"]]
    return inodes, names, dict(
        blob_files=sum(1 for _, role, _ in names if role == "blob"),
        scene_files=sum(1 for _, role, _ in names if role == "scene"),
        scene_hard_links=sum(1 for entry in inodes.values() if entry["roles"] == {"blob", "scene"}),
        freed_inodes=len(freed), freed_bytes=sum(entry["blocks"] for entry in freed),
        externally_linked_inodes=len(held), externally_linked_bytes=sum(entry["blocks"] for entry in held))


def _snapshot(root, directory):
    database, wal = root / "events.sqlite", root / "events.sqlite-wal"
    before = {path: _file_identity(path) for path in (database, wal) if path.exists()}
    for path in before:
        shutil.copyfile(path, directory / path.name)
    after = {path: _file_identity(path) for path in (database, wal) if path.exists()}
    if before != after:
        raise Refused("archived_database_changed_during_snapshot")
    return before


def _lock(root, apply):
    path = root / "gateway.lock"
    if not path.exists() and not apply:
        return None
    stream = path.open("a")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        stream.close()
        raise Refused("gateway_lock_held") from None
    return stream


def prune_run(run_dir, *, apply=False, excluded=EXCLUDED_PREFIXES, tmp=None):
    """Plan (and with ``apply`` perform) the retroactive prune of one case; returns its report."""
    report = dict(schema_version="1", tool="auriga.apps.robocoliseum.retro_prune", run_dir=str(run_dir),
                  mode="apply" if apply else "dry_run", started_at=utc_now(), source=_source_revision())
    try:
        run_dir, root, runtime = check_run(run_dir, excluded)
    except Refused as error:
        return dict(report, status="refused", reason=str(error), finished_at=utc_now())
    report.update(run_dir=str(run_dir), interrupted_action=runtime.get("active_action"))
    lock = None
    try:
        lock = _lock(root, apply)
        manifest = _read_json(root / "manifest.json") if (root / "manifest.json").exists() else {}
        config = _read_json(root / "effective_config.json") if (root / "effective_config.json").exists() else {}
        storage = config.get("storage") or {}
        keep_every = storage.get("progress_frame_keep_every_rows", 0) if storage.get("progress_frames") == "exposed_only" else 0
        report["recorded_progress_frames"] = storage.get("progress_frames", "full")
        with tempfile.TemporaryDirectory(prefix="auriga-retro-", dir=tmp) as directory:
            identity = _snapshot(root, Path(directory))
            copy = Store(Path(directory), manifest if isinstance(manifest, dict) else {})
            try:
                copy.root, copy.blobs = root, root / "blobs"
                existing = {record["observation_id"]: record for record in copy.states(ELISION_KIND)}
                inputs = _collect(copy, root)
                planner = _Planner(copy, root / "scene", keep_every_rows=keep_every if type(keep_every) is int else 0,
                                   latest=inputs["ids"][-1] if inputs["ids"] else None,
                                   protected=inputs["mentioned"] | inputs["evidence"])
                for event in inputs["actions"]:
                    planner.on_event(event)
                retention = dict(planner.flush())
                if retention.get("failures"):
                    raise Refused("retention_fault")
                records = {record["observation_id"]: record for record in copy.states(ELISION_KIND)}
            finally:
                copy.close()
        changed = {key: value for key, value in records.items() if existing.get(key) != value}
        plan = planner.removed
        by_kind = {}
        for info, _ in plan:
            by_kind[info["kind"]] = by_kind.get(info["kind"], 0) + 1
        inodes, names, files = _links(plan, root / "scene" / "resolved_blobs")
        report.update(observations=len(inputs["ids"]), actions=retention.get("actions"), retention=retention,
                      retro_protected=dict(mentioned=len(inputs["mentioned"]), scene_evidence=len(inputs["evidence"]),
                                           **inputs["scene"]),
                      declared_observations=len(changed),
                      elided_observations=len(set(changed) - set(existing)),
                      elided_artifacts=len(plan), elided_by_kind=by_kind,
                      elided_bytes=sum(info["byte_size"] for info, _ in plan), files=files,
                      elided_observation_ids=sorted(set(changed) - set(existing)))
        if not apply:
            return dict(report, status="dry_run", finished_at=utc_now())
        if not plan and not changed:
            return dict(report, status="nothing_to_prune", finished_at=utc_now())
        if any((root / "scene" / "resolved_blobs").glob("*.lnk-tmp")):
            raise Refused("scene_blob_dedupe_in_progress")
        try:
            unchanged = {path: _file_identity(path) for path in identity} == identity and (
                (root / "events.sqlite-wal") in identity or not (root / "events.sqlite-wal").exists())
        except OSError:
            unchanged = False
        if not unchanged:
            raise Refused("archived_database_changed_since_plan")
        store = Store(root, manifest if isinstance(manifest, dict) else {})
        try:
            passes = list((store.read_state("storage_retention", "retro") or {}).get("passes") or [])
            # 1. declare: every new or extended elision row, one transaction, before any file goes
            store.set_states(ELISION_KIND, changed)
            pending = {key: value for key, value in report.items() if key != "elided_observation_ids"}
            store.set_state("storage_retention", "retro", dict(status="declared", passes=passes, pending=pending))
            # 2. remove: blob and scene copy (hard link or separate copy)
            errors = []
            for info, path in plan:
                # the scene copy goes only after its blob did, so a kept blob keeps its scene copy too
                for name, role in ((path, "blob"), (root / "scene" / "resolved_blobs" / info["sha256"], "scene")):
                    try:
                        os.unlink(name)
                    except FileNotFoundError:
                        pass
                    except OSError as error:
                        errors.append(dict(path=str(name.relative_to(root)), role=role, error=type(error).__name__))
                        break
            still = {info["artifact_id"] for info, path in plan if path.exists()}
            if still:  # as live: correct to what was removed; may over-declare, never under-declare
                store.set_states(ELISION_KIND, {key: dict(value, artifacts=[item for item in value["artifacts"]
                                                                            if item["artifact_id"] not in still])
                                                for key, value in changed.items()})
            gone = [entry for key, entry in inodes.items()
                    if not any(os.path.lexists(name) for name, _, inode in names if inode == key)]
            files.update(removed_inodes=len(gone), removed_inode_bytes=sum(entry["blocks"] for entry in gone),
                         measured_freed_bytes=sum(entry["blocks"] for entry in gone if entry["names"] >= entry["nlink"]))
            report.update(status="pruned" if not errors else "pruned_with_errors", unlink_errors=errors,
                          artifacts_still_present=len(still), finished_at=utc_now())
            passes.append({key: value for key, value in report.items() if key != "elided_observation_ids"})
            store.set_state("storage_retention", "retro", dict(status=report["status"], passes=passes))
        finally:
            store.close()
        path = root / REPORT_NAME
        previous = json.loads(path.read_text()).get("passes", []) if path.exists() else []
        temporary = path.with_name("." + REPORT_NAME + ".tmp")
        temporary.write_text(json.dumps(dict(passes=[*previous, report]), indent=1, sort_keys=True) + "\n")
        os.replace(temporary, path)
        return report
    except Refused as error:
        return dict(report, status="refused", reason=str(error), finished_at=utc_now())
    finally:
        if lock is not None:
            lock.close()


def _cases(args):
    runs = [Path(path) for path in args.run]
    for batch in args.batch:
        runs.extend(sorted(path for path in Path(batch).iterdir() if path.is_dir()))
    return runs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", action="append", default=[], help="Case directory (holding policy/); repeatable.")
    parser.add_argument("--batch", action="append", default=[], help="Batch directory: every case in it; repeatable.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Report only (the default).")
    mode.add_argument("--apply", action="store_true", help="Declare and remove the planned files.")
    parser.add_argument("--out", type=Path, help="Directory for one report JSON per case and summary.json.")
    parser.add_argument("--tmp", type=Path, help="Directory for the private database copies (default: system temp).")
    parser.add_argument("--exclude-prefix", action="append", default=[],
                        help="Batch-name prefix to refuse (e.g. a batch still being evaluated); repeatable.")
    args = parser.parse_args(argv)
    runs = _cases(args)
    if not runs:
        parser.error("give --run or --batch")
    excluded = (*EXCLUDED_PREFIXES, *args.exclude_prefix)
    reports = []
    for run in runs:
        report = prune_run(run, apply=args.apply, excluded=excluded, tmp=args.tmp)
        reports.append(report)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            name = f"{Path(report['run_dir']).parent.name}__{Path(report['run_dir']).name}.json"
            (args.out / name).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
        print(json.dumps({key: report.get(key) for key in ("run_dir", "status", "reason", "elided_artifacts",
                                                           "elided_bytes", "files")}, sort_keys=True), flush=True)
    summary = dict(runs=len(reports), by_status={},
                   elided_artifacts=sum(report.get("elided_artifacts") or 0 for report in reports),
                   elided_bytes=sum(report.get("elided_bytes") or 0 for report in reports),
                   predicted_freed_bytes=sum((report.get("files") or {}).get("freed_bytes", 0) for report in reports),
                   measured_freed_bytes=sum((report.get("files") or {}).get("measured_freed_bytes", 0) for report in reports))
    for report in reports:
        summary["by_status"][report["status"]] = summary["by_status"].get(report["status"], 0) + 1
    if args.out:
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))
    return 1 if summary["by_status"].get("pruned_with_errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
