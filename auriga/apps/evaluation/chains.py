"""Chained evaluation-queue cases: a case that starts from a file its predecessor case's run left behind.

A manifest case may declare (queue-only keys, never passed to the gateway as such):

* ``case_id``: its identity in the manifest (``[A-Za-z0-9_.-]+``, unique), the name a successor depends on;
* ``depends_on``: the ``case_id`` of an earlier case of the same manifest, or of a predecessor that ran in an earlier
  queue (a continuation manifest's ``chain_predecessors``);
* ``inherit_artifact``: the file of the predecessor's run it starts from, relative to that run directory; required with
  ``depends_on``, and one of the files the backend of the queue's environment declares (``factory.chain_artifacts``;
  RoboCasa: ``private/robot/trial_rng_snapshot.json``).

Chains are linear (a case has at most one successor), every member uses its predecessor's checkout, and when both
declare ``trial_index`` the successor's is the predecessor's plus one. A successor is admitted only after its
predecessor finished: the predecessor's last launched attempt exited with confirmed cleanup (no process of it can still
write the file) and left the artifact as a regular file inside its run directory. The queue records the artifact on the
successor (``inherited_artifact``: path, sha256, size, the predecessor attempt), hashes it again at launch and passes it
to the gateway (``--inherited-artifact``, ``--inherited-artifact-sha256``; run.inherited_artifact). A predecessor that
the queue relaunches (a declared native failure before any native step) is waited for. When a predecessor ends without a
usable artifact, never starts, or its cleanup is unconfirmed, the successor and every later member of its chain are not
started (``not_started_reason: chain_broken``, ``chain.broken_reason`` and ``chain.broken_at``). Nothing is rerun.

``continuation_manifest`` continues the chains of a terminal queue after a queue restart: the cases that never launched,
at their original run and memory directories, with every predecessor that ran in an earlier queue recorded in
``chain_predecessors``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re

from .retry import cleanup_confirmed, logical_id

CASE_ID = re.compile(r"[A-Za-z0-9_.-]+")
# Case keys the queue reads and never passes to the gateway.
CHAIN_CASE_KEYS = ("case_id", "depends_on", "inherit_artifact")
TERMINAL_QUEUE_STATES = ("finished", "failed", "interrupted", "gpu_wait_timeout")
# chain.status values of a successor: waiting for its predecessor, released (the artifact recorded), broken.
WAITING, RELEASED, BROKEN = "waiting", "released", "broken"


class ChainBreak(ValueError):
    """A successor cannot start from its predecessor (``reason``)."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _relative_artifact(value):
    if not isinstance(value, str) or not value or value.startswith("/") or "\\" in value:
        return None
    path = PurePosixPath(value)
    if any(part in ("", ".", "..") for part in path.parts) or path.as_posix() != value:
        return None
    return value


def chain_plan(cases, external=None, declared_artifacts=()):
    """Validate the chain keys of ``cases`` (manifest order) against ``external`` predecessors
    (``chain_predecessors``: case_id -> record) and the backend's declared artifacts. Returns
    ``{index: {case_id, depends_on, inherit_artifact, predecessor_index, external}}`` for every case that declares
    ``case_id``; ValueError names the first rule a manifest breaks."""
    external = external or {}
    if not isinstance(external, dict):
        raise ValueError("chain_predecessors must map case_id to a predecessor record")
    plan, index_of, successor_of = {}, {}, {}
    for index, case in enumerate(cases):
        case_id, depends_on, artifact = (case.get(key) for key in CHAIN_CASE_KEYS)
        if case_id is None:
            if depends_on is not None or artifact is not None:
                raise ValueError("chain_case_requires_case_id")
            continue
        if not isinstance(case_id, str) or not CASE_ID.fullmatch(case_id):
            raise ValueError("invalid_case_id: " + repr(case_id))
        if case_id in index_of or case_id in external:
            raise ValueError("duplicate_case_id: " + case_id)
        if (depends_on is None) != (artifact is None):
            raise ValueError("chain_case_requires_depends_on_and_inherit_artifact: " + case_id)
        member = dict(case_id=case_id, depends_on=depends_on, inherit_artifact=artifact, predecessor_index=None,
                      external=None)
        if depends_on is not None:
            if _relative_artifact(artifact) is None:
                raise ValueError("invalid_inherit_artifact: a relative POSIX path inside the predecessor run: "
                                 + repr(artifact))
            if artifact not in declared_artifacts:
                raise ValueError(f"inherit_artifact_not_declared_by_backend: {artifact} (declared: "
                                 f"{', '.join(declared_artifacts) or 'none'})")
            if depends_on in index_of:
                predecessor = cases[index_of[depends_on]]
                member["predecessor_index"] = index_of[depends_on]
                if predecessor.get("cwd") != case.get("cwd"):
                    raise ValueError("chain_members_require_one_checkout: " + case_id)
                trials = (predecessor.get("trial_index"), case.get("trial_index"))
                if all(type(value) is int for value in trials) and trials[1] != trials[0] + 1:
                    raise ValueError("chain_trial_index_must_follow_its_predecessor: " + case_id)
            elif depends_on in external:
                record = external[depends_on]
                if not isinstance(record, dict) or not isinstance(record.get("run_dir"), str):
                    raise ValueError("chain_predecessor_record_requires_run_dir: " + depends_on)
                member["external"] = record
            else:
                raise ValueError("chain_depends_on_requires_an_earlier_case: " + case_id + " -> " + str(depends_on))
            if depends_on in successor_of:
                # Two successors would start from one state: both would draw the same scene.
                raise ValueError("chain_predecessor_has_two_successors: " + depends_on)
            successor_of[depends_on] = case_id
        index_of[case_id] = index
        plan[index] = member
    return plan


def provisional_inheritance(cases, plan):
    """``{index: {path}}`` of every chained case: the artifact path of its predecessor's first attempt (or external
    run), for validating launch configurations before anything ran. The path need not exist yet."""
    result = {}
    for index, member in plan.items():
        if member["depends_on"] is None:
            continue
        source = (member["external"]["run_dir"] if member["external"] is not None
                  else cases[member["predecessor_index"]]["run_dir"])
        result[index] = {"path": str(Path(source) / member["inherit_artifact"]), "sha256": None}
    return result


def resolve_artifact(run_dir, relative):
    """The inherited artifact of a finished predecessor run: ``{path, sha256, bytes}``. ChainBreak
    (``predecessor_artifact_missing``) when it is missing, not a regular file, a symlink, or outside the run."""
    root = Path(run_dir).resolve()
    path = root / relative
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError):
        raise ChainBreak("predecessor_artifact_missing") from None
    if path.is_symlink() or not resolved.is_file() or root not in resolved.parents:
        raise ChainBreak("predecessor_artifact_missing")
    data = resolved.read_bytes()
    return {"path": str(resolved), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def verify_inherited(inherited):
    """Hash a released artifact again at launch; ChainBreak (``inherited_artifact_changed``) when it differs."""
    if not isinstance(inherited, dict):
        raise ChainBreak("inherited_artifact_missing")
    path = Path(inherited["path"])
    try:
        data = path.read_bytes() if path.is_file() and not path.is_symlink() else None
    except OSError:
        data = None
    if data is None or hashlib.sha256(data).hexdigest() != inherited.get("sha256"):
        raise ChainBreak("inherited_artifact_changed")
    return inherited


def continuation_manifest(source):
    """``(manifest, record)`` continuing the chains of the terminal queue output ``source`` (never written to).

    The manifest is the source's own, with ``cases`` replaced by the cases whose logical task never launched (in their
    order, at their original run and memory directories, which were never created) and ``chain_predecessors`` naming,
    for every remaining case whose predecessor ran (in this or an earlier queue), that predecessor's last launched
    attempt: its run directory, attempt number, whether its cleanup was confirmed, and the source queue. A queue with
    a running or starting attempt is refused: its processes may still write the artifacts."""
    source = Path(source).resolve()
    raw = (source / "state.json").read_bytes()
    state = json.loads(raw)
    if state.get("status") not in TERMINAL_QUEUE_STATES:
        raise ValueError("chain_continuation_requires_a_terminal_queue: status " + str(state.get("status")))
    manifest = json.loads((source / "config.json").read_text())["manifest"]
    entries = list(state.get("prior_attempts", [])) + list(state["cases"])
    if any(entry.get("status") in ("running", "starting") for entry in entries):
        raise ValueError("chain_continuation_refuses_active_or_unconfirmed_attempts")
    launched = {}
    for entry in entries:
        if entry.get("status") == "not_started":
            continue
        task = entry.get("logical_task_id") or logical_id(entry["case"]["run_dir"])
        if task not in launched or entry.get("attempt_number", 1) >= launched[task].get("attempt_number", 1):
            launched[task] = entry
    cases = manifest["cases"]
    remaining = [case for case in cases if logical_id(case["run_dir"]) not in launched]
    if not remaining:
        raise ValueError("chain_continuation_has_no_remaining_cases")
    remaining_ids = {case.get("case_id") for case in remaining}
    by_case_id = {entry["case"].get("case_id"): entry for entry in launched.values() if entry["case"].get("case_id")}
    previous = manifest.get("chain_predecessors") or {}
    digest = hashlib.sha256(raw).hexdigest()
    predecessors = {}
    for case in remaining:
        depends_on = case.get("depends_on")
        if depends_on is None or depends_on in remaining_ids:
            continue
        if depends_on in by_case_id:
            entry = by_case_id[depends_on]
            predecessors[depends_on] = dict(run_dir=entry["case"]["run_dir"], attempt_number=entry.get("attempt_number", 1),
                                            status=entry.get("status"), retry_status=entry.get("retry_status"),
                                            cleanup_confirmed=cleanup_confirmed(entry), source_queue=str(source),
                                            source_state_sha256=digest)
        elif depends_on in previous:
            predecessors[depends_on] = previous[depends_on]
        else:
            # The source queue validated its chains, so a predecessor is a remaining, launched or external case.
            raise ValueError("chain_continuation_predecessor_unknown: " + str(depends_on))
    record = dict(source_queue=str(source), source_state_sha256=digest, source_status=state.get("status"),
                  remaining_cases=len(remaining), launched_logical_tasks=len(launched),
                  previous=manifest.get("continuation_of"))
    continued = {key: value for key, value in manifest.items() if key not in ("config_compatibility",)}
    continued.update(cases=remaining, chain_predecessors=predecessors, continuation_of=record)
    return continued, record
