"""Trusted local process liveness for a policy whose simulator the runner owns.

This is not model input, an action/score interface, or a replacement for a
network reconnect policy. Only a matching finalized native result and owned
container exit can end the local policy's post-episode reconnect grace.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import time

from .cleanup import native_cleanup_projection
from .evaluation import read_evaluation
from .native import utc_now, write_json
from .protocol import IDENTITY_FIELDS, identity


def _owned_run_directory(case: dict, run_dir: str | Path) -> Path | None:
    supplied, declared = Path(run_dir), Path(case["run_dir"])
    root = supplied.resolve()
    if supplied.is_symlink() or declared.is_symlink() or root != declared.resolve():
        return None
    for relative in ("native-process-exited.json", "native-result-binding.json", "native-evaluation-original.json",
                     "native-close.json", "native-application-exit.json",
                     "private/native-container/identity.json", "private/native-container/cleanup.json"):
        path = root / relative
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            return None
    return root


def publish_native_process_exit(case: dict, run_dir: str | Path, process) -> dict:
    """Publish after native exit, before waiting for finite policy final files."""
    if case.get("condition") != "pyrualean":
        return {"status": "not_applicable"}
    run_dir = _owned_run_directory(case, run_dir)
    if run_dir is None:
        return {"status": "not_published", "reason": "native_exit_evidence_path_mismatch_or_symlink"}
    code = process.poll()
    if code is None:
        return {"status": "not_published", "reason": "native_process_still_running"}
    if type(code) is not int or code != 0:
        return {"status": "not_published", "reason": "native_wrapper_exit_not_successful"}
    cleanup = native_cleanup_projection(case, run_dir,
        {"started": True, "process_exited": True, "exit_code": code, "forced": False})
    if (cleanup.get("process_exit_confirmed") is not True or cleanup.get("container_removed") is not True
            or cleanup.get("container_exit_code") != 0 or cleanup.get("forced_termination") is not False):
        return {"status": "not_published", "reason": "owned_native_exit_unconfirmed"}
    evaluation = read_evaluation(case, run_dir)
    if evaluation.get("valid_episode") is not True:
        return {"status": "not_published", "reason": "finalized_native_score_unavailable"}
    receipt = {"version": 1, "case_id": case["case_id"], "condition": case["condition"],
        "run_dir": str(run_dir), "identity": identity(case), "container_id": cleanup["container_id"],
        "native_task_uid": evaluation["native_result"]["task_uid"],
        "native_finished_at": evaluation["finished_at"], "container_exit_confirmed": True,
        "container_removed": True, "official_result_finalized": True,
        "published_at": utc_now(), "purpose": "local_owned_run_liveness_only"}
    path = run_dir / "native-process-exited.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if any(existing.get(key) != value for key, value in receipt.items() if key != "published_at"):
            raise ValueError("native_process_exit_notice_conflict")
    else:
        write_json(path, receipt)
    return {"status": "published", "path": str(path), "container_id": cleanup["container_id"]}


def verified_native_process_exit(case: dict, run_dir: str | Path) -> bool:
    """Read the sidecar plus its original typed evidence; a disconnect is insufficient."""
    run_dir = _owned_run_directory(case, run_dir)
    if run_dir is None:
        return False
    try:
        notice = json.loads((run_dir / "native-process-exited.json").read_text())
        owner = json.loads((run_dir / "private/native-container/identity.json").read_text())
        binding = json.loads((run_dir / "native-result-binding.json").read_text())
    except (OSError, ValueError):
        return False
    if (not isinstance(notice, dict) or not isinstance(owner, dict) or not isinstance(binding, dict)
            or notice.get("version") != 1
            or notice.get("case_id") != case["case_id"] or notice.get("condition") != case["condition"]
            or notice.get("run_dir") != str(run_dir) or notice.get("identity") != identity(case)
            or notice.get("container_id") != owner.get("container_id")
            or notice.get("native_task_uid") != binding.get("task_uid")
            or notice.get("container_exit_confirmed") is not True
            or notice.get("container_removed") is not True or notice.get("official_result_finalized") is not True):
        return False
    cleanup = native_cleanup_projection(case, run_dir,
        {"started": True, "process_exited": True, "exit_code": 0, "forced": False})
    if (cleanup.get("process_exit_confirmed") is not True or cleanup.get("container_removed") is not True
            or cleanup.get("container_exit_code") != 0 or cleanup.get("forced_termination") is not False):
        return False
    evaluation = read_evaluation(case, run_dir)
    return (evaluation.get("valid_episode") is True
            and evaluation["native_result"]["task_uid"] == notice["native_task_uid"]
            and evaluation.get("finished_at") == notice.get("native_finished_at"))


class OwnedBenchmark:
    """Delegate the public benchmark adapter, adding only owned post-terminal liveness."""
    def __init__(self, benchmark, case: dict, run_dir: str | Path):
        self._benchmark = benchmark
        self._case = {key: deepcopy(case[key]) for key in (
            *IDENTITY_FIELDS, "case_id", "condition", "run_dir", "instruction", "evaluation_task_name") if key in case}
        if isinstance(case.get("native"), dict):
            self._case["native"] = {"root": case["native"]["root"]}
        self._run_dir = Path(run_dir)
        self._owner_exit_seen = False

    def __getattr__(self, name):
        return getattr(self._benchmark, name)

    def alive(self) -> bool:
        bridge = self._benchmark.bridge
        # Do not introduce a new in-episode stopping route. Even a valid owner
        # file is ignored until the ordinary protocol has closed this episode.
        episode, closed = getattr(bridge, "episode", 0), getattr(bridge, "closed", 0)
        if (not self._owner_exit_seen and type(episode) is int and episode > 0
                and type(closed) is int and closed >= episode
                and verified_native_process_exit(self._case, self._run_dir)):
            bridge.end_run("owner_verified_native_process_exit")
            self._owner_exit_seen = True
        return self._benchmark.alive()

    def wait(self, timeout_s: float) -> bool:
        # Same caller-provided deadline and polling interval as public Benchmark.wait.
        # Calling the delegate's bound wait would bypass this instance's alive().
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if not self.alive():
                return True
            time.sleep(2.0)
        return False
