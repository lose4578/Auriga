"""Project owned Docker/native close facts onto the existing queue cleanup port."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from .protocol import identity


def _read(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def expected_container_name(run_dir: str | Path) -> str:
    """The native wrapper names its one container after the resolved run directory."""
    return "auriga-rc-" + hashlib.sha256(str(Path(run_dir).resolve()).encode()).hexdigest()[:24]


def owned_container_identity(case: dict, run_dir: str | Path) -> dict | None:
    run_dir = Path(run_dir).resolve()
    owner = _read(run_dir / "private/native-container/identity.json")
    owned = (owner.get("case_id") == case["case_id"] and owner.get("condition") == case["condition"]
             and owner.get("run_dir") == str(run_dir) and owner.get("name") == expected_container_name(run_dir)
             and isinstance(owner.get("container_id"), str)
             and re.fullmatch(r"[0-9a-f]{64}", owner["container_id"]) is not None)
    return owner if owned else None


def native_cleanup_projection(case: dict, run_dir: str | Path, wrapper: dict) -> dict:
    """Never use an exited wrapper PID as evidence that its container is stopped.

    ``process_exit_confirmed=False`` means absence of affirmative stop evidence;
    it intentionally keeps the existing queue's GPU quarantine gate closed.
    Only an owned host container PID with recorded start ticks may be supplied
    to the queue's PID-identity fallback. Container-namespace PIDs are excluded.
    """
    run_dir = Path(run_dir).resolve()
    result = {"process_exit_confirmed": False, "native_close_acknowledged": None,
              "status": "unknown", "forced_termination": None, "evidence": [],
              "container_exit_code": None,
              "wrapper_exit_code": wrapper.get("exit_code") if type(wrapper.get("exit_code")) is int else None}
    if run_dir != Path(case["run_dir"]).resolve():
        return {**result, "reason": "cleanup_case_run_mismatch"}
    if wrapper.get("started") is False:
        return {**result, "process_exit_confirmed": True, "status": "not_started",
                "forced_termination": False, "reason": "native_process_was_not_launched"}
    private = run_dir / "private/native-container"
    owner = owned_container_identity(case, run_dir)
    if owner is None:
        reconcile = _read(private / "reconcile.json")
        if (not (private / "identity.json").exists() and wrapper.get("process_exited") is True
                and reconcile.get("case_id") == case["case_id"] and reconcile.get("condition") == case["condition"]
                and reconcile.get("run_dir") == str(run_dir) and reconcile.get("name") == expected_container_name(run_dir)
                and reconcile.get("outcome") in ("absent", "created_removed")):
            # The wrapper exited before recording a container (for example a
            # timed-out ``docker create``), and the runner confirmed that no
            # container with the owned name exists, so nothing can hold the GPU.
            # Only this case fails; the queue need not quarantine its GPU.
            return {**result, "process_exit_confirmed": True, "status": "failed", "forced_termination": False,
                    "reason": "native_container_never_started", "container_reconcile": reconcile["outcome"],
                    "evidence": ["private/native-container/reconcile.json"]}
        result["reason"] = "owned_container_identity_missing_or_mismatched"
        return result
    result["container_id"] = owner["container_id"]
    result["evidence"].append("private/native-container/identity.json")
    pid, ticks = owner.get("host_pid"), owner.get("host_start_ticks")
    if type(pid) is int and pid > 0 and type(ticks) is int and ticks >= 0:
        result.update(pid=pid, start_ticks=ticks)
    cleanup = _read(private / "cleanup.json")
    if (cleanup.get("container_id") != owner["container_id"] or cleanup.get("case_id") != case["case_id"]
            or cleanup.get("condition") != case["condition"] or cleanup.get("run_dir") != str(run_dir)):
        result["reason"] = "container_cleanup_identity_missing_or_mismatched"
        return result
    result["evidence"].append("private/native-container/cleanup.json")
    stopped = (cleanup.get("Running") is False and cleanup.get("Status") in ("exited", "dead")
               and type(cleanup.get("ExitCode")) is int and cleanup.get("state_inspected") is True
               and isinstance(cleanup.get("FinishedAt"), str)
               and cleanup["FinishedAt"] not in ("", "0001-01-01T00:00:00Z"))
    result.update(container_stopped_confirmed=stopped,
                  container_exit_code=cleanup.get("ExitCode") if type(cleanup.get("ExitCode")) is int else None,
                  container_removed=cleanup.get("container_removed") if type(cleanup.get("container_removed")) is bool else None)
    forced = True if cleanup.get("forced_termination") is True or cleanup.get("OOMKilled") is True else (
        False if cleanup.get("forced_termination") is False and cleanup.get("OOMKilled") is False else None)
    result["forced_termination"] = forced
    # A container exit inspection is a separate fact from wrapper process exit.
    result["process_exit_confirmed"] = stopped
    close = _read(run_dir / "native-close.json")
    app = _read(run_dir / "native-application-exit.json")
    close_bound = (close.get("case_id") == case["case_id"] and close.get("condition") == case["condition"]
                   and close.get("identity") == identity(case) and close.get("container_id") == owner["container_id"])
    app_bound = (app.get("identity") == identity(case) and app.get("case_id") == case["case_id"]
                 and app.get("condition") == case["condition"] and app.get("container_id") == owner["container_id"])
    if close_bound:
        result["evidence"].append("native-close.json")
        if close.get("native_close_acknowledged") is False:
            result["native_close_acknowledged"] = False
        elif (close.get("native_close_acknowledged") is True and close.get("close_returned") is True
                and close.get("skip_cleanup") is not True
                and stopped and forced is False and app_bound and app.get("application_returned") is True
                and type(app.get("exit_code")) is int and app["exit_code"] == 0):
            result["native_close_acknowledged"] = True
            result["native_close_acknowledgment_source"] = "returned_close_and_application_exit"
            result["evidence"].append("native-application-exit.json")
        elif (close.get("version") == 2 and close.get("status") == "framework_shutdown_requested"
                and close.get("completion_kind") == "sdk_framework_release"
                and close.get("framework_release_called") is True
                and close.get("framework_release_thread_matches") is True
                and close.get("graceful_cleanup_requested") is True and close.get("skip_cleanup") is False
                and close.get("close_returned") is False and stopped and forced is False
                and result["container_removed"] is True and result["container_exit_code"] == 0
                and wrapper.get("process_exited") is True and wrapper.get("forced") is False
                and result["wrapper_exit_code"] == 0):
            # This SDK terminates Python inside IApp.shutdown_and_release_framework.
            # The checkpoint proves that the current close thread reached that
            # native release path; the owned container independently proves exit.
            # A legacy "closing" marker alone does not satisfy this contract.
            result["native_close_acknowledged"] = True
            result["native_close_acknowledgment_source"] = "sdk_framework_release_and_container_exit"
            result["plugin_teardown_verified"] = None
    if not stopped:
        result.update(status="unknown", reason="container_stop_unconfirmed")
    elif forced is True:
        result.update(status="forced_termination", reason="native_container_forced_stop")
    elif any(type(result[key]) is int and result[key] != 0 for key in ("container_exit_code", "wrapper_exit_code")):
        result.update(status="failed", reason="native_process_nonzero_exit")
    elif (result["native_close_acknowledged"] is True and result["container_removed"] is True
          and wrapper.get("process_exited") is True and wrapper.get("forced") is False
          and result["container_exit_code"] == 0 and result["wrapper_exit_code"] == 0):
        result.update(status="completed", reason=None)
    else:
        result.update(status="unknown", reason="native_close_or_container_removal_unconfirmed")
    return result
