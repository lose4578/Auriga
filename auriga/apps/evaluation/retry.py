"""Evidence and bookkeeping for fresh-episode retries after native GPU OOM or another declared native failure.

The same path covers every native infrastructure failure the backend of the queue's environment declares retryable
(its ``native_failures``, read through ``auriga.robot.backends.factory.retryable_native_failures``); the historical
field names (``oom_evidence``, ``oom_retry``) are kept for every declared failure.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import secrets
import time
import uuid

from auriga.core.config import Config, OomRetryConfig
from auriga.core.observation_policy import compliance_profile
from auriga.robot.backends.factory import recorded_native_verdict, retryable_native_failures
from auriga.apps.library.scoring import load_effective_summary
from auriga.apps.evaluation.provenance import CHECKOUT_LAYOUTS
from auriga.core import legacy_names as legacy


DEFAULT_POLICY = OomRetryConfig().to_dict()
LOG_TAIL_BYTES = 1024 * 1024
# Archives and callers without an environment are RoboDojo queues.
DEFAULT_ENVIRONMENT = "robodojo"
# Exception-shaped native failures; Codex failures may quote model text and need native-log evidence instead.
NATIVE_EXCEPTION_REASON = re.compile(r"^(?:bootstrap_failed: )?(?:RuntimeError|(?:torch\.)?(?:cuda\.)?OutOfMemoryError):")


def retry_policy(manifest):
    supplied = manifest.get("oom_retry", {})
    if not isinstance(supplied, dict) or supplied.keys() - DEFAULT_POLICY.keys():
        raise ValueError("oom_retry accepts max_retries, initial_delay_s, backoff_multiplier, max_delay_s")
    policy = {**DEFAULT_POLICY, **supplied}
    if type(policy["max_retries"]) is not int or not 0 <= policy["max_retries"] <= 20:
        raise ValueError("oom_retry.max_retries must be an integer between 0 and 20")
    for name in ("initial_delay_s", "backoff_multiplier", "max_delay_s"):
        value = policy[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 1:
            raise ValueError("oom_retry." + name + " must be finite and >= 1")
    return policy


def retry_delay(policy, attempt_number):
    delay = min(policy["max_delay_s"], policy["initial_delay_s"])
    for _ in range(attempt_number - 1):
        if delay >= policy["max_delay_s"] / policy["backoff_multiplier"]:
            return policy["max_delay_s"]
        delay *= policy["backoff_multiplier"]
    return delay


def logical_id(run_dir):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, str(Path(run_dir).resolve())))


def retry_run_dir(root_run_dir, attempt_number):
    root = Path(root_run_dir)
    return str(root.with_name(root.name + f".oom-retry-{attempt_number - 1:02d}"))


# Manifest ``case_naming`` value: every attempt's run and grasp-memory directory is named by its own random case
# token (``c`` + 12 hex digits), so a path the actor can see (its working directory, the run id) names no task, seed,
# split or attempt; the token -> case mapping stays in the observer manifest and queue state. A retry or recovery gets
# fresh tokens in the same parent directories instead of an ``.oom-retry-NN`` suffix.
OPAQUE_NAMING = "opaque_per_attempt"
CASE_TOKEN = re.compile(r"c[0-9a-f]{12}")


def case_naming(manifest):
    """The manifest's declared attempt directory naming (``opaque_per_attempt``), or None (case-named directories
    with ``.oom-retry-NN`` retries)."""
    value = manifest.get("case_naming")
    if value not in (None, OPAQUE_NAMING):
        raise ValueError("case_naming accepts only opaque_per_attempt")
    return value


def new_case_token():
    """A fresh opaque case token: ``c`` followed by 12 random hex digits (48 bits)."""
    return "c" + secrets.token_hex(6)


def attempt_dir(root_dir, attempt_number, naming, taken=()):
    """Directory of attempt ``attempt_number`` (2, 3, ...) of the case whose first attempt used ``root_dir``.

    Case-named manifests use ``<root_dir>.oom-retry-NN``. Opaque naming draws a fresh token next to ``root_dir`` that
    neither exists nor is in ``taken`` (paths already assigned), so the actor cannot tell a retry from a first
    attempt."""
    if naming != OPAQUE_NAMING:
        return retry_run_dir(root_dir, attempt_number)
    parent, used = Path(root_dir).parent, {str(Path(path)) for path in taken}
    while True:
        candidate = parent / new_case_token()
        if not candidate.exists() and not candidate.is_symlink() and str(candidate) not in used:
            return str(candidate)


def validate_opaque_case(case):
    """Refuse a case whose run or grasp-memory directory is not an opaque token or whose path names its task."""
    for key in ("run_dir", "grasp_memory_dir"):
        path = case.get(key)
        if not isinstance(path, str):
            raise ValueError(f"case_naming opaque_per_attempt requires every case to name its {key}")
        if not CASE_TOKEN.fullmatch(Path(path).name):
            raise ValueError(f"case_naming opaque_per_attempt requires a case-token {key} name: {Path(path).name}")
        if any(case["task"] in part for part in Path(path).parts):
            raise ValueError(f"case_naming opaque_per_attempt forbids the task name in {key}: {path}")


# Relaunch rule of a compliant condition (robocasa.compliance): an attempt without a verdict is launched again only
# when it provably executed no native step, so a relaunch can never depend on how the episode was going.
PRE_START_ONLY = "pre_start_only"


def relaunch_rule(config):
    """``pre_start_only`` for a compliant configuration, None (any confirmed native failure) otherwise."""
    return PRE_START_ONLY if compliance_profile(config) else None


def native_steps_executed(summary):
    """Native steps an attempt is known to have executed, from its summary: 0 only when provably none (the harness
    accepted no action and no sequential trial's hold step ran, or the last native report counted 0 and no action
    stayed unresolved), a positive count, or None when unknown (no summary, no native report, or an unresolved action
    that may have stepped physics)."""
    if not isinstance(summary, dict):
        return None
    trial = summary.get("trial_protocol")
    # A sequential trial's hold steps after the actor's part step physics without any actor action.
    padded = isinstance(trial, dict) and isinstance(trial.get("padding"), dict) and bool(trial["padding"].get("steps"))
    if summary.get("action_count") == 0 and not padded:
        return 0
    terminal = summary.get("native_episode")
    count = terminal.get("native_action_count") if isinstance(terminal, dict) else None
    if type(count) is not int or count < 0 or (count == 0 and summary.get("status") == "unknown"):
        return None
    return count


# Manifest ``grasp_memory_isolation`` value: every attempt of every case starts from its own empty
# grasp-memory directory (a retry uses the sibling ``<grasp_memory_dir>.oom-retry-NN``).
FRESH_MEMORY = "fresh_per_attempt"


def memory_isolation(manifest):
    """The manifest's declared grasp-memory isolation (``fresh_per_attempt``), or None when undeclared."""
    value = manifest.get("grasp_memory_isolation")
    if value not in (None, FRESH_MEMORY):
        raise ValueError("grasp_memory_isolation accepts only fresh_per_attempt")
    return value


def fresh_memory_state(path):
    """``absent`` or ``empty`` for a grasp-memory directory no attempt has used; anything else raises."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("grasp_memory_dir_symlink_denied: " + str(path))
    if not path.exists():
        return "absent"
    if not path.is_dir():
        raise ValueError("grasp_memory_dir_not_a_directory: " + str(path))
    if any(path.iterdir()):
        raise ValueError("grasp_memory_dir_not_empty: " + str(path))
    return "empty"


def recovered_command(entry, gpu):
    """Replay frozen gateway options; only a new episode directory/GPU changes."""
    args = entry.get("retry_command_template")
    if not isinstance(args, list) or not all(isinstance(item, str) for item in args):
        raise ValueError("OOM recovery requires the original gateway command evidence")
    if (len(args) < 5 or not Path(args[0]).is_absolute() or args[1:5] not in [["-u", "-m", layout["module"], "--benchmark"] for layout in CHECKOUT_LAYOUTS]
            or any(item in args for item in ("--resume", "--replay", "--max-actions", "--wall-budget-s"))):
        raise ValueError("OOM recovery requires a fixed-budget benchmark gateway command")
    args = list(args)
    replacements = [("--run-dir", entry["case"]["run_dir"]), ("--gpu", str(gpu))]
    if "--grasp-memory-dir" in args and isinstance(entry["case"].get("grasp_memory_dir"), str):
        # Unchanged unless the manifest isolates memory per attempt, which moves retries to fresh directories.
        replacements.append(("--grasp-memory-dir", entry["case"]["grasp_memory_dir"]))
    for flag, value in replacements:
        if args.count(flag) != 1 or args.index(flag) + 1 >= len(args):
            raise ValueError("OOM recovery command lacks a unique " + flag)
        args[args.index(flag) + 1] = value
    return args


def manifest_environment(manifest):
    """Backend environment of a queue manifest's frozen configuration (RoboDojo when none is recorded)."""
    config = manifest.get("auriga_config", manifest.get(legacy.MANIFEST_CONFIG_KEY))
    backend = config.get("backend") if isinstance(config, dict) else None
    environment = backend.get("environment") if isinstance(backend, dict) else None
    return environment if isinstance(environment, str) and environment else DEFAULT_ENVIRONMENT


def native_oom_signature(text, failures=None):
    """Signature of a declared retryable native failure in one summary field or log line, else None.

    ``failures`` are the declarations of the queue's environment; RoboDojo's (GPU OOM) when omitted.
    """
    for failure in retryable_native_failures(DEFAULT_ENVIRONMENT) if failures is None else failures:
        signature = failure.evidence(text)
        if signature:
            return signature
    return None


def oom_evidence(entry, failures=None):
    """Read one bounded native-log tail only after an unscored attempt ends.

    ``failures`` are the retryable declarations of the queue's environment (default: RoboDojo's GPU OOM).
    Actor transcripts, queue stdout, arbitrary 'oom' text and exit codes are not
    evidence. A native terminal result, or a recorded verdict (``native_verdict``), always wins over later
    export/cleanup OOM: a cell with a verdict is never retried, also when only the worker's private verdict record
    holds it (``<run>/private/robot``, ``factory.recorded_native_verdict``; the summary lacks it when the terminal
    never reached the Harness or no summary was written).
    """
    failures = retryable_native_failures(DEFAULT_ENVIRONMENT) if failures is None else tuple(failures)
    summary = entry.get("summary") or {}
    outcome = summary.get("primary_outcome", "")
    if ((summary.get("native_episode") or {}).get("ended") is True or summary.get("native_verdict") is not None
            or str(outcome).startswith("scored_") or summary.get("task_success") is True
            or summary.get("termination_reason") in {"native_step_limit", "model_request_limit",
                "official_startup_no_action_timeout", "official_no_action_progress_timeout"}):
        return None
    reason = summary.get("infrastructure_error")
    if not (reason or outcome == "unscored_infrastructure" or summary.get("status") in {"failed", "unknown"}):
        return None
    run = Path(entry["case"]["run_dir"])
    if recorded_native_verdict(run / "private" / "robot") is not None:
        return None
    # Only exception-shaped native failures qualify here. Codex failures may
    # quote model text and therefore require independent native-log evidence.
    if isinstance(reason, str) and (reason.startswith(tuple(item.prefix for item in failures))
            or NATIVE_EXCEPTION_REASON.match(reason)):
        signature = native_oom_signature(reason, failures)
        if signature:
            return {"source": str(run / "summary.json"), "field": "infrastructure_error",
                    "signature": signature, "value": reason[:4096],
                    "sha256": hashlib.sha256(reason.encode()).hexdigest()}
    log = run / "private" / "robot" / "robot-worker.log"
    try:
        with log.open("rb") as stream:
            size = stream.seek(0, 2)
            offset = max(0, size - LOG_TAIL_BYTES)
            stream.seek(offset)
            tail = stream.read(LOG_TAIL_BYTES)
    except OSError:
        return None
    position = offset
    for raw_line in tail.splitlines(keepends=True):
        line = raw_line.decode("utf-8", errors="replace")
        signature = native_oom_signature(line, failures)
        if signature and not line.lstrip().startswith(("AURIGA_JSON", legacy.WORKER_WIRE_PREFIX, "{")):
            return {"source": str(log), "signature": signature, "byte_offset": position,
                    "excerpt": line.strip()[:1024], "file_size": size,
                    "scan_offset": offset, "scan_bytes": len(tail),
                    "sha256": hashlib.sha256(raw_line).hexdigest()}
        position += len(raw_line)
    return None


def cleanup_confirmed(entry):
    report = entry.get("queue_cleanup") or {}
    return (entry.get("status") == "exited" and report.get("gateway_exit_confirmed") is True
            and report.get("worker_exit_confirmed") is True
            and report.get("process_exit_confirmed") is not False)


def logical_tasks(entries):
    """Keep first-attempt and final-attempt outcomes separate in queue reports."""
    tasks = {}
    for entry in entries:
        task = tasks.setdefault(entry["logical_task_id"], {"attempts": []})
        task["attempts"].append({key: entry.get(key) for key in
            ("attempt_number", "case", "status", "returncode", "summary", "effective_summary", "oom_evidence", "retry_status",
             "retry_delay_s", "retry_not_before", "source_queue", "source_state_sha256", "source_summary_sha256")})
        attempt = task["attempts"][-1]
        if attempt.get("summary") and not attempt.get("effective_summary"):
            attempt["effective_summary"] = load_effective_summary(
                Path(entry["case"]["run_dir"]), summary=attempt["summary"])
    for task in tasks.values():
        task["attempts"].sort(key=lambda item: item["attempt_number"])
        first, last = task["attempts"][0], task["attempts"][-1]
        task.update(first_attempt_outcome=(first.get("effective_summary") or first.get("summary") or {}).get("primary_outcome"),
                    final_attempt_outcome=(last.get("effective_summary") or last.get("summary") or {}).get("primary_outcome"),
                    had_oom=any(item.get("oom_evidence") for item in task["attempts"]),
                    retries_started=sum(item["attempt_number"] > 1 and item["status"] != "not_started" for item in task["attempts"]),
                    status=last.get("retry_status") if last.get("retry_status") in
                        {"pending", "exhausted", "blocked_cleanup", "cancelled", "refused_after_native_steps"}
                        else last["status"])
    return tasks


def recover_oom(source):
    """Prepare only safe OOM retries from a terminal queue; never mutate it.

    Live/crashed queues are deliberately not resumed: gateway ownership cannot
    be safely reconstructed from a stale state snapshot alone.
    """
    source = Path(source).resolve()
    raw = (source / "state.json").read_bytes()
    state = json.loads(raw)
    if state.get("status") not in {"finished", "failed", "interrupted", "gpu_wait_timeout"}:
        raise ValueError("OOM recovery requires a terminal queue; live/crashed queue ownership is unknown")
    config = json.loads((source / "config.json").read_text())
    manifest = config["manifest"]
    if manifest.get("chain_predecessors") or any(isinstance(case, dict) and "depends_on" in case
                                                 for case in manifest.get("cases", [])):
        # A relaunched predecessor would leave its successors behind: chains continue with --continue-from.
        raise ValueError("chained manifests are continued with --continue-from, not OOM recovery")
    policy = retry_policy(manifest)
    failures = retryable_native_failures(manifest_environment(manifest))
    isolation = memory_isolation(manifest)
    naming = case_naming(manifest)
    rule = relaunch_rule(Config.from_dict(manifest["auriga_config"])) if "auriga_config" in manifest else None
    entries = [dict(item) for item in state.get("prior_attempts", []) + state["cases"]]
    if any(item.get("status") in {"running", "starting"} for item in entries):
        raise ValueError("OOM recovery refuses a queue with active or unconfirmed attempts")
    grouped = {}
    for entry in entries:
        entry.setdefault("logical_task_id", logical_id(entry["case"]["run_dir"]))
        entry.setdefault("attempt_number", 1)
        entry.setdefault("root_run_dir", entry["case"]["run_dir"])
        grouped.setdefault(entry["logical_task_id"], []).append(entry)
    selected, prior = [], []
    for task_entries in grouped.values():
        launched = [item for item in task_entries if item.get("status") != "not_started"]
        if not launched:
            continue
        entry = max(launched, key=lambda item: item["attempt_number"])
        if not cleanup_confirmed(entry) or entry["attempt_number"] > policy["max_retries"]:
            continue
        # A cached OOM label cannot override a native terminal result. Bind the
        # recovery decision to the exact summary bytes whose hash we preserve.
        summary_path = Path(entry["case"]["run_dir"]) / "summary.json"
        try:
            summary_raw = summary_path.read_bytes()
            summary = json.loads(summary_raw)
        except (OSError, ValueError) as error:
            raise ValueError("OOM recovery requires readable source summary: " + str(summary_path)) from error
        if summary != entry.get("summary"):
            raise ValueError("OOM recovery source summary differs from terminal queue state: " + str(summary_path))
        evidence = oom_evidence(entry, failures)
        if not evidence or (rule == PRE_START_ONLY and native_steps_executed(summary) != 0):
            continue
        entry["oom_evidence"] = evidence
        entry["source_summary_sha256"] = hashlib.sha256(summary_raw).hexdigest()
        delay = retry_delay(policy, entry["attempt_number"])
        # Persisted pending retries retain their deadline. Older queues had no
        # retry clock, so start their backoff when recovery is explicitly invoked.
        due = (entry["retry_not_before"] if entry.get("retry_status") == "scheduled" and "retry_not_before" in entry
               else time.time() + delay)
        for old in launched:
            old.setdefault("source_queue", str(source))
            old.setdefault("source_state_sha256", hashlib.sha256(raw).hexdigest())
            try:
                old.setdefault("source_summary_sha256", hashlib.sha256(
                    (Path(old["case"]["run_dir"]) / "summary.json").read_bytes()).hexdigest())
            except OSError:
                pass
            prior.append(old)
        number = entry["attempt_number"] + 1
        taken = [item["case"]["run_dir"] for item in selected] + [item["case"].get("grasp_memory_dir")
                                                               for item in selected if isolation]
        case = {**entry["case"], "run_dir": attempt_dir(entry["root_run_dir"], number, naming, taken)}
        memory = {}
        if isolation:
            root_memory = entry.get("root_grasp_memory_dir", entry["case"].get("grasp_memory_dir"))
            if not isinstance(root_memory, str):
                raise ValueError("OOM recovery requires the case grasp_memory_dir evidence")
            case["grasp_memory_dir"] = attempt_dir(root_memory, number, naming, taken + [case["run_dir"]])
            memory["root_grasp_memory_dir"] = root_memory
        selected.append({"case": case, **memory,
            "logical_task_id": entry["logical_task_id"], "attempt_number": number,
            "root_run_dir": entry["root_run_dir"], "previous_attempt_run_dir": entry["case"]["run_dir"],
            "retry_delay_s": delay, "retry_not_before": due, "retry_status": "pending", "status": "not_started",
            "retry_command_template": entry.get("retry_command_template", entry.get("command")),
            "retry_experiment_settings": entry.get("retry_experiment_settings", entry.get("experiment_settings"))})
        if not isinstance(selected[-1]["retry_experiment_settings"], dict):
            raise ValueError("OOM recovery requires original experiment settings evidence")
        recovered_command(selected[-1], 0)  # Missing provenance fails before creating any output.
    if not selected:
        raise ValueError("No cleanup-confirmed OOM attempts with retries remaining")
    return ({**manifest, "cases": [item["case"] for item in selected]},
            {"source_queue": str(source), "source_state_sha256": hashlib.sha256(raw).hexdigest(),
             "entries": selected, "prior_attempts": prior})
