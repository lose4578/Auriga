"""Read official results with explicit case/attempt binding, never console guesses."""
from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path

from .protocol import identity


def unknown(reason: str) -> dict:
    return {"status": "unscored", "valid_episode": False, "task_success": None,
            "normalized_score": None, "e2e_score": None, "step_scores": None,
            "score_name": "mean_official_substeps", "authority": "robocoliseum_evaluator",
            "evaluation_integrity_error": reason}


def archive_native_result(case: dict, run_dir: str | Path) -> None:
    """Preserve byte-identical official output before ephemeral worktrees are retired."""
    from .native import write_json
    run_dir = Path(run_dir)
    binding_path = run_dir / "native-result-binding.json"
    if not binding_path.exists():
        return
    binding = json.loads(binding_path.read_text())
    source = Path(binding["result_file"])
    native_output = Path(case["native"]["root"]).resolve() / "output/benchmark"
    if not source.resolve().is_relative_to(native_output) or binding.get("identity") != identity(case):
        raise ValueError("cannot_archive_unbound_native_result")
    destination = run_dir / "native-evaluation-original.json"
    data = source.read_bytes()
    with destination.open("xb") as stream:
        stream.write(data)
    binding["archived_result_file"] = destination.name
    binding["archived_result_sha256"] = hashlib.sha256(data).hexdigest()
    write_json(binding_path, binding)


VLM_SCORE_LINE = "VLM checker: Description "
VLM_OUTPUT_LINE = "[auto_score] VLM full output:"
VLM_ERROR_LINES = ("VLM checker error:", "[auto_score] call model failed", "[auto_score] cannot extract text")


def vlm_scoring_evidence(case: dict, run_dir: str | Path) -> dict | None:
    """Whether every official VLM judgement in this attempt reached the configured scorer.

    Only for cases prepared with ``native.vlm_scoring``. Each judgement of the official VLM
    checker (plugins/ader/action/custom/vlm.py) logs one score line after auto_score printed
    the model's full output; a failed call logs an error and leaves the stage at its previous
    score, so any error line, or a score line without its model output, rejects the attempt.
    A stage that never started has no judgements and keeps its official zero.
    """
    vlm = (case.get("native") or {}).get("vlm_scoring")
    if not vlm:
        return None
    try:
        text = (Path(run_dir) / "native-process.log").read_text(errors="replace")
    except OSError:
        return {"valid": False, "reason": "native_log_missing"}
    scores, outputs = text.count(VLM_SCORE_LINE), text.count(VLM_OUTPUT_LINE)
    errors = sum(text.count(line) for line in VLM_ERROR_LINES)
    valid = errors == 0 and scores == outputs
    return {"valid": valid, "reason": None if valid else "vlm_scorer_call_incomplete", "judgements": scores,
            "model_outputs": outputs, "errors": errors, "model": vlm["model"]}


def read_evaluation(case: dict, run_dir: str | Path) -> dict:
    """Accept one official record only when the native selector identifies it exactly.

    A completed process is not an evaluation receipt. Nonzero native result codes
    remain unknown even when the upstream failure path also emits default zeroes.
    """
    try:
        binding = json.loads((Path(run_dir) / "native-result-binding.json").read_text())
    except (OSError, ValueError):
        return unknown("native_result_binding_missing_or_invalid")
    if (binding.get("identity") != identity(case) or binding.get("case_id") != case["case_id"]
            or binding.get("condition") != case["condition"]
            or binding.get("instruction") != case["instruction"]):
        return unknown("native_result_identity_mismatch")
    if binding.get("finalized") is not True or not binding.get("finished_at") or not binding.get("started_at"):
        return unknown("native_result_not_finalized")
    try:
        source = Path(binding["result_file"])
        output = Path(case["native"]["root"]).resolve() / "output/benchmark"
        if not source.is_absolute() or not source.resolve().is_relative_to(output):
            return unknown("native_result_outside_case_output")
        if binding.get("archived_result_file") is not None:
            archive = (Path(run_dir) / binding["archived_result_file"]).resolve()
            if not archive.is_relative_to(Path(run_dir).resolve()):
                return unknown("native_result_archive_outside_run")
            data = archive.read_bytes()
            if hashlib.sha256(data).hexdigest() != binding.get("archived_result_sha256"):
                return unknown("native_result_archive_corrupt")
            payload = json.loads(data)
        else:
            payload = json.loads(source.read_text())
    except (KeyError, TypeError, OSError, ValueError):
        return unknown("native_result_missing_or_invalid")
    details = payload.get("details") if isinstance(payload, dict) else None
    if not isinstance(details, list) or len(details) != 1:
        return unknown("native_case_requires_exactly_one_result")
    row = details[0]
    if (not isinstance(row, dict) or row.get("task_uid") != binding.get("task_uid")
            or not row.get("task_uid") or row.get("task_instruction") != case["instruction"]
            or row.get("task_name") != case["evaluation_task_name"]
            or row.get("sub_task_name") != case["sub_task_name"]
            or row.get("instruction_mode", "full") != "full"):
        return unknown("official_result_identity_mismatch")
    result = row.get("result")
    if not isinstance(result, dict) or type(result.get("code")) is not int or result["code"] != 0:
        return unknown("native_episode_interrupted")
    if not row.get("end_time"):
        return unknown("native_end_time_missing")
    scores = result.get("scores")
    if not isinstance(scores, dict):
        return unknown("official_scores_missing")
    e2e, steps = scores.get("E2E"), scores.get("STEPS")
    if type(e2e) not in (int, float) or not math.isfinite(e2e) or e2e not in (0, 1):
        return unknown("invalid_official_e2e_score")
    if not isinstance(steps, list) or not steps:
        return unknown("official_substep_scores_missing")
    for step in steps:
        if (not isinstance(step, dict) or not isinstance(step.get("name"), str)
                or type(step.get("score")) not in (int, float)
                or not math.isfinite(step["score"]) or not 0 <= step["score"] <= 1):
            return unknown("invalid_official_substep_score")
    vlm_evidence = None
    if any(step["name"] == "VLM" for step in steps):
        # Never accept the native missing-key zero: only cases prepared with a VLM scorer
        # (native.vlm_scoring) whose every judgement reached it are scored.
        vlm_evidence = vlm_scoring_evidence(case, run_dir)
        if vlm_evidence is None:
            return unknown("vlm_scoring_not_enabled_in_comparison")
        if not vlm_evidence["valid"]:
            return {**unknown(vlm_evidence["reason"]), "vlm_scoring": vlm_evidence}
    result = {"status": "scored", "valid_episode": True, "task_success": bool(e2e),
            "normalized_score": sum(step["score"] for step in steps) / len(steps),
            "e2e_score": float(e2e), "step_scores": steps,
            "score_name": "mean_official_substeps", "authority": "robocoliseum_evaluator",
            "success_authority": "robocoliseum_evaluator", "evaluation_integrity_error": None,
            "native_result": row, "result_file": str(source),
            "started_at": binding.get("started_at"), "finished_at": binding["finished_at"]}
    if vlm_evidence is not None:
        result["vlm_scoring"] = vlm_evidence
    return result


def summarize(cases: list[dict]) -> dict:
    """Fixed per-condition denominators; missing outcomes never become synthetic scores."""
    groups: dict[str, list[dict]] = {}
    for case in cases:
        from .metrics import read_metrics
        try:
            metrics = read_metrics(case, case['run_dir'])
        except Exception as exc:
            metrics = dict(telemetry_available=False, reason=type(exc).__name__)
        groups.setdefault(case["condition"], []).append({"case_id": case["case_id"],
            "identity": identity(case), "track": case["track"],
            "evaluation": read_evaluation(case, case["run_dir"]), "metrics": metrics})
    result = {}
    for name, rows in groups.items():
        scored = [row for row in rows if row["evaluation"]["valid_episode"]]
        successes = sum(row["evaluation"]["task_success"] is True for row in scored)
        track_reports = {}
        for track in sorted({row["track"] for row in rows}):
            selected = [row for row in rows if row["track"] == track]
            valid = [row for row in selected if row["evaluation"]["valid_episode"]]
            track_reports[track] = {"case_count": len(selected), "scored_count": len(valid),
                "mean_score": (sum(row["evaluation"]["normalized_score"] for row in valid) / len(selected)
                               if len(valid) == len(selected) else None)}
        result[name] = {"case_count": len(rows), "scored_count": len(scored), "success_count": successes,
            "success_rate_fixed_denominator": successes / len(rows) if rows else None,
            "scored_mean": (sum(row["evaluation"]["normalized_score"] for row in scored) / len(scored)
                            if scored else None),
            "fixed_denominator_score_lower_bound": (sum(row["evaluation"]["normalized_score"] for row in scored) / len(rows)
                                                     if rows else None),
            "track_scores": track_reports,
            "track_macro_score": (sum(row["mean_score"] for row in track_reports.values()) / len(track_reports)
                                  if track_reports and all(row["mean_score"] is not None for row in track_reports.values()) else None),
            "rows": rows}
    return result
