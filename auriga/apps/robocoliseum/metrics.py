"""Read native baseline telemetry without changing requests or interpreting prose."""
from __future__ import annotations

import json
from pathlib import Path


def _jsonl(path: Path) -> tuple[list[dict], int]:
    rows, errors = [], 0
    if not path.is_file():
        return rows, errors
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("not_object")
            rows.append(row)
        except ValueError:
            errors += 1
    return rows, errors


def _number(value):
    return value if type(value) is int and value >= 0 else None


def _usage(rows: list[dict], fields: tuple[tuple[str, tuple[str, ...]], ...]) -> dict:
    totals = {}
    coverage = {}
    for public, choices in fields:
        values = [next((_number(row[key]) for key in choices if _number(row.get(key)) is not None), None) for row in rows]
        known = [value for value in values if value is not None]
        totals[public] = sum(known) if known else None
        coverage[public] = len(known)
    return {"tokens": totals, "token_usage_coverage": coverage}


def _identity(requested: str, responses: list[dict]) -> dict:
    labels = [row.get("model") for row in responses]
    known = [value for value in labels if isinstance(value, str) and value]
    return {"requested_model": requested, "reported_models": sorted(set(known)),
            "responses_with_reported_model": len(known),
            "response_model_coverage": {"reported": len(known), "responses": len(responses)},
            "model_label_status": ("mismatch" if any(value != requested for value in known) else
                                   "match" if known and len(known) == len(responses) else "unreported_or_partial"),
            "model_identity_scope": "provider-returned labels; not a verification of backend weights"}


def pyrualean_metrics(run_dir: Path, requested_model: str) -> dict:
    paths = sorted((run_dir / "policy").rglob("openai_events.jsonl"))
    rows, malformed = [], 0
    for path in paths:
        batch, errors = _jsonl(path)
        rows.extend(batch)
        malformed += errors
    requests = [row for row in rows if row.get("type") == "request"]
    responses = [row for row in requests if row.get("ok") is True]
    assistants = [row for row in rows if row.get("type") == "assistant"]
    # The native assistant event already distinguishes cached and reasoning tokens.
    usage = [row["usage"] for row in assistants if isinstance(row.get("usage"), dict)]
    result = {"telemetry_available": bool(paths), "source_files": [str(path.relative_to(run_dir)) for path in paths],
        "malformed_records": malformed, "http_attempt_count": len(requests) if paths else None,
        "successful_http_response_count": len(responses) if paths else None,
        "model_response_count": len(assistants) if paths else None,
        "failed_http_attempt_count": sum(row.get("ok") is False for row in requests) if paths else None,
        "retry_attempt_count": sum(index > 0 and requests[index - 1].get("ok") is False
                                   for index, row in enumerate(requests)) if paths else None,
        "rate_limited_attempt_count": sum(row.get("status_code") == 429 for row in requests) if paths else None,
        "model_tool_call_count": sum(len(row.get("tool_calls", [])) for row in assistants if isinstance(row.get("tool_calls"), list)) if paths else None,
        "native_action_rows_issued": None, "native_action_rows_confirmed": None}
    result.update(_usage(usage, (("input_tokens", ("prompt",)), ("output_tokens", ("completion",)),
                                 ("cached_input_tokens", ("cached",)), ("reasoning_tokens", ("reasoning",)))))
    result.update(_identity(requested_model, [{"model": row.get("reported_model")} for row in responses]))
    result["identity_instrumentation"] = "passive request-event metadata; generation.models is never treated as returned model"
    return result


def agent2act_metrics(run_dir: Path, requested_model: str) -> dict:
    log = run_dir / "policy.jsonl"
    rows, malformed = _jsonl(log)
    http = [row for row in rows if row.get("message") == "llm_http_finished"]
    trace_root = run_dir / "policy.trace"
    files = []
    # Embodied emits each tool-round response plus a duplicate final response.
    # Select the inner records per request; fall back to the outer record only
    # for planners without tool-round tracing. Response IDs deduplicate repeats.
    request_dirs = {path.parent for path in trace_root.rglob("*-llm-response.json")}
    request_dirs.update(path.parent for path in trace_root.rglob("*-llm-tool-round-response.json"))
    for folder in sorted(request_dirs):
        inner = sorted(folder.glob("*-llm-tool-round-response.json"))
        files.extend(inner or sorted(folder.glob("*-llm-response.json")))
    responses, response_ids = [], set()
    missing_response_ids = 0
    for path in files:
        try:
            body = json.loads(path.read_text())
            if "-llm-tool-round-response.json" in path.name:
                body = body["body"]
            if not isinstance(body, dict):
                raise ValueError("invalid_response")
            if body.get("error") or body.get("status") not in (None, "completed"):
                continue
            identifier = body.get("id")
            if isinstance(identifier, str) and identifier:
                if identifier in response_ids:
                    continue
                response_ids.add(identifier)
            else:
                missing_response_ids += 1
            responses.append(body)
        except (OSError, ValueError, KeyError, TypeError):
            malformed += 1
    usage = []
    for row in responses:
        if not isinstance(row.get("usage"), dict):
            continue
        value = dict(row["usage"])
        for source, target in (("output_tokens_details", "reasoning_tokens"), ("input_tokens_details", "cached_tokens")):
            details = value.get(source)
            if isinstance(details, dict):
                value[target] = details.get(target)
        usage.append(value)
    issued = [row for row in rows if row.get("message") == "runtime_event" and row.get("status") == "issued"]
    result = {"telemetry_available": log.is_file() or bool(files),
        "source_files": [str(path.relative_to(run_dir)) for path in ([log] if log.is_file() else []) + files],
        "malformed_records": malformed, "http_attempt_count": len(http) if log.is_file() else None,
        "retry_attempt_count": sum(row.get("message") == "llm_request_retry" for row in rows) if log.is_file() else None,
        "failed_http_attempt_count": sum(row.get("outcome") == "failed" for row in http) if log.is_file() else None,
        "model_response_count": len(responses) if files else None,
        "responses_missing_id": missing_response_ids,
        "model_tool_call_count": sum(item.get("type") == "function_call" for row in responses
                                    for item in row.get("output", []) if isinstance(item, dict)) if files else None,
        "native_action_rows_issued": (sum(row["issued_steps"] for row in issued)
            if issued and all(_number(row.get("issued_steps")) is not None for row in issued) else None),
        "native_action_rows_confirmed": None}
    result.update(_usage(usage, (("input_tokens", ("input_tokens", "prompt_tokens")),
        ("output_tokens", ("output_tokens", "completion_tokens")), ("cached_input_tokens", ("cached_tokens",)),
        ("reasoning_tokens", ("reasoning_tokens",)))))
    result.update(_identity(requested_model, responses))
    return result


def read_metrics(case: dict, run_dir: str | Path) -> dict:
    if case.get("native_validation"):
        return {"telemetry_available": True, "model_calls": 0, "model_response_count": 0,
                "model_call_scope": "controller_only", "control_model_calls": 0, "evaluator_model_calls": None,
                "requested_model": None, "reported_models": [], "model_label_status": "not_applicable",
                "configured_model": case["budgets"]["model"], "source": "scripted_native_validation"}
    path = Path(run_dir)
    if case["condition"] == "pyrualean":
        return pyrualean_metrics(path, case["budgets"]["model"])
    if case["condition"] == "agent2act":
        return agent2act_metrics(path, case["budgets"]["model"])
    from auriga.core.storage.store import open_read_store
    root = path / 'policy'
    if not (root / 'events.sqlite').is_file():
        return {"telemetry_available": False, "requested_model": case["budgets"]["model"],
                "reported_models": [], "model_response_count": None}
    with open_read_store(root) as store:
        meter = store.read_state('runtime', 'model_requests', {}) or {}
        native = store.read_state('runtime', 'native_episode', {}) or {}
        responses, cursor = [], 0
        while page := store.events_by_type(('model.model_request_finished',), after=cursor):
            responses.extend(row['payload'] for row in page)
            cursor = page[-1]['server_seq']
        delivered = [row for row in responses if row.get('response_status') == 'completed']
        result = dict(telemetry_available=True, source='Auriga sealed Store',
            http_attempt_count=meter.get('http_attempt_count'), model_response_count=meter.get('completed_calls'),
            native_action_rows_confirmed=native.get('native_action_count'),
            model_tool_call_count=len(store.records('tool_call')),
            token_usage=store.read_state('runtime', 'token_usage'))
        result.update(_identity(case['budgets']['model'], [{'model': row.get('served_model')} for row in delivered]))
        return result
