"""Manually audit each raw Atom decision in a JSONL manifest. No Judge weights are needed."""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys

import torch

from .judge import load_expert
from .utils import AtomKVForward


def tensor_error(actual, reference, rtol, atol):
    """Compute elementwise errors in the tensor's native units against a named reference."""
    if not all(torch.is_tensor(t) and t.is_floating_point() for t in (actual, reference)):
        return dict(ok=False, error="expected two floating-point tensors")
    if actual.shape != reference.shape or not actual.numel():
        return dict(ok=False, error="empty or mismatched shapes",
                    actual_shape=list(actual.shape), reference_shape=list(reference.shape))
    actual, reference = actual.double(), reference.double()
    finite = torch.isfinite(actual) & torch.isfinite(reference)
    if not finite.all():
        return dict(ok=False, nonfinite_elements=int((~finite).sum()))
    delta = (actual - reference).abs()
    outside = int((delta > atol + rtol * reference.abs()).sum())
    maximum, flat_index = delta.flatten().max(dim=0)
    errors = dict(max_abs=maximum.item(), mean_abs=delta.mean().item(), rmse=delta.square().mean().sqrt().item())
    if not all(math.isfinite(value) for value in errors.values()):
        return dict(ok=False, error="error metrics overflowed")
    max_at = [int(i) for i in torch.unravel_index(flat_index, delta.shape)] if delta.ndim else []
    return dict(ok=outside == 0, elements=delta.numel(), outside_tolerance=outside, max_at=max_at, **errors)


def compare_sample(checks, actual, reference, rtol, atol):
    for key in ("format", "policy_id", "episode_id", "subtask_id", "subtask", "index",
                "remaining_steps", "refiner", "layer_ids"):
        if actual[key] != reference[key]:
            raise ValueError(f"reference capture differs in {key}")
    layers = actual["layer_ids"]
    if not layers or len(actual["kv"]) != len(layers) or len(reference["kv"]) != len(layers):
        raise ValueError("KV layer count differs from the layer IDs")
    for field in ("candidate", "condition"):
        checks[field] = tensor_error(actual[field], reference[field], rtol, atol)
    if "context_mask" in reference:
        mask, expected = actual.get("context_mask"), reference["context_mask"]
        checks["context_mask"] = dict(ok=torch.is_tensor(mask) and torch.is_tensor(expected)
                                     and mask.dtype == expected.dtype == torch.bool and torch.equal(mask, expected))
    for layer, (k, v), (ref_k, ref_v) in zip(layers, actual["kv"], reference["kv"]):
        checks[f"layer_{layer}.k"] = tensor_error(k, ref_k, rtol, atol)
        checks[f"layer_{layer}.v"] = tensor_error(v, ref_v, rtol, atol)


def audit_decision(directory, row, decision, runner, result, rtol, atol):
    if row["policy_id"] != runner.expert["policy_id"]:
        raise ValueError("manifest policy_id differs from the loaded policy")
    index = decision["index"]
    if type(index) is not int or index < 0:
        raise ValueError("expected a non-negative decision index")
    if not decision.get("raw_record"):
        raise ValueError("missing raw_record; replay needs the original Atom request")
    raw = runner.load_request(directory / decision["raw_record"], row["episode_id"], row["subtask_id"],
                              row["subtask"], index)
    result["format"] = raw["format"]
    comparisons = result["comparisons"]
    if raw["format"] == "atom-l2-request-v2":
        # Each forward restores the same observation and RNG. Only the fast path consumes the saved latent.
        full, flow = runner.forward_request(raw, from_latent=False, capture_entering=True)
        checks = comparisons["full_solve"] = {}
        checks["entering_action"] = tensor_error(raw["entering_action"], flow["entering_action"], rtol, atol)
        replay, _ = runner.forward_request(raw, from_latent=True)
        compare_sample(checks, replay, full, rtol, atol)
        del full
    else:
        replay, _ = runner.forward_request(raw, from_latent=False)
        comparisons["recorded_candidate"] = {
            "candidate": tensor_error(replay["candidate"], raw["executed_candidate"], rtol, atol)}
    if decision.get("record"):
        reference = torch.load(directory / decision["record"], map_location="cpu", weights_only=True)
        checks = comparisons["recorded_capture"] = {}
        compare_sample(checks, replay, reference, rtol, atol)
    return all(metric["ok"] for checks in comparisons.values() for metric in checks.values())


def audit_manifest(path, runner, rtol, atol):
    """Stream decisions, including individual failures, for any split or unlabelled delivery."""
    with path.open(encoding="utf-8-sig") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                decisions = row["decisions"]
                if not isinstance(decisions, list) or not decisions:
                    raise ValueError("expected a nonempty decisions list")
            except (ValueError, KeyError, TypeError) as exc:
                yield dict(kind="manifest_error", line=line_no, status="error", error=str(exc))
                continue
            for position, decision in enumerate(decisions):
                result = dict(kind="decision", line=line_no, position=position, episode_id=row.get("episode_id"),
                              subtask_id=row.get("subtask_id"), comparisons={})
                try:
                    result.update(index=decision["index"], raw_record=decision.get("raw_record"))
                    ok = audit_decision(path.parent, row, decision, runner, result, rtol, atol)
                    result["status"] = "pass" if ok else "fail"
                except Exception as exc:
                    result.update(status="error", error=f"{type(exc).__name__}: {exc}")
                yield result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--atom-config", type=Path, required=True)
    parser.add_argument("--expert-file", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0", help="Atom sampler device")
    parser.add_argument("--report", type=Path, help="new JSONL file (default: stdout)")
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-3)
    args = parser.parse_args(argv)
    if not all(math.isfinite(t) and t >= 0 for t in (args.rtol, args.atol)):
        parser.error("tolerances must be non-negative and finite")
    expert = load_expert(args.expert_file, "cpu")
    runner = AtomKVForward.from_config(args.atom_config, expert, args.device)
    counts = Counter()
    with (args.report.open("x", encoding="utf-8") if args.report else nullcontext(sys.stdout)) as out:
        for result in audit_manifest(args.manifest, runner, args.rtol, args.atol):
            counts[result["status"] if result["kind"] == "decision" else "manifest_errors"] += 1
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=out, flush=True)
        summary = dict(kind="summary", decisions=counts["pass"] + counts["fail"] + counts["error"],
                       passed=counts["pass"], failed=counts["fail"], errors=counts["error"],
                       manifest_errors=counts["manifest_errors"], atol=args.atol, rtol=args.rtol)
        print(json.dumps(summary), file=out, flush=True)
        if args.report:
            print(json.dumps(summary), file=sys.stderr)
    all_passed = summary["decisions"] > 0 and summary["passed"] == summary["decisions"]
    return 0 if all_passed and not summary["manifest_errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
