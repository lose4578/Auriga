"""Offline evaluation of the RoboCasa slow-progress stop (robocasa.motion_early_stop) on recorded arm motions.

Both inputs use the executor's own rule: the motions it acts on (``stages.slow_progress_model``), their overdue bound
(``step_costs.slow_progress_bound``) and, where per-step progress exists, the stop itself (``motion.slow_progress_check``).

``receipts`` reads the robot_action execute receipts of recorded runs (``<run>/codex-raw.jsonl``, every run directory at
or below the given paths) and compares each such motion's control steps (its receipt ``steps``) with its overdue bound.
A receipt carries no per-step progress, so the projection half of the rule cannot be applied to it: a successful motion
that ran past its bound COULD have been stopped (the count is an upper bound of the false stops), and a failed motion
that ran past it would have been stopped at its bound AT THE EARLIEST (the steps beyond the bound are an upper bound of
the steps saved). A receipt does not hold a motion's planned straight distance d either: its travelled_m t and
position_error_m e bound it, |t - e| <= d <= t + e, and each count takes the side that can only make it look worse for
the stop: a successful motion is priced at the low end (the tightest bound), a failed one at the high end (the loosest).

``traces`` reads progress traces: JSON lines with one record per armed motion, written by a replay of a recorded run
(``python -m auriga.apps.replay.robocasa_tool_replay ... --record-progress``: its worker arms every such motion without
ever stopping one, so the replay stays the recording) or by a worker with ``progress_trace`` set. It applies the whole
rule at every recorded step: the successful motions it stops are the false stops, and for a failed motion the steps
after its stop are the steps saved (the motion itself; its backoff and later stages may change after a stop).

A motion is successful when its result was ok (a line stage also when it stopped on resistance after its
min_progress_fraction of the distance) and failed when it ended blocked_or_stalled, step_limit or (a line) stopped by
resistance short of that; a grip loss or slip and an unreachable target count as neither. ``--p90-factor`` and
``--min-overdue-steps`` evaluate other constants than the executor's (motion.SLOW_PROGRESS_P90_FACTOR,
SLOW_PROGRESS_MIN_OVERDUE_STEPS). Offline and read-only: no model, robot or GPU, and nothing is written but --json.

    python scripts/robocasa_early_stop_eval.py receipts <run dir, or a directory of run dirs> ... [--json out.json]
    python scripts/robocasa_early_stop_eval.py traces <progress.jsonl, or a replay work dir> ... [--json out.json]
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auriga.robot.backends.robocasa import motion as M
from auriga.robot.backends.robocasa import stages as S
from auriga.robot.backends.robocasa import step_costs

FAILED_REASONS = ("blocked_or_stalled", "step_limit", "stopped_by_resistance")
TRACE_FILE = "progress.jsonl"
STRAIGHT_KINDS = ("move", "move_relative", "line")


def run_directories(paths):
    """Every directory holding a codex-raw.jsonl at or below ``paths``, each once, in path order."""
    found = []
    for path in map(Path, paths):
        if (path / "codex-raw.jsonl").is_file():
            found.append(path)
        elif path.is_dir():
            found += sorted(raw.parent for raw in path.rglob("codex-raw.jsonl"))
    unique, seen = [], set()
    for directory in found:
        key = directory.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(directory)
    return unique


def execute_receipts(run):
    """The robot_action execute displays of a recorded run, in call order: the first text item of each reply (the
    action display: status, reason, executed_native_steps, result)."""
    from auriga.apps.replay.robocasa_tool_replay import Recording
    for call in Recording(run).calls:
        params = call["params"]
        arguments = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        if params.get("tool") != "robot_action" or arguments.get("mode", "execute") != "execute":
            continue
        reply = call["reply"] if isinstance(call["reply"], dict) else {}
        texts = [item.get("text") for item in reply.get("contentItems") or [] if isinstance(item, dict) and item.get("text")]
        try:
            display = json.loads(texts[0])
        except (IndexError, TypeError, ValueError):
            continue
        if isinstance(display, dict) and isinstance(display.get("result"), dict):
            yield display


def receipt_motions(display):
    """(stage kind, label, motion row, stage row) of every arm motion with a step count in one execute display: a
    move/move_relative/line stage row, or a macro's sub-step (every one but the place probe, which is never armed)."""
    for row in display["result"].get("stages") or []:
        if not isinstance(row, dict):
            continue
        kind = row.get("kind")
        if kind in STRAIGHT_KINDS and type(row.get("steps")) is int:
            yield kind, kind, row, row
        elif kind in S.MACRO_KINDS and isinstance(row.get("steps"), list):
            for sub in row["steps"]:
                if isinstance(sub, dict) and type(sub.get("steps")) is int:
                    yield kind, sub.get("step"), sub, row


def receipt_outcome(kind, motion):
    """'success', 'failed' or 'other' of a recorded motion row (a line stage's row carries its own ok rule)."""
    if motion.get("ok"):
        return "success"
    return "failed" if motion.get("reason") in FAILED_REASONS else "other"


def new_tally():
    return dict(successful=0, successful_past_bound=0, failed=0, failed_steps=0, failed_past_bound=0, steps_beyond_bound=0)


def evaluate_receipts(runs, p90_factor=None, min_overdue_steps=None, examples=40):
    """The receipts mode over the run directories ``runs`` (see the module docstring)."""
    total, by_model = new_tally(), defaultdict(new_tally)
    recorded_stops, other, past, beyond = Counter(), Counter(), [], []
    for run in runs:
        for call, display in enumerate(execute_receipts(run)):
            for kind, label, motion, row in receipt_motions(display):
                model = S.slow_progress_model(kind, label, motion.get("path_kind"))
                if model is None:
                    continue
                fired = (motion.get("stall_guard") or {}).get("fired_by")
                if fired:
                    recorded_stops[fired] += 1
                outcome = receipt_outcome(kind, motion)
                travelled, error = motion.get("travelled_m"), motion.get("position_error_m")
                if outcome == "other" or not all(type(v) in (int, float) for v in (travelled, error)):
                    other[motion.get("reason")] += 1
                    continue
                factor = float((row.get("effective_speed") or {}).get("stall_window_factor", 1.0))
                distance = abs(travelled - error) if outcome == "success" else travelled + error
                bound = step_costs.slow_progress_bound(model, distance, factor, p90_factor, min_overdue_steps)
                steps, limit = motion["steps"], bound["overdue_after_steps"]
                case = dict(run=run.name, call=call + 1, stage=row.get("index"), kind=kind, motion=label, model=model,
                            steps=steps, estimated_steps=bound["estimated_steps"], overdue_after_steps=limit,
                            reason=motion.get("reason"), distance_m=round(distance, 4))
                for tally in (total, by_model[model]):
                    if outcome == "success":
                        tally["successful"] += 1
                        tally["successful_past_bound"] += steps > limit
                    else:
                        tally["failed"] += 1
                        tally["failed_steps"] += steps
                        tally["failed_past_bound"] += steps > limit
                        tally["steps_beyond_bound"] += max(0, steps - limit)
                if steps > limit:
                    (past if outcome == "success" else beyond).append(case)
    return dict(mode="receipts", constants=constants(p90_factor, min_overdue_steps), runs=len(runs), totals=rates(total),
                by_model={name: rates(tally) for name, tally in sorted(by_model.items())},
                neither=dict(other), recorded_stall_guard_fired_by=dict(recorded_stops),
                successful_past_bound=past[:examples], failed_past_bound=sorted(beyond, key=lambda c: -c["steps"])[:examples])


def trace_records(paths):
    """The motion records of progress traces: a file, or the TRACE_FILE of a directory (a replay work directory); lines
    without a model or per-step remaining (metadata) are skipped."""
    for path in map(Path, paths):
        files = [path] if path.is_file() else sorted(path.rglob(TRACE_FILE))
        for file in files:
            with file.open("r", encoding="utf-8") as stream:
                for number, line in enumerate(stream, 1):
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    if (isinstance(record, dict) and record.get("model") in S.SLOW_PROGRESS_MODELS
                            and "remaining" in record):
                        yield dict(record, source=f"{file.name}:{number}")


def trace_outcome(record):
    """'success', 'failed' or 'other' of a traced motion: ok, or a line stopped on resistance after accept_travel_m."""
    accept = record.get("accept_travel_m")
    if record.get("ok") or (accept is not None and record.get("reason") == "stopped_by_resistance"
                            and float(record.get("travelled_m") or 0.0) >= float(accept)):
        return "success"
    return "failed" if record.get("reason") in FAILED_REASONS else "other"


def trace_stop(record, p90_factor=None, min_overdue_steps=None):
    """(control steps at which the rule stops the traced motion, or None; its overdue bound settings): the executor's
    slow_progress_check at every recorded step of the converging part, with the bound of the given constants."""
    bound = step_costs.slow_progress_bound(record["model"], record["distance_m"],
                                           record.get("stall_window_factor", 1.0), p90_factor, min_overdue_steps)
    history = []
    for k, (best, remaining, arrived) in enumerate(zip(record["best"], record["remaining"], record["arrived"])):
        steps = int(record["converge_start"]) + k
        if M.slow_progress_check(bound, history, best, remaining, steps, int(record["window_steps"]),
                                 int(record["max_steps"]), arrived) is not None:
            return steps, bound
    return None, bound


def evaluate_traces(paths, p90_factor=None, min_overdue_steps=None, examples=40):
    """The traces mode over the trace files or replay directories ``paths`` (see the module docstring)."""
    total, by_model, other, stopped_ok, stopped_failed = new_tally(), defaultdict(new_tally), Counter(), [], []
    count = 0
    for record in trace_records(paths):
        count += 1
        outcome = trace_outcome(record)
        if outcome == "other":
            other[record.get("reason")] += 1
            continue
        stop, bound = trace_stop(record, p90_factor, min_overdue_steps)
        steps = int(record["steps"])
        case = dict(source=record["source"], model=record["model"], steps=steps, stop_at=stop,
                    estimated_steps=bound["estimated_steps"], overdue_after_steps=bound["overdue_after_steps"],
                    reason=record.get("reason"))
        for tally in (total, by_model[record["model"]]):
            if outcome == "success":
                tally["successful"] += 1
                tally["successful_past_bound"] += stop is not None
            else:
                tally["failed"] += 1
                tally["failed_steps"] += steps
                tally["failed_past_bound"] += stop is not None
                tally["steps_beyond_bound"] += 0 if stop is None else steps - stop
        if stop is not None:
            (stopped_ok if outcome == "success" else stopped_failed).append(case)
    totals = rates(total)
    return dict(mode="traces", constants=constants(p90_factor, min_overdue_steps), motions=count, totals=totals,
                by_model={name: rates(tally) for name, tally in sorted(by_model.items())}, neither=dict(other),
                successful_stopped=stopped_ok[:examples],
                failed_stopped=sorted(stopped_failed, key=lambda c: c["stop_at"] - c["steps"])[:examples])


def constants(p90_factor, min_overdue_steps):
    return dict(p90_factor=M.SLOW_PROGRESS_P90_FACTOR if p90_factor is None else p90_factor,
                min_overdue_steps=M.SLOW_PROGRESS_MIN_OVERDUE_STEPS if min_overdue_steps is None else min_overdue_steps)


def rates(tally):
    out = dict(tally)
    out["successful_past_bound_rate"] = round(tally["successful_past_bound"] / tally["successful"], 5) if tally["successful"] else None
    out["failed_steps_beyond_bound_share"] = (round(tally["steps_beyond_bound"] / tally["failed_steps"], 5)
                                              if tally["failed_steps"] else None)
    return out


def text_report(report):
    """The human-readable lines of a report."""
    exact = report["mode"] == "traces"
    stopped, saved = ("stopped", "steps saved") if exact else ("past their bound (could be stopped)",
                                                                "steps beyond their bound (at most saved)")
    c = report["constants"]
    lines = [f"robocasa slow-progress stop, {report['mode']} mode: B = ceil(max({c['p90_factor']:g} x (E + p90), E + "
             f"{c['min_overdue_steps']:g}) x max(1, stall_window_factor))"
             + (f"; {report['runs']} runs" if not exact else f"; {report['motions']} traced motions")]
    for name, tally in [("all", report["totals"])] + list(report["by_model"].items()):
        rate = tally["successful_past_bound_rate"]
        share = tally["failed_steps_beyond_bound_share"]
        lines.append(f"  {name:15s} successful {tally['successful']:5d}, {stopped} {tally['successful_past_bound']:4d}"
                     f" ({'-' if rate is None else f'{rate:.2%}'}); failed {tally['failed']:4d} with "
                     f"{tally['failed_steps']:6d} steps, {stopped} {tally['failed_past_bound']:4d}, {saved} "
                     f"{tally['steps_beyond_bound']:5d} ({'-' if share is None else f'{share:.1%}'})")
    if report.get("neither"):
        lines.append("  neither successful nor failed (by reason): " + json.dumps(report["neither"], sort_keys=True))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="robocasa_early_stop_eval", description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=("receipts", "traces"))
    parser.add_argument("paths", nargs="+", help="receipts: run directories or their parents; traces: progress trace "
                                                 "files or directories holding them")
    parser.add_argument("--p90-factor", type=float, help="the bound's factor on E + p90 (default the executor's)")
    parser.add_argument("--min-overdue-steps", type=float, help="the bound's control steps over E (default the "
                                                                "executor's)")
    parser.add_argument("--examples", type=int, default=40, help="cases listed per group in --json (default 40)")
    parser.add_argument("--json", help="write the whole report, with the listed cases, to this file")
    arguments = parser.parse_args(argv)
    if arguments.mode == "receipts":
        runs = run_directories(arguments.paths)
        if not runs:
            parser.error("no run directory with a codex-raw.jsonl at or below the given paths")
        report = evaluate_receipts(runs, arguments.p90_factor, arguments.min_overdue_steps, arguments.examples)
    else:
        report = evaluate_traces(arguments.paths, arguments.p90_factor, arguments.min_overdue_steps, arguments.examples)
        if not report["motions"]:
            parser.error("no progress trace record at the given paths")
    print(text_report(report))
    if arguments.json:
        Path(arguments.json).write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
