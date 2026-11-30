"""Fixed-denominator RoboCasa results: first launch strict (primary), first verdict, relaunch accounting, 18/16/16
category weighting and an optional paired baseline.

The queue manifest written by ``scripts/benchmark_group.py`` (or a queue's ``config.json``) fixes the protocol: every
row of its ``protocol_cases`` is one cell and stays in every denominator. The primary view, ``first_launch_strict``,
reads each cell's outcome from the ``summary.json`` of its FIRST launch (the manifest case's ``run_dir``) through the
shared scoring policy; relaunches are never read, and unscored or missing cells count as non-successes (``aggregate``,
``categories`` and ``tasks`` are this view). The weighted success rate averages per-task fixed-denominator success
rates within each category and weights the categories 18/16/16 (atomic, composite_seen, composite_unseen), as
declared by the group's ``reporting.category_weights``.

With ``--queue`` the queue's own attempt records add two secondary views. ``first_verdict`` takes, per cell, the
first attempt in launch order that has a scored verdict; a cell without one counts as a failure. ``relaunches``
counts every relaunch by phase (``pre_start``: the attempt before it executed no native step; ``mid_episode``: it
did; ``unknown``) and by the native failure that caused it, and counts the failures the compliant relaunch rule
refused to relaunch (``refused_after_native_steps``). Opaque per-attempt directories (``case_naming:
opaque_per_attempt``) are followed through those records, never through a directory name.

``--baseline`` pairs the same (task, seed) cells with a per-cell CSV (columns ``task``, ``seed`` and a success
column; ``1/0/true/false``, empty or ``null`` for unknown). ``--scene-fingerprints`` restricts that pairing to cells
whose two runs drew the same scene: a CSV with ``task``, ``seed``, ``candidate`` and ``baseline`` fingerprints (any
string; empty for unknown); a cell is paired only when both are known and equal, and the excluded cells are counted.
``process`` summarises the first launches' own summaries for comparisons that pre-register process tolerances:
termination reasons, delivered model completions per episode and budget exhaustion, actor continuations and the
models the provider reported serving. Offline and read-only: no model, robot, GPU or archive write.

The primary rule is the first launch, also when a relaunch later scored: a baseline merged under "first scored result
per cell" (a relaunch replacing an unscored first attempt) is the ``first_verdict`` rule, so compare such a baseline
with that view or with ``--baseline`` cells, not with the headline rate.
"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auriga.apps.evaluation.retry import native_steps_executed
from auriga.apps.library.scoring import load_effective_summary

DEFAULT_CATEGORY_WEIGHTS = {"atomic": 18, "composite_seen": 16, "composite_unseen": 16}
SCORED = ("scored_success", "scored_failure")
TRUE_VALUES, FALSE_VALUES, UNKNOWN_VALUES = {"1", "true", "yes"}, {"0", "false", "no"}, {"", "null", "none", "unknown"}


def load_manifest(path):
    """The queue manifest, also accepted wrapped as a queue output's ``config.json``."""
    document = json.loads(Path(path).read_text())
    if isinstance(document, dict) and "protocol_cases" not in document and isinstance(document.get("manifest"), dict):
        document = document["manifest"]
    if not isinstance(document, dict) or not isinstance(document.get("protocol_cases"), list) or not document["protocol_cases"]:
        raise ValueError("manifest requires nonempty protocol_cases (generate it with scripts/benchmark_group.py)")
    return document


def protocol_cells(manifest):
    """One entry per protocol cell with the first-attempt run directory of its queue case (tagged by case_id). A cell
    is identified by (task, seed) and, in a sequential trial protocol, its ``trial_index`` (the cell then carries it)."""
    identifiers = {row.get("case_id") for row in manifest["protocol_cases"] if isinstance(row, dict)}
    cases = {}
    for case in manifest.get("cases", []):
        tags = case.get("tag") if isinstance(case, dict) else None
        for tag in tags if isinstance(tags, list) else []:
            if tag in identifiers:
                if tag in cases:
                    raise ValueError("protocol cell appears in more than one queue case: " + tag)
                cases[tag] = case
    cells, seen = [], set()
    for row in manifest["protocol_cases"]:
        if not isinstance(row, dict) or not all(isinstance(row.get(key), str) and row[key] for key in ("case_id", "task", "category")):
            raise ValueError("protocol rows require case_id, task and category")
        seed, trial = row.get("seed", row.get("eval_seed")), row.get("trial_index")
        if trial is not None and (type(trial) is not int or trial < 0):
            raise ValueError("protocol trial_index must be a nonnegative integer: " + row["case_id"])
        if type(seed) is not int or (row["task"], seed, trial) in seen:
            raise ValueError("protocol cells require a unique integer (task, seed, trial_index): " + row["case_id"])
        seen.add((row["task"], seed, trial))
        case = cases.get(row["case_id"])
        if case is None or case.get("task") != row["task"] or case.get("seed") != seed or case.get("trial_index") != trial:
            raise ValueError("protocol cell has no matching queue case: " + row["case_id"])
        cells.append(dict(case_id=row["case_id"], task=row["task"], seed=seed, category=row["category"],
                          run_dir=case["run_dir"], **({} if trial is None else {"trial_index": trial})))
    return cells


def _process(summary):
    """The process facts of one summary that a comparison may pre-register tolerances for (None when unrecorded)."""
    requests = summary.get("model_requests") if isinstance(summary.get("model_requests"), dict) else {}
    served = summary.get("served_models", requests.get("served_models"))
    completed = requests.get("completed_calls")
    continuations = summary.get("actor_continuation_count")
    reason = summary.get("termination_reason")
    return dict(termination_reason=reason if isinstance(reason, str) and reason else None,
                model_completions=completed if type(completed) is int else None,
                model_budget_exhausted=summary.get("model_budget_exhausted") if type(
                    summary.get("model_budget_exhausted")) is bool else None,
                actor_continuations=continuations if type(continuations) is int else None,
                served_models=({str(key): value for key, value in served.items() if type(value) is int}
                               if isinstance(served, dict) else None))


def first_attempt(run_dir):
    """Outcome of one first attempt: scored success/failure, an unscored outcome, missing or unreadable."""
    run = Path(run_dir)
    if not (run / "summary.json").is_file():
        return dict(outcome="missing", success=None)
    try:
        summary = load_effective_summary(run)
    except (OSError, ValueError, TypeError) as error:
        return dict(outcome="unreadable", success=None, error=f"{type(error).__name__}: {error}")
    outcome = summary.get("primary_outcome")
    outcome = outcome if isinstance(outcome, str) and outcome else "unknown"
    success = summary.get("task_success")
    steps = native_steps_executed(summary)
    if outcome in SCORED and success is not (outcome == "scored_success"):
        return dict(outcome="inconsistent_summary", success=None, native_steps_executed=steps, **_process(summary))
    return dict(outcome=outcome, success=success if outcome in SCORED else None, native_steps_executed=steps,
                **_process(summary))


def process_metrics(cells):
    """Process facts over the first attempts that have a summary; unrecorded values are counted, never guessed."""
    read = [cell for cell in cells if cell["outcome"] not in ("missing", "unreadable")]
    completions = sorted(cell["model_completions"] for cell in read if cell.get("model_completions") is not None)
    continuations = [cell["actor_continuations"] for cell in read if cell.get("actor_continuations") is not None]
    exhausted = [cell["model_budget_exhausted"] for cell in read if cell.get("model_budget_exhausted") is not None]
    served = Counter()
    for cell in read:
        served.update(cell.get("served_models") or {})
    return dict(
        episodes=len(read),
        termination_reasons=dict(sorted(Counter(str(cell.get("termination_reason")) for cell in read).items())),
        model_completions=dict(recorded=len(completions),
                               mean=_rate(math.fsum(completions), len(completions)),
                               median=(completions[len(completions) // 2] if len(completions) % 2 else
                                       _rate(completions[len(completions) // 2 - 1] + completions[len(completions) // 2],
                                             2)) if completions else None,
                               maximum=completions[-1] if completions else None),
        model_budget_exhausted=dict(recorded=len(exhausted), episodes=sum(exhausted)),
        actor_continuations=dict(recorded=len(continuations),
                                 mean=_rate(math.fsum(continuations), len(continuations))),
        served_models=dict(sorted(served.items())),
        episodes_without_served_models=sum(not cell.get("served_models") for cell in read))


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(cells, weights, category_tasks=None):
    """Fixed-denominator aggregate, per-task and per-category rates, and the category-weighted rate.

    ``category_tasks`` is the group's declared number of tasks per category (``reference_protocol.categories``);
    ``full_task_set`` says whether every declared task of every category has cells (None when undeclared)."""
    tasks = {}
    for cell in cells:
        task = tasks.setdefault(cell["task"], dict(task=cell["task"], category=cell["category"], cells=0,
                                                    successes=0, scored=0))
        if task["category"] != cell["category"]:
            raise ValueError("task changes category: " + cell["task"])
        task["cells"] += 1
        task["successes"] += cell["success"] is True
        task["scored"] += cell["outcome"] in SCORED
    for task in tasks.values():
        task["success_rate"] = task["successes"] / task["cells"]
    categories = {}
    for name in sorted({task["category"] for task in tasks.values()}):
        members = [task for task in tasks.values() if task["category"] == name]
        categories[name] = dict(tasks=len(members), cells=sum(task["cells"] for task in members),
                                successes=sum(task["successes"] for task in members),
                                scored=sum(task["scored"] for task in members),
                                task_mean_success_rate=math.fsum(task["success_rate"] for task in members) / len(members))
    missing, unweighted = sorted(set(weights) - set(categories)), sorted(set(categories) - set(weights))
    weighted = (None if missing or unweighted else
                math.fsum(weights[name] * categories[name]["task_mean_success_rate"] for name in weights)
                / sum(weights.values()))
    total = len(cells)
    successes = sum(cell["success"] is True for cell in cells)
    scored = sum(cell["outcome"] in SCORED for cell in cells)
    aggregate = dict(cells=total, successes=successes, scored=scored, unscored=total - scored,
                     success_rate=_rate(successes, total), scored_coverage=_rate(scored, total),
                     scored_only_success_rate=_rate(successes, scored), weighted_success_rate=weighted,
                     weighted_unavailable_reason=None if weighted is not None else
                         f"categories without cells: {missing}; categories without weights: {unweighted}",
                     complete=scored == total, category_weights=dict(weights),
                     full_task_set=None if not isinstance(category_tasks, dict) else
                         all(categories.get(name, {}).get("tasks") == count for name, count in category_tasks.items())
                         and set(categories) <= set(category_tasks))
    return aggregate, categories, sorted(tasks.values(), key=lambda task: (task["category"], task["task"]))


def read_baseline(path, column="success"):
    """Per-cell baseline outcomes {(task, seed): True|False|None}; duplicates and unknown spellings are errors."""
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not {"task", "seed", column} <= set(reader.fieldnames):
            raise ValueError(f"baseline CSV requires columns task, seed and {column}")
        result = {}
        for row in reader:
            value = (row[column] or "").strip().lower()
            if value not in TRUE_VALUES | FALSE_VALUES | UNKNOWN_VALUES:
                raise ValueError(f"baseline {column} must be 1/0/true/false or empty/null: {row[column]!r}")
            try:
                key = (row["task"].strip(), int(row["seed"]))
            except (AttributeError, ValueError):
                raise ValueError("baseline seed must be an integer") from None
            if key in result:
                raise ValueError(f"duplicate baseline cell: {key[0]} seed {key[1]}")
            result[key] = True if value in TRUE_VALUES else False if value in FALSE_VALUES else None
    return result


def mcnemar_exact_p(gains, losses):
    """Two-sided exact McNemar p-value over discordant pairs (binomial, p=0.5)."""
    count = gains + losses
    if not count:
        return 1.0
    tail = math.fsum(math.comb(count, index) for index in range(min(gains, losses) + 1)) / 2 ** count
    return min(1.0, 2 * tail)


def read_fingerprints(path):
    """Per-cell scene fingerprints {(task, seed): (candidate, baseline)} from a CSV with columns ``task``, ``seed``,
    ``candidate`` and ``baseline`` (any non-empty string identifies the scene a run drew; empty is unknown)."""
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not {"task", "seed", "candidate", "baseline"} <= set(reader.fieldnames):
            raise ValueError("scene fingerprints CSV requires columns task, seed, candidate and baseline")
        result = {}
        for row in reader:
            try:
                key = (row["task"].strip(), int(row["seed"]))
            except (AttributeError, ValueError):
                raise ValueError("scene fingerprint seed must be an integer") from None
            if key in result:
                raise ValueError(f"duplicate scene fingerprint cell: {key[0]} seed {key[1]}")
            result[key] = tuple((row[name] or "").strip() or None for name in ("candidate", "baseline"))
    return result


def pair(cells, baseline, fingerprints=None):
    """Paired counts over cells scored in this run and known in the baseline; fixed-denominator counts beside.

    ``fingerprints`` (``read_fingerprints``) restricts the comparison to cells whose two runs drew the same scene
    (both fingerprints known and equal); the cells it excludes are counted in ``scene_filter``."""
    protocol = {(cell["task"], cell["seed"]): cell for cell in cells}
    shared = [cell for key, cell in protocol.items() if key in baseline]
    scene = None
    if fingerprints is not None:
        values = [fingerprints.get((cell["task"], cell["seed"]), (None, None)) for cell in shared]
        known = [None not in value for value in values]
        scene = dict(matched=sum(ok and value[0] == value[1] for ok, value in zip(known, values)),
                     mismatched=sum(ok and value[0] != value[1] for ok, value in zip(known, values)),
                     unknown=sum(not ok for ok in known))
        shared = [cell for cell, ok, value in zip(shared, known, values) if ok and value[0] == value[1]]
    paired = [cell for cell in shared if cell["outcome"] in SCORED and baseline[(cell["task"], cell["seed"])] is not None]

    def counts(members):
        result = Counter()
        for cell in members:
            candidate, reference = cell["success"], baseline[(cell["task"], cell["seed"])]
            result["both_success" if candidate and reference else "candidate_only" if candidate else
                   "baseline_only" if reference else "both_failure"] += 1
        values = {key: result[key] for key in ("both_success", "candidate_only", "baseline_only", "both_failure")}
        return dict(paired=len(members), **values,
                    candidate_successes=values["both_success"] + values["candidate_only"],
                    baseline_successes=values["both_success"] + values["baseline_only"],
                    net=values["candidate_only"] - values["baseline_only"],
                    mcnemar_exact_p=mcnemar_exact_p(values["candidate_only"], values["baseline_only"]))

    return dict(
        scope="cells scored in this run's first attempt and known in the baseline"
              + ("" if scene is None else ", whose two runs drew the same scene"),
        **({} if scene is None else {"scene_filter": scene}),
        protocol_cells_in_baseline=len(shared), protocol_cells_without_baseline=len(protocol) - len(shared),
        baseline_cells_outside_protocol=sum(key not in protocol for key in baseline),
        unknown_baseline=sum(baseline[(cell["task"], cell["seed"])] is None for cell in shared),
        unscored_candidate=sum(cell["outcome"] not in SCORED for cell in shared),
        **counts(paired),
        categories={name: counts([cell for cell in paired if cell["category"] == name])
                    for name in sorted({cell["category"] for cell in paired})},
        fixed_denominator=dict(cells=len(shared),
                               candidate_successes=sum(cell["success"] is True for cell in shared),
                               baseline_successes=sum(baseline[(cell["task"], cell["seed"])] is True for cell in shared)),
        discordant=[dict(task=cell["task"], seed=cell["seed"], candidate=cell["success"],
                         baseline=baseline[(cell["task"], cell["seed"])]) for cell in paired
                    if cell["success"] != baseline[(cell["task"], cell["seed"])]])


def attempt_records(task):
    """The launched attempts of one queue logical task in launch order, each re-read from its own summary: outcome,
    success, native steps executed (``retry.native_steps_executed``), the native failure signature the queue
    recorded (``oom_evidence``) and the queue's relaunch decision (``retry_status``)."""
    records = []
    for attempt in sorted(task.get("attempts", []), key=lambda item: item.get("attempt_number", 0)):
        case = attempt.get("case")
        if attempt.get("status") == "not_started" or not isinstance(case, dict) or not isinstance(case.get("run_dir"), str):
            continue
        read = first_attempt(case["run_dir"])
        evidence = attempt.get("oom_evidence")
        records.append(dict(attempt_number=attempt.get("attempt_number"), run_dir=case["run_dir"],
                            outcome=read["outcome"], success=read["success"],
                            native_steps_executed=read.get("native_steps_executed"),
                            failure_signature=evidence.get("signature") if isinstance(evidence, dict) else None,
                            retry_status=attempt.get("retry_status")))
    return records


def relaunch_phase(steps):
    """``pre_start`` (no native step executed), ``mid_episode`` (some) or ``unknown``."""
    return "unknown" if type(steps) is not int else "pre_start" if steps == 0 else "mid_episode"


def first_verdict(cell):
    """The first attempt in launch order with a scored verdict, or ``no_verdict`` (counted as a failure)."""
    records = cell.get("attempts") or [dict(attempt_number=1, outcome=cell["outcome"], success=cell["success"])]
    for record in records:
        if record["outcome"] in SCORED:
            return dict(outcome=record["outcome"], success=record["success"], attempt_number=record["attempt_number"])
    return dict(outcome="no_verdict", success=None, attempt_number=None)


def relaunch_accounting(cells):
    """Relaunches by phase and by the native failure behind them, and failures the relaunch rule refused."""
    relaunched, refused, cells_relaunched = Counter(), Counter(), 0
    for cell in cells:
        records = cell.get("attempts") or []
        cells_relaunched += len(records) > 1
        for previous in records[:-1]:
            relaunched[(relaunch_phase(previous["native_steps_executed"]), previous["failure_signature"] or "unrecorded")] += 1
        for record in records:
            if record["retry_status"] == "refused_after_native_steps":
                refused[(relaunch_phase(record["native_steps_executed"]), record["failure_signature"] or "unrecorded")] += 1

    def rows(counter):
        return [dict(phase=phase, reason=reason, count=count) for (phase, reason), count in sorted(counter.items())]
    return dict(relaunches=sum(relaunched.values()), cells_relaunched=cells_relaunched,
                by_phase=dict(sorted(Counter(phase for phase, _ in relaunched.elements()).items())),
                by_phase_and_reason=rows(relaunched), refused_after_native_steps=sum(refused.values()),
                refused_by_phase_and_reason=rows(refused))


def queue_attempts(queue_output, cells):
    """Attach the queue's own attempt records (``attempts``, re-read from each attempt's summary) and its recorded
    first/final outcomes; differences from the re-read first summary are diagnostics."""
    state = json.loads((Path(queue_output) / "state.json").read_text())
    logical = state.get("logical_tasks")
    if not isinstance(logical, dict):
        raise ValueError("queue state lacks logical_tasks")
    by_first_run, diagnostics = {}, []
    for task in logical.values():
        attempts = sorted(task.get("attempts", []), key=lambda item: item.get("attempt_number", 0))
        if attempts and isinstance(attempts[0].get("case"), dict):
            by_first_run[str(Path(attempts[0]["case"]["run_dir"]).resolve())] = (task, len(attempts))
    for cell in cells:
        found = by_first_run.get(str(Path(cell["run_dir"]).resolve()))
        if found is None:
            diagnostics.append(dict(code="cell_not_launched_by_queue", case_id=cell["case_id"]))
            continue
        task, attempts = found
        cell.update(queue_attempts=attempts, queue_status=task.get("status"),
                    queue_first_attempt_outcome=task.get("first_attempt_outcome"),
                    queue_final_attempt_outcome=task.get("final_attempt_outcome"), attempts=attempt_records(task))
        if cell["outcome"] not in ("missing", "unreadable") and task.get("first_attempt_outcome") != cell["outcome"]:
            diagnostics.append(dict(code="queue_first_attempt_outcome_differs", case_id=cell["case_id"],
                                    queue=task.get("first_attempt_outcome"), summary=cell["outcome"]))
    return diagnostics


def build_report(manifest_path, *, baseline=None, baseline_column="success", queue_output=None, scene_fingerprints=None):
    manifest = load_manifest(manifest_path)
    reporting = (manifest.get("reference_protocol") or {}).get("reporting") or {}
    weights = reporting.get("category_weights", DEFAULT_CATEGORY_WEIGHTS)
    if (not isinstance(weights, dict) or not weights
            or any(type(value) is not int or value < 1 for value in weights.values())):
        raise ValueError("category_weights must map categories to positive integers")
    cells = protocol_cells(manifest)
    for cell in cells:
        cell.update(first_attempt(cell["run_dir"]))
    diagnostics = [dict(code="first_attempt_" + cell["outcome"], case_id=cell["case_id"], **(
        {"error": cell["error"]} if "error" in cell else {})) for cell in cells
        if cell["outcome"] in ("missing", "unreadable", "inconsistent_summary")]
    if queue_output is not None:
        diagnostics += queue_attempts(queue_output, cells)
    # The manifest's reference_protocol is the group definition; its own reference_protocol declares the categories.
    declared = ((manifest.get("reference_protocol") or {}).get("reference_protocol") or {}).get("categories")
    aggregate, categories, tasks = summarize(cells, weights, declared)
    partition = manifest.get("benchmark_partition")
    report = dict(schema_version=1, primary="first_launch_strict",
        scope="first launch of every protocol cell; fixed denominators; unscored and missing cells are non-successes",
        manifest=str(Path(manifest_path).resolve()), benchmark_group=manifest.get("benchmark_group"),
        benchmark_partition=partition.get("partition_id") if isinstance(partition, dict) else None,
        aggregate=aggregate, outcomes=dict(sorted(Counter(cell["outcome"] for cell in cells).items())),
        process=process_metrics(cells),
        categories=categories, tasks=tasks, first_verdict=None, relaunches=None, pairing=None,
        diagnostics=diagnostics, cells=cells)
    if queue_output is not None:
        verdicts = []
        for cell in cells:
            cell["first_verdict"] = first_verdict(cell)
            verdicts.append(dict(cell, outcome=cell["first_verdict"]["outcome"], success=cell["first_verdict"]["success"]))
        verdict_aggregate, verdict_categories, _ = summarize(verdicts, weights, declared)
        report["first_verdict"] = dict(
            scope="first attempt with a scored verdict in launch order; cells without one count as failures",
            aggregate=verdict_aggregate, categories=verdict_categories,
            outcomes=dict(sorted(Counter(cell["outcome"] for cell in verdicts).items())))
        report["relaunches"] = relaunch_accounting(cells)
    if baseline is not None and any("trial_index" in cell for cell in cells):
        # A sequential trial's scene depends on the steps of the trials before it: two runs' trials are not one scene.
        raise ValueError("--baseline pairs (task, seed) cells; the trials of a sequential protocol are not paired")
    if baseline is not None:
        report["pairing"] = dict(baseline=str(Path(baseline).resolve()), success_column=baseline_column,
                                 **({} if scene_fingerprints is None
                                    else {"scene_fingerprints": str(Path(scene_fingerprints).resolve())}),
                                 **pair(cells, read_baseline(baseline, baseline_column),
                                        None if scene_fingerprints is None else read_fingerprints(scene_fingerprints)))
    elif scene_fingerprints is not None:
        raise ValueError("--scene-fingerprints filters the --baseline pairing; give --baseline")
    return report


def write_cells(path, cells):
    with Path(path).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["task", "seed", "category", "case_id", "success", "outcome", "run_dir"],
                                extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for cell in cells:
            writer.writerow({**cell, "success": "" if cell["success"] is None else int(cell["success"])})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True, help="Queue manifest (or a queue's config.json)")
    parser.add_argument("--queue", type=Path, help="Queue output directory to cross-check its first-attempt records")
    parser.add_argument("--baseline", type=Path, help="Per-cell baseline CSV with task, seed and a success column")
    parser.add_argument("--baseline-success-column", default="success", help="Success column of --baseline (default success)")
    parser.add_argument("--scene-fingerprints", type=Path,
                        help="CSV of task, seed, candidate and baseline scene fingerprints; pairs only same-scene cells")
    parser.add_argument("--output", type=Path, help="New JSON file with the full report including cells; never overwrites")
    parser.add_argument("--cells-csv", type=Path, help="New per-cell CSV (task, seed, category, case_id, success, outcome, run_dir)")
    args = parser.parse_args(argv)
    try:
        report = build_report(args.manifest, baseline=args.baseline, baseline_column=args.baseline_success_column,
                              queue_output=args.queue, scene_fingerprints=args.scene_fingerprints)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.output:
        with args.output.open("x") as stream:
            stream.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if args.cells_csv:
        write_cells(args.cells_csv, report["cells"])
    print(json.dumps({key: value for key, value in report.items() if key != "cells"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
