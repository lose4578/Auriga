"""First-launch results of RoboCasa365's official sequential protocol (robocasa.trial_protocol=official_sequential):
per-task success over each task's trials, the category means in the leaderboard's fields, and the lists a protocol run
must account for: unscored launches, successes that came while holding after the actor stopped, chain breaks and the
chain integrity of every task.

The manifest is the ORIGINAL queue manifest of the group (scripts/benchmark_group.py). A continuation queue (queue
``--continue-from``) runs the never-launched trials at their original directories, so this manifest names every trial's
first launch. A trial's outcome is its first launch's summary.json through the shared scoring policy
(``robocasa_report.first_attempt``); relaunches are never read, and unscored and never-launched trials count as
failures. A trial whose success came while holding (``trial_protocol.padding.success`` in its summary) counts as a
success, as in the official loop, and is listed.

``--queue`` (repeatable: the first queue and every continuation; pass every one) adds the queues' chain records: each
break with its reason and the trials it cost, every launched attempt of a trial, and the attempt whose snapshot each
trial was released with (a pre-start relaunch's, when the queue relaunched its predecessor).

Chain integrity, from the worker's private snapshot files (``<run>/private/robot/trial_rng_snapshot.json`` written by
the trial, ``trial_rng_snapshot_in.json`` the predecessor's copy it started from): every attempt of trial k started
from the output of the attempt of trial k-1 the chain continued from (its first launch, or the relaunch the queue
released its successor with; such inputs are listed as ``relaunched_inputs``), byte for byte and as the queue released
it; every output's reset ordinal is k+1; a scored first launch has its input; an input of another kind than
``episode_end`` (the predecessor ended without its native terminal: a stop the hold steps could not follow, a killed
worker) is a stale input.

``robocasa_packages`` lists the RoboCasa package identities the first launches' output snapshots record (their
simulator stack: the RoboCasa version, where it was read, the distributions that provide the package and the digest of
its Python sources), each with its trial count; it is reported, never a blocker, since no digest is pinned yet.

Run identity (``run_identity``), from every launched attempt's own records: its run manifest (``task``, ``seed``,
``trial_index`` and the effective ``robocasa.split`` and ``robocasa.trial_protocol``) and its snapshots (``task``,
``split``, ``seed`` and ``trial_index``; the input snapshot's is trial k-1's) must name the cell's task and trial and the
protocol's split, seed and trial protocol (for the official group the checkout's official protocol, split pretrain and
seed 7; otherwise the manifest's declared one), and a scored first launch needs its manifest and its output snapshot.

``--leaderboard-json`` writes exactly the result fields of the agentic submission schema, ``{atomic_seen_success,
composite_seen_success, composite_unseen_success}`` (percent, one decimal; ``overall_success`` stays in the report's
``leaderboard``), only for the official group's complete protocol: exactly its 2,500 cells (every Target50 task, trials
0..49 of split pretrain with seed 7, as its cases.csv lists them), every trial accounted for (a first launch with a
summary, or a trial its chain never started), consistent chains, no stale input and every run's own records naming
its cell on that protocol (``leaderboard_blockers`` names what is missing otherwise). Every first launch whose summary
records an infrastructure error is listed with its outcome (``infrastructure_errors``): after the hold steps such a
trial is scored by its native terminal.

Offline and read-only: no model, robot, GPU or archive write.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

if __package__:
    from .robocasa_report import DEFAULT_CATEGORY_WEIGHTS, SCORED, first_attempt, load_manifest, protocol_cells, summarize
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from robocasa_report import (DEFAULT_CATEGORY_WEIGHTS, SCORED, first_attempt, load_manifest, protocol_cells,
                                 summarize)

OFFICIAL_GROUP = "robocasa365-target50-official"
ROOT = Path(__file__).resolve().parents[1]
LEADERBOARD_FIELDS = {"atomic": "atomic_seen_success", "composite_seen": "composite_seen_success",
                      "composite_unseen": "composite_unseen_success"}
SNAPSHOT_FILE, SNAPSHOT_IN_FILE = "trial_rng_snapshot.json", "trial_rng_snapshot_in.json"
# The RoboCasa package identity in a snapshot's stack (trial.robocasa_identity).
ROBOCASA_STACK_FIELDS = ("robocasa", "robocasa_version_source", "robocasa_distributions", "robocasa_package_sha256")


def _summary(run_dir):
    try:
        return json.loads((Path(run_dir) / "summary.json").read_text())
    except (OSError, ValueError):
        return None


def _snapshot(path):
    """``{sha256, kind, trial_index, official_reset_ordinal, snapshot_in_sha256, robocasa_stack}`` of a snapshot file
    (``robocasa_stack``: the ROBOCASA_STACK_FIELDS of its stack, None without one), or None."""
    path = Path(path)
    try:
        data = path.read_bytes()
        value = json.loads(data)
    except (OSError, ValueError):
        return None
    if not isinstance(value, dict):
        return None
    stack = value.get("stack")
    return dict(sha256=hashlib.sha256(data).hexdigest(), kind=value.get("kind"), trial_index=value.get("trial_index"),
                official_reset_ordinal=value.get("official_reset_ordinal"),
                snapshot_in_sha256=value.get("snapshot_in_sha256"),
                robocasa_stack={key: stack.get(key) for key in ROBOCASA_STACK_FIELDS} if isinstance(stack, dict) else None)


def trial_facts(cell):
    """What one trial's first launch recorded beyond its outcome: the padding (cause, steps, success) and the snapshot
    files of its worker directory."""
    summary = _summary(cell["run_dir"]) or {}
    trial = summary.get("trial_protocol") if isinstance(summary.get("trial_protocol"), dict) else {}
    padding = trial.get("padding") if isinstance(trial.get("padding"), dict) else {}
    worker = Path(cell["run_dir"]) / "private" / "robot"
    infrastructure = summary.get("infrastructure_error")
    return dict(padding_executed=padding.get("executed") is True, padding_cause=padding.get("cause"),
                padding_steps=padding.get("steps"), padding_success=padding.get("success") is True,
                first_success_step=padding.get("first_success_step"), actor_steps=padding.get("start_step"),
                termination_reason=summary.get("termination_reason"),
                infrastructure_error=infrastructure.split(":", 1)[0] if isinstance(infrastructure, str) else None,
                snapshot_out=_snapshot(worker / SNAPSHOT_FILE), snapshot_in=_snapshot(worker / SNAPSHOT_IN_FILE))


def queue_chain_records(queues):
    """Chain records of every queue output: ``{case_id: {status, broken_reason, broken_at, entry_status,
    inherited_sha256, inherited_run_dir, inherited_attempt_number, attempt_run_dirs, queue}}``. A later entry's status
    replaces an earlier one's (a relaunch, a later queue); ``attempt_run_dirs`` lists every launched attempt of the case
    in launch order, and the inherited artifact (the same for every attempt of a case) is the last one recorded."""
    records = {}
    for queue in queues:
        state = json.loads((Path(queue) / "state.json").read_text())
        for entry in state.get("prior_attempts", []) + state.get("cases", []):
            chain = entry.get("chain")
            if not isinstance(chain, dict) or not chain.get("case_id"):
                continue
            previous = records.get(chain["case_id"], {})
            inherited = entry.get("inherited_artifact") if isinstance(entry.get("inherited_artifact"), dict) else {}
            attempts = list(previous.get("attempt_run_dirs", []))
            run_dir = (entry.get("case") or {}).get("run_dir")
            if entry.get("status") not in (None, "not_started") and isinstance(run_dir, str) and run_dir not in attempts:
                attempts.append(run_dir)
            records[chain["case_id"]] = dict(
                status=chain.get("status"), broken_reason=chain.get("broken_reason"), broken_at=chain.get("broken_at"),
                entry_status=entry.get("status"),
                inherited_sha256=inherited.get("sha256", previous.get("inherited_sha256")),
                inherited_run_dir=inherited.get("run_dir", previous.get("inherited_run_dir")),
                inherited_attempt_number=inherited.get("attempt_number", previous.get("inherited_attempt_number")),
                attempt_run_dirs=attempts, queue=str(Path(queue).resolve()))
    return records


def _attempt_dirs(cell, records):
    """The run directories of a trial's launched attempts: its first launch (the manifest's), then every other
    attempt the queues recorded."""
    others = records.get(cell["case_id"], {}).get("attempt_run_dirs", [])
    return [cell["run_dir"]] + [run for run in others if run != cell["run_dir"]]


def chain_integrity(cells, records=None):
    """Per task, in trial order (see the module docstring): ``problems`` (each with a ``code``), ``stale_inputs``,
    ``relaunched_inputs`` (a trial whose predecessor's chain continued from a relaunch) and ``consistent`` (no
    problem). Trials never launched are skipped."""
    records = records or {}
    problems, stale, relaunched = [], [], []
    by_task = {}
    for cell in cells:
        by_task.setdefault(cell["task"], {})[cell["trial_index"]] = cell

    def source(trials, index):
        """The run directory whose snapshot continued the chain after trial ``index``: the attempt the queue released
        the successor with, else the trial's first launch."""
        successor = trials.get(index + 1)
        released = records.get(successor["case_id"], {}).get("inherited_run_dir") if successor else None
        return released if isinstance(released, str) else trials[index]["run_dir"]

    for task, trials in sorted(by_task.items()):
        for index in sorted(trials):
            cell = trials[index]
            attempts = _attempt_dirs(cell, records)
            if not launched(cell, records):
                continue
            snapshots = {run: (_snapshot(Path(run) / "private" / "robot" / SNAPSHOT_FILE),
                               _snapshot(Path(run) / "private" / "robot" / SNAPSHOT_IN_FILE)) for run in attempts}
            for run, (out, _) in snapshots.items():
                if out is not None and out.get("official_reset_ordinal") != index + 1:
                    problems.append(dict(case_id=cell["case_id"], run_dir=run, code="reset_ordinal",
                                         found=out.get("official_reset_ordinal"), expected=index + 1))
            if index == 0:
                if any(into is not None for _, into in snapshots.values()):
                    problems.append(dict(case_id=cell["case_id"], code="trial_0_has_an_input_snapshot"))
                continue
            previous = trials.get(index - 1)
            if previous is None:
                problems.append(dict(case_id=cell["case_id"], code="predecessor_not_in_the_protocol"))
                continue
            origin = source(trials, index - 1)
            expected = _snapshot(Path(origin) / "private" / "robot" / SNAPSHOT_FILE)
            if origin != previous["run_dir"]:
                relaunched.append(dict(case_id=cell["case_id"], predecessor=previous["case_id"], source_run_dir=origin,
                                       attempt_number=records.get(cell["case_id"], {}).get("inherited_attempt_number")))
                if origin not in _attempt_dirs(previous, records):
                    problems.append(dict(case_id=cell["case_id"], code="input_from_an_unknown_run", source_run_dir=origin))
            released = records.get(cell["case_id"], {}).get("inherited_sha256")
            if released is not None and (expected is None or released != expected["sha256"]):
                problems.append(dict(case_id=cell["case_id"], code="released_artifact_is_not_the_predecessor_output",
                                     released_sha256=released, predecessor_output_sha256=(expected or {}).get("sha256")))
            successor = trials.get(index + 1)
            continued = source(trials, index) if successor is not None and launched(successor, records) else None
            for run, (_, into) in snapshots.items():
                if into is None:
                    # A scored first launch, and the attempt a launched successor continued from, need their input.
                    if (run == cell["run_dir"] and cell["outcome"] in SCORED) or run == continued:
                        problems.append(dict(case_id=cell["case_id"], run_dir=run, code="input_snapshot_missing"))
                elif expected is None or into["sha256"] != expected["sha256"]:
                    problems.append(dict(case_id=cell["case_id"], run_dir=run, code="input_is_not_the_predecessor_output",
                                         input_sha256=into["sha256"],
                                         predecessor_output_sha256=(expected or {}).get("sha256")))
            kinds = {into.get("kind") for _, into in snapshots.values() if into is not None}
            if kinds - {"episode_end"}:
                stale.append(dict(case_id=cell["case_id"], predecessor=previous["case_id"],
                                  kind=sorted(kinds - {"episode_end"})[0]))
    return dict(problems=problems, stale_inputs=stale, relaunched_inputs=relaunched, consistent=not problems)


def _record(path):
    """The JSON object of a run record file, or None when it is absent or not an object."""
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def run_identity(cells, records, protocol):
    """Whether every launched attempt of every trial ran its cell (see the module docstring): per attempt the run
    manifest and the output and input snapshots, each present one against the cell's task and trial and ``protocol``'s
    ``split``, ``seed`` and ``trial_protocol``; a scored first launch also needs its manifest and its output snapshot.
    ``{problems: [{case_id, run_dir, record, field, found, expected}], runs, consistent}``; an absent record a scored
    first launch needs is ``field`` null, ``found`` 'missing'. Attempts that left no record are not counted."""
    split, seed, trial_protocol = protocol.get("split"), protocol.get("seed"), protocol.get("trial_protocol")
    problems, runs = [], 0
    for cell in cells:
        if not launched(cell, records):
            continue
        trial = cell["trial_index"]
        for run in _attempt_dirs(cell, records):
            worker = Path(run) / "private" / "robot"
            manifest, output, into = (_record(Path(run) / "manifest.json"), _record(worker / SNAPSHOT_FILE),
                                      _record(worker / SNAPSHOT_IN_FILE))
            if manifest is None and output is None and into is None and not (Path(run) / "summary.json").is_file():
                continue
            runs += 1
            checks = []
            if manifest is not None:
                robocasa = (manifest.get("effective_config") or {}).get("robocasa") or {}
                checks += [("manifest", "task", manifest.get("task"), cell["task"]),
                           ("manifest", "seed", manifest.get("seed"), seed),
                           ("manifest", "trial_index", manifest.get("trial_index"), trial),
                           ("manifest", "robocasa.split", robocasa.get("split"), split),
                           ("manifest", "robocasa.trial_protocol", robocasa.get("trial_protocol"), trial_protocol)]
            for name, snapshot, index in (("snapshot_out", output, trial), ("snapshot_in", into, trial - 1)):
                if snapshot is not None:
                    checks += [(name, "task", snapshot.get("task"), cell["task"]),
                               (name, "split", snapshot.get("split"), split),
                               (name, "seed", snapshot.get("seed"), seed),
                               (name, "trial_index", snapshot.get("trial_index"), index)]
            if run == cell["run_dir"] and cell["outcome"] in SCORED:
                checks += [(name, None, "missing", "present") for name, value in (("manifest", manifest),
                                                                                  ("snapshot_out", output))
                           if value is None]
            problems += [dict(case_id=cell["case_id"], run_dir=run, record=record, field=field, found=found,
                              expected=expected)
                         for record, field, found, expected in checks
                         if type(found) is not type(expected) or found != expected]
    return dict(problems=problems, runs=runs, consistent=not problems)


def robocasa_packages(cells, records=None):
    """The RoboCasa packages the trials ran on: every distinct ``robocasa_stack`` of the first launches' output
    snapshots with its trial count (``identities``), the launched first launches without one
    (``trials_without_stack``), and whether at most one identity occurs (``single``). Reported only."""
    counts, without = Counter(), 0
    for cell in cells:
        stack = (cell.get("snapshot_out") or {}).get("robocasa_stack")
        if stack is None:
            without += launched(cell, records or {})
            continue
        counts[json.dumps(stack, sort_keys=True)] += 1
    identities = [dict(json.loads(key), trials=count) for key, count in sorted(counts.items())]
    return dict(identities=identities, trials_without_stack=without, single=len(identities) <= 1)


def launched(cell, records):
    """Whether a trial's first launch happened: it has a summary, or a queue launched an attempt of it."""
    return cell["outcome"] != "missing" or bool(records.get(cell["case_id"], {}).get("attempt_run_dirs"))


def chain_breaks(cells, records):
    """Per task, the first trial no queue started, why, and how many trials of the task were never started."""
    breaks = []
    by_task = {}
    for cell in cells:
        by_task.setdefault(cell["task"], []).append(cell)
    for task, members in sorted(by_task.items()):
        members.sort(key=lambda cell: cell["trial_index"])
        lost = [cell for cell in members if not launched(cell, records)]
        if not lost:
            continue
        first = lost[0]
        record = records.get(first["case_id"], {})
        breaks.append(dict(task=task, first_missing_case_id=first["case_id"], first_missing_trial=first["trial_index"],
                           trials_lost=len(lost), reason=record.get("broken_reason") or (
                               "never_launched" if not record else record.get("entry_status")),
                           broken_at=record.get("broken_at"), chain_broken=record.get("status") == "broken"))
    return breaks


def official_protocol(root=ROOT):
    """The official group's definition and its protocol cells, from the checkout's ``benchmarks/<official group>``:
    ``(group, {(case_id, task, category, seed, trial_index)})``; the cases file must match the group's sha256."""
    directory = Path(root) / "benchmarks" / OFFICIAL_GROUP
    group = json.loads((directory / "group.json").read_text())
    raw = (directory / "cases.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != group["cases_sha256"]:
        raise ValueError("official group cases checksum mismatch")
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    return group, {(row["case_id"], row["task"], row["category"], int(row["seed"]), int(row["trial"])) for row in rows}


def leaderboard_blockers(manifest, cells, aggregate, tasks, accounted, integrity, identity, root=ROOT):
    """Why the leaderboard fields may not be written, as codes in a fixed order (empty: they may). They are the
    official protocol's only for the official group's complete protocol: the manifest declares the official group with
    its protocol (split, seed, trials per task, cells per method), its cells are exactly the official cells (every
    Target50 task, all categories, trials 0..trials_per_task-1, 2,500 in all), every trial is accounted for, the chains
    are consistent, no trial started from a stale input, and every run's own manifest and snapshots name its cell on
    the official protocol (``identity``, run_identity against the checkout's official group)."""
    if manifest.get("benchmark_group") != OFFICIAL_GROUP:
        return ["not_the_official_group"]
    official, expected = official_protocol(root)
    reference = official["reference_protocol"]
    declared = manifest.get("reference_protocol") or {}
    protocol = declared.get("reference_protocol") or {}
    blockers = []
    if (any(protocol.get(key) != reference[key] for key in ("split", "seed", "trials_per_task", "trial_protocol"))
            or declared.get("cases_per_method") != official["cases_per_method"]):
        blockers.append("manifest_protocol_differs")
    if aggregate.get("full_task_set") is not True:
        blockers.append("incomplete_task_set")
    if not tasks or any(task["cells"] != reference["trials_per_task"] for task in tasks):
        blockers.append("incomplete_chains")
    if aggregate.get("cells") != official["cases_per_method"]:
        blockers.append("cell_count")
    if {(cell["case_id"], cell["task"], cell["category"], cell["seed"], cell["trial_index"]) for cell in cells} != expected:
        blockers.append("not_the_official_cells")
    if not accounted:
        blockers.append("unaccounted_trials")
    if not integrity["consistent"]:
        blockers.append("chain_integrity")
    if integrity["stale_inputs"]:
        blockers.append("stale_inputs")
    if not identity["consistent"]:
        blockers.append("run_identity")
    return blockers


def leaderboard_fields(values):
    """The leaderboard JSON: exactly the agentic submission schema's result fields (LEADERBOARD_FIELDS, in category
    order) of ``leaderboard``'s values; the overall and the exact values stay in the report."""
    return {field: values[field] for field in LEADERBOARD_FIELDS.values()}


def leaderboard(categories, weights):
    """The leaderboard fields (percent, one decimal) from the category means of per-task success rates."""
    values = {LEADERBOARD_FIELDS[name]: categories[name]["task_mean_success_rate"] * 100 for name in LEADERBOARD_FIELDS}
    overall = math.fsum(weights[name] * values[LEADERBOARD_FIELDS[name]] for name in LEADERBOARD_FIELDS) / sum(
        weights[name] for name in LEADERBOARD_FIELDS)
    return dict({key: round(value, 1) for key, value in values.items()}, overall_success=round(overall, 1),
                exact={**values, "overall_success": overall})


def build_report(manifest_path, *, queues=()):
    manifest = load_manifest(manifest_path)
    group = manifest.get("reference_protocol") or {}
    reporting, protocol = group.get("reporting") or {}, group.get("reference_protocol") or {}
    weights = reporting.get("category_weights", DEFAULT_CATEGORY_WEIGHTS)
    cells = protocol_cells(manifest)
    if any("trial_index" not in cell for cell in cells):
        raise ValueError("the official report needs a sequential protocol manifest (protocol rows with trial_index)")
    for cell in cells:
        cell.update(first_attempt(cell["run_dir"]))
        cell.update(trial_facts(cell))
    records = queue_chain_records(queues)
    aggregate, categories, tasks = summarize(cells, weights, protocol.get("categories"))
    unscored = [dict(case_id=cell["case_id"], task=cell["task"], trial_index=cell["trial_index"], outcome=cell["outcome"],
                     termination_reason=cell.get("termination_reason"), infrastructure_error=cell.get("infrastructure_error"),
                     padding_cause=cell.get("padding_cause"))
                for cell in cells if cell["outcome"] not in SCORED]
    padding_successes = [dict(case_id=cell["case_id"], task=cell["task"], trial_index=cell["trial_index"],
                              cause=cell["padding_cause"], actor_steps=cell["actor_steps"],
                              padding_steps=cell["padding_steps"], first_success_step=cell["first_success_step"])
                         for cell in cells if cell["success"] is True and cell["padding_success"]]
    # Infrastructure errors of first launches, whatever their outcome: a provider failure is followed by the hold
    # steps and scored by its terminal, so it is not among the unscored launches.
    infrastructure = [dict(case_id=cell["case_id"], task=cell["task"], trial_index=cell["trial_index"],
                           outcome=cell["outcome"], infrastructure_error=cell["infrastructure_error"],
                           padding_cause=cell.get("padding_cause"), actor_steps=cell.get("actor_steps"),
                           padding_steps=cell.get("padding_steps"))
                      for cell in cells if cell.get("infrastructure_error")]
    breaks = chain_breaks(cells, records)
    integrity = chain_integrity(cells, records)
    # Every trial was launched (its outcome, or its missing summary, is the result), or a queue never started it
    # because its chain broke (the queue marks every later member of a broken chain).
    accounted = all(launched(cell, records) or records.get(cell["case_id"], {}).get("status") == "broken"
                    for cell in cells)
    official = manifest.get("benchmark_group") == OFFICIAL_GROUP and set(LEADERBOARD_FIELDS) <= set(categories)
    # Each run against the protocol it belongs to: the checkout's official protocol for the official group (never the
    # manifest's own copy), the manifest's declared protocol for another group.
    identity = run_identity(cells, records, official_protocol()[0]["reference_protocol"]
                            if manifest.get("benchmark_group") == OFFICIAL_GROUP else protocol)
    blockers = leaderboard_blockers(manifest, cells, aggregate, tasks, accounted, integrity, identity)
    report = dict(schema_version=1, primary="first_launch_strict",
                  scope="first launch of every trial; fixed denominators; unscored and never-launched trials are failures",
                  manifest=str(Path(manifest_path).resolve()), benchmark_group=manifest.get("benchmark_group"),
                  protocol={key: protocol.get(key) for key in ("split", "seed", "trials_per_task", "trial_protocol")},
                  aggregate=aggregate, categories=categories, tasks=tasks,
                  outcomes=dict(sorted(Counter(cell["outcome"] for cell in cells).items())),
                  leaderboard=leaderboard(categories, weights) if official else None,
                  leaderboard_ready=not blockers, leaderboard_blockers=blockers,
                  counts=dict(unscored_launches=len(unscored), padding_successes=len(padding_successes),
                              infrastructure_errors=len(infrastructure), chain_breaks=len(breaks),
                              trials_lost_to_chain_breaks=sum(item["trials_lost"] for item in breaks),
                              integrity_problems=len(integrity["problems"]),
                              stale_inputs=len(integrity["stale_inputs"]),
                              relaunched_inputs=len(integrity["relaunched_inputs"]),
                              run_identity_problems=len(identity["problems"])),
                  unscored_launches=unscored, padding_successes=padding_successes,
                  infrastructure_errors=infrastructure, chain_breaks=breaks,
                  chain_integrity=integrity, run_identity=identity, all_cells_accounted=accounted,
                  robocasa_packages=robocasa_packages(cells, records), queues=[str(Path(q).resolve()) for q in queues],
                  cells=cells)
    return report


def write_cells(path, cells):
    fields = ["task", "trial_index", "seed", "category", "case_id", "success", "outcome", "padding_success", "run_dir"]
    with Path(path).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for cell in cells:
            writer.writerow({**cell, "success": "" if cell["success"] is None else int(cell["success"]),
                             "padding_success": int(bool(cell.get("padding_success")))})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True, help="The group's original queue manifest")
    parser.add_argument("--queue", type=Path, action="append", default=[],
                        help="A queue output of the run (the first queue, then each continuation; repeatable)")
    parser.add_argument("--output", type=Path, help="New JSON file with the full report including cells; never overwrites")
    parser.add_argument("--cells-csv", type=Path, help="New per-trial CSV; never overwrites")
    parser.add_argument("--leaderboard-json", type=Path,
                        help="New JSON with the three result fields of the agentic submission schema; only for the "
                             "official group's complete protocol with every trial accounted for, consistent chains, no "
                             "stale input and every run's records naming its cell on that protocol")
    args = parser.parse_args(argv)
    try:
        report = build_report(args.manifest, queues=args.queue)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.leaderboard_json:
        if not report["leaderboard_ready"]:
            parser.error("leaderboard fields need the official group's complete protocol, every trial accounted for, "
                         "consistent chains, no stale input and every run on its official cell; blockers: "
                         + ", ".join(report["leaderboard_blockers"]))
        with args.leaderboard_json.open("x") as stream:
            stream.write(json.dumps(leaderboard_fields(report["leaderboard"]), indent=2) + "\n")
    if args.output:
        with args.output.open("x") as stream:
            stream.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if args.cells_csv:
        write_cells(args.cells_csv, report["cells"])
    print(json.dumps({key: value for key, value in report.items() if key != "cells"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
