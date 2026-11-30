"""Expand a versioned benchmark group into an existing queue manifest, offline.

Each group declares its case adapter in ``group.json`` (``auriga_adapter.case_adapter``; RoboDojo when omitted):
``robodojo`` maps (task, variant, eval_seed, layout_id) rows onto RoboDojo task entry points, ``robocasa`` maps
(task, split, seed, layout_id) rows onto RoboCasa cases whose library identity is variant=split, eval_seed=seed, and
``robocasa_sequential`` maps (task, split, seed, trial) rows onto the trials of RoboCasa's official sequential protocol
(``robocasa.trial_protocol=official_sequential``): one queue chain per task, trial k depending on trial k-1 and
inheriting its random-state snapshot, identity variant=split, eval_seed=seed, layout_id=0 and trial_index=trial.
A group that declares ``grasp_memory_isolation`` gives every case its own fresh memory directory. Under a compliant
configuration (``robocasa.compliance``) every case's run and memory directory is named by an opaque case token
(``case_naming: opaque_per_attempt``); the case identity stays in the manifest's titles, tags and protocol rows. The
official protocol's cells (split pretrain, seed 7) are generated only by the official group.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

if __package__:
    from .benchmark_queue import command, queue_config, configured_manifest
else:
    from benchmark_queue import command, queue_config, configured_manifest

from auriga.apps.evaluation.chains import chain_plan, provisional_inheritance
from auriga.apps.evaluation.retry import FRESH_MEMORY as MEMORY_ISOLATION, OPAQUE_NAMING, new_case_token
from auriga.core.config import QueueConfig
from auriga.core.observation_policy import compliance_profile
from auriga.robot.backends.factory import chain_artifacts

ROOT = Path(__file__).resolve().parents[1]
PARTITION_ID = r"[a-z0-9][a-z0-9-]*"
_MISSING = object()
# The only group whose cells are the official RoboCasa365 protocol's (split pretrain, seed 7): no other group may
# generate them, so a development run can never be mistaken for an official one.
OFFICIAL_GROUP = "robocasa365-target50-official"
OFFICIAL_CELL = ("pretrain", 7)
# The pinned official horizons (RoboCasa 1.0.1 dataset registry) order a sequential group's launches.
HORIZONS = ROOT / "auriga/robot/backends/robocasa/horizons.json"


def _robodojo_cases(group_id, group, rows, counts, run_root, *, pi05, config, partition):
    if partition is not None:
        if (not isinstance(partition, dict)
                or set(partition) != {"group_id", "partition_id", "tasks"}
                or partition["group_id"] != group_id
                or not isinstance(partition["partition_id"], str)
                or not re.fullmatch(PARTITION_ID, partition["partition_id"])
                or not isinstance(partition["tasks"], list) or not partition["tasks"]
                or any(not isinstance(task, str) for task in partition["tasks"])
                or len(set(partition["tasks"])) != len(partition["tasks"])
                or not set(partition["tasks"]).issubset(counts)):
            raise ValueError("Invalid benchmark partition")
        rows = [row for row in rows if row["task"] in partition["tasks"]]
    cases = []
    for row in rows:
        for key in ("eval_seed", "layout_id", "reset_seed", "simulator_initial_seed", "policy_rng_seed", "max_control_steps"):
            row[key] = int(row[key])
            if row[key] < 0: raise ValueError("Negative case setting: " + key)
        row["control_dt_s"] = float(row["control_dt_s"])
        if row["max_control_steps"] == 0 or not math.isfinite(row["control_dt_s"]) or row["control_dt_s"] <= 0:
            raise ValueError("Control budget and dt must be positive and finite")
        if row["variant"] not in ("standard", "random") or not re.fullmatch(r"[A-Za-z0-9_]+", row["task"]):
            raise ValueError("Invalid task or variant")
        expected_id = f"{row['task']}__{row['variant']}__g{row['eval_seed']}__l{row['layout_id']}"
        if row["case_id"] != expected_id or row["reset_seed"] != row["layout_id"]:
            raise ValueError("Case identity/reset seed mismatch")
        task = row["task"] + ("_random" if row["variant"] == "random" else "")
        case = dict(cwd=str(ROOT), run_dir=str(run_root / row["case_id"]), task=task,
                    seed=row["eval_seed"], layout_id=row["layout_id"], pi05=pi05,
                    title=f"{group_id}: {row['case_id']}",
                    tag=[group_id, row["case_id"], "auriga-pi05" if pi05 else "auriga"])
        command(case, 0, config=config)  # Reuse the runner's validation; no GPU or subprocess.
        if partition is not None:
            case["tag"].append(partition["partition_id"])
        cases.append(case)
    return rows, cases


def _robocasa_selection(partition, group_id, rows):
    """Rows of a partition made of (tasks x seeds) blocks, in canonical cases.csv order."""
    if (not isinstance(partition, dict) or set(partition) != {"group_id", "partition_id", "blocks"}
            or partition["group_id"] != group_id or not isinstance(partition["partition_id"], str)
            or not re.fullmatch(PARTITION_ID, partition["partition_id"])
            or not isinstance(partition["blocks"], list) or not partition["blocks"]):
        raise ValueError("Invalid benchmark partition")
    available, selected = {(row["task"], row["seed"]) for row in rows}, set()
    for block in partition["blocks"]:
        if (not isinstance(block, dict) or set(block) != {"tasks", "seeds"}
                or not isinstance(block["tasks"], list) or not block["tasks"]
                or any(not isinstance(task, str) for task in block["tasks"])
                or len(set(block["tasks"])) != len(block["tasks"])
                or not isinstance(block["seeds"], list) or not block["seeds"]
                or any(type(seed) is not int for seed in block["seeds"])
                or len(set(block["seeds"])) != len(block["seeds"])):
            raise ValueError("Invalid benchmark partition block")
        cells = {(task, seed) for task in block["tasks"] for seed in block["seeds"]}
        if not cells <= available or cells & selected:
            raise ValueError("Invalid benchmark partition: unknown or overlapping cells")
        selected |= cells
    return [row for row in rows if (row["task"], row["seed"]) in selected]


def _robocasa_cases(group_id, group, rows, counts, run_root, *, pi05, config, partition):
    if pi05:
        raise ValueError("The pi05 tool is an ARX X5 policy; RoboCasa groups do not support it")
    if config is not None and config.robocasa.trial_protocol != "independent":
        # One fresh process per (task, split, seed): a sequential trial protocol needs a sequential group.
        raise ValueError("A RoboCasa group of independent cells requires robocasa.trial_protocol=independent")
    reference = group["reference_protocol"]
    split, layout, (first, last) = reference["split"], reference["layout_id"], reference["seed_range"]
    categories, protocol = {}, []
    for row in rows:
        if set(row) != {"case_id", "task", "category", "split", "seed", "layout_id"}:
            raise ValueError("RoboCasa cases require case_id, task, category, split, seed, layout_id")
        seed, layout_id = int(row["seed"]), int(row["layout_id"])
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", row["task"]) or row["category"] not in reference["categories"]:
            raise ValueError("Invalid task or category")
        if row["split"] != split or layout_id != layout or not first <= seed <= last:
            raise ValueError("Case split, layout or seed outside the group protocol")
        if categories.setdefault(row["task"], row["category"]) != row["category"]:
            raise ValueError("Task changes category: " + row["task"])
        if row["case_id"] != f"{row['task']}__{split}__g{seed}__l{layout_id}":
            raise ValueError("Case identity mismatch")
        # Library scene identity: variant is the split, eval_seed the environment seed.
        protocol.append(dict(case_id=row["case_id"], task=row["task"], category=row["category"], split=split,
                             seed=seed, layout_id=layout_id, variant=split, eval_seed=seed))
    if Counter(categories.values()) != Counter(reference["categories"]):
        raise ValueError("Task categories differ from the group protocol")
    if partition is not None:
        protocol = _robocasa_selection(partition, group_id, protocol)
    cases = []
    for row in protocol:
        case = dict(cwd=str(ROOT), run_dir=str(run_root / row["case_id"]), task=row["task"], seed=row["seed"],
                    layout_id=row["layout_id"], title=f"{group_id}: {row['case_id']}",
                    tag=[group_id, row["case_id"], "auriga", row["category"]])
        if partition is not None:
            case["tag"].append(partition["partition_id"])
        cases.append(case)
    return protocol, cases


def _sequential_selection(partition, group_id, rows, trials_per_task, rule):
    """Rows of a sequential partition: ``blocks`` of ``{tasks, trials}`` whose trials are ``0..n-1`` (a chain starts at
    trial 0 and has no gap); ``rule`` ``complete`` (the official group) requires every trial of each selected task."""
    if (not isinstance(partition, dict) or set(partition) != {"group_id", "partition_id", "blocks"}
            or partition["group_id"] != group_id or not isinstance(partition["partition_id"], str)
            or not re.fullmatch(PARTITION_ID, partition["partition_id"])
            or not isinstance(partition["blocks"], list) or not partition["blocks"]):
        raise ValueError("Invalid benchmark partition")
    available, selected = {(row["task"], row["trial_index"]) for row in rows}, set()
    for block in partition["blocks"]:
        if (not isinstance(block, dict) or set(block) != {"tasks", "trials"}
                or not isinstance(block["tasks"], list) or not block["tasks"]
                or any(not isinstance(task, str) for task in block["tasks"])
                or len(set(block["tasks"])) != len(block["tasks"])
                or not isinstance(block["trials"], list) or not block["trials"]
                or block["trials"] != list(range(len(block["trials"])))):
            raise ValueError("Invalid sequential partition block: trials must be 0..n-1")
        if rule == "complete" and len(block["trials"]) != trials_per_task:
            raise ValueError(f"This group's partitions select complete chains: trials 0..{trials_per_task - 1}")
        cells = {(task, trial) for task in block["tasks"] for trial in block["trials"]}
        if not cells <= available or {task for task, _ in cells} & {task for task, _ in selected}:
            raise ValueError("Invalid benchmark partition: unknown cells or a task in two blocks")
        selected |= cells
    return [row for row in rows if (row["task"], row["trial_index"]) in selected]


def _robocasa_sequential_cases(group_id, group, rows, counts, run_root, *, pi05, config, partition):
    """Trials of the official sequential protocol: per task a chain t0 -> t1 -> ... in which trial k depends on trial
    k-1 and inherits its random-state snapshot (``auriga_adapter.chain.inherit_artifact``). The cases are ordered for
    launch: trial-major, and within a trial by descending official horizon (long chains first); the protocol rows
    keep the same order."""
    if pi05:
        raise ValueError("The pi05 tool is an ARX X5 policy; RoboCasa groups do not support it")
    if config.robocasa.trial_protocol != "official_sequential":
        raise ValueError("A sequential RoboCasa group requires robocasa.trial_protocol=official_sequential")
    reference, adapter = group["reference_protocol"], group["auriga_adapter"]
    split, seed, trials = reference["split"], reference["seed"], reference["trials_per_task"]
    artifact, rule = adapter["chain"]["inherit_artifact"], adapter["chain"]["partition_trials"]
    categories, protocol, by_task = {}, [], {}
    for row in rows:
        if set(row) != {"case_id", "task", "category", "split", "seed", "trial"}:
            raise ValueError("Sequential RoboCasa cases require case_id, task, category, split, seed, trial")
        row_seed, trial = int(row["seed"]), int(row["trial"])
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", row["task"]) or row["category"] not in reference["categories"]:
            raise ValueError("Invalid task or category")
        if row["split"] != split or row_seed != seed or not 0 <= trial < trials:
            raise ValueError("Case split, seed or trial outside the group protocol")
        if categories.setdefault(row["task"], row["category"]) != row["category"]:
            raise ValueError("Task changes category: " + row["task"])
        if row["case_id"] != f"{row['task']}__{split}__s{seed}__t{trial}":
            raise ValueError("Case identity mismatch")
        by_task.setdefault(row["task"], []).append(trial)
        protocol.append(dict(case_id=row["case_id"], task=row["task"], category=row["category"], split=split,
                             seed=seed, trial_index=trial, variant=split, eval_seed=seed, layout_id=0))
    if Counter(categories.values()) != Counter(reference["categories"]):
        raise ValueError("Task categories differ from the group protocol")
    if any(sorted(values) != list(range(trials)) for values in by_task.values()):
        raise ValueError("Every task needs trials 0..trials_per_task-1 exactly once")
    if partition is not None:
        protocol = _sequential_selection(partition, group_id, protocol, trials, rule)
    horizons = json.loads(HORIZONS.read_text())["horizons"]
    protocol.sort(key=lambda row: (row["trial_index"], -horizons.get(row["task"], 0), row["task"]))
    cases = []
    for row in protocol:
        trial = row["trial_index"]
        case = dict(cwd=str(ROOT), run_dir=str(run_root / row["case_id"]), task=row["task"], seed=seed, layout_id=0,
                    trial_index=trial, case_id=row["case_id"], title=f"{group_id}: {row['case_id']}",
                    tag=[group_id, row["case_id"], "auriga", row["category"]])
        if trial:
            case.update(depends_on=f"{row['task']}__{split}__s{seed}__t{trial - 1}", inherit_artifact=artifact)
        if partition is not None:
            case["tag"].append(partition["partition_id"])
        cases.append(case)
    return protocol, cases


CASE_ADAPTERS = {"robodojo": _robodojo_cases, "robocasa": _robocasa_cases,
                 "robocasa_sequential": _robocasa_sequential_cases}


def _config_value(config, path):
    """The JSON value of one dotted setting of the resolved Config. Read from the Config itself: ``to_dict``
    omits sections that equal their defaults (``agent``, ``robocasa``), whose values still apply."""
    value = config
    for part in path.split("."):
        value = getattr(value, part, _MISSING)
        if value is _MISSING:
            return None
    return value.to_dict() if hasattr(value, "to_dict") else json.loads(json.dumps(value))


def _require_config(config, required):
    """Exact values a group requires in the resolved configuration, by dotted path."""
    for path, expected in required.items():
        if _config_value(config, path) != expected:
            raise ValueError(f"Benchmark group requires {path}={expected!r}")


def _require_distinct(paths):
    """Case run and memory directories must be distinct and none may contain another (the queue refuses such a
    manifest at preflight; the generator refuses it before writing one)."""
    seen = set()
    for path in paths:
        if path in seen:
            raise ValueError("Case run and memory directories must be distinct and non-nested: " + str(path))
        seen.add(path)
    for path in paths:
        if any(parent in seen for parent in path.parents):
            raise ValueError("Case run and memory directories must be distinct and non-nested: " + str(path))


def build_manifest(group_id, run_root, *, pi05=None, max_parallel=None, config=None, partition=None,
                   memory_root=None, max_cases_per_gpu=None):
    config = config or queue_config({})
    pi05 = config.features.pi05 if pi05 is None else pi05
    max_parallel = (config.queue.max_parallel or QueueConfig().max_parallel) if max_parallel is None else max_parallel
    config = config.with_overrides({"features": {"pi05": pi05}, "queue": {"max_parallel": max_parallel}})
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", group_id):
        raise ValueError("Invalid benchmark group name")
    if type(max_parallel) is not int or max_parallel < 1:
        raise ValueError("max_parallel must be a positive integer")
    if max_cases_per_gpu is not None and (type(max_cases_per_gpu) is not int or max_cases_per_gpu < 1):
        raise ValueError("max_cases_per_gpu must be a positive integer")
    directory = ROOT / "benchmarks" / group_id
    definition = (directory / "group.json").read_bytes()
    group = json.loads(definition)
    if group["schema_version"] != 1 or group["group_id"] != group_id:
        raise ValueError("Benchmark group identity/schema mismatch")
    raw = (directory / "cases.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != group["cases_sha256"]:
        raise ValueError("Benchmark cases checksum mismatch")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    counts = Counter(row["task"] for row in rows)
    if (len(rows) != group["cases_per_method"] or len({r["case_id"] for r in rows}) != len(rows)
            or counts != Counter({task: group["episodes_per_task"] for task in group["tasks"]})):
        raise ValueError("Benchmark case coverage mismatch")
    adapter = group["auriga_adapter"]
    try:
        expand = CASE_ADAPTERS[adapter.get("case_adapter", "robodojo")]
    except KeyError:
        raise ValueError("Unsupported benchmark case adapter") from None
    _require_config(config, adapter.get("required_config", {}))
    isolation = adapter.get("grasp_memory_isolation")
    if isolation not in (None, MEMORY_ISOLATION):
        raise ValueError("Unsupported grasp_memory_isolation")
    if memory_root is not None and isolation is None:
        raise ValueError("memory_root requires a group that declares grasp_memory_isolation")
    # A compliant condition names no case in any directory the actor can see (its working directory, the run id).
    naming = OPAQUE_NAMING if compliance_profile(config) else None
    if naming is not None and isolation is None:
        raise ValueError("A compliant configuration requires a group that declares grasp_memory_isolation")
    run_root = Path(run_root).expanduser().resolve()
    rows, cases = expand(group_id, group, rows, counts, run_root, pi05=pi05, config=config, partition=partition)
    if group_id != OFFICIAL_GROUP and any((row.get("split"), row.get("seed", row.get("eval_seed"))) == OFFICIAL_CELL
                                          for row in rows):
        raise ValueError(f"The official protocol's cells (split {OFFICIAL_CELL[0]}, seed {OFFICIAL_CELL[1]}) belong to "
                         f"the {OFFICIAL_GROUP} group only")
    tokens = set()

    def token():
        while (value := new_case_token()) in tokens:
            pass
        tokens.add(value)
        return value
    if naming is not None:
        for case in cases:
            case["run_dir"] = str(run_root / token())
    if isolation is not None:
        memory_root = (run_root / "case-memories" if memory_root is None else Path(memory_root)).expanduser().resolve()
        for case, row in zip(cases, rows):
            case["grasp_memory_dir"] = str(memory_root / (token() if naming is not None else row["case_id"]))
            if Path(case["grasp_memory_dir"]).exists() or Path(case["grasp_memory_dir"]).is_symlink():
                raise ValueError("evaluation_memory_must_start_fresh: " + case["grasp_memory_dir"])
        _require_distinct([Path(case[key]) for case in cases for key in ("run_dir", "grasp_memory_dir")])
    if expand is not _robodojo_cases:
        # Reuse the runner's validation; no GPU or subprocess. A chained case is validated with its predecessor's
        # provisional artifact path, as the queue does before anything runs.
        plan = chain_plan(cases, None, chain_artifacts(config.backend.environment))
        provisional = provisional_inheritance(cases, plan)
        for index, case in enumerate(cases):
            command(case, 0, config=config, inherited=provisional.get(index))
    manifest = dict(benchmark_group=group_id, group_definition_sha256=hashlib.sha256(definition).hexdigest(),
                comparison_scope=adapter["comparison_scope"],
                method="auriga-pi05" if pi05 else "auriga", reference_protocol=group,
                protocol_cases=rows, max_parallel=max_parallel, cases=cases)
    if partition is not None:
        manifest["benchmark_partition"] = partition
    if isolation is not None:
        manifest["grasp_memory_isolation"] = isolation
    if naming is not None:
        manifest["case_naming"] = naming
    if max_cases_per_gpu is not None:
        manifest["max_cases_per_gpu"] = max_cases_per_gpu
    return configured_manifest(manifest, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Unified Auriga JSON configuration")
    parser.add_argument("--group", required=True, help="Group directory under benchmarks/, e.g. gpt-as-policy-10")
    parser.add_argument("--partition", type=Path, help="JSON task partition within the benchmark group")
    parser.add_argument("--run-root", type=Path, required=True, help="Root for new case run directories")
    parser.add_argument("--memory-root", type=Path,
                        help="Root for per-case fresh grasp-memory directories (default RUN_ROOT/case-memories); "
                             "only for groups that declare grasp_memory_isolation")
    parser.add_argument("--output", type=Path, required=True, help="New queue manifest JSON; never overwrites")
    parser.add_argument("--pi05", action=argparse.BooleanOptionalAction, default=None, help="Enable Auriga pi05 tool; not the author's mix controller")
    parser.add_argument("--max-parallel", type=int)
    parser.add_argument("--max-cases-per-gpu", type=int, help="Cap on live cases per GPU across this user's queues")
    args = parser.parse_args()
    manifest = build_manifest(args.group, args.run_root, pi05=args.pi05, max_parallel=args.max_parallel,
                              config=queue_config({}, args.config),
                              partition=json.loads(args.partition.read_text()) if args.partition else None,
                              memory_root=args.memory_root, max_cases_per_gpu=args.max_cases_per_gpu)
    output = args.output.expanduser().resolve()
    paths = [Path(case[key]) for case in manifest["cases"] for key in ("run_dir", "grasp_memory_dir") if key in case]
    if any(output == path or path in output.parents or output in path.parents for path in paths):
        parser.error("Manifest output and case run directories must be distinct and non-nested")
    with output.open("x") as stream:
        stream.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"{args.group}: {len(manifest['cases'])} cases -> {output} (offline; no experiments started)")


if __name__ == "__main__":
    main()
