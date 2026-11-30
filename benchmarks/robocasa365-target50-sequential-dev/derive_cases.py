"""Derive cases.csv and partition-*.json of robocasa365-target50-sequential-dev, offline.

Input: ``benchmarks/robocasa365-target50-dev/cases.csv`` of this repository (sha256 pinned below), read only for the
Target50 task list and each task's category. Every task gets three trials of the official sequential protocol on the
development split target with the development seed 11 (never the official cells, split pretrain with seed 7), in
task-major order; nothing is filtered by outcome. ``partition-p4x3.json`` is the live protocol smoke: four tasks (a
fridge door and three sink tasks, whose counters exercise the geom order the protocol depends on) x trials 0..2.
Refuses to overwrite existing files, so a re-derivation goes to a fresh directory and is compared bytewise.

usage: python benchmarks/robocasa365-target50-sequential-dev/derive_cases.py SOURCE_CASES.csv OUTPUT_DIRECTORY
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

SOURCE_SHA256 = "f4462655537cf1ac0235e59eb2c9fb2321e9056548d71ccee4b5750952ee54f0"
GROUP_ID = "robocasa365-target50-sequential-dev"
SPLIT, SEED, TRIALS = "target", 11, 3
CATEGORIES = ("atomic", "composite_seen", "composite_unseen")
SMOKE_TASKS = ("CloseFridge", "PreSoakPan", "RinseSinkBasin", "TurnOnSinkFaucet")


def task_categories(source):
    raw = Path(source).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("source cases sha256 mismatch")
    categories = {}
    for row in csv.DictReader(io.StringIO(raw.decode())):
        if categories.setdefault(row["task"], row["category"]) != row["category"]:
            raise ValueError("task changes category: " + row["task"])
    if [sum(value == name for value in categories.values()) for name in CATEGORIES] != [18, 16, 16]:
        raise ValueError("unexpected task categories")
    return categories


def derive(source):
    categories = task_categories(source)
    tasks = sorted(categories)
    if not set(SMOKE_TASKS) <= set(tasks):
        raise ValueError("smoke tasks outside Target50")
    rows = [dict(case_id=f"{task}__{SPLIT}__s{SEED}__t{trial}", task=task, category=categories[task], split=SPLIT,
                 seed=SEED, trial=trial) for task in tasks for trial in range(TRIALS)]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    partitions = {"p4x3": [dict(tasks=list(SMOKE_TASKS), trials=list(range(TRIALS)))]}
    files = {"cases.csv": stream.getvalue().encode()}
    for name, blocks in partitions.items():
        document = dict(group_id=GROUP_ID, partition_id=name, blocks=blocks)
        files[f"partition-{name}.json"] = (json.dumps(document, indent=2) + "\n").encode()
    return files, tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    files, tasks = derive(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        with (args.output / name).open("xb") as stream:
            stream.write(content)
    print(json.dumps({"cases_sha256": hashlib.sha256(files["cases.csv"]).hexdigest(), "tasks": tasks}))


if __name__ == "__main__":
    main()
