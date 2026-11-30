"""Derive cases.csv and partition-*.json of robocasa365-target50-dev from the released v1 protocol, offline.

Input: ``benchmarks/target50-2500.json`` of StellarEdge-AI/Auriga-Robocasa at e3313d6 (sha256 pinned below).
Every released cell (task, split, seed, layout_id) becomes one row in the released order; nothing is filtered by
outcome. Refuses to overwrite existing files, so a re-derivation goes to a fresh directory and is compared bytewise.

usage: python benchmarks/robocasa365-target50-dev/derive_cases.py SOURCE.json OUTPUT_DIRECTORY
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

SOURCE_SHA256 = "a741a49b22ab834989226ffb06d384cf818dfe40efe2f686163663dfff24ea62"
GROUP_ID = "robocasa365-target50-dev"
CATEGORIES = ("atomic", "composite_seen", "composite_unseen")
# Development weak subset: the 11 composite tasks with at most 2/5 successes of the v1 release condition on seeds 1-5
# (12/55 in total).
WEAK = ("PackIdenticalLunches", "StoreLeftoversInBowl", "SteamInMicrowave", "StirVegetables", "MakeIceLemonade",
        "SeparateFreezerRack", "GarnishPancake", "CategorizeCondiments", "HeatKebabSandwich", "WaffleReheat",
        "WashFruitColander")


def derive(source):
    raw = Path(source).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("source protocol sha256 mismatch")
    protocol = json.loads(raw)
    if protocol.get("split") != "target" or len(protocol.get("cases", ())) != 2500:
        raise ValueError("expected the 2500-cell target-split protocol")
    categories, rows = {}, []
    for case in protocol["cases"]:
        if set(case) != {"task", "seed", "category", "layout_id"} or case["category"] not in CATEGORIES:
            raise ValueError("unexpected source case shape")
        if categories.setdefault(case["task"], case["category"]) != case["category"]:
            raise ValueError("task changes category: " + case["task"])
        case_id = f"{case['task']}__target__g{case['seed']}__l{case['layout_id']}"
        rows.append(dict(case_id=case_id, task=case["task"], category=case["category"], split="target",
                         seed=case["seed"], layout_id=case["layout_id"]))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    tasks = sorted(categories)
    by_category = {name: [task for task in tasks if categories[task] == name] for name in CATEGORIES}
    composite = by_category["composite_seen"] + by_category["composite_unseen"]
    if [len(by_category[name]) for name in CATEGORIES] != [18, 16, 16] or not set(WEAK) <= set(composite):
        raise ValueError("unexpected task categories")
    weak = sorted(WEAK)
    partitions = {
        "t340": [dict(tasks=by_category["atomic"], seeds=list(range(1, 11))), dict(tasks=sorted(composite), seeds=list(range(1, 6)))],
        "t50-s2": [dict(tasks=tasks, seeds=[2])],
        "s50": [dict(tasks=tasks, seeds=[1])],
        "s150": [dict(tasks=tasks, seeds=[1, 2, 3])],
        "w55": [dict(tasks=weak, seeds=list(range(1, 6)))],
        "w33": [dict(tasks=weak, seeds=[1, 2, 3])],
    }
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
