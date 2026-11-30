"""Freeze a 24-case comparison from existing isolated deployment bindings.

This command writes manifests and atomically updates the one archive registry.
It never starts a policy, simulation, queue, or model request.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

from auriga.apps.evaluation.provenance import bind_sources

from .native import utc_now, write_json
from .protocol import CONDITIONS, TASKS, auriga_control_files, identity, validate_case


def snapshot_source(root: str | Path) -> tuple[dict, bytes]:
    root = Path(root).resolve()
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    patch = subprocess.check_output(["git", "-C", str(root), "diff", "HEAD", "--binary"])
    untracked = subprocess.check_output(["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "-z"])
    files = {}
    for item in untracked.split(b"\0"):
        if not item:
            continue
        name = item.decode()
        path = root / name
        if path.suffix in (".py", ".json", ".toml", ".yaml", ".yml", ".urdf", ".sh"):
            if path.is_symlink():
                raise ValueError("untracked_source_symlink_requires_explicit_snapshot")
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"root": str(root), "revision": revision, "patch_sha256": hashlib.sha256(patch).hexdigest(),
            "files": files}, patch


def case_key(condition: str, task: str) -> str:
    return f"{condition}-{task}-l0-i0-s1"


def build_cases(protocol: dict, bindings: list[dict], output: Path) -> tuple[list[dict], dict[str, bytes]]:
    """Bindings name actual existing worktrees/interpreters; nothing is guessed."""
    expected = {(condition, task) for condition in CONDITIONS for _, task in TASKS}
    if (not isinstance(bindings, list) or len(bindings) != len(expected)
            or {(row.get("condition"), row.get("task")) for row in bindings} != expected):
        raise ValueError("comparison_requires_exactly_three_conditions_times_eight_cases")
    templates = {row["task"]: row for row in protocol["cases"]}
    cases, patches = [], {}
    native_roots, cwd_roots, ports = set(), set(), set()
    for binding in bindings:
        condition, task = binding["condition"], binding["task"]
        identifier = case_key(condition, task)
        template = templates[task]
        case = {"version": 1, **deepcopy(template), "case_id": identifier, "condition": condition,
                "variant": "standard",
                "cwd": binding["cwd"], "native": deepcopy(binding["native"]),
                "policy": deepcopy(binding["policy"]), "run_dir": str(output / "runs" / identifier),
                "budgets": deepcopy(CONDITIONS[condition]), "sources": {},
                "deployment_files": deepcopy(binding.get("deployment_files", {}))}
        if not isinstance(case["deployment_files"], dict):
            raise ValueError("deployment_file_bindings_require_object")
        case["native"].setdefault("idle_kit_during_inference", 0)
        if condition == "auriga":
            from auriga.core.config import Config
            template_path = Path(case["policy"]["config"])
            if not template_path.is_absolute():
                raise ValueError("auriga_config_template_must_be_absolute")
            template_data = template_path.read_bytes()
            case["policy"]["config_snapshot"] = Config.from_dict(json.loads(template_data), base=template_path.parent).to_dict()
            case["policy"]["config_sha256"] = hashlib.sha256(template_data).hexdigest()
            for name, path in auriga_control_files(case).items():
                if path.is_symlink() or not path.is_file():
                    raise ValueError("auriga_control_file_missing_or_symlink: " + name)
                checksum = hashlib.sha256(path.read_bytes()).hexdigest()
                if str(path) in case["deployment_files"] and case["deployment_files"][str(path)] != checksum:
                    raise ValueError("auriga_control_file_changed: " + name)
                case["deployment_files"][str(path)] = checksum
        roots = {"auriga": binding["cwd"], "genie": binding["native"]["root"],
                 "policy": binding["policy"].get("source_root", binding["policy"]["root"])}
        for name, root in roots.items():
            snapshot, patch = snapshot_source(root)
            case["sources"][name] = snapshot
            patches[f"{identifier}-{name}.patch"] = patch
        if case["sources"]["genie"]["revision"] != protocol["native_revision"]:
            raise ValueError("comparison_native_revision_differs_from_frozen_protocol")
        validate_case(case)
        for seen, value in ((native_roots, case["native"]["root"]), (cwd_roots, case["cwd"]),
                            (ports, case["policy"]["port"])):
            if value in seen:
                raise ValueError("comparison_requires_independent_worktrees_and_ports")
            seen.add(value)
        cases.append(case)
    # Interleave methods per scene; start order does not select scores.
    order = {task: index for index, (_, task) in enumerate(TASKS)}
    cases.sort(key=lambda row: (order[row["task"]], tuple(CONDITIONS).index(row["condition"])))
    return cases, patches


def prepare(protocol_file: Path, bindings_file: Path, output: Path, registry_file: Path) -> dict:
    output, registry_file = output.resolve(), registry_file.resolve()
    archive_root = registry_file.parent.parent
    if registry_file != archive_root / "service/experiment-groups.json":
        raise ValueError("use_archive_root_service_experiment_groups_registry")
    if not output.is_relative_to(archive_root) or output.exists():
        raise ValueError("preparation_requires_new_directory_inside_archive")
    protocol = json.loads(protocol_file.read_text())
    bindings = json.loads(bindings_file.read_text())
    cases, patches = build_cases(protocol, bindings, output)
    # Require an existing, consciously initialized archive registry.
    registry = json.loads(registry_file.read_text())
    if not isinstance(registry.get("groups"), list):
        raise ValueError("invalid_experiment_registry")
    output.mkdir(parents=True, exist_ok=False)
    (output / "cases").mkdir()
    (output / "source-patches").mkdir()
    for name, data in patches.items():
        (output / "source-patches" / name).write_bytes(data)
    queue_cases = []
    for case in cases:
        case_file = output / "cases" / (case["case_id"] + ".json")
        write_json(case_file, case)
        queue_cases.append({key: case[key] for key in ("cwd", "run_dir", "task", "seed", "layout_id")}
            | {"title": CONDITIONS[case["condition"]]["name_zh"] + " · " + case["task"],
               "variant": case["variant"],
               "tag": ["robocoliseum", "small-comparison-v1", case["condition"]],
               "experiment_condition": case["condition"], "robocoliseum_case": str(case_file)})
    manifest = {"version": 1, "prepared_at": utc_now(), "max_parallel": 4, "max_cases_per_gpu": 1,
        "eligible_gpu_indices": [4, 5, 6, 7], "memory_per_case_mib": 12288, "gpu_headroom_mib": 1024,
        "oom_retry": {"max_retries": 0}, "cases": queue_cases,
        "protocol_cases": [{**identity(case), "case_id": case["case_id"], "variant": case["variant"],
                            "eval_seed": case["seed"], "experiment_condition": case["condition"]} for case in cases],
        "conditions": deepcopy(CONDITIONS), "pause_physics_during_inference": True,
        "source_bindings": bind_sources(queue_cases)}
    write_json(output / "manifest.json", manifest)
    relative_manifest = str((output / "manifest.json").relative_to(archive_root))
    new_groups = []
    for name, settings in CONDITIONS.items():
        baseline = {"manifest": relative_manifest, "condition": "agent2act"} if name == "auriga" else None
        new_groups.append({"manifest": relative_manifest, "condition": name, "name_zh": settings["name_zh"],
            "purpose": "在相同八个官方场景上比较三框架各自公开配置的闭环效果与成本。",
            "series": "robocoliseum-framework-comparison", "series_name_zh": "RoboColiseum框架对比",
            "iteration": 1, "role": "candidate" if name == "auriga" else "baseline",
            "experiment_nature": ["小规模复现", "系统比较"], "parent": None, "baseline": baseline,
            "recovery_of": None, "relation_status": {"parent": "not_applicable", "baseline": "confirmed" if baseline else "not_applicable"},
            "baseline_reason": "Agent2Act使用相同Astra high；PyRUA-Lean保留公开Sol high及1800秒原生预算，属于完整系统参考，非单因素比较。",
            "source": {"revision": next(case["sources"]["auriga"]["revision"] for case in cases if case["condition"] == name)},
            "evidence": [relative_manifest],
            "note": "尚未执行；三者统一推理暂停物理，保留各自控制/提示/模型配置。未评分case留在固定分母。"})
    # Serialize registry owners and reread after taking the lock.
    with registry_file.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        registry = json.loads(registry_file.read_text())
        keys = {(row.get("manifest"), row.get("condition")) for row in registry["groups"]}
        if any((row["manifest"], row["condition"]) in keys for row in new_groups):
            raise ValueError("experiment_group_already_registered")
        registry["groups"].extend(new_groups)
        write_json(registry_file, registry)
    return {"manifest": str(output / "manifest.json"), "registry": str(registry_file),
            "case_count": len(cases), "launched": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--bindings", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--registry", required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.protocol, args.bindings, args.output, args.registry), ensure_ascii=False))


if __name__ == "__main__":
    main()
