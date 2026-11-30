"""Frozen comparison identities; none of this audit metadata is actor input."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys


CONDITIONS = {
    "auriga": {"name_zh": "Auriga 原生配置", "model": "gpt-6-astra", "reasoning_effort": "high",
               "model_response_limit": None, "episode_wall_limit_s": None},
    "pyrualean": {"name_zh": "PyRUA-Lean 公开配置", "model": "gpt-6.1-sol", "reasoning_effort": "high",
                  "model_response_limit": None, "episode_wall_limit_s": 1800},
    "agent2act": {"name_zh": "Agent2Act 公开配置", "model": "gpt-6-astra", "reasoning_effort": "high",
                  "model_response_limit": None, "episode_wall_limit_s": None},
}
TASKS = (
    ("instruction", "g2op_if_pick_block_color"),
    ("instruction", "g2op_if_pick_block_number"),
    ("instruction", "g2op_if_straighten_object"),
    ("spatial", "g2op_spatial_place_object_relative_position"),
    ("manip", "g2op_manip_place_block_into_box"),
    ("manip", "g2op_manip_pour_workpiece"),
    ("robust", "g2op_robust_camposgen_pick_block_color"),
    ("robust", "g2op_robust_camqualgen_pick_block_color"),
)
PACKAGE = Path("source/geniesim_benchmark/src/geniesim_benchmark")
IDENTITY_FIELDS = ("task", "task_name", "sub_task_name", "layout_id", "instruction_index", "task_file_index", "seed")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def auriga_control_files(case: dict) -> dict[str, Path]:
    """Resolve actual robot control inputs from the frozen policy configuration."""
    from auriga.core.config import Config
    config = Config.from_dict(case["policy"]["config_snapshot"])
    binding = config.robocoliseum.control_binding
    if not binding:
        raise ValueError("auriga_control_binding_required")
    # One resolver with the backend (robocoliseum.embodiment_profile): the pins equal the loaded files.
    from auriga.robot.backends.robocoliseum.embodiments import control_files
    paths = control_files(config.robocoliseum, case["native"]["root"])
    if any(not path.is_absolute() for path in paths.values()):
        raise ValueError("auriga_control_files_require_absolute_paths")
    return paths


def validate_auriga_control_bindings(case: dict) -> None:
    """Launch validation only: all external control bytes must have matching pins."""
    pins = case.get("deployment_files", {})
    if not isinstance(pins, dict):
        raise ValueError("deployment_file_bindings_require_object")
    for name, path in auriga_control_files(case).items():
        if path.is_symlink() or not path.is_file():
            raise ValueError("auriga_control_file_missing_or_symlink: " + name)
        expected = pins.get(str(path))
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("auriga_control_file_pin_required: " + name)
        if sha256(path) != expected:
            raise ValueError("auriga_control_file_changed: " + name)


def identity(case: dict) -> dict:
    return {key: case[key] for key in IDENTITY_FIELDS}


def _yaml_field(text: str, name: str) -> str:
    """Read the pinned presets' bare scalar benchmark keys, rejecting ambiguity."""
    matches = re.findall(r"^  " + re.escape(name) + r":\s*([A-Za-z0-9_]+)\s*$", text, re.M)
    if len(matches) != 1:
        raise ValueError(f"native_preset_requires_one_{name}")
    return matches[0]


def read_native_case(root: str | Path, task: str, track: str, *, layout_id: int = 0,
                     instruction_index: int = 0, task_file_index: int = 0) -> dict:
    """Resolve one layout's instruction entry the way the native LLMTask loads it."""
    if task_file_index != 0:
        raise ValueError("only_original_task_file_zero_supported")
    root = Path(root).resolve()
    preset = root / PACKAGE / "config" / (task + ".yaml")
    text = preset.read_text()
    task_name = _yaml_field(text, "task_name")
    sub_task = _yaml_field(text, "sub_task_name")
    # Command-line/preset perturbation switches would change native text outside these pinned files.
    if re.search(r"^\s*language_perturbation(_config)?\s*:", text, re.M):
        raise ValueError("native_preset_language_perturbation_unsupported")
    instruction_file = root / PACKAGE / "benchmark/config/llm_task" / sub_task / str(layout_id) / "instructions.json"
    if not instruction_file.is_file():
        raise ValueError("native_layout_instructions_missing")
    payload = json.loads(instruction_file.read_text())
    entries = payload.get("instructions")
    if (not isinstance(entries, list) or not 0 <= instruction_index < len(entries)
            or not isinstance(entries[instruction_index], dict)):
        raise ValueError("native_instruction_index_missing")
    instruction = entries[instruction_index].get("instruction")
    evaluator = root / PACKAGE / "benchmark/config/eval_tasks" / (task_name + ".json")
    if not evaluator.is_file():
        raise ValueError("native_task_definition_missing")
    evaluation_config = json.loads(evaluator.read_text())
    evaluation_task_name = evaluation_config.get("task")
    if not isinstance(evaluation_task_name, str) or not evaluation_task_name:
        raise ValueError("native_evaluation_task_name_missing")
    pinned = [preset, instruction_file, evaluator]
    perturbed = bool(evaluation_config.get("generalization", {}).get("instruction", {}).get("enable", False))
    if perturbed:
        # Mirrors LLMTask._apply_language_perturbation with the default overlay file.
        overlay_file = root / PACKAGE / "benchmark/config/instruction_perturbation.json"
        if not overlay_file.is_file():
            raise ValueError("native_instruction_perturbation_missing")
        pinned.append(overlay_file)
        overlay = json.loads(overlay_file.read_text()).get(sub_task, {}).get(str(layout_id))
        if overlay and len(overlay) == len(entries):
            if any(not isinstance(row, dict) or "instruction" not in row for row in overlay):
                raise ValueError("native_instruction_perturbation_invalid")
            instruction = overlay[instruction_index]["instruction"]
        # Native keeps canonical text when the overlay is absent or its length differs.
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("native_instruction_index_empty")
    current = {"task": task, "track": track, "task_name": task_name, "sub_task_name": sub_task,
               "layout_id": layout_id, "instruction_index": instruction_index, "task_file_index": task_file_index,
               "seed": 1, "instruction": instruction, "instruction_id": entries[instruction_index].get("id"),
               "evaluation_task_name": evaluation_task_name,
               "native_robot_config": evaluation_config.get("robot", {}).get("robot_cfg"),
               "native_files": {str(path.relative_to(root)): sha256(path) for path in pinned}}
    if perturbed:
        current["language_perturbation"] = True
    return current


def validate_case(case: dict, *, check_paths: bool = True) -> dict:
    if not isinstance(case, dict) or case.get("version") != 1:
        raise ValueError("robocoliseum_case_version")
    required = {"version", "case_id", "condition", "task", "track", "task_name", "sub_task_name",
                "layout_id", "instruction_index", "task_file_index", "seed", "instruction", "run_dir",
                "cwd", "native", "policy", "budgets", "sources", "evaluation_task_name", "native_files"}
    if required - case.keys():
        raise ValueError("robocoliseum_case_missing_fields: " + ",".join(sorted(required - case.keys())))
    if case["condition"] not in CONDITIONS:
        raise ValueError("unknown_robocoliseum_condition")
    if case["budgets"] != CONDITIONS[case["condition"]]:
        raise ValueError("case_changes_frozen_method_configuration")
    for key in ("case_id", "task", "task_name", "sub_task_name"):
        if not isinstance(case[key], str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", case[key]):
            raise ValueError("invalid_case_" + key)
    if not isinstance(case["instruction"], str) or not case["instruction"].strip():
        raise ValueError("invalid_case_instruction")
    for key in ("layout_id", "seed", "instruction_index", "task_file_index"):
        if type(case[key]) is not int or case[key] < 0:
            raise ValueError("invalid_case_" + key)
    # The native selector creates its environment from task file zero only.
    if case["task_file_index"] != 0:
        raise ValueError("only_original_task_file_zero_supported")
    if "language_perturbation" in case and case["language_perturbation"] is not True:
        raise ValueError("invalid_case_language_perturbation")
    for key in ("run_dir", "cwd"):
        if not isinstance(case[key], str) or not Path(case[key]).is_absolute():
            raise ValueError("absolute_path_required: " + key)
    if not isinstance(case["sources"], dict) or not case["sources"]:
        raise ValueError("frozen_source_bindings_required")
    native, policy = case["native"], case["policy"]
    for section, fields in ((native, ("root", "python", "assets_root")), (policy, ("root", "python"))):
        if not isinstance(section, dict):
            raise ValueError("invalid_case_process_configuration")
        for key in fields:
            if not isinstance(section.get(key), str) or not Path(section[key]).is_absolute():
                raise ValueError("absolute_process_path_required: " + key)
            if check_paths and not Path(section[key]).exists():
                raise ValueError("missing_process_path: " + section[key])
    if native.get("pause_physics_during_inference") is not True:
        raise ValueError("comparison_requires_explicit_inference_pause")
    idle = native.get("idle_kit_during_inference", 0)
    if type(idle) is not int or idle != 0:
        raise ValueError("inference_render_scheduler_requires_idle_kit_disabled")
    port = policy.get("port")
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("invalid_policy_port")
    if policy.get("host", "127.0.0.1") != "127.0.0.1":
        raise ValueError("case_policy_must_use_loopback")
    if case["condition"] == "auriga":
        command = policy.get("command")
        if not isinstance(command, list) or not command or any(not isinstance(x, str) or not x for x in command):
            raise ValueError("auriga_policy_requires_structured_command")
        if (not isinstance(policy.get("config_snapshot"), dict)
                or not isinstance(policy.get("config_sha256"), str)
                or not isinstance(policy.get("config"), str) or not Path(policy["config"]).is_absolute()):
            raise ValueError("auriga_policy_requires_frozen_config_snapshot")
        if check_paths and sha256(Path(policy["config"])) != policy["config_sha256"]:
            raise ValueError("auriga_policy_config_template_changed")
        if check_paths:
            validate_auriga_control_bindings(case)
    route = policy.get("model_route")
    if route not in (None, "environment") or (route is not None and case["condition"] != "auriga"):
        raise ValueError("invalid_policy_model_route")
    for name in ("endpoint_env", "api_key_env"):
        if ((case["condition"] != "auriga" or route == "environment")
                and not re.fullmatch(r"[A-Z][A-Z0-9_]*", policy.get(name, ""))):
            raise ValueError("invalid_policy_" + name)
    if check_paths:
        current = read_native_case(native["root"], case["task"], case["track"], layout_id=case["layout_id"],
                                   instruction_index=case["instruction_index"], task_file_index=case["task_file_index"])
        for key in (*IDENTITY_FIELDS, "instruction", "native_files", "evaluation_task_name", "language_perturbation"):
            if key == "seed":
                continue
            if current.get(key) != case.get(key):
                raise ValueError("native_case_source_mismatch: " + key)
        if case.get('native_robot_config') is not None and case['native_robot_config'] != current['native_robot_config']:
            raise ValueError('native_robot_configuration_mismatch')
    return deepcopy(case)


def load_case(path: str | Path, *, check_paths: bool = True) -> dict:
    return validate_case(json.loads(Path(path).read_text()), check_paths=check_paths)


def queue_command(case: dict, gpu: int) -> list[str]:
    """Validate queue/case binding without starting services or creating run files."""
    path = Path(case["robocoliseum_case"])
    if not path.is_absolute():
        raise ValueError("robocoliseum_case_must_be_absolute")
    frozen = load_case(path)
    for key in ("cwd", "run_dir", "task", "seed", "layout_id"):
        if case.get(key) != frozen[key]:
            raise ValueError("queue_case_identity_mismatch: " + key)
    if case.get("experiment_condition") != frozen["condition"]:
        raise ValueError("queue_case_condition_mismatch")
    if Path(frozen["run_dir"]).exists() or Path(frozen["run_dir"]).is_symlink():
        raise ValueError("robocoliseum_requires_fresh_run_directory")
    return [sys.executable, "-u", "-m", "auriga.apps.robocoliseum", "--case", str(path), "--gpu", str(gpu)]
