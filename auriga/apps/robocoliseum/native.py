"""Launch the unchanged native application with an explicit first-case selector.

The upstream CLI selects layouts but traverses all instructions. This adapter
selects the case's original instruction entry and stops *after* its official cache write.
It does not replace observations, controls, task checkers, or scoring functions.
Only the benchmark module is wrapped, after Isaac initializes its dependencies.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.abc
import importlib.machinery
import inspect
import json
import os
from pathlib import Path
import runpy
import sys
import threading

# Direct file execution works in the simulator interpreter without installing Auriga.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from auriga.apps.robocoliseum.protocol import PACKAGE, identity, load_case


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def native_utc(value) -> str | None:
    """Only normalize explicit offset-bearing native timestamps, never infer time."""
    if not isinstance(value, str):
        return None
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return timestamp.astimezone(timezone.utc).isoformat() if timestamp.tzinfo is not None else None


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _container_id(case: dict, run_dir: Path):
    try:
        owner = json.loads((run_dir / "private/native-container/identity.json").read_text())
        if owner.get("case_id") == case["case_id"] and owner.get("condition") == case["condition"]:
            return owner.get("container_id")
    except (OSError, ValueError):
        pass
    return None


def validate_inference_scheduler_environment(case: dict, environ) -> dict:
    """The paused-frame capture requires the existing render owner to keep running."""
    configured = case["native"].get("idle_kit_during_inference", 0)
    actual = environ.get("GENIESIM_IDLE_KIT_DURING_INFERENCE")
    if type(configured) is not int or configured != 0 or actual not in (None, "0"):
        raise ValueError("native_render_scheduler_incompatible_with_idle_kit_during_inference")
    return {"pause_physics_during_inference": True, "idle_kit_during_inference": 0,
            "GENIESIM_IDLE_KIT_DURING_INFERENCE": "0", "inherited_value": actual}


def install_close_audit(module, case: dict, run_dir: Path) -> None:
    """Observe the real SimulationApp.close call without changing its behavior."""
    original = module.SimulationApp.close
    recorded = set()

    def publish(value):
        # Losing audit delivery must never prevent the native owner from closing.
        try:
            write_json(run_dir / "native-close.json", value)
        except (OSError, TypeError, ValueError):
            pass

    def close(application, *args, **kwargs):
        owner = id(application)
        if owner in recorded:
            return original(application, *args, **kwargs)
        recorded.add(owner)
        try:
            arguments = inspect.signature(original).bind(application, *args, **kwargs)
            arguments.apply_defaults()
            skip_cleanup = arguments.arguments.get("skip_cleanup")
        except (TypeError, ValueError):
            skip_cleanup = None
        receipt = {"version": 2, "case_id": case["case_id"], "condition": case["condition"],
                   "container_id": _container_id(case, run_dir),
                   "identity": identity(case), "source": "SimulationApp.close", "started_at": utc_now(),
                   "status": "closing", "close_called": True, "close_returned": False,
                   "native_close_acknowledged": None,
                   "graceful_cleanup_requested": skip_cleanup is False if type(skip_cleanup) is bool else None,
                   "skip_cleanup": skip_cleanup if type(skip_cleanup) is bool else None,
                   "framework_release_called": False}
        publish(receipt)
        kit_app = getattr(application, "_app", None)
        closing_thread = threading.get_ident()

        class ReleaseObserver:
            """Forward the native IApp unchanged; pybind methods need not be writable."""
            def __getattr__(self, name):
                return getattr(kit_app, name)

            def shutdown_and_release_framework(self, *release_args, **release_kwargs):
                if threading.get_ident() == closing_thread:
                    receipt.update(status="framework_shutdown_requested", completion_kind="sdk_framework_release",
                        framework_release_called=True, framework_release_thread_matches=True,
                        framework_release_requested_at=utc_now())
                    publish(receipt)
                return kit_app.shutdown_and_release_framework(*release_args, **release_kwargs)

        observer = None
        if callable(getattr(kit_app, "shutdown_and_release_framework", None)):
            observer = ReleaseObserver()
            application._app = observer
        try:
            result = original(application, *args, **kwargs)
        except BaseException as exc:
            receipt.update(status="interrupted" if isinstance(exc, (SystemExit, KeyboardInterrupt)) else "failed",
                           error_type=type(exc).__name__, finished_at=utc_now(),
                           native_close_acknowledged=None if isinstance(exc, (SystemExit, KeyboardInterrupt)) else False)
            publish(receipt)
            raise
        finally:
            # Preserve any state change made by the SDK itself.
            if observer is not None and getattr(application, "_app", None) is observer:
                application._app = kit_app
        receipt.update(status="cleanup_skipped" if skip_cleanup is True else "closed", close_returned=True,
                       native_close_acknowledged=None if skip_cleanup is True else True, finished_at=utc_now())
        publish(receipt)
        return result

    module.SimulationApp.close = close


def install_selector(module, case: dict, run_dir: Path) -> None:
    """Narrow native hooks; also exercised against an injected CPU fake benchmark."""
    cls = module.TaskBenchmark
    original_create, original_evaluate, original_cache = cls.create_env, cls.evaluate_episode, cls._cache_episode_result
    state = {"created": False, "started": None, "cached": False}

    def create(owner, episode_file, instance_id):
        if state["created"] or instance_id != case["layout_id"]:
            raise ValueError("native_selector_unexpected_layout_or_second_environment")
        files = sorted(Path(episode_file).parent.glob("*.json"))
        if not files or Path(episode_file).resolve() != files[0].resolve():
            raise ValueError("native_selector_not_original_task_file_zero")
        if case.get('native_robot_config') is not None:
            actual = owner.task_config.get('robot', {}).get('robot_cfg')
            if actual != case['native_robot_config']:
                raise ValueError('native_selector_robot_configuration_mismatch')
        task_config = getattr(owner, "task_config", {})
        if (bool(task_config.get("language_perturbation")) != bool(case.get("language_perturbation"))
                or task_config.get("language_perturbation_config")):
            raise ValueError("native_selector_language_perturbation_mismatch")
        original_create(owner, episode_file, instance_id)
        entries, index = owner.env.task.instructions, case["instruction_index"]
        if (not isinstance(entries, list) or not 0 <= index < len(entries) or not isinstance(entries[index], dict)
                or entries[index].get("instruction") != case["instruction"]):
            raise ValueError("native_selector_instruction_mismatch")
        if (owner.args.seed != case["seed"] or owner.args.sub_task_name != case["sub_task_name"]
                or owner.args.task_name != case["task_name"]
                or owner.args.num_episode != 1
                or owner.args.pause_physics_during_inference is not True):
            raise ValueError("native_selector_effective_arguments_mismatch")
        if index == 0:
            owner.env.task.instructions = entries[:1]
        else:
            # Native picks the instruction text, its segments and the scoring problem
            # (problem<k+1>) by current_episode_id % len(instructions), so the full list
            # is kept and the only episode run is offset to the selected entry.
            set_task = owner.env.task.set_task
            owner.env.task.set_task = lambda episode_id: set_task(episode_id + index)
        state["created"] = True
        selection = {
            "version": 1, "identity": identity(case), "instruction": case["instruction"],
            "original_instruction_count": len(entries), "selected_instruction_index": index,
            "selected_task_file": str(Path(episode_file).resolve()),
            "task_file_count": len(files),
            "selection": ("original_instruction_zero_then_stop_after_first_result" if index == 0
                          else f"original_instruction_{index}_by_episode_offset_then_stop_after_first_result"),
            "pause_physics_during_inference": True}
        if case.get("language_perturbation"):
            selection["language_perturbation"] = True
        write_json(run_dir / "native-selection.json", selection)

    def evaluate(owner, robot_cfg, evaluation, *args, **kwargs):
        if not state["created"] or state["started"] is not None:
            raise ValueError("native_selector_multiple_episodes")
        task = owner.env.task
        if (evaluation.task_instruction != case["instruction"]
                or owner.env.init_task_config["scene"]["scene_instance_id"] != case["layout_id"]
                or getattr(task, "current_episode_id", 0) % len(task.instructions) != case["instruction_index"]):
            raise ValueError("native_selector_actual_episode_mismatch")
        state["started"] = utc_now()
        write_json(run_dir / "native-started.json", {
            "event": "run.started", "case_id": case["case_id"], "condition": case["condition"],
            "identity": identity(case), "task_uid": evaluation.task_uid, "started_at": state["started"]})
        return original_evaluate(owner, robot_cfg, evaluation, *args, **kwargs)

    def cache(owner, evaluation, env, error=None):
        if state["cached"]:
            raise ValueError("native_selector_multiple_results")
        original_cache(owner, evaluation, env, error)
        state["cached"] = True
        write_json(run_dir / "native-result-binding.json", {
            "version": 1, "case_id": case["case_id"], "condition": case["condition"],
            "identity": identity(case), "instruction": evaluation.task_instruction,
            "task_uid": evaluation.task_uid, "result_file": str(Path(owner.evaluate_summary.file_path).resolve()),
            "started_at": state["started"], "finished_at": native_utc(getattr(evaluation, "end_time", None)),
            "finished_at_source": "official_evaluation.end_time", "finalized_at": utc_now(), "finalized": True})
        # Selection is complete only after the official writer finalized this episode.
        owner.request_shutdown("selected_case_cached")

    cls.create_env, cls.evaluate_episode, cls._cache_episode_result = create, evaluate, cache


class _SelectorLoader(importlib.abc.Loader):
    def __init__(self, loader, case, run_dir):
        self.loader, self.case, self.run_dir = loader, case, run_dir

    def create_module(self, spec):
        method = getattr(self.loader, "create_module", None)
        return method(spec) if method else None

    def exec_module(self, module):
        self.loader.exec_module(module)
        if module.__name__ == "geniesim_benchmark.app.workflow.app_launcher":
            install_close_audit(module, self.case, self.run_dir)
        elif module.__name__ == "geniesim_benchmark.app.controllers.api_core":
            from auriga.apps.robocoliseum.native_diagnostics import install_api_diagnostics
            install_api_diagnostics(module, self.run_dir / "private/native-diagnostics.jsonl")
        else:
            install_selector(module, self.case, self.run_dir)


class _SelectorFinder(importlib.abc.MetaPathFinder):
    def __init__(self, case, run_dir):
        self.case, self.run_dir = case, run_dir

    def find_spec(self, fullname, path=None, target=None):
        allowed = {"geniesim_benchmark.benchmark.task_benchmark", "geniesim_benchmark.app.workflow.app_launcher"}
        if self.case.get("native_validation"):
            allowed.add("geniesim_benchmark.app.controllers.api_core")
        if fullname not in allowed:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            raise ImportError("native_task_benchmark_unavailable")
        spec.loader = _SelectorLoader(spec.loader, self.case, self.run_dir)
        return spec


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--endpoint", required=True)
    args = parser.parse_args(argv)
    case = load_case(args.case, check_paths=False)
    root, run_dir = Path(case["native"]["root"]), Path(case["run_dir"])
    scheduler = validate_inference_scheduler_environment(case, os.environ)
    # Reject incompatible inherited choices rather than silently replacing them.
    os.environ["GENIESIM_IDLE_KIT_DURING_INFERENCE"] = "0"
    write_json(run_dir / "native-scheduler-config.json", scheduler)
    sys.path.insert(0, str(root / "source/geniesim_benchmark/src"))
    os.environ["SIM_REPO_ROOT"] = str(root)
    os.environ["SIM_ASSETS"] = case["native"]["assets_root"]
    os.environ["GENIESIM_ASSETS_PATH"] = case["native"]["assets_root"]
    app = root / PACKAGE / "app/app.py"
    sys.argv = [str(app), "--config", str(root / PACKAGE / "config" / (case["task"] + ".yaml")),
        "--app.headless", "true", "--benchmark.model_arc", "corobot",
        "--benchmark.infer_host", args.endpoint, "--benchmark.instance_ids", str(case["layout_id"]),
        "--benchmark.seed", str(case["seed"]), "--benchmark.num_episode", "1",
        "--benchmark.pause_physics_during_inference", "true", "--benchmark.record", "true"]
    finder = _SelectorFinder(case, run_dir)
    sys.meta_path.insert(0, finder)
    code, returned = 1, False
    try:
        runpy.run_path(str(app), run_name="__main__")
        code, returned = 0, True
    except SystemExit as exc:
        code = exc.code if type(exc.code) is int else (0 if exc.code is None else 1)
        returned = True
    finally:
        sys.meta_path.remove(finder)
        write_json(run_dir / "native-application-exit.json", {
            "exit_code": code, "finished_at": utc_now(),
            "application_returned": returned, "identity": identity(case),
            "case_id": case["case_id"], "condition": case["condition"],
            "container_id": _container_id(case, run_dir)})
    return code


if __name__ == "__main__":
    raise SystemExit(main())
