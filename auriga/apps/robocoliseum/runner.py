"""Queue-owned policy/native process lifecycle, with no imposed episode budget."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
from urllib.parse import urlsplit

from .evaluation import archive_native_result, read_evaluation
from .cleanup import expected_container_name, native_cleanup_projection, owned_container_identity
from .native import utc_now, write_json
from .protocol import load_case, validate_auriga_control_bindings
from .validation import read_native_validation_result


def _endpoint(policy: dict, environ: dict) -> str:
    value = environ.get(policy["endpoint_env"], "").rstrip("/")
    parsed = urlsplit(value)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password
            or parsed.query or parsed.fragment):
        raise ValueError("model_endpoint_missing_or_contains_credentials")
    if not environ.get(policy["api_key_env"]):
        raise ValueError("model_api_key_environment_missing")
    return value


def _environment_provider(run_dir: Path, endpoint: str, api_key_env: str) -> Path:
    """Case-local Codex provider home for an environment-bound endpoint; never contains the key."""
    home = run_dir / "private" / "model-provider"
    if home.is_symlink():
        raise ValueError("model_provider_home_must_not_be_symlink")
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    content = ('model = "gpt-6-astra"\nmodel_provider = "robocoliseum"\nmodel_reasoning_effort = "high"\n'
               '[model_providers.robocoliseum]\nname = "Configured experiment provider"\n'
               f'base_url = {json.dumps(endpoint)}\nenv_key = {json.dumps(api_key_env)}\n'
               'wire_api = "responses"\nrequires_openai_auth = false\n')
    path = home / "config.toml"
    if path.is_symlink() or (path.exists() and path.read_text() != content):
        raise ValueError("model_provider_profile_conflict")
    if not path.exists():
        with path.open("x") as stream:
            path.chmod(0o600)
            stream.write(content)
    return home


# Names the official VLM scorer reads (evaluator/config/llm_config.py: API_KEY, BASE_URL, VL_MODEL).
VLM_SCORER_ENV = ("API_KEY", "BASE_URL", "VL_MODEL")


def split_vlm_environment(case: dict, environ: dict) -> tuple[dict, dict]:
    """Policy and native environments for a case.

    Without ``native.vlm_scoring`` both are ``environ`` unchanged. With it, the native
    process (and, through the wrapper, its container) gets the official scorer's
    API_KEY/BASE_URL/VL_MODEL from the named source variables, and the policy process
    gets neither the scorer names nor the source variables. Values are never recorded.
    """
    vlm = (case.get("native") or {}).get("vlm_scoring")
    if not vlm:
        return environ, environ
    key, base = environ.get(vlm["api_key_env"]), environ.get(vlm["base_url_env"])
    if not key or not base or not vlm.get("model"):
        raise ValueError("vlm_scoring_environment_missing")
    hidden = set(VLM_SCORER_ENV) | {vlm["api_key_env"], vlm["base_url_env"]}
    policy = {name: value for name, value in environ.items() if name not in hidden}
    native = dict(policy, API_KEY=key, BASE_URL=base, VL_MODEL=vlm["model"], AURIGA_RC_FORWARD_VLM_ENV="1")
    return policy, native


def _robot_model_id(config) -> str:
    """backend.robot_model_id: the EmbodimentSpec robot id (robocoliseum.embodiment_profile), else G2_omnipicker."""
    from auriga.robot.backends.robocoliseum.embodiment import active_spec
    spec = active_spec(config.robocoliseum)
    return "G2_omnipicker" if spec is None else spec.robot_id


def policy_command(case: dict, run_dir: Path, environ: dict) -> tuple[list[str], dict]:
    """Use upstream method defaults, changing only deployment bindings."""
    policy, condition = case["policy"], case["condition"]
    python, root = policy["python"], Path(policy["root"])
    if condition == "auriga":
        from auriga.core.config import Config
        template_path = Path(policy["config"])
        if hashlib.sha256(template_path.read_bytes()).hexdigest() != policy["config_sha256"]:
            raise ValueError("auriga_policy_config_template_changed")
        config = Config.from_dict(policy["config_snapshot"])
        if case.get('native_robot_config') is not None and config.robocoliseum.native_robot_config != case['native_robot_config']:
            raise ValueError('auriga_native_robot_configuration_mismatch')
        validate_auriga_control_bindings(case)
        gpu = int(environ.get("CUDA_VISIBLE_DEVICES", "0"))
        # The case's budgeted model (every staged case records gpt-6-astra) names the served model.
        model = {"name": case.get("budgets", {}).get("model", "gpt-6-astra"), "effort": "high",
                 "native_memories": False, "max_completed_responses": None}
        if policy.get("model_route") == "environment":
            # Same deployment binding as the baselines: endpoint and key come from the named environment
            # variables; only the endpoint URL is written, the key is read through env_key at request time.
            model["codex_home"] = str(_environment_provider(run_dir, _endpoint(policy, environ), policy["api_key_env"]))
        config = config.with_overrides({
            "run": {"run_dir": str(run_dir / "policy"), "task": case["task"], "seed": case["seed"],
                    "layout_id": case["layout_id"], "gpu": gpu, "benchmark": True,
                    "max_actions": None, "wall_budget_s": None, "resume": False, "replay": False},
            "features": {"grasp_memory_dir": str(run_dir / "memory")},
            "model": model,
            "backend": {"environment": "robocoliseum", "robot_model_id": _robot_model_id(config), "root": case['native']['root']},
            "robocoliseum": {"host": "127.0.0.1", "port": policy["port"]}})
        stage_limits_source = None
        if config.robocoliseum.stage_budget == "official_step_limits":
            # Launch-time extraction of numbers only; the policy never opens task files. A template
            # value would be shown as this case's official limits without being read from it.
            if config.robocoliseum.stage_step_limits is not None:
                raise ValueError("stage_step_limits_preset_in_template")
            from .stage_limits import read_official_step_limits
            limits, stage_limits_source = read_official_step_limits(case)
            config = config.with_overrides({"robocoliseum": {"stage_step_limits": limits}})
        config.validate_launch()
        config_file = run_dir / "policy-config.json"
        write_json(config_file, config.to_dict())
        substitutions = {"run_dir": str(run_dir / "policy"), "port": str(policy["port"]),
                         "host": "127.0.0.1", "case_file": str(run_dir / "case.json"), "config_file": str(config_file)}
        command = [argument.format_map(substitutions) for argument in policy["command"]]
        metadata = {"method": "auriga", "command": command,
                    "template_sha256": policy["config_sha256"], "config_file": str(config_file)}
        if stage_limits_source is not None:
            metadata["stage_step_limits_source"] = stage_limits_source
        return command, metadata
    endpoint = _endpoint(policy, environ)
    if condition == "pyrualean":
        command = [python, "-u", str(Path(__file__).with_name("pyrualean_driver.py")),
            "--case-file", str(run_dir / "case.json"), "--", "--robot", "robocoliseum", "--arm", "cells",
            "--out", str(run_dir / "policy"), "--task", case["task"], "--port", str(policy["port"]),
            "--output-root", str(Path(case["native"]["root"]) / "output"),
            "--runtime", "openai", "--base-url", endpoint, "--api-key-env", policy["api_key_env"],
            "--model", "gpt-6.1-sol", "--openai-extra-body", '{"reasoning_effort":"high"}',
            "--openai-max-tokens", "32000", "--images", "on-demand", "--budget-s", "1800"]
        return command, {"method": condition, "command": command, "native_wall_budget_s": 1800,
                         "lifecycle_adapter": "public_session_injection_with_owned_native_exit"}
    recipe = root / "examples/g2_llm_recipe.json"
    config = json.loads(recipe.read_text())
    if (config["planner"]["model"] != "gpt-6-astra" or config["planner"]["reasoning_effort"] != "high"
            or config["execution"]["mode"] != "motion"):
        raise ValueError("agent2act_public_recipe_identity_changed")
    config["planner"]["endpoint"] = endpoint if endpoint.endswith("/responses") else endpoint + "/responses"
    config["planner"]["api_key_env"] = policy["api_key_env"]
    config["server"] = {"host": "127.0.0.1", "port": policy["port"]}
    config_path = run_dir / "agent2act.json"
    write_json(config_path, config)
    command = [python, "-u", str(root / "scripts/serve_llm.py"), "--config", str(config_path),
        "--mode", "motion", "--host", "127.0.0.1", "--port", str(policy["port"]),
        "--log-file", str(run_dir / "policy.jsonl"), "--trace-dir", str(run_dir / "policy.trace")]
    return command, {"method": condition, "command": command, "recipe": str(recipe),
                     "changes": ["planner.endpoint", "planner.api_key_env", "server"],
                     "native_wall_budget_s": None}


def verify_sources(case: dict) -> list[dict]:
    """Verify pre-registered Git heads and patch bytes before either process starts."""
    records = []
    for name, frozen in case["sources"].items():
        if not isinstance(frozen, dict) or not all(key in frozen for key in ("root", "revision", "patch_sha256")):
            raise ValueError("source_requires_root_revision_patch_sha256")
        root = Path(frozen["root"])
        head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        patch = subprocess.check_output(["git", "-C", str(root), "diff", "HEAD", "--binary"])
        if head != frozen["revision"] or hashlib.sha256(patch).hexdigest() != frozen["patch_sha256"]:
            raise ValueError("frozen_source_changed: " + name)
        # Untracked executable source needs an explicit frozen content binding too.
        files = frozen.get("files", {})
        untracked = subprocess.check_output(["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "-z"])
        current_names = {item.decode() for item in untracked.split(b"\0") if item
                         and Path(item.decode()).suffix in (".py", ".json", ".toml", ".yaml", ".yml", ".urdf", ".sh")}
        if current_names != set(files):
            raise ValueError("untracked_source_set_changed: " + name)
        for relative, expected in files.items():
            path = (root / relative).resolve()
            if not path.is_relative_to(root.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("frozen_source_file_changed: " + name)
        records.append({"name": name, **frozen, "verified_at": utc_now()})
    pins = case.get("deployment_files", {})
    if not isinstance(pins, dict):
        raise ValueError("deployment_file_bindings_require_object")
    for absolute, expected in pins.items():
        path = Path(absolute)
        if (not path.is_absolute() or path.is_symlink() or not path.is_file()
                or not isinstance(expected, str) or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
            raise ValueError("frozen_deployment_file_changed: " + str(path))
    if pins:
        records.append({"name": "deployment_files", "files": pins, "verified_at": utc_now()})
    return records


def _stop(process: subprocess.Popen | None, *, grace_s: float = 30) -> dict:
    if process is None:
        return {"started": False, "process_exited": None, "forced": False}
    forced = False

    def group_exists():
        process.poll()  # Reap the owned parent before querying its process group.
        try:
            os.killpg(process.pid, 0)
            return True
        except ProcessLookupError:
            return False

    if group_exists():
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + grace_s
        while group_exists() and time.monotonic() < deadline:
            time.sleep(.05)
        if group_exists():
            forced = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    if process.poll() is None:
        process.wait(timeout=10)
    return {"started": True, "pid": process.pid, "process_exited": process.poll() is not None,
            "process_group_exited": not group_exists(), "exit_code": process.returncode, "forced": forced}


def _docker(args: list[str], timeout_s: float) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout_s)


def reconcile_native_container(case: dict, run_dir: str | Path, wrapper: dict, docker=None) -> dict | None:
    """Settle the owned container name when the wrapper exited without an identity.

    The wrapper records identity.json only after ``docker create`` returns, so a
    create timeout under load leaves no container or one that was created but
    never started. Only those two states are reconciled (the never-started one
    is removed); any other state or docker error stays ``unconfirmed`` and
    keeps the queue's GPU gate closed. Evidence goes to reconcile.json.
    """
    run_dir, docker = Path(run_dir).resolve(), docker or _docker
    name, private = expected_container_name(run_dir), run_dir / "private/native-container"
    identity_path = private / "identity.json"
    # Any identity.json, even a mismatched one, names a container this path
    # must not touch; the projection then keeps the stop unconfirmed.
    if (wrapper.get("started") is not True or wrapper.get("process_exited") is not True
            or wrapper.get("process_group_exited") is not True or identity_path.exists() or identity_path.is_symlink()
            or owned_container_identity(case, run_dir) is not None):
        return None
    record = {"version": 1, "case_id": case["case_id"], "condition": case["condition"], "run_dir": str(run_dir),
              "name": name, "outcome": "unconfirmed", "steps": []}

    def run(*args):
        step = {"command": args[0]}
        record["steps"].append(step)
        try:
            done = docker(list(args), 15)
        except (OSError, subprocess.SubprocessError) as exc:
            step["error"] = type(exc).__name__
            return step, None
        step.update(returncode=done.returncode, stderr=(done.stderr or "")[-512:])
        return step, done

    def inspect():
        # Returns "absent", "created" (never started, with its id) or None.
        step, done = run("inspect", "--type", "container", name)
        if done is None:
            return None, None
        if done.returncode != 0:
            return ("absent" if "no such container" in step["stderr"].lower() else None), None
        try:
            row = json.loads(done.stdout)[0]
            state, env = row.get("State") or {}, (row.get("Config") or {}).get("Env") or []
        except (ValueError, IndexError, KeyError, TypeError, AttributeError):
            step["error"] = "inspect_unparseable"
            return None, None
        step["state"] = {key: state.get(key) for key in ("Status", "Running", "Pid", "StartedAt", "FinishedAt")}
        step["container_id"] = row.get("Id")
        # The wrapper gives the container a HOME inside this run's private tree.
        bound = row.get("Name") == "/" + name and "HOME=" + str(private / "home") in env
        never_started = (state.get("Status") == "created" and state.get("Running") is False
                         and state.get("Pid") == 0 and state.get("StartedAt") in ("", "0001-01-01T00:00:00Z"))
        valid_id = isinstance(row.get("Id"), str) and re.fullmatch(r"[0-9a-f]{64}", row["Id"]) is not None
        return ("created" if bound and never_started and valid_id else None), row.get("Id")

    found, container = inspect()
    if found == "absent":
        record["outcome"] = "absent"
    elif found == "created":
        # Plain ``docker rm`` refuses a container that has since started.
        step, done = run("rm", container)
        if done is not None and done.returncode == 0 and inspect()[0] == "absent":
            record.update(outcome="created_removed", container_id=container)
    record["checked_at"] = utc_now()
    private.mkdir(parents=True, exist_ok=True)
    write_json(private / "reconcile.json", record)
    return record


def _wait_ready(process: subprocess.Popen, port: int, *, timeout_s: float = 180) -> None:
    # Startup timeout covers a missing server, not model planning or an episode.
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("policy_exited_before_listening")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError("policy_startup_timeout")


def finish_policy_after_native(case: dict, process: subprocess.Popen) -> dict:
    """Let finite policy drivers flush after native exit, without more robot steps.

    PyRUA's published conclude path allows up to 120 seconds to read a verdict
    and then closes its MCP/session resources before writing result.json.
    Agent2Act is a persistent server and is stopped by its owning runner.
    This is post-episode delivery time, never a model or native action budget.
    """
    if process.poll() is not None:
        return dict(status='already_exited', exit_code=process.returncode)
    timeout_s = (120 if case.get('condition') == 'pyrualean' else
                 30 if case.get('native_validation') or case.get('condition') == 'auriga' else None)
    if timeout_s is None:
        return dict(status='persistent_policy_server', deadline_s=None)
    try:
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return dict(status='delivery_timeout', deadline_s=timeout_s, exit_code=None)
    return dict(status='exited', deadline_s=timeout_s, exit_code=process.returncode)


def attempt_outcome(case: dict, error: str | None, evaluation: dict, validation: dict | None,
                    robot_cleanup: dict) -> tuple[str, str | None, int]:
    """Attempt health and scripted acceptance never overwrite an official score."""
    if case.get("native_validation"):
        reason = error
        if reason is None and (validation or {}).get("status") != "checks_completed":
            reason = (validation or {}).get("reason") or "native_validation_incomplete"
        if reason is None and robot_cleanup.get("status") != "completed":
            reason = "native_validation_cleanup_unconfirmed"
        return ("failed", reason, 1) if reason else ("completed", None, 0)
    return ("completed" if error is None else "failed", error,
            0 if error is None and evaluation["valid_episode"] else 1)


def run_case(case_file: str | Path, gpu: int) -> int:
    """Called once by the project queue; never launches extra cases or retries."""
    if type(gpu) is not int or gpu < 0:
        raise ValueError("invalid_gpu")
    case = load_case(case_file)
    sources = verify_sources(case)
    run_dir = Path(case["run_dir"])
    if run_dir.exists() or run_dir.is_symlink():
        raise ValueError("robocoliseum_requires_fresh_run_directory")
    output = Path(case["native"]["root"]) / "output"
    if output.exists() and any(output.iterdir()):
        raise ValueError("native_worktree_output_must_be_fresh")
    run_dir.mkdir(parents=True, exist_ok=False)
    from auriga.apps.library.experiments import register_run
    from auriga.apps.evaluation.recording import ExperimentProgress
    register_run(run_dir, category="benchmark", task=case["task"],
                 title=case["budgets"]["name_zh"] + " · " + case["task"],
                 tags=["robocoliseum", case["condition"]], kind="robocoliseum")
    progress = ExperimentProgress(run_dir, kind="robocoliseum", phase="policy_startup")
    write_json(run_dir / "case.json", case)
    write_json(run_dir / "source-bindings.json", {"sources": sources})
    environ = dict(os.environ)
    environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environ, native_environ = split_vlm_environment(case, environ)
    policy, native = None, None
    error = None
    native_cleanup = policy_cleanup = {}
    policy_finalization = dict(status='native_not_finished')
    old_handlers = {}

    def interrupted(signum, frame):
        raise InterruptedError("case_signal_" + str(signum))

    for sig in (signal.SIGINT, signal.SIGTERM):
        old_handlers[sig] = signal.signal(sig, interrupted)
    try:
        with ExitStack() as stack:
            policy_log = stack.enter_context((run_dir / "policy-process.log").open("wb"))
            native_log = stack.enter_context((run_dir / "native-process.log").open("wb"))
            command, metadata = policy_command(case, run_dir, environ)
            write_json(run_dir / "policy-launch.json", metadata)
            # Refuse to attach a case to an unrelated server already using this port.
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", case["policy"]["port"]))
            policy = subprocess.Popen(command, cwd=case["policy"]["root"], env=environ,
                                      stdout=policy_log, stderr=subprocess.STDOUT, start_new_session=True)
            _wait_ready(policy, case["policy"]["port"])
            native_command = [case["native"]["python"], "-u", str(Path(__file__).with_name("native.py")),
                "--case", str(run_dir / "case.json"), "--endpoint", f"127.0.0.1:{case['policy']['port']}"]
            write_json(run_dir / "native-launch.json", {"command": native_command, "gpu": gpu,
                       "pause_physics_during_inference": True})
            native = subprocess.Popen(native_command, cwd=case["native"]["root"], env=native_environ,
                                      stdout=native_log, stderr=subprocess.STDOUT, start_new_session=True)
            progress.update(status="running", phase="native_episode", native_pid=native.pid, policy_pid=policy.pid)
            while native.poll() is None:
                if policy.poll() is not None:
                    # A policy may exit just after the official terminal notification.
                    try:
                        native.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        raise RuntimeError("policy_exited_before_native_terminal") from None
                else:
                    time.sleep(0.2)
            if native.returncode != 0:
                error = "native_process_failed"
            if native.returncode == 0:
                if case.get('condition') == 'pyrualean':
                    from .policy_lifecycle import publish_native_process_exit
                    # Socket closure alone leaves PyRUA's 180s reconnect grace
                    # active. Publish trusted owner evidence before awaiting
                    # the existing 120s post-episode delivery window.
                    owner_notice = publish_native_process_exit(case, run_dir, native)
                    write_json(run_dir / 'policy-owner-exit-publication.json', owner_notice)
                policy_finalization = finish_policy_after_native(case, policy)
                if policy_finalization['status'] == 'delivery_timeout':
                    error = error or 'policy_finalization_delivery_timeout'
                elif (not case.get('native_validation')
                      and type(policy_finalization.get('exit_code')) is int
                      and policy_finalization['exit_code'] != 0):
                    error = error or 'policy_process_failed_after_native'
    except Exception as exc:
        error = type(exc).__name__ + ": " + str(exc)
    finally:
        # Restore handlers first so a repeated external termination can still terminate.
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        def cleanup_owned(process):
            try:
                return _stop(process)
            except Exception as exc:
                return {"started": process is not None, "process_exited": False, "forced": None,
                        "cleanup_error": type(exc).__name__}
        native_cleanup = cleanup_owned(native)
        policy_cleanup = cleanup_owned(policy)
        try:
            reconcile = reconcile_native_container(case, run_dir, native_cleanup)
        except Exception as exc:
            # Without written evidence the projection keeps today's unconfirmed stop.
            reconcile = {"outcome": "unconfirmed", "error": type(exc).__name__}
        robot_cleanup = native_cleanup_projection(case, run_dir, native_cleanup)
        write_json(run_dir / "cleanup.json", {"native": native_cleanup, "policy": policy_cleanup, "robot": robot_cleanup,
                                               **({"container_reconcile": reconcile} if reconcile else {}),
                                               "finished_at": utc_now()})
    try:
        archive_native_result(case, run_dir)
    except (OSError, ValueError, KeyError) as exc:
        error = error or "native_result_archive_failed:" + type(exc).__name__
    evaluation = read_evaluation(case, run_dir)
    write_json(run_dir / "evaluation.json", evaluation)
    cache_release = dict(status='not_released', reason='owned_container_stop_or_removal_unconfirmed')
    if robot_cleanup.get('container_stopped_confirmed') is True and robot_cleanup.get('container_removed') is True:
        from .cache import release_cache
        try:
            cache_release = release_cache(case, run_dir, native_cleanup)
        except Exception as exc:
            # Caches are a storage concern. A refused or partial deletion must
            # never change the official score or manufacture a cleanup receipt.
            cache_release = dict(status='not_released', reason=type(exc).__name__)
    media = dict(status='unavailable', reason='native_exit_unconfirmed')
    if robot_cleanup.get('process_exit_confirmed') is True:
        from .media import archive_native_media
        try:
            media = archive_native_media(case, run_dir, native_exit_confirmed=True)
        except Exception as exc:
            media = dict(status='unavailable', reason=type(exc).__name__)
    try:
        started_at = json.loads((run_dir / "native-started.json").read_text())["started_at"]
    except (OSError, ValueError, KeyError):
        started_at = None
    validation = read_native_validation_result(case, run_dir, policy_cleanup)
    status, reason, exit_code = attempt_outcome(case, error, evaluation, validation, robot_cleanup)
    summary = {"version": 1, "environment": "robocoliseum", "case_id": case["case_id"],
        "experiment_condition": case["condition"], "task": case["task"], "seed": case["seed"],
        "layout_id": case["layout_id"], "started_at": started_at, "finished_at": utc_now(),
        "status": status, "termination_reason": reason,
        "model": case["budgets"]["model"], "reasoning_effort": "high", "budgets": case["budgets"],
        "model_identity": {"requested_model": case["budgets"]["model"], "reported_model": None,
                           "status": "requires_policy_trace_review"},
        "evaluation": evaluation, "media_archive": media, "cache_release": cache_release,
        "policy_finalization": policy_finalization,
        "cleanup": {"native": native_cleanup, "policy": policy_cleanup, "robot": robot_cleanup}}
    if validation is not None:
        summary["native_validation"] = validation
    if case["condition"] == "auriga":
        try:
            detail = json.loads((run_dir / "policy" / "summary.json").read_text()).get("termination_detail")
        except (OSError, ValueError, AttributeError):
            detail = None
        if isinstance(detail, str):
            # Present only when the policy stopped early and held for the native terminal.
            summary["policy_termination_detail"] = detail
    from auriga.apps.library.scoring import classify_episode_result
    summary.update(benchmark=True, native_evaluation_snapshot=evaluation,
        native_episode={"ended": evaluation["valid_episode"], "authority": "robocoliseum_evaluator"},
        infrastructure_error=error,
        cleanup_status=("forced_termination" if robot_cleanup.get("forced_termination") is True or policy_cleanup.get("forced") is True else
            "failed" if robot_cleanup["status"] == "failed" else
            "completed" if robot_cleanup["status"] in {"completed", "not_started"}
            and policy_cleanup.get("process_exited") is True and policy_cleanup.get("forced") is False else "unknown"))
    summary = classify_episode_result(summary, summary["status"])
    from .metrics import read_metrics
    try:
        summary['metrics'] = read_metrics(case, run_dir)
        summary['model_identity'] = {key: summary['metrics'].get(key) for key in (
            'requested_model', 'reported_models', 'response_model_coverage', 'model_label_status')}
        write_json(run_dir / 'metrics.json', summary['metrics'])
    except Exception as exc:
        summary['metrics'] = dict(telemetry_available=False, reason=type(exc).__name__)
    progress.finish(summary["status"], summary)
    return exit_code
