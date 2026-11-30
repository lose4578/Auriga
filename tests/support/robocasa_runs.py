"""Synthetic RoboCasa run archives shaped like a finished gateway run (CPU only, no simulator or model).

A run gets the files the gateway writes for one benchmark episode: ``experiment.json`` (register_run),
``manifest.json`` with the RoboCasa capabilities the v1 worker declares, an ``events.sqlite`` Store bound to the
run identity, and ``summary.json`` classified by the shared scoring policy exactly as ``finish_run`` stores it.
"""
from pathlib import Path

from auriga.apps.library.experiments import atomic_json, finish_run, register_run
from auriga.apps.library.scoring import classify_episode_result
from auriga.core.storage.store import Store
from auriga.robot.backends.robocasa.backend import RENDER_CORRUPTED_FAILURE

ROBOCASA_CAPABILITIES = {"backend": "robocasa_mujoco", "environment": "robocasa", "data_origin": "robocasa_runtime",
                         "runtime_protocol": "robocasa-native-v1"}


def episode_summary(outcome):
    """(raw episode summary, final status) for ``success``, ``failure``, ``render_corrupted`` (after native steps),
    ``render_corrupted_pre_start`` (before the first action) or ``infrastructure``."""
    # Confirmed worker exit, as the gateway records after closing the robot; the queue needs it to retry.
    cleanup = dict(robot=dict(process_exit_confirmed=True, reader_exit_confirmed=True, native_close_acknowledged=True,
                              forced_termination=None, returncode=0))
    common = dict(benchmark=True, cleanup_status="completed", cleanup=cleanup, runtime_protocol="robocasa-native-v1",
                  infrastructure_error=None)
    common.update(actor_continuation_count=1, model_budget_exhausted=False, served_models={"gpt-6.2-astra": 30},
                  model_requests=dict(completed_calls=30, limit=100, served_models={"gpt-6.2-astra": 30}))
    if outcome == "success":
        return dict(common, task_success=True, normalized_score=1.0, valid_episode=True,
                    success_authority="robocasa env._check_success", termination_reason="native_episode_ended",
                    native_episode=dict(ended=True, success=True, reason="native_success", native_action_count=120,
                                        native_step_limit=None)), "completed"
    if outcome == "failure":
        return dict(common, task_success=False, normalized_score=0.0, valid_episode=True,
                    success_authority="robocasa env._check_success", termination_reason="actor_no_progress",
                    native_episode=dict(ended=False, success=False, reason=None, native_action_count=300,
                                        native_step_limit=None)), "stopped"
    if outcome in ("render_corrupted", "infrastructure", "render_corrupted_pre_start"):
        # A declared render failure stops the turn with its own reason; a bare worker disconnect declares none.
        # Before the first action (pre_start) no action was accepted and no native terminal was ever reported.
        render = outcome != "infrastructure"
        pre_start = outcome == "render_corrupted_pre_start"
        return dict(common, task_success=None, normalized_score=None,
                    termination_reason="robot_render_corrupted" if render else None,
                    infrastructure_error=RENDER_CORRUPTED_FAILURE if render else "robot worker disconnected (exit=1)",
                    **(dict(action_count=0, native_episode=None) if pre_start else
                       dict(native_episode=dict(ended=False, native_action_count=40, native_step_limit=None)))), \
            "stopped"
    raise ValueError("unknown synthetic outcome: " + outcome)


def fake_robocasa_run(run_dir, *, task, seed, outcome, layout_id=0, memory_dir=None):
    """Write one finished synthetic RoboCasa run; when ``memory_dir`` is given, open its grasp-memory Store."""
    run = Path(run_dir)
    identity = dict(run_id=run.name, episode_id="episode-" + run.name, env_instance_id="env-" + run.name, env_generation=1)
    register_run(run, category="benchmark", task=task, run_id=run.name)
    Store(run, identity).close()
    if memory_dir is not None:
        Store(Path(memory_dir), identity).close()  # The gateway opens the case's memory store at startup.
    atomic_json(run / "manifest.json", dict(schema_version="0.1", **identity, data_origin="robocasa_runtime",
        capabilities=dict(ROBOCASA_CAPABILITIES), task=task, seed=seed, layout_id=layout_id,
        runtime_protocol="robocasa-native-v1", thread_id="thread-" + run.name,
        grasp_memory_dir=None if memory_dir is None else str(memory_dir)))
    raw, status = episode_summary(outcome)
    return finish_run(run, status=status, summary=classify_episode_result(raw, status))
