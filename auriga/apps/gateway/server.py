"""Process-level run supervision: register, serve, wait, evaluate and finish one run."""

import asyncio
import json
import os
import re
import time
import signal
from pathlib import Path

from aiohttp import web

from ...core.contracts import canonical
from ...core.presentation.actor_payload import DEFAULT_ACTOR_PAYLOAD_PROFILE
from ..library.experiments import allocate_run, register_run, write_runtime, finish_run
from ...cortex.session.usage import load_price_card
from ..library.scoring import classify_episode_result
from ...runtime.supervision import (INACTIVITY_REASON, INACTIVITY_TIMEOUT_S, model_budget_exhausted, robot_native_failure,
                                    start_with_shutdown, wait_turn)
from ..evaluation.episode import wait_benchmark, episode_summary
from ...core.config import Config
from ...cortex.agents.base import session_backend_kind
from ...cortex.agents.factory import backend_requirements
from .workbench import DEFAULT_PROMPT, Workbench, _UNSET


def native_terminal_admission_stop(harness):
    """The relay closure that ended the actor turn, or None.

    Under a compliant condition the Harness closes the model relay's admission at the native terminal
    (``Harness._close_model_admission``); the agent's turn then fails on a refused (``episode_closed``) or cancelled
    model request. That failure is the expected end of the turn when the native terminal ended the episode, the
    relay confirmed the closure and it refused or cancelled at least one request. Returns
    ``{reason, cancelled_calls, refused_requests}`` in that case."""
    closure = getattr(harness, "model_admission_closure", None)
    if not getattr(harness, "episode_terminal", None) or not isinstance(closure, dict) or closure.get("status") != "closed":
        return None
    refused = getattr(getattr(harness, "model_proxy", None), "admission_refusals", 0)
    refused = refused if type(refused) is int else 0
    cancelled = closure.get("cancelled_calls") if type(closure.get("cancelled_calls")) is int else 0
    if refused + cancelled <= 0:
        return None
    return dict(reason=closure.get("reason"), cancelled_calls=cancelled, refused_requests=refused)


def error_code(error):
    """The reason an exception names: the leading ``snake_case`` code of its message (``model_transport_terminal_error``
    of ``model_transport_terminal_error:{...}``, ``benchmark_actor_disconnected``), else its type name."""
    match = re.match(r"[a-z][a-z0-9_]*(?=:|$)", str(error))
    return match[0] if match else type(error).__name__


def sequential_trial_cause(workbench, done, finished, error=None):
    """Why the actor's part of a sequential trial ended, as finish_trial records it (scoring reads it: a padded trial
    stopped by a boundary violation or a shutdown stays unscored, scoring.PADDED_TRIAL_UNSCORED_CAUSES). ``error`` is
    the exception that ended the actor's part, when one did (its ``error_code``). A failed turn names the model budget
    or the terminal transport failure behind it when either is recorded (the summary's reasons are set later)."""
    harness, session = workbench.harness, workbench.session
    if isinstance(getattr(harness, "boundary_violation", None), dict):
        return "actor_boundary_violation"
    if done.is_set():
        return "shutdown-signal"
    reason = getattr(harness, "wait_stop_reason", None)
    if isinstance(reason, str) and reason:
        return reason
    if error is not None:
        return error_code(error)
    if model_budget_exhausted(session):
        return "model_request_limit"
    if getattr(getattr(session, "model_proxy", None), "transport_blocked", False) is True:
        return "model_transport_terminal_error"
    if (getattr(session, "turn_result", None) or {}).get("status") == "failed":
        return "agent_turn_failed"
    return "actor_turn_ended" if finished else "actor_stopped"


async def finish_sequential_trial(workbench, done, finished, error=None):
    """End a sequential trial (robocasa.trial_protocol='official_sequential') after the actor's part: the observer
    steps the hold action until the native terminal (Workbench.observer_finish_trial), or only records the trial when
    the terminal was reached. Every end of the actor's part takes this path, also one that raised (``error``: a
    terminal model transport failure, a disconnected actor, a failed start): the run's stop is confirmed first.
    Skipped (recorded as ``observer.trial_finish_skipped``) while motion, a program or the actor's turn is unresolved
    or the robot failed: the worker then writes its best-effort snapshot when it closes. Returns an infrastructure
    error text when finishing failed, else None."""
    harness = workbench.harness
    unresolved = (workbench.current_unknown_actions() or harness.active_action or workbench.has_active_programs()
                  or (not getattr(harness, "episode_terminal", None)
                      and (workbench.session.state == "running" or getattr(workbench, "status", None) == "unknown")))
    failure = getattr(getattr(harness, "robot", None), "failure", None)
    if unresolved or failure:
        workbench.store.event("observer.trial_finish_skipped",
                              {"reason": "robot_failed" if failure else "motion_or_turn_unresolved"})
        return None
    cause = sequential_trial_cause(workbench, done, finished, error)
    try:
        async with workbench.control_lock:
            await asyncio.to_thread(workbench.observer_finish_trial, cause)
    except Exception as error:
        workbench.store.event("observer.trial_finish_failed", {"cause": cause, "error_type": type(error).__name__})
        return "trial_finish_failed: " + type(error).__name__
    return None


async def finish_sequential_trial_after_error(workbench, done, error):
    """A sequential trial whose run raised ``error`` outside the actor's wait (a failed or timed-out start, a failed stop
    or evaluation) before its end was attempted: confirm the stop, then finish_sequential_trial (which skips a failed
    robot, e.g. one a startup timeout terminated, or an unconfirmed stop). Never raises; returns its error text."""
    try:
        await workbench.stop(error_code(error))
        return await finish_sequential_trial(workbench, done, False, error)
    except Exception as failure:
        workbench.store.event("observer.trial_finish_failed", {"cause": error_code(error),
                                                               "error_type": type(failure).__name__})
        return "trial_finish_failed: " + type(failure).__name__


async def hold_until_native_terminal(workbench, done, stopped):
    """Observer end of a benchmark episode whose robot answers the native loop itself (RoboColiseum
    RobotBackend.hold_until_native_terminal): after the policy stopped before the official episode ended, keep the
    native session and answer each request with a motion-free hold so the native evaluator ends and scores the
    episode. Infrastructure stops (inactivity, a declared native failure such as GPU OOM, a turn failure not caused by
    the model budget) stay unscored and never hold, nor do a shutdown, an ended terminal or a robot without the hold.
    Records harness.terminal_hold and run.terminal_hold. ``stopped``: serve() already stopped the run. Runs outside
    control_lock, as on RoboColiseum: the bridge thread calls Harness._native_progress (on_episode_end) during the
    hold."""
    robot = getattr(workbench, "robot", None)
    harness = workbench.harness
    # Infrastructure stops stay unscored (and rerun), so they never hold:
    # the same classes the finally block records as infrastructure_error.
    turn = getattr(workbench.session, "turn_result", None) or {}
    native_failure = robot_native_failure(harness)
    turn_failed = "codex_turn_failed" if session_backend_kind(workbench.session) == "codex" else "agent_turn_failed"
    hold_skip = (INACTIVITY_REASON if getattr(harness, "wait_stop_reason", None) == INACTIVITY_REASON
                 else native_failure.reason if native_failure is not None
                 else turn_failed if turn.get("status") == "failed" and not model_budget_exhausted(workbench.session)
                 else None)
    may_hold = (not done.is_set() and not getattr(harness, "episode_terminal", None)
                and callable(getattr(robot, "hold_until_native_terminal", None)))
    if may_hold and hold_skip:
        harness.terminal_hold = dict(status="skipped", skipped_reason=hold_skip)
        workbench.store.event("run.terminal_hold", harness.terminal_hold)
    elif may_hold and robot.can_hold_until_native_terminal():
        # The policy stopped before the official episode ended. Keep the
        # native session and answer each request with a hold so the
        # evaluator ends and scores the episode, as for the baselines.
        if not stopped:
            await workbench.stop("policy_finished_before_native_terminal")
        harness.terminal_hold = await asyncio.to_thread(
            robot.hold_until_native_terminal, done.is_set, INACTIVITY_TIMEOUT_S)
        ended = getattr(harness, "episode_done", None)
        if harness.terminal_hold.get("native_terminal") and ended is not None:
            # The bridge latches terminal before its server thread runs
            # the harness callback that sets episode_terminal.
            await asyncio.to_thread(ended.wait, 5)
        workbench.store.event("run.terminal_hold", harness.terminal_hold)


async def serve(args):
    if (args.resume or args.replay) and not args.run_dir:
        raise ValueError("resume_and_replay_require_run_dir")
    resolved = getattr(args, "resolved_config", None)
    if resolved is not None and not args.replay and not args.resume:
        # Refuse an agent backend that cannot run this configuration before a run directory is registered. A resumed
        # run is gated by Workbench against its ARCHIVED configuration (manifest effective_config), which is what
        # the resumed session runs; the invocation's own configuration does not describe it.
        backend_requirements(resolved)
    card_path = getattr(args, "price_card", None)
    price_card = load_price_card(card_path) if card_path and not (args.resume or args.replay) else None
    root = Path(args.run_dir).expanduser().resolve() if args.run_dir else allocate_run(
        args.experiment_root, category=args.category, task=args.task, title=args.title, tags=args.tag, kind="workbench")
    if not args.replay:
        register_run(root, category=args.category, task=args.task, title=args.title, tags=args.tag, kind="workbench")
    workbench = Workbench(root, args.task, args.gpu, args.max_actions, resume=args.resume, replay=args.replay,
                          observation_profile=args.observation_profile, seed=args.seed, layout_id=args.layout_id,
                          price_card=price_card, pi05=getattr(args, "pi05", False), visual_review_model=getattr(args, "visual_review_model", None),
                          actor_payload_profile=getattr(args, "actor_payload_profile", DEFAULT_ACTOR_PAYLOAD_PROFILE),
                          enable_wait=getattr(args, "enable_wait", True), tracking_guard=getattr(args, "tracking_guard", False),
                          joint_replan=getattr(args, "joint_replan", _UNSET),
                          completion_guidance=getattr(args, "completion_guidance", _UNSET),
                          default_task_notes=getattr(args, "default_task_notes", True), vision_compare=getattr(args, "vision_compare", True),
                          motion_review=getattr(args, "motion_review", True), config=getattr(args, "resolved_config", None))
    # Runtime semantics come from the restored snapshot; the viewer port remains
    # a property of this invocation, not of the historical experiment.
    if args.resume:
        for key in ('task', 'seed', 'layout_id', 'gpu', 'max_actions', 'wall_budget_s',
                    'benchmark', 'prompt', 'exit_after_turn', 'task_notes', 'task_notes_source'):
            setattr(args, key, getattr(workbench.config.run, key))
    if args.replay:
        args.benchmark, args.exit_after_turn, args.wall_budget_s = False, False, None
    runner = web.AppRunner(workbench.app())
    done = asyncio.Event()
    heartbeat_task = budget_task = None
    final_status = "stopped"
    infrastructure_error = None
    bound_port = args.port
    # One trial of a sequential trial protocol (robocasa.trial_protocol='official_sequential'): every exit of the run
    # ends it at its native terminal when the robot allows (finish_sequential_trial), at most once.
    sequential = bool(args.benchmark and getattr(workbench, "sequential_trial", False))
    trial_finish_attempted = False

    async def heartbeat():
        while True:
            write_runtime(root, {**workbench.snapshot(), "endpoint": f"http://127.0.0.1:{bound_port}",
                                 "pid": os.getpid(), "kind": "workbench"})
            await asyncio.sleep(2)

    started_at = time.monotonic()
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, done.set)
    try:
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", args.port)
        await site.start()
        bound_port = site._server.sockets[0].getsockname()[1]
        if not args.replay:
            heartbeat_task = asyncio.create_task(heartbeat())
        print(f"Workbench http://127.0.0.1:{bound_port}; run {root}", flush=True)
        try:
            await start_with_shutdown(workbench, done, prompt=args.prompt or DEFAULT_PROMPT, benchmark=args.benchmark,
                                  task_notes=args.task_notes, task_notes_source=args.task_notes_source,
                                  wall_budget_s=args.wall_budget_s)
        except asyncio.TimeoutError:
            await workbench.stop("official_startup_timeout")
            raise RuntimeError("official_startup_timeout") from None
        print(canonical(workbench.snapshot()), flush=True)
        if args.exit_after_turn or args.benchmark:
            wait_error = None
            try:
                finished = (await wait_benchmark(workbench, done) if args.benchmark
                            else await wait_turn(workbench.session, done, args.wall_budget_s, workbench.harness))
            except Exception as error:
                if not sequential:
                    raise
                # The actor's part of a sequential trial ended in an error (a terminal model transport failure after
                # the relay's retries, a disconnected actor): the trial still runs to its native terminal after the
                # stop below, as after every other stop of the actor; the error stays the run's infrastructure error.
                wait_error, finished = error, False
                workbench.store.event("run.infrastructure_failed", {"reason": str(error), "trial_finish": "pending"})
                if not getattr(workbench.harness, "wait_stop_reason", None):
                    workbench.harness.wait_stop_reason = error_code(error)
            stopped = not finished or workbench.has_active_programs()
            if stopped:
                await workbench.stop("actor_finished_with_active_programs" if finished else "shutdown-signal" if done.is_set() else getattr(workbench.harness, "wait_stop_reason", None) or "wall-budget")
            trial_failure = None
            # The native-terminal completion the robot declares, at most one per run: a sequential trial
            # (sequential_trial) and a native-loop hold (hold_until_native_terminal) are exclusive declarations.
            if sequential:
                # A sequential trial ends as the official loop's episode does, before anything reads its terminal:
                # the evaluation, the verdict and the summary below see the terminal after the hold steps.
                trial_finish_attempted = True
                trial_failure = await finish_sequential_trial(workbench, done, finished, wait_error)
            elif args.benchmark:
                # A robot that answers the native loop itself holds until its evaluator ends the episode (RoboColiseum).
                await hold_until_native_terminal(workbench, done, stopped)
            if getattr(workbench.harness, "wait_stop_reason", None) == INACTIVITY_REASON:
                infrastructure_error = INACTIVITY_REASON
            elif robot_native_failure(workbench.harness) is not None:
                infrastructure_error = workbench.harness.robot.failure
            elif wait_error is not None:
                infrastructure_error = str(wait_error)
            elif trial_failure is not None:
                infrastructure_error = trial_failure
            native_terminal = getattr(workbench.harness, "episode_terminal", None)
            # A sequential trial whose observer end failed has no final terminal: nothing may score it.
            unresolved = (workbench.current_unknown_actions() or workbench.harness.active_action or workbench.has_active_programs()
                          or (not native_terminal and (workbench.session.state == "running" or workbench.status == "unknown"
                                                       or trial_failure is not None)))
            final_status = "unknown" if unresolved else "completed" if native_terminal or (not args.benchmark and finished and workbench.session.state == "completed") else "stopped"
            if args.benchmark and unresolved:
                workbench.store.event("observer.finalization_skipped", {"reason": "motion_or_turn_stop_unconfirmed"})
            elif args.benchmark:
                async with workbench.control_lock:
                    evaluation = await asyncio.to_thread(workbench.observer_evaluate)
                    (root / "evaluation.json").write_text(json.dumps(evaluation, indent=2))
                    if getattr(workbench, "config", Config()).features.export_video and getattr(workbench, "config", Config()).features.record_video:
                        video = await asyncio.to_thread(workbench.observer_video)
                        (root / "video.json").write_text(json.dumps(video, indent=2))
            print(canonical(dict(turn_result=workbench.session.turn_result)), flush=True)
            done.set()
        else:
            async def budget():
                await asyncio.sleep(args.wall_budget_s)
                await workbench.stop("wall-budget")
                await asyncio.to_thread(workbench.robot.close)
            if not args.replay and args.wall_budget_s is not None:
                budget_task = asyncio.create_task(budget())
            await done.wait()
    except Exception as error:
        final_status = "failed"
        infrastructure_error = str(error)
        workbench.store.event("run.infrastructure_failed", {"reason": infrastructure_error})
        if sequential and not trial_finish_attempted:
            # A sequential trial still ends at its native terminal when its robot is alive and the stop is confirmed;
            # its ended terminal's verdict then scores it (the run itself stays failed).
            trial_finish_attempted = True
            await finish_sequential_trial_after_error(workbench, done, error)
        raise
    finally:
        for task in (heartbeat_task, budget_task):
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        try:
            await runner.cleanup()
        finally:
            try:
                try:
                    if not args.replay:
                        native_turn = workbench.session.turn_result or {}
                        # Codex keeps its historical names; other agent backends use the neutral ones.
                        codex_backend = session_backend_kind(workbench.session) == "codex"
                        if native_turn.get("status") == "failed":
                            expected_limit_stop = model_budget_exhausted(workbench.session)
                            closure = None if expected_limit_stop else native_terminal_admission_stop(workbench.harness)
                            if expected_limit_stop:
                                workbench.harness.wait_stop_reason = "model_request_limit"
                                workbench.store.event("codex.expected_budget_stop" if codex_backend
                                                      else "agent.expected_budget_stop", {"turn_error":native_turn.get("error")})
                            elif closure is not None:
                                # The relay refused or cancelled the turn's model requests because the native episode
                                # had ended (compliant condition): the expected end of the turn, not infrastructure.
                                workbench.store.event("codex.expected_native_terminal_stop" if codex_backend
                                                      else "agent.expected_native_terminal_stop",
                                                      {"turn_error": native_turn.get("error"), "model_admission": closure})
                            elif final_status != "unknown" and not getattr(workbench.harness, "episode_terminal", None):
                                final_status = "failed"
                            if infrastructure_error is None and not expected_limit_stop and closure is None:
                                error = native_turn.get("error") or {}
                                detail = error.get("message") if isinstance(error, dict) else str(error)
                                infrastructure_error = (("codex_turn_failed: " if codex_backend else "agent_turn_failed: ")
                                                        + str(detail or canonical(error))[:4096])
                        violation = getattr(workbench.harness, "boundary_violation", None)
                        if isinstance(violation, dict) and infrastructure_error is None:
                            # A refused evaluator field (compliant condition) closed admission: the run is not valid.
                            infrastructure_error = "actor_boundary_violation: " + str(violation.get("location"))
                        admission_failure = getattr(workbench.harness, "admission_failure", None)
                        if isinstance(admission_failure, str) and infrastructure_error is None:
                            # The relay did not confirm closing model admission at the native terminal (compliant
                            # condition): the run stopped there and is not valid.
                            infrastructure_error = admission_failure
                        if workbench.current_unknown_actions() or workbench.harness.active_action or workbench.has_active_programs():
                            final_status = "unknown"
                        result_summary = episode_summary(workbench.store, workbench.identity,
                            workbench.session, workbench.harness, benchmark=args.benchmark,
                            final_status=final_status, started_at=started_at,
                            infrastructure_error=infrastructure_error)
                finally:
                    cleanup_report = await workbench.close()
                    if isinstance(cleanup_report, dict):
                        # Summary data is collected before closing the Store, but
                        # resource-release evidence must reflect the actual close.
                        result_summary = locals().get("result_summary", {"task_success": None, "normalized_score": None})
                        result_summary["cleanup"] = cleanup_report
                        robot_cleanup = cleanup_report.get("robot") or {}
                        if (cleanup_report.get("errors") or robot_cleanup.get("process_exit_confirmed") is False
                                or robot_cleanup.get("reader_exit_confirmed") is False):
                            result_summary["cleanup_status"] = "failed"
                            final_status = "unknown"
                        elif robot_cleanup.get("forced_termination"):
                            result_summary["cleanup_status"] = "forced_termination"
                        elif robot_cleanup.get("returncode") not in (None, 0):
                            result_summary["cleanup_status"] = "worker_exit_failed"
                        elif (robot_cleanup and robot_cleanup.get("native_close_acknowledged") is not True
                              and not robot_cleanup.get("not_started")):
                            result_summary["cleanup_status"] = "native_close_unconfirmed"
                        else:
                            result_summary["cleanup_status"] = "completed"
            finally:
                if not args.replay:
                    final_summary = locals().get("result_summary", {"task_success": None, "normalized_score": None})
                    # Resource cleanup may reveal that a nonnative stop was not
                    # confirmed. Reclassify from preserved evaluator evidence.
                    final_summary = classify_episode_result(final_summary, final_status)
                    finish_run(root, status=final_status, summary=final_summary)
