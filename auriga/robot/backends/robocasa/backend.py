"""RoboCasa365 operations above the independently owned worker transport.

The host side runs in the Auriga interpreter. It validates the run configuration, launches
``auriga.robot.backends.robocasa.worker`` under the RoboCasa interpreter (``backend.python``, working directory
``backend.root``: the RPent checkout) and forwards typed operations over the shared JSONL protocol. It holds no
simulator state and never imports robosuite, MuJoCo or RPent. Process ownership, deadlines, cancellation, the
``failure`` and ``last_activity_at`` attributes and the close exit evidence come from ``RobotProcess``.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
from types import MappingProxyType

from ....core.observation_policy import LEGACY_ACTOR_PROFILE, compliance_profile
from ..robodojo.robot_process import GPU_OOM, NativeEpisodeEnded, NativeFailure, RobotProcess
from .binding import BENCHMARK_NAME, get_robocasa_robot
from .termination import EPISODE_OVER_REFUSAL, NEUTRAL_REFUSAL, VERDICT_FILE, verdict_terminal
from . import trial as trial_protocol

# Seconds the host keeps waiting for a worker reply beyond the action's own timeout_s.
REPLY_GRACE_S = 120
# s, the upper bound the host allows one hold step of finish_trial (official_sequential); a kitchen step without camera
# observations takes a small fraction of it. The request's deadline is REPLY_GRACE_S + this x the horizon.
PADDING_STEP_TIMEOUT_S = 0.25
# Seconds a read-only query (stage preview, world-map read, mask lift) may take on the worker.
QUERY_TIMEOUT_S = 120
NATIVE_PRIMITIVES = ("robot_stages",)
MAX_TIMEOUT_S = 3600
# robocasa setting -> worker flag of the compliant condition's worker settings, passed with their value on every run.
COMPLIANT_FLAGS = {"success_check": "--success-check", "horizon": "--horizon", "cameras": "--cameras",
                   "state_record": "--state-record", "episode_identity": "--episode-identity"}
# The worker's offscreen render guard (environment.install_render_guard) raises this once a rebuilt GL context still
# leaves read buffers unwritten. The first unwritten read ("auriga render guard: robot_render_corrupted: ...") is
# recovered by the rebuild and is not evidence; only an exception-shaped or plain final line is.
RENDER_CORRUPTED_FAILURE = ("robot_render_corrupted: offscreen render returned unwritten buffers; "
                            "robot status unknown; do not replay action")
RENDER_CORRUPTED_LINE = re.compile(r"^(?:(?:backend_error|bootstrap_failed): )?(?:RuntimeError: )?robot_render_corrupted:")


def render_corrupted_signature(line):
    return "robot_render_corrupted:" if RENDER_CORRUPTED_LINE.match(line.strip()) else None


RENDER_CORRUPTED = NativeFailure("robot_render_corrupted:", RENDER_CORRUPTED_FAILURE, render_corrupted_signature,
                                 RENDER_CORRUPTED_LINE)
# The failure of a disconnected worker under the compliance profile: a fixed code, where the default text names the exit
# status and the host path of the private worker log (both stay observer evidence: the close report and the log).
WORKER_DISCONNECTED_FAILURE = "robot_worker_disconnected: robot status unknown; do not replay action"
# The worker's refusal of every execute, observe and query after the native terminal, as the host receives it (an
# exception-shaped ValueError reply; termination.EPISODE_OVER_REFUSAL or, under episode_identity instruction_only,
# NEUTRAL_REFUSAL).
EPISODE_OVER_REPLIES = frozenset("ValueError: " + code for code in (EPISODE_OVER_REFUSAL, NEUTRAL_REFUSAL))


def read_native_verdict(directory):
    """The ended verdict record the worker wrote in its run directory ``directory`` at the native terminal
    (termination.VERDICT_FILE), or None before an end and for an unreadable record. Needs no live worker."""
    try:
        verdict = json.loads((Path(directory) / VERDICT_FILE).read_text())
    except (OSError, ValueError):
        return None
    return verdict if isinstance(verdict, dict) and verdict.get("ended") is True else None


def validate_action(action):
    """Backend-native admission: RoboCasa executes only its declared stage-program primitive."""
    if action.get("type") != "BackendPrimitiveAction":
        raise ValueError("robocasa_requires_backend_primitive_action")
    if not isinstance(action.get("primitive"), str) or not isinstance(action.get("args"), dict):
        raise ValueError("invalid_backend_primitive_action")
    if action["primitive"] not in NATIVE_PRIMITIVES:
        raise ValueError(f"backend_primitive_unavailable:{action['primitive']}")
    timeout = action.get("timeout_s")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= MAX_TIMEOUT_S:
        raise ValueError("invalid_timeout_s")
    return action


class RobotBackend(RobotProcess):
    """One RoboCasa365 kitchen episode (PandaOmron) in a long-lived JSONL worker.

    ``tracking_guard`` and ``joint_replan`` are ARX X5 joint-space guards of the RoboDojo worker; the RoboCasa
    stage executor has its own measured guards and does not read them. The episode is fixed by task, split and
    seed: ``layout_id`` must be 0 and ``reset`` is refused.
    """

    validate_action = staticmethod(validate_action)
    native_failures = (GPU_OOM, RENDER_CORRUPTED)
    # Startup facts (robot/backends/factory.py backend_class): the task prompt names RoboCasa365; the default operation
    # notes are ARX X5 notes and the public task-rule catalogue and instruction overrides are RoboDojo's, so neither
    # applies to a RoboCasa task (its own public task rules are the run's robocasa.public_task_rules).
    benchmark_name = BENCHMARK_NAME
    arx_operation_notes = False
    public_task_rules = False
    # What its read-only queries disclose beyond the formal observations (core/observation_policy.py run_actor_policy):
    # world points computed from rendered depth, and the task predicates of the parity condition.
    query_disclosure = MappingProxyType({"back_project_batch": "world_map", "query_world_map": "world_map",
                                         "success_criteria": "privileged_task", "task_progress": "privileged_task"})
    # The published Harness source documents the ARX/RoboDojo tool implementation, not these tools: the actor gets no
    # /harness mount and no pointer to the staged copy (the v1 adaptation dropped that pointer as well).
    actor_harness_source = False
    # Files of a finished run a chained queue case may inherit (manifest inherit_artifact, relative to the run
    # directory): the trial's random-state snapshot of robocasa.trial_protocol='official_sequential'.
    chain_artifacts = (trial_protocol.CHAIN_ARTIFACT,)

    def __init__(self, root=None, python=None, gpu_id=None, task=None, run_dir="runs/robot", seed=None,
                 layout_id=None, observation_profile=None, tracking_guard=None, joint_replan=None, *, config=None):
        from ....core.config import Config
        config = config if config is not None else Config.load()
        backend = config.backend
        if backend.environment != "robocasa":
            raise ValueError(f"unsupported_robocasa_environment: {backend.environment}")
        self.robot_binding = get_robocasa_robot(backend.robot_model_id)
        self.root = str(Path(root if root is not None else backend.root).expanduser())
        self.python = str(Path(python if python is not None else backend.python).expanduser())
        self.gpu_id = config.run.gpu if gpu_id is None else gpu_id
        self.task = config.run.task if task is None else task
        self.seed = config.run.seed if seed is None else seed
        layout_id = config.run.layout_id if layout_id is None else layout_id
        if layout_id != 0:
            raise ValueError(f"robocasa_layout_id_unsupported: {layout_id!r}; the episode is fixed by task, split and seed")
        self.layout_id = layout_id
        observation_profile = config.features.observation_profile if observation_profile is None else observation_profile
        if observation_profile != LEGACY_ACTOR_PROFILE:
            # Calibrated and RGB-D profiles need published camera geometry and depth the worker does not produce.
            raise ValueError(f"robocasa_observation_profile_unsupported:{observation_profile}")
        self.observation_profile = observation_profile
        settings = config.robocasa
        # The run condition's compliance profile (None for the parity condition); see disconnect_failure.
        self.compliance = compliance_profile(config)
        self.split, self.assets_path, self.object_table = settings.split, settings.assets_path, settings.object_table
        self.legacy_worker_contract = settings.legacy_worker_contract
        self.legacy_task_queries = settings.legacy_task_queries
        self.legacy_navview_camera = settings.legacy_navview_camera
        self.legacy_world_maps = settings.legacy_world_maps
        # robocasa.stage_step_receipts / preview_step_estimates: per-stage native steps in the execute receipts and
        # step estimates in the previews; robocasa.speed_control / step_economy / motion_early_stop: the executor's
        # motion switches. Each is a flag only when on, so the command line of a run without them is unchanged.
        self.stage_step_receipts = settings.stage_step_receipts
        self.preview_step_estimates = settings.preview_step_estimates
        self.speed_control, self.step_economy = settings.speed_control, settings.step_economy
        self.motion_early_stop = settings.motion_early_stop
        # robocasa.carry_safety: the executor's carry safety rules, a flag only when on.
        self.carry_safety = settings.carry_safety
        # The compliant condition's worker settings; every one is passed explicitly (COMPLIANT_FLAGS).
        self.worker_settings = {name: getattr(settings, name) for name in COMPLIANT_FLAGS}
        # robocasa.trial_protocol: 'official_sequential' passes the trial flags (and only then; the independent
        # protocol's command line is unchanged). Trial k > 0 needs its predecessor's snapshot and its digest.
        self.trial_protocol = settings.trial_protocol
        run = config.run
        self.trial_index = run.trial_index
        self.trial_snapshot_in, self.trial_snapshot_in_sha256 = run.inherited_artifact, run.inherited_artifact_sha256
        if self.trial_protocol == trial_protocol.PROTOCOL:
            if type(self.trial_index) is not int or self.trial_index < 0:
                raise ValueError("robocasa_official_sequential_requires_trial_index")
            if self.trial_index > 0 and (self.trial_snapshot_in is None or self.trial_snapshot_in_sha256 is None):
                raise ValueError(f"robocasa_trial_snapshot_missing: trial {self.trial_index} needs its predecessor's "
                                 "snapshot (run.inherited_artifact) and its sha256")
        # The startup contract this backend declares to the Harness. The v1 parity text
        # (legacy_observation_contract) published the unified ARX action's cross-arm handoff policy and batch semantics
        # in the capabilities; the RoboCasa contract has a single arm and states its stage-program semantics in its own
        # startup text, so it declares neither.
        from ....core.presentation.actor_output import ARX_STAGE_EXECUTION
        self.cross_arm_handoff = settings.legacy_observation_contract
        self.stage_execution = ARX_STAGE_EXECUTION if settings.legacy_observation_contract else None
        from ....core.storage.images import image_settings
        self.image_settings = image_settings(config.images.to_dict())
        super().__init__(run_dir)

    def command(self):
        """The worker command line: identity, profile, every compliant-condition setting with its value (so the worker
        never falls back to a default of its own) and one flag per enabled legacy, receipt or motion switch."""
        command = [self.python, "-u", "-m", "auriga.robot.backends.robocasa.worker", "--task", self.task,
                   "--seed", str(self.seed), "--split", self.split, "--run-dir", str(self.run_dir),
                   "--robot-model-id", self.robot_binding.robot.robot_model_id,
                   "--observation-profile", self.observation_profile]
        if self.gpu_id is not None:
            command += ["--gpu", str(self.gpu_id)]
        for name, flag in COMPLIANT_FLAGS.items():
            command += [flag, self.worker_settings[name]]
        for flag, enabled in (("--object-table", self.object_table),
                              ("--legacy-worker-contract", self.legacy_worker_contract),
                              ("--legacy-task-queries", self.legacy_task_queries),
                              ("--legacy-navview-camera", self.legacy_navview_camera),
                              ("--legacy-world-maps", self.legacy_world_maps),
                              ("--stage-step-receipts", self.stage_step_receipts),
                              ("--preview-step-estimates", self.preview_step_estimates),
                              ("--speed-control", self.speed_control), ("--step-economy", self.step_economy),
                              ("--carry-safety", self.carry_safety),
                              ("--motion-early-stop", self.motion_early_stop)):
            if enabled:
                command.append(flag)
        if self.trial_protocol == trial_protocol.PROTOCOL:
            command += ["--trial-protocol", self.trial_protocol, "--trial-index", str(self.trial_index)]
            if self.trial_index > 0:
                command += ["--trial-snapshot-in", str(self.trial_snapshot_in),
                            "--trial-snapshot-in-sha256", str(self.trial_snapshot_in_sha256)]
        return command

    def start(self):
        if self.process is not None:
            return self.capabilities
        self.run_dir.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        project = str(Path(__file__).resolve().parents[4])
        # The worker pins MuJoCo EGL itself from --gpu and clears CUDA_VISIBLE_DEVICES (robosuite's EGL check).
        environment.update(AURIGA_IMAGE_SETTINGS=json.dumps(self.image_settings), PYTHONDONTWRITEBYTECODE="1",
                           MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
                           PYTHONPATH=os.pathsep.join((project, self.root, environment.get("PYTHONPATH", ""))))
        if self.assets_path:
            environment["ROBOCASA_ASSETS_PATH"] = str(Path(self.assets_path).expanduser())
        if self.trial_protocol == trial_protocol.PROTOCOL:
            # The worker's hash seed and numeric threads of a sequential trial (trial.TRIAL_ENVIRONMENT): string-hash
            # ordered metadata lists and the float summation order then repeat across processes. Set at exec time;
            # the worker refuses another hash seed and records all of them in its snapshot.
            environment.update(trial_protocol.TRIAL_ENVIRONMENT)
        return self.start_process(self.command(), cwd=self.root, environment=environment)

    def _episode_request(self, operation, payload=None, **options):
        """One execute, observe or query request. The worker refuses each of them once its episode ended at the native
        terminal; that reply raises NativeEpisodeEnded with the ended terminal of the verdict record, so the Harness
        processes the terminal also when the progress message and the receipt that carried it never arrived (their
        request's reply deadline expired first). A refusal without a readable record still ends the episode."""
        try:
            return self._request(operation, payload, **options)
        except RuntimeError as error:
            if str(error) not in EPISODE_OVER_REPLIES:
                raise
            raise NativeEpisodeEnded(self.recorded_terminal() or {"ended": True}, str(error)) from None

    def observe(self):
        with self.operation_lock:
            return self._episode_request("observe")

    def query(self, name, args=None):
        """Read-only query the worker declares in capabilities.backend_queries; never steps physics."""
        with self.operation_lock:
            return self._episode_request("query", {"name": name, "args": dict(args or {})}, timeout=QUERY_TIMEOUT_S)

    def execute(self, action, progress_callback=None, cancel_flag=None):
        validate_action(action)
        with self.operation_lock:
            return self._episode_request("execute", action, timeout=action["timeout_s"] + REPLY_GRACE_S,
                                         progress=progress_callback, cancel=cancel_flag)

    def disconnect_failure(self, exit_code):
        """Under the compliance profile the neutral WORKER_DISCONNECTED_FAILURE, which names no host path; the
        historical text otherwise."""
        return WORKER_DISCONNECTED_FAILURE if self.compliance else super().disconnect_failure(exit_code)

    def preview_batch(self, action):
        # Stage programs are previewed by the read-only preview_stages query; there is no unified batch planner.
        raise ValueError("motion_preview_unavailable_for_backend")

    def validate_reset(self, seed=0, layout_id=0):
        raise ValueError("robocasa_reset_disabled_in_evaluation")

    def reset(self, seed=0, layout_id=0):
        raise ValueError("robocasa_reset_disabled_in_evaluation")

    def evaluate(self, final_check=True):
        """Privileged native judgment. Harness must never publish it to actor tools."""
        with self.operation_lock:
            return self._request("evaluate", {"final_check": bool(final_check)})

    def observer_snapshot(self):
        with self.operation_lock:
            return self._request("observer_snapshot")

    @property
    def sequential_trial(self):
        """Whether this episode is one trial of the official sequential protocol (robocasa.trial_protocol)."""
        return self.trial_protocol == trial_protocol.PROTOCOL

    @staticmethod
    def finish_trial_timeout_s(native_step_limit):
        """s the host allows finish_trial for a horizon of ``native_step_limit`` steps: REPLY_GRACE_S plus
        PADDING_STEP_TIMEOUT_S per step (0 steps for an unknown limit). The evaluation queue extends a stopping
        gateway's grace by it (factory.trial_finish_timeout_s)."""
        steps = native_step_limit if type(native_step_limit) is int and native_step_limit > 0 else 0
        return REPLY_GRACE_S + PADDING_STEP_TIMEOUT_S * steps

    def finish_trial(self, cause=None):
        """Observer end of an official_sequential trial (the worker's finish_trial): the hold action until the native
        terminal when the actor stopped before it; ``{episode_terminal, trial}``. Never actor-visible. Its deadline
        is finish_trial_timeout_s of the horizon; padding progress counts as worker activity. Refused before the
        worker is ready (its kitchen and the trial's reset exist only then)."""
        if not self.sequential_trial:
            raise ValueError("robocasa_trial_finish_requires_official_sequential")
        if self.process is None or self.capabilities is None:
            raise ValueError("robocasa_trial_finish_requires_a_ready_worker")
        limit = ((self.capabilities or {}).get("action_budget") or {}).get("native_step_limit")
        with self.operation_lock:
            return self._request("finish_trial", {"cause": cause}, timeout=self.finish_trial_timeout_s(limit))

    def record(self, enabled=True):
        """Observer recording of the agentview at every observation; never actor-visible."""
        with self.operation_lock:
            return self._request("record", {"enabled": bool(enabled)})

    def save_video(self):
        with self.operation_lock:
            return self._request("save_video")

    # The verdict record of a worker directory, for owners without a backend instance (factory.recorded_native_verdict).
    read_native_verdict = staticmethod(read_native_verdict)

    def native_verdict(self):
        """The worker's private verdict record (robocasa.success_check='every_step'): the ended terminal it wrote in
        its run directory at the native terminal, before anything else, with the success-check and horizon settings
        and the time; None before an end or for an unreadable record. It needs no live worker. Observer only."""
        return read_native_verdict(self.run_dir)

    def recorded_terminal(self):
        """The ended native terminal of the verdict record (termination.TERMINAL_KEYS), or None without a record."""
        return verdict_terminal(self.native_verdict())
