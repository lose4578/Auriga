"""RoboCasa365 native worker: one PandaOmron kitchen episode behind the shared JSONL worker protocol.

Run with the RoboCasa interpreter (``backend.python``) as ``python -u -m auriga.robot.backends.robocasa.worker``.
The worker owns the robosuite/MuJoCo kitchen (through the RPent facade adapter in ``environment.py``) and the
native stage executor (``motion.py``, ``stages.py``). Physical commands arrive as ``BackendPrimitiveAction``
(primitive ``robot_stages``) through ``execute``; stage previews and perception arrive through ``query`` and never
step physics. Evaluator success is published only in ``episode_terminal`` and ``evaluate``, which the Harness keeps
out of actor-visible receipts.

The compliant condition's switches (``--success-check``, ``--horizon``, ``--cameras``, ``--state-record``,
``--episode-identity``; the host passes every one explicitly) select when the success predicate is read and the
episode ends (``termination.py``), the camera table, the worker's own observation record (``observation_record.py``,
``world_maps.py``) and what the replies disclose about the episode. The receipt switches ``--stage-step-receipts``
(per-stage native steps in execute receipts) and ``--preview-step-estimates`` (step estimates in previews) and the
motion switches ``--speed-control`` (per-stage speed_preset / speed_scale on arm stages), ``--step-economy`` (the
executor's step savings), ``--carry-safety`` (the carry gate, the grip-shift stop of carrying base stages, the carry
yaw-rate cap, guard readings in every control step, partial losses, grasp reports and twists that never ratchet on a held
object) and ``--motion-early-stop`` (the slow-progress stop of arm motions and the twist ratchet receipts) are passed
only when on; without them receipts, previews and the executor's motion are exactly as before.

``--trial-protocol official_sequential`` (with ``--trial-index`` and, after trial 0, ``--trial-snapshot-in`` and its
``--trial-snapshot-in-sha256``; the host passes them only under that protocol) makes the episode one trial of the
official openpi loop (``trial.py``): the kitchen is the official gym environment built as that loop builds it
(``environment.OfficialKitchen``), the predecessor trial's random state is restored before the trial's single reset, the
trial's own state is written after its last ``env.step``, and ``finish_trial`` steps the hold action until the native
terminal when the actor stopped before it. None of it reaches the actor: capabilities, observations, receipts and
replies are the compliant condition's.

Module-level imports are the standard library, ``auriga.core`` and ``auriga.robot``; numpy, PIL, robosuite, MuJoCo
and RPent load inside the adapter, so this module imports and speaks the protocol under the RoboCasa interpreter
(Python 3.10). The ``--legacy-*`` switches reproduce the non-compliant behaviour of the v1 release for parity runs only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import functools
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import threading
import traceback
import uuid

from auriga.core.observation_policy import LEGACY_ACTOR_PROFILE, PRIVILEGED_FIELDS
from auriga.robot.backends.robocasa import trial as trial_protocol
from auriga.robot.backends.robocasa.binding import CAMERA_SETS, STEP_DOMAIN, get_robocasa_robot
from auriga.robot.backends.robocasa.environment import SPLITS
from auriga.robot.backends.robocasa.termination import (BUDGET_SOURCES, EPISODE_OVER_REFUSAL, HORIZONS,
                                                        NATIVE_STEP_LIMIT, NATIVE_SUCCESS, NEUTRAL_REFUSAL,
                                                        NEUTRAL_STOP_REASON, SUCCESS_CHECKS, VERDICT_FILE,
                                                        NativeEpisodeOver, latched_terminal, official_horizon,
                                                        registry_horizon)
from auriga.robot.backends.robodojo.worker_protocol import WIRE_PREFIX, serve_worker

BINDING = get_robocasa_robot()
ROBOT_MODEL_ID = BINDING.robot.robot_model_id
TORSO_JOINT = "mobilebase0_joint_torso_height"
# Native control: one stage-program primitive and its scratch preview.
NATIVE_PRIMITIVES = ("robot_stages",)
NATIVE_QUERIES = ("preview_stages",)
# --legacy-world-maps: RPent's depth-derived world-map reads (frozen contracts in robocasa_tools.json).
PERCEPTION_QUERIES = ("back_project_batch", "query_world_map")
# --legacy-task-queries: privileged task predicates (v1 features.backend_privileged_info).
PRIVILEGED_QUERIES = ("success_criteria", "task_progress")
# --object-table: the harness lifts SAM masks of an actor image to 3-D on the world map of the same sim_step.
# Internal: the actor reaches it only through the harness tool object_table.
OBJECT_TABLE_QUERIES = ("lift_masks",)
OBJECT_TABLE_SOURCE = "sam31_text_masks+rpent_world_map"
# The same lift on the worker's own observation record (--state-record observation_v1).
OBJECT_TABLE_RECORD_SOURCE = "sam31_text_masks+rendered_depth_world_map"
STATE_RECORDS = ("none", "observation_v1")
EPISODE_IDENTITIES = ("full", "instruction_only")
TRIAL_PROTOCOLS = ("independent", trial_protocol.PROTOCOL)
# finish_trial reports padding progress to the host every this many hold steps (activity, not actor-visible).
PADDING_PROGRESS_STEPS = 100
# Keys dropped from stage results and query payloads: every field the Harness forbids in actor receipts, plus the
# success flags RoboCasa's own result dicts may carry. Stage results never need them.
FORBIDDEN_RESULT_FIELDS = PRIVILEGED_FIELDS | {"success", "task_progress", "robocasa_terminated"}
# The worker's own request codes: the text of every ValueError the worker raises because it refuses a request or
# cannot evaluate a stage of it (worker.py, stages.py, world_maps.py, object_lift.py, motion.py), a code optionally
# followed by ':' and request detail. Under --episode-identity instruction_only they are the only exception texts a
# reply, a receipt reason or a stage reason carries (test_robocasa_compliant_worker checks every raise site).
REQUEST_CODE = re.compile(
    r"(?:robocasa_requires_backend_primitive_action|backend_primitive_unavailable|backend_query_unavailable"
    r"|invalid_stage_field|stages_must_be_list_of_1_to_\d+|stage_\d+_unknown_kind"
    r"|stage_\d+_give_position_m_or_target_px_not_both|stage_\d+_target_px_unresolved|unsupported_stage_kind"
    r"|jaw_axis_parallel_to_approach|reach_search\.too_many_candidates"
    r"|(?:articulation_probe|clearance_evidence|program_preview_actions|carry_grip_shift_stop|arm_carry_profile|speed_control"
    r"|carry_safety)_not_enabled|invalid_camera|invalid_world_map_argument|unexpected_world_map_arguments|invalid_ring_px"
    r"|invalid_self_exclusion_m|invalid_lift_masks_request|invalid_mask|mask_shape_mismatch"
    r"|robocasa_reset_disabled_in_evaluation|motion_preview_unavailable_for_backend"
    rf"|{EPISODE_OVER_REFUSAL}|{NEUTRAL_REFUSAL})(?::.*)?", re.DOTALL)


def _json_safe(value):
    import numpy as np
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items() if str(key) not in FORBIDDEN_RESULT_FIELDS}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return round(value, 5) if math.isfinite(value) else None
    if isinstance(value, (int, str)) or value is None:
        return value
    return str(value)


class RobotWorkerError(RuntimeError):
    """A neutral reply for an exception raised by simulator or worker code under --episode-identity instruction_only:
    the reply names the operation only; the traceback stays in the worker log."""


def _declared_native_failure(error):
    """Exceptions the host classifies as retryable native failures by their fixed shape: a GPU out-of-memory error
    (its type name) or the render guard's robot_render_corrupted text. The host replaces both with its own fixed
    failure text, so they pass through unchanged."""
    return type(error).__name__ == "OutOfMemoryError" or str(error).startswith("robot_render_corrupted:")


def request_code(error):
    """Whether ``error`` is one of the worker's own request codes: a plain ValueError (no subclass) whose whole text
    matches REQUEST_CODE. Any other ValueError comes from simulator, numpy, motion or other code."""
    return type(error) is ValueError and REQUEST_CODE.fullmatch(str(error)) is not None


def neutral_text(error, operation):
    """The text a reply may carry for ``error`` under --episode-identity instruction_only: its own text when it is a
    request code, else ``robot_worker_error:<operation>`` with the traceback written to the worker log."""
    if request_code(error):
        return str(error)
    traceback.print_exception(type(error), error, error.__traceback__, file=sys.stderr)
    return f"robot_worker_error:{operation}"


def _replies(operation):
    """Under --episode-identity instruction_only, an exception that leaves ``operation`` other than one of the worker's
    request codes (request_code), a neutral RobotWorkerError or a declared native failure becomes a RobotWorkerError
    naming only the operation; the traceback stays in the worker log. This includes every other ValueError (numpy,
    simulator, motion and preview code raise them too). A NativeEpisodeOver never leaves an operation (the stage
    runner reports it), so one that did is neutralised too."""
    def decorate(method):
        @functools.wraps(method)
        def reply(self, *args, **kwargs):
            if not self.neutral_errors:
                return method(self, *args, **kwargs)
            try:
                return method(self, *args, **kwargs)
            except RobotWorkerError:
                raise
            except Exception as error:
                if request_code(error) or _declared_native_failure(error):
                    raise
                raise RobotWorkerError(neutral_text(error, operation) + ": the worker raised an exception; details "
                                       "are in the worker log") from None
        return reply
    return decorate


def _json_safe_progress(progress):
    import numpy as np
    out = {}
    for key, value in (progress or {}).items():
        if isinstance(value, (bool, np.bool_)):
            out[str(key)] = bool(value)
        elif isinstance(value, (int, np.integer)):
            out[str(key)] = int(value)
        elif isinstance(value, (float, np.floating)) and math.isfinite(float(value)):
            out[str(key)] = round(float(value), 4)
    return out


class RoboCasaAdapter:
    """Native operations on the worker thread; the protocol thread only queues requests and cancellations."""

    # task -> horizon of the installed RoboCasa's dataset registry (--horizon official); checked against horizons.json.
    horizon_registry = staticmethod(registry_horizon)

    def __init__(self, args):
        self._configure(args)
        from .environment import (RENDER_ENVIRONMENT_KEYS, OfficialKitchen, RPentKitchen, configure_render_device,
                                  install_render_guard, render_environment)
        inherited = {key: os.environ.get(key) for key in RENDER_ENVIRONMENT_KEYS}
        configure_render_device(args.gpu)
        # After pinning: robosuite's binding_utils asserts on CUDA_VISIBLE_DEVICES at import.
        self.render_guard = install_render_guard()
        # Also after pinning (the registry imports robocasa, hence robosuite), and before the kitchen is built.
        self._resolve_horizon()
        # official_sequential: the stack and the predecessor's snapshot are checked before anything is built.
        snapshot_in = self._prepare_trial() if self.trial_protocol == trial_protocol.PROTOCOL else None
        kitchen = None
        try:
            if self.trial_protocol == trial_protocol.PROTOCOL:
                kitchen = OfficialKitchen.open(self.task, self.split, self.seed)
            else:
                kitchen = RPentKitchen.open(self.task, self.split, self.seed)
        finally:  # Logged even when the first render fails during environment creation.
            print("auriga render environment: " + json.dumps(
                render_environment(inherited, getattr(kitchen, "facade", None)), default=str), file=sys.stderr, flush=True)
        if snapshot_in is not None:
            # Between the construction (with its reset #0) and the trial's reset; nothing in between draws.
            kitchen.restore(snapshot_in["states"], self.trial_snapshot_in_sha256)
        # The episode's reset: RPent's primitive constructor (the kitchen's second reset; its env client reset it once
        # when it connected), or the official gym environment's reset (the official loop's reset k+1).
        kitchen.reset(self.directory, world_maps=self.legacy_world_maps)
        from .motion import MotionExecutor
        from .stages import StageRunner
        motion = MotionExecutor(kitchen.facade, kitchen.env)
        self._attach(kitchen, motion, StageRunner(motion))
        if self.trial_protocol == trial_protocol.PROTOCOL:
            self._install_trial_signal_handler()

    def _configure(self, args):
        """Validated worker settings from the command line; touches no simulator, RPent or model."""
        self.args = args
        self.binding = get_robocasa_robot(getattr(args, "robot_model_id", ROBOT_MODEL_ID))
        self.directory = Path(args.run_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.task, self.seed, self.split = args.task, int(args.seed), args.split
        if args.observation_profile != LEGACY_ACTOR_PROFILE:
            # Calibrated and RGB-D profiles need published camera geometry and depth the worker does not produce.
            raise ValueError(f"robocasa_observation_profile_unsupported:{args.observation_profile}")
        self.observation_profile = args.observation_profile
        self.legacy_worker_contract = bool(args.legacy_worker_contract)
        self.legacy_task_queries = bool(args.legacy_task_queries)
        self.legacy_world_maps = bool(args.legacy_world_maps)
        self.object_table = bool(args.object_table)
        self.success_check, self.horizon, self.camera_set = args.success_check, args.horizon, args.cameras
        self.state_record, self.episode_identity = args.state_record, args.episode_identity
        for name, value, choices in (("success_check", self.success_check, SUCCESS_CHECKS),
                                     ("horizon", self.horizon, HORIZONS), ("cameras", self.camera_set, CAMERA_SETS),
                                     ("state_record", self.state_record, STATE_RECORDS),
                                     ("episode_identity", self.episode_identity, EPISODE_IDENTITIES)):
            if value not in choices:
                raise ValueError(f"invalid_robocasa_worker_setting:{name}:{value}")
        # World maps come from RPent's record (parity) or from the worker's own observation record.
        self.world_maps = self.legacy_world_maps or self.state_record == "observation_v1"
        if self.object_table and not self.world_maps:
            raise ValueError("robocasa_object_table_requires_legacy_world_maps_or_state_record_observation_v1")
        if self.legacy_world_maps and self.state_record != "none":
            raise ValueError("robocasa_legacy_world_maps_excludes_state_record")
        if self.legacy_world_maps and self.camera_set != "rpent_v1":
            raise ValueError("robocasa_legacy_navview_camera_and_world_maps_require_rpent_v1_cameras")
        if self.success_check == "every_step" and (self.legacy_task_queries or self.legacy_world_maps):
            # Both read RPent's success check outside the step wrapper.
            raise ValueError("robocasa_every_step_success_check_excludes_legacy_task_queries_and_world_maps")
        if self.horizon == "official" and self.success_check != "every_step":
            raise ValueError("robocasa_official_horizon_requires_every_step_success_check")
        if self.episode_identity == "instruction_only" and self.legacy_worker_contract:
            raise ValueError("robocasa_instruction_only_identity_excludes_legacy_worker_contract")
        # robocasa.speed_control / step_economy / carry_safety / motion_early_stop: the native executor's motion
        # switches (bound in _attach).
        self.speed_control = bool(getattr(args, "speed_control", False))
        self.step_economy = bool(getattr(args, "step_economy", False))
        self.carry_safety = bool(getattr(args, "carry_safety", False))
        self.motion_early_stop = bool(getattr(args, "motion_early_stop", False))
        self._configure_trial(args)
        self.cameras = self.binding.camera_table(bool(args.legacy_navview_camera), self.camera_set)
        self.camera_ids = [camera_id for camera_id, _native in self.cameras]
        # instruction_only: exception text from simulator or worker code never reaches a reply (see _replies).
        self.neutral_errors = self.episode_identity == "instruction_only"
        # H env.step calls (None: no limit), set by _resolve_horizon.
        self.step_limit = None
        # robocasa.stage_step_receipts: every execute stage row reports the env.step calls it spent, by part.
        # robocasa.preview_step_estimates: preview_stages estimates the env.step calls of every stage (step_costs.py).
        # Both off (the default): the receipts and previews of v1.
        self.stage_step_receipts = bool(args.stage_step_receipts)
        self.preview_step_estimates = bool(args.preview_step_estimates)
        # step_idx -> camera centres and robot pose at that world map's capture (see _record_map)
        self._maps = {}

    def _configure_trial(self, args):
        """The trial protocol settings (``--trial-protocol``, ``--trial-index``, ``--trial-snapshot-in`` and its
        ``--trial-snapshot-in-sha256``); arguments of an older host default to the independent protocol. Refusals
        before anything is built: official_sequential needs the official success semantics and horizon and none of the
        legacy reads, the official cameras (the official client renders only those), a trial index, and after trial 0
        a predecessor snapshot with its digest; the independent protocol takes none of the trial arguments."""
        self.trial_protocol = getattr(args, "trial_protocol", "independent") or "independent"
        self.trial_index = getattr(args, "trial_index", None)
        self.trial_snapshot_in = getattr(args, "trial_snapshot_in", None)
        self.trial_snapshot_in_sha256 = getattr(args, "trial_snapshot_in_sha256", None)
        # Set at attach under official_sequential: the trial record (observer only), the snapshot written, the state
        # after the last step, the padding record and the snapshot write lock.
        self.trial = self.trial_snapshot = self.trial_finished = self.trial_stack = self._trial_snapshot_in = None
        self._rng_after_step = None
        self._padding_start = None
        # Re-entrant: the SIGTERM handler runs on the main thread, possibly inside a write it interrupted.
        self._trial_lock = threading.RLock()
        if self.trial_protocol not in TRIAL_PROTOCOLS:
            raise ValueError(f"invalid_robocasa_worker_setting:trial_protocol:{self.trial_protocol}")
        if self.trial_protocol != trial_protocol.PROTOCOL:
            if any(value is not None for value in (self.trial_index, self.trial_snapshot_in,
                                                   self.trial_snapshot_in_sha256)):
                raise ValueError("robocasa_trial_arguments_require_official_sequential")
            return
        if self.success_check != "every_step" or self.horizon != "official":
            raise ValueError("robocasa_official_sequential_requires_every_step_success_check_and_official_horizon")
        if self.legacy_world_maps or self.legacy_task_queries or self.legacy_worker_contract:
            raise ValueError("robocasa_official_sequential_excludes_legacy_reads")
        if self.camera_set != "official_v1":
            raise ValueError("robocasa_official_sequential_requires_official_v1_cameras")
        if type(self.trial_index) is not int or self.trial_index < 0:
            raise ValueError(f"robocasa_official_sequential_requires_trial_index:{self.trial_index!r}")
        if self.trial_index == 0 and (self.trial_snapshot_in is not None or self.trial_snapshot_in_sha256 is not None):
            raise ValueError("robocasa_trial_0_takes_no_predecessor_snapshot")
        if self.trial_index > 0 and (self.trial_snapshot_in is None or self.trial_snapshot_in_sha256 is None):
            raise ValueError(f"robocasa_trial_snapshot_missing: trial {self.trial_index} needs its predecessor's "
                             "snapshot and its sha256")

    def _prepare_trial(self, environ=None, hash_randomization=None):
        """official_sequential, before the kitchen is built: refuse a reseed and a stack on which the restored state
        would not be the official loop's (trial.check_official_stack), record the stack, and verify and copy the
        predecessor's snapshot (trial k > 0). Returns that snapshot, or None for trial 0. ``environ`` and
        ``hash_randomization`` default to this process's (os.environ, sys.flags.hash_randomization)."""
        environ = os.environ if environ is None else environ
        hash_randomization = sys.flags.hash_randomization if hash_randomization is None else hash_randomization
        if environ.get("RLDX_RESET_SEED"):
            # RPent's facade would reseed every random state at reset: the parity path, never this protocol's.
            raise ValueError("robocasa_official_sequential_refuses_RLDX_RESET_SEED")
        if environ.get("PYTHONHASHSEED") != "0" or hash_randomization:
            # The hash seed is fixed at interpreter start (RobotBackend.start sets it), never from inside.
            raise ValueError("robocasa_official_sequential_requires_PYTHONHASHSEED_0")
        self.trial_stack = trial_protocol.stack_identity(environ)
        trial_protocol.check_official_stack(self.trial_stack)
        if self.trial_index == 0:
            return None
        snapshot, _digest = trial_protocol.verify_predecessor(
            self.trial_snapshot_in, self.trial_snapshot_in_sha256, task=self.task, split=self.split, seed=self.seed,
            trial_index=self.trial_index, stack=self.trial_stack)
        # The run keeps the state it started from, so it can be replayed and audited without the predecessor's run.
        shutil.copyfile(self.trial_snapshot_in, self.directory / trial_protocol.SNAPSHOT_IN_FILE)
        self._trial_snapshot_in = snapshot
        return snapshot

    def _resolve_horizon(self):
        """--horizon official: H from the installed dataset registry, refused unless it equals the pinned table; a
        mismatch raises before any step (a real worker resolves it before the kitchen is built)."""
        self.step_limit = official_horizon(self.task, self.horizon_registry) if self.horizon == "official" else None

    def _attach(self, kitchen, motion, stages):
        """Bind the reset kitchen and its native stage executor; native steps count from here on. An enabled motion
        switch (--speed-control, --step-economy, --carry-safety, --motion-early-stop) is set on the executor; a switch
        that is off leaves it untouched."""
        if self.horizon == "official" and self.step_limit is None:
            self._resolve_horizon()                                   # a worker attached to a given kitchen
        for name in ("speed_control", "step_economy", "carry_safety", "motion_early_stop"):
            if getattr(self, name, False):
                setattr(motion, name, True)
        self.kitchen, self.facade, self.env = kitchen, kitchen.facade, kitchen.env
        self.motion, self.stages = motion, stages
        if self.neutral_errors:
            # The stage the native terminal stopped reads like any other stopped stage (names no episode end), and a
            # stage that fails when evaluated keeps only a request code (stages.StageRunner).
            stages.episode_over_reason = NEUTRAL_STOP_REASON
            stages.argument_error_text = functools.partial(neutral_text, operation="execute")
        self.native_steps = 0
        # --success-check every_step: the native terminal reason once the episode is over, and the step of the first
        # success; the progress callback of the running program (the ended terminal is published on it at once).
        self.episode_over = self.first_success_step = None
        self._progress = None
        if self.trial_protocol == trial_protocol.PROTOCOL:
            self._attach_trial(kitchen)
        self._count_steps()
        if self.stage_step_receipts:
            # The stage runner reads this counter at every stage start; an executor that attributes its steps
            # (MotionExecutor.spending) also counts them by part.
            stages.step_counter = lambda: self.native_steps
            if callable(getattr(motion, "spending", None)):
                motion.step_parts = {}
        if self.preview_step_estimates:
            stages.step_estimates = True                              # preview rows add estimated_native_steps
        self.recording, self.recorded_frames = False, []
        self.task_language = self.env.get_task_language() or ""
        self.versions = None if self.legacy_worker_contract else self._versions()
        self.observation_record = None
        if self.state_record == "observation_v1":
            from .observation_record import ObservationRecord
            self.observation_record = ObservationRecord(self.directory / "observation-record", self.cameras,
                                                        kitchen.camera_frame, kitchen.image_size)
        self._dump_state({"action": "initial_observation"}, None)

    def _count_steps(self):
        """Wrap env.step, the worker's only stepping call (termination.py): refuse every step once the episode is over,
        count, step, then apply the run's success check and step limit. With --success-check action_end and no
        horizon it only counts, as in v1."""
        step = self.env.step

        def counted(action):
            if self.episode_over is not None:
                raise NativeEpisodeOver(self.episode_over)                 # refused before stepping
            self.native_steps += 1
            result = self._native("native_step", step, action)
            success = self.success_check == "every_step" and self._native("success_check", self.kitchen.check_success)
            if self.trial is not None:
                # official_sequential: the random state after this step (and its success check, which draws none),
                # for a snapshot written when no later step completes (signal, owner lost).
                self._rng_after_step = self._native("rng_state", self.kitchen.raw_rng_states)
            if success:
                # The official order: one env._check_success() after the env.step; the first True ends the episode.
                self.first_success_step = self.native_steps
                self._end_episode(NATIVE_SUCCESS)
            elif self.step_limit is not None and self.native_steps >= self.step_limit:
                self._end_episode(NATIVE_STEP_LIMIT)
            if self.episode_over is not None:
                raise NativeEpisodeOver(self.episode_over)
            return result
        self.env.step = counted

    def _native(self, site, function, *args):
        """Call simulator code at ``site``. Under neutral errors an exception it raises becomes a RobotWorkerError
        naming the site (the traceback goes to the worker log), except the native failures the host classifies."""
        if not self.neutral_errors:
            return function(*args)
        try:
            return function(*args)
        except Exception as error:
            if isinstance(error, NativeEpisodeOver) or _declared_native_failure(error):
                raise
            traceback.print_exception(type(error), error, error.__traceback__, file=sys.stderr)
            raise RobotWorkerError(f"robot_native_error:{site}: simulator code raised an exception; "
                                   "details are in the worker log") from None

    def _end_episode(self, reason):
        """The native terminal under --success-check every_step: latch it, publish the ended terminal on the running
        program's progress channel at once (before the program returns or anything renders), then write the private
        verdict record. Neither delivery depends on the other; the final receipt carries the same terminal."""
        self.episode_over = reason
        terminal = self.terminal()
        if self.trial is not None:
            # official_sequential: the random state right after the last env.step, before anything else can fail.
            self._write_trial_snapshot("episode_end")
        if self._progress is not None:
            try:
                self._progress({"episode_terminal": terminal})
            except Exception:
                traceback.print_exc(file=sys.stderr)
        try:
            verdict = dict(terminal, success_check=self.success_check, horizon=self.horizon,
                           recorded_at=datetime.now(timezone.utc).isoformat())
            path = self.directory / VERDICT_FILE
            temporary = path.with_name("." + path.name + ".tmp")
            temporary.write_text(json.dumps(verdict, indent=1))
            os.replace(temporary, path)
        except Exception:
            traceback.print_exc(file=sys.stderr)

    # ---- the official sequential trial protocol (trial.py); observer only, nothing of it reaches the actor ----

    def _attach_trial(self, kitchen):
        """The trial record of an official_sequential episode, and the random state the reset left (the snapshot of a
        trial that ends before its first step)."""
        snapshot_in = self._trial_snapshot_in or {}
        self.trial = {"protocol": trial_protocol.PROTOCOL, "trial_index": self.trial_index,
                      "official_reset_ordinal": trial_protocol.official_reset_ordinal(self.trial_index),
                      "resets_in_process": getattr(kitchen, "resets_in_process", None),
                      "snapshot_in_sha256": self.trial_snapshot_in_sha256 if self.trial_index else None,
                      "snapshot_in_kind": snapshot_in.get("kind"),
                      "construction": getattr(kitchen, "construction", None)}
        self._rng_after_step = kitchen.raw_rng_states()

    def _write_trial_snapshot(self, kind, raw_states=None):
        """Write this trial's snapshot (trial.SNAPSHOT_FILE) of ``kind`` from ``raw_states`` (default: the state after
        the last completed step). An episode_end snapshot is final; a best-effort one (unended_close, signal,
        owner_lost) is written only while none exists. Returns the snapshot record, or None when nothing was written.
        Never raises: a failed write is logged (the successor is then refused for want of a snapshot)."""
        with self._trial_lock:
            if self.trial_snapshot is not None:
                return None
            try:
                states = trial_protocol.encode_states(*(raw_states or self._rng_after_step))
                padding = 0 if self._padding_start is None else self.native_steps - self._padding_start
                snapshot = {"schema": trial_protocol.SCHEMA, "protocol": trial_protocol.PROTOCOL, "task": self.task,
                            "split": self.split, "seed": self.seed, "trial_index": self.trial_index,
                            "official_reset_ordinal": self.trial["official_reset_ordinal"], "kind": kind,
                            "ended": self.episode_over is not None, "reason": self.episode_over,
                            "native_steps": self.native_steps, "actor_steps": self.native_steps - padding,
                            "padding_steps": padding, "native_step_limit": self.step_limit, "states": states,
                            "stack": self.trial_stack, "snapshot_in_sha256": self.trial["snapshot_in_sha256"],
                            "written_at": datetime.now(timezone.utc).isoformat()}
                digest = trial_protocol.write_snapshot(self.directory, snapshot)
            except Exception:
                traceback.print_exc(file=sys.stderr)
                return None
            self.trial_snapshot = {"kind": kind, "sha256": digest, "native_steps": self.native_steps,
                                   "ended": snapshot["ended"]}
            return self.trial_snapshot

    def trial_record(self):
        """The observer record of this trial: the trial record, the snapshot written (kind, sha256, native_steps) and
        the padding of finish_trial."""
        return dict(self.trial, snapshot_out=self.trial_snapshot, padding=(self.trial_finished or {}).get("padding"))

    def finish_trial(self, progress=None, cause=None):
        """End an official_sequential trial as the official loop's episode ends: when the actor stopped before the
        native terminal, step the hold action (MotionExecutor.hold_action: zero arm, base and torso deltas, the last
        gripper command, base_mode -1) through the counted env.step, with the per-step success check and the horizon,
        until the terminal; a success while holding is the trial's success. The verdict record and the snapshot are
        written at that terminal. Idempotent; refused under the independent protocol. ``cause`` (the host's stop
        reason) is recorded. Returns ``{episode_terminal, trial}`` (observer only: the host's Harness reads it, never
        the actor, so its errors keep their text; the host records only their type)."""
        if self.trial is None:
            raise ValueError("robocasa_trial_finish_requires_official_sequential")
        if self.trial_finished is not None:
            return {"episode_terminal": self.terminal(), "trial": self.trial_record()}
        progress = progress or (lambda update: None)
        start = self.native_steps
        padding = {"cause": cause, "start_step": start, "steps": 0, "executed": self.episode_over is None,
                   "success": False, "first_success_step": None, "action": None}
        if self.episode_over is None:
            action = self.motion.hold_action()
            padding["action"] = {"layout": "arm_osc_delta(6), gripper, base_velocity(3), torso_delta, base_mode",
                                 "values": [round(float(value), 6) for value in action]}
            self._padding_start = start
            progress({"phase": "padding", "executed_steps": 0})
            while self.episode_over is None:
                try:
                    self.env.step(action)
                except NativeEpisodeOver:
                    break
                if (self.native_steps - start) % PADDING_PROGRESS_STEPS == 0:
                    progress({"phase": "padding", "executed_steps": self.native_steps - start})
            padding.update(steps=self.native_steps - start, success=self.first_success_step is not None,
                           first_success_step=self.first_success_step)
        self.trial_finished = {"padding": padding}
        return {"episode_terminal": self.terminal(), "trial": self.trial_record()}

    def owner_lost(self):
        """The worker protocol's hook when the owner's input pipe closes (the process exits right after): a
        best-effort snapshot of the state after the last completed step, if none was written."""
        if self.trial is not None:
            self._write_trial_snapshot("owner_lost")

    def _install_trial_signal_handler(self):
        """On SIGTERM (the host's forced stop) write a best-effort snapshot, then terminate as SIGTERM would."""
        def terminate(signum, frame):
            self._write_trial_snapshot("signal")
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)
        try:
            signal.signal(signal.SIGTERM, terminate)
        except ValueError:          # not the main thread (an in-process caller); the close and EOF paths still write
            pass

    def _versions(self):
        """Simulator-stack identities for provenance; the actor presentation strips them."""
        import importlib.metadata
        import subprocess
        versions = {}
        for package in ("robocasa", "robosuite", "mujoco"):
            try:
                versions[package] = importlib.metadata.version(package)
            except Exception:
                versions[package] = None
        try:  # The worker runs in backend.root, the RPent checkout.
            versions["rpent_commit"] = subprocess.run(["git", "-C", os.getcwd(), "rev-parse", "HEAD"], text=True,
                                                      capture_output=True, timeout=10, check=True).stdout.strip() or None
        except Exception:
            versions["rpent_commit"] = None
        return versions

    def _dump_state(self, command, result):
        """One observation record after every action (and at the start): RPent's EnvState with --legacy-world-maps,
        the worker's own record with --state-record observation_v1, nothing otherwise."""
        if self.legacy_world_maps:
            step_idx = self.kitchen.record(command, result)
        elif self.observation_record is not None:
            step_idx = self._native("observation_record", self._record_observation, command, result)
        else:
            return None
        if self.object_table:
            self._record_map(step_idx)
        return step_idx

    def _record_observation(self, command, result):
        """--state-record observation_v1: robot proprioception, the command, the result (evaluator fields removed)
        and every actor camera's RGB, depth, parameters and world map (observation_record.py)."""
        from .observation_record import proprioception
        return self.observation_record.append(state=proprioception(self.env.current_raw_obs),
                                              command=_json_safe(command), result=_json_safe(result),
                                              sim_step=self.native_steps)

    @property
    def map_window(self):
        """Records whose world maps stay available: RPent's retention window, or the observation record's."""
        return self.observation_record.keep if self.observation_record is not None else self.kitchen.keep_heavy

    def _record_map(self, step_idx):
        """What the step's world maps were captured from, recorded right after the record (no env.step between):
        each camera's live centre (RPent get_camera_meta, never the cached agentview_metadata.json; the observation
        record's own per-frame pose) and the robot's own joints, grip site and base origin. Kept for the same number of
        steps the record keeps the world maps."""
        from .motion import robot_snapshot
        sim = self.facade.env.sim
        if self.observation_record is not None:
            metadata = self.observation_record.metadata
            cam_pos = {camera_id: [float(row[3]) for row in metadata(camera_id, step_idx)["extrinsic_cam2world"][:3]]
                       for camera_id, _native in self.cameras}
        else:
            cam_pos = {camera_id: [float(row[3]) for row in self.env.get_camera_meta(camera_id)["extrinsic_cam2world"][:3]]
                       for camera_id, _native in self.cameras}
        self._maps[step_idx] = {"sim_step": self.native_steps, "cam_pos": cam_pos,
                                "robot": robot_snapshot(sim.model._model, sim.data._data)}
        for old in sorted(self._maps)[:-self.map_window]:
            del self._maps[old]

    def primitives_available(self):
        return list(NATIVE_PRIMITIVES)

    def queries_available(self):
        world = list(PERCEPTION_QUERIES) if self.world_maps else []
        privileged = list(PRIVILEGED_QUERIES) if self.legacy_task_queries else []
        lift = list(OBJECT_TABLE_QUERIES) if self.object_table else []
        return world + list(NATIVE_QUERIES) + privileged + lift

    def capabilities(self):
        robot = self.binding.robot
        capabilities = {"backend": "robocasa_mujoco", "environment": "robocasa", "data_origin": "robocasa_runtime",
                        "runtime_protocol": "robocasa-native-v1", "robot_model_id": robot.robot_model_id,
                        "frame_id": robot.frame_id, "tcp_config_id": robot.tcp_config_id,
                        "limits_profile": "robocasa-native-v1",
                        "world_kind": "observed", "dual_arm": False, "mobile_base": True, "torso": True,
                        "effectors": [{"name": self.binding.arm, "dof": 7, "gripper": "parallel_jaw"}],
                        "path_kinds": [], "max_waypoints": 0, "modes": ["absolute"], "max_timeout_s": 3600,
                        "unified_action": {"available": False, "reason": "robocasa_uses_backend_primitives"},
                        "motion_preview": {"available": False}, "bounded_wait": None,
                        "backend_primitives": self.primitives_available(), "backend_queries": self.queries_available(),
                        "action_budget": {"native_step_limit": self.step_limit,
                                          "source": BUDGET_SOURCES[(self.success_check, self.horizon)]},
                        "observation_profile": self.observation_profile,
                        "observation_profiles": [self.observation_profile]}
        if self.legacy_worker_contract:
            # v1 capability fields, model-visible in the startup instructions.
            capabilities.update(task=self.task, split=self.split, seed=self.seed,
                                native_evaluator="privileged IPC only; never actor observation")
        capabilities["clock_policy"] = "physics advances only inside primitive execution"
        if self.object_table:
            capabilities["object_table"] = self._object_table_capabilities()
        if not self.legacy_worker_contract:
            capabilities.update(observer_video=True, versions=self.versions)
        return capabilities

    def _object_table_capabilities(self):
        """Declared with --object-table: the harness tool object_table and what it is built from."""
        from .map_quality import PIXEL_ORDER
        source = OBJECT_TABLE_SOURCE if self.observation_record is None else OBJECT_TABLE_RECORD_SOURCE
        return {"available": True, "source": source, "cameras": list(self.camera_ids), "pixel_order": PIXEL_ORDER,
                "map_window_steps": self.map_window}

    def state_summary(self):
        robot = self.binding.robot
        raw = self.env.current_raw_obs
        eef_quat = [float(v) for v in raw["robot0_eef_quat"]]  # robosuite xyzw
        base_pos = [float(v) for v in raw.get("robot0_base_pos", [0, 0, 0])]
        base_quat = [float(v) for v in raw.get("robot0_base_quat", [0, 0, 0, 1])]
        gripper = [float(v) for v in raw.get("robot0_gripper_qpos", [])]
        width = abs(gripper[0] - gripper[1]) if len(gripper) >= 2 else None
        arm = {"source_kind": "measurement",
               "ee_pose": {"position_m": [float(v) for v in raw["robot0_eef_pos"]], "quaternion_xyzw": eef_quat,
                           "frame_id": robot.frame_id, "tcp_config_id": robot.tcp_config_id, "source_kind": "measurement"},
               "gripper": {**({"opening_m": width, "opening_source_kind": "measurement"} if width is not None else {}),
                           "contact_feedback": None, "contact_feedback_reason": "no contact sensor exposed"}}
        state = {"arms": {self.binding.arm: arm}, "mobile_base": {"position_m": base_pos, "quaternion_xyzw": base_quat,
                                                                 "frame_id": robot.frame_id, "source_kind": "measurement"}}
        if not self.legacy_worker_contract:
            state["torso"] = {"height_m": float(self.motion.torso_height()), "joint_names": [TORSO_JOINT],
                              "source_kind": "measurement"}
        state.update(frame_id=robot.frame_id, tcp_config_id=robot.tcp_config_id, sim_step=self.native_steps,
                     step_domain=STEP_DOMAIN)
        return state

    @property
    def refusal(self):
        """The request code of every execute, observe and query after the native terminal (termination.py): it names
        the episode end, or under --episode-identity instruction_only nothing about it."""
        return NEUTRAL_REFUSAL if self.neutral_errors else EPISODE_OVER_REFUSAL

    @_replies("observe")
    def observe(self):
        if self.episode_over is not None:
            # Nothing renders after the native terminal (--success-check every_step): the episode is over.
            raise ValueError(self.refusal)
        from PIL import Image
        from auriga.core.storage.images import encode_image, image_settings
        observation_id = "raw-" + str(uuid.uuid4())
        directory = self.directory / "observations" / observation_id
        directory.mkdir(parents=True)
        settings = image_settings(json.loads(os.environ.get("AURIGA_IMAGE_SETTINGS", "{}")) or None)
        cameras = []
        for camera_id, native in self.cameras:
            # The v1 set renders through RPent's camera alias of the actor id; the official set names its camera.
            rgb = self._native("render", self.env.render_camera, camera_id if self.camera_set == "rpent_v1" else native)
            data, encoding = encode_image(Image.fromarray(rgb), settings, storage=True)
            path = directory / f"{camera_id}.jpg"
            path.write_bytes(data)
            cameras.append({"camera_id": camera_id, "frame_id": f"{observation_id}-{camera_id}", "rgb_path": str(path),
                            "image_encoding": encoding, "width": int(rgb.shape[1]), "height": int(rgb.shape[0]),
                            "pixel_transform": "vertical_flip_to_top_down",
                            "capture_alignment": "physics paused; rendered after the last control step",
                            "delivered_to_actor": False})
        observation = {"raw_observation_id": observation_id, "data_origin": "robocasa_runtime", "world_kind": "observed",
                       "observation_profile": self.observation_profile,
                       "robot_model_id": self.binding.robot.robot_model_id,
                       "cameras": cameras, "robot_state": self.state_summary(), "sim_step": self.native_steps,
                       "step_domain": STEP_DOMAIN,
                       "control_dt_s": float(1.0 / getattr(self.facade.env, "control_freq", 20)),
                       "sim_time_s": float(self.facade.env.sim.data.time),
                       "captured_at": datetime.now(timezone.utc).isoformat(), "instruction": self.task_language}
        if self.recording and (not self.recorded_frames or self.recorded_frames[-1]["sim_step"] != self.native_steps):
            self.recorded_frames.append({"raw_observation_id": observation_id, "sim_step": self.native_steps,
                                         "cameras": cameras})
        return observation

    def terminal(self):
        """The native terminal: v1's success read at build time (action_end), or the latch of the per-step check
        (every_step; no success key while the episode runs)."""
        if self.success_check == "action_end":
            from .environment import episode_terminal
            return episode_terminal(self.env, self.native_steps)
        return latched_terminal(self.episode_over, self.first_success_step, self.native_steps, self.step_limit)

    def _task_progress(self):
        """--legacy-task-queries: the live success predicates and success flag (privileged; v1 parity only)."""
        return {"predicates": _json_safe_progress(self.env.get_task_progress()), "success": bool(self.env.check_success())}

    @_replies("execute")
    def execute(self, action, progress, cancel):
        if action.get("type") != "BackendPrimitiveAction":
            raise ValueError("robocasa_requires_backend_primitive_action")
        name, args = action["primitive"], dict(action.get("args") or {})
        if name not in self.primitives_available():
            raise ValueError(f"backend_primitive_unavailable:{name}")
        return self._execute_stages(args, progress, cancel)

    def _execute_stages(self, args, progress, cancel):
        from .stages import (arm_carry_profile_fields, articulation_fields, carry_safety_fields, clearance_threshold,
                             grip_shift_stop_fields, speed_fields, validate)
        if self.episode_over is not None:
            # Refused before any motion or render: the episode ended at its native terminal.
            result = {"status": "rejected", "reason": self.refusal, "stages": [], "completed_stages": 0,
                      "physics_advanced": False}
            return {"status": "rejected", "reason": result["reason"], "executed_native_steps": 0,
                    "physics_advanced": False, "primitive": "robot_stages", "primitive_result": result,
                    "episode_terminal": self.terminal(), "terminal_observation": None}
        articulation = bool(getattr(self.motion, "articulation_probe", False))
        try:
            args = dict(args, stages=self._resolve_pixel_targets(args.get("stages")))
            # The executor's optional stage features (articulation probe, grip-shift stop, carry profile,
            # clearance evidence) are off here, the speed fields need --speed-control, accept_insecure_grasp
            # --carry-safety and stall_guard.slow_progress --motion-early-stop: kinds and fields of a feature that is off
            # are rejected, never ignored.
            articulation_fields(args.get("stages"), articulation)
            validate(args.get("stages"), articulation, getattr(self.motion, "motion_early_stop", False) is True)
            grip_shift_stop_fields(args.get("stages"), bool(getattr(self.motion, "carry_grip_shift_stop", False)))
            arm_carry_profile_fields(args.get("stages"), bool(getattr(self.motion, "arm_carry_profile", False)))
            speed_fields(args.get("stages"), bool(getattr(self.motion, "speed_control", False)))
            carry_safety_fields(args.get("stages"), bool(getattr(self.motion, "carry_safety", False)))
            if "clearance" in args:  # program-level clearance (needs clearance evidence)
                clearance_threshold(args["clearance"], self.motion.clearance is not None)
        except ValueError as error:
            # Rejected before any motion: an ordinary failed receipt, so the episode keeps accepting actions.
            text = neutral_text(error, "execute") if self.neutral_errors else str(error)
            result = {"status": "failed", "reason": f"invalid_stage_program:{text}", "stages": [], "completed_stages": 0,
                      "physics_advanced": False}
            return {"status": "failed", "reason": result["reason"], "executed_native_steps": 0, "physics_advanced": False,
                    "primitive": "robot_stages", "primitive_result": result, "episode_terminal": self.terminal(),
                    "terminal_observation": self.observe()}
        start = self.native_steps
        progress({"phase": "started", "executed_steps": 0})

        def check_cancelled():
            if cancel.is_set():
                raise RuntimeError("cancelled")
        self.motion.check_cancelled = check_cancelled
        self._progress = progress
        try:
            result = self.stages.execute(args["stages"], bool(args.get("continue_on_failure", False)),
                                         **({"clearance": args["clearance"]} if "clearance" in args else {}))
        finally:
            self.motion.check_cancelled = None
            self._progress = None
        # After the native terminal (every_step) the episode is over: no record and no render, the terminal is sent.
        over = self.episode_over is not None
        if not over:
            self._dump_state({"action": "robot_stages", "stages": args["stages"]}, result)
        executed = self.native_steps - start
        status = {"completed": "completed", "stopped": "stopped"}.get(result["status"], "failed")
        receipt = {"status": status, "reason": None if status == "completed" else f"stage_{result.get('failed_stage', result.get('completed_stages'))}_not_achieved",
                   "executed_native_steps": executed, "physics_advanced": executed > 0, "primitive": "robot_stages",
                   "primitive_result": _json_safe(result), "episode_terminal": self.terminal(),
                   "terminal_observation": None if over else self.observe()}
        if status == "stopped":
            receipt["stop_confirmed"] = True
        if self.legacy_task_queries:
            # v1 parity: every receipt carries the live success predicates and success flag.
            receipt["task_progress"] = self._task_progress()
        return receipt

    def _resolve_pixel_targets(self, stages):
        """Stages may name their point as target_px {camera, pixels [[row, col], ...], offset_m}: the median of the
        back-projected pixels from the latest observation's depth (the same map back_project_batch reads) plus offset."""
        if not isinstance(stages, list):
            return stages
        resolved = []
        for i, stage in enumerate(stages):
            if not isinstance(stage, dict) or stage.get("target_px") is None:
                resolved.append(stage)
                continue
            stage = dict(stage)
            spec = stage.pop("target_px")
            if stage.get("position_m") is not None:
                raise ValueError(f"stage_{i}_give_position_m_or_target_px_not_both")
            if not isinstance(spec, dict) or not isinstance(spec.get("pixels"), list) or not spec["pixels"]:
                raise ValueError(f"invalid_stage_field:stage_{i}.target_px")
            if not self.world_maps:
                raise ValueError(f"stage_{i}_target_px_unresolved:world_maps_not_recorded")
            camera = spec.get("camera", "agentview")
            if camera not in self.camera_ids:
                raise ValueError(f"invalid_stage_field:stage_{i}.target_px.camera")
            data = self._world_map_query("back_project_batch", dict(pixels=spec["pixels"], camera=camera))
            median = (data.get("summary") or {}).get("median_xyz")
            if data.get("error") or median is None:
                raise ValueError(f"stage_{i}_target_px_unresolved:{data.get('error') or 'no_valid_depth'}")
            offset = spec.get("offset_m") or [0.0, 0.0, 0.0]
            stage["position_m"] = [round(float(m) + float(o), 4) for m, o in zip(median, offset)]
            stage["resolved_from_pixels"] = True
            resolved.append(stage)
        return resolved

    def _world_map_query(self, name, args):
        """back_project_batch / query_world_map on the run's world maps: RPent's tools on its record (parity) or the
        same replies on the worker's observation record (world_maps.py)."""
        if self.observation_record is not None:
            from .world_maps import answer
            return answer(name, args, self.observation_record, self.camera_ids)
        return self.kitchen.world_map_query(name, args)

    @_replies("query")
    def query(self, name, args=None):
        """Read-only previews, perception and (legacy) privileged task information; never steps physics. Refused
        once the episode is over, like an observation."""
        if self.episode_over is not None:
            raise ValueError(self.refusal)
        args = dict(args or {})
        if name not in self.queries_available():
            raise ValueError(f"backend_query_unavailable:{name}")
        if name == "success_criteria":
            return {"text": self.env.get_success_criteria_text()}
        if name == "preview_stages":
            return _json_safe(self.stages.preview(self._resolve_pixel_targets(args.get("stages")),
                                                  **({"clearance": args["clearance"]} if "clearance" in args else {}),
                                                  # reach_search needs the executor's preview diagnostics; rejected off
                                                  **({"reach_search": args["reach_search"]} if "reach_search" in args
                                                     else {})))
        if name == "task_progress":
            return {"task_progress": _json_safe_progress(self.env.get_task_progress()),
                    "success": bool(self.env.check_success())}
        if name == "lift_masks":
            return self._lift_masks(args)
        camera = args.get("camera", "agentview")
        if camera not in self.camera_ids:
            raise ValueError(f"invalid_camera:{camera}")
        return _json_safe(self._world_map_query(name, args))

    def _lift_masks(self, args):
        """--object-table: lift each mask to 3-D on the ``camera`` world map recorded at exactly ``sim_step``
        (object_lift.lift_mask). Never another step, never object or fixture state."""
        import numpy as np
        from .clearance import FAR_RANGE_FRACTION, METADATA_CAMERA
        from .object_lift import RING_PX_RANGE, SELF_EXCLUSION_RANGE_M, decode_mask, lift_mask
        camera = args.get("camera", "agentview")
        if camera not in self.camera_ids:
            raise ValueError(f"invalid_camera:{camera}")
        ring_px, exclusion = args.get("ring_px"), args.get("self_exclusion_m")
        if type(ring_px) is not int or not RING_PX_RANGE[0] <= ring_px <= RING_PX_RANGE[1]:
            raise ValueError("invalid_ring_px")
        if type(exclusion) not in (int, float) or not SELF_EXCLUSION_RANGE_M[0] <= exclusion <= SELF_EXCLUSION_RANGE_M[1]:
            raise ValueError("invalid_self_exclusion_m")
        sim_step, masks = args.get("sim_step"), args.get("masks")
        if type(sim_step) is not int or not isinstance(masks, list):
            raise ValueError("invalid_lift_masks_request")
        steps = [step for step, entry in self._maps.items() if entry["sim_step"] == sim_step]
        common = {"camera": camera, "sim_step": sim_step, "current_sim_step": self.native_steps}
        if not steps:  # pruned (older than the RPent retention window) or never recorded
            return dict(common, status="unavailable", reason="world_map_not_recorded_for_observation_step")
        step = max(steps)
        entry = self._maps[step]
        if self.observation_record is not None:
            world = self.observation_record.world(camera, step)
            if world is None:
                return dict(common, status="unavailable", reason="world_map_not_recorded_for_observation_step")
            world = np.asarray(world, float)[..., :3]
            far = FAR_RANGE_FRACTION * float(self.observation_record.metadata(camera, step)["depth_far"])
        else:
            world = np.asarray(self.kitchen.load(f"{camera}_world.npz", step), float)[..., :3]
            far = FAR_RANGE_FRACTION * float(self.kitchen.load(f"{METADATA_CAMERA[camera]}_metadata.json", step)["depth_far"])
        decoded = [decode_mask(item) for item in masks]
        for mask in decoded:
            if mask.shape != world.shape[:2]:
                return dict(common, status="error", reason="mask_shape_mismatch", mask_shape=list(mask.shape),
                            map_shape=list(world.shape[:2]))
        boxes = self.motion.kin.robot_boxes(entry["robot"]) if decoded else []
        lifted = [lift_mask(world, mask, entry["cam_pos"][camera], boxes, far, ring_px, float(exclusion))
                  for mask in decoded]
        return _json_safe(dict(common, status="ok", map_sim_step=entry["sim_step"],
                               map_age_steps=self.native_steps - entry["sim_step"], map_shape=list(world.shape[:2]),
                               far_range_m=round(far, 3), robot_boxes=len(boxes), masks=lifted))

    def evaluate(self, final_check=True):
        """The observer evaluation. action_end: v1's success read now. every_step: the latch of the per-step check,
        with no further read (a success would already have ended the episode)."""
        if self.success_check == "action_end":
            success = bool(self.env.check_success())
            return {"task_success": success, "normalized_score": 1.0 if success else 0.0, "valid_episode": True,
                    "episode_terminal": self.terminal(), "success_authority": "robocasa env._check_success",
                    "final_check": bool(final_check)}
        success = self.first_success_step is not None
        return {"task_success": success, "normalized_score": 1.0 if success else 0.0, "valid_episode": True,
                "episode_terminal": self.terminal(),
                "success_authority": "robocasa env._check_success after every env.step",
                "success_semantics": "first_success_latch", "first_success_step": self.first_success_step,
                "final_check": bool(final_check)}

    def observer_snapshot(self):
        snapshot = {"task": self.task, "seed": self.seed, "split": self.split, "native_steps": self.native_steps,
                    "task_language": self.task_language, "render_guard": dict(self.render_guard)}
        if self.success_check == "every_step":
            snapshot.update(episode_over=self.episode_over, first_success_step=self.first_success_step,
                            native_step_limit=self.step_limit)
        if self.trial is not None:
            snapshot["trial"] = self.trial_record()
        return snapshot

    def reset(self, **_):
        raise ValueError("robocasa_reset_disabled_in_evaluation")

    def record(self, enabled=True):
        self.recording = bool(enabled)
        return {"recording": self.recording}

    def save_video(self):
        """Observer video of the recorded agentview frames (2 fps); never actor-visible."""
        frames = list(self.recorded_frames)
        if not frames:
            return {"videos": [], "frames": 0}
        import imageio.v2 as imageio
        path = self.directory / "observer.mp4"
        with imageio.get_writer(path, fps=2) as writer:
            for frame in frames:
                camera = next(item for item in frame["cameras"] if item["camera_id"] == "agentview")
                writer.append_data(imageio.imread(camera["rgb_path"]))
        return {"videos": [{"camera_id": "agentview", "video_path": str(path), "frames": len(frames), "fps": 2}],
                "frames": len(frames)}

    def preview_motion(self, payload):
        raise ValueError("motion_preview_unavailable_for_backend")

    preview_batch = preview_motion

    def close(self, progress=None):
        progress = progress or (lambda value: None)
        if self.trial is not None:
            # official_sequential without a native terminal (no finish_trial, or it failed): the state after the last
            # step, so the successor can still start; its kind tells the report the trial did not reach its end.
            self._write_trial_snapshot("unended_close")
        try:
            self.kitchen.close()
        except Exception as error:
            # As in v1 the worker still acknowledges and exits, so the episode's cleanup is not reclassified; the close
            # report records that the native environment did not close (exception type only, never native text).
            traceback.print_exc(file=sys.stderr)
            progress({"phase": "environment_close_failed", "error_type": type(error).__name__})
            return
        progress({"phase": "environment_closed"})


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="RoboCasa365 kitchen worker (JSONL protocol on stdin/stdout)")
    parser.add_argument("--task", required=True, help="RoboCasa task (environment) name, e.g. OpenDrawer")
    parser.add_argument("--seed", type=int, required=True, help="robosuite scene seed")
    parser.add_argument("--split", choices=SPLITS, default="target", help="kitchen layout/object split")
    parser.add_argument("--gpu", type=int, default=None, help="physical GPU for MuJoCo EGL and torch")
    parser.add_argument("--run-dir", required=True, help="private worker directory (observations, RPent state)")
    parser.add_argument("--robot-model-id", default=ROBOT_MODEL_ID)
    parser.add_argument("--observation-profile", default=LEGACY_ACTOR_PROFILE)
    parser.add_argument("--object-table", action="store_true", help="answer lift_masks (needs --legacy-world-maps)")
    parser.add_argument("--legacy-worker-contract", action="store_true",
                        help="v1 capabilities (task/split/seed/native_evaluator) and robot state without torso")
    parser.add_argument("--legacy-task-queries", action="store_true",
                        help="success_criteria/task_progress queries and task_progress on every receipt")
    parser.add_argument("--legacy-navview-camera", action="store_true", help="publish mobilebase0_navview as 'navview'")
    parser.add_argument("--legacy-world-maps", action="store_true",
                        help="RPent EnvState world maps: back_project_batch, query_world_map, target_px, lifts")
    parser.add_argument("--success-check", choices=SUCCESS_CHECKS, default="action_end",
                        help="when the success predicate is read: action_end (v1, per receipt) or every_step (once "
                             "after every env.step; the first success ends the episode)")
    parser.add_argument("--horizon", choices=HORIZONS, default="none",
                        help="native step limit: none, or official (the task's dataset-registry horizon)")
    parser.add_argument("--cameras", choices=CAMERA_SETS, default="rpent_v1",
                        help="actor cameras: rpent_v1 (agentview, wrist) or official_v1 (agentview, agentview_right, "
                             "wrist)")
    parser.add_argument("--state-record", choices=STATE_RECORDS, default="none",
                        help="the worker's own observation record and world maps (observation_v1)")
    parser.add_argument("--episode-identity", choices=EPISODE_IDENTITIES, default="full",
                        help="full, or instruction_only (no legacy contract, neutral error replies)")
    parser.add_argument("--stage-step-receipts", action="store_true",
                        help="every execute stage row reports native_steps (its env.step calls) and native_step_parts")
    parser.add_argument("--preview-step-estimates", action="store_true",
                        help="preview_stages reports estimated_native_steps per stage and in total (step_costs.py)")
    parser.add_argument("--speed-control", action="store_true",
                        help="per-stage arm speed: speed_preset / speed_scale on arm stages, echoed as effective_speed")
    parser.add_argument("--step-economy", action="store_true",
                        help="executor step savings: skipped and settle-ended opens, deferred post-motion holds, the "
                             "constant base command map, carry profile and tuck only while the jaws hold something")
    parser.add_argument("--carry-safety", action="store_true",
                        help="carry safety: the carry gate and grip-shift stop of carrying base stages, the carry "
                             "yaw-rate cap, guard readings in every control step, partial losses, grasp reports and "
                             "twists that never ratchet on a held object")
    parser.add_argument("--motion-early-stop", action="store_true",
                        help="the slow-progress stop of arm motions (stall_guard fired_by slow_progress) and the ratchet "
                             "receipt of twists that turn in chunks")
    parser.add_argument("--trial-protocol", choices=TRIAL_PROTOCOLS, default="independent",
                        help="independent (one kitchen per task, split and seed), or official_sequential (one trial of "
                             "the official openpi loop; needs --trial-index)")
    parser.add_argument("--trial-index", type=int, default=None,
                        help="official_sequential: the 0-based trial (the official loop's reset trial_index + 1)")
    parser.add_argument("--trial-snapshot-in", default=None,
                        help="official_sequential, trial > 0: the predecessor trial's trial_rng_snapshot.json")
    parser.add_argument("--trial-snapshot-in-sha256", default=None,
                        help="sha256 of --trial-snapshot-in, verified before the kitchen is built")
    return parser.parse_args(argv)


def serve(adapter_factory, arguments):
    """Serve the shared JSONL protocol on a private duplicate of fd 1.

    MuJoCo/robosuite may print to fd 1, so fd 1 is routed to stderr (the worker log) and only protocol lines are
    written to the duplicate."""
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    lock = threading.Lock()

    def emit(message):
        with lock:
            print(WIRE_PREFIX + json.dumps(message, allow_nan=False), file=output, flush=True)
    serve_worker(adapter_factory, arguments, emit)


def main(argv=None):
    serve(RoboCasaAdapter, parse_args(argv))


if __name__ == "__main__":
    main()
