"""Validated, immutable operator configuration shared by launchers and services.

Resolution: built-in defaults < legacy environment < public/local JSON < explicit overrides.
Snapshots use from_dict(), never load(), so archived behavior cannot drift with the host.
Credentials and fixed security protocol limits are deliberately not settings. A benchmark's model budget is
model.max_completed_responses (null: no cap); validate_launch holds RoboDojo benchmark runs to the official value.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
import json
import math
import os
import re
from urllib.parse import urlsplit
from pathlib import Path
import types
from typing import Union, get_args, get_origin, get_type_hints


LOCAL_CONFIG_PATH = Path(__file__).resolve().parents[2] / 'configs/auriga.local.json'
# The shared grasp-memory store every run uses unless it names its own (features.grasp_memory_dir).
DEFAULT_GRASP_MEMORY_DIR = '~/.local/share/auriga/grasp-memory'


class ConfigError(ValueError):
    pass


def option(default=None, *, choices=None, minimum=None, maximum=None, path=False):
    """``path``: False, True (an absolute path with symlinks resolved) or 'interpreter' (an absolute path that keeps
    its symlinks: a virtualenv's bin/python is a symlink, and resolving it would run the base interpreter without
    the environment's packages)."""
    return field(default=default, metadata=dict(choices=choices, minimum=minimum, maximum=maximum, path=path))


def _absolute_path(value, base, mode):
    """A path option's stored form: ``~`` expanded, relative to ``base``; symlinks resolved unless ``mode`` is
    'interpreter' (then only normalised)."""
    path = Path(base) / Path(value).expanduser()
    return os.path.normpath(path) if mode == 'interpreter' else str(path.resolve())


def _type_ok(value, annotation):
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        return any(_type_ok(value, item) for item in get_args(annotation))
    if origin is tuple:
        return isinstance(value, tuple) and all(_type_ok(item, get_args(annotation)[0]) for item in value)
    if annotation is float:
        return type(value) in (int, float) and math.isfinite(value)
    if annotation in (int, bool, str):
        return type(value) is annotation
    if annotation is type(None):
        return value is None
    return isinstance(value, annotation)


class Section:
    def __post_init__(self):
        hints = get_type_hints(type(self))
        for item in fields(self):
            value = getattr(self, item.name)
            key = type(self).__name__ + '.' + item.name
            if not _type_ok(value, hints[item.name]):
                raise ConfigError(f'invalid_config_type:{key}')
            if value is None:
                continue
            metadata = item.metadata
            if metadata.get('choices') is not None and value not in metadata['choices']:
                raise ConfigError(f'invalid_config_choice:{key}: {value!r}')
            if metadata.get('minimum') is not None and value < metadata['minimum']:
                raise ConfigError(f'config_below_minimum:{key}')
            if metadata.get('maximum') is not None and value > metadata['maximum']:
                raise ConfigError(f'config_above_maximum:{key}')
            if isinstance(value, str) and (not value.strip() or '\x00' in value):
                raise ConfigError(f'invalid_config_string:{key}')
            if isinstance(value, tuple) and any(isinstance(item, str) and not item.strip() for item in value):
                raise ConfigError(f'invalid_config_list:{key}')

    def to_dict(self):
        # JSON-compatible arrays rather than Python tuples in exported snapshots.
        return json.loads(json.dumps(asdict(self)))


@dataclass(frozen=True)
class RunConfig(Section):
    run_dir: str | None = option(path=True)
    experiment_root: str = option('~/exp/auriga', path=True)
    category: str = 'main'
    title: str | None = None
    tag: tuple[str, ...] = ()
    replay: bool = False
    resume: bool = False
    task: str = 'stack_bowls'
    seed: int = option(0, minimum=0)
    layout_id: int = option(0, minimum=0)
    gpu: int = option(4, minimum=0)
    port: int = option(0, minimum=0, maximum=65535)
    max_actions: int | None = option(minimum=1)
    wall_budget_s: float | None = option(minimum=0.001)
    prompt: str | None = None
    exit_after_turn: bool = False
    benchmark: bool = False
    task_notes: str | None = None
    task_notes_source: str | None = None
    # Position of this episode in a sequential trial protocol, 0-based (robocasa.trial_protocol='official_sequential':
    # trial k of a task is the official loop's reset k+1 of one environment); null outside one. Observer data: it
    # selects which predecessor state the worker restores and never reaches the actor.
    trial_index: int | None = option(minimum=0)
    # A file the evaluation queue inherited from the predecessor case's run (manifest depends_on and inherit_artifact:
    # RoboCasa's trial_rng_snapshot.json) and its sha256, which the consumer verifies before using it; null without a
    # predecessor. Read only by the robot worker, never by the actor.
    inherited_artifact: str | None = option(path=True)
    inherited_artifact_sha256: str | None = None


@dataclass(frozen=True)
class FeaturesConfig(Section):
    sandbox_enabled: bool = False
    # Bubblewrap executable of the agent sandbox: an absolute path ('~' expanded, relative paths resolved next to the
    # config file); null = `bwrap` from PATH, then os.defpath. Lets a host whose distribution bubblewrap is older than
    # 0.8 (the sandbox passes --disable-userns) use a pinned build. Read only with sandbox_enabled.
    sandbox_bwrap: str | None = option(path=True)
    # The agent sandbox's PyPI index proxy (pip bootstrap and PIP_* variables for installs into the actor workspace).
    # false = no package egress: the shell's python3 has only its standard library, while program_run keeps its
    # computation packages. Requires sandbox_enabled and the Codex agent backend.
    sandbox_package_egress: bool = True
    observation_profile: str = option('rgb_proprio_calibrated_v1', choices=('rgb_proprio_v1', 'rgb_proprio_calibrated_v1', 'rgbd_proprio_calibrated_v1'))
    depth_skills: bool = False
    depth_auto_feedback: bool = False
    depth_event_payload: bool = False
    task_plan_required: bool = True
    actor_payload_profile: str = option('lean_v1', choices=('full_v1', 'compact_v1', 'lean_v1', 'lean_v2'))
    tool_catalog_profile: str = option('full_v1', choices=('full_v1', 'layered_v1'))
    default_task_notes: bool = True
    # Per-task corrections of the actor-facing task text (auriga/task_instruction_overrides.json).
    task_instruction_overrides: bool = True
    # One task-independent pre-action call to the actor model that writes short
    # operating notes appended to the initial task text (auriga/cortex/context/self_briefing.py).
    self_briefing: bool = True
    vision_compare: bool = True
    robotic_view: bool = False
    stereo_guide: bool = False
    enable_wait: bool = True
    motion_review: bool = True
    tracking_guard: bool = False
    joint_replan: bool = True
    motion_execution_mode: str = option('resampled', choices=('resampled', 'feedback'))
    default_motion_speed_scale: float = option(1.0, minimum=.25, maximum=2.0)
    tight_position_tolerance_m: float = option(0.003, minimum=0.001, maximum=0.05)
    default_position_tolerance_m: float = option(0.010, minimum=0.001, maximum=0.05)
    soft_position_tolerance_m: float = option(0.010, minimum=0.001, maximum=0.05)
    relaxed_position_tolerance_m: float = option(0.015, minimum=0.001, maximum=0.05)
    compliant_position_tolerance_m: float = option(0.015, minimum=0.001, maximum=0.05)
    coarse_position_tolerance_m: float = option(0.025, minimum=0.001, maximum=0.05)
    max_position_tolerance_m: float = option(0.10, minimum=0.005, maximum=0.2)
    tight_orientation_tolerance_rad: float = option(0.05, minimum=0.005, maximum=3.14159265)
    orientation_tolerance_rad: float = option(0.15, minimum=0.005, maximum=3.14159265)
    relaxed_orientation_tolerance_rad: float = option(0.20, minimum=0.005, maximum=3.14159265)
    coarse_orientation_tolerance_rad: float = option(0.35, minimum=0.005, maximum=3.14159265)
    max_orientation_tolerance_rad: float = option(3.14159265, minimum=0.05, maximum=3.14159265)
    contact_divergence_threshold_m: float = option(0.004, minimum=0.0005, maximum=0.05)
    stall_guard_strict_divergence_m: float = option(0.010, minimum=0.002, maximum=0.15)
    stall_guard_contact_stop_divergence_m: float = option(0.020, minimum=0.002, maximum=0.15)
    stall_guard_compliant_divergence_m: float = option(0.020, minimum=0.002, maximum=0.15)
    stall_guard_min_divergence_m: float = option(0.005, minimum=0.001, maximum=0.05)
    stall_guard_max_divergence_m: float = option(0.15, minimum=0.01, maximum=0.30)
    stall_guard_step_velocity_threshold_m: float = option(0.0015, minimum=0.0001, maximum=0.02)
    stall_guard_consecutive_steps: int = option(2, minimum=1, maximum=20)
    max_gripper_aperture_m: float = option(0.088, minimum=0.01, maximum=0.20)
    grip_empty_threshold_mm: float = option(0.5, minimum=0.0, maximum=40.0)
    grip_thin_threshold_mm: float = option(1.5, minimum=0.0, maximum=40.0)
    grip_holding_threshold_mm: float = option(3.0, minimum=0.1, maximum=40.0)
    grip_solid_threshold_mm: float = option(3.5, minimum=0.1, maximum=40.0)
    grip_non_empty_min_aperture_m: float = option(0.0015, minimum=0.0, maximum=0.088)
    grip_thin_min_aperture_m: float = option(0.0005, minimum=0.0, maximum=0.088)
    grip_thin_max_aperture_m: float = option(0.065, minimum=0.001, maximum=0.088)
    grip_rigid_min_aperture_m: float = option(0.002, minimum=0.0, maximum=0.088)
    grip_rigid_max_aperture_m: float = option(0.087, minimum=0.005, maximum=0.088)
    grip_wide_min_aperture_m: float = option(0.003, minimum=0.0, maximum=0.088)
    grip_wide_max_aperture_m: float = option(0.0875, minimum=0.01, maximum=0.088)
    max_min_grip_m: float = option(0.088, minimum=0.001, maximum=0.20)
    closed_jaw_goal_max: float = option(0.05, minimum=0.0, maximum=1.0)
    checkpoint_empty_jaw_measured_max: float = option(0.03, minimum=0.0, maximum=1.0)
    joint_travel_standard_max_rad: float = option(math.pi, minimum=0.5, maximum=20.0)
    joint_travel_standard_backtracking_rad: float = option(math.pi / 2, minimum=0.2, maximum=20.0)
    joint_travel_extended_max_rad: float = option(1.5 * math.pi, minimum=0.5, maximum=20.0)
    joint_travel_extended_backtracking_rad: float = option(math.pi, minimum=0.2, maximum=20.0)
    segment_start_joint_drift_rad: float = option(0.10, minimum=0.001, maximum=3.14159265)
    resume_max_joint_drift_rad: float = option(0.10, minimum=0.0001, maximum=1.0)
    resume_max_ee_drift_m: float = option(0.015, minimum=0.0001, maximum=0.1)
    resume_max_orientation_drift_rad: float = option(0.10, minimum=0.0001, maximum=1.0)
    resume_max_jaw_drift_normalized: float = option(0.10, minimum=0.0001, maximum=1.0)
    batch_plan_cache_size: int = option(16, minimum=1, maximum=256)
    hotspot_xy_radius_m: float = option(0.025, minimum=0.005, maximum=0.20)
    hotspot_z_radius_m: float = option(0.045, minimum=0.005, maximum=0.20)
    ledger_max_recent_outcomes: int = option(3, minimum=1, maximum=20)
    ledger_max_hotspots: int = option(6, minimum=1, maximum=32)
    target_exemption_radius_m: float = option(0.055, minimum=0.0, maximum=0.15)
    clearance_height_m: float = option(0.13, minimum=0.0, maximum=0.25)
    arm_queue: bool = True
    motion_cost_preview: bool = True
    airborne_handoff: bool = True
    handoff_preference: str = option('surface', choices=('surface', 'airborne'))
    bounded_continuation: bool = True
    motion_safety_guard: bool = True
    trajectory_preview: bool = True
    manipulation_protocol: bool = True
    task_scheduling: bool = True
    operation_candidates: bool = False
    preview_intent: bool = False
    recovery_evidence: bool = True
    action_trajectory_delivery: str = option('automatic', choices=('automatic', 'diagnostic'))
    pi05: bool = False
    # Whole-subtask delegation to WALL-OSS via XPolicyLab (tool robot_policy_delegate); see [wall_oss].
    wall_oss: bool = False
    visual_review_model: str | None = option(None, choices=('gpt-6.1-sol',))
    completion_guidance: str = option('hook', choices=('none', 'initial', 'hook', 'both'))
    disabled_tools: tuple[str, ...] = ()
    # Cache-preserving upstream request history projection (all off by default;
    # baseline behavior unchanged). Enabling lean_projection replaces closed-block
    # non-anchor images with placeholders and condenses high-volume historical tool
    # replies into deterministic summaries. NOTE: Compressing raw historical tool
    # outputs and images discards fine-grained historical trajectory samples, full
    # program stdout, and visual details unless the model explicitly re-reads them
    # via history_view_observation, which may affect long-horizon spatial reasoning
    # or multi-step recovery performance.
    lean_projection: bool = False
    lean_projection_k: int = option(1, minimum=1, maximum=8)
    # Block mode (default): no trailing message; tool steps in the open block of
    # B steps and the first step of every block are sent unchanged, older steps
    # as summaries/placeholders, rewritten once per B steps. 0 = trailing mode
    # (the upstream cache does not reuse a request after its trailing message
    # is dropped, see auriga/core/presentation/lean_projection.py).
    lean_projection_block: int = option(8, minimum=0, maximum=64)
    # Lossless compact encoding of model-facing tool replies (auriga/core/presentation/lean_compact.py).
    lean_compact: bool = False
    # Diagnostics only: write the first N upstream request bodies (image data
    # replaced by digests) to run_dir/private/request-dump/. 0 disables.
    lean_request_dump: int = option(0, minimum=0, maximum=500)
    # external_perception (on by default): one-click master switch for external
    # vision models (VGGT-Omega + SAM 3.1). When True, enables the external 3D
    # perception stack (vggt_height in optional mode, object_table, scene3d,
    # object_table_observe, scene3d_observe, held_perception, and 3D
    # preview/obstacle/ledger checks) unless individual sub-switches are
    # explicitly overridden. When False, preserves native standalone behavior
    # with zero external model calls.
    external_perception: bool = True
    vggt_height: bool = True
    vggt_height_mode: str = option('optional', choices=('optional', 'default'))
    vggt_endpoint: str = 'http://127.0.0.1:8331'
    vggt_support_z_m: float = option(0.765, minimum=0.0, maximum=3.0)
    vggt_timeout_s: float = option(60.0, minimum=1.0, maximum=300.0)
    object_table: bool = True
    object_table_max_objects: int = option(20, minimum=1, maximum=40)
    object_table_max_height_m: float = option(0.30, minimum=0.05, maximum=1.0)
    object_table_head_exclude_px: str = '200,405,440,480'
    scene3d: bool = True
    scene3d_voxel_m: float = option(0.01, minimum=0.005, maximum=0.03)
    scene3d_z_above_m: float = option(0.60, minimum=0.05, maximum=2.0)
    scene3d_z_below_m: float = option(0.05, minimum=0.0, maximum=1.0)
    object_table_observe: bool = True
    scene3d_observe: bool = True
    obs3d_timeout_s: float = option(60.0, minimum=1.0, maximum=120.0)
    obs3d_max_objects: int = option(10, minimum=1, maximum=40)
    obs3d_action_overlay: bool = False
    pose_skill: bool = False
    # held_perception (on by default with external_perception): object tables (geometry_query kind object_table and the
    # obs3d attached table) exclude robot pixels with an FK render of the robot meshes (dilated 3 px) for held objects,
    # and an arm whose jaws are closed on something gets a held-object row: extents and long axis from the object's last
    # table row before the grasp carried with link6, centre from the FK grasp centre (moved along the long axis by the
    # carried offset for elongated objects); without a pre-grasp row, extents from the VGGT points of the SAM mask
    # rescaled to the FK grasp depth; never the floating -> table rescale. Needs the service variant object-table-v5-hp1
    # (robot_mask_b64, held, POST /held; services/vggt_height) at vggt_endpoint. Adds one developer-instruction sentence.
    # See auriga/perception/external/held_perception.py and docs/held_perception.md.
    held_perception: bool = True
    grasp_memory_dir: str = option(DEFAULT_GRASP_MEMORY_DIR, path=True)
    record_video: bool = True
    export_video: bool = True
    terminal: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.external_perception and not any(getattr(self, flag) for flag in _EXTERNAL_PERCEPTION_SWITCHES):
            for flag in _EXTERNAL_PERCEPTION_SWITCHES:
                object.__setattr__(self, flag, True)
        elif not self.external_perception and all(getattr(self, flag) for flag in _EXTERNAL_PERCEPTION_SWITCHES):
            for flag in _EXTERNAL_PERCEPTION_SWITCHES:
                object.__setattr__(self, flag, False)


@dataclass(frozen=True)
class StorageConfig(Section):
    """Run-store switches; none changes a model-visible byte, a native row or a receipt.

    Every default reproduces the previous on-disk layout exactly. See
    docs/development/configuration.md#run-storage and
    auriga/core/storage/frame_retention.py.
    """
    # SceneStore.closure hard-links policy/blobs/<sha> into scene/resolved_blobs
    # instead of writing a second copy (copy fallback across devices).
    scene_blob_links: bool = False
    # 'exposed_only' removes the RGB/depth files of progress-only observation
    # frames (published during a motion and never aliased for the actor) once a
    # later action has ended or the run stops; bundles, robot state, poses,
    # calibration, traces and events stay, and each removal is recorded as a
    # storage_elision state row. 'full' keeps every frame.
    progress_frames: str = option('full', choices=('full', 'exposed_only'))
    # G2 backend: reuse the depth archive of the previous conversion of the same
    # camera when the native uint16 depth bytes and scale are identical (the
    # terminal observation re-converts the last progress payload).
    reuse_depth_conversion: bool = False


@dataclass(frozen=True)
class AnalysisConfig(Section):
    scene_truth_log: bool = False


@dataclass(frozen=True)
class TransportRecoveryConfig(Section):
    # After the pinned provider-error retries are exhausted, resend the same
    # request after a cooldown instead of ending the episode. max_rounds=0 disables.
    max_rounds: int = option(10, minimum=0, maximum=20)
    initial_delay_s: float = option(60, minimum=1)
    backoff_multiplier: float = option(2, minimum=1)
    max_delay_s: float = option(600, minimum=1)
    max_episode_delay_s: float = option(3600, minimum=0)
    transport_incomplete: bool = True


# Delivered usable model completions per episode when model.max_completed_responses is not set: the
# historical fixed budget, and the cap a run ledger without a recorded limit was started under.
DEFAULT_MAX_COMPLETED_RESPONSES = 180


_ROUTE_LABEL = re.compile(r"[A-Za-z0-9_.-]{1,40}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")


@dataclass(frozen=True)
class RouteFailoverConfig(Section):
    # In-episode model-route failover (cortex/session/model_proxy.RouteFailover). routes: the
    # alternates after the configured provider (codex_home), each 'label:ENDPOINT_ENV:API_KEY_ENV' (environment
    # variable names only; the values never enter a config or record). Empty (default): off, one upstream as before.
    # failures: consecutive failed attempts (5xx, 401/403/404/408/429, transport) on the current route that switch to
    # the next one, across calls. primary: label of the configured provider. start_route: index into primary +
    # routes of the first route. primary_probe_interval_s: while on an alternate, probe the primary this often and
    # switch back after one successful probe. retry_delay_cap_s: longest wait before a same-route retry.
    routes: tuple[str, ...] = ()
    failures: int = option(2, minimum=1, maximum=12)
    primary: str = 'primary'
    start_route: int = option(0, minimum=0, maximum=8)
    primary_probe_interval_s: float = option(600, minimum=1)
    retry_delay_cap_s: float = option(5, minimum=0)

    def __post_init__(self):
        super().__post_init__()
        labels = [self.primary]
        for entry in self.routes:
            parts = entry.split(":")
            if (len(parts) != 3 or not _ROUTE_LABEL.fullmatch(parts[0]) or not _ENV_NAME.fullmatch(parts[1])
                    or not _ENV_NAME.fullmatch(parts[2])):
                raise ConfigError("route_failover_route_must_be_label:ENDPOINT_ENV:API_KEY_ENV")
            labels.append(parts[0])
        if not _ROUTE_LABEL.fullmatch(self.primary) or len(set(labels)) != len(labels):
            raise ConfigError("route_failover_labels_must_be_unique")
        if self.start_route > len(self.routes):
            raise ConfigError("route_failover_start_route_out_of_range")

    def parsed(self):
        return [dict(zip(("name", "endpoint_env", "api_key_env"), entry.split(":"))) for entry in self.routes]


@dataclass(frozen=True)
class ModelConfig(Section):
    name: str = 'gpt-6-astra'
    effort: str = option('high', choices=('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'ultra'))
    codex_home: str = option('~/.codex', path=True)
    price_card: str | None = option(path=True)
    native_memories: bool = True
    # Episode budget of delivered usable completions (actor, helpers and compactions share it; failed or
    # incomplete attempts are not charged): a positive integer, or null for no cap while usage and attempt accounting
    # stay. Every agent backend enforces a positive budget in the model relay; null needs the Codex backend
    # (Config.__post_init__). validate_launch holds RoboDojo benchmark runs to DEFAULT_MAX_COMPLETED_RESPONSES, and a
    # RoboCasa run needs a positive budget.
    max_completed_responses: int | None = option(DEFAULT_MAX_COMPLETED_RESPONSES, minimum=1)
    # Codex only: "from=to" rewrites of the model the relay forwards, applied to every Responses request of the
    # actor's upstream (turns, helper threads and compactions), for a provider that serves `to` while Codex keeps
    # the native model metadata of `from` (e.g. "gpt-6-astra=gpt-6.2-astra"). Events keep requested_model=`from`
    # and add model_alias_to=`to`; the provider's own model name is recorded as served_model. () = no rewrite.
    request_model_aliases: tuple[str, ...] = ()
    # true: an HTTP 503 whose provider error maps to configuration_error (observed: a relay without an upstream
    # channel for the model answers 503 model_not_found) is classified provider_unavailable, keeps the immediate
    # retries of an HTTP 5xx and then waits for the gated transport recovery. false (default): such a 503 fails at
    # once, without retries or recovery cooldown, like any configuration error. HTTP 400 model_not_found always fails.
    http_503_provider_unavailable: bool = False
    # Codex only. Every /responses request is forwarded unchanged; when the provider rejects one with HTTP 400
    # "Missing namespace for function_call ..." (a relay that rejects such requests, after Codex local auto-compaction kept tool_search
    # discoveries and calls of deferred Auriga tools but declared no namespace), that request is rebuilt once with
    # the registered "auriga" namespace appended to tools, tool_choice="none" and namespace="auriga" on deferred
    # calls lacking it, and resent within the same logical call. False never rewrites or resends it.
    compaction_tool_namespaces: bool = False
    transport_recovery: TransportRecoveryConfig = field(default_factory=TransportRecoveryConfig)
    # Codex only: in-episode model-route failover (RouteFailoverConfig).
    route_failover: RouteFailoverConfig = field(default_factory=RouteFailoverConfig)

    def __post_init__(self):
        super().__post_init__()
        model_aliases(self.request_model_aliases)


def model_aliases(entries):
    """``{from: to}`` of ``ModelConfig.request_model_aliases``.

    Each entry is ``"from=to"`` with non-empty names without surrounding whitespace, ``from != to`` and every
    ``from`` at most once; ``ConfigError`` ``invalid_request_model_alias:<entry>`` otherwise. A target that is
    also a source (a chain such as ``a=b`` + ``b=c``) is ambiguous and refused with ``chained_request_model_alias``.
    """
    result = {}
    for entry in entries:
        source, separator, target = entry.partition('=')
        if (not separator or not source or not target or source != source.strip() or target != target.strip()
                or '=' in target or source == target or source in result):
            raise ConfigError(f'invalid_request_model_alias:{entry}')
        result[source] = target
    if set(result) & set(result.values()):
        raise ConfigError('chained_request_model_alias')
    return result


@dataclass(frozen=True)
class BackendConfig(Section):
    environment: str = 'robodojo'
    robot_model_id: str = 'arx-x5'
    root: str = option('~/code/robodojo', path=True)
    python: str = option('~/miniforge3/envs/RoboDojo/bin/python', path='interpreter')


@dataclass(frozen=True)
class RoboColiseumConfig(Section):
    """Policy-side transport; the experiment runner owns the native simulator."""
    host: str = '127.0.0.1'
    port: int = option(8999, minimum=1, maximum=65535)
    startup_timeout_s: float = option(600.0, minimum=1)
    action_timeout_s: float = option(300.0, minimum=0.1, maximum=300)
    ik_sdk: str | None = option(path=True)
    ik_solver_config: str | None = option(path=True)
    control_binding: str | None = option(path=True)
    native_robot_config: str = 'G2_omnipicker.json'
    sam_endpoint: str | None = None
    sam_timeout_s: float = option(120.0, minimum=1)
    # Finalization-only safety cap on hold rows served after the policy stops
    # issuing actions; the official native evaluator normally ends the episode first.
    terminal_hold_max_rows: int = option(20000, minimum=1)
    # Action-deadline handling. The defaults keep the fixed 60 s robot_action
    # deadline and the unknown/stopped-unconfirmed outcomes byte-identical.
    ack_grace_s: float = option(0.0, minimum=0, maximum=60)
    # RoboColiseum 2.0 hosted/Isaac 6.2 sims wait at most 120 s per reply: when no actor row is
    # ready this long after a request opened, answer one hold row of the measured joints (one
    # native step, counted in confirmed rows and keepalive_rows). 0 keeps the no-filler contract.
    keepalive_hold_s: float = option(0.0, minimum=0, maximum=115)
    # RoboColiseum 2.0 Season II counts policy dispatches (one per reply that carries actions; public protocol).
    # chunk_dispatch sends a compiled route as one multi-row reply (plus at most one settle
    # chunk) and finalization holds as hold_chunk_rows-row chunks. False keeps one row per reply.
    chunk_dispatch: bool = False
    hold_chunk_rows: int = option(60, minimum=1, maximum=256)
    # With chunk_dispatch: the finalization hold chunk also carries episode_done=True, so
    # Genie 3.6 ends the episode once that chunk has executed (task_benchmark.py:835).
    finalize_episode_done: bool = False
    confirm_loop_head_stop: bool = False
    default_timeout_policy: str = option('fixed', choices=('fixed', 'rows'))
    timeout_s_per_row: float = option(3.0, minimum=0.01, maximum=300)
    # Genie 3.6 sends the public authored subtask step texts as params.segments
    # (corobotpolicy.py:503-505); on, they are appended to the task text in order.
    forward_segments: bool = False
    # With chunk_dispatch and keepalive_hold_s > 0: the dispatch paragraph states the keepalive
    # deadline and that model thinking time past it spends dispatches.
    keepalive_notice: bool = False
    # Gripper value of a keepalive hold row: 'measured' (the measured opening, previous behaviour)
    # or 'commanded' (the last gripper value sent in an actor row, so a held squeeze is kept).
    keepalive_hold_gripper: str = option('measured', choices=('measured', 'commanded'))
    # Generic Season II manipulation preferences appended to the execution contract
    # (auriga/robot/backends/robocoliseum/s2_guidance.py).
    s2_manipulation_guidance: bool = False
    # Text versions of the two switches above; each keeps only the version the Season II evaluation (984582cd) ran,
    # and is read only while its switch is on.
    # keepalive_notice_version 'v2' (dispatch_budget.KEEPALIVE_CLAUSES): the notice's last clause keeps direct mode
    # for free-space transit and asks for a look before closing and before large wrist or joint motions near the
    # table or the target.
    keepalive_notice_version: str = option('v2', choices=('v2',))
    # s2_manipulation_guidance_version 'v3' (s2_guidance.TEXTS): items 1-5 of the preferences plus item 6, the
    # grasp-for-insertion sentence.
    s2_manipulation_guidance_version: str = option('v3', choices=('v3',))
    # One developer-instruction sentence (dispatch_budget.PHYSICS_NOTE): physics may keep running while
    # the policy thinks (local Genie default pause_physics_during_inference=false; the hosted setting is unknown).
    inference_physics_note: bool = False
    # Private per-action event dispatch.counters (policy dispatches and keepalive holds so far); not model-visible.
    dispatch_accounting: bool = False
    # One execution-contract sentence: numpy and scipy import inside program_run sources but not in
    # python3 run through exec_command (the program runtime exposes them; the shell's python3 lacks them).
    program_run_libraries_note: bool = False
    # G2 motion switches (auriga/robot/backends/robocoliseum/motion_extensions.py).
    # Every default reproduces the previous tool catalogue, previews and receipts.
    # IK seeds for EEF targets: 'single' keeps the one seed chain (measured
    # joints, then the previous row's target); 'multi' adds robot_action
    # ik_seeds (default 'multi', 'single' opts out per call) and retries a
    # refused target from the measured, episode-start and joint-limit-centre seeds.
    ik_seeds: str = option('single', choices=('single', 'multi'))
    # Reachable alternatives on IK refusal (robot_action max_alternatives); the
    # three lists are the defaults of robot_action alternative_* search values.
    ik_alternatives: bool = False
    ik_alternative_z_offsets_m: tuple[float, ...] = (0.03, 0.06, -0.03)
    ik_alternative_tilt_deg: tuple[float, ...] = (15.0, -15.0, 30.0, -30.0)
    ik_alternative_yaw_deg: tuple[float, ...] = (20.0, -20.0, 40.0, -40.0)
    # Gripper centre offset along the flange +z axis (runtime robot USD: 5.37 mm spacer + 143.08 mm), used by the
    # G2 contact geometry and the CTEK 90d profiles.
    gripper_center_offset_m: float = option(0.14845, minimum=0.0, maximum=0.5)
    # G2 gripper contact geometry (auriga/robot/backends/robocoliseum/contact_geometry.py).
    # 'off' keeps the tool catalogue and every reply byte-identical (the ARX-only
    # robot_contact_overlay stays listed and unusable on G2). 'registered' registers the
    # measured G2 gripper geometry (gripper centre at flange + [0, 0,
    # gripper_center_offset_m], jaw axis, closed-jaw finger pads, fully open
    # fingers and their gap profile) so robot_contact_overlay, geometry_query
    # gripper_relative and depth_query grasp/place candidates work on G2 and
    # robot_information states it. 'registered' is a model-visible condition.
    contact_geometry: str = option('off', choices=('off', 'registered'))
    # Model-visible text profile of the motion options (docs/development/robocoliseum.md, switches of the
    # submission configuration). 'v3' keeps every schema byte-identical. 'v4a' slims only the
    # features whose own switch is on: ik_alternatives keeps only max_alternatives
    # (search values from the ik_alternative_* lists) and drops searched.families;
    # ik_seeds='multi' gets a one-line opt-out plus the optional
    # ik_seed_max_joint_change_rad bound. With those switches off, 'v4a' changes nothing.
    w34_profile: str = option('v3', choices=('v3', 'v4a'))
    # G2 embodiment profile (auriga/robot/backends/robocoliseum/embodiment.py). 'g2_omnipicker'
    # keeps every payload, reply and tool text byte-identical. 'g2_crsb_90d' is the Season II
    # finemanip robot (Genie 3.6 G2_crsB_90d.json, CTEK 90d jaw): Genie's ee_type
    # zhiyuan_gripper_ctek90d is accepted, gripper values are mapped linearly between Auriga's
    # convention (-0.785 open, 0 closed) and the jaw joint (gripper_wire_open_rad open,
    # gripper_wire_closed_rad closed) at the wire only, IK uses ik_urdf (default: the native
    # robot config's URDF instead of the IK-SDK G2_NO_GRIPPER.urdf, which is 5.7 cm off on
    # this arm), and robot_information gains a gripper note. Model-visible condition when on.
    # Season II robots (auriga/robot/backends/robocoliseum/embodiments/): 'g1_omnipicker', 'arx', 'agilex' and
    # 'g2_crsb_wuji' are EmbodimentSpecs; a profile whose module is still a stub raises
    # embodiment_profile_not_available, and OmniPicker- or 90d-calibrated switches raise on them (embodiments.validate).
    embodiment_profile: str = option('g2_omnipicker', choices=('g2_omnipicker', 'g2_crsb_90d', 'g1_omnipicker', 'arx',
                                                              'agilex', 'g2_crsb_wuji'))
    gripper_wire_open_rad: float = option(0.0, minimum=-0.5, maximum=0.5)
    gripper_wire_closed_rad: float = option(-0.91, minimum=-1.6, maximum=-0.05)
    # Arm IK URDF; null keeps the IK-SDK G2_NO_GRIPPER.urdf (g2_omnipicker) or the native robot
    # config's URDF (g2_crsb_90d). The solver config (ik_solver_config) is unchanged.
    ik_urdf: str | None = option(path=True)
    # 'g2op' (default) or 'all': the wbc robot's robot_information base note (backend.robot_information).
    s2_robot_notes_scope: str = option('g2op', choices=('g2op', 'all'))
    # Season II receipt/kinematics switches (auriga/robot/backends/robocoliseum/motion_report.py).
    # Every default keeps previews, receipts, observations and tool schemas byte-identical.
    # grasp_settle_rows > 0: after every gripper target change on a row where the arms and body stand
    # still, the compiled route keeps that row until the new jaw target has been held this many rows
    # (one chunk under chunk_dispatch, so no extra dispatch; without chunk_dispatch every added row is a
    # separate reply, i.e. a dispatch); previews report the added rows in grasp_settle.
    grasp_settle_rows: int = option(0, minimum=0, maximum=200)
    # Receipts label each gripper whose command changed or is closed: closed_to_limit_empty,
    # stalled_holding_at <rad>, still_moving, opened or opening_blocked_at <rad> (Auriga gripper radians,
    # measured vs commanded; thresholds below hold for the OmniPicker and the CTEK 90d alike). still_moving judges
    # the hold by grasp_settle_rows (60 rows when grasp_settle_rows is 0), which receipts report as
    # thresholds.settle_rows (motion_report.DEFAULT_LABEL_SETTLE_ROWS).
    grasp_outcome_receipts: bool = False
    # A settled empty close stops nearer its target than a close on a thin held object; the default 0.02 can
    # label such a hold empty, while 0.003 separates them.
    grasp_empty_gap_rad: float = option(0.02, minimum=0.001, maximum=0.3)
    grasp_thin_gap_rad: float = option(0.08, minimum=0.001, maximum=0.5)
    # 'v2': the receipt semantics no longer state that closed_to_limit_empty proves an empty jaw (a paper-thin
    # object can stop inside empty_gap_rad) and give typical empty and thin-object gaps.
    grasp_outcome_version: str = option('v1', choices=('v1', 'v2'))
    # Previews and receipts report joint travel, flange rotation and predicted TCP heights per arm, and
    # warn on large motions near the target/worked height, with a closed gripper, or with a joint vector
    # that was solved under a different waist.
    motion_risk_report: bool = False
    motion_risk_joint_travel_rad: float = option(3.0, minimum=0.1, maximum=50.0)
    motion_risk_wrist_rotation_deg: float = option(90.0, minimum=1.0, maximum=720.0)
    motion_risk_near_m: float = option(0.10, minimum=0.0, maximum=1.0)
    # Height references of near_contact: 'route_end' (the route's own final height, always) or 'descent' (the
    # route's final height only when the route ends at least motion_risk_near_m below its start, plus the
    # lowest height that arm worked at), so a level transit or a wrist turn high above the table is not near.
    motion_risk_near_reference: str = option('route_end', choices=('route_end', 'descent'))
    # Parallel-jaw symmetry (180 degrees about the flange approach axis z) for EEF targets: 'report'
    # solves the flipped orientation of every new target and reports both candidates' joint travel.
    ik_jaw_symmetry: str = option('off', choices=('off', 'report'))
    # True: the jaw-symmetry candidates are compared after the full preview (ik_seeds multi-seed rescue and
    # ik_alternatives) of the requested pose. An admitted request is reported admissible.
    ik_jaw_symmetry_after_preview: bool = False
    # Season II wbc (embodiment_profile 'g2_crsb_90d' with native_robot_config 'G2_crsB_90d_wbc.json';
    # auriga/robot/backends/robocoliseum/embodiments/wbc.py). chassis_control (requires chunk_dispatch) offers the
    # robot_base_move tool and robot_action wheels: every row carries the full POSE_DELTA [forward_m, left_m, yaw_rad]
    # (Genie 3.6 uses only the last row, relative to the chunk start), padded to the rows the move needs at the
    # planning limits below; commanded odometry and a base epoch are reported, never a measured pose.
    chassis_control: bool = False
    # The first actor reply of the episode carries wheels [0, 0, 0], which installs Genie's persistent base pose
    # servo (until then the base rolls freely and arm reaches push it). Later chunks omit wheels unless they move.
    chassis_engage_hold: bool = False
    chassis_speed_mps: float = option(1.0, minimum=.05, maximum=1.0)
    chassis_accel_mps2: float = option(1.05, minimum=.1, maximum=5.0)
    chassis_yaw_rate_rps: float = option(1.57, minimum=.05, maximum=1.57)
    chassis_yaw_accel_rps2: float = option(3.3, minimum=.1, maximum=20.0)
    chassis_margin_s: float = option(1.0, minimum=0.0, maximum=5.0)
    # g2_crsb_90d only: the jaw pinch point (closed finger-pad midpoint) along the flange +z axis, reported
    # in observations, previews and receipts and offered as robot_action eef_reference='pinch_point'.
    pinch_point: bool = False
    pinch_point_offset_m: float = option(0.2095, minimum=0.0, maximum=0.5)
    # Previews and receipts give each jaw's closing axis and approach axis in base_link.
    jaw_axis_report: bool = False
    # Receipts label an arm whose final flange position is farther than blocked_contact_residual_m from
    # the forward kinematics of its commanded joints: blocked_by_contact_target_not_reached.
    blocked_contact_receipts: bool = False
    blocked_contact_residual_m: float = option(0.05, minimum=0.005, maximum=1.0)
    # embodiment_profile='g2_crsb_wuji' only (auriga/robot/backends/robocoliseum/embodiments/wuji.py).
    # Each 20-joint hand follows one synergy from the open hand to a closed preset: 'power' (fingers wrap
    # toward the palm, thumb across) or 'pinch' (thumb and index pads meet).
    hand_synergy_preset: str = option('power', choices=('power', 'pinch'))
    # Simulator behind the CoRobot socket: 'isaac' (the Isaac table tasks) or a Genie 3.6 native dexmanip
    # runtime: 'libuipc' (cloth/bag), 'newton' (wok), 'mujoco' (Rubik). Natives need chunk_dispatch, a
    # keepalive below their reply timeout and native_episode_rows (their max rows; libuipc finalization
    # holds that long in one chunk). The native closing the connection ends the episode.
    native_runtime: str = option('isaac', choices=('isaac', 'libuipc', 'newton', 'mujoco'))
    native_episode_rows: int | None = option(None, minimum=1, maximum=100000)
    # Submission-compliant mode (auriga/core/submission_compliance.py; docs/design/
    # robocoliseum-submission-compliance.md). The official route-inference protocol keeps checker requirements,
    # task evaluation, live score progress and step budgets local to evaluation. True requires
    # features.sandbox_enabled and model.native_memories=false (ConfigError 'submission_compliance_requires:<names>')
    # and a fresh grasp_memory_dir, refuses launcher task notes, and bounds keepalive_hold_s by
    # HOSTED_ANSWER_BUDGET_S. False changes nothing.
    submission_compliance: bool = False
    # How a compliant run closes the actor's host file access when features.sandbox_enabled is false
    # (auriga/core/submission_host_guard.py; at most one, only with submission_compliance, never with the sandbox):
    # submission_host_guard=true checks at launch that this user can reach nothing a policy host does not need
    # (benchmark evaluator/task files, asset releases, archives, earlier runs and conversations, credentials,
    # Auriga sources that are not a verified submission export), and refuses the run otherwise (ValueError
    # 'submission_host_guard_refused:<count>:<paths>'); submission_host_guard_paths adds absolute paths that must
    # be unreachable as well. The hosted agent sets it
    # with --host-file-guard, and sets submission_host_guard_runs_root (absolute) to its session root: there the
    # guard allows only this episode's own directory, the agent and session records and the launcher logs.
    # submission_allow_unsandboxed_actor=true is the explicit waiver for local score estimation (the actor can read
    # the host); the run manifest records which one applied.
    submission_host_guard: bool = False
    submission_host_guard_paths: tuple[str, ...] = ()
    submission_host_guard_runs_root: str | None = None
    submission_allow_unsandboxed_actor: bool = False
    # Hosted mode (auriga/apps/robocoliseum_hosted) only: the hosted relay may send
    # the loopback text frame 'auriga-hosted/keepalive' to make the open request's keepalive hold row go
    # out now, before keepalive_hold_s, because the official 120 s answer limit also covers the frame
    # download the policy cannot see. Off: text frames are ignored as before.
    hosted_keepalive_control: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.submission_compliance:
            from .submission_compliance import check as check_submission_compliance
            check_submission_compliance(self)
        elif (self.submission_host_guard or self.submission_host_guard_paths or self.submission_host_guard_runs_root
              or self.submission_allow_unsandboxed_actor):
            raise ConfigError('submission_file_access_options_require_submission_compliance')
        if self.embodiment_profile not in ('g2_omnipicker', 'g2_crsb_90d'):
            # Season II 具身配置校验（stub 配置、native_robot_config、校准专用开关）。
            from .robocoliseum_schema import validate_embodiment_config
            validate_embodiment_config(self)
        if self.embodiment_profile == 'g2_crsb_90d':
            # OmniPicker-only geometry must not be presented for the CTEK jaw.
            if self.contact_geometry == 'registered':
                raise ConfigError('contact_geometry_registered_is_omnipicker_only')
            if self.native_robot_config not in ('G2_crsB_90d.json', 'G2_crsB_90d_wbc.json'):
                raise ConfigError('embodiment_profile_native_robot_config_mismatch')
            if self.gripper_wire_open_rad == self.gripper_wire_closed_rad:
                raise ConfigError('gripper_wire_open_equals_closed')
        elif self.pinch_point:
            # The pinch point is calibrated from the CTEK 90d finger pads only.
            raise ConfigError('pinch_point_is_g2_crsb_90d_only')
        if self.chassis_control or self.chassis_engage_hold:
            # Season II wbc 底盘控制：仅允许 G2_crsB_90d_wbc 机器人，且 chassis_control 需搭配 chunk_dispatch。
            from .robocoliseum_schema import validate_wbc_config
            validate_wbc_config(self)
        if self.grasp_thin_gap_rad < self.grasp_empty_gap_rad:
            raise ConfigError('grasp_thin_gap_rad_below_grasp_empty_gap_rad')
        for name, bound in (('ik_alternative_z_offsets_m', 0.5), ('ik_alternative_tilt_deg', 90.0),
                            ('ik_alternative_yaw_deg', 180.0)):
            values = getattr(self, name)
            if len(values) > 8 or any(value == 0 or abs(value) > bound for value in values):
                raise ConfigError(f'invalid_config_list:RoboColiseumConfig.{name}')
        if self.embodiment_profile != 'g2_crsb_wuji' and (
                self.hand_synergy_preset != 'power' or self.native_runtime != 'isaac'
                or self.native_episode_rows is not None):
            # Wuji hand and native-runtime options (embodiments/wuji.py) mean nothing on another robot.
            raise ConfigError('wuji_options_require_g2_crsb_wuji')


@dataclass(frozen=True)
class PolicyConfig(Section):
    python: str = option('~/.local/share/auriga-openpi-arx/bin/python', path='interpreter')
    checkpoint: str = option('/home/ckpt/robodojo_pi05_official/ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999', path=True)
    server_url: str | None = None


@dataclass(frozen=True)
class WallOssConfig(Section):
    """XPolicyLab WallX server and closed-loop bounds for robot_policy_delegate."""
    server_url: str | None = None
    # Extra equivalent servers; each episode connects to one of server_url + server_urls chosen by a stable hash of run_id.
    server_urls: tuple[str, ...] = ()
    # Interpreter with numpy, msgpack and websockets for the isolated client; null = gateway Python. Absolute path,
    # deliberately not resolved: a virtualenv's bin/python is a symlink and resolving it would drop the venv.
    python: str | None = None
    # Gate none: per-call budget when the actor omits max_policy_steps, and the upper bound of an actor-chosen budget.
    default_policy_steps: int = option(200, minimum=1, maximum=400)
    max_policy_steps: int = option(400, minimum=1, maximum=400)
    # Policy rows executed per inference. None = automatic: 24 at gate atom_l1_v1 with adapter atom and
    # atom_level_updates gripper (as at 0a55aaf), 16 otherwise (the official WallX setting); an explicit value always
    # wins (cortex/context/delegation_gate.replan_steps gives the value in force).
    replan_steps: int | None = option(None, minimum=1, maximum=48)
    timeout_s: float = option(60.0, minimum=1.0, maximum=600.0)
    chunk_timeout_s: float = option(120.0, minimum=1.0, maximum=300.0)
    ik_failure_stop_steps: int | None = option(16, minimum=1, maximum=50)
    # Delegation gate (cortex/context/delegation_gate.py):
    # WALL-OSS (adapter wallx):
    # - 'none': neutral description, actor-chosen budget (<= 400), no supervisor;
    # - 'naive_atomic_v1': untuned plain-English atomic/single-object baseline, bounded budget (e.g. 400), basic
    #   fixed-cadence camera completion/stall monitor;
    # - 'pickplace_v9': historical tuned WALL-OSS gate (whole-task/object instruction, budget up to 2000, supervisor);
    # StellarVLA-Atom (adapter atom; texts in cortex/context/atom_delegation_gate.py):
    # - 'atom_levels_v1' (instruction_levels model_choice): actor chooses Sub Task / per-arm Atom Task texts;
    # - 'atom_l3l2_v1' (instruction_levels l3_l2): actor writes one instruction sent as Atom's Sub Task under L3;
    # - 'atom_l1_v1' (instruction_levels model_choice; optionally with atom_synergy=true): per-arm motion lists with
    #   gripper-event transitions and optional Synergy v3 + Confidence Engine controls.
    gate: str = option('none', choices=('none', 'naive_atomic_v1', 'pickplace_v9',
                                        'atom_levels_v1', 'atom_l3l2_v1', 'atom_l1_v1'))
    # Supervised gates (naive_atomic_v1, pickplace_v9, atom_*): a call may use at most call_budget_fraction of the
    # episode's remaining native budget (the actor keeps the rest as a reserve), and at most call_budget_max_steps steps.
    call_budget_max_steps: int = option(2000, minimum=1, maximum=20000)
    call_budget_fraction: float = option(0.8, minimum=0.05, maximum=1.0)
    # Supervised camera monitor (runtime/policy/progress_monitor.py): every monitor_every_chunks chunks one stateless
    # chat/completions request (monitor_model at monitor_base_url, key read from monitor_key_file) answers normal / done /
    # takeover; the call stops on done or after monitor_takeover_consecutive takeover verdicts in a row.
    monitor_every_chunks: int = option(4, minimum=1, maximum=16)
    monitor_takeover_consecutive: int = option(1, minimum=1, maximum=200)
    monitor_model: str = 'gpt-6.1-sol'
    monitor_base_url: str | None = None
    monitor_key_file: str | None = None
    monitor_timeout_s: float = option(120.0, minimum=5.0, maximum=600.0)
    # Policy behind the server: 'wallx' = XPolicyLab WallX adapter (WALL-OSS, ``call``/``infer`` with keyframe memory);
    # 'atom' = StellarVLA-Atom (wall_x serving/robodojo, v1 ``infer`` with client-held atom memory).
    adapter: str = option('wallx', choices=('wallx', 'atom'))
    # adapter 'atom' only: how the delegated text maps onto Atom's task levels.
    # 'l3_l2' = native task instruction as L3 and the delegated instruction as the one L2 subtask (only L3 when the
    # two are the same text); 'l3' = the delegated instruction alone as L3 (neither sends L1);
    # 'model_choice' (gate atom_levels_v1) = native task instruction as L3, and the optional sub_task (L2) and
    # left_arm_motion / right_arm_motion (L1) the actor writes per call.
    instruction_levels: str = option('l3_l2', choices=('l3', 'l3_l2', 'model_choice'))
    # adapter 'atom' only: 'delegation' = a fresh Atom episode per call (empty memory, frames from 0); 'episode' =
    # consecutive calls of one RoboDojo episode continue one Atom episode (atom_index increasing, earlier atom-start
    # head frames kept as long-term memory; see AtomSession in policy_workers/xpolicylab_ws_client.py).
    atom_memory: str = option('delegation', choices=('delegation', 'episode'))
    # gate atom_levels_v1 / atom_l1_v1: supervisor cadence (chunks) of a call that sends an Atom Task. None = automatic:
    # 1 at gate atom_l1_v1 with adapter atom and atom_level_updates gripper (a check after every chunk, as at 0a55aaf),
    # 2 otherwise (2 chunks x 16 replan_steps = 32 steps = 1.28 s, matching macro-L1 duration); an explicit value always
    # wins (cortex/context/delegation_gate.atom_l1_monitor_every_chunks gives the value in force).
    atom_l1_monitor_every_chunks: int | None = option(None, minimum=1, maximum=16)
    # gate atom_levels_v1: 'fixed' = the actor's level texts stay fixed during a call; 'supervisor' = at its checks of a
    # call with a Sub Task and an Atom Task the supervisor may replace the Atom Task with the next motions (next_motion),
    # which starts a new Atom atom (runtime/policy/delegation.py).
    # gate atom_l1_v1 (adapter atom): 'gripper' = a call carries the motions of one step in order (the arm fields plus
    # next_motions, up to 3 more), each declaring per arm the gripper change that ends it (left_arm_ends_on /
    # right_arm_ends_on: close, open, none); when every arm declared close or open has made that transition on the
    # predicted rows (runtime/policy/gripper_events.py) the chunk is cut and the next motion starts as a new Atom atom, and
    # the call ends after the last one (stop_reason motions_done); the call budget is n motions x call_budget_max_steps
    # within the same share of the remaining native budget.
    atom_level_updates: str = option('fixed', choices=('fixed', 'supervisor', 'gripper'))
    # atom_level_updates = gripper: maximum post-trigger rows to wait for commanded gripper velocity plateau before
    # cutting the chunk (two-phase settlement; runtime/policy/gripper_events.py).
    atom_l1_max_close_settle_rows: int = option(2, minimum=0, maximum=23)
    atom_l1_max_open_settle_rows: int = option(2, minimum=0, maximum=23)
    # atom_level_updates = gripper: executed policy steps the policy keeps running under the same texts after the LAST
    # motion of a call ended on a gripper close, before the call returns (0 = return at once; runtime/policy/delegation.py).
    atom_l1_post_close_steps: int = option(0, minimum=0, maximum=96)
    # atom_level_updates = gripper: false (default, as at 0a55aaf) = a settled close advances / returns without the
    # measured-jaw confirmation (gripper_events.verify_physical_close is skipped, nothing is deferred); true = the
    # measured jaw is confirmed first.
    atom_l1_physical_close_check: bool = option(False)
    # atom_level_updates = gripper: true (default) = a gripper-event settle never carries into another inference; a
    # trigger in the last rows of a chunk is confirmed at the chunk's last executed row and the next motion starts at
    # the chunk end (earlier-harness timing), and an unconfirmed measured-jaw close is recorded but not deferred.
    atom_l1_settle_within_chunk: bool = option(True)
    # adapter atom: trajectory fusion v0 (runtime/policy/trajectory_fusion.py). 'off' = nothing; 'shadow' = record a
    # geometric summary of every executed chunk and the brake tail a hand-back would get, without executing it;
    # 'exec' = as shadow, and the brake tail (fusion_brake_rows predicted rows re-timed to decelerate) is executed
    # before the call returns after a supervisor verdict, the step budget or the last motion. The planner-facing
    # receipt is the same in every mode.
    fusion_mode: str = option('off', choices=('off', 'shadow', 'exec'))
    fusion_brake_rows: int = option(4, minimum=1, maximum=8)
    fusion_brake_on_takeover: bool = True
    # adapter atom: shadow Atom inference before every actor BatchAction that closes an open gripper or opens a closed
    # one (runtime/policy/shadow_grasp.py), with shadow_grasp_seeds samples, through a second policy client; nothing
    # it predicts is executed and the actor sees nothing of it. Data for the stage-2 grasp refiner.
    shadow_grasp: bool = option(False)
    # gate atom_l1_v1 with atom_level_updates = gripper: grasp snap (runtime/policy/trajectory_fusion.snap_rows). 'off'
    # = nothing; 'shadow' = robot_policy_delegate offers left_grasp_point_m / right_grasp_point_m (the actor's grasp
    # centre for an arm whose first motion ends on close) and every chunk records the shift it would get; 'exec' = as
    # shadow, and the arm's executed rows of the first motion are shifted so that the policy's grasp row reaches that
    # point (capped at atom_grasp_snap_max_shift_m; orientation and gripper unchanged). The field help states the cap
    # and the gate (atom_delegation_gate.grasp_point_help).
    atom_grasp_snap: str = option('off', choices=('off', 'shadow', 'exec'))
    # atom_grasp_snap: largest shift applied (metres), and the gate: shift only when the policy's predicted grasp row is
    # already within this distance of the actor's point (0 = always). A/B 2026-12-09 (atom-bench coarse60, 119 pairs):
    # shifts above about 2 cm lowered the first-grasp close rate (87% -> 77%), shifts below 2 cm did not.
    atom_grasp_snap_max_shift_m: float = option(0.10, minimum=0.0, maximum=0.2)
    atom_grasp_snap_near_m: float = option(0.0, minimum=0.0, maximum=0.5)
    shadow_grasp_seeds: int = option(2, minimum=1, maximum=4)
    # fusion_mode .. shadow_grasp_seeds are omitted from snapshots at their defaults (OMITTED_DEFAULT_FIELDS).
    # Two behaviours of the earlier harness (0a55aaf), the defaults with atom_level_updates = gripper (min motions 2,
    # hold steps 24; configs/atom-l1-single-motion.json selects 1 and 0). Other modes keep these defaults and their
    # texts are those of a single motion.
    # atom_level_updates = gripper: the least number of motion items a call gives. 1 = a single motion is allowed; 2 =
    # every call gives at least one next_motions item (a call with one motion is refused at admission).
    atom_l1_min_motions: int = option(2, minimum=1, maximum=2)
    # atom_level_updates = gripper with atom_l1_min_motions = 2: executed policy steps of a hold item (both arms keep
    # still: no arm motion, both end events none), after which it advances (trigger hold_elapsed) or, as the last item,
    # ends the call with motions_done; a supervisor done verdict during a hold is ignored. 0 = no hold items.
    atom_l1_hold_steps: int = option(24, minimum=0, maximum=2000)
    # gate atom_l1_v1 with atom_level_updates = gripper, atom_l1_min_motions = 2, atom_l1_hold_steps > 0 and
    # atom_l1_use not 'every' (automatic or suited), actor text only: true (default) = the actor hands over a
    # manipulation step whole, as one ordered motion list of any kinds of motion per call, and the texts describe a
    # policy that does no reasoning; false = the texts of atom_l1_use alone. No effect in any other mode or with an
    # explicit atom_l1_use = every (cortex/context/delegation_gate.atom_l1_whole_step gives whether it is in force).
    # The execution loop is the same either way.
    atom_l1_whole_step: bool = option(True)
    # atom_l1_whole_step in force, actor text only: true = the whole-step sentence on the steps the actor does itself
    # keeps only a step whose course depends on reading, counting or comparing while it runs (without 'whose target must
    # be computed or given as exact numbers'); false (default) = unchanged.
    atom_l1_whole_step_narrow_own: bool = option(False)
    # gate atom_l1_v1: 'send' = the native task instruction is Atom's Global Task (L3); 'omit' = the policy reads only
    # the Sub Task (L2) and the Atom Task (L1): every request still carries the native text as its instruction (the
    # server requires one) plus omit_global_task, and the server leaves the Global Task line out of the prompt.
    atom_global_task: str = option('send', choices=('send', 'omit'))
    # gate atom_l1_v1, actor-facing: true = robot_policy_delegate offers the optional per-call omit_global_task field;
    # false = the field is absent from the schema and field help, and a call that passes it is refused at admission
    # (runtime/policy/delegation.py). atom_global_task above is unaffected.
    atom_per_call_omit: bool = option(True)
    # gate atom_l1_v1, actor text only: 'every' = the actor plans and hands every simple arm motion to the policy;
    # 'suited' = the actor works with its own tools and hands over the motions the policy is suited to (loose end
    # tolerance), keeping motions that need a fit or an alignment. The call format (all task levels) is the same.
    # None = automatic: 'suited' while atom_l1_whole_step is in force (gripper mode defaults), 'every' otherwise; an
    # explicit value always wins (cortex/context/delegation_gate.atom_l1_use gives the value in force).
    atom_l1_use: str | None = option(None, choices=('every', 'suited'))
    # adapter 'atom': recent-frame wire mode ('auto' uses explicit_recent_v1 when advertised by hello_ack, 'explicit'
    # requires explicit_recent_v1 and fails fast if absent, 'strict' forces legacy strict mode).
    atom_recent_mode: str = option('auto', choices=('auto', 'explicit', 'strict'))
    # adapter 'atom', explicit recent mode: at most this many long-term memory frames (earlier atom starts and hand-back
    # frames; the most recent ones) per request; the current atom start and the Recent view are not counted. None = up to
    # the server capacity (10). No effect in strict mode (runtime/policy/policy_workers/xpolicylab_ws_client.py).
    atom_long_term_max: int | None = option(None, minimum=0, maximum=10)
    # adapter 'atom': explicitly opt in to legacy servers missing v2 hello_ack capabilities.
    atom_allow_legacy_server: bool = False
    # Optional minimum probability of Atom completing the delegated L2 subtask autonomously.
    # None disables judging; 0 requests scores without rejecting any scored candidate.
    atom_mc_min_probability: float | None = option(minimum=0, maximum=1)
    # Prompt of a scored request. 'l2_only': the request is rewritten to the current L2 alone (instruction = sub_tasks[0],
    # no L1, Global Task omitted), the protocol the judge was trained with. 'as_sent': the request keeps exactly the
    # levels and omit flag it carries without scoring (L3 sent or not, current L1 included) and only adds
    # atom_l2_mc_v1 = {remaining_steps, prompt: 'as_sent'}; it needs a current L2 (one-element sub_tasks).
    # Requires atom_mc_min_probability.
    atom_mc_prompt: str = option('l2_only', choices=('l2_only', 'as_sent'))
    # Optional number of leading inferences of a policy call that atom_mc_min_probability may reject (1: the first
    # inference only); later inferences are scored and recorded but always executed. None: every inference.
    # Requires atom_mc_min_probability.
    atom_mc_gate_inferences: int | None = option(minimum=1)
    # Unified Atom Synergy v3 contract (atom_l1_v1 + gripper): supports single- or multi-motion lists (up to 6
    # next_motions, min_motions=1, hold_steps=0, post_close_steps=24, physical_close_check=false), scoped recovery
    # without episode-wide bans, and explicit bi-modal ToolSpec controls (delegation_mode, lock_passive_arm,
    # supervision_mode). Omitted from snapshots at default (OMITTED_DEFAULT_FIELDS).
    atom_synergy: bool = False
    # Kinematic passive-arm lock in ee_chunk_motion.py: when a motion contract specifies one active arm and one idle
    # ("Keep still") arm, clamp the idle arm's target pose and gripper to its measured motion-start state and report
    # suppressed drift transparently in the receipt. Omitted at default.
    atom_lock_passive_arm: bool = False
    # Invalidate Atom's long-term episodic keyframe memory after any manual System 2 physical action (robot_action /
    # robot_wait / program_run action that advances native steps), preventing stale scene keyframes from stalling
    # subsequent delegations. Omitted at default.
    atom_invalidate_memory_on_manual_action: bool = False
    # How mc_remaining_steps is computed for MCJudge: 'native' sends the full episode remaining native budget (legacy);
    # 'call_budget_capped' sends min(call_remaining, native_remaining, atom_mc_remaining_steps_cap) so MCJudge stays
    # within its in-distribution training horizon. Omitted at default.
    atom_mc_remaining_steps_mode: str = option('native', choices=('native', 'call_budget_capped'))
    atom_mc_remaining_steps_cap: int = option(500, minimum=1, maximum=20000)
    # Post-hoc Platt/temperature calibration applied to MCJudge raw q_l2 before gating:
    # p_cal = sigmoid((logit(q_l2) + atom_mc_calibration_bias) / atom_mc_calibration_temperature).
    # Defaults (T=1.0, b=0.0) are the identity map. Omitted at default.
    atom_mc_calibration_temperature: float = option(1.0, minimum=0.05, maximum=20.0)
    atom_mc_calibration_bias: float = option(0.0, minimum=-20.0, maximum=20.0)
    # Judge-specific S3b logistic hazard normalization priors (defaults match legacy 70k Judge; override when deploying
    # calibrated 100k Judges so z_hazard is not biased by 70k's +0.9817 raw logit mean). Omitted at default.
    atom_mc_hazard_logit_mean: float = option(0.9817, minimum=-20.0, maximum=20.0)
    atom_mc_hazard_logit_std: float = option(2.1920, minimum=0.05, maximum=20.0)
    atom_mc_hazard_drop_mean: float = option(0.0984, minimum=0.0, maximum=1.0)
    atom_mc_hazard_drop_std: float = option(0.1993, minimum=0.01, maximum=2.0)
    # Optional soft-warning confidence band [atom_mc_min_probability, atom_mc_soft_warn_probability): delegations in
    # this band are admitted with shortened replan horizon and mandatory visual check rather than hard-rejected.
    atom_mc_soft_warn_probability: float | None = option(None, minimum=0.0, maximum=1.0)
    # Confidence/IK-modulated dynamic replan minimum steps (None disables; when set <= replan_steps, shrinks chunk
    # execution horizon under low calibrated confidence or elevated chunk IK failures). Omitted at default.
    atom_dynamic_replan_min_steps: int | None = option(None, minimum=4, maximum=48)
    # Enable online zero-cost kinematic health telemetry and stall/IK/aperture-slip early escalation signals.
    atom_kinematic_stall_guard: bool = False
    # Defer first non-collision supervisor takeover check until at least this many policy steps have executed in the
    # call (0 = legacy immediate check; e.g. 48 eliminates hair-trigger step-24 aborts). Omitted at default.
    monitor_min_takeover_steps: int = option(0, minimum=0, maximum=500)
    # Confidence-adaptive fast-path supervision: skip redundant mid-flight VLM checks during healthy high-confidence
    # progress (bounded by monitor_max_skip_chunks), immediately triggering VLM on any kinematic hazard or terminal
    # verification. Omitted at default.
    monitor_adaptive: bool = False
    monitor_max_skip_chunks: int = option(3, minimum=1, maximum=16)
    # Physical goal-state verification prompt for progress_monitor: accept valid interchangeable target objects/arms
    # and require verified physical seating/upright stability before returning verdict='done'. Omitted at default.
    monitor_goal_aware: bool = False
    # Optional reasoning_effort passed to /chat/completions supervisor calls (None omits field; 'low' speeds up VLM).
    monitor_reasoning_effort: str | None = option(None, choices=('minimal', 'low', 'medium', 'high'))
    # max_tokens passed to /chat/completions supervisor calls (default 400 matches legacy progress_monitor.py).
    monitor_max_tokens: int = option(400, minimum=64, maximum=2000)
    # Atom Synergy v4 contract (requires atom_synergy=true): enables multi-subtask autonomous queue (subtask_queue),
    # cognitive-physical decoupling prompts, 2-stage coarse_handoff, and factual next_action_guidance receipt hints.
    # Omitted from snapshots at default (OMITTED_DEFAULT_FIELDS).
    atom_synergy_v4: bool = False
    # Chunk-0 passive-arm conflict detection & zero-token GPU counterfactual arbitration (requires adapter='atom').
    # Detects large predicted displacement on a non-holding passive arm at Chunk 0 and either unlocks bimanual
    # coordination or runs a non-mutating swapped-arm counterfactual inference at 0 sim steps. Omitted at default.
    atom_arm_arbitration: bool = False
    atom_arm_conflict_min_disp_m: float = option(0.08, minimum=0.01, maximum=0.50)
    atom_arm_conflict_ratio: float = option(1.8, minimum=1.0, maximum=10.0)
    # In-loop zero-token empty-grasp micro-recovery retries per motion (0 disables; 1 in atom-synergy-v4.json).
    # Omitted at default.
    atom_empty_close_retry_max: int = option(0, minimum=0, maximum=3)
    # Deterministic upward lift (m) during an empty-close micro-recovery chunk before Atom re-grasps. Omitted at default.
    atom_empty_close_lift_m: float = option(0.035, minimum=0.005, maximum=0.15)
    # Adaptive high-confidence step budget extension multiplier (1.0 disables; 1.5 extends 144 -> 216 steps once when
    # execution is healthy and episode reserve allows). Omitted at default.
    atom_adaptive_budget_multiplier: float = option(1.0, minimum=1.0, maximum=3.0)
    # Gate M5 adaptive budget extension on calibrated probability (>= atom_adaptive_budget_min_confidence, or
    # atom_mc_soft_warn_probability when None) instead of legacy hardcoded raw q_l2 >= 0.45. Omitted at default.
    atom_adaptive_budget_use_calibrated: bool = False
    atom_adaptive_budget_min_confidence: float | None = option(None, minimum=0.0, maximum=1.0)
    # System 2 <-> Action Model Pareto frontier tier (None = default unbounded Synergy behavior):
    # - 'balanced': moderate LLM budget + whole_step batching;
    # - 'vla_primary': tight LLM budget prioritizing VLA delegation with short terminal fixes only;
    # - 'oneturn_vla': 1-turn whole-task VLA plan with initial images injected into Turn 1 + auto-finalization;
    # - 'pure_vla': 0-token direct Atom L3 closed-loop execution (no LLM thread or relay calls).
    # Omitted from snapshots at default (OMITTED_DEFAULT_FIELDS).
    atom_pareto_tier: str | None = option(None, choices=('balanced', 'vla_primary', 'oneturn_vla', 'pure_vla'))
    # Optional soft per-episode actor LLM-call cap for Pareto tiers (None disables; model.max_completed_responses stays
    # at the official RoboDojo benchmark limit of 180). Omitted from snapshots at default.
    atom_max_actor_calls: int | None = option(None, minimum=1, maximum=180)
    # When True and completed actor LLM calls reach atom_max_actor_calls while native_episode.ended is False, cleanly
    # advance physics through Harness.execute (stationary hold chunks, plus safe empty-arm return-home in oneturn_vla)
    # until native_episode.ended == True and close model admission so scoring preserves the true native score without
    # task_limit penalties. Omitted from snapshots at default.
    atom_finalize_on_call_cap: bool = False
    # When True alongside atom_finalize_on_call_cap, hitting atom_max_actor_calls hands the remaining native steps
    # over to zero-LLM Pure-VLA L3 closed-loop execution before final stationary tail settlement instead of freezing
    # immediately in stationary hold. Omitted at default.
    atom_finalize_vla_fallback: bool = False
    # Atom Synergy v6 contract (requires atom_synergy_v4=true): sharpens physical capability boundaries (excluding
    # continuous liquid/granular pouring, form-fitted recessed cavities/narrow slots/hook loops, and colinear metric
    # rank lineups), broadens omit_global_task=true for category/rule-templated global tasks, and promotes direct
    # post-delegation continuation without redundant re-observation turns. Omitted at default.
    atom_synergy_v6: bool = False
    # Zero-step Chunk-0 L3 -> L2+L1 counterfactual prompt-shift rescue: when Chunk-0 calibrated confidence falls below
    # atom_mc_min_probability while L3 Global Task is included, probe omit_global_task=True non-mutatingly and adopt
    # L2+L1 execution if calibrated confidence >= max(eff_threshold, atom_mc_omit_l3_min_probability). Omitted at default.
    atom_mc_omit_l3_fallback: bool = False
    atom_mc_omit_l3_min_probability: float = option(0.34, minimum=0.0, maximum=1.0)
    # Optional separate logit calibration bias applied when omit_global_task=True (L2+L1 only, without L3's +1.7285
    # positive logit shift); None reuses atom_mc_calibration_bias. Omitted at default.
    atom_mc_calibration_bias_omit_l3: float | None = option(None, minimum=-20.0, maximum=20.0)
    # Optional episode-level circuit breaker after N consecutive 0-completion policy delegations (monitor_takeover or
    # atom_low_confidence with 0 completed subtasks): fast-rejects further delegation probes at 0 steps so System 2
    # completes remaining phases directly with robot_action. Omitted at default.
    atom_max_non_progress_calls: int | None = option(None, minimum=1, maximum=20)


@dataclass(frozen=True)
class ImagesConfig(Section):
    feedback_policy: str = option('all', choices=('all', 'adaptive'))
    transport_format: str = option('webp', choices=('webp', 'jpeg'))
    webp_quality: int = option(85, minimum=1, maximum=100)
    webp_method: int = option(4, minimum=0, maximum=6)
    jpeg_quality: int = option(95, minimum=1, maximum=100)
    storage_jpeg_quality: int = option(95, minimum=1, maximum=100)
    reuse_exact_images: bool = True
    # Model proxy: a /responses body over 4.5 MB keeps the opening and recent
    # images and replaces the middle ones with observation_id placeholders, once
    # per compaction cycle; an image_compression_failed retry trims further.
    # False forwards the native history unchanged.
    trim_oversized_requests: bool = True
    # Same trim when inline images exceed this count (provider limit is 64); 0 disables.
    trim_max_inline_images: int = option(60, minimum=0, maximum=1000)
    # Model proxy trim strategy: 'window' preserves legacy sliding middle-window trim;
    # 'anchor_preserving' pins the initial anchor and advances watermark monotonically in coarse chunks to avoid
    # repeated KV-cache prefix invalidation. Omitted from snapshots at default.
    trim_mode: str = option('window', choices=('window', 'anchor_preserving'))


@dataclass(frozen=True)
class LibraryConfig(Section):
    root: str = option('~/exp/auriga', path=True)
    port: int = option(8780, minimum=0, maximum=65535)
    scan_interval: float = option(1, minimum=0.1, maximum=60)
    public_origin: str | None = None
    task_source_root: str | None = option(path=True)


@dataclass(frozen=True)
class OomRetryConfig(Section):
    max_retries: int = option(2, minimum=0, maximum=20)
    initial_delay_s: float = option(60, minimum=1)
    backoff_multiplier: float = option(2, minimum=1)
    max_delay_s: float = option(300, minimum=1)


@dataclass(frozen=True)
class SceneConfig(Section):
    root: str = option('runs/local_scene', path=True)
    port: int = option(8770, minimum=0, maximum=65535)
    max_workers: int = option(2, minimum=1)
    max_queue: int = option(4, minimum=1)
    max_blob_store_bytes: int = option(536870912, minimum=1)


@dataclass(frozen=True)
class QueueConfig(Section):
    max_parallel: int | None = option(60, minimum=1)
    memory_per_case_mib: int = option(11264, minimum=1)
    gpu_headroom_mib: int = option(0, minimum=0)
    wait_timeout_s: float = option(1800, minimum=0.001)
    oom_retry: OomRetryConfig = field(default_factory=OomRetryConfig)
    wake_enabled: bool = True
    wake_thread: str | None = None
    wake_codex: str = 'codex'
    wake_remote: str | None = None


ENV_NAME_PATTERN = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
ANTHROPIC_BASE_URL = 'https://api.anthropic.com'


@dataclass(frozen=True)
class UpstreamConfig(Section):
    """Where an agent backend's model requests are forwarded by the local accounting relay.

    Real credentials never live in the config: only the NAME of the environment variable that holds the key is stored,
    and the value is read by the gateway process at launch. The agent process itself only sees a local placeholder.
    """
    # Credential source. "explicit" = use wire_api/base_url/api_key_env below; "codex_home" = reuse the Codex credential
    # source (model.codex_home config.toml + auth.json) on the OpenAI Responses wire; "claude_settings" = read the
    # Anthropic Messages endpoint and key from a Claude Code settings file (`settings` below), claude_code only.
    source: str = option('explicit', choices=('explicit', 'codex_home', 'claude_settings'))
    # Claude Code settings.json in the official format, used when source is "claude_settings": `env.ANTHROPIC_BASE_URL`
    # (default https://api.anthropic.com) and `env.ANTHROPIC_AUTH_TOKEN` (sent as Authorization: Bearer) or
    # `env.ANTHROPIC_API_KEY` (sent as x-api-key). Read by the gateway only; the key is never copied into the run
    # archive or the agent. A relative path is resolved next to the config file that sets it. null = not set.
    settings: str | None = option(None, path=True)
    # Wire protocol of the upstream endpoint; null = the backend's own default (claude_code: anthropic_messages).
    wire_api: str | None = option(None, choices=('anthropic_messages', 'openai_responses', 'openai_chat'))
    # http(s) base URL of the upstream API, without credentials, query or fragment (e.g. https://api.anthropic.com).
    # null = not set (a backend that needs it rejects the launch).
    base_url: str | None = None
    # NAME (not value) of the environment variable holding the API key, e.g. ANTHROPIC_API_KEY. null = not set.
    api_key_env: str | None = None
    # Header carrying the key: "bearer" = Authorization: Bearer <key>; "x-api-key" = x-api-key: <key>.
    auth_scheme: str = option('bearer', choices=('bearer', 'x-api-key'))
    # Free label of the serving provider; keys price cards and resume identity, never sent upstream. null = unlabelled.
    provider: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.base_url is not None:
            try:
                parts = urlsplit(self.base_url)
                parts.port  # Raises ValueError for a malformed port.
            except ValueError as error:
                raise ConfigError('invalid_upstream_base_url') from error
            if (parts.scheme not in ('http', 'https') or not parts.hostname or parts.username is not None
                    or parts.password is not None or parts.query or parts.fragment or '?' in self.base_url
                    or '#' in self.base_url):
                raise ConfigError('invalid_upstream_base_url: http(s) URL without credentials, query or fragment')
        if self.api_key_env is not None and not ENV_NAME_PATTERN.match(self.api_key_env):
            raise ConfigError('invalid_upstream_api_key_env: expected an environment variable NAME, never the key')
        if self.source == 'claude_settings' and not self.settings:
            raise ConfigError('upstream_claude_settings_requires_settings: set upstream.settings to a Claude Code '
                              'settings.json path')


def _anthropic_upstream():
    return UpstreamConfig(wire_api='anthropic_messages', base_url=ANTHROPIC_BASE_URL, api_key_env='ANTHROPIC_API_KEY',
                          auth_scheme='x-api-key', provider='anthropic')


@dataclass(frozen=True)
class ClaudeCodeConfig(Section):
    """Settings of the Claude Code agent backend (agent.backend = "claude_code"; optional extra auriga-harness[claude])."""
    # Absolute path of the Claude Code CLI binary; null = the CLI bundled with the pinned claude-agent-sdk.
    cli_path: str | None = option(path=True)
    # Upstream model endpoint. Defaults: anthropic_messages wire, https://api.anthropic.com, ANTHROPIC_API_KEY, x-api-key, "anthropic".
    upstream: UpstreamConfig = field(default_factory=_anthropic_upstream)
    # How task context reaches the model each turn: "full" = complete state every turn; "delta" = only what changed
    # since the previous delivery.
    context_delivery: str = option('full', choices=('full', 'delta'))
    # true (default) = the native subagent tool (Agent/Task) stays available; false = the actor works alone.
    subagents: bool = True
    # Token window (tokens, 100000..1000000) at which native auto-compaction triggers; null = the CLI default.
    auto_compact_window_tokens: int | None = option(None, minimum=100000, maximum=1000000)


@dataclass(frozen=True)
class OpenCodeConfig(Section):
    """Settings of the OpenCode agent backend (agent.backend = "opencode"; binary installed outside the Python env)."""
    # Absolute path of the platform binary of the pinned opencode-ai release (not the node wrapper); null = not set.
    executable: str | None = option(path=True)
    # Upstream model endpoint; wire_api, base_url and api_key_env must be supplied (or source "codex_home").
    upstream: UpstreamConfig = field(default_factory=UpstreamConfig)
    # Model context window in tokens (model limit.context); drives native auto-compaction.
    context_limit_tokens: int = option(200000, minimum=1)
    # Maximum tokens generated per model call (model limit.output).
    output_limit_tokens: int = option(32000, minimum=1)
    # How task context reaches the model each turn: "full" or "delta" (as claude_code.context_delivery).
    context_delivery: str = option('full', choices=('full', 'delta'))
    # true (default) = the native subagent (task) tool is available; false = the actor works alone.
    subagents: bool = True


EVIDENCE_UPSTREAM_WIRES = ('openai_responses', 'anthropic_messages')


@dataclass(frozen=True)
class EvidenceConfig(Section):
    """Client of the evidence helpers (features.visual_review_model and features.self_briefing; design 04 section 9).

    Omitted from snapshots while unchanged, so Codex snapshots and frozen-checkout projections stay byte-identical.
    """
    # Which client answers visual review and self-briefing. "native" (default) = the backend's own evidence helper where
    # it has one (Codex: CodexEvidenceAgent, a fresh ephemeral Codex app-server thread); backends without one always use
    # the relay client. "relay" = RelayEvidenceClient on every backend: one fresh, streamed, tool-free model request per
    # helper call through the run's own model relay (same counted model.max_completed_responses budget, retries,
    # recovery gate and egress scrub). Arms of a harness comparison that enable an evidence feature must all set "relay".
    client: str = option('native', choices=('native', 'relay'))
    # Upstream the relay client sends features.visual_review_model requests to, bound on the run's relay as the
    # "evidence" upstream (its own wire and credentials; the shared budget). Needed when the actor's upstream cannot
    # serve the review model, e.g. {"source": "codex_home"} for Sol review next to an anthropic_messages actor.
    # null (default) = the actor's own upstream. Self-briefing always uses the actor's model and upstream. Only the
    # relay client uses it: with client "native" on Codex it is refused. wire_api must be openai_responses or
    # anthropic_messages; "explicit" needs wire_api and base_url, "codex_home" implies openai_responses.
    upstream: UpstreamConfig | None = None

    def __post_init__(self):
        super().__post_init__()
        upstream = self.upstream
        if upstream is None:
            return
        if upstream.wire_api == 'openai_chat':
            raise ConfigError('evidence_upstream_wire_not_implemented:openai_chat: choose openai_responses or '
                              'anthropic_messages for agent.evidence.upstream.wire_api')
        if upstream.source == 'codex_home':
            if upstream.wire_api not in (None, 'openai_responses'):
                raise ConfigError('evidence_upstream_codex_home_requires_openai_responses')
        elif upstream.wire_api not in EVIDENCE_UPSTREAM_WIRES or upstream.base_url is None:
            raise ConfigError('evidence_upstream_requires_wire_api_and_base_url: set agent.evidence.upstream.wire_api '
                              'and base_url, or source "codex_home"')


@dataclass(frozen=True)
class AgentConfig(Section):
    """Which agent runtime drives the actor. Default codex; the section is omitted from snapshots while unchanged.

    model.name, model.effort, model.price_card, a positive model.max_completed_responses,
    model.http_503_provider_unavailable and model.transport_recovery apply to every backend; model.codex_home,
    model.native_memories, the CODEX_ONLY_MODEL_SETTINGS (model.request_model_aliases, compaction_tool_namespaces,
    route_failover) and a null model.max_completed_responses are Codex-only (another backend refuses a non-default
    value of those, Config.__post_init__), as are the CODEX_ONLY_ENVIRONMENTS.
    """
    # Agent runtime: "codex" (native Codex app-server), "claude_code" or "opencode". CLI: --agent-backend.
    backend: str = option('codex', choices=('codex', 'claude_code', 'opencode'))
    claude_code: ClaudeCodeConfig = field(default_factory=ClaudeCodeConfig)
    opencode: OpenCodeConfig = field(default_factory=OpenCodeConfig)
    # Evidence helper client (visual review, self-briefing); see EvidenceConfig.
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)

    def __post_init__(self):
        super().__post_init__()
        if self.backend == 'codex' and self.evidence.client == 'native' and self.evidence.upstream is not None:
            # CodexEvidenceAgent always uses the actor's provider; an evidence upstream would be silently ignored.
            raise ConfigError('evidence_upstream_requires_relay_client: set agent.evidence.client="relay" or remove '
                              'agent.evidence.upstream (the native Codex evidence agent uses the actor provider)')

    def to_dict(self):
        # The default evidence section is omitted so agent snapshots of earlier checkouts stay identical.
        value = super().to_dict()
        if self.evidence == EvidenceConfig():
            value.pop('evidence', None)
        return value


# Environments that run only on the Codex agent backend ('<environment>_requires_codex_agent_backend').
CODEX_ONLY_ENVIRONMENTS = ('robocasa', 'robocoliseum')
# ModelConfig settings only the Codex session implements, each with the code that refuses a non-default value on
# another agent backend (which would ignore it silently).
CODEX_ONLY_MODEL_SETTINGS = (('request_model_aliases', 'request_model_aliases_require_codex_backend'),
                             ('compaction_tool_namespaces', 'compaction_tool_namespaces_requires_codex_backend'),
                             ('route_failover', 'route_failover_requires_codex_backend'))


ROBOCASA_COMPLIANCE_PROFILES = ('none', 'policy_observations_v2')
ROBOCASA_SUCCESS_CHECKS = ('action_end', 'every_step')
ROBOCASA_HORIZONS = ('none', 'official')
ROBOCASA_CAMERA_SETS = ('rpent_v1', 'official_v1')
ROBOCASA_STATE_RECORDS = ('none', 'observation_v1')
ROBOCASA_EPISODE_IDENTITIES = ('full', 'instruction_only')
ROBOCASA_TRIAL_PROTOCOLS = ('independent', 'official_sequential')
# The robocasa settings of the compliant worker (the compliance profile and its worker settings, the public task rules,
# the step receipts and estimates, the motion switches, carry safety and the trial protocol); at their defaults a run
# behaves as on a checkout without them, so the queue omits them for older frozen checkouts.
ROBOCASA_COMPLIANT_SETTINGS = ('compliance', 'success_check', 'horizon', 'cameras', 'state_record', 'episode_identity',
                               'public_task_rules', 'stage_step_receipts', 'preview_step_estimates',
                               'speed_control', 'step_economy', 'carry_safety', 'trial_protocol')
# The robocasa switches of the technical-report condition (configs/robocasa-report.json; see RoboCasaConfig). Off, a run
# behaves as on a checkout without them (the reproduction revisions of the development and official conditions), so the
# queue omits them at their defaults for such frozen checkouts and refuses a run that sets one there.
ROBOCASA_REPORT_SETTINGS = ('legacy_worker_contract', 'legacy_task_queries', 'legacy_navview_camera',
                            'legacy_world_maps', 'legacy_observation_contract', 'legacy_continuation')
# The run fields of a sequential trial protocol (RunConfig); null outside one, which a checkout without them runs as.
TRIAL_RUN_FIELDS = ('trial_index', 'inherited_artifact', 'inherited_artifact_sha256')
# Settings each compliance profile requires, as (dotted setting, required value, why). policy_observations_v2: the
# actor sees the official cameras and robot proprioception plus depth-derived world points, camera parameters and
# SAM 3.1 masks (more than the official RGB-only policy observation; see the compliance field below) and the
# instruction, no success signal reaches it while the episode runs, its shell and helper
# programs are sandboxed without package egress (a package index could serve simulator or task code), no operator
# text or auxiliary model adds to what it reads, and nothing persists across episodes (no resumed thread;
# validate_launch checks the grasp-memory directory).
ROBOCASA_COMPLIANCE_REQUIREMENTS = {
    'policy_observations_v2': (
        ('robocasa.legacy_task_queries', False, 'privileged task predicates and success flag'),
        ('robocasa.legacy_worker_contract', False, 'task, split and seed in the capabilities'),
        ('robocasa.legacy_navview_camera', False, 'non-official navview camera'),
        ('robocasa.legacy_world_maps', False, "RPent record, which reads RPent's success check after every action"),
        ('robocasa.legacy_observation_contract', False,
         'the frozen report texts: the contract naming the privileged tools and navview, the guidance naming the task '
         'predicates and the episode end'),
        ('robocasa.legacy_continuation', False, 'continuation text that says the task is unfinished'),
        ('robocasa.success_check', 'every_step', 'the official per-step success check'),
        ('robocasa.cameras', 'official_v1', 'the official policy cameras'),
        ('robocasa.state_record', 'observation_v1', 'world maps from the official cameras only'),
        ('robocasa.episode_identity', 'instruction_only', 'only the language instruction identifies the episode'),
        ('features.sandbox_enabled', True, "OS isolation of the actor's shell and helper programs"),
        ('features.sandbox_package_egress', False, 'no package index reachable from the sandbox'),
        ('features.completion_guidance', 'none', 'no completion guidance'),
        ('model.native_memories', False, 'no native memory across episodes'),
        ('run.task_notes', None, 'operator text in the task prompt'),
        ('run.task_notes_source', None, 'operator text in the task prompt'),
        ('features.self_briefing', False, 'an auxiliary model turn that writes notes into the task prompt'),
        ('features.visual_review_model', None, 'an auxiliary model that reviews images for the actor'),
        ('run.resume', False, "a resumed run gives a new simulator episode the earlier episode's thread"),
    ),
}


def robocasa_compliance_violations(config):
    """``['<setting>=<value> (requires <value>: <why>)', ...]`` for every setting the config's robocasa.compliance
    profile forbids, in requirement order; empty for profile 'none' or a compliant configuration."""
    violations = []
    for dotted, required, why in ROBOCASA_COMPLIANCE_REQUIREMENTS.get(config.robocasa.compliance, ()):
        value = config
        for part in dotted.split('.'):
            value = getattr(value, part)
        if value != required or type(value) is not type(required):
            violations.append(f'{dotted}={json.dumps(value)} (requires {json.dumps(required)}: {why})')
    return violations


@dataclass(frozen=True)
class RoboCasaConfig(Section):
    """RoboCasa365 kitchen backend (auriga/robot/backends/robocasa); read only when backend.environment='robocasa'.

    backend.root is the RPent checkout providing robots/robocasa and rpent, backend.python the RoboCasa
    interpreter. success_check, horizon, cameras, state_record and episode_identity select the worker behaviour of the
    compliant condition, and the worker receives each of them explicitly. compliance names a profile those settings
    must meet. The legacy_* switches (ROBOCASA_REPORT_SETTINGS) together make the technical-report condition
    (configs/robocasa-report.json): the model-visible behaviour of the frozen v1 package that measured the technical
    report's RoboCasa365 result, with in-episode ground-truth task feedback and no native step limit. Their names are
    those of the evaluated revision 48f64ee, so its archives load; all default off, and every compliance profile
    refuses each of them. The section is omitted from snapshots while unchanged.
    """
    # Kitchen layout/object split passed to RPent's facade (robocasa create_env semantics).
    split: str = option('target', choices=('target', 'pretrain', 'all'))
    # RoboCasa asset tree exported to the worker as ROBOCASA_ASSETS_PATH; null keeps the installed default.
    assets_path: str | None = option(path=True)
    # The lift_masks query and object_table capability: SAM masks lifted on world maps (needs world points: the RPent
    # record of legacy_world_maps or state_record='observation_v1').
    object_table: bool = False
    # Technical-report condition: the worker contract of the v1 package. The capabilities add task, split, seed and
    # native_evaluator (the episode identity, which the actor reads in its startup capabilities) and omit observer_video
    # and versions; the robot state carries no torso height. Off (default): capabilities without the episode identity,
    # robot state with the torso height. Requires legacy_observation_contract (only its observation contract omits the
    # torso height); refused with episode_identity 'instruction_only' and by every compliance profile. Use:
    # configs/robocasa-report.json only.
    legacy_worker_contract: bool = False
    # Technical-report condition: ground-truth task feedback inside the episode. The worker answers the backend queries
    # success_criteria (the source text of the task's env._check_success and the helpers it calls) and task_progress
    # (the live values of the flags, counters and sub-predicates that check uses, floats rounded to 4 decimals and
    # non-finite values dropped, plus whether the check passes now), published as actor tools of the same names, and
    # adds the same task_progress to every executed robot_action receipt; each read runs the success check outside
    # env.step. Off (default): no task feedback. Requires legacy_observation_contract (only its texts document the
    # tools and the receipt field); refused with success_check 'every_step' and by every compliance profile. Use:
    # configs/robocasa-report.json only.
    legacy_task_queries: bool = False
    # Technical-report condition: the base-mounted floor camera mobilebase0_navview published as a third actor camera,
    # 'navview', after agentview and wrist (not an official RoboCasa365 policy camera). Off (default): agentview and
    # wrist. Requires cameras 'rpent_v1' and legacy_observation_contract; refused by every compliance profile. Use:
    # configs/robocasa-report.json only.
    legacy_navview_camera: bool = False
    # Technical-report condition: RPent's world-map record. After the reset and after every action the worker writes one
    # RPent EnvState record (RGB, rendered depth and the per-pixel world xyz map, metres, of agentview, wrist and
    # navview) and keeps the maps of the latest 25 records (RPent's own retention window, declared as
    # capabilities.object_table.map_window_steps); RPent's record also reads RPent's success check after every action.
    # back_project_batch and query_world_map are RPent's own tools on it (their frozen contracts:
    # robot/backends/robocasa/robocasa_tools.json), and stage target_px and object_table lifts read the same maps
    # (navview's depth far plane from agentview's record, as RPent records none for navview). Off (default): no RPent
    # record. Excludes state_record (one world-point record per run); requires cameras 'rpent_v1' and
    # legacy_observation_contract; refused with success_check 'every_step' and by every compliance profile. Use:
    # configs/robocasa-report.json only.
    legacy_world_maps: bool = False
    # Technical-report condition: the frozen model-visible texts of the v1 package, byte for byte. The startup
    # observation contract (cortex/context/robocasa_guidance.py REPORT_OBSERVATION_CONTRACT), the shared ARX execution
    # text and handoff policy of the actor instructions, the robot-information briefing ahead of the harness
    # instructions, the task-prompt sentence that the environment ends execution on its terminal condition, the report
    # guidance with guidance on (REPORT_GUIDANCE) and the report tool definitions (runtime/tools/plugins/
    # robocasa_report_tools.json and RPent's world-map contracts). The frozen texts keep two defects of the measured
    # condition: the observation contract says robot_action is not available although it is the physical tool, and the
    # execution text is the ARX one. Off (default): the RoboCasa contract, an observation contract naming what the run
    # delivers, the RoboCasa execution contract and the current tool contracts, none of which names a task predicate or
    # the episode end. Requires legacy_navview_camera and legacy_world_maps; refused with public_task_rules,
    # stage_step_receipts, preview_step_estimates, speed_control, step_economy, carry_safety (whose texts exist only in
    # the current contract) and by every compliance profile. Use: configs/robocasa-report.json only.
    legacy_observation_contract: bool = False
    # The RoboCasa365 domain guidance (auriga/cortex/context/robocasa_guidance.py) appended to the actor instructions
    # with the run's model-response budget; its rules follow the published tools. With legacy_observation_contract it is
    # the frozen report text (REPORT_GUIDANCE: request budget, target_px world-map pixels, task_progress on every result
    # and the episode end at the task's success check), which then needs legacy_world_maps and legacy_task_queries.
    guidance: bool = False
    # Technical-report condition: the continuation turn of the v1 package. An actor turn that ends before the native
    # terminal is answered with "任务还没完成，请继续。" ("the task is not finished yet, please continue": it tells the
    # actor the task is unfinished) and, with features.bounded_continuation, the recovery advice in its wording for a
    # run without a native step limit (no step budget in the text or the recovery context). Off (default): the neutral
    # text, which asserts nothing about the task, and the neutral recovery wording. Requires
    # legacy_observation_contract; refused by every compliance profile. Use: configs/robocasa-report.json only.
    legacy_continuation: bool = False
    # Fail-closed compliance profile: 'none' (no profile) or 'policy_observations_v2' (the compliant condition; no
    # ground-truth success signal during the episode, no memory across episodes). Its observations are the official
    # RGB cameras and proprioception plus simulator-rendered metric depth and per-frame camera intrinsics/extrinsics
    # (as world points) and SAM 3.1 masks, more than the official RGB-only policy observation; the name is kept for
    # the archives of the evaluated revision 48f64ee. Checked whenever the configuration is built: the profile never
    # changes a setting, every setting it forbids is refused (robocasa_compliance_violations) and validate_launch also
    # checks the run's grasp-memory directory. While the run executes, evaluator fields are rejected at any depth of
    # actor- and program-readable data and the model relay closes admission at the native terminal.
    compliance: str = option('none', choices=ROBOCASA_COMPLIANCE_PROFILES)
    # When the worker reads RoboCasa's success predicate (env._check_success). 'action_end': through RPent's env
    # client when a receipt or the evaluation is built, i.e. at the end of each stage program. 'every_step': exactly
    # once after every env.step, the order of the official gym wrapper, and nowhere else; the first success is latched
    # and ends the episode right after that step.
    success_check: str = option('action_end', choices=ROBOCASA_SUCCESS_CHECKS)
    # Native step limit in env.step calls (one 20 Hz control step each). 'none' (RoboCasa runs with ignore_done and no
    # limit) or 'official' (the task's horizon in RoboCasa's dataset registry, checked by the worker against its pinned
    # table; the episode ends after exactly that many steps unless it succeeded first, and a success at the last step
    # counts). 'official' needs success_check='every_step'.
    horizon: str = option('none', choices=ROBOCASA_HORIZONS)
    # Actor cameras and their robosuite cameras. 'rpent_v1': agentview (robot0_agentview_left) and wrist
    # (robot0_eye_in_hand), plus navview with legacy_navview_camera. 'official_v1': the official RoboCasa365 policy
    # cameras, agentview (robot0_agentview_left), agentview_right (robot0_agentview_right) and wrist
    # (robot0_eye_in_hand), everywhere the worker names a camera (observations, world maps, lifts, the object table).
    cameras: str = option('rpent_v1', choices=ROBOCASA_CAMERA_SETS)
    # Per-action observation record behind the world-map reads. 'none': no record (back_project_batch,
    # query_world_map, stage target_px and object-table lifts unavailable). 'observation_v1': the worker's own record of
    # robot proprioception, the command and its result, and per actor camera its RGB, rendered metric depth, camera
    # intrinsics and per-frame pose and the world map computed from them; it never reads task or evaluator state.
    # legacy_world_maps is the technical-report condition's RPent record instead; the two are exclusive.
    state_record: str = option('none', choices=ROBOCASA_STATE_RECORDS)
    # What the worker discloses about the episode. 'full': exception texts reach the replies as raised, and the refusal
    # after the native terminal names the episode end (legacy_worker_contract adds task, split and seed to the
    # capabilities). 'instruction_only': only the episode's language instruction (legacy_worker_contract refused), and
    # the text of an exception reaches a reply (an error, a receipt reason or a stage reason) only when it is one of the
    # worker's own request codes (a plain ValueError whose whole text matches robocasa/worker.py REQUEST_CODE, e.g.
    # invalid_stage_field:...) or a declared native failure (GPU out of memory, render corruption; the host replaces
    # both with its fixed failure text). Every other exception, any other ValueError included (simulator, numpy, motion
    # and IK, preview, lift and state-read code), becomes robot_native_error:<site> or robot_worker_error:<operation>,
    # and its traceback stays in the worker log. After the native terminal the replies name no episode end either (the
    # stage reason 'stopped', the refusal code robot_request_refused).
    episode_identity: str = option('full', choices=ROBOCASA_EPISODE_IDENTITIES)
    # The public success conditions of the episode's task (cortex/context/robocasa_task_rules_v2.json: the Target50
    # tasks' rules restated from the public RoboCasa source at a pinned commit) appended to the benchmark task prompt,
    # with one sentence of the domain guidance asking the actor to check every listed condition against measured
    # evidence before it ends a turn as complete. Static text, the same for every episode of a task and archived with
    # the run (manifest public_task_rules); a benchmark run of a task without an entry is refused. Off: no rules.
    public_task_rules: bool = False
    # Per-stage step receipts: every stage row of a robot_action execute receipt adds native_steps, the env.step calls
    # (20 Hz control steps) that stage spent including its hidden parts (post-motion holds, gripper ramps, backoffs,
    # the re-record hold, carry check, tuck and the base calibration), and native_step_parts, the same steps by part;
    # the rows sum to the receipt's executed_native_steps. Off: the receipts without them.
    stage_step_receipts: bool = False
    # Preview step estimates: robot_action mode='preview' adds to every stage row estimated_native_steps (the control
    # steps the stage is expected to spend if each motion reaches its target), its range and its terms, priced by the
    # data-fitted cost model of robot/backends/robocasa/step_costs.py, plus the program totals and, with a declared
    # native step limit, native_steps_remaining and whether the estimate exceeds it (a mark, never a refusal). Off: the
    # preview without them.
    preview_step_estimates: bool = False
    # How the episodes of one task relate. 'independent' (default): each episode is a fresh worker process whose
    # kitchen is fixed by task, split and seed. 'official_sequential': the official openpi RoboCasa loop
    # (np.random.seed(seed) once, gym.make('robocasa/<task>', split, seed), then one env.reset() per trial): trial k
    # (run.trial_index) builds the kitchen exactly as that loop does, restores the random state the predecessor trial
    # left after its last env.step (run.inherited_artifact) and makes the trial's single reset, the loop's reset k+1;
    # an actor that stops before the horizon is followed by the hold action until the horizon or a success. Requires
    # compliance policy_observations_v2, success_check every_step and horizon official.
    trial_protocol: str = option('independent', choices=ROBOCASA_TRIAL_PROTOCOLS)
    # SAM 3.1 text-segmentation service of the object_table tool (services/vggt_height/sam31; POST /segment).
    sam_endpoint: str = 'http://127.0.0.1:8333'
    # s, one /segment request of object_table; the call reports status 'unavailable' after it.
    sam_timeout_s: float = option(30.0, minimum=1.0, maximum=120.0)
    # Masks object_table lifts per call, highest SAM score first; the rest are counted as omitted.
    object_table_max_rows: int = option(20, minimum=1, maximum=40)
    # Per-stage arm speed: the robot_action stage fields speed_preset (slow, normal, fast, faster: speed scale 0.8, 1.0,
    # 1.25, 1.5) and speed_scale (0.25 to 2.0) on arm stages, echoed as effective_speed. The native controller caps the
    # Cartesian speed, so a scale sets the motions' overhead terms (joint-path waypoint spacing and settle steps,
    # convergence fraction, post-motion hold, stall window, arc/twist sub-step; motion.speed_terms); 'normal', the
    # default, is the motion without the switch. Off: the fields are not published and a stage giving one is refused.
    speed_control: bool = False
    # Executor step savings that change no stage target, each reported where it applies: an open of a gripper already
    # commanded open and at least 0.07 m open runs no step, an open that runs ends once the fingers settle, arm motions
    # run no post-motion hold of their own (the program holds once after its last motion: final_hold_steps), the first
    # base stage takes the constant base command map instead of the 21-step calibration probe (until a drive's measured
    # motion contradicts it; the next base stage then probes), and base stages use the carry profile and the tuck only
    # while the jaws hold something.
    step_economy: bool = False
    # Carry safety: rules of the executor that keep a held object in the jaws, each stated in the robot_action contract
    # and reported where it acts, from the robot's own measurements only (finger opening, joints, base pose, its
    # commands). A base stage that would drive while the jaws hold an object grasp first reads that grasp's history
    # (a grip_shift warning, a finger opening below 0.9 x its reference width, the close's or the one a grasp stage's
    # lift re-recorded, or a loss report refuses it before it moves: insecure_grasp_for_carry, unless the stage gives
    # accept_insecure_grasp); the carry check fails on a grip_shift by default; from its tuck on, the first grip_shift
    # warning stops a carrying stage (the drive brakes); the carry drive keeps its measured yaw rate at or below the
    # profile's cap; the grip guard reads every control step of an armed grasp (holds, backoffs, the torso and the base
    # calibration included), a narrow grasp's default drop threshold is half its width, a decided loss stops every later
    # motion and gripper command of its stage and one that settles above empty_below_m is reported as partial_loss,
    # every stage and program end while holding reports the grasp, shift_warn_m 0 is refused for an object grasp, and a
    # twist never ratchets the jaws open on a held object.
    carry_safety: bool = False

    @property
    def world_points(self):
        """Whether the worker records world points behind the world-point reads (back_project_batch, query_world_map,
        stage target_px, object-table lifts): the technical-report condition's RPent record (legacy_world_maps) or the
        worker's own observation record (state_record='observation_v1')."""
        return self.legacy_world_maps or self.state_record == 'observation_v1'

    def __post_init__(self):
        super().__post_init__()
        if self.object_table and not self.world_points:
            raise ConfigError('robocasa_object_table_requires_legacy_world_maps_or_state_record_observation_v1')
        if self.legacy_world_maps and self.state_record != 'none':
            raise ConfigError('robocasa_legacy_world_maps_excludes_state_record')
        if self.cameras != 'rpent_v1' and (self.legacy_navview_camera or self.legacy_world_maps):
            # The RPent record renders only agentview, wrist and navview; navview is not an official camera.
            raise ConfigError('robocasa_legacy_navview_camera_and_world_maps_require_rpent_v1_cameras')
        if self.success_check == 'every_step' and (self.legacy_task_queries or self.legacy_world_maps):
            # Both read RPent's success check (and its traced task progress) outside the step, so a step would no
            # longer be checked exactly once.
            raise ConfigError('robocasa_every_step_success_check_excludes_legacy_task_queries_and_world_maps')
        if self.horizon == 'official' and self.success_check != 'every_step':
            raise ConfigError('robocasa_official_horizon_requires_every_step_success_check')
        if self.episode_identity == 'instruction_only' and self.legacy_worker_contract:
            raise ConfigError('robocasa_instruction_only_identity_excludes_legacy_worker_contract')
        if self.legacy_observation_contract and not (self.legacy_navview_camera and self.legacy_world_maps):
            raise ConfigError('robocasa_legacy_observation_contract_requires_legacy_navview_camera_and_world_maps')
        if (self.legacy_worker_contract or self.legacy_task_queries) and not self.legacy_observation_contract:
            # Only the frozen report texts describe them: the current observation contract states the torso height the
            # v1 worker contract drops, and no current tool text documents the task tools or the receipt field.
            raise ConfigError('robocasa_legacy_worker_contract_and_task_queries_require_legacy_observation_contract')
        if ((self.legacy_world_maps or self.legacy_navview_camera or self.legacy_continuation)
                and not self.legacy_observation_contract):
            # No reported condition runs RPent's record, the navview camera or the v1 continuation turn under the
            # current contracts; the technical-report condition sets them together with the frozen report texts.
            raise ConfigError('robocasa_legacy_reads_and_continuation_require_legacy_observation_contract')
        if (self.guidance and self.legacy_observation_contract
                and not (self.legacy_world_maps and self.legacy_task_queries)):
            # The report guidance names target_px world-map pixels and the task predicates.
            raise ConfigError('robocasa_guidance_requires_legacy_world_maps_and_task_queries')
        if self.public_task_rules and self.legacy_observation_contract:
            # The report guidance has no sentence for listed rules (the measured condition listed none).
            raise ConfigError('robocasa_public_task_rules_require_legacy_observation_contract_off')
        if self.stage_step_receipts and self.legacy_observation_contract:
            # The frozen robot_action text cannot document the per-stage step fields.
            raise ConfigError('robocasa_stage_step_receipts_require_current_tool_contracts')
        if self.preview_step_estimates and self.legacy_observation_contract:
            # Nor the preview's step estimates.
            raise ConfigError('robocasa_preview_step_estimates_require_current_tool_contracts')
        if (self.speed_control or self.step_economy) and self.legacy_observation_contract:
            # Only the current contract documents the speed fields and the step-economy receipt fields.
            raise ConfigError('robocasa_motion_switches_require_legacy_observation_contract_off')
        if self.carry_safety and self.legacy_observation_contract:
            # Nor the carry-safety rules, their stage field and their receipt fields.
            raise ConfigError('robocasa_carry_safety_requires_legacy_observation_contract_off')
        if self.trial_protocol == 'official_sequential':
            # The official loop's trials run under its success semantics and horizon, and the restored random state is
            # only the official one when nothing else reads or steps the kitchen (the profile's worker settings).
            missing = [f'{name}={required}' for name, required in (('compliance', 'policy_observations_v2'),
                                                                    ('success_check', 'every_step'),
                                                                    ('horizon', 'official'))
                       if getattr(self, name) != required]
            if missing:
                raise ConfigError('robocasa_official_sequential_requires:' + ','.join(missing))
        from urllib.parse import urlparse
        parsed = urlparse(self.sam_endpoint)
        if parsed.scheme not in ('http', 'https') or not parsed.netloc:
            raise ConfigError('robocasa_sam_endpoint_must_be_http_url')


def _section_type(annotation):
    """The Section dataclass of a field annotated ``S`` or ``S | None``; None for any other annotation."""
    if is_dataclass(annotation):
        return annotation
    if get_origin(annotation) in (Union, types.UnionType):
        options = [item for item in get_args(annotation) if item is not type(None)]
        if len(options) == 1 and is_dataclass(options[0]):
            return options[0]
    return None


def section_classes(cls):
    """``{field name: Section dataclass}`` for the section-valued fields (``S`` or ``S | None``) of a config class."""
    hints = get_type_hints(cls)
    return {item.name: section for item in fields(cls) if (section := _section_type(hints[item.name])) is not None}


def _construct(cls, value, prefix='config', base=None):
    if not isinstance(value, dict):
        raise ConfigError(f'config_object_required:{prefix}')
    known = {item.name: item for item in fields(cls)}
    unknown = set(value) - known.keys()
    if unknown:
        raise ConfigError(f'unknown_config_keys:{prefix}: {", ".join(sorted(unknown))}')
    hints = get_type_hints(cls)
    values = {}
    for key, item in known.items():
        annotation = hints[key]
        if key not in value:
            continue
        part = value[key]
        section = _section_type(annotation)
        if section is not None and (part is not None or is_dataclass(annotation)):
            # An optional section (``S | None``) stays None when null; a required one must be an object.
            part = _construct(section, part, prefix + '.' + key, base)
        elif get_origin(annotation) is tuple and isinstance(part, list):
            part = tuple(part)
        if item.metadata.get('path') and isinstance(part, str) and part.strip():
            part = _absolute_path(part, base or Path.cwd(), item.metadata['path'])
        values[key] = part
    return cls(**values)


def _merge(base, overrides):
    result = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


_EXTERNAL_PERCEPTION_SWITCHES = (
    'vggt_height', 'object_table', 'scene3d', 'object_table_observe', 'scene3d_observe', 'held_perception'
)
EXTERNAL_PERCEPTION_FIELDS = (
    'external_perception', 'vggt_height', 'vggt_height_mode', 'vggt_endpoint',
    'vggt_support_z_m', 'vggt_timeout_s', 'object_table', 'object_table_max_objects',
    'object_table_max_height_m', 'object_table_head_exclude_px', 'scene3d',
    'scene3d_voxel_m', 'scene3d_z_above_m', 'scene3d_z_below_m',
    'object_table_observe', 'scene3d_observe', 'obs3d_timeout_s',
    'obs3d_max_objects', 'obs3d_action_overlay', 'pose_skill', 'held_perception',
)


# External-perception switches robocasa.object_table requires off (the master switch only seeds them).
ROBOCASA_EXCLUDED_PERCEPTION = ('vggt_height', 'object_table', 'scene3d', 'object_table_observe', 'scene3d_observe',
                                'held_perception', 'pose_skill')


def _handoff_compat(value):
    """An explicit legacy bool or master external_perception switch keeps its strategy across config layers."""
    features = value.get('features')
    if isinstance(features, dict):
        updated = dict(features)
        if type(updated.get('airborne_handoff')) is bool and 'handoff_preference' not in updated:
            updated['handoff_preference'] = 'airborne' if updated['airborne_handoff'] else 'surface'
        if type(updated.get('external_perception')) is bool:
            master = updated['external_perception']
            for flag in _EXTERNAL_PERCEPTION_SWITCHES:
                updated.setdefault(flag, master)
            if not master:
                updated.setdefault('pose_skill', False)
            if 'vggt_height_mode' not in updated:
                updated['vggt_height_mode'] = 'optional'
        if updated != features:
            value = {**value, 'features': updated}
    return value


# Text versions this tree no longer offers (review item 4.6): a snapshot written while the feature was off still
# recorded the old default version, which selected no text, so an archive read maps it to the kept version. A retired
# version recorded with the feature on selected text this tree does not have and stays refused (invalid_config_choice).
# Entries: (switch, version key, retired versions, kept version), all in the robocoliseum section.
RETIRED_TEXT_VERSIONS = (
    ('keepalive_notice', 'keepalive_notice_version', ('v1',), 'v2'),
    ('s2_manipulation_guidance', 's2_manipulation_guidance_version', ('v1', 'v2'), 'v3'),
)


def _retired_text_versions_compat(value):
    """Map a retired text version recorded with its feature off to the kept version (archive reads only)."""
    section = value.get('robocoliseum')
    if not isinstance(section, dict):
        return value
    updated = dict(section)
    for switch, key, retired, kept in RETIRED_TEXT_VERSIONS:
        if updated.get(key) in retired and updated.get(switch) is not True:
            updated[key] = kept
    return value if updated == section else {**value, 'robocoliseum': updated}


def _read_json(path):
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise ConfigError(f'cannot_read_config:{path}: {error}') from error
    if not isinstance(value, dict):
        raise ConfigError(f'config_object_required:{path}')
    return value


def _legacy_environment(environ):
    result = {}
    aliases = {
        'CODEX_HOME': ('model', 'codex_home'), 'AURIGA_PRICE_CARD': ('model', 'price_card'),
        'AURIGA_ROBODOJO_ROOT': ('backend', 'root'), 'AURIGA_ROBODOJO_PYTHON': ('backend', 'python'),
        'AURIGA_PI05_PYTHON': ('policy', 'python'), 'AURIGA_PI05_CHECKPOINT': ('policy', 'checkpoint'),
        'AURIGA_PI05_SERVER_URL': ('policy', 'server_url'),
        'AURIGA_GRASP_MEMORY_DIR': ('features', 'grasp_memory_dir'),
    }
    # Keep the old standalone image file as a compatibility input. An explicit
    # unified images section has higher priority. Packaged installs need no file.
    image_path = Path(environ.get('AURIGA_IMAGE_CONFIG', Path(__file__).resolve().parents[2] / 'configs/images.json')).expanduser()
    if environ.get('AURIGA_IMAGE_SETTINGS'):
        try:
            result['images'] = json.loads(environ['AURIGA_IMAGE_SETTINGS'])
        except ValueError as error:
            raise ConfigError('invalid_AURIGA_IMAGE_SETTINGS') from error
    elif 'AURIGA_IMAGE_CONFIG' in environ or image_path.exists():
        result['images'] = _read_json(image_path)
    for variable, (section, key) in aliases.items():
        if variable in environ:
            result.setdefault(section, {})[key] = environ[variable]
    return result


# Sections Config.to_dict() omits while they equal their defaults, so snapshots of runs that do not use them keep the
# bytes of a checkout without them (agent has its own rule, with its nested evidence section). Value: (section class,
# the backend.environment whose snapshots always carry the section, or None). robocasa and storage are omitted at
# their defaults in every environment (robocasa even under backend.environment='robocasa'); a RoboColiseum snapshot
# always carries its robocoliseum section.
OMITTED_DEFAULT_SECTIONS = {'robocasa': (RoboCasaConfig, None), 'robocoliseum': (RoboColiseumConfig, 'robocoliseum'),
                            'storage': (StorageConfig, None)}
# The same rule one level down, for fields of shared sections: (section, field) -> the backend.environment whose
# snapshots always carry the field, or None. Every snapshot omits model.route_failover while it equals its default, so
# snapshots keep the keys of a checkout without it (RoboDojo and RoboCasa: a74e905). default_document() restores the
# defaults.
OMITTED_DEFAULT_FIELDS = {('model', 'route_failover'): None, ('wall_oss', 'atom_mc_min_probability'): None,
                          ('wall_oss', 'atom_mc_prompt'): None, ('wall_oss', 'atom_mc_gate_inferences'): None,
                          ('features', 'task_plan_required'): None,
                          ('images', 'trim_mode'): None,
                          ('wall_oss', 'atom_synergy'): None,
                          ('wall_oss', 'atom_lock_passive_arm'): None,
                          ('wall_oss', 'atom_invalidate_memory_on_manual_action'): None,
                          ('wall_oss', 'atom_mc_remaining_steps_mode'): None,
                          ('wall_oss', 'atom_mc_remaining_steps_cap'): None,
                          ('wall_oss', 'atom_mc_calibration_temperature'): None,
                          ('wall_oss', 'atom_mc_calibration_bias'): None,
                          ('wall_oss', 'atom_mc_hazard_logit_mean'): None,
                          ('wall_oss', 'atom_mc_hazard_logit_std'): None,
                          ('wall_oss', 'atom_mc_hazard_drop_mean'): None,
                          ('wall_oss', 'atom_mc_hazard_drop_std'): None,
                          ('wall_oss', 'atom_mc_soft_warn_probability'): None,
                          ('wall_oss', 'atom_dynamic_replan_min_steps'): None,
                          ('wall_oss', 'atom_kinematic_stall_guard'): None,
                          ('wall_oss', 'monitor_min_takeover_steps'): None,
                          ('wall_oss', 'monitor_adaptive'): None,
                          ('wall_oss', 'monitor_max_skip_chunks'): None,
                          ('wall_oss', 'monitor_goal_aware'): None,
                          ('wall_oss', 'monitor_reasoning_effort'): None,
                          ('wall_oss', 'monitor_max_tokens'): None,
                          ('wall_oss', 'atom_synergy_v4'): None,
                          ('wall_oss', 'atom_arm_arbitration'): None,
                          ('wall_oss', 'atom_arm_conflict_min_disp_m'): None,
                          ('wall_oss', 'atom_arm_conflict_ratio'): None,
                          ('wall_oss', 'atom_empty_close_retry_max'): None,
                          ('wall_oss', 'atom_empty_close_lift_m'): None,
                          ('wall_oss', 'atom_adaptive_budget_multiplier'): None,
                          ('wall_oss', 'atom_adaptive_budget_use_calibrated'): None,
                          ('wall_oss', 'atom_adaptive_budget_min_confidence'): None,
                          ('wall_oss', 'atom_pareto_tier'): None,
                          ('wall_oss', 'atom_max_actor_calls'): None,
                          ('wall_oss', 'atom_finalize_on_call_cap'): None,
                          ('wall_oss', 'atom_finalize_vla_fallback'): None,
                          ('wall_oss', 'fusion_mode'): None,
                          ('wall_oss', 'fusion_brake_rows'): None,
                          ('wall_oss', 'fusion_brake_on_takeover'): None,
                          ('wall_oss', 'shadow_grasp'): None,
                          ('wall_oss', 'shadow_grasp_seeds'): None,
                          ('wall_oss', 'atom_grasp_snap'): None,
                          ('wall_oss', 'atom_grasp_snap_max_shift_m'): None,
                          ('wall_oss', 'atom_grasp_snap_near_m'): None,
                          ('wall_oss', 'atom_synergy_v6'): None,
                          ('wall_oss', 'atom_mc_omit_l3_fallback'): None,
                          ('wall_oss', 'atom_mc_omit_l3_min_probability'): None,
                          ('wall_oss', 'atom_mc_calibration_bias_omit_l3'): None,
                          ('wall_oss', 'atom_max_non_progress_calls'): None}
# What a RoboColiseum policy-config.json keeps at its defaults too (Config.to_dict(keep=...); written by
# apps/robocoliseum/runner.py and apps/robocoliseum_hosted/episode.py): the gateway's Config.load layers
# configs/auriga.json and configs/auriga.local.json under that file, so writing these out keeps a host file's storage
# or route_failover values out of the run.
POLICY_CONFIG_KEPT_DEFAULTS = ('storage', 'model.route_failover')


@dataclass(frozen=True)
class Config(Section):
    version: int = option(1, choices=(1,))
    run: RunConfig = field(default_factory=RunConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)
    robocoliseum: RoboColiseumConfig = field(default_factory=RoboColiseumConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    wall_oss: WallOssConfig = field(default_factory=WallOssConfig)
    images: ImagesConfig = field(default_factory=ImagesConfig)
    library: LibraryConfig = field(default_factory=LibraryConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    queue: QueueConfig = field(default_factory=QueueConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    robocasa: RoboCasaConfig = field(default_factory=RoboCasaConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)

    def to_dict(self, *, keep=()):
        """The snapshot document: the agent section and the entries of OMITTED_DEFAULT_SECTIONS and
        OMITTED_DEFAULT_FIELDS are left out while they equal their defaults. ``keep`` (default: none) names entries of
        those two tables, such as 'storage' or 'model.route_failover', that stay in place at their defaults; the
        RoboColiseum policy-config.json writers pass POLICY_CONFIG_KEPT_DEFAULTS. An unknown name raises ValueError."""
        unknown = set(keep) - set(OMITTED_DEFAULT_SECTIONS) - {'.'.join(key) for key in OMITTED_DEFAULT_FIELDS}
        if unknown:
            raise ValueError('config_to_dict_keep_names_no_omitted_default:' + ','.join(sorted(unknown)))
        # Unused agent sections are omitted so Codex-only manifests and snapshots stay byte-identical.
        value = super().to_dict()
        if self.agent == AgentConfig():
            value.pop('agent', None)
        elif self.agent.evidence == EvidenceConfig():
            value['agent'].pop('evidence', None)
        # Likewise the environment and storage sections at their defaults, except in the environment that always
        # carries them (OMITTED_DEFAULT_SECTIONS).
        for name, (section, carried_by) in OMITTED_DEFAULT_SECTIONS.items():
            if name not in keep and self.backend.environment != carried_by and getattr(self, name) == section():
                value.pop(name, None)
        # And single fields of shared sections at their defaults (OMITTED_DEFAULT_FIELDS).
        for (name, key), carried_by in OMITTED_DEFAULT_FIELDS.items():
            section = getattr(self, name)
            if (f'{name}.{key}' not in keep and self.backend.environment != carried_by
                    and getattr(section, key) == getattr(type(section)(), key)):
                value[name].pop(key, None)
        return value

    @classmethod
    def default_document(cls):
        """The complete default document (paths unresolved), including every section and field to_dict() omits at
        its default; from_dict merges a partial document onto it."""
        document = {**cls().to_dict(), 'agent': AgentConfig().to_dict(),
                    **{name: section().to_dict() for name, (section, _) in OMITTED_DEFAULT_SECTIONS.items()}}
        defaults = cls()
        for name, key in OMITTED_DEFAULT_FIELDS:
            document[name] = {**document[name], key: getattr(defaults, name).to_dict()[key]}
        return document

    def __post_init__(self):
        super().__post_init__()
        if not self.features.sandbox_package_egress and not self.features.sandbox_enabled:
            # Without the sandbox the shell reaches package indexes over the host network; the switch would not hold.
            raise ConfigError('sandbox_package_egress_requires_sandbox_enabled')
        if not self.features.airborne_handoff and self.features.handoff_preference == 'airborne':
            raise ConfigError('airborne_handoff_preference_requires_airborne_handoff_enabled')
        if self.features.motion_execution_mode == 'feedback':
            if self.features.default_motion_speed_scale != 1:
                raise ConfigError('feedback_motion_execution_requires_default_speed_1')
            if self.features.motion_review:
                raise ConfigError('feedback_motion_execution_requires_motion_review_disabled')
            if self.features.tracking_guard:
                raise ConfigError('feedback_motion_execution_requires_tracking_guard_disabled')
        from .observation_policy import allows_depth
        if not allows_depth(self.features.observation_profile) and any((self.features.depth_skills,
                self.features.depth_auto_feedback, self.features.depth_event_payload)):
            raise ConfigError('depth_features_require_rgbd_observation_profile')
        if self.features.depth_event_payload and not self.features.depth_auto_feedback:
            raise ConfigError('depth_event_payload_requires_depth_auto_feedback')
        if self.features.wall_oss and not self.wall_oss.server_url:
            raise ConfigError('wall_oss_requires_server_url')
        if self.features.wall_oss and self.backend.environment != 'robodojo':
            # The delegated policy (runtime/policy/delegation.py, wall-oss-1.0-lite-robodojo) drives RoboDojo's ARX
            # arms only.
            raise ConfigError('wall_oss_requires_robodojo_backend')
        if any(url is not None and not url.startswith(('ws://', 'wss://'))
               for url in (self.wall_oss.server_url, *self.wall_oss.server_urls)):
            raise ConfigError('wall_oss_server_url_requires_websocket_url')
        if self.wall_oss.server_urls and not self.wall_oss.server_url:
            raise ConfigError('wall_oss_server_urls_require_server_url')
        if self.wall_oss.python is not None and not self.wall_oss.python.startswith('/'):
            raise ConfigError('wall_oss_python_requires_absolute_path')
        if self.wall_oss.default_policy_steps > self.wall_oss.max_policy_steps:
            raise ConfigError('wall_oss_default_policy_steps_exceeds_max_policy_steps')
        if (self.wall_oss.gate in ('atom_levels_v1', 'atom_l1_v1')) != (self.wall_oss.instruction_levels == 'model_choice'):
            raise ConfigError('wall_oss_gate_atom_levels_v1_requires_instruction_levels_model_choice_and_vice_versa')
        if self.wall_oss.gate == 'atom_l3l2_v1' and self.wall_oss.instruction_levels != 'l3_l2':
            raise ConfigError('wall_oss_gate_atom_l3l2_v1_requires_instruction_levels_l3_l2')
        if self.wall_oss.atom_level_updates == 'supervisor' and self.wall_oss.gate != 'atom_levels_v1':
            raise ConfigError('wall_oss_atom_level_updates_requires_gate_atom_levels_v1')
        if self.wall_oss.atom_mc_min_probability is not None and (
                self.wall_oss.adapter != 'atom' or not 0 <= self.wall_oss.atom_mc_min_probability <= 1):
            raise ConfigError("atom_mc_min_probability requires the atom adapter and a probability in [0,1]")
        if self.wall_oss.atom_mc_prompt == 'as_sent' and (self.wall_oss.atom_mc_min_probability is None
                                                          or self.wall_oss.adapter != 'atom'):
            raise ConfigError("atom_mc_prompt_as_sent_requires_atom_mc_min_probability_and_adapter_atom")
        if self.wall_oss.atom_mc_gate_inferences is not None and self.wall_oss.atom_mc_min_probability is None:
            raise ConfigError("atom_mc_gate_inferences_requires_atom_mc_min_probability")
        if self.wall_oss.atom_level_updates == 'gripper' and (self.wall_oss.adapter != 'atom'
                                                             or self.wall_oss.gate != 'atom_l1_v1'):
            raise ConfigError('wall_oss_atom_level_updates_gripper_requires_adapter_atom_and_gate_atom_l1_v1')
        if self.wall_oss.atom_global_task != 'send' and (self.wall_oss.adapter != 'atom'
                                                         or self.wall_oss.gate != 'atom_l1_v1'):
            # Only atom_l1_v1 requires a Sub Task in every call, so the policy always keeps at least one text level.
            raise ConfigError('wall_oss_atom_global_task_omit_requires_adapter_atom_and_gate_atom_l1_v1')
        if not self.wall_oss.atom_per_call_omit and (self.wall_oss.adapter != 'atom' or self.wall_oss.gate != 'atom_l1_v1'):
            raise ConfigError('wall_oss_atom_per_call_omit_false_requires_adapter_atom_and_gate_atom_l1_v1')
        if self.wall_oss.atom_l1_use == 'suited' and (self.wall_oss.adapter != 'atom'
                                                      or self.wall_oss.gate != 'atom_l1_v1'):
            raise ConfigError('wall_oss_atom_l1_use_suited_requires_adapter_atom_and_gate_atom_l1_v1')
        if self.wall_oss.atom_l1_post_close_steps != 0 and (self.wall_oss.gate != 'atom_l1_v1'
                                                            or self.wall_oss.atom_level_updates != 'gripper'):
            raise ConfigError('wall_oss_atom_l1_post_close_steps_requires_gate_atom_l1_v1_and_atom_level_updates_gripper')
        # The gripper-only options below take a value other than their default only at gate atom_l1_v1 with
        # atom_level_updates = gripper.
        if self.wall_oss.atom_l1_physical_close_check and (self.wall_oss.gate != 'atom_l1_v1'
                                                           or self.wall_oss.atom_level_updates != 'gripper'):
            raise ConfigError('wall_oss_atom_l1_physical_close_check_requires_gate_atom_l1_v1_and_atom_level_updates_gripper')
        if ((self.wall_oss.fusion_mode != 'off' or self.wall_oss.fusion_brake_rows != 4
                or not self.wall_oss.fusion_brake_on_takeover) and self.wall_oss.adapter != 'atom'):
            raise ConfigError('wall_oss_fusion_requires_adapter_atom')
        if self.wall_oss.atom_grasp_snap != 'off' and (self.wall_oss.gate != 'atom_l1_v1'
                                                       or self.wall_oss.atom_level_updates != 'gripper'):
            raise ConfigError('wall_oss_atom_grasp_snap_requires_gate_atom_l1_v1_and_atom_level_updates_gripper')
        if (self.wall_oss.shadow_grasp or self.wall_oss.shadow_grasp_seeds != 2) and self.wall_oss.adapter != 'atom':
            raise ConfigError('wall_oss_shadow_grasp_requires_adapter_atom')
        if not self.wall_oss.atom_l1_settle_within_chunk and (self.wall_oss.gate != 'atom_l1_v1'
                                                              or self.wall_oss.atom_level_updates != 'gripper'):
            raise ConfigError('wall_oss_atom_l1_settle_within_chunk_requires_gate_atom_l1_v1_and_atom_level_updates_gripper')
        if ((self.wall_oss.atom_l1_min_motions != 2 or self.wall_oss.atom_l1_hold_steps != 24)
                and (self.wall_oss.gate != 'atom_l1_v1' or self.wall_oss.atom_level_updates != 'gripper')):
            raise ConfigError('wall_oss_atom_l1_min_motions_and_hold_steps_require_atom_level_updates_gripper')
        if self.wall_oss.atom_l1_hold_steps != 0 and self.wall_oss.atom_l1_min_motions != 2:
            # A hold item stands in for the second motion of the two-motion rule (as in the earlier harness).
            raise ConfigError('wall_oss_atom_l1_hold_steps_requires_atom_l1_min_motions_2')
        if self.wall_oss.atom_l1_whole_step_narrow_own and not (
                self.wall_oss.atom_l1_whole_step and self.wall_oss.adapter == 'atom'
                and self.wall_oss.gate == 'atom_l1_v1' and self.wall_oss.atom_level_updates == 'gripper'
                and self.wall_oss.atom_l1_min_motions == 2 and self.wall_oss.atom_l1_hold_steps > 0
                and self.wall_oss.atom_l1_use != 'every'):
            # The same condition as cortex/context/delegation_gate.atom_l1_whole_step.
            raise ConfigError('wall_oss_atom_l1_whole_step_narrow_own_requires_atom_l1_whole_step')
        if self.wall_oss.atom_synergy and (self.wall_oss.adapter != 'atom' or self.wall_oss.gate != 'atom_l1_v1'
                                           or self.wall_oss.atom_level_updates != 'gripper'):
            raise ConfigError('wall_oss_atom_synergy_requires_adapter_atom_gate_atom_l1_v1_and_gripper_updates')
        if self.wall_oss.atom_synergy_v4 and not self.wall_oss.atom_synergy:
            raise ConfigError('wall_oss_atom_synergy_v4_requires_atom_synergy')
        if self.wall_oss.atom_synergy_v6 and not self.wall_oss.atom_synergy_v4:
            raise ConfigError('wall_oss_atom_synergy_v6_requires_atom_synergy_v4')
        if self.wall_oss.atom_mc_omit_l3_fallback and (self.wall_oss.adapter != 'atom'
                                                       or self.wall_oss.atom_mc_min_probability is None):
            raise ConfigError('wall_oss_atom_mc_omit_l3_fallback_requires_atom_mc_min_probability')
        if self.wall_oss.atom_max_non_progress_calls is not None and self.wall_oss.adapter != 'atom':
            raise ConfigError('wall_oss_atom_max_non_progress_calls_requires_adapter_atom')
        if self.wall_oss.atom_arm_arbitration and self.wall_oss.adapter != 'atom':
            raise ConfigError('wall_oss_atom_arm_arbitration_requires_adapter_atom')
        if self.wall_oss.atom_empty_close_retry_max > 0 and self.wall_oss.adapter != 'atom':
            raise ConfigError('wall_oss_atom_empty_close_retry_requires_adapter_atom')
        if self.wall_oss.atom_lock_passive_arm and self.wall_oss.adapter != 'atom':
            raise ConfigError('wall_oss_atom_lock_passive_arm_requires_adapter_atom')
        if self.wall_oss.atom_invalidate_memory_on_manual_action and self.wall_oss.adapter != 'atom':
            raise ConfigError('wall_oss_atom_invalidate_memory_requires_adapter_atom')
        if self.wall_oss.atom_pareto_tier is not None and self.wall_oss.adapter != 'atom':
            raise ConfigError('wall_oss_atom_pareto_tier_requires_adapter_atom')
        if self.wall_oss.atom_pareto_tier == 'pure_vla' and self.wall_oss.gate != 'none':
            raise ConfigError('wall_oss_atom_pareto_tier_pure_vla_requires_gate_none')
        if self.wall_oss.atom_max_actor_calls is not None and self.wall_oss.adapter != 'atom':
            raise ConfigError('wall_oss_atom_max_actor_calls_requires_adapter_atom')
        if self.wall_oss.atom_finalize_on_call_cap and self.wall_oss.atom_max_actor_calls is None:
            raise ConfigError('wall_oss_atom_finalize_on_call_cap_requires_atom_max_actor_calls')
        if self.wall_oss.atom_finalize_vla_fallback and not self.wall_oss.atom_finalize_on_call_cap:
            raise ConfigError('wall_oss_atom_finalize_vla_fallback_requires_atom_finalize_on_call_cap')
        if self.wall_oss.atom_mc_soft_warn_probability is not None:
            if self.wall_oss.atom_mc_min_probability is None:
                raise ConfigError('atom_mc_soft_warn_probability_requires_atom_mc_min_probability')
            if self.wall_oss.atom_mc_soft_warn_probability < self.wall_oss.atom_mc_min_probability:
                raise ConfigError('atom_mc_soft_warn_probability_below_min_probability')
        effective_replan = (self.wall_oss.replan_steps if self.wall_oss.replan_steps is not None
                            else (24 if self.wall_oss.adapter == 'atom' and self.wall_oss.gate == 'atom_l1_v1'
                                  and self.wall_oss.atom_level_updates == 'gripper' else 16))
        if (self.wall_oss.atom_dynamic_replan_min_steps is not None
                and self.wall_oss.atom_dynamic_replan_min_steps > effective_replan):
            raise ConfigError('wall_oss_atom_dynamic_replan_min_steps_exceeds_replan_steps')
        if self.wall_oss.atom_long_term_max is not None and self.wall_oss.adapter != 'atom':
            raise ConfigError('wall_oss_atom_long_term_max_requires_adapter_atom')
        from ..cortex.context import delegation_gate as _delegation_gate
        if self.wall_oss.adapter != 'atom' and (self.wall_oss.gate in _delegation_gate.ATOM_GATES
                                                or self.wall_oss.atom_memory != 'delegation'):
            raise ConfigError('wall_oss_atom_levels_and_memory_require_adapter_atom')
        if _delegation_gate.supervised(self.wall_oss.gate) and self.features.wall_oss:
            if not (self.wall_oss.monitor_base_url or '').startswith(('http://', 'https://')):
                raise ConfigError('wall_oss_monitor_requires_http_base_url')
            if not self.wall_oss.monitor_key_file:
                raise ConfigError('wall_oss_monitor_requires_key_file')
        min_inline_images = 4 if self.images.trim_mode == 'anchor_preserving' else 24
        if 0 < self.images.trim_max_inline_images < min_inline_images:
            raise ConfigError(
                'trim_max_inline_images_requires_0_or_at_least_4'
                if min_inline_images == 4
                else 'trim_max_inline_images_requires_0_or_at_least_24'
            )
        if self.robocasa != RoboCasaConfig() and self.backend.environment != 'robocasa':
            raise ConfigError('robocasa_settings_require_robocasa_backend')
        if self.robocoliseum != RoboColiseumConfig() and self.backend.environment != 'robocoliseum':
            # Symmetric: robocoliseum.* (including submission_compliance and contact_geometry) is read by the
            # RoboColiseum backend, Workbench and Harness hooks; outside that environment it is refused, not ignored.
            raise ConfigError('robocoliseum_settings_require_robocoliseum_backend')
        if self.backend.environment in CODEX_ONLY_ENVIRONMENTS and self.agent.backend != 'codex':
            # The RoboCasa conditions, their tool presentation and their identity gates are defined for the Codex agent
            # backend only. RoboColiseum's relay and session settings (route failover, hosted mode) exist only in the
            # Codex session.
            raise ConfigError(f'{self.backend.environment}_requires_codex_agent_backend')
        if self.robocasa.object_table and any(getattr(self.features, flag) for flag in ROBOCASA_EXCLUDED_PERCEPTION):
            # Its own SAM table replaces the head-camera VGGT stack, which is tuned for RoboDojo and never validated
            # on the RoboCasa cameras; nothing is switched off silently.
            raise ConfigError('robocasa_object_table_requires_external_perception_disabled')
        violations = robocasa_compliance_violations(self)
        if violations:
            # Fail closed: a run that names a compliance profile either meets every requirement or does not start.
            raise ConfigError(f'robocasa_compliance_violation:{self.robocasa.compliance}: ' + '; '.join(violations))
        if self.agent.backend != 'codex':
            # Only the Codex session rewrites request models, repairs its deferred-tool namespace and fails over
            # between model routes; another backend would silently ignore them.
            defaults = ModelConfig()
            for name, code in CODEX_ONLY_MODEL_SETTINGS:
                if getattr(self.model, name) != getattr(defaults, name):
                    raise ConfigError(code)
            if self.model.max_completed_responses is None:
                # The MCP-session relay of the other backends admits a positive budget only.
                raise ConfigError('uncapped_model_budget_requires_codex_backend')
        if self.backend.environment == 'robocasa':
            if self.model.max_completed_responses is None:
                # The RoboCasa guidance states the run's budget (robocasa_guidance), and no RoboCasa condition runs
                # uncapped.
                raise ConfigError('robocasa_requires_model_budget: model.max_completed_responses must be a positive '
                                  'integer')
        if self.features.observation_profile == 'rgb_proprio_v1' and self.features.motion_review:
            object.__setattr__(self, 'features', replace(self.features, motion_review=False))
        if self.robocoliseum.submission_compliance:
            # robocoliseum.submission_compliance: launcher-supplied task notes are free text it cannot classify;
            # the actor runs in the sandbox (no host file access) without native memories.
            from .submission_compliance import check_config as check_submission_compliance
            check_submission_compliance(self)

    @classmethod
    def from_dict(cls, value, *, base=None):
        """Read an archived/full or partial document without consulting environment."""
        # Resolve defaults too, so all exported deployment paths are absolute.
        if not isinstance(value, dict):
            raise ConfigError('config_object_required')
        # Sections to_dict() omits at their defaults are merged back, so partial documents inherit them (e.g. the
        # Anthropic upstream of claude_code).
        defaults = cls.default_document()
        value = _handoff_compat(_retired_text_versions_compat(value))
        return _construct(cls, _merge(defaults, value), base=Path(base) if base else None)

    @classmethod
    def load(cls, path=None, *, environ=None, overrides=None):
        environ = dict(os.environ if environ is None else environ)
        value = _merge(cls().to_dict(), _legacy_environment(environ))
        # Resolve legacy/default paths from the caller's cwd before overlaying a
        # file whose relative paths are interpreted next to that file.
        value = cls.from_dict(value).to_dict()
        selected = path or environ.get('AURIGA_CONFIG')
        default = Path(__file__).resolve().parents[2] / 'configs/auriga.json'
        if not default.exists():
            default = Path(__file__).resolve().with_name('default_config.json')
        sources = [default] if default.exists() else []
        if LOCAL_CONFIG_PATH.exists():
            sources.append(LOCAL_CONFIG_PATH)
        if selected:
            sources.append(Path(selected))
        for source in sources:
            source = source.expanduser().resolve()
            document = _read_json(source)
            # Validate unknown keys and types even when later CLI overrides exist.
            # Only normalize fields present in the document; absent defaults must
            # not erase lower-priority legacy settings.
            def normalize(data, schema):
                if not isinstance(data, dict):
                    raise ConfigError('config_object_required')
                declared = {item.name: item for item in fields(schema)}
                hints = get_type_hints(schema)
                out = {}
                for key, part in data.items():
                    if key not in declared:
                        raise ConfigError(f'unknown_config_keys:{schema.__name__}.{key}')
                    item = declared[key]
                    section = _section_type(hints[key])
                    if section is not None and (part is not None or is_dataclass(hints[key])):
                        part = normalize(part, section)
                    elif item.metadata.get('path') and isinstance(part, str):
                        part = _absolute_path(part, source.parent, item.metadata['path']) if part.strip() else part
                    out[key] = part
                return out
            normalized = _handoff_compat(normalize(document, cls))
            cls.from_dict(normalized)  # Validate the file before CLI overrides.
            value = _merge(value, normalized)
        if overrides:
            value = _merge(value, _handoff_compat(overrides))
        return cls.from_dict(value)

    def with_overrides(self, overrides):
        return type(self).from_dict(_merge(self.to_dict(), _handoff_compat(overrides)))

    def validate_launch(self):
        run = self.run
        if run.benchmark and self.features.motion_execution_mode != 'resampled':
            raise ConfigError('benchmark_requires_resampled_unified_action; feedback_is_diagnostic_only')
        if not run.replay and "task_plan" in self.features.disabled_tools:
            raise ConfigError("required_task_plan_tool_cannot_be_disabled")
        if run.resume and run.replay:
            raise ConfigError('--resume and --replay are mutually exclusive')
        if (run.resume or run.replay) and not run.run_dir:
            raise ConfigError('--resume/--replay requires --run-dir')
        if run.benchmark and (run.max_actions is not None or run.wall_budget_s is not None):
            raise ConfigError('--benchmark uses official native step and model-call limits; remove --max-actions and --wall-budget-s')
        if (run.benchmark and self.backend.environment == 'robodojo'
                and self.model.max_completed_responses != DEFAULT_MAX_COMPLETED_RESPONSES):
            # The RoboDojo benchmark protocol fixes the episode's model-completion budget; another environment's
            # condition file states its own (the RoboCasa development protocol: 100).
            raise ConfigError('robodojo_benchmark_requires_the_official_model_budget: model.max_completed_responses='
                              f'{DEFAULT_MAX_COMPLETED_RESPONSES}')
        if run.benchmark and (run.resume or run.replay or run.prompt):
            raise ConfigError('--benchmark requires a fresh run and uses the native instruction, not --prompt')
        # The default hook is dormant outside the benchmark continuation loop.
        # Explicit initial task-completion instructions still require benchmark.
        if self.features.completion_guidance in {'initial', 'both'} and not run.benchmark and not (run.resume or run.replay):
            raise ConfigError('--completion-guidance requires --benchmark')
        if run.task_notes is not None or run.task_notes_source is not None:
            if not run.benchmark:
                raise ConfigError('--task-notes requires --benchmark')
            from ..cortex.context.task_notes import resolve_task_notes
            resolve_task_notes(False, run.task_notes, run.task_notes_source)
        if run.benchmark and self.backend.environment == 'robocasa' and self.robocasa.public_task_rules:
            # 规则来自冻结目录；未收录的任务在启动前直接拒绝。
            from .public_task_rules import load_robocasa_public_task_rules
            try:
                load_robocasa_public_task_rules(run.task)
            except ValueError as error:
                raise ConfigError(str(error)) from None
        self._validate_trial_fields()
        from .observation_policy import compliance_profile
        profile = compliance_profile(self)
        if profile:
            # No memory across episodes or attempts: grasp and operation memory live in features.grasp_memory_dir, so a
            # compliant run names its own directory (the queue gives every attempt a fresh one), absent or empty when a
            # fresh run starts; the Workbench checks it again before any run state exists.
            memory = Path(_absolute_path(self.features.grasp_memory_dir, Path.cwd(), True))
            if memory == default_grasp_memory_dir():
                raise ConfigError(f'robocasa_compliance_requires_own_grasp_memory_dir:{profile}: the shared default '
                                  'store carries memory across episodes; set features.grasp_memory_dir or '
                                  '--grasp-memory-dir to a fresh directory for this episode')
            if not (run.resume or run.replay) and memory.exists() and (not memory.is_dir() or any(memory.iterdir())):
                raise ConfigError(f'robocasa_compliance_requires_empty_grasp_memory_dir:{profile}: a fresh episode '
                                  'starts from an absent or empty directory')
        return self

    def _validate_trial_fields(self):
        """The run fields of a sequential trial (TRIAL_RUN_FIELDS) exist only under robocasa.trial_protocol=
        'official_sequential', which a fresh benchmark run needs: trial 0 starts from the official construction alone,
        every later trial from the state its predecessor left, so trial k > 0 without that state is refused (never a
        silent fresh seed) and trial 0 with one too."""
        run = self.run
        sequential = self.backend.environment == 'robocasa' and self.robocasa.trial_protocol == 'official_sequential'
        named = [name for name in TRIAL_RUN_FIELDS if getattr(run, name) is not None]
        if named and not sequential:
            raise ConfigError('run_trial_fields_require_robocasa_trial_protocol_official_sequential: ' + ', '.join(named))
        digest = run.inherited_artifact_sha256
        if digest is not None and (not re.fullmatch(r'[0-9a-f]{64}', digest) or run.inherited_artifact is None):
            raise ConfigError('invalid_inherited_artifact_sha256: 64 lowercase hex digits of run.inherited_artifact')
        if not sequential or run.replay:
            return
        if not run.benchmark:
            raise ConfigError('robocasa_official_sequential_requires_benchmark_run')
        if run.trial_index is None:
            raise ConfigError('robocasa_official_sequential_requires_trial_index')
        if run.trial_index == 0 and run.inherited_artifact is not None:
            raise ConfigError('robocasa_trial_0_takes_no_predecessor_snapshot')
        if run.trial_index > 0 and run.inherited_artifact is None:
            raise ConfigError(f'robocasa_trial_snapshot_missing: trial {run.trial_index} needs the snapshot its '
                              'predecessor trial wrote (run.inherited_artifact)')


def default_grasp_memory_dir():
    """The shared grasp-memory store every run uses unless it names its own (``DEFAULT_GRASP_MEMORY_DIR``, the
    ``features.grasp_memory_dir`` default), as an absolute path with symlinks resolved."""
    return Path(_absolute_path(DEFAULT_GRASP_MEMORY_DIR, Path.cwd(), True))


# Maps existing CLI/case names to their canonical location. This is shared by
# launchers rather than duplicating defaults or constructing ad-hoc namespaces.
RUN_FIELDS = frozenset(item.name for item in fields(RunConfig))
FEATURE_FIELDS = frozenset(item.name for item in fields(FeaturesConfig))
CLI_FIELDS = {**{name: ('run', name) for name in RUN_FIELDS},
              **{name: ('features', name) for name in FEATURE_FIELDS},
              'image_feedback_policy': ('images', 'feedback_policy'),
              'model': ('model', 'name'), 'agent_backend': ('agent', 'backend'), 'effort': ('model', 'effort'),
              'codex_home': ('model', 'codex_home'), 'price_card': ('model', 'price_card')}


def cli_overrides(values):
    result = {}
    for name, value in values.items():
        if name in CLI_FIELDS:
            section, key = CLI_FIELDS[name]
            result.setdefault(section, {})[key] = value
    return result


def namespace_values(config):
    return {name: getattr(getattr(config, section), key) for name, (section, key) in CLI_FIELDS.items()}


MOTION_THRESHOLD_FIELDS = (
    'tight_position_tolerance_m',
    'default_position_tolerance_m',
    'soft_position_tolerance_m',
    'relaxed_position_tolerance_m',
    'compliant_position_tolerance_m',
    'coarse_position_tolerance_m',
    'max_position_tolerance_m',
    'tight_orientation_tolerance_rad',
    'orientation_tolerance_rad',
    'relaxed_orientation_tolerance_rad',
    'coarse_orientation_tolerance_rad',
    'max_orientation_tolerance_rad',
    'contact_divergence_threshold_m',
    'stall_guard_strict_divergence_m',
    'stall_guard_contact_stop_divergence_m',
    'stall_guard_compliant_divergence_m',
    'stall_guard_min_divergence_m',
    'stall_guard_max_divergence_m',
    'stall_guard_step_velocity_threshold_m',
    'stall_guard_consecutive_steps',
    'max_gripper_aperture_m',
    'grip_empty_threshold_mm',
    'grip_thin_threshold_mm',
    'grip_holding_threshold_mm',
    'grip_solid_threshold_mm',
    'grip_non_empty_min_aperture_m',
    'grip_thin_min_aperture_m',
    'grip_thin_max_aperture_m',
    'grip_rigid_min_aperture_m',
    'grip_rigid_max_aperture_m',
    'grip_wide_min_aperture_m',
    'grip_wide_max_aperture_m',
    'max_min_grip_m',
    'closed_jaw_goal_max',
    'checkpoint_empty_jaw_measured_max',
    'joint_travel_standard_max_rad',
    'joint_travel_standard_backtracking_rad',
    'joint_travel_extended_max_rad',
    'joint_travel_extended_backtracking_rad',
    'segment_start_joint_drift_rad',
    'resume_max_joint_drift_rad',
    'resume_max_ee_drift_m',
    'resume_max_orientation_drift_rad',
    'resume_max_jaw_drift_normalized',
    'batch_plan_cache_size',
    'hotspot_xy_radius_m',
    'hotspot_z_radius_m',
    'ledger_max_recent_outcomes',
    'ledger_max_hotspots',
    'target_exemption_radius_m',
    'clearance_height_m',
)

_DEFAULT_FEATURES = FeaturesConfig()
_DEFAULT_MOTION_THRESHOLDS = {name: getattr(_DEFAULT_FEATURES, name) for name in MOTION_THRESHOLD_FIELDS}


def motion_thresholds(source=None):
    """提取统一配置中的运动、接触、夹爪、行程与恢复经验阈值，支持 Config/FeaturesConfig/Harness/Adapter 或字典输入。"""
    result = dict(_DEFAULT_MOTION_THRESHOLDS)
    if source is None:
        return result
    if isinstance(source, dict):
        for name in MOTION_THRESHOLD_FIELDS:
            if name in source and source[name] is not None:
                result[name] = source[name]
        return result
    explicit_dict = getattr(source, 'motion_thresholds', None)
    if isinstance(explicit_dict, dict):
        for name in MOTION_THRESHOLD_FIELDS:
            if name in explicit_dict and explicit_dict[name] is not None:
                result[name] = explicit_dict[name]
    cfg = getattr(source, 'config', source)
    feat = getattr(cfg, 'features', cfg)
    for target in (feat, source):
        if target is None or isinstance(target, dict):
            continue
        for name in MOTION_THRESHOLD_FIELDS:
            val = getattr(target, name, None)
            if val is not None and type(val) in (int, float):
                result[name] = val
    return result
