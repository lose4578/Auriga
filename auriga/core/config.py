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
    # Iteration 2 (F3, cortex/supervision/actor_stall.py): 'v1' with bounded_continuation: the first completed final at
    # an unchanged native action count (the episode is still running) is not counted; the next continuation carries
    # the fixed PERSIST_NUDGE (no score, progress or budget). The idle-final limit is then PERSIST_IDLE_LIMIT (5)
    # under both progress policies; the recovery-final limit (6) is unchanged. 'off' keeps the previous tracker.
    persist_until_terminal: str = option('off', choices=('off', 'v1'))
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
        if self.persist_until_terminal != "off" and not self.bounded_continuation:
            raise ConfigError("persist_until_terminal_requires_bounded_continuation")
        if self.external_perception and not any(getattr(self, flag) for flag in _EXTERNAL_PERCEPTION_SWITCHES):
            for flag in _EXTERNAL_PERCEPTION_SWITCHES:
                object.__setattr__(self, flag, True)
        elif not self.external_perception and all(getattr(self, flag) for flag in _EXTERNAL_PERCEPTION_SWITCHES):
            for flag in _EXTERNAL_PERCEPTION_SWITCHES:
                object.__setattr__(self, flag, False)


@dataclass(frozen=True)
class StorageConfig(Section):
    """W2 run-store switches; none changes a model-visible byte, a native row or a receipt.

    Every default reproduces the previous on-disk layout exactly. See
    docs/development/configuration.md#run-storage-w2 and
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
    # Also keep every progress frame whose executed native row count is a
    # multiple of this many rows (rows); 0 keeps none beyond the exposure rules.
    progress_frame_keep_every_rows: int = option(0, minimum=0, maximum=256)
    # G2 backend: reuse the depth archive of the previous conversion of the same
    # camera when the native uint16 depth bytes and scale are identical (the
    # terminal observation re-converts the last progress payload).
    reuse_depth_conversion: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.progress_frame_keep_every_rows and self.progress_frames != 'exposed_only':
            raise ConfigError('progress_frame_keep_every_rows_requires_exposed_only')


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
    # In-episode model-route failover (cortex/session/model_proxy.RouteFailover; iteration 2, F1). routes: the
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
    # Codex only: model_auto_compact_token_limit for the generated session config. None keeps Codex's own threshold
    # (0.9 x catalog context window) and an unchanged config.toml.
    auto_compact_token_limit: int | None = option(None, minimum=1)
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
    instruction_index: int = option(0, minimum=0)
    task_file_index: int = option(0, minimum=0)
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
    # RoboColiseum 2.0 Season II scores policy dispatches (one per reply that carries actions).
    # chunk_dispatch sends a compiled route as one multi-row reply (plus at most one settle
    # chunk) and finalization holds as hold_chunk_rows-row chunks. False keeps one row per reply.
    chunk_dispatch: bool = False
    hold_chunk_rows: int = option(60, minimum=1, maximum=256)
    # With chunk_dispatch: the finalization hold chunk also carries episode_done=True, so
    # Genie 3.6 ends the episode once that chunk has executed (task_benchmark.py:835).
    finalize_episode_done: bool = False
    confirm_loop_head_stop: bool = False
    execute_timeout: str = option('ignore', choices=('ignore', 'apply', 'reject'))
    default_timeout_policy: str = option('fixed', choices=('fixed', 'rows'))
    timeout_s_per_row: float = option(3.0, minimum=0.01, maximum=300)
    # Model-visible step-budget disclosure in action_budget.stage_budget
    # (auriga/robot/backends/robocoliseum/stage_budget.py). 'off' keeps every
    # payload byte-identical; 'checks' adds only the official 30-step check
    # cadence; 'official_step_limits' also adds the per-stage StepOut limits that
    # the RoboColiseum runner writes into stage_step_limits at launch.
    stage_budget: str = option('off', choices=('off', 'checks', 'official_step_limits'))
    # Canonical JSON list written by the runner (never by the policy process);
    # null means not supplied. Ignored unless stage_budget='official_step_limits'.
    stage_step_limits: str | None = None
    # Static Genie checker semantics keyed by task family (citations stay in the
    # module, not in model text), appended to
    # the G2 task text (auriga/robot/backends/robocoliseum/evaluator_notes.py).
    evaluator_semantics_notes: bool = False
    # With evaluator_semantics_notes: the LiftUp note states the lift height that every
    # G2 manip problem using LiftUp sets (0.1 m at the pinned revision) instead of the
    # checker class default (0.05 m).
    evaluator_notes_g2_liftup: bool = False
    # Season II (RoboColiseum 2.0, Genie 3.6) model-visible switches. Every default keeps the
    # previous prompt, developer instructions and native replies byte-identical.
    # With evaluator_semantics_notes: Season II task prefixes (g2op_crsemb_*) get the Genie 3.6
    # checker notes (evaluator_notes.S2_NOTES); off, they get no notes as before.
    evaluator_notes_season2: bool = False
    # Genie 3.6 sends the public authored subtask step texts as params.segments
    # (corobotpolicy.py:503-505); on, they are appended to the task text in order.
    forward_segments: bool = False
    # Curated public asset-mechanism notes for specific Season II tasks
    # (auriga/robot/backends/robocoliseum/task_mechanism_notes.py), appended to the task text.
    task_mechanism_notes: bool = False
    # With chunk_dispatch and keepalive_hold_s > 0: the dispatch paragraph states the keepalive
    # deadline and that model thinking time past it spends dispatches.
    keepalive_notice: bool = False
    # Gripper value of a keepalive hold row: 'measured' (the measured opening, previous behaviour)
    # or 'commanded' (the last gripper value sent in an actor row, so a held squeeze is kept).
    keepalive_hold_gripper: str = option('measured', choices=('measured', 'commanded'))
    # Generic Season II manipulation preferences appended to the execution contract
    # (auriga/robot/backends/robocoliseum/s2_guidance.py).
    s2_manipulation_guidance: bool = False
    # Season II round 1 text versions (2026-11-15 switch A/B diagnosis); 'v1' keeps every text byte-identical.
    # With keepalive_notice: 'v2' keeps direct mode for free-space transit and asks for a look before closing
    # and before large wrist or joint motions near the table or the target (dispatch_budget.KEEPALIVE_CLAUSES).
    keepalive_notice_version: str = option('v1', choices=('v1', 'v2'))
    # With s2_manipulation_guidance: 'v2' rewords items 2, 3 and 5 (s2_guidance.TEXT_V2).
    # 'v3' (round 2) adds item 6, the grasp-for-insertion sentence (s2_guidance.TEXT_V3).
    # 'v4' (iteration 2) adds items 7-9: lift a pried part straight off its seat, one continuous stroke per
    # robot_action, and keep still after a release into a container until the object rests (s2_guidance.V4_ADDED).
    s2_manipulation_guidance_version: str = option('v1', choices=('v1', 'v2', 'v3', 'v4'))
    # Iteration 2 (F4, robot/backends/robocoliseum/step_economy.py): 'v1' appends the generic fewer-rows preference to
    # the execution contract and, under chunk_dispatch, sends a max_settle_rows allowance in up to
    # step_economy_settle_parts hold chunks, skipping the rest once the final targets arrived within the action's own
    # tolerances (each chunk sent is one dispatch). 'off' keeps texts, schemas and dispatches byte-identical.
    step_economy: str = option('off', choices=('off', 'v1'))
    # Iteration 2 dex levers (robot/backends/robocoliseum/dex_guidance.py), each independent of
    # s2_manipulation_guidance: 'v1' appends one generic paragraph to the execution contract. s2_handling_guidance:
    # tip an object out of a row before drawing it out, keep objects on their support, hold thin walls from both
    # sides and confirm the hold. s2_cloth_guidance: lift-and-place folds, the instruction's folds in order up to
    # the last one, the opening held open for an insertion. s2_handling_guidance 'v2': the keep-on-support part of
    # v1 only (no tip-out, no two-sided hold or hold confirmation). 'off' keeps every byte.
    s2_handling_guidance: str = option('off', choices=('off', 'v1', 'v2'))
    s2_cloth_guidance: str = option('off', choices=('off', 'v1'))
    step_economy_settle_parts: int = option(2, minimum=1, maximum=8)
    # Iteration 2 dex lever (robot/backends/robocoliseum/first_segment.py; the hosted --newton-first-stage policy
    # sets it for the Newton wok robot): with forward_segments, the task text asks for step 1 of the public step
    # descriptions only, then stillness, and slow arm motion while a hand holds an object. Off: no byte changes.
    first_segment_only: bool = False
    # With task_mechanism_notes: 'v2' rewords the trash-can note and adds scrape and the eight finemanip tasks
    # (task_mechanism_notes.NOTES_V2); 'v3' is v2 with the 2026-11-15 review corrections (NOTES_V3: every rule of
    # the straw and phone stages, origin and simultaneous-check wording, run experience labelled as such).
    # 'v4' (round 2) is v3 plus hang and pour notes (NOTES_V4).
    # 'v5' (round 5) is v4 with the hang note rewritten: no 'never touch the cup again', a dropped cup may be
    # grasped and hung again within the stage, and the gripper must open fully (>= 90% of open) at release.
    # 'v6' (p2c) is v5 plus the wbc tasks (prefix g2crsb90d_wbc_, NOTES_V6: per-task checker mechanics, labelled run
    # experience and a whole-body base paragraph); every v5 note is unchanged. With s2_robot_notes_scope='all' the
    # wbc module's stage summary (embodiments/wbc.py MECHANISM_NOTES) follows the v6 note instead of replacing it.
    task_mechanism_notes_version: str = option('v1', choices=('v1', 'v2', 'v3', 'v4', 'v5', 'v6'))
    # With evaluator_semantics_notes and evaluator_notes_season2: the finemanip prefix (g2crsb90d_finemanip_*)
    # also gets its Genie 3.6 checker notes (evaluator_notes.S2_FAMILIES['finemanip']).
    evaluator_notes_season2_finemanip: bool = False
    # With evaluator_notes_season2_finemanip: 'v2' uses S2_FAMILIES['finemanip_v2'] (the Inside height note
    # measured from the scaled region's bottom, plus CoverPrecise and ThroughOpening notes).
    evaluator_notes_season2_finemanip_version: str = option('v1', choices=('v1', 'v2'))
    # Season II round 2 switches (2026-11-16 plan); every default keeps prompts, instructions, tool catalogue,
    # receipts and native replies byte-identical.
    # With evaluator_notes_season2: 'v2' adds the Hang and PourVolume notes to the crsemb family
    # (evaluator_notes.S2_FAMILIES['crsemb_v2']); this adds text to every crsemb task.
    # 'v3' (round 5) is v2 with the Hang note rewritten (S2_NOTES['hang_v3']): fully open means >= 90% of the
    # open angle on every jaw joint, and a dropped or disturbed object only restarts the run (grasp it again).
    evaluator_notes_season2_version: str = option('v1', choices=('v1', 'v2', 'v3'))
    # One developer-instruction sentence (dispatch_budget.PHYSICS_NOTE): physics may keep running while the
    # policy thinks (local Genie default pause_physics_during_inference=false; the hosted setting is unknown).
    inference_physics_note: bool = False
    # Model-asserted stage clock (auriga/robot/backends/robocoliseum/stage_clock.py): a stage_mark tool and an
    # action_budget.stage_clock block with conservative steps/checks left in the marked stage and the stage's
    # dispatch counts. Requires stage_budget='official_step_limits'.
    stage_clock: bool = False
    # Private per-action event dispatch.counters (policy dispatches and keepalive holds so far); not model-visible.
    dispatch_accounting: bool = False
    # Season II round 5 hang switches (2026-11-17 diagnosis); every default keeps the task text byte-identical.
    # hang_grasp_hint: a generic grasp preference appended to the task text of tasks with a Hang stage
    # (task_mechanism_notes.HANG_GRASP_HINT): hold an object that must hang by one of its features by its body,
    # not by that feature, even when the step descriptions say otherwise (the scored pick-up check in problems.json,
    # PickUpOnGripper with left_gripper or right_gripper, tests only the lift).
    hang_grasp_hint: bool = False
    # Season II round 6 (2026-11-18): hang_thread_protocol appends a threading protocol to the task text of the cup-tree
    # hang task only (task_mechanism_notes.HANG_THREAD_PROTOCOL): public tree and handle geometry, handle yaw relative
    # to the branch, a 3D (depth) check that the rod is inside the opening before the gripper opens, and the retreat.
    hang_thread_protocol: bool = False
    # Season II p2a (2026-11-19) note switches; every default keeps the task text byte-identical.
    # pour_spawn_frame_note: appends task_mechanism_notes.POUR_SPAWN_FRAME_NOTE to the pour task's text only:
    # PourVolume places the receiver cavity and the source envelope at the two containers' starting poses (it reads
    # their static root Xforms, not the simulated bodies), so the cylinder must not be touched and the jug must end
    # upright back at its starting spot. Like hang_thread_protocol it is matched on the notes task name
    # (s2_robot_notes_scope, crsemb_note_skip kind 'pour_spawn_frame_note'), so the g1/arx/agilex profiles require
    # s2_robot_notes_scope='all'.
    pour_spawn_frame_note: bool = False
    # evaluator_notes_pour_spawn: replaces the PourVolume note of the Season II crsemb evaluator notes (shared by every
    # crsemb task) with its corrected form evaluator_notes.S2_NOTES['pour_volume_spawn'] (the cavity and envelope stay
    # at the starting poses). Requires evaluator_semantics_notes, evaluator_notes_season2 and
    # evaluator_notes_season2_version 'v2' or 'v3' (v1 has no PourVolume note).
    evaluator_notes_pour_spawn: bool = False
    # ink_overlap_note: appends task_mechanism_notes.INK_OVERLAP_NOTE (pen inking distance, InkOverlap precision and
    # coverage, latch) to the write-letter task's text; matched like pour_spawn_frame_note (kind 'ink_overlap_note').
    ink_overlap_note: bool = False
    # embodiment_profile='g2_crsb_wuji' only: 'v2' replaces the take_the_book, take_the_scissors and cover_cup_lid
    # evaluator notes (embodiments/wuji.py _EVALUATOR_V2) with instance-neutral hands and objects and the book's
    # world-axis tilt and floor rule; 'v1' keeps the previous text. The notes are read only with
    # s2_robot_notes_scope='all', evaluator_semantics_notes and evaluator_notes_season2, so 'v2' requires them.
    wuji_notes_version: str = option('v1', choices=('v1', 'v2'))
    # robot_insert tool (auriga/runtime/actions/robocoliseum_insert.py): approach, straight insert, release and
    # retreat as separate chunks with checks between them. Requires chunk_dispatch.
    insert_primitive: bool = False
    # Season II p2b: robocoliseum_pour tool (auriga/runtime/actions/robocoliseum_pour.py, geometry in
    # robot/backends/robocoliseum/pour_primitive.py): carry the measured spout above the receiver's mouth, pivot the
    # held container about a horizontal axis through the spout at a bounded rate, hold, pivot back and retreat
    # horizontally clear of a keep-out cylinder; approach, pour and exit are separate dispatches with a measured
    # spout check before pouring. Also appends task_mechanism_notes.POUR_PRIMITIVE_NOTE to the pour task's text
    # (matched like pour_spawn_frame_note, kind 'pour_primitive'). Requires chunk_dispatch; profiles g2_omnipicker,
    # g1_omnipicker, arx and agilex only (the robots of the crsemb pour task; their arms take EEF targets through
    # their own IK and report end_pose); not with ik_jaw_symmetry='nearest' (a flipped target turns the held
    # container 180 degrees). A stop with the container tilted or low over the receiver is followed by a recovery
    # planned from the measured pose (tool argument stop_recovery).
    pour_primitive: bool = False
    # One execution-contract sentence: numpy and scipy import inside program_run sources but not in
    # python3 run through exec_command (the program runtime exposes them; the shell's python3 lacks them).
    program_run_libraries_note: bool = False
    # W3 G2 motion switches (auriga/robot/backends/robocoliseum/motion_extensions.py).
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
    # robot_action eef_reference='gripper_center' option and its offset along
    # the flange +z axis (runtime robot USD: 5.37 mm spacer + 143.08 mm).
    gripper_center_reference: bool = False
    gripper_center_offset_m: float = option(0.14845, minimum=0.0, maximum=0.5)
    # G2 gripper contact geometry (auriga/robot/backends/robocoliseum/contact_geometry.py).
    # 'off' keeps the tool catalogue and every reply byte-identical (the ARX-only
    # robot_contact_overlay stays listed and unusable on G2). 'hide_overlay' only
    # removes that dead tool from the G2 catalogue. 'registered' registers the
    # measured G2 gripper geometry (gripper centre at flange + [0, 0,
    # gripper_center_offset_m], jaw axis, closed-jaw finger pads, fully open
    # fingers and their gap profile) so robot_contact_overlay, geometry_query
    # gripper_relative and depth_query grasp/place candidates work on G2 and
    # robot_information states it. Both non-off values are model-visible conditions.
    contact_geometry: str = option('off', choices=('off', 'hide_overlay', 'registered'))
    # robot_action path='line' option and its default waypoint spacing.
    cartesian_line_path: bool = False
    line_max_step_m: float = option(0.025, minimum=0.001, maximum=0.25)
    line_max_step_rad: float = option(0.13962634015954636, minimum=0.005, maximum=1.0)
    # W3 gripper/check-wait controls (model-visible when on; off keeps the tool
    # catalogue, replies and rows byte-identical). gripper_until_still adds the
    # robot_action gripper-stage `until_still` object (close until the measured
    # jaw stops, typed holding verdict); wait_until_check adds robot_wait `checks`
    # (hold until the next official 30-row task check). See
    # auriga/robot/backends/robocoliseum/{gripper_still,check_wait}.py.
    gripper_until_still: bool = False
    wait_until_check: bool = False
    # W3/W4 model-visible text profile (docs/development/robocoliseum.md, "W3/W4
    # profile v4a"). 'v3' keeps every W3/W4 schema, receipt, note and budget
    # payload byte-identical. 'v4a' slims only the features whose own switch is
    # on: wait_until_check receipts drop the static cadence fields; ik_alternatives
    # keeps only max_alternatives (search values from the ik_alternative_* lists)
    # and drops searched.families; ik_seeds='multi' gets a one-line opt-out plus
    # the optional ik_seed_max_joint_change_rad bound; stage_budget states its
    # static limits once in the developer instructions instead of in every
    # action_budget; evaluator notes drop the cadence, stage-start count, VLM step
    # arithmetic and asset-axis detail and are not copied into self-briefing.
    # With every W3/W4 switch off, 'v4a' changes nothing.
    w34_profile: str = option('v3', choices=('v3', 'v4a'))
    # W2: need_depth of the finalization-only terminal-hold replies
    # (protocol.Bridge.next_command). Hold frames are private and never
    # published; false skips their native depth capture. Default true keeps
    # every reply byte-identical. Needs a live smoke run before use.
    terminal_hold_need_depth: bool = True
    # v4b base-contract switches (auriga/robot/backends/robocoliseum/base_contract.py);
    # all model-visible when on, byte-identical when off. tcp_contract states one
    # TCP (flange + [0, 0, gripper_center_offset_m]) in robot_information and the
    # robot_action grasp_position_m/tool_offset_local_m descriptions, and annotates
    # the URDF and its parsed joint tree (their 0.14308 m centre joint omits the
    # mounted spacer).
    tcp_contract: bool = False
    # urdf_on_request: the native IK URDF (about 65 kB) is no longer inlined into the
    # developer instructions (robot_information default); section='urdf' (and 'all')
    # returns it. A separate factor from tcp_contract (context size and content).
    urdf_on_request: bool = False
    # geometry_contract: geometry_query help is schema-valid (frame_id = calibration
    # frame), batch results carry the observation frame, G2 geometry/depth/camera
    # tool texts drop ARX/env_origin/cam_head wording, and depth_points accepts
    # max_depth_spread_m (default 0.015 m, the previous fixed threshold) and
    # reports the effective value.
    geometry_contract: bool = False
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
    # Season II task notes for the other robots: 'g2op' (default) keeps the G2 prefixes only; 'all' gives
    # <robot>_crsemb_<skill> the g2op_crsemb_<skill> notes (minus the spec's crsemb_note_skip) and lets the wbc and
    # dexmanip families use their robot modules' notes (embodiments.notes_task / family_notes).
    s2_robot_notes_scope: str = option('g2op', choices=('g2op', 'all'))
    # [s2-emb-g1 options] (reserved for branch s2-emb-g1; empty in the base)
    # embodiment_profile='g1_omnipicker' only: allows the motion switches the G1 spec lists in
    # opt_in_motion_switches (ik_seeds='multi', ik_alternatives), which use only the robot's own IK, joint limits
    # and FK. False keeps them rejected on G1 as before; contact geometry stays G2-only either way.
    g1_motion_extensions: bool = False
    # Season II round 1 receipt/kinematics switches (auriga/robot/backends/robocoliseum/motion_report.py).
    # Every default keeps previews, receipts, observations and tool schemas byte-identical.
    # grasp_settle_rows > 0: after every gripper target change on a row where the arms and body stand
    # still, the compiled route keeps that row until the new jaw target has been held this many rows
    # (one chunk under chunk_dispatch, so no extra dispatch; without chunk_dispatch every added row is a
    # separate reply, i.e. a dispatch); previews report the added rows in grasp_settle.
    grasp_settle_rows: int = option(0, minimum=0, maximum=200)
    # Receipts label each gripper whose command changed or is closed: closed_to_limit_empty,
    # stalled_holding_at <rad>, still_moving, opened or opening_blocked_at <rad> (Auriga gripper radians,
    # measured vs commanded; thresholds below hold for the OmniPicker and the CTEK 90d alike).
    grasp_outcome_receipts: bool = False
    # Settled empty closes in the Season II native logs stop within 0.001 rad of the target on both robots;
    # held thin objects stop 0.006-0.008 (OmniPicker: pen, scraper) and 0.016-0.018 (CTEK 90d: coin) short.
    # The default 0.02 labels those holds empty; 0.003 separates them.
    grasp_empty_gap_rad: float = option(0.02, minimum=0.001, maximum=0.3)
    grasp_thin_gap_rad: float = option(0.08, minimum=0.001, maximum=0.5)
    # 'v2': the receipt semantics no longer state that closed_to_limit_empty proves an empty jaw (a paper-thin
    # object can stop inside empty_gap_rad) and give the measured empty and thin-object gaps.
    # 'v3' (round 5): closed_to_limit_empty only when the jaw is within grasp_empty_tight_gap_rad of the close
    # target and no measurement shows it stopped short first (contact); a close inside grasp_empty_gap_rad but
    # outside the tight gap, or one that closed further after stopping short, is uncertain_check_view (a soft or
    # compressible object such as a paper ball can be squeezed nearly flat). An unchanged close held from an
    # earlier action is labelled only when the jaw moved during this action (a pressing fist is not relabelled).
    grasp_outcome_version: str = option('v1', choices=('v1', 'v2', 'v3'))
    grasp_empty_tight_gap_rad: float = option(0.001, minimum=0.0001, maximum=0.3)
    # v3 only (round 5 review): a close held fewer than grasp_v3_settled_rows rows (counted across actions from the
    # row its target was set, keepalive rows included) is still converging: inside grasp_empty_gap_rad it reads
    # closed_to_limit_empty (still_converging), and up to grasp_v3_converging_gap_rad short it reads still_moving
    # rather than stalled_holding_at. A stop short of the target needs a gap above grasp_v3_converging_gap_rad.
    # r3/r4 trash chunk-end readings: empty closes up to 0.0044 short at 77 rows, within 0.0009 from 78 rows.
    grasp_v3_settled_rows: int = option(80, minimum=1, maximum=1000)
    grasp_v3_converging_gap_rad: float = option(0.005, minimum=0.0001, maximum=0.3)
    # Round 5 scope of the six motion-block switches (grasp_settle_rows, grasp_outcome_receipts,
    # motion_risk_report, ik_jaw_symmetry, jaw_axis_report, blocked_contact_receipts): 'all' applies them to
    # every embodiment (previous behaviour); 'g2_crsb_90d' applies them only under embodiment_profile
    # 'g2_crsb_90d' and treats them as off on the OmniPicker.
    motion_reports_scope: str = option('all', choices=('all', 'g2_crsb_90d'))
    # Round 5: a private grasp_settle.applied event after every action (rows added by grasp_settle_rows to the
    # executed route, from the preview that compiled it). Storage only; nothing model-visible changes.
    grasp_settle_audit: bool = False
    # [s2-emb-arxagx options] (reserved for branch s2-emb-arxagx; empty in the base)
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
    # solves the flipped orientation of every new target and reports both candidates' joint travel;
    # 'nearest' also uses the flipped orientation when it is admissible and changes the joints less.
    ik_jaw_symmetry: str = option('off', choices=('off', 'report', 'nearest'))
    # True: the jaw-symmetry candidates are compared after the full preview (ik_seeds multi-seed rescue and
    # ik_alternatives) of the requested pose. An admitted request is reported admissible; 'nearest' flips
    # rows only when the flipped command also passes its own full preview.
    ik_jaw_symmetry_after_preview: bool = False
    # [s2-wbc options] (reserved for branch s2-wbc; empty in the base)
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
    # p2c, wbc robot only (embodiments/wbc.py contact_warning): the receipt of every executed robot_action /
    # robot_base_move dispatch that goes through the backend's _finish_receipt (not the gripper_until_still stage
    # path, whose stages stop on purpose before the last row) gets 'wbc_contact_warning' with the measured arm
    # joint residuals at the end of the dispatch (Genie arm_joint_states against the last commanded row) and, for a
    # chunk that carried wheels, the base move marked commanded_not_measured with a request to check a fresh view.
    # A warning is listed when an arm residual exceeds wbc_contact_residual_rad (rad): for an arm that held one
    # target while the wheels drove (robot_base_move holds the joints measured at its start) as
    # arm_displaced_during_base_move, otherwise as arm_tracking_residual; and when the episode ended inside the
    # wheels chunk (executed rows then only an upper bound). The base pose itself is never measured.
    wbc_contact_warning: bool = False
    wbc_contact_residual_rad: float = option(0.05, minimum=0.005, maximum=1.0)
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
    # [s2-emb-wuji options] (reserved for branch s2-emb-wuji; empty in the base)
    # embodiment_profile='g2_crsb_wuji' only (auriga/robot/backends/robocoliseum/embodiments/wuji.py).
    # Each 20-joint hand follows one synergy from the open hand to a closed preset: 'power' (fingers wrap
    # toward the palm, thumb across), 'pinch' (thumb and index pads meet) or 'ring' (thumb and index curled,
    # experimental). hand_grasp_q: a JSON list of 40 closed-hand radians (left 20, right 20, Genie
    # gripper_states order) replacing the preset's closed vectors.
    hand_synergy_preset: str = option('power', choices=('power', 'pinch', 'ring'))
    hand_grasp_q: str | None = None
    # Simulator behind the CoRobot socket: 'isaac' (the Isaac table tasks) or a Genie 3.6 native dexmanip
    # runtime: 'libuipc' (cloth/bag), 'newton' (wok), 'mujoco' (Rubik). Natives need chunk_dispatch, a
    # keepalive below their reply timeout and native_episode_rows (their max rows; libuipc finalization
    # holds that long in one chunk). The native closing the connection ends the episode.
    native_runtime: str = option('isaac', choices=('isaac', 'libuipc', 'newton', 'mujoco'))
    native_episode_rows: int | None = option(None, minimum=1, maximum=100000)
    # Submission-compliant mode (auriga/core/submission_compliance.py; inventory in
    # docs/design/robocoliseum-submission-compliance.md). The official route-inference protocol keeps checker
    # requirements, task evaluation, live score progress and step budgets local to evaluation. True rejects every
    # option that adds them to the model's context (step budgets, checker cadence, checker-, problem- or
    # task-asset-derived notes keyed on the task name) with ConfigError('submission_compliance_forbids:<names>'),
    # requires features.sandbox_enabled and model.native_memories=false (ConfigError
    # 'submission_compliance_requires:<names>') and a fresh grasp_memory_dir, bounds keepalive_hold_s by
    # HOSTED_ANSWER_BUDGET_S, and the texts that stay on render their variants without checker-derived facts.
    # False changes nothing.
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
    # [s2-hosted options] Hosted mode (auriga/apps/robocoliseum_hosted) only: the hosted relay may send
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
            # Season II EmbodimentSpec checks (stub profile, native config, calibrated-only switches).
            from ..robot.backends.robocoliseum.embodiments import validate as validate_embodiment
            validate_embodiment(self)
        if self.embodiment_profile == 'g2_crsb_90d':
            # OmniPicker-only geometry must not be presented for the CTEK jaw.
            if self.contact_geometry == 'registered':
                raise ConfigError('contact_geometry_registered_is_omnipicker_only')
            if self.tcp_contract:
                raise ConfigError('tcp_contract_is_omnipicker_only')
            if self.native_robot_config not in ('G2_crsB_90d.json', 'G2_crsB_90d_wbc.json'):
                raise ConfigError('embodiment_profile_native_robot_config_mismatch')
            if self.gripper_wire_open_rad == self.gripper_wire_closed_rad:
                raise ConfigError('gripper_wire_open_equals_closed')
        elif self.pinch_point:
            # The pinch point is calibrated from the CTEK 90d finger pads only.
            raise ConfigError('pinch_point_is_g2_crsb_90d_only')
        if self.chassis_control or self.chassis_engage_hold or self.wbc_contact_warning:
            # Season II wbc base control: the G2_crsB_90d_wbc robot only, chassis_control with chunk_dispatch.
            from ..robot.backends.robocoliseum.embodiments.wbc import check_config as check_wbc_config
            check_wbc_config(self)
        if self.stage_clock and self.stage_budget != 'official_step_limits':
            raise ConfigError('stage_clock_requires_stage_budget_official_step_limits')
        if self.insert_primitive and not self.chunk_dispatch:
            raise ConfigError('insert_primitive_requires_chunk_dispatch')
        if self.pour_primitive:
            if not self.chunk_dispatch:
                raise ConfigError('pour_primitive_requires_chunk_dispatch')
            if self.embodiment_profile not in ('g2_omnipicker', 'g1_omnipicker', 'arx', 'agilex'):
                raise ConfigError(f'pour_primitive_unavailable_on_profile:{self.embodiment_profile}')
            if self.ik_jaw_symmetry == 'nearest' and self.motion_reports_scope == 'all':
                # 'nearest' may execute targets turned 180 degrees about the approach axis, which turns the held
                # container around; robocoliseum_pour also refuses such a chunk at run time.
                raise ConfigError('pour_primitive_incompatible_with_ik_jaw_symmetry_nearest')
        if self.grasp_thin_gap_rad < self.grasp_empty_gap_rad:
            raise ConfigError('grasp_thin_gap_rad_below_grasp_empty_gap_rad')
        if self.grasp_outcome_version == 'v3' and self.grasp_empty_tight_gap_rad > self.grasp_empty_gap_rad:
            raise ConfigError('grasp_empty_tight_gap_rad_above_grasp_empty_gap_rad')
        for name, bound in (('ik_alternative_z_offsets_m', 0.5), ('ik_alternative_tilt_deg', 90.0),
                            ('ik_alternative_yaw_deg', 180.0)):
            values = getattr(self, name)
            if len(values) > 8 or any(value == 0 or abs(value) > bound for value in values):
                raise ConfigError(f'invalid_config_list:RoboColiseumConfig.{name}')
        if self.g1_motion_extensions and self.embodiment_profile != 'g1_omnipicker':
            # embodiments.OPT_IN_MOTION_OPTIONS names this option for g1_omnipicker (test_robocoliseum_p2a checks).
            raise ConfigError('g1_motion_extensions_requires_g1_omnipicker')
        if self.evaluator_notes_pour_spawn and not (
                self.evaluator_semantics_notes and self.evaluator_notes_season2
                and self.evaluator_notes_season2_version in ('v2', 'v3')):
            raise ConfigError('evaluator_notes_pour_spawn_requires_season2_evaluator_notes_v2_or_v3')
        if self.embodiment_profile != 'g2_crsb_wuji' and (
                self.hand_synergy_preset != 'power' or self.hand_grasp_q is not None
                or self.native_runtime != 'isaac' or self.native_episode_rows is not None
                or self.wuji_notes_version != 'v1'):
            # Wuji hand and native-runtime options (embodiments/wuji.py) mean nothing on another robot.
            raise ConfigError('wuji_options_require_g2_crsb_wuji')
        if self.wuji_notes_version != 'v1' and not (
                self.s2_robot_notes_scope == 'all' and self.evaluator_semantics_notes
                and self.evaluator_notes_season2):
            # Workbench reads the dexmanip evaluator notes (embodiments.family_notes) only under these three.
            raise ConfigError('wuji_notes_version_requires_evaluator_notes_season2_and_s2_robot_notes_scope_all')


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
    replan_steps: int = option(16, minimum=1, maximum=48)
    timeout_s: float = option(60.0, minimum=1.0, maximum=600.0)
    chunk_timeout_s: float = option(120.0, minimum=1.0, maximum=300.0)
    ik_failure_stop_steps: int | None = option(16, minimum=1, maximum=50)
    # Delegation gate (cortex/context/delegation_gate.py): 'none' = neutral description, actor-chosen budget, no
    # supervisor; 'pickplace_v9' = actor-written instruction, budget fixed by the run, camera supervisor.
    gate: str = option('none', choices=('none', 'pickplace_v9'))
    # pickplace_v9: a call may use at most call_budget_fraction of the episode's remaining native budget (the actor keeps
    # the rest as a reserve), and at most call_budget_max_steps steps.
    call_budget_max_steps: int = option(2000, minimum=1, maximum=20000)
    call_budget_fraction: float = option(0.8, minimum=0.05, maximum=1.0)
    # pickplace_v9 camera supervisor (runtime/policy/progress_monitor.py): every monitor_every_chunks chunks one stateless
    # chat/completions request (monitor_model at monitor_base_url, key read from monitor_key_file) answers normal / done /
    # takeover; the call stops on done or after monitor_takeover_consecutive takeover verdicts in a row.
    monitor_every_chunks: int = option(4, minimum=1, maximum=16)
    monitor_takeover_consecutive: int = option(1, minimum=1, maximum=20)
    monitor_model: str = 'gpt-6.1-sol'
    monitor_base_url: str | None = None
    monitor_key_file: str | None = None
    monitor_timeout_s: float = option(120.0, minimum=5.0, maximum=600.0)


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
    auto_compact_token_limit, route_failover) and a null model.max_completed_responses are Codex-only (another
    backend refuses a non-default value of those, Config.__post_init__), as are the CODEX_ONLY_ENVIRONMENTS.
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
                             ('auto_compact_token_limit', 'auto_compact_token_limit_requires_codex_backend'),
                             ('route_failover', 'route_failover_requires_codex_backend'))


ROBOCASA_COMPLIANCE_PROFILES = ('none', 'policy_observations_v2')
ROBOCASA_SUCCESS_CHECKS = ('action_end', 'every_step')
ROBOCASA_HORIZONS = ('none', 'official')
ROBOCASA_CAMERA_SETS = ('rpent_v1', 'official_v1')
ROBOCASA_STATE_RECORDS = ('none', 'observation_v1')
ROBOCASA_EPISODE_IDENTITIES = ('full', 'instruction_only')
# robocasa.public_task_rules_catalog: version 1 or 2 of the RoboCasa365 task-rule catalogue
# (cortex/context/public_task_rules.py ROBOCASA_CATALOGS).
ROBOCASA_TASK_RULE_CATALOGS = ('v1', 'v2')
ROBOCASA_TRIAL_PROTOCOLS = ('independent', 'official_sequential')
# The robocasa settings added after the parity condition (the compliant condition's, the public task rules, then
# Phase 2's step receipts, step estimates and motion switches, then carry safety, the early stop of failing motions,
# the task-rule catalogue version and the trial protocol); at their defaults a run behaves as on a checkout without
# them, so the queue omits them for older frozen checkouts.
ROBOCASA_COMPLIANT_SETTINGS = ('compliance', 'success_check', 'horizon', 'cameras', 'state_record', 'episode_identity',
                               'continuation', 'public_task_rules', 'stage_step_receipts', 'preview_step_estimates',
                               'speed_control', 'step_economy', 'carry_safety', 'motion_early_stop',
                               'public_task_rules_catalog', 'trial_protocol')
# The run fields of a sequential trial protocol (RunConfig); null outside one, which a checkout without them runs as.
TRIAL_RUN_FIELDS = ('trial_index', 'inherited_artifact', 'inherited_artifact_sha256')
# Settings each compliance profile requires, as (dotted setting, required value, why). policy_observations_v2: the
# actor sees policy observations only (the official cameras, their depth-derived world points and camera parameters,
# robot proprioception, the instruction), no success signal reaches it while the episode runs, its shell and helper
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
         'v1 texts: the contract naming the privileged tools and navview, the guidance naming the task predicates'),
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
    interpreter. Each legacy_* switch reproduces one non-compliant behaviour of the v1 adaptation (Auriga-Robocasa e3313d6) for
    parity runs; all default off. success_check, horizon, cameras, state_record and episode_identity select the
    worker behaviour of the compliant condition; their defaults are the v1 behaviour, and the worker receives each
    of them explicitly. compliance names a profile those settings must meet. The section is omitted from snapshots
    while unchanged.
    """
    # Kitchen layout/object split passed to RPent's facade (robocasa create_env semantics).
    split: str = option('target', choices=('target', 'pretrain', 'all'))
    # RoboCasa asset tree exported to the worker as ROBOCASA_ASSETS_PATH; null keeps the installed default.
    assets_path: str | None = option(path=True)
    # The lift_masks query and object_table capability: SAM masks lifted on world maps (needs world points: the
    # RPent record of legacy_world_maps or state_record='observation_v1').
    object_table: bool = False
    # v1 worker contract: capabilities carry task/split/seed/native_evaluator (no observer_video or versions)
    # and robot_state carries no torso.
    legacy_worker_contract: bool = False
    # success_criteria/task_progress backend queries and task_progress on every receipt (privileged task truth).
    legacy_task_queries: bool = False
    # mobilebase0_navview published as actor camera 'navview' (not an official RoboCasa365 policy camera).
    legacy_navview_camera: bool = False
    # RPent EnvState world maps recorded after every action, read by back_project_batch/query_world_map,
    # stage target_px and object_table lifts.
    legacy_world_maps: bool = False
    # The v1 model-visible texts, verbatim (v1 features.embodiment_neutral_prompt off): the v1 actor observation contract
    # (it names the non-official navview camera and the privileged task tools, and says robot_action is unavailable
    # although the native robot_action is the physical tool), the fixed ARX execution text and handoff policy, the
    # robot-information briefing, the v1 wording of the domain guidance and the v1 RoboCasa tool definitions. Needs
    # legacy_navview_camera and legacy_world_maps. Off: the RoboCasa contract (cortex/context/robocasa_guidance.py): an
    # observation contract naming what this run delivers, the RoboCasa execution contract and the current tool
    # contracts, none of which names a task predicate or says when an episode ends.
    legacy_observation_contract: bool = False
    # The RoboCasa365 domain guidance (auriga/cortex/context/robocasa_guidance.py) appended to the actor instructions
    # with the run's model-response budget (v1 features.backend_guidance). With legacy_observation_contract it is the v1
    # text, which names target_px world-map pixels and the privileged task predicates, so it then needs
    # legacy_world_maps and legacy_task_queries; otherwise the current text, whose rules follow the published tools.
    guidance: bool = False
    # The v1 continuation turn: the generic text "任务还没完成，请继续。" (it tells the actor the task is unfinished)
    # instead of the neutral text, and the bounded-continuation recovery advice in its wording for a backend without
    # a native-step limit (no step budgets in the context or the text). Off: the neutral text and the neutral recovery
    # wording (no success, completion or termination words).
    legacy_continuation: bool = False
    # What follows an actor turn that ends before the native terminal: 'neutral' sends the continuation turn (the
    # neutral text unless legacy_continuation restores the v1 text); 'none' sends none, and the turn end ends the
    # episode as the harness task-limit failure actor_finished. 'none' requires legacy_continuation off.
    continuation: str = option('neutral', choices=('neutral', 'none'))
    # Fail-closed compliance profile: 'none' (no profile; the parity condition) or 'policy_observations_v2' (the
    # compliant condition; RoboCasa365 leaderboard agentic rule: policy observations only, no ground-truth success
    # signal during the episode, no memory across episodes). Checked whenever the configuration is built: the profile
    # never changes a setting, every setting it forbids is refused (robocasa_compliance_violations) and validate_launch
    # also checks the run's grasp-memory directory. While the run executes, evaluator fields are rejected at any depth
    # of actor- and program-readable data and the model relay closes admission at the native terminal.
    compliance: str = option('none', choices=ROBOCASA_COMPLIANCE_PROFILES)
    # When the worker reads RoboCasa's success predicate (env._check_success). 'action_end' (v1): through RPent's env
    # client when a receipt, the evaluation or a privileged query is built, i.e. at the end of each stage program.
    # 'every_step': exactly once after every env.step, the order of the official gym wrapper, and nowhere else; the
    # first success is latched and ends the episode right after that step.
    success_check: str = option('action_end', choices=ROBOCASA_SUCCESS_CHECKS)
    # Native step limit in env.step calls (one 20 Hz control step each). 'none' (v1: RoboCasa runs with ignore_done
    # and no limit) or 'official' (the task's horizon in RoboCasa's dataset registry, checked by the worker against
    # its pinned table; the episode ends after exactly that many steps unless it succeeded first, and a success at
    # the last step counts). 'official' needs success_check='every_step'.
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
    # legacy_world_maps is the parity condition's RPent record instead; the two are exclusive.
    state_record: str = option('none', choices=ROBOCASA_STATE_RECORDS)
    # What the worker discloses about the episode. 'full': the worker contract decides (legacy_worker_contract adds
    # task, split, seed and the native evaluator to the capabilities). 'instruction_only': only the episode's language
    # instruction; the legacy worker contract is refused, and the text of an exception reaches a reply (an error, a
    # receipt reason or a stage reason) only when it is one of the worker's own request codes (a plain ValueError whose
    # whole text matches robocasa/worker.py REQUEST_CODE, e.g. invalid_stage_field:...) or a declared native failure
    # (GPU out of memory, render corruption; the host replaces both with its fixed failure text). Every other
    # exception, any other ValueError included (simulator, numpy, motion and IK, preview, lift and state-read code),
    # becomes robot_native_error:<site> or robot_worker_error:<operation>, and its traceback stays in the worker log.
    # After the native terminal the replies name no episode end either (the stage reason 'stopped', the refusal code
    # robot_request_refused).
    episode_identity: str = option('full', choices=ROBOCASA_EPISODE_IDENTITIES)
    # The public success conditions of the episode's task (cortex/context/robocasa_task_rules.json: the Target50 tasks'
    # rules restated from the public RoboCasa source at a pinned commit) appended to the benchmark task prompt, with one
    # sentence of the domain guidance asking the actor to check every listed condition against measured evidence before
    # it ends a turn as complete. Static text, the same for every episode of a task and archived with the run
    # (manifest public_task_rules); a benchmark run of a task without an entry is refused. Off: no rules, as before.
    public_task_rules: bool = False
    # Which version of that catalogue public_task_rules lists. 'v1' (robocasa_task_rules.json): the rules as first
    # restated. 'v2' (robocasa_task_rules_v2.json): the same rules, except that every condition defined through a
    # fixture joint names the moving part, its axis or direction relative to the fixture's front, its travel and the
    # threshold as a fraction of that travel (and the joint of the same part that does not count), checked against the
    # RoboCasa fixture models, and every state a fixture draws (sink water, burner flames, the coffee stream) is stated
    # as evidence; 25 of the 50 tasks change. The record archives the version. 'v2' needs public_task_rules.
    public_task_rules_catalog: str = option('v1', choices=ROBOCASA_TASK_RULE_CATALOGS)
    # Per-stage step receipts: every stage row of a robot_action execute receipt adds native_steps, the env.step calls
    # (20 Hz control steps) that stage spent including its hidden parts (post-motion holds, gripper ramps, backoffs,
    # the re-record hold, carry check, tuck and the base calibration), and native_step_parts, the same steps by part;
    # the rows sum to the receipt's executed_native_steps. Off: the v1 receipts.
    stage_step_receipts: bool = False
    # Preview step estimates: robot_action mode='preview' adds to every stage row estimated_native_steps (the control
    # steps the stage is expected to spend if each motion reaches its target), its range and its terms, priced by the
    # data-fitted cost model of robot/backends/robocasa/step_costs.py, plus the program totals and, with a declared
    # native step limit, native_steps_remaining and whether the estimate exceeds it (a mark, never a refusal). Off: the
    # v1 preview.
    preview_step_estimates: bool = False
    # How the episodes of one task relate. 'independent' (default, every earlier run): each episode is a fresh worker
    # process whose kitchen is fixed by task, split and seed. 'official_sequential': the official openpi RoboCasa loop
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
    # Needs the current tool contract (legacy_observation_contract off).
    speed_control: bool = False
    # Executor step savings that change no stage target, each reported where it applies: an open of a gripper already
    # commanded open and at least 0.07 m open runs no step, an open that runs ends once the fingers settle, arm motions
    # run no post-motion hold of their own (the program holds once after its last motion: final_hold_steps), the first
    # base stage takes the constant base command map instead of the 21-step calibration probe (until a drive's measured
    # motion contradicts it; the next base stage then probes), and base stages use the carry profile and the tuck only
    # while the jaws hold something. Needs the current tool contract.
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
    # twist never ratchets the jaws open on a held object. Needs the current tool contract.
    carry_safety: bool = False
    # Early stop of failing arm motions: move, move_relative, line and the free and lift sub-steps of grasp/place/press
    # get the slow-progress stop (robot/backends/robocasa/motion.py slow_progress_check): once a motion has run twice its
    # fitted p90 estimate and at least its estimate plus 80 control steps (a slower stage longer, a faster one no
    # shorter), outside its tolerance, it stops as blocked when its progress over the last stall window, kept at that
    # rate, would not bring it into its tolerance within its step cap (stall_guard fired_by slow_progress with the
    # numbers; stall_guard.slow_progress false turns it off for a stage).
    # A twist that ratchets also reports its planned chunks and their estimated steps (ratchet) on preview and execute
    # rows; the ratchet itself is unchanged. Needs the current tool contract.
    motion_early_stop: bool = False

    @property
    def world_points(self):
        """Whether the worker records world points behind the world-point reads (back_project_batch, query_world_map,
        stage target_px, object-table lifts): the parity condition's RPent record (legacy_world_maps) or the worker's
        own observation record (state_record='observation_v1')."""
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
        if self.guidance and self.legacy_observation_contract and not (self.legacy_world_maps and self.legacy_task_queries):
            raise ConfigError('robocasa_guidance_requires_legacy_world_maps_and_task_queries')
        if self.continuation == 'none' and self.legacy_continuation:
            raise ConfigError('robocasa_continuation_none_requires_legacy_continuation_off')
        if self.public_task_rules_catalog != 'v1' and not self.public_task_rules:
            # A catalogue version without the rules would list nothing; the setting would only look like a condition.
            raise ConfigError('robocasa_public_task_rules_catalog_requires_public_task_rules')
        if self.stage_step_receipts and self.legacy_observation_contract:
            # The v1 robot_action text cannot document the per-stage step fields.
            raise ConfigError('robocasa_stage_step_receipts_require_current_tool_contracts')
        if self.preview_step_estimates and self.legacy_observation_contract:
            # Nor the preview's step estimates.
            raise ConfigError('robocasa_preview_step_estimates_require_current_tool_contracts')
        if (self.speed_control or self.step_economy or self.motion_early_stop) and self.legacy_observation_contract:
            # The v1 tool texts are frozen byte for byte; only the current contract documents the speed fields, the
            # step-economy receipt fields and the early stop.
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


# External-perception switches robocasa.object_table requires off (v1 rule; the master switch only seeds them).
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
# the backend.environment whose snapshots always carry the section, or None). robocasa is omitted at its default even
# under backend.environment='robocasa'. A RoboColiseum snapshot always carries robocoliseum and storage, so its
# policy-config.json pins their defaults when Config.load layers configs/auriga*.json under it.
OMITTED_DEFAULT_SECTIONS = {'robocasa': (RoboCasaConfig, None), 'robocoliseum': (RoboColiseumConfig, 'robocoliseum'),
                            'storage': (StorageConfig, 'robocoliseum')}
# The same rule one level down, for fields RoboColiseum added to shared sections: (section, field) -> the
# backend.environment whose snapshots always carry the field. Another environment's snapshot omits the field while it
# equals its default, so RoboDojo and RoboCasa snapshots keep the keys of a checkout without it; a RoboColiseum
# snapshot always carries it. default_document() restores the defaults.
OMITTED_DEFAULT_FIELDS = {('features', 'persist_until_terminal'): 'robocoliseum',
                          ('model', 'auto_compact_token_limit'): 'robocoliseum',
                          ('model', 'route_failover'): 'robocoliseum'}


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

    def to_dict(self):
        # Unused agent sections are omitted so Codex-only manifests and snapshots stay byte-identical.
        value = super().to_dict()
        if self.agent == AgentConfig():
            value.pop('agent', None)
        elif self.agent.evidence == EvidenceConfig():
            value['agent'].pop('evidence', None)
        # Likewise the environment and storage sections at their defaults, except in the environment that always
        # carries them (OMITTED_DEFAULT_SECTIONS).
        for name, (section, carried_by) in OMITTED_DEFAULT_SECTIONS.items():
            if self.backend.environment != carried_by and getattr(self, name) == section():
                value.pop(name, None)
        # And single fields of shared sections at their defaults (OMITTED_DEFAULT_FIELDS).
        for (name, key), carried_by in OMITTED_DEFAULT_FIELDS.items():
            section = getattr(self, name)
            if self.backend.environment != carried_by and getattr(section, key) == getattr(type(section)(), key):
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
        if self.wall_oss.gate == 'pickplace_v9' and self.features.wall_oss:
            if not (self.wall_oss.monitor_base_url or '').startswith(('http://', 'https://')):
                raise ConfigError('wall_oss_monitor_requires_http_base_url')
            if not self.wall_oss.monitor_key_file:
                raise ConfigError('wall_oss_monitor_requires_key_file')
        if 0 < self.images.trim_max_inline_images < 24:
            raise ConfigError('trim_max_inline_images_requires_0_or_at_least_24')
        if self.robocasa != RoboCasaConfig() and self.backend.environment != 'robocasa':
            raise ConfigError('robocasa_settings_require_robocasa_backend')
        if self.backend.environment in CODEX_ONLY_ENVIRONMENTS and self.agent.backend != 'codex':
            # The RoboCasa tools keep the v1 text, which states many schema bounds only in the schema (exempt from the
            # prose-bounds rule until the compliance phase); every RoboCasa run so far used Codex. RoboColiseum's
            # relay and session settings (route failover, auto-compaction, hosted mode) exist only in the Codex session.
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
            # Only the Codex session rewrites request models, repairs its deferred-tool namespace, writes
            # config.toml's auto-compaction limit and fails over between model routes; another backend would
            # silently ignore them.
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
            if self.features.persist_until_terminal != 'off':
                # PERSIST_NUDGE would replace the continuation text robocasa.continuation owns (and state that the
                # episode is still running, a success signal under RoboCasa, where a success ends it); the persist
                # tracker was validated on RoboColiseum only.
                raise ConfigError('persist_until_terminal_unavailable_on_robocasa')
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
        return _construct(cls, _merge(defaults, _handoff_compat(value)), base=Path(base) if base else None)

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
            # The rules come from the frozen catalogue; a task it does not document is refused before anything starts.
            from ..cortex.context.public_task_rules import robocasa_public_task_rules
            try:
                robocasa_public_task_rules(run.task, self.robocasa.public_task_rules_catalog)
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
