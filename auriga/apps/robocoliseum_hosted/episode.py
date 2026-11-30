"""One hosted episode: its rendered Auriga configuration, its gateway process and its loopback link.

Each episode gets a fresh run directory, a fresh grasp-memory directory, a fresh Codex
session (a new ``auriga.apps.gateway`` process) and its own loopback CoRobot port; nothing
is carried from an earlier episode or session. The configuration is rendered the way
``auriga.apps.robocoliseum.runner.policy_command`` renders a local case (benchmark run,
no action or wall limits, environment-bound model provider), with the robot overlay of
:mod:`.embodiments` and the hosted answer budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from .embodiments import EMBODIMENTS, overlay_rc
from .routing import PACKAGE

REPO_ROOT = Path(__file__).resolve().parents[3]
# The official simulator waits at most this long for each answer, frame download included
# (challenge-run-agent appendix A.6). Native runtimes may wait less (embodiments/wuji.REPLY_TIMEOUT_S).
SIM_ANSWER_LIMIT_S = 120.
# Environment names that must never reach the episode process (tunnel credentials).
TUNNEL_SECRETS = ("JOB_TOKEN", "CHALLENGE_TOKEN")


def reply_limit_s(runtime):
    from auriga.robot.backends.robocoliseum.embodiments.wuji import REPLY_TIMEOUT_S
    return min(SIM_ANSWER_LIMIT_S, REPLY_TIMEOUT_S.get(runtime, SIM_ANSWER_LIMIT_S))


@dataclass(frozen=True)
class Settings:
    """Hosted agent settings (CLI flags of ``python -m auriga.apps.robocoliseum_hosted agent``).

    Times are seconds, measured on this host from the moment a frame reached the agent."""
    base_config: Path                  # Auriga config JSON (e.g. configs/robocoliseum-submission-s2.json)
    native_root: Path                  # Genie Sim checkout: IK-SDK, robot_cfg, config/*.yaml
    runs_root: Path                    # session directories go under <runs_root>/<slot>/
    # Optional per-robot overlays merged over the base file's robocoliseum section before the embodiment overlay
    # (configs/robocoliseum-submission-s2-profiles.json; deployment paths in a profile are left to the overlay).
    profiles: Path | None = None
    slot: str = "auriga_0"             # agent slot name; also the persisted agent_id slot
    gpu: int = 0                       # host GPU index for the episode process (CUDA_VISIBLE_DEVICES)
    port: int = 47900                  # first loopback CoRobot port of this agent
    port_span: int = 20                # ports [port, port+span) are tried for each new session
    python: str = sys.executable
    repo_root: Path = REPO_ROOT
    wbc_embodiment: str = "g2_crsb_90d_wbc_chassis"  # embodiments.DEFAULT_WBC_EMBODIMENT (base control)
    enabled: tuple | None = None       # embodiment names this agent serves (None: all)
    answer_budget_s: float = 85.       # keepalive hold due this long after a frame arrived
    download_reserve_s: float = 35.    # part of the reply limit kept for the frame download (main Isaac, ~6.5 MB with depth)
    native_download_reserve_s: float = 15.  # the same for native runtimes (no depth: Newton, libuipc, MuJoCo Rubik)
    hard_grace_s: float = 8.           # after the keepalive request, wait this long before the relay's own hold
    reply_margin_s: float = 3.         # the relay's own hold is sent at least this long before the reply limit
    min_answer_s: float = 5.           # never ask for a keepalive earlier than this
    downlink_mbps: float | None = None # optional: subtract frame_bytes*8/downlink from the budget
    capture_clock: bool = False        # optional: subtract (wall now - params.timestamps.states) when 0..120 s
    # Simulator clock (session.frame_clock; needs NTP-synchronized wall clocks here and on the simulator host). The
    # frame's delay is this host's receive time minus params.timestamps.states (ns since the UNIX epoch); a stamp is
    # used only when that lies in [-sim_stamp_future_tolerance_s, sim_stamp_max_delay_s) (a negative delay counts 0).
    sim_stamp_deadline: bool = True    # move the keepalive request earlier when the stamp leaves less time
    stale_frame_hold: bool = False     # opt-in: a frame whose delay reached the reply limit gets the relay's hold at once
    sim_stamp_margin_s: float = 5.     # s kept before the simulator's limit for the reply's own upload and jitter
    sim_stamp_keepalive_s: float = 3.  # s the episode's keepalive answer may take after the moved keepalive request
    sim_stamp_floor_s: float = 1.      # a keepalive request would be earlier than this after arrival: static deadlines
    sim_stamp_future_tolerance_s: float = 2.  # a stamp at most this far ahead of this host counts as delay 0
    sim_stamp_max_delay_s: float = 600.  # a stamp older than this is not a wall-clock stamp (ignored)
    sim_stamp_skew_s: float = 10.      # stamps ignored while none of the last sim_stamp_skew_window frames was within
    sim_stamp_skew_window: int = 300   # this many s of its stamp (session.SkewGuard; 0 s: off)
    frame_late_s: float = 20.          # FRAME_LATE warning above this frame delay (0: off)
    frame_late_log_interval_s: float = 60.  # at most one FRAME_LATE log line per agent this often
    startup_timeout_s: float = 180.    # episode process must listen within this long
    exit_grace_s: float = 60.          # after session close, wait this long for the process to exit itself
    previous_exit_wait_s: float = 120. # a new episode waits this long for the previous one on this agent to exit
    endpoint_env: str | None = None    # model route from the environment (runner model_route='environment')
    api_key_env: str | None = None
    episode_command: tuple | None = None  # test hook: command template ({config_file}, {port}, {run_dir})
    task_map: dict = field(default_factory=dict)  # explicit request task_name -> Auriga run.task
    # Submission guard (render_config): a rendered episode config must set robocoliseum.submission_compliance=true
    # and close the actor's file access: features.sandbox_enabled=true (default), or host_file_guard (renders
    # sandbox off + robocoliseum.submission_host_guard; the guard runs here before each launch and again in the
    # episode process), or allow_unsandboxed_actor (renders sandbox off + the recorded
    # robocoliseum.submission_allow_unsandboxed_actor waiver). A base config that already carries the waiver is
    # refused unless allow_unsandboxed_actor is passed too. require_submission_compliance=false waives compliance
    # (development runs only); every waiver is recorded.
    require_submission_compliance: bool = True
    host_file_guard: bool = False
    host_guard_paths: tuple = ()       # absolute paths the host guard must also find unreadable (with host_file_guard)
    allow_unsandboxed_actor: bool = False
    # Model-route health (route_health.py; agent only, needs endpoint_env and api_key_env). Seconds between probes
    # of the episodes' model and effort while the route is up (0 disables the probe and the breaker) and while it is
    # down; consecutive failed probes that open the breaker; the probe's own time limit.
    route_probe_interval_s: float = 300.
    route_probe_down_interval_s: float = 60.
    route_probe_failures: int = 2
    route_probe_timeout_s: float = 90.
    # --pause-on-route-down: exit with route_health.PAUSE_EXIT_CODE once the route has been down this long (s; at
    # least transport_recovery_max_episode_delay_s by default, so a running episode's own recovery runs out first).
    pause_on_route_down: bool = True
    route_down_pause_s: float = 900.
    # A model call the running episode completed within this long (s) keeps the breaker closed and the agent
    # connected whatever the probe says (route_health.RouteHealth.episode_served).
    route_episode_ok_window_s: float = 600.
    # Upper bound (s) of model.transport_recovery.max_episode_delay_s in a hosted episode (the base config's value
    # when lower; None keeps it): the total cooldown one episode may spend resending a failed model request.
    transport_recovery_max_episode_delay_s: float | None = 900.
    # Replay packages (replay.py): collector URL (unix:///path/collector.sock or http://127.0.0.1:<port>; None: off),
    # thumbnails of the colour cameras (off|first|all), the time one export may take from its connect to the
    # collector's answer (s; the upload runs in its own thread, no launch waits for it), and the socket directory
    # the agent seals (set by agent.run with --host-file-guard).
    replay_export: str | None = None
    # Operator label of the model route (--model-route: primary | muze | micu ...), recorded in agent.json, every
    # session and episode record and every replay package so results can be split by route. Never affects behaviour.
    model_route: str | None = None
    replay_thumbnails: str = "off"
    replay_timeout_s: float = 20.
    replay_seal_dir: str | None = None
    # In-episode model-route failover (--failover-route; iteration 2, F1; empty: off). Each entry
    # 'label:ENDPOINT_ENV:API_KEY_ENV' names an alternate route after the episodes' own (--endpoint-env/--api-key-env,
    # labelled --model-route); it is rendered into model.route_failover of every episode (cortex/session/model_proxy
    # RouteFailover): after route_failover_failures consecutive failed model attempts (5xx, 401/403/404/408/429,
    # transport) the episode resends to the next route within the same call, and while on an alternate it probes its
    # own route every route_failover_probe_s and switches back. With failover, a down breaker no longer holds new
    # episodes (they start on the first alternate: failover_start_route, set per launch) and never pauses the agent.
    failover_routes: tuple = ()
    route_failover_failures: int = 2
    route_failover_probe_s: float = 600.
    failover_start_route: int = 0
    # --route-probe-429-down N (0: off): N consecutive HTTP 429 probe results count as a failed probe (429 is
    # otherwise inconclusive). 2026-11-24: a primary answering 429 for an hour left 20/20 frames on keepalive holds.
    route_probe_rate_limit_failures: int = 0
    # Dex levers (default off; docs/development/robocoliseum-hosted.md, Dex levers). --mujoco-timeout-s-per-row: the
    # MuJoCo Rubik episode's robocoliseum.timeout_s_per_row (None: the profile's 1.0 s). Online, Rubik episodes
    # ended right after the one chunk that ran slower than 1.0 s per row (the chunk's own timeout, rows x 1.0 s,
    # expired first). --newton-first-stage: the Newton robot (wok_flip) is served
    # by the first-stage policy instead of its profile's hold-only policy: episodes launch with
    # robocoliseum.first_segment_only, the relay slows the arm of a closed hand (replies.limit_carry_speed) and,
    # once the episode ends its own work, holds the robot still until the simulator ends the layout.
    mujoco_timeout_s_per_row: float | None = None
    newton_first_stage: bool = False
    # Dex round 1 levers (default off; Wuji robots only, embodiment_profile g2_crsb_wuji; docs Dex levers):
    # --wuji-hand-preset: robocoliseum.hand_synergy_preset (None: the profile's 'power'). --dex-guidance: the generic
    # handling paragraph (s2_handling_guidance v1) on the Isaac, MuJoCo and Newton Wuji robots and the cloth paragraph
    # (s2_cloth_guidance v1) on the libuipc one. --dex-persist: features.persist_until_terminal v1 on the Wuji robots.
    wuji_hand_preset: str | None = None
    dex_guidance: bool = False
    dex_persist: bool = False

    def download_reserve(self, runtime):
        """Seconds of the reply limit kept for downloading one frame of this runtime."""
        return self.download_reserve_s if runtime == "isaac" else self.native_download_reserve_s

    def static_keepalive_s(self, runtime):
        """The episode's own keepalive_hold_s backstop for this runtime."""
        return max(1., min(115., self.answer_budget_s, reply_limit_s(runtime) - self.download_reserve(runtime)))

    def stop_bound_s(self):
        """Upper bound of EpisodeProcess.stop: grace, SIGTERM 30 s, SIGKILL 10 s, final wait 5 s."""
        return self.exit_grace_s + 45.

    def shutdown_wait_s(self):
        """Upper bound of one session finalizer: an in-flight frame, a launch still waiting or starting,
        and stopping its current and its previous episode; plus its replay upload with --replay-export."""
        return (SIM_ANSWER_LIMIT_S + self.previous_exit_wait_s + self.startup_timeout_s + 5.
                + 2 * self.stop_bound_s() + (self.replay_timeout_s if self.replay_export else 0.))


def free_port(start, span):
    for port in range(start, start + span):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("hosted_no_free_policy_port")


def render_config(settings, embodiment, runtime, task, session_dir, port, *, host_guard=None):
    """(config dict, record) for one session; raises ConfigError/ValueError on an invalid combination.

    ``host_guard`` reuses a host-guard record of this agent instead of scanning again (``HostedBackend.check``
    renders every robot against one scan); a launch always scans."""
    from auriga.core.config import Config, ConfigError
    from auriga.apps.robocoliseum.runner import _endpoint, _environment_provider, _robot_model_id
    base_path = Path(settings.base_config).resolve()
    document = json.loads(base_path.read_text())
    if settings.profiles is not None:
        document["robocoliseum"] = {**(document.get("robocoliseum") or {}), **profile_rc(settings.profiles, embodiment)}
    base = Config.from_dict(document, base=base_path.parent)
    explicit = document.get("robocoliseum") or {}
    pkg = str(Path(settings.native_root).resolve() / PACKAGE)
    rc = overlay_rc(base.robocoliseum.to_dict(), explicit, embodiment, dev=str(Path(settings.repo_root).resolve()), pkg=pkg)
    if rc.get("stage_budget") == "official_step_limits":
        # The runner reads these per case from the instance's problem file; a hosted session has no case. A
        # template value is refused as by the runner (stage_step_limits_preset_in_template): it would be shown to
        # the model as this case's official limits for every task.
        raise ConfigError("hosted_stage_step_limits_preset_in_template" if rc.get("stage_step_limits") is not None
                          else "hosted_stage_budget_official_step_limits_unavailable")
    keepalive = settings.static_keepalive_s(runtime)
    configured = float(rc.get("keepalive_hold_s") or 0.)
    rc.update(host="127.0.0.1", port=port, hosted_keepalive_control=True,
              keepalive_hold_s=min(configured, keepalive) if configured > 0 else keepalive)
    levers = dex_lever_overrides(rc, settings, runtime)
    rc.update(levers)
    lever_features = dex_feature_overrides(rc, settings)
    access = file_access_overrides(base, settings)
    rc.update(access.get("robocoliseum", {}))
    features = {**lever_features, **(access.get("features") or {})}
    config = base.with_overrides({"robocoliseum": rc, **({"features": features} if features else {})})
    model = {}
    recovery = base.model.transport_recovery
    limit = settings.transport_recovery_max_episode_delay_s
    if limit is not None and recovery.max_episode_delay_s > limit:
        # Hosted: frames keep arriving while an episode waits for its model, and each one is answered by a keepalive
        # hold that spends the case's steps; a long wait mostly ends in a 0 score (2026-11-21: 3600 s, exit 1).
        model["transport_recovery"] = {"max_episode_delay_s": float(limit)}
    if settings.endpoint_env or settings.api_key_env:
        endpoint = _endpoint({"endpoint_env": settings.endpoint_env, "api_key_env": settings.api_key_env}, os.environ)
        model["codex_home"] = str(_environment_provider(session_dir, endpoint, settings.api_key_env))
    if settings.failover_routes:
        if not (settings.endpoint_env and settings.api_key_env):
            raise ConfigError("hosted_failover_routes_require:--endpoint-env,--api-key-env")
        model["route_failover"] = {"routes": list(settings.failover_routes),
                                   "failures": int(settings.route_failover_failures),
                                   "primary": settings.model_route or "primary",
                                   "start_route": int(settings.failover_start_route),
                                   "primary_probe_interval_s": float(settings.route_failover_probe_s)}
    config = config.with_overrides({
        "run": {"run_dir": str(session_dir / "policy"), "task": task, "gpu": int(settings.gpu), "benchmark": True,
                "max_actions": None, "wall_budget_s": None, "resume": False, "replay": False, "prompt": None},
        "features": {"grasp_memory_dir": str(session_dir / "memory")},
        **({"model": model} if model else {}),
        "backend": {"environment": "robocoliseum", "robot_model_id": _robot_model_id(config),
                    "root": str(Path(settings.native_root).resolve())},
    })
    config.validate_launch()
    guard = submission_guard(config, settings, own=Path(session_dir), host_guard=host_guard)
    record = {"embodiment": embodiment, "runtime": runtime, "task": task, "port": port,
              "keepalive_hold_s": config.robocoliseum.keepalive_hold_s,
              "embodiment_profile": config.robocoliseum.embodiment_profile,
              "native_robot_config": config.robocoliseum.native_robot_config,
              "model": {"name": config.model.name, "effort": config.model.effort,
                        "transport_recovery_max_episode_delay_s": config.model.transport_recovery.max_episode_delay_s,
                        **({"route_failover": {"routes": [entry.split(":")[0] for entry in settings.failover_routes],
                                               "start_route": int(settings.failover_start_route)}}
                           if settings.failover_routes else {})},
              "submission_guard": guard}
    if levers or lever_features:
        record["dex_levers"] = {**levers, **({"features": dict(lever_features)} if lever_features else {})}
    return config.to_dict(), record


MUJOCO_TIMEOUT_S_PER_ROW_RANGE = (.5, 10.)


def dex_lever_overrides(rc, settings, runtime):
    """robocoliseum overrides of the default-off dex levers for one runtime ({} while both are off)."""
    from auriga.core.config import ConfigError
    overrides = {}
    value = getattr(settings, "mujoco_timeout_s_per_row", None)
    if value is not None and runtime == "mujoco":
        low, high = MUJOCO_TIMEOUT_S_PER_ROW_RANGE
        if not low <= float(value) <= high:
            raise ConfigError(f"hosted_mujoco_timeout_s_per_row_out_of_range:{low:g}..{high:g}")
        if rc.get("default_timeout_policy") != "rows":
            raise ConfigError("hosted_mujoco_timeout_s_per_row_requires_default_timeout_policy_rows")
        overrides["timeout_s_per_row"] = float(value)
    if getattr(settings, "newton_first_stage", False) and runtime == "newton":
        if not rc.get("forward_segments"):
            raise ConfigError("hosted_newton_first_stage_requires_forward_segments")
        overrides["first_segment_only"] = True
    wuji = rc.get("embodiment_profile") == "g2_crsb_wuji"
    preset = getattr(settings, "wuji_hand_preset", None)
    if preset is not None and wuji:
        if preset not in WUJI_HAND_PRESETS:
            raise ConfigError("hosted_wuji_hand_preset_unknown:" + str(preset))
        overrides["hand_synergy_preset"] = preset
    if getattr(settings, "dex_guidance", False) and wuji:
        overrides["s2_cloth_guidance" if runtime == "libuipc" else "s2_handling_guidance"] = "v1"
    return overrides


WUJI_HAND_PRESETS = ("power", "pinch")


def dex_feature_overrides(rc, settings):
    """features overrides of the default-off dex levers ({} while --dex-persist is off or the robot is not Wuji)."""
    if getattr(settings, "dex_persist", False) and rc.get("embodiment_profile") == "g2_crsb_wuji":
        return {"persist_until_terminal": "v1"}
    return {}


# Profile keys that are deployment bindings (relative to the profiles file); the embodiment overlay sets them.
PROFILE_DEPLOYMENT_KEYS = ("host", "port", "ik_solver_config", "control_binding", "ik_sdk")


def profile_rc(path, embodiment):
    """The ``robocoliseum`` overlay of ``embodiment`` in a profiles file, without deployment bindings."""
    from auriga.core.config import ConfigError
    profiles = json.loads(Path(path).read_text()).get("profiles") or {}
    if embodiment not in profiles:
        raise ConfigError(f"hosted_profile_missing:{embodiment}")
    return {key: value for key, value in profiles[embodiment]["robocoliseum"].items()
            if key not in PROFILE_DEPLOYMENT_KEYS}


# Hold-only policy (profile keys beside ``robocoliseum``; never part of the rendered Auriga config).
HOLD_ONLY_KEY, HOLD_ROWS_KEY, HOLD_REASON_KEY = "hosted_hold_only", "hosted_hold_rows", "hosted_hold_reason"
HOLD_TASKS_KEY = "hosted_hold_tasks"
HOLD_ONLY_DEFAULT_ROWS = 100
HOLD_ONLY_MAX_ROWS = 600  # Newton wok_flip's whole episode (max_steps 600); the runner stops mid-chunk at its limit


def hold_only_profiles(path):
    """{embodiment: {"rows", "reason", "tasks"}} for every profile of ``path`` that sets ``hosted_hold_only: true``.

    Such a robot's sessions launch no Auriga episode: the agent answers every frame at once with a hold of the
    request's own measured joints (arms and effectors) repeated over ``hosted_hold_rows`` rows (int, 1..600, default
    100; one row is one simulator control step). It is this policy's choice not to act on that task: the reply uses
    only the request's public joint state, never hidden simulator or evaluator state. ``hosted_hold_reason`` is a
    free-text note for the session record. ``hosted_hold_tasks`` (optional list of request ``task_name`` strings)
    limits the policy to sessions whose first request names one of them (``tasks`` None: every session of the
    robot); a session of that robot with another task launches its episode as usual. None (no profiles file) means
    no robot is hold-only; an invalid value raises ConfigError (the agent refuses to start)."""
    from auriga.core.config import ConfigError
    if path is None:
        return {}
    profiles = json.loads(Path(path).read_text()).get("profiles") or {}
    found = {}
    for name, profile in profiles.items():
        value = profile.get(HOLD_ONLY_KEY, False) if isinstance(profile, dict) else False
        if value is False:
            continue
        if value is not True:
            raise ConfigError(f"hosted_hold_only_must_be_boolean:{name}")
        rows = profile.get(HOLD_ROWS_KEY, HOLD_ONLY_DEFAULT_ROWS)
        if type(rows) is not int or not 1 <= rows <= HOLD_ONLY_MAX_ROWS:
            raise ConfigError(f"hosted_hold_rows_out_of_range:{name}:1..{HOLD_ONLY_MAX_ROWS}")
        tasks = profile.get(HOLD_TASKS_KEY)
        if tasks is not None and (not isinstance(tasks, list) or not tasks
                                  or not all(isinstance(task, str) and task for task in tasks)):
            raise ConfigError(f"hosted_hold_tasks_must_be_a_list_of_task_names:{name}")
        reason = profile.get(HOLD_REASON_KEY)
        found[name] = {"rows": rows, "reason": reason if isinstance(reason, str) else None,
                       "tasks": sorted(set(tasks)) if tasks is not None else None}
    return found


def file_access_overrides(base, settings):
    """Config overrides that select the actor's file-access mode from the agent flags (render_config)."""
    from auriga.core.config import ConfigError
    if settings.host_file_guard and settings.allow_unsandboxed_actor:
        raise ConfigError("hosted_file_access_flags_exclusive:--host-file-guard,--allow-unsandboxed-actor")
    if base.robocoliseum.submission_allow_unsandboxed_actor and not settings.allow_unsandboxed_actor:
        # The local-estimation waiver never reaches a hosted episode by way of a config file alone.
        raise ConfigError("hosted_unsandboxed_waiver_requires_flag:--allow-unsandboxed-actor")
    compliant = bool(base.robocoliseum.submission_compliance)
    if settings.host_guard_paths and not settings.host_file_guard:
        raise ConfigError("hosted_host_guard_paths_require:--host-file-guard")
    if settings.host_file_guard:
        paths = list(base.robocoliseum.submission_host_guard_paths) + [str(path) for path in settings.host_guard_paths]
        return {"features": {"sandbox_enabled": False},
                "robocoliseum": {"submission_host_guard": True, "submission_host_guard_paths": paths,
                                 "submission_host_guard_runs_root": str(Path(settings.runs_root).resolve()),
                                 "submission_allow_unsandboxed_actor": False}}
    if settings.allow_unsandboxed_actor:
        return {"features": {"sandbox_enabled": False},
                "robocoliseum": {"submission_host_guard": False, "submission_host_guard_paths": [],
                                 "submission_host_guard_runs_root": None,
                                 "submission_allow_unsandboxed_actor": compliant}}
    return {}


def submission_guard(config, settings, *, own=None, host_guard=None):
    """The hosted submission profile of a rendered episode config; ConfigError/ValueError when it is not met.

    - ``robocoliseum.submission_compliance`` must be true: with it, the config layer rejects every option that
      puts checker requirements, step budgets or task-keyed evaluator notes into the model's context
      (``auriga/core/submission_compliance.py``).
    - the actor's host file access must be closed (``submission_host_guard.file_access_mode``): by the sandbox
      (``features.sandbox_enabled``), or by the host guard (``--host-file-guard``: run here against this agent's
      episode tree ``settings.repo_root`` and the episode directory ``own``; a refusal raises
      ``ValueError('submission_host_guard_refused:...')``; ``host_guard`` is a record to reuse instead).
      Unsandboxed without it, the actor's terminal runs with this host's file access, which includes the Genie
      checkout (``backend.root``: checker source, task folders) and the job state file.

    ``require_submission_compliance`` false and ``allow_unsandboxed_actor`` waive one check (development or local
    estimation only); the returned record names every waiver and the file-access mode."""
    from auriga.core.config import ConfigError
    from auriga.core.submission_host_guard import enforce, file_access_mode
    compliance = bool(config.robocoliseum.submission_compliance)
    sandbox = bool(config.features.sandbox_enabled)
    mode = file_access_mode(config) if compliance else ("sandbox" if sandbox else None)
    missing, waived = [], []
    if not compliance:
        (missing if settings.require_submission_compliance else waived).append("robocoliseum.submission_compliance")
    if mode is None or mode == "unsandboxed_waiver":
        (waived if settings.allow_unsandboxed_actor else missing).append("features.sandbox_enabled")
    if missing:
        raise ConfigError("hosted_submission_profile_requires:" + ",".join(missing))
    record = {"submission_compliance": compliance, "sandbox_enabled": sandbox, "file_access": mode or "unsandboxed",
              "waived": waived}
    if mode == "host_guard":
        record["host_guard"] = host_guard if host_guard is not None else enforce(
            config, harness_root=settings.repo_root, own_paths=[own] if own is not None else ())
    return record


def source_record(repo_root):
    """The source revision the episodes run (AGENTS.md: record the exact revision executed).

    A ``scripts/rc2_submission_tree.py`` export: its recorded revision and the sha256 of its SUBMISSION_TREE.json
    (which lists every file's sha256). A git checkout: HEAD and, when the tree differs from it, the sha256 of
    ``git diff HEAD`` and the untracked file names. Otherwise unknown."""
    import hashlib
    root = Path(repo_root)
    tree = root / "SUBMISSION_TREE.json"
    if tree.is_file():
        data = tree.read_bytes()
        try:
            revision = json.loads(data).get("source_revision")
        except ValueError:
            revision = None
        return {"kind": "submission_export", "source_revision": revision,
                "tree_record_sha256": hashlib.sha256(data).hexdigest()}
    try:
        def git(*args):
            return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True,
                                  timeout=60).stdout
        head = git("rev-parse", "HEAD").decode().strip()
        diff = git("diff", "HEAD", "--binary")
        untracked = git("ls-files", "--others", "--exclude-standard").decode().split()
    except (OSError, subprocess.SubprocessError):
        return {"kind": "unknown", "root": str(root)}
    record = {"kind": "git", "source_revision": head, "dirty": bool(diff or untracked)}
    if diff:
        record["diff_sha256"] = hashlib.sha256(diff).hexdigest()
    if untracked:
        record["untracked"] = sorted(untracked)[:50]
    return record


def check_control_files(config_dict, native_root):
    """Every control input the backend will load exists (the same resolver the backend uses)."""
    from auriga.core.config import Config
    from auriga.robot.backends.robocoliseum.embodiments import control_files
    rc = Config.from_dict(config_dict).robocoliseum
    missing = [name for name, path in control_files(rc, native_root).items()
               if path is not None and not Path(path).is_file()]
    if missing:
        raise ValueError("hosted_control_files_missing:" + ",".join(sorted(missing)))


class EpisodeProcess:
    """The episode's gateway process (its own process group) and its loopback link."""

    def __init__(self, settings, session_dir, config_dict, port):
        self.settings, self.session_dir, self.port = settings, Path(session_dir), port
        self.config_file = self.session_dir / "policy-config.json"
        self.config_file.write_text(json.dumps(config_dict, indent=2) + "\n")
        self.process = None
        self.link = None
        self.log = None

    def command(self):
        template = self.settings.episode_command or (
            self.settings.python, "-u", "-m", "auriga.apps.gateway", "--config", "{config_file}")
        values = {"config_file": str(self.config_file), "port": str(self.port), "run_dir": str(self.session_dir)}
        return [str(part).format_map(values) for part in template]

    def start(self, deadline, spawn_lock=None):
        """``spawn_lock`` (HostedBackend.spawn_lock) is held around the spawn: a replay export opens the sealed
        collector socket under the same lock, and only while no episode process is alive."""
        import contextlib
        environ = {key: value for key, value in os.environ.items() if key not in TUNNEL_SECRETS}
        environ["CUDA_VISIBLE_DEVICES"] = str(self.settings.gpu)
        self.log = (self.session_dir / "policy-process.log").open("wb")
        with spawn_lock if spawn_lock is not None else contextlib.nullcontext():
            self.process = subprocess.Popen(self.command(), cwd=str(self.settings.repo_root), env=environ,
                                            stdin=subprocess.DEVNULL, stdout=self.log, stderr=subprocess.STDOUT,
                                            start_new_session=True)
        while True:
            if self.process.poll() is not None:
                raise RuntimeError("hosted_episode_exited_before_listening")
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=.5):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("hosted_episode_startup_timeout") from None
                time.sleep(.1)
        from websockets.sync.client import connect
        self.link = connect(f"ws://127.0.0.1:{self.port}/", compression=None, max_size=None, ping_interval=None,
                            open_timeout=max(1., min(10., deadline - time.monotonic())))

    def close_link(self):
        link, self.link = self.link, None
        if link is not None:
            try:
                link.close()
            except Exception:  # noqa: BLE001  (a dead peer must not stop finalization)
                pass

    def group_alive(self):
        """Whether any process of this episode's own process group is still alive."""
        process = self.process
        if process is None:
            return False
        process.poll()  # reap the parent before probing its group
        try:
            os.killpg(process.pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def kill(self):
        """Last resort at agent exit: SIGKILL this episode's own process group (never a computed PID list)."""
        if not self.group_alive():
            return False
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return False
        return True

    def stop(self, grace_s):
        """Close the link, let the process exit by itself within ``grace_s``, then end its group."""
        self.close_link()
        record = {"started": self.process is not None, "forced": False}
        process = self.process
        if process is not None:
            group_alive = self.group_alive

            def wait_group(seconds):
                end = time.monotonic() + seconds
                while group_alive() and time.monotonic() < end:
                    time.sleep(.1)
                return not group_alive()

            if not wait_group(max(0., grace_s)):
                # Same escalation as the local runner's _stop: the group, never a computed PID list.
                record["forced"] = True
                for sig, seconds in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
                    try:
                        os.killpg(process.pid, sig)
                    except ProcessLookupError:
                        break
                    if wait_group(seconds):
                        break
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            record.update(pid=process.pid, exit_code=process.poll(), group_exited=not group_alive())
        if self.log is not None:
            self.log.close()
        return record
