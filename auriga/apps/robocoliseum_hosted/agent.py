"""One hosted agent process: the official tunnel client in front of :class:`.session.HostedBackend`.

The transport is the official ``challenge-route-inference/scripts/tunnel_client.py``
(framing, warmup -> ready, queued, session_open/close, drain, 15 s unsolicited pong,
no client ping, reconnect with the same agent id for up to 180 s without progress, 401/
403/404 refusal) and ``agent_identity.py`` (agent id persisted per job and slot). They are
imported from the directory given on the command line and are not copied into Auriga;
their sha256 is recorded in the agent record.

Why not ``route_inference.py worker`` with a ``factory`` adapter: its ``Relay`` holds one
lock across a whole frame and also takes it in ``on_session_close``, which the tunnel
client calls on its event loop. A ``session_close`` during a long answer would stall the
loop (and its keepalive pong) for that answer's duration. The adapter in
:mod:`.route_adapter` still works with it for operators who prefer that manager.

Exit codes follow ``tunnel.sh``: 0 drain, 1 failure, 2 dial refused, 130 interrupted; and 3
(``route_health.PAUSE_EXIT_CODE``, ``--pause-on-route-down``): the episodes' model route has been down longer than
``--route-down-pause-s``, so the agent disconnected on purpose and the job pauses (the platform keeps its cases
queued while no agent is connected; the case in flight loses one retry). Restart the agent once the route answers.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import logging
import os
from pathlib import Path
import stat
import sys
import threading

from .route_health import PAUSE_EXIT_CODE
from .session import HostedBackend, utc_now

LOG = logging.getLogger("auriga.robocoliseum_hosted")
OFFICIAL_MODULES = ("tunnel_client", "agent_identity", "common")


def load_official(directory):
    """Import the official tunnel modules from ``directory`` (their own sibling imports included)."""
    directory = Path(directory).resolve()
    if not (directory / "tunnel_client.py").is_file():
        raise ValueError("official_tunnel_client_missing:" + str(directory))
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    modules = {name: importlib.import_module(name) for name in OFFICIAL_MODULES}
    digests = {name + ".py": hashlib.sha256((directory / (name + ".py")).read_bytes()).hexdigest()
               for name in OFFICIAL_MODULES}
    return modules, digests


# The official tunnel_client.py uses the websockets 15 asyncio API (``additional_headers``, ``ws.request``).
WEBSOCKETS_MAJOR = 15


def check_websockets():
    """websockets is not an Auriga core dependency (pyproject extra ``hosted``); refuse an incompatible one."""
    try:
        import websockets
    except ImportError:
        raise ValueError("hosted_requires_websockets>=15,<16 (pip install 'auriga[hosted]')") from None
    version = getattr(websockets, "__version__", "0")
    try:
        major = int(str(version).split(".")[0])
    except ValueError:
        major = 0
    if major != WEBSOCKETS_MAJOR:
        raise ValueError(f"hosted_requires_websockets>=15,<16 (found {version})")
    return version


def check_state_file(path):
    """The job state file holds the tunnel credential: a regular file readable by its owner only."""
    path = Path(path)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("state_file_not_a_regular_file")
    if info.st_mode & 0o077:
        raise ValueError(f"state_file_must_be_mode_0600 (is {stat.S_IMODE(info.st_mode):04o})")


def write_record(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1, default=str) + "\n")
    os.replace(tmp, path)


def waivers(settings):
    """The submission-guard waivers ``settings`` carry (``--allow-noncompliant-config``,
    ``--allow-unsandboxed-actor``)."""
    return [name for name, on in (("--allow-noncompliant-config", not settings.require_submission_compliance),
                                  ("--allow-unsandboxed-actor", settings.allow_unsandboxed_actor)) if on]


def loopback(url):
    from urllib.parse import urlsplit
    return (urlsplit(url).hostname or "") in ("127.0.0.1", "::1", "localhost")


def read_api_key_file(path, settings):
    """``--api-key-file``: the model key from a file of mode 0600 (no shell or launcher environment holds it)."""
    if not settings.api_key_env:
        raise ValueError("api_key_file_requires_api_key_env")
    check_state_file(path)
    value = Path(path).read_text().strip()
    if not value:
        raise ValueError("api_key_file_empty")
    os.environ[settings.api_key_env] = value  # this (non-dumpable) process passes it to its episodes only


class SealedFiles:
    """--host-file-guard: files this agent has read and that no actor may (the job state file, the key file) are
    mode 0 while it runs and get their mode back at exit. An agent killed with SIGKILL leaves them at mode 0; the
    owner restores the job files with ``chmod 600`` (the replay socket directory, also left at mode 0, is reopened by
    the next agent itself: replay.socket_directory)."""

    def __init__(self):
        self.modes = {}

    def seal(self, path):
        path = Path(path).resolve()
        if path not in self.modes:
            self.modes[path] = stat.S_IMODE(path.stat().st_mode)
            os.chmod(path, 0)
        return str(path)

    def restore(self):
        for path, mode in self.modes.items():
            try:
                os.chmod(path, mode)
            except OSError:
                LOG.error("cannot restore the mode of %s", path)


def read_failover_key_files(files):
    """--failover-route ...:KEY_FILE: each alternate route's key from its own file of mode 0600 into this
    (non-dumpable) process's environment under that route's API_KEY_ENV, like --api-key-file."""
    for key_env, path in files:
        check_state_file(path)
        value = Path(path).read_text().strip()
        if not value:
            raise ValueError("failover_key_file_empty:" + key_env)
        os.environ[key_env] = value


def run(settings, *, official_dir, state_file, gateway_url=None, state_dir=None, api_base=None, backend=None,
        api_key_file=None, failover_key_files=()):
    """Dial, serve until drain, finalize; returns the exit code. ``backend`` is a test hook.

    Waivers (``waivers``) are refused unless the tunnel endpoint is a loopback address (the offline mock gateway):
    a platform job never runs a non-compliant or unsandboxed-waiver episode. With ``--host-file-guard`` this
    process becomes non-dumpable before it reads any credential, and the state and key files are closed
    (``SealedFiles``) before the first host-guard scan."""
    from dataclasses import replace
    from auriga.core.credential_environment import protect_process
    check_state_file(state_file)
    protected = protect_process() if settings.host_file_guard else None
    if settings.host_file_guard and not protected:
        raise ValueError("host_file_guard_requires_a_non_dumpable_agent_process")
    websockets_version = check_websockets()
    official, digests = load_official(official_dir)
    common, tunnel, identity = official["common"], official["tunnel_client"], official["agent_identity"]
    state = common.read_state(state_file)
    token = state.get("JOB_TOKEN") or state.get("CHALLENGE_TOKEN")
    job_uuid = state.get("JOB_UUID")
    gateway = common.checked_url(gateway_url or state.get("TUNNEL_ENDPOINT", ""), ("ws", "wss"))
    if not token or not job_uuid:
        raise ValueError("state_file_requires_JOB_UUID_and_JOB_TOKEN_or_CHALLENGE_TOKEN")
    if waivers(settings) and not loopback(gateway):
        raise ValueError("hosted_waivers_refused_for_a_platform_job:" + ",".join(waivers(settings)))
    if api_key_file:
        read_api_key_file(api_key_file, settings)
    if failover_key_files:
        read_failover_key_files(failover_key_files)
    replay_dir = None
    if settings.replay_export:
        from .replay import socket_directory
        replay_dir = socket_directory(settings.replay_export)  # validates the URL; a unix socket's directory
    sealed = SealedFiles()
    if settings.host_file_guard:
        paths = ([sealed.seal(state_file)] + ([sealed.seal(api_key_file)] if api_key_file else [])
                 + [sealed.seal(path) for _, path in failover_key_files])
        settings = replace(settings, host_guard_paths=tuple(settings.host_guard_paths) + tuple(paths))
        if replay_dir is not None:
            # The collector socket's directory is closed like the job files: an export opens it only for its
            # connect, while no episode process is alive (replay.Exporter, HostedBackend.spawn_lock). It is a host
            # guard path as well, so every launch's guard record proves the collector unreachable.
            seal_dir = sealed.seal(replay_dir)
            settings = replace(settings, replay_seal_dir=seal_dir,
                               host_guard_paths=tuple(settings.host_guard_paths) + (seal_dir,))
        if backend is not None:
            backend.settings = settings
            if backend.replay is not None and settings.replay_seal_dir:
                backend.replay.seal_dir = Path(settings.replay_seal_dir)
    try:
        return _serve(settings, official, digests, websockets_version, state, token, job_uuid, gateway,
                      state_dir=state_dir, api_base=api_base, backend=backend, protected=protected,
                      sealed=[str(path) for path in sealed.modes])
    finally:
        sealed.restore()


def _serve(settings, official, digests, websockets_version, state, token, job_uuid, gateway, *, state_dir,
           api_base, backend, protected, sealed):
    common, tunnel, identity = official["common"], official["tunnel_client"], official["agent_identity"]
    if api_base:
        # Optional read-only platform check (challenge-route-inference start does the same).
        job = common.get_job(common.checked_url(api_base, ("http", "https")),
                             state.get("CHALLENGE_TOKEN") or token, state["JOB_ID"], state.get("JOB_SEASON"))
        if job["uuid"] != job_uuid:
            raise ValueError("JOB_ID/JOB_UUID do not match the platform")
        common.active_job(job)
    directory = Path(settings.runs_root) / settings.slot
    directory.mkdir(parents=True, exist_ok=True)
    record_path = directory / "agent.json"
    backend = backend if backend is not None else HostedBackend(settings)
    backend.job_uuid = job_uuid
    checked = backend.check()  # every served robot renders before the platform sees this agent
    agent_id = identity.load_or_create_agent_id(job_uuid, settings.slot,
                                                Path(state_dir).expanduser() if state_dir else None)
    record = {"version": 2, "slot": settings.slot, "agent_id": agent_id, "job_uuid": job_uuid, "pid": os.getpid(),
              "gpu": settings.gpu, "port": settings.port, "model_route": settings.model_route, "base_config": str(settings.base_config),
              "repo_root": str(settings.repo_root), "source": getattr(backend, "source", None),
              "official_sources": digests, "websockets": websockets_version, "embodiments": sorted(checked),
              "submission_guard": {name: item.get("submission_guard") for name, item in checked.items()},
              "hold_only": getattr(backend, "hold_only", None) or {},
              **({"first_stage": list(backend.first_stage)} if getattr(backend, "first_stage", None) else {}),
              **({"mujoco_timeout_s_per_row": settings.mujoco_timeout_s_per_row}
                 if getattr(settings, "mujoco_timeout_s_per_row", None) is not None else {}),
              **({"wuji_hand_preset": settings.wuji_hand_preset}
                 if getattr(settings, "wuji_hand_preset", None) is not None else {}),
              **({"dex_guidance": True} if getattr(settings, "dex_guidance", False) else {}),
              **({"dex_persist": True} if getattr(settings, "dex_persist", False) else {}),
              "waivers": waivers(settings), "non_dumpable": protected, "sealed_files": sealed,
              "replay_export": ({"target": backend.replay.kind, "sealed": bool(settings.replay_seal_dir),
                                 "thumbnails": settings.replay_thumbnails} if getattr(backend, "replay", None)
                                else None),
              "phase": "DIALING", "started_at": utc_now()}
    record_lock = threading.Lock()

    def save():
        with record_lock:
            health = getattr(backend, "route_health", None)
            record["route_health"] = health.record() if health is not None else getattr(backend, "route_probe", None)
            summary = getattr(backend, "frame_delay_summary", None)
            if summary is not None:
                record["frame_delay"] = summary()
            write_record(record_path, record)

    def update(**fields):
        # Session finalizers (other threads) save this record too: never change it outside the lock.
        with record_lock:
            record.update(fields)

    save()
    if hasattr(backend, "start_route_monitor"):
        backend.on_route_update = save
        backend.start_route_monitor()
        save()
    backend.on_frame_delay_update = save
    client = tunnel.TunnelClient(gateway, token, job_uuid, backend, agent_id=agent_id,
                                 on_session_close=backend.on_session_close)
    backend.tunnel = client
    code = 1
    try:
        if asyncio.run(_run_until_drain_or_pause(client, getattr(backend, "pause_requested", None))) == "paused":
            LOG.error("MODEL_ROUTE_DOWN: agent paused (exit %d); restart it once the model route answers",
                      PAUSE_EXIT_CODE)
            update(phase="PAUSED_ROUTE_DOWN")
            code = PAUSE_EXIT_CODE
        else:
            update(phase="DRAINED")
            code = 0
    except KeyboardInterrupt:
        update(phase="STOPPED")
        code = 130
    except tunnel.TunnelRejected:
        LOG.error("gateway refused the dial (token, job state or ownership); not retrying")
        update(phase="REJECTED")
        code = 2
    except Exception as error:  # noqa: BLE001
        LOG.exception("agent failed")
        update(phase="FAILED", error=type(error).__name__)
    finally:
        # Finalizers are bounded (Settings.shutdown_wait_s); an episode group still alive after that is killed,
        # since it runs in its own session and would outlive this process.
        finished = backend.close(timeout_s=settings.shutdown_wait_s())
        killed = backend.kill_remaining()
        update(finished_at=utc_now(), exit_code=code, state_history=[s.value for s in client.state_history],
               finalizers_finished=finished, killed_episode_groups=killed)
        save()
    return code


async def _run_until_drain_or_pause(client, pause, poll_s=1.):
    """``client.run()`` until it returns (drain) or raises; ``pause`` (a threading.Event) set meanwhile cancels it,
    which closes the tunnel WebSocket, and returns "paused"."""
    task = asyncio.ensure_future(client.run())
    while not task.done():
        if pause is not None and pause.is_set():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            return "paused"
        await asyncio.wait({task}, timeout=poll_s)
    return await task
