"""``route_inference.py`` factory adapter (``"factory": "auriga.apps.robocoliseum_hosted.route_adapter:create_handler"``).

For operators who manage routes with the official ``challenge-route-inference`` manager.
Each ``models`` entry is one route (``"routes": 1``) with its own GPU and port, and must set
``"validator": "bytes"`` (the bundled ``corobot`` validator rejects the agent2act and
terminal-only replies this backend may send) and a ``warmup_payload`` holding one real
request of a served robot: the manager's probe (session ``__route_probe__``) routes and
renders that robot's configuration and starts nothing. The settings are the entry's
``auriga_hosted`` object, with the field names of :class:`.episode.Settings`.

Caveat (see :mod:`.agent`): the manager's Relay takes one lock across a frame and in its
session-close hook, which runs on the tunnel event loop; the launcher
``scripts/robocoliseum_hosted.sh`` uses :mod:`.agent` instead.
"""
from __future__ import annotations

from dataclasses import fields
from pathlib import Path

from .episode import Settings
from .session import HostedBackend

_PATHS = ("base_config", "profiles", "native_root", "runs_root", "repo_root")


def settings_from(values):
    known = {item.name for item in fields(Settings)}
    unknown = set(values) - known
    if unknown:
        raise ValueError("hosted_settings_unknown:" + ",".join(sorted(unknown)))
    values = dict(values)
    for key in _PATHS:
        if key in values:
            values[key] = Path(values[key]).expanduser()
    for key in ("enabled", "episode_command", "host_guard_paths"):
        if values.get(key) is not None:
            values[key] = tuple(values[key])
    return Settings(**values)


def create_handler(target):
    """A HostedBackend for one route; the submission-guard waivers are refused (the manager dials the platform)."""
    settings = settings_from(target.get("auriga_hosted") or {})
    if not settings.require_submission_compliance or settings.allow_unsandboxed_actor:
        raise ValueError("hosted_waivers_refused_for_a_platform_job:route_inference")
    return HostedBackend(settings)
