"""Credential variables kept away from an unsandboxed actor (``robocoliseum.submission_host_guard``).

An unsandboxed actor runs as this user, so it can read ``/proc/<pid>/environ`` of every process of this user that
is dumpable, and every child inherits its parent's environment. Under the host guard the episode process therefore

- moves every variable whose name looks like a credential (``submission_host_guard.CREDENTIAL_NAME``) out of
  ``os.environ`` into this module (:func:`seal`), so no child process (Codex app-server, program jobs, encoders)
  inherits it; the model relay reads it through :func:`get`;
- makes itself non-dumpable (:func:`protect_process`, ``prctl(PR_SET_DUMPABLE, 0)``): its ``/proc/<pid>/environ``,
  which still holds the values it was started with, and its memory are then closed to other processes of this
  user. The hosted agent process does the same before it starts any episode.

Without the host guard nothing here is called and :func:`get` is ``os.environ.get``.
"""
from __future__ import annotations

import ctypes
import os

PR_SET_DUMPABLE, PR_GET_DUMPABLE = 4, 3
_SEALED: dict[str, str] = {}


def _prctl(option, value=0):
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(option, value, 0, 0, 0)
    except (OSError, AttributeError):
        return -1


def dumpable():
    """Whether other processes of this user may read this process's environment and memory (Linux)."""
    return _prctl(PR_GET_DUMPABLE) != 0


def protect_process():
    """Make this process non-dumpable; True when it is (an execve of a regular binary resets it in the child)."""
    _prctl(PR_SET_DUMPABLE, 0)
    return not dumpable()


def seal():
    """Move credential-like variables out of ``os.environ`` and protect this process; returns the sealed names."""
    from .submission_host_guard import CREDENTIAL_NAME
    for name in [name for name in os.environ if CREDENTIAL_NAME.search(name)]:
        _SEALED[name] = os.environ.pop(name)
    protect_process()
    return sorted(_SEALED)


def get(name, default=None):
    """The variable ``name`` from the environment or, after :func:`seal`, from the sealed set."""
    value = os.environ.get(name)
    return value if value is not None else _SEALED.get(name, default)


def environment():
    """A copy of the environment including the sealed variables (for a child that must receive them)."""
    return {**os.environ, **_SEALED}
