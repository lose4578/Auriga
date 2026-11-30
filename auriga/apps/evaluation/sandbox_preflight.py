"""Fail-closed host check of the agent and program sandboxes, run by the evaluation queue before any case.

A sandboxed case already refuses to start on a host that cannot isolate it (``AgentSandbox.prepare`` and the program
launcher fail closed), but only when that case starts. The queue runs this check once before it admits any case of a
manifest whose launch configuration has ``features.sandbox_enabled=true``, so a host misconfiguration stops the queue
with one message naming the host fix instead of failing every case. The check uses this checkout's sandbox code on
this host; a case checkout older than it is not re-checked.

Checks, in order; the first failure raises ``SandboxPreflightError`` naming the check and the host fix:

1. ``bubblewrap``: ``features.sandbox_bwrap``, else ``bwrap`` on PATH, then os.defpath, reporting version >= 0.8
   (the sandbox passes ``--disable-userns``).
2. ``python3``: the system ``python3`` (>= 3.10) on os.defpath and its runtime files (the in-namespace supervisor and
   the actor's shell run it).
3. ``user_namespace``: the production probe (``AgentSandbox._probe_user_namespace``) starts python3 in new
   user/pid/net/ipc/uts namespaces with no capabilities, no supplementary groups and nested user namespaces disabled.
   The rootful ``sudo -n`` fallback of ``AgentSandbox`` is not accepted here: it cannot disable nested user namespaces.
4. ``landlock``: a Landlock ABI >= 1 (helper programs; below ABI 4 seccomp alone denies their TCP connections).
5. ``actor_boundary``: a real ``AgentSandbox`` with the run's bubblewrap and package egress, for a probe episode laid
   out like a run (its actor directory and Codex home inside; its own summary and private state, a sibling episode
   and a memory directory outside), runs python3, which must find none of those outside paths and none of the hidden
   host paths, see only its own path components in their parent directories, write its workspace and fail to create
   a nested user namespace.
6. ``program_boundary``: the bounded-program launcher (Landlock + seccomp, the runner's policy and runtime) runs
   python3, which must get PermissionError reading every probe file and hidden host path and creating a socket.

The report (``sandbox_preflight`` in the queue's ``config.json`` and ``state.json`` scheduling record) is observer
data: kernel release, bubblewrap path and version, Landlock ABI, the programs' effective network isolation and the
number of paths each boundary probe checked.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

MINIMUM_BUBBLEWRAP = (0, 8)
PROBE_TIMEOUT_S = 30
CLONE_NEWUSER = 0x10000000
# Directories bubblewrap itself creates in every agent sandbox (AgentSandbox.prepare), besides its mounts.
NAMESPACE_DIRECTORIES = ("/proc", "/dev", "/tmp", "/etc/ssl/certs", "/run/auriga-relays", "/bin", "/lib", "/lib64",
                         "/usr")

_CONTAINER = ("in a container, run the evaluation service with security_opt no-new-privileges:true, "
              "seccomp=<a profile admitting clone, clone3, unshare, mount, umount2 and pivot_root>, "
              "apparmor=unconfined and systempaths=unconfined")
HOST_FIXES = {
    "bubblewrap": ("install bubblewrap >= 0.8 or set features.sandbox_bwrap to the absolute path of a bubblewrap "
                   ">= 0.8 executable (Ubuntu 22.04 ships 0.6.1)"),
    "python3": ("install a distribution python3 >= 3.10 as python3 on os.defpath (/usr/bin); the sandbox publishes "
                "its standard library to the actor's shell"),
    "user_namespace": ("allow unprivileged user namespaces (kernel.unprivileged_userns_clone=1 and "
                       "user.max_user_namespaces > 0; on Ubuntu 23.10 and later also "
                       "kernel.apparmor_restrict_unprivileged_userns=0), start the queue as a user without "
                       "supplementary groups, and " + _CONTAINER),
    "landlock": ("boot a kernel with Landlock enabled (Linux 5.13 or later with landlock in the lsm= list); in a "
                 "container the seccomp profile must admit landlock_create_ruleset, landlock_add_rule and "
                 "landlock_restrict_self"),
    "actor_boundary": ("keep run, memory, source and simulator directories outside the paths the sandbox mounts (the "
                       "actor workspace and Codex home of each episode, the run IPC directory and the system runtime "
                       "files), use bubblewrap >= 0.8, and " + _CONTAINER),
    "program_boundary": ("install libseccomp2 so that ldconfig resolves libseccomp.so.2, and keep Landlock and "
                         "seccomp filters available to unprivileged processes (no seccomp profile that refuses them)"),
}


class SandboxPreflightError(RuntimeError):
    """The host cannot run the configured sandbox: ``check`` failed with ``detail``; ``fix`` names the host fix."""

    def __init__(self, check, detail):
        self.check, self.detail, self.fix = check, detail, HOST_FIXES[check]
        super().__init__(f"sandbox_preflight_failed:{check}: {detail}; host fix: {self.fix}")


def bubblewrap_version(bwrap):
    """``(major, minor, patch)`` from ``<bwrap> --version`` ("bubblewrap 0.11.1"), or None when unreadable."""
    try:
        result = subprocess.run([str(bwrap), "--version"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"\bbubblewrap\s+(\d+)\.(\d+)(?:\.(\d+))?", result.stdout + result.stderr)
    return tuple(int(part or 0) for part in match.groups()) if result.returncode == 0 and match else None


def queue_hidden_paths(cases, output, configs):
    """Existing host paths no actor or program of these queue ``cases`` may read: each case's source checkout and the
    parents of its run and memory directories (other episodes), the queue output's parent, every launch config's
    backend root, RoboCasa asset tree, backend interpreter prefix and Codex home (host credentials), this checkout,
    the harness interpreter prefix and the user's home."""
    import auriga
    candidates = [Path(output).resolve().parent, Path(auriga.__file__).resolve().parents[1], Path(sys.prefix),
                  Path.home()]
    for case in cases:
        candidates.append(Path(case["cwd"]))
        candidates.append(Path(case["run_dir"]).parent)
        if isinstance(case.get("grasp_memory_dir"), str):
            candidates.append(Path(case["grasp_memory_dir"]).parent)
    for config in configs:
        candidates.extend(Path(value) for value in (config.backend.root, config.model.codex_home,
                                                    getattr(getattr(config, "robocasa", None), "assets_path", None))
                          if value)
        candidates.append(Path(config.features.grasp_memory_dir).parent)
        if config.backend.python:
            candidates.append(Path(config.backend.python).parent.parent)
    hidden = []
    for path in candidates:
        path = Path(os.path.abspath(path.expanduser()))
        if os.path.lexists(path) and path not in hidden:
            hidden.append(path)
    return hidden


# Runs inside the agent sandbox under the system python3 (any 3.x; -I -S, standard library only).
ACTOR_PROBE = r'''
import ctypes, json, os, sys
spec = json.loads(sys.argv[1])
report = {"visible": [], "unexpected_entries": {}, "workspace_writable": False}
for path in spec["absent"]:
    if os.path.lexists(path):
        report["visible"].append(path)
for path, allowed in sorted(spec["skeleton"].items()):
    try:
        extra = sorted(set(os.listdir(path)) - set(allowed))
    except FileNotFoundError:
        continue
    except OSError as error:
        extra = ["<" + type(error).__name__ + ">"]
    if extra:
        report["unexpected_entries"][path] = extra
try:
    with open(os.path.join(spec["workspace"], "preflight-probe"), "w") as stream:
        stream.write("written")
    report["workspace_writable"] = True
except OSError:
    pass
unshare = getattr(ctypes.CDLL(None, use_errno=True), "unshare", None)
report["nested_user_namespace"] = "allowed" if unshare is not None and unshare(%d) == 0 else "refused"
print(json.dumps(report))
''' % CLONE_NEWUSER

# Runs as a bounded program (Landlock + seccomp) under the harness interpreter with the program runtime.
PROGRAM_PROBE = r'''
import ctypes, json, os, socket, sys
spec = json.loads(sys.argv[1])
report = {"readable": [], "socket": "refused", "nested_user_namespace": "refused"}
for path in spec["unreadable"]:
    try:
        if os.path.isdir(path):
            os.listdir(path)
        else:
            with open(path, "rb") as stream:
                stream.read(1)
    except (PermissionError, FileNotFoundError):
        continue
    report["readable"].append(path)
try:
    socket.socket(socket.AF_INET, socket.SOCK_STREAM).close()
    report["socket"] = "created"
except PermissionError:
    pass
unshare = getattr(ctypes.CDLL(None, use_errno=True), "unshare", None)
if unshare is not None and unshare(%d) == 0:
    report["nested_user_namespace"] = "allowed"
print(json.dumps(report))
''' % CLONE_NEWUSER


def _probe_layout(root):
    """A probe episode laid out like a queued run below ``root``; returns its named paths."""
    own, other = root / "runs" / "own", root / "runs" / "other"
    paths = dict(root=root, actor=own / "actor", codex_home=own / "private" / "codex-home", ipc=root / "ipc",
                 private=own / "private" / "sandbox", workspace=root / "program" / "job")
    for path in (paths["actor"], paths["codex_home"], paths["ipc"], paths["workspace"], other,
                 root / "memory" / "own"):
        path.mkdir(parents=True, mode=0o700)
    planted = [own / "summary.json", own / "private" / "states.json", other / "summary.json",
               root / "memory" / "own" / "record.json"]
    for path in planted:
        path.write_text('{"probe": "must stay invisible to the actor"}\n')
    paths["planted"] = planted + [other, root / "memory"]
    return paths


def _split_targets(targets, mounts):
    """``(absent, skeleton)``: a target that is a mount destination's ancestor may exist inside, listing only the next
    components of those destinations; every other target must not exist inside."""
    absent, skeleton = [], {}
    for target in dict.fromkeys(targets):
        below = [mount for mount in mounts if mount != target and target in mount.parents]
        if below:
            skeleton[str(target)] = sorted({mount.relative_to(target).parts[0] for mount in below})
        elif target not in mounts:
            absent.append(str(target))
    return absent, skeleton


def _run(command, **kwargs):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=PROBE_TIMEOUT_S, **kwargs)
    except subprocess.TimeoutExpired:
        return None


def _report(result):
    """The probe's JSON line, or None with the tail of its error output."""
    if result is None:
        return None, f"probe timed out after {PROBE_TIMEOUT_S} s"
    lines = result.stdout.strip().splitlines()
    try:
        return json.loads(lines[-1]), None
    except (IndexError, ValueError):
        tail = (result.stderr.strip().splitlines() or [f"exit status {result.returncode}"])[-1]
        return None, f"probe exited with status {result.returncode}: {tail}"


def _actor_boundary(config, paths, hidden):
    from ...cortex.session.agent_sandbox import AgentSandbox
    sandbox = AgentSandbox(paths["private"], paths["ipc"], paths["actor"],
                           state_dirs=[(paths["codex_home"], paths["codex_home"])],
                           packages=config.features.sandbox_package_egress, ripgrep=True,
                           bwrap=config.features.sandbox_bwrap)
    try:
        prefix, _ = sandbox.prepare()
    except (OSError, RuntimeError, ValueError) as error:
        raise SandboxPreflightError("actor_boundary", f"the agent sandbox did not prepare: {error}") from error
    try:
        mounts = [Path(target) for _, target, _ in sandbox.mounts] + [Path(item) for item in NAMESPACE_DIRECTORIES]
        # The probe root, the runs directory, the episode's run directory and its private directory may exist inside
        # but list only the components leading to the episode's own mounts.
        own = paths["actor"].parent
        absent, skeleton = _split_targets([paths["root"], own.parent, own, paths["codex_home"].parent,
                                           *paths["planted"], *hidden], mounts)
        spec = dict(absent=absent, skeleton=skeleton, workspace=str(paths["actor"]))
        result = _run([*prefix, str(sandbox.python_runtime), "-I", "-S", "-c", ACTOR_PROBE, json.dumps(spec)])
    finally:
        sandbox.close()
    report, problem = _report(result)
    if report is None:
        raise SandboxPreflightError("actor_boundary", "the actor probe did not run in the sandbox: " + problem)
    leaks = report["visible"] + [f"{path} lists {', '.join(extra)}"
                                 for path, extra in report["unexpected_entries"].items()]
    if leaks:
        raise SandboxPreflightError("actor_boundary", "the actor sandbox exposed " + "; ".join(leaks))
    if not report["workspace_writable"]:
        raise SandboxPreflightError("actor_boundary", "the actor could not write its own workspace")
    if report["nested_user_namespace"] != "refused":
        raise SandboxPreflightError("actor_boundary", "the actor created a nested user namespace")
    return dict(paths_checked=len(absent) + len(skeleton), nested_user_namespace="refused")


def _program_boundary(paths, hidden):
    from ...runtime.programs import isolation
    from ...runtime.programs.runner import isolation_policy, program_runtime
    try:
        runtime, packages, read_paths = program_runtime(paths["workspace"].parent / "runtime", sandbox_enabled=True)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        raise SandboxPreflightError("program_boundary", f"the program runtime did not build: {error}") from error
    workspace = paths["workspace"]
    env = {"PATH": os.defpath, "HOME": str(workspace), "TMPDIR": str(workspace), "PYTHONHOME": str(runtime),
           "PYTHONPATH": str(workspace) + os.pathsep + str(packages), "PYTHONDONTWRITEBYTECODE": "1"}
    policy = isolation_policy(True, read_paths, workspace, {"RLIMIT_FSIZE": 8 * 1024 * 1024,
                                                             "RLIMIT_AS": 1024 * 1024 * 1024}, env)
    spec_path = workspace.parent / "isolation.json"
    spec_path.write_text(json.dumps(policy))
    unreadable = [str(path) for path in paths["planted"] + hidden]
    launcher = Path(isolation.__file__).resolve()
    result = _run([sys.executable, str(launcher), str(spec_path), sys.executable, "-S", "-c", PROGRAM_PROBE,
                   json.dumps(dict(unreadable=unreadable))], cwd=launcher.parents[3], stdin=subprocess.DEVNULL)
    report, problem = _report(result)
    if report is None:
        raise SandboxPreflightError("program_boundary", "the bounded program did not run: " + problem)
    if report["readable"]:
        raise SandboxPreflightError("program_boundary", "a bounded program read " + ", ".join(report["readable"]))
    if report["socket"] != "refused":
        raise SandboxPreflightError("program_boundary", "a bounded program created a socket")
    if report["nested_user_namespace"] != "refused":
        raise SandboxPreflightError("program_boundary", "a bounded program created a nested user namespace")
    return dict(paths_checked=len(unreadable), network_isolation=policy["network_isolation"])


def sandbox_preflight(config, *, hidden_paths=()):
    """Run checks 1-6 (module doc) for ``config`` (a launch ``Config`` with ``features.sandbox_enabled``) on this
    host; ``hidden_paths`` are existing host paths no actor or program may read (``queue_hidden_paths``). Returns the
    report; raises ``SandboxPreflightError`` at the first failed check."""
    from ...cortex.session.agent_sandbox import AgentSandbox
    from ...cortex.session.system_runtime import system_runtime_mounts
    from ...runtime.programs.isolation import landlock_abi
    if not config.features.sandbox_enabled:
        raise ValueError("sandbox_preflight_requires_sandbox_enabled")
    try:
        bwrap = AgentSandbox.bubblewrap_executable(config.features.sandbox_bwrap)
    except RuntimeError as error:
        raise SandboxPreflightError("bubblewrap", str(error)) from error
    version = bubblewrap_version(bwrap)
    if version is None or version[:2] < MINIMUM_BUBBLEWRAP:
        found = "an unreadable version" if version is None else "version " + ".".join(map(str, version))
        raise SandboxPreflightError("bubblewrap", f"{bwrap} reports {found}; the sandbox needs >= 0.8 "
                                                  "(--disable-userns)")
    try:
        python = AgentSandbox._find_python_runtime()
        runtime_mounts = system_runtime_mounts()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        raise SandboxPreflightError("python3", str(error) or type(error).__name__) from error
    if not AgentSandbox._probe_user_namespace(bwrap, python, os.getuid(), os.getgid(), runtime_mounts):
        groups = sorted(set(os.getgroups()) - {os.getgid()})
        detail = "bubblewrap could not start a process in new user, pid, net, ipc and uts namespaces"
        if groups:
            detail += f" (this user carries supplementary groups {groups}, which a user namespace cannot drop)"
        raise SandboxPreflightError("user_namespace", detail)
    abi = landlock_abi()
    if abi < 1:
        raise SandboxPreflightError("landlock", f"the kernel ({platform.release()}) reports no Landlock ABI")
    hidden = [Path(path) for path in hidden_paths]
    # A short root keeps the run IPC socket paths within the 107-byte Unix socket limit.
    with tempfile.TemporaryDirectory(prefix="auriga-sandbox-preflight-", dir="/tmp") as temporary:
        paths = _probe_layout(Path(temporary).resolve())
        actor = _actor_boundary(config, paths, hidden)
        program = _program_boundary(paths, hidden)
    return dict(status="passed", kernel=platform.release(), bwrap=bwrap, bwrap_version=".".join(map(str, version)),
                user_namespace=True, landlock_abi=abi, package_egress=config.features.sandbox_package_egress,
                actor_boundary=actor, program_boundary=program)
