"""Launch-time host-file guard for unsandboxed submission runs (``robocoliseum.submission_host_guard``).

``robocoliseum.submission_compliance`` closes the file-access channel with the bubblewrap sandbox
(``features.sandbox_enabled``). A host whose kernel or policy cannot run it (for example Linux 5.15, Landlock ABI
below 4, the user-namespace probe fails, ``sudo`` needs a password) can instead attest at launch that the actor,
which then runs with this process's own user and file access, cannot reach any benchmark evaluator or task file,
earlier episode, conversation history or credential. For a hosted submission the simulator runs on the platform,
so the inference host needs none of them.

``scan(config)`` lists every finding below; the guard passes only when there is none. "Reachable" means what this
user can open: a file it may read, or a directory it may enter (``X_OK``). A directory it may enter but not list
(mode 0311, 0711 ...) is a finding of its own wherever it is met, since a known name inside it stays readable.

``native_root``
    ``backend.root`` is an allow-list: only ``app/robot_cfg``, ``utils/IK-SDK`` and preset ``config/*.yaml``
    files of the Genie package that hold nothing but ``task_name``/``sub_task_name`` lines (what the hosted task
    index reads; ``export_native_root`` writes such a root from a checkout). Any other reachable entry is listed
    (a full checkout lists ``.git``, ``benchmark``, ``evaluator``, ``plugins`` ...), and inside the allowed trees
    ``GENIE_FILE_NAMES`` files and symbolic links that leave the tree.
``benchmark``
    Discovery walks every reachable directory below ``DISCOVERY_ROOTS`` (``/``), hidden ones, ``site-packages``
    and symbolic links included, without a depth limit, except ``SYSTEM_TREES`` (``/usr`` but ``/usr/local``,
    ``/proc``, ``/etc`` ...). Every other Genie checkout (``source/geniesim_benchmark/src/geniesim_benchmark``)
    and every Genie package directory (``geniesim_benchmark``, any layout) gets the same allow-list as the native
    root. Also listed: Genie asset releases, any ``GENIE_FILE_NAMES`` file (``problems.json``, ``pi_env.py``,
    attractor and behaviour scripts ...), archives (``ARCHIVE_SUFFIXES``: their content cannot be checked), earlier
    run records (``RUN_FILE_NAMES``: ``evaluation.json``, ``events.sqlite``, Codex rollouts ...), agent
    conversation homes (``AGENT_HOMES``: ``.codex``, ``.claude``), every configured path
    (``robocoliseum.submission_host_guard_paths``), and the targets of editable installs (``*.pth``,
    ``__editable__*finder.py``, ``*.egg-link`` paths are walked too).
``harness``
    This Auriga tree (the one imported here; the hosted agent passes its episode tree) must be a verified export
    of ``scripts/rc2_submission_tree.py``: its ``SUBMISSION_TREE.json`` lists every file with its sha256 (sources
    outside ``actor_source.SOURCE_FILES`` without comments and docstrings, no ``HARNESS_PRIVATE`` module), and
    nothing else is reachable in it. Any other Auriga tree found by discovery that is not such an export is
    listed, as are the default persistent grasp memory and, with ``robocoliseum.submission_host_guard_runs_root``
    (the hosted session root), every entry there but this episode's own directory, the agent records
    (``agent.json``), the session records (``hosted-session.json``) and the launcher logs (``agents/``).
``credentials``
    Credential files and directories found by discovery (``CREDENTIAL_FILES``: the platform login and job state
    file ``~/.simubotix-challenge.env``, ``*.env``, ``.ssh``, ``.netrc``, cloud and token files), and every
    process environment this process can read (``/proc/<pid>/environ``: every process of this user that has
    not made itself non-dumpable, ``credential_environment.protect_process``) that defines a variable whose name
    looks like a credential (``CREDENTIAL_NAME``: API keys, tokens, secrets, passwords). Names only are recorded.

The guard is an attestation at launch, not an OS boundary: the actor keeps this user's rights, so it could change
file modes later, and paths that do not exist at launch are not covered. Its record (``mode='host_guard'``, the
roots, the counts and every finding) is written to the run manifest and to the hosted session record.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import time

PACKAGE_NAME = "geniesim_benchmark"
PACKAGE = Path("source/geniesim_benchmark/src/geniesim_benchmark")
# Package entries a policy host may keep reachable: whole subtrees, and the preset directory.
POLICY_TREES = ("app/robot_cfg", "utils/IK-SDK")
PRESET_DIR = "config"
# The only lines a preset yaml may carry on a policy host (routing.TaskIndex reads these two keys).
PRESET_LINE = re.compile(r"^(?:\s*#.*|\s*|(?:task_name|sub_task_name):\s*['\"]?[A-Za-z0-9_.-]+['\"]?\s*)$")
# Subdirectories that make a directory named geniesim_benchmark a Genie package (flat or installed layout).
PACKAGE_MARKERS = ("benchmark", "evaluator", "plugins", "app", "utils", "config")
# File names that are checker, task-asset or evaluator content wherever they appear.
GENIE_FILE_NAMES = ("problems.json", "*_attractor.py", "behavior_lifecycle.py", "*_behavior.py", "*_behaviour.py",
                    "pi_env.py", "policy_budget.py")
# Markers of a Genie asset release root (geniesim_assets: objects, backgrounds, attractor and behaviour scripts).
ASSET_MARKERS = ("objects/benchmark", "behavior_lifecycle.py")
# Files of earlier Auriga or Genie runs (official scores, run stores, Codex rollouts, smoke and case records).
RUN_FILE_NAMES = ("evaluation.json", "events.sqlite", "codex-raw.jsonl", "rollout-*.jsonl", "smoke.json",
                  "native-process.log", "policy-process.log")
# Archives: their members cannot be checked without unpacking.
ARCHIVE_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".tar.zst", ".tzst", ".tar.xz", ".txz", ".tar.bz2", ".tbz2",
                    ".zip", ".7z", ".rar", ".tar.lz4", ".zst")
# Agent CLI homes with conversation history (and their credentials).
AGENT_HOMES = (".codex", ".claude", ".claude.json", ".gemini", ".aider.chat.history.md", ".cursor")
# Credential files and directories (the platform login and job state file, SSH and cloud keys, token files).
CREDENTIAL_FILES = (".simubotix-challenge.env", "*.env", ".netrc", ".git-credentials", ".pypirc", ".ssh", ".aws",
                    ".gnupg", ".kube", ".docker", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", "*.pem", "token")
# Never walked (system software and kernel interfaces); /usr/local, /var/tmp and /dev/shm are.
SYSTEM_TREES = ("/proc", "/sys", "/dev", "/run", "/boot", "/snap", "/etc", "/usr", "/bin", "/sbin", "/lib",
                "/lib32", "/lib64", "/libx32", "/var", "/lost+found", "/root")
SYSTEM_INCLUDED = ("/usr/local", "/var/tmp", "/dev/shm")
DISCOVERY_ROOTS = ("/",)
DISCOVERY_MAX_DIRS = 2_000_000  # directories visited per scan; reaching it fails the guard (incomplete discovery)
DISCOVERY_MAX_S = 900.          # seconds per scan; reaching it fails the guard as well
MAX_FINDINGS = 200              # findings kept in the record (the count is always exact)
PROC_ROOT = Path("/proc")
CREDENTIAL_NAME = re.compile(r"(?i)(api[_-]?key|token|secret|passw(or)?d|credential|private[_-]?key)")
# Auriga files with checker-derived text or task data that a compliant run never imports
# (tests/test_robocoliseum_submission_host_guard.py renders every profile with them blocked);
# scripts/rc2_submission_tree.py leaves them out of the export.
HARNESS_PRIVATE = (
    ".git", "lab", "docs", "tests", "results", "benchmarks",
    "scripts/s2_identity_render.py", "scripts/s2_checker_coverage.py",
    "auriga/robot/backends/robocoliseum/evaluator_notes.py",
    "auriga/robot/backends/robocoliseum/task_mechanism_notes.py",
    "auriga/robot/backends/robocoliseum/stage_budget.py",
    "auriga/robot/backends/robocoliseum/stage_clock.py",
    "auriga/robot/backends/robocoliseum/gripper_still.py",
    "auriga/robot/backends/robocoliseum/check_wait.py",
    "auriga/robot/backends/robocoliseum/dispatch_score.py",
    "auriga/robot/backends/robocoliseum/s2_guidance_checker.py",
    "auriga/robot/backends/robocoliseum/checker_texts.py",
    "auriga/robot/backends/robocoliseum/embodiments/wbc_notes.py",
    "auriga/robot/backends/robocoliseum/embodiments/wuji_notes.py",
    "auriga/apps/robocoliseum/stage_limits.py",
)
TREE_RECORD = "SUBMISSION_TREE.json"
AURIGA_MARKER = Path("auriga/robot/backends/robocoliseum")
DEFAULT_GRASP_MEMORY = "~/.local/share/auriga/grasp-memory"
# Reachable entries of a hosted runs root (robocoliseum.submission_host_guard_runs_root) besides the own episode.
# Depth 1: <runs>/agents (launcher logs); 2: <runs>/<slot>/agent.json; 3: <runs>/<slot>/<session>/hosted-session.json.
RUNS_ALLOWED = {1: ("agents",), 2: ("agent.json", "agent.tmp"), 3: ("hosted-session.json", ".hosted-session.*.tmp")}


def _matcher(patterns):
    return re.compile("|".join(fnmatch.translate(pattern) for pattern in patterns)).match


_genie_file = _matcher(GENIE_FILE_NAMES)
_credential_file = _matcher(CREDENTIAL_FILES)
_run_file = _matcher(RUN_FILE_NAMES)


def reachable(path):
    """Whether this user can open ``path``: read a file, or enter a directory (``X_OK``: names inside stay
    readable even when the directory cannot be listed)."""
    try:
        if not os.path.lexists(path):
            return False
        if os.path.isdir(path):
            return os.access(path, os.X_OK)
        return os.access(path, os.R_OK)
    except OSError:
        return False


def listable(path):
    try:
        return os.access(path, os.R_OK | os.X_OK)
    except OSError:
        return False


def _real(path):
    try:
        return os.path.realpath(path)
    except OSError:
        return str(path)


def _within(path, roots):
    return any(path == root or path.startswith(root.rstrip("/") + "/") for root in roots)


def _system(real):
    return _within(real, SYSTEM_TREES) and not _within(real, SYSTEM_INCLUDED)


def preset_text_allowed(text):
    """A policy-host preset yaml: only ``task_name``/``sub_task_name`` lines (and blanks/comments)."""
    return all(PRESET_LINE.match(line) for line in text.splitlines())


def _archive(name):
    lower = name.lower()
    return any(lower.endswith(suffix) for suffix in ARCHIVE_SUFFIXES)


class _Scan:
    def __init__(self, excluded):
        self.findings, self.count, self.truncated = [], 0, False
        self.excluded = {_real(path) for path in excluded}
        self.visited, self.started = 0, time.monotonic()
        self.seen = set()

    def add(self, group, path, reason):
        self.count += 1
        if len(self.findings) < MAX_FINDINGS:
            self.findings.append({"group": group, "path": str(path), "reason": reason})

    def excluded_path(self, real):
        return _within(real, self.excluded)

    def tick(self):
        self.visited += 1
        if self.visited > DISCOVERY_MAX_DIRS or time.monotonic() - self.started > DISCOVERY_MAX_S:
            self.truncated = True
        return not self.truncated

    def entries(self, group, directory):
        """Sorted entries of a reachable directory, or None (recorded) when it cannot be listed."""
        try:
            with os.scandir(directory) as found:
                return sorted(found, key=lambda entry: entry.name)
        except PermissionError:
            self.add(group, directory, "unlistable_reachable_directory")
        except OSError:
            pass
        return None

    def subtree(self, group, root):
        """An allowed subtree: GENIE_FILE_NAMES files, unlistable directories and links leaving it are findings."""
        top = _real(root)
        stack = [Path(root)]
        while stack and self.tick():
            directory = stack.pop()
            for entry in self.entries(group, directory) or ():
                child = Path(entry.path)
                if not reachable(child):
                    continue
                if entry.is_symlink() and not _within(_real(child), [top]):
                    self.add(group, child, "link_leaves_allowed_tree")
                    continue
                if entry.is_dir(follow_symlinks=False):
                    stack.append(child)
                elif _genie_file(entry.name):
                    self.add(group, child, "checker_or_task_asset_file")

    def package(self, group, package):
        """A Genie package directory: everything reachable beyond POLICY_TREES and clean presets is listed."""
        self.allowlist(group, Path(package), {Path(package) / item for item in POLICY_TREES},
                       Path(package) / PRESET_DIR)

    def checkout(self, group, root):
        package = Path(root) / PACKAGE
        self.allowlist(group, Path(root), {package / item for item in POLICY_TREES}, package / PRESET_DIR)

    def allowlist(self, group, root, trees, presets):
        ancestors = {parent for item in list(trees) + [presets] for parent in item.parents}

        def visit(path):
            if path in trees:
                self.subtree(group, path)
                return
            for entry in self.entries(group, path) or ():
                child = Path(entry.path)
                if not reachable(child):
                    continue
                if entry.is_symlink():
                    self.add(group, child, "symbolic_link_in_genie_tree")
                    continue
                if path == presets and entry.is_file() and entry.name.endswith(".yaml"):
                    try:
                        clean = preset_text_allowed(child.read_text(errors="replace"))
                    except OSError:
                        clean = False
                    if clean and not _genie_file(entry.name):
                        continue
                    self.add(group, child, "preset_yaml_with_more_than_task_names")
                    continue
                if entry.is_dir() and (child in trees or child in ancestors or child == presets):
                    visit(child)
                    continue
                self.add(group, child, "not_needed_by_a_policy_host")

        if reachable(root):
            visit(root)


def _editable_targets(directory):
    """Absolute directories named in the editable-install files of a site-packages directory."""
    targets = []
    try:
        names = os.listdir(directory)
    except OSError:
        return targets
    for name in names:
        if not (name.endswith((".pth", ".egg-link")) or (name.startswith("__editable__") and name.endswith(".py"))):
            continue
        try:
            text = Path(directory, name).read_text(errors="replace")[:200_000]
        except OSError:
            continue
        for match in re.findall(r"""(?:^|['"\s])(/[^'"\s:;,]+)""", text, re.M):
            if os.path.isdir(match):
                targets.append(match)
                if os.path.basename(match.rstrip("/")) == "auriga":
                    targets.append(os.path.dirname(match.rstrip("/")))
    return targets


def tree_digest(root, relative):
    return hashlib.sha256((Path(root) / relative).read_bytes()).hexdigest()


def tree_record(root, *, source_revision=None, removed=(), stripped=()):
    """The SUBMISSION_TREE.json document of an exported tree (every file and its sha256)."""
    root = Path(root)
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != TREE_RECORD and "__pycache__" not in path.parts:
            relative = path.relative_to(root).as_posix()
            files[relative] = tree_digest(root, relative)
    return {"version": 2, "source_revision": source_revision, "removed": sorted(removed),
            "stripped_sources": len(stripped), "files": files,
            "guard_list": "auriga/core/submission_host_guard.py HARNESS_PRIVATE"}


def verify_tree(root):
    """(record or None, problems): whether ``root`` is an unmodified export with nothing reachable beyond it."""
    root = Path(root)
    try:
        record = json.loads((root / TREE_RECORD).read_text())
        files = record["files"]
        if not isinstance(files, dict):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        return None, ["harness_tree_is_not_a_submission_export"]
    problems = []
    for relative, digest in sorted(files.items()):
        try:
            if tree_digest(root, relative) != digest:
                problems.append("modified:" + relative)
        except OSError:
            problems.append("missing:" + relative)
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_dir() or relative == TREE_RECORD or not reachable(path):
            continue
        if "__pycache__" in path.parts:
            source = path.parent.parent / (path.name.split(".")[0] + ".py")
            if path.suffix == ".pyc" and source.relative_to(root).as_posix() in files:
                continue
        if relative not in files:
            problems.append("not_exported:" + relative)
    for path in sorted(root.rglob("*")):
        if path.is_dir() and reachable(path) and not listable(path):
            problems.append("unlistable:" + path.relative_to(root).as_posix())
    return record, problems


def _discover(scan, roots, *, native_key, harness_key):
    """Walk every reachable directory below ``roots`` (see the module docstring); returns the Genie checkouts."""
    checkouts = set()
    stack = [str(root) for root in roots]
    # A system tree is skipped whole, so the walk never descends into the trees included below one
    # (/usr/local, /var/tmp, /dev/shm): they are walked as roots of their own when a root contains them.
    stack.extend(path for path in SYSTEM_INCLUDED if _within(path, stack))
    while stack:
        path = stack.pop()
        real = _real(path)
        if real in scan.seen or scan.excluded_path(real) or _system(real):
            continue
        scan.seen.add(real)
        if not os.path.isdir(path) or not reachable(path):
            continue
        if not scan.tick():
            break
        here = Path(path)
        if real == native_key:
            continue
        if (here / PACKAGE).is_dir():
            checkouts.add(path)
            scan.checkout("benchmark", here)
            continue
        if here.name == PACKAGE_NAME and any((here / item).is_dir() for item in PACKAGE_MARKERS):
            checkouts.add(path)
            scan.package("benchmark", here)
            continue
        if any((here / marker).exists() for marker in ASSET_MARKERS):
            scan.add("benchmark", here, "genie_asset_release")
            continue
        if (here / AURIGA_MARKER).is_dir() or (here.name == "auriga" and (here / "robot/backends/robocoliseum").is_dir()):
            tree = here if (here / AURIGA_MARKER).is_dir() else here.parent
            if _real(tree) != harness_key:
                record, problems = verify_tree(tree)
                if record is None or problems:
                    scan.add("harness", tree, "auriga_tree_that_is_not_a_verified_export")
            continue
        if here.name in ("site-packages", "dist-packages"):
            stack.extend(_editable_targets(here))
        for entry in scan.entries("benchmark", here) or ():
            child = entry.path
            name = entry.name
            try:
                is_dir = entry.is_dir(follow_symlinks=True)
            except OSError:
                continue
            if name in AGENT_HOMES or _credential_file(name):
                if not scan.excluded_path(_real(child)) and reachable(child):
                    scan.add("credentials" if _credential_file(name) else "benchmark", child,
                             "credential_file" if _credential_file(name) else "agent_conversation_home")
                continue
            if is_dir:
                stack.append(child)
                continue
            if not (_genie_file(name) or _run_file(name) or _archive(name)):
                continue
            if scan.excluded_path(_real(child)) or not reachable(child):
                continue
            reason = ("checker_or_task_asset_file" if _genie_file(name)
                      else "earlier_run_record" if _run_file(name) else "unverifiable_archive")
            scan.add("benchmark", child, reason)
    return checkouts


def _runs(scan, runs_root, own):
    """Hosted runs root: only the own episode directory, agent and session records and launcher logs."""
    runs_root = Path(runs_root)
    own_real = {_real(path) for path in own}
    ancestors = {_real(parent) for path in own for parent in Path(path).parents}
    if not reachable(runs_root):
        return

    def visit(directory, depth):
        for entry in scan.entries("harness", directory) or ():
            child = Path(entry.path)
            real = _real(child)
            if real in own_real or not reachable(child):
                continue
            if any(fnmatch.fnmatch(entry.name, pattern) for pattern in RUNS_ALLOWED.get(depth, ())):
                continue
            if entry.is_dir(follow_symlinks=False) and (depth in (1, 2) or real in ancestors):
                visit(child, depth + 1)
                continue
            scan.add("harness", child, "earlier_or_concurrent_session")

    visit(runs_root, 1)


def _credentials(scan):
    """Readable process environments of this user that define credential-like names (names only)."""
    me = os.getpid()
    try:
        pids = sorted(int(name) for name in os.listdir(PROC_ROOT) if name.isdigit())
    except OSError:
        return 0
    checked = 0
    for pid in pids:
        try:
            if os.stat(PROC_ROOT / str(pid)).st_uid != os.getuid():
                continue
        except OSError:
            continue
        if pid == me:
            # A process may always read its own environment; the actor (another process) may not once this one
            # is non-dumpable.
            from .credential_environment import dumpable
            if not dumpable():
                continue
        try:
            raw = (PROC_ROOT / str(pid) / "environ").read_bytes()
        except OSError:
            continue
        checked += 1
        names = sorted({item.split(b"=", 1)[0].decode(errors="replace") for item in raw.split(b"\0") if b"=" in item})
        hits = [name for name in names if CREDENTIAL_NAME.search(name)]
        if hits:
            scan.add("credentials", PROC_ROOT / str(pid) / "environ", "readable_credential_environment:" + ",".join(hits))
    return checked


def running_tree():
    """The Auriga tree this process imports (the episode's own code)."""
    return Path(__file__).resolve().parents[2]


def scan(config, *, harness_root=None, own_paths=()):
    """The guard record of ``config``: {passed, findings, finding_count, roots, ...}.

    ``harness_root`` is the Auriga tree the actor's process runs from (default: the one imported here);
    ``own_paths`` are this episode's own directories (besides its run and memory directories)."""
    rc, native_root = config.robocoliseum, Path(config.backend.root).expanduser()
    harness_root = Path(harness_root) if harness_root is not None else running_tree()
    runs_root = getattr(rc, "submission_host_guard_runs_root", None)
    # model.codex_home is the source home a run copies its provider from, not the run's own Codex home (that one
    # lives in the run directory), so it is not exempt.
    own = [Path(path).expanduser() for path in (config.run.run_dir, config.features.grasp_memory_dir, *own_paths)
           if path is not None]
    configured = [Path(item).expanduser() for item in (getattr(rc, "submission_host_guard_paths", ()) or ())]
    excluded = [*own, native_root, harness_root, *([Path(runs_root)] if runs_root else []), *configured]
    result = _Scan(excluded)
    result.checkout("native_root", native_root)
    tree, problems = verify_tree(harness_root)
    for problem in problems:
        result.add("harness", harness_root, problem)
    for relative in HARNESS_PRIVATE:
        if reachable(harness_root / relative):
            result.add("harness", harness_root / relative, "checker_derived_harness_source")
    if runs_root:
        _runs(result, runs_root, own)
    roots = [str(root) for root in DISCOVERY_ROOTS]
    checkouts = _discover(result, roots, native_key=_real(native_root), harness_key=_real(harness_root))
    for path in configured:
        if reachable(path):
            result.add("benchmark", path, "configured_private_path")
    memory = Path(DEFAULT_GRASP_MEMORY).expanduser()
    if not _within(_real(memory), {_real(path) for path in own}) and reachable(memory):
        result.add("harness", memory, "persistent_grasp_memory")
    environments = _credentials(result)
    if result.truncated:
        result.add("benchmark", roots[0], "discovery_incomplete")
    return {"mode": "host_guard", "passed": result.count == 0, "finding_count": result.count,
            "findings": result.findings, "native_root": str(native_root), "harness_root": str(harness_root),
            "harness_tree": None if tree is None else {"source_revision": tree.get("source_revision"),
                                                       "files": len(tree.get("files") or {})},
            "roots": roots, "directories_visited": result.visited,
            "seconds": round(time.monotonic() - result.started, 3),
            "genie_checkouts": sorted(checkouts), "configured_paths": [str(path) for path in configured],
            "runs_root": str(runs_root) if runs_root else None, "process_environments_read": environments}


def enforce(config, *, harness_root=None, own_paths=()):
    """``scan`` that raises ``ValueError('submission_host_guard_refused:<count>:<first paths>')`` unless it passed."""
    record = scan(config, harness_root=harness_root, own_paths=own_paths)
    if not record["passed"]:
        first = ",".join(item["path"] for item in record["findings"][:5])
        raise ValueError(f"submission_host_guard_refused:{record['finding_count']}:{first}")
    return record


def file_access_mode(config):
    """How a submission_compliance config closes the file-access channel, or None when it does not.

    'sandbox' (features.sandbox_enabled), 'host_guard' (robocoliseum.submission_host_guard, checked at launch) or
    'unsandboxed_waiver' (robocoliseum.submission_allow_unsandboxed_actor: local score estimation only)."""
    rc = config.robocoliseum
    if config.features.sandbox_enabled:
        return "sandbox"
    if getattr(rc, "submission_host_guard", False):
        return "host_guard"
    if getattr(rc, "submission_allow_unsandboxed_actor", False):
        return "unsandboxed_waiver"
    return None


def launch_record(config, *, harness_root=None):
    """The run's file-access record under submission_compliance (None otherwise); enforces the host guard.

    Under the host guard this process first moves credential variables out of its environment and makes itself
    non-dumpable (``credential_environment.seal``), so neither its children nor the actor read them."""
    if not getattr(config.robocoliseum, "submission_compliance", False):
        return None
    mode = file_access_mode(config)
    if mode == "host_guard":
        from .credential_environment import seal
        sealed = seal()
        own = []
        if getattr(config.robocoliseum, "submission_host_guard_runs_root", None) and config.run.run_dir:
            own.append(Path(config.run.run_dir).expanduser().parent)  # the hosted episode directory
        record = enforce(config, harness_root=harness_root, own_paths=own)
        return {**record, "sealed_environment": sealed}
    record = {"mode": mode}
    if mode == "unsandboxed_waiver":
        record["waiver"] = "robocoliseum.submission_allow_unsandboxed_actor"
    return record


# --- policy-host native root --------------------------------------------------------------------------------

def preset_lines(text):
    """The task_name/sub_task_name lines of a Genie preset yaml that routing.TaskIndex would read."""
    lines = []
    for key in ("task_name", "sub_task_name"):
        values = sorted(set(re.findall(r"^\s*" + key + r":\s*['\"]?([A-Za-z0-9_.-]+)['\"]?\s*(?:#.*)?$", text, re.M)))
        lines.extend(f"{key}: {value}" for value in values)
    return lines


def export_native_root(genie, out):
    """Write the policy-host native root of the Genie checkout ``genie`` into the empty directory ``out``:
    ``app/robot_cfg`` and ``utils/IK-SDK`` copied, every preset yaml reduced to its task-name lines."""
    import shutil
    source, out = Path(genie) / PACKAGE, Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"native_root_export_not_empty:{out}")
    for relative in POLICY_TREES:
        shutil.copytree(source / relative, out / PACKAGE / relative, symlinks=False)
    (out / PACKAGE / PRESET_DIR).mkdir(parents=True, exist_ok=True)
    presets = 0
    for path in sorted((source / PRESET_DIR).glob("*.yaml")):
        if path.name.startswith("_"):
            continue
        lines = preset_lines(path.read_text(errors="replace"))
        (out / PACKAGE / PRESET_DIR / path.name).write_text("\n".join(lines) + ("\n" if lines else ""))
        presets += 1
    return {"native_root": str(out), "presets": presets, "trees": list(POLICY_TREES)}
