"""Release only explicitly regenerable caches after an owned container exits.

This helper never stops a process/container and never changes native cleanup
evidence. Its sole input location is the frozen case's run directory. Archive
images, Store/WAL, recordings, source, logs and diagnostic metadata are outside
the fixed cache locations; suspicious evidence-like files inside a cache are
preserved as well. Inventory is read-only. Release writes a durable before
record before deleting, then a separate after record with partial-failure facts.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import stat
import uuid

from .cleanup import native_cleanup_projection

CACHE_DIRECTORIES = (
    "cache/ov/texturecache",
    "kit/cache/cookedmeshcache", "kit/cache/nv_shadercache", "kit/cache/shadercache",
    "kit/cache/ogn_generated", "kit/cache/DerivedDataCache",
    "cache/warp", "cache/matplotlib", "home/.nv/ComputeCache", "home/.nvidia-omniverse/pycache",
)
_PROTECTED_SUFFIXES = {".log", ".json", ".jsonl", ".sqlite", ".db", ".wal", ".mp4", ".webm",
                       ".mkv", ".png", ".jpg", ".jpeg", ".npz", ".npy", ".py", ".sh"}
_PROTECTED_NAMES = {"logs", "diagnostics", "recordings", "videos", "blobs", "source", "sources"}
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _now():
    return datetime.now(timezone.utc).isoformat()


def _no_symlink_path(path):
    path = Path(path)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("cache_requires_absolute_canonical_case_run")
    for part in [*reversed(path.parents), path]:
        value = part.lstat()
        if stat.S_ISLNK(value.st_mode):
            raise ValueError("cache_symlink_ancestor_refused")
    if path != path.resolve():
        raise ValueError("cache_noncanonical_run_refused")
    return path


@contextmanager
def _directory(parent_fd, relative):
    current = os.dup(parent_fd)
    try:
        for part in Path(relative).parts:
            if part in ("", ".", ".."):
                raise ValueError("invalid_cache_relative_path")
            next_fd = os.open(part, _DIRECTORY_FLAGS, dir_fd=current)
            os.close(current)
            current = next_fd
        yield current
    finally:
        os.close(current)


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid,
            info.st_nlink, info.st_size, info.st_mtime_ns)


def _mounted_paths():
    """Include same-device bind mounts, which st_dev/ismount alone can miss."""
    result = set()
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields = line.split()
        if len(fields) > 4:
            decoded = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), fields[4])
            result.add(Path(decoded))
    return result


def _protected(relative):
    path = Path(relative)
    return (bool(set(path.parts) & _PROTECTED_NAMES) or path.suffix.lower() in _PROTECTED_SUFFIXES
            or path.name.endswith(("-wal", "-shm", ".log.gz", ".json.gz")))


def _scan(fd, *, relative, device, uid, mounts, base):
    entries = []
    info = os.fstat(fd)
    if info.st_dev != device or info.st_uid != uid or base / relative in mounts:
        raise ValueError("cache_mount_or_owner_mismatch:" + relative)
    entries.append(dict(path=relative, kind="directory", signature=_signature(info),
                        bytes=0, allocated_bytes=info.st_blocks*512, protected=_protected(relative)))
    for name in sorted(os.listdir(fd)):
        child = relative+"/"+name
        value = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if stat.S_ISLNK(value.st_mode):
            raise ValueError("cache_symlink_refused:" + child)
        if value.st_dev != device or value.st_uid != uid:
            raise ValueError("cache_mount_or_owner_mismatch:" + child)
        if stat.S_ISDIR(value.st_mode):
            with _directory(fd, name) as descendant:
                if os.fstat(descendant).st_ino != value.st_ino:
                    raise ValueError("cache_changed_during_inventory:" + child)
                entries.extend(_scan(descendant, relative=child, device=device, uid=uid, mounts=mounts, base=base))
        elif stat.S_ISREG(value.st_mode):
            if value.st_nlink != 1:
                raise ValueError("cache_hardlink_refused:" + child)
            entries.append(dict(path=child, kind="file", signature=_signature(value), bytes=value.st_size,
                                allocated_bytes=value.st_blocks*512, protected=_protected(child)))
        else:
            raise ValueError("cache_special_file_refused:" + child)
    return entries


def _inventory(case, run_dir, wrapper):
    run = _no_symlink_path(run_dir)
    if run != Path(case["run_dir"]):
        raise ValueError("cache_case_run_mismatch")
    root_info = run.stat()
    if root_info.st_uid != os.getuid():
        raise ValueError("cache_run_owner_mismatch")
    private = _no_symlink_path(run/"private/native-container")
    for filename in ("identity.json", "cleanup.json"):
        value = (private/filename).lstat()
        if not stat.S_ISREG(value.st_mode) or value.st_uid != root_info.st_uid or value.st_nlink != 1:
            raise ValueError("cache_cleanup_evidence_not_owned_regular_file")
    cleanup = native_cleanup_projection(case, run, wrapper)
    if (cleanup.get("container_stopped_confirmed") is not True
            or cleanup.get("container_removed") is not True
            or cleanup.get("process_exit_confirmed") is not True):
        raise ValueError("cache_requires_owned_container_stopped_and_removed")
    mounts = _mounted_paths()
    entries, directories = [], []
    base_fd = os.open(private, _DIRECTORY_FLAGS)
    try:
        for relative in CACHE_DIRECTORIES:
            try:
                with _directory(base_fd, relative) as fd:
                    found = _scan(fd, relative=relative, device=root_info.st_dev, uid=root_info.st_uid, mounts=mounts, base=private)
            except FileNotFoundError:
                directories.append(dict(path="private/native-container/"+relative, status="missing", files=0,
                                        bytes=0, allocated_bytes=0, preserved_files=0))
                continue
            entries.extend(found)
            files = [entry for entry in found if entry["kind"] == "file" and not entry["protected"]]
            directories.append(dict(path="private/native-container/"+relative, status="present", files=len(files),
                bytes=sum(entry["bytes"] for entry in files),
                allocated_bytes=sum(entry["allocated_bytes"] for entry in files),
                preserved_files=sum(entry["kind"] == "file" and entry["protected"] for entry in found)))
    finally:
        os.close(base_fd)
    record = dict(version=1, case_id=case["case_id"], condition=case["condition"], run_dir=str(run),
        container_id=cleanup["container_id"], status="eligible", observed_at=_now(), directories=directories,
        files=sum(item["files"] for item in directories), bytes=sum(item["bytes"] for item in directories),
        allocated_file_bytes=sum(item["allocated_bytes"] for item in directories),
        preserved_files=sum(item["preserved_files"] for item in directories),
        scope="regenerable_cache_only_not_native_cleanup", native_cleanup_status=cleanup["status"],
        native_close_acknowledged=cleanup["native_close_acknowledged"])
    return record, entries


def inventory_cache(case: dict, run_dir: str | Path, wrapper: dict) -> dict:
    """Read-only inventory; refusal performs no writes or deletions."""
    return _inventory(case, run_dir, wrapper)[0]


def _write_exclusive(fd, name, value):
    file_fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
    with os.fdopen(file_fd, "w") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.fsync(fd)


def release_cache(case: dict, run_dir: str | Path, wrapper: dict) -> dict:
    """Delete inventoried cache entries after durable audit and a second check.

Call only after the runner has completed owned-container cleanup. A partial
release is reported as such and cannot upgrade native close/process evidence.
No arbitrary directory list, shell command or symlink traversal is accepted.
"""
    before, entries = _inventory(case, run_dir, wrapper)
    run = Path(before["run_dir"])
    private = run/"private/native-container"
    token = uuid.uuid4().hex
    audit_relative = "private/cache-releases/"+token
    run_fd = os.open(run, _DIRECTORY_FLAGS)
    try:
        with _directory(run_fd, "private") as parent_fd:
            try:
                os.mkdir("cache-releases", mode=0o700, dir_fd=parent_fd)
            except FileExistsError:
                pass
            with _directory(parent_fd, "cache-releases") as audit_parent:
                os.mkdir(token, mode=0o700, dir_fd=audit_parent)
                with _directory(audit_parent, token) as audit_fd:
                    _write_exclusive(audit_fd, "before.json", {**before, "entries": entries})
                    after = dict(version=1, case_id=case["case_id"], condition=case["condition"],
                        container_id=before["container_id"], status="released", started_at=_now(),
                        scope=before["scope"], before_record=audit_relative+"/before.json",
                        removed_files=0, removed_bytes=0, removed_allocated_file_bytes=0, removed_directories=0,
                        native_cleanup_status=before["native_cleanup_status"],
                        native_close_acknowledged=before["native_close_acknowledged"])
                    try:
                        current, current_entries = _inventory(case, run_dir, wrapper)
                        if current["container_id"] != before["container_id"] or current_entries != entries:
                            raise ValueError("cache_or_ownership_changed_after_audit")
                        with _directory(run_fd, "private/native-container") as base_fd:
                            for entry in reversed(entries):
                                if entry["protected"]:
                                    continue
                                relative = Path(entry["path"])
                                with _directory(base_fd, relative.parent) as directory_fd:
                                    info = os.stat(relative.name, dir_fd=directory_fd, follow_symlinks=False)
                                    original = entry["signature"]
                                    # Child deletion changes directory mtime/size/nlink.
                                    length = 5 if entry["kind"] == "directory" else len(original)
                                    if _signature(info)[:length] != tuple(original[:length]):
                                        raise ValueError("cache_entry_changed_before_removal:"+entry["path"])
                                    if entry["kind"] == "file":
                                        os.unlink(relative.name, dir_fd=directory_fd)
                                        after["removed_files"] += 1
                                        after["removed_bytes"] += entry["bytes"]
                                        after["removed_allocated_file_bytes"] += entry["allocated_bytes"]
                                    else:
                                        with _directory(directory_fd, relative.name) as child_fd:
                                            empty = not os.listdir(child_fd)
                                        if empty:
                                            os.rmdir(relative.name, dir_fd=directory_fd)
                                            after["removed_directories"] += 1
                    except (OSError, ValueError) as error:
                        after.update(status="partial_failure", error_type=type(error).__name__, reason=str(error))
                    after["finished_at"] = _now()
                    _write_exclusive(audit_fd, "after.json", after)
                    return {**after, "after_record": audit_relative+"/after.json"}
    finally:
        os.close(run_fd)
