"""Archive original native videos into the existing run/media projection."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive_native_media(case: dict, run_dir: str | Path, *, native_exit_confirmed: bool) -> dict:
    """Copy only this case's original videos after its native process has exited.

    The copy never replaces or moves native files. The report proves byte-copy
    integrity, not decoding quality, original camera calibration or task success.
    It adds derived media/report files without rewriting the run's summary/Store.
    """
    if native_exit_confirmed is not True:
        raise ValueError("native_media_requires_confirmed_native_exit")
    run_dir = Path(run_dir).resolve()
    if str(run_dir) != str(Path(case["run_dir"]).resolve()):
        raise ValueError("native_media_case_run_mismatch")
    native_root = Path(case["native"]["root"]).resolve()
    output = native_root / "output"
    if output.is_symlink():
        raise ValueError("native_media_output_symlink_denied")
    report_file = run_dir / "native-media.json"
    videos = []
    for source in sorted(output.rglob("*")) if output.is_dir() else []:
        if source.suffix.lower() not in (".mp4", ".webm"):
            continue
        if source.is_symlink() or not source.resolve().is_relative_to(output) or not source.is_file():
            raise ValueError("native_media_source_symlink_or_escape")
        relative = source.relative_to(output)
        destination = run_dir / "native-media" / relative
        if destination.is_symlink() or not destination.resolve().is_relative_to(run_dir):
            raise ValueError("native_media_destination_symlink_or_escape")
        before = source.stat()
        checksum = _digest(source)
        if destination.exists():
            if not destination.is_file() or _digest(destination) != checksum:
                raise ValueError("native_media_existing_copy_differs")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".copying")
            if temporary.exists():
                raise ValueError("native_media_copy_already_in_progress")
            shutil.copy2(source, temporary)
            if _digest(temporary) != checksum:
                raise ValueError("native_media_copy_integrity_failure")
            temporary.replace(destination)
        after = source.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError("native_media_source_changed_during_copy")
        videos.append({"video_path": str(destination.relative_to(run_dir)), "original_path": str(source),
                       "original_relative_path": str(relative), "bytes": before.st_size,
                       "original_mtime_ns": before.st_mtime_ns, "sha256": checksum,
                       "origin": "original_native_recording", "copy_integrity": "byte_identical",
                       "decode_status": "not_checked", "camera_id": None})
    report = {"version": 1, "case_id": case["case_id"], "condition": case["condition"],
              "native_exit_confirmed": True, "videos": videos, "video_count": len(videos),
              "status": "archived" if videos else "no_native_videos_available", "task_success": None}
    if report_file.exists():
        previous = json.loads(report_file.read_text())
        if {key: previous.get(key) for key in report} != report:
            raise ValueError("native_media_report_would_change_existing_evidence")
        return previous
    report["archived_at"] = datetime.now(timezone.utc).isoformat()
    with report_file.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report
