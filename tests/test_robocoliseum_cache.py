"""Cache release is limited to owned stopped containers and fixed cache paths."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from auriga.apps.robocoliseum.cache import inventory_cache, release_cache
from test_robocoliseum_evaluation import make_case


class CacheReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.case = make_case(self.root)
        self.run = Path(self.case["run_dir"])
        self.private = self.run/"private/native-container"
        self.private.mkdir(parents=True)
        self.wrapper = dict(started=True, process_exited=True, exit_code=0, forced=False)
        self.owner = dict(case_id=self.case["case_id"], condition=self.case["condition"], run_dir=str(self.run),
                          container_id="a"*64, name="auriga-rc-"+hashlib.sha256(str(self.run).encode()).hexdigest()[:24])
        self.cleanup = dict(**{k:self.owner[k] for k in ("case_id", "condition", "run_dir", "container_id")},
            Running=False, Status="exited", ExitCode=0, state_inspected=True,
            FinishedAt="2026-11-06T09:07:54.271755245Z", container_removed=True,
            forced_termination=False, OOMKilled=False)
        self.save_owner()
        self.cache = self.private/"cache/ov/texturecache/converted.dds"
        self.cache.parent.mkdir(parents=True)
        self.cache.write_bytes(b"regenerable"*4)
        self.shader = self.private/"kit/cache/shadercache/compiled.bin"
        self.shader.parent.mkdir(parents=True)
        self.shader.write_bytes(b"shader"*3)

    def save_owner(self):
        (self.private/"identity.json").write_text(json.dumps(self.owner))
        (self.private/"cleanup.json").write_text(json.dumps(self.cleanup))

    def test_inventory_is_read_only_and_reports_exact_allowed_bytes(self):
        before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.run.rglob("*") if path.is_file()}
        result = inventory_cache(self.case, self.run, self.wrapper)
        self.assertEqual(result["files"], 2)
        self.assertEqual(result["bytes"], 62)
        self.assertEqual(result["scope"], "regenerable_cache_only_not_native_cleanup")
        self.assertEqual(before, {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.run.rglob("*") if path.is_file()})
        self.assertFalse((self.run/"private/cache-releases").exists())

    def test_release_preserves_records_logs_images_wal_and_source(self):
        preserved = []
        for relative in ("events.sqlite", "events.sqlite-wal", "private/native-diagnostics.jsonl", "video.mp4",
                         "private/native-container/kit/logs/kit.log", "private/native-container/cache/ov/client/metadata",
                         "private/native-container/cache/ov/texturecache/keep.log",
                         "private/native-container/cache/ov/texturecache/keep.json",
                         "private/native-container/cache/ov/texturecache/original.jpg",
                         "private/native-container/kit/cache/ogn_generated/source.py"):
            path = self.run/relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"immutable evidence")
            preserved.append(path)
        preserved.extend([self.private/"identity.json", self.private/"cleanup.json"])
        before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in preserved}
        result = release_cache(self.case, self.run, self.wrapper)
        self.assertEqual(result["status"], "released")
        self.assertEqual(result["removed_files"], 2)
        self.assertEqual(result["removed_bytes"], 62)
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.shader.exists())
        self.assertEqual(before, {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in preserved})
        self.assertIsNone(result["native_close_acknowledged"])
        self.assertEqual(result["native_cleanup_status"], "unknown")
        self.assertTrue((self.run/result["before_record"]).is_file())
        self.assertTrue((self.run/result["after_record"]).is_file())

    def test_running_unremoved_or_foreign_container_never_releases(self):
        for change in (dict(Running=True), dict(container_removed=False), dict(container_id="b"*64),
                       dict(case_id="another-case"), dict(state_inspected=False), dict(FinishedAt="")):
            with self.subTest(change=change):
                original = deepcopy(self.cleanup)
                self.cleanup.update(change)
                self.save_owner()
                with self.assertRaisesRegex(ValueError, "stopped_and_removed"):
                    release_cache(self.case, self.run, self.wrapper)
                self.assertTrue(self.cache.exists())
                self.assertFalse((self.run/"private/cache-releases").exists())
                self.cleanup = original

    def test_mismatched_case_run_and_identity_name_are_rejected(self):
        other = self.root/"other"
        other.mkdir()
        with self.assertRaisesRegex(ValueError, "case_run_mismatch"):
            release_cache(self.case, other, self.wrapper)
        self.owner["name"] = "foreign"
        self.save_owner()
        with self.assertRaisesRegex(ValueError, "stopped_and_removed"):
            release_cache(self.case, self.run, self.wrapper)
        self.assertTrue(self.cache.exists())

    def test_symlink_anywhere_inside_cache_refuses_all_deletion(self):
        outside = self.root/"outside"
        outside.write_text("preserve")
        (self.cache.parent/"link").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "symlink"):
            release_cache(self.case, self.run, self.wrapper)
        self.assertEqual(outside.read_text(), "preserve")
        self.assertTrue(self.shader.exists())
        self.assertFalse((self.run/"private/cache-releases").exists())

    def test_symlink_ancestor_and_metadata_are_refused(self):
        alias = self.root/"alias"
        alias.symlink_to(self.run, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            release_cache({**self.case, "run_dir": str(alias)}, alias, self.wrapper)
        metadata = self.private/"cleanup.json"
        copy = self.root/"metadata.json"
        copy.write_bytes(metadata.read_bytes())
        metadata.unlink()
        metadata.symlink_to(copy)
        with self.assertRaisesRegex(ValueError, "owned_regular_file"):
            release_cache(self.case, self.run, self.wrapper)
        self.assertTrue(self.cache.exists())

    def test_hardlinks_special_files_and_mounts_are_refused(self):
        linked = self.cache.parent/"shared.dds"
        os.link(self.cache, linked)
        with self.assertRaisesRegex(ValueError, "hardlink"):
            inventory_cache(self.case, self.run, self.wrapper)
        linked.unlink()
        fifo = self.cache.parent/"pipe"
        os.mkfifo(fifo)
        with self.assertRaisesRegex(ValueError, "special_file"):
            inventory_cache(self.case, self.run, self.wrapper)
        fifo.unlink()
        with patch("auriga.apps.robocoliseum.cache._mounted_paths", return_value={self.cache.parent}):
            with self.assertRaisesRegex(ValueError, "mount_or_owner"):
                inventory_cache(self.case, self.run, self.wrapper)
        self.assertTrue(self.shader.exists())

    def test_different_owner_is_refused_without_chmod_or_privilege_fallback(self):
        with patch("auriga.apps.robocoliseum.cache.os.getuid", return_value=os.getuid()+1):
            with self.assertRaisesRegex(ValueError, "run_owner"):
                release_cache(self.case, self.run, self.wrapper)
        self.assertTrue(self.cache.exists())

    def test_failed_before_audit_does_not_delete(self):
        with patch("auriga.apps.robocoliseum.cache._write_exclusive", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                release_cache(self.case, self.run, self.wrapper)
        self.assertTrue(self.cache.exists())
        self.assertTrue(self.shader.exists())

    def test_failed_removal_reports_only_confirmed_bytes_and_preserves_audit(self):
        unlink = os.unlink
        calls = []
        def fail_second(path, **kwargs):
            calls.append(path)
            if len(calls) == 2:
                raise PermissionError("injected permission failure")
            return unlink(path, **kwargs)
        with patch("auriga.apps.robocoliseum.cache.os.unlink", side_effect=fail_second):
            result = release_cache(self.case, self.run, self.wrapper)
        self.assertEqual(result["status"], "partial_failure")
        self.assertEqual(result["removed_files"], 1)
        self.assertEqual(result["removed_bytes"], 18)
        self.assertTrue(self.cache.exists())
        self.assertTrue((self.run/result["before_record"]).is_file())
        self.assertEqual(json.loads((self.run/result["after_record"]).read_text())["status"], "partial_failure")
        self.assertIsNone(result["native_close_acknowledged"])

    def test_second_inventory_catches_mutation_before_any_delete(self):
        from auriga.apps.robocoliseum import cache
        write = cache._write_exclusive
        def change_after_audit(fd, name, value):
            write(fd, name, value)
            if name == "before.json":
                self.cache.write_bytes(b"changed")
        with patch("auriga.apps.robocoliseum.cache._write_exclusive", side_effect=change_after_audit):
            result = release_cache(self.case, self.run, self.wrapper)
        self.assertEqual(result["status"], "partial_failure")
        self.assertEqual(result["removed_files"], 0)
        self.assertTrue(self.shader.exists())

    def test_repeated_release_uses_new_audit_and_removes_zero_bytes(self):
        first = release_cache(self.case, self.run, self.wrapper)
        second = release_cache(self.case, self.run, self.wrapper)
        self.assertEqual(second["removed_files"], 0)
        self.assertEqual(second["removed_bytes"], 0)
        self.assertNotEqual(first["after_record"], second["after_record"])
        self.assertTrue((self.run/first["after_record"]).is_file())

    def test_audit_symlink_cannot_redirect_writes_or_enable_deletion(self):
        outside = self.root/"outside-audit"
        outside.mkdir()
        (self.run/"private/cache-releases").symlink_to(outside, target_is_directory=True)
        with self.assertRaises(OSError):
            release_cache(self.case, self.run, self.wrapper)
        self.assertEqual(list(outside.iterdir()), [])
        self.assertTrue(self.cache.exists())

    def test_parent_traversal_is_rejected_even_if_it_resolves_to_the_case(self):
        alias = self.run/".."/self.run.name
        with self.assertRaisesRegex(ValueError, "absolute_canonical"):
            inventory_cache(self.case, alias, self.wrapper)
        self.assertTrue(self.cache.exists())


if __name__ == "__main__":
    unittest.main()
