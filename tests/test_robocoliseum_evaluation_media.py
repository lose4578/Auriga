"""Real library indexing of nested policy artifacts and immutable native copies."""
import json
from pathlib import Path
import tempfile
import unittest

from auriga.apps.library.experiments import Catalog, register_run
from auriga.apps.library.service import Library
from auriga.apps.robocoliseum.media import archive_native_media


class MediaProjectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.archive = self.root / "archive"
        self.run = self.archive / "runs/case-one"
        self.native = self.root / "native-worktree"
        self.video = self.native / "output/benchmark/task/episode0/head.mp4"
        self.video.parent.mkdir(parents=True)
        self.video.write_bytes(b"opaque-video-fixture-not-a-decoding-test")
        register_run(self.run, category="benchmark", task="g2op_if_pick_block_color", kind="robocoliseum")
        self.case = {"case_id": "case-one", "condition": "auriga", "run_dir": str(self.run),
                     "native": {"root": str(self.native)}}

    def test_native_video_becomes_visible_without_modifying_original_or_summary(self):
        summary = self.run / "summary.json"
        summary.write_text('{"status":"completed","task_success":null}')
        before = (self.video.read_bytes(), self.video.stat().st_mtime_ns, summary.read_bytes(), summary.stat().st_mtime_ns)
        catalog = Catalog(self.archive)
        catalog.scan()
        entry = next(iter(catalog.entries.values()))
        service = Library(self.archive)
        self.assertFalse(any(value["mime_type"].startswith("video/") for value in service.assets(entry).values()))
        report = archive_native_media(self.case, self.run, native_exit_confirmed=True)
        assets = service.assets(entry)
        video_assets = [value for value in assets.values() if value["mime_type"].startswith("video/")]
        self.assertEqual(len(video_assets), 1)
        self.assertEqual(video_assets[0]["path"].read_bytes(), before[0])
        self.assertEqual(report["videos"][0]["decode_status"], "not_checked")
        self.assertEqual((self.video.read_bytes(), self.video.stat().st_mtime_ns, summary.read_bytes(), summary.stat().st_mtime_ns), before)
        media = service.media(entry)
        self.assertEqual(len(media["media"]), 1)
        self.assertTrue(any(row["content"]["videos"] for row in media["reports"]))
        report_mtime = (self.run / "native-media.json").stat().st_mtime_ns
        self.assertEqual(archive_native_media(self.case, self.run, native_exit_confirmed=True), report)
        self.assertEqual((self.run / "native-media.json").stat().st_mtime_ns, report_mtime)

    def test_active_native_or_foreign_symlink_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "confirmed_native_exit"):
            archive_native_media(self.case, self.run, native_exit_confirmed=False)
        foreign = self.root / "unrelated.mp4"
        foreign.write_bytes(b"unrelated")
        self.video.unlink()
        self.video.symlink_to(foreign)
        with self.assertRaisesRegex(ValueError, "source_symlink"):
            archive_native_media(self.case, self.run, native_exit_confirmed=True)
        self.assertFalse((self.run / "native-media.json").exists())

    def test_outer_run_owns_gateway_registered_policy_child(self):
        register_run(self.run / "policy", category="benchmark", task="g2op_if_pick_block_color", kind="workbench")
        catalog = Catalog(self.archive)
        catalog.scan()
        self.assertEqual(len(catalog.entries), 1)
        self.assertEqual(next(iter(catalog.entries.values()))["path"], self.run)

    def test_task_review_reads_bound_official_case_text_without_evaluator_rules(self):
        instruction = "Right arm picks up red block on the table"
        summary = {"status": "completed", "environment": "robocoliseum", "case_id": "case-one",
                   "task_instruction": instruction, "task_success": None}
        (self.run / "summary.json").write_text(json.dumps(summary))
        case = {"version": 1, "case_id": "case-one", "task": "g2op_if_pick_block_color", "instruction": instruction,
                "hidden_evaluator_rule": "must never be rendered"}
        (self.run / "case.json").write_text(json.dumps(case))
        catalog = Catalog(self.archive)
        catalog.scan()
        entry = next(iter(catalog.entries.values()))
        service = Library(self.archive)
        review = service.task_reviews.get(entry)
        self.assertIn(instruction, json.dumps(review))
        self.assertIn("archived_official_case_instruction", json.dumps(review))
        self.assertNotIn("must never be rendered", json.dumps(review))
        # A different case must invalidate the existing cached review as well.
        case["case_id"] = "unrelated-case"
        (self.run / "case.json").write_text(json.dumps(case))
        review = service.task_reviews.get(entry)
        self.assertNotIn(instruction, json.dumps(review))


if __name__ == "__main__":
    unittest.main()
