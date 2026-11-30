"""Retroactive W2 pruning of finished run stores (auriga.apps.robocoliseum.retro_prune)."""
from datetime import datetime, timezone
import fcntl
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from PIL import Image

from auriga.apps.evaluation.audit import _integrity_audit
from auriga.apps.robocoliseum import retro_prune
from auriga.core.contracts import canonical
from auriga.core.storage.frame_retention import ELISION_KIND, ProgressFrameRetention, elided_artifacts
from auriga.core.storage.image_archive import compact_images
from auriga.core.storage.store import Store, open_read_store

IDENTITY = dict(run_id="r", episode_id="ep", env_instance_id="env", env_generation=1)
HOLD = {"gripper": {"position_m": [0.01, 0.01], "goal_normalized": 0.0}}
OPEN = {"gripper": {"position_m": [0.0, 0.0], "goal_normalized": 1.0}}


def jpeg(label):
    """A small JPEG whose pixels depend only on the label (equal labels give equal bytes)."""
    buffer = BytesIO()
    value = hashlib.sha256(label).digest()
    Image.new("RGB", (4, 3), tuple(value[:3])).save(buffer, format="JPEG")
    return buffer.getvalue()


def oid(index):
    return f"obs-{index:032x}"


class Recording:
    """A finished case directory: policy store with observations, action events and linked scene copies."""

    def __init__(self, base, name="case", batch="batch"):
        self.run = Path(base) / batch / name
        self.root = self.run / "policy"
        self.store = Store(self.root, dict(IDENTITY))
        (self.root / "scene" / "resolved_blobs").mkdir(parents=True)
        (self.root / "manifest.json").write_text(json.dumps({"run_id": "r"}))
        (self.root / "effective_config.json").write_text(json.dumps({"storage": {"progress_frames": "full"}}))
        (self.root / "runtime.json").write_text(json.dumps(dict(status="completed", finished_at="2026-11-08T00:00:00Z",
                                                                active_action=None, pid=None)))
        (self.run / "runtime.json").write_text(json.dumps(dict(status="completed", finished_at="2026-11-08T00:00:01Z")))
        (self.root / "gateway.lock").touch()
        self.step = 0

    def obs(self, index, rgb, depth=None, left=OPEN):
        self.step += 1
        state = self.store.put_artifact(canonical({"arms": {"left": left, "right": OPEN}}).encode(),
                                        "robot_state", "application/json")
        refs = [self.store.put_artifact(jpeg(rgb), "rgb", "image/jpeg"),
                self.store.put_artifact(depth or b"depth-" + rgb, "depth", "application/x-npz")]
        for reference in refs:  # the scene import's copy, hard-linked as the runs dedupe left it
            info, path = self.store.artifact(reference)
            target = self.root / "scene" / "resolved_blobs" / info["sha256"]
            if not target.exists():
                os.link(path, target)
        identifier = oid(index)
        self.store.save("observation", identifier, dict(
            observation_id=identifier, capture_id=f"capture-{index}", sim_step=self.step, robot_state_ref=state,
            cameras=[dict(camera_id="head", width=4, height=3, rgb_ref=refs[0], depth_ref=refs[1])]))
        self.store.event("observation.available", {"observation_id": identifier})
        return identifier

    def action(self, name, frames, wait=()):
        self.store.event("action.accepted", {}, {"action_id": name})
        for steps, identifier in enumerate(frames, 1):
            self.store.event("action.progress", {"observation_id": identifier, "executed_steps": steps},
                             {"action_id": name})
        self.store.event("action.completed", {"status": "completed", "action_budget": {},
                                              "wait_observation_ids": list(wait)}, {"action_id": name})

    def standard(self):
        """Two actions: a1 has progress p1..p4 (p2 aliased, p3 a wait frame), a2 has q1, q2; then a terminal."""
        self.obs(0, b"initial")
        a1 = [self.obs(1, b"p1"), self.obs(2, b"p2"), self.obs(3, b"p3"), self.obs(4, b"p4")]
        self.store.set_state("actor_id", "obs_1", {"original": a1[1]})
        self.obs(5, b"t1")
        self.action("a1", a1, wait=[a1[2]])
        a2 = [self.obs(6, b"q1"), self.obs(7, b"t2")]
        self.action("a2", a2)
        self.obs(8, b"t2")  # terminal capture re-converts the last progress payload: shares q2's pixels
        return a1, a2

    def close(self):
        self.store.close()

    def exists(self, identifier):
        with open_read_store(self.root) as store:
            bundle = store.read("observation", identifier)
            return [store.artifact(camera[key])[1].exists() for camera in bundle["cameras"]
                    for key in ("rgb_ref", "depth_ref")]

    def elisions(self):
        with open_read_store(self.root) as store:
            return {record["observation_id"]: record for record in store.states(ELISION_KIND)}


class RetroPruneTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)

    def recording(self, **options):
        recording = Recording(self.base, **options)
        self.addCleanup(recording.close)
        return recording

    def test_dry_run_plans_exactly_what_apply_removes_and_matches_the_live_rules(self):
        recording = self.recording()
        a1, a2 = recording.standard()
        recording.close()
        before = (recording.root / "events.sqlite").read_bytes()
        dry = retro_prune.prune_run(recording.run, apply=False)
        self.assertEqual(dry["status"], "dry_run")
        self.assertEqual((recording.root / "events.sqlite").read_bytes(), before)  # dry run writes nothing
        self.assertEqual(recording.elisions(), {})
        self.assertTrue(all(recording.exists(a1[0])))
        applied = retro_prune.prune_run(recording.run, apply=True)
        self.assertEqual(applied["status"], "pruned")
        for key in ("elided_observation_ids", "elided_artifacts", "elided_by_kind", "elided_bytes", "retro_protected"):
            self.assertEqual(dry[key], applied[key], key)
        untimed = lambda report: {k: v for k, v in report["retention"].items() if not k.startswith("prune_")}
        self.assertEqual(untimed(dry), untimed(applied))
        self.assertEqual(dry["files"]["freed_bytes"], applied["files"]["measured_freed_bytes"])
        # p1, p4 and q1 go; p2 aliased, p3 a wait frame, q2 shares the terminal's pixels; non-progress frames stay
        self.assertEqual(applied["elided_observation_ids"], sorted([a1[0], a1[3], a2[0]]))
        for identifier in (a1[0], a1[3], a2[0]):
            self.assertEqual(recording.exists(identifier), [False, False])
        for identifier in (oid(0), a1[1], a1[2], oid(5), a2[1], oid(8)):
            self.assertEqual(recording.exists(identifier), [True, True])
        # the hard-linked scene copies went with their blobs, so the inodes are freed
        with open_read_store(recording.root) as store:
            for item in elided_artifacts(store).values():
                self.assertFalse((recording.root / "scene" / "resolved_blobs" / item["sha256"]).exists())
        self.assertEqual(applied["files"]["scene_hard_links"], 6)
        self.assertEqual(applied["files"]["externally_linked_inodes"], 0)
        self.assertGreater(applied["files"]["measured_freed_bytes"], 0)
        # same rows as the live retention on an identical store
        twin = Recording(self.base, name="live")
        self.addCleanup(twin.close)
        retention = ProgressFrameRetention(twin.store, twin.root / "scene", latest=lambda: oid(8))
        twin.store.event_listener = retention.on_event
        twin.standard()
        retention.flush()
        self.assertEqual({record["observation_id"]: record for record in twin.store.states(ELISION_KIND)},
                         recording.elisions())
        # the run keeps its report
        with open_read_store(recording.root) as store:
            state = store.read_state("storage_retention", "retro")
        self.assertEqual((state["status"], len(state["passes"])), ("pruned", 1))
        self.assertEqual(json.loads((recording.root / retro_prune.REPORT_NAME).read_text())["passes"][0]["status"], "pruned")

    def test_a_second_apply_changes_nothing(self):
        recording = self.recording()
        recording.standard()
        recording.close()
        self.assertEqual(retro_prune.prune_run(recording.run, apply=True)["status"], "pruned")
        files = {path: path.read_bytes() for path in recording.root.rglob("*") if path.is_file()}
        again = retro_prune.prune_run(recording.run, apply=True)
        self.assertEqual((again["status"], again["elided_artifacts"], again["declared_observations"]),
                         ("nothing_to_prune", 0, 0))
        self.assertEqual({path: path.read_bytes() for path in recording.root.rglob("*") if path.is_file()}, files)

    def test_a_run_recorded_with_exposed_only_keeps_its_live_rows_and_loses_only_the_unflushed_frames(self):
        recording = self.recording()
        (recording.root / "effective_config.json").write_text(json.dumps({"storage": {"progress_frames": "exposed_only"}}))
        retention = ProgressFrameRetention(recording.store, recording.root / "scene", latest=lambda: None)
        recording.store.event_listener = retention.on_event
        a1, a2 = recording.standard()  # a1 pruned live when a2 ended; the run ends without flush (a2 left)
        recording.store.event_listener = None
        recording.close()
        live = recording.elisions()
        self.assertEqual(set(live), {a1[0], a1[3]})
        report = retro_prune.prune_run(recording.run, apply=True)
        self.assertEqual((report["status"], report["recorded_progress_frames"]), ("pruned", "exposed_only"))
        self.assertEqual(report["elided_observation_ids"], [a2[0]])
        rows = recording.elisions()
        self.assertEqual({key: rows[key] for key in live}, live)  # live rows unchanged
        self.assertEqual(recording.exists(a2[0]), [False, False])
        self.assertEqual(retro_prune.prune_run(recording.run, apply=True)["status"], "nothing_to_prune")

    def test_retro_keeps_frames_mentioned_elsewhere_older_scene_versions_snapshots_and_closures(self):
        recording = self.recording()
        frames = [recording.obs(1, b"m"), recording.obs(2, b"v"), recording.obs(3, b"s"),
                  recording.obs(4, b"c", left=HOLD), recording.obs(5, b"h", left=HOLD), recording.obs(6, b"x")]
        recording.store.save("tool_result", "call-1", {"text": f"see {frames[0]}"})
        namespace = recording.root / "scene" / "ns"
        (namespace / "versions").mkdir(parents=True)
        (namespace / "snapshots").mkdir()
        (namespace / "versions" / f"{1:012}.json").write_text(json.dumps({"observation_ids": [frames[1]]}))
        (namespace / "versions" / f"{2:012}.json").write_text(json.dumps({"observation_ids": []}))
        (namespace / "head.json").write_text(json.dumps({"scene_version": 2}))
        sha = recording.store.artifact(recording.store.read("observation", frames[2])["cameras"][0]["depth_ref"])[0]["sha256"]
        (namespace / "snapshots" / "snapshot-1.json").write_text(json.dumps(
            {"resolved_artifacts": {"artifact:x": {"sha256": sha}}}))
        recording.action("a1", frames)
        recording.obs(7, b"terminal")
        recording.close()
        report = retro_prune.prune_run(recording.run, apply=True)
        # m mentioned in a record, v evidence of an older version, s a snapshot pixel, c a closure; h and x go
        self.assertEqual(report["elided_observation_ids"], sorted([frames[4], frames[5]]))
        self.assertEqual(report["retro_protected"]["mentioned"], 1)
        self.assertEqual((report["retro_protected"]["scene_versions"], report["retro_protected"]["scene_snapshots"]), (2, 1))

    def test_refusals_remove_nothing(self):
        excluded = self.recording(batch="staged-v1.1-AB-auriga-v3-20261110-c1-v1")
        excluded.standard()
        excluded.close()
        report = retro_prune.prune_run(excluded.run, excluded=("staged-v1.1-AB-",), apply=True)
        self.assertEqual(report["reason"], "excluded_batch")
        self.assertEqual(excluded.elisions(), {})
        disguised = self.recording(name="b-agent2act-with-store")
        disguised.standard()
        disguised.close()
        (disguised.run / "case.json").write_text(json.dumps({"condition": "agent2act"}))
        self.assertEqual(retro_prune.prune_run(disguised.run, apply=True)["reason"], "baseline_framework")
        self.assertEqual(disguised.elisions(), {})
        baseline = self.base / "batch" / "b-agent2act-case"
        baseline.mkdir(parents=True)
        (baseline / "policy.jsonl").write_text("")
        self.assertEqual(retro_prune.prune_run(baseline, apply=True)["reason"], "no_auriga_policy_store")
        for name, change, reason in (
                ("running", lambda r: (r.root / "runtime.json").write_text(json.dumps(dict(status="running"))),
                 "policy_runtime_not_terminal"),
                ("alive", lambda r: (r.root / "runtime.json").write_text(json.dumps(dict(
                    status="completed", finished_at="x", active_action=None, pid=os.getpid()))), "policy_runtime_not_terminal"),
                ("interrupted-without-case", lambda r: ((r.root / "runtime.json").write_text(json.dumps(dict(
                    status="completed", finished_at="x", active_action="action-x"))), (r.run / "runtime.json").unlink()),
                 "policy_runtime_not_terminal"),
                ("case", lambda r: (r.run / "runtime.json").write_text(json.dumps(dict(status="running"))),
                 "case_runtime_not_finished"),
                ("unknown-without-case", lambda r: ((r.root / "runtime.json").write_text(json.dumps(dict(
                    status="unknown", finished_at="x", active_action=None))), (r.run / "runtime.json").unlink()),
                 "policy_runtime_not_terminal"),
                ("scene", lambda r: ((r.root / "scene" / "ns").mkdir(), (r.root / "scene" / "ns" / "head.json").write_text("{")),
                 "scene_evidence_unreadable"),
                ("dedupe", lambda r: (r.root / "scene" / "resolved_blobs" / "x.lnk-tmp").write_text(""),
                 "scene_blob_dedupe_in_progress")):
            recording = self.recording(name=name)
            a1, _ = recording.standard()
            recording.close()
            change(recording)
            report = retro_prune.prune_run(recording.run, apply=True)
            self.assertEqual((report["status"], report["reason"]), ("refused", reason), name)
            self.assertEqual(recording.elisions(), {}, name)
            self.assertEqual(recording.exists(a1[0]), [True, True], name)

    def test_a_live_pid_counts_only_when_it_started_before_the_run_finished(self):
        pid = os.getpid()
        started = retro_prune._process_started_at(pid)
        self.assertIsNotNone(started)
        stamp = lambda seconds: datetime.fromtimestamp(seconds, timezone.utc).isoformat().replace("+00:00", "Z")
        self.assertTrue(retro_prune._alive(pid, stamp(started + 60)))   # still the recorded process
        self.assertFalse(retro_prune._alive(pid, stamp(started - 60)))  # pid reused after the run ended
        self.assertTrue(retro_prune._alive(pid, None))                  # no finish time: assume alive
        with mock.patch.object(retro_prune, "_process_started_at", return_value=None):
            self.assertTrue(retro_prune._alive(pid, stamp(started - 60)))  # unreadable: fail closed
        recording = self.recording()
        recording.standard()
        recording.close()
        (recording.root / "runtime.json").write_text(json.dumps(dict(
            status="completed", finished_at=stamp(started - 60), active_action=None, pid=pid)))
        self.assertEqual(retro_prune.prune_run(recording.run, apply=True)["status"], "pruned")

    def test_an_interrupted_action_of_a_finished_case_is_accepted_and_its_frames_stay(self):
        recording = self.recording()
        a1, a2 = recording.standard()
        recording.store.event("action.accepted", {}, {"action_id": "a3"})
        moving = recording.obs(9, b"moving")
        recording.store.event("action.progress", {"observation_id": moving, "executed_steps": 1}, {"action_id": "a3"})
        recording.close()
        (recording.root / "runtime.json").write_text(json.dumps(dict(
            status="completed", finished_at="x", active_action="a3", pid=None)))
        report = retro_prune.prune_run(recording.run, apply=True)
        self.assertEqual((report["status"], report["interrupted_action"]), ("pruned", "a3"))
        self.assertEqual(report["elided_observation_ids"], sorted([a1[0], a1[3], a2[0]]))
        self.assertEqual(recording.exists(moving), [True, True])

    def test_a_held_gateway_lock_or_unreadable_artifact_row_refuses(self):
        recording = self.recording()
        a1, _ = recording.standard()
        recording.close()
        with (recording.root / "gateway.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertEqual(retro_prune.prune_run(recording.run, apply=True)["reason"], "gateway_lock_held")
        store = Store(recording.root, dict(IDENTITY))
        bundle = store.read("observation", a1[0])
        with store.db:
            store.db.execute("DELETE FROM artifacts WHERE id=?", (bundle["cameras"][0]["depth_ref"].removeprefix("artifact:"),))
        store.close()
        self.assertEqual(retro_prune.prune_run(recording.run, apply=True)["reason"], "observation_evidence_unreadable")
        self.assertEqual(recording.exists(a1[3]), [True, True])
        self.assertEqual(recording.elisions(), {})

    def test_declared_before_unlinked_and_a_failed_unlink_never_leaves_an_undeclared_gap(self):
        recording = self.recording()
        a1, _ = recording.standard()
        recording.close()
        real = os.unlink
        seen = []

        def unlink(path, *args, **kwargs):
            if recording.root not in Path(path).parents:  # temporary directories
                return real(path, *args, **kwargs)
            if not seen:
                seen.append(sorted(recording.elisions()))  # rows are committed before the first unlink
            if Path(path).parent.name == "blobs" and len(seen) == 1 and "fail" not in seen:
                seen.append("fail")
                raise PermissionError("busy")
            return real(path, *args, **kwargs)
        with mock.patch("auriga.apps.robocoliseum.retro_prune.os.unlink", unlink):
            report = retro_prune.prune_run(recording.run, apply=True)
        self.assertEqual(seen[0], sorted([a1[0], a1[3], oid(6)]))
        self.assertEqual((report["status"], report["artifacts_still_present"]), ("pruned_with_errors", 1))
        with open_read_store(recording.root) as store:
            elided = elided_artifacts(store)
            for bundle in store.records("observation"):
                for camera in bundle["cameras"]:
                    for key in ("rgb_ref", "depth_ref"):
                        info, path = store.artifact(camera[key])
                        if not path.exists():
                            self.assertIn(info["artifact_id"], elided)
                        else:
                            self.assertNotIn(info["artifact_id"], elided)
        # the next pass finishes the remaining file
        self.assertEqual(retro_prune.prune_run(recording.run, apply=True)["elided_artifacts"], 1)

    def test_external_links_are_reported_not_counted_as_freed(self):
        recording = self.recording()
        a1, _ = recording.standard()
        info, path = recording.store.artifact(recording.store.read("observation", a1[0])["cameras"][0]["rgb_ref"])
        os.link(path, self.base / "elsewhere")
        recording.close()
        report = retro_prune.prune_run(recording.run, apply=True)
        self.assertEqual(report["files"]["externally_linked_inodes"], 1)
        self.assertEqual(report["files"]["measured_freed_bytes"], report["files"]["freed_bytes"])
        self.assertTrue((self.base / "elsewhere").exists())

    def test_audit_view_and_compaction_accept_the_pruned_store(self):
        recording = self.recording()
        a1, _ = recording.standard()
        recording.close()
        retro_prune.prune_run(recording.run, apply=True)
        with open_read_store(recording.root) as store:
            audit = _integrity_audit(recording.root, store)
            self.assertTrue(audit["passed"], audit["failures"])
            self.assertEqual((audit["elided_artifacts"], audit["elided_by_kind"], audit["original_bytes_complete"]),
                             (6, {"depth": 3, "rgb": 3}, False))
            view = store.observation_view(store.read("observation", a1[0]))["cameras"][0]
            self.assertEqual(view["image_storage"], dict(retained=False, reason="progress_frame_not_exposed"))
            self.assertEqual(view["depth_storage"], dict(retained=False, reason="progress_frame_not_exposed"))
        store = Store(recording.root, dict(IDENTITY))
        self.addCleanup(store.close)
        self.assertEqual(compact_images(store)["elided_skipped"], 3)
        audit = _integrity_audit(recording.root, store)
        self.assertTrue(audit["passed"], audit["failures"])
        self.assertEqual(audit["elided_artifacts"], 6)

    def test_cli_batch_reports_each_case(self):
        recording = self.recording()
        recording.standard()
        recording.close()
        (self.base / "batch" / "b-pyrualean-case").mkdir()
        out = self.base / "out"
        with mock.patch("builtins.print"):
            code = retro_prune.main(["--batch", str(self.base / "batch"), "--out", str(out)])
        self.assertEqual(code, 0)
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["by_status"], {"dry_run": 1, "refused": 1})
        self.assertEqual(recording.elisions(), {})


if __name__ == "__main__":
    unittest.main()
