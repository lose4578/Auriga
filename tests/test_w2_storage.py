"""W2 run-storage switches: default off, no model-visible change, replayable when on."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from auriga.apps.evaluation.audit import _integrity_audit
from auriga.apps.replay import g2_tool_replay as replay
from auriga.core.config import Config, ConfigError
from auriga.core.contracts import canonical
from auriga.core.storage.frame_retention import ELISION_KIND, ProgressFrameRetention, elided_artifacts, install
from auriga.core.storage.image_archive import compact_images
from auriga.core.storage.store import Store
from auriga.perception.scene.store import SceneStore
from auriga.robot.backends.robocoliseum import RobotBackend
from auriga.robot.backends.robocoliseum.observation import convert
from auriga.robot.backends.robocoliseum.protocol import Bridge, formal_payload
from auriga.runtime.harness import Harness
from test_g2_tool_replay import IDENTITY as REPLAY_IDENTITY, native_request, row, synthetic_run
from test_robocoliseum_backend import Kinematics
from test_robocoliseum_protocol import command, request

PROFILE = "rgbd_proprio_calibrated_v1"
IDENTITY = dict(run_id="r", episode_id="ep", env_instance_id="env", env_generation=1)


def frame(index):
    """A native request whose RGB and depth differ per index (``request`` repeats one frame)."""
    value = request()
    buffer = BytesIO()
    Image.new("RGB", (4, 3), (index * 37 % 256, 40, 200)).save(buffer, format="JPEG")
    for name in ("head", "hand_left", "hand_right"):
        value["params"]["images"][name]["image_data"] = buffer.getvalue()
        value["params"]["images"][name + "_depth"]["image_data"] = np.full((3, 4), 1000 + index, dtype="<u2").tobytes()
    value["params"]["states"]["arm_joint_states"] = [0.] * 14
    return value


class ConfigTests(unittest.TestCase):
    def test_defaults_are_off_and_cadence_requires_exposed_only(self):
        storage = Config().storage
        self.assertEqual((storage.scene_blob_links, storage.progress_frames, storage.progress_frame_keep_every_rows,
                          storage.reuse_depth_conversion), (False, "full", 0, False))
        self.assertTrue(Config().robocoliseum.terminal_hold_need_depth)
        with self.assertRaisesRegex(ConfigError, "progress_frame_keep_every_rows_requires_exposed_only"):
            Config.from_dict({"storage": {"progress_frame_keep_every_rows": 10}})
        Config.from_dict({"storage": {"progress_frames": "exposed_only", "progress_frame_keep_every_rows": 10}})


class SceneBlobLinkTests(unittest.TestCase):
    def stores(self, links):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        store = Store(Path(directory.name) / "policy", dict(IDENTITY))
        self.addCleanup(store.close)
        scene = SceneStore(store.root / "scene", store.resolve_artifact, store.put_artifact,
                           artifact_file=store.artifact_file if links else None)
        return store, scene

    def test_link_mode_resolves_the_same_closure_without_a_second_copy(self):
        results = {}
        for links in (False, True):
            store, scene = self.stores(links)
            image = store.put_artifact(b"\xff\xd8 jpeg bytes", "rgb", "image/jpeg")
            nested = store.put_artifact(canonical({"inner": image}).encode(), "robot_state", "application/json")
            results[links] = scene.closure({"state": nested})
            for reference in (image, nested):
                info, blob = store.artifact(reference)
                copy = scene.root / "resolved_blobs" / info["sha256"]
                self.assertEqual(copy.read_bytes(), blob.read_bytes())
                self.assertEqual(os.path.samefile(copy, blob), links)
            self.assertEqual(scene.closure({"again": image}), {image: results[links][image]})  # idempotent
        self.assertEqual(results[False], results[True])

    def test_link_mode_detects_conflicts_and_copies_when_linking_fails(self):
        store, scene = self.stores(True)
        image = store.put_artifact(b"pixels", "rgb", "image/jpeg")
        info, _ = store.artifact(image)
        target = scene.root / "resolved_blobs" / info["sha256"]
        target.parent.mkdir(parents=True)
        target.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "immutable_artifact_conflict"):
            scene.closure([image])
        target.unlink()
        real_link = os.link
        with mock.patch("auriga.perception.scene.store.os.link",
                        side_effect=lambda source, destination: (_ for _ in ()).throw(OSError(18, "EXDEV"))
                        if Path(source) == store.blobs / info["sha256"] else real_link(source, destination)):
            scene.closure([image])
        self.assertEqual(target.read_bytes(), b"pixels")
        self.assertFalse(os.path.samefile(target, store.blobs / info["sha256"]))


class DepthReuseTests(unittest.TestCase):
    def test_reused_archive_is_identical_and_new_bytes_recompress(self):
        payload = formal_payload(frame(1))
        payload["capture_id"] = "corobot-capture-1"
        cache = {}
        with tempfile.TemporaryDirectory() as directory:
            plain = convert(payload, Path(directory) / "plain", profile=PROFILE, model={"joints": []})
            first = convert(payload, Path(directory) / "a", profile=PROFILE, model={"joints": []}, depth_cache=cache)
            with mock.patch("auriga.robot.backends.robocoliseum.observation.np.savez_compressed") as compress:
                again = convert(payload, Path(directory) / "b", profile=PROFILE, model={"joints": []}, depth_cache=cache)
            compress.assert_not_called()
            for left, middle, right in zip(plain["cameras"], first["cameras"], again["cameras"]):
                self.assertEqual({k: v for k, v in left.items() if k not in ("depth_path", "rgb_path")},
                                 {k: v for k, v in right.items() if k not in ("depth_path", "rgb_path")})
                for one in (middle, right):
                    with np.load(left["depth_path"]) as a, np.load(one["depth_path"]) as b:
                        self.assertTrue(np.array_equal(a["depth"], b["depth"]) and np.array_equal(a["valid"], b["valid"]))
                self.assertEqual(Path(middle["depth_path"]).read_bytes(), Path(right["depth_path"]).read_bytes())
                # savez_compressed stamps the fixed zip default time: reuse is byte-identical to off
                self.assertEqual(Path(left["depth_path"]).read_bytes(), Path(right["depth_path"]).read_bytes())
            other = formal_payload(frame(2))
            other["capture_id"] = "corobot-capture-2"
            changed = convert(other, Path(directory) / "c", profile=PROFILE, model={"joints": []}, depth_cache=cache)
            with np.load(changed["cameras"][0]["depth_path"]) as archive:
                self.assertAlmostEqual(float(archive["depth"][0, 0]), 1.002, places=5)


class HoldDepthTests(unittest.TestCase):
    def test_hold_replies_follow_the_switch_and_action_rows_keep_need_depth(self):
        for need_depth in (True, False):
            config = Config.from_dict({"robocoliseum": {"terminal_hold_need_depth": need_depth}})
            bridge = Bridge(); bridge.connect(); bridge.receive(request())
            self.addCleanup(bridge.close)
            with tempfile.TemporaryDirectory() as directory:
                RobotBackend(config=config, run_dir=directory, bridge=bridge, kinematics=Kinematics())
            with ThreadPoolExecutor() as pool:
                stepped = pool.submit(bridge.step, command(), timeout_s=5)
                self.assertTrue(bridge.next_command()["result"]["need_depth"])
                bridge.mark_sent(); bridge.receive(request()); stepped.result(timeout=5)
            self.assertTrue(bridge.begin_hold(command(), 3))
            self.assertIs(bridge.next_command()["result"]["need_depth"], need_depth)
            # The audit counts native hold replies that still carried depth.
            reply = request()
            if not need_depth:
                for name in [name for name in reply["params"]["images"] if name.endswith("_depth")]:
                    del reply["params"]["images"][name]
            bridge.mark_sent(); bridge.receive(reply)
            self.assertEqual((bridge.hold_rows, bridge.hold_depth_replies), (1, 1 if need_depth else 0))


class RetentionIntegrationTests(unittest.TestCase):
    """Registry -> Harness -> G2 bridge with storage.progress_frames='exposed_only'."""

    def harness(self, **storage):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
            'features': {'observation_profile': PROFILE, 'external_perception': False, 'object_table': False,
                         'scene3d': False, 'completion_guidance': 'none', 'default_task_notes': False},
            'storage': storage})
        bridge = Bridge(); bridge.connect(); bridge.receive(frame(0))
        backend = RobotBackend(config=config, run_dir=Path(directory.name)/'robot', bridge=bridge, kinematics=Kinematics())
        store = Store(Path(directory.name)/'store', dict(IDENTITY))
        (store.root / "manifest.json").write_text(json.dumps({"run_id": "r"}))
        self.addCleanup(store.close); self.addCleanup(backend.close)
        harness = Harness(store, backend, config=config)
        install(harness, config)  # what the Workbench does after building its Harness
        backend.on_episode_end = harness._native_progress
        harness.start()
        self.counter = 0
        return harness

    def act(self, harness, rows, during=None):
        self.counter += 1
        plan = harness.invoke('robot_action', dict(mode='preview', observation_id=harness.latest['observation_id'],
                              command=command(rows)), {'tool_call_id': f'preview-{self.counter}'}, role='actor').data
        with ThreadPoolExecutor() as pool:
            future = pool.submit(harness.invoke, 'robot_action', dict(mode='execute', plan_id=plan['plan_id']),
                                 {'tool_call_id': f'execute-{self.counter}'}, role='actor')
            for index in range(rows):
                harness.robot.bridge.next_command(); harness.robot.bridge.mark_sent()
                harness.robot.bridge.receive(frame(100 * self.counter + index))
                if during is not None and index == 0:
                    import time
                    deadline = time.monotonic() + 5
                    while not any(value.get("status") == "running" and (value.get("progress") or {}).get("observation_id")
                                  for value in list(harness.states.values())) and time.monotonic() < deadline:
                        time.sleep(.005)
                    during(harness)
            return future.result(timeout=10).data['receipt']

    def progress_ids(self, harness):
        return [event["payload"]["observation_id"] for event in harness.store.events_by_type(["action.progress"], limit=1000)]

    def test_off_keeps_every_frame_and_writes_no_elision(self):
        harness = self.harness()
        self.assertIsNone(harness.frame_retention)
        self.assertIsNone(harness.scene.artifact_file)
        self.assertIsNone(harness.store.event_listener)
        self.act(harness, 3)
        self.act(harness, 1)
        self.assertEqual(harness.store.states(ELISION_KIND), [])
        self.assertTrue(all(harness.store.artifact(ref)[1].exists() for o in harness.store.records("observation")
                            for c in o["cameras"] for ref in (c["rgb_ref"], c["depth_ref"])))

    def test_exposed_only_prunes_the_previous_action_and_keeps_exposed_terminal_and_latest(self):
        harness = self.harness(progress_frames='exposed_only', scene_blob_links=True, reuse_depth_conversion=True)
        exposed = []

        def read_status(harness):  # a concurrent status read during motion aliases a progress id
            running = [value for value in harness.states.values() if value.get("status") == "running"]
            identifier = running[0]["progress"]["observation_id"]
            harness.actor_presentation.present_identifiers(identifier)
            exposed.append(identifier)
        first = self.act(harness, 4, during=read_status)
        progress = self.progress_ids(harness)
        self.assertEqual(len(progress), 4)
        self.assertEqual(harness.store.states(ELISION_KIND), [])  # deferred by one action
        second = self.act(harness, 2)
        elisions = {record["observation_id"]: record for record in harness.store.states(ELISION_KIND)}
        # Row 1 was exposed; row 4 shares its pixels with the terminal capture of the same payload.
        self.assertEqual(sorted(elisions), sorted(progress[1:3]))
        self.assertNotIn(exposed[0], elisions)
        for identifier, record in elisions.items():
            self.assertEqual(record["reason"], "progress_frame_not_exposed")
            self.assertEqual(sorted(item["kind"] for item in record["artifacts"]), ["depth"] * 3 + ["rgb"] * 3)
            bundle = harness.store.read("observation", identifier)
            for camera in bundle["cameras"]:
                for key in ("rgb_ref", "depth_ref"):
                    info, path = harness.store.artifact(camera[key])
                    self.assertFalse(path.exists())
                    self.assertFalse((harness.scene.root / "resolved_blobs" / info["sha256"]).exists())
            self.assertTrue(harness.store.resolve_artifact(bundle["robot_state_ref"]))
            view = harness.store.observation_view(bundle)
            self.assertEqual(view["cameras"][0]["image_storage"], dict(retained=False, reason="progress_frame_not_exposed"))
        for receipt in (first, second):  # terminal frames and their scene links stay
            bundle = harness.store.read("observation", receipt["result_observation_id"])
            for camera in bundle["cameras"]:
                info, path = harness.store.artifact(camera["depth_ref"])
                self.assertTrue(os.path.samefile(path, harness.scene.root / "resolved_blobs" / info["sha256"]))
        # The three fixture cameras share one frame: one artifact per kind and row.
        self.assertEqual(len(elided_artifacts(harness.store)), 4)
        audit = _integrity_audit(harness.store.root, harness.store)
        self.assertTrue(audit["passed"], audit["failures"])
        self.assertEqual((audit["elided_artifacts"], audit["elided_by_kind"], audit["original_bytes_complete"]),
                         (4, {"depth": 2, "rgb": 2}, False))
        report = harness.frame_retention.flush()  # run stop: the last action's progress frames
        self.assertEqual(report["elided_observations"], 3)
        self.assertEqual(report["kept_exposed"], 1)
        self.assertGreaterEqual(report["shared_artifacts"], 2)

    def test_a_storage_fault_never_reaches_the_action_reply(self):
        harness = self.harness(progress_frames='exposed_only')
        self.act(harness, 2)
        with mock.patch.object(harness.frame_retention, "_index", side_effect=OSError("disk")):
            receipt = self.act(harness, 1)
        self.assertEqual(receipt["status"], "completed")
        self.assertEqual(harness.frame_retention.report["failures"], 1)
        self.assertEqual(len(harness.store.events_by_type(["storage.frame_retention_failed"])), 1)

    def test_cadence_keeps_every_kth_row(self):
        harness = self.harness(progress_frames='exposed_only', progress_frame_keep_every_rows=2)
        self.act(harness, 4)
        progress = self.progress_ids(harness)
        harness.frame_retention.flush()
        elided = {record["observation_id"] for record in harness.store.states(ELISION_KIND)}
        self.assertEqual(elided, {progress[0], progress[2]})  # rows 2 and 4 kept (row 4 also shared)


    def test_compaction_after_pruning_skips_elided_frames(self):
        harness = self.harness(progress_frames='exposed_only')
        self.act(harness, 3)
        self.act(harness, 1)
        harness.frame_retention.flush()
        elided = elided_artifacts(harness.store)
        self.assertTrue(elided)
        result = compact_images(harness.store)
        self.assertEqual(result["elided_skipped"], sum(1 for item in elided.values() if item["kind"] == "rgb"))
        audit = _integrity_audit(harness.store.root, harness.store)
        self.assertTrue(audit["passed"], audit["failures"])
        self.assertEqual(audit["elided_artifacts"], len(elided))


HOLD = {"gripper": {"position_m": [0.01, 0.01], "goal_normalized": 0.0}}
OPEN = {"gripper": {"position_m": [0.0, 0.0], "goal_normalized": 1.0}}


class RetentionUnitTests(unittest.TestCase):
    """ProgressFrameRetention on a real Store with hand-made observation records."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Store(Path(directory.name) / "policy", dict(IDENTITY))
        self.addCleanup(self.store.close)
        self.scene_root = self.store.root / "scene"
        self.scene_root.mkdir()
        self.step = 0

    def retention(self, **options):
        options.setdefault("exclusive", threading.Lock())
        return ProgressFrameRetention(self.store, self.scene_root, latest=lambda: None, **options)

    def obs(self, name, rgb, depth=None, left=OPEN):
        self.step += 1
        state = self.store.put_artifact(canonical({"arms": {"left": left, "right": OPEN}}).encode(),
                                        "robot_state", "application/json")
        camera = dict(camera_id="head", rgb_ref=self.store.put_artifact(rgb, "rgb", "image/jpeg"),
                      depth_ref=self.store.put_artifact(depth or b"depth-" + rgb, "depth", "application/x-npz"))
        self.store.save("observation", name, dict(observation_id=name, capture_id="capture-" + name,
                                                  sim_step=self.step, robot_state_ref=state, cameras=[camera]))
        return name

    def missing_without_record(self):
        records = {record["observation_id"]: record for record in self.store.states(ELISION_KIND)}
        result = []
        for entry in self.store.record_page("observation", after=0, limit=1000)["entries"]:
            identifier, bundle = entry["id"], entry["value"]
            for camera in bundle["cameras"]:
                for key in ("rgb_ref", "depth_ref"):
                    info, path = self.store.artifact(camera[key])
                    listed = {item["artifact_id"] for item in (records.get(identifier) or {}).get("artifacts") or []}
                    if not path.exists() and info["artifact_id"] not in listed:
                        result.append((identifier, key))
        return result

    def test_an_artifact_shared_across_actions_is_declared_for_every_observation(self):
        retention = self.retention()
        first = [self.obs("p1", b"X"), self.obs("p2", b"Y")]
        retention.action_finished("a1", [(first[0], 1), (first[1], 2)])
        second = [self.obs("q1", b"X"), self.obs("q2", b"Z")]
        retention.action_finished("a2", [(second[0], 1), (second[1], 2)])  # prunes a1: X is still used by q1
        self.assertEqual(sorted(record["observation_id"] for record in self.store.states(ELISION_KIND)), ["p2"])
        self.assertEqual(self.missing_without_record(), [])
        retention.action_finished("a3", [])                                 # prunes a2: X goes now
        records = {record["observation_id"]: record for record in self.store.states(ELISION_KIND)}
        self.assertEqual(sorted(records), ["p1", "p2", "q1", "q2"])
        self.assertEqual(records["p1"]["action_id"], "a1")
        self.assertEqual(self.missing_without_record(), [])
        view = self.store.observation_view(self.store.read("observation", "p1"))
        self.assertEqual(view["cameras"][0]["image_storage"]["retained"], False)
        self.assertEqual(view["cameras"][0]["depth_storage"]["retained"], False)

    def test_depth_only_elision_is_marked_in_the_view(self):
        retention = self.retention()
        self.obs("kept", b"same-rgb", b"d-kept")
        progress = self.obs("p1", b"same-rgb", b"d-p1")
        retention.action_finished("a1", [(progress, 1)])
        retention.flush()
        camera = self.store.observation_view(self.store.read("observation", progress))["cameras"][0]
        self.assertNotIn("image_storage", camera)  # the RGB file is shared with a kept frame
        self.assertEqual(camera["depth_storage"], dict(retained=False, reason="progress_frame_not_exposed"))

    def test_a_failed_declaration_removes_nothing(self):
        retention = self.retention()
        progress = self.obs("p1", b"X")
        retention.action_finished("a1", [(progress, 1)])
        with mock.patch.object(self.store, "set_states", side_effect=OSError("disk full")):
            retention.flush()
        self.assertEqual(self.store.states(ELISION_KIND), [])
        self.assertEqual(self.missing_without_record(), [])
        bundle = self.store.read("observation", progress)
        self.assertTrue(self.store.artifact(bundle["cameras"][0]["rgb_ref"])[1].exists())
        events = self.store.events_by_type(["storage.frame_retention_failed"])
        self.assertEqual([(event["payload"]["action_id"], event["payload"]["error_type"]) for event in events],
                         [("a1", "OSError")])

    def test_a_failed_unlink_never_leaves_an_undeclared_gap(self):
        retention = self.retention()
        progress = self.obs("p1", b"X")
        retention.action_finished("a1", [(progress, 1)])
        real = Path.unlink
        calls = []

        def unlink(path, missing_ok=False):
            calls.append(path)
            if len(calls) == 3:  # rgb blob, rgb scene copy, then the depth blob fails
                raise PermissionError("busy")
            return real(path, missing_ok=missing_ok)
        with mock.patch.object(Path, "unlink", unlink):
            retention.flush()
        self.assertEqual(self.missing_without_record(), [])
        record = self.store.read_state(ELISION_KIND, progress)
        self.assertEqual([item["kind"] for item in record["artifacts"]], ["rgb"])  # corrected to what was removed
        self.assertEqual(retention.report["failures"], 1)

    def test_scene_evidence_and_held_perception_frames_stay(self):
        memory = dict(tables=[dict(observation_id="table")], carried={}, arms={})
        retention = self.retention(held_memory=lambda: memory)
        frames = [self.obs("open", b"A"), self.obs("closure", b"B", left=HOLD), self.obs("held", b"C", left=HOLD),
                  self.obs("evidence", b"D"), self.obs("table", b"E")]
        namespace = self.scene_root / "ns"
        (namespace / "versions").mkdir(parents=True)
        (namespace / "versions" / f"{1:012}.json").write_text(json.dumps({"observation_ids": ["evidence"]}))
        (namespace / "head.json").write_text(json.dumps({"scene_version": 1}))
        retention.action_finished("a1", [(name, index + 1) for index, name in enumerate(frames)])
        retention.flush()
        self.assertEqual(sorted(record["observation_id"] for record in self.store.states(ELISION_KIND)), ["held", "open"])
        self.assertEqual(retention.report["kept_evidence"], 3)

    def test_unreadable_scene_evidence_fails_closed(self):
        retention = self.retention()
        progress = self.obs("p1", b"X")
        (self.scene_root / "ns").mkdir()
        (self.scene_root / "ns" / "head.json").write_text(json.dumps({"scene_version": 3}))  # version file missing
        retention.action_finished("a1", [(progress, 1)])
        retention.flush()
        self.assertEqual(self.store.states(ELISION_KIND), [])
        self.assertEqual(retention.report["failures"], 1)

    def test_a_busy_robot_lock_defers_pruning(self):
        lock = threading.Lock()
        retention = self.retention(exclusive=lock)
        progress = self.obs("p1", b"X")
        retention.action_finished("a1", [(progress, 1)])
        with lock:  # a capture is being published
            retention.action_finished("a2", [])
            self.assertEqual(retention.flush()["deferred"], 2)
        self.assertEqual(self.store.states(ELISION_KIND), [])
        retention.action_finished("a3", [])
        self.assertEqual([record["observation_id"] for record in self.store.states(ELISION_KIND)], ["p1"])

    def test_store_events_drive_retention(self):
        retention = self.retention()
        self.store.event_listener = retention.on_event
        frames = [self.obs("p1", b"X"), self.obs("w1", b"W")]
        for action in ("a1", "a2"):
            self.store.event("action.accepted", {}, {"action_id": action})
            if action == "a1":
                for index, name in enumerate(frames):
                    self.store.event("action.progress", {"observation_id": name, "executed_steps": index + 1},
                                     {"action_id": action})
            self.store.event("action.completed", {"status": "completed", "action_budget": {},
                                                  "wait_observation_ids": ["w1"] if action == "a1" else []},
                             {"action_id": action})
        self.assertEqual([record["observation_id"] for record in self.store.states(ELISION_KIND)], ["p1"])
        self.assertEqual(retention.report["actions"], 2)

    def test_put_artifact_rewrites_a_blob_removed_during_the_put(self):
        reference = self.store.put_artifact(b"pixels", "rgb", "image/jpeg")
        info, path = self.store.artifact(reference)
        path.unlink()
        real = Path.exists
        state = dict(first=True)

        def exists(candidate):
            if candidate == path and state["first"]:  # the dedup check saw the blob just before a prune removed it
                state["first"] = False
                return True
            return real(candidate)
        with mock.patch.object(Path, "exists", exists):
            self.assertEqual(self.store.put_artifact(b"pixels", "rgb", "image/jpeg"), reference)
        self.assertEqual(path.read_bytes(), b"pixels")

    def test_install_with_defaults_changes_nothing(self):
        harness = mock.Mock(config=Config(), store=self.store, scene=mock.Mock(artifact_file=None))
        self.assertIsNone(install(harness))
        self.assertIsNone(harness.frame_retention)
        self.assertIsNone(harness.scene.artifact_file)
        self.assertIsNone(self.store.event_listener)


class PrunedReplayTests(unittest.TestCase):
    def recording(self, elide):
        """Synthetic recording; ``elide`` maps capture index -> kinds whose files are removed."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.native = [native_request(index, done=index == 4) for index in (1, 2, 3, 4)]
        root = synthetic_run(temporary.name, self.native, [row(.1), row(.2), row(.3)])
        store = Store(root / "policy", dict(REPLAY_IDENTITY))
        for index, kinds in elide.items():
            identifier = f"obs-{index:032x}"
            bundle = store.read("observation", identifier)
            removed = []
            for camera in bundle["cameras"]:
                for key, kind in (("rgb_ref", "rgb"), ("depth_ref", "depth")):
                    if kind in kinds:
                        info, path = store.artifact(camera[key])
                        path.unlink(missing_ok=True)  # the synthetic cameras share one frame
                        removed.append(dict(camera_id=camera["camera_id"], kind=kind, artifact_id=info["artifact_id"],
                                            sha256=info["sha256"], byte_size=info["byte_size"], mime_type=info["mime_type"]))
            store.set_state(ELISION_KIND, identifier, dict(observation_id=identifier, capture_id=bundle["capture_id"],
                                                           reason="progress_frame_not_exposed", artifacts=removed))
        store.close()
        recording = replay.Recording(root)
        self.addCleanup(recording.close)
        return recording

    def test_unpruned_recording_keeps_the_previous_diagnostics(self):
        _, diagnostics = replay.build_requests(self.recording({}))
        self.assertNotIn("substituted", diagnostics)

    def test_elided_capture_takes_nearest_retained_rgb_and_depth(self):
        recording = self.recording({2: ("rgb", "depth")})
        rebuilt, diagnostics = replay.build_requests(recording)
        substituted = diagnostics["substituted"]
        self.assertEqual((substituted["rgb_nearest"], substituted["depth_nearest"], substituted["captures_substituted"]),
                         (3, 3, 1))
        self.assertEqual(substituted["captures"][0]["cameras"][0]["source_capture"], "corobot-capture-1")
        exact, _ = replay.build_requests(self.recording({}))
        for name in replay.CAMERAS:
            self.assertEqual(rebuilt[1]["params"]["images"][name]["image_data"], exact[0]["params"]["images"][name]["image_data"])
            self.assertEqual(rebuilt[1]["params"]["images"][name + "_depth"]["image_data"],
                             exact[0]["params"]["images"][name + "_depth"]["image_data"])
        for index in (0, 2, 3):  # untouched captures, and robot state everywhere, stay exact
            self.assertEqual(rebuilt[index], exact[index])
        self.assertEqual(rebuilt[1]["params"]["states"], exact[1]["params"]["states"])
        self.assertEqual(rebuilt[1]["params"]["images"]["head"]["calibration"], exact[1]["params"]["images"]["head"]["calibration"])

    def test_depth_without_any_retained_frame_is_zero_of_the_recorded_shape(self):
        recording = self.recording({index: ("depth",) for index in (1, 2, 3, 4)})
        rebuilt, diagnostics = replay.build_requests(recording)
        self.assertEqual(diagnostics["substituted"]["depth_zero"], 12)
        depth = rebuilt[0]["params"]["images"]["head_depth"]
        self.assertEqual((depth["image_data"], depth["width"], depth["height"]), (bytes(2 * 6 * 8), 8, 6))
        payload = formal_payload(rebuilt[0])
        payload["capture_id"] = "corobot-capture-1"
        with tempfile.TemporaryDirectory() as directory:
            raw = convert(payload, directory, profile=PROFILE, model={"joints": []})
        self.assertTrue(raw["cameras"][0]["depth_available"])

    def test_guard_counts_reads_of_elided_observations(self):
        class FakeStore:
            def read(self, kind, identifier):
                return {"observation_id": identifier}
        class FakeHarness:
            latest = {"observation_id": "obs-elided"}
            def current_observation(self):
                return self.latest
        class FakePresentation:
            def _id_alias(self, value, prefix="id"):
                return "obs_1"
        class FakeScene:
            def observation(self, identity, observation_id):
                return {}
        modules = {"auriga.core.storage.store": mock.Mock(Store=FakeStore),
                   "auriga.runtime.harness": mock.Mock(Harness=FakeHarness),
                   "auriga.core.presentation.actor_presentation": mock.Mock(ActorPresentation=FakePresentation),
                   "auriga.perception.scene.store": mock.Mock(SceneStore=FakeScene)}
        with mock.patch.dict(replay.sys.modules, modules):
            report = replay.install_substitution_guard({"obs-elided"})
            FakeStore().read("observation", "obs-kept")
            FakeStore().read("observation", "obs-elided")
            FakeHarness().current_observation()
            FakePresentation()._id_alias("obs-elided", "obs")
            FakeScene().observation({}, "obs-elided")
        self.assertEqual(report["reads"], 4)
        self.assertEqual([item["via"] for item in report["first_reads"]],
                         ["store_read", "current_observation", "actor_alias", "scene_observation"])

    def test_relocated_recording_protects_the_original_archive_too(self):
        import types
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory).resolve()
            for name in ("runs/batch/case-a/policy", "benchmark", "worktrees", "source", "service/w2/rec/case-a/policy",
                         "service/w2/out", "trees/w2"):
                (archive / name).mkdir(parents=True)
            recording = types.SimpleNamespace(run_dir=archive / "service/w2/rec/case-a", case={})
            paths = replay.protected_paths(recording, archive / "trees/w2", keep_writable=(archive / "service/w2/out",),
                                           as_run=archive / "runs/batch/case-a")
            self.assertEqual(sorted(path.relative_to(archive).as_posix() for path in paths),
                             ["benchmark", "runs", "service/w2/rec", "source", "trees/w2", "worktrees"])

    def test_guard_set_includes_observations_sharing_an_elided_artifact(self):
        recording = self.recording({2: ("rgb",)})
        self.assertIn("obs-%032x" % 2, recording.elided_observations())
        # a second bundle of another observation referencing the same (elided) artifact, with no record of its own
        bundle = recording.record("observation", "obs-%032x" % 2)
        other = dict(bundle, observation_id="obs-other")
        recording.db.execute("INSERT INTO records VALUES (?,?,?,?)", ("observation", "obs-other", "d", json.dumps(other)))
        self.assertIn("obs-other", recording.elided_observations())

    def test_receipt_fails_closed_on_substituted_reads(self):
        recording = self.recording({2: ("rgb",)})
        for reads, identical in ((0, True), (2, False)):
            worker = dict(status="completed", substituted_frames=dict(observations=1, reads=reads, first_reads=[]))
            with tempfile.TemporaryDirectory() as directory:
                streams = Path(directory) / "streams.jsonl"
                streams.write_text("")
                receipt = replay.build_receipt(recording, worker, streams, overrides={})
            check = receipt["vs_recording"]["replay_substituted_frame_read"]
            self.assertEqual((check["identical"], check["reads"]), (identical, reads))
            self.assertIn("substituted_frames", replay.INTEGRITY_KEYS)


if __name__ == "__main__":
    unittest.main()
