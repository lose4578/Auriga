"""Offline G2 tool-call replay (W5): reconstruction, clock, normalisation, divergence."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import threading
import types
import unittest

import numpy as np
from PIL import Image

from auriga.apps.replay import g2_tool_replay as replay
from auriga.core.contracts import canonical
from auriga.core.observation_policy import actor_robot_state
from auriga.core.storage.images import encode_image
from auriga.core.storage.store import Store
from auriga.robot.backends.robocoliseum.observation import convert
from auriga.robot.backends.robocoliseum.protocol import Bridge, formal_payload

PROFILE = "rgbd_proprio_calibrated_v1"
SETTINGS = dict(storage_jpeg_quality=95, transport_format="webp", webp_quality=85, webp_method=4, jpeg_quality=95)
IDENTITY = dict(run_id="policy", episode_id="ep-" + "1" * 32, env_instance_id="env-" + "2" * 32, env_generation=1)


def native_request(index, *, done=False, calibrated=True):
    """A formal CoRobot request with distinct joints, depth and camera poses per capture."""
    rng = np.random.default_rng(index)
    buffer = BytesIO()
    Image.fromarray(rng.integers(0, 255, (6, 8, 3), dtype=np.uint8)).save(buffer, format="JPEG")
    images = {}
    for offset, name in enumerate(replay.CAMERAS):
        pose = np.eye(4)
        pose[:3, 3] = [.1 * offset, .2, 1. + .01 * index]
        calibration = dict(available=calibrated, snapshot_id=f"native-{index}", fx=5.5, fy=5.25, cx=4., cy=3.,
                           optical_to_frame=pose.tolist(), depth_scale_m=.001, frame="base_link",
                           distortion=[.01, -.002, 0., 0., .0003])
        if not calibrated:
            calibration = dict(available=False, reason="camera_calibration_withheld_by_variant")
        depth = rng.integers(0, 65535, (6, 8)).astype("<u2")
        depth[0, :3] = 0
        images[name] = dict(image_data=buffer.getvalue(), encoding="JPEG", width=8, height=6,
                            snapshot_id=f"native-{index}", calibration=calibration)
        images[name + "_depth"] = dict(image_data=depth.tobytes(), encoding="RAW_UINT16", width=8, height=6,
                                       snapshot_id=f"native-{index}")
    joints = (rng.uniform(-1, 1, 14)).tolist()
    poses = {side: dict(position=rng.uniform(-1, 1, 3).tolist(), orientation=[0., 0., 0., 1.])
             for side in ("left_arm", "right_arm")}
    return dict(method="infer", params=dict(
        robot_type="G2_omnipicker", task_name="table_task", episode_idx=0, episode_done=done,
        prompt="Pick the red block.", images=images,
        states=dict(arm_joint_states=joints, gripper_states=[-.7, -.1], waist_joint_states=[0.1] * 5,
                    head_joint_states=[0.] * 3, chassis_states=[0.] * 3,
                    end_pose={"base_link": poses, "arm_base_link": deepcopy(poses)})))


def synthetic_run(root, requests, rows, *, calibrated=True):
    """A recorded case laid out like a gateway run (store, blobs, codex-raw, manifest)."""
    policy = Path(root) / "policy"
    store = Store(policy, dict(IDENTITY))
    capture_dir = Path(root) / "capture"
    for index, request in enumerate(requests, start=1):
        payload = formal_payload(request)
        payload["capture_id"] = f"corobot-capture-{index}"
        raw = convert(payload, capture_dir / str(index), profile=PROFILE, model={"joints": []})
        cameras = []
        calibration_ref = store.put_artifact(canonical(raw["camera_calibration"]).encode(), "camera_calibration", "application/json")
        pose_ref = store.put_artifact(canonical(raw["camera_pose_sample"]).encode(), "camera_pose_sample", "application/json")
        for camera in raw["cameras"]:
            data, encoding = encode_image(Path(camera["rgb_path"]).read_bytes(), SETTINGS, storage=True)
            entry = dict(camera_id=camera["camera_id"], rgb_ref=store.put_artifact(data, "rgb", "image/jpeg"),
                         width=camera["width"], height=camera["height"], image_encoding=encoding,
                         capture_id=payload["capture_id"], calibration_ref=calibration_ref, pose_sample_ref=pose_ref)
            if camera.get("calibration_available") is False:
                entry.update(calibration_available=False, calibration_unavailable_reason=camera["calibration_unavailable_reason"])
            if camera.get("depth_available"):
                entry.update(depth_ref=store.put_artifact(Path(camera["depth_path"]).read_bytes(), "depth", "application/x-npz"),
                             depth_clip_m=camera["depth_clip_m"], depth_shape=camera["depth_shape"])
            else:
                entry.update(depth_available=False, depth_unavailable_reason=camera["depth_unavailable_reason"])
            cameras.append(entry)
        state_ref = store.put_artifact(canonical(actor_robot_state(raw["robot_state"], PROFILE)).encode(), "robot_state", "application/json")
        identifier = f"obs-{index:032x}"
        store.save("observation", identifier, dict(observation_id=identifier, cameras=cameras, robot_state_ref=state_ref,
                                                   capture_id=payload["capture_id"], task_instruction=payload["prompt"]))
        store.event("observation.available", {"observation_id": identifier}, {"observation_id": identifier},
                    occurred_at=f"2026-11-08T10:00:{index:02d}.000000Z")
    trace = [dict(row=index, command=row, acknowledged=True, phase="requested_route") for index, row in enumerate(rows)]
    store.save("action_request", "action-" + "a" * 32, dict(action_id="action-" + "a" * 32))
    store.save("action_receipt", "action-" + "a" * 32, dict(status="completed",
               dispatched_trace_ref=store.put_artifact(canonical(trace).encode(), "dispatched_trace", "application/json")))
    store.raw_codex("received", dict(id=0, method="item/tool/call", params=dict(
        threadId="thread-1", turnId="turn-1", callId="call-1", tool="robot_observe", arguments={})))
    store.raw_codex("sent", dict(id=0, result=dict(success=True, contentItems=[dict(type="inputText", text="{}")])))
    (policy / "manifest.json").write_text(json.dumps(dict(**IDENTITY, thread_id="thread-1", task="g2op_case")))
    (policy / "effective_config.json").write_text(json.dumps(dict(backend=dict(root="/recorded/genie"))))
    (Path(root) / "case.json").write_text(json.dumps(dict(case_id="case-1", task_name="table_task")))
    store.close()
    return Path(root)


def row(value):
    return dict(left_arm=dict(kind="JOINT_ABS", values=[[value] * 7]), right_arm=dict(kind="JOINT_ABS", values=[[0.] * 7]),
                left_effector=[[-.5]], right_effector=[[-.5]])


class RequestReconstructionTests(unittest.TestCase):
    def recording(self, calibrated=True):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.native = [native_request(index, done=index == 3, calibrated=calibrated) for index in (1, 2, 3)]
        recording = replay.Recording(synthetic_run(temporary.name, self.native, [row(.1), row(.2)], calibrated=calibrated))
        self.addCleanup(recording.close)
        return recording

    def test_requests_reproduce_formal_states_depth_and_calibration_exactly(self):
        recording = self.recording()
        rebuilt, diagnostics = replay.build_requests(recording)
        self.assertEqual(diagnostics["captures"], 3)
        self.assertEqual([item["params"]["episode_done"] for item in rebuilt], [False, False, True])
        for original, value in zip(self.native, rebuilt):
            original, value = formal_payload(original), formal_payload(value)
            for key in ("arm_joint_states", "gripper_states", "waist_joint_states", "head_joint_states", "chassis_states"):
                self.assertEqual(value["states"][key], original["states"][key])
            self.assertEqual(value["states"]["end_pose"]["base_link"], original["states"]["end_pose"]["base_link"])
            self.assertNotIn("arm_base_link", value["states"]["end_pose"])  # no FK injected
            for name in replay.CAMERAS:
                self.assertEqual(value["images"][name + "_depth"]["image_data"],
                                 original["images"][name + "_depth"]["image_data"])
                cal, ref = value["images"][name]["calibration"], original["images"][name]["calibration"]
                for key in ("fx", "fy", "cx", "cy", "optical_to_frame", "depth_scale_m", "distortion"):
                    self.assertEqual(cal[key], ref[key], key)
            self.assertEqual(value["prompt"], original["prompt"])

    def test_reconverted_request_reproduces_recorded_depth_archive_bytes(self):
        recording = self.recording()
        rebuilt, _ = replay.build_requests(recording)
        bundle = recording.observations_by_capture()[1][1]
        payload = formal_payload(rebuilt[1])
        payload["capture_id"] = "corobot-capture-2"
        with tempfile.TemporaryDirectory() as directory:
            raw = convert(payload, directory, profile=PROFILE, model={"joints": []})
            for camera, recorded in zip(raw["cameras"], bundle["cameras"]):
                self.assertEqual(Path(camera["depth_path"]).read_bytes(), recording.blob(recorded["depth_ref"]))
                # Archived RGB passes through as the recorded (already re-encoded) bytes.
                self.assertEqual(Path(camera["rgb_path"]).read_bytes(), recording.blob(recorded["rgb_ref"]))

    def test_withheld_calibration_and_depth_stay_unavailable_with_the_same_reason(self):
        recording = self.recording(calibrated=False)
        rebuilt, diagnostics = replay.build_requests(recording)
        self.assertEqual(diagnostics["depth_unavailable"], 9)
        payload = formal_payload(rebuilt[0])
        payload["capture_id"] = "corobot-capture-1"
        with tempfile.TemporaryDirectory() as directory:
            raw = convert(payload, directory, profile=PROFILE, model={"joints": []})
        for camera in raw["cameras"]:
            self.assertFalse(camera["calibration_available"])
            self.assertEqual(camera["calibration_unavailable_reason"], "camera_calibration_withheld_by_variant")
            self.assertEqual(camera["depth_unavailable_reason"], "camera_calibration_withheld_by_variant")

    def test_depth_inversion_rejects_non_uint16_archives(self):
        buffer = BytesIO()
        depth = np.full((2, 2), .0015, dtype=np.float32)
        np.savez_compressed(buffer, depth=depth, valid=np.ones((2, 2), bool))
        with self.assertRaisesRegex(ValueError, "depth_inversion_not_exact"):
            replay.raw_depth(buffer.getvalue(), .001)
        self.assertEqual(replay.depth_scale(65.535), .001)

    def test_recorded_rows_and_capture_times_follow_dispatch_and_capture_order(self):
        recording = self.recording()
        rows, labels = recording.recorded_rows()
        self.assertEqual(rows, [row(.1), row(.2)])
        self.assertEqual([label["action_row"] for label in labels], [0, 1])
        times = recording.capture_times()
        self.assertLess(times["corobot-capture-1"], times["corobot-capture-2"])
        codex = recording.codex()
        self.assertEqual([call["params"]["tool"] for call in codex["calls"]], ["robot_observe"])
        self.assertEqual(codex["replies"][0]["success"], True)
        self.assertEqual(recording.id_oracle()["obs"][0], f"obs-{1:032x}")


class VirtualClockTests(unittest.TestCase):
    def test_clock_is_monotonic_and_shim_keeps_real_sleep(self):
        clock = replay.VirtualClock(1000.)
        shim = replay.TimeShim(clock)
        start = shim.monotonic()
        clock.set(1005.5)
        clock.set(1001.)  # never moves backwards
        self.assertEqual(shim.monotonic() - start, 5.5)
        self.assertEqual(shim.time(), 1005.5)
        self.assertEqual(clock.utc_now(), "1970-01-01T00:16:45.500000Z")
        self.assertIs(shim.sleep, replay._real_time.sleep)

    def test_ids_follow_oracle_then_a_deterministic_counter(self):
        first, second = replay.DeterministicIds(dict(obs=["obs-recorded"])), replay.DeterministicIds(dict(obs=["obs-recorded"]))
        values = [first("obs"), first("obs"), first("plan")]
        self.assertEqual(values, [second("obs"), second("obs"), second("plan")])
        self.assertEqual(values[0], "obs-recorded")
        self.assertRegex(values[1], r"^obs-[0-9a-f]{32}$")

    def test_patches_rebind_module_and_function_references_then_restore(self):
        import sys
        import time
        import types
        import uuid
        import auriga.core.contracts as contracts
        module = types.ModuleType("auriga._g2_replay_patch_probe")
        module.time, module.uuid, module.monotonic, module.uuid4 = time, uuid, time.monotonic, uuid.uuid4
        module.new_id, module.utc_now = contracts.new_id, contracts.utc_now
        sys.modules[module.__name__] = module
        self.addCleanup(sys.modules.pop, module.__name__, None)
        clock = replay.VirtualClock(50.)
        patches = replay.Patches(clock, replay.DeterministicIds())
        saved = {name: dict(vars(item)) for name, item in sys.modules.items()
                 if item is not None and (name == "auriga" or name.startswith("auriga."))}
        try:
            patches.apply()
            self.assertIs(module.time, patches.shim)
            self.assertIs(module.uuid, patches.uuid)
            self.assertEqual(module.monotonic(), clock.monotonic())
            self.assertEqual(module.new_id("evt"), replay.DeterministicIds()("evt"))
            self.assertEqual(module.utc_now(), clock.utc_now())
            first = module.uuid4()
            self.assertEqual(first, replay.UuidShim().uuid4())  # deterministic counter
            self.assertEqual(first.version, 4)
            self.assertGreaterEqual(patches.rebound["functions"], 2)
        finally:
            for name, values in saved.items():
                target = sys.modules.get(name)
                if target is None:
                    continue
                for key, value in values.items():
                    if vars(target).get(key) is not value:
                        setattr(target, key, value)


class ArrivalTimeTests(unittest.TestCase):
    def test_native_send_times_are_aligned_clamped_and_monotonic(self):
        published = [1000.40, 1001.30, 1001.90]
        native = [1000.0 - 8 * 3600, 1001.25 - 8 * 3600, 1002.50 - 8 * 3600]  # local time, UTC+8
        times, info = replay.request_arrival_times(published, native)
        self.assertEqual(info["source"], "native_log_send_time")
        self.assertEqual(info["utc_offset_s"], 8 * 3600)
        self.assertEqual(times[:2], [1000.0, 1001.25])
        self.assertEqual(times[2], 1001.90)  # never later than publication

    def test_incomplete_native_log_falls_back_to_publication_times(self):
        times, info = replay.request_arrival_times([5.0, None, 7.0], [1.0])
        self.assertEqual(info["source"], "observation_available")
        self.assertEqual(times, [5.0, 5.0, 7.0])

    def test_native_log_parser_reads_send_lines_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "native-process.log").write_text(
                "2026-11-08 12:29:11,178,178 INFO     [logger.py:79] Sending payload to server, size=1 bytes\n"
                "2026-11-08 12:29:12,000,000 INFO     [logger.py:79] STEP 30\n"
                "2026-11-08 12:29:13,005,005 INFO     [logger.py:79] Sending payload to server, size=2 bytes\n")
            recording = replay.Recording.__new__(replay.Recording)
            recording.run_dir = root
            stamps = recording.native_request_times()
        self.assertEqual(len(stamps), 2)
        self.assertAlmostEqual(stamps[1] - stamps[0], 1.827, places=6)


class NormalisationTests(unittest.TestCase):
    @staticmethod
    def program_reply(**fields):
        return dict(success=True, contentItems=[dict(type="inputText", text=canonical(fields))])

    def test_only_program_run_finished_at_and_review_wait_are_normalised(self):
        base = self.program_reply(review_wait_s=9.77, returncode=0, finished_at="2026-11-08T11:42:39Z")
        other = self.program_reply(review_wait_s=9.45, returncode=0, finished_at="2026-11-08T12:00:00Z")
        self.assertEqual(replay.normalise_reply("program_run", base), replay.normalise_reply("program_run", other))
        killed = self.program_reply(review_wait_s=9.45, returncode=-15, finished_at="2026-11-08T12:00:00Z")
        self.assertNotEqual(replay.normalise_reply("program_run", base), replay.normalise_reply("program_run", killed))
        # Other tools and other duration/timestamp fields are never normalised.
        self.assertEqual(replay.normalise_reply("robot_wait", base), base)
        timed = self.program_reply(elapsed_s=1.0, created_at="2026-11-08T11:42:39Z")
        self.assertEqual(replay.normalise_reply("program_run", timed), timed)
        self.assertEqual(set(replay.NORMALISATION), {"program_finished_at", "program_review_wait_s", "client_request_id"})

    def test_non_canonical_reply_text_is_left_raw_so_formatting_changes_differ(self):
        canonical_reply = self.program_reply(finished_at="2026-11-08T11:42:39Z", returncode=0)
        spaced = dict(success=True, contentItems=[dict(type="inputText", text=json.dumps(
            dict(finished_at="2026-11-08T11:42:39Z", returncode=0), sort_keys=True))])
        self.assertNotEqual(replay.normalise_reply("program_run", spaced), replay.normalise_reply("program_run", canonical_reply))

    def test_replay_comparison_is_byte_exact(self):
        for left, right in ((dict(a=1, b=2), dict(b=2, a=1)),                       # key order
                            (dict(text='{"x":0.10}'), dict(text='{"x":0.1}')),      # number formatting in text
                            (dict(text='{"x":1,"x":2}'), dict(text='{"x":2}')),     # duplicate keys in text
                            (dict(v=1), dict(v=1.0)),                               # int vs float
                            (dict(text="a b"), dict(text="a  b"))):                 # whitespace
            self.assertFalse(replay.first_divergence([left], [right])["identical"], (left, right))
            self.assertNotEqual(replay.stream_digests([left]), replay.stream_digests([right]))

    def test_recording_comparison_ignores_only_object_key_order(self):
        self.assertTrue(replay.first_divergence([dict(a=1, b=2)], [dict(b=2, a=1)], ordered=False)["identical"])
        self.assertFalse(replay.first_divergence([dict(t='{"a":1,"b":2}')], [dict(t='{"b":2,"a":1}')],
                                                 ordered=False)["identical"])
        nested = replay.first_divergence([dict(a=dict(x=1, y=2), b=1)], [dict(a=dict(y=2, x=1), b=2)], ordered=False)
        self.assertEqual(nested["first_divergence"]["diff"]["path"], "/b")

    def test_client_request_ids_only_are_normalised(self):
        request = dict(id="0b6c-uuid", method="turn/start", params=dict(threadId="t"))
        self.assertEqual(replay.normalise_sent(request)["id"], "<client-request>")
        self.assertEqual(replay.normalise_sent(dict(method="initialized")), dict(method="initialized"))

    def test_recorded_admission_timeout_inverts_bit_exactly(self):
        for timeout in (48.95106952684, 17.969635406974703, 13.5, 0.25):
            remaining = replay.remaining_for_admission(timeout)
            margin = 6.0 if remaining >= 20.0 else 1.0
            self.assertEqual(min(60.0, remaining - 5.0 - margin), timeout)
        for timeout in (60.0, 168.96559754991904):  # default-clipped and above the 60 s action default
            self.assertEqual(replay.remaining_for_admission(timeout) - 5.0 - 6.0, timeout)


class DivergenceTests(unittest.TestCase):
    def test_first_divergence_reports_index_path_and_numeric_delta(self):
        left = [dict(a=1, b=[0.5, 1.0]), dict(a=2, b=[0.5, 1.0])]
        right = [dict(a=1, b=[0.5, 1.0]), dict(a=2, b=[0.5, 1.0 + 1e-7])]
        report = replay.first_divergence(left, right, labels=["x", "y"])
        self.assertFalse(report["identical"])
        self.assertEqual(report["matched"], 1)
        self.assertEqual(report["first_divergence"]["index"], 1)
        self.assertEqual(report["first_divergence"]["diff"]["path"], "/b/1")
        self.assertAlmostEqual(report["first_divergence"]["max_abs_numeric_difference"], 1e-7)
        self.assertEqual(report["first_divergence"]["label"], "y")

    def test_identical_streams_and_length_and_open_loop_limit(self):
        self.assertTrue(replay.first_divergence([1, 2], [1, 2])["identical"])
        self.assertEqual(replay.first_divergence([1], [1, 2])["first_divergence"]["reason"], "stream_length")
        limited = replay.first_divergence([1, 2, 3], [1, 2, 4], limit=2)
        self.assertIsNone(limited["first_divergence"])
        self.assertFalse(limited["identical"])  # a truncated comparison never claims identity

    def test_transport_stops_at_first_row_divergence(self):
        requests = [native_request(index, done=index == 4) for index in (1, 2, 3, 4)]
        bridge = Bridge()
        clock = replay.VirtualClock(0.)
        transport = replay.ReplayTransport(bridge, requests, [1., 2., 3., 4.], [row(.1), row(.2), row(.3)], clock)
        transport.start()
        bridge.observation(5)
        errors = []

        def drive():
            for value in (.1, .25, .3):
                try:
                    bridge.step(row(value), timeout_s=5)
                except Exception as error:
                    errors.append(type(error).__name__)
                    return
        with ThreadPoolExecutor() as pool:
            pool.submit(drive).result(10)
        transport.done.wait(10)
        self.assertEqual(transport.divergence["row_index"], 1)
        self.assertEqual(transport.divergence["diff"]["path"], "/left_arm/values/0/0")
        self.assertEqual(transport.finished, "stopped_at_first_row_divergence")
        self.assertEqual(len(transport.rows), 2)
        self.assertEqual(len(transport.flags), 2)  # need_depth kept as its own stream
        self.assertEqual(transport.consumed, 2)  # request 3 (recorded after row 2) was never fed
        self.assertEqual(errors, ["ExecutionUnknown"])
        self.assertEqual(clock.time(), 2.)

    def test_transport_ignores_key_order_of_sorted_recorded_rows(self):
        requests = [native_request(1), native_request(2, done=True)]
        bridge = Bridge()
        recorded = json.loads(canonical(row(.1)))  # the dispatch trace is stored with sorted keys
        transport = replay.ReplayTransport(bridge, requests, [1., 2.], [recorded], replay.VirtualClock(0.))
        transport.start()
        bridge.observation(5)
        bridge.step(dict(reversed(list(row(.1).items()))), timeout_s=5)
        transport.done.wait(10)
        self.assertIsNone(transport.divergence)

    def test_transport_connects_so_loop_head_stops_can_be_confirmed(self):
        bridge = Bridge()
        transport = replay.ReplayTransport(bridge, [native_request(1), native_request(2, done=True)], [1., 2.],
                                           [row(.1)], replay.VirtualClock(0.))
        transport.start()
        bridge.observation(5)
        self.assertTrue(bridge.request_open_idle())  # requires an open, connected native session
        bridge.close()
        transport.done.wait(10)

    def test_transport_consumes_terminal_request_and_runs_terminal_hook(self):
        requests = [native_request(1), native_request(2, done=True)]
        bridge = Bridge()
        transport = replay.ReplayTransport(bridge, requests, [1., 2.], [row(.1)], replay.VirtualClock(0.))
        seen = threading.Event()
        transport.on_terminal = seen.set
        transport.start()
        bridge.observation(5)
        bridge.step(row(.1), timeout_s=5)
        transport.done.wait(10)
        self.assertTrue(seen.is_set())
        self.assertEqual(transport.finished, "native_terminal_request_consumed")
        self.assertIsNotNone(bridge.terminal)
        self.assertIsNone(transport.divergence)

    def test_compare_requires_streams_integrity_and_write_protection(self):
        guard = dict(active=True, available=True, isolation="private_user_mount_pid_namespace")
        base = dict(schema=replay.SCHEMA, worker_status="completed", write_guard=guard,
                    streams={name: ["x"] for name in replay.STREAMS},
                    actor_source=dict(file_sha256={"auriga/runtime/harness.py": "1", "auriga/x.py": "2"}))
        with tempfile.TemporaryDirectory() as directory:
            left, right = Path(directory, "a.json"), Path(directory, "b.json")
            left.write_text(json.dumps(base))

            def compare(change):
                other = deepcopy(base)
                change(other)
                right.write_text(json.dumps(other))
                return replay.compare_receipts(left, right)
            same = compare(lambda value: None)
            self.assertTrue(same["identical"])
            self.assertTrue(same["byte_identical"])
            rows = compare(lambda value: value["streams"].__setitem__("rows", ["y"]))
            self.assertFalse(rows["identical"])
            self.assertEqual(rows["streams"]["rows"]["first_divergence"]["index"], 0)
            self.assertTrue(rows["streams"]["tool_replies"]["identical"])
            missing = compare(lambda value: value["streams"].pop("codex_sent"))
            self.assertFalse(missing["identical"])
            hooks = compare(lambda value: value.__setitem__("clock_hooks_unmatched", ["program_call"]))
            self.assertEqual(hooks["integrity_differences"], ["clock_hooks_unmatched"])
            self.assertFalse(hooks["identical"])
            unguarded = compare(lambda value: value["write_guard"].update(isolation="none"))
            self.assertFalse(unguarded["write_protected"])
            self.assertFalse(unguarded["identical"])
            # A candidate's own source change is listed, not judged.
            source = compare(lambda value: value["actor_source"]["file_sha256"].update({"auriga/x.py": "3"}))
            self.assertTrue(source["identical"])
            self.assertFalse(source["byte_identical"])
            self.assertEqual(source["actor_source_changed_files"], ["auriga/x.py"])


class WorkspaceHistoryTests(unittest.TestCase):
    DIFF = "@@ -1,3 +1,4 @@\n import json\n+X = 1\n \n-def f():\n+def g():\n"

    def test_unified_diff_applies_and_reverses_exactly(self):
        before = "import json\n\ndef f():\n    return 1\n"
        after = replay.apply_unified_diff(before, self.DIFF)
        self.assertEqual(after, "import json\nX = 1\n\ndef g():\n    return 1\n")
        self.assertEqual(replay.apply_unified_diff(after, replay._reverse_diff(self.DIFF)), before)
        with self.assertRaisesRegex(ValueError, "diff_context_mismatch"):
            replay.apply_unified_diff("other\n", self.DIFF)

    def test_history_replays_add_and_update_in_recorded_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "actor"
            root.mkdir()
            added, updated = root / "helpers.py", root / "old.py"
            added.write_text("import json\nX = 1\n\ndef g():\n    return 1\n")  # end-of-run versions
            updated.write_text("import json\nX = 1\n\ndef g():\n    return 1\n")
            edits = [dict(at="2026-11-08T10:00:01Z", path=str(added), kind=dict(type="add"),
                          diff="import json\n\ndef f():\n    return 1\n"),
                     dict(at="2026-11-08T10:00:03Z", path=str(added), kind=dict(type="update"), diff=self.DIFF),
                     dict(at="2026-11-08T10:00:03Z", path=str(updated), kind=dict(type="update"), diff=self.DIFF),
                     dict(at="2026-11-08T10:00:03Z", path="/elsewhere/x.py", kind=dict(type="add"), diff="x")]
            history = replay.WorkspaceHistory(edits, root)
            history.start()
            self.assertFalse(added.exists())  # created later in the recording
            self.assertIn("def f()", updated.read_text())  # rebuilt backwards from its final version
            history.advance(replay.parse_utc("2026-11-08T10:00:02Z"))
            self.assertIn("def f()", added.read_text())
            history.advance(replay.parse_utc("2026-11-08T10:00:04Z"))
            self.assertIn("def g()", added.read_text())
            self.assertIn("def g()", updated.read_text())
            self.assertEqual(history.summary(), dict(edits=3, files=2, failures=[]))


class RemapTests(unittest.TestCase):
    def test_recorded_paths_and_services_are_remapped_only(self):
        document = dict(robocoliseum=dict(control_binding="/w/case/auriga/third_party/x.json", ik_sdk="/w/case/genie/IK",
                                          sam_endpoint="http://127.0.0.1:18334", ack_grace_s=5),
                        backend=dict(root="/w/case/genie"), features=dict(grasp_memory_dir="/runs/x/memory"),
                        run=dict(run_dir="/runs/x/policy", task="t"))
        result = replay.remap_config(document, recorded_tree="/w/case/auriga", tree=Path("/tree"),
                                     recorded_genie="/w/case/genie", genie="/genie", run_root=Path("/s/policy"),
                                     memory_root=Path("/s/memory"))
        self.assertEqual(result["robocoliseum"]["control_binding"], "/tree/third_party/x.json")
        self.assertEqual(result["robocoliseum"]["ik_sdk"], "/genie/IK")
        self.assertEqual(result["backend"]["root"], "/genie")
        self.assertEqual(result["robocoliseum"]["sam_endpoint"], replay.UNROUTABLE_ENDPOINT)
        self.assertEqual(result["robocoliseum"]["ack_grace_s"], 5)
        self.assertEqual(result["run"]["run_dir"], "/s/policy")
        self.assertEqual(result["features"]["grasp_memory_dir"], "/s/memory")
        merged = replay.deep_merge(result, {"robocoliseum": {"ack_grace_s": 0}})
        self.assertEqual(merged["robocoliseum"]["ack_grace_s"], 0)
        self.assertEqual(merged["robocoliseum"]["ik_sdk"], "/genie/IK")


def restoring(test, *pairs):
    """Restore (owner, attribute) pairs after a test that installs class/module seams."""
    saved = [(owner, name, vars(owner)[name] if name in vars(owner) else getattr(owner, name)) for owner, name in pairs]

    def restore():
        for owner, name, value in saved:
            setattr(owner, name, value)
    test.addCleanup(restore)


class WorkspaceSeederTests(unittest.TestCase):
    def test_end_of_run_files_appear_only_after_their_recorded_mtime_and_never_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            source, target = Path(directory, "recorded"), Path(directory, "live")
            (source / "sub").mkdir(parents=True)
            target.mkdir()
            for name, mtime in (("early.py", 100.0), ("sub/late.json", 200.0), ("written.txt", 150.0),
                                ("edited.py", 50.0), ("rewritten_after_run.png", 10_000.0)):
                (source / name).write_text(name)
                os.utime(source / name, (mtime, mtime))
            seeder = replay.WorkspaceSeeder(source, target, exclude={str(target / "edited.py")})
            seeder.advance(99.0)
            self.assertEqual(sorted(path.name for path in target.rglob("*") if path.is_file()), [])
            (target / "written.txt").write_text("from a replayed program")
            seeder.advance(160.0)
            self.assertEqual((target / "early.py").read_text(), "early.py")
            self.assertEqual((target / "written.txt").read_text(), "from a replayed program")
            self.assertFalse((target / "sub" / "late.json").exists())
            self.assertFalse((target / "edited.py").exists())  # owned by the fileChange history
            seeder.advance(500.0)
            self.assertTrue((target / "sub" / "late.json").exists())
            self.assertFalse((target / "rewritten_after_run.png").exists())
            self.assertEqual(seeder.summary(), dict(files=4, seeded=2, already_written=1, failures=[], never_released=1))


class WriteProtectionTests(unittest.TestCase):
    def test_guard_fails_closed(self):
        self.assertEqual(replay.guard_verdict(dict(active=True), False), "write_protection_requires_private_namespace")
        self.assertIsNone(replay.guard_verdict(dict(active=True, available=True), True))
        self.assertIsNone(replay.guard_verdict(dict(active=False, available=False, reason="landlock_unavailable"), True))
        self.assertRegex(replay.guard_verdict(dict(active=False, available=True, reason="landlock_rule_failed:/x"), True),
                         "^landlock_available_but_not_active")

    def test_protected_paths_cover_archive_siblings_but_never_the_replay_output(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory).resolve()
            for name in ("runs/batch/case-a/policy", "runs/batch/case-b", "benchmark", "worktrees/w", "source",
                         "service/replay/out", "trees/head"):
                (archive / name).mkdir(parents=True)
            recording = types.SimpleNamespace(run_dir=archive / "runs/batch/case-a",
                                              case=dict(policy=dict(root=str(archive / "worktrees/w"))))
            paths = replay.protected_paths(recording, archive / "trees/head", keep_writable=(archive / "service/replay/out",))
            self.assertEqual(sorted(path.relative_to(archive).as_posix() for path in paths),
                             ["benchmark", "runs", "source", "trees/head", "worktrees"])
            # An ancestor of the output is never made read-only.
            self.assertEqual(replay.protected_paths(recording, archive, keep_writable=(archive / "service/replay/out",))[:0], [])
            self.assertNotIn(archive, replay.protected_paths(recording, archive, keep_writable=(archive / "service/replay/out",)))

    def test_worker_restores_signals_ignored_by_the_launcher(self):
        import signal
        previous = signal.getsignal(signal.SIGTERM)
        self.addCleanup(signal.signal, signal.SIGTERM, previous)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        self.assertIn("SIGTERM", replay.reset_inherited_signals())
        self.assertEqual(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)

    def test_isolation_refuses_without_unshare(self):
        restoring(self, (replay.shutil, "which"))
        replay.shutil.which = lambda name: None
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "isolation_namespace_unavailable"):
                replay.isolation_prefix(types.SimpleNamespace(), Path(directory), [], "python")


class ClockSeamIntegrationTests(unittest.TestCase):
    """The seams key recorded times by the tree's own program/operation identities."""

    def test_real_program_run_hits_program_start_and_inner_call_seams(self):
        import auriga.robot.backends.robocoliseum.backend as backend_module
        import auriga.runtime.harness as harness_module
        import auriga.runtime.programs.runner as runner_module
        from auriga.core.contracts import digest
        from auriga.core.tool_output import StructuredText, ToolResponse
        Runner, Harness = runner_module.ProgramRunner, harness_module.Harness
        restoring(self, (Runner, "run"), (Runner, "dispatch"), (Runner, "_action_timeout"),
                  (runner_module, "program_remaining"), (Harness, "execute"), (Harness, "publish_observation"),
                  (backend_module.RobotBackend, "execute"), (Store, "event"))
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        store = Store(Path(directory.name) / "run", dict(IDENTITY))
        self.addCleanup(store.close)

        def invoke(name, arguments, correlation):
            payload = dict(tool=name, ok=True)
            return ToolResponse([StructuredText(payload)], data=payload, kind="data")
        services = runner_module.ProgramServices(
            store=store, validate_tool=lambda name: None, validate_arguments=lambda name, arguments: None,
            invoke=invoke, effect=lambda name, arguments: "read",
            observation=lambda: dict(observation_id=None, observation_profile=PROFILE),
            action_active=lambda identifier: False, cancel_action=lambda identifier: False, sandbox_enabled=False)
        correlation = dict(thread_id="thread-1", turn_id="turn-1", tool_call_id="call-1")
        job = "program-" + digest([correlation["thread_id"], correlation["turn_id"], correlation["tool_call_id"]])[:24]
        call = job + "-" + digest("1")[:16]  # auriga_client numbers operations from 1
        timing = dict(starts={job: 1000.0}, calls={call: 1001.5}, admissions={}, actions={}, started={}, progress={},
                      publications={})
        clock = replay.VirtualClock(10.0)
        hooks = replay.install_program_clock(clock, timing, lambda kind, value: None)
        runner = Runner(services)
        runner.run(dict(source="from auriga_client import AurigaClient\nAurigaClient().call('robot_capabilities', {})\n",
                        timeout_s=30), correlation)
        self.assertEqual(store.read_state("program", job)["status"], "succeeded")
        self.assertEqual(hooks["hits"]["program_start"], 1)
        self.assertEqual(hooks["hits"]["program_call"], 1)
        self.assertEqual(clock.time(), 1001.5)


class InjectionTests(unittest.TestCase):
    def test_storage_encoding_runs_the_tree_encoder_but_stores_archived_bytes(self):
        import auriga.runtime.harness as harness_module
        restoring(self, (harness_module, "encode_image"))
        buffer = BytesIO()
        Image.fromarray(np.full((6, 8, 3), 90, dtype=np.uint8)).save(buffer, format="JPEG")
        archived = buffer.getvalue()
        import hashlib
        key = hashlib.sha256(archived).hexdigest()
        recorded = dict(format="jpeg", quality=95, sha256=key, recorded=True)
        emitted = []
        replay.install_storage_encoding({key: recorded}, lambda kind, value: emitted.append((kind, value)))
        data, metadata = harness_module.encode_image(archived, SETTINGS, storage=True)
        self.assertEqual((data, metadata), (archived, recorded))
        expected, expected_metadata = encode_image(archived, SETTINGS, storage=True)
        self.assertEqual(emitted, [("storage_encoding", dict(source_sha256=key, output_sha256=hashlib.sha256(expected).hexdigest(),
                                                             output_metadata=expected_metadata))])
        # Transport encodings and other bytes are untouched.
        self.assertEqual(harness_module.encode_image(archived, SETTINGS)[0], encode_image(archived, SETTINGS)[0])

    def test_sam_results_are_served_in_recorded_order_only(self):
        restoring(self, (Store, "read_state"))
        report = replay.install_sam_oracle([("k1", dict(v=1)), ("k2", dict(v=2))])
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory) / "run", dict(IDENTITY))
            try:
                self.assertIsNone(store.read_state("segmented_surface", "k2"))  # ahead of its recorded time
                self.assertEqual(store.read_state("segmented_surface", "k1"), dict(v=1))
                self.assertEqual(store.read_state("segmented_surface", "k1"), dict(v=1))  # later cache hit
                self.assertEqual(store.read_state("segmented_surface", "k2"), dict(v=2))
                self.assertIsNone(store.read_state("segmented_surface", "k3"))
                self.assertIsNone(store.read_state("runtime", "codex"))
            finally:
                store.close()
        self.assertEqual(report, dict(served=2, repeated=1, out_of_order=1, unknown=1))


class CodexPlaybackTests(unittest.TestCase):
    """The tree's RecordedClient talks to the recorded app-server through the real SDK request path."""

    def test_requests_get_recorded_responses_and_tool_calls_run_the_real_reply_path(self):
        from openai_codex.client import CodexClient, CodexConfig
        from auriga.cortex.session import codex as codex_module
        import openai_codex.client as sdk_module
        restoring(self, (CodexClient, "_write_message"), (CodexClient, "_read_message"), (sdk_module, "uuid"),
                  (codex_module, "RecordedClient"), (codex_module, "require_codex_version"), (codex_module, "subprocess"))
        entries = [dict(direction="sent", at=1.0, message=dict(id="r-1", method="initialize", params={})),
                   dict(direction="received", at=1.1, message=dict(id="r-1", result=dict(
                       userAgent="codex/0.1.0", codexHome="/h", platformFamily="unix", platformOs="linux"))),
                   dict(direction="sent", at=1.2, message=dict(method="initialized")),
                   dict(direction="received", at=2.0, message=dict(id=7, method="item/tool/call", params=dict(
                       threadId="thread-1", turnId="turn-1", callId="call-1", tool="robot_observe", arguments={}))),
                   dict(direction="sent", at=2.1, message=dict(id=7, result={}))]
        emitted = []
        server = replay.ReplayAppServer(entries, lambda kind, value: emitted.append((kind, value)))
        replay.install_codex_replay(server, codex_module, None)
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory) / "run", dict(IDENTITY))
            seen, calls = [], []
            try:
                def tool(params):
                    calls.append(params)
                    return dict(success=True, contentItems=[dict(type="inputText", text=canonical(dict(seen=True)))])
                client = codex_module.RecordedClient(CodexConfig(), store, tool, seen.append)
                client.start()
                self.assertEqual(client.initialize().userAgent, "codex/0.1.0")
                self.assertEqual([item["message"]["method"] for item in server.sent], ["initialize", "initialized"])
                self.assertEqual(server.sent[0]["message"]["id"], str(replay.UuidShim("w5-g2-replay-sdk-request").uuid4()))
                self.assertTrue(client.replay_feed(entries[3]["message"], 10))
                self.assertEqual(calls[0]["callId"], "call-1")
                self.assertEqual(seen[-1]["method"], "item/tool/call")  # the notification path saw it first
                kind, reply = emitted[-1]
                self.assertEqual(kind, "tool_reply")
                self.assertEqual((reply["rpc_id"], reply["delivered"]), (7, True))
                self.assertEqual(reply["reply"]["contentItems"][0]["text"], canonical(dict(seen=True)))
                with self.assertRaises(Exception):
                    client.thread_start({})  # the recording has no such request
                self.assertEqual(server.divergence["reason"], "client_request_without_recorded_response")
                client.close()
            finally:
                store.close()


def _ik_sdk():
    candidate = os.environ.get("AURIGA_G2_IK_SDK")
    return Path(candidate) if candidate else None


@unittest.skipUnless(_ik_sdk() is not None and (_ik_sdk() / "G2_NO_GRIPPER.urdf").is_file(),
                     "set AURIGA_G2_IK_SDK to the Genie IK-SDK directory")
class VendorFkTests(unittest.TestCase):
    def setUp(self):
        try:
            import ik_solver  # noqa: F401
        except ImportError:
            self.skipTest("vendor ik_solver unavailable")

    def test_fk_frame_check_accepts_native_composition_and_rejects_a_bad_arm(self):
        fk = replay.VendorFK(_ik_sdk())
        transform = np.eye(4)
        transform[:3, 3] = [0.0, 0.0, 0.9]
        joints = [0.1, -0.4, 0.2, -1.2, 0.3, 0.1, 0.2, -0.1, -0.4, -0.2, -1.2, -0.3, 0.1, -0.2]
        inner = fk(joints)
        from scipy.spatial.transform import Rotation
        outer = {}
        for side, pose in inner.items():
            matrix = transform @ replay._pose_matrix(pose)
            outer[side] = dict(position=matrix[:3, 3].tolist(), orientation=Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist())
        good = dict(params=dict(states=dict(end_pose=dict(base_link=outer, arm_base_link=inner))))
        self.assertEqual(replay.fk_frame_check([good])["failing_count"], 0)
        bad = deepcopy(good)
        bad["params"]["states"]["end_pose"]["base_link"]["left_arm"]["position"][2] += 0.01
        self.assertEqual(replay.fk_frame_check([bad])["failing_count"], 1)
        # FK runs on float32 joints exactly as the native compute_eef path does.
        self.assertEqual(fk(joints), fk(np.asarray(joints, dtype=np.float32).tolist()))


class ReplayPrepareTests(unittest.TestCase):
    """replay_prepare builds the relay and the actor-source snapshot with the tree's own CodexSession helpers."""

    def session(self, environment):
        from auriga.core.config import Config
        from auriga.cortex.session.codex import CodexSession
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source = root / "fixture-config"
        source.mkdir()
        (source / "config.toml").write_text('model_provider = "fixture"\n[model_providers.fixture]\n'
                                            'name = "fixture"\nbase_url = "http://127.0.0.1:1"\n')
        store = Store(root / "run", dict(IDENTITY))
        self.addCleanup(store.close)
        session = CodexSession(root / "run", store, lambda value: {}, config=Config.from_dict(
            {"backend": {"environment": environment}, "model": {"codex_home": str(source)}}))
        self.addCleanup(session.close)
        return session, store

    def live_arguments(self, session):
        from unittest import mock
        with mock.patch("auriga.cortex.session.codex.ModelRequestProxy",
                        side_effect=RuntimeError("proxy-construction-reached")) as constructor:
            with self.assertRaisesRegex(RuntimeError, "proxy-construction-reached"):
                session._prepare()
        return constructor.call_args.kwargs

    def replay(self, session):
        from unittest import mock
        from auriga.cortex.session import codex as codex_module
        report, listeners = {}, []
        prepare = types.MethodType(replay.replay_prepare(codex_module, "fixture", listeners, report), session)
        try:
            with mock.patch.object(codex_module, "ModelRequestProxy") as constructor:
                self.assertEqual(prepare(), "fixture")
        finally:
            for listener in listeners:
                listener.close()
        session.model_proxy = None
        self.assertEqual(report["model_proxy"], "tree_model_request_proxy_not_started")
        return constructor.call_args

    def test_relay_arguments_and_snapshot_are_the_live_ones(self):
        from auriga.cortex.session.actor_source import published_files
        offline = {"upstream_auth_headers", "on_event", "metrics_path", "route_failover", "on_limit"}
        for environment in ("robodojo", "robocoliseum"):
            with self.subTest(environment=environment):
                session, store = self.session(environment)
                live = self.live_arguments(session)
                (url,), arguments = self.replay(session)
                self.assertEqual(url, replay.UNROUTABLE_ENDPOINT)
                self.assertEqual(set(arguments), set(live))
                self.assertEqual({key: value for key, value in arguments.items() if key not in offline},
                                 {key: value for key, value in live.items() if key not in offline})
                self.assertEqual([arguments[key] for key in sorted(offline - {"on_limit"})], [None] * 4)
                self.assertEqual((arguments["transport_evidence"], arguments["pinned_status_retry"]),
                                 (environment == "robocoliseum",) * 2)
                snapshot = session.private / "actor-source"
                self.assertEqual(sorted(path.relative_to(snapshot).as_posix() for path in snapshot.rglob("*")
                                        if path.is_file()),
                                 sorted("auriga/" + name for name in published_files(environment)))
                self.assertEqual(store.read_state("runtime", "model_requests")["completed_calls"], 0)

    def test_a_tree_without_the_shared_builders_gets_the_arguments_its_prepare_passed(self):
        # Frozen trees from before CodexSession._model_proxy_arguments / _publish_actor_source.
        from unittest import mock
        from auriga.cortex.session import codex as codex_module
        from auriga.cortex.session.actor_source import SOURCE_FILES
        session, _ = self.session("robocoliseum")
        session._model_proxy_arguments = session._publish_actor_source = None
        with mock.patch.object(codex_module, "snapshot_actor_source",
                               wraps=codex_module.snapshot_actor_source) as copy:
            (url,), arguments = self.replay(session)
        copy.assert_called_once_with(session.private / "actor-source")
        self.assertEqual(arguments["max_requests"], session.config.model.max_completed_responses)
        self.assertNotIn("model_aliases", arguments)
        self.assertEqual((arguments["transport_evidence"], arguments["pinned_status_retry"]), (True, True))
        snapshot = session.private / "actor-source"
        self.assertEqual(len([path for path in snapshot.rglob("*") if path.is_file()]), len(SOURCE_FILES))


if __name__ == "__main__":
    unittest.main()
