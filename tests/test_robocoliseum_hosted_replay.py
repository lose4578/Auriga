"""Hosted replay packages (auriga/apps/robocoliseum_hosted/replay.py): recording, the write-only collector, the
sealed unix-socket export, the session integration and the replay CoRobot server.

CPU only, loopback and unix sockets only: no simulator, model, GPU or platform. The end-to-end test through the
official tunnel client is in test_robocoliseum_hosted_e2e.py.
"""
import base64
import http.client
import io
import json
import os
from pathlib import Path
import random
import socket
import stat
import sys
import tempfile
import threading
import time
import unittest

import msgpack

from auriga.apps.robocoliseum_hosted import replay
from auriga.apps.robocoliseum_hosted.episode import Settings
from auriga.apps.robocoliseum_hosted.routing import TaskIndex
from auriga.apps.robocoliseum_hosted.session import HostedBackend
from test_robocoliseum_hosted_mode import FAKE, fake_renderer, g2_request, pack, unpack


def short_tmp(test):
    """A short temporary directory (unix socket paths are limited to ~107 bytes)."""
    tmp = tempfile.TemporaryDirectory(prefix="rp-", dir="/tmp")
    test.addCleanup(tmp.cleanup)
    return Path(tmp.name)


class Collecting:
    """A collector on a unix socket in a dedicated directory, in a background thread."""

    def __init__(self, test, root):
        self.socket_dir = root / "sock"
        self.socket_dir.mkdir(mode=0o700)
        self.socket = self.socket_dir / "collector.sock"
        self.out = root / "packages"
        self.stop, ready = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=replay.serve, args=(self.out,),
                                       kwargs={"sockets": [(str(self.socket), "agent-0")], "ready": ready,
                                               "stop": self.stop}, daemon=True)
        self.thread.start()
        test.assertTrue(ready.wait(10))
        test.addCleanup(self.close)

    @property
    def url(self):
        return "unix://" + str(self.socket)

    def packages(self):
        return sorted(path for path in self.out.iterdir() if path.name.endswith((".json.zst", ".json.gz")))

    def close(self):
        os.chmod(self.socket_dir, 0o700)
        self.stop.set()
        self.thread.join(10)


def unix_request(path, method, target, body=b"", headers=None):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(10)
    sock.connect(str(path))

    class Connection(http.client.HTTPConnection):
        def connect(self):
            self.sock = sock

    connection = Connection("localhost", timeout=10)
    connection.request(method, target, body=body, headers=headers or {})
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response.status, data


class ObservationTests(unittest.TestCase):
    def test_image_payloads_are_dropped_and_their_metadata_kept(self):
        params = g2_request(1)["params"]
        params["history"] = {"interval": 5, "images": [{"image_data": b"x" * 10}]}
        first = replay.observation(params, first=True)
        later = replay.observation(params)
        self.assertEqual(first["states"]["arm_joint_states"], params["states"]["arm_joint_states"])
        self.assertEqual(first["prompt"], params["prompt"])
        head = first["images"]["head"]
        self.assertEqual((head["encoding"], head["width"], head["height"]), ("JPEG", 4, 3))
        self.assertEqual(head["bytes"], len(params["images"]["head"]["image_data"]))
        self.assertIn("calibration", head)
        self.assertNotIn("calibration", later["images"]["head"])     # calibration on the first frame only
        self.assertNotIn("thumbnail", head)                          # thumbnails are off by default
        self.assertEqual(first["history"], {"interval": 5, "images": 1})
        text = json.dumps(first)
        self.assertNotIn("image_data", text)

    def test_thumbnails_are_opt_in_and_colour_only(self):
        params = g2_request(1)["params"]
        obs = replay.observation(params, thumbnails=True)
        self.assertTrue(obs["images"]["head"]["thumbnail"])
        self.assertNotIn("thumbnail", obs["images"]["head_depth"])
        from PIL import Image
        Image.open(io.BytesIO(base64.b64decode(obs["images"]["head"]["thumbnail"]))).verify()

    def test_recorder_package_identity_and_resends(self):
        recorder = replay.EpisodeRecorder(thumbnails="first")
        for stamp in (1, 2):
            recorder.add(g2_request(stamp)["params"], b"reply-%d" % stamp, kind="episode", received_wall=100. + stamp,
                         answer_s=.5, frame_bytes=1000)
        recorder.add(g2_request(2)["params"], b"reply-2", kind="resend", received_wall=104., answer_s=0.,
                     frame_bytes=1000, resend=True)
        document = replay.build_package(recorder, meta={"session_id": "s"}, outcome={"final_state": "ended"})
        self.assertEqual(document["kind"], replay.KIND)
        self.assertEqual(document["frame_count"], 3)
        self.assertEqual(document["identity"]["task_name"], "pick_block_color")
        self.assertEqual(document["identity"]["episode_idx"], 0)
        self.assertIsNone(document["identity"]["instance_id"])
        self.assertEqual(document["identity"]["instance_basis"], "not_in_requests")
        self.assertIn("thumbnail", document["frames"][0]["observation"]["images"]["head"])
        self.assertNotIn("thumbnail", document["frames"][1]["observation"]["images"]["head"])
        self.assertEqual([frame["t"] for frame in document["frames"]], [0., 1., 3.])
        self.assertEqual(replay.recorded_replies(document), [b"reply-1", b"reply-2"])  # the resend is left out
        self.assertEqual(document["reply_kinds"], {"episode": 2, "resend": 1})
        self.assertEqual(document["started_wall"], 101.)

    def test_frames_carry_their_delay_and_size_and_the_package_summarises_them(self):
        recorder = replay.EpisodeRecorder()
        for index, delay in enumerate((.5, 33., None)):
            recorder.add(g2_request(index + 1)["params"], b"r", kind="episode", received_wall=float(index),
                         answer_s=0., frame_bytes=1000 * (index + 1), delay_s=delay,
                         stamp_status="ok" if delay is not None else "future")
        document = replay.build_package(recorder, meta={}, outcome={})
        self.assertEqual([frame["delay_s"] for frame in document["frames"]], [.5, 33., None])
        self.assertEqual([frame.get("stamp") for frame in document["frames"]], [None, None, "future"])
        self.assertEqual(document["frame_delay"], {"stamped": 2, "max_delay_s": 33., "p95_delay_s": 33.,
                                                "max_frame_bytes": 3000})

    def test_thumbnails_are_made_off_the_frame_thread(self):
        calls = []
        original = replay._thumbnail

        def spy(record, max_px=160):
            calls.append(threading.get_ident())
            return original(record, max_px)

        replay._thumbnail = spy
        self.addCleanup(setattr, replay, "_thumbnail", original)
        recorder = replay.EpisodeRecorder(thumbnails="all")
        for stamp in (1, 2, 3):
            recorder.add(g2_request(stamp)["params"], b"r", kind="episode", received_wall=float(stamp), answer_s=0.,
                         frame_bytes=1)
        frames, _ = recorder.snapshot()
        self.assertTrue(all("thumbnail" in frame["observation"]["images"]["head"] for frame in frames))
        self.assertTrue(calls)
        self.assertNotIn(threading.get_ident(), calls)                      # never on the caller's (frame) thread
        self.assertEqual(recorder.thumbnails_skipped, 0)

    def test_a_busy_thumbnail_thread_skips_frames_instead_of_waiting(self):
        gate = threading.Event()
        original = replay._thumbnail
        replay._thumbnail = lambda record, max_px=160: (gate.wait(10), original(record, max_px))[1]
        self.addCleanup(setattr, replay, "_thumbnail", original)
        recorder = replay.EpisodeRecorder(thumbnails="all")
        started = time.monotonic()
        for stamp in range(1, 3 + replay.THUMBNAIL_QUEUE + 3):
            recorder.add(g2_request(stamp)["params"], b"r", kind="episode", received_wall=float(stamp), answer_s=0.,
                         frame_bytes=1)
        self.assertLess(time.monotonic() - started, 5)
        self.assertGreater(recorder.thumbnails_skipped, 0)
        gate.set()
        frames, _ = recorder.snapshot()
        document = replay.build_package(recorder, meta={}, outcome={})
        self.assertEqual(document["thumbnails_skipped"], recorder.thumbnails_skipped)
        self.assertIn("thumbnail", frames[0]["observation"]["images"]["head"])

    def test_recorder_is_bounded(self):
        recorder = replay.EpisodeRecorder(max_bytes=1)
        for stamp in (1, 2, 3):
            recorder.add(g2_request(stamp)["params"], b"r", kind="episode", received_wall=1., answer_s=0.,
                         frame_bytes=1)
        self.assertEqual((len(recorder), recorder.dropped), (1, 2))

    def test_log_tail_drops_credential_lines(self):
        root = short_tmp(self)
        (root / "log").write_text("start\nAuthorization: Bearer sk-x\nOPENAI_API_KEY=sk-y\nexit 0\n")
        self.assertEqual(replay.log_tail(root / "log"), "start\nexit 0")


class CollectorTests(unittest.TestCase):
    def package(self):
        recorder = replay.EpisodeRecorder()
        recorder.add(g2_request(1)["params"], b"r1", kind="episode", received_wall=1., answer_s=.1, frame_bytes=10)
        return replay.build_package(recorder, meta={"session_id": "case-1", "session_sequence": 3,
                                                    "episode_number": 1, "routing": {"task": "g2op_x"}},
                                    outcome={})

    def test_the_collector_stores_posted_packages_and_never_serves_one(self):
        root = short_tmp(self)
        collecting = Collecting(self, root)
        exporter = replay.Exporter(collecting.url)
        result = exporter.send(self.package())
        self.assertEqual(result["status"], "stored", result)
        stored = collecting.packages()
        self.assertEqual(len(stored), 1)
        self.assertEqual(result["stored"], stored[0].name)
        self.assertIn("-agent-0-s0003-e001-case-1", stored[0].name)
        self.assertEqual(stat.S_IMODE(stored[0].stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(collecting.out.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(collecting.socket.stat().st_mode), 0o600)
        document = replay.load_package(stored[0])
        self.assertEqual(document["frames"][0]["reply"], base64.b64encode(b"r1").decode())
        index = [json.loads(line) for line in (collecting.out / "index.jsonl").read_text().splitlines()]
        self.assertEqual((index[0]["stored"], index[0]["task"], index[0]["frames"]), (stored[0].name, "g2op_x", 1))
        # Write-only: no method reads anything back, whatever the path.
        for method, target in (("GET", "/v1/episodes"), ("GET", "/" + stored[0].name), ("HEAD", "/"),
                               ("DELETE", "/v1/episodes")):
            status, body = unix_request(collecting.socket, method, target)
            self.assertEqual(status, 405, (method, target))
            self.assertNotIn(b"r1", body)
        status, _ = unix_request(collecting.socket, "POST", "/v1/episodes", b"not json",
                                 {"Content-Length": "8"})
        self.assertEqual(status, 400)
        status, _ = unix_request(collecting.socket, "POST", "/other", b"{}", {"Content-Length": "2"})
        self.assertEqual(status, 404)
        self.assertEqual(len(collecting.packages()), 1)

    def test_a_gzip_bomb_is_refused(self):
        import gzip
        with self.assertRaisesRegex(ValueError, "too_large"):
            replay._gunzip(gzip.compress(b"0" * 5000), limit=1000)

    def test_a_sealed_socket_directory_is_opened_only_for_the_connect(self):
        root = short_tmp(self)
        collecting = Collecting(self, root)
        os.chmod(collecting.socket_dir, 0)
        exporter = replay.Exporter(collecting.url, seal_dir=collecting.socket_dir, alive=lambda: False)
        self.assertEqual(exporter.send(self.package())["status"], "stored")
        self.assertEqual(stat.S_IMODE(collecting.socket_dir.stat().st_mode), 0)
        # An episode process alive: no connect at all, the directory stays closed.
        exporter.alive = lambda: True
        result = exporter.send(self.package())
        self.assertEqual((result["status"], result["error"]), ("skipped", "episode_process_alive"))
        self.assertEqual(stat.S_IMODE(collecting.socket_dir.stat().st_mode), 0)
        self.assertEqual(len(collecting.packages()), 1)

    def test_export_failures_never_raise(self):
        root = short_tmp(self)
        (root / "sock").mkdir()
        result = replay.Exporter("unix://" + str(root / "sock" / "absent.sock"), timeout_s=1.).send(self.package())
        self.assertEqual(result["status"], "failed")
        self.assertIn(result["error"], ("FileNotFoundError", "ConnectionRefusedError"))
        result = replay.Exporter("http://127.0.0.1:9", timeout_s=1.).send(self.package())
        self.assertEqual(result["status"], "failed")

    def test_the_whole_upload_is_bounded_not_only_each_socket_operation(self):
        """A collector that drips its answer a byte at a time never trips a per-operation timeout; the export still
        ends at --replay-timeout-s."""
        root = short_tmp(self)
        (root / "sock").mkdir()
        path = root / "sock" / "slow.sock"
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(path))
        listener.listen(1)
        self.addCleanup(listener.close)

        def drip():
            connection, _ = listener.accept()
            try:
                for _ in range(100):
                    connection.send(b"H")
                    time.sleep(.2)
            except OSError:
                pass
            finally:
                connection.close()

        threading.Thread(target=drip, daemon=True).start()
        exporter = replay.Exporter("unix://" + str(path), timeout_s=1.5)
        started = time.monotonic()
        result = exporter.send(self.package())
        self.assertLess(time.monotonic() - started, 4)
        self.assertEqual((result["status"], result["error"]), ("failed", "deadline"))

    def test_a_directory_left_sealed_by_a_killed_agent_is_reopened(self):
        root = short_tmp(self)
        collecting = Collecting(self, root)
        os.chmod(collecting.socket_dir, 0)                                  # what a SIGKILL leaves behind
        self.assertEqual(replay.socket_directory(collecting.url), collecting.socket_dir)
        self.assertEqual(stat.S_IMODE(collecting.socket_dir.stat().st_mode), 0o700)
        os.chmod(collecting.socket_dir, 0o300)                              # any other unreadable mode is refused
        self.addCleanup(os.chmod, collecting.socket_dir, 0o700)
        with self.assertRaisesRegex(ValueError, "unreadable"):
            replay.socket_directory(collecting.url)

    def test_targets_are_unix_sockets_or_loopback_http_only(self):
        self.assertEqual(replay.parse_target("unix:///replay/collector.sock"), ("unix", "/replay/collector.sock"))
        self.assertEqual(replay.parse_target("http://127.0.0.1:8123"), ("http", ("127.0.0.1", 8123, "")))
        for bad in ("http://10.0.0.1:80", "https://127.0.0.1:1", "unix:relative.sock", "http://u:p@127.0.0.1:1", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replay.parse_target(bad)

    def test_the_sealed_directory_must_hold_only_sockets(self):
        root = short_tmp(self)
        collecting = Collecting(self, root)
        self.assertEqual(replay.socket_directory(collecting.url), collecting.socket_dir)
        (collecting.socket_dir / "notes.txt").write_text("x")
        with self.assertRaisesRegex(ValueError, "only_sockets"):
            replay.socket_directory(collecting.url)
        with self.assertRaisesRegex(ValueError, "directory_invalid"):
            replay.socket_directory("unix:///collector.sock")


class SessionExportTests(unittest.TestCase):
    """The relay against the fake episode, exporting every finished episode."""

    def backend(self, url, **kw):
        root = short_tmp(self)
        self.runs = root / "runs"
        command = (sys.executable, str(FAKE), "--port", "{port}", "--record", "{run_dir}/fake.json",
                   "--mode", "act", *kw.pop("fake_args", ("--steps", "2")))
        settings = Settings(base_config=root, native_root=root, runs_root=self.runs, slot="auriga_t",
                            port=random.randint(20000, 40000), port_span=50, answer_budget_s=20., min_answer_s=.2,
                            hard_grace_s=1., startup_timeout_s=30., exit_grace_s=5., episode_command=command,
                            replay_export=url, model_route="primary", **kw)
        backend = HostedBackend(settings, tasks=TaskIndex(), renderer=fake_renderer)
        self.addCleanup(backend.close, 30)
        return backend

    def record(self):
        directory = sorted((self.runs / "auriga_t").iterdir())[-1]
        return json.loads((directory / "hosted-session.json").read_text())

    def wait_for(self, predicate, timeout=30):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(.05)
        self.fail("condition not reached")

    def test_every_finished_episode_is_exported_before_the_next_one_starts(self):
        collecting = Collecting(self, short_tmp(self))
        backend = self.backend(collecting.url)
        sent = []
        for episode in (0, 1):
            for stamp in (1, 2):
                request = g2_request(10 * episode + stamp, episode_idx=episode)
                sent.append(backend("s", pack(request)))
            sent.append(backend("s", pack(g2_request(10 * episode + 3, done=True, episode_idx=episode))))
        resend = backend("s", pack(g2_request(13, done=True, episode_idx=1)))   # a byte-identical resend
        self.assertEqual(resend, sent[-1])
        backend.on_session_close("s")
        self.wait_for(lambda: self.record()["closed_at"] is not None, 60)
        self.wait_for(lambda: all(entry.get("replay_export", {}).get("status") not in (None, "sending")
                                  for entry in self.record()["episodes"]), 30)
        record = self.record()
        self.assertEqual([entry["replay_export"]["status"] for entry in record["episodes"]], ["stored", "stored"])
        self.assertEqual(record["counts"]["replay_exports_stored"], 2)
        packages = [replay.load_package(path) for path in collecting.packages()]
        packages.sort(key=lambda document: document["episode_number"])
        self.assertEqual([document["episode_number"] for document in packages], [1, 2])
        first, second = packages
        self.assertEqual(replay.recorded_replies(first), sent[:3])                # the exact bytes we answered
        self.assertEqual(replay.recorded_replies(second), sent[3:])
        self.assertEqual(second["reply_kinds"].get("resend"), 1)
        self.assertEqual(first["routing"]["embodiment"], "g2_omnipicker")
        self.assertEqual(first["routing"]["request_task_name"], "pick_block_color")
        self.assertEqual(first["outcome"]["end_reason"], "next_episode:after_episode_done")
        self.assertEqual([document["model_route"] for document in packages], ["primary", "primary"])
        self.assertEqual(record["model_route"], "primary")
        self.assertEqual([entry["model_route"] for entry in record["episodes"]], ["primary", "primary"])
        self.assertEqual(second["outcome"]["end_reason"], "session:session_close")
        self.assertEqual(first["outcome"]["process"]["exit_code"], 0)
        self.assertTrue(first["outcome"]["launched"])
        self.assertTrue(first["identity"]["episode_done_seen"])
        self.assertTrue(all(kind.startswith(("episode", "relay_hold")) for kind in first["reply_kinds"]))
        # Exported before the second episode's process started: the second launch waited for the retirement.
        exported = record["episodes"][0]["replay_export"]
        self.assertFalse(record["episodes"][1]["launch"]["previous_still_running"])
        self.assertLess(exported["seconds"], 10)

    def test_a_stalled_collector_never_holds_up_the_next_episode(self):
        """The collector accepts the connection and never answers: the finished episode is sealed and the next one
        starts at once; the upload fails at --replay-timeout-s in its own thread."""
        root = short_tmp(self)
        (root / "sock").mkdir()
        path = root / "sock" / "stalled.sock"
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(path))
        listener.listen(8)                                                   # never accepted, never answered
        self.addCleanup(listener.close)
        backend = self.backend("unix://" + str(path), replay_timeout_s=6., host_file_guard=True)
        for stamp in (1, 2):
            backend("s", pack(g2_request(stamp, episode_idx=0)))
        backend("s", pack(g2_request(3, done=True, episode_idx=0)))
        started = time.monotonic()
        self.assertIn("left_arm", unpack(backend("s", pack(g2_request(11, episode_idx=1))))["result"])
        self.wait_for(lambda: backend._current.state == "linked", 30)
        launch_wait = time.monotonic() - started
        session = backend._current
        first = session.record["episodes"][0]
        self.assertIsNotNone(first.get("sealed"))                           # sealed before the next launch
        self.assertEqual(first["replay_export"]["status"], "sending")
        self.assertLess(session.record["episodes"][1]["launch"]["previous_exit_wait_s"], 5.)
        self.assertLess(launch_wait, 20.)
        self.wait_for(lambda: first["replay_export"]["status"] == "failed", 30)
        self.assertIn(first["replay_export"]["error"], ("deadline", "TimeoutError"))
        self.assertLess(first["replay_export"]["seconds"], 10.)

    def test_an_unreachable_collector_changes_nothing_for_the_episode(self):
        root = short_tmp(self)
        (root / "sock").mkdir()
        backend = self.backend("unix://" + str(root / "sock" / "missing.sock"))
        for stamp in (1, 2):
            self.assertIn("left_arm", unpack(backend("s", pack(g2_request(stamp))))["result"])
        unpack(backend("s", pack(g2_request(3, done=True))))
        backend.on_session_close("s")
        self.wait_for(lambda: self.record()["closed_at"] is not None, 60)
        record = self.record()
        self.assertEqual(record["episodes"][0]["replay_export"]["status"], "failed")
        self.assertEqual(record["process"]["exit_code"], 0)
        self.assertEqual(record["counts"]["episode_replies"], 3)

    def test_without_the_flag_nothing_is_recorded(self):
        backend = self.backend(None)
        unpack(backend("s", pack(g2_request(1))))
        self.assertIsNone(backend._current.recorder)
        backend.on_session_close("s")
        self.wait_for(lambda: self.record()["closed_at"] is not None, 60)
        self.assertNotIn("replay_export", self.record()["episodes"][0])


class ReplayServerTests(unittest.TestCase):
    def recorded(self, count=4):
        recorder = replay.EpisodeRecorder()
        requests = []
        for stamp in range(1, count + 1):
            request = g2_request(stamp, done=stamp == count)
            request["params"]["states"]["arm_joint_states"] = [.01 * stamp] * 14
            requests.append(request)
            recorder.add(request["params"], pack({"result": {"stamp": stamp}}), kind="episode",
                         received_wall=float(stamp), answer_s=.1, frame_bytes=100)
        return requests, replay.build_package(recorder, meta={"routing": {"runtime": "isaac"}}, outcome={})

    def client(self, server):
        from websockets.sync.client import connect
        link = connect(f"ws://127.0.0.1:{server.port}/", max_size=None, ping_interval=None)
        self.addCleanup(link.close)
        return link

    def test_recorded_replies_in_order_and_zero_divergence(self):
        requests, document = self.recorded()
        server = replay.ReplayServer(document)
        server.start()
        self.addCleanup(server.close)
        link = self.client(server)
        link.send(b"")
        self.assertEqual(link.recv(timeout=5), b"")                         # the client's warmup round trip
        for stamp, request in enumerate(requests, 1):
            link.send(pack(request))
            self.assertEqual(unpack(link.recv(timeout=5)), {"result": {"stamp": stamp}})
        link.send(pack(requests[-1]))                                        # past the recording: a hold
        self.assertIn("left_arm", unpack(link.recv(timeout=5))["result"])
        report = server.report()
        self.assertEqual((report["compared"], report["max_joint_diff"], report["first_exceeding"]), (4, 0., None))
        self.assertEqual(report["beyond_recording"], 1)
        self.assertTrue(report["prompt_match"])

    def test_divergence_reports_the_first_frame_above_the_tolerance(self):
        requests, document = self.recorded()
        local = [replay.observation(request["params"]) for request in requests]
        local[2]["states"]["arm_joint_states"][3] += .01
        local[3]["states"]["gripper_states"] = [0.]                          # a length change is infinite
        report = replay.divergence([frame["observation"] for frame in document["frames"]], local, 1e-3)
        self.assertEqual(report["first_exceeding"]["frame"], 2)
        self.assertEqual(report["first_exceeding"]["key"], "arm_joint_states")
        self.assertAlmostEqual(report["first_exceeding"]["diff"], .01, places=6)
        self.assertEqual(report["per_key_max"]["gripper_states"], "inf")
        self.assertEqual(report["initial_joint_diff"], 0.)

    def test_a_probe_ends_the_episode_after_the_first_frames(self):
        requests, document = self.recorded()
        server = replay.ReplayServer(document, stop_after=1, keep_first_params=True)
        server.start()
        self.addCleanup(server.close)
        link = self.client(server)
        link.send(pack(requests[0]))
        self.assertEqual(unpack(link.recv(timeout=5)), {"result": {"stamp": 1}})
        link.send(pack(requests[1]))
        self.assertEqual(unpack(link.recv(timeout=5))["result"]["agent2act"]["status"], "planning_exhausted")
        self.assertIn("images", server.first_params)
        # Thumbnail distance: a package without thumbnails has none to compare.
        self.assertIsNone(replay.image_distance(document["frames"][0]["observation"], server.first_params))
        obs = replay.observation(requests[0]["params"], thumbnails=True)
        self.assertLess(replay.image_distance(obs, server.first_params), 2.)


if __name__ == "__main__":
    unittest.main()
