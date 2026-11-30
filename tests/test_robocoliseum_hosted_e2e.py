"""Offline end-to-end: the official tunnel client + hosted agent against a mock gateway.

Needs AURIGA_RC_OFFICIAL_SCRIPTS = the official ``challenge-route-inference/scripts`` directory
(tunnel_client.py, agent_identity.py, common.py). The mock implements the documented gateway side
(``challenge-run-agent`` appendix: Bearer dial with job/agent query, unknown control, warmup -> ready,
queued, session_open, framed data, session_close, an unclean drop inside a session, a redial with the
same agent id and no control replay, drain). Episodes are tests/robocoliseum_hosted_fake_episode.py.
Never contacts the platform, a model or a simulator.
"""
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
import urllib.parse

import msgpack

from test_robocoliseum_hosted_mode import (FAKE, PROFILES, fake_renderer, g2_request, newton_request, pack,
                                           robot_request, unpack)

OFFICIAL = os.environ.get("AURIGA_RC_OFFICIAL_SCRIPTS")
GENIE = os.environ.get("AURIGA_GENIE36_ROOT")
JOB_UUID = "04113815-2212-4b20-909b-903577ebc147"
TOKEN = "mock-private-credential-never-print"


@unittest.skipUnless(OFFICIAL, "AURIGA_RC_OFFICIAL_SCRIPTS (official challenge-route-inference/scripts) is required")
class HostedTunnelEndToEnd(unittest.TestCase):
    def setUp(self):
        from auriga.apps.robocoliseum_hosted.agent import load_official
        self.official, _ = load_official(OFFICIAL)

    def test_sessions_reconnect_resend_and_drain_through_the_official_client(self):
        from websockets.sync.server import serve
        from auriga.apps.robocoliseum_hosted.agent import run
        from auriga.apps.robocoliseum_hosted.episode import Settings
        from auriga.apps.robocoliseum_hosted.routing import TaskIndex
        from auriga.apps.robocoliseum_hosted.session import HostedBackend
        encode = self.official["tunnel_client"].encode_data_frame
        decode = self.official["tunnel_client"].decode_data_frame
        seen = {"connections": {}, "replies": [], "errors": [], "controls": []}
        frame4 = pack(g2_request(4))

        def exchange(ws, sid, payload):
            ws.send(encode(sid, payload))
            got_sid, reply = decode(ws.recv(timeout=60))
            if got_sid != sid:
                raise AssertionError("session id not echoed")
            decoded = unpack(reply)
            if not isinstance(decoded.get("result"), dict) or "error" in decoded:
                raise AssertionError("not a CoRobot result: " + repr(decoded)[:200])
            seen["replies"].append((sid, decoded["result"]))
            return decoded["result"]

        def gateway(ws):
            try:
                if ws.request.headers.get("Authorization") != "Bearer " + TOKEN:
                    raise AssertionError("wrong tunnel credential")
                query = urllib.parse.parse_qs(urllib.parse.urlsplit(ws.request.path).query)
                if query["job"] != [JOB_UUID]:
                    raise AssertionError("wrong job")
                agent = query["agent"][0]
                count = seen["connections"][agent] = seen["connections"].get(agent, 0) + 1
                if count == 1:
                    ws.send(json.dumps({"type": "unknown_future_control"}))
                    ws.send(json.dumps({"type": "warmup"}))
                    seen["controls"].append(json.loads(ws.recv(timeout=30))["type"])
                    ws.send(json.dumps({"type": "queued", "reason": "no_gpu_available"}))
                    ws.send(json.dumps({"type": "session_open", "session_id": "case-1"}))
                    for stamp in (1, 2, 3):
                        exchange(ws, "case-1", pack(g2_request(stamp)))
                    ws.send(encode("case-1", frame4))
                    ws.socket.shutdown(socket.SHUT_RDWR)  # unclean drop: the answer to frame 4 is lost
                    return
                # Redial inside the reconnect window: no control replay; the simulator resends frame 4.
                exchange(ws, "case-1", frame4)
                exchange(ws, "case-1", pack(g2_request(5)))
                exchange(ws, "case-1", pack(g2_request(6, done=True)))
                ws.send(json.dumps({"type": "session_close", "session_id": "case-1"}))
                ws.send(json.dumps({"type": "session_open", "session_id": "case-2"}))
                refused = exchange(ws, "case-2", pack(robot_request("x_sim", "mystery", arm_dof=6)))
                if refused.get("agent2act", {}).get("termination_reason") != "no_valid_hold":
                    raise AssertionError("a refused robot must get the main Isaac termination")
                ws.send(json.dumps({"type": "session_close", "session_id": "case-2"}))
                ws.send(json.dumps({"type": "drain"}))
                try:
                    ws.recv(timeout=10)
                except Exception:
                    pass
            except Exception as error:  # noqa: BLE001
                seen["errors"].append(repr(error))

        with tempfile.TemporaryDirectory() as tmp, serve(gateway, "127.0.0.1", 0) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            root = Path(tmp)
            state = root / "job.env"
            self.official["common"].write_state(state, {
                "JOB_ID": 7, "JOB_UUID": JOB_UUID, "JOB_TOKEN": TOKEN, "PARALLELISM": 1,
                "TUNNEL_ENDPOINT": f"ws://127.0.0.1:{server.socket.getsockname()[1]}/api/challenge/tunnel"})
            runs = root / "runs"
            command = (sys.executable, str(FAKE), "--port", "{port}", "--record", "{run_dir}/fake.json",
                       "--mode", "act", "--steps", "20")
            settings = Settings(base_config=root, native_root=root, runs_root=runs, slot="auriga_0",
                                port=random.randint(20000, 40000), port_span=50, answer_budget_s=20.,
                                min_answer_s=.2, hard_grace_s=1., exit_grace_s=10., episode_command=command)

            class Backend(HostedBackend):
                def check(self, names=None):
                    return {"g2_omnipicker": {}}

            backend = Backend(settings, tasks=TaskIndex(), renderer=fake_renderer)
            code = run(settings, official_dir=OFFICIAL, state_file=state, state_dir=root / "ids", backend=backend)
            self.assertEqual(code, 0)
            self.assertEqual(seen["errors"], [])
            self.assertEqual(seen["controls"], ["ready"])
            self.assertEqual(list(seen["connections"].values()), [2])  # one agent id, redialled once
            agent_id = next(iter(seen["connections"]))
            self.assertEqual((root / "ids" / f"agent_{JOB_UUID}_auriga_0.id").read_text().strip(), agent_id)
            sessions = sorted((runs / "auriga_0").glob("0*"))
            self.assertEqual(len(sessions), 2)
            first = json.loads((sessions[0] / "hosted-session.json").read_text())
            self.assertEqual(first["counts"]["resends"], 1)
            self.assertEqual(first["close_reason"], "session_close")
            fake = json.loads((sessions[0] / "fake.json").read_text())
            self.assertEqual(fake["requests"], first["counts"]["forwarded"])  # the resend never reached it
            self.assertEqual(fake["terminal"]["source"], "official_episode_done")
            second = json.loads((sessions[1] / "hosted-session.json").read_text())
            self.assertTrue(second["route"]["refused"])
            agent = json.loads((runs / "auriga_0" / "agent.json").read_text())
            self.assertEqual((agent["phase"], agent["exit_code"]), ("DRAINED", 0))
            self.assertEqual(agent["state_history"], ["QUEUED", "WARMUP", "RUNNING", "DRAINING"])
            # Every frame is counted; the fixtures' counter stamps are not wall-clock stamps, so none is used.
            self.assertEqual(agent["frame_delay"]["frames"], first["counts"]["frames"] + second["counts"]["frames"])
            self.assertEqual(agent["frame_delay"]["stamped"], 0)
            self.assertIsNone(agent["frame_delay"]["max_delay_s"])
            for path in runs.rglob("*"):
                if path.is_file():
                    self.assertNotIn(TOKEN, path.read_text(errors="replace"))

    def _compliant_session(self, root, *, base_config, flags, decoy=False):
        """One platform session through the official client and the real render_config, with the shipped
        submission config on a host layout under ``root`` ($HOME = root/home, the stripped native root and the
        episode tree inside it). Returns (agent exit code or the raised error, policy configs, session records)."""
        from websockets.sync.server import serve
        from auriga.apps.robocoliseum_hosted.agent import run
        from auriga.apps.robocoliseum_hosted.episode import Settings
        from auriga.apps.robocoliseum_hosted.routing import TaskIndex
        from auriga.apps.robocoliseum_hosted.session import HostedBackend
        from test_robocoliseum_hosted_mode import episode_tree, stripped_native_root
        from test_robocoliseum_submission_host_guard import Layout, full_genie
        encode = self.official["tunnel_client"].encode_data_frame
        decode = self.official["tunnel_client"].decode_data_frame
        seen = {"errors": [], "dialed": 0}

        def gateway(ws):
            seen["dialed"] += 1
            try:
                ws.send(json.dumps({"type": "warmup"}))
                ws.recv(timeout=30)
                ws.send(json.dumps({"type": "session_open", "session_id": "case-1"}))
                for stamp in (1, 2, 3):
                    ws.send(encode("case-1", pack(g2_request(stamp, done=stamp == 3))))
                    sid, reply = decode(ws.recv(timeout=60))
                    if sid != "case-1" or not isinstance(unpack(reply).get("result"), dict):
                        raise AssertionError("not a CoRobot result")
                ws.send(json.dumps({"type": "session_close", "session_id": "case-1"}))
                ws.send(json.dumps({"type": "drain"}))
                try:
                    ws.recv(timeout=10)
                except Exception:
                    pass
            except Exception as error:  # noqa: BLE001
                seen["errors"].append(repr(error))

        layout = Layout(root)
        native = stripped_native_root(layout.home / "deploy/genie-public-3.6", GENIE)
        tree = episode_tree(layout.tree)
        if decoy:
            full_genie(layout.home / "exp/references/genie_sim_v36")
        with serve(gateway, "127.0.0.1", 0) as server, layout.environ:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            state = root / "job.env"
            self.official["common"].write_state(state, {
                "JOB_ID": 7, "JOB_UUID": JOB_UUID, "JOB_TOKEN": TOKEN, "PARALLELISM": 1,
                "TUNNEL_ENDPOINT": f"ws://127.0.0.1:{server.socket.getsockname()[1]}/api/challenge/tunnel"})
            runs = root / "runs"
            command = (sys.executable, str(FAKE), "--port", "{port}", "--record", "{run_dir}/fake.json",
                       "--mode", "act", "--steps", "2")
            settings = Settings(base_config=base_config, native_root=native, runs_root=runs, slot="auriga_0",
                                port=random.randint(20000, 40000), port_span=50, answer_budget_s=20.,
                                min_answer_s=.2, hard_grace_s=1., exit_grace_s=10., episode_command=command,
                                repo_root=tree, enabled=("g2_omnipicker",),
                                profiles=Path(__file__).resolve().parents[1] / "configs/robocoliseum-submission-s2-profiles.json",
                                **flags)
            backend = HostedBackend(settings, tasks=TaskIndex.from_native_root(native))
            try:
                outcome = run(settings, official_dir=OFFICIAL, state_file=state, state_dir=root / "ids",
                              backend=backend)
            except Exception as error:  # noqa: BLE001  (refusals before dialing)
                outcome = error
        sessions = sorted((runs / "auriga_0").glob("0*"))
        records = [json.loads((path / "hosted-session.json").read_text()) for path in sessions]
        seen["sealed_modes"] = {}
        for path in sessions:  # --host-file-guard closed the finished episode's files (mode 0); open them again
            for child in path.iterdir():
                seen["sealed_modes"][child.name] = stat.S_IMODE(child.lstat().st_mode)
                child.chmod(0o755 if child.is_dir() else 0o644)
        configs = [json.loads((path / "policy-config.json").read_text()) for path in sessions]
        seen["agent"] = json.loads((runs / "auriga_0" / "agent.json").read_text()) if (runs / "auriga_0" / "agent.json").exists() else None
        seen["state_mode"] = stat.S_IMODE(state.stat().st_mode)
        return outcome, configs, records, seen

    @unittest.skipUnless(GENIE, "AURIGA_GENIE36_ROOT (a Genie Sim 3.6 checkout to strip) is required")
    def test_compliant_config_behind_the_host_guard_and_with_the_waiver(self):
        from auriga.core.config import ConfigError
        base = Path(__file__).resolve().parents[1] / "configs/robocoliseum-submission-s2.json"
        with tempfile.TemporaryDirectory() as tmp:
            code, configs, records, seen = self._compliant_session(Path(tmp), base_config=base,
                                                                   flags={"host_file_guard": True})
            self.assertEqual((code, seen["errors"]), (0, []))
            self.assertEqual(len(configs), 1)
            rc, features = configs[0]["robocoliseum"], configs[0]["features"]
            self.assertEqual((rc["submission_compliance"], rc["submission_host_guard"],
                              rc["submission_allow_unsandboxed_actor"], features["sandbox_enabled"]),
                             (True, True, False, False))
            guard = records[0]["launch"]["submission_guard"]
            self.assertEqual((guard["file_access"], guard["waived"], guard["host_guard"]["passed"]),
                             ("host_guard", [], True))
            self.assertEqual(rc["submission_host_guard_runs_root"], str((Path(tmp) / "runs").resolve()))
            self.assertIn(str((Path(tmp) / "job.env").resolve()), rc["submission_host_guard_paths"])
            # The finished episode's files were closed, the session record was not; the state file is back.
            sealed = records[0]["episodes"][0]["sealed"]["paths"]
            self.assertIn("policy-config.json", sealed)
            self.assertNotIn("hosted-session.json", sealed)
            self.assertEqual(seen["sealed_modes"]["policy-config.json"], 0)
            self.assertNotEqual(seen["sealed_modes"]["hosted-session.json"], 0)
            self.assertEqual(seen["state_mode"], 0o600)
            agent = seen["agent"]
            self.assertEqual((agent["non_dumpable"], agent["waivers"], agent["source"]["kind"]),
                             (True, [], "submission_export"))
            self.assertEqual(records[0]["source"], agent["source"])
        with tempfile.TemporaryDirectory() as tmp:
            # A readable Genie checkout under $HOME: the agent refuses before it ever dials the platform.
            outcome, configs, _, seen = self._compliant_session(Path(tmp), base_config=base,
                                                                flags={"host_file_guard": True}, decoy=True)
            self.assertIsInstance(outcome, ValueError)
            self.assertRegex(str(outcome), "submission_host_guard_refused:4:")
            self.assertEqual((seen["dialed"], configs), (0, []))
            self.assertEqual(seen["state_mode"], 0o600)  # restored after the refusal too
        with tempfile.TemporaryDirectory() as tmp:
            # The local-estimation waiver in the config file is refused without the flag ...
            document = json.loads(base.read_text())
            document["features"]["sandbox_enabled"] = False
            document["robocoliseum"]["submission_allow_unsandboxed_actor"] = True
            for key in ("ik_solver_config", "control_binding"):
                document["robocoliseum"][key] = str((base.parent / document["robocoliseum"][key]).resolve())
            waived = Path(tmp) / "waived.json"
            waived.write_text(json.dumps(document))
            outcome, _, _, seen = self._compliant_session(Path(tmp) / "a", base_config=waived, flags={})
            self.assertIsInstance(outcome, ConfigError)
            self.assertIn("hosted_unsandboxed_waiver_requires_flag", str(outcome))
            self.assertEqual(seen["dialed"], 0)
            # ... and runs, recorded, with it (also from the shipped sandboxed config).
            for config_file, root in ((waived, Path(tmp) / "b"), (base, Path(tmp) / "c")):
                code, configs, records, seen = self._compliant_session(root, base_config=config_file,
                                                                       flags={"allow_unsandboxed_actor": True})
                self.assertEqual((code, seen["errors"]), (0, []))
                rc, features = configs[0]["robocoliseum"], configs[0]["features"]
                self.assertEqual((rc["submission_compliance"], rc["submission_allow_unsandboxed_actor"],
                                  features["sandbox_enabled"]), (True, True, False))
                guard = records[0]["launch"]["submission_guard"]
                self.assertEqual((guard["file_access"], guard["waived"]),
                                 ("unsandboxed_waiver", ["features.sandbox_enabled"]))

    def test_a_route_down_pause_exits_3_and_restores_the_job_files(self):
        """run() -> _serve -> route monitor -> pause -> exit code 3, agent.json PAUSED_ROUTE_DOWN, sealed files back."""
        from http.server import ThreadingHTTPServer
        from unittest import mock
        from websockets.sync.server import serve
        from auriga.apps.robocoliseum_hosted.agent import run
        from auriga.apps.robocoliseum_hosted.episode import Settings
        from auriga.apps.robocoliseum_hosted.routing import TaskIndex
        from auriga.apps.robocoliseum_hosted.session import HostedBackend
        from test_robocoliseum_hosted_route_health import _Provider
        encode = self.official["tunnel_client"].encode_data_frame
        decode = self.official["tunnel_client"].decode_data_frame
        seen = {"errors": [], "dialed": 0, "replies": [], "closed": False, "modes": []}

        def gateway(ws):
            seen["dialed"] += 1
            try:
                ws.send(json.dumps({"type": "warmup"}))
                ws.recv(timeout=30)
                ws.send(json.dumps({"type": "session_open", "session_id": "case-1"}))
                ws.send(encode("case-1", pack(g2_request(1))))
                sid, reply = decode(ws.recv(timeout=60))
                seen["replies"].append(unpack(reply)["result"])
                seen["modes"].append(stat.S_IMODE(state.stat().st_mode))   # sealed while the agent runs
                while True:  # no drain: only the agent's pause ends this connection
                    ws.recv(timeout=60)
            except Exception as error:  # noqa: BLE001
                if "ConnectionClosed" in type(error).__name__:
                    seen["closed"] = True
                else:
                    seen["errors"].append(repr(error))

        provider = ThreadingHTTPServer(("127.0.0.1", 0), _Provider)
        threading.Thread(target=provider.serve_forever, daemon=True).start()
        _Provider.seen, _Provider.mode = [], "503"
        try:
            with tempfile.TemporaryDirectory() as tmp, serve(gateway, "127.0.0.1", 0) as server, \
                    mock.patch.dict(os.environ, {"AURIGA_TEST_ROUTE_URL": f"http://127.0.0.1:{provider.server_address[1]}/v1",
                                                 "AURIGA_TEST_ROUTE_KEY": "sk-test-not-a-real-key"}):
                threading.Thread(target=server.serve_forever, daemon=True).start()
                root = Path(tmp)
                state = root / "job.env"
                self.official["common"].write_state(state, {
                    "JOB_ID": 7, "JOB_UUID": JOB_UUID, "JOB_TOKEN": TOKEN, "PARALLELISM": 1,
                    "TUNNEL_ENDPOINT": f"ws://127.0.0.1:{server.socket.getsockname()[1]}/api/challenge/tunnel"})
                runs = root / "runs"
                command = (sys.executable, str(FAKE), "--port", "{port}", "--record", "{run_dir}/fake.json",
                           "--mode", "act", "--steps", "20")
                settings = Settings(base_config=Path(__file__).resolve().parents[1] / "configs/robocoliseum-submission-s2.json",
                                    native_root=root, runs_root=runs, slot="auriga_0",
                                    port=random.randint(20000, 40000), port_span=50, answer_budget_s=20.,
                                    min_answer_s=.2, hard_grace_s=1., exit_grace_s=10., episode_command=command,
                                    endpoint_env="AURIGA_TEST_ROUTE_URL", api_key_env="AURIGA_TEST_ROUTE_KEY",
                                    host_file_guard=True, route_probe_failures=1, route_probe_down_interval_s=.5,
                                    route_down_pause_s=3.)

                class Backend(HostedBackend):
                    def check(self, names=None):
                        return {"g2_omnipicker": {}}

                backend = Backend(settings, tasks=TaskIndex(), renderer=fake_renderer)
                code = run(settings, official_dir=OFFICIAL, state_file=state, state_dir=root / "ids", backend=backend)
                self.assertEqual(code, 3)
                time.sleep(.5)
                self.assertEqual(seen["errors"], [])
                self.assertEqual(seen["dialed"], 1)
                self.assertTrue(seen["closed"])
                self.assertEqual(seen["modes"], [0])                    # the job file was sealed meanwhile ...
                self.assertEqual(stat.S_IMODE(state.stat().st_mode), 0o600)  # ... and is back after the pause
                self.assertIn("left_arm", seen["replies"][0])           # the route-down startup hold
                agent = json.loads((runs / "auriga_0" / "agent.json").read_text())
                self.assertEqual((agent["phase"], agent["exit_code"]), ("PAUSED_ROUTE_DOWN", 3))
                self.assertTrue(agent["route_health"]["down"])
                self.assertEqual(agent["route_health"]["model"], "gpt-6.2-astra")
                self.assertEqual(backend._episodes, [])                  # no episode was launched
                session = json.loads(next((runs / "auriga_0").glob("0*/hosted-session.json")).read_text())
                self.assertGreaterEqual(session["counts"]["route_down_holds"], 1)
                self.assertTrue(all(item["body"]["model"] == "gpt-6.2-astra" for item in _Provider.seen))
        finally:
            provider.shutdown()
            provider.server_close()

    def test_replay_packages_leave_through_the_sealed_socket_and_replay_byte_identically(self):
        """run() with --host-file-guard and --replay-export: the socket directory is closed while the agent runs, each
        finished episode's package reaches the host collector with the exact replies the gateway received, and the
        replay server answers the same requests with the same bytes (divergence 0)."""
        from websockets.sync.client import connect
        from websockets.sync.server import serve
        from auriga.apps.robocoliseum_hosted import replay
        from auriga.apps.robocoliseum_hosted.agent import run
        from auriga.apps.robocoliseum_hosted.episode import Settings
        from auriga.apps.robocoliseum_hosted.routing import TaskIndex
        from auriga.apps.robocoliseum_hosted.session import HostedBackend
        from test_robocoliseum_hosted_replay import Collecting
        encode = self.official["tunnel_client"].encode_data_frame
        decode = self.official["tunnel_client"].decode_data_frame
        seen = {"errors": [], "replies": [], "modes": []}
        requests = [g2_request(stamp, done=stamp == 4) for stamp in (1, 2, 3, 4)]
        for stamp, request in enumerate(requests, 1):
            request["params"]["states"]["arm_joint_states"] = [.01 * stamp] * 14

        def gateway(ws):
            try:
                ws.send(json.dumps({"type": "warmup"}))
                ws.recv(timeout=30)
                ws.send(json.dumps({"type": "session_open", "session_id": "case-r"}))
                for request in requests:
                    ws.send(encode("case-r", pack(request)))
                    sid, reply = decode(ws.recv(timeout=60))
                    seen["replies"].append(reply)
                    seen["modes"].append(stat.S_IMODE(collecting.socket_dir.stat().st_mode))
                ws.send(json.dumps({"type": "session_close", "session_id": "case-r"}))
                time.sleep(3)
                ws.send(json.dumps({"type": "drain"}))
                try:
                    ws.recv(timeout=20)
                except Exception:
                    pass
            except Exception as error:  # noqa: BLE001
                seen["errors"].append(repr(error))

        root = Path(tempfile.mkdtemp(prefix="rpe-", dir="/tmp"))
        self.addCleanup(lambda: __import__("shutil").rmtree(root, ignore_errors=True))
        collecting = Collecting(self, root)
        with serve(gateway, "127.0.0.1", 0) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            state = root / "job.env"
            self.official["common"].write_state(state, {
                "JOB_ID": 7, "JOB_UUID": JOB_UUID, "JOB_TOKEN": TOKEN, "PARALLELISM": 1,
                "TUNNEL_ENDPOINT": f"ws://127.0.0.1:{server.socket.getsockname()[1]}/api/challenge/tunnel"})
            runs = root / "runs"
            command = (sys.executable, str(FAKE), "--port", "{port}", "--record", "{run_dir}/fake.json",
                       "--mode", "act", "--steps", "3")
            settings = Settings(base_config=root, native_root=root, runs_root=runs, slot="auriga_0",
                                port=random.randint(20000, 40000), port_span=50, answer_budget_s=20.,
                                min_answer_s=.2, hard_grace_s=1., exit_grace_s=10., episode_command=command,
                                host_file_guard=True, replay_export=collecting.url, model_route="micu")

            class Backend(HostedBackend):
                def check(self, names=None):
                    return {"g2_omnipicker": {}}

            backend = Backend(settings, tasks=TaskIndex(), renderer=fake_renderer)
            code = run(settings, official_dir=OFFICIAL, state_file=state, state_dir=root / "ids", backend=backend)
        self.assertEqual(code, 0)
        self.assertEqual(seen["errors"], [])
        self.assertEqual(seen["modes"], [0] * 4)                               # sealed while episodes ran
        self.assertEqual(stat.S_IMODE(collecting.socket_dir.stat().st_mode), 0o700)  # restored at exit
        agent = json.loads((runs / "auriga_0" / "agent.json").read_text())
        self.assertEqual(agent["replay_export"], {"target": "unix", "sealed": True, "thumbnails": "off"})
        self.assertIn(str(collecting.socket_dir), agent["sealed_files"])
        # The sealed socket directory is a host guard path too: every launch's guard proves it unreachable.
        self.assertIn(str(collecting.socket_dir.resolve()), backend.settings.host_guard_paths)
        session = json.loads(next((runs / "auriga_0").glob("0*/hosted-session.json")).read_text())
        self.assertEqual(session["episodes"][0]["replay_export"]["status"], "stored")
        packages = collecting.packages()
        self.assertEqual(len(packages), 1)
        document = replay.load_package(packages[0])
        self.assertEqual(document["job_uuid"], JOB_UUID)
        self.assertEqual((agent["model_route"], document["model_route"]), ("micu", "micu"))
        self.assertEqual(replay.recorded_replies(document), seen["replies"])
        for path in [*runs.rglob("*"), packages[0]]:
            if path.is_file() and os.access(path, os.R_OK):
                self.assertNotIn(TOKEN, path.read_text(errors="replace"))
        self.assertNotIn(TOKEN, json.dumps(document))
        # Replay: the same requests get the same bytes and the states match exactly.
        player = replay.ReplayServer(document)
        player.start()
        try:
            link = connect(f"ws://127.0.0.1:{player.port}/", max_size=None, ping_interval=None)
            replayed = []
            for request in requests:
                link.send(pack(request))
                replayed.append(link.recv(timeout=10))
            link.close()
        finally:
            player.close()
        self.assertEqual(replayed, seen["replies"])
        report = player.report()
        self.assertEqual((report["compared"], report["max_joint_diff"], report["first_exceeding"]), (4, 0., None))

    def test_a_hold_only_newton_session_through_the_official_client_exports_replayable_packages(self):
        """--profiles with hosted_hold_only (Newton wok_flip): every frame of the session is answered with a 75-row
        hold pinned to its episode's first frame, nothing is launched or rendered, each of its two episodes leaves one
        replay package of its exact replies, and the replay server answers the same requests with the same bytes."""
        from websockets.sync.client import connect
        from websockets.sync.server import serve
        from auriga.apps.robocoliseum_hosted import replay
        from auriga.apps.robocoliseum_hosted.agent import run
        from auriga.apps.robocoliseum_hosted.episode import Settings
        from auriga.apps.robocoliseum_hosted.routing import TaskIndex
        from auriga.apps.robocoliseum_hosted.session import HostedBackend
        from test_robocoliseum_hosted_replay import Collecting
        encode = self.official["tunnel_client"].encode_data_frame
        decode = self.official["tunnel_client"].decode_data_frame
        seen = {"errors": [], "replies": []}
        requests = [newton_request(stamp, episode_idx=episode) for stamp, episode in ((1, 0), (2, 0), (3, 1), (4, 1))]
        for stamp, request in enumerate(requests, 1):
            request["params"]["states"]["arm_joint_states"] = [.01 * stamp] * 14

        def gateway(ws):
            try:
                ws.send(json.dumps({"type": "warmup"}))
                ws.recv(timeout=30)
                ws.send(json.dumps({"type": "session_open", "session_id": "wok-1"}))
                for request in requests:
                    ws.send(encode("wok-1", pack(request)))
                    sid, reply = decode(ws.recv(timeout=60))
                    seen["replies"].append(reply)
                ws.send(json.dumps({"type": "session_close", "session_id": "wok-1"}))
                time.sleep(3)
                ws.send(json.dumps({"type": "drain"}))
                try:
                    ws.recv(timeout=20)
                except Exception:
                    pass
            except Exception as error:  # noqa: BLE001
                seen["errors"].append(repr(error))

        root = Path(tempfile.mkdtemp(prefix="rpe-", dir="/tmp"))
        self.addCleanup(lambda: __import__("shutil").rmtree(root, ignore_errors=True))
        collecting = Collecting(self, root)
        rendered = []

        def renderer(*args):
            rendered.append(args[1])
            return fake_renderer(*args)

        with serve(gateway, "127.0.0.1", 0) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            state = root / "job.env"
            self.official["common"].write_state(state, {
                "JOB_ID": 7, "JOB_UUID": JOB_UUID, "JOB_TOKEN": TOKEN, "PARALLELISM": 1,
                "TUNNEL_ENDPOINT": f"ws://127.0.0.1:{server.socket.getsockname()[1]}/api/challenge/tunnel"})
            runs = root / "runs"
            command = (sys.executable, str(FAKE), "--port", "{port}", "--record", "{run_dir}/fake.json",
                       "--mode", "act", "--steps", "3")
            settings = Settings(base_config=root, native_root=root, runs_root=runs, slot="auriga_0",
                                port=random.randint(20000, 40000), port_span=50, answer_budget_s=20.,
                                min_answer_s=.2, hard_grace_s=1., exit_grace_s=10., episode_command=command,
                                host_file_guard=True, replay_export=collecting.url, profiles=PROFILES)

            class Backend(HostedBackend):
                def check(self, names=None):
                    return {"g2_crsb_wuji_newton": {}}

            backend = Backend(settings, tasks=TaskIndex([("g2crsbwuji_dexmanip_wok_flip", "wok_flip")]),
                              renderer=renderer)
            code = run(settings, official_dir=OFFICIAL, state_file=state, state_dir=root / "ids", backend=backend)
        self.assertEqual(code, 0)
        self.assertEqual(seen["errors"], [])
        self.assertEqual(rendered, [])
        for index, raw in zip((1, 1, 3, 3), seen["replies"]):  # pinned to each episode's first frame
            result = unpack(raw)["result"]
            self.assertEqual(result["left_arm"]["values"], [[.01 * index] * 7] * 75)
            self.assertEqual(len(result["left_effector"]), 75)
        agent = json.loads((runs / "auriga_0" / "agent.json").read_text())
        self.assertEqual(sorted(agent["hold_only"]), ["g2_crsb_wuji_newton"])
        session_dir = next((runs / "auriga_0").glob("0*"))
        session = json.loads((session_dir / "hosted-session.json").read_text())
        self.assertEqual((session["counts"]["hold_only_replies"], session["counts"]["episodes"],
                          session["counts"]["forwarded"]), (4, 2, 0))
        self.assertEqual([entry["replay_export"]["status"] for entry in session["episodes"]], ["stored", "stored"])
        self.assertFalse([path for path in runs.rglob("fake.json")])
        packages = [replay.load_package(path) for path in collecting.packages()]
        self.assertEqual(len(packages), 2)
        packages.sort(key=lambda document: document["episode_number"])
        self.assertEqual([document["reply_kinds"] for document in packages], [{"hold_only": 2}] * 2)
        self.assertEqual([document["outcome"]["launched"] for document in packages], [False, False])
        self.assertEqual(replay.recorded_replies(packages[0]) + replay.recorded_replies(packages[1]), seen["replies"])
        for document, part in zip(packages, (requests[:2], requests[2:])):
            self.assertNotIn(TOKEN, json.dumps(document))
            player = replay.ReplayServer(document)
            player.start()
            try:
                link = connect(f"ws://127.0.0.1:{player.port}/", max_size=None, ping_interval=None)
                replayed = []
                for request in part:
                    link.send(pack(request))
                    replayed.append(link.recv(timeout=10))
                link.close()
            finally:
                player.close()
            self.assertEqual(replayed, replay.recorded_replies(document))
            report = player.report()
            self.assertEqual((report["compared"], report["max_joint_diff"]), (2, 0.))

    def test_waivers_never_reach_a_platform_endpoint(self):
        from auriga.apps.robocoliseum_hosted.agent import run
        from auriga.apps.robocoliseum_hosted.episode import Settings
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "job.env"
            self.official["common"].write_state(state, {"JOB_ID": 7, "JOB_UUID": JOB_UUID, "JOB_TOKEN": TOKEN,
                                                        "TUNNEL_ENDPOINT": "wss://platform.invalid/api/challenge/tunnel"})
            for waiver in ({"allow_unsandboxed_actor": True}, {"require_submission_compliance": False}):
                settings = Settings(base_config=Path(tmp), native_root=Path(tmp), runs_root=Path(tmp) / "runs", **waiver)
                with self.subTest(waiver=waiver), self.assertRaisesRegex(ValueError, "hosted_waivers_refused_for_a_platform_job"):
                    run(settings, official_dir=OFFICIAL, state_file=state, state_dir=Path(tmp) / "ids")
            self.assertFalse((Path(tmp) / "runs").exists())

    @unittest.skipUnless(GENIE, "AURIGA_GENIE36_ROOT is required for the route_inference probe")
    def test_route_inference_relay_probe_uses_the_adapter_without_starting_an_episode(self):
        relay_module = self.official.get("route_inference")
        if relay_module is None:
            import importlib
            relay_module = importlib.import_module("route_inference")
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "probe.msgpack"
            fixture.write_bytes(msgpack.packb(g2_request(1), use_bin_type=True))
            relay = relay_module.Relay({
                "factory": "auriga.apps.robocoliseum_hosted.route_adapter:create_handler", "validator": "bytes",
                "warmup_payload": str(fixture),
                "auriga_hosted": {"base_config": str(root / "configs/robocoliseum-submission-s2.json"),
                                  "profiles": str(root / "configs/robocoliseum-submission-s2-profiles.json"),
                                  "native_root": GENIE, "runs_root": tmp, "enabled": ["g2_omnipicker"]}})
            relay.warmup()
            self.assertEqual(relay("", b""), b"")
            self.assertFalse((Path(tmp) / "auriga_0").exists())
            relay.close()


if __name__ == "__main__":
    unittest.main()
