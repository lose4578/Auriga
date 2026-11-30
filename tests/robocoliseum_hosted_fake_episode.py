"""Stand-in episode process for the hosted-mode tests: Auriga's real CoRobot Server/Bridge, a scripted actor.

usage: robocoliseum_hosted_fake_episode.py --port P --record FILE [--mode MODE] [--steps N] [--keepalive-s S]
       [--startup-delay-s S]

Modes: ``model`` (N actor rows, each after one model call through Auriga's real ModelRequestProxy with
``model.route_failover`` from ``--upstreams PRIMARY,ALTERNATE``; the record adds the proxy's events and each call's
seconds), ``act`` (N actor rows, then the actor idles until the episode ends), ``stall`` (no actor row: every
answer is a keepalive hold), ``crash`` (exit right after the first request), ``silent`` (a bare socket that
never answers and ignores the keepalive text), ``scripted`` (a bare socket that answers the n-th binary request with
the n-th reply of the JSON list in ``--script``, the last one repeated, and ignores the keepalive text). The record holds the bridge's own ledger at exit. No model,
simulator, GPU or network beyond loopback.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def silent(port):
    from websockets.sync.server import serve

    def handler(ws):
        try:
            for _ in ws:
                pass
        except Exception:
            pass

    with serve(handler, "127.0.0.1", port) as server:
        server.serve_forever()


def scripted(port, script, record_path):
    import msgpack
    from websockets.sync.server import serve
    answers = json.loads(Path(script).read_text())
    seen = []

    def handler(ws):
        try:
            for message in ws:
                if isinstance(message, str):
                    continue
                seen.append(msgpack.unpackb(message, raw=False).get("params", {}).get("timestamps"))
                ws.send(msgpack.packb(answers[min(len(seen), len(answers)) - 1], use_bin_type=True))
                Path(record_path).write_text(json.dumps({"mode": "scripted", "requests": len(seen)}))
        except Exception:
            pass

    with serve(handler, "127.0.0.1", port) as server:
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--record", required=True)
    parser.add_argument("--mode", default="act")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--keepalive-s", type=float, default=30.)
    parser.add_argument("--startup-delay-s", type=float, default=0.)
    parser.add_argument("--upstreams", default="")
    parser.add_argument("--script", default="")
    args = parser.parse_args()
    time.sleep(args.startup_delay_s)
    if args.mode == "silent":
        silent(args.port)
        return 0
    if args.mode == "scripted":
        scripted(args.port, args.script, args.record)
        return 0
    from auriga.robot.backends.robocoliseum.protocol import Bridge, BridgeError, Server
    bridge = Bridge()
    bridge.keepalive_hold_s = args.keepalive_s
    bridge.hosted_keepalive_control = True
    ended = threading.Event()
    bridge.on_episode_end = lambda terminal: ended.set()
    server = Server(bridge, "127.0.0.1", args.port)
    server.start()
    record = {"pid": os.getpid(), "mode": args.mode, "steps_done": 0, "error": None}
    try:
        observation = bridge.observation(60)
        if args.mode == "crash":
            os._exit(3)
        proxy = None
        if args.mode == "model":
            import urllib.request
            from auriga.cortex.session.model_proxy import ModelRequestProxy
            primary, alternate = args.upstreams.split(",")
            proxy = ModelRequestProxy(primary, upstream_auth_headers={"Authorization": "Bearer primary-key"},
                                      max_retries=12, route_failover=dict(
                                          routes=[dict(name="alternate", url=alternate,
                                                       headers={"Authorization": "Bearer alternate-key"})],
                                          failures=2, primary_name="primary", probe_interval_s=3600.,
                                          retry_delay_cap_s=1.)).start()
            record["call_s"] = []
        if args.mode in ("act", "model"):
            for _ in range(args.steps):
                if proxy is not None:
                    started = time.monotonic()
                    body = json.dumps({"model": "fixture", "input": [], "stream": False}).encode()
                    with urllib.request.urlopen(urllib.request.Request(
                            proxy.base_url + "/responses", data=body,
                            headers={"Content-Type": "application/json"}), timeout=120) as response:
                        response.read()
                    record["call_s"].append(round(time.monotonic() - started, 3))
                arms = observation["states"]["arm_joint_states"]
                grippers = observation["states"]["gripper_states"]
                command = {"left_arm": {"kind": "JOINT_ABS", "values": [arms[:7]]},
                           "right_arm": {"kind": "JOINT_ABS", "values": [arms[7:]]},
                           "left_effector": [[grippers[0]]], "right_effector": [[grippers[1]]]}
                observation = bridge.step(command, timeout_s=60)
                record["steps_done"] += 1
        while not ended.is_set() and bridge.failure is None:
            time.sleep(.05)
        if ended.is_set():
            time.sleep(.5)  # let the terminal reply leave before the server closes
    except BridgeError as error:
        record["error"] = type(error).__name__ + ": " + str(error)
    finally:
        if args.mode == "model" and "proxy" in locals() and proxy is not None:
            record["model_events"] = [{key: event.get(key) for key in
                                       ("kind", "route", "from_route", "to_route", "reason", "http_status")}
                                      for event in proxy.events if event["kind"] in (
                                          "model_request_started", "model_route_switched", "model_call_completed",
                                          "model_request_retry")]
            proxy.close()
        record.update(confirmed_rows=bridge.confirmed_rows, keepalive_rows=bridge.keepalive_rows,
                      dispatches=bridge.dispatches, hosted_keepalive_requests=bridge.hosted_keepalive_requests,
                      requests=bridge.requests, terminal=bridge.terminal, failure=bridge.failure)
        Path(args.record).write_text(json.dumps(record))
        server.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
