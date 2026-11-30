"""One offline mock-gateway session against a hosted agent container (deploy/robocoliseum-hosted/README.md).

Plays the documented gateway side of a robocoliseum.ai job tunnel (challenge-run-agent appendix A.1-A.6) on a
loopback port: Bearer dial with job/agent query, warmup -> ready, queued, session_open, framed data (official
tunnel_client framing), an episode_done notice, session_close, drain. The observations are synthetic (a drawn
table-top scene, constant-plane depth, a fixed G2 OmniPicker state); the robot never moves, so the frames test the
transport, the episode lifecycle and the answer latency, not task behaviour. Never contacts the platform.

    python mock_session.py --official OFFICIAL_SCRIPTS --job-dir JOB_DIR --record session.json \
        [--port 47811] [--model-answers 3] [--max-frames 300] [--max-wall-s 1800] [--frame-timeout-s 130]

Like the simulator, it sends the next frame as soon as an answer arrived (at most one per --min-interval-s).
Answers whose arm rows equal the measured joints are holds (the relay's start-up hold, or the episode's keepalive
hold); the session ends with an episode_done notice after --model-answers other answers, --max-frames frames or
--max-wall-s seconds.

Writes JOB_DIR/job.env (mode 0600, a mock token and the loopback TUNNEL_ENDPOINT) unless it exists, serves one
agent until it drains, and writes the per-frame latencies to --record. It needs websockets 15, msgpack, numpy
and Pillow (the Auriga environment).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import sys
import threading
import time
import urllib.parse

import msgpack
import numpy as np
from PIL import Image, ImageDraw

JOB_UUID = "6a3c1f0e-0d6b-4e57-9a51-00000000a001"
TOKEN = "mock-tunnel-token-offline"
SESSION = "mock-case-1"


def load(directory, name):
    spec = importlib.util.spec_from_file_location("official_" + name, Path(directory) / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(directory))
    spec.loader.exec_module(module)
    return module


def scene(width, height, seed):
    """A table-top picture: wall, table, a red block and an open box (JPEG bytes)."""
    image = Image.new("RGB", (width, height), (196, 200, 205))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, int(height * .45), width, height], fill=(150, 112, 78))
    x, y = int(width * (.35 + .02 * seed)), int(height * .62)
    draw.rectangle([x, y, x + width // 14, y + width // 14], fill=(200, 30, 30))
    bx, by = int(width * .6), int(height * .58)
    draw.rectangle([bx, by, bx + width // 5, by + height // 6], outline=(60, 60, 60), width=6, fill=(225, 205, 160))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def request(stamp, *, task_name, prompt, done=False, width=640, height=480):
    poses = {side: dict(position=[.45, .22 if side == "left_arm" else -.22, .95], orientation=[0, 0, 0, 1])
             for side in ("left_arm", "right_arm")}
    images = {}
    for index, name in enumerate(("head", "hand_left", "hand_right")):
        calibration = dict(available=True, snapshot_id=f"mock-{stamp}", rgb_depth_aligned=True,
                           fx=.9 * width, fy=.9 * width, cx=width / 2, cy=height / 2,
                           optical_to_frame=np.eye(4).tolist(), depth_scale_m=.001, model="pinhole",
                           frame="base_link", units="m", distortion=[0.] * 8)
        images[name] = dict(image_data=scene(width, height, index), encoding="JPEG", width=width, height=height,
                            snapshot_id=f"mock-{stamp}", calibration=calibration)
        depth = np.tile(np.linspace(1400, 700, height, dtype="<u2")[:, None], (1, width))
        images[name + "_depth"] = dict(image_data=depth.tobytes(), encoding="RAW_UINT16", width=width,
                                       height=height, snapshot_id=f"mock-{stamp}")
    states = dict(arm_joint_states=MEASURED_ARMS * 2, gripper_states=[0., 0.],
                  waist_joint_states=[0.] * 5, head_joint_states=[0.] * 3,
                  end_pose={"base_link": deepcopy(poses), "arm_base_link": deepcopy(poses)})
    return dict(method="infer", params=dict(
        robot_type="g2a_sim", ee_type="zhiyuan_gripper_omnipicker", task_name=task_name, episode_idx=0,
        episode_done=done, prompt=prompt, images=images, states=states,
        timestamps={"head": stamp, "states": stamp}))


MEASURED_ARMS = [0., -.6, 0., 1.2, 0., .6, 0.]


def summary(reply):
    """What kind of answer a CoRobot reply is (no values)."""
    result = reply.get("result") if isinstance(reply, dict) else None
    if not isinstance(result, dict):
        return {"kind": "invalid", "keys": sorted(reply) if isinstance(reply, dict) else type(reply).__name__}
    if "agent2act" in result:
        return {"kind": "termination", "reason": result["agent2act"].get("termination_reason")}
    rows = {key: len(value.get("values", [])) for key, value in result.items()
            if isinstance(value, dict) and "values" in value}
    hold = bool(rows) and all(
        all(np.allclose(row, MEASURED_ARMS, atol=1e-6) for row in result[side]["values"])
        for side in ("left_arm", "right_arm") if isinstance(result.get(side), dict))
    return {"kind": ("hold" if hold else "actions") if rows else "other", "rows": rows, "keys": sorted(result),
            "error": bool(reply.get("error"))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--official", required=True, help="official challenge-route-inference/scripts directory")
    parser.add_argument("--job-dir", required=True, help="directory mounted at /job (job.env is written here)")
    parser.add_argument("--record", required=True)
    parser.add_argument("--port", type=int, default=47811)
    parser.add_argument("--model-answers", type=int, default=3, help="non-hold answers before episode_done")
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--max-wall-s", type=float, default=1800., help="s from session_open to episode_done")
    parser.add_argument("--min-interval-s", type=float, default=1.)
    parser.add_argument("--frame-timeout-s", type=float, default=130.)
    parser.add_argument("--connect-timeout-s", type=float, default=900., help="wait for the agent's dial")
    parser.add_argument("--task-name", default="place_block_into_box")
    parser.add_argument("--prompt", default="Pick up the red block and place it into the box.")
    args = parser.parse_args(argv)
    from websockets.sync.server import serve
    common, tunnel = load(args.official, "common"), load(args.official, "tunnel_client")
    state = Path(args.job_dir) / "job.env"
    if not state.exists():
        state.touch(mode=0o600)
        common.write_state(state, {"JOB_ID": 1, "JOB_UUID": JOB_UUID, "JOB_TOKEN": TOKEN, "PARALLELISM": 1,
                                   "TUNNEL_ENDPOINT": f"ws://127.0.0.1:{args.port}/api/challenge/tunnel"})
        state.chmod(0o600)
    record = {"job_uuid": JOB_UUID, "session": SESSION, "connections": [], "controls": [], "frames": [],
              "errors": [], "started_at": time.time()}
    finished = threading.Event()

    def write():
        Path(args.record).write_text(json.dumps(record, indent=1) + "\n")

    def exchange(ws, stamp, done=False):
        payload = msgpack.packb(request(stamp, task_name=args.task_name, prompt=args.prompt, done=done),
                                use_bin_type=True)
        sent = time.monotonic()
        ws.send(tunnel.encode_data_frame(SESSION, payload))
        while True:
            raw = ws.recv(timeout=args.frame_timeout_s)
            if isinstance(raw, str):  # control text from the agent (none expected)
                record["controls"].append({"from_agent": raw[:200]})
                continue
            break
        elapsed = time.monotonic() - sent
        sid, reply = tunnel.decode_data_frame(raw)
        decoded = msgpack.unpackb(reply, raw=False)
        item = {"stamp": stamp, "episode_done": done, "bytes": len(payload), "latency_s": round(elapsed, 3),
                "within_120s": elapsed < 120., "sid_echoed": sid == SESSION, **summary(decoded)}
        record["frames"].append(item)
        write()
        print(json.dumps(item), flush=True)
        return item

    def gateway(ws):
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(ws.request.path).query)
        connection = {"at": time.time(), "agent": (query.get("agent") or [None])[0],
                      "job_ok": query.get("job") == [JOB_UUID],
                      "bearer_ok": ws.request.headers.get("Authorization") == "Bearer " + TOKEN}
        record["connections"].append(connection)
        if len(record["connections"]) > 1:  # a redial: this script plays one connection only
            record["errors"].append("unexpected_redial")
            finished.set()
            return
        try:
            ws.send(json.dumps({"type": "warmup"}))
            record["controls"].append(json.loads(ws.recv(timeout=60)).get("type"))
            ws.send(json.dumps({"type": "queued", "reason": "mock"}))
            ws.send(json.dumps({"type": "session_open", "session_id": SESSION}))
            opened, stamp, answers = time.monotonic(), 0, 0
            while (answers < args.model_answers and stamp < args.max_frames
                   and time.monotonic() - opened < args.max_wall_s):
                stamp += 1
                began = time.monotonic()
                if exchange(ws, stamp)["kind"] == "actions":
                    answers += 1
                time.sleep(max(0., args.min_interval_s - (time.monotonic() - began)))
            exchange(ws, stamp + 1, done=True)
            ws.send(json.dumps({"type": "session_close", "session_id": SESSION}))
            ws.send(json.dumps({"type": "drain"}))
            try:
                ws.recv(timeout=900)  # the agent closes the tunnel after its finalizers
            except Exception:  # noqa: BLE001  (closed: expected)
                pass
        except Exception as error:  # noqa: BLE001
            record["errors"].append(repr(error))
        finally:
            record["finished_at"] = time.time()
            write()
            finished.set()

    with serve(gateway, "127.0.0.1", args.port) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"mock gateway on ws://127.0.0.1:{args.port}/api/challenge/tunnel", flush=True)
        if not finished.wait(args.connect_timeout_s + args.max_wall_s + 2 * args.frame_timeout_s + 900):
            record["errors"].append("timeout")
        server.shutdown()
    write()
    latencies = [frame["latency_s"] for frame in record["frames"]]
    print(json.dumps({"frames": len(latencies), "max_latency_s": max(latencies, default=None),
                      "answers": sum(frame["kind"] == "actions" for frame in record["frames"]),
                      "all_within_120s": all(frame["within_120s"] for frame in record["frames"]),
                      "errors": record["errors"]}), flush=True)
    return 0 if not record["errors"] and record["frames"] else 1


if __name__ == "__main__":
    sys.exit(main())
