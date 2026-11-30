"""Regenerate tests/fixtures/robocasa_v1_worker.json from the v1 RoboCasa adaptation's worker.

The golden pins what the parity configuration's worker must publish: capabilities, robot state, observation shape,
privileged queries and stage-program receipts of the v1 worker (Auriga-Robocasa e3313d6) for the v1 release condition,
run on the fake kitchen values in tests/robocasa_fixture.py V1_INPUTS. It needs a v1 checkout and the Auriga
interpreter (numpy, Pillow); no simulator, RPent or model is involved:

    python scripts/robocasa_v1_worker_golden.py --v1-root <v1 checkout>
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ("v1 worker outputs for the v1 release condition (control native, backend_privileged_info, robocasa_object_table; "
          "calibration and every other switch off): Auriga-Robocasa e3313d6871cc5ea618f7d02004a615ad2667cc57 "
          "auriga/robocasa_worker.py RoboCasaAdapter, run on a fake kitchen with tests/robocasa_fixture.py V1_INPUTS; "
          "terminal(), observe() and the RPent state dump stubbed in the receipts. Key order is significant.")
# Runs inside the v1 tree (its auriga package); the fake kitchen mirrors tests/robocasa_fixture.py.
GENERATOR = r'''
import json, sys, tempfile, threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from auriga.robocasa_worker import RoboCasaAdapter

INPUTS = json.loads(sys.argv[1])


class Env:
    def __init__(self):
        self.current_raw_obs = {key: np.array(value, float) for key, value in INPUTS["raw_obs"].items()}

    def step(self, action):
        return self.current_raw_obs, 0.0, False, {}

    def render_camera(self, camera_id):
        return np.full((INPUTS["size"], INPUTS["size"], 3), INPUTS["pixel"], np.uint8)

    def check_success(self):
        return INPUTS["success"]

    def get_task_progress(self):
        return dict(INPUTS["task_progress"], numpy_flag=np.bool_(True), numpy_count=np.int64(3),
                    numpy_value=np.float64(0.123456), dropped=float("nan"))

    def get_success_criteria_text(self):
        return INPUTS["success_criteria"]


adapter = RoboCasaAdapter.__new__(RoboCasaAdapter)
adapter.directory = Path(tempfile.mkdtemp())
adapter.task, adapter.seed, adapter.split = INPUTS["task"], INPUTS["seed"], INPUTS["split"]
adapter.observation_profile = "rgb_proprio_v1"
adapter.privileged_info, adapter.control, adapter.vla_daemon = True, "native", None
adapter.calibration, adapter._camera_calibration = False, None
adapter.world_map_quality = adapter.clearance_evidence = adapter.carry_receipts = False
adapter.carry_grip_shift_stop = adapter.articulation_probe = adapter.preview_reach_diagnostics = False
adapter.arm_carry_profile, adapter.object_table = False, True
adapter.primitives = SimpleNamespace(_keep_heavy=INPUTS["keep_heavy"], _vla_desync=True)
adapter.env = Env()
adapter.facade = SimpleNamespace(env=SimpleNamespace(control_freq=20, sim=SimpleNamespace(data=SimpleNamespace(time=1.25))))
adapter.native_steps = 0
adapter._count_steps()
adapter.recording, adapter.recorded_frames = False, []
adapter.task_language = INPUTS["task_language"]
adapter._maps = {}
adapter.motion = SimpleNamespace(clearance=None, check_cancelled=None)

out = {"capabilities": adapter.capabilities(), "queries_available": adapter.queries_available(),
       "state_summary": adapter.state_summary()}
observation = adapter.observe()
out["observation_keys"] = list(observation)
out["camera_ids"] = [camera["camera_id"] for camera in observation["cameras"]]
out["camera_keys"] = list(observation["cameras"][0])
out["observation_fixed"] = {key: observation[key] for key in observation
                            if key not in ("raw_observation_id", "cameras", "captured_at")}
out["queries"] = {"success_criteria": adapter.query("success_criteria"), "task_progress": adapter.query("task_progress")}
adapter.terminal = lambda: {"stub": "episode_terminal"}
adapter.observe = lambda: {"stub": "terminal_observation"}
adapter._dump_state = lambda command, result: None
adapter._resolve_pixel_targets = lambda stages: stages


class Stages:
    def __init__(self, result, steps):
        self.result, self.steps = result, steps

    def execute(self, stages, continue_on_failure=False, **kw):
        for _ in range(self.steps):
            adapter.motion.check_cancelled()
            adapter.env.step(None)
        return json.loads(json.dumps(self.result))


receipts, progress, cancel = {}, [], threading.Event()
program = {"stages": [{"kind": "wait", "steps": 3}]}
for name, steps in (("completed", 3), ("failed", 2), ("stopped", 0)):
    adapter.stages = Stages(INPUTS["stage_results"][name], steps)
    receipts[name] = adapter._execute_stages(program, progress.append, cancel)
receipts["invalid_program"] = adapter._execute_stages({"stages": [{"kind": "fly"}]}, progress.append, cancel)
receipts["invalid_clearance"] = adapter._execute_stages(
    {"stages": [{"kind": "wait"}], "clearance": {"conflict_threshold_m": 0.05}}, progress.append, cancel)
out["receipts"], out["progress"] = receipts, progress
print(json.dumps(out))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--v1-root", required=True, help="Auriga-Robocasa checkout at e3313d6")
    parser.add_argument("--output", default=str(ROOT / "tests/fixtures/robocasa_v1_worker.json"))
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "tests"))
    from robocasa_fixture import V1_INPUTS
    v1_root = Path(args.v1_root).expanduser().resolve()
    environment = dict(os.environ, PYTHONPATH=str(v1_root), AURIGA_IMAGE_SETTINGS="{}")
    result = subprocess.run([sys.executable, "-c", GENERATOR, json.dumps(V1_INPUTS)], cwd=v1_root, env=environment,
                            capture_output=True, text=True, check=True)
    document = {"source": SOURCE, **json.loads(result.stdout)}
    Path(args.output).write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
