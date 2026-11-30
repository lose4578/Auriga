"""The worker's own per-action observation record (robocasa.state_record='observation_v1').

One record after the initial observation and after every stage program, written by the worker and never shown to the
actor as a file. Each record holds what the policy could observe at that instant and nothing else:

* ``state``: the robot's own proprioception, the five ``robot0_*`` keys of the last raw observation (end-effector
  position and xyzw quaternion, finger joint positions, base position and xyzw quaternion);
* ``command`` and ``result``: the stage program and its receipt result (already free of evaluator fields);
* per actor camera (the run's camera table): ``<camera>.png`` (RGB, row 0 = top), ``<camera>_depth.npz`` (rendered
  metric depth in m), ``<camera>_metadata.json`` (the robosuite camera, image size, intrinsics ``intrinsic``,
  per-frame pose ``extrinsic_cam2world`` and the depth range ``depth_near``/``depth_far`` in m) and
  ``<camera>_world.npz`` (the world map computed from them, ``world_maps.world_map``).

It never reads task, object, fixture or evaluator state (no success check, task progress or termination flag). Depth
and world maps are kept for the latest ``keep`` records (older ones are deleted, as the v1 RPent record prunes its
maps); the index ``records.jsonl`` keeps one line per record.

Layout: ``<directory>/records.jsonl`` and ``<directory>/<record:04d>/<artifact>``. Arrays are compressed npz files
with the key ``array``. numpy and PIL load inside the methods (the worker's import boundary).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path

# Records whose depth and world maps stay on disk (the v1 RPent record's default window).
KEEP_RECORDS = 25
HEAVY_ARTIFACTS = ("depth", "world")
STATE_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot0_base_pos", "robot0_base_quat")


def proprioception(raw):
    """The record's robot state: the robot0_* proprioception keys of a raw robosuite observation, as float lists
    (a non-finite value, which JSON cannot hold, is null)."""
    return {key: [float(value) if math.isfinite(float(value)) else None for value in raw[key]]
            for key in STATE_KEYS if key in raw}


class ObservationRecord:
    """``cameras``: ((camera_id, robosuite camera), ...); ``frame(camera, height, width)`` renders one robosuite camera
    and returns (rgb uint8 HxWx3, depth float32 HxW in m, parameters {camera_name, height, width, intrinsic,
    extrinsic_cam2world, depth_near, depth_far}), both images oriented like the actor image; ``size`` is (height,
    width) of the actor images."""

    def __init__(self, directory, cameras, frame, size, keep=KEEP_RECORDS):
        self.directory, self.cameras, self.frame = Path(directory), tuple(cameras), frame
        self.size, self.keep = (int(size[0]), int(size[1])), int(keep)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.entries = []         # per record: {step_idx, sim_step, cameras {camera_id: metadata}}

    @property
    def latest_step(self):
        return self.entries[-1]["step_idx"] if self.entries else None

    def _path(self, step, camera, artifact):
        suffix = {"rgb": ".png", "depth": "_depth.npz", "world": "_world.npz", "metadata": "_metadata.json"}[artifact]
        return self.directory / f"{step:04d}" / f"{camera}{suffix}"

    def append(self, *, state, command, result, sim_step):
        """Render every actor camera, store its record and return the record index (0 = initial observation).
        ``command`` and ``result`` are JSON values the worker already freed of evaluator fields."""
        import numpy as np
        from PIL import Image
        from .world_maps import world_map
        step = len(self.entries)
        (self.directory / f"{step:04d}").mkdir(parents=True, exist_ok=True)
        height, width = self.size
        cameras = {}
        for camera_id, native in self.cameras:
            rgb, depth, parameters = self.frame(native, height, width)
            world = world_map(depth, parameters["intrinsic"], parameters["extrinsic_cam2world"])
            Image.fromarray(np.asarray(rgb, np.uint8)).save(self._path(step, camera_id, "rgb"), format="PNG")
            np.savez_compressed(self._path(step, camera_id, "depth"), array=np.asarray(depth, np.float32))
            np.savez_compressed(self._path(step, camera_id, "world"), array=world)
            metadata = dict(parameters, camera_id=camera_id)
            self._path(step, camera_id, "metadata").write_text(json.dumps(metadata, indent=1))
            cameras[camera_id] = metadata
        line = {"step_idx": step, "sim_step": int(sim_step), "state": state, "command": command, "result": result,
                "cameras": {camera: native for camera, native in self.cameras},
                "recorded_at": datetime.now(timezone.utc).isoformat()}
        with (self.directory / "records.jsonl").open("a") as stream:
            stream.write(json.dumps(line, allow_nan=False) + "\n")
        self.entries.append({"step_idx": step, "sim_step": int(sim_step), "cameras": cameras})
        old = step - self.keep
        if old >= 0:
            for camera_id, _native in self.cameras:
                for artifact in HEAVY_ARTIFACTS:
                    self._path(old, camera_id, artifact).unlink(missing_ok=True)
        return step

    def world(self, camera, step):
        """HxWx3 float32 world map of ``camera`` at record ``step``; None when the record or its map is gone."""
        import numpy as np
        path = self._path(step, camera, "world") if 0 <= step < len(self.entries) else None
        if path is None or not path.is_file():
            return None
        with np.load(path) as archive:
            return archive["array"]

    def metadata(self, camera, step):
        """The camera parameters of ``camera`` at record ``step`` (see the module docstring)."""
        return self.entries[step]["cameras"][camera]
