"""CPU fixture of one RoboCasa kitchen episode for the worker, backend and Harness tests (no MuJoCo, robosuite or RPent).

FixtureKitchen implements the RPentKitchen interface the worker uses: an env client whose step() is the only thing
that advances the fixture world, a facade with the simulated clock, and (when recorded) RPent-shaped world maps. For
the compliant condition it also has robosuite's own success read (``facade.env._check_success``, counted in
``native_success_checks``; RPent's client read is counted in ``env.success_reads``) and rendered RGB-D frames of a
downward camera over a table plane at z 0.9 m (``camera_frame``, every render listed in ``frames``).
FixtureExecutor stands in for the native MotionExecutor: hold() streams counted env.step calls and checks the
worker's cancellation hook before each one, so the real StageRunner runs wait programs on it and a cancellation
stops it between native steps; like the executor it attributes its steps to parts (``spending``, ``step_parts``).
fixture_adapter(args) binds the real RoboCasaAdapter to both; worker subprocesses serve it with
``worker.serve(fixture_adapter, worker.parse_args(argv))``.

V1_INPUTS are the fixed kitchen values from which tests/fixtures/robocasa_v1_worker.json was generated on the v1
adaptation's worker (scripts/robocasa_v1_worker_golden.py); changing them invalidates that golden.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

V1_INPUTS = {
    "task": "OpenDrawer", "seed": 2, "split": "target", "keep_heavy": 25, "size": 8, "pixel": 90,
    "task_language": "Open the drawer.",
    "raw_obs": {"robot0_eef_pos": [0.4, 0.0, 0.9], "robot0_eef_quat": [0.0, 0.0, 0.0, 1.0],
                "robot0_base_pos": [0.1, -0.2, 0.0], "robot0_base_quat": [0.0, 0.0, 0.6, 0.8],
                "robot0_gripper_qpos": [0.021, -0.019]},
    "success": False,
    "task_progress": {"drawer_open": True, "handle_dist": 0.034567, "count": 2},
    "success_criteria": "def _check_success(self):\n    return self.drawer_open\n",
    "stage_results": {
        "completed": {"status": "completed", "stages": [{"index": 0, "kind": "wait", "ok": True}], "completed_stages": 1,
                      "tcp_position_m": [0.4, 0.0, 0.9], "finger_opening_m": 0.04, "success": True,
                      "evaluator_state": {"x": 1}, "nested": {"score": 1.0, "value": 0.1234567}},
        "failed": {"status": "failed", "stages": [{"index": 0, "kind": "wait", "ok": False, "reason": "x"}],
                   "completed_stages": 0, "failed_stage": 0},
        "stopped": {"status": "stopped", "stages": [{"index": 0, "kind": "wait", "ok": False, "reason": "stopped_by_cancel"}],
                    "completed_stages": 0},
    },
}
MAP_SIZE = 16


class FixtureEnvClient:
    """RPent env-client surface the worker reads; numpy-typed like the real client."""

    def __init__(self, inputs=V1_INPUTS, success_after_steps=None, step_delay_s=0.0):
        self.inputs, self.steps = inputs, 0
        self.success_after_steps, self.step_delay_s = success_after_steps, step_delay_s
        self.current_raw_obs = {key: np.array(value, float) for key, value in inputs["raw_obs"].items()}
        # RPent client reads of the success check and of the traced task progress, and every rendered camera.
        self.success_reads = self.progress_reads = 0
        self.rendered = []

    def step(self, action):
        if self.step_delay_s:
            time.sleep(self.step_delay_s)
        self.steps += 1
        self.current_raw_obs["robot0_eef_pos"] = self.current_raw_obs["robot0_eef_pos"] + np.array([0.0, 0.0, 1e-4])
        return self.current_raw_obs, 0.0, False, {}

    def render_camera(self, camera_id):
        self.rendered.append(camera_id)
        return self.rgb(self.inputs["size"], self.inputs["size"])

    def rgb(self, height, width):
        rgb = np.full((height, width, 3), self.inputs["pixel"], np.uint8)
        rgb[0, 0] = (self.steps % 200, 0, 0)  # a frame changes only with native steps
        return rgb

    def get_camera_meta(self, camera_id, height=None, width=None):
        offset = {"agentview": 0.5, "wrist": 0.6, "navview": 0.7}[camera_id]
        return {"extrinsic_cam2world": [[1.0, 0.0, 0.0, offset], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.5],
                                        [0.0, 0.0, 0.0, 1.0]]}

    def success_state(self):
        if self.success_after_steps is not None:
            return self.steps >= self.success_after_steps
        return self.inputs["success"]

    def check_success(self):
        self.success_reads += 1
        return self.success_state()

    def get_task_progress(self):
        self.progress_reads += 1
        return dict(self.inputs["task_progress"], numpy_flag=np.bool_(True), numpy_count=np.int64(3),
                    numpy_value=np.float64(0.123456), dropped=float("nan"))

    def get_success_criteria_text(self):
        return self.inputs["success_criteria"]

    def get_task_language(self):
        return self.inputs["task_language"]


class _SimData:
    def __init__(self, client):
        self.client, self._data = client, None

    @property
    def time(self):
        return 1.25 + 0.05 * self.client.steps


# Fixture cameras of the RGB-D frames: (x of the camera centre in m, height 1.5 m), looking straight down.
CAMERA_X_M = {"robot0_agentview_left": 0.5, "robot0_agentview_right": 0.55, "robot0_eye_in_hand": 0.6,
              "mobilebase0_navview": 0.7}
CAMERA_HEIGHT_M, TABLE_Z_M = 1.5, 0.9
# Camera axes in the world (columns x right, y down, z forward), robosuite's convention after its axis correction.
DOWNWARD = [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]


def camera_parameters(camera, height, width):
    """The fixture's camera_frame parameters: focal length = width px, principal point at the image centre."""
    rotation = np.array(DOWNWARD)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, [CAMERA_X_M[camera], 0.0, CAMERA_HEIGHT_M]
    return {"camera_name": camera, "height": height, "width": width,
            "intrinsic": [[float(width), 0.0, width / 2], [0.0, float(width), height / 2], [0.0, 0.0, 1.0]],
            "extrinsic_cam2world": pose.tolist(), "depth_near": 0.01, "depth_far": 10.0}


class FixtureKitchen:
    """RPentKitchen interface over FixtureEnvClient; world maps are planar tables at z 0.9 m (RPent shape)."""

    def __init__(self, inputs=V1_INPUTS, **client):
        self.env = FixtureEnvClient(inputs, **client)
        self.native_success_checks = 0
        self.facade = SimpleNamespace(env=SimpleNamespace(control_freq=20, sim=SimpleNamespace(
            data=_SimData(self.env), model=SimpleNamespace(_model=None)), _check_success=self._native_check_success),
            close=self._close)
        self.keep_heavy = inputs["keep_heavy"]
        self.records, self.maps, self.queries, self.closed = [], {}, [], False
        self.frames = []

    def _native_check_success(self):
        """robosuite's env._check_success() of the fixture world."""
        self.native_success_checks += 1
        return self.env.success_state()

    def check_success(self):
        return bool(self.facade.env._check_success())

    @property
    def image_size(self):
        return self.env.inputs["size"], self.env.inputs["size"]

    def camera_frame(self, camera, height, width):
        """A downward camera over the table plane: metric depth CAMERA_HEIGHT_M - TABLE_Z_M everywhere."""
        self.frames.append(camera)
        depth = np.full((height, width), CAMERA_HEIGHT_M - TABLE_Z_M, np.float32)
        return self.env.rgb(height, width), depth, camera_parameters(camera, height, width)

    def _close(self):
        self.closed = True

    def close(self):
        self.facade.close()

    def record(self, command, result):
        step = len(self.records)
        self.records.append(dict(command=command, steps=self.env.steps))
        rows, cols = np.mgrid[0:MAP_SIZE, 0:MAP_SIZE]
        world = np.stack([0.5 + cols * 0.01, rows * 0.01, np.full((MAP_SIZE, MAP_SIZE), 0.9)], axis=-1).astype(np.float32)
        for camera in ("agentview", "wrist", "navview"):
            self.maps[(f"{camera}_world.npz", step)] = world
        for camera in ("agentview", "wrist"):
            self.maps[(f"{camera}_metadata.json", step)] = {"depth_far": 10.0, "depth_near": 0.01}
        return step

    def load(self, artifact, step):
        return self.maps[(artifact, step)]

    def world_map_query(self, name, args):
        """RPent's back_project_batch payload shape on the latest record; query_world_map echoes its filter."""
        self.queries.append((name, dict(args)))
        step = len(self.records) - 1 if args.get("step") is None else args["step"]
        if name == "back_project_batch":
            world = self.maps[(f"{args.get('camera', 'agentview')}_world.npz", step)]
            results, valid = [], []
            for row, col in args["pixels"]:
                if 0 <= row < MAP_SIZE and 0 <= col < MAP_SIZE:
                    point = [round(float(v), 4) for v in world[row, col]]
                    results.append({"pixel": [row, col], "world_xyz": point, "valid": True, "error": None})
                    valid.append(point)
                else:
                    results.append({"pixel": [row, col], "world_xyz": None, "valid": False, "error": "out of bounds"})
            summary = {"valid_count": len(valid), "total_count": len(args["pixels"])}
            if valid:
                summary["median_xyz"] = [round(float(v), 4) for v in np.median(np.array(valid), axis=0)]
            return {"results": results, "summary": summary, "step": step, "camera": args.get("camera", "agentview"),
                    "resolution": args.get("resolution", "low")}
        if name == "query_world_map":
            return {"camera": args.get("camera", "agentview"), "step": step, "z_min": args.get("z_min", 0.85),
                    "clusters": [{"centroid_xyz": np.array([0.575, 0.075, 0.9]), "pixel_count": np.int64(256)}]}
        raise ValueError(f"backend_query_unavailable:{name}")


class TrialFixtureKitchen(FixtureKitchen):
    """FixtureKitchen with the random state of the official sequential trial protocol (OfficialKitchen's interface):
    robosuite's ``env.rng`` (a numpy PCG64 Generator seeded with ``seed``) on the facade's env, from which every native
    step draws ``draws_per_step`` numbers (a stand-in for a step that consumes it; ``draws`` lists them), and
    ``raw_rng_states``/``rng_states``, ``resets_in_process``, ``construction`` and ``pre_reset_states``."""

    def __init__(self, inputs=V1_INPUTS, seed=7, draws_per_step=1, **client):
        super().__init__(inputs, **client)
        self.facade.env.rng = np.random.default_rng(seed)
        self.resets_in_process, self.construction, self.restored = 2, {"fixture": "trial_kitchen"}, None
        self.pre_reset_states, self.draws = None, []
        step = self.env.step

        def drawing_step(action):
            result = step(action)
            self.draws += [float(self.facade.env.rng.random()) for _ in range(draws_per_step)]
            return result
        self.env.step = drawing_step

    def raw_rng_states(self):
        from auriga.robot.backends.robocasa.trial import capture_raw
        return capture_raw(self.facade.env.rng)

    def rng_states(self):
        from auriga.robot.backends.robocasa.trial import encode_states
        return encode_states(*self.raw_rng_states())

    def restore(self, states, sha256=None):
        from auriga.robot.backends.robocasa.trial import restore_states
        restore_states(self.facade.env.rng, states)
        self.restored = sha256


class FixtureKinematics:
    """Scratch kinematics: every target is reachable; boxes are the robot's own (none in the fixture)."""

    def __init__(self):
        self.body = None

    def solve(self, position, rotation=None, q_seed=None, **kw):
        return np.zeros(7), 0.0, 0.0

    def set_body(self, xy=None, yaw=None, torso=None):
        self.body = dict(xy=list(xy), yaw=yaw, torso=torso)

    def clear_body(self):
        self.body = None

    def fk(self, q=None):
        return np.array([0.9, 0.0, 1.0]), np.eye(3), np.array([0.4, 0.0, 0.8])

    def robot_boxes(self, snapshot):
        return []


class FixtureExecutor:
    """Native-executor stand-in: hold() streams counted env.step calls, checking cancellation before each. With
    ``step_parts`` a dict (robocasa.stage_step_receipts) every step is counted under the part spending() names, as
    MotionExecutor counts them; a fixture move's two steps are motion."""

    clearance = None
    step_parts, _step_part = None, None

    def __init__(self, kitchen):
        self.env_client, self.kin = kitchen.env, FixtureKinematics()
        self.check_cancelled = None
        self.gripper_cmd, self.grasp_width, self.grasp_handle = -1.0, None, False
        self.grip_shifts, self.shift_stop, self.handle_releases = [], None, []

    @contextmanager
    def spending(self, part):
        if self._step_part is not None:
            yield
            return
        self._step_part = part
        try:
            yield
        finally:
            self._step_part = None

    def hold_action(self):
        """MotionExecutor.hold_action's layout: zero deltas, the last gripper command, base_mode -1."""
        action = np.zeros(12)
        action[6], action[-1] = self.gripper_cmd, -1.0
        return action

    def step(self, **_):
        if self.check_cancelled is not None:
            self.check_cancelled()
        if self.step_parts is not None:
            part = self._step_part or "motion"
            self.step_parts[part] = self.step_parts.get(part, 0) + 1
        self.env_client.step(np.zeros(12))

    def hold(self, steps=3):
        for _ in range(steps):
            self.step()

    def move(self, position, rotation=None, **kw):
        """Two native steps toward ``position``; the fixture world does not follow the target."""
        self.hold(2)
        return dict(ok=True, reason=None, travelled_m=0.0, steps=2)

    def tcp(self):
        return np.asarray(self.env_client.current_raw_obs["robot0_eef_pos"], float), np.eye(3)

    def mount(self):
        return np.array([0.4, 0.0, 0.8])

    def base_pose(self):
        return np.zeros(3), 0.0

    def gripper_width(self):
        q = self.env_client.current_raw_obs["robot0_gripper_qpos"]
        return float(abs(q[0] - q[1]))

    def torso_height(self):
        return 0.12

    def holding(self):
        """robocasa.carry_safety: the fixture executor never holds anything."""
        return False

    def grip_report(self):
        return None


def robot_snapshot(model, data):
    """motion.robot_snapshot stand-in (the fixture has no MuJoCo model): the robot's own joints and sites only."""
    return {"arm": [0.0] * 7, "base": [0.0] * 3, "torso": 0.12, "fingers": [0.02, -0.02],
            "grip_site_m": [0.4, 0.0, 0.9], "base_origin_m": [0.0, 0.0, 0.0]}


def pinned_registry(task):
    """Stand-in for the installed RoboCasa's dataset registry (robocasa is not installed for the CPU tests): the pinned
    table the worker checks the registry against (termination.horizons.json), so --horizon official resolves."""
    from auriga.robot.backends.robocasa.termination import pinned_horizons
    return pinned_horizons()[task]


def fixture_adapter(args, kitchen=None, horizon_registry=None):
    """The real RoboCasaAdapter, configured from ``args`` and attached to the fixture kitchen and executor.

    Without ``kitchen``, AURIGA_ROBOCASA_FIXTURE_STEP_DELAY_S (seconds per native step) and
    AURIGA_ROBOCASA_FIXTURE_SUCCESS_AFTER (native steps until the fixture's success check passes) configure one.
    ``horizon_registry`` (task -> horizon) replaces the adapter's dataset-registry read for --horizon official.
    Object-table recording needs motion.robot_snapshot replaced (see serve_fixture)."""
    from auriga.robot.backends.robocasa.environment import RENDER_GUARD
    from auriga.robot.backends.robocasa.stages import StageRunner
    from auriga.robot.backends.robocasa.worker import RoboCasaAdapter
    if kitchen is None:
        success = os.environ.get("AURIGA_ROBOCASA_FIXTURE_SUCCESS_AFTER")
        # The official sequential trial protocol needs the kitchen's random state (TrialFixtureKitchen).
        factory = (TrialFixtureKitchen if getattr(args, "trial_protocol", "independent") == "official_sequential"
                   else FixtureKitchen)
        kitchen = factory(step_delay_s=float(os.environ.get("AURIGA_ROBOCASA_FIXTURE_STEP_DELAY_S", "0")),
                          success_after_steps=int(success) if success else None)
    adapter = RoboCasaAdapter.__new__(RoboCasaAdapter)
    adapter._configure(args)
    if horizon_registry is not None:
        adapter.horizon_registry = horizon_registry
    adapter.render_guard = RENDER_GUARD
    executor = FixtureExecutor(kitchen)
    adapter._attach(kitchen, executor, StageRunner(executor))
    return adapter


def _video_writer_stub():
    """imageio.v2 stand-in for interpreters without imageio: the 'video' lists the frames it was given."""
    import sys
    from types import ModuleType

    class Writer:
        def __init__(self, path, fps):
            self.path, self.frames = path, []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            Path(self.path).write_text("\n".join(self.frames))
            return False

        def append_data(self, frame):
            self.frames.append(frame)
    module = ModuleType("imageio")
    module.v2 = SimpleNamespace(get_writer=Writer, imread=lambda path: str(path))
    sys.modules.setdefault("imageio", module)
    sys.modules.setdefault("imageio.v2", module.v2)


def serve_fixture(argv):
    """Worker-process entry: the real worker command line, protocol and adapter on the fixture kitchen.

    AURIGA_ROBOCASA_FIXTURE_HORIZON (env.step calls) stands in for the installed dataset registry's horizon of the
    worker's task (``--horizon official``). Under ``--trial-protocol official_sequential`` the adapter also installs
    its SIGTERM handler, as the real bootstrap does."""
    import importlib.util
    from auriga.robot.backends.robocasa import motion, termination, worker
    motion.robot_snapshot = robot_snapshot
    if importlib.util.find_spec("imageio") is None:
        _video_writer_stub()
    arguments = worker.parse_args(argv)
    horizon = os.environ.get("AURIGA_ROBOCASA_FIXTURE_HORIZON")
    if horizon:
        termination.pinned_horizons = lambda: {arguments.task: int(horizon)}
        worker.RoboCasaAdapter.horizon_registry = staticmethod(lambda task: int(horizon))

    def factory(args):
        adapter = fixture_adapter(args)
        if adapter.trial is not None:
            adapter._install_trial_signal_handler()
        return adapter
    worker.serve(factory, arguments)


class InProcessRobot:
    """The real RoboCasaAdapter in process on a FixtureKitchen, behind the RobotBackend operations the Harness uses.

    It is configured exactly as a run's worker is: from the real RobotBackend's worker command line for ``config``
    (so the robocasa switches reach the adapter as argv), and every reply takes the JSON round trip of the wire. No
    subprocess: for tool, Workbench and identity-render tests. The official horizon resolves from the pinned table
    (pinned_registry). ``close()`` restores motion.robot_snapshot."""

    def __init__(self, directory, config, inputs=V1_INPUTS, kitchen=None, **backend_options):
        import json
        from auriga.robot.backends.robocasa import motion, worker
        from auriga.robot.backends.robocasa.backend import RobotBackend, validate_action
        backend = self.backend = RobotBackend(config=config, run_dir=Path(directory) / "worker", gpu_id=None,
                                              **backend_options)
        self.command = backend.command()
        arguments = worker.parse_args(self.command[self.command.index("-m") + 2:])
        self._motion, self._snapshot = motion, motion.robot_snapshot
        motion.robot_snapshot = robot_snapshot
        self.adapter = fixture_adapter(arguments, kitchen if kitchen is not None else FixtureKitchen(inputs),
                                       horizon_registry=pinned_registry)
        self.kitchen, self.image_settings, self.validate_action = self.adapter.kitchen, backend.image_settings, validate_action
        # The startup contract the real backend declares for this configuration.
        self.cross_arm_handoff, self.stage_execution = backend.cross_arm_handoff, backend.stage_execution
        self.sequential_trial = backend.sequential_trial
        self.process = self.failure = None
        self.executions, self.queries = [], []
        self._wire = lambda value: json.loads(json.dumps(value, allow_nan=False))

    def start(self):
        return self._wire(self.adapter.capabilities())

    def _episode_request(self, call, *args):
        """RobotBackend._episode_request in process: the worker's refusal after the native terminal raises
        NativeEpisodeEnded with the ended terminal of its verdict record."""
        from auriga.robot.backends.robocasa.backend import EPISODE_OVER_REPLIES
        from auriga.robot.backends.robodojo.robot_process import NativeEpisodeEnded
        try:
            return self._wire(call(*args))
        except ValueError as error:
            reply = f"{type(error).__name__}: {error}"
            if reply not in EPISODE_OVER_REPLIES:
                raise
            raise NativeEpisodeEnded(self.backend.recorded_terminal() or {"ended": True}, reply) from None

    def observe(self):
        return self._episode_request(self.adapter.observe)

    def execute(self, action, progress_callback=None, cancel_flag=None):
        import threading
        self.validate_action(action)
        self.executions.append(action)
        return self._episode_request(self.adapter.execute, action, progress_callback or (lambda value: None),
                                     cancel_flag or threading.Event())

    def query(self, name, args=None):
        self.queries.append((name, args))
        return self._episode_request(self.adapter.query, name, args)

    def evaluate(self, final_check=True):
        return self._wire(self.adapter.evaluate(final_check))

    def finish_trial(self, cause=None):
        """RobotBackend.finish_trial in process (official_sequential): the worker's finish_trial, JSON round trip."""
        return self._wire(self.adapter.finish_trial(lambda update: None, cause=cause))

    def record(self, enabled=True):
        return self.adapter.record(enabled)

    def close(self):
        self._motion.robot_snapshot = self._snapshot
        self.adapter.close()
        return {"process_exit_confirmed": True, "reader_exit_confirmed": True, "native_close_acknowledged": True,
                "not_started": False, "forced_termination": None}
