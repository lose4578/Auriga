"""RoboCasa365 kitchen environment for the native worker process.

Two kitchen adapters share one interface (``facade.env`` the robosuite environment, ``env`` the env client the worker
and the motion stack step and render through, ``check_success``, ``image_size``, ``camera_frame``, ``reset``,
``close``):

* ``RPentKitchen`` (``robocasa.trial_protocol='independent'``): the kitchen, its rendering and its world maps are
  RPent's (RLinf/RPent ``robots/robocasa``, Apache-2.0), imported from ``backend.root`` and driven in-process. RPent
  serves the same facade over RPC; here a local bridge calls the facade dispatch directly on the worker thread, which
  also owns the MuJoCo EGL context. It is the only object that touches RPent's environment code.
* ``OfficialKitchen`` (``'official_sequential'``): the official RoboCasa gym environment itself, built as the official
  openpi loop builds it (``np.random.seed(seed)``, then ``gymnasium.make("robocasa/<task>", split=split, seed=seed)``,
  whose constructor makes reset #0), with one declared construction override (``OFFICIAL_CONSTRUCTION_OVERRIDES``),
  the random state of the predecessor trial restored, and the trial's single reset through the gym wrapper.

Importing this module never starts MuJoCo, robosuite, RPent, torch or a model.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
from types import MappingProxyType, SimpleNamespace

SPLITS = ("target", "pretrain", "all")


class LocalRpc:
    """In-process stand-in for RPent's RpcClient, preserving facade dispatch semantics."""

    def __init__(self, facade, session_id=None):
        self.facade, self.session_id = facade, session_id
        if session_id is not None:
            facade._dispatch("session.register", (), {}, session_id=session_id)

    def call(self, method, args=(), kwargs=None, timeout_s=None):
        del timeout_s  # Calls run synchronously on the worker thread.
        if self.session_id is None:
            return self.facade._dispatch(method, tuple(args), dict(kwargs or {}))
        return self.facade._dispatch(method, tuple(args), dict(kwargs or {}), session_id=self.session_id)


def configure_render_device(gpu):
    """Pin MuJoCo EGL and torch to one physical GPU, as RPent's env server does.

    robosuite asserts that the EGL device id appears in CUDA_VISIBLE_DEVICES when
    that variable is set; its EGL and CUDA orders can differ, so the variable is
    cleared and both devices are pinned explicitly.
    """
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    if gpu is None:
        return
    from rpent.utils.egl import configure_egl_device
    configure_egl_device(int(gpu))
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_device(int(gpu))


RENDER_ENVIRONMENT_KEYS = ("MUJOCO_GL", "MUJOCO_EGL_DEVICE_ID", "PYOPENGL_PLATFORM", "CUDA_VISIBLE_DEVICES",
                           "CUDA_DEVICE_ORDER")
# Offscreen reads are pre-filled with these; values mjr_readPixels never leaves in a written frame.
RGB_SENTINEL = 0xA5
UNWRITTEN_FRACTION = 0.5
RENDER_GUARD = {"reads": 0, "unwritten": 0, "rebuilds": 0, "corrupted": 0}


class UnwrittenRead(RuntimeError):
    """mjr_readPixels returned without writing its output buffers."""


def render_environment(inherited, facade=None):
    """One diagnostic record of how this process renders; ``inherited`` is the environment before pinning."""
    report = {"inherited": inherited, "effective": {key: os.environ.get(key) for key in RENDER_ENVIRONMENT_KEYS},
              "cwd": os.getcwd(), "executable": sys.executable, "pid": os.getpid()}
    if facade is not None:
        env = getattr(facade, "env", None)
        context = getattr(getattr(env, "sim", None), "_render_context_offscreen", None)
        report["render_gpu_device_id"] = getattr(env, "render_gpu_device_id", None)
        report["context_device_id"] = getattr(context, "device_id", None)
        # robosuite's egl_context picks MUJOCO_EGL_DEVICE_ID, else CUDA_VISIBLE_DEVICES, else the env device id.
        selected = os.environ.get("MUJOCO_EGL_DEVICE_ID") or os.environ.get("CUDA_VISIBLE_DEVICES")
        report["egl_device_index"] = selected if selected is not None else max(0, report["render_gpu_device_id"] or 0)
        try:
            from rpent.utils.egl import cuda_to_egl_map
            report["egl_index_to_cuda"] = {egl: cuda for cuda, egl in cuda_to_egl_map().items()}
        except Exception as error:
            report["egl_index_to_cuda"] = f"unavailable: {type(error).__name__}"
        try:
            import torch
            report["torch_cuda_device"] = torch.cuda.current_device() if torch.cuda.is_available() else None
        except Exception as error:
            report["torch_cuda_device"] = f"unavailable: {type(error).__name__}"
    return report


def unwritten_fraction(rgb, depth=None):
    """Largest fraction of the sentinel-filled RGB pixels or depth values that the read left untouched."""
    import numpy as np
    fraction = float(np.all(rgb == RGB_SENTINEL, axis=-1).mean()) if rgb.size else 0.0
    if depth is not None and depth.size:
        fraction = max(fraction, float(np.isnan(depth).mean()))
    return fraction


RETIRED_RENDER_CONTEXTS = []


def release_render_context(context):
    """Free a context's GL objects while its own EGL context is current.

    robosuite's MjRenderContext.__del__ frees ``con`` in whatever context is current when it runs (the rebuilt
    one), and glDelete* by name would then destroy the new context's framebuffer and textures.
    """
    try:
        context.gl_ctx.make_current()
        context.con.free()  # Resets con, so the later __del__ frees nothing.
        context.gl_ctx.free()
    except Exception:
        RETIRED_RENDER_CONTEXTS.append(context)  # Never let __del__ free it into the rebuilt context.


def rebuild_render_context(binding, sim, log=None):
    """Replace the sim's offscreen MjRenderContext (new EGL context + MjrContext) on the same device."""
    old = sim._render_context_offscreen
    device = getattr(old, "device_id", -1)
    geomgroup = None if old is None else old.vopt.geomgroup.copy()  # robosuite sets visual/collision groups.
    if old is not None:
        release_render_context(old)
    new = binding.MjRenderContextOffscreen(sim, device_id=device)  # Registers itself via sim.add_render_context.
    if sim._render_context_offscreen is not new:
        sim.add_render_context(new)
    if geomgroup is not None:
        new.vopt.geomgroup[:] = geomgroup
    RENDER_GUARD["rebuilds"] += 1
    print(f"auriga render guard: rebuilt offscreen render context on device_id={device}",
          file=log or sys.stderr, flush=True)
    return new


def install_render_guard(binding=None, log=None):
    """Detect MuJoCo offscreen reads that silently leave their buffers unwritten.

    robosuite allocates read_pixels outputs with np.empty, so an unwritten read returns leftover heap memory
    (noise or a stale earlier frame). Reads are pre-filled with sentinels instead; an unwritten read rebuilds
    the render context once and re-renders, and a second one raises ``robot_render_corrupted`` (infrastructure).
    Segmentation reads are left to robosuite; a collected context frees its GL objects in its own GL context.
    Idempotent per process.
    """
    import numpy as np
    if binding is None:
        from robosuite.utils import binding_utils as binding
    context_class, sim_class = binding.MjRenderContext, binding.MjSim
    if getattr(context_class, "_auriga_render_guard", False):
        return RENDER_GUARD
    original_read, original_render = context_class.read_pixels, sim_class.render

    def read_pixels(self, width, height, depth=False, segmentation=False):
        if segmentation:
            return original_read(self, width, height, depth=depth, segmentation=segmentation)
        rgb = np.full((height, width, 3), RGB_SENTINEL, dtype=np.uint8)
        depth_image = np.full((height, width), np.nan, dtype=np.float32) if depth else None
        binding.mujoco.mjr_readPixels(rgb=rgb, depth=depth_image, viewport=binding.mujoco.MjrRect(0, 0, width, height),
                                      con=self.con)
        RENDER_GUARD["reads"] += 1
        fraction = unwritten_fraction(rgb, depth_image)
        if fraction >= UNWRITTEN_FRACTION:
            RENDER_GUARD["unwritten"] += 1
            raise UnwrittenRead(f"robot_render_corrupted: offscreen read {width}x{height} left {fraction:.0%} unwritten")
        return (rgb, depth_image) if depth else rgb

    def render(self, *args, **kwargs):
        try:
            return original_render(self, *args, **kwargs)
        except UnwrittenRead as error:
            print(f"auriga render guard: {error}; guard={RENDER_GUARD}", file=log or sys.stderr, flush=True)
        try:
            rebuild_render_context(binding, self, log)
            return original_render(self, *args, **kwargs)
        except Exception as error:
            RENDER_GUARD["corrupted"] += 1
            detail = (str(error).split(": ", 1)[-1] if isinstance(error, UnwrittenRead)
                      else f"rebuild failed: {type(error).__name__}: {error}")
            message = f"robot_render_corrupted: unwritten read after context rebuild ({detail})"
            # A plain line too, so the host still classifies it if a caller swallows the exception.
            print(message, file=log or sys.stderr, flush=True)
            raise RuntimeError(message) from None

    original_del = getattr(context_class, "__del__", None)

    def __del__(self):
        # robosuite frees ``con`` in whichever GL context is current. A context collected late (after a hard reset
        # or rebuild made a new one current) would delete the live context's framebuffer and textures by name.
        try:
            self.gl_ctx.make_current()
        except Exception:
            return  # Leak it rather than free its names into the live context.
        if original_del is not None:
            original_del(self)

    context_class.read_pixels, sim_class.render, context_class.__del__ = read_pixels, render, __del__
    context_class._auriga_render_guard = True
    return RENDER_GUARD


class RPentKitchen:
    """One RoboCasa365 kitchen episode (PandaOmron) through RPent's environment facade.

    ``facade.env`` is the robosuite environment whose MuJoCo model and data the native motion stack reads; ``env``
    is RPent's agent-side env client over ``LocalRpc`` (stepping, rendering, camera metadata, task language and
    the native success check). The kitchen is reset twice before the episode starts: RPent's env client resets it
    when it connects (``open``) and RPent's primitive constructor resets it again (``reset``), so the episode's scene
    is the kitchen's second reset (the reset count of the official gym wrapper's first trial: its constructor's reset
    #0, then the trial's). With ``world_maps`` (legacy RPent perception), ``record`` writes one RPent EnvState record
    per call: RGB, depth and per-pixel world-xyz maps of the agentview, wrist and navview cameras, pruned after
    ``keep_heavy`` records; ``world_map_query`` answers RPent's back_project_batch/query_world_map on them.
    """

    def __init__(self, facade, env):
        self.facade, self.env = facade, env
        self.primitives = self.state = None

    @classmethod
    def open(cls, task, split, seed):
        """Build the robosuite kitchen and RPent's env client, which resets it once when it connects."""
        if split not in SPLITS:
            raise ValueError(f"unsupported_robocasa_split:{split}")
        from robots.robocasa.env_client import RoboCasaEnvClient
        from robots.robocasa.env_server import RoboCasaEnvFacade
        facade = RoboCasaEnvFacade(task, split=split, seed=int(seed))
        return cls(facade, RoboCasaEnvClient(LocalRpc(facade), expected_meta=facade.get_env_meta()))

    def reset(self, directory, *, world_maps):
        """The episode's reset: RPent's primitive constructor resets the kitchen a second time (the first was the env
        client's connect in ``open``); world maps get an EnvState trace."""
        from robots.robocasa.primitives import RoboCasaPrimitives
        self.primitives = RoboCasaPrimitives(self.env, str(directory / "rpent"), None, None, allow_reset=False)
        if world_maps:
            from rpent.session import EnvState
            self.state = EnvState(directory / "rpent-state")

    @property
    def keep_heavy(self):
        """World-map records RPent keeps on disk before pruning older ones."""
        return int(self.primitives._keep_heavy)

    def record(self, command, result):
        """Write one RPent EnvState record (world maps of every camera) and return its step index."""
        from robots.robocasa.tools import dump_state
        return dump_state(self.primitives, self.state, dict(command=command, result=result)).step_idx

    def load(self, artifact, step):
        return self.state.load(artifact, step=step)

    def world_map_query(self, name, args):
        """RPent's read-only world-map tool ``name`` on the recorded EnvState; returns its data payload."""
        if name not in ("back_project_batch", "query_world_map"):
            raise ValueError(f"backend_query_unavailable:{name}")
        from robots.robocasa import tools as rpent_tools
        return dict(getattr(rpent_tools, name)(**args, state=self.state).data)

    # ---- the compliant condition's reads: robosuite directly, never RPent's state dump or task readers ----

    def check_success(self):
        """RoboCasa's own success predicate, ``env._check_success()`` on the robosuite environment: the read the
        official gym wrapper makes after every env.step (robocasa.success_check='every_step')."""
        return bool(self.facade.env._check_success())

    @property
    def image_size(self):
        """(height, width) px of the actor images: the facade's camera resolution."""
        return int(self.env.camera_h), int(self.env.camera_w)

    def camera_frame(self, camera, height, width):
        """One render of robosuite camera ``camera``: (rgb uint8 HxWx3, metric depth float32 HxW in m along the optical
        axis, parameters), both oriented like the actor image (row 0 = top). parameters: camera_name, height, width,
        the 3x3 ``intrinsic``, the 4x4 camera-to-world pose ``extrinsic_cam2world`` of this frame (robosuite's camera
        utilities, the official camera convention) and the depth range ``depth_near``/``depth_far`` in m."""
        import numpy as np
        import robosuite.utils.camera_utils as camera_utils
        sim = self.facade.env.sim
        rgb, depth = sim.render(width=width, height=height, camera_name=camera, depth=True)
        # The OpenGL depth buffer is normalised to [0, 1]; a degenerate pose can leave NaN or overshoot.
        depth = np.clip(np.nan_to_num(np.asarray(depth, np.float64), nan=1.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        metric = camera_utils.get_real_depth_map(sim, depth)
        extent = float(sim.model.stat.extent)
        parameters = {"camera_name": camera, "height": int(height), "width": int(width),
                      "intrinsic": np.asarray(camera_utils.get_camera_intrinsic_matrix(sim, camera, height, width),
                                              np.float64).tolist(),
                      "extrinsic_cam2world": np.asarray(camera_utils.get_camera_extrinsic_matrix(sim, camera),
                                                        np.float64).tolist(),
                      "depth_near": float(sim.model.vis.map.znear) * extent,
                      "depth_far": float(sim.model.vis.map.zfar) * extent}
        return np.asarray(rgb)[::-1], np.asarray(metric, np.float32)[::-1], parameters

    def close(self):
        self.facade.close()


# The only construction kwargs OfficialKitchen changes in what the official gym wrapper's create_env builds, and why:
# use_camera_obs=False removes the camera observables, so env.step and env.reset render nothing (the worker renders its
# own observations, as the RPent facade's use_camera_obs=False does). Observables only read the simulation: they draw
# no random number and write no physics, and the model XML is the same (edit_model_xml sets the cameras either way).
# The scene-equality check (auriga.apps.replay.robocasa_scene_equality) compares the result with the literal official
# construction, which keeps use_camera_obs=True.
OFFICIAL_CONSTRUCTION_OVERRIDES = MappingProxyType({"use_camera_obs": False})
# Keyword arguments of the official gym environment's own constructor (RoboCasaGymEnv), besides split and seed:
# without camera observations its reset and step return black images (enable_render=False) instead of reading camera
# observables that no longer exist; no environment kwarg changes.
OFFICIAL_GYM_KWARGS = MappingProxyType({"enable_render": False})
# The official camera names the official client renders (RoboCasaGymEnv's camera list, in its order).
OFFICIAL_CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")


@contextlib.contextmanager
def construction_overrides(robosuite_module, overrides, recorded):
    """While active, ``robosuite_module.make`` (what RoboCasa's create_env calls) receives ``overrides`` over the
    keyword arguments it is called with; each call's original kwargs are appended to ``recorded``. Restored on exit."""
    original = robosuite_module.make

    def make(*args, **kwargs):
        recorded.append(dict(kwargs))
        return original(*args, **{**kwargs, **dict(overrides)})
    robosuite_module.make = make
    try:
        yield
    finally:
        robosuite_module.make = original


def _construction_record(kwargs):
    """The create_env kwargs as recorded (the controller configuration by its sha256), JSON-safe."""
    record = {}
    for key, value in sorted(kwargs.items()):
        if key == "controller_configs":
            record["controller_configs_sha256"] = hashlib.sha256(
                json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()
            continue
        try:
            json.dumps(value)
            record[key] = value
        except TypeError:
            record[key] = repr(value)
    return record


class OfficialEnvClient:
    """The env-client surface the worker and the motion stack use, on the robosuite environment of the official gym
    environment: the reply shapes of RPent's client over its facade (``step`` the robosuite 4-tuple of a float64
    action of ``action_dim`` values, ``render_camera`` flipped to top-down, ``get_camera_meta`` robosuite's camera
    utilities, ``get_task_language`` the episode's ``lang``)."""

    camera_h = camera_w = 256          # the official gym wrapper's camera resolution (PandaOmronKeyConverter)

    def __init__(self, env):
        self.env, self.last_obs = env, None

    @property
    def current_raw_obs(self):
        return self.last_obs

    def step(self, flat_action):
        import numpy as np
        action = np.asarray(flat_action, dtype=np.float64).reshape(-1)
        if action.shape[0] != self.env.action_dim:
            raise ValueError(f"robocasa_action_dimension:{action.shape[0]} != {self.env.action_dim}")
        result = self.env.step(action)
        self.last_obs = result[0]
        return result

    def check_success(self):
        return bool(self.env._check_success())

    def _camera(self, name):
        if name not in OFFICIAL_CAMERAS:
            raise ValueError(f"invalid_camera:{name}")
        return name

    def render_camera(self, camera_name, height=None, width=None, depth=False):
        """One render in the actor's orientation (row 0 = top), like RPent's client: rgb, or (rgb, metric depth)."""
        camera = self._camera(camera_name)
        height, width = height or self.camera_h, width or self.camera_w
        if not depth:
            return self.env.sim.render(width=width, height=height, camera_name=camera)[::-1]
        import numpy as np
        import robosuite.utils.camera_utils as camera_utils
        rgb, raw = self.env.sim.render(width=width, height=height, camera_name=camera, depth=True)
        raw = np.clip(np.nan_to_num(raw, nan=1.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        metric = camera_utils.get_real_depth_map(self.env.sim, raw if raw.ndim == 3 else raw[..., None])[..., 0]
        return rgb[::-1], metric[::-1]

    def get_camera_meta(self, camera_name, height=None, width=None):
        import numpy as np
        import robosuite.utils.camera_utils as camera_utils
        camera = self._camera(camera_name)
        height, width = height or self.camera_h, width or self.camera_w
        model = self.env.sim.model
        extent = model.stat.extent
        return {"camera_name": camera, "height": height, "width": width,
                "intrinsic": np.asarray(camera_utils.get_camera_intrinsic_matrix(self.env.sim, camera, height, width),
                                        dtype=np.float64).tolist(),
                "extrinsic_cam2world": np.asarray(camera_utils.get_camera_extrinsic_matrix(self.env.sim, camera),
                                                  dtype=np.float64).tolist(),
                "depth_near": float(model.vis.map.znear * extent), "depth_far": float(model.vis.map.zfar * extent)}

    def get_task_language(self):
        return self.env.get_ep_meta().get("lang")


class OfficialKitchen:
    """One trial of the official sequential protocol on the official RoboCasa gym environment.

    ``open`` builds it as the official openpi loop does: ``np.random.seed(seed)`` right before
    ``gymnasium.make("robocasa/<task>", split=split, seed=seed, **OFFICIAL_GYM_KWARGS)``, whose RoboCasaGymEnv
    constructor calls RoboCasa's ``create_env`` (``OFFICIAL_CONSTRUCTION_OVERRIDES`` applied to the robosuite.make call
    it makes, the kwargs recorded) and then makes reset #0. ``restore`` sets the predecessor trial's random state
    (``trial.restore_states``) between construction and the trial's reset, and ``reset`` is the trial's single reset,
    the official loop's own call (``gym_env.reset()``). ``facade.env`` is the robosuite environment the motion stack
    reads, ``env`` an ``OfficialEnvClient`` on it. No RPent environment code: the legacy world-map record and its
    queries are refused."""

    def __init__(self, gym_env, construction):
        self.gym_env = gym_env
        inner = gym_env.unwrapped.env
        self.facade = SimpleNamespace(env=inner, close=gym_env.close)
        self.env = OfficialEnvClient(inner)
        self.construction = construction
        self.resets_in_process = 1             # the gym constructor's reset #0
        self.restored = None                   # sha256 of the restored snapshot (None for trial 0)
        self.pre_reset_states = None           # the random state the trial's reset started from (observer)
        self.instruction = None

    @classmethod
    def open(cls, task, split, seed, gymnasium=None, robosuite=None):
        """Construct the kitchen as the official loop does (see the class docstring)."""
        if split not in SPLITS:
            raise ValueError(f"unsupported_robocasa_split:{split}")
        if gymnasium is None:
            import gymnasium
            import robocasa.wrappers.gym_wrapper  # noqa: F401  (registers robocasa/<task>)
        if robosuite is None:
            import robosuite
        import numpy as np
        recorded = []
        with construction_overrides(robosuite, OFFICIAL_CONSTRUCTION_OVERRIDES, recorded):
            np.random.seed(int(seed))          # the official loop seeds numpy once, right before its gym.make
            gym_env = gymnasium.make(f"robocasa/{task}", split=split, seed=int(seed), **dict(OFFICIAL_GYM_KWARGS))
        if len(recorded) != 1:
            raise ValueError(f"robocasa_official_construction_unexpected:{len(recorded)} robosuite.make calls")
        construction = {"gym_id": f"robocasa/{task}", "gym_kwargs": {"split": split, "seed": int(seed),
                                                                     **dict(OFFICIAL_GYM_KWARGS)},
                        "numpy_seed": int(seed), "create_env_kwargs": _construction_record(recorded[0]),
                        "overrides": dict(OFFICIAL_CONSTRUCTION_OVERRIDES)}
        return cls(gym_env, construction)

    def raw_rng_states(self):
        """This process's raw random state (trial.capture_raw): the environment Generator, numpy global, random."""
        from .trial import capture_raw
        return capture_raw(self.facade.env.rng)

    def rng_states(self):
        """This process's random state in the snapshot form (trial.capture_states)."""
        from .trial import encode_states
        return encode_states(*self.raw_rng_states())

    def restore(self, states, sha256=None):
        """Restore a predecessor's random state; only between ``open`` and ``reset``."""
        from .trial import restore_states
        if self.resets_in_process != 1 or self.pre_reset_states is not None:
            raise ValueError("robocasa_trial_restore_after_reset")
        restore_states(self.facade.env.rng, states)
        self.restored = sha256

    def reset(self, directory, *, world_maps):
        """The trial's single reset, the official loop's ``env.reset()`` (reset #1 of this process)."""
        if world_maps:
            raise ValueError("robocasa_official_kitchen_has_no_legacy_world_maps")
        self.pre_reset_states = self.rng_states()
        observation, _info = self.gym_env.reset()
        self.resets_in_process += 1
        self.instruction = observation.get("annotation.human.task_description")
        # The raw robosuite observation the reset left in the observables (a read; nothing is sampled or rendered).
        self.env.last_obs = self.facade.env._get_observations()

    @property
    def keep_heavy(self):
        raise ValueError("robocasa_official_kitchen_has_no_legacy_world_maps")

    def record(self, command, result):
        raise ValueError("robocasa_official_kitchen_has_no_legacy_world_maps")

    def load(self, artifact, step):
        raise ValueError("robocasa_official_kitchen_has_no_legacy_world_maps")

    def world_map_query(self, name, args):
        raise ValueError(f"backend_query_unavailable:{name}")

    check_success = RPentKitchen.check_success
    image_size = RPentKitchen.image_size
    camera_frame = RPentKitchen.camera_frame

    def close(self):
        self.gym_env.close()


def episode_terminal(env_client, steps):
    """Native success only; RoboCasa runs with ignore_done and has no native step limit."""
    success = bool(env_client.check_success())
    return {"ended": success, "success": success, "reason": "native_success" if success else None,
            "native_action_count": int(steps), "native_step_limit": None}
