"""RoboCasa kitchen environment adapter: EGL pinning, the offscreen render guard and the RPent facade adapter.

CPU only: a fake robosuite binding (no simulator, no GL) for the render guard, and fake RPent/torch modules for the
device pinning and the RPentKitchen adapter. Ported from the v1 adaptation's render guard tests.
"""
import io
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from auriga.robot.backends.robocasa import environment


class FakeRenderBinding:
    """A robosuite binding_utils stand-in whose offscreen reads write only for contexts that are not broken."""

    def install(self):
        for key in environment.RENDER_GUARD:
            environment.RENDER_GUARD[key] = 0
        broken = self.broken = set()  # con objects whose reads write nothing; "all" breaks every context

        def read(rgb, depth, viewport, con):
            if con in broken or "all" in broken:
                return
            rgb[:] = 7
            if depth is not None and "depth" not in broken:
                depth[:] = 0.5

        class Sim:
            _render_context_offscreen = None

            def add_render_context(self, context):
                self._render_context_offscreen = context

            def render(self, width, height, depth=False):
                return self._render_context_offscreen.read_pixels(width, height, depth=depth)

        current, freed = self.current, self.freed = [None], []  # GL context current in this thread; (con, current)

        class GLContext:
            def make_current(self):
                current[0] = self

            def free(self):
                current[0] = None

        class Con:
            def free(self):
                freed.append((self, current[0]))

        class Context:
            def __init__(self, sim, device_id=-1):
                self.device_id, self.con, self.gl_ctx = device_id, Con(), GLContext()
                self.gl_ctx.make_current()
                self.vopt = SimpleNamespace(geomgroup=np.zeros(4))
                sim.add_render_context(self)

            def read_pixels(self, width, height, depth=False, segmentation=False):
                return "robosuite-segmentation"

            def __del__(self):  # robosuite: frees con in whatever GL context is current
                self.con.free()

        self.binding = SimpleNamespace(MjSim=Sim, MjRenderContext=Context, MjRenderContextOffscreen=Context,
                                       mujoco=SimpleNamespace(mjr_readPixels=read, MjrRect=lambda *a: a))
        self.log = io.StringIO()
        environment.install_render_guard(self.binding, self.log)
        self.sim = Sim()
        self.context = Context(self.sim, device_id=3)
        self.context.vopt.geomgroup[:] = [1, 0, 1, 0]
        return self


class RoboCasaRenderGuardTests(unittest.TestCase):
    """The offscreen render guard against a fake robosuite binding (no simulator, no GL)."""

    def setUp(self):
        fake = FakeRenderBinding().install()
        self.environment, self.binding, self.log = environment, fake.binding, fake.log
        self.sim, self.context, self.broken = fake.sim, fake.context, fake.broken
        self.current, self.freed = fake.current, fake.freed

    def test_written_reads_pass_through_and_segmentation_is_untouched(self):
        rgb, depth = self.sim.render(4, 2, depth=True)
        self.assertEqual((rgb.shape, int(rgb[0, 0, 0]), float(depth[0, 0])), ((2, 4, 3), 7, 0.5))
        self.assertEqual(self.context.read_pixels(4, 2, segmentation=True), "robosuite-segmentation")
        self.assertEqual(self.environment.RENDER_GUARD, {"reads": 1, "unwritten": 0, "rebuilds": 0, "corrupted": 0})
        self.assertIs(self.environment.install_render_guard(self.binding), self.environment.RENDER_GUARD)

    def test_unwritten_read_rebuilds_context_once_on_same_device(self):
        self.broken.add(self.context.con)
        rgb = self.sim.render(4, 2)
        rebuilt = self.sim._render_context_offscreen
        self.assertIsNot(rebuilt, self.context)
        self.assertEqual((rebuilt.device_id, list(rebuilt.vopt.geomgroup), int(rgb[1, 3, 2])), (3, [1, 0, 1, 0], 7))
        # The old MjrContext is freed under its own GL context, never under the rebuilt one.
        self.assertEqual(self.freed, [(self.context.con, self.context.gl_ctx)])
        self.assertIs(self.current[0], rebuilt.gl_ctx)
        self.assertEqual(self.environment.RENDER_GUARD, {"reads": 2, "unwritten": 1, "rebuilds": 1, "corrupted": 0})
        self.assertIn("rebuilt offscreen render context on device_id=3", self.log.getvalue())

    def test_collected_context_frees_in_its_own_gl_context(self):
        Context = self.binding.MjRenderContext
        stale = Context(self.sim)
        live = Context(self.sim)  # e.g. a hard reset built a new context; the stale one is collected later
        Context.__del__(stale)
        self.assertEqual(self.freed, [(stale.con, stale.gl_ctx)])
        Context.__del__(Context.__new__(Context))  # half-built (no gl_ctx): leaked, nothing freed
        self.assertEqual(len(self.freed), 1)
        self.assertIsNot(live.con, stale.con)

    def test_persistent_unwritten_depth_is_render_corrupted(self):
        self.broken.add("depth")  # RGB written, depth left NaN: still a corrupted read.
        with self.assertRaisesRegex(RuntimeError, "^robot_render_corrupted: unwritten read after context rebuild"):
            self.sim.render(4, 2, depth=True)
        self.assertEqual(self.environment.RENDER_GUARD, {"reads": 2, "unwritten": 2, "rebuilds": 1, "corrupted": 1})
        lines = self.log.getvalue().splitlines()
        # The first unwritten read is recovered by the rebuild; only the final plain line reports the failure.
        self.assertTrue(lines[0].startswith("auriga render guard: robot_render_corrupted: offscreen read"))
        self.assertTrue(lines[1].startswith("auriga render guard: rebuilt offscreen render context"))
        self.assertTrue(lines[2].startswith("robot_render_corrupted: unwritten read after context rebuild"))

    def test_failed_rebuild_is_render_corrupted(self):
        self.broken.add(self.context.con)
        self.binding.MjRenderContextOffscreen = lambda sim, device_id: (_ for _ in ()).throw(ValueError("no framebuffer"))
        with self.assertRaisesRegex(RuntimeError, r"^robot_render_corrupted: .*rebuild failed: ValueError: no framebuffer"):
            self.sim.render(4, 2)
        self.assertEqual(self.environment.RENDER_GUARD["corrupted"], 1)

    def test_sentinel_fraction(self):
        rgb = np.full((2, 2, 3), self.environment.RGB_SENTINEL, np.uint8)
        self.assertEqual(self.environment.unwritten_fraction(rgb), 1.0)
        rgb[0] = 0
        self.assertEqual(self.environment.unwritten_fraction(rgb, np.zeros((2, 2), np.float32)), 0.5)
        rgb[1, 0, 1] = 0  # A pixel counts as unwritten only when all three channels kept the sentinel.
        self.assertEqual(self.environment.unwritten_fraction(rgb), 0.25)


def fake_modules(calls):
    """RPent (robots.robocasa.*, rpent.*) and torch module stand-ins that record how the adapter drives them."""
    def module(name, **attributes):
        value = ModuleType(name)
        value.__dict__.update(attributes)
        return value

    class Facade:
        def __init__(self, task, split, seed):
            calls.append(("facade", task, split, seed))
            self.env = SimpleNamespace(render_gpu_device_id=1, sim=SimpleNamespace(
                _render_context_offscreen=SimpleNamespace(device_id=1)))

        def get_env_meta(self):
            return {"camera_h": 256, "camera_w": 256}

        def _dispatch(self, method, args, kwargs, session_id=None):
            calls.append(("dispatch", method, args, kwargs))
            return {"method": method}

        def close(self):
            calls.append(("close",))

    class Client:
        def __init__(self, rpc, *, expected_meta):
            self.rpc, self.expected_meta = rpc, expected_meta

        def step(self, action):
            return self.rpc.call("env.step", args=(action,))

    class Primitives:
        def __init__(self, env, workdir, hi_res, vla_client, allow_reset=None):
            calls.append(("primitives", workdir, hi_res, vla_client, allow_reset))
            self.env, self._keep_heavy, self._vla_desync = env, 7, True

    class EnvState:
        def __init__(self, root):
            calls.append(("env_state", str(root)))

        def load(self, name, step=-1):
            return {"artifact": name, "step": step}

    def dump_state(primitives, state, log=None):
        calls.append(("dump_state", log))
        return SimpleNamespace(step_idx=len([call for call in calls if call[0] == "dump_state"]) - 1)

    def back_project_batch(*, state, **args):
        calls.append(("back_project_batch", args))
        return SimpleNamespace(data={"results": [], "summary": {"valid_count": 0}, "camera": args.get("camera")})

    def query_world_map(*, state, **args):
        return SimpleNamespace(data={"clusters": [], **args})

    tools = module("robots.robocasa.tools", dump_state=dump_state, back_project_batch=back_project_batch,
                   query_world_map=query_world_map)
    robocasa = module("robots.robocasa", tools=tools)
    egl = module("rpent.utils.egl", configure_egl_device=lambda device: calls.append(("egl", device)),
                 cuda_to_egl_map=lambda: {0: 2, 1: 3})
    cuda = SimpleNamespace(is_available=lambda: True, set_device=lambda device: calls.append(("cuda", device)),
                           current_device=lambda: 1)
    return {"robots": module("robots", robocasa=robocasa), "robots.robocasa": robocasa,
            "robots.robocasa.tools": tools,
            "robots.robocasa.env_client": module("robots.robocasa.env_client", RoboCasaEnvClient=Client),
            "robots.robocasa.env_server": module("robots.robocasa.env_server", RoboCasaEnvFacade=Facade),
            "robots.robocasa.primitives": module("robots.robocasa.primitives", RoboCasaPrimitives=Primitives),
            "rpent": module("rpent"), "rpent.session": module("rpent.session", EnvState=EnvState),
            "rpent.utils": module("rpent.utils"), "rpent.utils.egl": egl, "torch": module("torch", cuda=cuda)}


class RenderDeviceTests(unittest.TestCase):
    def test_pinning_clears_cuda_visibility_and_pins_egl_and_torch_to_one_device(self):
        calls = []
        with mock.patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "5", "MUJOCO_GL": "osmesa"}), \
                mock.patch.dict(sys.modules, fake_modules(calls)):
            environment.configure_render_device(3)
            import os
            self.assertEqual((os.environ["MUJOCO_GL"], os.environ["PYOPENGL_PLATFORM"]), ("egl", "egl"))
            self.assertNotIn("CUDA_VISIBLE_DEVICES", os.environ)
            self.assertEqual(calls, [("egl", 3), ("cuda", 3)])
            report = environment.render_environment({"CUDA_VISIBLE_DEVICES": "5"}, SimpleNamespace(env=SimpleNamespace(
                render_gpu_device_id=3, sim=SimpleNamespace(_render_context_offscreen=SimpleNamespace(device_id=3)))))
        self.assertEqual((report["inherited"], report["effective"]["MUJOCO_GL"]), ({"CUDA_VISIBLE_DEVICES": "5"}, "egl"))
        self.assertEqual((report["render_gpu_device_id"], report["context_device_id"], report["egl_device_index"]),
                         (3, 3, 3))
        self.assertEqual((report["egl_index_to_cuda"], report["torch_cuda_device"]), ({2: 0, 3: 1}, 1))

    def test_no_gpu_pins_nothing_and_imports_nothing(self):
        with mock.patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "5"}), mock.patch.dict(sys.modules, {}):
            sys.modules.pop("torch", None)
            environment.configure_render_device(None)
            self.assertNotIn("torch", sys.modules)


class RPentKitchenTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root, self.calls = Path(temporary.name), []
        self.enterContext(mock.patch.dict(sys.modules, fake_modules(self.calls)))

    def test_open_builds_facade_and_local_client_without_resetting(self):
        kitchen = environment.RPentKitchen.open("OpenDrawer", "target", "2")
        self.assertEqual(self.calls, [("facade", "OpenDrawer", "target", 2)])
        self.assertEqual(kitchen.env.expected_meta, {"camera_h": 256, "camera_w": 256})
        self.assertEqual(kitchen.env.step([0.0]), {"method": "env.step"})          # LocalRpc: in-process dispatch
        self.assertEqual(self.calls[-1], ("dispatch", "env.step", ([0.0],), {}))
        with self.assertRaisesRegex(ValueError, "unsupported_robocasa_split:test"):
            environment.RPentKitchen.open("OpenDrawer", "test", 2)

    def test_reset_is_the_primitive_constructor_and_world_maps_add_an_env_state(self):
        kitchen = environment.RPentKitchen.open("OpenDrawer", "target", 2)
        kitchen.reset(self.root, world_maps=False)
        self.assertEqual(self.calls[-1], ("primitives", str(self.root / "rpent"), None, None, False))
        self.assertIsNone(kitchen.state)
        self.assertEqual(kitchen.keep_heavy, 7)
        kitchen.reset(self.root, world_maps=True)
        self.assertEqual(self.calls[-1], ("env_state", str(self.root / "rpent-state")))
        self.assertEqual([kitchen.record({"action": "initial_observation"}, None), kitchen.record({"action": "x"}, {})],
                         [0, 1])
        self.assertEqual(kitchen.load("agentview_world.npz", 1), {"artifact": "agentview_world.npz", "step": 1})
        self.assertEqual(kitchen.world_map_query("back_project_batch", {"pixels": [[1, 2]], "camera": "wrist"})["camera"],
                         "wrist")
        self.assertEqual(kitchen.world_map_query("query_world_map", {"z_min": 0.8}), {"clusters": [], "z_min": 0.8})
        with self.assertRaisesRegex(ValueError, "backend_query_unavailable:dump_state"):
            kitchen.world_map_query("dump_state", {})
        kitchen.close()
        self.assertEqual(self.calls[-1], ("close",))

    def test_episode_terminal_is_native_success_only_without_a_step_limit(self):
        for success, reason in ((True, "native_success"), (False, None)):
            client = SimpleNamespace(check_success=lambda success=success: success)
            self.assertEqual(environment.episode_terminal(client, 12), {
                "ended": success, "success": success, "reason": reason, "native_action_count": 12,
                "native_step_limit": None})


if __name__ == "__main__":
    unittest.main()
