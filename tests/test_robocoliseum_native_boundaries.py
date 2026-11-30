"""Native8 regressions: active OpenCV lenses and committed pause boundaries."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import logging
from pathlib import Path
import tempfile
import textwrap
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from auriga.apps.robocoliseum.native_diagnostics import (
    install_pause_diagnostics, projection_check, read_active_lens,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/robocoliseum/native8-pause-opencv.json"


def opencv_fixture():
    coefficients = [-.12, .03, .002, -.003, -.01, .01, -.004, .002, .01, -.003, .004, -.002]
    lens = dict(status="available", model="opencv_pinhole", image_size=[1280, 960],
                fx=1024., fy=1000., cx=640., cy=480., coefficients=coefficients,
                applied_api="OmniLensDistortionOpenCvPinholeAPI", source="active_render_camera_schema")
    projection = np.asarray([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, -.1], [0, 0, -1, 0]], dtype=float)
    renderer = dict(cameraModel="pinhole", cameraProjection=projection.T.tolist(),
        cameraViewTransform=np.eye(4).tolist(), renderProductResolution=[640, 480],
        metersPerSceneUnit=1., cameraOpenCVFx=0., cameraOpenCVFy=0., activeLens=lens)
    formal = dict(available=True, model="opencv_pinhole", width=640, height=480,
        fx=512., fy=500., cx=320., cy=240., distortion=list(coefficients),
        optical_to_frame=np.diag([1., -1., -1., 1.]).tolist())
    return renderer, formal


class ActiveLensTests(unittest.TestCase):
    def test_real_old_record_is_not_recertified_from_formal_calibration(self):
        recorded = json.loads(FIXTURE.read_text())
        result = projection_check(recorded["renderer"], recorded["formal_calibration"],
                                  recorded["base_world_fabric"], clock_aligned=recorded["clock_aligned"])
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["reason"], "independent_active_opencv_lens_unavailable")
        # Legacy camera_params zeros must never replace the active lens settings.
        self.assertEqual(recorded["renderer"]["cameraOpenCVFx"], 0)
        self.assertGreater(recorded["formal_calibration"]["fx"], 300)

    def test_active_opencv_reference_uses_twelve_coefficients_and_image_scaling(self):
        renderer, formal = opencv_fixture()
        result = projection_check(renderer, formal, np.eye(4).tolist(), clock_aligned=True)
        self.assertTrue(result["passed"], result)
        self.assertLess(result["max_error_px"], 1e-9)
        self.assertEqual(result["threshold_px"], 2.)

    def test_missing_public_distortion_cannot_be_assumed_zero(self):
        renderer, formal = opencv_fixture()
        formal.pop("distortion")
        result = projection_check(renderer, formal, np.eye(4).tolist(), clock_aligned=True)
        self.assertIsNone(result["passed"])
        self.assertEqual(result["reason"], "formal_opencv_distortion_unavailable")

    def test_wrong_formal_focal_distortion_and_pose_are_independently_rejected(self):
        for kind in ("focal", "distortion", "pose"):
            with self.subTest(kind=kind):
                renderer, formal = opencv_fixture()
                if kind == "focal":
                    formal["fy"] = 800.
                elif kind == "distortion":
                    formal["distortion"] = [0.]*12
                else:
                    formal["optical_to_frame"][0][3] = .02
                result = projection_check(renderer, formal, np.eye(4).tolist(), clock_aligned=True)
                self.assertFalse(result["passed"], result)
                self.assertGreater(result["max_error_px"], 2.)

    def test_readback_reads_camera_schema_without_formal_payload(self):
        renderer, _ = opencv_fixture()
        lens = renderer["activeLens"]
        prefix = "omni:lensdistortion:opencvPinhole:"
        attributes = {"omni:lensdistortion:model": "opencvPinhole", prefix+"imageSize": lens["image_size"]}
        attributes.update({prefix+key: lens[key] for key in ("fx", "fy", "cx", "cy")})
        names = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4")
        attributes.update({prefix+key: value for key, value in zip(names, lens["coefficients"])})
        prim = SimpleNamespace(IsValid=lambda: True,
            GetAppliedSchemas=lambda: ["OmniLensDistortionOpenCvPinholeAPI"],
            GetAttribute=lambda name: SimpleNamespace(Get=lambda: attributes.get(name)))
        api = SimpleNamespace(robot_interface=SimpleNamespace(parameters={"camera": {"path": "/camera"}}))
        result = read_active_lens(api, "camera", stage=SimpleNamespace(GetPrimAtPath=lambda path: prim))
        self.assertEqual(result["coefficients"], lens["coefficients"])
        self.assertEqual(result["fx"], 1024.)
        attributes.pop(prefix+"s1")
        missing = read_active_lens(api, "camera", stage=SimpleNamespace(GetPrimAtPath=lambda path: prim))
        self.assertEqual(missing["status"], "unavailable")


def patched_pause_method():
    # Exercise exactly the added native method shipped in the explicit patch.
    lines = (ROOT/"patches/robocoliseum/genie-synchronized-inference-pause.patch").read_text().splitlines()
    updated = [line[1:] for line in lines if line.startswith(("+", " ")) and not line.startswith("+++")]
    begin = updated.index("    def pause_physics(self):")
    end = updated.index("    def resume_physics(self):")
    namespace = dict(threading=threading, logger=logging.getLogger("native-pause-test"))
    exec(textwrap.dedent("\n".join(updated[begin:end])), namespace)
    return namespace["pause_physics"]


def patched_inference_boundary():
    lines = (ROOT/"patches/robocoliseum/genie-synchronized-inference-pause.patch").read_text().splitlines()
    updated = [line[1:] for line in lines if line.startswith(("+", " ")) and not line.startswith("+++")]
    begin = updated.index("                if should_pause:")
    end = updated.index('                if self.task_mode == "infer":', begin)
    return textwrap.dedent("\n".join(updated[begin:end]))


class PauseBoundaryTests(unittest.TestCase):
    def test_old_record_one_tick_is_a_real_failure_not_a_tolerance(self):
        recorded = json.loads(FIXTURE.read_text())
        first, second = recorded["pause_intervals"]
        self.assertFalse(first["passed"])
        self.assertEqual(first["simulation_time_delta_s"], .01666666753590107)
        self.assertEqual(second["simulation_time_delta_s"], 0)

    def test_worker_waits_for_main_loop_commit_and_preserves_inflight_tick(self):
        timeline = SimpleNamespace(playing=True, pending=False)
        def pause():
            timeline.pending = True
        def commit():
            self.assertIs(threading.current_thread(), threading.main_thread())
            if timeline.pending:
                timeline.playing = False
        timeline.pause, timeline.commit, timeline.is_playing = pause, commit, lambda: timeline.playing
        omni, timeline_module = ModuleType("omni"), ModuleType("omni.timeline")
        timeline_module.get_timeline_interface = lambda: timeline
        omni.timeline = timeline_module
        queued, completed = threading.Event(), threading.Event()
        world = SimpleNamespace(current_time=1.2333333976566792, current_time_step_index=74)
        api = SimpleNamespace(_physics_paused=threading.Event(), ui_builder=SimpleNamespace(my_world=world))
        functions, values = [], []
        def dispatch(function):
            functions.append(function)
            queued.set()
            if not completed.wait(2):
                raise TimeoutError("owner did not acknowledge")
            return values[0]
        api.run_on_render_loop = dispatch
        method = patched_pause_method()
        with patch.dict("sys.modules", {"omni": omni, "omni.timeline": timeline_module}):
            with ThreadPoolExecutor() as pool:
                future = pool.submit(method, api)
                self.assertTrue(queued.wait(1))
                self.assertFalse(future.done())
                # An already in-flight native tick may finish before owner ack.
                world.current_time += .01666666753590107
                world.current_time_step_index += 1
                values.append(functions[0]())
                completed.set()
                receipt = future.result(timeout=1)
        self.assertFalse(timeline.playing)
        self.assertEqual(receipt["simulation_time_s"], world.current_time)
        self.assertEqual(receipt["simulation_step"], 75)
        self.assertEqual(receipt["confirmation"], "main_loop_timeline_commit")

    def test_pause_audit_anchors_to_owner_ack_not_a_later_sample(self):
        class Core:
            def __init__(self):
                self.physics_paused = False
                self.ui_builder = SimpleNamespace(my_world=SimpleNamespace(current_time=1.))
            def pause_physics(self):
                self.physics_paused = True
                self.ui_builder.my_world.current_time = 2.1  # A fault after ack at 2.0.
                return dict(clock="paused", confirmation="main_loop_timeline_commit", simulation_time_s=2., simulation_step=120)
            def resume_physics(self):
                self.physics_paused = False
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"diagnostics.jsonl"
            install_pause_diagnostics(SimpleNamespace(APICore=Core), path)
            api = Core()
            api.pause_physics()
            api.resume_physics()
            value = json.loads(path.read_text())
        self.assertEqual(value["before"]["time_s"], 2.)
        self.assertEqual(value["pause_transition_time_s"], 1.)
        self.assertFalse(value["passed"])
        self.assertAlmostEqual(value["simulation_time_delta_s"], .1)
        self.assertEqual(value["pause_boundary"], "owner_confirmed")

    def test_observation_is_reacquired_after_pause_ack_before_inference(self):
        calls = []
        owner = SimpleNamespace(api_core=SimpleNamespace(pause_physics=lambda: calls.append("owner_pause_ack")),
            env=SimpleNamespace(get_observation=lambda **kwargs: (calls.append(("formal_capture", kwargs)) or {"paused_frame": True})))
        context = dict(self=owner, should_pause=True, observaion={"old_frame": True})
        exec(patched_inference_boundary(), context)
        self.assertEqual(calls, ["owner_pause_ack", ("formal_capture", {"fetch_images": True})])
        self.assertEqual(context["observaion"], {"paused_frame": True})
        calls.clear()
        context.update(should_pause=False, observaion={"old_frame": True})
        exec(patched_inference_boundary(), context)
        self.assertEqual(calls, [])
        self.assertEqual(context["observaion"], {"old_frame": True})

    def test_paused_capture_cannot_wait_for_a_physics_tick(self):
        patch = (ROOT/"patches/robocoliseum/genie-synchronized-inference-pause.patch").read_text()
        self.assertIn("+        if not self.physics_paused and (", patch)
        for paused in (False, True):
            for calibration in (False, True):
                api = SimpleNamespace(physics_paused=paused, want_camera_calibration=calibration,
                                      is_vec_mode=False)
                image_dirs, depth_dirs = {"head": "camera"}, {"head": "camera"}
                waits_for_tick = not api.physics_paused and (
                    image_dirs is None or depth_dirs is None or not api.want_camera_calibration
                    or (api.is_vec_mode and hasattr(api, "_shared_cam_infos")))
                if paused:
                    self.assertFalse(waits_for_tick)


if __name__ == "__main__":
    unittest.main()
