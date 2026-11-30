"""The RoboCasa worker under the compliant condition's settings (robocasa.success_check, horizon, cameras, state_record,
episode_identity): one success check after every native step and none anywhere else, the episode end at the first
success or the official horizon, the ended terminal on the progress channel at the latch, the private verdict record,
nothing rendered or recorded after the verdict, the official camera table, the worker's own observation record and its
world-map queries, and neutral error replies.

CPU only: the real RoboCasaAdapter on tests/robocasa_fixture.py's kitchen (its success read and RGB-D frames are
counted), in process and, for the progress channel, as a worker subprocess behind the real RobotProcess and Harness.
"""
import io
import json
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from auriga.robot.backends.robocasa import backend as backend_module, termination, worker
from auriga.robot.backends.robocasa.binding import get_robocasa_robot
from auriga.robot.backends.robocasa.object_lift import encode_mask
from auriga.robot.backends.robocasa.observation_record import STATE_KEYS
from auriga.robot.backends.robodojo.robot_process import NativeEpisodeEnded
from robocasa_fixture import CAMERA_HEIGHT_M, CAMERA_X_M, TABLE_Z_M, V1_INPUTS, FixtureKitchen, camera_parameters
from test_robocasa_backend import TESTS, FixtureWorker, python310, stage_action, wait_until
from test_robocasa_worker import WorkerCase, arguments

OFFICIAL = ("agentview", "agentview_right", "wrist")
OFFICIAL_NATIVE = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
# Every compliant worker setting (the profile itself also needs the sandbox and the harness settings).
COMPLIANT = dict(success_check="every_step", cameras="official_v1", state_record="observation_v1",
                 episode_identity="instruction_only")
EVALUATOR_WORDS = ("success", "task_progress", "terminated", "check_success")
SIZE = 16
# What no actor-visible receipt, stage reason or error of the compliant condition may contain after the native terminal.
AFTER_LATCH_FORBIDDEN = ("episode", "success")


def actor_visible_leaks(value):
    """Every (string, forbidden substring) pair of AFTER_LATCH_FORBIDDEN in the keys and strings of ``value``."""
    def strings(item):
        if isinstance(item, dict):
            for key, part in item.items():
                yield str(key)
                yield from strings(part)
        elif isinstance(item, (list, tuple)):
            for part in item:
                yield from strings(part)
        elif isinstance(item, str):
            yield item
    return sorted({(text, word) for text in strings(value) for word in AFTER_LATCH_FORBIDDEN if word in text})


def program(*stages):
    return dict(type="BackendPrimitiveAction", primitive="robot_stages", args=dict(stages=list(stages)), timeout_s=60)


def wait(steps):
    return {"kind": "wait", "steps": steps}


class CompliantCase(WorkerCase):
    def run(self, result=None):
        with mock.patch.object(termination, "pinned_horizons", lambda: {"OpenDrawer": 6}), \
                mock.patch.object(worker.RoboCasaAdapter, "horizon_registry", staticmethod(lambda task: 6)):
            return super().run(result)

    def new_kitchen(self, **client):
        return FixtureKitchen(dict(V1_INPUTS, size=SIZE), **client)

    def execute(self, adapter, *stages):
        progress = []
        receipt = adapter.execute(program(*stages), progress.append, threading.Event())
        return receipt, progress


class StepGateTests(CompliantCase):
    def test_every_step_checks_success_exactly_once_after_each_step_and_nowhere_else(self):
        kitchen = self.new_kitchen()
        adapter = self.adapter(kitchen, success_check="every_step")
        for steps, total in ((5, 5), (3, 8)):
            receipt, _ = self.execute(adapter, wait(steps))
            self.assertEqual((receipt["status"], receipt["executed_native_steps"]), ("completed", steps))
            self.assertEqual((kitchen.env.steps, kitchen.native_success_checks), (total, total))
        # While running the terminal has no success or reason key.
        self.assertEqual(receipt["episode_terminal"], {"ended": False, "native_action_count": 8, "native_step_limit": None})
        adapter.observe(), adapter.terminal(), adapter.capabilities(), adapter.observer_snapshot()
        adapter.query("preview_stages", {"stages": [wait(2)]})
        evaluation = adapter.evaluate()
        self.assertEqual((kitchen.native_success_checks, kitchen.env.success_reads, kitchen.env.progress_reads), (8, 0, 0))
        self.assertEqual({key: evaluation[key] for key in ("task_success", "first_success_step", "success_semantics")},
                         {"task_success": False, "first_success_step": None, "success_semantics": "first_success_latch"})
        # The budget label names no episode-end rule: no native step limit (the v1 label is the parity worker's).
        self.assertEqual(adapter.capabilities()["action_budget"], {"native_step_limit": None, "source": "unbounded"})
        self.assertEqual(self.adapter(self.new_kitchen()).capabilities()["action_budget"],
                         {"native_step_limit": None, "source": "robocasa_ignore_done"})

    def test_the_first_success_ends_the_episode_right_after_its_step(self):
        kitchen = self.new_kitchen(success_after_steps=4)
        adapter = self.adapter(kitchen, success_check="every_step")
        receipt, progress = self.execute(adapter, wait(3), wait(3), wait(2))
        ended = {"ended": True, "reason": "native_success", "success": True, "first_success_step": 4,
                 "native_action_count": 4, "native_step_limit": None}
        self.assertEqual((kitchen.env.steps, kitchen.native_success_checks), (4, 4))       # no step after the success
        self.assertEqual((receipt["status"], receipt["stop_confirmed"], receipt["executed_native_steps"]),
                         ("stopped", True, 4))
        self.assertEqual(receipt["primitive_result"]["stages"], [{"index": 0, "kind": "wait", "ok": True},
                                                                 {"index": 1, "kind": "wait", "ok": False,
                                                                  "reason": "episode_over"}])
        self.assertEqual(receipt["primitive_result"]["completed_stages"], 1)            # the third stage never ran
        self.assertEqual(receipt["episode_terminal"], ended)
        self.assertIsNone(receipt["terminal_observation"])                              # nothing renders after it
        # The ended terminal was published on the progress channel at the latch, before the receipt.
        self.assertEqual(progress, [{"phase": "started", "executed_steps": 0}, {"episode_terminal": ended}])
        verdict = json.loads((self.root / "worker" / termination.VERDICT_FILE).read_text())
        self.assertEqual({key: verdict[key] for key in ended}, ended)
        self.assertEqual((verdict["success_check"], verdict["horizon"]), ("every_step", "none"))
        # Every later step is refused before stepping; nothing renders and nothing reads success again.
        rendered = len(kitchen.env.rendered)
        refused, refused_progress = self.execute(adapter, wait(2))
        self.assertEqual((refused["status"], refused["reason"], refused["executed_native_steps"],
                          refused["terminal_observation"], refused_progress),
                         ("rejected", "native_episode_over", 0, None, []))
        with self.assertRaisesRegex(ValueError, "^native_episode_over$"):
            adapter.observe()
        with self.assertRaisesRegex(ValueError, "^native_episode_over$"):       # queries are refused like it
            adapter.query("preview_stages", {"stages": [wait(1)]})
        with self.assertRaises(termination.NativeEpisodeOver):
            adapter.env.step(None)
        evaluation = adapter.evaluate()
        self.assertEqual((evaluation["task_success"], evaluation["first_success_step"], evaluation["episode_terminal"]),
                         (True, 4, ended))
        self.assertEqual((kitchen.env.steps, kitchen.native_success_checks, kitchen.env.success_reads,
                          len(kitchen.env.rendered)), (4, 4, 0, rendered))
        self.assertEqual(adapter.observer_snapshot()["first_success_step"], 4)

    def test_under_instruction_only_nothing_after_the_latch_names_the_episode_end(self):
        # The receipt of the program the latch stopped, the refused action, and the refused observation and query:
        # under the compliant condition's identity setting none of them names the episode end or the success.
        kitchen = self.new_kitchen(success_after_steps=4)
        adapter = self.adapter(kitchen, **COMPLIANT)
        receipt, progress = self.execute(adapter, wait(3), wait(3), wait(2))
        ended = {"ended": True, "reason": "native_success", "success": True, "first_success_step": 4,
                 "native_action_count": 4, "native_step_limit": None}
        self.assertEqual((receipt["status"], receipt["reason"], receipt["executed_native_steps"]),
                         ("stopped", "stage_1_not_achieved", 4))
        self.assertEqual(receipt["primitive_result"]["stages"], [{"index": 0, "kind": "wait", "ok": True},
                                                                 {"index": 1, "kind": "wait", "ok": False,
                                                                  "reason": "stopped"}])
        self.assertEqual((receipt.pop("episode_terminal"), progress[-1]), (ended, {"episode_terminal": ended}))
        refused, _ = self.execute(adapter, wait(1))
        self.assertEqual((refused["status"], refused["reason"], refused["executed_native_steps"]),
                         ("rejected", termination.NEUTRAL_REFUSAL, 0))
        self.assertEqual(refused.pop("episode_terminal"), ended)            # the host processes it, never the actor
        errors = []
        for call in (adapter.observe, lambda: adapter.query("preview_stages", {"stages": [wait(1)]}),
                     lambda: adapter.query("back_project_batch", {"pixels": [[1, 1]]})):
            with self.assertRaises(ValueError) as raised:
                call()
            errors.append(str(raised.exception))
        self.assertEqual(errors, [termination.NEUTRAL_REFUSAL] * 3)
        self.assertEqual(actor_visible_leaks([receipt, refused, errors]), [])
        self.assertEqual(kitchen.env.steps, 4)

    def test_no_record_or_render_after_the_verdict(self):
        kitchen = self.new_kitchen(success_after_steps=2)
        adapter = self.adapter(kitchen, **COMPLIANT)
        frames, rendered = len(kitchen.frames), len(kitchen.env.rendered)
        self.assertEqual(frames, 3)                                                    # the initial record
        receipt, _ = self.execute(adapter, wait(5))
        self.assertEqual(receipt["episode_terminal"]["reason"], "native_success")
        self.assertEqual((len(kitchen.frames), len(kitchen.env.rendered)), (frames, rendered))
        self.assertEqual(adapter.observation_record.latest_step, 0)

    def test_action_end_keeps_the_v1_reads(self):
        kitchen = self.new_kitchen(success_after_steps=2)
        adapter = self.adapter(kitchen)
        receipt, progress = self.execute(adapter, wait(3))
        self.assertEqual(receipt["episode_terminal"], {"ended": True, "success": True, "reason": "native_success",
                                                       "native_action_count": 3, "native_step_limit": None})
        self.assertEqual((kitchen.native_success_checks, kitchen.env.success_reads), (0, 1))    # once, at the receipt
        self.assertEqual(progress, [{"phase": "started", "executed_steps": 0}])
        self.assertFalse((self.root / "worker" / termination.VERDICT_FILE).exists())
        self.assertNotIn("first_success_step", adapter.observer_snapshot())


class HorizonTests(CompliantCase):
    def test_the_official_horizon_ends_the_episode_after_exactly_h_steps(self):
        kitchen = self.new_kitchen()
        adapter = self.adapter(kitchen, success_check="every_step", horizon="official")
        self.assertEqual(adapter.capabilities()["action_budget"], {"native_step_limit": 6,
                                                                   "source": "robocasa_dataset_registry_horizon"})
        receipt, _ = self.execute(adapter, wait(4))
        self.assertEqual(receipt["episode_terminal"], {"ended": False, "native_action_count": 4, "native_step_limit": 6})
        receipt, progress = self.execute(adapter, wait(5))
        ended = {"ended": True, "reason": "native_step_limit", "success": False, "first_success_step": None,
                 "native_action_count": 6, "native_step_limit": 6}
        self.assertEqual((kitchen.env.steps, kitchen.native_success_checks, receipt["executed_native_steps"]), (6, 6, 2))
        self.assertEqual((receipt["status"], receipt["episode_terminal"], progress[-1]),
                         ("stopped", ended, {"episode_terminal": ended}))
        self.assertEqual(receipt["primitive_result"]["stages"][0]["reason"], "episode_over")
        self.assertEqual(adapter.evaluate()["task_success"], False)

    def test_a_success_at_the_last_step_counts(self):
        kitchen = self.new_kitchen(success_after_steps=6)
        adapter = self.adapter(kitchen, success_check="every_step", horizon="official")
        receipt, _ = self.execute(adapter, wait(10))
        self.assertEqual({key: receipt["episode_terminal"][key] for key in ("reason", "success", "first_success_step")},
                         {"reason": "native_success", "success": True, "first_success_step": 6})
        self.assertEqual(kitchen.env.steps, 6)

    def test_the_registry_horizon_must_equal_the_pinned_table_before_anything_starts(self):
        for registry, error in ((lambda task: 700, "robocasa_horizon_mismatch:OpenDrawer: registry 700, pinned 6"),
                                (lambda task: True, "robocasa_horizon_mismatch"),
                                (lambda task: (_ for _ in ()).throw(ValueError()), "robocasa_horizon_unknown_task:OpenDrawer")):
            with self.subTest(error=error), \
                    mock.patch.object(worker.RoboCasaAdapter, "horizon_registry", staticmethod(registry)), \
                    self.assertRaisesRegex(ValueError, error):
                self.adapter(self.new_kitchen(), success_check="every_step", horizon="official")
        with self.assertRaisesRegex(ValueError, "robocasa_official_horizon_requires_every_step_success_check"):
            self.adapter(self.new_kitchen(), horizon="official")

    def test_a_real_worker_resolves_the_horizon_after_pinning_the_render_device_and_before_the_kitchen(self):
        from auriga.robot.backends.robocasa import environment
        calls = []

        class Stop(Exception):
            pass

        def open_kitchen(*args):
            calls.append("open_kitchen")
            raise Stop
        with mock.patch.object(environment, "configure_render_device", lambda gpu: calls.append("pin_device")), \
                mock.patch.object(environment, "install_render_guard", lambda: calls.append("render_guard") or {}), \
                mock.patch.object(environment.RPentKitchen, "open", staticmethod(open_kitchen)), \
                mock.patch.object(worker.RoboCasaAdapter, "horizon_registry",
                                  staticmethod(lambda task: calls.append("registry") or 6)), \
                mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(Stop):
            worker.RoboCasaAdapter(arguments(self.root / "worker", success_check="every_step", horizon="official"))
        self.assertEqual(calls, ["pin_device", "render_guard", "registry", "open_kitchen"])

    def test_the_pinned_table_is_robocasas_registry(self):
        table = json.loads(termination.PINNED_HORIZONS.read_text())
        horizons = table["horizons"]
        self.assertEqual(len(horizons), 317)                                             # 65 atomic + 252 composite
        self.assertTrue(all(type(value) is int and value > 0 for value in horizons.values()))
        for task, horizon in (("OpenDrawer", 750), ("CloseFridge", 900), ("CloseDishwasher", 300),
                              ("OpenCabinet", 1050), ("CoffeeSetupMug", 600)):
            self.assertEqual(horizons[task], horizon)
        self.assertEqual(table["unit"], "env.step calls (control steps at 20 Hz)")


class OfficialCameraTests(CompliantCase):
    def test_observations_render_the_official_cameras_by_their_robosuite_names(self):
        kitchen = self.new_kitchen()
        adapter = self.adapter(kitchen, cameras="official_v1")
        observation = adapter.observe()
        self.assertEqual([camera["camera_id"] for camera in observation["cameras"]], list(OFFICIAL))
        self.assertEqual(kitchen.env.rendered, list(OFFICIAL_NATIVE))
        self.assertEqual(get_robocasa_robot().camera_table(camera_set="official_v1"),
                         tuple(zip(OFFICIAL, OFFICIAL_NATIVE)))
        self.assertEqual(get_robocasa_robot().camera_ids(), ("agentview", "wrist"))      # the v1 set is unchanged

    def test_world_maps_lifts_and_the_object_table_use_the_same_table_and_never_navview(self):
        kitchen = self.new_kitchen()
        adapter = self.adapter(kitchen, cameras="official_v1", state_record="observation_v1", object_table=True)
        self.assertEqual(kitchen.frames, list(OFFICIAL_NATIVE))                          # the initial record
        self.assertEqual(adapter.capabilities()["object_table"], {
            "available": True, "source": "sam31_text_masks+rendered_depth_world_map", "cameras": list(OFFICIAL),
            "pixel_order": "[row, col], row 0 = top of the published image", "map_window_steps": 25})
        self.assertEqual(sorted(adapter._maps[0]["cam_pos"]), sorted(OFFICIAL))
        for name, args in (("back_project_batch", {"pixels": [[1, 2]]}), ("query_world_map", {}),
                           ("lift_masks", dict(sim_step=0, ring_px=2, self_exclusion_m=0.03, masks=[]))):
            for camera in OFFICIAL:
                adapter.query(name, dict(args, camera=camera))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "^invalid_camera:navview$"):
                adapter.query(name, dict(args, camera="navview"))
        with self.assertRaisesRegex(ValueError, "robocasa_navview_camera_requires_rpent_v1_cameras"):
            self.adapter(self.new_kitchen(), cameras="official_v1", legacy_navview_camera=True)
        with self.assertRaisesRegex(ValueError, "require_rpent_v1_cameras"):
            self.adapter(self.new_kitchen(), cameras="official_v1", legacy_world_maps=True)


class ObservationRecordTests(CompliantCase):
    def adapter(self, kitchen=None, **switches):
        return super().adapter(kitchen or self.new_kitchen(), **dict(dict(success_check="every_step", cameras="official_v1",
                                                                          state_record="observation_v1"), **switches))

    def records(self):
        return [json.loads(line) for line in (self.root / "worker/observation-record/records.jsonl").read_text().splitlines()]

    def test_each_record_holds_proprioception_the_command_and_result_and_the_camera_maps_only(self):
        adapter = self.adapter()
        self.execute(adapter, wait(2))
        records = self.records()
        self.assertEqual([(record["step_idx"], record["sim_step"]) for record in records], [(0, 0), (1, 2)])
        self.assertEqual(set(records[1]), {"step_idx", "sim_step", "state", "command", "result", "cameras", "recorded_at"})
        self.assertEqual(tuple(records[1]["state"]), STATE_KEYS)
        self.assertEqual(records[1]["command"], {"action": "robot_stages", "stages": [wait(2)]})
        self.assertEqual(records[1]["cameras"], dict(zip(OFFICIAL, OFFICIAL_NATIVE)))
        text = (self.root / "worker/observation-record/records.jsonl").read_text()
        for word in EVALUATOR_WORDS:
            self.assertNotIn(word, text)
        directory = self.root / "worker/observation-record/0001"
        self.assertEqual(sorted(path.name for path in directory.iterdir()),
                         sorted(f"{camera}{suffix}" for camera in OFFICIAL
                                for suffix in (".png", "_depth.npz", "_world.npz", "_metadata.json")))
        metadata = json.loads((directory / "agentview_right_metadata.json").read_text())
        self.assertEqual(metadata, dict(camera_parameters("robot0_agentview_right", SIZE, SIZE), camera_id="agentview_right"))
        # No RPent record, success read or task-progress read was made.
        self.assertEqual((self.kitchen_of(adapter).records, self.kitchen_of(adapter).env.success_reads,
                          self.kitchen_of(adapter).env.progress_reads), ([], 0, 0))

    @staticmethod
    def kitchen_of(adapter):
        return adapter.kitchen

    def test_world_maps_follow_the_rendered_depth_intrinsics_and_pose(self):
        adapter = self.adapter()
        for camera, native in zip(OFFICIAL, OFFICIAL_NATIVE):
            world = adapter.observation_record.world(camera, 0)
            rows, cols = np.mgrid[0:SIZE, 0:SIZE]
            depth = CAMERA_HEIGHT_M - TABLE_Z_M
            expected = np.stack([CAMERA_X_M[native] - (rows - SIZE / 2) * depth / SIZE,
                                 -(cols - SIZE / 2) * depth / SIZE, np.full((SIZE, SIZE), TABLE_Z_M)], axis=-1)
            with self.subTest(camera=camera):
                self.assertEqual(world.dtype, np.float32)
                np.testing.assert_allclose(world, expected, atol=1e-6)

    def test_world_map_queries_answer_with_the_rpent_reply_shapes(self):
        adapter = self.adapter()
        out = adapter.query("back_project_batch", {"pixels": [[8, 8], [40, 0], [1], [0, 0]], "camera": "agentview_right"})
        self.assertEqual(out["results"][0], {"pixel": [8, 8], "world_xyz": [0.55, 0.0, 0.9], "valid": True, "error": None})
        self.assertEqual(out["results"][1], {"pixel": [40, 0], "world_xyz": None, "valid": False,
                                             "error": "pixel (40,0) out of bounds (16x16)"})
        self.assertEqual(out["results"][2]["error"], "pixel must be [row, col]")
        self.assertEqual(out["summary"], {"valid_count": 2, "total_count": 4, "median_xyz": [0.7, 0.15, 0.9]})
        self.assertEqual((out["step"], out["camera"], out["resolution"]), (0, "agentview_right", "low"))
        self.assertEqual(adapter.query("back_project_batch", {"pixels": [[8, 8]], "resolution": "high"}),
                         {"error": "agentview has no high-resolution world map"})
        self.assertEqual(adapter.query("back_project_batch", {"pixels": [[8, 8]], "step": 7}),
                         {"error": "agentview low-resolution world map not recorded for step 7"})
        clusters = adapter.query("query_world_map", {"z_min": 0.85, "z_max": 0.95, "min_cluster_size": 1})
        self.assertEqual(clusters["summary"], {"total_clusters": 20, "total_pixels_matched": SIZE * SIZE})
        self.assertTrue(all(cluster["center_xyz"][2] == 0.9 for cluster in clusters["clusters"]))
        self.assertEqual(adapter.query("query_world_map", {"z_min": 1.0}),
                         {"clusters": [], "summary": {"total_clusters": 0, "total_pixels_matched": 0}})
        for name, args, error in (("back_project_batch", {"pixels": []}, "invalid_world_map_argument:pixels"),
                                  ("back_project_batch", {"pixels": [[0, 0]], "step": "0"}, "invalid_world_map_argument:step"),
                                  ("back_project_batch", {"pixels": [[0, 0]], "depth": 1}, "unexpected_world_map_arguments:depth"),
                                  ("query_world_map", {"x_range": [0]}, "invalid_world_map_argument:x_range"),
                                  ("query_world_map", {"min_cluster_size": 0}, "invalid_world_map_argument:min_cluster_size")):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, error):
                adapter.query(name, args)

    def test_target_px_and_lifts_resolve_on_the_record(self):
        adapter = self.adapter(object_table=True)
        stage, = adapter._resolve_pixel_targets([{"kind": "move", "target_px": {"camera": "wrist", "pixels": [[8, 8]],
                                                                              "offset_m": [0, 0, 0.05]}}])
        self.assertEqual(stage, {"kind": "move", "position_m": [0.6, 0.0, 0.95], "resolved_from_pixels": True})
        mask = np.zeros((SIZE, SIZE), bool)
        mask[2:6, 3:9] = True
        out = adapter.query("lift_masks", dict(camera="agentview", sim_step=0, ring_px=2, self_exclusion_m=0.03,
                                               masks=[encode_mask(mask)]))
        self.assertEqual((out["status"], out["map_sim_step"], out["map_shape"], out["far_range_m"]), ("ok", 0, [16, 16], 9.9))
        self.assertEqual((out["masks"][0]["status"], out["masks"][0]["n_points"]), ("measured", 24))
        self.assertAlmostEqual(out["masks"][0]["top_z"], TABLE_Z_M, places=4)

    def test_depth_and_world_maps_are_kept_for_the_window_only(self):
        adapter = self.adapter(object_table=True)
        adapter.observation_record.keep = 2
        for _ in range(3):
            self.execute(adapter, wait(1))
        record = adapter.observation_record
        self.assertEqual([record.world("agentview", step) is None for step in range(4)], [True, True, False, False])
        self.assertTrue((self.root / "worker/observation-record/0000/agentview.png").is_file())   # images and index stay
        self.assertEqual(len(self.records()), 4)
        self.assertEqual(sorted(adapter._maps), [2, 3])
        out = adapter.query("lift_masks", dict(camera="agentview", sim_step=1, ring_px=2, self_exclusion_m=0.03, masks=[]))
        self.assertEqual(out["reason"], "world_map_not_recorded_for_observation_step")
        self.assertEqual(adapter.capabilities()["object_table"]["map_window_steps"], 2)


class EpisodeIdentityTests(CompliantCase):
    def test_the_actor_learns_the_episode_only_from_its_instruction(self):
        adapter = self.adapter(self.new_kitchen(), episode_identity="instruction_only")
        capabilities = adapter.capabilities()
        for name in ("task", "split", "seed", "native_evaluator"):
            self.assertNotIn(name, capabilities)
        self.assertNotIn("OpenDrawer", json.dumps({key: value for key, value in capabilities.items() if key != "versions"}))
        self.assertEqual(adapter.observe()["instruction"], V1_INPUTS["task_language"])
        with self.assertRaisesRegex(ValueError, "robocasa_instruction_only_identity_excludes_legacy_worker_contract"):
            self.adapter(self.new_kitchen(), episode_identity="instruction_only", legacy_worker_contract=True)

    def failing(self, attribute, error, **switches):
        kitchen = self.new_kitchen()
        owner = kitchen.env if attribute in ("step", "render_camera") else kitchen

        def raise_error(*args, **kwargs):
            raise error
        setattr(owner, attribute, raise_error)
        return self.adapter(kitchen, **switches)

    def test_simulator_and_worker_exception_text_never_reaches_a_reply(self):
        secret = KeyError("obj_container")
        cases = (("step", secret, dict(), lambda adapter: self.execute(adapter, wait(2)),
                  "robot_native_error:native_step: "),
                 ("check_success", AttributeError("'OpenDrawer' object has no attribute 'drawer'"),
                  dict(success_check="every_step"), lambda adapter: self.execute(adapter, wait(2)),
                  "robot_native_error:success_check: "),
                 ("render_camera", secret, dict(), lambda adapter: adapter.observe(), "robot_native_error:render: "))
        for attribute, error, switches, call, code in cases:
            with self.subTest(attribute=attribute):
                adapter = self.failing(attribute, error, episode_identity="instruction_only", **switches)
                with mock.patch("sys.stderr", new_callable=io.StringIO) as log, \
                        self.assertRaises(worker.RobotWorkerError) as raised:
                    call(adapter)
                self.assertTrue(str(raised.exception).startswith(code), str(raised.exception))
                for leaked in ("obj_container", "OpenDrawer", "drawer"):
                    self.assertNotIn(leaked, str(raised.exception))
                self.assertIn(str(error).strip("'\""), log.getvalue())                  # the detail stays in the log
        # An exception of the worker's own code fails the same way, naming only the operation.
        adapter = self.adapter(self.new_kitchen(), episode_identity="instruction_only")
        adapter.stages.preview = mock.Mock(side_effect=KeyError("obj_container"))
        with mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(worker.RobotWorkerError) as raised:
            adapter.query("preview_stages", {"stages": [wait(1)]})
        self.assertTrue(str(raised.exception).startswith("robot_worker_error:query: "))
        self.assertNotIn("obj_container", str(raised.exception))

    def test_a_value_error_outside_the_request_codes_never_reaches_a_reply(self):
        # numpy, motion, preview, lift and state-read code raise ValueErrors too: under instruction_only only the
        # worker's request codes keep their text, in an error, a receipt reason or a stage reason.
        from auriga.robot.backends.robocasa import object_lift
        secret = "operands could not be broadcast for obj_container_body"
        mask = np.zeros((SIZE, SIZE), bool)
        mask[2:6, 3:9] = True
        lift = dict(camera="agentview", sim_step=0, ring_px=2, self_exclusion_m=0.03, masks=[encode_mask(mask)])
        target = {"kind": "move", "target_px": {"camera": "wrist", "pixels": [[8, 8]]}}
        cases = (("stage", lambda adapter: setattr(adapter.motion, "hold", mock.Mock(side_effect=ValueError(secret))),
                  lambda adapter: self.execute(adapter, wait(1))[0]["primitive_result"]["stages"][0]["reason"],
                  "invalid_stage_argument:robot_worker_error:execute"),
                 ("target_px", lambda adapter: setattr(adapter, "_world_map_query",
                                                       mock.Mock(side_effect=ValueError(secret))),
                  lambda adapter: self.execute(adapter, target)[0]["reason"],
                  "invalid_stage_program:robot_worker_error:execute"),
                 ("preview", lambda adapter: setattr(adapter.stages, "preview", mock.Mock(side_effect=ValueError(secret))),
                  lambda adapter: adapter.query("preview_stages", {"stages": [wait(1)]}), "robot_worker_error:query: "),
                 ("lift", lambda adapter: self.enterContext(mock.patch.object(object_lift, "lift_mask",
                                                                             side_effect=ValueError(secret))),
                  lambda adapter: adapter.query("lift_masks", lift), "robot_worker_error:query: "),
                 ("state", lambda adapter: setattr(adapter.motion, "torso_height", mock.Mock(side_effect=ValueError(secret))),
                  lambda adapter: adapter.observe(), "robot_worker_error:observe: "))
        for name, inject, call, code in cases:
            with self.subTest(site=name):
                adapter = self.adapter(self.new_kitchen(), object_table=True, **COMPLIANT)
                inject(adapter)
                with mock.patch("sys.stderr", new_callable=io.StringIO) as log:
                    try:
                        text = call(adapter)
                    except worker.RobotWorkerError as error:
                        text = str(error)
                self.assertTrue(text.startswith(code), text)
                self.assertNotIn("obj_container", text)
                self.assertIn(secret, log.getvalue())                                # the detail stays in the log
        # Outside instruction_only the text is the v1 reply, unchanged.
        adapter = self.adapter(self.new_kitchen())
        adapter.stages.preview = mock.Mock(side_effect=ValueError(secret))
        with self.assertRaisesRegex(ValueError, "^" + secret + "$"):
            adapter.query("preview_stages", {"stages": [wait(1)]})
        adapter.motion.hold = mock.Mock(side_effect=ValueError(secret))
        self.assertEqual(self.execute(adapter, wait(1))[0]["primitive_result"]["stages"][0]["reason"],
                         "invalid_stage_argument:" + secret)

    def test_every_value_error_the_worker_raises_is_a_request_code_or_never_reaches_an_actor(self):
        # The declared request codes (worker.REQUEST_CODE) cover every ValueError text the worker modules raise for a
        # request; the rest are refusals before any actor exists (configuration, bootstrap) or internal errors, which
        # instruction_only replaces with a neutral code.
        import ast
        from pathlib import Path
        not_request = {"robocasa_observation_profile_unsupported:", "invalid_robocasa_worker_setting:",
                       "robocasa_object_table_requires_legacy_world_maps_or_state_record_observation_v1",
                       "robocasa_legacy_world_maps_excludes_state_record",
                       "robocasa_legacy_navview_camera_and_world_maps_require_rpent_v1_cameras",
                       "robocasa_every_step_success_check_excludes_legacy_task_queries_and_world_maps",
                       "robocasa_official_horizon_requires_every_step_success_check",
                       "robocasa_instruction_only_identity_excludes_legacy_worker_contract",
                       "robocasa_horizon_unknown_task:", "robocasa_horizon_mismatch:", "unsupported_robocasa_split:",
                       "robocasa_navview_camera_requires_rpent_v1_cameras", "unsupported_robocasa_camera_set:",
                       "unsupported_robocasa_robot:", "invalid_quality_window_px:", "clearance_geom_missing:",
                       "not_a_macro",
                       # The official sequential trial protocol: refusals before the kitchen is built (worker settings,
                       # stack, predecessor snapshot), its construction and its observer-only operation.
                       "robocasa_trial_arguments_require_official_sequential",
                       "robocasa_official_sequential_requires_every_step_success_check_and_official_horizon",
                       "robocasa_official_sequential_excludes_legacy_reads",
                       "robocasa_official_sequential_requires_official_v1_cameras",
                       "robocasa_official_sequential_requires_trial_index:", "robocasa_trial_0_takes_no_predecessor_snapshot",
                       "robocasa_trial_snapshot_missing:", "robocasa_official_sequential_refuses_RLDX_RESET_SEED",
                       "robocasa_official_sequential_requires_PYTHONHASHSEED_0", "robocasa_trial_finish_requires_official_sequential",
                       "robocasa_trial_rng_unsupported:", "robocasa_trial_snapshot_invalid:",
                       "robocasa_trial_snapshot_digest_mismatch", "robocasa_trial_snapshot_mismatch:",
                       "robocasa_trial_snapshot_stack_mismatch:", "robocasa_official_stack_mismatch:",
                       "robocasa_official_construction_unexpected:", "robocasa_trial_restore_after_reset",
                       "robocasa_official_kitchen_has_no_legacy_world_maps", "robocasa_action_dimension:"}

        def text(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                return node.value
            if isinstance(node, ast.JoinedStr):
                return "".join(part.value if isinstance(part, ast.Constant) else "0" for part in node.values)
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                return (text(node.left) or "0") + (text(node.right) or "0")
            return None
        checked = 0
        package = Path(worker.__file__).parent
        for path in sorted(package.glob("*.py")):
            if path.name == "backend.py":                                      # the host side: no worker reply
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                if not (isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
                        and getattr(node.exc.func, "id", None) == "ValueError" and node.exc.args):
                    continue
                value = text(node.exc.args[0])
                if value is None:                                             # the refusal property, checked below
                    self.assertEqual(ast.unparse(node.exc.args[0]), "self.refusal", f"{path.name}:{node.lineno}")
                    continue
                checked += 1
                declared = worker.REQUEST_CODE.fullmatch(value) is not None
                internal = any(value == code or (code.endswith(":") and value.startswith(code)) for code in not_request)
                self.assertTrue(declared != internal, f"{path.name}:{node.lineno}: {value!r}")
        self.assertGreater(checked, 90)
        for code in (termination.EPISODE_OVER_REFUSAL, termination.NEUTRAL_REFUSAL):
            self.assertTrue(worker.request_code(ValueError(code)))
        # Only a plain ValueError with a declared code keeps its text: never a subclass or another type.
        self.assertFalse(worker.request_code(type("LinAlgError", (ValueError,), {})("invalid_camera:agentview")))
        self.assertFalse(worker.request_code(KeyError("invalid_camera:agentview")))
        self.assertFalse(worker.request_code(ValueError("invalid literal for int() with base 10: 'x'")))

    def test_request_errors_and_declared_native_failures_keep_their_text(self):
        adapter = self.adapter(self.new_kitchen(), episode_identity="instruction_only")
        with self.assertRaisesRegex(ValueError, "^backend_query_unavailable:other$"):
            adapter.query("other")
        corrupted = RuntimeError("robot_render_corrupted: unwritten read after context rebuild (x)")
        OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
        for error in (corrupted, OutOfMemoryError("CUDA out of memory")):
            with self.subTest(error=type(error).__name__):
                adapter = self.failing("render_camera", error, episode_identity="instruction_only")
                with self.assertRaises(type(error)) as raised:
                    adapter.observe()
                self.assertIs(raised.exception, error)

    def test_the_full_identity_keeps_the_v1_exception_text(self):
        adapter = self.failing("step", KeyError("obj_container"))
        with self.assertRaisesRegex(KeyError, "obj_container"):
            self.execute(adapter, wait(2))


class VerdictAndRecordHelperTests(CompliantCase):
    def test_the_host_reads_only_an_ended_verdict(self):
        from test_robocasa_backend import robocasa_config
        from auriga.robot.backends.factory import create_backend
        backend = create_backend(config=robocasa_config(self.root), run_dir=self.root / "worker")
        self.assertIsNone(backend.native_verdict())
        path = self.root / "worker" / termination.VERDICT_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        for text in ("{", "[]", '{"ended": false}'):
            path.write_text(text)
            self.assertIsNone(backend.native_verdict())
        path.write_text('{"ended": true, "reason": "native_success", "success": true, "horizon": "none"}')
        record = {"ended": True, "reason": "native_success", "success": True, "horizon": "none"}
        self.assertEqual(backend.native_verdict(), record)
        self.assertEqual(backend.recorded_terminal(), {"ended": True, "reason": "native_success", "success": True})
        # Without a backend instance (the evaluation queue): the backend class's declared reader.
        from auriga.robot.backends.factory import recorded_native_verdict
        self.assertEqual((recorded_native_verdict(path.parent), recorded_native_verdict(path.parent, "robocasa")),
                         (record, record))
        self.assertIsNone(recorded_native_verdict(path.parent, "robodojo"))       # RoboDojo declares no record
        self.assertIsNone(recorded_native_verdict(self.root / "elsewhere"))

    def test_non_finite_proprioception_is_recorded_as_null(self):
        from auriga.robot.backends.robocasa.observation_record import proprioception
        raw = dict(V1_INPUTS["raw_obs"], robot0_eef_pos=[0.1, float("nan"), float("inf")], object_pos=[1.0, 2.0, 3.0])
        state = proprioception(raw)
        self.assertEqual(tuple(state), STATE_KEYS)                                  # robot keys only, never objects
        self.assertEqual(state["robot0_eef_pos"], [0.1, None, None])

    def test_an_escaped_episode_end_is_never_a_reply_text(self):
        adapter = self.adapter(self.new_kitchen(), success_check="every_step", episode_identity="instruction_only")
        adapter.stages.preview = mock.Mock(side_effect=termination.NativeEpisodeOver("native_success"))
        with mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(worker.RobotWorkerError) as raised:
            adapter.query("preview_stages", {"stages": [wait(1)]})
        self.assertNotIn("success", str(raised.exception))


class RecordFailureTests(CompliantCase):
    def test_a_failing_observation_record_is_a_neutral_reply(self):
        kitchen = self.new_kitchen()
        adapter = self.adapter(kitchen, episode_identity="instruction_only", cameras="official_v1",
                               state_record="observation_v1")
        adapter.observation_record.frame = mock.Mock(side_effect=KeyError("obj_container"))
        with mock.patch("sys.stderr", new_callable=io.StringIO) as log, \
                self.assertRaises(worker.RobotWorkerError) as raised:
            self.execute(adapter, wait(1))
        self.assertTrue(str(raised.exception).startswith("robot_native_error:observation_record: "))
        self.assertNotIn("obj_container", str(raised.exception))
        self.assertIn("obj_container", log.getvalue())


class CommandLineTests(CompliantCase):
    def test_the_worker_receives_every_compliant_setting_explicitly(self):
        from test_robocasa_backend import robocasa_config
        from auriga.robot.backends.factory import create_backend
        for robocasa, expected in ((None, dict(success_check="action_end", horizon="none", cameras="rpent_v1",
                                                   state_record="none", episode_identity="full")),
                                   (dict(COMPLIANT, horizon="official"), dict(COMPLIANT, horizon="official"))):
            with self.subTest(robocasa=robocasa):
                backend = create_backend(config=robocasa_config(self.root, robocasa=robocasa), run_dir=self.root / "w")
                command = backend.command()
                for name, flag in (("success_check", "--success-check"), ("horizon", "--horizon"),
                                   ("cameras", "--cameras"), ("state_record", "--state-record"),
                                   ("episode_identity", "--episode-identity")):
                    self.assertEqual(command[command.index(flag) + 1], expected[name])
                parsed = worker.parse_args(command[command.index("-m") + 2:])
                self.assertEqual({name: getattr(parsed, name) for name in expected}, expected)
        defaults = worker.parse_args(["--task", "OpenDrawer", "--seed", "2", "--run-dir", str(self.root)])
        self.assertEqual((defaults.success_check, defaults.horizon, defaults.cameras, defaults.state_record,
                          defaults.episode_identity), ("action_end", "none", "rpent_v1", "none", "full"))

    def test_worker_settings_refuse_what_they_cannot_honour(self):
        for switches, error in ((dict(success_check="every_step", legacy_task_queries=True), "excludes_legacy_task_queries"),
                                (dict(success_check="every_step", legacy_world_maps=True), "excludes_legacy_task_queries"),
                                (dict(state_record="observation_v1", legacy_world_maps=True),
                                 "robocasa_legacy_world_maps_excludes_state_record"),
                                (dict(object_table=True), "requires_legacy_world_maps_or_state_record_observation_v1"),
                                (dict(cameras="all"), "invalid_robocasa_worker_setting:cameras:all")):
            with self.subTest(switches=switches), self.assertRaisesRegex(ValueError, error):
                worker.RoboCasaAdapter.__new__(worker.RoboCasaAdapter)._configure(arguments(self.root / "w", **switches))


class HarnessProgressChannelTests(unittest.TestCase):
    """The worker subprocess behind the real RobotProcess and Harness: the ended terminal of the per-step check reaches
    the Harness on the progress channel while the program is still running, before its final receipt."""

    python = None

    def run_episode(self):
        robocasa = dict(COMPLIANT, horizon="none")
        worker_process = FixtureWorker(self, python=self.python, robocasa=robocasa,
                                       environment={"AURIGA_ROBOCASA_FIXTURE_SUCCESS_AFTER": "3"})
        harness = worker_process.harness()
        self.assertNotIn("task", harness.capabilities)
        self.assertEqual([camera["camera_id"] for camera in harness.latest["cameras"]], list(OFFICIAL))
        self.assertEqual(harness.capabilities["backend_queries"], ["back_project_batch", "query_world_map",
                                                                   "preview_stages"])
        at_end = []
        harness.on_episode_end = lambda: at_end.append(dict(harness.states.get("finish") or {}))
        self.assertIsNone(worker_process.backend.native_verdict())
        receipt = harness.execute(stage_action(harness, "finish", [{"kind": "wait", "steps": 5}]))["receipt"]
        self.assertEqual([state.get("status") for state in at_end], ["running"])          # before the final receipt
        self.assertEqual((receipt["status"], receipt["executed_native_steps"], receipt["result_observation_id"]),
                         ("stopped", 3, None))
        self.assertNotIn("episode_terminal", receipt)
        self.assertEqual(harness.episode_terminal, {"ended": True, "reason": "native_success", "success": True,
                                                    "first_success_step": 3, "native_action_count": 3,
                                                    "native_step_limit": None})
        self.assertTrue(harness.episode_done.is_set())
        self.assertEqual(worker_process.backend.evaluate()["task_success"], True)
        self.assertTrue(worker_process.backend.close()["native_close_acknowledged"])
        # The verdict record outlives the worker: the host reads it from the worker's run directory.
        verdict = worker_process.backend.native_verdict()
        self.assertEqual({key: verdict[key] for key in harness.episode_terminal}, harness.episode_terminal)
        self.assertEqual((verdict["success_check"], verdict["horizon"]), ("every_step", "none"))

    def test_the_ended_terminal_reaches_the_harness_before_the_final_receipt(self):
        self.run_episode()


# The fixture worker whose stage programs never see the host's cancellation: a program keeps stepping after the
# host's reply deadline expired (the host sent its cancel and stopped waiting), so the success latch follows the
# deadline, the race in which the cancel arrives after the latch.
IGNORE_CANCEL_LAUNCH = '''import sys, threading
sys.path.insert(0, {tests!r})
import robocasa_fixture
from auriga.robot.backends.robocasa import motion, worker
motion.robot_snapshot = robocasa_fixture.robot_snapshot


def adapter(arguments):
    value = robocasa_fixture.fixture_adapter(arguments)
    execute = value.execute
    value.execute = lambda action, progress, cancel: execute(action, progress, threading.Event())
    return value


worker.serve(adapter, worker.parse_args(sys.argv[1:]))
'''.format(tests=str(TESTS))


class LateCancelWorker(FixtureWorker):
    def launch(self, command, **kwargs):
        index = command.index("-m")
        self.command = command
        kwargs["env"] = dict(kwargs["env"], **self.extra)
        return self.popen(command[:index] + ["-c", IGNORE_CANCEL_LAUNCH] + command[index + 2:], **kwargs)


class LostTerminalTests(unittest.TestCase):
    """A success latched after the host's reply deadline: the ended terminal's progress message and the final receipt
    answer a request the host no longer waits for and are dropped, so the Harness only holds an unknown receipt. The
    next request the worker refuses carries the terminal from the verdict record (the relay closes and the verdict is
    recorded, and nothing the actor receives names the episode end); without one, scoring and the queue's retry
    decision read the record. The worker subprocess is the real fixture worker behind the real RobotBackend and
    Harness; only its programs ignore the cancellation."""

    PROFILE = "policy_observations_v2"
    ENDED = {"ended": True, "reason": "native_success", "success": True, "first_success_step": 6,
             "native_action_count": 6, "native_step_limit": None}

    def episode(self):
        from test_harness import ClosingProxy
        worker_process = LateCancelWorker(self, robocasa=dict(COMPLIANT, horizon="none"), environment={
            "AURIGA_ROBOCASA_FIXTURE_SUCCESS_AFTER": "6", "AURIGA_ROBOCASA_FIXTURE_STEP_DELAY_S": "0.1"})
        harness = worker_process.harness()
        harness.compliance = self.PROFILE
        proxy = harness.model_proxy = ClosingProxy(harness)
        # The 20-step program latches at its 6th step (0.6 s); the host stops waiting after 0.3 s.
        with mock.patch.object(backend_module, "REPLY_GRACE_S", 0):
            receipt = harness.execute(stage_action(harness, "late-latch", [{"kind": "wait", "steps": 20}],
                                                   timeout_s=0.3))["receipt"]
        self.assertEqual((receipt["status"], receipt["reason"]),
                         ("unknown", "robot status unknown: worker response deadline; do not replay action"))
        self.assertFalse(harness.accepting)
        return worker_process, harness, proxy, receipt

    def test_the_next_refused_request_carries_the_lost_terminal(self):
        from auriga.core.tool_errors import error_payload
        worker_process, harness, proxy, receipt = self.episode()
        self.assertIsNone(harness.episode_terminal)
        with self.assertRaises(NativeEpisodeEnded) as raised:
            harness.invoke("robot_observe", {}, dict(tool_call_id="after-deadline"), role="actor")
        self.assertEqual(str(raised.exception), "ValueError: " + termination.NEUTRAL_REFUSAL)
        self.assertEqual((harness.episode_terminal, worker_process.store.read_state("runtime", "native_episode")),
                         (self.ENDED, self.ENDED))
        self.assertTrue(harness.episode_done.is_set())
        self.assertEqual(proxy.closes, [("native_episode_ended", False)])     # closed before the episode end was set
        self.assertEqual(worker_process.store.read_state("runtime", "native_verdict"),
                         dict(success=True, reason="native_success", native_action_count=6, score_scale="binary",
                              source="native_terminal", profile=self.PROFILE))
        with self.assertRaises(NativeEpisodeEnded) as query:
            harness.backend_query("preview_stages", {"stages": [{"kind": "wait", "steps": 1}]})
        self.assertEqual(proxy.closes, [("native_episode_ended", False)])     # once
        # What the actor received: the unknown receipt and the two tool errors, none naming the episode end.
        errors = [error_payload(error, tool=tool, arguments={})
                  for error, tool in ((raised.exception, "robot_observe"), (query.exception, "back_project_batch"))]
        self.assertEqual(actor_visible_leaks([receipt, errors]), [])
        self.assertEqual(worker_process.backend.evaluate()["task_success"], True)
        self.assertTrue(worker_process.backend.close()["native_close_acknowledged"])

    def test_without_a_later_request_scoring_and_the_queue_read_the_verdict_record(self):
        from auriga.apps.evaluation.episode import episode_summary
        from auriga.apps.evaluation.retry import oom_evidence
        from auriga.robot.backends.factory import retryable_native_failures
        from auriga.robot.backends.robodojo.robot_process import GPU_OOM_FAILURE
        worker_process, harness, _, _ = self.episode()
        wait_until(lambda: worker_process.backend.native_verdict() is not None)
        self.assertTrue(worker_process.backend.close()["native_close_acknowledged"])
        self.assertIsNone(harness.episode_terminal)
        self.assertIsNone(worker_process.store.read_state("runtime", "native_verdict"))
        session = SimpleNamespace(thread_id="thread", turn_result={"status": "completed"}, model="fixture",
                                  provider="fixture", price_card=None)

        def summary():
            return episode_summary(worker_process.store, harness.identity, session, harness, benchmark=True,
                                   final_status="unknown", started_at=time.monotonic())
        scored = summary()
        self.assertEqual((scored["primary_outcome"], scored["task_success"], scored["normalized_score"],
                          scored["score_basis"]), ("scored_success", True, 1.0, "native_terminal_verdict"))
        self.assertEqual(scored["native_episode"], self.ENDED)
        self.assertEqual(scored["native_verdict"], dict(success=True, reason="native_success", native_action_count=6,
                                                        score_scale="binary", source="worker_verdict_record",
                                                        profile=self.PROFILE))
        harness.compliance = None                                             # outside the profile nothing is read
        self.assertEqual(summary()["primary_outcome"], "unscored_infrastructure")
        # The queue never relaunches a cell whose worker recorded a verdict, even when its summary lacks it.
        failures = retryable_native_failures("robocasa")
        oom = {"infrastructure_error": GPU_OOM_FAILURE, "primary_outcome": "unscored_infrastructure"}
        self.assertIsNone(oom_evidence({"case": {"run_dir": str(worker_process.store.root)}, "summary": oom}, failures))
        with tempfile.TemporaryDirectory() as directory:                     # the same summary without a record
            self.assertIsNotNone(oom_evidence({"case": {"run_dir": directory}, "summary": oom}, failures))


class Python310ProgressChannelTests(HarnessProgressChannelTests):
    """The same episode with the worker under Python 3.10, the RoboCasa interpreter's version."""

    @classmethod
    def setUpClass(cls):
        cls.python, reason = python310()
        if reason:
            raise unittest.SkipTest(reason)


if __name__ == "__main__":
    unittest.main()
