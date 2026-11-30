"""Hosted mode (auriga/apps/robocoliseum_hosted): keepalive control, routing, replies, budget, session lifecycle.

CPU only: no simulator, model, GPU or platform. The lifecycle tests run the real loopback path against
tests/robocoliseum_hosted_fake_episode.py (Auriga's own CoRobot Server/Bridge with a scripted actor).
Render tests that need a Genie 3.6 checkout run only with AURIGA_GENIE36_ROOT.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import contextlib
import io
import json
import os
from pathlib import Path
import random
import stat
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

import msgpack

from auriga.apps.robocoliseum_hosted import replies
from auriga.apps.robocoliseum_hosted.embodiments import EMBODIMENTS, overlay_rc
from auriga.apps.robocoliseum_hosted.agent import check_state_file
from auriga.apps.robocoliseum_hosted.episode import Settings, reply_limit_s, submission_guard
from auriga.apps.robocoliseum_hosted.routing import Route, TaskIndex, classify, refine_by_task, route
from auriga.apps.robocoliseum_hosted.session import (PROBE_SESSION, FrameClock, FrameDelayStats, HostedBackend,
                                                     Session, SkewGuard, deadlines, frame_clock, is_stale)
from auriga.robot.backends.robocoliseum.protocol import HOSTED_KEEPALIVE_MESSAGE, Bridge, Server
from test_robocoliseum_protocol import command, request

ROOT = Path(__file__).resolve().parents[1]
FAKE = Path(__file__).with_name("robocoliseum_hosted_fake_episode.py")
GENIE = os.environ.get("AURIGA_GENIE36_ROOT")


def g2_request(stamp=1, *, done=False, robot_type="g2a_sim", ee_type="zhiyuan_gripper_omnipicker", **params):
    payload = request(done=done)
    payload["params"].pop("task_progress", None)
    payload["params"].pop("evaluator_state", None)
    payload["params"].update(robot_type=robot_type, ee_type=ee_type, timestamps={"head": stamp, "states": stamp},
                             **params)
    return payload


def late_request(delay_s, **params):
    """A G2 request the simulator stamped ``delay_s`` ago on this host's wall clock (params.timestamps.states, ns)."""
    return g2_request(int((time.time() - delay_s) * 1e9), **params)


def robot_request(robot_type, ee_type, *, arm_dof=7, width=1, **params):
    payload = g2_request(robot_type=robot_type, ee_type=ee_type, **params)
    payload["params"]["states"].update(arm_joint_states=[.1 * i for i in range(2 * arm_dof)],
                                       gripper_states=[.01 * i for i in range(2 * width)])
    return payload


def newton_request(stamp=1, **params):
    """A native Newton Wuji request (no depth, no calibration, no runtime fields), as the wok_flip runner sends."""
    payload = robot_request("g2a_sim", "wuji", width=20, **{"task_name": "wok_flip", "episode_idx": 0, **params})
    payload["params"]["timestamps"] = {"head": stamp, "states": stamp}
    for name in ("head", "hand_left", "hand_right"):
        payload["params"]["images"][name].pop("calibration", None)
        payload["params"]["images"].pop(name + "_depth", None)
    return payload


def pack(value):
    return msgpack.packb(value, use_bin_type=True)


def unpack(raw):
    return msgpack.unpackb(raw, raw=False)


class BridgeHostedControlTests(unittest.TestCase):
    def bridge(self, hosted, keepalive=0.):
        bridge = Bridge()
        bridge.hosted_keepalive_control = hosted
        bridge.keepalive_hold_s = keepalive
        bridge.connect()
        bridge.receive(g2_request())
        self.addCleanup(bridge.close)
        return bridge

    def test_off_refuses_the_request_and_still_waits_without_filler(self):
        bridge = self.bridge(False)
        self.assertFalse(bridge.request_keepalive())
        with ThreadPoolExecutor() as pool:
            wire = pool.submit(bridge.next_command)
            time.sleep(.2)
            self.assertFalse(wire.done())
            bridge.close()

    def test_on_answers_the_keepalive_now_and_counts_it_as_a_dispatch(self):
        bridge = self.bridge(True)
        with ThreadPoolExecutor() as pool:
            wire = pool.submit(bridge.next_command)
            time.sleep(.1)
            self.assertTrue(bridge.request_keepalive())
            result = wire.result(timeout=2)["result"]
        self.assertEqual(result["left_arm"], {"kind": "JOINT_ABS", "values": [[0.] * 7]})
        bridge.mark_sent()
        bridge.receive(g2_request(2))
        self.assertEqual((bridge.confirmed_rows, bridge.keepalive_rows, bridge.dispatches,
                          bridge.hosted_keepalive_requests), (1, 1, 1, 1))

    def test_a_pending_actor_row_goes_first(self):
        bridge = self.bridge(True)
        with ThreadPoolExecutor() as pool:
            step = pool.submit(bridge.step, command(), timeout_s=2)
            deadline = time.monotonic() + 2
            while bridge._pending is None and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertFalse(bridge.request_keepalive())
            wire = bridge.next_command()["result"]
            self.assertEqual(wire["left_effector"], [[-.5]])
            bridge.mark_sent()
            bridge.receive(g2_request(2))
            step.result(timeout=2)
        self.assertEqual(bridge.keepalive_rows, 0)

    def test_the_request_flag_never_reaches_the_next_request(self):
        bridge = self.bridge(True)
        self.assertTrue(bridge.request_keepalive())
        bridge.next_command()
        self.assertFalse(bridge.request_keepalive())  # the keepalive row is on the wire
        bridge.mark_sent()
        bridge.receive(g2_request(2))
        with ThreadPoolExecutor() as pool:
            wire = pool.submit(bridge.next_command)
            time.sleep(.2)
            self.assertFalse(wire.done())
            bridge.close()

    def server(self, hosted):
        bridge = Bridge()
        bridge.hosted_keepalive_control = hosted
        server = Server(bridge, "127.0.0.1", 0)
        port = server.start()
        self.addCleanup(server.close)
        from websockets.sync.client import connect
        link = connect(f"ws://127.0.0.1:{port}/", max_size=None, ping_interval=None)
        self.addCleanup(link.close)
        return link

    def test_server_text_frame_releases_the_hold_only_when_switched_on(self):
        link = self.server(True)
        link.send(pack(g2_request()))
        time.sleep(.1)
        link.send(HOSTED_KEEPALIVE_MESSAGE)
        reply = unpack(link.recv(timeout=3))["result"]
        self.assertEqual(reply["right_arm"]["values"], [[0.] * 7])
        self.assertTrue(reply["need_depth"])
        link = self.server(False)
        link.send(pack(g2_request()))
        time.sleep(.1)
        link.send(HOSTED_KEEPALIVE_MESSAGE)
        with self.assertRaises(TimeoutError):
            link.recv(timeout=.5)


class RoutingTests(unittest.TestCase):
    def route_of(self, payload, **kw):
        found = route(payload, **kw)
        return None if found is None else (found.embodiment, found.runtime)

    def test_every_supported_robot_routes_to_its_overlay(self):
        cases = [
            (robot_request("g2a_sim", "zhiyuan_gripper_omnipicker"), ("g2_omnipicker", "isaac")),
            (robot_request("G2_omnipicker", None), ("g2_omnipicker", "isaac")),
            (robot_request("g2a_sim", "zhiyuan_gripper_ctek90d"), ("g2_crsb_90d", "isaac")),
            (robot_request("a2d_sim", "zhiyuan_gripper_omnipicker"), ("g1_omnipicker", "isaac")),
            (robot_request("arx_sim", "arx_gripper", arm_dof=6), ("arx", "isaac")),
            (robot_request("agilex_sim", "agilex_gripper", arm_dof=6), ("agilex", "isaac")),
            (robot_request("g2a_sim", "wuji", width=20), ("g2_crsb_wuji", "isaac")),
        ]
        for payload, expected in cases:
            if payload["params"]["ee_type"] is None:
                payload["params"].pop("ee_type")
            self.assertEqual(self.route_of(payload), expected)

    def test_wbc_is_told_apart_by_chassis_states_and_its_variant_is_a_setting(self):
        payload = robot_request("g2a_sim", "zhiyuan_gripper_ctek90d")
        payload["params"]["states"]["chassis_states"] = [0., 0., 0.]
        self.assertEqual(self.route_of(payload), ("g2_crsb_90d_wbc_chassis", "isaac"))  # base control by default
        self.assertEqual(Settings(base_config=ROOT, native_root=ROOT, runs_root=ROOT).wbc_embodiment,
                         "g2_crsb_90d_wbc_chassis")
        self.assertEqual(self.route_of(payload, wbc_embodiment="g2_crsb_90d_wbc"), ("g2_crsb_90d_wbc", "isaac"))
        with self.assertRaises(ValueError):
            route(payload, wbc_embodiment="g2_crsb_90d")

    def test_finemanip_with_chassis_states_routes_by_its_preset(self):
        # robocoliseum.ai sends states.chassis_states for the finemanip robot too: the task's preset decides.
        tasks = TaskIndex([("g2crsb90d_finemanip_insert_building_block", "insert_building_block"),
                           ("g2crsb90d_wbc_clean_the_blackboard", "clean_the_blackboard")])
        # The default wbc variant (base control): a finemanip task is corrected to g2_crsb_90d.
        found = Route("g2_crsb_90d_wbc_chassis", "isaac", "chassis_states")
        corrected = refine_by_task(found, "insert_building_block", tasks)
        self.assertEqual((corrected.embodiment, corrected.basis), ("g2_crsb_90d", "chassis_states+task_preset"))
        self.assertEqual(refine_by_task(found, "clean_the_blackboard", tasks), found)
        self.assertEqual(refine_by_task(found, "unknown_task", tasks), found)
        # The arms-only variant, when it is the setting, behaves the same way.
        arms = Route("g2_crsb_90d_wbc", "isaac", "chassis_states")
        self.assertEqual(refine_by_task(arms, "insert_building_block", tasks, wbc_embodiment="g2_crsb_90d_wbc").embodiment,
                         "g2_crsb_90d")
        self.assertEqual(refine_by_task(arms, "clean_the_blackboard", tasks, wbc_embodiment="g2_crsb_90d_wbc"), arms)
        self.assertEqual(refine_by_task(Route("g2_omnipicker", "isaac", "x"), "insert_building_block", tasks).embodiment,
                         "g2_omnipicker")
        with self.assertRaises(ValueError):
            refine_by_task(found, "insert_building_block", tasks, wbc_embodiment="g2_crsb_90d")

    def test_wbc_task_without_chassis_states_goes_to_the_configured_wbc_variant(self):
        # A wbc request without states.chassis_states classifies as finemanip; its preset moves it to the
        # configured variant (base control by default), never to the first of WBC_EMBODIMENTS (arms only).
        tasks = TaskIndex([("g2crsb90d_finemanip_insert_building_block", "insert_building_block"),
                           ("g2crsb90d_wbc_clean_the_blackboard", "clean_the_blackboard")])
        payload = robot_request("g2a_sim", "zhiyuan_gripper_ctek90d")
        payload["params"]["states"].pop("chassis_states", None)
        found = classify(payload)
        self.assertEqual(found.embodiment, "g2_crsb_90d")
        moved = refine_by_task(found, "clean_the_blackboard", tasks)
        self.assertEqual((moved.embodiment, moved.basis), ("g2_crsb_90d_wbc_chassis", "robot_type+ee_type+task_preset"))
        self.assertEqual(refine_by_task(found, "clean_the_blackboard", tasks, wbc_embodiment="g2_crsb_90d_wbc").embodiment,
                         "g2_crsb_90d_wbc")
        self.assertEqual(refine_by_task(found, "insert_building_block", tasks), found)

    def test_wuji_native_runtimes_come_from_their_own_request_fields(self):
        def native(**params):
            payload = robot_request("g2a_sim", "wuji", width=20, **params)
            for name in ("head", "hand_left", "hand_right"):
                payload["params"]["images"][name].pop("calibration")
                payload["params"]["images"].pop(name + "_depth")
            return payload
        self.assertEqual(self.route_of(native(action_contract={"version": 1}, task_progress=[])),
                         ("g2_crsb_wuji_mujoco", "mujoco"))
        self.assertEqual(self.route_of(native(task_progress=[])), ("g2_crsb_wuji_libuipc", "libuipc"))
        newton = native()
        # Newton is told apart by the missing depth/calibration, with or without dual-frame end_pose.
        self.assertIsNotNone(newton["params"]["states"]["end_pose"])
        self.assertEqual(self.route_of(newton), ("g2_crsb_wuji_newton", "newton"))
        newton["params"]["states"]["end_pose"] = None
        self.assertEqual(self.route_of(newton), ("g2_crsb_wuji_newton", "newton"))
        isaac = robot_request("g2a_sim", "wuji", width=20)
        for name in ("head", "hand_left", "hand_right"):
            isaac["params"]["images"].pop(name + "_depth")  # calibration alone still marks main Isaac
        self.assertEqual(self.route_of(isaac), ("g2_crsb_wuji", "isaac"))

    def test_unknown_or_disabled_robots_are_refused(self):
        self.assertIsNone(route(robot_request("g2a_sim", "eef_from_the_future")))
        self.assertIsNone(route(robot_request("x_sim", "zhiyuan_gripper_omnipicker")))
        self.assertIsNone(route({"method": "infer"}))
        self.assertIsNone(route(robot_request("arx_sim", "arx_gripper", arm_dof=6), enabled=("g2_omnipicker",)))


class TaskIndexTests(unittest.TestCase):
    def test_request_names_map_to_one_preset_of_the_routed_robot(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "source/geniesim_benchmark/src/geniesim_benchmark/config"
            config.mkdir(parents=True)
            (config / "g2op_crsemb_hang_cups_on_cup_tree.yaml").write_text(
                "benchmark:\n  task_name: table_task_g2_omnipicker\n  sub_task_name: hang_cups_on_cup_tree_g2_omnipicker\n")
            (config / "g1_crsemb_hang_cups_on_cup_tree.yaml").write_text(
                "benchmark:\n  task_name: table_task_g1_op\n  sub_task_name: hang_cups_on_cup_tree_g1\n")
            (config / "g2crsbwuji_dexmanip_wok_flip.yaml").write_text("runtime: newton\ntask_name: wok_flip\n")
            (config / "g2op_if_pick_block_color.yaml").write_text("benchmark:\n  sub_task_name: pick_block_color\n")
            (config / "g2op_robust_posegen_pick_block_color.yaml").write_text("benchmark:\n  sub_task_name: pick_block_color\n")
            (config / "g2op_robust_backgen_pick_block_color.yaml").write_text("benchmark:\n  sub_task_name: pick_block_color\n")
            (config / "g1op_s2r_select_color.yaml").write_text("benchmark:\n  sub_task_name: pick_block_color\n")
            (config / "g2op_spatial_two_tied.yaml").write_text("benchmark:\n  sub_task_name: tied\n")
            (config / "g2op_manip_two_tied.yaml").write_text("benchmark:\n  sub_task_name: tied\n")
            (config / "_g2op_hidden.yaml").write_text("benchmark:\n  sub_task_name: hidden\n")
            index = TaskIndex.from_native_root(tmp)
        self.assertEqual(index.resolve("hang_cups_on_cup_tree_g2_omnipicker", "g2_omnipicker"),
                         ("g2op_crsemb_hang_cups_on_cup_tree", "preset"))
        self.assertEqual(index.resolve("hang_cups_on_cup_tree_g1", "g1_omnipicker"),
                         ("g1_crsemb_hang_cups_on_cup_tree", "preset"))
        self.assertEqual(index.resolve("wok_flip", "g2_crsb_wuji_newton"), ("g2crsbwuji_dexmanip_wok_flip", "preset"))
        # Season I: the unperturbed if_ preset among its robust_ variants (the g1op_ preset is another robot's).
        self.assertEqual(index.resolve("pick_block_color", "g2_omnipicker"), ("g2op_if_pick_block_color", "ambiguous_base"))
        self.assertEqual(index.candidates("pick_block_color", "g2_omnipicker"),
                         ["g2op_if_pick_block_color", "g2op_robust_backgen_pick_block_color",
                          "g2op_robust_posegen_pick_block_color"])
        self.assertEqual(index.resolve("pick_block_color", "g1_omnipicker"), ("g1op_s2r_select_color", "preset"))
        self.assertEqual(index.resolve("tied", "g2_omnipicker"), ("g2op_tied", "ambiguous"))  # no unique base
        self.assertEqual(index.resolve("rubik_cube_solve_1turn", "g2_crsb_wuji_mujoco"),
                         ("g2crsbwuji_dexmanip_rubik_cube_solve_1turn", "unmatched"))
        self.assertEqual(index.resolve("hidden", "g2_omnipicker"), ("g2op_hidden", "unmatched"))
        self.assertEqual(index.resolve("a/b c", "arx"), ("arxone_a_b_c", "unmatched"))


class ReplyTests(unittest.TestCase):
    def test_hold_keeps_measured_arms_and_the_episode_last_effector_rows(self):
        payload = robot_request("arx_sim", "arx_gripper", arm_dof=6)
        reply = replies.hold(payload, arm_dof=6, effector_width=1)["result"]
        self.assertEqual(reply["left_arm"]["values"], [[.1 * i for i in range(6)]])
        self.assertEqual(reply["right_effector"], [[.01]])
        self.assertTrue(reply["need_depth"])
        self.assertFalse({"waist", "head", "wheels", "error"} & set(reply))
        last = {"result": {"left_effector": [[-.3], [-.2]], "right_effector": [[0.]]}}
        reply = replies.hold(payload, arm_dof=6, effector_width=1, last_reply=last)["result"]
        self.assertEqual((reply["left_effector"], reply["right_effector"]), ([[-.2]], [[0.]]))
        wuji = replies.hold(robot_request("g2a_sim", "wuji", width=20), arm_dof=7, effector_width=20)["result"]
        self.assertEqual(len(wuji["left_effector"][0]), 20)
        self.assertEqual(wuji["right_effector"][0][0], .2)

    def test_hold_needs_a_consistent_state(self):
        payload = robot_request("g2a_sim", "wuji", width=20)
        self.assertIsNone(replies.hold(payload, arm_dof=7, effector_width=1))
        payload["params"]["states"]["arm_joint_states"][0] = float("nan")
        self.assertIsNone(replies.hold(payload))
        self.assertIsNone(replies.hold({"method": "infer"}))

    def test_terminal_replies_follow_each_runtime(self):
        payload = g2_request()
        result = replies.terminal(payload, "isaac", "why")["result"]
        self.assertEqual(set(result), {"episode_done", "agent2act"})
        self.assertEqual(result["agent2act"], {"protocol_version": 1, "status": "planning_exhausted",
                                               "termination_reason": "no_valid_hold", "action_issued": False,
                                               "episode_terminal": True, "error": "why"})
        for runtime in ("newton", "mujoco"):
            self.assertEqual(replies.terminal(payload, runtime, "why"), {"result": {"episode_done": True}})
        self.assertIn("left_arm", replies.terminal(payload, "libuipc", "why", arm_dof=7, effector_width=1)["result"])
        self.assertNotIn("error", unpack(replies.TERMINATION_BYTES))


class DeadlineTests(unittest.TestCase):
    def settings(self, **kw):
        return Settings(base_config=Path("/x"), native_root=Path("/x"), runs_root=Path("/x"), **kw)

    def test_defaults_keep_the_answer_below_the_reply_limit_minus_the_download_reserve(self):
        found = deadlines(self.settings(), "isaac", 100., 6_500_000, {})
        self.assertEqual((found.soft, found.hard, found.limit_s), (185., 193., 120.))
        # Native runtimes send no depth: 15 s download reserve, so Rubik keeps the local overlay's 45 s.
        rubik = deadlines(self.settings(), "mujoco", 0., 10, {})
        self.assertEqual((rubik.soft, rubik.hard, rubik.limit_s), (45., 53., 60.))
        self.assertEqual(deadlines(self.settings(native_download_reserve_s=35.), "mujoco", 0., 10, {}).soft, 25.)
        self.assertEqual(reply_limit_s("newton"), 120.)
        self.assertEqual(deadlines(self.settings(), "newton", 0., 10, {}).soft, 85.)
        self.assertEqual(self.settings().static_keepalive_s("isaac"), 85.)
        self.assertEqual(self.settings().static_keepalive_s("mujoco"), 45.)
        self.assertEqual(self.settings().static_keepalive_s("libuipc"), 85.)

    def test_the_agent_waits_long_enough_for_every_finalizer(self):
        settings = self.settings()
        self.assertEqual(settings.stop_bound_s(), 105.)
        # in-flight frame 120 + previous exit 120 + startup 180 + 5 + two stops 2*105
        self.assertEqual(settings.shutdown_wait_s(), 635.)
        # with --replay-export: plus the last upload (default 20 s)
        self.assertEqual(self.settings(replay_export="unix:///replay/collector.sock").shutdown_wait_s(), 655.)

    def test_download_estimates_are_opt_in_and_bounded(self):
        found = deadlines(self.settings(downlink_mbps=1.), "isaac", 0., 2_500_000, {})
        self.assertAlmostEqual(found.soft, 65.)  # 20 s download estimate
        self.assertAlmostEqual(found.hard, 73.)
        stamp = int((1000. - 30.) * 1e9)
        found = deadlines(self.settings(capture_clock=True), "isaac", 0., 10, {"timestamps": {"states": stamp}},
                          wall_now=1000.)
        self.assertAlmostEqual(found.soft, 55., places=3)
        found = deadlines(self.settings(capture_clock=True), "isaac", 0., 10, {"timestamps": {"states": stamp}},
                          wall_now=900.)  # a clock behind the simulator: ignored
        self.assertEqual(found.soft, 85.)
        squeezed = deadlines(self.settings(downlink_mbps=.1), "isaac", 0., 2_500_000, {})
        self.assertEqual(squeezed.soft, 5.)
        self.assertLessEqual(squeezed.hard, 120.)

    def stamped(self, delay, **kw):
        return {"timestamps": {"states": int((1000. - delay) * 1e9)}}, 1000.

    def test_the_simulator_stamp_moves_the_keepalive_request_earlier_and_keeps_the_grace(self):
        # Observed online: small libuipc/Isaac frames 33-46 s late; the static 85 s keepalive made 118-131 s in total.
        for delay, soft, hard, capped in ((33., 79., 87., True), (46., 66., 74., True), (0., 85., 93., False),
                                          (20., 85., 93., False), (27., 85., 93., False), (111., 1., 9., True)):
            params, now = self.stamped(delay)
            found = deadlines(self.settings(), "isaac", 10., 10, params, wall_now=now)
            self.assertAlmostEqual(found.soft - 10., soft, places=2)
            self.assertAlmostEqual(found.hard - 10., hard, places=2)
            self.assertEqual(found.capped, capped)
            if capped:  # the episode's keepalive answer can leave 3 s + the 5 s margin before the limit
                self.assertLessEqual(delay + found.soft - 10. + 3., 120. - 5. + 1e-6)
        # Too late to meet (a resend keeps its first stamp; or the simulator gave up): the static deadlines.
        for delay in (112., 117., 119.9, 130., 400.):
            params, now = self.stamped(delay)
            found = deadlines(self.settings(), "isaac", 0., 10, params, wall_now=now)
            self.assertEqual((found.soft, found.hard, found.remaining_s, found.capped), (85., 93., None, False))

    def test_rubik_is_unchanged_up_to_7_s_and_never_later_than_the_static_deadlines(self):
        for delay in (0., 2., 5., 7.):
            params, now = self.stamped(delay)
            found = deadlines(self.settings(), "mujoco", 0., 10, params, wall_now=now)  # 60 s limit
            self.assertEqual((found.soft, found.hard, found.capped), (45., 53., False))
        params, now = self.stamped(10.)
        rubik = deadlines(self.settings(), "mujoco", 0., 10, params, wall_now=now)
        for value, expected in zip((rubik.soft, rubik.hard, rubik.remaining_s), (42., 50., 45.)):
            self.assertAlmostEqual(value, expected, places=2)
        # Any delay, every runtime: never later than the static deadlines, never a shorter grace after the request.
        for runtime in ("isaac", "libuipc", "newton", "mujoco"):
            static = deadlines(self.settings(sim_stamp_deadline=False), runtime, 0., 10, {})
            for tenth in range(0, 1300, 5):
                params, now = self.stamped(tenth / 10.)
                found = deadlines(self.settings(), runtime, 0., 10, params, wall_now=now)
                self.assertLessEqual(found.soft, static.soft)
                self.assertLessEqual(found.hard, static.hard)
                self.assertAlmostEqual(found.hard - found.soft, static.hard - static.soft, places=6)
                self.assertGreaterEqual(found.soft, 1.)

    def test_the_stamp_cap_is_on_by_default_and_can_be_switched_off(self):
        params, now = self.stamped(46.)
        off = deadlines(self.settings(sim_stamp_deadline=False), "isaac", 0., 10, params, wall_now=now)
        self.assertEqual((off.soft, off.hard, off.remaining_s, off.capped), (85., 93., None, False))
        self.assertTrue(self.settings().sim_stamp_deadline)
        self.assertFalse(self.settings().stale_frame_hold)

    def test_a_missing_future_or_implausible_stamp_is_ignored(self):
        settings = self.settings()
        self.assertEqual(frame_clock(settings, {}, 1000.), FrameClock("missing"))
        self.assertEqual(frame_clock(settings, {"timestamps": {"states": 999.5e9}}, 1000.).status, "missing")  # float
        self.assertEqual(frame_clock(settings, {"timestamps": {"states": True}}, 1000.).status, "missing")
        future = frame_clock(settings, {"timestamps": {"states": int(1010e9)}}, 1000.)
        self.assertEqual((future.status, future.delay_s, future.raw_s), ("future", None, -10.))
        skew = frame_clock(settings, {"timestamps": {"states": int(1001e9)}}, 1000.)  # within the 2 s tolerance
        self.assertEqual((skew.status, skew.delay_s, skew.raw_s), ("ok", 0., -1.))
        old = frame_clock(settings, {"timestamps": {"states": 1}}, 1000.)  # tests' and fixtures' counters
        self.assertEqual((old.status, old.delay_s), ("implausible", None))
        for params in ({}, {"timestamps": {"states": int(1010e9)}}, {"timestamps": {"states": 1}}):
            found = deadlines(settings, "isaac", 0., 10, params, wall_now=1000.)
            self.assertEqual((found.soft, found.hard, found.remaining_s), (85., 93., None))

    def test_a_simulator_clock_behind_ours_is_ignored_until_a_frame_arrives_close_to_its_stamp(self):
        guard = SkewGuard(self.settings(sim_stamp_skew_window=3))
        ok = lambda raw: FrameClock("ok", max(0., raw), raw)
        self.assertEqual([guard.check(ok(raw)).status for raw in (50., 60.)], ["skewed", "skewed"])
        self.assertEqual(guard.check(ok(.4)), ok(.4))
        self.assertEqual([guard.check(ok(raw)).status for raw in (50., 60.)], ["ok", "ok"])  # .4 is in the window
        self.assertEqual(guard.check(ok(55.)).status, "skewed")                              # it left the window
        self.assertEqual(guard.check(FrameClock("missing")), FrameClock("missing"))
        self.assertEqual(SkewGuard(self.settings(sim_stamp_skew_s=0.)).check(ok(80.)), ok(80.))  # off

    def test_a_frame_older_than_the_reply_limit_is_stale_only_with_the_opt_in(self):
        settings = self.settings(stale_frame_hold=True)
        stale = frame_clock(settings, {"timestamps": {"states": int(800e9)}}, 1000.)
        self.assertTrue(is_stale(settings, stale, 120.))
        self.assertFalse(is_stale(settings, frame_clock(settings, {"timestamps": {"states": int(900e9)}}, 1000.), 120.))
        self.assertTrue(is_stale(settings, frame_clock(settings, {"timestamps": {"states": int(930e9)}}, 1000.), 60.))
        self.assertFalse(is_stale(self.settings(), stale, 120.))  # default off
        self.assertFalse(is_stale(settings, FrameClock("implausible", raw_s=1e9), 120.))
        self.assertFalse(is_stale(settings, FrameClock("skewed", raw_s=200.), 120.))

    def test_frame_delay_stats_max_p95_and_ignored_stamps(self):
        stats = FrameDelayStats()
        for delay in range(1, 101):
            stats.add(FrameClock("ok", float(delay), float(delay)), 1000 * delay, late=delay > 20, stale=delay >= 100,
                      capped=delay > 27)
        stats.add(FrameClock("future", raw_s=-30.), 5)
        stats.add(FrameClock("missing"), 5)
        stats.add(FrameClock("skewed", raw_s=15.), 5)
        found = stats.summary()
        self.assertEqual((found["max_delay_s"], found["p95_delay_s"], found["max_frame_bytes"]), (100., 95., 100000))
        self.assertEqual((found["frames"], found["stamped"], found["late"], found["stale"], found["capped"]),
                         (103, 100, 80, 1, 73))
        self.assertEqual((found["stamp_future"], found["stamp_missing"], found["stamp_skewed"], found["ignored_skew_s"]),
                         (1, 1, 1, -30.))
        self.assertIsNone(FrameDelayStats().summary()["p95_delay_s"])


class OverlayTests(unittest.TestCase):
    def test_overlay_order_defaults_overlay_then_kept_base_switches(self):
        base = {"ik_sdk": None, "control_binding": None, "ik_solver_config": None, "contact_geometry": "registered",
                "chunk_dispatch": False, "s2_robot_notes_scope": "g2op"}
        explicit = {"contact_geometry": "registered", "s2_robot_notes_scope": "g2op"}
        rc = overlay_rc(base, explicit, "g2_crsb_90d_wbc", dev="/dev", pkg="/pkg")
        self.assertEqual(rc["ik_sdk"], "/pkg/utils/IK-SDK")
        self.assertEqual(rc["control_binding"], "/dev/third_party/robocoliseum/native-control-G2_crsB_90d_wbc.json")
        self.assertEqual(rc["ik_urdf"], "/pkg/app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf")
        self.assertEqual(rc["contact_geometry"], "registered")      # keep_overrides re-applies the base switch
        self.assertEqual(rc["s2_robot_notes_scope"], "all")         # not kept for the wbc robot
        self.assertTrue(rc["chunk_dispatch"])
        arx = overlay_rc({**base, "ik_sdk": "/sdk"}, {}, "arx", dev="/dev", pkg="/pkg")
        self.assertEqual((arx["ik_urdf"], arx["ik_solver_config"]), ("/sdk/ARX.urdf", "/sdk/arx_solver.yaml"))
        self.assertEqual(overlay_rc(base, {}, "g2_omnipicker", dev="/dev", pkg="/pkg")["ik_solver_config"],
                         "/dev/third_party/robocoliseum/g2_goal.yaml")


def stripped_native_root(destination, genie=None):
    """The files a policy host needs from a Genie 3.6 checkout (preset yaml, robot_cfg, IK-SDK), copied from
    ``genie`` (AURIGA_GENIE36_ROOT), or the minimal test stand-ins without it."""
    from test_robocoliseum_submission_host_guard import stripped_genie
    from auriga.core.submission_host_guard import export_native_root
    destination = Path(destination)
    if genie is None:
        return stripped_genie(destination)
    export_native_root(genie, destination)  # scripts/rc2_submission_tree.py --native-root
    return destination


def episode_tree(destination):
    """A stand-in for a scripts/rc2_submission_tree.py export: the deployment files render_config reads, with a
    SUBMISSION_TREE.json the host guard verifies."""
    import shutil
    from test_robocoliseum_submission_host_guard import seal_tree
    destination = Path(destination)
    shutil.copytree(ROOT / "third_party/robocoliseum", destination / "third_party/robocoliseum")
    return seal_tree(destination)


class SubmissionGuardTests(unittest.TestCase):
    def settings(self, **kw):
        return Settings(base_config=Path("/x"), native_root=Path("/x"), runs_root=Path("/x"), **kw)

    @staticmethod
    def compliant(**rc):
        from auriga.core.config import Config, _merge
        from test_robocoliseum_submission_compliance import base_document
        features = {"sandbox_enabled": False} if rc else {}
        return Config.from_dict(_merge(base_document(), {"features": features, "robocoliseum": rc}))

    def test_the_hosted_profile_requires_compliance_and_the_sandbox_by_default(self):
        from auriga.core.config import Config, ConfigError
        self.assertEqual(submission_guard(self.compliant(), self.settings()),
                         {"submission_compliance": True, "sandbox_enabled": True, "file_access": "sandbox",
                          "waived": []})
        with self.assertRaisesRegex(ConfigError, "hosted_submission_profile_requires:"
                                    r"robocoliseum.submission_compliance,features.sandbox_enabled$"):
            submission_guard(Config(), self.settings())

    def test_waivers_are_explicit_and_recorded(self):
        from auriga.core.config import Config, ConfigError
        found = submission_guard(Config(), self.settings(require_submission_compliance=False,
                                                         allow_unsandboxed_actor=True))
        self.assertEqual(found["waived"], ["robocoliseum.submission_compliance", "features.sandbox_enabled"])
        with self.assertRaisesRegex(ConfigError, "hosted_submission_profile_requires:features.sandbox_enabled$"):
            submission_guard(Config(), self.settings(require_submission_compliance=False))
        waived = self.compliant(submission_allow_unsandboxed_actor=True)
        with self.assertRaisesRegex(ConfigError, "hosted_submission_profile_requires:features.sandbox_enabled$"):
            submission_guard(waived, self.settings())
        self.assertEqual(submission_guard(waived, self.settings(allow_unsandboxed_actor=True)),
                         {"submission_compliance": True, "sandbox_enabled": False, "file_access": "unsandboxed_waiver",
                          "waived": ["features.sandbox_enabled"]})

    def test_flags_select_the_file_access_and_the_waiver_never_comes_from_a_file_alone(self):
        from auriga.apps.robocoliseum_hosted.episode import file_access_overrides
        from auriga.core.config import ConfigError
        base = self.compliant()
        self.assertEqual(file_access_overrides(base, self.settings()), {})
        guarded = file_access_overrides(base, self.settings(host_file_guard=True, host_guard_paths=("/data/genie",)))
        self.assertEqual(guarded, {"features": {"sandbox_enabled": False}, "robocoliseum": {
            "submission_host_guard": True, "submission_host_guard_paths": ["/data/genie"],
            "submission_host_guard_runs_root": "/x", "submission_allow_unsandboxed_actor": False}})
        self.assertEqual(base.with_overrides(guarded).robocoliseum.submission_host_guard_paths, ("/data/genie",))
        waived = file_access_overrides(base, self.settings(allow_unsandboxed_actor=True))
        self.assertTrue(base.with_overrides(waived).robocoliseum.submission_allow_unsandboxed_actor)
        with self.assertRaisesRegex(ConfigError, "hosted_file_access_flags_exclusive"):
            file_access_overrides(base, self.settings(host_file_guard=True, allow_unsandboxed_actor=True))
        with self.assertRaisesRegex(ConfigError, "hosted_unsandboxed_waiver_requires_flag:--allow-unsandboxed-actor"):
            file_access_overrides(self.compliant(submission_allow_unsandboxed_actor=True), self.settings())
        with self.assertRaisesRegex(ConfigError, "hosted_host_guard_paths_require:--host-file-guard"):
            file_access_overrides(base, self.settings(host_guard_paths=("/x",)))

    def test_the_host_guard_checks_the_episode_tree(self):
        from test_robocoliseum_submission_host_guard import Layout, full_genie
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            config = self.compliant(submission_host_guard=True).with_overrides({"backend": {"root": str(layout.native)}})
            with layout.environ:
                found = submission_guard(config, self.settings(repo_root=layout.tree))
                self.assertEqual((found["file_access"], found["host_guard"]["passed"]), ("host_guard", True))
                with self.assertRaisesRegex(ValueError, "submission_host_guard_refused:"):
                    submission_guard(config, self.settings(repo_root=ROOT))  # this checkout: docs, tests, notes
                full_genie(layout.home / "exp/references/genie_sim_v36")
                with self.assertRaisesRegex(ValueError, "submission_host_guard_refused:4:"):
                    submission_guard(config, self.settings(repo_root=layout.tree))

    def test_the_agent_refuses_waivers_and_the_route_manager_too(self):
        from auriga.apps.robocoliseum_hosted.__main__ import main
        from auriga.apps.robocoliseum_hosted.route_adapter import create_handler
        common = ["--config", "/x", "--native-root", "/x", "--runs-root", "/x"]
        for flag in ("--allow-unsandboxed-actor", "--allow-noncompliant-config"):
            with self.subTest(flag=flag), self.assertRaises(SystemExit), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                main(["agent", *common, "--official-scripts", "/x", "--state-file", "/x", flag])
            self.assertIn("agent refuses --allow-noncompliant-config and --allow-unsandboxed-actor", err.getvalue())
        for waiver in ({"allow_unsandboxed_actor": True}, {"require_submission_compliance": False}):
            with self.subTest(waiver=waiver), self.assertRaisesRegex(ValueError, "hosted_waivers_refused"):
                create_handler({"auriga_hosted": {"base_config": "/x", "native_root": "/x", "runs_root": "/x",
                                                  **waiver}})

    def test_the_source_revision_is_recorded(self):
        from auriga.apps.robocoliseum_hosted.episode import source_record
        found = source_record(ROOT)
        self.assertEqual(found["kind"], "git")
        self.assertRegex(found["source_revision"], "^[0-9a-f]{40}$")
        with tempfile.TemporaryDirectory() as tmp:
            from test_robocoliseum_submission_host_guard import pruned_tree
            exported = source_record(pruned_tree(Path(tmp)))
            self.assertEqual((exported["kind"], exported["source_revision"]), ("submission_export", "test"))
            self.assertEqual(source_record(Path(tmp) / "auriga")["kind"], "unknown")


class StateFileTests(unittest.TestCase):
    def test_the_state_file_must_be_owner_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "job.env"
            path.write_text("JOB_UUID=x\n")
            path.chmod(0o644)
            with self.assertRaisesRegex(ValueError, "state_file_must_be_mode_0600 \\(is 0644\\)"):
                check_state_file(path)
            path.chmod(0o600)
            check_state_file(path)
            with self.assertRaisesRegex(ValueError, "state_file_not_a_regular_file"):
                check_state_file(Path(tmp))


@unittest.skipUnless(GENIE, "AURIGA_GENIE36_ROOT (a Genie Sim 3.6 checkout) is required")
class RenderTests(unittest.TestCase):
    def settings(self, tmp, base=ROOT / "configs/robocoliseum.json", **kw):
        # configs/robocoliseum.json is a local-experiment config: the submission guard is waived here and
        # tested on its own below.
        kw.setdefault("require_submission_compliance", False)
        kw.setdefault("allow_unsandboxed_actor", True)
        return Settings(base_config=base, native_root=Path(GENIE), runs_root=Path(tmp), **kw)

    def test_the_default_guard_refuses_a_local_experiment_config(self):
        from auriga.apps.robocoliseum_hosted.episode import render_config
        from auriga.core.config import ConfigError
        with tempfile.TemporaryDirectory() as tmp:
            strict = self.settings(tmp, require_submission_compliance=True, allow_unsandboxed_actor=False)
            with self.assertRaisesRegex(ConfigError, "hosted_submission_profile_requires:"):
                render_config(strict, "g2_omnipicker", "isaac", "t", Path(tmp), 47999)
            with self.assertRaisesRegex(ConfigError, "hosted_submission_profile_requires:"):
                HostedBackend(strict).check()
            _, record = render_config(self.settings(tmp), "g2_omnipicker", "isaac", "t", Path(tmp), 47999)
            self.assertEqual(len(record["submission_guard"]["waived"]), 2)

    def test_every_robot_renders_a_hosted_benchmark_config_with_its_control_files(self):
        from auriga.apps.robocoliseum_hosted.episode import render_config
        with tempfile.TemporaryDirectory() as tmp:
            for wbc in ("g2_crsb_90d_wbc", "g2_crsb_90d_wbc_chassis"):
                checked = HostedBackend(self.settings(tmp, wbc_embodiment=wbc)).check()
                self.assertIn(wbc, checked)
            self.assertEqual(len(checked), len(EMBODIMENTS) - 1)
            for name, entry in EMBODIMENTS.items():
                config, record = render_config(self.settings(tmp), name, entry["runtime"], "g2op_task", Path(tmp), 47999)
                rc, run = config["robocoliseum"], config["run"]
                self.assertTrue(rc["hosted_keepalive_control"])
                self.assertEqual((rc["host"], rc["port"]), ("127.0.0.1", 47999))
                self.assertEqual(rc["keepalive_hold_s"], 45. if entry["runtime"] == "mujoco" else 85.)
                self.assertEqual((run["benchmark"], run["max_actions"], run["wall_budget_s"]), (True, None, None))
                self.assertEqual(run["run_dir"], str(Path(tmp) / "policy"))
                self.assertEqual(config["features"]["grasp_memory_dir"], str(Path(tmp) / "memory"))
                self.assertEqual(config["backend"]["root"], str(Path(GENIE).resolve()))
                self.assertEqual(record["embodiment_profile"], entry["rc"].get("embodiment_profile", "g2_omnipicker"))

    def test_the_dex_round1_levers_reach_only_the_wuji_configs(self):
        from auriga.apps.robocoliseum_hosted.episode import render_config
        with tempfile.TemporaryDirectory() as tmp:
            on = self.settings(tmp, wuji_hand_preset="pinch", dex_guidance=True, dex_persist=True)
            for name, entry in EMBODIMENTS.items():
                with self.subTest(embodiment=name):
                    config, record = render_config(on, name, entry["runtime"], "g2op_task", Path(tmp), 47999)
                    off, off_record = render_config(self.settings(tmp), name, entry["runtime"], "g2op_task",
                                                    Path(tmp), 47999)
                    rc = config["robocoliseum"]
                    if rc["embodiment_profile"] != "g2_crsb_wuji":
                        self.assertEqual(config, off)
                        self.assertNotIn("dex_levers", record)
                        continue
                    cloth = entry["runtime"] == "libuipc"
                    self.assertEqual(rc["hand_synergy_preset"], "pinch")
                    self.assertEqual((rc["s2_cloth_guidance"], rc["s2_handling_guidance"]),
                                     ("v1", "off") if cloth else ("off", "v1"))
                    self.assertEqual(config["features"]["persist_until_terminal"], "v1")
                    self.assertEqual(off["features"]["persist_until_terminal"], "off")
                    self.assertEqual(record["dex_levers"]["features"], {"persist_until_terminal": "v1"})
                    self.assertEqual(off["robocoliseum"]["hand_synergy_preset"], "power")

    def test_the_compliant_config_renders_every_robot_behind_the_host_guard(self):
        from test_robocoliseum_submission_host_guard import Layout
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            native = stripped_native_root(layout.home / "deploy/genie-public-3.6", GENIE)
            tree = episode_tree(layout.tree)
            settings = Settings(base_config=ROOT / "configs/robocoliseum-submission-s2.json", native_root=native,
                                profiles=ROOT / "configs/robocoliseum-submission-s2-profiles.json",
                                runs_root=layout.home / "runs", repo_root=tree, host_file_guard=True)
            with layout.environ:
                checked = HostedBackend(settings).check()
            self.assertEqual(len(checked), len(EMBODIMENTS) - 1)
            with layout.environ, self.assertRaisesRegex(Exception, "contact_geometry_registered_is_omnipicker_only"):
                from dataclasses import replace
                HostedBackend(replace(settings, profiles=None)).check(names=("g2_crsb_90d",))  # why --profiles
            for wbc in ("g2_crsb_90d_wbc",):  # the other (arms-only) wbc overlay, from its own profile
                from dataclasses import replace
                with layout.environ:
                    checked.update(HostedBackend(replace(settings, wbc_embodiment=wbc)).check(names=(wbc,)))
            for name, record in checked.items():
                self.assertEqual(record["embodiment_profile"], EMBODIMENTS[name]["rc"].get("embodiment_profile",
                                                                                           "g2_omnipicker"), name)
                guard = record["submission_guard"]
                self.assertEqual((guard["submission_compliance"], guard["sandbox_enabled"], guard["file_access"],
                                  guard["waived"], guard["host_guard"]["passed"]),
                                 (True, False, "host_guard", [], True), name)
            # The full checkout as native root is refused (task folders, checker code, git history).
            with layout.environ, self.assertRaisesRegex(ValueError, "submission_host_guard_refused:"):
                HostedBackend(Settings(base_config=settings.base_config, native_root=Path(GENIE),
                                       profiles=settings.profiles, runs_root=settings.runs_root, repo_root=tree,
                                       host_file_guard=True)).check()

    def test_lower_configured_keepalive_wins_and_case_only_budgets_are_refused(self):
        from auriga.apps.robocoliseum_hosted.episode import render_config
        from auriga.core.config import ConfigError
        with tempfile.TemporaryDirectory() as tmp:
            document = json.loads((ROOT / "configs/robocoliseum.json").read_text())
            document["robocoliseum"].update(keepalive_hold_s=40.)
            base = Path(tmp) / "base.json"
            base.write_text(json.dumps(document))
            for key in ("ik_solver_config", "control_binding"):
                document["robocoliseum"][key] = str((ROOT / "configs" / document["robocoliseum"][key]).resolve())
            base.write_text(json.dumps(document))
            config, _ = render_config(self.settings(tmp, base), "g2_omnipicker", "isaac", "t", Path(tmp), 47999)
            self.assertEqual(config["robocoliseum"]["keepalive_hold_s"], 40.)
            document["robocoliseum"].update(stage_budget="official_step_limits")
            base.write_text(json.dumps(document))
            with self.assertRaisesRegex(ConfigError, "hosted_stage_budget_official_step_limits_unavailable"):
                render_config(self.settings(tmp, base), "g2_omnipicker", "isaac", "t", Path(tmp), 47999)
            # A template preset would be shown as every task's official limits (runner:
            # stage_step_limits_preset_in_template).
            document["robocoliseum"].update(stage_step_limits="[900]")
            base.write_text(json.dumps(document))
            with self.assertRaisesRegex(ConfigError, "hosted_stage_step_limits_preset_in_template"):
                render_config(self.settings(tmp, base), "g2_omnipicker", "isaac", "t", Path(tmp), 47999)


class EpisodeBoundaryTests(unittest.TestCase):
    def session(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        settings = Settings(base_config=Path(tmp.name), native_root=Path(tmp.name), runs_root=Path(tmp.name))
        session = Session(SimpleNamespace(settings=settings), "s", 1)
        session.route = Route("g2_crsb_wuji_mujoco", "mujoco", "action_contract")
        session.state, session.episode_key, session.episode_forwarded = "linked", ["rubik", 0], 0
        return session

    def test_episode_boundaries_follow_protocol_section_6_signals(self):
        session = self.session()
        params = {"task_name": "rubik", "episode_idx": 0, "episode_start": True}
        self.assertIsNone(session._is_next_episode(params, False))           # the episode's first request
        session.episode_forwarded = 1
        self.assertEqual(session._is_next_episode(params, False), "episode_start")
        self.assertIsNone(session._is_next_episode({**params, "episode_start": False}, False))
        self.assertEqual(session._is_next_episode({**params, "episode_idx": 1, "episode_start": False}, False),
                         "episode_key_changed")
        self.assertIsNone(session._is_next_episode({**params, "episode_idx": 1}, True))  # a done notice never starts one
        session.state = "ended"
        self.assertEqual(session._is_next_episode({**params, "episode_start": False}, False), "after_episode_done")
        for state in ("starting", "refused", "new", "closed"):
            session.state = state
            self.assertIsNone(session._is_next_episode({**params, "episode_idx": 5}, False))


def fake_renderer(settings, embodiment, runtime, task, session_dir, port):
    return {"fake": True}, {"embodiment": embodiment, "runtime": runtime, "task": task, "port": port}


class SessionLifecycleTests(unittest.TestCase):
    """The relay against a real loopback episode process (the fake episode)."""

    def backend(self, mode="act", **kw):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name)
        command = (sys.executable, str(FAKE), "--port", "{port}", "--record", "{run_dir}/fake.json",
                   "--mode", mode, *kw.pop("fake_args", ()))
        settings = Settings(base_config=Path(tmp.name), native_root=Path(tmp.name), runs_root=self.runs,
                            slot="auriga_t", port=random.randint(20000, 40000), port_span=50,
                            answer_budget_s=kw.pop("answer_budget_s", 1.), min_answer_s=.2, hard_grace_s=1.,
                            startup_timeout_s=kw.pop("startup_timeout_s", 30.), exit_grace_s=5.,
                            episode_command=command, **kw)
        backend = HostedBackend(settings, tasks=TaskIndex(), renderer=fake_renderer)
        self.addCleanup(backend.close, 30)
        return backend

    def sessions(self):
        return sorted((self.runs / "auriga_t").iterdir())

    def record(self, session_dir):
        return json.loads((session_dir / "hosted-session.json").read_text())

    def wait_for(self, predicate, timeout=20):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(.05)
        self.fail("condition not reached")

    def assert_valid(self, raw):
        reply = unpack(raw)
        self.assertIsInstance(reply.get("result"), dict)
        self.assertNotIn("error", reply)
        return reply["result"]

    def test_sequential_sessions_get_fresh_episodes_and_are_finalized_on_close(self):
        backend = self.backend("act", fake_args=("--steps", "3"), answer_budget_s=20.)
        self.assertEqual(backend("", b""), b"")
        pids = []
        for session_id in ("s-1", "s-2"):
            for stamp in range(1, 4):
                self.assert_valid(backend(session_id, pack(g2_request(stamp))))
            self.assert_valid(backend(session_id, pack(g2_request(9, done=True))))
            started = time.monotonic()
            backend.on_session_close(session_id)
            self.assertLess(time.monotonic() - started, .1)
            directory = self.sessions()[-1]
            self.wait_for(lambda: self.record(directory)["closed_at"] is not None)
            fake = json.loads((directory / "fake.json").read_text())
            record = self.record(directory)
            self.assertEqual(fake["steps_done"], 3)
            self.assertEqual(fake["terminal"]["source"], "official_episode_done")
            self.assertEqual(record["counts"]["episode_replies"], 4)
            self.assertEqual(record["process"]["exit_code"], 0)
            self.assertFalse(record["process"]["forced"])
            pids.append(fake["pid"])
        self.assertEqual(len(self.sessions()), 2)
        self.assertNotEqual(pids[0], pids[1])

    def test_a_stalled_actor_answers_its_keepalive_hold_within_the_budget(self):
        backend = self.backend("stall")
        backend("s", pack(g2_request(1)))  # may be a startup hold
        directory = self.sessions()[-1]
        self.wait_for(lambda: (self.record(directory).get("launch") or {}).get("seconds") is not None)
        for stamp in (2, 3):
            started = time.monotonic()
            result = self.assert_valid(backend("s", pack(g2_request(stamp))))
            elapsed = time.monotonic() - started
            self.assertLess(elapsed, 1. + 1.)
            self.assertGreaterEqual(elapsed, .9)
            self.assertEqual(result["left_arm"]["values"], [[0.] * 7])
        backend.on_session_close("s")
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None)
        fake = json.loads((directory / "fake.json").read_text())
        record = self.record(directory)
        self.assertGreaterEqual(record["counts"]["forwarded"], 2)
        # Every forwarded request was answered by the episode's own keepalive hold, in its own ledger.
        self.assertEqual(fake["keepalive_rows"], record["counts"]["forwarded"] - 1)  # the last one is unacknowledged
        self.assertEqual(fake["hosted_keepalive_requests"], record["counts"]["forwarded"])
        self.assertEqual(record["counts"]["episode_replies"], record["counts"]["forwarded"])

    def test_an_unresponsive_episode_gets_the_relay_hold_then_a_termination(self):
        backend = self.backend("silent", answer_budget_s=3.)
        started = time.monotonic()
        result = self.assert_valid(backend("s", pack(g2_request(1))))
        self.assertLess(time.monotonic() - started, 3. + 1. + 1.)
        self.assertIn("left_arm", result)
        result = self.assert_valid(backend("s", pack(g2_request(2))))
        self.assertEqual(result["agent2act"]["status"], "planning_exhausted")
        backend.on_session_close("s")
        directory = self.sessions()[-1]
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None, 60)
        record = self.record(directory)
        self.assertEqual(record["final_state"], "degraded")
        self.assertEqual([event["reason"] for event in record["events"] if event["kind"] == "degraded"],
                         ["answer_deadline"])
        self.assertTrue(record["process"]["forced"])
        self.assertTrue(record["process"]["group_exited"])

    def test_a_crashed_episode_never_produces_an_error_reply(self):
        backend = self.backend("crash", answer_budget_s=20.)
        for stamp in range(1, 4):
            self.assert_valid(backend("s", pack(g2_request(stamp))))
        backend.on_session_close("s")
        directory = self.sessions()[-1]
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None)
        record = self.record(directory)
        self.assertEqual(record["final_state"], "degraded")
        self.assertEqual(record["counts"]["terminal_replies"], 2)

    def test_frames_during_a_slow_start_get_relay_holds_and_are_not_forwarded(self):
        backend = self.backend("act", fake_args=("--startup-delay-s", "2"))
        result = self.assert_valid(backend("s", pack(g2_request(1))))
        self.assertIn("left_arm", result)
        directory = self.sessions()[-1]
        self.wait_for(lambda: (self.record(directory).get("launch") or {}).get("seconds") is not None)
        self.assert_valid(backend("s", pack(g2_request(2))))
        backend.on_session_close("s")
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None)
        record = self.record(directory)
        self.assertEqual((record["counts"]["startup_holds"], record["counts"]["forwarded"]), (1, 1))

    def test_a_resent_request_gets_the_same_answer_without_reaching_the_episode(self):
        backend = self.backend("act", fake_args=("--steps", "3"), answer_budget_s=20.)
        frame = pack(g2_request(1))
        first = backend("s", frame)
        self.assertEqual(backend("s", frame), first)
        self.assert_valid(backend("s", pack(g2_request(2))))
        backend.on_session_close("s")
        directory = self.sessions()[-1]
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None)
        record = self.record(directory)
        self.assertEqual((record["counts"]["resends"], record["counts"]["forwarded"]), (1, 2))
        self.assertEqual(json.loads((directory / "fake.json").read_text())["requests"], 2)

    def test_unknown_robot_is_refused_with_the_main_isaac_termination_and_starts_nothing(self):
        backend = self.backend("act")
        payload = robot_request("x_sim", "mystery", arm_dof=6)
        for stamp in (1, 2):
            payload["params"]["timestamps"]["states"] = stamp
            result = self.assert_valid(backend("s", pack(payload)))
            self.assertEqual(result["agent2act"]["termination_reason"], "no_valid_hold")
            self.assertFalse({"left_arm", "right_arm", "left_effector", "right_effector"} & set(result))
        backend.on_session_close("s")
        directory = self.sessions()[-1]
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None)
        record = self.record(directory)
        self.assertTrue(record["route"]["refused"])
        self.assertEqual(record["route"]["runtime"], "isaac")
        self.assertEqual((record["counts"]["refused_replies"], record["counts"]["relay_holds"]), (2, 0))
        self.assertIsNone(record["process"])
        self.assertFalse((directory / "fake.json").exists())

    def test_a_known_robot_this_agent_does_not_serve_gets_its_runtime_terminal_reply(self):
        backend = self.backend("act", enabled=("g2_omnipicker",))
        rubik = robot_request("g2a_sim", "wuji", width=20, action_contract={"version": 1}, task_progress=[])
        self.assertEqual(self.assert_valid(backend("r", pack(rubik))), {"episode_done": True})
        libuipc = robot_request("g2a_sim", "wuji", width=20, task_progress=[])
        for name in ("head", "hand_left", "hand_right"):
            libuipc["params"]["images"][name].pop("calibration")
            libuipc["params"]["images"].pop(name + "_depth")
        self.assertIn("left_arm", self.assert_valid(backend("u", pack(libuipc))))  # libuipc needs actions
        arx = robot_request("arx_sim", "arx_gripper", arm_dof=6)
        self.assertIn("agent2act", self.assert_valid(backend("a", pack(arx))))
        self.wait_for(lambda: len(self.sessions()) == 3)
        routes = [self.record(directory)["route"] for directory in self.sessions()]
        self.assertEqual([(item["embodiment"], item["runtime"]) for item in routes],
                         [("g2_crsb_wuji_mujoco", "mujoco"), ("g2_crsb_wuji_libuipc", "libuipc"), ("arx", "isaac")])

    def test_the_route_probe_fails_loudly_for_a_robot_this_agent_does_not_serve(self):
        backend = self.backend("act", enabled=("g2_omnipicker",))
        with self.assertRaisesRegex(ValueError, "hosted_probe_embodiment_not_served"):
            backend(PROBE_SESSION, pack(robot_request("arx_sim", "arx_gripper", arm_dof=6)))
        self.assertFalse((self.runs / "auriga_t").exists())

    def test_a_second_episode_after_episode_done_gets_a_fresh_episode_process(self):
        backend = self.backend("act", fake_args=("--steps", "2"), answer_budget_s=20.)
        for episode in (0, 1):
            for stamp in (1, 2):
                result = self.assert_valid(backend("s", pack(g2_request(10 * episode + stamp, episode_idx=episode))))
                self.assertNotIn("agent2act", result)
            self.assert_valid(backend("s", pack(g2_request(10 * episode + 3, done=True, episode_idx=episode))))
        # Same key again after episode_done (a runtime that keeps episode_idx): still the next episode.
        result = self.assert_valid(backend("s", pack(g2_request(31, episode_idx=1))))
        self.assertNotIn("agent2act", result)
        backend.on_session_close("s")
        directory = self.sessions()[-1]
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None, 60)
        record = self.record(directory)
        self.assertEqual(len(self.sessions()), 1)
        self.assertEqual(record["counts"]["episodes"], 3)
        self.assertEqual([entry["directory"] for entry in record["episodes"]], [".", "episode-002", "episode-003"])
        self.assertEqual([entry["key"] for entry in record["episodes"]],
                         [["pick_block_color", 0], ["pick_block_color", 1], ["pick_block_color", 1]])
        self.assertEqual([event["reason"] for event in record["events"] if event["kind"] == "next_episode"],
                         ["after_episode_done", "after_episode_done"])
        fakes = [json.loads((directory / entry["directory"] / "fake.json").read_text()) for entry in record["episodes"]]
        self.assertEqual([fake["terminal"].get("source") for fake in fakes[:2]], ["official_episode_done"] * 2)
        self.assertEqual(len({fake["pid"] for fake in fakes}), 3)
        self.assertEqual([fake["requests"] for fake in fakes], [3, 3, 1])
        for entry in record["episodes"]:
            self.assertEqual(entry["process"]["exit_code"], 0)
            self.assertTrue(entry["process"]["group_exited"])
        # Each later episode started only after the previous process group had exited.
        self.assertEqual([entry["launch"]["previous_still_running"] for entry in record["episodes"]], [False] * 3)
        self.assertEqual(record["counts"]["terminal_replies"], 0)

    def test_a_new_episode_key_mid_episode_retires_the_running_process(self):
        backend = self.backend("act", fake_args=("--steps", "5"), answer_budget_s=20.)
        for stamp in (1, 2):
            self.assert_valid(backend("s", pack(g2_request(stamp))))
        result = self.assert_valid(backend("s", pack(g2_request(3, episode_idx=7))))
        self.assertNotIn("agent2act", result)
        backend.on_session_close("s")
        directory = self.sessions()[-1]
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None, 60)
        record = self.record(directory)
        self.assertEqual([event["reason"] for event in record["events"] if event["kind"] == "next_episode"],
                         ["episode_key_changed"])
        first, second = record["episodes"]
        self.assertEqual(first["final_state"], "linked")
        self.assertTrue(first["process"]["group_exited"])
        self.assertEqual(json.loads((directory / "episode-002" / "fake.json").read_text())["requests"], 1)

    def test_agent_exit_kills_episode_groups_that_outlive_the_finalizers(self):
        backend = self.backend("silent", answer_budget_s=1.)
        backend("s", pack(g2_request(1)))  # a startup hold or the relay's hold; the episode never answers
        self.wait_for(lambda: backend._episodes and backend._episodes[-1].process is not None)
        episode = backend._episodes[-1]
        self.assertTrue(episode.group_alive())
        self.assertFalse(backend.close(timeout_s=0.))  # the finalizer is still in its exit grace
        self.assertEqual(backend.kill_remaining(), [episode.process.pid])
        self.wait_for(lambda: not episode.group_alive())

    def test_failures_inside_the_relay_still_answer(self):
        def broken(*args):
            raise RuntimeError("render exploded")
        backend = self.backend("act")
        backend.renderer = broken
        self.assertIn("agent2act", self.assert_valid(backend("s", pack(g2_request(1)))))
        self.assertEqual(backend("s", b"\xc1 not msgpack"), replies.TERMINATION_BYTES)
        backend._frame = lambda *args: (_ for _ in ()).throw(RuntimeError("bug"))
        self.assert_valid(backend("s", pack(g2_request(3))))
        backend.on_session_close("late")  # unknown id: a no-op

    def test_a_new_session_id_supersedes_the_open_one_and_closed_ids_never_restart(self):
        backend = self.backend("act", fake_args=("--steps", "1"))
        self.assert_valid(backend("a", pack(g2_request(1))))
        self.assert_valid(backend("b", pack(g2_request(1))))
        self.wait_for(lambda: self.record(self.sessions()[0])["closed_at"] is not None)
        self.assertEqual(self.record(self.sessions()[0])["close_reason"], "superseded")
        backend.on_session_close("b")
        self.assert_valid(backend("b", pack(g2_request(2))))
        self.assertEqual(len(self.sessions()), 2)

    def test_a_session_id_reopened_by_the_platform_starts_a_fresh_episode(self):
        # robocoliseum.ai reuses one session id for an agent's consecutive cases: session_close, then
        # session_open with the same id, which the official client puts back into active_sessions.
        backend = self.backend("act", fake_args=("--steps", "1"))
        backend.tunnel = SimpleNamespace(active_sessions={"s"})
        self.assert_valid(backend("s", pack(g2_request(1))))
        self.assert_valid(backend("s", pack(g2_request(9, done=True))))
        backend.tunnel.active_sessions.discard("s")
        backend.on_session_close("s")
        self.wait_for(lambda: self.record(self.sessions()[0])["closed_at"] is not None)
        self.assert_valid(backend("s", pack(g2_request(2))))  # late frame before the reopen: no new episode
        self.assertEqual(len(self.sessions()), 1)
        backend.tunnel.active_sessions.add("s")
        self.assert_valid(backend("s", pack(g2_request(1))))
        self.assertEqual(len(self.sessions()), 2)
        self.assertEqual(self.record(self.sessions()[-1])["counts"]["frames"], 1)


class LateFrameTests(unittest.TestCase):
    """Frames stamped by the simulator long before they arrived (observed online: 13.6 MB frames 200-400 s late)."""

    backend, sessions, record = SessionLifecycleTests.backend, SessionLifecycleTests.sessions, SessionLifecycleTests.record
    wait_for, assert_valid = SessionLifecycleTests.wait_for, SessionLifecycleTests.assert_valid

    def linked(self, backend, session="s"):
        """A timely first frame (it also tells the skew guard the clocks agree); returns the session directory."""
        self.assert_valid(backend(session, pack(late_request(.1))))
        directory = self.sessions()[-1]
        self.wait_for(lambda: (self.record(directory).get("launch") or {}).get("seconds") is not None)
        return directory

    def test_by_default_a_frame_older_than_the_limit_is_forwarded_with_the_static_deadlines(self):
        # A resend keeps its first stamp (corobotpolicy act(): one payload, retried), and the main Isaac client may
        # wait without a timeout: the stamp alone does not prove the simulator gave up.
        backend = self.backend("act", fake_args=("--steps", "3"), answer_budget_s=20.)
        self.linked(backend, "a")
        backend("a", pack(late_request(.1)))
        self.assert_valid(backend("b", pack(late_request(300.))))   # a new session, a frame with an old stamp
        directory = self.sessions()[-1]
        self.wait_for(lambda: (self.record(directory).get("launch") or {}).get("seconds") is not None)
        self.assertNotIn("agent2act", self.assert_valid(backend("b", pack(late_request(250.)))))
        backend.on_session_close("b")
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None)
        record = self.record(directory)
        self.assertEqual((record["counts"]["stale_holds"], record["counts"]["episodes"]), (0, 1))
        self.assertGreaterEqual(record["counts"]["episode_replies"], 1)
        self.assertNotIn("capped", record["frame_notes"][-1])  # too late to meet: the static deadlines
        self.assertGreaterEqual(record["frame_delay"]["max_delay_s"], 249.)

    def test_opt_in_a_stale_first_frame_gets_a_hold_at_once_launches_nothing_and_a_resend_still_answers(self):
        backend = self.backend("act", fake_args=("--steps", "3"), answer_budget_s=20., stale_frame_hold=True,
                               sim_stamp_skew_s=0.)
        frame = pack(late_request(300.))
        started = time.monotonic()
        first = backend("s", frame)
        self.assertLess(time.monotonic() - started, 1.)
        self.assertIn("left_arm", self.assert_valid(first))
        self.assertTrue(self.assert_valid(first)["need_depth"])   # unchanged: the hold keeps depth on
        directory = self.sessions()[-1]
        record = self.record(directory)
        self.assertEqual((record["counts"]["stale_holds"], record["counts"]["episodes"]), (1, 0))
        self.assertIsNone(record["launch"])
        self.assertEqual(backend._episodes, [])
        self.assertEqual([event["kind"] for event in record["events"]].count("stale_frame"), 1)
        # The simulator resending the same request (same digest): the same answer, still nothing launched.
        self.assertEqual(backend("s", frame), first)
        self.assertEqual(backend._episodes, [])
        # The next timely frame launches a fresh episode, which then answers.
        self.assert_valid(backend("s", pack(late_request(1.))))
        self.wait_for(lambda: (self.record(directory).get("launch") or {}).get("seconds") is not None)
        self.assertNotIn("agent2act", self.assert_valid(backend("s", pack(late_request(.5)))))
        backend.on_session_close("s")
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None)
        record = self.record(directory)
        self.assertEqual((record["counts"]["episodes"], record["counts"]["resends"]), (1, 1))
        self.assertEqual(json.loads((directory / "fake.json").read_text())["requests"],
                         record["counts"]["forwarded"])
        notes = record["frame_notes"]
        self.assertEqual([note["kind"] for note in notes[:2]], ["relay_hold:stale_frame", "resend"])
        self.assertGreaterEqual(notes[0]["delay_s"], 299.)
        self.assertEqual(notes[0]["bytes"], len(frame))
        self.assertEqual(record["frame_delay"]["stale"], 1)
        self.assertGreaterEqual(record["frame_delay"]["max_delay_s"], 299.)

    def test_opt_in_a_stale_frame_mid_episode_is_not_forwarded_and_the_episode_continues(self):
        backend = self.backend("act", fake_args=("--steps", "5"), answer_budget_s=20., stale_frame_hold=True)
        directory = self.linked(backend)
        self.assertNotIn("agent2act", self.assert_valid(backend("s", pack(late_request(.1)))))
        forwarded = backend._current.record["counts"]["forwarded"]
        started = time.monotonic()
        self.assertIn("left_arm", self.assert_valid(backend("s", pack(late_request(150.)))))
        self.assertLess(time.monotonic() - started, 1.)
        self.assertEqual(backend._current.record["counts"]["forwarded"], forwarded)
        self.assertEqual(backend._current.state, "linked")
        self.assertNotIn("agent2act", self.assert_valid(backend("s", pack(late_request(.1)))))
        # A done notice is forwarded however late it is (it ends the episode, no model call).
        self.assert_valid(backend("s", pack(late_request(150., done=True))))
        backend.on_session_close("s")
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None)
        record = self.record(directory)
        self.assertEqual(record["counts"]["stale_holds"], 1)
        self.assertEqual(record["counts"]["forwarded"], forwarded + 2)
        self.assertEqual(record["counts"]["episodes"], 1)
        fake = json.loads((directory / "fake.json").read_text())
        self.assertEqual(fake["requests"], record["counts"]["forwarded"])
        self.assertEqual(fake["terminal"]["source"], "official_episode_done")

    def test_opt_in_a_stale_hold_for_the_next_episode_carries_no_effector_rows_of_the_previous_one(self):
        backend = self.backend("act", fake_args=("--steps", "5"), answer_budget_s=20., stale_frame_hold=True)
        self.linked(backend)
        self.assert_valid(backend("s", pack(late_request(.1))))
        session = backend._current
        width = session.dims["effector_width"]
        session.last_episode_reply = {"result": {"left_effector": [[.77] * width], "right_effector": [[.77] * width]}}
        same = self.assert_valid(backend("s", pack(late_request(150.))))
        self.assertEqual(same["left_effector"], [[.77] * width])   # the running episode's last row, as before
        key = session.episode_key[1]
        fresh = late_request(150., episode_idx=(key + 1) if isinstance(key, int) else 99)
        reply = self.assert_valid(backend("s", pack(fresh)))
        width_rows = fresh["params"]["states"]["gripper_states"]
        self.assertEqual(reply["left_effector"], [width_rows[:width]])  # measured, not the previous episode's row
        self.assertEqual(session.record["events"][-1]["next_episode"], True)
        self.assertEqual(session.episode_number, 1)                    # nothing launched for the stale frame

    def test_a_late_frame_asks_for_the_keepalive_earlier_and_the_hold_is_not_model_silence(self):
        backend = self.backend("stall", answer_budget_s=6., sim_stamp_skew_s=0.)
        directory = self.linked(backend)
        self.assert_valid(backend("s", pack(late_request(.1))))      # a keepalive hold after the full 6 s
        session = backend._current
        holds = list(session.recent_holds)
        started = time.monotonic()
        # 108 s late: 120 - 108 - 5 margin - 3 s for the keepalive answer = request at 4 s (static: 6 s)
        self.assert_valid(backend("s", pack(late_request(108.))))
        elapsed = time.monotonic() - started
        self.assertGreaterEqual(elapsed, 3.5)
        self.assertLess(elapsed, 5.5)
        self.assertEqual(session.state, "linked")
        self.assertEqual(list(session.recent_holds), holds)           # not counted towards MODEL_SILENT
        backend.on_session_close("s")
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None)
        record = self.record(directory)
        self.assertTrue(record["frame_notes"][-1]["capped"])
        self.assertEqual(record["frame_delay"]["capped"], 1)
        self.assertEqual(record["counts"]["model_silent_warnings"], 0)

    def test_a_late_frame_to_an_unresponsive_episode_keeps_the_static_grace_before_the_relay_hold(self):
        backend = self.backend("silent", answer_budget_s=6., sim_stamp_skew_s=0.)
        started = time.monotonic()
        result = self.assert_valid(backend("s", pack(late_request(108.))))   # keepalive request at 4 s, hold at 5 s
        elapsed = time.monotonic() - started
        self.assertIn("left_arm", result)
        self.assertGreaterEqual(elapsed, 4.5)       # hard - soft = hard_grace_s (1 s in these tests), not less
        self.assertLess(elapsed, 6.)
        backend.on_session_close("s")
        directory = self.sessions()[-1]
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None, 60)
        self.assertEqual([event["reason"] for event in self.record(directory)["events"] if event["kind"] == "degraded"],
                         ["answer_deadline"])

    def test_a_simulator_clock_behind_ours_changes_nothing(self):
        # Every frame 150 s "late" (a skewed clock): no frame was ever close to its stamp, so the stamps are ignored,
        # even with the stale hold switched on; the episode launches and answers as with the switches off.
        backend = self.backend("act", fake_args=("--steps", "3"), answer_budget_s=20., stale_frame_hold=True)
        self.assert_valid(backend("s", pack(late_request(150.))))
        directory = self.sessions()[-1]
        self.wait_for(lambda: (self.record(directory).get("launch") or {}).get("seconds") is not None)
        self.assertNotIn("agent2act", self.assert_valid(backend("s", pack(late_request(150.)))))
        backend.on_session_close("s")
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None)
        record = self.record(directory)
        self.assertEqual((record["counts"]["stale_holds"], record["counts"]["episodes"]), (0, 1))
        self.assertEqual(record["frame_delay"]["stamp_skewed"], record["counts"]["frames"])
        self.assertEqual(record["frame_delay"]["stamped"], 0)

    def test_timely_frames_get_the_same_bytes_and_counts_with_the_switches_on_and_off(self):
        frames = [pack(late_request(.1)) for _ in range(3)] + [pack(late_request(.1, done=True))]
        results = []
        for switch in (True, False):
            backend = self.backend("act", fake_args=("--steps", "2"), answer_budget_s=20., sim_stamp_deadline=switch,
                                   stale_frame_hold=switch)
            replies_, directory = [backend("s", frames[0])], self.sessions()[-1]
            self.wait_for(lambda: (self.record(directory).get("launch") or {}).get("seconds") is not None)
            replies_ += [backend("s", frame) for frame in frames[1:]]
            backend.on_session_close("s")
            self.wait_for(lambda: self.record(directory)["closed_at"] is not None)
            results.append((replies_, self.record(directory)["counts"]))
        self.assertEqual(results[0][0], results[1][0])
        self.assertEqual(results[0][1], results[1][1])

    def test_late_frames_log_frame_late_rate_limited_and_are_summarised(self):
        backend = self.backend("act", fake_args=("--steps", "5"), answer_budget_s=20.)
        updates = []
        backend.on_frame_delay_update = lambda: updates.append(backend.frame_delay_summary())
        self.assert_valid(backend("s", pack(late_request(.1))))
        with self.assertLogs("auriga.robocoliseum_hosted", "WARNING") as logs:
            self.assert_valid(backend("s", pack(late_request(30.))))
            self.assert_valid(backend("s", pack(late_request(40.))))
        self.assertEqual(sum("FRAME_LATE" in line for line in logs.output), 1)
        self.assertEqual(updates, [])  # agent.json is not rewritten on the frame thread
        summary = backend.frame_delay_summary()
        self.assertEqual((summary["frames"], summary["stamped"], summary["late"]), (3, 3, 2))
        self.assertGreaterEqual(summary["max_delay_s"], 39.)
        self.assertGreaterEqual(summary["p95_delay_s"], 39.)
        self.assertEqual(summary["late_threshold_s"], 20.)
        directory = self.sessions()[-1]
        backend.on_session_close("s")
        self.wait_for(lambda: self.record(directory)["closed_at"] is not None)
        self.wait_for(lambda: len(updates) == 1)  # once the session was finalized
        record = self.record(directory)
        self.assertEqual([round(note["delay_s"]) for note in record["frame_notes"]], [0, 30, 40])
        self.assertTrue(all(note["bytes"] > 0 for note in record["frame_notes"]))
        self.assertEqual(record["frame_delay"]["late"], 2)
        self.assertEqual([event["kind"] for event in record["events"]].count("frame_late"), 1)
        # A late frame is answered normally: 30 s and 40 s change no deadline at a 20 s budget.
        self.assertEqual((record["counts"]["stale_holds"], record["frame_delay"]["capped"]), (0, 0))


PROFILES = ROOT / "configs/robocoliseum-submission-s2-profiles.json"


def genie_corobot():
    """The official Newton CoRobot parser (Genie v37 ``geniesim_benchmark/newton/corobot.py``), or None."""
    if not GENIE:
        return None
    import importlib.util
    path = Path(GENIE) / "source/geniesim_benchmark/src/geniesim_benchmark/newton/corobot.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("genie_newton_corobot", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses resolve their module while the file executes
    try:
        spec.loader.exec_module(module)
    except ImportError:
        sys.modules.pop(spec.name, None)
        return None
    return module


class HoldOnlyPolicyTests(unittest.TestCase):
    """hosted_hold_only (Newton wok_flip): no episode, every frame a long hold of the request's measured joints."""

    def test_the_shipped_profiles_make_only_newton_hold_only_and_keep_it_out_of_the_auriga_config(self):
        from auriga.apps.robocoliseum_hosted.episode import hold_only_profiles, profile_rc
        found = hold_only_profiles(PROFILES)
        self.assertEqual(sorted(found), ["g2_crsb_wuji_newton"])
        self.assertEqual(found["g2_crsb_wuji_newton"]["rows"], 75)   # bfda3df0's longest chunk through the tunnel
        self.assertEqual(found["g2_crsb_wuji_newton"]["tasks"], ["wok_flip"])
        self.assertIn("bfda3df0", found["g2_crsb_wuji_newton"]["reason"])
        self.assertEqual(EMBODIMENTS["g2_crsb_wuji_newton"]["runtime"], "newton")
        self.assertFalse([key for key in profile_rc(PROFILES, "g2_crsb_wuji_newton") if key.startswith("hosted_")])
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            from rc2_submission_overrides import overrides_for
        finally:
            sys.path.remove(str(ROOT / "scripts"))
        overrides, _ = overrides_for("g2_crsb_wuji_newton")
        self.assertFalse([key for key in overrides if key.startswith("hosted_")])
        self.assertEqual(hold_only_profiles(None), {})

    def test_invalid_hold_only_values_refuse_the_agent(self):
        from auriga.apps.robocoliseum_hosted.episode import hold_only_profiles
        from auriga.core.config import ConfigError
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profiles.json"
            for profile, error in (({"hosted_hold_only": "yes"}, "hosted_hold_only_must_be_boolean"),
                                   ({"hosted_hold_only": True, "hosted_hold_rows": 0}, "hosted_hold_rows_out_of_range"),
                                   ({"hosted_hold_only": True, "hosted_hold_rows": 601}, "hosted_hold_rows_out_of_range"),
                                   ({"hosted_hold_only": True, "hosted_hold_rows": 100.}, "hosted_hold_rows_out_of_range"),
                                   ({"hosted_hold_only": True, "hosted_hold_tasks": "wok_flip"}, "hosted_hold_tasks"),
                                   ({"hosted_hold_only": True, "hosted_hold_tasks": []}, "hosted_hold_tasks"),
                                   ({"hosted_hold_only": True, "hosted_hold_tasks": [""]}, "hosted_hold_tasks")):
                path.write_text(json.dumps({"profiles": {"g2_crsb_wuji_newton": {**profile, "robocoliseum": {}}}}))
                with self.assertRaisesRegex(ConfigError, error):
                    hold_only_profiles(path)
                settings = Settings(base_config=Path(tmp), native_root=Path(tmp), runs_root=Path(tmp), profiles=path)
                with self.assertRaisesRegex(ConfigError, error):
                    HostedBackend(settings, tasks=TaskIndex(), renderer=fake_renderer)
            path.write_text(json.dumps({"profiles": {"x": {"hosted_hold_only": False, "robocoliseum": {}},
                                                     "y": {"hosted_hold_only": True, "robocoliseum": {}}}}))
            self.assertEqual(hold_only_profiles(path), {"y": {"rows": 100, "reason": None, "tasks": None}})

    def test_the_hold_repeats_the_measured_arms_and_effectors_over_every_row(self):
        payload = newton_request()
        arms, grippers = payload["params"]["states"]["arm_joint_states"], payload["params"]["states"]["gripper_states"]
        reply = replies.hold(payload, arm_dof=7, effector_width=20, rows=100)["result"]
        self.assertEqual(reply["left_arm"], {"kind": "JOINT_ABS", "values": [arms[:7]] * 100})
        self.assertEqual(reply["right_arm"]["values"], [arms[7:]] * 100)
        self.assertEqual(reply["left_effector"], [grippers[:20]] * 100)
        self.assertEqual(reply["right_effector"], [grippers[20:]] * 100)
        self.assertFalse({"waist", "head", "wheels", "error", "episode_done"} & set(reply))
        with self.assertRaises(ValueError):
            replies.hold(payload, rows=0)

    @unittest.skipUnless(GENIE, "AURIGA_GENIE36_ROOT (Genie v37 checkout with the Newton runner) is required")
    def test_the_official_newton_parser_accepts_the_hold_as_100_steps_at_the_measured_joints(self):
        corobot = genie_corobot()
        if corobot is None:
            self.skipTest("the Genie Newton corobot module is unavailable (missing or not importable here)")
        groups = corobot.WUJI_GROUPS
        payload = newton_request()
        states = payload["params"]["states"]
        measured = dict(zip(groups.left_arm + groups.right_arm + groups.left_effector + groups.right_effector,
                            states["arm_joint_states"] + states["gripper_states"]))
        controllable = groups.left_arm + groups.right_arm + groups.left_effector + groups.right_effector
        raw = replies.pack(replies.hold(payload, arm_dof=7, effector_width=20, rows=100))
        chunk = corobot.parse_result(unpack(raw), controllable_joints=controllable, held_positions=measured,
                                     initial_positions=measured)
        self.assertFalse(chunk.server_episode_done)
        self.assertEqual(len(chunk.targets), 100)
        self.assertTrue(all(target == measured for target in chunk.targets))

    def backend(self, renderer, **overrides):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name)
        command = (sys.executable, str(FAKE), "--port", "{port}", "--record", "{run_dir}/fake.json",
                   "--mode", "act", "--steps", "2")
        settings = Settings(base_config=Path(tmp.name), native_root=Path(tmp.name), runs_root=self.runs,
                            slot="auriga_t", port=random.randint(20000, 40000), port_span=50, answer_budget_s=20.,
                            min_answer_s=.2, hard_grace_s=1., exit_grace_s=5., episode_command=command,
                            profiles=PROFILES, **overrides)
        backend = HostedBackend(settings, tasks=TaskIndex([("g2crsbwuji_dexmanip_wok_flip", "wok_flip")]),
                                renderer=renderer)
        self.addCleanup(backend.close, 30)
        return backend

    def test_a_newton_session_launches_nothing_and_holds_every_frame_while_other_robots_still_launch(self):
        rendered = []

        def renderer(settings, embodiment, runtime, task, session_dir, port):
            rendered.append(embodiment)
            return fake_renderer(settings, embodiment, runtime, task, session_dir, port)

        backend = self.backend(renderer)
        rows = backend.hold_only["g2_crsb_wuji_newton"]["rows"]
        replies_seen = []
        # The measured joints drift (gravity sag) within each episode; the hold stays at the episode's first frame.
        for stamp, episode, pinned in ((1, 0, .1), (2, 0, .1), (3, 0, .1), (4, 1, .4), (5, 1, .4)):
            payload = newton_request(stamp, episode_idx=episode)
            payload["params"]["states"]["arm_joint_states"][0] = stamp / 10
            payload["params"]["states"]["gripper_states"][0] = stamp / 100
            started = time.monotonic()
            result = unpack(backend("wok", pack(payload)))["result"]
            self.assertLess(time.monotonic() - started, 1.)
            self.assertEqual(len(result["left_arm"]["values"]), rows)
            self.assertEqual({row[0] for row in result["left_arm"]["values"]}, {pinned})
            self.assertEqual({row[0] for row in result["left_effector"]}, {pinned / 10})
            self.assertEqual(len(result["right_effector"]), rows)
            self.assertEqual(len(result["right_effector"][0]), 20)
            replies_seen.append(result)
        backend.on_session_close("wok")
        directory = sorted((self.runs / "auriga_t").iterdir())[0]
        deadline = time.monotonic() + 20
        while json.loads((directory / "hosted-session.json").read_text())["closed_at"] is None:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.05)
        record = json.loads((directory / "hosted-session.json").read_text())
        self.assertEqual(rendered, [])
        self.assertEqual(record["route"]["embodiment"], "g2_crsb_wuji_newton")
        self.assertEqual(record["route"]["hold_only"]["rows"], rows)
        counts = record["counts"]
        self.assertEqual((counts["hold_only_replies"], counts["forwarded"], counts["relay_holds"],
                          counts["startup_holds"], counts["terminal_replies"], counts["episodes"]), (5, 0, 0, 0, 0, 2))
        self.assertEqual((counts["hold_only_reanchors"], counts["hold_only_pinned_unusable"]), (0, 0))
        self.assertEqual([(entry["key"], entry["policy"], entry["launch"], entry["process"])
                          for entry in record["episodes"]],
                         [(["wok_flip", 0], "hold_only", None, None), (["wok_flip", 1], "hold_only", None, None)])
        self.assertEqual(record["episodes"][0]["task_resolution"]["task"], "g2crsbwuji_dexmanip_wok_flip")
        self.assertEqual(record["final_state"], "hold_only")
        self.assertEqual([event["kind"] for event in record["events"]], ["hold_only_policy", "next_episode"])
        self.assertEqual({note["kind"] for note in record["frame_notes"]}, {"hold_only"})
        self.assertFalse(list(directory.rglob("fake.json")))
        # The same agent still launches an episode for another robot.
        for stamp in (1, 2):
            self.assertNotIn("agent2act", unpack(backend("g2", pack(g2_request(stamp))))["result"])
        self.assertEqual(rendered, ["g2_omnipicker"])
        backend.on_session_close("g2")
        other = sorted((self.runs / "auriga_t").iterdir())[-1]
        deadline = time.monotonic() + 30
        while json.loads((other / "hosted-session.json").read_text())["closed_at"] is None:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.05)
        record = json.loads((other / "hosted-session.json").read_text())
        self.assertEqual(record["counts"]["hold_only_replies"], 0)
        self.assertGreaterEqual(record["counts"]["episode_replies"], 1)
        self.assertNotIn("hold_only", record["route"])
        self.assertTrue((other / "fake.json").exists())

    def test_a_done_notice_ends_a_hold_only_episode_and_the_next_request_opens_another(self):
        backend = self.backend(lambda *args: self.fail("hold-only sessions render nothing"))
        backend("wok", pack(newton_request(1)))
        result = unpack(backend("wok", pack(newton_request(2, episode_done=True))))["result"]
        self.assertEqual(len(result["left_arm"]["values"]), 75)
        backend("wok", pack(newton_request(3)))  # same key after episode_done: the next episode
        session = backend._current
        self.assertEqual((session.state, session.episode_number, session.record["counts"]["hold_only_replies"]),
                         ("hold_only", 2, 3))
        self.assertEqual([event.get("reason") for event in session.record["events"] if event["kind"] == "next_episode"],
                         ["after_episode_done"])

    def test_a_frame_without_a_usable_state_gets_the_pinned_hold_and_a_first_one_the_relay_terminal(self):
        backend = self.backend(lambda *args: self.fail("hold-only sessions render nothing"))
        first = unpack(backend("wok", pack(newton_request(1))))
        broken = newton_request(2)
        broken["params"]["states"]["arm_joint_states"][3] = float("nan")
        self.assertEqual(unpack(backend("wok", pack(broken))), first)
        del broken["params"]["states"]["gripper_states"]
        self.assertEqual(unpack(backend("wok", pack(broken))), first)
        counts = backend._current.record["counts"]
        self.assertEqual((counts["hold_only_replies"], counts["hold_only_pinned_unusable"], counts["relay_holds"],
                          counts["terminal_replies"]), (3, 2, 0, 0))
        # A first frame without a usable state has nothing to hold: the relay's answer (Newton: terminal-only).
        unusable = newton_request(1)
        unusable["params"]["states"]["arm_joint_states"] = []
        self.assertEqual(unpack(backend("wok2", pack(unusable))), {"result": {"episode_done": True}})
        counts = backend._current.record["counts"]
        self.assertEqual((counts["hold_only_replies"], counts["terminal_replies"]), (0, 1))

    def test_a_large_move_of_the_measured_arms_retakes_the_hold(self):
        backend = self.backend(lambda *args: self.fail("hold-only sessions render nothing"))
        values = lambda raw: {row[0] for row in unpack(raw)["result"]["right_arm"]["values"]}  # noqa: E731
        start = newton_request(1)
        start["params"]["states"]["arm_joint_states"][7] = .5
        self.assertEqual(values(backend("wok", pack(start))), {.5})
        moved = newton_request(2)
        moved["params"]["states"]["arm_joint_states"][7] = .7    # under HOLD_REANCHOR_RAD: still pinned
        self.assertEqual(values(backend("wok", pack(moved))), {.5})
        moved["params"]["states"]["arm_joint_states"][7] = .8    # a reset the episode key did not show
        self.assertEqual(values(backend("wok", pack(moved))), {.8})
        session = backend._current
        self.assertEqual((session.record["counts"]["hold_only_reanchors"], session.episode_number), (1, 1))
        self.assertEqual([event["kind"] for event in session.record["events"]].count("hold_only_reanchor"), 1)

    def test_another_task_routed_to_the_hold_only_robot_is_served_as_usual(self):
        rendered = []

        def renderer(settings, embodiment, runtime, task, session_dir, port):
            rendered.append((embodiment, task))
            return fake_renderer(settings, embodiment, runtime, task, session_dir, port)

        backend = self.backend(renderer)
        for stamp in (1, 2):
            backend("cup", pack(newton_request(stamp, task_name="cover_cup_lid")))
        session = backend._current
        self.assertIsNone(session.hold_only)
        self.assertEqual(session.record["counts"]["hold_only_replies"], 0)
        self.assertGreaterEqual(session.record["counts"]["forwarded"], 1)   # the launched episode answered
        self.assertEqual([event["kind"] for event in session.record["events"]][0], "hold_only_task_mismatch")
        self.assertEqual([embodiment for embodiment, _ in rendered], ["g2_crsb_wuji_newton"])

    def test_a_stale_frame_of_a_hold_only_session_gets_the_pinned_hold_and_its_episode_boundary(self):
        from auriga.apps.robocoliseum_hosted.session import FrameClock
        backend = self.backend(lambda *args: self.fail("hold-only sessions render nothing"), stale_frame_hold=True)
        first = unpack(backend("wok", pack(newton_request(1))))
        session = backend._current
        drifted = newton_request(2)
        drifted["params"]["states"]["arm_joint_states"][0] = .05
        clock = FrameClock("ok", delay_s=500., raw_s=500.)
        self.assertEqual(unpack(session.stale_hold(drifted, clock)), first)
        self.assertEqual(len(first["result"]["left_arm"]["values"]), 75)
        fresh = newton_request(3, episode_idx=1)
        fresh["params"]["states"]["arm_joint_states"][0] = .3
        result = unpack(session.stale_hold(fresh, clock))["result"]
        self.assertEqual({row[0] for row in result["left_arm"]["values"]}, {.3})
        counts = session.record["counts"]
        self.assertEqual((counts["stale_holds"], counts["hold_only_replies"], counts["relay_holds"],
                          counts["episodes"]), (2, 3, 0, 2))



WBC_FIRST_REQUEST = Path(__file__).with_name("fixtures") / "robocoliseum_hosted/f3ec77e1_wbc_open_the_door_first_request.json"


def recorded_wbc_request():
    """(request, provenance): job f3ec77e1's first request of a wbc session (open_the_door, image 48ee4a5) from its
    replay package, with blank image payloads of the recorded sizes (the package keeps no image data)."""
    from PIL import Image
    import numpy as np
    recorded = json.loads(WBC_FIRST_REQUEST.read_text())
    params = deepcopy(recorded["params"])
    for record in params["images"].values():
        size = (record["width"], record["height"])
        if record["encoding"] == "RAW_UINT16":
            record["image_data"] = np.full(size[::-1], 1000, dtype="<u2").tobytes()
        else:
            buffer = io.BytesIO()
            Image.new("RGB", size, "gray").save(buffer, format="JPEG")
            record["image_data"] = buffer.getvalue()
    return {"method": "infer", "params": params}, recorded["_source"]


class RecordedWbcRequestTests(unittest.TestCase):
    """Job f3ec77e1 routed wbc sessions to the arms-only wbc overlay, whose robot notes tell the model the base
    cannot move, and the model never moved it. The recorded first request, through
    HostedBackend with the deployment's config, profiles and host guard, now launches with base control."""

    def test_the_recorded_request_routes_to_base_control_by_default(self):
        payload, source = recorded_wbc_request()
        self.assertEqual(source["recorded_routing"]["embodiment"], "g2_crsb_90d_wbc")  # what f3ec77e1 chose
        self.assertEqual(source["recorded_routing"]["basis"], "chassis_states")
        self.assertEqual(route(payload).embodiment, "g2_crsb_90d_wbc_chassis")
        self.assertEqual(route(payload, wbc_embodiment="g2_crsb_90d_wbc").embodiment, "g2_crsb_90d_wbc")

    def launch(self, without_chassis_states=False, **kw):
        """policy-config.json and hosted-session.json of the session the recorded request starts (fake episode)."""
        from test_robocoliseum_submission_host_guard import Layout
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        layout = Layout(tmp.name)
        command = (sys.executable, str(FAKE), "--port", "{port}", "--record", "{run_dir}/fake.json", "--mode", "act",
                   "--steps", "1")
        settings = Settings(base_config=ROOT / "configs/robocoliseum-submission-s2.json",
                            profiles=ROOT / "configs/robocoliseum-submission-s2-profiles.json",
                            native_root=stripped_native_root(layout.home / "deploy/genie-public-3.6", GENIE),
                            runs_root=layout.home / "runs", repo_root=episode_tree(layout.tree), host_file_guard=True,
                            slot="auriga_t", port=random.randint(20000, 40000), port_span=50, answer_budget_s=20.,
                            min_answer_s=.2, hard_grace_s=1., startup_timeout_s=30., exit_grace_s=5.,
                            episode_command=command, **kw)
        payload, _ = recorded_wbc_request()
        if without_chassis_states:
            payload["params"]["states"].pop("chassis_states")
        with layout.environ:
            backend = HostedBackend(settings)
            self.addCleanup(backend.close, 30)
            reply = unpack(backend("s-wbc", pack(payload)))
            self.assertIsInstance(reply.get("result"), dict)
            directory = next((settings.runs_root / "auriga_t").iterdir())
            deadline = time.monotonic() + 30
            while not (directory / "policy-config.json").exists() and time.monotonic() < deadline:
                time.sleep(.05)
            backend.on_session_close("s-wbc")
        record = json.loads((directory / "hosted-session.json").read_text())
        return json.loads((directory / "policy-config.json").read_text()), record

    @unittest.skipUnless(GENIE, "needs AURIGA_GENIE36_ROOT")
    def test_the_recorded_request_launches_with_base_control_and_no_unavailable_note(self):
        from auriga.core.config import Config
        from auriga.robot.backends.robocoliseum.embodiments import wbc
        from auriga.robot.backends.robocoliseum.embodiments.wbc_notes import mechanism_notes
        config, record = self.launch()
        self.assertEqual(record["route"], {"embodiment": "g2_crsb_90d_wbc_chassis", "runtime": "isaac",
                                           "basis": "chassis_states"})
        self.assertEqual(config["run"]["task"], "g2crsb90d_wbc_open_the_door")
        rc = Config.from_dict(config).robocoliseum
        self.assertEqual((rc.chassis_control, rc.chassis_engage_hold, rc.submission_compliance), (True, True, True))
        self.assertIn("robot_base_move", wbc.robot_note(rc))
        self.assertNotIn(wbc.CHASSIS_UNAVAILABLE_NOTE, wbc.robot_note(rc))
        self.assertNotIn(wbc.CHASSIS_UNAVAILABLE_NOTE, mechanism_notes(config["run"]["task"], rc))

    @unittest.skipUnless(GENIE, "needs AURIGA_GENIE36_ROOT")
    def test_without_chassis_states_the_task_preset_still_chooses_base_control(self):
        # classify sees finemanip (no chassis_states); refine_by_task moves it to the configured wbc variant.
        from auriga.core.config import Config
        config, record = self.launch(without_chassis_states=True)
        self.assertEqual(record["route"], {"embodiment": "g2_crsb_90d_wbc_chassis", "runtime": "isaac",
                                           "basis": "robot_type+ee_type+task_preset"})
        self.assertEqual(config["run"]["task"], "g2crsb90d_wbc_open_the_door")
        rc = Config.from_dict(config).robocoliseum
        self.assertEqual((rc.chassis_control, rc.chassis_engage_hold), (True, True))

    @unittest.skipUnless(GENIE, "needs AURIGA_GENIE36_ROOT")
    def test_the_arms_only_overlay_reproduces_the_f3ec77e1_configuration(self):
        from auriga.core.config import Config
        from auriga.robot.backends.robocoliseum.embodiments import wbc
        from auriga.robot.backends.robocoliseum.embodiments.wbc_notes import mechanism_notes
        config, record = self.launch(wbc_embodiment="g2_crsb_90d_wbc")
        self.assertEqual(record["route"]["embodiment"], "g2_crsb_90d_wbc")
        rc = Config.from_dict(config).robocoliseum
        self.assertEqual((rc.chassis_control, rc.chassis_engage_hold), (False, False))  # the online policy-config
        self.assertIn("stages that need the base somewhere else cannot pass", wbc.robot_note(rc))
        self.assertIn(wbc.CHASSIS_UNAVAILABLE_NOTE, mechanism_notes(config["run"]["task"], rc))


class DexLeverTests(unittest.TestCase):
    """Iteration 2 dex levers, both default off: --mujoco-timeout-s-per-row and --newton-first-stage."""

    def test_both_levers_are_off_by_default(self):
        from auriga.apps.robocoliseum_hosted.episode import dex_lever_overrides
        settings = Settings(base_config=ROOT, native_root=ROOT, runs_root=ROOT)
        self.assertEqual((settings.mujoco_timeout_s_per_row, settings.newton_first_stage), (None, False))
        rc = {"default_timeout_policy": "rows", "timeout_s_per_row": 1.0, "forward_segments": True}
        for runtime in ("isaac", "libuipc", "newton", "mujoco"):
            self.assertEqual(dex_lever_overrides(rc, settings, runtime), {})
        backend = HostedBackend(Settings(base_config=ROOT, native_root=ROOT, runs_root=ROOT, profiles=PROFILES),
                                tasks=TaskIndex(), renderer=fake_renderer)
        self.addCleanup(backend.close, 5)
        self.assertEqual((sorted(backend.hold_only), backend.first_stage), (["g2_crsb_wuji_newton"], ()))
        from auriga.core.config import RoboColiseumConfig
        self.assertFalse(RoboColiseumConfig().first_segment_only)

    def test_the_levers_override_only_their_runtime_and_check_their_preconditions(self):
        from auriga.apps.robocoliseum_hosted.episode import dex_lever_overrides
        from auriga.core.config import ConfigError
        settings = Settings(base_config=ROOT, native_root=ROOT, runs_root=ROOT, mujoco_timeout_s_per_row=2.5,
                            newton_first_stage=True)
        rc = {"default_timeout_policy": "rows", "timeout_s_per_row": 1.0, "forward_segments": True}
        self.assertEqual(dex_lever_overrides(rc, settings, "mujoco"), {"timeout_s_per_row": 2.5})
        self.assertEqual(dex_lever_overrides(rc, settings, "newton"), {"first_segment_only": True})
        self.assertEqual(dex_lever_overrides(rc, settings, "isaac"), {})
        with self.assertRaisesRegex(ConfigError, "requires_default_timeout_policy_rows"):
            dex_lever_overrides({**rc, "default_timeout_policy": "fixed"}, settings, "mujoco")
        with self.assertRaisesRegex(ConfigError, "requires_forward_segments"):
            dex_lever_overrides({**rc, "forward_segments": False}, settings, "newton")
        from dataclasses import replace
        with self.assertRaisesRegex(ConfigError, "out_of_range"):
            dex_lever_overrides(rc, replace(settings, mujoco_timeout_s_per_row=20.), "mujoco")
        backend = HostedBackend(replace(settings, profiles=PROFILES), tasks=TaskIndex(), renderer=fake_renderer)
        self.addCleanup(backend.close, 5)
        self.assertEqual((sorted(backend.hold_only), backend.first_stage), ([], ("g2_crsb_wuji_newton",)))

    def test_the_round1_levers_are_off_by_default_and_wuji_only(self):
        from dataclasses import replace
        from auriga.apps.robocoliseum_hosted.episode import dex_feature_overrides, dex_lever_overrides
        from auriga.core.config import ConfigError
        settings = Settings(base_config=ROOT, native_root=ROOT, runs_root=ROOT)
        self.assertEqual((settings.wuji_hand_preset, settings.dex_guidance, settings.dex_persist), (None, False, False))
        wuji = {"embodiment_profile": "g2_crsb_wuji", "forward_segments": True}
        other = {"embodiment_profile": "g2_crsb_90d", "forward_segments": True}
        for runtime in ("isaac", "libuipc", "newton", "mujoco"):
            self.assertEqual(dex_lever_overrides(wuji, settings, runtime), {})
        self.assertEqual(dex_feature_overrides(wuji, settings), {})
        on = replace(settings, wuji_hand_preset="pinch", dex_guidance=True, dex_persist=True)
        self.assertEqual(dex_lever_overrides(wuji, on, "isaac"),
                         {"hand_synergy_preset": "pinch", "s2_handling_guidance": "v1"})
        self.assertEqual(dex_lever_overrides(wuji, on, "mujoco"),
                         {"hand_synergy_preset": "pinch", "s2_handling_guidance": "v1"})
        self.assertEqual(dex_lever_overrides(wuji, on, "libuipc"),
                         {"hand_synergy_preset": "pinch", "s2_cloth_guidance": "v1"})
        self.assertEqual(dex_feature_overrides(wuji, on), {"persist_until_terminal": "v1"})
        for runtime in ("isaac", "libuipc"):
            self.assertEqual(dex_lever_overrides(other, on, runtime), {})
            self.assertEqual(dex_lever_overrides({}, on, runtime), {})
        self.assertEqual(dex_feature_overrides(other, on), {})
        with self.assertRaisesRegex(ConfigError, "hosted_wuji_hand_preset_unknown:ring"):
            dex_lever_overrides(wuji, replace(settings, wuji_hand_preset="ring"), "isaac")

    def test_the_rubik_timeout_covers_every_f3ec77e1_chunk(self):
        # f3ec77e1 Rubik: the last chunk of each of the 15 episodes (rows, online s per row); each ran past its
        # rows x 1.0 s timeout and the episode ended after it. 2.5 s per row covers all of them (cap 300 s).
        from auriga.core.config import RoboColiseumConfig
        from auriga.runtime.actions.robocoliseum import _rows_timeout
        last = [(109, 1.38), (62, 1.10), (98, 1.63), (60, 1.15), (76, 1.33), (75, 1.21), (109, 1.29), (88, 2.17),
                (91, 1.66), (124, 1.74), (87, 1.46), (78, 1.51), (122, 1.34), (142, 1.35), (92, 1.57)]
        old = RoboColiseumConfig(default_timeout_policy="rows", timeout_s_per_row=1.0)
        new = RoboColiseumConfig(default_timeout_policy="rows", timeout_s_per_row=2.5)
        self.assertTrue(all(_rows_timeout(old, rows) < rows * rate for rows, rate in last))
        self.assertTrue(all(_rows_timeout(new, rows) > rows * rate for rows, rate in last))

    def test_a_closed_hand_slows_its_arm_and_an_open_one_does_not(self):
        payload = newton_request()
        arms = payload["params"]["states"]["arm_joint_states"]
        payload["params"]["states"]["gripper_states"] = [0.] * 20 + [.7] * 20  # right hand measured closed
        fast = lambda start: [[value + .1 * (row + 1) for value in start] for row in range(5)]  # noqa: E731
        reply = {"result": {"left_arm": {"kind": "JOINT_ABS", "values": fast(arms[:7])},
                            "right_arm": {"kind": "JOINT_ABS", "base_link": "base_link", "values": fast(arms[7:])},
                            "left_effector": [[0.] * 20] * 5, "right_effector": [[.7] * 20] * 5}}
        original = json.dumps(reply)
        limited, rows = replies.limit_carry_speed(reply, payload, arm_dof=7, effector_width=20)
        self.assertEqual(json.dumps(reply), original)  # the input is never modified
        self.assertEqual(rows, 5)
        self.assertEqual(limited["result"]["left_arm"], reply["result"]["left_arm"])  # open hand: unchanged
        right = limited["result"]["right_arm"]
        self.assertEqual((right["base_link"], len(right["values"])), ("base_link", 5))
        previous = arms[7:]
        for row in right["values"]:
            self.assertAlmostEqual(max(abs(a - b) for a, b in zip(row, previous)), replies.CARRY_MAX_STEP_RAD)
            previous = row
        # Measured open: rows slow down from the first commanded-closed effector row on.
        payload["params"]["states"]["gripper_states"] = [0.] * 40
        closing = {"result": {**reply["result"], "right_effector": [[0.] * 20] * 2 + [[.7] * 20] * 3}}
        limited, rows = replies.limit_carry_speed(closing, payload, arm_dof=7, effector_width=20)
        self.assertEqual(rows, 3)
        self.assertEqual(limited["result"]["right_arm"]["values"][:2], reply["result"]["right_arm"]["values"][:2])
        # Measured closed and opened by the chunk: the arm stops at the opening row (no throw while releasing).
        payload["params"]["states"]["gripper_states"] = [0.] * 20 + [.7] * 20
        release = {"result": {**reply["result"], "right_effector": [[.7] * 20] * 2 + [[0.] * 20] * 3}}
        limited, rows = replies.limit_carry_speed(release, payload, arm_dof=7, effector_width=20)
        values = limited["result"]["right_arm"]["values"]
        self.assertEqual(rows, 5)
        self.assertEqual(values[2:], [values[1]] * 3)
        self.assertAlmostEqual(values[1][0] - arms[7], 2 * replies.CARRY_MAX_STEP_RAD)
        payload["params"]["states"]["gripper_states"] = [0.] * 40
        open_reply = {"result": {**reply["result"], "right_effector": [[0.] * 20] * 5}}
        self.assertEqual(replies.limit_carry_speed(open_reply, payload, arm_dof=7, effector_width=20), (open_reply, 0))

    def test_the_pinned_hold_repeats_the_last_commanded_rows(self):
        reply = {"result": {"left_arm": {"kind": "JOINT_ABS", "values": [[0.] * 7, [.1] * 7]},
                            "right_arm": {"kind": "JOINT_ABS", "values": [[.2] * 7, [.3] * 7]},
                            "left_effector": [[0.] * 20, [.1] * 20], "right_effector": [[.5] * 20, [.7] * 20]}}
        hold = replies.pinned_hold(reply, rows=75)["result"]
        self.assertEqual(hold["right_arm"], {"kind": "JOINT_ABS", "values": [[.3] * 7] * 75})
        self.assertEqual(hold["right_effector"], [[.7] * 20] * 75)
        self.assertEqual(hold["left_arm"]["values"], [[.1] * 7] * 75)
        self.assertNotIn("episode_done", hold)
        self.assertIsNone(replies.pinned_hold({"result": {"episode_done": True}}, rows=75))

    def test_the_first_stage_session_slows_the_carry_and_holds_still_after_the_episode_ends(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        runs = Path(tmp.name)
        start = newton_request(1)["params"]["states"]["arm_joint_states"]
        chunk = {"result": {"left_arm": {"kind": "JOINT_ABS", "values": [start[:7]] * 4},
                            "right_arm": {"kind": "JOINT_ABS",
                                          "values": [[v + .1 * (r + 1) for v in start[7:]] for r in range(4)]},
                            "left_effector": [[0.] * 20] * 4, "right_effector": [[.7] * 20] * 4}}
        script = runs / "script.json"
        script.write_text(json.dumps([chunk, {"result": {"episode_done": True}}]))
        rendered = []

        def renderer(settings, embodiment, runtime, task, session_dir, port):
            rendered.append((embodiment, task))
            return fake_renderer(settings, embodiment, runtime, task, session_dir, port)

        command = (sys.executable, str(FAKE), "--port", "{port}", "--record", "{run_dir}/fake.json",
                   "--mode", "scripted", "--script", str(script))
        settings = Settings(base_config=runs, native_root=runs, runs_root=runs, slot="auriga_t",
                            port=random.randint(20000, 40000), port_span=50, answer_budget_s=20., min_answer_s=.2,
                            hard_grace_s=1., exit_grace_s=5., episode_command=command, profiles=PROFILES,
                            newton_first_stage=True)
        backend = HostedBackend(settings, tasks=TaskIndex([("g2crsbwuji_dexmanip_wok_flip", "wok_flip")]),
                                renderer=renderer)
        self.addCleanup(backend.close, 30)
        first = unpack(backend("wok", pack(newton_request(1))))["result"]
        right = first["right_arm"]["values"]
        self.assertEqual(len(right), 4)
        self.assertAlmostEqual(right[-1][0] - start[7], 4 * replies.CARRY_MAX_STEP_RAD)
        self.assertEqual(first["left_arm"], chunk["result"]["left_arm"])
        held = unpack(backend("wok", pack(newton_request(2))))["result"]  # the episode's terminal answer
        self.assertNotIn("episode_done", held)
        self.assertEqual(held["right_arm"]["values"], [right[-1]] * 75)
        self.assertEqual(held["right_effector"], [[.7] * 20] * 75)
        self.assertEqual(unpack(backend("wok", pack(newton_request(3))))["result"], held)  # not forwarded
        self.assertEqual(unpack(backend("wok", pack(newton_request(4, episode_done=True))))["result"], held)
        session = backend._current
        self.assertEqual(session.state, "ended")
        counts = session.record["counts"]
        self.assertEqual((counts["forwarded"], counts["first_stage_limited_replies"], counts["first_stage_limited_rows"],
                          counts["first_stage_holds"], counts["terminal_replies"]), (2, 1, 4, 3, 0))
        self.assertEqual(session.record["route"]["first_stage"], True)
        self.assertEqual(session.entry["policy"], "first_stage")
        self.assertEqual([event["kind"] for event in session.record["events"]],
                         ["first_stage_policy", "first_stage_hold"])
        self.assertEqual(rendered, [("g2_crsb_wuji_newton", "g2crsbwuji_dexmanip_wok_flip")])
        backend("wok", pack(newton_request(5, episode_idx=1)))  # the next layout launches its own episode
        self.assertEqual((session.episode_number, len(rendered)), (2, 2))
        self.assertIsNone(session.first_stage_hold)


if __name__ == "__main__":
    unittest.main()
