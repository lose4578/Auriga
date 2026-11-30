"""Fault regressions for actual CoRobot request/response ownership."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import asyncio
from copy import deepcopy
from io import BytesIO
import threading
import unittest

import numpy as np
from PIL import Image

from auriga.robot.backends.robocoliseum.contract import validate_command
from auriga.robot.backends.robocoliseum.protocol import (
    ActionCancelled, Bridge, BridgeError, ExecutionUnknown, Server, formal_payload,
)


def request(*, done=False, episode=0, calibrated=True):
    buffer = BytesIO()
    Image.new("RGB", (4, 3), "red").save(buffer, format="JPEG")
    poses = {side: dict(position=[.4, .2 if side == "left_arm" else -.2, .8], orientation=[0, 0, 0, 1])
             for side in ("left_arm", "right_arm")}
    images = {}
    for name in ("head", "hand_left", "hand_right"):
        calibration = dict(available=calibrated, snapshot_id="native-snapshot-4", rgb_depth_aligned=calibrated,
                           fx=4., fy=4., cx=2., cy=1.5, optical_to_frame=np.eye(4).tolist(), depth_scale_m=.001,
                           model="pinhole", frame="base_link", units="m", distortion=[0.]*8)
        images[name] = dict(image_data=buffer.getvalue(), encoding="JPEG", width=4, height=3,
                            snapshot_id="native-snapshot-4", calibration=calibration)
        images[name+"_depth"] = dict(image_data=np.full((3, 4), 1000, dtype="<u2").tobytes(),
                                    encoding="RAW_UINT16", width=4, height=3, snapshot_id="native-snapshot-4")
    return dict(method="infer", params=dict(robot_type="G2_omnipicker", task_name="pick_block_color",
                episode_idx=episode, episode_done=done, prompt="Pick the red block.", images=images,
                task_progress=[{"score": 1}], evaluator_state={"secret": True},
                states=dict(arm_joint_states=[0.]*14, gripper_states=[-.5, -.5],
                            waist_joint_states=[0.]*5, head_joint_states=[0.]*3,
                            end_pose={"base_link": deepcopy(poses), "arm_base_link": deepcopy(poses)})))


def command(count=1):
    return dict(left_arm=dict(kind="JOINT_ABS", values=[[0.]*7 for _ in range(count)]),
                right_arm=dict(kind="JOINT_ABS", values=[[0.]*7 for _ in range(count)]),
                left_effector=[[-.5] for _ in range(count)], right_effector=[[-.5] for _ in range(count)])


class CoRobotProtocolTests(unittest.TestCase):
    def initialized(self):
        bridge = Bridge()
        bridge.connect()
        bridge.receive(request())
        self.addCleanup(bridge.close)
        return bridge

    def test_formal_projection_drops_evaluator_and_progress(self):
        value = formal_payload(request())
        self.assertNotIn("task_progress", value)
        self.assertNotIn("evaluator_state", value)
        self.assertEqual(set(value["states"]), {"arm_joint_states", "gripper_states", "waist_joint_states", "head_joint_states", "end_pose"})

    def test_invalid_dual_arm_shapes_are_rejected_before_dispatch(self):
        value = command()
        value["right_arm"]["values"].append([0.]*7)
        with self.assertRaisesRegex(ValueError, "row_count"):
            validate_command(value)
        value = command()
        value["left_effector"] = [[-.9]]
        with self.assertRaisesRegex(ValueError, "gripper_target"):
            validate_command(value)

    def test_next_request_is_ack_not_target_success(self):
        bridge = self.initialized()
        with ThreadPoolExecutor() as pool:
            result = pool.submit(bridge.step, command(), timeout_s=1)
            wire = bridge.next_command()
            self.assertEqual(len(wire["result"]["left_arm"]["values"]), 1)
            self.assertFalse(result.done())
            bridge.mark_sent()
            bridge.receive(request())
            self.assertEqual(result.result(timeout=1)["states"]["arm_joint_states"], [0.]*14)
        self.assertEqual(bridge.confirmed_rows, 1)

    def test_disconnect_after_dispatch_is_unknown_and_never_replayed(self):
        bridge = self.initialized()
        with ThreadPoolExecutor() as pool:
            result = pool.submit(bridge.step, command(), timeout_s=1)
            bridge.next_command()
            bridge.mark_sent()
            bridge.disconnect()
            with self.assertRaises(ExecutionUnknown):
                result.result(timeout=1)
        self.assertEqual(bridge.confirmed_rows, 0)
        with self.assertRaises(BridgeError):
            bridge.step(command(), timeout_s=.1)
        with self.assertRaises(BridgeError):
            bridge.connect()

    def test_cancel_before_dispatch_has_no_effect(self):
        bridge = self.initialized()
        stop = threading.Event()
        stop.set()
        with self.assertRaises(ActionCancelled):
            bridge.step(command(), timeout_s=1, cancel_flag=stop)
        self.assertIsNone(bridge._pending)
        self.assertEqual(bridge.confirmed_rows, 0)

    def test_terminal_request_confirms_last_row_and_emits_no_extra_action(self):
        bridge = self.initialized()
        terminals = []
        bridge.on_episode_end = terminals.append
        with ThreadPoolExecutor() as pool:
            result = pool.submit(bridge.step, command(), timeout_s=1)
            bridge.next_command()
            bridge.mark_sent()
            self.assertFalse(bridge.receive(request(done=True)))
            self.assertTrue(result.result(timeout=1)["episode_done"])
        self.assertEqual(bridge.confirmed_rows, 1)
        self.assertEqual(terminals[0]["native_action_count"], 1)
        self.assertIsNone(bridge._pending)

    def test_new_episode_and_overlapping_requests_cannot_confirm_motion(self):
        bridge = self.initialized()
        with self.assertRaisesRegex(BridgeError, "overlapping"):
            bridge.receive(request())
        with ThreadPoolExecutor() as pool:
            result = pool.submit(bridge.step, command(), timeout_s=1)
            bridge.next_command()
            bridge.mark_sent()
            with self.assertRaisesRegex(BridgeError, "unexpected_new_episode"):
                bridge.receive(request(episode=1))
            with self.assertRaises(ExecutionUnknown):
                result.result(timeout=1)
        self.assertEqual(bridge.confirmed_rows, 0)

    def test_live_websocket_handles_ping_while_waiting_and_releases_on_close(self):
        import msgpack
        from aiohttp import ClientSession, WSMsgType
        bridge = Bridge()
        server = Server(bridge, port=0)
        port = server.start()
        try:
            async def scenario():
                async with ClientSession() as session:
                    async with session.ws_connect(f"ws://127.0.0.1:{port}", autoping=False) as client:
                        await client.send_bytes(msgpack.packb(request(), use_bin_type=True))
                        await asyncio.to_thread(bridge.observation, timeout_s=2)
                        await client.ping(b"waiting")
                        pong = await client.receive(timeout=2)
                        self.assertEqual(pong.type, WSMsgType.PONG)
                        result = asyncio.create_task(asyncio.to_thread(bridge.step, command(), timeout_s=2))
                        value = msgpack.unpackb(await client.receive_bytes(timeout=2), raw=False)
                        self.assertTrue(value["result"]["need_depth"])
                        await client.send_bytes(msgpack.packb(request(), use_bin_type=True))
                        await result
            asyncio.run(scenario())
            # Closing while the server waits for another action must unblock
            # its worker, otherwise cleanup and later cases hang indefinitely.
        finally:
            cleanup = server.close()
        self.assertTrue(cleanup["server_exit_confirmed"])


def moved(arm=.1, done=False, episode=0):
    value = request(done=done, episode=episode)
    value["params"]["states"]["arm_joint_states"] = [arm]*14
    return value


class DeferredFinalizationHoldTests(unittest.TestCase):
    """An action deadline/cancel keeps the native session only for finalization holds."""

    def deferred(self, *, cancel=False):
        bridge = Bridge()
        bridge.connect()
        bridge.receive(request())
        self.addCleanup(bridge.close)
        stop = threading.Event()
        with ThreadPoolExecutor() as pool:
            result = pool.submit(bridge.step, command(), timeout_s=5 if cancel else .2,
                                 cancel_flag=stop if cancel else None)
            bridge.next_command()
            bridge.mark_sent()
            if cancel:
                stop.set()
            with self.assertRaisesRegex(ExecutionUnknown, "g2_unacknowledged_action"):
                result.result(timeout=6)
        return bridge

    def hold_row(self, arm=.25, gripper=-.3):
        return dict(left_arm=dict(kind="JOINT_ABS", values=[[arm]*7]), right_arm=dict(kind="JOINT_ABS", values=[[arm]*7]),
                    left_effector=[[gripper]], right_effector=[[gripper]])

    def test_deadline_or_cancel_late_acknowledges_without_actor_frame_or_filler(self):
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                bridge = self.deferred(cancel=cancel)
                self.assertEqual(bridge.failure, "g2_unacknowledged_action")
                self.assertTrue(bridge.hold_available())
                self.assertTrue(bridge.receive(moved()))
                self.assertEqual((bridge.confirmed_rows, bridge.late_acknowledged_rows, bridge.hold_rows), (1, 1, 0))
                self.assertEqual(bridge.observation()["states"]["arm_joint_states"], [0.]*14)
                self.assertEqual(bridge.hold_observation()["states"]["arm_joint_states"], [.1]*14)
                with self.assertRaises(BridgeError):
                    bridge.step(command(), timeout_s=.1)
                with ThreadPoolExecutor() as pool:
                    waiting = pool.submit(bridge.next_command)
                    with self.assertRaises(FutureTimeout):
                        waiting.result(timeout=.2)
                    bridge.close()
                    # Closing without a hold is the existing 1011 path.
                    with self.assertRaisesRegex(BridgeError, "g2_unacknowledged_action"):
                        waiting.result(timeout=1)

    def test_hold_rows_are_acknowledged_until_one_terminal_reply(self):
        bridge = self.deferred()
        terminals = []
        bridge.on_episode_end = terminals.append
        self.assertTrue(bridge.receive(moved()))
        self.assertTrue(bridge.begin_hold(self.hold_row(), 10))
        for _ in range(2):
            wire = bridge.next_command()["result"]
            self.assertEqual(wire["left_arm"]["values"], [[.25]*7])
            self.assertEqual(wire["right_effector"], [[-.3]])
            self.assertTrue(wire["need_depth"])
            bridge.mark_sent()
            self.assertTrue(bridge.receive(moved(.2)))
        bridge.next_command()
        bridge.mark_sent()
        self.assertFalse(bridge.receive(moved(.3, done=True)))
        self.assertEqual(len(terminals), 1)
        self.assertEqual((bridge.hold_rows, bridge.late_acknowledged_rows, terminals[0]["native_action_count"]), (3, 1, 4))
        self.assertEqual(bridge.terminal_reply()["result"]["left_arm"]["values"], [[.3]*7])
        self.assertEqual(bridge.wait_hold(lambda: False, 1), "completed")
        self.assertEqual(bridge.hold_status, "completed")
        self.assertIsNone(bridge._pending)

    def test_ack_grace_confirms_without_deferral_and_disconnect_still_fails(self):
        bridge = Bridge()
        bridge.connect()
        bridge.receive(request())
        self.addCleanup(bridge.close)
        with ThreadPoolExecutor() as pool:
            result = pool.submit(bridge.step, command(), timeout_s=.1, ack_grace_s=2.)
            bridge.next_command()
            bridge.mark_sent()
            threading.Event().wait(.3)
            self.assertTrue(bridge.receive(moved()))
            self.assertEqual(result.result(timeout=3)["states"]["arm_joint_states"], [.1]*14)
        self.assertEqual((bridge.failure, bridge._deferred, bridge.late_acknowledged_rows), (None, False, 0))
        self.assertEqual(bridge.observation()["states"]["arm_joint_states"], [.1]*14)
        with ThreadPoolExecutor() as pool:
            result = pool.submit(bridge.step, command(), timeout_s=.1, ack_grace_s=2.)
            bridge.next_command()
            bridge.mark_sent()
            threading.Event().wait(.2)
            bridge.disconnect()
            with self.assertRaisesRegex(ExecutionUnknown, "g2_client_disconnected"):
                result.result(timeout=3)
        self.assertFalse(bridge.hold_available())

    def test_transport_faults_while_deferred_stay_fatal(self):
        cases = (("disconnect", None), ("episode", "unexpected_new_episode"),
                 ("overlap", "overlapping"), ("malformed", "invalid_g2_episode_done"))
        for name, message in cases:
            with self.subTest(name=name):
                bridge = self.deferred()
                if name == "disconnect":
                    bridge.disconnect()
                elif name == "episode":
                    with self.assertRaisesRegex(BridgeError, message):
                        bridge.receive(moved(episode=1))
                elif name == "overlap":
                    bridge.receive(moved())
                    with self.assertRaisesRegex(BridgeError, message):
                        bridge.receive(moved())
                else:
                    bad = moved()
                    bad["params"]["episode_done"] = "no"
                    with self.assertRaisesRegex(ValueError, message):
                        bridge.receive(bad)
                self.assertFalse(bridge.hold_available())
                self.assertFalse(bridge.begin_hold(self.hold_row(), 10))
                with self.assertRaises(BridgeError):
                    bridge.next_command()

    def test_disconnect_before_deadline_is_not_deferred(self):
        bridge = Bridge()
        bridge.connect()
        bridge.receive(request())
        self.addCleanup(bridge.close)
        with ThreadPoolExecutor() as pool:
            result = pool.submit(bridge.step, command(), timeout_s=1)
            bridge.next_command()
            bridge.mark_sent()
            bridge.disconnect()
            with self.assertRaises(ExecutionUnknown):
                result.result(timeout=1)
        self.assertFalse(bridge.hold_available())
        with self.assertRaises(BridgeError):
            bridge.receive(request())

    def test_hold_cap_stops_serving_and_records_reason(self):
        bridge = Bridge()
        bridge.connect()
        bridge.receive(request())
        self.addCleanup(bridge.close)
        self.assertTrue(bridge.begin_hold(self.hold_row(), 2))
        for _ in range(2):
            bridge.next_command()
            bridge.mark_sent()
            bridge.receive(request())
        with self.assertRaisesRegex(BridgeError, "terminal_hold_cap_reached"):
            bridge.next_command()
        self.assertEqual(bridge.hold_rows, 2)
        self.assertEqual(bridge.wait_hold(lambda: False, 1), "cap_reached")
        self.assertEqual(bridge.hold_status, "terminal_hold_cap_reached")

    def test_live_websocket_keeps_deferred_request_and_serves_holds(self):
        import msgpack
        from aiohttp import ClientSession, WSMsgType
        bridge = Bridge()
        server = Server(bridge, port=0)
        port = server.start()
        try:
            async def scenario():
                async with ClientSession() as session:
                    async with session.ws_connect(f"ws://127.0.0.1:{port}", autoping=False) as client:
                        await client.send_bytes(msgpack.packb(request(), use_bin_type=True))
                        await asyncio.to_thread(bridge.observation, timeout_s=2)
                        step = asyncio.create_task(asyncio.to_thread(bridge.step, command(), timeout_s=.3))
                        await client.receive_bytes(timeout=2)
                        with self.assertRaises(ExecutionUnknown):
                            await step
                        await client.send_bytes(msgpack.packb(moved(), use_bin_type=True))
                        await client.ping(b"deferred")
                        self.assertEqual((await client.receive(timeout=2)).type, WSMsgType.PONG)
                        self.assertTrue(await asyncio.to_thread(bridge.begin_hold, self.hold_row(), 10))
                        value = msgpack.unpackb(await client.receive_bytes(timeout=2), raw=False)
                        self.assertEqual(value["result"]["left_arm"]["values"], [[.25]*7])
                        await client.send_bytes(msgpack.packb(moved(done=True), use_bin_type=True))
                        terminal = msgpack.unpackb(await client.receive_bytes(timeout=2), raw=False)
                        self.assertEqual(terminal["result"]["left_arm"]["values"], [[.1]*7])
                        self.assertEqual(await asyncio.to_thread(bridge.wait_hold, lambda: False, 2), "completed")
            asyncio.run(scenario())
        finally:
            cleanup = server.close()
        self.assertTrue(cleanup["server_exit_confirmed"])
        self.assertEqual((bridge.late_acknowledged_rows, bridge.hold_rows), (1, 1))
        self.assertEqual(bridge.terminal["native_action_count"], 2)


if __name__ == "__main__":
    unittest.main()
