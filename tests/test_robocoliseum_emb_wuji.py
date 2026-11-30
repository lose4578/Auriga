"""Season II G2 crsB Wuji profile (robocoliseum.embodiment_profile='g2_crsb_wuji', branch s2-emb-wuji).

Covers the 20-joint hand synergy wire, payload parsing for the Isaac and native requests (40 hand
values, Newton's end_pose null, Rubik's action_contract, libuipc task_progress), the reply shape,
native-runtime body/finalization/episode-end rules, ScoringByRobot and episode-scope stage limits,
the dexmanip notes, the committed control bindings and the configuration checks. Tests that need the
Genie 3.6 checkout run when AURIGA_GENIE36_ROOT names it.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BINDING = REPO / "third_party/robocoliseum/native-control-G2_crsB_wuji.json"
ARMS_BINDING = REPO / "third_party/robocoliseum/native-control-G2_crsB_wuji-arms.json"
GENIE36 = os.environ.get("AURIGA_GENIE36_ROOT")
PACKAGE = "source/geniesim_benchmark/src/geniesim_benchmark"

ISAAC = {"embodiment_profile": "g2_crsb_wuji", "native_robot_config": "G2_crsB_wuji.json"}
NATIVE = {**ISAAC, "chunk_dispatch": True}


def config(**changes):
    from auriga.core.config import Config
    return Config.from_dict({"robocoliseum": {**ISAAC, **changes}})


def native_rc(runtime, **changes):
    keepalive = {"libuipc": 100., "newton": 110., "mujoco": 45.}[runtime]
    rows = {"libuipc": 2400, "newton": 600, "mujoco": 900}[runtime]
    return config(**{**NATIVE, "native_runtime": runtime, "native_episode_rows": rows, "keepalive_hold_s": keepalive,
                     **changes}).robocoliseum


def hands(left=None, right=None):
    from auriga.robot.backends.robocoliseum.embodiments.wuji import OPEN_HAND
    return list(left or OPEN_HAND) + list(right or OPEN_HAND)


def wuji_request(*, gripper=None, end_pose=True, extra=None, **kwargs):
    from test_robocoliseum_protocol import request
    payload = request(**kwargs)
    payload["params"].update(robot_type="g2a_sim", ee_type="wuji", **(extra or {}))
    states = payload["params"]["states"]
    states["gripper_states"] = list(gripper or hands())
    states["chassis_states"] = [0., 0., 0.]
    if not end_pose:
        states["end_pose"] = None
    return payload


def mini_urdf(path):
    """A G2-named chain: base_link -> 5 waist joints -> arm_base_link -> 7 joints -> arm_{l,r}_end_link."""
    joints = []
    parent = "base_link"
    for i in range(1, 6):
        child = f"body_link{i}"
        joints.append((f"idx0{i}_body_joint{i}", "revolute", parent, child, "0 0 0.1", "0 0 0", "0 0 1"))
        parent = child
    joints.append(("idx20_arm_base_joint", "fixed", parent, "arm_base_link", "0.05 0 0.2", "0 0.3 0", "0 0 1"))
    for side, base, y in (("l", 20, .1), ("r", 60, -.1)):
        link = "arm_base_link"
        for i in range(1, 8):
            child = f"arm_{side}_link{i}"
            joints.append((f"idx{base+i}_arm_{side}_joint{i}", "revolute", link, child,
                           f"0 {y if i == 1 else 0} 0.05", "0 0 0", "0 1 0" if i % 2 else "0 0 1"))
            link = child
        joints.append((f"arm_{side}_end_joint", "fixed", link, f"arm_{side}_end_link", "0 0 0.03", "0 0 0", "0 0 1"))
    links = {"base_link"} | {joint[3] for joint in joints}
    text = ['<robot name="mini">'] + [f'<link name="{name}"/>' for name in sorted(links)]
    for name, kind, parent, child, xyz, rpy, axis in joints:
        text.append(f'<joint name="{name}" type="{kind}"><parent link="{parent}"/><child link="{child}"/>'
                    f'<origin xyz="{xyz}" rpy="{rpy}"/><axis xyz="{axis}"/>'
                    '<limit lower="-3" upper="3" effort="1" velocity="1"/></joint>')
    Path(path).write_text("\n".join(text + ["</robot>"]) + "\n")


def pose_matrix(pose):
    from scipy.spatial.transform import Rotation
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(pose["orientation"]).as_matrix()
    matrix[:3, 3] = pose["position"]
    return matrix


def command(count=1, gripper=-.5, waist=False):
    result = dict(left_arm=dict(kind="JOINT_ABS", values=[[0.]*7 for _ in range(count)]),
                  right_arm=dict(kind="JOINT_ABS", values=[[0.]*7 for _ in range(count)]),
                  left_effector=[[gripper] for _ in range(count)], right_effector=[[gripper] for _ in range(count)])
    if waist:
        result["waist"] = dict(values=[[0.]*5 for _ in range(count)])
    return result


class SynergyWireTests(unittest.TestCase):
    def setUp(self):
        from auriga.robot.backends.robocoliseum.embodiments.wuji import HandSynergyWire
        self.wire = HandSynergyWire.from_preset("power")

    def test_presets_and_limits(self):
        from auriga.robot.backends.robocoliseum.embodiments.wuji import (
            HAND_LIMITS, OPEN_HAND, PRESETS, HandSynergyWire, hand_joint_names)
        self.assertEqual(len(HAND_LIMITS), 20)
        self.assertEqual(hand_joint_names("l")[:5], ["hand_l_thumb_joint1", "hand_l_thumb_joint2", "hand_l_thumb_joint3",
                                                     "hand_l_thumb_joint4", "hand_l_index_joint1"])
        self.assertEqual(hand_joint_names("r")[-1], "hand_r_pinky_joint4")
        for name, values in PRESETS.items():
            with self.subTest(preset=name):
                self.assertEqual(len(values), 20)
                self.assertTrue(all(lo <= x <= hi for x, (lo, hi) in zip(values, HAND_LIMITS)))
                HandSynergyWire.from_preset(name)
        self.assertTrue(all(lo <= x <= hi for x, (lo, hi) in zip(OPEN_HAND, HAND_LIMITS)))
        with self.assertRaisesRegex(ValueError, "outside_urdf_limits"):
            HandSynergyWire.from_preset("power", (2.,)*40)
        with self.assertRaisesRegex(ValueError, "40_finite"):
            HandSynergyWire.from_preset("power", (0.,)*39)
        with self.assertRaisesRegex(ValueError, "open_equals_grasp"):
            HandSynergyWire.from_preset("power", OPEN_HAND*2)
        with self.assertRaisesRegex(ValueError, "preset_unknown"):
            HandSynergyWire.from_preset("fist")

    def test_mapping_round_trip(self):
        from auriga.robot.backends.robocoliseum.embodiments.wuji import OPEN_HAND, PRESETS
        self.assertEqual(self.wire.width, 20)
        self.assertEqual(self.wire.to_wire(0, -.785), list(OPEN_HAND))
        self.assertEqual(self.wire.to_wire(1, 0.), list(PRESETS["power"]))
        for value in (-.785, -.6, -.3925, -.1, 0.):
            for side in (0, 1):
                with self.subTest(value=value, side=side):
                    self.assertAlmostEqual(self.wire.to_internal(side, self.wire.to_wire(side, value)), value, places=12)
                    self.assertAlmostEqual(self.wire.residual(side, self.wire.to_wire(side, value)), 0., places=12)
        # Out-of-range commands and readings are clamped to the synergy's ends.
        self.assertEqual(self.wire.to_wire(0, .3), list(PRESETS["power"]))
        self.assertEqual(self.wire.to_internal(0, [-1.]*20), -.785)
        self.assertEqual(self.wire.to_internal(0, [1.5]*20), 0.)
        # A hand stopped on an object reads part-closed; the off-synergy part is the residual.
        blocked = [o + .5*(g - o) for o, g in zip(OPEN_HAND, PRESETS["power"])]
        blocked[5] += .1
        self.assertAlmostEqual(self.wire.to_internal(0, blocked), -.3925, places=3)
        self.assertGreater(self.wire.residual(0, blocked), .09)
        states = self.wire.states(hands(right=PRESETS["power"]))
        self.assertEqual(states, [-.785, 0.])

    def test_reply_maps_effector_rows(self):
        reply = dict(left_arm=dict(kind="JOINT_ABS", values=[[0.]*7]*2), right_arm=dict(kind="JOINT_ABS", values=[[0.]*7]*2),
                     left_effector=[[-.785], [0.]], right_effector=[[0.], [-.785]], need_depth=True)
        mapped = self.wire.reply(reply)
        self.assertEqual(np.asarray(mapped["left_effector"]).shape, (2, 20))
        self.assertEqual(mapped["left_effector"][1], self.wire.to_wire(0, 0.))
        self.assertEqual(mapped["right_effector"][1], self.wire.to_wire(1, -.785))
        self.assertIs(mapped["left_arm"], reply["left_arm"])
        self.assertEqual(reply["left_effector"], [[-.785], [0.]])  # input unchanged
        self.assertNotIn("left_effector", self.wire.reply({"episode_done": True}))
        described = self.wire.describe()
        self.assertEqual((described["mapping"], described["preset"], len(described["joint_order"])),
                         ("hand_synergy", "power", 40))


class ConfigTests(unittest.TestCase):
    def test_profile_selects_wuji_spec(self):
        from auriga.robot.backends.robocoliseum import embodiment
        from auriga.robot.backends.robocoliseum.embodiments import active_spec, validate
        rc = config().robocoliseum
        spec = active_spec(rc)
        self.assertEqual((spec.profile, spec.robot_id, spec.ee_type, spec.robot_types),
                         ("g2_crsb_wuji", "G2_crsB_wuji", "wuji", ("g2a_sim",)))
        self.assertEqual((spec.arm_dof, len(spec.waist_joints), len(spec.head_joints), spec.chassis), (7, 5, 3, False))
        self.assertEqual((spec.effector.kind, spec.effector.wire_width, spec.native_runtime), ("hand_synergy", 20, "isaac"))
        self.assertEqual(embodiment.ee_type(rc), "wuji")
        self.assertEqual(embodiment.gripper_wire(rc), spec.effector.wire)
        self.assertIn("index fingertip", embodiment.model_note(rc))
        validate(rc)

    def test_preset_and_custom_grasp(self):
        from auriga.robot.backends.robocoliseum.embodiments import active_spec
        from auriga.robot.backends.robocoliseum.embodiments.wuji import PRESETS
        wire = active_spec(config(hand_synergy_preset="pinch").robocoliseum).effector.wire
        self.assertEqual((wire.preset, wire.grasp_q[:20]), ("pinch", PRESETS["pinch"]))
        custom = list(PRESETS["power"]*2)
        custom[0] = .6
        wire = active_spec(config(hand_grasp_q=json.dumps(custom)).robocoliseum).effector.wire
        self.assertEqual((wire.preset, wire.grasp_q[0]), ("custom", .6))

    def test_fail_closed(self):
        from auriga.core.config import Config, ConfigError
        for change, error in (({"native_robot_config": "G2_crsB_90d.json"}, "native_robot_config_mismatch"),
                              ({"contact_geometry": "registered"}, "contact_geometry_requires_omnipicker_geometry"),
                              ({"tcp_contract": True}, "tcp_contract_requires"),
                              ({"pinch_point": True}, "pinch_point_unavailable"),
                              ({"ik_seeds": "multi"}, "ik_seeds_unavailable"),
                              ({"hand_grasp_q": "[1, 2]"}, "hand_grasp_q_requires_40_numbers"),
                              ({"hand_grasp_q": "nope"}, "hand_grasp_q_not_json"),
                              ({"hand_grasp_q": json.dumps([3.]*40)}, "outside_urdf_limits"),
                              ({"native_episode_rows": 600}, "native_episode_rows_requires_native_runtime"),
                              ({"native_runtime": "newton", "chunk_dispatch": True}, "requires_native_episode_rows"),
                              ({"native_runtime": "newton", "native_episode_rows": 600}, "requires_chunk_dispatch"),
                              ({**NATIVE, "native_runtime": "mujoco", "native_episode_rows": 900, "keepalive_hold_s": 60.},
                               "keepalive_hold_s_must_be_below_native_reply_timeout:mujoco:55"),
                              ({**NATIVE, "native_runtime": "mujoco", "native_episode_rows": 900},
                               "keepalive_hold_s_must_be_below_native_reply_timeout:mujoco"),
                              ({**NATIVE, "native_runtime": "libuipc", "native_episode_rows": 2400, "keepalive_hold_s": 115.},
                               "keepalive_hold_s_must_be_below_native_reply_timeout:libuipc")):
            with self.subTest(error=error), self.assertRaisesRegex(ConfigError, error):
                config(**change)
        for runtime in ("libuipc", "newton", "mujoco"):
            native_rc(runtime)
        config(**{**NATIVE, "native_runtime": "newton", "native_episode_rows": 600})  # Newton may run without keepalive

    def test_wuji_options_need_the_profile_and_defaults_are_off(self):
        from auriga.core.config import Config, ConfigError
        rc = Config().robocoliseum
        self.assertEqual((rc.hand_synergy_preset, rc.hand_grasp_q, rc.native_runtime, rc.native_episode_rows),
                         ("power", None, "isaac", None))
        for change in ({"hand_synergy_preset": "pinch"}, {"hand_grasp_q": json.dumps([.5]*40)},
                       {"native_runtime": "newton"}, {"native_episode_rows": 600}):
            for base in ({}, {"embodiment_profile": "g2_crsb_90d", "native_robot_config": "G2_crsB_90d.json"}):
                with self.subTest(change=change, base=base), self.assertRaisesRegex(
                        ConfigError, "wuji_options_require_g2_crsb_wuji"):
                    Config.from_dict({"robocoliseum": {**base, **change}})

    def test_runtime_binding(self):
        from auriga.robot.backends.robocoliseum.embodiments import active_spec
        for runtime in ("libuipc", "newton", "mujoco"):
            spec = active_spec(native_rc(runtime))
            with self.subTest(runtime=runtime):
                self.assertEqual(spec.native_runtime, runtime)
                commandable = runtime == "libuipc"
                self.assertEqual((bool(spec.waist_joints), bool(spec.head_joints)), (commandable, commandable))
                self.assertEqual(spec.end_pose_policy, "local_fk" if runtime == "newton" else "required")
                self.assertIn("This episode runs on the native", spec.note(native_rc(runtime)))

    def test_note_states_the_episode_budget(self):
        from auriga.robot.backends.robocoliseum.embodiments import active_spec
        rc = native_rc("libuipc", stage_budget="official_step_limits", stage_step_limits="[2400]")
        text = active_spec(rc).note(rc)
        self.assertIn("The episode ends after 2400 native rows", text)
        self.assertIn("one dispatch budget for the whole episode, not per stage: baseline 64 dispatches", text)
        rc = native_rc("mujoco")
        self.assertIn("within 60 s", active_spec(rc).note(rc))
        self.assertNotIn("baseline", active_spec(rc).note(rc))


class PayloadTests(unittest.TestCase):
    def spec(self, runtime="isaac"):
        from auriga.robot.backends.robocoliseum.embodiments import active_spec
        return active_spec(config().robocoliseum if runtime == "isaac" else native_rc(runtime))

    def test_isaac_payload(self):
        from auriga.robot.backends.robocoliseum.embodiments.wuji import PRESETS
        from auriga.robot.backends.robocoliseum.observation import robot_state
        from auriga.robot.backends.robocoliseum.protocol import formal_payload
        raw = hands(right=PRESETS["power"])
        payload = formal_payload(wuji_request(gripper=raw), spec=self.spec())
        states = payload["states"]
        self.assertEqual(states["gripper_states"], [-.785, 0.])
        self.assertEqual(states["hand_joint_states"], raw)
        self.assertEqual((len(states["waist_joint_states"]), len(states["head_joint_states"])), (5, 3))
        self.assertNotIn("chassis_states", states)
        self.assertEqual(payload["robot_type"], "g2a_sim")
        payload["capture_id"] = "c"
        state = robot_state(payload, [-.785, 0.], spec=self.spec())
        self.assertEqual(state["arms"]["right"]["gripper"]["q_rad"], [0.])
        for change, error in (({"ee_type": "zhiyuan_gripper_omnipicker"}, "g2_end_effector_mismatch"),
                              ({"robot_type": "G2_omnipicker"}, "g2_robot_type_mismatch")):
            bad = wuji_request()
            bad["params"].update(change)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                formal_payload(bad, spec=self.spec())
        short = wuji_request()
        short["params"]["states"]["gripper_states"] = [-.5, -.5]
        with self.assertRaisesRegex(ValueError, "gripper_state"):
            formal_payload(short, spec=self.spec())

    def test_native_requests(self):
        from auriga.robot.backends.robocoliseum.protocol import formal_payload
        rubik = wuji_request(extra=dict(task_progress=[], simulation_time=1.5, episode_start=True,
                                        action_contract=dict(version="v1", kind="JOINT_ABS", dim=54)))
        payload = formal_payload(rubik, spec=self.spec("mujoco"))
        self.assertNotIn("waist_joint_states", payload["states"])  # observed only: not commandable in Rubik
        self.assertNotIn("head_joint_states", payload["states"])
        self.assertNotIn("action_contract", json.dumps(sorted(payload)))
        libuipc = formal_payload(wuji_request(extra=dict(task_progress=[])), spec=self.spec("libuipc"))
        self.assertEqual(len(libuipc["states"]["waist_joint_states"]), 5)
        # Newton: no end_pose; without a local FK the request is refused.
        with self.assertRaisesRegex(ValueError, "g2_base_link_eef_missing"):
            formal_payload(wuji_request(end_pose=False), spec=self.spec("newton"))
        poses = {"base_link": {"left_arm": dict(position=[1., 2., 3.], orientation=[0, 0, 0, 1]),
                               "right_arm": dict(position=[1., -2., 3.], orientation=[0, 0, 0, 1])}}
        poses["arm_base_link"] = deepcopy(poses["base_link"])
        seen = []
        payload = formal_payload(wuji_request(end_pose=False), spec=self.spec("newton"),
                                 end_pose_fk=lambda states: seen.append(states) or deepcopy(poses))
        self.assertEqual(payload["states"]["end_pose"], poses)
        self.assertEqual(len(seen[0]["waist_joint_states"]), 5)  # the raw states, waist included
        self.assertNotIn("waist_joint_states", payload["states"])

    def test_local_fk_on_a_chain(self):
        from auriga.robot.backends.robocoliseum.embodiments.wuji import UrdfChainFK
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mini.urdf"
            mini_urdf(path)
            fk = UrdfChainFK(path)
            states = dict(arm_joint_states=[.1, -.2, .3, -.4, .5, -.6, .7, -.1, .2, -.3, .4, -.5, .6, -.7],
                          waist_joint_states=[.3, -.2, .1, .2, -.1])
            poses = fk.end_pose(states)
            self.assertEqual(set(poses), {"base_link", "arm_base_link"})
            zero = fk.end_pose(dict(arm_joint_states=[0.]*14, waist_joint_states=[0.]*5))
            # Zero pose: pure translations (waist 5*0.1 + 0.2 up, arm 7*0.05 + 0.03 up along the tilted base).
            arm_base = np.eye(4)
            from scipy.spatial.transform import Rotation
            arm_base[:3, :3] = Rotation.from_euler("xyz", [0, .3, 0]).as_matrix()
            arm_base[:3, 3] = [.05, 0, .7]
            expected = arm_base @ np.array([0, .1, .38, 1.])
            np.testing.assert_allclose(zero["base_link"]["left_arm"]["position"], expected[:3], atol=1e-12)
            np.testing.assert_allclose(zero["arm_base_link"]["left_arm"]["position"], [0, .1, .38], atol=1e-12)
            for side in ("left_arm", "right_arm"):
                outer = pose_matrix(poses["base_link"][side])
                inner = pose_matrix(poses["arm_base_link"][side])
                quat = poses["base_link"][side]["orientation"]
                self.assertAlmostEqual(sum(x*x for x in quat), 1., places=12)
                self.assertGreaterEqual(quat[3], 0.)
                # Both frames describe the same flange: the transforms agree as Auriga's frame_transform requires.
                transform = outer @ np.linalg.inv(inner)
                other = "right_arm" if side == "left_arm" else "left_arm"
                np.testing.assert_allclose(
                    transform, pose_matrix(poses["base_link"][other]) @ np.linalg.inv(pose_matrix(poses["arm_base_link"][other])),
                    atol=1e-9)
            # The waist moves the flanges in base_link but not in arm_base_link.
            moved = fk.end_pose(dict(states, waist_joint_states=[1., -.2, .1, .2, -.1]))
            for side in ("left_arm", "right_arm"):
                np.testing.assert_allclose(pose_matrix(moved["arm_base_link"][side]),
                                           pose_matrix(poses["arm_base_link"][side]), atol=1e-12)
            self.assertNotEqual(moved["base_link"]["left_arm"]["position"], poses["base_link"]["left_arm"]["position"])
            with self.assertRaisesRegex(ValueError, "requires_arm_and_waist"):
                fk.end_pose(dict(arm_joint_states=[0.]*14))
            from auriga.robot.backends.robocoliseum.kinematics import frame_transform
            frame_transform({"states": {"end_pose": poses}})

    @unittest.skipUnless(GENIE36, "set AURIGA_GENIE36_ROOT to the Genie 3.6 checkout")
    def test_local_fk_on_the_native_urdf(self):
        from auriga.robot.backends.robocoliseum.embodiments import native_robot_files
        from auriga.robot.backends.robocoliseum.embodiments.wuji import UrdfChainFK
        _, urdf = native_robot_files(GENIE36, "G2_crsB_wuji.json")
        fk = UrdfChainFK(urdf)
        poses = fk.end_pose(dict(arm_joint_states=[0.]*14, waist_joint_states=[0.]*5))
        left, right = poses["base_link"]["left_arm"]["position"], poses["base_link"]["right_arm"]["position"]
        self.assertGreater(left[1], 0.)
        self.assertLess(right[1], 0.)
        self.assertGreater(left[2], .5)


class BridgeTests(unittest.TestCase):
    def bridge(self, runtime="isaac", end_pose=True):
        from auriga.robot.backends.robocoliseum.embodiments import active_spec
        from auriga.robot.backends.robocoliseum.protocol import Bridge
        rc = config().robocoliseum if runtime == "isaac" else native_rc(runtime)
        spec = active_spec(rc)
        bridge = Bridge()
        bridge.spec, bridge.ee_type, bridge.gripper_wire = spec, spec.ee_type, spec.effector.wire
        bridge.connect()
        bridge.receive(wuji_request(end_pose=end_pose))
        self.addCleanup(bridge.close)
        return bridge

    def test_rows_on_the_wire(self):
        from auriga.robot.backends.robocoliseum.embodiments.wuji import OPEN_HAND
        bridge = self.bridge()
        hold = bridge._measured_hold_row()
        self.assertEqual((hold["left_effector"], hold["right_effector"]), ([[-.785]], [[-.785]]))
        wire = bridge._wire({"result": dict(hold, need_depth=True)})["result"]
        self.assertEqual(wire["left_effector"], [list(OPEN_HAND)])
        self.assertEqual(len(wire["right_effector"][0]), 20)
        self.assertEqual(len(wire["left_arm"]["values"][0]), 7)
        terminal = bridge.terminal_reply()["result"]
        self.assertEqual(np.asarray(terminal["right_effector"]).shape, (1, 20))
        with ThreadPoolExecutor() as pool:
            done = pool.submit(bridge.step, command(3, gripper=0.), timeout_s=5)
            reply = bridge.next_command()["result"]
            bridge.mark_sent()
            bridge.receive(wuji_request())
            done.result(timeout=5)
        self.assertEqual(np.asarray(reply["left_effector"]).shape, (3, 20))
        self.assertEqual(bridge.dispatches, 1)
        self.assertEqual(bridge._last_actor_grippers, [0., 0.])  # actor values stay in Auriga radians

    def test_isaac_disconnect_is_still_a_failure(self):
        bridge = self.bridge()
        bridge.disconnect()
        self.assertIsNone(bridge.terminal)
        self.assertEqual(bridge.failure, "g2_client_disconnected")

    def test_native_close_ends_the_episode(self):
        from auriga.robot.backends.robocoliseum.protocol import EpisodeEnded
        bridge = self.bridge("libuipc")
        bridge.disconnect_ends_episode = True
        ended = []
        bridge.on_episode_end = ended.append
        with ThreadPoolExecutor() as pool:
            done = pool.submit(bridge.step, command(4), timeout_s=5)
            bridge.next_command()
            bridge.mark_sent()
            bridge.disconnect()  # max_steps reached inside the chunk: the native process exits
            result = done.result(timeout=5)
        self.assertTrue(result["episode_done"])
        self.assertIsNone(bridge.failure)
        self.assertEqual(bridge.terminal["source"], "native_connection_closed")
        self.assertTrue(bridge.terminal["native_action_count_is_upper_bound"])
        self.assertEqual((bridge.confirmed_rows, ended[0]["native_action_count"]), (4, 4))
        with self.assertRaises(EpisodeEnded):
            bridge.step(command(), timeout_s=1)
        bridge.disconnect()  # the second close (reader and handler both close) changes nothing
        self.assertEqual(len(ended), 1)

    def test_native_transport_error_is_not_an_episode_end(self):
        bridge = self.bridge("libuipc")
        bridge.disconnect_ends_episode = True
        bridge.disconnect("ValueError: bad frame")
        self.assertEqual(bridge.failure, "ValueError: bad frame")
        bridge.disconnect()  # the handler's final close
        self.assertIsNone(bridge.terminal)
        self.assertIsNotNone(bridge.failure)

    def test_terminal_only_finalization(self):
        bridge = self.bridge("mujoco")
        bridge.disconnect_ends_episode = bridge.hold_terminal_only = True
        self.assertTrue(bridge.begin_hold(bridge._measured_hold_row(), 5))
        reply = bridge.next_command()
        self.assertEqual(reply, {"result": {"episode_done": True}})
        bridge.mark_sent()
        self.assertEqual(bridge.dispatches, 0)
        bridge.disconnect()
        self.assertEqual(bridge.wait_hold(lambda: False, 1), "completed")
        self.assertEqual(bridge.hold_rows, 0)


class BackendTests(unittest.TestCase):
    def backend(self, rc_changes=None, runtime="isaac", root=None, request=None):
        from auriga.core.config import Config
        from auriga.robot.backends.robocoliseum.backend import RobotBackend
        from auriga.robot.backends.robocoliseum.protocol import Bridge
        from test_robocoliseum_backend import Kinematics
        rc = dict(ISAAC, **(rc_changes or {}))
        if runtime != "isaac":
            rc.update(NATIVE, native_runtime=runtime, native_episode_rows={"libuipc": 2400, "newton": 600, "mujoco": 900}[runtime],
                      keepalive_hold_s={"libuipc": 100., "newton": 110., "mujoco": 45.}[runtime])
        overrides = {"robocoliseum": rc}
        if root is not None:
            overrides["backend"] = {"root": str(root)}
        config = Config.from_dict(overrides)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        bridge = Bridge()
        backend = RobotBackend(config=config, run_dir=temporary.name, bridge=bridge, kinematics=Kinematics(),
                               observation_profile="rgbd_proprio_calibrated_v1")
        self.addCleanup(backend.close)
        bridge.connect()
        bridge.receive(request or wuji_request())
        return backend, bridge

    def test_isaac_action_sends_hand_rows(self):
        from test_robocoliseum_embodiment_base import _identity
        backend, bridge = self.backend({"chunk_dispatch": True})
        self.assertFalse(bridge.disconnect_ends_episode)
        capabilities = backend.start()
        self.assertEqual(capabilities["robot_model_id"], "G2_crsB_wuji")
        wire = capabilities["gripper"]["native_wire"]
        self.assertEqual((wire["ee_type"], wire["effector_kind"], wire["values_per_side"], wire["mapping"]),
                         ("wuji", "hand_synergy", 20, "hand_synergy"))
        self.assertEqual((capabilities["body_control"]["waist"], capabilities["body_control"]["head"]), (True, True))
        information = backend.robot_information()
        self.assertEqual(information["embodiment"]["profile"], "g2_crsb_wuji")
        self.assertIn("Wuji", information["gripper_note"])
        action = dict(schema_version="0.1", type="RoboColiseumAction", action_id="w1", based_on_observation_id="o",
                      mode="absolute", frame_id="base_link", tcp_config_id="G2_omnipicker/native-eef", timeout_s=2.,
                      command=command(2, gripper=0.), **_identity())
        with ThreadPoolExecutor() as pool:
            output = pool.submit(backend.execute, action)
            sent = bridge.next_command()["result"]
            bridge.mark_sent()
            from auriga.robot.backends.robocoliseum.embodiments.wuji import PRESETS
            bridge.receive(wuji_request(gripper=hands(PRESETS["power"], PRESETS["power"])))
            receipt = output.result(timeout=5)
        self.assertEqual(np.asarray(sent["left_effector"]).shape, (2, 20))
        self.assertEqual(sent["left_effector"][-1], list(PRESETS["power"]))
        self.assertEqual(receipt["status"], "completed", receipt.get("reason"))

    def test_native_runtimes_configure_the_bridge(self):
        backend, bridge = self.backend(runtime="libuipc")
        self.assertTrue(bridge.disconnect_ends_episode)
        self.assertFalse(bridge.hold_terminal_only)
        self.assertEqual(backend.hold_to_end_rows, 2400)
        backend.start()
        bridge.confirmed_rows = 400
        hold = backend._hold_row()
        self.assertEqual(len(hold["left_arm"]["values"]), 2000)  # one chunk to the end of the episode
        self.assertNotIn("waist", hold)
        backend, bridge = self.backend(runtime="mujoco")
        self.assertTrue(bridge.hold_terminal_only)
        self.assertIsNone(backend.hold_to_end_rows)
        capabilities = backend.start()
        self.assertEqual((capabilities["body_control"]["waist"], capabilities["body_control"]["head"]), (False, False))
        from auriga.robot.backends.robocoliseum.contract import validate_command
        with self.assertRaisesRegex(ValueError, "g2_waist_not_on_this_robot"):
            validate_command(command(waist=True), backend.spec)

    def test_newton_fills_end_pose_from_the_native_urdf(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_root = root / PACKAGE / "app/robot_cfg"
            (config_root / "G2_crsB_wuji").mkdir(parents=True)
            mini_urdf(config_root / "G2_crsB_wuji/G2_crsB_wuji.urdf")
            (config_root / "G2_crsB_wuji.json").write_text(json.dumps({"robot": {
                "urdf_name": "/G2_crsB_wuji/G2_crsB_wuji.urdf", "robot_usd": "robot/G2_crsB_wuji/robot_fix.usda"}}))
            from auriga.core.config import Config
            from auriga.robot.backends.robocoliseum.backend import RobotBackend
            from auriga.robot.backends.robocoliseum.protocol import Bridge
            from test_robocoliseum_backend import Kinematics
            config = Config.from_dict({"backend": {"root": str(root)}, "robocoliseum": dict(
                ISAAC, **NATIVE, native_runtime="newton", native_episode_rows=600)})
            bridge = Bridge()
            backend = RobotBackend(config=config, run_dir=str(root / "run"), bridge=bridge, kinematics=Kinematics(),
                                   observation_profile="rgbd_proprio_calibrated_v1")
            self.addCleanup(backend.close)
            self.assertTrue(bridge.hold_terminal_only)
            bridge.connect()
            bridge.receive(wuji_request(end_pose=False))
            observation = bridge.observation(1)
            self.assertEqual(set(observation["states"]["end_pose"]), {"base_link", "arm_base_link"})
            backend.start()
            state = backend.observe()["robot_state"]
            self.assertEqual(len(state["arms"]["left"]["ee_pose"]["position_m"]), 3)
            self.assertNotIn("waist", state)


class ToolTests(unittest.TestCase):
    def test_tool_schema(self):
        from auriga.runtime.actions.robocoliseum import definition
        properties = definition(config().robocoliseum)["inputSchema"]["properties"]
        self.assertEqual(set(properties["command"]["properties"]) & {"waist", "head", "wheels"}, {"waist", "head"})
        stage = properties["stages"]["items"]["properties"]
        self.assertIn("flange + [0.0, 0.0, 0.125] m (approach along flange +z)", stage["tool_offset_local_m"]["description"])
        for runtime in ("newton", "mujoco"):
            properties = definition(native_rc(runtime))["inputSchema"]["properties"]
            self.assertEqual(set(properties["command"]["properties"]) & {"waist", "head", "wheels"}, set())


class StageLimitTests(unittest.TestCase):
    STACK = {"Acts": [{"ActionList": [{"ActionSetWaitAny": [{"Stack": "x"}, {"StepOut": 1500}]}]}], "Problem": "s",
             "ScoringByRobot": {"G2_crsB_wuji": {
                 "Acts": [{"ActionList": [{"ActionSetWaitAny": [{"PickUpOnGripper": "x|left_gripper"}, {"StepOut": 600}]},
                                          {"ActionSetWaitAny": [{"Stack": "x"}, {"StepOut": 1800}]}]}],
                 "ScoreLayout": "stack_bowls_pickup",
                 "ScoreCheckers": [{"PolicyDispatchBudget": {"steps": [{"checker": "PickUpOnGripper", "points": 10}]}}]}}}
    PACKAGE_TASK = {"Acts": [{"ActionList": [
        {"ActionSetWaitAny": [{"LiftUp": "c|0.05"}, {"StepOut": 600}]},
        {"ActionSetSuccessFirst": [{"MixedRules": {"mode": "and", "rules": []}}, {"Onfloor": "c|0"}, {"StepOut": 600}]}]}],
        "ScoreCheckers": [{"PolicyDispatchBudget": {"steps": []}}]}
    YAML = {
        "libuipc": "runtime: libuipc\napp:\n  headless: true\nbenchmark:\n  task_name: fold_cloth\n  num_instances: 10\n"
                   "libuipc:\n  task: fold_cloth\n  instance_base_xy_offsets:\n    - [0.03, -0.024]\n  max_steps: 2400\n"
                   "  fps: 30.0\n  infer_timeout: 120.0\ngeneralization:\n  material:\n    selection: enumerate\n",
        "newton": "runtime: newton\ntask_name: wok_flip\nsegments:\n  - \"Grasp the pan handle\"\nbenchmark:\n"
                  "  num_instances: 10\n  seed: 1398484294\nmax_steps: 600\ninference_timeout_s: 660\n",
        "mujoco": "benchmark:\n  backend: mujoco\n  task_name: rubik_cube_solve_2turn\n  num_instances: 10\nrubik:\n"
                  "  package_root: \"\"  # Defaults to <assets-root>/mujoco/rubik_cube.\n  timeout_seconds: 60.0\n"
                  "  control_hz: 30.0\n  action_time_scale: 2.0\n",
        "isaac": "app:\n  enable_rate_limit: true\nbenchmark:\n  task_name: table_task_2_g2_crsB_wuji\n"
                 "  platform: g2_crsb_wuji\n  sub_task_name: stack_bowls_wuji\n  num_instances: 20\n",
    }

    def test_scoring_by_robot(self):
        from auriga.apps.robocoliseum.stage_limits import extract_stage_step_limits
        with self.assertRaisesRegex(ValueError, "problem_scoring_variant_unsupported"):
            extract_stage_step_limits(self.STACK)
        self.assertEqual(extract_stage_step_limits(self.STACK, "G2_crsB_wuji"), [600, 1800])
        with self.assertRaisesRegex(ValueError, "stepout_inside_unsupported_node"):
            extract_stage_step_limits(self.PACKAGE_TASK)
        self.assertEqual(extract_stage_step_limits(self.PACKAGE_TASK, "G2_crsB_wuji"), [600, 600])
        with self.assertRaisesRegex(ValueError, "scoring_robot_unsupported"):
            extract_stage_step_limits(self.PACKAGE_TASK, "G1_omnipicker")

    def test_native_episode_step_out(self):
        from auriga.apps.robocoliseum.stage_limits import native_episode_step_out
        self.assertEqual(native_episode_step_out(self.YAML["libuipc"]), ("libuipc", 2400))
        self.assertEqual(native_episode_step_out(self.YAML["newton"]), ("newton", 600))
        self.assertEqual(native_episode_step_out(self.YAML["mujoco"]), ("mujoco", 1800))
        self.assertIsNone(native_episode_step_out(self.YAML["isaac"]))
        with self.assertRaisesRegex(ValueError, "native_max_steps_missing"):
            native_episode_step_out("runtime: newton\n")

    def case(self, root, task, rc, sub_task="stack_bowls_wuji"):
        return {"native": {"root": str(root)}, "task": task, "sub_task_name": sub_task, "layout_id": 0,
                "instruction_index": 0, "policy": {"config_snapshot": {"robocoliseum": rc}}}

    def test_read_official_step_limits(self):
        from auriga.apps.robocoliseum.stage_limits import read_official_step_limits
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / PACKAGE / "config").mkdir(parents=True)
            for name, text in (("g2crsbwuji_dexmanip_fold_cloth", self.YAML["libuipc"]),
                               ("g2crsbwuji_dexmanip_wok_flip", self.YAML["newton"]),
                               ("g2crsbwuji_dexmanip_rubik_cube_solve", self.YAML["mujoco"]),
                               ("g2crsbwuji_dexmanip_stack_bowls", self.YAML["isaac"])):
                (root / PACKAGE / "config" / (name + ".yaml")).write_text(text)
            folder = root / PACKAGE / "benchmark/config/llm_task/stack_bowls_wuji/0"
            folder.mkdir(parents=True)
            (folder / "instructions.json").write_text(json.dumps({"instructions": [{"instruction": "Stack"}]}))
            (folder / "problems.json").write_text(json.dumps({"problem1": self.STACK}))
            limits, source = read_official_step_limits(self.case(root, "g2crsbwuji_dexmanip_stack_bowls", ISAAC))
            self.assertEqual((limits, source["problem"]), ("[600,1800]", "problem1"))
            with self.assertRaisesRegex(ValueError, "problem_scoring_variant_unsupported"):
                read_official_step_limits(self.case(root, "g2crsbwuji_dexmanip_stack_bowls", {}))
            for task, runtime, expected in (("fold_cloth", "libuipc", "[2400]"), ("wok_flip", "newton", "[600]"),
                                            ("rubik_cube_solve", "mujoco", "[1800]")):
                with self.subTest(task=task):
                    case = self.case(root, "g2crsbwuji_dexmanip_" + task, dict(ISAAC, native_runtime=runtime), task)
                    limits, source = read_official_step_limits(case)
                    self.assertEqual((limits, source["scope"], source["runtime"]), (expected, "episode", runtime))
                    with self.assertRaisesRegex(ValueError, "native_runtime_does_not_match_task_config"):
                        read_official_step_limits(self.case(root, "g2crsbwuji_dexmanip_" + task, ISAAC, task))
            with self.assertRaisesRegex(ValueError, "native_runtime_does_not_match_task_config"):
                read_official_step_limits(self.case(root, "g2crsbwuji_dexmanip_stack_bowls",
                                                    dict(ISAAC, native_runtime="newton")))

    @unittest.skipUnless(GENIE36, "set AURIGA_GENIE36_ROOT to the Genie 3.6 checkout")
    def test_genie36_wuji_tasks(self):
        from auriga.apps.robocoliseum.stage_limits import read_official_step_limits
        expected = {"cover_cup_lid": "[1500,1500,600]", "pick_up_a_package": "[600,600]",
                    "stack_bowls_wuji": "[600,1800]", "take_the_book": "[1800,1800]",
                    "take_the_scissors": "[900,1200,1200]"}
        tasks = {"cover_cup_lid": "cover_cup_lid", "pick_up_a_package": "pick_up_a_package",
                 "stack_bowls_wuji": "stack_bowls", "take_the_book": "take_the_book",
                 "take_the_scissors": "take_the_scissors"}
        for sub, limits in expected.items():
            for layout in (0, 1, 2):
                with self.subTest(sub=sub, layout=layout):
                    case = dict(self.case(GENIE36, "g2crsbwuji_dexmanip_" + tasks[sub], ISAAC, sub), layout_id=layout)
                    self.assertEqual(read_official_step_limits(case)[0], limits)
        for task, runtime, limits in (("fold_cloth", "libuipc", "[2400]"), ("cloth_hanger", "libuipc", "[2400]"),
                                      ("drawstring_bag", "libuipc", "[2400]"), ("wok_flip", "newton", "[600]"),
                                      ("rubik_cube_solve", "mujoco", "[1800]")):
            with self.subTest(task=task):
                case = self.case(GENIE36, "g2crsbwuji_dexmanip_" + task, dict(ISAAC, native_runtime=runtime), task)
                self.assertEqual(read_official_step_limits(case)[0], limits)


class NotesTests(unittest.TestCase):
    def test_dexmanip_family_notes(self):
        from auriga.core.config import Config
        from auriga.robot.backends.robocoliseum.embodiments import family_notes
        on = Config.from_dict({"robocoliseum": {"s2_robot_notes_scope": "all"}}).robocoliseum
        off = Config().robocoliseum
        for task in ("cover_cup_lid", "pick_up_a_package", "stack_bowls", "take_the_book", "take_the_scissors",
                     "fold_cloth", "cloth_hanger", "drawstring_bag", "rubik_cube_solve", "wok_flip"):
            with self.subTest(task=task):
                name = "g2crsbwuji_dexmanip_" + task
                self.assertTrue(family_notes(name, "evaluator", on).startswith("Evaluator (Genie 3.6 dexmanip"))
                self.assertIn("index fingertip", family_notes(name, "mechanism", on))
                self.assertIsNone(family_notes(name, "evaluator", off))
        self.assertIsNone(family_notes("g2crsbwuji_dexmanip_unknown", "evaluator", on))


class BindingTests(unittest.TestCase):
    def test_bindings(self):
        from auriga.robot.backends.robocoliseum.embodiments import active_spec
        binding = json.loads(BINDING.read_text())
        spec = active_spec(config().robocoliseum)
        self.assertEqual((binding["version"], binding["robot_config"], binding["robot_usd"]),
                         (1, "G2_crsB_wuji.json", "robot/G2_crsB_wuji/robot_fix.usda"))
        self.assertEqual(binding["joint_groups"], dict(arms=spec.arm_joint_names, waist=list(spec.waist_joints),
                                                       head=list(spec.head_joints)))
        # The arms-only binding (newton/mujoco) is the full binding without waist and head.
        arms = json.loads(ARMS_BINDING.read_text())
        names = set(spec.arm_joint_names)
        self.assertEqual(arms, dict(binding, joint_groups=dict(binding["joint_groups"], waist=[], head=[]),
                                    joints=[joint for joint in binding["joints"] if joint["name"] in names]))
        self.assertEqual(ARMS_BINDING.read_text(), json.dumps(arms, indent=2) + "\n")
        newton = active_spec(native_rc("newton"))
        self.assertEqual(arms["joint_groups"], dict(arms=newton.arm_joint_names, waist=[], head=[]))


if __name__ == "__main__":
    unittest.main()
