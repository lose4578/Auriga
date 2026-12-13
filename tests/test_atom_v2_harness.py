"""Atom v2 harness regression suite: two-phase GripperTracker settlement, physical close verification,
removal of dummy hold synthesis, explicit_recent_v1 modulo-4 [M_j] regression, continuous IK head-camera ring
buffer, hello_ack capability fail-fast, omit_global_task & per-arm described flags, and v2 cadence defaults.

CPU only; runs in-process against FakeAtomServer when msgpack/websockets are present.
"""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from auriga.core.config import Config, ConfigError
from auriga.cortex.context import atom_delegation_gate, delegation_gate
from auriga.robot.motion.ee_chunk_motion import PolicyCaptureWriter
from auriga.runtime.policy import atom_levels, delegation, gripper_events
from auriga.runtime.policy.gripper_events import GripperTracker, verify_physical_close
from auriga.runtime.policy.policy_capture import HeadFrameRing
from auriga.runtime.policy.policy_workers.xpolicylab_ws_client import (
    AtomSession,
    chosen_task_levels,
    load_capture,
)
from test_atom_l1_gripper import GRASP, GRIP, L1 as L1_FIXED, PLACE, SUB, ends, rows
from test_atom_levels import LevelPolicy
from test_policy_delegation import CameraRobot, DelegationFixture, FakeMonitor, temporary

HAVE_WIRE = all(importlib.util.find_spec(name) for name in ("msgpack", "msgpack_numpy", "websockets"))
if HAVE_WIRE:
    from test_xpolicylab_client import STATE, images
    from xpolicylab_fake_server import FakeAtomServer
    from auriga.runtime.policy.delegate_policy import PolicyBridgeError, XPolicyLabProcessPolicy
    from auriga.runtime.policy.policy_workers.xpolicylab_ws_client import XPolicyLabClient


def _head(tag):
    return np.full((4, 4, 3), int(tag) % 251, dtype=np.uint8)


class PhysicalGripperRobot(CameraRobot):
    """CameraRobot that exposes measured physical finger positions & optional velocity per chunk."""

    def __init__(self, root, *, physical_sequence=(), **kwargs):
        super().__init__(root, **kwargs)
        self.physical_sequence = list(physical_sequence)
        self.physical_idx = 0
        self.current_physical = dict(opening_m=0.0888, goal_normalized=1.0, goal_source_kind="command")

    def observe(self):
        value = super().observe()
        value["robot_state"]["arms"]["left"]["gripper"] = dict(self.current_physical)
        return value

    def execute(self, action, progress_callback=None, cancel_flag=None):
        if self.physical_idx < len(self.physical_sequence):
            self.current_physical = dict(self.physical_sequence[self.physical_idx])
            self.physical_idx += 1
        return super().execute(action, progress_callback=progress_callback, cancel_flag=cancel_flag)


class ScriptedGripperPolicy(LevelPolicy):
    def __init__(self, script):
        super().__init__()
        self.script = list(script)

    def infer(self, capture_paths, instruction, task_instruction=None, task_levels=None):
        result = super().infer(capture_paths, instruction, task_instruction, task_levels)
        idx = len(self.calls) - 1
        if idx < len(self.script):
            left, right = self.script[idx]
        else:
            last = self.script[-1] if self.script else ([1.0], [1.0])
            left, right = [last[0][-1]] * 32, [last[1][-1]] * 32
        result["actions"] = rows(left, right)
        return result


# ----------------------------------------------------------------- 1. GripperTracker two-phase plateau & physical guard
class GripperPlateauSettlementTests(unittest.TestCase):
    def _tracker(self, left_init=1.0, left="close", right="none", **kwargs):
        tr = GripperTracker(dict(left=left_init, right=1.0), **kwargs)
        tr.begin(dict(left=left, right=right), 1)
        return tr

    def test_wide_object_plateau_at_0_60(self):
        # Wide object stops closing at 0.60: trigger at row 5 (0.78), settles at row 10 (3rd flat row @ 0.60).
        cmd = [1.0] * 4 + [0.89, 0.78, 0.68, 0.61, 0.60, 0.60, 0.60, 0.60] + [0.60] * 12
        tr = self._tracker()
        event = tr.scan(rows(cmd), 16)
        self.assertIsNotNone(event)
        self.assertEqual(event["row"], 5)
        self.assertEqual(event["trigger_row"], 5)
        self.assertEqual(event["settled_row"], 10)
        self.assertEqual(event["settled_by"], "plateau")
        self.assertAlmostEqual(event["gripper_at_settle"]["left"], 0.60)

    def test_thin_object_deep_close_at_0_10_does_not_cut_prematurely(self):
        # Thin object closes from 1.0 -> 0.10 over 9 rows: old code cut at row 7 (0.56); v2 waits until 0.10 plateau!
        cmd = [1.0] * 4 + [0.89, 0.78, 0.67, 0.56, 0.45, 0.34, 0.23, 0.12, 0.10, 0.10, 0.10, 0.10] + [0.10] * 8
        tr = self._tracker()
        event = tr.scan(rows(cmd), 24)
        self.assertIsNotNone(event)
        self.assertEqual(event["trigger_row"], 5)
        self.assertEqual(event["settled_row"], 15)
        self.assertAlmostEqual(event["gripper_at_settle"]["left"], 0.10)
        self.assertIn(event["settled_by"], ("plateau", "max_settle"))

    def test_slow_close_hits_max_close_settle_rows_cap(self):
        # Monotonic slow ramp (-0.04/row) never plateaus within 10 rows -> hits max_close_settle_rows=10 cap.
        cmd = [1.0] * 2 + [0.78 - 0.04 * i for i in range(20)]
        tr = self._tracker(max_close_settle_rows=10)
        event = tr.scan(rows(cmd), 24)
        self.assertIsNotNone(event)
        self.assertEqual(event["trigger_row"], 2)
        self.assertEqual(event["settled_row"], 12)
        self.assertEqual(event["settled_by"], "max_settle")

    def test_mid_close_at_chunk_boundary_continues_into_next_replan_chunk(self):
        # replan_steps=16: gripper crosses 0.80 at row 13 and is still falling at row 15 (0.56).
        chunk0 = [1.0] * 12 + [0.89, 0.78, 0.67, 0.56] + [0.45] * 16
        chunk1 = [0.45, 0.34, 0.23, 0.15, 0.15, 0.15, 0.15] + [0.15] * 25
        tr = self._tracker()
        first = tr.scan(rows(chunk0), 16, offset=0)
        self.assertIsNone(first, "Must NOT cut mid-close at chunk boundary")
        self.assertIsNotNone(tr.pending_settlement)
        second = tr.scan(rows(chunk1), 16, offset=16)
        self.assertIsNotNone(second)
        self.assertEqual(second["policy_step"], 13)
        self.assertEqual(second["settled_row"], 6)
        self.assertEqual(second["settled_policy_step"], 22)
        self.assertEqual(second["settled_by"], "next_chunk_plateau")
        self.assertAlmostEqual(second["gripper_at_settle"]["left"], 0.15)

    def test_open_settlement_waits_for_plateau(self):
        cmd = [0.2] * 3 + [0.45, 0.65, 0.82, 0.91, 0.96, 1.0, 1.0, 1.0, 1.0] + [1.0] * 12
        tr = self._tracker(left_init=0.2, left="open")
        event = tr.scan(rows(cmd), 16)
        self.assertIsNotNone(event)
        self.assertEqual(event["trigger_row"], 6)
        self.assertEqual(event["settled_row"], 11)
        self.assertEqual(event["settled_by"], "plateau")
        self.assertAlmostEqual(event["gripper_at_settle"]["left"], 1.0)

    def test_verify_physical_close_helper(self):
        arm_events = [dict(arm="left", gripper="closed", policy_step=10)]
        # Wide open physical jaw (0.043 + 0.043 = 0.086 m ~ 0.97 normalized) -> rejected!
        ok, info = verify_physical_close(dict(arms=dict(left=dict(gripper=dict(position_m=[0.043, 0.043])))), arm_events)
        self.assertFalse(ok)
        self.assertEqual(info["left"]["reason"], "jaw_still_open")
        # Closed on object (0.015 + 0.015 = 0.030 m ~ 0.34 normalized) -> confirmed!
        ok, info = verify_physical_close(dict(arms=dict(left=dict(gripper=dict(position_m=[0.015, 0.015])))), arm_events)
        self.assertTrue(ok)
        self.assertLess(info["left"]["aperture_normalized"], gripper_events.CLOSED_AT_MOST)
        # Still moving rapidly -> rejected!
        ok, info = verify_physical_close(
            dict(arms=dict(left=dict(gripper=dict(position_m=[0.02, 0.02], velocity_m_s=[0.08, 0.08])))),
            arm_events,
        )
        self.assertFalse(ok)
        self.assertEqual(info["left"]["reason"], "jaw_still_moving")


class PhysicalCloseDelegationLoopTests(DelegationFixture):
    def test_air_grasp_physical_aperture_blocks_blind_advance_to_place(self):
        # Chunk 0 commands close to 0.30 plateau, but physical jaw stays wide open (0.043, 0.043) -> blocked!
        # Chunk 1 keeps executing Grasp; physical jaw closes (0.012, 0.012) -> advances to Place!
        close_cmd = [1.0] * 3 + [0.89, 0.78, 0.60, 0.40, 0.30, 0.30, 0.30, 0.30] + [0.30] * 21
        hold_closed = [0.30] * 32
        open_cmd = [0.30] * 2 + [0.60, 0.85, 0.95, 1.0, 1.0, 1.0, 1.0] + [1.0] * 23
        policy = ScriptedGripperPolicy([(close_cmd, [1.0] * 32), (hold_closed, [1.0] * 32), (open_cmd, [1.0] * 32)])

        class RobotWithPhys(PhysicalGripperRobot):
            def __init__(self, root, **kwargs):
                super().__init__(
                    root,
                    physical_sequence=[
                        dict(opening_m=0.086, goal_normalized=0.30, goal_source_kind="command"),
                        dict(opening_m=0.024, goal_normalized=0.30, goal_source_kind="command"),
                        dict(opening_m=0.088, goal_normalized=1.0, goal_source_kind="command"),
                    ],
                    **kwargs,
                )

        harness, robot = self.harness(
            temporary(self),
            policy,
            wall_oss=dict(GRIP, replan_steps=16, atom_l1_monitor_every_chunks=2),
            robot_class=RobotWithPhys,
        )
        from auriga.runtime.tools.builtins import create_registry
        harness.tool_registry = create_registry((), runtime=harness)
        harness.delegate_monitor = FakeMonitor([])
        response = self.delegate(
            harness,
            call="phys-guard",
            sub_task=SUB,
            left_arm_motion=GRASP,
            **ends("close"),
            next_motions=[dict(left_arm_motion=PLACE, **ends("open"))],
        )
        self.assertTrue(response.success, response.data)
        # Policy ran Grasp TWICE (chunk 0 blocked by physical jaw still open, chunk 1 confirmed closed), then Place!
        self.assertEqual(policy.levels[0]["atom"]["left"], GRASP)
        self.assertEqual(policy.levels[1]["atom"]["left"], GRASP)
        self.assertEqual(policy.levels[2]["atom"]["left"], PLACE)
        unconfirmed_events = [
            e["payload"] for e in harness.store.events(limit=2000)
            if e["type"] == "policy_delegation.physical_close_unconfirmed"
        ]
        self.assertEqual(len(unconfirmed_events), 1)
        self.assertEqual(unconfirmed_events[0]["details"]["left"]["reason"], "jaw_still_open")
        self.assertEqual(response.data["receipt"]["stop_reason"], "motions_done")


class StalledCloseConfirmationTests(unittest.TestCase):
    """verify_physical_close accepts jaws that stopped on a wide object, not jaws that travel or never moved."""

    EVENTS = [dict(arm="left", gripper="closed", policy_step=85)]

    @staticmethod
    def _state(aperture):
        return dict(arms=dict(left=dict(gripper=dict(measured_normalized=aperture))))

    def _verify(self, aperture, history, step, waited=0, motion_start=None):
        return verify_physical_close(self._state(aperture), self.EVENTS, history=dict(left=history), policy_step=step,
                                     motion_start_step=motion_start, waited_rows=waited, max_wait_rows=10)

    def test_wide_object_stall_is_confirmed(self):
        # 2026-12-05 smoke, organize_table l1, alarm clock: 0.991 before the trigger (step 80), then 0.8768 / 0.8767.
        ok, info = self._verify(0.8768, [(0, 0.990), (80, 0.991)], 90)
        self.assertFalse(ok)  # the only earlier snapshot is before the trigger: the jaw was still travelling
        self.assertEqual(info["left"]["reason"], "jaw_still_open")
        self.assertFalse(info["left"]["stall"]["stalled"])
        ok, info = self._verify(0.8767, [(0, 0.990), (80, 0.991), (90, 0.8768)], 94, waited=4)
        self.assertTrue(ok)
        self.assertEqual(info["left"]["confirmed_by"], "stalled")
        stall = info["left"]["stall"]
        self.assertEqual((stall["since_policy_step"], stall["over_steps"], stall["reference_policy_step"]), (90, 4, 80))
        self.assertLessEqual(stall["change"], gripper_events.STALL_EPS)
        self.assertAlmostEqual(stall["closed_by"], 0.1143, places=3)
        self.assertEqual(info["left"]["waited_rows"], 4)

    def test_jaws_still_travelling_are_not_confirmed(self):
        for previous, now in ((0.95, 0.90), (0.905, 0.88)):  # 0.05 and 0.025 over 4 steps: still moving
            ok, info = self._verify(now, [(80, 0.99), (90, previous)], 94)
            self.assertFalse(ok)
            self.assertEqual(info["left"]["reason"], "jaw_still_open")
        # A snapshot fewer than STALL_MIN_STEPS steps back is no evidence of a stop: the window reaches back to 80.
        ok, info = self._verify(0.877, [(80, 0.99), (92, 0.877)], 94)
        self.assertFalse(ok)
        self.assertEqual(info["left"]["stall"]["since_policy_step"], 80)
        ok, info = self._verify(0.877, [(92, 0.877)], 94)
        self.assertFalse(ok)
        self.assertNotIn("stall", info["left"])

    def test_gripper_that_never_moved_is_not_confirmed(self):
        ok, info = self._verify(0.99, [(80, 0.99), (90, 0.99)], 94)
        self.assertFalse(ok)
        self.assertEqual(info["left"]["reason"], "jaw_still_open")
        self.assertLess(info["left"]["stall"]["closed_by"], gripper_events.STALL_MIN_CLOSURE)

    def test_jaw_at_rest_before_the_trigger_is_confirmed_by_stall(self):
        # A slow command ramp lets the jaw come to rest on a wide object (~0.885) before the command crosses 0.80
        # (trigger 85): there is no closure since the trigger, only since the open jaw of the motion.
        history = [(70, 0.990), (78, 0.8852), (82, 0.8850)]  # motion start (open jaw), then at rest before the trigger
        ok, info = self._verify(0.8848, history, 88, motion_start=70)
        self.assertTrue(ok)  # first check with a snapshot >= STALL_MIN_STEPS steps earlier (82)
        self.assertEqual(info["left"]["confirmed_by"], "stalled")
        stall = info["left"]["stall"]
        self.assertEqual((stall["since_policy_step"], stall["over_steps"], stall["reference_policy_step"]), (82, 6, 70))
        self.assertAlmostEqual(stall["reference_aperture"], 0.990)
        self.assertAlmostEqual(stall["closed_by"], 0.1052, places=4)
        # Only a snapshot fewer than STALL_MIN_STEPS steps back besides the open jaw: no evidence of a stop yet.
        ok, info = self._verify(0.8848, [(70, 0.990), (86, 0.8850)], 88, motion_start=70)
        self.assertFalse(ok)
        self.assertEqual((info["left"]["reason"], info["left"]["stall"]["since_policy_step"]), ("jaw_still_open", 70))

    def test_clock_snapshots_of_the_0c08a93_smoke(self):
        # 2026-12-05 smoke on 0c08a93, organize_table l1, alarm clock (trigger 80): the trigger snapshot caught the jaw
        # at 0.9199 on its way to rest at 0.8845, so the closure since the trigger stayed at 0.035 and the close timed
        # out; measured from the open jaw of the motion it is confirmed at the second check.
        events = [dict(arm="left", gripper="closed", policy_step=80)]
        history = [(0, 0.9909), (16, 0.9905), (32, 0.9904), (48, 0.9901), (64, 0.9907), (80, 0.9199), (85, 0.8845)]
        ok, info = verify_physical_close(self._state(0.8845), events, history=dict(left=history[:-1]), policy_step=85,
                                         motion_start_step=0, waited_rows=0, max_wait_rows=10)
        self.assertFalse(ok)  # the window reaches back to step 80: the jaw was still closing
        self.assertAlmostEqual(info["left"]["stall"]["change"], 0.0354, places=4)
        ok, info = verify_physical_close(self._state(0.8844), events, history=dict(left=history), policy_step=89,
                                         motion_start_step=0, waited_rows=4, max_wait_rows=10)
        self.assertTrue(ok)
        self.assertEqual(info["left"]["confirmed_by"], "stalled")
        self.assertEqual(info["left"]["stall"]["reference_policy_step"], 0)
        self.assertAlmostEqual(info["left"]["stall"]["closed_by"], 0.1065, places=4)

    def test_gripper_that_never_moved_in_its_motion_is_not_confirmed(self):
        ok, info = self._verify(0.99, [(70, 0.99), (80, 0.99), (90, 0.99)], 94, motion_start=70)
        self.assertFalse(ok)
        self.assertEqual(info["left"]["reason"], "jaw_still_open")
        self.assertEqual(info["left"]["stall"]["reference_policy_step"], 70)
        self.assertLess(info["left"]["stall"]["closed_by"], gripper_events.STALL_MIN_CLOSURE)

    def test_second_motion_uses_its_own_open_jaw(self):
        tracker = GripperTracker(dict(left=1.0, right=1.0))
        tracker.begin(dict(left="close", right="none"), 1, policy_step=0)
        self.assertEqual(tracker.motion_start_step, 0)
        for step, value in ((0, 0.99), (20, 0.88), (24, 0.88)):  # motion 1: grasp of a wide object
            tracker.record_aperture(step, self._state(value))
        tracker.begin(dict(left="open", right="none"), 2, policy_step=24)  # motion 2: release, opens to 0.93 only
        tracker.record_aperture(40, self._state(0.93))
        tracker.begin(dict(left="close", right="none"), 3)  # motion 3 starts at the latest snapshot
        self.assertEqual(tracker.motion_start_step, 40)

        def verify(aperture, step):
            return verify_physical_close(self._state(aperture), self.EVENTS, history=tracker.apertures,
                                         policy_step=step, motion_start_step=tracker.motion_start_step,
                                         waited_rows=0, max_wait_rows=10)

        # The jaw of motion 3 has not moved: measured from motion 1's open jaw (0.99) it would count as stalled.
        for step in (44, 48):
            tracker.record_aperture(step, self._state(0.93))
        ok, info = verify(0.93, 48)
        self.assertFalse(ok)
        stall = info["left"]["stall"]
        self.assertEqual((stall["reference_policy_step"], stall["closed_by"]), (40, 0.0))
        whole_call = gripper_events.stall_measurement(tracker.apertures["left"], 48, 0.93, None)
        self.assertTrue(whole_call["stalled"])
        # Then it closes on the next object and stops: confirmed from motion 3's own open jaw.
        for step in (52, 56):
            tracker.record_aperture(step, self._state(0.86))
        ok, info = verify(0.86, 56)
        self.assertTrue(ok)
        self.assertEqual(info["left"]["confirmed_by"], "stalled")
        self.assertEqual(info["left"]["stall"]["reference_policy_step"], 40)
        self.assertAlmostEqual(info["left"]["stall"]["closed_by"], 0.07)

    def test_narrow_full_close_is_confirmed_at_once(self):
        for history in ([], [(0, 1.0)], [(0, 1.0), (40, 0.99)]):
            ok, info = self._verify(0.30, history, 44)
            self.assertTrue(ok)
            self.assertEqual(info["left"]["confirmed_by"], "closed_at_most")
        ok, info = verify_physical_close(dict(arms=dict(left=dict(gripper=dict(position_m=[0.015, 0.015])))),
                                         self.EVENTS)
        self.assertTrue(ok)

    def test_unmeasured_backend_is_unchanged(self):
        for state in (None, {}, dict(arms=dict(left=dict(gripper=dict(command_normalized=0.3))))):
            ok, info = verify_physical_close(state, self.EVENTS, history=dict(left=[(0, 1.0)]), policy_step=12,
                                             waited_rows=0, max_wait_rows=10)
            self.assertTrue(ok)
            self.assertEqual(info["left"]["confirmed_by"], "unmeasured")
            self.assertIsNone(info["left"]["aperture_normalized"])

    def test_timeout_bound_advances_and_is_recorded(self):
        ok, info = self._verify(0.99, [(80, 0.99), (90, 0.99)], 98, waited=8)
        self.assertFalse(ok)
        ok, info = self._verify(0.99, [(80, 0.99), (90, 0.99), (98, 0.99)], 102, waited=12)
        self.assertTrue(ok)
        self.assertEqual((info["left"]["confirmed_by"], info["left"]["reason"], info["left"]["waited_rows"]),
                         ("timeout", "jaw_still_open", 12))


class StalledCloseDelegationLoopTests(DelegationFixture):
    """The loop keeps post-chunk aperture snapshots, confirms a stalled wide grasp after one short re-plan and bounds the
    waiting by max_close_settle_rows."""

    CLOSE = [1.0] * 3 + [0.89, 0.78, 0.72, 0.70, 0.70, 0.70, 0.70, 0.70] + [0.70] * 21
    HOLD = [0.70] * 32
    OPEN = [0.70] * 2 + [0.85, 0.95, 1.0, 1.0, 1.0, 1.0, 1.0] + [1.0] * 23

    def _run(self, openings, script):
        policy = ScriptedGripperPolicy([(cmd, [1.0] * 32) for cmd in script])

        class Robot(PhysicalGripperRobot):
            def __init__(self, root, **kwargs):
                super().__init__(root, physical_sequence=[dict(opening_m=value, goal_normalized=0.7,
                                                               goal_source_kind="command") for value in openings],
                                 **kwargs)

        harness, _ = self.harness(temporary(self), policy, wall_oss=dict(GRIP, replan_steps=16,
                                                                         atom_l1_monitor_every_chunks=8),
                                  robot_class=Robot)
        from auriga.runtime.tools.builtins import create_registry
        harness.tool_registry = create_registry((), runtime=harness)
        harness.delegate_monitor = FakeMonitor([])
        response = self.delegate(harness, call="stall", sub_task=SUB, left_arm_motion=GRASP, **ends("close"),
                                 next_motions=[dict(left_arm_motion=PLACE, **ends("open"))])
        self.assertTrue(response.success, response.data)
        unconfirmed = [e["payload"] for e in harness.store.events(limit=2000)
                       if e["type"] == "policy_delegation.physical_close_unconfirmed"]
        return policy, response.data["receipt"], unconfirmed

    def test_wide_grasp_stall_confirmed_after_one_short_replan(self):
        wide = 0.88 * gripper_events.ARX_MAX_OPENING_M  # jaws stop on an object ~78 mm wide
        policy, receipt, unconfirmed = self._run([wide, wide, gripper_events.ARX_MAX_OPENING_M],
                                                 [self.CLOSE, self.HOLD, self.OPEN])
        self.assertEqual([item["atom"]["left"] for item in policy.levels[:3]], [GRASP, GRASP, PLACE])
        self.assertEqual(len(unconfirmed), 1)
        self.assertEqual(unconfirmed[0]["details"]["left"]["reason"], "jaw_still_open")
        self.assertIn("stall", unconfirmed[0]["details"]["left"])
        close = receipt["atom_updates"][0]["close_confirmation"]["left"]
        self.assertEqual(close["confirmed_by"], "stalled")
        self.assertAlmostEqual(close["aperture_normalized"], 0.88)
        self.assertEqual(close["stall"]["over_steps"], 4)
        self.assertEqual(receipt["stop_reason"], "motions_done")

    def test_unconfirmed_close_times_out_after_max_close_settle_rows(self):
        still = 0.97 * gripper_events.ARX_MAX_OPENING_M  # the jaw never closes by a clear margin
        policy, receipt, unconfirmed = self._run([still] * 4 + [gripper_events.ARX_MAX_OPENING_M],
                                                 [self.CLOSE, self.HOLD, self.HOLD, self.HOLD, self.OPEN])
        self.assertEqual([item["atom"]["left"] for item in policy.levels[:5]], [GRASP] * 4 + [PLACE])
        # Settled at row 9 (10 rows), then 4-row re-plans: checks at 10, 14, 18 defer; at 22 it has waited 12 >= 10 rows.
        self.assertEqual([item["policy_steps"] for item in unconfirmed], [10, 14, 18])
        update = receipt["atom_updates"][0]
        self.assertEqual(update["policy_steps"], 22)
        self.assertEqual((update["close_confirmation"]["left"]["confirmed_by"],
                          update["close_confirmation"]["left"]["waited_rows"]), ("timeout", 12))
        self.assertEqual(receipt["stop_reason"], "motions_done")


# ----------------------------------------------------------------- 2. Dummy hold removal & v2 defaults
class NoDummyHoldAndDefaultsTests(unittest.TestCase):
    def test_v2_defaults_replan_16_and_monitor_every_2_chunks(self):
        defaults = Config.from_dict({}).wall_oss
        # Automatic (None): 16 rows and 2 chunks outside atom_l1_v1 with atom_level_updates = gripper.
        self.assertEqual((defaults.replan_steps, defaults.atom_l1_monitor_every_chunks), (None, None))
        self.assertEqual(delegation_gate.replan_steps(defaults), 16)
        self.assertEqual(delegation_gate.atom_l1_monitor_every_chunks(defaults), 2)
        self.assertEqual(delegation_gate.atom_settings(defaults)[0], 32)

    def test_dummy_hold_removed_from_config_gate_and_admission(self):
        defaults = Config.from_dict({}).wall_oss
        # The earlier harness's minimum motions and hold items are the defaults, used only with atom_level_updates =
        # gripper (tests/test_atom_l1_gripper.py MinMotionsHoldTextCheck / MinMotionsHoldLoopCheck); other modes get
        # the single-motion texts.
        self.assertEqual((defaults.atom_l1_min_motions, defaults.atom_l1_hold_steps), (2, 24))
        self.assertEqual(delegation_gate.atom_settings(defaults)[7:], (1, 0))
        self.assertNotIn("hold item", atom_delegation_gate.tool_description_l1(updates="gripper"))
        self.assertNotIn("hold item", atom_delegation_gate.developer_text_l1(updates="gripper"))

        settings = Config.from_dict(dict(wall_oss=GRIP)).wall_oss
        base = dict(observation_id="o", sub_task=SUB, left_arm_motion=GRASP, **ends("close"))
        # Empty next_motions item and both-Keep-still item are both rejected!
        for bad_next in (
            [dict(left_arm_ends_on="none", right_arm_ends_on="none")],
            [dict(left_arm_motion="Keep still", right_arm_motion="Keep still.", **ends())],
        ):
            with self.subTest(bad_next=bad_next), self.assertRaises(ValueError):
                delegation._request(dict(base, next_motions=bad_next), settings, 1000)
        # First motion with both arms Keep still is also rejected!
        with self.assertRaisesRegex(ValueError, "both arms cannot be Keep still"):
            delegation._request(
                dict(observation_id="o", sub_task=SUB, left_arm_motion="Keep still", right_arm_motion="keep still.", **ends()),
                settings,
                1000,
            )


# ----------------------------------------------------------------- 3. explicit_recent_v1, mod-4 regression, capabilities, IK ring
@unittest.skipUnless(HAVE_WIRE, "msgpack, msgpack_numpy and websockets required")
class AtomV2WireAndMemoryTests(unittest.TestCase):
    def test_explicit_recent_v1_modulo_4_regression_never_drops_mj(self):
        # Build 12 earlier atoms, then jump across an IK gap and test EVERY residue (now - start) % 4 in {0, 1, 2, 3}!
        server = FakeAtomServer()
        self.addCleanup(server.close)
        client = XPolicyLabClient(server.url, evaluation_id="eval-v2", trial_id="trial-v2", timeout_s=5.0)
        self.addCleanup(client.close)
        self.assertIn("explicit_recent_v1", client.capabilities)
        self.assertIn("omit_global_task", client.capabilities)
        self.assertEqual(client.policy_meta["replan_steps"], 16)

        session = AtomSession(client, replan_steps=16, instruction_levels="model_choice", recent_mode="explicit")
        self.assertEqual(session.effective_recent_mode, "explicit")
        levels = dict(global_task="Put fruits into basket.", sub_task=SUB, atom=dict(left=GRASP, right=None))

        # Record 12 distinct atoms at steps 0, 16, 32, ..., 176 (full 12 > capacity=10).
        session.reset(task_id="task", context_key="c0", memory="episode", episode_key="run/ep/1")
        step = 0
        for atom_idx in range(12):
            if atom_idx == 0:
                session.add_frames([_head(step)], [step])
            else:
                steps = list(range(step + 1, step + 17))
                session.add_frames([_head(s) for s in steps], steps)
                step += 16
            session.infer(images(atom_idx), STATE, "rendered", None, dict(levels, atom_key=atom_idx))

        # IK gap: actor moves robot from step 176 to step 500 without policy!
        session.reset(task_id="task", context_key="c1", memory="episode", episode_key="run/ep/1")
        session.add_frames([_head(500)], [500])

        # Check residues d = 0, 1, 2, 3, 4, 5, 6, 7 (specifically d = 3 and d = 7 where (now - start) % 4 == 3!).
        for delta in range(8):
            now_step = 500 + delta
            if delta > 0:
                session.add_frames([_head(now_step)], [now_step])
            res = session.infer(images(delta), STATE, "rendered", None, dict(levels, atom_key=100))
            obs = server.observations[-1]
            self.assertEqual(obs["sim_frame"], now_step)
            self.assertEqual(obs["atom_memory_v1"]["recent_mode"], "explicit")
            # NEVER drops to 0 on mod-4 == 3; ALWAYS retains full capacity=10 earlier [M_j] frames!
            self.assertEqual(len(res["long_term_frames"]), 10, f"delta={delta} (mod4={delta % 4})")
            self.assertEqual(res["recent_mode"], "explicit")
            expected_recent = [now_step - 4 * k for k in range(delta // 4, 0, -1)]
            self.assertEqual(res["recent_frame_ids"], expected_recent)
            self.assertEqual([a["sim_frame"] for a in obs["atom_memory_v1"]["atoms"][:-1]], res["long_term_frames"])
        self.assertEqual(server.errors, [])

    def test_hello_ack_capability_fail_fast_and_legacy_opt_in(self):
        legacy_server = FakeAtomServer(capabilities=(), policy_meta={})
        self.addCleanup(legacy_server.close)
        client = XPolicyLabClient(legacy_server.url, evaluation_id="e", trial_id="t", timeout_s=5.0)
        self.addCleanup(client.close)
        self.assertEqual(client.capabilities, frozenset())

        # Fail-fast when omit_global_task is requested against a legacy server.
        with self.assertRaisesRegex(ValueError, "policy_server_missing_capability:omit_global_task"):
            AtomSession(client, replan_steps=16, instruction_levels="model_choice", global_task="omit")

        # Fail-fast when explicit_recent_v1 is requested against a legacy server.
        with self.assertRaisesRegex(ValueError, "policy_server_missing_capability:explicit_recent_v1"):
            AtomSession(client, replan_steps=16, instruction_levels="model_choice", recent_mode="explicit")

        # Fail-fast on per-call omit_global_task=True against a legacy server.
        strict_session = AtomSession(client, replan_steps=16, instruction_levels="model_choice", recent_mode="auto")
        self.assertEqual(strict_session.effective_recent_mode, "strict")
        strict_session.reset(task_id="task", context_key="c0")
        strict_session.add_frames([_head(0)], [0])
        with self.assertRaisesRegex(ValueError, "policy_server_missing_capability:omit_global_task"):
            strict_session.infer(
                images(0),
                STATE,
                "rendered",
                None,
                dict(global_task="Task.", sub_task=SUB, atom=dict(left=GRASP, right=None), omit_global_task=True),
            )

        # Explicit opt-in allow_legacy_server=True allows running against legacy server.
        allowed = AtomSession(
            client,
            replan_steps=16,
            instruction_levels="model_choice",
            global_task="omit",
            allow_legacy_server=True,
        )
        self.assertTrue(allowed.omit_global_task)

        # Bridge process also fails fast on missing capability!
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(PolicyBridgeError, "policy_server_missing_capability:omit_global_task"):
                XPolicyLabProcessPolicy(
                    legacy_server.url,
                    python=sys.executable,
                    timeout_s=5.0,
                    replan_steps=16,
                    log_path=Path(tmp) / "bridge.log",
                    adapter="atom",
                    instruction_levels="model_choice",
                    atom_global_task="omit",
                )

    def test_continuous_ik_head_ring_populates_recent_on_mid_episode_call(self):
        server = FakeAtomServer()
        self.addCleanup(server.close)
        ring = HeadFrameRing(maxlen=64)
        # Simulate 60 IK steps (40..99) captured into the ring buffer before a mid-episode VLA call at step 100.
        for s in range(40, 100):
            ring.record(s, _head(s))
        self.assertEqual(len(ring), 60)

        with tempfile.TemporaryDirectory() as tmp:
            ring_cap = ring.write_history_capture(Path(tmp), before_sim_step=100)
            self.assertTrue(ring_cap["head_only"])
            obs_path = Path(tmp) / "obs_100.npz"
            np.savez(
                obs_path,
                head=np.stack([_head(100)]),
                sim_steps=np.asarray([100], dtype=np.int64),
                **{"final_" + c: v for c, v in images(1).items()},
                **{"state_" + k: v for k, v in STATE.items()},
            )
            policy = XPolicyLabProcessPolicy(
                server.url,
                python=sys.executable,
                timeout_s=5.0,
                replan_steps=16,
                log_path=Path(tmp) / "bridge.log",
                adapter="atom",
                instruction_levels="model_choice",
                atom_recent_mode="explicit",
            )
            try:
                self.assertIn("explicit_recent_v1", policy.metadata["capabilities"])
                self.assertEqual(policy.metadata["recent_mode"], "explicit")
                policy.reset(task_id="task", context_key="ctx-ik", memory="episode", episode_key="run/ep/1")
                res = policy.infer(
                    [ring_cap["path"], str(obs_path)],
                    "rendered",
                    None,
                    task_levels=dict(global_task="Task.", sub_task=SUB, atom=dict(left=GRASP, right=None)),
                )
                self.assertEqual(server.errors, [])
                self.assertEqual(res["sim_frame"], 100)
                # Full 15 real Recent view frames from IK ring buffer instead of blind rec=0!
                self.assertEqual(res["recent_frame_ids"], list(range(40, 100, 4)))
                self.assertEqual(len(res["recent_frame_ids"]), 15)
                obs = server.observations[-1]
                self.assertEqual(obs["atom_memory_v1"]["recent_mode"], "explicit")
                self.assertEqual([int(f["face_view"][0, 0, 0]) for f in obs["atom_memory_v1"]["recent"]],
                                 list(range(40, 100, 4)))
            finally:
                policy.close()

    def test_policy_capture_writer_add_head_bundles_ik_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = PolicyCaptureWriter(Path(tmp))
            sample_imgs = images(2)
            shape = sample_imgs["cam_head"].shape
            for s in (92, 96):
                writer.add_head(s, np.full(shape, s % 251, dtype=np.uint8))
            raw = dict(
                vision={c: dict(color=v) for c, v in sample_imgs.items()},
                state=STATE,
                instruction="Task.",
            )
            writer.add(100, raw)
            cap = writer.write()
            heads, imgs, st, sim_steps = load_capture(cap["path"])
            self.assertEqual(sim_steps, [92, 96, 100])
            self.assertEqual(len(heads), 3)
            self.assertIsNotNone(imgs)
            self.assertIsNotNone(st)

    def test_omit_global_task_per_call_and_per_arm_described_wire_contract(self):
        server = FakeAtomServer()
        self.addCleanup(server.close)
        client = XPolicyLabClient(server.url, evaluation_id="e", trial_id="t", timeout_s=5.0)
        self.addCleanup(client.close)
        # Session defaults to global_task="send", but per-call omit_global_task=True overrides it!
        session = AtomSession(client, replan_steps=16, instruction_levels="model_choice", global_task="send")
        session.reset(task_id="task", context_key="c0")
        session.add_frames([_head(0)], [0])
        atom_with_flags = dict(left=GRASP, right=None, left_described=True, right_described=False)
        res = session.infer(
            images(0),
            STATE,
            "rendered",
            None,
            dict(global_task="Overall episode task.", sub_task=SUB, atom=atom_with_flags, omit_global_task=True),
        )
        self.assertEqual(server.errors, [])
        obs = server.observations[-1]
        self.assertIs(obs["omit_global_task"], True)
        self.assertEqual(obs["instruction"], "Overall episode task.")
        self.assertEqual(obs["atom_task"], atom_with_flags)
        self.assertIsNone(res["task_levels"]["l3"])
        self.assertTrue(res["task_levels"]["global_task_omitted"])
        # Validate atom_levels.wire / render with left_described/right_described
        wired = atom_levels.wire(
            "Overall episode task.",
            dict(sub_task=SUB, left_arm_motion=GRASP, right_arm_motion=None, left_described=True, right_described=False),
        )
        self.assertEqual(wired["atom"], atom_with_flags)
        self.assertEqual(
            atom_levels.render(wired, omit_global_task=True).splitlines(),
            [f"Sub Task: {SUB}", f"Atom Task: Left arm: {GRASP}"],
        )
        # chosen_task_levels rejects non-bool described flag.
        with self.assertRaises(ValueError):
            chosen_task_levels(dict(global_task="Task.", atom=dict(left=GRASP, right=None, left_described="yes")))


# ----------------------------------------------------------------- 4. explicit_recent_v1 with RoboDojo tick units
TICKS = 10  # RoboDojo: sim_step counts physics ticks, native_step_ticks (obs.collect_interval) = 10 per control step


@unittest.skipUnless(HAVE_WIRE, "msgpack, msgpack_numpy and websockets required")
class AtomTickUnitsTests(unittest.TestCase):
    """Captures carry ``step_ticks``; explicit-mode frame ids are control steps (``sim_step // step_ticks``).

    Timeline used throughout: call 1 starts at control step 0 and infers at 0, 16 and 32 (its last chunk, 33..48, is
    executed but its capture is never consumed); the actor's own IK moves 49..120 fill the worker ring (64 deep:
    57..120); call 2 starts at 120.
    """

    LEVELS = dict(global_task="Task.", sub_task=SUB, atom=dict(left=GRASP, right=None))

    def setUp(self):
        self.server = FakeAtomServer()
        self.addCleanup(self.server.close)

    def _session(self):
        client = XPolicyLabClient(self.server.url, evaluation_id="e", trial_id="t", timeout_s=5.0)
        self.addCleanup(client.close)
        self.session = AtomSession(client, replan_steps=16, instruction_levels="model_choice", recent_mode="explicit")

    def _reset(self, call):
        self.session.reset(task_id="task", context_key="c%d" % call, memory="episode", episode_key="run/ep/1")

    def _add(self, steps, history=False):
        steps = list(steps)
        self.session.add_frames([_head(s) for s in steps], [s * TICKS for s in steps], history=history,
                                step_ticks=TICKS)

    def _infer(self):
        res = self.session.infer(images(0), STATE, "rendered", None, dict(self.LEVELS))
        self.assertEqual(self.server.errors, [])
        self.assertEqual(res["step_ticks"], TICKS)
        return res

    def _first_call(self):
        self._reset(1)
        self._add([0])
        self._infer()
        for start in (1, 17):
            self._add(range(start, start + 16))
            self._infer()

    def _assert_sent(self, res):
        memory = self.server.observations[-1]["atom_memory_v1"]
        self.assertEqual(self.server.observations[-1]["sim_frame"], res["sim_frame"])
        self.assertEqual([f["sim_frame"] for f in memory["recent"]], res["recent_frame_ids"])
        self.assertEqual([int(f["face_view"][0, 0, 0]) for f in memory["recent"]],
                         [s % 251 for s in res["recent_frame_ids"]])
        self.assertEqual([f["sim_frame"] for f in memory["atoms"][:-1]], res["long_term_frames"])

    def test_tick_units_recent_view_grows_4_8_12_15_inside_a_call(self):
        self._session()
        self._reset(1)
        self._add([0])
        res = self._infer()
        self.assertEqual((res["sim_frame"], res["recent_frame_ids"]), (0, []))
        counts = []
        for chunk in range(1, 6):
            now = 16 * chunk
            self._add(range(now - 15, now + 1))  # the 16 rows executed since the previous inference
            res = self._infer()
            self.assertEqual(res["sim_frame"], now)
            counts.append(len(res["recent_frame_ids"]))
            self.assertEqual(res["recent_frame_ids"], [now - 4 * k for k in range(counts[-1], 0, -1)])
            self.assertEqual(res["long_term_frames"], [])
            self._assert_sent(res)
        self.assertEqual(counts, [4, 8, 12, 15, 15])

    def test_tick_units_mid_episode_call_after_actor_motion_gets_full_recent_view(self):
        self._session()
        self._first_call()
        self._reset(2)
        self._add(range(57, 121))  # regular capture: worker-ring frames 57..119, then the current frame 120
        res = self._infer()
        self.assertEqual(res["sim_frame"], 120)
        self.assertEqual(res["recent_frame_ids"], [120 - 4 * k for k in range(15, 0, -1)])
        self.assertEqual(res["long_term_frames"], [0, 32])  # call 1's atom start and its hand-back frame
        self._assert_sent(res)
        self._add(range(121, 137))
        res = self._infer()
        self.assertEqual(res["recent_frame_ids"], [136 - 4 * k for k in range(15, 0, -1)])
        self.assertEqual(res["long_term_frames"], [0, 32])
        self._assert_sent(res)

    def test_tick_units_long_term_memory_holds_only_atom_starts_and_hand_back_frames(self):
        self._session()
        self._first_call()
        self._reset(2)
        self._add(range(57, 121))
        self._infer()
        for start in (121, 137):
            self._add(range(start, start + 16))
            res = self._infer()
        self.assertEqual(res["sim_frame"], 152)
        self.assertEqual(res["long_term_frames"], [0, 32])
        # Call 3 at 300: the robot moved without new worker-ring frames; the ring still holds 57..119, all older than
        # the latest recorded frame (152), so they are skipped instead of being renumbered after it.
        self._reset(3)
        self._add(list(range(57, 120)) + [300])
        res = self._infer()
        self.assertEqual(res["sim_frame"], 300)
        self.assertEqual(res["recent_frame_ids"], [])
        # Only real atom starts (0, 120) and hand-back frames (32, 152); never the frames just before the current one.
        self.assertEqual(res["long_term_frames"], [0, 32, 120, 152])
        self._assert_sent(res)
        self.assertEqual([f["sim_frame"] for f in self.server.observations[-1]["atom_memory_v1"]["atoms"]],
                         [0, 32, 120, 152, 300])

    def test_tick_units_sparse_history_frames_add_no_atom_starts_through_the_bridge(self):
        # End to end through the stdio bridge: npz captures carry step_ticks, the harness ring records a head frame at
        # every observation publish (every 5 control steps) and is passed first as a head-only history capture.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            shape = images(0)["cam_head"].shape
            raw = dict(vision={c: dict(color=v) for c, v in images(0).items()}, state=STATE, instruction="Task.")

            def head(step):
                return np.full(shape, step % 251, dtype=np.uint8)

            def capture(ring_steps, current):
                writer = PolicyCaptureWriter(tmp, step_ticks=TICKS)
                for s in ring_steps:
                    writer.add_head(s * TICKS, head(s))
                writer.add(current * TICKS, raw)
                return writer.write()

            ring = HeadFrameRing(maxlen=64)
            for s in range(0, 121, 5):
                ring.record(s * TICKS, head(s))
            policy = XPolicyLabProcessPolicy(self.server.url, python=sys.executable, timeout_s=5.0, replan_steps=16,
                                             log_path=tmp / "bridge.log", adapter="atom",
                                             instruction_levels="model_choice", atom_recent_mode="explicit")
            try:
                policy.reset(task_id="task", context_key="c1", memory="episode", episode_key="run/ep/1")
                for ring_steps, current in (((), 0), (range(1, 16), 16), (range(17, 32), 32)):
                    res = policy.infer([capture(ring_steps, current)["path"]], "rendered", None,
                                       task_levels=dict(self.LEVELS))
                    self.assertEqual(res["sim_frame"], current)
                policy.reset(task_id="task", context_key="c2", memory="episode", episode_key="run/ep/1")
                obs_capture = capture(range(57, 120), 120)
                self.assertEqual(obs_capture["step_ticks"], TICKS)
                ring_capture = ring.write_history_capture(tmp, before_sim_step=obs_capture["final_sim_step"],
                                                          exclude_steps=obs_capture["sim_steps"],
                                                          step_ticks=obs_capture["step_ticks"])
                self.assertEqual(ring_capture["step_ticks"], TICKS)
                self.assertEqual(ring_capture["sim_steps"], [s * TICKS for s in range(0, 56, 5)])
                self.assertEqual(load_capture(ring_capture["path"], with_step_ticks=True)[-1], TICKS)
                res = policy.infer([ring_capture["path"], obs_capture["path"]], "rendered", None,
                                   task_levels=dict(self.LEVELS))
                self.assertEqual(self.server.errors, [])
                self.assertEqual((res["sim_frame"], res["step_ticks"]), (120, TICKS))
                self.assertEqual(res["recent_frame_ids"], [120 - 4 * k for k in range(15, 0, -1)])
                # History frames 35..55 lie in the gap after the hand-back frame 32: no atom starts of their own.
                self.assertEqual(res["long_term_frames"], [0, 32])
                self._assert_sent(res)
                res = policy.infer([capture(range(121, 136), 136)["path"]], "rendered", None,
                                   task_levels=dict(self.LEVELS))
                self.assertEqual(res["recent_frame_ids"], [136 - 4 * k for k in range(15, 0, -1)])
                self.assertEqual(res["long_term_frames"], [0, 32])
                self.assertEqual(self.server.errors, [])
            finally:
                policy.close()


# ----------------------------------------------------------------- 5. final-chunk (tail) frames and the hand-back atom start
@unittest.skipUnless(HAVE_WIRE, "msgpack, msgpack_numpy and websockets required")
class AtomTailFramesTests(unittest.TestCase):
    """End to end through the stdio bridge, npz captures with step_ticks (ids below are control steps).

    Call 1 infers at 0, 16, 32, 48 and 64; its final chunk executes 65..80. With ``add_tail_frames`` that chunk reaches
    the session at the call end, so the call's true last frame is 80.
    """

    LEVELS = dict(global_task="Task.", sub_task=SUB, atom=dict(left=GRASP, right=None))

    def setUp(self):
        self.server = FakeAtomServer()
        self.addCleanup(self.server.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.shape = images(0)["cam_head"].shape

    def _head(self, step):
        return np.full(self.shape, step % 251, dtype=np.uint8)

    def _capture(self, ring_steps, executed):
        """A worker capture: head-only ring frames, then executed steps (the last one carries the full inputs)."""
        writer = PolicyCaptureWriter(self.tmp, step_ticks=TICKS)
        for s in ring_steps:
            writer.add_head(s * TICKS, self._head(s))
        for s in executed:
            vision = {c: dict(color=(self._head(s) if c == "cam_head" else v)) for c, v in images(0).items()}
            writer.add(s * TICKS, dict(vision=vision, state=STATE, instruction="Task."))
        return writer.write()["path"]

    def _policy(self, mode="explicit"):
        policy = XPolicyLabProcessPolicy(self.server.url, python=sys.executable, timeout_s=5.0, replan_steps=16,
                                         log_path=self.tmp / "bridge.log", adapter="atom",
                                         instruction_levels="model_choice", atom_recent_mode=mode)
        self.addCleanup(policy.close)
        return policy

    def _infer(self, policy, paths, now):
        res = policy.infer(paths, "rendered", None, task_levels=dict(self.LEVELS))
        self.assertEqual(self.server.errors, [])
        self.assertEqual(res["sim_frame"], now)
        if res.get("recent_mode") == "explicit":
            memory = self.server.observations[-1]["atom_memory_v1"]
            self.assertEqual([int(f["face_view"][0, 0, 0]) for f in memory["recent"] + memory["atoms"][:-1]],
                             [s % 251 for s in res["recent_frame_ids"] + res["long_term_frames"]])
        return res

    def _atoms_sent(self):
        return [f["sim_frame"] for f in self.server.observations[-1]["atom_memory_v1"]["atoms"]]

    def _first_call(self, policy, tail=True):
        policy.reset(task_id="task", context_key="c1", memory="episode", episode_key="run/ep/1")
        pending = self._capture((), [0])
        for now in (0, 16, 32, 48, 64):
            self._infer(policy, [pending], now)
            pending = self._capture((), range(now + 1, now + 17))
        return policy.add_tail_frames([pending]) if tail else None

    def test_tail_frames_give_a_call_started_right_after_now_minus_4_and_15_recent_frames(self):
        policy = self._policy()
        reply = self._first_call(policy)
        self.assertEqual((reply["added"], reply["last_frame"]), (16, 80))
        self.assertNotIn("error", reply)
        policy.reset(task_id="task", context_key="c2", memory="episode", episode_key="run/ep/1")
        res = self._infer(policy, [self._capture((), [80])], 80)
        self.assertEqual(res["recent_frame_ids"], [80 - 4 * k for k in range(15, 0, -1)])
        # The call starts on the frame the previous one ended on: no hand-back start, only the call's own start.
        self.assertEqual(res["long_term_frames"], [0])
        self.assertEqual(self._atoms_sent(), [0, 80])
        res = self._infer(policy, [self._capture((), range(81, 97))], 96)
        self.assertEqual(res["long_term_frames"], [0])
        self.assertEqual(len(res["recent_frame_ids"]), 15)

    def test_without_tail_frames_now_minus_4_is_missing(self):
        # The pre-fix behaviour, for contrast: 65..79 never reached the session, so the chain breaks at now - 4.
        policy = self._policy()
        self._first_call(policy, tail=False)
        policy.reset(task_id="task", context_key="c2", memory="episode", episode_key="run/ep/1")
        res = self._infer(policy, [self._capture((), [80])], 80)
        self.assertEqual(res["recent_frame_ids"], [])

    def test_strict_mode_sends_no_tail_frames_and_the_session_ignores_them(self):
        policy = self._policy("strict")
        self.assertEqual(policy.metadata["recent_mode"], "strict")
        self.assertIsNone(self._first_call(policy))  # no exchange at all: the strict stdio stream is unchanged
        policy.reset(task_id="task", context_key="c2", memory="episode", episode_key="run/ep/1")
        policy.infer([self._capture((), [80])], "rendered", None, task_levels=dict(self.LEVELS))
        self.assertEqual(self.server.errors, [])
        client = XPolicyLabClient(self.server.url, evaluation_id="e", trial_id="t", timeout_s=5.0)
        self.addCleanup(client.close)
        session = AtomSession(client, replan_steps=16, instruction_levels="model_choice", recent_mode="strict")
        session.reset(task_id="task", context_key="c0")
        session.add_frames([self._head(0)], [0], step_ticks=TICKS)
        session.infer(images(0), STATE, "rendered", None, dict(self.LEVELS))
        clock, frames = session.clock, sorted(session.frames)
        self.assertEqual(session.add_tail_frames([self._head(s) for s in range(1, 17)],
                                                 [s * TICKS for s in range(1, 17)], step_ticks=TICKS), 0)
        self.assertEqual((session.clock, sorted(session.frames)), (clock, frames))

    def test_hand_back_start_is_added_once_when_the_actor_moved(self):
        policy = self._policy()
        self._first_call(policy)
        policy.reset(task_id="task", context_key="c2", memory="episode", episode_key="run/ep/1")
        # The actor's IK steps 237..299 are in the worker ring of the call-start capture.
        res = self._infer(policy, [self._capture(range(237, 300), [300])], 300)
        self.assertEqual(res["recent_frame_ids"], [300 - 4 * k for k in range(15, 0, -1)])
        self.assertEqual(res["long_term_frames"], [0, 80])  # call 1's start and its true last frame
        self.assertEqual(self._atoms_sent(), [0, 80, 300])
        for now in (316, 332):
            res = self._infer(policy, [self._capture((), range(now - 15, now + 1))], now)
            self.assertEqual(res["long_term_frames"], [0, 80])

    def test_history_frames_alone_create_no_atom_start(self):
        policy = self._policy()
        self._first_call(policy)
        ring = HeadFrameRing(maxlen=64)
        for s in range(85, 300, 5):  # the harness ring: one head frame per observation, every 5 control steps
            ring.record(s * TICKS, self._head(s))
        policy.reset(task_id="task", context_key="c2", memory="episode", episode_key="run/ep/1")
        history = ring.write_history_capture(self.tmp, before_sim_step=300 * TICKS, exclude_steps=[300 * TICKS],
                                             step_ticks=TICKS)
        res = self._infer(policy, [history["path"], self._capture((), [300])], 300)
        self.assertEqual(res["recent_frame_ids"], [])  # 295 -> 300 is a gap: a new segment, no recent frames yet
        self.assertEqual(res["long_term_frames"], [0, 80])  # only the hand-back start, none per history frame
        self.assertEqual(self._atoms_sent(), [0, 80, 300])
        res = self._infer(policy, [self._capture((), range(301, 317))], 316)
        self.assertEqual(res["long_term_frames"], [0, 80])
        self.assertEqual(res["recent_frame_ids"], [300, 304, 308, 312])


class TailFramesDelegationTests(DelegationFixture):
    """The delegation loop hands the final chunk's capture to the policy before discarding it; a failure there never
    changes the call's result."""

    def _run(self, policy):
        from auriga.runtime.tools.builtins import create_registry
        harness, robot = self.harness(temporary(self), policy,
                                      wall_oss=dict(GRIP, replan_steps=16, atom_memory="episode"),
                                      robot_class=CameraRobot)
        harness.tool_registry = create_registry((), runtime=harness)
        harness.delegate_monitor = FakeMonitor(["done"])
        response = self.delegate(harness, call="tail", sub_task=SUB, left_arm_motion=GRASP, **ends("none"))
        self.assertTrue(response.success, response.data)
        finished = [e["payload"] for e in harness.store.events(limit=2000)
                    if e["type"] == "policy_delegation.finished"][-1]
        self.assertTrue(robot.captures)
        self.assertFalse(any(path.exists() for path in robot.captures))  # every capture is still deleted
        return response.data["receipt"], finished, robot

    def test_tail_capture_is_passed_once_and_a_failure_does_not_alter_the_result(self):
        class TailPolicy(LevelPolicy):
            def add_tail_frames(self, capture_paths):
                self.tails = getattr(self, "tails", []) + [[(Path(p), Path(p).exists()) for p in capture_paths]]
                return dict(status="tail_frames_added", added=16, last_frame=32)

        class FailingTailPolicy(LevelPolicy):
            def add_tail_frames(self, capture_paths):
                raise RuntimeError("policy_client_response_timeout")

        plain = self._run(LevelPolicy())
        policy = TailPolicy()
        merged = self._run(policy)
        failed = self._run(FailingTailPolicy())
        keys = ("status", "stop_reason", "stop_detail", "policy_steps_used", "inference_calls")
        for receipt, _, _ in (merged, failed):
            self.assertEqual({k: receipt[k] for k in keys}, {k: plain[0][k] for k in keys})
        self.assertEqual(plain[0]["stop_reason"], "monitor_done")
        self.assertNotIn("tail_frames", plain[1])
        # Called once, with the final chunk's capture, while the file still existed.
        self.assertEqual(policy.tails, [[(merged[2].captures[-1], True)]])
        self.assertEqual(merged[1]["tail_frames"], dict(captures=1, added=16, last_frame=32))
        self.assertEqual(failed[1]["tail_frames"]["captures"], 1)
        self.assertIn("RuntimeError: policy_client_response_timeout", failed[1]["tail_frames"]["error"])


class PerCallOmitGlobalTaskDelegationTests(DelegationFixture):
    def test_per_call_omit_global_task_and_ik_ring_wired_in_harness(self):
        captured_paths_count = []

        class RecordingPolicy(LevelPolicy):
            def infer(self, capture_paths, instruction, task_instruction=None, task_levels=None):
                captured_paths_count.append(len(capture_paths))
                return super().infer(capture_paths, instruction, task_instruction, task_levels)

        policy = RecordingPolicy()
        policy.metadata = dict(policy.metadata, recent_mode="explicit")  # the ring is handed over in explicit mode only
        harness, robot = self.harness(
            temporary(self),
            policy,
            wall_oss=dict(GRIP, replan_steps=16, atom_memory="episode", atom_global_task="send"),
            robot_class=CameraRobot,
        )
        from auriga.runtime.tools.builtins import create_registry
        harness.tool_registry = create_registry((), runtime=harness)
        harness.delegate_monitor = FakeMonitor(["done"])
        # Simulate IK head frames buffered before a mid-episode delegation at step 20.
        robot.sim_step = 20
        harness.observe()
        for s in range(4, 20):
            harness.record_ik_head_frame(s, _head(s))
        response = self.delegate(
            harness,
            call="per-call-omit",
            sub_task=SUB,
            left_arm_motion=GRASP,
            omit_global_task=True,
            **ends("none"),
        )
        self.assertTrue(response.success, response.data)
        # First infer call received BOTH the IK head ring capture AND the current policy_observation capture!
        self.assertEqual(captured_paths_count[0], 2)
        # Per-call omit_global_task=True omitted Global Task from rendered receipt & set flag on task_levels!
        self.assertIs(policy.levels[0]["omit_global_task"], True)
        receipt = response.data["receipt"]
        self.assertFalse(receipt["instruction"].startswith("Global Task:"))
        record = harness.store.read("policy_delegation_request", receipt["delegation_id"])
        self.assertEqual(record["policy_task_levels"]["atom_global_task"], "omit")
        # Pinned atom_l1_monitor_every_chunks=2 x replan_steps=16 = 32 steps before first supervisor check!
        self.assertEqual(receipt["policy_steps_used"], 32)


# ----------------------------------------------------------------- 4. post-close continuation (atom_l1_post_close_steps)
# sha256[:16] of the atom_l1_v1 tool description and startup guidance at 18cffa5 (call_budget_max_steps 144,
# replan_steps 16, supervisor 64 / 1 / 0.8), per atom_level_updates / atom_global_task / atom_l1_use.
BASE_TEXT_SHA = {
    "fixed/send/every": ("abad00a3a56de8cf", "59dfe63faaa098cd"),
    "fixed/send/suited": ("789bd81772fa2889", "cdb5a2e2404c7dd9"),
    "fixed/omit/every": ("b51a80d692382c0d", "3da8c746080253ec"),
    "fixed/omit/suited": ("01468b96fbca890b", "5239353f54a7af05"),
    "gripper/send/every": ("ea598447831c542b", "4e90d5c3ba87394e"),
    "gripper/send/suited": ("ae442c2da277fb9f", "68be69e05e7e7d8c"),
    "gripper/omit/every": ("30bada8dbb51091a", "63e5ebd7f5ffc44b"),
    "gripper/omit/suited": ("db94c3b0deb3e49d", "7ab625669801cbc5"),
}


def _l1_texts(settings):
    """(tool description, startup guidance) of an atom_l1_v1 settings object, as the run builds them."""
    atom = delegation_gate.atom_settings(settings)
    budget = delegation_gate.published_budget(settings)
    tool = delegation_gate.tool_description("atom_l1_v1", budget, 64, 1, 0.8, atom=atom)
    developer = atom_delegation_gate.developer_text_l1(budget, atom[0], 1, 0.8, atom[1], atom[3], atom[4], atom[2],
                                                       atom[5])
    return tool, developer


class PostCloseContinuationTests(DelegationFixture):
    """wall_oss.atom_l1_post_close_steps: after the last motion's close the policy keeps running under the same texts for
    exactly N executed steps; open-ending and non-final motions are unaffected; takeover ends it, done does not; budgets
    shorten it; N = 0 is the base behaviour."""

    CLOSE = StalledCloseDelegationLoopTests.CLOSE   # settles at row 9: the close chunk executes 10 rows
    HOLD = StalledCloseDelegationLoopTests.HOLD
    OPEN = StalledCloseDelegationLoopTests.OPEN
    NARROW = 0.30 * gripper_events.ARX_MAX_OPENING_M   # confirmed at once (closed_at_most)

    def _run(self, script, post_close=24, openings=None, verdicts=(), every=8, next_motions=None, **wall_oss):
        policy = ScriptedGripperPolicy([(cmd, [1.0] * 32) for cmd in script])
        openings = openings if openings is not None else [self.NARROW] * 8

        class Robot(PhysicalGripperRobot):
            def __init__(self, root, **kwargs):
                super().__init__(root, physical_sequence=[dict(opening_m=value, goal_normalized=0.7,
                                                               goal_source_kind="command") for value in openings],
                                 **kwargs)

        harness, _ = self.harness(temporary(self), policy, wall_oss=dict(
            GRIP, replan_steps=16, atom_l1_monitor_every_chunks=every, atom_l1_post_close_steps=post_close, **wall_oss),
            robot_class=Robot)
        from auriga.runtime.tools.builtins import create_registry
        harness.tool_registry = create_registry((), runtime=harness)
        harness.delegate_monitor = FakeMonitor(list(verdicts))
        extra = dict(next_motions=next_motions) if next_motions is not None else {}
        response = self.delegate(harness, call="post-close", sub_task=SUB, left_arm_motion=GRASP, **ends("close"),
                                 **extra)
        self.assertTrue(response.success, response.data)
        finished = [e["payload"] for e in harness.store.events(limit=2000)
                    if e["type"] == "policy_delegation.finished"][-1]
        summary = harness.store.read_state("runtime", "policy_delegation")
        return policy, response.data["receipt"], finished, summary

    def test_continuation_runs_exactly_n_steps_after_a_confirmed_final_close_with_unchanged_texts(self):
        policy, receipt, finished, summary = self._run([self.CLOSE, self.OPEN, [1.0] * 32], post_close=24)
        rows = [item["executed_rows"] for item in finished["inferences"]]
        self.assertEqual(rows, [10, 16, 8])   # 24 = 16 + 8 after the close chunk
        self.assertEqual(receipt["policy_steps_used"], 34)
        self.assertEqual((receipt["status"], receipt["stop_reason"]), ("finished", "motions_done"))
        self.assertTrue(receipt["stop_detail"].endswith("in the last motion (1 of 1); then 24 more policy steps after "
                                                        "the close"), receipt["stop_detail"])
        self.assertEqual(receipt["post_close"], dict(requested=24, executed=24, start_policy_step=10,
                                                     ended_by="elapsed", done_verdicts=0))
        # Same texts and the same atom for every inference: no atom update, no new atom key.
        self.assertEqual(len(policy.levels), 3)
        self.assertTrue(all(levels == policy.levels[0] for levels in policy.levels), policy.levels)
        self.assertEqual(receipt["atom_updates"], [])
        self.assertEqual(receipt["motion_reached"], 1)
        self.assertEqual([item.get("post_close") for item in finished["inferences"]], [None, True, True])
        # The re-opening commanded in the continuation is listed but ends nothing.
        self.assertEqual(len(receipt["end_events"]), 1)
        late = [item for item in receipt["ignored_gripper_events"] if item.get("post_close")]
        self.assertEqual([(item["arm"], item["gripper"]) for item in late], [("left", "opened")])
        self.assertEqual(finished["gate_log"]["post_close"], receipt["post_close"])
        self.assertEqual(summary["post_close_calls"], 1)
        self.assertEqual(summary["calls"][-1]["post_close"], receipt["post_close"])

    def test_continuation_follows_a_close_confirmed_by_timeout(self):
        still = 0.97 * gripper_events.ARX_MAX_OPENING_M   # never confirmed: advances by the timeout bound at 22
        policy, receipt, finished, _ = self._run([self.CLOSE] + [self.HOLD] * 6, post_close=24,
                                                 openings=[still] * 8)
        self.assertEqual(receipt["post_close"]["start_policy_step"], 22)
        self.assertEqual((receipt["post_close"]["executed"], receipt["post_close"]["ended_by"]), (24, "elapsed"))
        self.assertEqual(receipt["policy_steps_used"], 46)
        self.assertEqual(finished["inferences"][3]["physical_close"]["left"]["confirmed_by"], "timeout")

    def _place_list(self, post_close):
        return self._run([self.CLOSE, self.OPEN, self.HOLD], post_close=post_close,
                         openings=[self.NARROW, gripper_events.ARX_MAX_OPENING_M, gripper_events.ARX_MAX_OPENING_M],
                         next_motions=[dict(left_arm_motion=PLACE, **ends("open"))])

    @staticmethod
    def _call_outcome(receipt, finished):
        keys = ("status", "stop_reason", "stop_detail", "policy_steps_used", "inference_calls", "motion_reached",
                "end_events", "ignored_gripper_events")
        updates = [{key: value for key, value in item.items()} for item in receipt["atom_updates"]]
        return ({key: receipt[key] for key in keys}, updates, [item["executed_rows"] for item in finished["inferences"]])

    def test_no_continuation_after_an_open_ending_final_motion(self):
        policy, receipt, finished, summary = self._place_list(24)
        _, base_receipt, base_finished, _ = self._place_list(0)
        self.assertEqual(receipt["stop_reason"], "motions_done")
        self.assertIn("left gripper opened", receipt["stop_detail"])
        self.assertNotIn("post_close", receipt)
        self.assertEqual(self._call_outcome(receipt, finished), self._call_outcome(base_receipt, base_finished))
        self.assertIsNone(finished["gate_log"].get("post_close"))
        self.assertEqual(summary["post_close_calls"], 0)

    def test_no_continuation_after_a_non_final_close(self):
        policy, receipt, finished, _ = self._place_list(24)
        _, base_receipt, _, _ = self._place_list(0)
        # The close of motion 1 switches to PLACE at once, at the same step as without the option.
        self.assertEqual([levels["atom"]["left"] for levels in policy.levels[:2]], [GRASP, PLACE])
        self.assertEqual(receipt["atom_updates"][0]["policy_steps"], 10)
        self.assertEqual(receipt["atom_updates"], base_receipt["atom_updates"])
        self.assertFalse(any(item.get("post_close") for item in finished["inferences"]))

    def test_takeover_during_the_continuation_ends_the_call_as_usual(self):
        # A check after every chunk: normal at 10 (the close chunk), takeover at 26 (first continuation chunk).
        policy, receipt, finished, _ = self._run([self.CLOSE, self.HOLD, self.HOLD], post_close=24,
                                                 verdicts=["normal", "takeover"], every=1)
        self.assertEqual((receipt["status"], receipt["stop_reason"]), ("finished", "monitor_takeover"))
        self.assertEqual(receipt["post_close"], dict(requested=24, executed=16, start_policy_step=10,
                                                     ended_by="takeover", done_verdicts=0))
        self.assertEqual(receipt["policy_steps_used"], 26)
        self.assertNotIn("after the close", receipt["stop_detail"])

    def test_done_verdict_does_not_end_the_continuation_early(self):
        policy, receipt, finished, _ = self._run([self.CLOSE, self.HOLD, self.HOLD], post_close=24,
                                                 verdicts=["done", "done", "done"], every=1)
        self.assertEqual(receipt["stop_reason"], "motions_done")
        self.assertEqual(receipt["policy_steps_used"], 34)
        # Checks at 10 and 26 judged done and were only counted; the call ended by elapsing before a third check.
        self.assertEqual(receipt["post_close"]["done_verdicts"], 2)
        self.assertEqual(receipt["post_close"]["ended_by"], "elapsed")
        self.assertEqual(receipt["monitor"]["verdicts"]["done"], 2)

    def test_budget_exhaustion_shortens_the_continuation_and_is_recorded(self):
        policy, receipt, finished, summary = self._run([self.CLOSE, self.HOLD, self.HOLD], post_close=24,
                                                       call_budget_max_steps=30)
        self.assertEqual(receipt["max_policy_steps"], 30)
        self.assertEqual([item["executed_rows"] for item in finished["inferences"]], [10, 16, 4])
        self.assertEqual((receipt["status"], receipt["stop_reason"]), ("finished", "motions_done"))
        self.assertEqual(receipt["post_close"], dict(requested=24, executed=20, start_policy_step=10, ended_by="budget",
                                                     budget="max_policy_steps", done_verdicts=0))
        self.assertTrue(receipt["stop_detail"].endswith("then 20 more policy steps after the close of 24 (step budget "
                                                        "reached)"), receipt["stop_detail"])
        self.assertEqual(summary["post_close_calls"], 1)

    def test_zero_reproduces_the_base_behaviour_records_and_texts(self):
        policy, receipt, finished, summary = self._run([self.CLOSE, self.HOLD], post_close=0)
        self.assertEqual([item["executed_rows"] for item in finished["inferences"]], [10])
        self.assertEqual((receipt["stop_reason"], receipt["policy_steps_used"]), ("motions_done", 10))
        self.assertRegex(receipt["stop_detail"], r"^left gripper closed at policy step \d+ in the last motion \(1 of 1\)$")
        self.assertNotIn("post_close", receipt)
        self.assertNotIn("post_close", finished["gate_log"])
        self.assertNotIn("post_close", finished["inferences"][0])
        self.assertNotIn("post_close_calls", summary)
        self.assertNotIn("post_close", summary["calls"][-1])
        import hashlib
        for name, expected in BASE_TEXT_SHA.items():
            updates, global_task, use = name.split("/")
            settings = Config.from_dict(dict(wall_oss=dict(
                GRIP if updates == "gripper" else L1_FIXED, replan_steps=16, atom_level_updates=updates,
                atom_global_task=global_task, atom_l1_use=use, atom_l1_post_close_steps=0))).wall_oss
            with self.subTest(name=name):
                self.assertEqual(tuple(hashlib.sha256(text.encode()).hexdigest()[:16] for text in _l1_texts(settings)),
                                 expected)

    def test_actor_texts_state_the_continuation_once_when_non_zero(self):
        sentence = ("When the last motion ends with a gripper closing, the policy keeps running for 24 more policy "
                    "steps before the call returns, so it finishes closing and may start lifting.")
        for global_task, use in (("send", "every"), ("omit", "suited")):
            settings = Config.from_dict(dict(wall_oss=dict(GRIP, replan_steps=16, atom_global_task=global_task,
                                                           atom_l1_use=use, atom_l1_post_close_steps=24))).wall_oss
            base = Config.from_dict(dict(wall_oss=dict(GRIP, replan_steps=16, atom_global_task=global_task,
                                                       atom_l1_use=use))).wall_oss
            for text, plain in zip(_l1_texts(settings), _l1_texts(base)):
                with self.subTest(global_task=global_task, use=use):
                    self.assertEqual(text.count(sentence), 1)
                    self.assertEqual(text.replace(" " + sentence, ""), plain)
        with self.assertRaises(ValueError):
            atom_delegation_gate.tool_description_l1(updates="fixed", post_close=24)

    def test_config_validation(self):
        self.assertEqual(Config.from_dict({}).wall_oss.atom_l1_post_close_steps, 0)
        self.assertEqual(Config.from_dict(dict(wall_oss=dict(GRIP, atom_l1_post_close_steps=96))
                                          ).wall_oss.atom_l1_post_close_steps, 96)
        Config.from_dict(dict(wall_oss=dict(L1_FIXED, atom_l1_post_close_steps=0)))
        for bad in (dict(GRIP, atom_l1_post_close_steps=97), dict(GRIP, atom_l1_post_close_steps=-1),
                    dict(GRIP, atom_l1_post_close_steps=True), dict(GRIP, atom_l1_post_close_steps=2.0),
                    dict(L1_FIXED, atom_l1_post_close_steps=24), dict(atom_l1_post_close_steps=24)):
            with self.subTest(bad=bad), self.assertRaises((ConfigError, ValueError)):
                Config.from_dict(dict(wall_oss=bad))
        with self.assertRaisesRegex(ConfigError, "post_close_steps_requires_gate_atom_l1_v1_and_atom_level_updates"):
            Config.from_dict(dict(wall_oss=dict(L1_FIXED, atom_l1_post_close_steps=24)))


class PhysicalCloseCheckOffTests(DelegationFixture):
    """wall_oss.atom_l1_physical_close_check = false: a settled close advances without the measured-jaw check."""

    CLOSE, HOLD, OPEN = PostCloseContinuationTests.CLOSE, PostCloseContinuationTests.HOLD, PostCloseContinuationTests.OPEN
    NARROW = PostCloseContinuationTests.NARROW
    STILL = 0.97 * gripper_events.ARX_MAX_OPENING_M   # never confirmed with the check on (deferred at 10, 14, 18)
    WIDE = gripper_events.ARX_MAX_OPENING_M
    _run = PostCloseContinuationTests._run

    def _grasp_place(self, script, openings, **options):
        return self._run(script, openings=openings, next_motions=[dict(left_arm_motion=PLACE, **ends("open"))],
                         **options)

    def test_check_off_skips_the_measured_jaw_and_is_recorded(self):
        policy, receipt, finished, summary = self._grasp_place(
            [self.CLOSE, self.OPEN, [1.0] * 32], [self.STILL] + [self.WIDE] * 3, post_close=0,
            atom_l1_physical_close_check=False)
        self.assertEqual([levels["atom"]["left"] for levels in policy.levels[:2]], [GRASP, PLACE])
        update = receipt["atom_updates"][0]
        self.assertEqual((update["policy_steps"], update["trigger"]), (10, "gripper_event"))
        self.assertNotIn("close_confirmation", update)
        self.assertEqual(receipt["stop_reason"], "motions_done")
        first = finished["inferences"][0]
        self.assertIs(first["physical_close_check"], False)
        self.assertNotIn("physical_close", first)
        self.assertNotIn("physical_close_unconfirmed", first)
        self.assertEqual(first["gripper_event"]["settled_policy_step"], 9)   # settle rows unchanged
        self.assertNotIn("physical_close_check", finished["inferences"][1])   # the open event is not a close
        self.assertIs(finished["gate_log"]["physical_close_check"], False)
        self.assertIs(summary["calls"][-1]["physical_close_check"], False)

    def test_check_on_is_the_default_and_unchanged(self):
        policy, receipt, finished, summary = self._grasp_place(
            [self.CLOSE, self.HOLD, self.HOLD, self.HOLD, self.OPEN, [1.0] * 32], [self.STILL] * 4 + [self.WIDE] * 3,
            post_close=0)
        update = receipt["atom_updates"][0]
        self.assertEqual(update["policy_steps"], 22)   # deferred at 10, 14, 18; timeout at 22
        self.assertEqual(update["close_confirmation"]["left"]["confirmed_by"], "timeout")
        self.assertNotIn("physical_close_check", finished["gate_log"])
        self.assertNotIn("physical_close_check", summary["calls"][-1])
        self.assertFalse(any("physical_close_check" in item for item in finished["inferences"]))

    def test_check_off_with_a_final_close_starts_the_continuation_at_the_settle_cut(self):
        policy, receipt, finished, _ = self._run([self.CLOSE, self.HOLD, self.HOLD], post_close=24,
                                                 openings=[self.STILL] * 4, atom_l1_physical_close_check=False)
        self.assertEqual(receipt["post_close"]["start_policy_step"], 10)
        self.assertEqual(receipt["policy_steps_used"], 34)

    def test_physical_close_check_config_validation(self):
        self.assertIs(Config.from_dict({}).wall_oss.atom_l1_physical_close_check, False)
        self.assertIs(Config.from_dict(dict(wall_oss=dict(GRIP, atom_l1_physical_close_check=False))
                                       ).wall_oss.atom_l1_physical_close_check, False)
        Config.from_dict(dict(wall_oss=dict(L1_FIXED, atom_l1_physical_close_check=False)))
        for bad in (dict(L1_FIXED, atom_l1_physical_close_check=True), dict(atom_l1_physical_close_check=True),
                    dict(GRIP, atom_l1_physical_close_check=0), dict(GRIP, atom_l1_physical_close_check="false")):
            with self.subTest(bad=bad), self.assertRaises((ConfigError, ValueError)):
                Config.from_dict(dict(wall_oss=bad))


# ----------------------------------------------------------------- 5. long-term memory cap (atom_long_term_max)
# sha256[:16] of _request_summaries() over the _long_term_run() sequence at 8d62cc1 (no cap), per recent mode.
BASE_REQUEST_SHA = {"explicit": "d5fd6a5052d84cfc", "strict": "e6f606c2af75a186"}


def _request_summaries(observations):
    """Plain-data view of the infer requests: frame ids and the first pixel of every memory image, plus the texts."""
    def frames(items):
        return [(item["sim_frame"], int(item["face_view"][0, 0, 0]), tuple(item["face_view"].shape)) for item in items]
    out = []
    for obs in observations:
        memory = obs["atom_memory_v1"]
        out.append(dict(sim_frame=obs["sim_frame"], atom_index=obs["atom_index"], memory_index=memory["atom_index"],
                        recent_mode=memory.get("recent_mode"), atoms=frames(memory["atoms"]),
                        recent=frames(memory["recent"]), instruction=obs["instruction"],
                        sub_tasks=obs.get("sub_tasks"), atom_task=obs.get("atom_task"),
                        omit=obs.get("omit_global_task"), head=int(obs["vision"]["cam_head"]["color"][0, 0, 0])))
    return out


def _request_digest(observations):
    import hashlib
    return hashlib.sha256(repr(_request_summaries(observations)).encode()).hexdigest()[:16]


def _long_term_run(test, recent_mode="explicit", **options):
    """One Atom episode over two calls: call 1 executes 12 atoms 16 steps apart (atom_key changes at every inference),
    the actor then moves the robot and call 2 starts at frame 500 and infers three times (0, 16 and 32 steps later).
    Returns (server, results)."""
    server = FakeAtomServer()
    test.addCleanup(server.close)
    client = XPolicyLabClient(server.url, evaluation_id="e", trial_id="t", timeout_s=5.0)
    test.addCleanup(client.close)
    session = AtomSession(client, replan_steps=16, instruction_levels="model_choice", recent_mode=recent_mode,
                          **options)
    levels = dict(global_task="Put fruits into basket.", sub_task=SUB, atom=dict(left=GRASP, right=None))
    results = []
    session.reset(task_id="task", context_key="c0", memory="episode", episode_key="run/ep/1")
    session.add_frames([_head(0)], [0])
    for atom_idx in range(12):
        if atom_idx:
            steps = list(range(16 * atom_idx - 15, 16 * atom_idx + 1))
            session.add_frames([_head(s) for s in steps], steps)
        results.append(session.infer(images(atom_idx), STATE, "rendered", None, dict(levels, atom_key=atom_idx)))
    session.reset(task_id="task", context_key="c1", memory="episode", episode_key="run/ep/1")
    session.add_frames([_head(500)], [500])
    for chunk in range(3):
        if chunk:
            steps = list(range(500 + 16 * chunk - 15, 500 + 16 * chunk + 1))
            session.add_frames([_head(s) for s in steps], steps)
        results.append(session.infer(images(20 + chunk), STATE, "rendered", None, dict(levels, atom_key=100)))
    test.assertEqual(server.errors, [])
    test.assertEqual(len(server.observations), 15)
    return server, results


@unittest.skipUnless(HAVE_WIRE, "msgpack, msgpack_numpy and websockets required")
class AtomLongTermMaxTests(unittest.TestCase):
    """wall_oss.atom_long_term_max: explicit mode sends at most N long-term frames (the most recent), never drops the
    current atom start, 0 sends none; unset reproduces the base requests; strict mode is unaffected."""

    def test_unset_reproduces_the_base_requests_in_both_modes(self):
        for mode in ("explicit", "strict"):
            with self.subTest(mode=mode):
                server, results = _long_term_run(self, mode)
                self.assertEqual(_request_digest(server.observations), BASE_REQUEST_SHA[mode])
                self.assertFalse(any("long_term_max" in res for res in results))
        # The sequence reaches the server capacity, so a cap below it changes something.
        _, results = _long_term_run(self)
        self.assertEqual(max(len(res["long_term_frames"]) for res in results), 10)

    def test_cap_keeps_the_most_recent_long_term_frames_and_the_current_atom_start(self):
        base_server, base = _long_term_run(self)
        for cap in (3, 1):
            with self.subTest(cap=cap):
                server, capped = _long_term_run(self, long_term_max=cap)
                for before, after, sent_before, sent_after in zip(base, capped, base_server.observations,
                                                                  server.observations):
                    self.assertEqual(after["long_term_frames"], before["long_term_frames"][-cap:])
                    self.assertEqual(after["long_term_max"], cap)
                    # The current atom start (last atoms entry) and the Recent view are untouched.
                    self.assertEqual(_request_summaries([sent_after])[0]["atoms"][-1],
                                     _request_summaries([sent_before])[0]["atoms"][-1])
                    self.assertEqual(after["recent_frame_ids"], before["recent_frame_ids"])
                    self.assertEqual([a["sim_frame"] for a in sent_after["atom_memory_v1"]["atoms"][:-1]],
                                     after["long_term_frames"])
                    self.assertEqual(after["memory_frame_ids"][-1], sent_after["atom_memory_v1"]["atoms"][-1]["sim_frame"])
                self.assertEqual(max(len(res["long_term_frames"]) for res in capped), cap)
                # Call 2's first request: the cap keeps the latest earlier atom starts (call 1 ended at 176).
                self.assertEqual(capped[12]["long_term_frames"], [176 - 16 * k for k in range(cap - 1, -1, -1)])
                self.assertEqual(capped[12]["sim_frame"], 500)

    def test_cap_zero_sends_only_the_current_atom_start(self):
        base_server, base = _long_term_run(self)
        server, capped = _long_term_run(self, long_term_max=0)
        for before, after, obs in zip(base, capped, server.observations):
            self.assertEqual(after["long_term_frames"], [])
            self.assertEqual(after["long_term_max"], 0)
            self.assertEqual(len(obs["atom_memory_v1"]["atoms"]), 1)
            self.assertEqual(obs["atom_memory_v1"]["atoms"][0]["sim_frame"], before["memory_frame_ids"][-1])
            self.assertEqual(after["recent_frame_ids"], before["recent_frame_ids"])

    def test_cap_at_or_above_the_capacity_sends_the_base_requests(self):
        server, results = _long_term_run(self, long_term_max=10)
        self.assertEqual(_request_digest(server.observations), BASE_REQUEST_SHA["explicit"])
        self.assertTrue(all(res["long_term_max"] == 10 for res in results))
        # A server advertising a smaller capacity bounds the effective cap.
        small = FakeAtomServer(policy_meta=dict(replan_steps=16, action_horizon=32, short_term=15, stride=4, capacity=2))
        self.addCleanup(small.close)
        client = XPolicyLabClient(small.url, evaluation_id="e", trial_id="t", timeout_s=5.0)
        self.addCleanup(client.close)
        session = AtomSession(client, instruction_levels="model_choice", recent_mode="explicit", long_term_max=5)
        self.assertEqual(session.effective_long_term_max(), 2)

    def test_strict_mode_is_unaffected(self):
        server, results = _long_term_run(self, "strict", long_term_max=2)
        self.assertEqual(_request_digest(server.observations), BASE_REQUEST_SHA["strict"])
        self.assertTrue(all(res["long_term_max"] is None for res in results))

    def test_invalid_values_are_rejected(self):
        server = FakeAtomServer()
        self.addCleanup(server.close)
        client = XPolicyLabClient(server.url, evaluation_id="e", trial_id="t", timeout_s=5.0)
        self.addCleanup(client.close)
        for bad in (11, -1, True, 2.0, "3"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "atom_long_term_max"):
                AtomSession(client, instruction_levels="model_choice", long_term_max=bad)
        with tempfile.TemporaryDirectory() as tmp:
            for adapter, bad in (("wallx", 3), ("atom", 11), ("atom", True)):
                with self.subTest(adapter=adapter, bad=bad), self.assertRaisesRegex(ValueError, "atom_long_term_max"):
                    XPolicyLabProcessPolicy(server.url, log_path=Path(tmp) / "b.log", adapter=adapter,
                                            instruction_levels="model_choice", atom_long_term_max=bad, start=False)

    def test_bridge_passes_the_cap_and_records_it_in_the_ready_line_and_each_inference(self):
        server = FakeAtomServer()
        self.addCleanup(server.close)
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / "obs.npz"
            np.savez(capture, head=np.stack([_head(100)]), sim_steps=np.asarray([100], dtype=np.int64),
                     **{"final_" + c: v for c, v in images(1).items()}, **{"state_" + k: v for k, v in STATE.items()})
            levels = dict(global_task="Task.", sub_task=SUB, atom=dict(left=GRASP, right=None))
            for cap, mode in ((2, "explicit"), (2, "strict"), (None, "explicit")):
                policy = XPolicyLabProcessPolicy(server.url, python=sys.executable, timeout_s=5.0, replan_steps=16,
                                                 log_path=Path(tmp) / "bridge.log", adapter="atom",
                                                 instruction_levels="model_choice", atom_recent_mode=mode,
                                                 atom_long_term_max=cap)
                try:
                    with self.subTest(cap=cap, mode=mode):
                        policy.reset(task_id="task", context_key="ctx", memory="episode", episode_key="run/ep/1")
                        res = policy.infer([str(capture)], "rendered", None, task_levels=levels)
                        self.assertEqual(server.errors, [])
                        if cap is None:
                            self.assertNotIn("atom_long_term_max", policy.metadata)
                            self.assertNotIn("long_term_max", policy.metadata)
                            self.assertNotIn("long_term_max", res)
                        else:
                            effective = cap if mode == "explicit" else None
                            self.assertEqual(policy.metadata["atom_long_term_max"], cap)
                            self.assertEqual(policy.metadata["long_term_max"], effective)
                            self.assertEqual(res["long_term_max"], effective)
                finally:
                    policy.close()

    def test_config_validation(self):
        self.assertIsNone(Config.from_dict({}).wall_oss.atom_long_term_max)
        for good in (0, 3, 10):
            self.assertEqual(Config.from_dict(dict(wall_oss=dict(GRIP, atom_long_term_max=good))
                                              ).wall_oss.atom_long_term_max, good)
        Config.from_dict(dict(wall_oss=dict(L1_FIXED, atom_long_term_max=3, atom_recent_mode="explicit")))
        for bad in (dict(GRIP, atom_long_term_max=11), dict(GRIP, atom_long_term_max=-1),
                    dict(GRIP, atom_long_term_max=True), dict(GRIP, atom_long_term_max=2.0),
                    dict(GRIP, atom_long_term_max="3"), dict(atom_long_term_max=3)):
            with self.subTest(bad=bad), self.assertRaises((ConfigError, ValueError)):
                Config.from_dict(dict(wall_oss=bad))
        with self.assertRaisesRegex(ConfigError, "atom_long_term_max_requires_adapter_atom"):
            Config.from_dict(dict(wall_oss=dict(atom_long_term_max=3)))


class LongTermMaxDelegationRecordTests(DelegationFixture):
    def test_inference_record_carries_the_cap_reported_by_the_client(self):
        class CappedPolicy(LevelPolicy):
            def infer(self, capture_paths, instruction, task_instruction=None, task_levels=None):
                result = super().infer(capture_paths, instruction, task_instruction, task_levels)
                return dict(result, long_term_frames=[0, 16], long_term_max=2)

        for policy, expected in ((CappedPolicy(), 2), (LevelPolicy(), None)):
            harness, _ = self.harness(temporary(self), policy, wall_oss=dict(GRIP, replan_steps=16),
                                      robot_class=CameraRobot)
            from auriga.runtime.tools.builtins import create_registry
            harness.tool_registry = create_registry((), runtime=harness)
            harness.delegate_monitor = FakeMonitor(["done"])
            response = self.delegate(harness, call="cap", sub_task=SUB, left_arm_motion=GRASP, **ends("none"))
            self.assertTrue(response.success, response.data)
            finished = [e["payload"] for e in harness.store.events(limit=2000)
                        if e["type"] == "policy_delegation.finished"][-1]
            first = finished["inferences"][0]
            with self.subTest(expected=expected):
                if expected is None:
                    self.assertNotIn("long_term_max", first)
                else:
                    self.assertEqual((first["long_term_max"], first["long_term_frames"]), (expected, [0, 16]))


# ----------------------------------------------------------------- 6. per-call omit switch (atom_per_call_omit)
# sha256[:16] of the published robot_policy_delegate definition (input schema, field help, field guide, examples) at
# 8d62cc1 for the settings of BASE_TEXT_SHA, computed with _delegate_definition / _definition_digest.
BASE_SCHEMA_SHA = {
    "fixed/send/every": "201c0bc3e7181caf",
    "fixed/send/suited": "6654ac5ebccba31e",
    "fixed/omit/every": "fff92678b8c1d39c",
    "fixed/omit/suited": "dc07b7aaee846fa9",
    "gripper/send/every": "6b657408359883fa",
    "gripper/send/suited": "5febc4192775700c",
    "gripper/omit/every": "74a439e36dcf509a",
    "gripper/omit/suited": "699361ad85d60478",
}


def _l1_settings(name, **options):
    updates, global_task, use = name.split("/")
    return Config.from_dict(dict(wall_oss=dict(GRIP if updates == "gripper" else L1_FIXED, replan_steps=16,
                                               atom_level_updates=updates, atom_global_task=global_task,
                                               atom_l1_use=use, **options))).wall_oss


def _delegate_definition(settings):
    """The robot_policy_delegate definition the run publishes for ``settings`` (as runtime/tools/builtins.py builds it)."""
    from auriga.runtime.tools.definitions import public_definitions
    monitor = (delegation_gate.monitor_steps(settings), settings.monitor_takeover_consecutive,
               settings.call_budget_fraction)
    items = public_definitions(wall_oss_gate=settings.gate, wall_oss_call_budget=delegation_gate.published_budget(settings),
                               wall_oss_monitor=monitor, wall_oss_atom=delegation_gate.atom_settings(settings))
    return next(item for item in items if item["name"] == "robot_policy_delegate")


def _definition_digest(item):
    import hashlib
    import json
    return hashlib.sha256(json.dumps(item, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


class PerCallOmitSwitchTests(DelegationFixture):
    """wall_oss.atom_per_call_omit: true (default) publishes the base schema, help and texts byte for byte; false removes
    omit_global_task from them and refuses it at admission."""

    def test_true_publishes_the_base_schema_help_and_texts(self):
        import hashlib
        self.assertIs(Config.from_dict({}).wall_oss.atom_per_call_omit, True)
        for name in BASE_SCHEMA_SHA:
            for options in ({}, dict(atom_per_call_omit=True)):
                settings = _l1_settings(name, **options)
                with self.subTest(name=name, options=options):
                    item = _delegate_definition(settings)
                    self.assertEqual(_definition_digest(item), BASE_SCHEMA_SHA[name])
                    self.assertIn("omit_global_task", item["inputSchema"]["properties"])
                    self.assertEqual(tuple(hashlib.sha256(text.encode()).hexdigest()[:16]
                                           for text in _l1_texts(settings)), BASE_TEXT_SHA[name])

    def test_false_removes_the_field_from_schema_help_and_field_guide_only(self):
        for name in BASE_SCHEMA_SHA:
            updates = name.split("/")[0]
            on, off = _l1_settings(name), _l1_settings(name, atom_per_call_omit=False)
            with self.subTest(name=name):
                published, removed = _delegate_definition(on), _delegate_definition(off)
                self.assertNotIn("omit_global_task", repr(removed))
                self.assertNotIn("omit_global_task", delegation_gate.field_help("atom_l1_v1", updates, False))
                self.assertIn("omit_global_task", delegation_gate.field_help("atom_l1_v1", updates))
                # Everything else is the published definition with the field and its guide line taken out.
                expected = published
                expected["inputSchema"]["properties"].pop("omit_global_task")
                guide = expected["description"].split("\n")
                self.assertEqual(sum(line.startswith("omit_global_task") for line in guide), 1)
                expected["description"] = "\n".join(line for line in guide if not line.startswith("omit_global_task"))
                self.assertEqual(removed, expected)
                # The tool description and startup guidance never name the field: identical either way.
                self.assertEqual(_l1_texts(off), _l1_texts(on))
                self.assertFalse(any("omit_global_task" in text for text in _l1_texts(off)))

    def test_false_refuses_the_field_at_admission(self):
        settings = Config.from_dict(dict(wall_oss=dict(GRIP, atom_per_call_omit=False))).wall_oss
        args = dict(observation_id="obs_1", sub_task=SUB, left_arm_motion=GRASP, **ends("close"))
        for value in (True, False):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "omit_global_task_unavailable_at_this_setting"):
                delegation._request(dict(args, omit_global_task=value), settings)
        self.assertNotIn("omit_global_task", delegation._request(dict(args, omit_global_task=None), settings))
        # Through the tool the published schema (no such property, additionalProperties false) already refuses it, naming
        # the field; a direct delegation (no schema in front) is refused at admission. Nothing is recorded or executed,
        # and the same call without the field runs.
        from auriga.core.tool_errors import ToolInputError
        policy = LevelPolicy()
        harness, _ = self.harness(temporary(self), policy, wall_oss=dict(GRIP, replan_steps=16, atom_per_call_omit=False),
                                  robot_class=CameraRobot)
        from auriga.runtime.tools.builtins import create_registry
        harness.tool_registry = create_registry((), runtime=harness)
        harness.delegate_monitor = FakeMonitor(["done"])
        with self.assertRaises(ToolInputError) as caught:
            self.delegate(harness, call="omit", sub_task=SUB, left_arm_motion=GRASP, omit_global_task=True,
                          **ends("none"))
        self.assertIn("/omit_global_task", repr((caught.exception.args, vars(caught.exception))))
        with self.assertRaisesRegex(ValueError, "omit_global_task_unavailable_at_this_setting"):
            delegation.run_delegation(harness, dict(observation_id=harness.latest["observation_id"], sub_task=SUB,
                                                    left_arm_motion=GRASP, omit_global_task=False, **ends("none")),
                                      dict(tool_call_id="direct"))
        self.assertIsNone(getattr(policy, "levels", None))
        self.assertFalse([e for e in harness.store.events(limit=2000) if e["type"] == "policy_delegation.started"])
        accepted = self.delegate(harness, call="plain", sub_task=SUB, left_arm_motion=GRASP, **ends("none"))
        self.assertTrue(accepted.success, accepted.data)
        self.assertNotIn("omit_global_task", policy.levels[0])

    def test_true_still_accepts_the_field(self):
        settings = Config.from_dict(dict(wall_oss=dict(GRIP))).wall_oss
        request = delegation._request(dict(observation_id="obs_1", sub_task=SUB, left_arm_motion=GRASP,
                                           omit_global_task=True, **ends("close")), settings)
        self.assertIs(request["omit_global_task"], True)

    def test_config_validation(self):
        for good in (dict(GRIP, atom_per_call_omit=False), dict(L1_FIXED, atom_per_call_omit=False),
                     dict(GRIP, atom_per_call_omit=True), dict(atom_per_call_omit=True)):
            Config.from_dict(dict(wall_oss=good))
        for bad in (dict(atom_per_call_omit=False), dict(GRIP, atom_per_call_omit=0),
                    dict(GRIP, atom_per_call_omit="false"),
                    dict(GRIP, gate="atom_levels_v1", atom_level_updates="fixed", atom_per_call_omit=False)):
            with self.subTest(bad=bad), self.assertRaises((ConfigError, ValueError)):
                Config.from_dict(dict(wall_oss=bad))
        with self.assertRaisesRegex(ConfigError, "atom_per_call_omit_false_requires_adapter_atom_and_gate_atom_l1_v1"):
            Config.from_dict(dict(wall_oss=dict(L1_FIXED, gate="atom_levels_v1", atom_per_call_omit=False)))


# ----------------------------------------------------------------- head-frame ring hand-over by recent mode (2026-12-07)
class RingRobot(CameraRobot):
    """CameraRobot with real worker captures: the call-start capture comes from the worker's own
    ``RoboDojoAdapter.policy_observation`` (its head ring as the prefix, on a bare adapter object), chunk captures hold
    every executed step, and one row is TICKS simulator ticks as in RoboDojo. ``move(n)`` is the actor's own motion of n
    control steps, recorded by the worker ring unless ``record=False``."""

    def __init__(self, root, **options):
        super().__init__(root, **options)
        from collections import deque
        from auriga.robot.backends.robodojo.robot_worker import RoboDojoAdapter

        self.worker = RoboDojoAdapter.__new__(RoboDojoAdapter)
        self.worker.np, self.worker.native_step_ticks, self.worker.control_step = np, TICKS, 0
        self.worker.directory = Path(root) / "worker"
        self.worker._ik_head_ring = deque(maxlen=64)
        self.worker.native_policy_observation = lambda: self._raw(self.sim_step)
        self.shape = images(0)["cam_head"].shape

    def _raw(self, tick):
        head = np.full(self.shape, (tick // TICKS) % 251, dtype=np.uint8)
        vision = {c: dict(color=(head if c == "cam_head" else v)) for c, v in images(0).items()}
        return dict(vision=vision, state=STATE, instruction="Task.")

    def move(self, steps, record=True):
        for _ in range(steps):
            self.sim_step += TICKS
            self.worker.control_step = self.sim_step
            if record:
                self.worker._record_ik_head_frame()

    def policy_observation(self):
        self.worker.control_step = self.sim_step
        capture = self.worker.policy_observation()
        self.captures.append(Path(capture["path"]))
        return capture

    def execute(self, action, progress_callback=None, cancel_flag=None):
        start = self.sim_step
        receipt = super().execute(action, progress_callback, cancel_flag)
        executed = self.sim_step - start
        old = receipt.pop("policy_capture", None)
        if old is not None:
            Path(old["path"]).unlink()
        self.sim_step = start + executed * TICKS
        receipt["terminal_observation"] = self.observe()
        if executed:
            writer = PolicyCaptureWriter(self.root, step_ticks=TICKS)
            for row in range(1, executed + 1):
                writer.add(start + row * TICKS, self._raw(start + row * TICKS))
            capture = writer.write()
            self.captures.append(Path(capture["path"]))
            receipt["policy_capture"] = capture
        return receipt


def _requests(server):
    """Every infer request's memory as the server received it: (sim_frame, atom_index, atoms, recent, mode) with each
    frame as (id, first pixel, image digest)."""
    import hashlib

    def frames(items):
        return [(f["sim_frame"], int(f["face_view"][0, 0, 0]), hashlib.sha256(f["face_view"].tobytes()).hexdigest()[:12])
                for f in items]

    return [(obs["sim_frame"], obs["atom_index"], frames(obs["atom_memory_v1"]["atoms"]),
             frames(obs["atom_memory_v1"]["recent"]), obs["atom_memory_v1"].get("recent_mode", "strict"))
            for obs in server.observations]


@unittest.skipUnless(HAVE_WIRE, "msgpack, msgpack_numpy and websockets required")
class RingHandOverModeTests(DelegationFixture):
    """Through the delegation loop, the stdio bridge and the fake server: three calls of one episode, the actor moving the
    robot 30 and 20 control steps before calls 2 and 3. Strict recent mode (configured, or auto against a server without
    explicit_recent_v1) must send exactly the requests of a run without any ring frames; explicit mode hands the ring
    frames over with their true ids, and each of them only once."""

    LEGACY = ()

    def _run(self, mode, *, ring=True, capabilities=("omit_global_task", "explicit_recent_v1")):
        from auriga.runtime.tools.builtins import create_registry

        server = FakeAtomServer(capabilities=capabilities)
        self.addCleanup(server.close)
        directory = temporary(self)
        policy = XPolicyLabProcessPolicy(server.url, python=sys.executable, timeout_s=5.0, replan_steps=16,
                                         log_path=Path(directory) / "bridge.log", adapter="atom",
                                         instruction_levels="model_choice", atom_recent_mode=mode,
                                         allow_legacy_server=True)
        self.addCleanup(policy.close)
        handed, infer = [], policy.infer

        def recording(paths, *args, **kwargs):  # sim_steps of every capture an inference receives
            handed.append([load_capture(path)[3] for path in paths])
            return infer(paths, *args, **kwargs)

        policy.infer = recording
        harness, robot = self.harness(directory, policy, robot_class=RingRobot,
                                      wall_oss=dict(GRIP, replan_steps=16, atom_memory="episode", atom_global_task="send"))
        harness.tool_registry = create_registry((), runtime=harness)
        if not ring:
            harness._record_head_from_observation = lambda raw: None
        run = dict(policy=policy, server=server, starts=[], firsts=[], inputs=[], worker_ring=[])
        for call, steps in enumerate((0, 30, 20)):
            if steps:
                robot.move(steps, record=ring)
                harness.observe()
            harness.delegate_monitor = FakeMonitor(["normal", "done"])
            run["starts"].append(robot.sim_step)
            run["firsts"].append(len(handed))
            run["worker_ring"].append(len(robot.worker._ik_head_ring))
            response = self.delegate(harness, call="ring-%d" % call, sub_task=SUB, left_arm_motion=GRASP, **ends("none"))
            self.assertTrue(response.success, response.data)
            run["inputs"].append(handed[run["firsts"][-1]])
            # Both rings are emptied when a call start consumes them: only frames of this call remain.
            self.assertEqual(len(robot.worker._ik_head_ring), 0)
            self.assertTrue(all(step >= run["starts"][-1] for step in harness.ik_head_ring.snapshot()[1]))
        self.assertEqual(server.errors, [])
        self.assertEqual(len(handed), 12)  # four inferences per call
        run["requests"] = _requests(server)
        return run

    def test_strict_mode_with_ring_frames_sends_the_requests_of_a_run_without_them(self):
        base = self._run("strict", ring=False, capabilities=self.LEGACY)
        run = self._run("strict", capabilities=self.LEGACY)
        self.assertEqual(run["policy"].metadata["recent_mode"], "strict")
        self.assertEqual(run["worker_ring"], [0, 30, 20])  # the worker recorded the moves (20: emptied at call 2)
        self.assertEqual(base["worker_ring"], [0, 0, 0])
        # A call start passes the current frame only: no head-only ring capture, no worker ring prefix.
        self.assertEqual(run["inputs"], [[[start]] for start in run["starts"]])
        self.assertEqual(run["inputs"], base["inputs"])
        self.assertEqual(run["requests"], base["requests"])
        moved = set(range(65, 94)) | set(range(159, 178))  # first pixel = control step of the moved frames
        self.assertFalse([f for req in run["requests"] for f in req[2] + req[3] if f[1] in moved])
        # No synthetic id for an old frame: the first request of a later call shows no recent frame, as without a ring.
        for first in run["firsts"][1:]:
            self.assertEqual(run["requests"][first][3], [])

    def test_auto_against_a_server_without_the_capability_behaves_as_strict(self):
        base = self._run("strict", ring=False, capabilities=self.LEGACY)
        run = self._run("auto", capabilities=self.LEGACY)
        self.assertEqual(run["policy"].metadata["recent_mode"], "strict")
        self.assertEqual(run["inputs"], base["inputs"])
        self.assertEqual(run["requests"], base["requests"])

    def test_explicit_mode_hands_ring_frames_over_once_with_true_ids(self):
        run = self._run("explicit")
        self.assertEqual(run["policy"].metadata["recent_mode"], "explicit")
        self.assertEqual(run["worker_ring"], [0, 30, 20])
        starts, inputs = run["starts"], run["inputs"]
        # Call 2: the worker ring frames (the move, 650..930) precede the current frame 940 in the call-start capture.
        self.assertEqual(inputs[1][-1], [t * TICKS for t in range(65, 95)])
        # Call 3: nothing from before call 2 is handed over again (the worker ring holds the second move only).
        self.assertTrue(all(step > starts[1] for capture in inputs[2] for step in capture))
        self.assertEqual(inputs[2][-1], [t * TICKS for t in range(159, 179)])
        # The moved frames reach the Recent view with their true ids (id = control step = first pixel).
        for first, now in zip(run["firsts"][1:], (94, 178)):
            request = run["requests"][first]
            self.assertEqual(request[0], now)
            recent = [f[0] for f in request[3]]
            self.assertEqual(recent, [now - 4 * k for k in range(15, 0, -1)])
            self.assertTrue(all(f[0] % 251 == f[1] for f in request[2] + request[3]))

    def test_keep_final_head_cuts_the_ring_prefix_only(self):
        from auriga.runtime.policy.policy_capture import keep_final_head

        with tempfile.TemporaryDirectory() as tmp:
            raw = dict(vision={c: dict(color=v) for c, v in images(3).items()}, state=STATE, instruction="Task.")
            single = PolicyCaptureWriter(Path(tmp), step_ticks=TICKS)
            single.add(940, raw)
            single = single.write()
            writer = PolicyCaptureWriter(Path(tmp), step_ticks=TICKS)
            for s in (920, 930):
                writer.add_head(s, np.full(images(3)["cam_head"].shape, s % 251, dtype=np.uint8))
            writer.add(940, raw)
            capture = writer.write()
            trimmed = keep_final_head(capture)
            self.assertEqual((trimmed["frames"], trimmed["sim_steps"], trimmed["path"]), (1, [940], capture["path"]))
            with np.load(single["path"]) as a, np.load(capture["path"]) as b:
                self.assertEqual(sorted(a.files), sorted(b.files))
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])
            mtime = Path(single["path"]).stat().st_mtime_ns
            self.assertIs(keep_final_head(single), single)
            self.assertEqual(Path(single["path"]).stat().st_mtime_ns, mtime)


if __name__ == "__main__":
    unittest.main()
