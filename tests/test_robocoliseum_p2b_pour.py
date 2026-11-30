"""Season II p2b: robocoliseum.pour_primitive (default off) and its robocoliseum_pour tool.

Off: no tool, no note, the configuration is unchanged. On: the pivot geometry keeps the spout at the pivot point
while tilting (pure geometry and a pose-coded fake kinematics whose FK is exact; with ``AURIGA_GENIE36_ROOT`` and the
vendor ``ik_solver`` also the real IK/FK of the four arm robots), the preview refuses unreachable or keep-out paths
without moving, direct execution dispatches approach / pour / exit and stops before pouring on a measured spout
miss, and the tool is available on g2_omnipicker, g1_omnipicker, arx and agilex only.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from auriga.core.config import Config, ConfigError
from auriga.core.storage.store import Store
from auriga.robot.backends.robocoliseum import RobotBackend, pour_primitive as pp, task_mechanism_notes as tmn
from auriga.robot.backends.robocoliseum.protocol import Bridge
from auriga.runtime.stage_budget_harness import harness_class
from test_robocoliseum_protocol import request
from test_robocoliseum_emb_g1 import G1_RC, g1_request
from test_robocoliseum_emb_arxagx import request12, PROFILES as ARXAGX
from test_robocoliseum_emb_wuji import ISAAC as WUJI_RC
import test_robocoliseum_r2 as r2
from auriga.runtime.actions.robocoliseum_pour import WARNINGS as POUR_WARNINGS

POUR = "g2op_crsemb_pour_50ml_into_graduated_cylinder"
WARN_LEFT = POUR_WARNINGS["container_left_tilted_or_over_receiver"]
ARX_RC = dict(embodiment_profile="arx", native_robot_config="arx.json", contact_geometry="off",
              s2_robot_notes_scope="all")
AGILEX_RC = dict(embodiment_profile="agilex", native_robot_config="agilex.json", contact_geometry="off",
                 s2_robot_notes_scope="all")
ROBOTS = {"g2op": ({}, 7), "g1": (dict(G1_RC, s2_robot_notes_scope="all"), 7), "arx": (ARX_RC, 6),
          "agilex": (AGILEX_RC, 6)}
RIGHT = [0.4, -0.2, 0.8]  # start right flange position (identity orientation) in every fake scene


class PoseKinematics:
    """q[:3] is the flange position and q[3:6] its rotation vector (q[6] redundant on 7-joint arms), so FK is exact.

    ``reachable(target)`` (base == IK frame here) decides convergence; a refused solve returns its seed."""

    def __init__(self, dof=7, spec=None, reachable=None):
        self.dof, self.spec = dof, spec
        self.arm_limits = [(-4., 4.)] * (2 * dof)
        self.body_limits = [(-3., 3.)] * (len(spec.waist_joints) if spec is not None else 5)
        self.head_limits = [(-3., 3.)] * (len(spec.head_joints) if spec is not None else 3)
        self.reachable = reachable or (lambda target: True)

    def robot_model(self):
        return dict(robot_id=self.spec.robot_id if self.spec else "G2_omnipicker", frame_id="base_link",
                    base_link="base_link", joints=[])

    def forward(self, q):
        return [*q[:3], *Rotation.from_rotvec(q[3:6]).as_quat().tolist()]

    def solve(self, side, target, seed, iterations):
        if not self.reachable(target):
            return list(seed), self.forward(seed)
        q = [*target[:3], *Rotation.from_quat(target[3:]).as_rotvec().tolist()] + ([seed[6]] if self.dof == 7 else [])
        return q, list(target)


def joints(dof, left=(0.4, 0.2, 0.8), right=RIGHT):
    extra = [0.] if dof == 7 else []
    return [*left, 0., 0., 0., *extra, *right, 0., 0., 0., *extra]


def payload(robot, arms):
    dof = ROBOTS[robot][1]
    k = PoseKinematics(dof)
    poses = {side: dict(position=k.forward(arms[o:o + dof])[:3], orientation=k.forward(arms[o:o + dof])[3:])
             for side, o in (("left_arm", 0), ("right_arm", dof))}
    end_pose = {"base_link": deepcopy(poses), "arm_base_link": deepcopy(poses)}
    if robot == "g2op":
        value = request()
        value["params"]["states"].update(arm_joint_states=list(arms), end_pose=end_pose)
    elif robot == "g1":
        value = g1_request(arms=list(arms))
        value["params"]["states"]["end_pose"] = end_pose
    else:
        value = request12(robot, arms=list(arms), poses=end_pose)
    value["params"]["task_name"] = POUR.replace("g2op_", {"g2op": "g2op_", "g1": "g1_", "arx": "arxone_",
                                                         "agilex": "agilex_"}[robot])
    return value


def harness(test, robot="g2op", reachable=None, **extra):
    base, dof = ROBOTS[robot]
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    from auriga.robot.backends.robocoliseum.embodiments import active_spec
    spec = active_spec(Config.from_dict({'robocoliseum': dict(base, chunk_dispatch=True, **extra)}).robocoliseum)
    config = Config.from_dict({'backend': {'environment': 'robocoliseum',
                                           'robot_model_id': spec.robot_id if spec else 'G2_omnipicker'},
        'features': {'observation_profile': 'rgbd_proprio_calibrated_v1', 'external_perception': False,
                     'object_table': False, 'scene3d': False, 'completion_guidance': 'none', 'default_task_notes': False},
        'robocoliseum': dict(base, chunk_dispatch=True, **extra)})
    bridge = Bridge()
    kinematics = PoseKinematics(dof, spec, reachable)
    backend = RobotBackend(config=config, run_dir=Path(directory.name)/'robot', bridge=bridge, kinematics=kinematics)
    bridge.connect(); bridge.receive(payload(robot, joints(dof)))  # after the backend has bound the spec
    store = Store(Path(directory.name)/'store', dict(run_id='r', episode_id='ep', env_instance_id='env', env_generation=1))
    test.addCleanup(store.close); test.addCleanup(backend.close)
    cls, kwargs = harness_class(config)
    value = cls(store, backend, config=config, **kwargs)
    backend.on_episode_end = value._native_progress
    value.start()
    value.robot_name, value.dof = robot, dof
    return value


def serve(h, future, offset_after=None):
    """Fake native loop: the arm follows the last commanded joint row exactly; ``offset_after`` = (reply index,
    [dx, dy, dz]) shifts the measured right flange from that reply on. Returns the reply row counts."""
    bridge, rows, dof = h.robot.bridge, [], h.dof
    deadline = time.monotonic() + 30
    while not future.done() and time.monotonic() < deadline:
        if bridge._pending is None:
            time.sleep(.003)
            continue
        wire = bridge.next_command()["result"]
        rows.append(len(wire["left_arm"]["values"]))
        bridge.mark_sent()
        arms = list(wire["left_arm"]["values"][-1]) + list(wire["right_arm"]["values"][-1])
        if offset_after is not None and len(rows) - 1 >= offset_after[0]:
            arms[dof:dof + 3] = (np.asarray(arms[dof:dof + 3]) + offset_after[1]).tolist()
        bridge.receive(payload(h.robot_name, arms))
    return rows


# A jug held at the right flange: spout 12 cm ahead (+x) and 3 cm up; the receiver mouth 15 cm further on and lower.
SPOUT = [0.52, -0.2, 0.83]
MOUTH = [0.60, -0.2, 0.78]


# A jug-body point 5 cm behind the spout and 1 cm below it: outside the keep-out on the default path.
BACK = [-0.05, 0., -0.01]


def pour_args(h, **extra):
    args = dict(dict(arm="right", observation_id=h.latest["observation_id"], spout_position_m=SPOUT,
                     mouth_center_m=MOUTH, tilt_deg=40.), **extra)
    args.setdefault("held_points_m", [(np.asarray(args["spout_position_m"]) + BACK).tolist()])
    return args


def eef_rows(action):
    command = action.get("command", action)
    return len(command["right_arm"]["values"])


def reject_preview_of(h, rows, extra=None):
    """Make the backend's preview refuse (or, with ``extra``, annotate) every action of ``rows`` EEF rows."""
    original = h.robot.preview_motion

    def preview(action):
        result = original(action)
        if eef_rows(action) != rows:
            return result
        if extra is not None:
            return dict(result, **extra)
        return dict(result, status="rejected", rejection_reason="test_rejected")
    h.robot.preview_motion = preview


def run_direct(test, h, offset_after=None, **extra):
    with ThreadPoolExecutor() as pool:
        future = pool.submit(h.invoke, 'robocoliseum_pour', pour_args(h, mode="direct", **extra),
                             {'tool_call_id': 'pour'}, role='actor')
        rows = serve(h, future, offset_after)
        return future.result(timeout=10), rows


class ConfigTests(unittest.TestCase):
    def test_default_off_and_cross_checks(self):
        self.assertFalse(Config().robocoliseum.pour_primitive)
        with self.assertRaisesRegex(ConfigError, "pour_primitive_requires_chunk_dispatch"):
            Config.from_dict({"robocoliseum": {"pour_primitive": True}})
        self.assertTrue(Config.from_dict({"robocoliseum": {"pour_primitive": True, "chunk_dispatch": True}})
                        .robocoliseum.pour_primitive)
        for rc, reason in ((dict(embodiment_profile="g2_crsb_90d", native_robot_config="G2_crsB_90d.json",
                                 contact_geometry="off"), "pour_primitive_unavailable_on_profile:g2_crsb_90d"),
                           (WUJI_RC, "pour_primitive_unavailable_on_profile:g2_crsb_wuji")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ConfigError, reason):
                Config.from_dict({"robocoliseum": dict(rc, pour_primitive=True, chunk_dispatch=True)})
        for robot in ("g1", "arx", "agilex"):
            base = {key: value for key, value in ROBOTS[robot][0].items() if key != "s2_robot_notes_scope"}
            with self.subTest(robot=robot):
                with self.assertRaisesRegex(ConfigError, "pour_primitive_requires_s2_robot_notes_scope_all"):
                    Config.from_dict({"robocoliseum": dict(base, pour_primitive=True, chunk_dispatch=True)})
                Config.from_dict({"robocoliseum": dict(ROBOTS[robot][0], pour_primitive=True, chunk_dispatch=True)})


def _args(**extra):
    args = dict(pp.DEFAULTS, tilt_deg=60., return_deg_per_row=0.5, end_spout_position_m=None)
    args.update(extra)
    return args


class GeometryTests(unittest.TestCase):
    def frame(self, quaternion=(0., 0., 0., 1.), direction=(1., 0.)):
        d, _ = pp.pour_direction(list(direction), SPOUT, RIGHT)
        return pp.HeldFrame(RIGHT, quaternion, SPOUT, pp.pour_axis(d)), d

    def test_axis_and_sign(self):
        frame, d = self.frame()
        self.assertTrue(np.allclose(frame.axis, [0., 1., 0.]))  # z x (+x) = +y: horizontal, perpendicular
        # A positive tilt turns the object's +z toward the pour direction.
        self.assertGreater(frame.rotation(30.).apply([0., 0., 1.])[0], 0.4)
        d2, source = pp.pour_direction(None, SPOUT, [0.4, -0.2, 0.9])
        self.assertEqual(source, "gripper_center_to_spout")
        self.assertTrue(np.allclose(d2, [1., 0., 0.]))
        with self.assertRaisesRegex(ValueError, "pour_direction_undetermined"):
            pp.pour_direction(None, [0.4, -0.2, 0.83], [0.401, -0.2, 0.9])

    def test_spout_stays_at_the_pivot_while_tilting(self):
        for quaternion in ((0., 0., 0., 1.), Rotation.from_euler("xyz", [20, -35, 70], degrees=True).as_quat()):
            frame, d = self.frame(quaternion, direction=(0.6, -0.8))
            rows, pivot, entry = pp.waypoints(frame, SPOUT, MOUTH, d, _args(descent_tilt_deg=20.))
            np.testing.assert_allclose(pivot, np.asarray(MOUTH) + [0, 0, 0.015])
            pivoting = [row for row in rows if row[0] in ("tilt", "hold", "untilt")]
            self.assertEqual(len([row for row in rows if row[0] == "hold"]), 30)
            for _, spout, tilt in pivoting:
                position, q = frame.flange(spout, tilt)
                placed = frame.place(frame.spout_local, position, q)
                self.assertLess(np.linalg.norm(placed - pivot), 1e-9)
            tilts = [tilt for name, _, tilt in rows]
            self.assertAlmostEqual(max(tilts), 60.)
            for (name, _, a), (_, _, b) in zip(rows, rows[1:]):
                self.assertLessEqual(abs(b - a), 0.5 + 1e-9, name)
            names = [name for name, _, _ in rows]
            self.assertEqual(sorted(set(names), key=names.index),
                             ["lift", "transfer", "descend", "tilt", "hold", "untilt", "ascend", "retreat"])
            # Descend ends at the pivot with the descent tilt; ascend returns to the carry point upright.
            last = {name: (spout, tilt) for name, spout, tilt in rows}
            np.testing.assert_allclose(last["descend"][0], pivot)
            self.assertAlmostEqual(last["descend"][1], 20.)
            self.assertAlmostEqual(last["untilt"][1], 20.)
            np.testing.assert_allclose(last["ascend"][0], entry)
            self.assertEqual(last["ascend"][1], 0.)
            out = last["retreat"][0]
            self.assertAlmostEqual(float(np.hypot(*(out - np.asarray(MOUTH))[:2])), 0.07)
            self.assertAlmostEqual(out[2], entry[2])
            # Transfer is horizontal at the carry height, and that height is mouth + approach_height_m.
            self.assertAlmostEqual(entry[2], max(SPOUT[2], MOUTH[2] + 0.10))
            for name, spout, tilt in rows:
                if name == "transfer":
                    self.assertAlmostEqual(spout[2], entry[2])
                    self.assertEqual(tilt, 0.)

    def test_measured_model_recovers_spout_and_tilt(self):
        frame, d = self.frame(Rotation.from_euler("z", 30, degrees=True).as_quat())
        pivot = np.asarray(MOUTH) + [0, 0, 0.015]
        position, q = frame.flange(pivot, 42.)
        spout, tilt, off = frame.measured(position, q)
        self.assertLess(np.linalg.norm(spout - pivot), 1e-9)
        self.assertAlmostEqual(tilt, 42.)
        self.assertAlmostEqual(off, 0.)
        error = pp.spout_error(spout + [0.003, 0.004, -0.002], pivot)
        self.assertEqual((error["lateral_m"], error["vertical_m"]), (0.005, -0.002))

    def test_keepout_catches_an_upright_descent_beside_the_rim(self):
        frame, d = self.frame()
        # A jug-wall point 12 mm behind the spout and 80 mm below it (a body hanging below its spout).
        wall = np.asarray(SPOUT) + [-0.012, 0., -0.08]
        tracked = dict(spout=np.asarray(SPOUT), wall=wall)
        upright, _, _ = pp.waypoints(frame, SPOUT, MOUTH, d, _args(descent_tilt_deg=0.))
        report = pp.keepout_report(frame, upright, tracked, MOUTH, 0.04, 0.005)
        self.assertLess(report["wall"]["min_margin_m"], 0)
        self.assertEqual(report["wall"]["segment"], "descend")
        self.assertGreater(report["spout"]["min_margin_m"], 0)  # rim_offset 15 mm > clearance 5 mm
        tilted, _, _ = pp.waypoints(frame, SPOUT, MOUTH, d, _args(descent_tilt_deg=55., approach_height_m=0.12))
        self.assertGreater(pp.keepout_report(frame, tilted, tracked, MOUTH, 0.04, 0.005)["wall"]["min_margin_m"], 0)
        self.assertAlmostEqual(pp.keepout_margin([0.6, -0.2, 0.70], MOUTH, 0.04, 0.005), -0.04)
        self.assertAlmostEqual(pp.keepout_margin([0.6, -0.2, 0.80], MOUTH, 0.04, 0.005), 0.015)
        self.assertAlmostEqual(pp.keepout_margin([0.7, -0.2, 0.70], MOUTH, 0.04, 0.005), 0.06)


class RegistrationTests(unittest.TestCase):
    def test_tool_only_with_the_switch(self):
        off = harness(self)
        on = harness(self, pour_primitive=True)
        self.assertNotIn("robocoliseum_pour", off.tool_registry.names)
        self.assertEqual(set(on.tool_registry.names) - set(off.tool_registry.names), {"robocoliseum_pour"})
        definition = on.tool_registry.spec("robocoliseum_pour", role="actor").definition
        for name, value in definition["inputSchema"]["properties"].items():
            self.assertTrue(value.get("description"), name)  # every field documents its meaning and unit

    def test_explicit_off_equals_absent(self):
        a, b = harness(self), harness(self, pour_primitive=False)
        self.assertEqual(a.tool_registry.names, b.tool_registry.names)


class PreviewTests(unittest.TestCase):
    def test_preview_plans_three_dispatches_without_motion(self):
        h = harness(self, pour_primitive=True)
        result = h.invoke('robocoliseum_pour', pour_args(h), {'tool_call_id': 'p'}, role='actor')
        data = result.data
        self.assertEqual((result.kind, data["status"]), ("plan", "planned"), data)
        self.assertEqual([chunk["group"] for chunk in data["chunks"]], ["approach", "pour", "exit"])
        self.assertEqual(data["estimated_dispatches"], dict(min=3, max=4))
        self.assertEqual(h.robot.bridge.dispatches, 0)
        self.assertEqual(data["geometry"]["pivot_m"], [0.6, -0.2, 0.795])
        self.assertEqual(data["geometry"]["pour_direction_source"], "gripper_center_to_spout")
        self.assertTrue(all(value["min_margin_m"] > 0 for value in data["keepout"]["points"].values()))
        pour = next(chunk for chunk in data["chunks"] if chunk["group"] == "pour")
        self.assertEqual(pour["native_rows"], 80 + 30 + 80)  # 40 deg at 0.5 deg/row, hold, back
        for segment in data["segments"]:
            self.assertLessEqual(segment["planned_spout_error_bound_m"], 1e-9)
        self.assertTrue(any("commanded, not measured" in text for text in data["warnings"]))

    def test_unreachable_tilt_refuses_and_reports_the_reachable_tilt(self):
        def reachable(target):
            return Rotation.from_quat(target[3:]).magnitude() <= math.radians(30.) + 1e-9
        h = harness(self, pour_primitive=True, reachable=reachable)
        # Tight tolerances so a refused solve (which returns its seed) is not admitted within tolerance.
        data = h.invoke('robocoliseum_pour', pour_args(h, mode="direct", spout_tolerance_m=0.001,
                                                       orientation_tolerance_rad=0.005),
                        {'tool_call_id': 'p'}, role='actor').data
        self.assertEqual(data["status"], "failed")
        refusal = data["refusal"]
        self.assertEqual((refusal["group"], refusal["segment"], refusal["tilt_deg"]), ("pour", "tilt", 30.5))
        self.assertEqual(refusal["reachable_up_to_tilt_deg"], 30.)
        self.assertEqual(h.robot.bridge.dispatches, 0)  # refused before anything moves

    def test_keepout_violation_refuses(self):
        h = harness(self, pour_primitive=True)
        wall = (np.asarray(SPOUT) + [-0.012, 0., -0.08]).tolist()
        data = h.invoke('robocoliseum_pour', pour_args(h, mode="direct", held_points_m=[wall]),
                        {'tool_call_id': 'p'}, role='actor').data
        self.assertEqual(data["status"], "failed")
        self.assertEqual(data["refusal"], dict(status="rejected", reason="keepout_violation", points=["held_point_0"]))
        self.assertEqual(h.robot.bridge.dispatches, 0)
        ok = h.invoke('robocoliseum_pour', pour_args(h, held_points_m=[wall], tilt_deg=60., descent_tilt_deg=55.,
                                                     approach_height_m=0.12),
                      {'tool_call_id': 'q'}, role='actor').data
        self.assertEqual(ok["status"], "planned", ok.get("refusal"))

    def test_long_pour_is_split_under_256_rows(self):
        h = harness(self, pour_primitive=True)
        data = h.invoke('robocoliseum_pour', pour_args(h, tilt_deg=110., hold_rows=60),
                        {'tool_call_id': 'p'}, role='actor').data
        pour = [chunk for chunk in data["chunks"] if chunk["group"] == "pour"]
        self.assertGreaterEqual(len(pour), 2)
        self.assertEqual(sum(chunk["native_rows"] for chunk in pour), 220 + 60 + 220)
        self.assertTrue(all(chunk["native_rows"] + chunk["settle_allowance_rows"] <= 256 for chunk in data["chunks"]))

    def test_invalid_arguments(self):
        from auriga.core.tool_errors import ToolInputError
        from auriga.runtime.actions.robocoliseum_pour import parse
        h = harness(self, pour_primitive=True)
        # Schema violations are refused by the registry before the tool runs.
        for change in (dict(tilt_deg=200.), dict(unknown=1), dict(mouth_center_m=[0, 0]), dict(held_points_m=[]),
                       dict(stop_recovery="hold")):
            with self.subTest(change=change), self.assertRaises(ToolInputError):
                h.invoke('robocoliseum_pour', pour_args(h, **change), {'tool_call_id': 'x'}, role='actor')
        for change, reason in ((dict(descent_tilt_deg=50.), "descent_tilt_deg_exceeds_tilt_deg"),
                               (dict(observation_id="obs_old"), "preview_requires_current_observation")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, reason):
                h.invoke('robocoliseum_pour', pour_args(h, **change), {'tool_call_id': 'x'}, role='actor')
        rc = h.config.robocoliseum
        for change, reason in ((dict(tilt_deg=200.), "invalid_robocoliseum_pour_tilt_deg"),
                               (dict(unknown=1), "invalid_robocoliseum_pour_fields:unknown"),
                               (dict(mouth_center_m=[0, 0]), "invalid_robocoliseum_pour_mouth_center_m"),
                               (dict(rim_offset_m=0.2, approach_height_m=0.1), "invalid_robocoliseum_pour_rim_offset_m"),
                               (dict(pour_chunks="many"), "invalid_robocoliseum_pour_pour_chunks"),
                               (dict(held_points_m=[]), "invalid_robocoliseum_pour_held_points_m"),
                               (dict(rim_offset_m=0.004), "rim_offset_m_not_above_clearance_m"),
                               (dict(rim_offset_m=0.006, clearance_m=0.006), "rim_offset_m_not_above_clearance_m"),
                               (dict(stop_recovery="hold"), "invalid_robocoliseum_pour_stop_recovery")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, reason):
                parse(rc, None, pour_args(h, **change))
        args = pour_args(h)
        del args["tilt_deg"]
        with self.assertRaisesRegex(ValueError, "invalid_robocoliseum_pour_tilt_deg"):
            parse(rc, None, args)
        args = pour_args(h)
        del args["held_points_m"]
        with self.assertRaisesRegex(ValueError, "invalid_robocoliseum_pour_held_points_m"):
            parse(rc, None, args)
        self.assertEqual(parse(rc, None, pour_args(h, rim_offset_m=0.004, clearance_m=0.003))["rim_offset_m"], 0.004)


class DirectTests(unittest.TestCase):
    def test_single_mode_runs_three_dispatches_and_measures_chunk_ends(self):
        h = harness(self, pour_primitive=True)
        result, rows = run_direct(self, h)
        sequence = result.data["pour_sequence"]
        self.assertEqual(sequence["status"], "completed", sequence)
        self.assertEqual([chunk["group"] for chunk in sequence["chunks"]], ["approach", "pour", "exit"])
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1], 190)
        self.assertEqual(sequence["dispatches_used"], 3)
        for chunk in sequence["chunks"]:
            self.assertEqual(chunk["status"], "completed", chunk)
            self.assertLessEqual(chunk["measured"]["spout_error"]["distance_m"], 1e-4)
        measured = {segment["segment"]: segment["measured_end"] for segment in sequence["segments"]}
        self.assertIsNotNone(measured["descend"])
        self.assertIsNone(measured["tilt"])
        self.assertEqual(next(s for s in sequence["segments"] if s["segment"] == "tilt")["not_measured_reason"],
                         "segment_ends_inside_a_chunk")
        self.assertEqual(sequence["max_tilt"]["commanded_deg"], 40.)
        self.assertFalse(sequence["held_object"]["pose_measured"])
        self.assertEqual(result.data["receipt"]["pour_sequence"], sequence)

    def test_per_segment_mode_measures_the_maximum_tilt(self):
        h = harness(self, pour_primitive=True)
        result, rows = run_direct(self, h, pour_chunks="per_segment")
        sequence = result.data["pour_sequence"]
        self.assertEqual(sequence["status"], "completed", sequence)
        self.assertEqual(len(rows), 5)
        self.assertEqual(sequence["max_tilt"]["measured_max_at_chunk_ends_deg"], 40.)
        tilt = next(s for s in sequence["segments"] if s["segment"] == "tilt")
        self.assertEqual(tilt["measured_end"]["measured_tilt_deg"], 40.)
        self.assertLessEqual(tilt["measured_end"]["spout_error"]["distance_m"], 1e-4)

    def test_stops_before_pouring_when_the_spout_misses(self):
        h = harness(self, pour_primitive=True)
        result, rows = run_direct(self, h, offset_after=(0, [0.008, 0., 0.]), approach_settle_rows=0)
        sequence = result.data["pour_sequence"]
        self.assertEqual((sequence["status"], sequence["stop_reason"], sequence["stopped_before"]),
                         ("stopped", "approach_spout_error_exceeds_spout_tolerance_m", "pour"))
        self.assertEqual(len(rows), 2)  # the approach, then the recovery (spout 15 mm over the mouth: rise, clear)
        self.assertEqual(sequence["chunks"][0]["measured"]["spout_error"]["lateral_m"], 0.008)
        recovery = sequence["recovery"]
        # The fake keeps the measured flange 8 mm off every commanded target, so the recovery's last target is
        # dispatched but not reached within tolerance ('partial'); the spout still rises and moves clear.
        self.assertEqual(recovery["status"], "partial", recovery)
        self.assertEqual(recovery["segments"], ["recover_ascend", "recover_retreat"])
        self.assertFalse(sequence["end_state"]["low_over_receiver"], sequence["end_state"])
        self.assertEqual((result.data["receipt"]["status"], result.data["receipt"]["last_dispatch_status"]),
                         ("stopped", "partial"))


class ReviewFixTests(unittest.TestCase):
    """Review of 7df4cd3: recovery after a stop, approach tolerances, keep-out residuals and substeps, jaw flips,
    the receipt status and the reachable tilt across the descend/tilt boundary."""

    def test_stop_while_tilted_is_followed_by_a_recovery(self):
        h = harness(self, pour_primitive=True)
        reject_preview_of(h, 30)  # per_segment: the hold chunk (30 rows) is refused after the tilt to 40 deg
        result, rows = run_direct(self, h, pour_chunks="per_segment")
        sequence = result.data["pour_sequence"]
        self.assertEqual((sequence["status"], sequence["stop_reason"], sequence["stopped_before"]),
                         ("stopped", "chunk_preview_rejected", "pour"), sequence)
        self.assertEqual(sequence["chunks"][1]["measured"]["measured_tilt_deg"], 40.)
        recovery = sequence["recovery"]
        self.assertEqual(recovery["status"], "completed", recovery)
        self.assertEqual(recovery["measured_start"]["tilt_deg"], 40.)
        self.assertEqual(recovery["segments"], ["recover_untilt", "recover_ascend", "recover_retreat"])
        self.assertEqual(len(rows), 3)  # approach, tilt, recovery
        end = sequence["end_state"]
        self.assertFalse(end["tilted"] or end["low_over_receiver"], end)
        self.assertAlmostEqual(end["spout_from_mouth_axis_m"], 0.07, places=3)
        self.assertAlmostEqual(end["measured_spout_m"][2], sequence["geometry"]["carry_point_m"][2], places=3)
        self.assertEqual(sequence["dispatches_used"], 3)
        self.assertNotIn(WARN_LEFT, sequence["warnings"])
        self.assertEqual((result.data["receipt"]["status"], result.data["receipt"]["last_dispatch_status"]),
                         ("stopped", "completed"))

    def test_stop_recovery_none_reports_the_tilted_end_state(self):
        h = harness(self, pour_primitive=True)
        reject_preview_of(h, 30)
        result, rows = run_direct(self, h, pour_chunks="per_segment", stop_recovery="none")
        sequence = result.data["pour_sequence"]
        self.assertEqual(sequence["recovery"], dict(status="disabled"))
        self.assertEqual(len(rows), 2)
        self.assertTrue(sequence["end_state"]["tilted"])
        self.assertTrue(sequence["end_state"]["low_over_receiver"])
        self.assertIn(WARN_LEFT, sequence["warnings"])

    def test_recovery_path_pivots_about_the_measured_spout(self):
        d = np.array([1., 0., 0.])
        args = _args(descent_tilt_deg=10.)
        spout = np.asarray(MOUTH) + [0.002, 0., 0.015]
        rows = pp.recovery_waypoints(spout, 37., MOUTH, d, 0.88, args)
        names = [name for name, _, _ in rows]
        self.assertEqual(sorted(set(names), key=names.index), list(pp.RECOVERY_SEGMENTS))
        for name, point, tilt in rows:
            if name == "recover_untilt":
                np.testing.assert_allclose(point, spout)
        last = {name: (point, tilt) for name, point, tilt in rows}
        self.assertAlmostEqual(last["recover_untilt"][1], 10.)
        self.assertAlmostEqual(last["recover_ascend"][1], 0.)
        self.assertAlmostEqual(last["recover_ascend"][0][2], 0.88)
        self.assertAlmostEqual(float(np.hypot(*(last["recover_retreat"][0] - np.asarray(MOUTH))[:2])), 0.07)
        for (_, _, a), (_, _, b) in zip(rows, rows[1:]):
            self.assertLessEqual(abs(b - a), 0.5 + 1e-9)
        # Stopped during the descent (tilt below descent_tilt_deg): no untilt, rise while undoing the tilt.
        rows = pp.recovery_waypoints(spout + [0, 0, 0.03], 4., MOUTH, d, 0.88, args)
        self.assertNotIn("recover_untilt", [name for name, _, _ in rows])
        self.assertEqual(rows[-1][0], "recover_retreat")

    def test_approach_tolerances_keep_the_spout_within_spout_tolerance(self):
        from auriga.runtime.actions.robocoliseum_pour import _tolerances
        args = _args(spout_tolerance_m=0.005)
        for lever in (0.08, 0.12, 0.15):
            position, orientation = _tolerances(args, lever, "approach")
            self.assertLessEqual(position + orientation * lever, 0.005 + 1e-12)
            self.assertEqual(_tolerances(args, lever, "pour"), (0.005, args["orientation_tolerance_rad"]))

    def test_preview_refuses_when_the_planned_pivot_residual_exceeds_the_tolerance(self):
        h = harness(self, pour_primitive=True)
        original = h.robot.compile_motion_from

        def compile_from(action, seed=None):
            result = deepcopy(original(action, seed))
            for row in result.get("rows") or []:
                row.setdefault("residuals", {})["right"] = dict(position_error_m=0.002, orientation_error_rad=0.04)
            return result
        h.robot.compile_motion_from = compile_from
        data = h.invoke('robocoliseum_pour', pour_args(h), {'tool_call_id': 'p'}, role='actor').data
        self.assertEqual(data["status"], "failed", data)
        self.assertEqual(data["refusal"]["reason"], "planned_pivot_spout_error_exceeds_spout_tolerance_m")
        self.assertGreater(data["approach_check"]["pivot_spout_error_bound_m"], 0.005)
        # The residual also shrinks every keep-out margin by position + orientation x lever.
        allowance = data["keepout"]["points"]["held_point_0"]["ik_residual_allowance_m"]
        lever = float(np.linalg.norm(np.asarray(BACK) + np.asarray(SPOUT) - RIGHT))
        self.assertAlmostEqual(allowance, round(0.002 + 0.04 * lever, 4), places=4)

    def test_keepout_checks_between_waypoints_and_with_residuals(self):
        frame = pp.HeldFrame(RIGHT, (0., 0., 0., 1.), SPOUT, pp.pour_axis(np.array([1., 0., 0.])))
        tracked = dict(spout=np.asarray(SPOUT))
        # The spout jumps across the mouth axis below the rim: both waypoints are outside the radius.
        start = (np.asarray([0.50, -0.2, 0.76]), 0.)
        rows = [("x", np.asarray([0.70, -0.2, 0.76]), 0.)]
        self.assertGreater(pp.keepout_report(frame, rows, tracked, MOUTH, 0.04, 0.005, start=start,
                                             substeps=1)["spout"]["min_margin_m"], 0)
        self.assertLess(pp.keepout_report(frame, rows, tracked, MOUTH, 0.04, 0.005, start=start)["spout"]
                        ["min_margin_m"], 0)
        above = [("x", np.asarray(MOUTH) + [0., 0., 0.015], 0.)]
        exact = pp.keepout_report(frame, above, tracked, MOUTH, 0.04, 0.005)["spout"]["min_margin_m"]
        lever = float(np.linalg.norm(np.asarray(SPOUT) - RIGHT))
        inflated = pp.keepout_report(frame, above, tracked, MOUTH, 0.04, 0.005, residuals={0: (0.001, 0.01)})
        self.assertAlmostEqual(inflated["spout"]["min_margin_m"], round(exact - 0.001 - 0.01 * lever, 4), places=4)

    def test_approach_tilt_error_stops_before_the_pivot_tilt(self):
        from auriga.runtime.actions.robocoliseum_pour import _stop_reason
        args = _args(arm="right")
        chunk = dict(group="approach")
        result = dict(receipt=dict(status="completed"))
        measured = dict(spout_error=dict(lateral_m=0., vertical_m=0.), planned_tilt_deg=20., measured_tilt_deg=24.,
                        measured_off_axis_deg=0.)
        self.assertEqual(_stop_reason(chunk, True, args, result, {}, dict(measured=measured)),
                         "approach_tilt_error_exceeds_orientation_tolerance_rad")
        measured.update(measured_tilt_deg=21., measured_off_axis_deg=3.5)
        self.assertEqual(_stop_reason(chunk, True, args, result, {}, dict(measured=measured)),
                         "approach_tilt_error_exceeds_orientation_tolerance_rad")
        measured.update(measured_off_axis_deg=1.)
        self.assertIsNone(_stop_reason(chunk, True, args, result, {}, dict(measured=measured)))

    def test_jaw_symmetry_flip_is_never_executed(self):
        with self.assertRaisesRegex(ConfigError, "pour_primitive_incompatible_with_ik_jaw_symmetry_nearest"):
            Config.from_dict({"robocoliseum": dict(pour_primitive=True, chunk_dispatch=True, ik_jaw_symmetry="nearest")})
        Config.from_dict({"robocoliseum": dict(pour_primitive=True, chunk_dispatch=True, ik_jaw_symmetry="report")})
        h = harness(self, pour_primitive=True)
        approach = h.invoke('robocoliseum_pour', pour_args(h), {'tool_call_id': 'p'}, role='actor').data
        rows = approach["chunks"][0]["waypoint_rows"]
        reject_preview_of(h, rows, extra=dict(jaw_symmetry_target_command={"flipped": True}))
        result, served = run_direct(self, h)
        sequence = result.data  # nothing dispatched: the sequence is the plan output itself
        self.assertEqual(sequence["stop_reason"], "chunk_preview_jaw_symmetry_flip_refused")
        self.assertEqual(sequence["chunks"][0]["reason"], "jaw_symmetry_flip_refused_for_held_object")
        self.assertEqual(served, [])
        self.assertEqual(sequence["recovery"]["status"], "not_needed")

    def test_reachable_tilt_across_the_descend_tilt_boundary(self):
        def reachable(target):
            return Rotation.from_quat(target[3:]).magnitude() <= math.radians(20.) + 1e-9
        h = harness(self, pour_primitive=True, reachable=reachable)
        data = h.invoke('robocoliseum_pour', pour_args(h, descent_tilt_deg=20., spout_tolerance_m=0.001,
                                                       orientation_tolerance_rad=0.005),
                        {'tool_call_id': 'p'}, role='actor').data
        refusal = data["refusal"]
        self.assertEqual((refusal["segment"], refusal["tilt_deg"]), ("tilt", 20.5), refusal)
        self.assertEqual(refusal["reachable_up_to_tilt_deg"], 20.)


class RobotTests(unittest.TestCase):
    def test_every_arm_robot_previews_and_executes(self):
        for robot in ("g1", "arx", "agilex"):
            with self.subTest(robot=robot):
                h = harness(self, robot, pour_primitive=True)
                # ARX fingers point along flange +x (gripper centre 15 cm ahead): move the scene ahead with it.
                shift = [0.15, 0., 0.] if robot == "arx" else [0., 0., 0.]
                scene = dict(spout_position_m=(np.asarray(SPOUT) + shift).tolist(),
                             mouth_center_m=(np.asarray(MOUTH) + shift).tolist())
                preview = h.invoke('robocoliseum_pour', pour_args(h, **scene), {'tool_call_id': 'p'},
                                   role='actor').data
                self.assertEqual(preview["status"], "planned", preview.get("refusal"))
                result, rows = run_direct(self, h, **scene)
                self.assertEqual(result.data["pour_sequence"]["status"], "completed", result.data["pour_sequence"])
                self.assertEqual(len(rows), 3)

    def test_clean_error_without_kinematic_planning(self):
        from auriga.runtime.actions.robocoliseum_pour import make_tool

        class Runtime:
            config = Config.from_dict({"robocoliseum": {"pour_primitive": True, "chunk_dispatch": True}})
            robot = object()
            latest = None
        spec = make_tool(Runtime())
        with self.assertRaisesRegex(ValueError, "robocoliseum_pour_unavailable_on_profile:g2_omnipicker"):
            spec.handler(None, dict(observation_id="o"), {})


class NoteTests(unittest.TestCase):
    def test_note_matches_the_pour_notes_task_only(self):
        self.assertEqual(tmn.pour_primitive_note_text(POUR), tmn.POUR_PRIMITIVE_NOTE)
        for task in ("g2op_crsemb_hang_cups_on_cup_tree", "g1_crsemb_pour_50ml_into_graduated_cylinder", None):
            self.assertEqual(tmn.pour_primitive_note_text(task), "")
        text = tmn.POUR_PRIMITIVE_NOTE
        for phrase in ("robocoliseum_pour", "held_points_m", "descent_tilt_deg", "not measured", "28 mm"):
            self.assertIn(phrase, text)
        self.assertNotRegex(text, r"benchmark_|\.usd|\.py|particles")

    def test_workbench_text_and_tools(self):
        case = r2.WorkbenchTests("test_insert_switch_adds_its_paragraph")
        base = dict(r2.WorkbenchTests.BASE, chunk_dispatch=True)
        off_record, off_instructions, off_tools = case.start(base, task=POUR)
        record, instructions, tools = case.start(dict(base, pour_primitive=True), task=POUR)
        self.assertIn(tmn.POUR_PRIMITIVE_NOTE, record["prompt"])
        self.assertNotIn(tmn.POUR_PRIMITIVE_NOTE, off_record["prompt"])
        self.assertEqual(off_instructions, instructions)
        self.assertIn("robocoliseum_pour", json.dumps(tools, default=str))
        self.assertNotIn("robocoliseum_pour", json.dumps(off_tools, default=str))
        hang_record, _, _ = case.start(dict(base, pour_primitive=True), task=r2.HANG)
        self.assertNotIn(tmn.POUR_PRIMITIVE_NOTE, hang_record["prompt"])
        case.doCleanups()


GENIE36 = os.environ.get("AURIGA_GENIE36_ROOT")


@unittest.skipUnless(GENIE36 and importlib.util.find_spec("ik_solver"),
                     "set AURIGA_GENIE36_ROOT and install the vendor ik_solver in the Auriga environment")
class RealKinematicsTests(unittest.TestCase):
    """The pivot path through each robot's vendor IK, checked with its FK, in the IK (arm_base_link) frame."""

    def kinematics(self, robot):
        from auriga.robot.backends.robocoliseum.embodiments import control_files, native_robot_files, spec
        from auriga.robot.backends.robocoliseum.kinematics import VendorKinematics
        from auriga.robot.backends.robocoliseum.embodiments import PACKAGE
        root = Path(GENIE36)
        package = root / PACKAGE
        rc = Config.from_dict({"robocoliseum": dict(ROBOTS[robot][0])}).robocoliseum
        third = Path(__file__).resolve().parents[1] / "third_party/robocoliseum"
        native = rc.native_robot_config
        binding = third / f"native-control-{Path(native).stem}.json"
        from dataclasses import replace
        rc = replace(rc, control_binding=str(binding))
        if robot == "g2op":
            sdk = package / "utils/IK-SDK"
            nat, urdf = native_robot_files(root, native)
            return VendorKinematics(sdk, solver_config=str(third / "g2_goal.yaml"), control_binding=str(binding),
                                    native_robot_config=native, native_urdf=urdf,
                                    native_robot_usd=nat["robot"]["robot_usd"]), None
        found = spec(rc.embodiment_profile)
        files = control_files(rc, root)
        nat, urdf = native_robot_files(root, native)
        explicit = found.ik_solver_config is not None
        solver = (str(files["ik_solver_config"]) if explicit else str(third / "g2_goal.yaml"))
        return VendorKinematics(package / "utils/IK-SDK", solver_config=solver, control_binding=str(binding),
                                native_robot_config=native, native_urdf=urdf,
                                native_robot_usd=nat["robot"]["robot_usd"], spec=found,
                                ik_urdf=str(files["ik_urdf"])), found

    def test_spout_tracks_the_pivot_through_vendor_ik(self):
        from auriga.robot.backends.robocoliseum.kinematics import pose_vector
        from auriga.robot.backends.robocoliseum.embodiments.arx_agilex import INIT_ARM_Q
        from test_robocoliseum_emb_g1 import G1_INIT
        seeds = {"g2op": [-0.739033, -0.717023, 1.524419, -1.537612, -0.27811, -0.925845, 0.839257],
                 "g1": G1_INIT["right"], "arx": list(INIT_ARM_Q["arx"]), "agilex": list(INIT_ARM_Q["agilex"]["right"])}
        report = {}
        for robot in ROBOTS:
            with self.subTest(robot=robot):
                kinematics, found = self.kinematics(robot)
                seed = list(seeds[robot])
                fk = lambda q: pose_vector(np.asarray(kinematics._solver("right").compute_fk(np.asarray(q)),  # noqa
                                                      dtype=np.float64).reshape(4, 4))
                start = fk(seed)
                spout = np.asarray(start[:3]) + Rotation.from_quat(start[3:]).apply(
                    list(found.tool_offset_m) if found else [0, 0, 0.14845]) + [0.0, 0.0, 0.02]
                frame = pp.HeldFrame(start[:3], start[3:], spout, pp.pour_axis(np.array([1., 0., 0.])))
                pivot = spout + [0., 0., -0.02]  # 2 cm down, then pivot about +y (pour toward +x)
                rows = [("descend", pivot, 0.)] + [("tilt", pivot, a) for a in np.arange(0.5, 45.01, 0.5)]
                worst, reached, q = 0., 0., seed
                for _, point, tilt in rows:
                    position, quaternion = frame.flange(point, tilt)
                    q, got = kinematics.solve("right", [*position, *quaternion], q, 60)
                    achieved = fk(q)
                    error = float(np.linalg.norm(frame.place(frame.spout_local, achieved[:3], achieved[3:]) - pivot))
                    flange_error = float(np.linalg.norm(np.asarray(achieved[:3]) - position))
                    if flange_error > 0.003:
                        break  # this robot's IK no longer converges at this tilt
                    worst, reached = max(worst, error), tilt
                report[robot] = (reached, worst)
                self.assertGreaterEqual(reached, 5., report)
                self.assertLessEqual(worst, 0.005, report)
        print("vendor IK pivot (max tilt reached deg, max spout error m):", report)


if __name__ == "__main__":
    unittest.main()
