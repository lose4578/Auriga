"""Articulation probe of the native stage executor (v1 features.articulation_probe, off in the parity condition):
the probe_articulation stage, axis_from_probe and fixture_handle_release.

CPU only: the real MotionExecutor motion/grip code and StageRunner over a point-mass grip site whose motion is projected
onto a scripted fixture constraint (a slide, a hinge or a locked handle). No MuJoCo and no fixture joint values: the
probe only ever reads the grip site. Switched off, nothing changes: the stage receipts equal the recorded fixture.
"""
import json
import math
import unittest

import numpy as np

from auriga.robot.backends.robocasa.motion import resolve_grip_guard, rot_from_vec
from auriga.robot.backends.robocasa.stages import (PROBE_DIRECTIONS, PROBE_KIND, PROBE_STEP_M, StageRunner, articulation_fields,
                                      fit_articulation, fit_circle, validate)
from test_robocasa_stages import _FakeExecutor, _PreviewKinematics
from test_robocasa_clearance import FIXTURE, stage_scenario
from test_robocasa_grip_shift_stop import STEP_M, point_arm

HANDLE_WIDTH = 0.02
START = np.array([1.0, 0.0, 1.0])
HINGE_CENTRE, HINGE_RADIUS = np.array([1.0, -0.45, 1.0]), 0.45


def slide(axis):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return lambda p, d: p + axis * float(d @ axis)


def hinge(centre=HINGE_CENTRE, radius=HINGE_RADIUS):
    """Vertical hinge: the handle stays on the circle of ``radius`` about ``centre`` at the start height."""
    def move(p, d):
        q = p + np.array([d[0], d[1], 0.0])
        r = q[:2] - centre[:2]
        return np.array([*(centre[:2] + r / np.linalg.norm(r) * radius), p[2]])
    move.turns = True  # the handle (and the wrist holding it) turns about the hinge
    return move


def locked(p, d):
    return p


def handle_arm(constraint, articulation=True):
    """Real MotionExecutor holding a fixture_handle grasp; the grip site can only move as ``constraint`` allows, and
    its orientation turns with a hinge (the wrist follows the handle while orientation is not commanded)."""
    ex, state = point_arm([HANDLE_WIDTH] * 4000, grasp=HANDLE_WIDTH)
    ex.grip_target = "fixture_handle"
    ex.guard = resolve_grip_guard(HANDLE_WIDTH, "fixture_handle")
    ex.articulation_probe, ex.handle_releases, ex.probe_fit, ex.grasp_serial = articulation, [], None, 1
    ex.carry_grip_shift_stop, ex.shift_stop = False, None
    state["p"] = START.copy()
    ex.note_handle_grasp()

    def heading():
        r0, r = START[:2] - HINGE_CENTRE[:2], state["p"][:2] - HINGE_CENTRE[:2]
        return math.atan2(r0[0] * r[1] - r0[1] * r[0], r0 @ r)
    turns = getattr(constraint, "turns", False)
    ex.tcp = lambda: (state["p"].copy(), rot_from_vec([0.0, 0.0, heading()]) if turns else np.eye(3))

    def step(arm=None, gripper=None, base=None, torso=0.0, base_mode=-1.0):
        if arm is not None:
            state["p"] = constraint(state["p"], np.asarray(arm[:3]) * STEP_M)
        state["steps"].append(dict(arm=None if arm is None else np.asarray(arm).tolist(),
                                   gripper=ex.gripper_cmd if gripper is None else gripper))
    ex.step = step
    return ex, state


class FitTests(unittest.TestCase):
    def test_hinge_points_fit_the_hinge_axis_point_direction_and_radius(self):
        angles = np.linspace(0.0, 0.18, 9)
        r0 = START[:2] - HINGE_CENTRE[:2]
        points = [np.array([*(HINGE_CENTRE[:2] + rot_from_vec([0, 0, a])[:2, :2] @ r0), 1.0]) for a in angles]
        fit = fit_articulation(points, 1.0)
        self.assertEqual(fit["kind"], "hinge")
        self.assertAlmostEqual(fit["hinge"]["radius_m"], HINGE_RADIUS, places=3)
        np.testing.assert_allclose(fit["hinge"]["axis_point_m"], HINGE_CENTRE, atol=1e-3)
        np.testing.assert_allclose(fit["hinge"]["axis_dir"], [0, 0, 1], atol=1e-3)  # positive along the path
        self.assertAlmostEqual(fit["hinge"]["arc_deg"], math.degrees(0.18), places=1)
        backwards = fit_articulation(points[::-1], 1.0)
        np.testing.assert_allclose(backwards["hinge"]["axis_dir"], [0, 0, -1], atol=1e-3)
        self.assertEqual(fit_articulation(points, 0.3)["kind"], "slide")  # radius above max_hinge_radius_m

    def test_straight_noisy_points_are_a_slide_and_collinear_points_have_no_circle(self):
        rng = np.random.default_rng(0)
        points = np.c_[np.zeros(8), np.linspace(0, 0.08, 8), np.zeros(8)] + rng.normal(0, 2e-4, (8, 3))
        fit = fit_articulation(points, 1.0)
        self.assertEqual(fit["kind"], "slide")
        np.testing.assert_allclose(fit["slide"]["axis_dir"], [0, 1, 0], atol=0.02)
        self.assertLess(fit["slide"]["residual_m"], 5e-4)
        self.assertIsNone(fit_circle(np.c_[np.zeros(5), np.linspace(0, 1, 5), np.zeros(5)]))
        self.assertEqual(fit_articulation(points[:2], 1.0)["kind"], "none")


    def test_noisy_short_arcs_are_never_reported_as_a_slide(self):
        # A grip site measured through a compliant handle grasp deviates by ~0.5-1 mm; over the default 8 cm follow a
        # 0.3-0.8 m hinge has a 1-2.7 mm sagitta. The fit says 'ambiguous' rather than calling such a path a slide,
        # and a hinge it does report carries its radius uncertainty and the numbers the decision used.
        rng = np.random.default_rng(7)
        for noise in (5e-4, 1e-3):
            for radius in (0.3, 0.5, 0.8):
                kinds = []
                for _ in range(40):
                    a = np.linspace(0.0, 0.08 / radius, 9)
                    points = np.c_[radius * np.sin(a), radius * (1 - np.cos(a)), np.zeros(9)] + rng.normal(0, noise, (9, 3))
                    fit = fit_articulation(points, 1.0)
                    kinds.append(fit["kind"])
                    for key in ("chord_m", "path_curvature_per_m", "path_curvature_sd_per_m", "hinge_min_curvature_per_m"):
                        self.assertIn(key, fit["confidence"])
                    if fit["kind"] == "hinge":
                        self.assertGreater(fit["hinge"]["radius_sd_m"], 0.0)
                        self.assertGreaterEqual(fit["confidence"]["sagitta_noise_ratio"], 4.0)
                self.assertNotIn("slide", kinds, (noise, radius))
                self.assertIn("ambiguous", kinds, (noise, radius))

    def test_noisy_long_arc_is_a_hinge_and_axis_from_probe_refuses_an_ambiguous_fit(self):
        rng = np.random.default_rng(3)
        a = np.linspace(0.0, 0.2 / 0.5, 20)
        points = np.c_[0.5 * np.sin(a), 0.5 * (1 - np.cos(a)), np.zeros(20)] + rng.normal(0, 5e-4, (20, 3))
        fit = fit_articulation(points, 1.0)
        self.assertEqual(fit["kind"], "hinge")
        self.assertAlmostEqual(fit["hinge"]["radius_m"], 0.5, delta=0.06)
        ex = _FakeExecutor()
        ex.probe_fit = dict(kind="ambiguous", slide=None, hinge=None, grasp_serial=0)
        stage, receipt = StageRunner(ex)._probe_axis({"kind": "line", "axis_from_probe": True, "distance_m": 0.1})
        self.assertIsNone(stage)
        self.assertEqual((receipt["available"], receipt["last_fit_kind"]), (False, "ambiguous"))

class ProbeStageTests(unittest.TestCase):
    def run_program(self, constraint, stages, articulation=True):
        ex, state = handle_arm(constraint, articulation)
        return StageRunner(ex).execute(stages), ex, state

    def test_slide_probe_reports_each_direction_fits_the_axis_and_returns(self):
        out, ex, state = self.run_program(slide([0, 1, 0]), [{"kind": PROBE_KIND}])
        stage = out["stages"][0]
        self.assertEqual((out["status"], stage["ok"]), ("completed", True))
        self.assertEqual([row["direction"] for row in stage["directions"]], list(PROBE_DIRECTIONS))
        free = {row["direction"]: row["free"] for row in stage["directions"]}
        self.assertEqual(free, {"+x": False, "-x": False, "+y": True, "-y": True, "+z": False, "-z": False})
        for row in stage["directions"]:
            self.assertEqual(set(row), {"direction", "direction_world", "displacement_m", "along_m", "lateral_m", "free",
                                        "stopped_by"})
        self.assertIn(stage["free_direction"]["direction"], ("+y", "-y"))
        fit = stage["fit"]
        self.assertEqual(fit["kind"], "slide")
        sign = 1.0 if stage["free_direction"]["direction"] == "+y" else -1.0  # the axis points the way it followed
        np.testing.assert_allclose(fit["slide"]["axis_dir"], [0, sign, 0], atol=1e-3)
        self.assertGreaterEqual(fit["points"], 3)
        self.assertEqual(stage["follow"]["stopped_by"], "follow_m_reached")
        self.assertLessEqual(fit["path_length_m"], 0.08 + 1e-6)
        self.assertTrue(stage["returned"]["ok"])
        self.assertLessEqual(np.linalg.norm(state["p"] - START), 0.003)
        self.assertEqual(stage["effective_tolerances"], {"position_m": 0.003})
        self.assertEqual(stage["effective_params"]["articulation_probe"]["step_m"], PROBE_STEP_M)
        self.assertTrue(all(s["gripper"] > 0 for s in state["steps"]))  # the handle is never let go
        self.assertEqual(ex.probe_fit["kind"], "slide")

    def test_hinge_probe_fits_the_hinge_and_arc_uses_it(self):
        out, ex, state = self.run_program(hinge(), [
            {"kind": PROBE_KIND, "articulation_probe": {"directions": ["+x", "-x", "+z"], "follow_m": 0.1}},
            {"kind": "arc", "axis_from_probe": True, "angle_deg": 10}])
        probe, arc = out["stages"]
        self.assertEqual(probe["fit"]["kind"], "hinge", probe["fit"])
        hinge_fit = probe["fit"]["hinge"]
        self.assertAlmostEqual(hinge_fit["radius_m"], HINGE_RADIUS, delta=0.03)
        np.testing.assert_allclose(hinge_fit["axis_point_m"][:2], HINGE_CENTRE[:2], atol=0.03)
        self.assertAlmostEqual(abs(hinge_fit["axis_dir"][2]), 1.0, places=3)
        self.assertGreater(probe["grip_rotation"]["angle_deg"], 5.0)  # the wrist turned with the handle
        self.assertEqual(probe["follow"]["stopped_by"], "follow_m_reached")
        self.assertGreater(probe["fit"]["path_length_m"], 0.1 - 0.003)
        self.assertTrue(probe["returned"]["ok"])
        axis = arc["effective_axis"]
        self.assertEqual((axis["source"], axis["fit_kind"], axis["available"], axis["same_grasp"]),
                         (PROBE_KIND, "hinge", True, True))
        self.assertEqual((axis["axis_point_m"], axis["axis_dir"]), (hinge_fit["axis_point_m"], hinge_fit["axis_dir"]))
        self.assertTrue(arc["effective_params"]["axis_from_probe"])
        self.assertGreater(arc["swept_deg"] * 10, 0)

    def test_line_axis_from_probe_follows_the_slide_and_echoes_it(self):
        out, ex, state = self.run_program(slide([0, 1, 0]), [
            {"kind": PROBE_KIND, "articulation_probe": {"directions": ["+y"], "follow_m": 0.04}},
            {"kind": "line", "axis_from_probe": True, "distance_m": 0.1}])
        line = out["stages"][1]
        self.assertEqual(out["status"], "completed")
        np.testing.assert_allclose(line["effective_axis"]["direction"], [0, 1, 0], atol=1e-3)
        self.assertGreater(state["p"][1], 0.08)

    def test_locked_handle_has_no_free_direction_and_arc_fails_before_moving(self):
        out, ex, state = self.run_program(locked, [{"kind": PROBE_KIND, "articulation_probe": {"max_directions": 2}},
                                                   {"kind": "arc", "axis_from_probe": True, "angle_deg": 30}])
        probe = out["stages"][0]
        self.assertEqual([row["direction"] for row in probe["directions"]], ["+x", "-x"])
        self.assertIsNone(probe["free_direction"])
        self.assertEqual((probe["fit"]["kind"], probe["fit"]["reason"]), ("none", "no_free_direction"))
        self.assertEqual(probe["follow"]["stopped_by"], "no_free_direction")
        self.assertEqual(probe["directions"][0]["stopped_by"], "stopped_by_resistance")
        self.assertTrue(probe["ok"])
        self.assertTrue(probe["returned"]["ok"])
        arc = out["stages"][1]
        self.assertEqual((out["status"], out["failed_stage"], arc["reason"]), ("failed", 1, "probe_fit_unavailable"))
        self.assertEqual(arc["effective_axis"], dict(source=PROBE_KIND, available=False, required_fit_kind="hinge",
                                                     last_fit_kind="none"))
        self.assertNotIn("swept_deg", arc)  # failed before moving

    def test_a_handle_slip_stops_the_probe_as_handle_slipped(self):
        ex, state = handle_arm(slide([0, 1, 0]))
        ex.gripper_width = lambda: HANDLE_WIDTH if len(state["steps"]) < 30 else 0.001
        out = StageRunner(ex).execute([{"kind": PROBE_KIND}])
        stage = out["stages"][0]
        self.assertEqual((out["status"], stage["reason"], stage["grip_loss"]),
                         ("failed", "grip_lost_during_probe_articulation", "handle_slipped"))
        self.assertIsNone(ex.probe_fit)
        self.assertNotIn("returned", stage)

    def test_probe_needs_a_fixture_handle_grasp_and_never_moves_without_one(self):
        ex, state = handle_arm(slide([0, 1, 0]))
        ex.grip_target = "object"
        out = StageRunner(ex).execute([{"kind": PROBE_KIND}])
        self.assertEqual(out["stages"][0]["reason"], "probe_requires_fixture_handle_grasp")
        self.assertEqual(state["steps"], [])
        self.assertIsNone(ex.probe_fit)

    def test_releasing_a_handle_reports_its_displacement_since_the_grasp(self):
        out, ex, state = self.run_program(slide([0, 1, 0]), [
            {"kind": "line", "direction": [0, 1, 0], "distance_m": 0.1}, {"kind": "gripper", "command": "open"}])
        release = out["stages"][1]["fixture_handle_release"]
        self.assertEqual(len(release), 1)
        self.assertEqual((release[0]["how"], release[0]["grasped_at_m"]), ("gripper_open", START.tolist()))
        self.assertAlmostEqual(release[0]["moved_while_held_m"][1], state["p"][1] - START[1], places=3)
        self.assertAlmostEqual(release[0]["moved_distance_m"], 0.1, delta=0.012)
        self.assertNotIn("fixture_handle_release", out["stages"][0])
        out, ex, _ = self.run_program(slide([0, 1, 0]), [{"kind": "move_relative", "delta_m": [0, 0.05, 0],
                                                          "gripper": "open"}])
        self.assertEqual(out["stages"][0]["fixture_handle_release"][0]["how"], "motion_gripper_open")
        out, ex, _ = self.run_program(slide([0, 1, 0]), [{"kind": "gripper", "command": "open"}], articulation=False)
        self.assertNotIn("fixture_handle_release", out["stages"][0])
        self.assertEqual(ex.handle_releases, [])

    def test_preview_checks_each_push_and_keeps_the_start_pose(self):
        ex = _FakeExecutor(handle=True)
        ex.articulation_probe, ex.grasp_width, ex.probe_fit = True, HANDLE_WIDTH, None
        ex.kin, ex.torso_height = _PreviewKinematics(), lambda: 0.1
        out = StageRunner(ex).preview([{"kind": PROBE_KIND, "articulation_probe": {"directions": ["+y", "-z"]}},
                                       {"kind": "arc", "axis_from_probe": True, "angle_deg": 30},
                                       {"kind": "move_relative", "delta_m": [0, 0, 0.05]}])
        probe, arc, move = out["stages"]
        self.assertEqual([c["target"] for c in probe["checks"]], ["probe_+y", "probe_-z"])
        self.assertTrue(probe["fixture_handle_held"])
        self.assertEqual(arc["effective_axis"]["resolved"], "at_execute_from_an_earlier_probe_stage")
        self.assertEqual(ex.kin.targets[-1], [1.0, 0.0, 1.05])  # relative to the start pose, not a push target
        ex.probe_fit = dict(kind="hinge", grasp_serial=0, slide=None,
                            hinge=dict(axis_point_m=[1.0, -0.45, 1.0], axis_dir=[0, 0, 1], radius_m=0.45, residual_m=1e-4))
        out = StageRunner(ex).preview([{"kind": "arc", "axis_from_probe": True, "angle_deg": 30}])
        self.assertEqual(out["stages"][0]["effective_axis"]["axis_point_m"], [1.0, -0.45, 1.0])
        self.assertTrue(out["stages"][0]["checks"])

    def test_validation(self):
        validate([{"kind": PROBE_KIND, "articulation_probe": {"directions": ["+x", "-y"], "frame": "world",
                                                              "step_m": 0.02, "follow_m": 0}}], articulation=True)
        validate([{"kind": "arc", "axis_from_probe": True, "angle_deg": 30}], articulation=True)
        validate([{"kind": "line", "axis_from_probe": True, "distance_m": 0.1}], articulation=True)
        for bad in ({"directions": ["+x", "+x"]}, {"directions": ["up"]}, {"directions": []}, {"frame": "tool"},
                    {"step_m": 0}, {"step_m": 0.05}, {"max_directions": 7}, {"lead_m": 0.02}, {"follow_m": 0.3},
                    {"follow_step_m": 0.001}, {"max_hinge_radius_m": 10}, {"free_fraction": 0}, {"force": 1}):
            with self.assertRaisesRegex(ValueError, "invalid_stage_field"):
                validate([{"kind": PROBE_KIND, "articulation_probe": bad}], articulation=True)
        with self.assertRaisesRegex(ValueError, "not both"):
            validate([{"kind": "arc", "axis_from_probe": True, "axis_dir": [0, 0, 1], "angle_deg": 30}], articulation=True)
        with self.assertRaisesRegex(ValueError, "invalid_stage_field"):
            validate([{"kind": "line", "axis_from_probe": "yes", "direction": [0, 0, 1], "distance_m": 0.1}],
                     articulation=True)
        with self.assertRaisesRegex(ValueError, "unknown_kind"):
            validate([{"kind": PROBE_KIND}])
        # tolerance and stall_guard act on the probe; grip fields do not (ignored like on every other kind).
        ex, _ = handle_arm(locked)
        out = StageRunner(ex).execute([{"kind": PROBE_KIND, "stall_guard": {"window_steps": 5},
                                        "tolerance": {"position_m": 0.004}, "grip_target": "object",
                                        "articulation_probe": {"max_directions": 1}}])
        stage = out["stages"][0]
        self.assertEqual(out["ignored_fields"], [dict(stage=0, field="grip_target",
                                                      reason="applies only to grasp and gripper close")])
        self.assertEqual((stage["effective_tolerances"], stage["effective_params"]["stall_guard"]),
                         ({"position_m": 0.004}, {"window_steps": 5}))


class SwitchOffTests(unittest.TestCase):
    def test_kind_and_fields_are_rejected_while_off(self):
        articulation_fields([{"kind": "arc", "axis_point_m": [0, 0, 0], "axis_dir": [0, 0, 1], "angle_deg": 30}], False)
        for stage in ({"kind": PROBE_KIND}, {"kind": "line", "axis_from_probe": True, "distance_m": 0.1},
                      {"kind": "wait", "articulation_probe": {}}):
            for call in ("execute", "preview"):
                with self.assertRaisesRegex(ValueError, "^articulation_probe_not_enabled$"):
                    getattr(StageRunner(_FakeExecutor()), call)([stage])

    def test_off_and_on_without_probe_stages_keep_the_2ce399f_receipts(self):
        fixture = json.loads(FIXTURE.read_text())["receipts"]
        self.assertEqual(stage_scenario(), fixture)

        def on(ex):
            ex.articulation_probe, ex.handle_releases = True, []
        self.assertEqual(stage_scenario(on), fixture)

    def test_off_inapplicable_reasons_are_unchanged(self):
        out = StageRunner(_FakeExecutor()).execute([{"kind": "gripper", "command": "open", "stall_guard": {}}])
        self.assertEqual(out["ignored_fields"][0]["reason"],
                         "applies only to move/move_relative/line/grasp/place/press/arc/twist/base")


if __name__ == "__main__":
    unittest.main()
