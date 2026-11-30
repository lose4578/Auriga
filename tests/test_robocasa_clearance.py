"""Clearance evidence and carry receipts of the native stage executor (clearance.py; v1 features.clearance_evidence
and features.carry_receipts, off in the parity condition): evidence and receipts only.

CPU only: a synthetic wall cloud, a fake EnvState and fake kinematics stand in for the kitchen and MuJoCo (the
mujoco-backed Kinematics.body_points/robot_boxes require native validation). Switched off, the stage
runner's preview/preflight/execute receipts equal the recorded fixture byte for byte.
"""
import json
from pathlib import Path
import unittest

import numpy as np

from auriga.robot.backends.robocasa.clearance import (BASE_RING_POINTS, CONFLICT_THRESHOLD_M, PATH_MODELS, PROBE_STEP_M,
                                                      SELF_EXCLUSION_M, ClearanceMaps, evaluate_motion, path_samples)
from auriga.robot.backends.robocasa.motion import (CARRY_LIFT_MAX_Z, CLEARANCE_MIN_MOVE_M, CLEARANCE_SAMPLE_M,
                                                   TUCK_RAISE_MAX_Z, joint_path_count)
from auriga.robot.backends.robocasa.stages import CLEARANCE_SCOPE, StageRunner, clearance_threshold
from test_robocasa_stages import _FakeExecutor, _PreviewKinematics, _scripted_executor

FIXTURE = Path(__file__).with_name("fixtures") / "robocasa_stage_receipts.json"
WALL_X, DEPTH_FAR = 1.0, 10.0
BODY = [("grip", 0.0, "declared"), ("wrist", 0.05, "declared")]
Y, Z = 0.005, 1.005  # a wall grid row and column: paths at this y, z meet the wall head-on


def wall_map(far_points=0):
    """World map of a wall at x=WALL_X (1 cm grid at voxel centres: y = -0.495..0.505, z = 0.505..1.505);
    ``far_points`` pixels sit at 25 m, beyond 0.99 x DEPTH_FAR from the camera."""
    ys, zs = np.meshgrid(np.linspace(-0.495, 0.505, 101), np.linspace(0.505, 1.505, 101))
    world = np.stack([np.full(ys.shape, WALL_X), ys, zs], axis=-1)
    world[0, :far_points] = [25.0, 0.0, 1.0]
    return world


class FakeState:
    def __init__(self, maps):
        self.maps, self.loads = maps, 0

    def load(self, name, step=-1):
        self.loads += 1
        if name.endswith("_metadata.json"):
            return {"depth_far": DEPTH_FAR, "depth_near": 0.01}
        return self.maps[(name.split("_world")[0], step)]


class FakeKin:
    """Body point specs and robot boxes from the snapshot (stands in for the mujoco Kinematics)."""

    def body_point_specs(self):
        return list(BODY)

    def robot_boxes(self, snapshot):
        return [(np.asarray(c, float), np.eye(3), np.asarray(h, float)) for c, h in snapshot.get("boxes", ())]


def ring_entry(step, boxes=()):
    return {"sim_step": 10 * step, "cam_pos": {c: [0.0, 0.0, 1.0] for c in ("agentview", "wrist", "navview")},
            "robot": {"boxes": list(boxes)}}


def maps(steps=(1, 2, 3), boxes=(), far_points=0, clock=35):
    world = wall_map(far_points)
    state = FakeState({(camera, step): world for step in steps for camera in ("agentview", "wrist", "navview")})
    ring = {step: ring_entry(step, boxes) for step in steps}
    return ClearanceMaps(state, ring, FakeKin(), clock=lambda: clock), state, ring


def straight_path(x_end, n=21):
    """Grip point along +x toward the wall; the wrist point 0.1 m behind it."""
    grips = np.stack([np.linspace(0.5, x_end, n), np.full(n, Y), np.full(n, Z)], axis=1)
    return np.stack([grips, grips - [0.1, 0.0, 0.0]], axis=1), grips


class ClearanceEvaluatorTests(unittest.TestCase):
    def test_min_clearance_falls_toward_the_wall_and_conflicts_are_counted(self):
        cl, _, _ = maps()
        previous = None
        for x_end in (0.7, 0.85, 0.95):
            out = cl.evaluate_path(*straight_path(x_end))
            self.assertAlmostEqual(out["min_clearance_m"], WALL_X - x_end, places=3)
            self.assertLess(out["min_clearance_m"], previous if previous is not None else 1.0)
            previous = out["min_clearance_m"]
            self.assertEqual((out["conflict_count"], out["first_conflict"]), (0, None))
        bodies, grips = straight_path(0.99, n=50)
        out = cl.evaluate_path(bodies, grips)
        clearance = WALL_X - grips[:, 0]
        expected = int((clearance < CONFLICT_THRESHOLD_M).sum())
        self.assertEqual(out["conflict_count"], expected)
        first = int(np.argmax(clearance < CONFLICT_THRESHOLD_M))
        self.assertEqual(out["first_conflict"], dict(sample_index=first, waypoint_m=[round(float(v), 4) for v in grips[first]],
                                                     body="grip"))
        at = out["min_clearance_at"]
        self.assertEqual((at["sample_index"], at["path_fraction"], at["body"]), (49, 1.0, "grip"))
        self.assertAlmostEqual(at["obstacle_point_m"][0], WALL_X)
        self.assertEqual((at["map_camera"], at["map_sim_step"]), ("agentview", 30))  # newest map first in each voxel
        self.assertEqual((out["evidence_only"], out["conflict_threshold_m"], out["samples"], out["map_age_steps"]),
                         (True, CONFLICT_THRESHOLD_M, 50, 5))
        self.assertEqual(cl.evaluate_path(bodies, grips, threshold=0.0)["conflict_count"], 0)

    def test_wrist_radius_is_subtracted(self):
        cl, _, _ = maps()
        bodies, grips = straight_path(0.7)
        bodies[:, 1] = grips + [0.2, 0.0, 0.0]          # wrist 0.1 m from the wall at the end, radius 0.05
        out = cl.evaluate_path(bodies, grips)
        self.assertAlmostEqual(out["min_clearance_m"], 0.05, places=3)
        self.assertEqual(out["min_clearance_at"]["body"], "wrist")

    def test_far_points_self_exclusion_voxels_and_cache(self):
        cl, state, ring = maps(far_points=7)
        settings = cl.settings()
        self.assertEqual(len(settings["maps"]), 9)
        self.assertTrue(all(item["far_dropped"] == 7 for item in settings["maps"]))
        self.assertEqual(sum(item["points_used"] for item in settings["maps"]), 101 * 101 - 7)  # one copy per voxel
        self.assertEqual({item["step_idx"] for item in settings["maps"]}, {1, 2, 3})
        loads = state.loads
        cl.cloud()
        self.assertEqual(state.loads, loads)                    # cached until a new dump appears
        ring[4] = ring_entry(4)
        state.maps.update({(camera, 4): wall_map() for camera in ("agentview", "wrist", "navview")})
        self.assertEqual({item["step_idx"] for item in cl.settings()["maps"]}, {2, 3, 4})
        patch = [((WALL_X, Y, Z), (0.01, 0.1, 0.1))]    # the robot's own collision box covering part of the wall
        excluded, _, _ = maps(boxes=patch)
        counts = [item["self_excluded"] for item in excluded.settings()["maps"]]
        self.assertTrue(all(count > 0 for count in counts))
        out = excluded.evaluate_path(np.array([[[0.99, Y, Z], [0.89, Y, Z]]]), np.array([[0.99, Y, Z]]))
        self.assertGreater(out["min_clearance_m"], 0.1 + SELF_EXCLUSION_M - 0.02)  # nearest wall point is beyond the box

    def test_stall_evidence_points_away_from_the_wall(self):
        cl, _, _ = maps()
        points = np.array([[0.97, Y, Z], [0.87, Y, Z]])
        out = cl.stall_evidence(points, ["grip", "wrist"], np.array([0.0, 0.05]))
        self.assertEqual(out["nearest_body"], "grip")
        self.assertAlmostEqual(out["nearest_distance_m"], 0.03, places=3)
        self.assertLess(out["free_space_direction"][0], -0.9)
        self.assertAlmostEqual(out["free_space_clearance_m"], 0.03 + PROBE_STEP_M, places=3)
        self.assertEqual(out["probe_step_m"], PROBE_STEP_M)
        # Footprint box 0.70 x 0.50 m, its centre 0.20 m behind the origin (the PandaOmron layout): the front edge is at
        # x 0.65 (0.15 m ahead of the origin), 0.35 m from the wall, not 0.604 m ahead as the circumscribing circle
        # would put it; the outline is sampled 0.30 m above the origin.
        footprint = ([0.5 - 0.2, Y, Z - 0.3 + 0.19], np.eye(3), [0.35, 0.25, 0.19])
        base = cl.base_stall_evidence(footprint, [0.5, Y, Z - 0.3])
        self.assertAlmostEqual(base["nearest_distance_m"], WALL_X - 0.65, delta=0.006)
        self.assertTrue(base["nearest_body"].startswith("base_perimeter_"))
        self.assertEqual(base["free_space_direction"], [-1.0, 0.0, 0.0])
        self.assertEqual((base["footprint_geom"], base["footprint_half_extents_m"]),
                         ("mobilebase0_pedestal_feet_col", [0.35, 0.25]))
        self.assertEqual(cl.settings()["base_ring"]["points"], BASE_RING_POINTS)
        # Turned 90 deg about its centre at the origin's x, the box's short half-extent (0.25 m) faces the wall.
        turned = cl.base_stall_evidence(([0.5, Y - 0.2, Z - 0.11], np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]),
                                          [0.35, 0.25, 0.19]), [0.5, Y, Z - 0.3])
        self.assertAlmostEqual(turned["nearest_distance_m"], WALL_X - 0.75, delta=0.006)

    def test_the_cloud_reads_the_run_camera_table(self):
        from auriga.robot.backends.robocasa.binding import get_robocasa_robot
        from auriga.robot.backends.robocasa.clearance import CAMERAS, metadata_cameras
        official = get_robocasa_robot().camera_ids(camera_set="official_v1")
        self.assertEqual(official, ("agentview", "agentview_right", "wrist"))
        self.assertEqual(metadata_cameras(CAMERAS), {"agentview": "agentview", "wrist": "wrist", "navview": "agentview"})
        self.assertEqual(metadata_cameras(official), {camera: camera for camera in official})
        loaded = []

        class RecordingState(FakeState):
            def load(self, name, step=-1):
                loaded.append(name)
                return super().load(name, step)
        world = wall_map()
        state = RecordingState({(camera, step): world for step in (1, 2) for camera in official})
        ring = {step: dict(ring_entry(step), cam_pos={camera: [0.0, 0.0, 1.0] for camera in official}) for step in (1, 2)}
        cl = ClearanceMaps(state, ring, FakeKin(), clock=lambda: 25, cameras=official)
        self.assertEqual([item["camera"] for item in cl.settings()["maps"]], list(official) * 2)
        self.assertEqual(set(loaded), {f"{camera}_{kind}" for camera in official
                                       for kind in ("world.npz", "metadata.json")})   # no navview map or metadata
        self.assertEqual(maps()[0].cameras, CAMERAS)                                   # the v1 table by default


class PathSampleTests(unittest.TestCase):
    class Kin:
        """q[:3] is the grip point; body points are the grip point and one 0.1 m behind; IK returns the position."""

        def __init__(self):
            self.q, self.rotations = None, []

        def _solve_from(self, position, rotation, q):
            self.rotations.append(None if rotation is None else np.asarray(rotation, float))
            return np.concatenate([np.asarray(position, float), np.zeros(4)]), 0.0, 0.0

        def body_points(self, q):
            self.q = np.asarray(q, float)
            return np.array([self.q[:3], self.q[:3] - [0.1, 0.0, 0.0]])

        def grip_site(self):
            return self.q[:3].copy()

    def test_joint_samples_are_the_streamed_waypoints_and_cartesian_samples_follow_the_line(self):
        kin = self.Kin()
        q0, q1 = np.zeros(7), np.array([0.5, 0, 0, 0, 0, 0, 0.3])
        qs, model, extra = path_samples(kin, q0, q1, np.zeros(3), np.eye(3), [0.5, 0, 0], None, "joint", 0.03)
        self.assertEqual(extra, {})
        n = joint_path_count(q0, q1, np.zeros(3), [0.5, 0, 0], 0.03)
        self.assertEqual((len(qs), model), (n + 1, PATH_MODELS["joint"]))
        np.testing.assert_allclose(qs[3], q0 + (q1 - q0) * 3 / n)
        start, goal = np.array([0.5, Y, Z]), np.array([0.8, Y, Z])
        q_goal = np.concatenate([goal, np.zeros(4)])
        held = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])
        q_other = q_goal + [0, 0, 0, 0, 0, 0, 1.5]  # the multi-seed goal on another wrist branch
        qs, model, extra = path_samples(kin, np.concatenate([start, np.zeros(4)]), q_other, start, held, goal, None,
                                        "cartesian", 0.03)
        self.assertEqual(model, PATH_MODELS["cartesian"])
        steps = np.linalg.norm(np.diff([q[:3] for q in qs], axis=0), axis=1)
        self.assertLessEqual(steps.max(), CLEARANCE_SAMPLE_M + 1e-9)
        np.testing.assert_allclose(qs[-1], q_goal)  # the line's own solve at the target, not the other branch
        self.assertEqual(extra, dict(orientation_model="held", ik_max_position_error_m=0.0, goal_branch_jump_rad=1.5))
        for rotation in kin.rotations:  # the OSC holds the start orientation when rotation is None
            np.testing.assert_allclose(rotation, held)
        cl, _, _ = maps()
        out = evaluate_motion(cl, kin, qs[0], q_goal, start, np.eye(3), goal, None, "cartesian", 0.03)
        self.assertAlmostEqual(out["min_clearance_m"], 0.2, places=3)
        self.assertIn("clearance_eval_ms", out)
        self.assertEqual(out["goal_branch_jump_rad"], 0.0)
        short = evaluate_motion(cl, kin, qs[0], qs[0], start, np.eye(3), start + [CLEARANCE_MIN_MOVE_M / 2, 0, 0], None,
                                "cartesian", 0.03)
        self.assertEqual(short, dict(evidence_only=True, skipped="short_move", min_move_m=CLEARANCE_MIN_MOVE_M))


def stage_scenario(configure=None):
    """The fixed preview/preflight/execute scenario of FIXTURE, on the shared scripted fakes."""
    def executor(holding):
        ex = _FakeExecutor(holding=holding)
        ex.kin, ex.torso_height = _PreviewKinematics(), lambda: 0.1
        if configure is not None:
            configure(ex)
        return ex
    out = {}
    out["preview"] = StageRunner(executor(False)).preview([
        {"kind": "torso", "height_m": 0.0}, {"kind": "base", "delta": {"forward": 0.5}},
        {"kind": "move_relative", "delta_m": [0.0, 0.0, 0.05]},
        {"kind": "grasp", "position_m": [1.1, 0.0, 0.9], "transit": "auto"}, {"kind": "twist", "angle_deg": 40}])
    out["preflight"] = StageRunner(executor(False)).preflight([
        {"kind": "move", "position_m": [1.0, 0.1, 1.0], "orientation": "top_down"},
        {"kind": "grasp", "position_m": [1.1, 0.0, 0.9]}, {"kind": "base", "xy": [1, 1]}])
    ex = executor(True)
    ex.grasp_width, ex.gripper_width = 0.04, lambda: 0.03
    out["execute"] = StageRunner(ex).execute([{"kind": "grasp", "position_m": [1.1, 0.0, 0.9]},
                                              {"kind": "base", "delta": {"forward": 0.5}},
                                              {"kind": "line", "direction": [0, 0, 1], "distance_m": 0.1}])
    ex = executor(True)
    ex.kin.solve = lambda *a, **k: (np.zeros(7), 0.2, 0.0)
    out["unreachable"] = StageRunner(ex).execute([{"kind": "grasp", "position_m": [1.1, 0.0, 0.9]}])
    return json.loads(json.dumps(out, sort_keys=True, default=lambda o: np.asarray(o).tolist()))


class FakeClearance:
    conflict_threshold_m = CONFLICT_THRESHOLD_M

    def settings(self):
        return dict(evidence_only=True, conflict_threshold_m=self.conflict_threshold_m, scope="fake")


def with_clearance(ex):
    ex.clearance, segments = FakeClearance(), []

    def path_clearance(q_from, q_goal, p_from, R_from, target, rotation, path_kind, step_m):
        segments.append((np.round(np.asarray(p_from, float), 4).tolist(), np.round(np.asarray(target, float), 4).tolist()))
        return dict(evidence_only=True, min_clearance_m=round(0.3 - 0.01 * len(segments), 4),
                    conflict_threshold_m=ex.clearance.conflict_threshold_m, path_model=path_kind)
    ex.path_clearance, ex.segments = path_clearance, segments
    ex.kin.live, ex.kin.qadr = type("Live", (), {"qpos": np.zeros(9)})(), np.arange(7)


class StageRunnerClearanceTests(unittest.TestCase):
    def test_switch_off_receipts_equal_the_2ce399f_fixture(self):
        self.assertEqual(stage_scenario(), json.loads(FIXTURE.read_text())["receipts"])

    def test_switch_on_adds_clearance_rows_without_changing_status_or_blocking(self):
        off, on = stage_scenario(), stage_scenario(with_clearance)
        preview = on["preview"]
        self.assertEqual(preview["status"], off["preview"]["status"])
        self.assertEqual(preview["collision_scope"], CLEARANCE_SCOPE)
        self.assertEqual(preview["clearance_settings"]["conflict_threshold_m"], CONFLICT_THRESHOLD_M)
        for row, before in zip(preview["stages"], off["preview"]["stages"]):
            self.assertEqual({k: v for k, v in row.items() if k not in ("checks", "clearance")},
                             {k: v for k, v in before.items() if k != "checks"})
            if row["checks"]:
                self.assertEqual(row["clearance"]["min_clearance_m"], min(c["min_clearance_m"] for c in row["checks"]))
                self.assertIn(row["clearance"]["segment"], [c["target"] for c in row["checks"]])
            else:
                self.assertNotIn("clearance", row)
        for row in on["preflight"]["stages"]:
            self.assertIn("clearance", row)
        self.assertEqual([row["blocking"] for row in on["preflight"]["stages"]],
                         [row["blocking"] for row in off["preflight"]["stages"]])
        for name in ("execute", "unreachable"):
            self.assertEqual(on[name]["status"], off[name]["status"])
            self.assertEqual({k: v for k, v in on[name].items() if k not in ("preflight_clearance", "clearance_settings",
                                                                              "stages")},
                             {k: v for k, v in off[name].items() if k != "stages"})
            self.assertTrue(on[name]["preflight_clearance"])
            self.assertEqual(on[name]["clearance_settings"]["scope"], "fake")
        self.assertEqual(on["unreachable"]["reason"], "preflight_target_unreachable")

    def test_preview_segments_chain_from_the_previous_target(self):
        ex = _FakeExecutor(holding=False)
        ex.kin = _PreviewKinematics()
        with_clearance(ex)
        StageRunner(ex).preview([{"kind": "move", "position_m": [1.0, 0.2, 1.0]},
                                 {"kind": "move", "position_m": [1.0, 0.2, 1.2]}])
        self.assertEqual(ex.segments, [([1.0, 0.0, 1.0], [1.0, 0.2, 1.0]), ([1.0, 0.2, 1.0], [1.0, 0.2, 1.2])])

    def test_program_threshold_is_validated_applied_and_restored(self):
        self.assertIsNone(clearance_threshold(None, False))
        self.assertEqual(clearance_threshold(None, True), CONFLICT_THRESHOLD_M)
        self.assertEqual(clearance_threshold({"conflict_threshold_m": 0.05}, True), 0.05)
        for spec, error in (({"conflict_threshold_m": 0.2}, "clearance.conflict_threshold_m"),
                            ({"radius_m": 0.1}, "clearance"), ({}, None)):
            if error is None:
                self.assertEqual(clearance_threshold(spec, True), CONFLICT_THRESHOLD_M)
            else:
                with self.assertRaisesRegex(ValueError, error):
                    clearance_threshold(spec, True)
        with self.assertRaisesRegex(ValueError, "^clearance_evidence_not_enabled$"):
            StageRunner(_FakeExecutor()).execute([{"kind": "wait"}], clearance={"conflict_threshold_m": 0.05})
        ex = _FakeExecutor(holding=False)
        ex.kin = _PreviewKinematics()
        with_clearance(ex)
        out = StageRunner(ex).preview([{"kind": "move", "position_m": [1.0, 0.2, 1.0]}], clearance={"conflict_threshold_m": 0.05})
        self.assertEqual(out["clearance_settings"]["conflict_threshold_m"], 0.05)
        self.assertEqual(out["stages"][0]["clearance"]["conflict_threshold_m"], 0.05)
        self.assertEqual(ex.clearance.conflict_threshold_m, CONFLICT_THRESHOLD_M)  # restored after the program

    def test_execute_preflight_uses_the_program_threshold(self):
        ex = _FakeExecutor(holding=False)
        ex.kin = _PreviewKinematics()
        with_clearance(ex)
        out = StageRunner(ex).execute([{"kind": "move", "position_m": [1.0, 0.2, 1.0], "orientation": "top_down"}],
                                      clearance={"conflict_threshold_m": 0.05})
        self.assertEqual(out["clearance_settings"]["conflict_threshold_m"], 0.05)
        self.assertEqual([row["clearance"]["conflict_threshold_m"] for row in out["preflight_clearance"]], [0.05])
        self.assertEqual(ex.clearance.conflict_threshold_m, CONFLICT_THRESHOLD_M)


class CarryReceiptTests(unittest.TestCase):
    def test_tuck_that_fails_in_place_is_not_applied(self):
        for tuck, applied in ((dict(ok=False, reason="target_unreachable", steps=0, raised_m=0.0), False),
                              (dict(ok=False, reason="blocked_or_stalled", travelled_m=0.0, raised_m=0.0), False),
                              (dict(ok=False, reason="blocked_or_stalled", travelled_m=0.04, raised_m=0.0), True),
                              (dict(ok=True, travelled_m=0.2, raised_m=0.05), True)):
            ex = _FakeExecutor()
            ex.carry_receipts, ex.grasp_width = True, 0.05
            ex.tuck = lambda tuck=tuck, **kw: dict(tuck)
            ex.grasp_receipt = lambda: dict(grip_shifts_since_grasp=0, narrowing_since_grasp_m=0.001)
            stage = StageRunner(ex).execute([{"kind": "base", "delta": {"forward": 0.5}}])["stages"][0]
            self.assertEqual((stage["tuck"]["applied"], stage["tuck"]["ok"]), (applied, tuck["ok"]))

    def test_tuck_already_tucked_is_not_applied(self):
        for receipts, applied in ((False, True), (True, False)):
            ex = _FakeExecutor()
            ex.carry_receipts, ex.grasp_width = receipts, 0.05
            ex.tuck = lambda **kw: dict(ok=True, skipped="already_tucked")
            ex.grasp_receipt = lambda: dict(grip_shifts_since_grasp=0, narrowing_since_grasp_m=0.001)
            stage = StageRunner(ex).execute([{"kind": "base", "delta": {"forward": 0.5}}])["stages"][0]
            self.assertEqual((stage["tuck"]["applied"], stage["tuck"]["skipped"]), (applied, "already_tucked"))
            self.assertEqual("grip_shifts_since_grasp" in stage, receipts)

    def test_tuck_raise_above_max_z_is_reported(self):
        for receipts in (False, True):
            ex = _scripted_executor([0.05] * 5, grasp_width=0.05)
            ex.carry_receipts = receipts
            ex.tcp = lambda: (np.array([1.0, 0.0, TUCK_RAISE_MAX_Z - 0.01]), np.eye(3))
            ex.mount = lambda: np.array([0.0, 0.0, 0.8])
            ex.move = lambda *a, **k: dict(ok=True, travelled_m=0.5)
            out = ex.tuck()
            self.assertEqual(out.get("raise_skipped"), "above_max_z" if receipts else None)
            self.assertEqual(out.get("max_z_m"), TUCK_RAISE_MAX_Z if receipts else None)

    def test_carry_check_says_why_it_did_not_lift_and_counts_shifts(self):
        def executor(receipts, z, widths=(0.05,) * 20):
            ex = _scripted_executor(list(widths), grasp_width=0.05)
            ex.carry_receipts = receipts
            ex.tcp = lambda: (np.array([1.0, 0.0, z]), np.eye(3))
            ex.move = lambda *a, **k: dict(ok=True)
            return ex
        off = executor(False, CARRY_LIFT_MAX_Z - 0.01).carry_check()
        self.assertEqual(set(off), {"ok", "lifted_m", "finger_opening_m", "grip_shifted", "grip_lost", "settings"})
        out = executor(True, CARRY_LIFT_MAX_Z - 0.01).carry_check()
        self.assertEqual((out["lifted_m"], out["lift_skipped"], out["max_z_m"]), (0.0, "above_max_z", CARRY_LIFT_MAX_Z))
        self.assertEqual(out["start_z_m"], round(CARRY_LIFT_MAX_Z - 0.01, 4))
        self.assertEqual(executor(True, 1.0).carry_check(lift_m=0.0)["lift_skipped"], "lift_m_zero")
        ex = executor(True, 1.0)
        ex.move = lambda *a, **k: dict(ok=False, reason="blocked_or_stalled")
        self.assertEqual(ex.carry_check()["lift_reason"], "blocked_or_stalled")
        ex = executor(True, 1.0, widths=[0.05] * 5 + [0.045] * 20)  # the hold sees a 5 mm narrowing
        ex.grasp_shift_index = 0
        out = ex.carry_check()
        self.assertEqual((out["grip_shifted"], out["grip_shifts_since_grasp"]), (True, 1))
        self.assertAlmostEqual(out["narrowing_since_grasp_m"], 0.005, places=4)

    def test_grasp_receipt_counts_from_the_arming_close(self):
        ex = _scripted_executor([0.078] + [0.03] * 8 + [0.026] * 4)
        ex.gripper_cmd = -1.0
        self.assertEqual(ex.grasp_receipt(), dict(grip_shifts_since_grasp=None, narrowing_since_grasp_m=None))
        ex.grip_shifts.append({"earlier": True})
        ex.gripper("close")
        self.assertEqual(ex.grasp_receipt()["grip_shifts_since_grasp"], 0)
        for _ in range(4):
            ex.step()
        ex.grip_event()
        self.assertEqual(ex.grasp_receipt(), dict(grip_shifts_since_grasp=1, narrowing_since_grasp_m=0.004))


if __name__ == "__main__":
    unittest.main()
