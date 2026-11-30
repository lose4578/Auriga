"""Unreachable-preview diagnostics of the native stage runner (IK residual, bounded base displacement search; v1
features.program_preview_actions, off in the parity condition). CPU only: a planar-reach kinematics stand-in (no
simulator, model or GPU)."""
import json
import math
import unittest

import numpy as np


class _ReachKinematics:
    """Planar reach: the grip site reaches any point within REACH m (horizontal) of the base origin, else stops on that
    circle toward the target. fk(q) returns the point encoded in q[:3]."""
    REACH, Z = 0.8, 1.0

    def __init__(self):
        self.body, self.solves = None, []

    def _base(self):
        return np.array(self.body["xy"] if self.body else [0.0, 0.0], float)

    def solve(self, position, rotation=None, q_seed=None, random_restarts=True, **kw):
        self.solves.append(random_restarts)
        target = np.asarray(position, float)
        offset = target[:2] - self._base()
        dist = float(np.linalg.norm(offset))
        reached = target.copy()
        if dist > self.REACH:
            reached[:2] = self._base() + offset / dist * self.REACH
        return np.concatenate([reached, np.zeros(4)]), float(np.linalg.norm(target - reached)), 0.0

    def set_body(self, xy=None, yaw=None, torso=None):
        self.body = dict(xy=list(xy), yaw=yaw, torso=torso)

    def clear_body(self):
        self.body = None

    def fk(self, q=None):
        base = self._base()
        if q is None:
            return np.array([base[0] + 0.5, base[1], self.Z]), np.eye(3), np.array([base[0], base[1], 0.8])
        return np.asarray(q[:3], float), np.eye(3), np.array([base[0], base[1], 0.8])


class _PreviewExecutor:
    def __init__(self, heading=0.0, diagnostics=True):
        self.kin, self.heading = _ReachKinematics(), heading
        self.gripper_cmd, self.grasp_handle, self.grasp_width = -1.0, False, None
        self.preview_reach_diagnostics = diagnostics

    def tcp(self):
        return np.array([0.5, 0.0, 1.0]), np.eye(3)

    def mount(self):
        return np.array([0.0, 0.0, 0.8])

    def base_pose(self):
        return np.zeros(3), self.heading

    def torso_height(self):
        return 0.0


class ReachDiagnosticsTests(unittest.TestCase):
    def preview(self, stages, heading=0.0, diagnostics=True, **kw):
        from auriga.robot.backends.robocasa.stages import StageRunner
        ex = _PreviewExecutor(heading, diagnostics)
        return StageRunner(ex).preview(stages, **kw), ex

    def test_unreachable_check_reports_residual_in_world_and_base_frame(self):
        out, ex = self.preview([{"kind": "move", "position_m": [0.0, 1.0, 1.0]}], heading=math.pi / 2)
        check = out["stages"][0]["checks"][0]
        self.assertFalse(check["reachable"])
        residual = check["ik_residual"]
        self.assertAlmostEqual(residual["position_m"], 0.2, places=4)
        self.assertEqual(residual["direction_world"], [0.0, 1.0, 0.0])
        self.assertEqual(residual["direction_base"], [1.0, 0.0, 0.0])   # straight ahead of a base facing +y
        self.assertEqual(residual["reached_grip_site_m"], [0.0, 0.8, 1.0])
        first = out["first_unreachable"]
        self.assertEqual((first["stage_index"], first["stage_kind"], first["target"]), (0, "move", "move"))
        search = first["base_reach_search"]
        self.assertEqual(search["status"], "found")
        # Rings of 0.05 m: 0.2 m along the residual is the first displacement within ik_accept (0.03 m) is 0.17 m,
        # so the 0.2 m ring (4th) is the first one that reaches.
        self.assertEqual(search["displacement_world_m"], [0.0, 0.2])
        self.assertEqual(search["displacement_base_m"], [0.2, 0.0])
        self.assertEqual(search["distance_m"], 0.2)
        self.assertEqual(search["base_xy"], [0.0, 0.2])
        self.assertEqual(search["settings"], dict(radius_m=0.3, step_m=0.05, headings=8))
        self.assertEqual(search["candidates_tested"], 4 * 8)
        self.assertIn("not_found is not proof", search["scope"])
        self.assertIsNone(ex.kin.body)                                     # scratch body restored (live)
        self.assertFalse(any(ex.kin.solves[1:]))                           # the search never uses random restarts

    def test_search_settings_are_model_controlled_and_bounded(self):
        out, _ = self.preview([{"kind": "move", "position_m": [1.5, 0.0, 1.0]}],
                              reach_search=dict(radius_m=0.2, step_m=0.1, headings=4))
        search = out["first_unreachable"]["base_reach_search"]
        self.assertEqual(search["status"], "not_found")                    # 0.7 m short, at most 0.2 m tried
        self.assertEqual(search["candidates_tested"], 2 * 4)
        out, _ = self.preview([{"kind": "move", "position_m": [1.5, 0.0, 1.0]}], reach_search=dict(radius_m=0))
        self.assertEqual(out["first_unreachable"]["base_reach_search"]["status"], "not_computed")
        from auriga.robot.backends.robocasa.stages import StageRunner
        with self.assertRaisesRegex(ValueError, "too_many_candidates"):
            self.preview([{"kind": "move", "position_m": [1.5, 0.0, 1.0]}],
                         reach_search=dict(radius_m=0.6, step_m=0.02, headings=16))
        with self.assertRaisesRegex(ValueError, "reach_search"):
            self.preview([{"kind": "move", "position_m": [1.5, 0.0, 1.0]}], reach_search=dict(radius=0.2))
        with self.assertRaisesRegex(ValueError, "program_preview_actions_not_enabled"):
            self.preview([{"kind": "move", "position_m": [1.5, 0.0, 1.0]}], diagnostics=False,
                         reach_search=dict(radius_m=0.2))
        self.assertTrue(StageRunner)

    def test_search_runs_at_the_predicted_body_pose_and_restores_it(self):
        out, ex = self.preview([{"kind": "base", "delta": {"forward": 0.1}},
                                {"kind": "move", "position_m": [1.05, 0.0, 1.0]}])
        first = out["first_unreachable"]
        self.assertEqual(first["stage_index"], 1)
        self.assertEqual(first["base_reach_search"]["displacement_base_m"], [0.15, 0.0])
        self.assertEqual(first["base_reach_search"]["base_xy"], [0.25, 0.0])
        self.assertIsNone(ex.kin.body)                                     # _preview clears its scratch pose at the end

    def test_only_the_first_unreachable_target_is_searched(self):
        out, _ = self.preview([{"kind": "move", "position_m": [1.5, 0.0, 1.0]},
                               {"kind": "move", "position_m": [0.0, 1.5, 1.0]}])
        self.assertEqual(out["first_unreachable"]["stage_index"], 0)
        self.assertIn("ik_residual", out["stages"][1]["checks"][0])
        self.assertNotIn("base_reach_search", out["stages"][1]["checks"][0])

    def test_off_adds_nothing_and_execute_preflight_never_searches(self):
        stages = [{"kind": "move", "position_m": [1.5, 0.0, 1.0], "orientation": "top_down"}]
        off, _ = self.preview(stages, diagnostics=False)
        self.assertNotIn("first_unreachable", off)
        self.assertNotIn("ik_residual", off["stages"][0]["checks"][0])
        on, _ = self.preview(stages)
        stripped = json.loads(json.dumps(on))
        stripped.pop("first_unreachable")
        stripped["stages"][0]["checks"][0].pop("ik_residual")
        self.assertEqual(stripped, off)
        from auriga.robot.backends.robocasa.stages import StageRunner
        check = StageRunner(_PreviewExecutor()).preflight(stages)
        self.assertNotIn("first_unreachable", check)
        self.assertNotIn("ik_residual", check["stages"][0]["checks"][0])


if __name__ == "__main__":
    unittest.main()
