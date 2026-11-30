"""robocasa.speed_control: per-stage arm speed (speed_preset / speed_scale) of RoboCasa stage programs.

The native OSC controller caps the Cartesian speed, so a speed scale s sets the overhead terms of a stage's arm motions:
joint-path waypoint spacing and settle steps, convergence fraction, post-motion hold, stall window and arc/twist
sub-step (motion.speed_terms, motion.stall_window, stages.speed_settings). Covered: the preset table and its defaults,
'normal' reproducing the motion without a speed setting step for step, each term on the real MotionExecutor over a
simulated arm (tests/robocasa_motion_sim.py), validation (mutual exclusion, ranges, misplaced fields, the switch off),
effective_speed in execute and preview receipts and the backoff keeping its settings (the worker, command-line and
contract plumbing is tested in test_robocasa_motion_switches). CPU only.
"""
import unittest

import numpy as np

from auriga.robot.backends.robocasa import motion as M
from auriga.robot.backends.robocasa import stages as S
from auriga.robot.backends.robocasa.stages import StageRunner, speed_settings, validate
from robocasa_motion_sim import SimArm, sim_executor
from test_robocasa_stages import _FakeExecutor, _PreviewKinematics

PRESETS = {"slow": 0.8, "normal": 1.0, "fast": 1.25, "faster": 1.5}
TURN = M.rot_from_vec([0.0, 0.0, 0.8])          # a 0.8 rad reorientation: above JOINT_PATH_MIN_TURN, a joint path
Q_GOAL = np.full(7, 0.4)                         # its IK solution: 0.4 rad of the largest joint


def joint_pose(start):
    """Scratch kinematics of the joint path toward TURN: the grip site stays, the orientation turns with q[0] (every
    waypoint is more than the 0.1 rad a waypoint counts as reached from the unturned wrist)."""
    return lambda q: (np.array(start, float), M.rot_from_vec([0.0, 0.0, 0.8 * float(q[0]) / 0.4]))


class PresetMappingTests(unittest.TestCase):
    def test_presets_are_the_robodojo_vocabulary_and_normal_is_the_motion_without_a_speed(self):
        self.assertEqual(S.SPEED_PRESETS, PRESETS)
        self.assertEqual((S.SPEED_PRESET_DEFAULT, S.SPEED_SCALE_RANGE, S.SPEED_KINDS), ("normal", (0.25, 2.0), S.ARM_KINDS))
        self.assertEqual(M.speed_terms(1.0), dict(joint_path_step_rad=M.JOINT_PATH_STEP_RAD,
                                                  joint_path_settle_steps=M.JOINT_PATH_SETTLE_STEPS,
                                                  converge_fraction=M.CONVERGE_FRACTION,
                                                  post_motion_hold_steps=M.POST_MOTION_HOLD_STEPS, stall_window_factor=1.0))
        for window in M.ARM_STALL_WINDOWS.values():
            self.assertEqual(M.stall_window(window, 1.0), window)
        self.assertEqual(speed_settings({"kind": "move"}), dict(speed_preset="normal", speed_scale=1.0, **M.speed_terms(1.0)))
        self.assertEqual(speed_settings({"kind": "arc"})["sweep_step_deg"], S.SWEEP_STEP_DEG)

    def test_the_documented_table_of_every_preset(self):
        table = {name: (M.speed_terms(scale), M.stall_window(25, scale), M.stall_window(12, scale),
                        M.stall_window(15, scale), M.stall_window(10, scale), S.SWEEP_STEP_DEG * scale)
                 for name, scale in PRESETS.items()}
        expected = {  # joint step rad, settle steps, converge fraction, hold steps, factor; move/press/sweep/probe; deg
            "slow": ((0.064, 8, 0.4, 3, 1.25), (31, 15, 19, 13), 3.2),
            "normal": ((0.08, 6, 0.5, 2, 1.0), (25, 12, 15, 10), 4.0),
            "fast": ((0.1, 5, 0.625, 2, 0.8), (20, 10, 12, 8), 5.0),
            "faster": ((0.12, 4, 0.75, 1, 0.6667), (17, 8, 10, 7), 6.0)}
        for name, (terms, move, press, sweep, probe, degrees) in table.items():
            with self.subTest(preset=name):
                self.assertEqual(tuple(terms.values()), expected[name][0])
                self.assertEqual((move, press, sweep, probe), expected[name][1])
                self.assertAlmostEqual(degrees, expected[name][2])

    def test_the_scale_range_ends_and_monotonicity(self):
        self.assertEqual(M.speed_terms(0.25), dict(joint_path_step_rad=0.02, joint_path_settle_steps=24,
                                                   converge_fraction=0.125, post_motion_hold_steps=8,
                                                   stall_window_factor=4.0))
        self.assertEqual(M.speed_terms(2.0), dict(joint_path_step_rad=0.16, joint_path_settle_steps=3,
                                                  converge_fraction=M.CONVERGE_FRACTION_MAX, post_motion_hold_steps=1,
                                                  stall_window_factor=0.5))
        self.assertEqual((M.stall_window(25, 2.0), M.stall_window(10, 2.0), M.stall_window(25, 0.25)), (13, 5, 100))
        self.assertEqual(M.stall_window(4, 2.0), 3)                              # never below the smallest window
        scales = np.linspace(0.25, 2.0, 36)
        terms = [M.speed_terms(s) for s in scales]
        for key, rising in (("joint_path_step_rad", True), ("converge_fraction", True), ("joint_path_settle_steps", False),
                            ("post_motion_hold_steps", False), ("stall_window_factor", False)):
            values = [t[key] for t in terms]
            with self.subTest(term=key):
                self.assertEqual(values, sorted(values, reverse=not rising))
        self.assertTrue(all(t["converge_fraction"] < 1.0 for t in terms))      # a motion still converges inside its tolerance

    def test_a_given_scale_names_no_preset_and_sweeps_get_their_step(self):
        self.assertEqual(speed_settings({"kind": "move", "speed_scale": 1.25}),
                         dict(speed_preset=None, speed_scale=1.25, **M.speed_terms(1.25)))
        self.assertEqual(speed_settings({"kind": "move", "speed_preset": "fast"}),
                         dict(speed_preset="fast", speed_scale=1.25, **M.speed_terms(1.25)))
        self.assertEqual(speed_settings({"kind": "twist", "speed_preset": "faster"})["sweep_step_deg"], 6.0)
        self.assertNotIn("sweep_step_deg", speed_settings({"kind": "grasp", "speed_preset": "faster"}))


class ValidationTests(unittest.TestCase):
    def test_preset_and_scale_are_mutually_exclusive_even_when_they_agree(self):
        validate([{"kind": "move", "position_m": [1, 0, 1], "speed_preset": "fast"},
                  {"kind": "arc", "axis_point_m": [1, 0, 1], "axis_dir": [0, 0, 1], "angle_deg": 30, "speed_scale": 0.25},
                  {"kind": "line", "direction": [0, 1, 0], "distance_m": 0.1, "speed_scale": 2}])
        for bad, code in (({"speed_preset": "fast", "speed_scale": 1.25}, "not both"),
                          ({"speed_preset": "normal", "speed_scale": 1.0}, "not both"),
                          ({"speed_preset": "turbo"}, "speed_preset"), ({"speed_preset": 1.0}, "speed_preset"),
                          ({"speed_scale": 0.2}, "speed_scale"), ({"speed_scale": 2.01}, "speed_scale"),
                          ({"speed_scale": True}, "speed_scale"), ({"speed_scale": "1"}, "speed_scale")):
            with self.subTest(fields=bad), self.assertRaisesRegex(ValueError, code):
                validate([dict({"kind": "move_relative", "delta_m": [0, 0, 0.1]}, **bad)])

    def test_a_speed_on_a_stage_without_arm_motion_is_ignored_and_listed(self):
        clean, ignored = S.split_inapplicable([{"kind": "gripper", "command": "open", "speed_preset": "fast"},
                                               {"kind": "base", "delta": {"forward": 0.2}, "speed_scale": 1.5},
                                               {"kind": "wait", "speed_preset": "slow"}])
        self.assertEqual({(row["stage"], row["field"]) for row in ignored},
                         {(0, "speed_preset"), (1, "speed_scale"), (2, "speed_preset")})
        self.assertTrue(all(not set(S.SPEED_FIELDS) & set(stage) for stage in clean))
        self.assertTrue(all(row["reason"].startswith("applies only to move/move_relative/line") for row in ignored))

    def test_the_fields_are_refused_never_ignored_while_the_switch_is_off(self):
        stages = [{"kind": "gripper", "command": "open", "speed_preset": "fast"}]
        for call in (StageRunner(_FakeExecutor()).execute, StageRunner(_FakeExecutor()).preview):
            with self.subTest(call=call.__name__), self.assertRaisesRegex(ValueError, "speed_control_not_enabled"):
                call(stages)
        S.speed_fields([{"kind": "move", "position_m": [1, 0, 1]}], False)      # no field: nothing to refuse
        S.speed_fields(stages, True)


class MoveTermTests(unittest.TestCase):
    """Each overhead term on the real MotionExecutor.move over a simulated arm."""

    def joint_move(self, speed, turn_gain=0.0):
        sim = SimArm(turn_gain=turn_gain)
        ex = sim_executor(sim, q_goal=Q_GOAL, pose=joint_pose(sim.p))
        kwargs = {} if speed is None else dict(speed=speed, stall_steps=M.stall_window(25, speed["speed_scale"]))
        result = ex.move(sim.p.copy(), TURN, **kwargs)
        return result, sim

    def test_joint_path_spacing_settle_stall_window_and_hold(self):
        # The simulated wrist never turns: every waypoint is tracked for exactly the settle steps, then the stall guard
        # stops the motion after its window, then the post-motion hold.
        for name, waypoints, settle, window, hold in (("normal", 5, 6, 25, 2), ("faster", 4, 4, 17, 1),
                                                       ("slow", 7, 8, 31, 3)):
            with self.subTest(preset=name):
                result, sim = self.joint_move(speed_settings({"kind": "move", "speed_preset": name}))
                self.assertEqual((result["path_kind"], result["reason"]), ("joint", "blocked_or_stalled"))
                self.assertEqual(result["stall_guard"]["window_steps"], window)
                self.assertEqual(result["steps"], waypoints * settle + window)
                self.assertEqual(sim.kinds, ["arm"] * (waypoints * settle + window) + ["hold"] * hold)

    def test_a_speed_never_scales_a_motion_step_cap(self):
        # At speed_scale 0.25 the joint path has 20 waypoints of up to 24 settle steps: the move stops at its unscaled
        # step cap (after finishing the waypoint it is tracking) with reason step_limit, before its stall window. At
        # normal speed the same move tracks 5 waypoints of 6 steps and then its stall window, far under the cap.
        cap, settle = M.ARM_MAX_STEPS["move"], M.speed_terms(0.25)["joint_path_settle_steps"]
        slow, sim = self.joint_move(speed_settings({"kind": "move", "speed_scale": 0.25}))
        self.assertEqual((slow["path_kind"], slow["reason"]), ("joint", "step_limit"))
        self.assertTrue(cap <= slow["steps"] < cap + settle, slow["steps"])
        self.assertNotIn("stall_guard", slow)
        normal, _ = self.joint_move(speed_settings({"kind": "move"}))
        self.assertEqual(normal["reason"], "blocked_or_stalled")
        self.assertLess(normal["steps"], cap)

    def test_normal_moves_exactly_like_no_speed_setting(self):
        normal = speed_settings({"kind": "move"})
        for turn_gain in (0.0, 0.5):
            with self.subTest(turn_gain=turn_gain):
                (plain, plain_sim), (with_normal, normal_sim) = (self.joint_move(None, turn_gain),
                                                                 self.joint_move(normal, turn_gain))
                self.assertEqual(plain, with_normal)
                self.assertEqual(plain_sim.kinds, normal_sim.kinds)
                np.testing.assert_array_equal(plain_sim.p, normal_sim.p)
                np.testing.assert_array_equal(plain_sim.R, normal_sim.R)
        sims = []
        for speed in (None, normal):
            sim = SimArm()
            sims.append((sim_executor(sim).move(sim.p + [0.055, 0.0, 0.0], np.eye(3),
                                                **({} if speed is None else dict(speed=speed))), sim.kinds, sim.p))
        self.assertEqual(sims[0][:2], sims[1][:2])
        np.testing.assert_array_equal(sims[0][2], sims[1][2])

    def test_a_faster_motion_converges_to_a_larger_share_of_its_tolerance(self):
        # Each step closes half the commanded lead (at most 3 cm): 5.5 cm -> 4, 2.5, 1.25, 0.625, 0.3125 cm. Under the
        # 12 mm tolerance's convergence bound: slow 4.8 mm, normal 6 mm (5 steps); fast 7.5 mm, faster 9 mm (4 steps).
        for name, steps, hold in (("slow", 5, 3), ("normal", 5, 2), ("fast", 4, 2), ("faster", 4, 1)):
            with self.subTest(preset=name):
                sim = SimArm()
                result = sim_executor(sim).move(sim.p + [0.055, 0.0, 0.0], np.eye(3),
                                                speed=speed_settings({"kind": "move", "speed_preset": name}))
                self.assertTrue(result["ok"])
                self.assertEqual(result["steps"], steps)
                self.assertEqual(sim.kinds.count("hold"), hold)
                self.assertLessEqual(result["position_error_m"], result["effective_tolerances"]["position_m"])


class StageReceiptTests(unittest.TestCase):
    def runner(self, holding=True):
        ex = _FakeExecutor(holding=holding)
        ex.speed_control, seen = True, []
        move = ex.move
        ex.move = lambda position, rotation=None, **kw: seen.append(kw) or move(position, rotation, **kw)
        return StageRunner(ex), ex, seen

    def test_every_arm_stage_echoes_effective_speed_and_passes_it_to_each_motion(self):
        runner, ex, seen = self.runner()
        air, contact = dict(ok=True, reason=None, travelled_m=0.05), dict(ok=False, reason="stopped_by_resistance")
        ex.moves = [air, air, air, contact]           # move_relative, preplace, lower (no contact), probe (contact)
        out = runner.execute([{"kind": "move_relative", "delta_m": [0, 0, 0.05], "speed_preset": "faster"},
                              {"kind": "place", "position_m": [1.0, 0.0, 0.9], "speed_scale": 0.8},
                              {"kind": "gripper", "command": "close"},
                              {"kind": "line", "direction": [0, 1, 0], "distance_m": 0.1}])
        rows = out["stages"]
        self.assertEqual(rows[0]["effective_speed"], speed_settings({"kind": "move", "speed_preset": "faster"}))
        self.assertEqual(rows[1]["effective_speed"], dict(speed_preset=None, speed_scale=0.8, **M.speed_terms(0.8)))
        self.assertNotIn("effective_speed", rows[2])
        self.assertEqual(rows[3]["effective_speed"]["speed_preset"], "normal")      # the default, echoed
        # move_relative (faster: window 17); place preplace, lower (slow: 31), probe (probe window 10 -> 13), retreat;
        # the line at normal (25).
        self.assertEqual([kw["stall_steps"] for kw in seen], [17, 31, 31, 13, 31, 25])
        self.assertEqual([kw["speed"]["speed_scale"] for kw in seen], [1.5, 0.8, 0.8, 0.8, 0.8, 1.0])

    def test_an_explicit_window_is_used_as_given_and_backoffs_keep_their_settings(self):
        runner, ex, seen = self.runner()
        blocked = dict(ok=False, reason="blocked_or_stalled", travelled_m=0.01)
        ex.moves = [blocked]
        out = runner.execute([{"kind": "move_relative", "delta_m": [0, 0.1, 0], "speed_preset": "fast",
                               "stall_guard": {"window_steps": 40}}])
        self.assertEqual((seen[0]["stall_steps"], seen[0]["speed"]["speed_preset"]), (40, "fast"))
        self.assertIn(("backoff", 0.03), ex.calls)                                   # the executor's own backoff
        self.assertEqual(out["stages"][0]["effective_params"]["stall_guard"], {"window_steps": 40})

    def test_sweeps_take_their_sub_step_from_the_speed(self):
        for name, waypoints, window in (("normal", 15, 15), ("fast", 12, 12), ("faster", 10, 10), ("slow", 19, 19)):
            with self.subTest(preset=name):
                runner, ex, seen = self.runner()
                runner.execute([{"kind": "arc", "axis_point_m": [0.5, 0, 1], "axis_dir": [0, 0, 1], "angle_deg": 60,
                                 "speed_preset": name}])
                self.assertEqual(len(seen), waypoints)
                self.assertEqual({kw["stall_steps"] for kw in seen}, {window})

    def test_without_the_switch_no_motion_receives_a_speed_and_rows_carry_none(self):
        ex, seen = _FakeExecutor(), []
        move = ex.move
        ex.move = lambda position, rotation=None, **kw: seen.append(kw) or move(position, rotation, **kw)
        out = StageRunner(ex).execute([{"kind": "move_relative", "delta_m": [0, 0, 0.05]},
                                       {"kind": "arc", "axis_point_m": [0.5, 0, 1], "axis_dir": [0, 0, 1], "angle_deg": 8}])
        self.assertFalse(any("speed" in kw for kw in seen))
        self.assertEqual([kw.get("stall_steps") for kw in seen], [None, 15, 15])     # the defaults, unchanged
        self.assertFalse(any("effective_speed" in row for row in out["stages"]))

    def test_preview_rows_echo_the_speed_and_check_the_same_targets(self):
        def preview(speed):
            ex = _FakeExecutor(holding=False)
            ex.kin, ex.torso_height, ex.speed_control = _PreviewKinematics(), lambda: 0.1, True
            out = StageRunner(ex).preview([{"kind": "twist", "angle_deg": 60, **speed},
                                           {"kind": "gripper", "command": "open"}])
            return out, ex.kin.targets
        out, _ = preview({"speed_preset": "fast"})
        self.assertEqual(out["stages"][0]["effective_speed"], speed_settings({"kind": "twist", "speed_preset": "fast"}))
        self.assertNotIn("effective_speed", out["stages"][1])
        (normal, normal_targets), (faster, faster_targets) = preview({}), preview({"speed_preset": "faster"})
        # Reachability is sampled at the default 4 deg sub-step (waypoints 32 and 60 deg of 60) at any speed.
        for out in (normal, faster):
            self.assertEqual([c["target"] for c in out["stages"][0]["checks"]], ["twist_32deg", "twist_60deg"])
        self.assertEqual(normal_targets, faster_targets)


if __name__ == "__main__":
    unittest.main()
