"""robocasa.motion_early_stop: the slow-progress stop of RoboCasa arm motions and the twist ratchet receipt.

Covered on CPU: the rule's parts (step_costs.slow_progress_bound, motion.slow_progress_remaining and
slow_progress_check, stages.slow_progress_model) and the stop on the real MotionExecutor over a simulated arm that creeps
(tests/robocasa_motion_sim.py): a creeping motion stops once overdue with its numbers in stall_guard, a healthy, a slow
but arriving (also one entering its tolerance at its step cap) and a within-tolerance motion keep their receipts, a
blocked one names the stall window, a slower stage's speed scales the bound and a faster one keeps the bound of normal
speed, a joint path is checked only after its waypoints, and the replay mode 'observe' stops nothing, changes no receipt
and records a trace on which the executor's own check finds the same stop. Through the real StageRunner: which motions are armed (never a
contact-seeking sub-step), stall_guard.slow_progress, the stop followed by the automatic backoff, validation with and
without the switch, and the ratchet receipt on preview and execute rows priced like the preview estimate. The switch's
configuration, command line, worker, queue, contract and tool-schema plumbing is in RoboCasaEarlyStopPlumbingTests,
the replay's progress trace in ReplayProgressTraceTests.
"""
import json
import math
from pathlib import Path
import tempfile
import threading
import unittest

import numpy as np

from auriga.robot.backends.robocasa import motion as M
from auriga.robot.backends.robocasa import stages as S
from auriga.robot.backends.robocasa import step_costs as C
from auriga.robot.backends.robocasa.stages import StageRunner, slow_progress_model, speed_settings, validate
from robocasa_motion_sim import SimArm, sim_executor
from test_robocasa_stages import _FakeExecutor
from test_robocasa_step_estimates import preview_runner
from test_robocasa_step_receipts import PointWorld, point_executor

START, TARGET = (1.0, 0.0, 1.0), np.array([1.3, 0.0, 1.0])   # a 0.3 m straight move along +x
# free_cartesian over 0.3 m: E = 7.4 + 124 x 0.3 = 44.6 (45), p90 +13: B = ceil(max(2 x 57.6, 44.6 + 80)) = 125.
ESTIMATE, BOUND = 45, 125


class CreepArm(SimArm):
    """SimArm whose grip site moves ``creep`` (instead of ``gain``) of each commanded delta once past world x
    ``creep_from``: a motion that keeps making a little progress, as one sliding along or pushing into something."""

    def __init__(self, creep_from=10.0, creep=0.0, **kw):
        super().__init__(p0=START, **kw)
        self.creep_from, self.creep, self.free_gain = creep_from, creep, self.gain

    def step(self, action):
        self.gain = self.creep if self.p[0] >= self.creep_from else self.free_gain
        super().step(action)


def armed(distance=0.3, model="free_cartesian", factor=1.0, **extra):
    return dict(C.slow_progress_bound(model, distance, factor), distance_m=distance, stall_window_factor=factor, **extra)


def run_move(arm, early_stop=None, trace=None, **kw):
    ex = sim_executor(arm)
    if trace is not None:
        ex.progress_trace = trace.append
    return ex.move(TARGET, None, early_stop=early_stop, **kw)


class SlowProgressRuleTests(unittest.TestCase):
    def test_the_bound_follows_the_fit_the_two_constants_and_the_speed_factor(self):
        self.assertEqual((M.SLOW_PROGRESS_P90_FACTOR, M.SLOW_PROGRESS_MIN_OVERDUE_STEPS), (2.0, 80))
        for model in S.SLOW_PROGRESS_MODELS:
            fit = C.MOTIONS[model]
            for distance in (0.0, 0.05, 0.3, 0.6):
                estimate = fit["fixed"] + fit["per_m"] * distance
                bound = max(2.0 * (estimate + fit["p90"]), estimate + 80)
                with self.subTest(model=model, distance=distance):
                    self.assertEqual(C.slow_progress_bound(model, distance),
                                     dict(model=model, estimated_steps=int(math.floor(estimate + 0.5)),
                                          overdue_after_steps=math.ceil(round(bound, 9))))
                    self.assertEqual(C.slow_progress_bound(model, distance, 1.25)["overdue_after_steps"],
                                     math.ceil(round(bound * 1.25, 9)))
                    # A faster stage (factor below 1) keeps the bound of speed_scale 1, where it was calibrated.
                    for factor in (0.8, 0.6667, 0.5):
                        self.assertEqual(C.slow_progress_bound(model, distance, factor),
                                         C.slow_progress_bound(model, distance))
        self.assertEqual(armed()["overdue_after_steps"], BOUND)
        self.assertEqual(armed()["estimated_steps"], ESTIMATE)
        # The evaluation script's constants replace the executor's, nothing else.
        self.assertEqual(C.slow_progress_bound("free_cartesian", 0.3, 1.0, 1.5, 120)["overdue_after_steps"],
                         math.ceil(max(1.5 * 57.6, 44.6 + 120)))

    def test_the_check_needs_overdue_outside_the_tolerance_one_window_and_a_projection_past_the_cap(self):
        settings = dict(model="free_cartesian", estimated_steps=45, overdue_after_steps=125)

        def check(steps, history, best, progress, arrived=False, window=25, cap=300):
            return M.slow_progress_check(settings, list(history), best, progress, steps, window, cap, arrived)
        creeping = [0.20 - 0.0002 * k for k in range(30)]          # 0.2 mm of best progress per step
        best = creeping[-1] - 0.0002
        self.assertIsNone(check(124, creeping, best, best))       # not overdue yet
        self.assertIsNone(check(125, creeping[:10], best, best))   # less than one window of the converging part
        self.assertIsNone(check(125, creeping, best, best, arrived=True))
        fired = check(125, creeping, best, best)
        gained = creeping[-25] - best
        self.assertEqual(fired, dict(fired_by="slow_progress", model="free_cartesian", estimated_steps=45,
                                     overdue_after_steps=125, window_progress_m=round(gained, 4),
                                     remaining_m=round(best, 4), projected_steps=math.ceil(25 * best / gained),
                                     max_steps=300))
        self.assertGreater(125 + fired["projected_steps"], 300)
        # At a rate that reaches the target within the cap the motion goes on, also overdue.
        fast = [0.20 - 0.004 * k for k in range(30)]
        best = fast[-1] - 0.004
        self.assertLessEqual(125 + 25 * best / (fast[-25] - best), 300)
        self.assertIsNone(check(125, fast, best, best))
        # A window without gain is the stall guard's stop (the same window), never this one.
        flat = [0.1] * 30
        self.assertIsNone(check(200, flat, 0.1, 0.1))

    def test_the_check_projects_the_way_into_the_tolerance(self):
        tol_m, tol_rad, weight = M.ARM_TOL_M, M.ARM_TOL_RAD, M.ARM_STALL_ROT_WEIGHT
        self.assertAlmostEqual(M.slow_progress_remaining(0.05, 0.3, tol_m, tol_rad),
                               (0.05 - tol_m) + weight * (0.3 - tol_rad))
        self.assertAlmostEqual(M.slow_progress_remaining(0.05, 0.05, tol_m, tol_rad), 0.05 - tol_m)
        self.assertAlmostEqual(M.slow_progress_remaining(0.005, 0.3, tol_m, tol_rad), weight * (0.3 - tol_rad))
        self.assertEqual(M.slow_progress_remaining(tol_m, tol_rad, tol_m, tol_rad), 0.0)   # within: nothing left
        settings = dict(model="free_cartesian", estimated_steps=45, overdue_after_steps=125)
        # 0.25 mm of best progress per step at 200 steps: 0.03 m to a 0 residual would take 120 more steps, past the
        # cap; the 0.018 m into a 12 mm tolerance takes 72, within it.
        history = [0.10 - 0.00025 * k for k in range(30)]
        best = history[-1] - 0.00025
        progress = 0.03
        self.assertIsNotNone(M.slow_progress_check(settings, list(history), best, progress, 200, 25, 300, False))
        remaining = M.slow_progress_remaining(progress, 0.0, tol_m, tol_rad)
        self.assertIsNone(M.slow_progress_check(settings, list(history), best, remaining, 200, 25, 300, False))

    def test_which_motions_have_the_stop(self):
        cases = {("move", "move", "cartesian"): "free_cartesian", ("move", "move", "joint"): "free_joint",
                 ("move_relative", "move_relative", "cartesian"): "free_cartesian", ("line", "line", "cartesian"): "line",
                 ("grasp", "pregrasp", "joint"): "free_joint", ("grasp", "via", "cartesian"): "free_cartesian",
                 ("grasp", "lift", "cartesian"): "lift", ("place", "preplace", "cartesian"): "free_cartesian",
                 ("place", "retreat", "joint"): "free_joint", ("press", "standoff", "cartesian"): "free_cartesian",
                 ("press", "withdraw", "cartesian"): "free_cartesian"}
        for (kind, label, path), model in cases.items():
            with self.subTest(kind=kind, label=label):
                self.assertEqual(slow_progress_model(kind, label, path), model)
        for kind, label in (("grasp", "approach"), ("place", "lower"), ("place", "probe"), ("press", "press"),
                            ("twist", "twist"), ("arc", "arc"), ("base", "base")):
            with self.subTest(kind=kind, label=label):
                self.assertIsNone(slow_progress_model(kind, label, "cartesian"))
        self.assertEqual(set(S.SLOW_PROGRESS_MODELS) - set(C.MOTIONS), set())


class ExecutorSlowProgressTests(unittest.TestCase):
    """The real MotionExecutor.move over a simulated arm."""

    def test_a_creeping_motion_stops_once_overdue_with_its_numbers(self):
        # 0.1 m at full speed, then 0.3 mm per step: the cap of 300 steps would end it 0.11 m short.
        plain = run_move(CreepArm(creep_from=1.1, creep=0.01))
        self.assertEqual((plain["ok"], plain["reason"], plain["steps"]), (False, "step_limit", M.ARM_MAX_STEPS["move"]))
        self.assertNotIn("stall_guard", plain)
        out = run_move(CreepArm(creep_from=1.1, creep=0.01), early_stop=armed())
        self.assertEqual((out["ok"], out["reason"], out["steps"]), (False, "blocked_or_stalled", BOUND))
        guard = out["stall_guard"]
        self.assertEqual({key: guard[key] for key in ("window_steps", "min_progress_m", "fired_by", "model",
                                                      "estimated_steps", "overdue_after_steps", "max_steps")},
                         dict(window_steps=25, min_progress_m=M.ARM_STALL_MIN_PROGRESS_M, fired_by="slow_progress",
                              model="free_cartesian", estimated_steps=ESTIMATE, overdue_after_steps=BOUND,
                              max_steps=300))
        self.assertAlmostEqual(guard["remaining_m"], out["position_error_m"] - M.ARM_TOL_M, delta=0.001)
        self.assertGreater(guard["window_progress_m"], M.ARM_STALL_MIN_PROGRESS_M)   # progressing: no stall
        self.assertAlmostEqual(guard["projected_steps"], 25 * guard["remaining_m"] / guard["window_progress_m"],
                               delta=2)
        self.assertGreater(out["steps"] + guard["projected_steps"], guard["max_steps"])
        self.assertEqual(set(guard), {"window_steps", "min_progress_m", "fired_by", "model", "estimated_steps",
                                      "overdue_after_steps", "window_progress_m", "remaining_m", "projected_steps",
                                      "max_steps"})

    def test_healthy_slow_but_arriving_and_within_tolerance_motions_keep_their_receipts(self):
        for name, arm, kw in (("healthy", lambda: CreepArm(), {}),
                              # 0.9 mm per step from 1.1 m: overdue at 125 steps, on course to arrive at about 230
                              ("slow", lambda: CreepArm(creep_from=1.1, creep=0.03), {}),
                              # creeping inside a 5 cm tolerance, too slowly for the cap: never stopped there
                              ("within", lambda: CreepArm(creep_from=1.25, creep=0.004), dict(tol_m=0.05)),
                              # 0.66 mm per step from 1.1 m: within its 12 mm tolerance at its 300-step cap, never at
                              # a zero residual; the rate reaches the tolerance, so it goes on
                              ("at the cap", lambda: CreepArm(creep_from=1.1, creep=0.022), {})):
            with self.subTest(motion=name):
                plain, stopped = run_move(arm(), **kw), run_move(arm(), early_stop=armed(), **kw)
                self.assertEqual(stopped, plain)
                self.assertTrue(plain["ok"])
                if name != "healthy":
                    self.assertGreater(plain["steps"], BOUND)                  # it was overdue

    def test_a_blocked_motion_names_the_stall_window(self):
        plain = run_move(CreepArm(creep_from=1.1, creep=0.0))
        out = run_move(CreepArm(creep_from=1.1, creep=0.0), early_stop=armed())
        self.assertEqual((plain["reason"], plain["steps"]), ("blocked_or_stalled", out["steps"]))
        self.assertEqual(plain["stall_guard"], dict(window_steps=25, min_progress_m=M.ARM_STALL_MIN_PROGRESS_M))
        self.assertEqual(out["stall_guard"], dict(plain["stall_guard"], fired_by="no_progress"))
        self.assertEqual({key: value for key, value in out.items() if key != "stall_guard"},
                         {key: value for key, value in plain.items() if key != "stall_guard"})

    def test_a_slower_stage_scales_the_bound_like_its_stall_window(self):
        speed = speed_settings({"kind": "move", "speed_preset": "slow"})
        settings = armed(factor=speed["stall_window_factor"])
        self.assertEqual(settings["overdue_after_steps"], math.ceil(round(124.6 * 1.25, 9)))
        out = run_move(CreepArm(creep_from=1.1, creep=0.01), early_stop=settings, speed=speed,
                       stall_steps=M.stall_window(25, speed["speed_scale"]))
        self.assertEqual((out["steps"], out["stall_guard"]["window_steps"]), (settings["overdue_after_steps"], 31))

    def test_a_faster_stage_keeps_the_bound_of_normal_speed(self):
        # A speed setting leaves the Cartesian lead per control step unchanged, so a faster stage's motions take about
        # as many steps: the bound stays at normal speed's (B x 1 / speed_scale would be 84 at 'faster').
        speed = speed_settings({"kind": "move", "speed_preset": "faster"})
        window = M.stall_window(25, speed["speed_scale"])
        settings = armed(factor=speed["stall_window_factor"])
        self.assertEqual((settings["stall_window_factor"], settings["overdue_after_steps"]), (0.6667, BOUND))
        out = run_move(CreepArm(creep_from=1.1, creep=0.01), early_stop=settings, speed=speed, stall_steps=window)
        self.assertEqual((out["steps"], out["stall_guard"]["fired_by"], out["stall_guard"]["window_steps"]),
                         (BOUND, "slow_progress", 17))
        # A slow motion that arrives at the faster speed keeps its receipt.
        for creep in (0.022, 0.024, 0.026):
            with self.subTest(creep=creep):
                plain = run_move(CreepArm(creep_from=1.1, creep=creep), speed=speed, stall_steps=window)
                self.assertTrue(plain["ok"])
                self.assertGreater(plain["steps"], BOUND)
                self.assertEqual(run_move(CreepArm(creep_from=1.1, creep=creep), early_stop=settings, speed=speed,
                                          stall_steps=window), plain)

    def test_observe_stops_nothing_and_its_trace_finds_the_same_stop(self):
        stopped = run_move(CreepArm(creep_from=1.1, creep=0.01), early_stop=armed())
        trace = []
        observed = run_move(CreepArm(creep_from=1.1, creep=0.01), early_stop=armed(observe=True), trace=trace)
        self.assertEqual(observed, run_move(CreepArm(creep_from=1.1, creep=0.01)))   # the receipt without the stop
        record, = trace
        self.assertEqual({key: record[key] for key in ("model", "estimated_steps", "overdue_after_steps", "distance_m",
                                                       "window_steps", "max_steps", "converge_start", "ok", "reason",
                                                       "steps", "observe")},
                         dict(model="free_cartesian", estimated_steps=ESTIMATE, overdue_after_steps=BOUND,
                              distance_m=0.3, window_steps=25, max_steps=300, converge_start=0, ok=False,
                              reason="step_limit", steps=300, observe=True))
        self.assertEqual(len(record["best"]), len(record["progress"]))
        self.assertEqual(len(record["best"]), len(record["remaining"]))
        self.assertEqual(len(record["best"]), len(record["arrived"]))
        # remaining is the progress measure's way into the 12 mm tolerance (a straight move: no rotation).
        self.assertEqual(record["remaining"], [round(max(0.0, value - M.ARM_TOL_M), 5) for value in record["progress"]])
        # The executor's own check over the recorded steps stops where the armed motion stopped.
        history, fired = [], None
        for k, (best, remaining, arrived) in enumerate(zip(record["best"], record["remaining"], record["arrived"])):
            if M.slow_progress_check(record, history, best, remaining, record["converge_start"] + k,
                                     record["window_steps"], record["max_steps"], arrived) is not None:
                fired = record["converge_start"] + k
                break
        self.assertEqual(fired, stopped["steps"])
        # An armed motion (not observing) writes its trace up to its stop.
        trace = []
        run_move(CreepArm(creep_from=1.1, creep=0.01), early_stop=armed(), trace=trace)
        self.assertEqual((trace[0]["steps"], trace[0]["stall_guard"]["fired_by"]), (BOUND, "slow_progress"))

    def test_a_joint_path_is_checked_after_its_waypoints(self):
        turn = M.rot_from_vec([0.0, 0.0, 0.8])
        trace = []
        arm = CreepArm()
        ex = sim_executor(arm, q_goal=np.full(7, 0.4),
                          pose=lambda q: (np.array(START, float), M.rot_from_vec([0.0, 0.0, 0.8 * float(q[0]) / 0.4])))
        ex.progress_trace = trace.append
        out = ex.move(np.array(START, float), turn, early_stop=armed(0.0, "free_joint", observe=True))
        self.assertEqual(out["path_kind"], "joint")
        record, = trace
        self.assertGreater(record["converge_start"], 0)                     # the waypoint steps come first
        self.assertLessEqual(record["converge_start"] + len(record["progress"]), out["steps"] + 1)


class CreepWorld(PointWorld):
    """PointWorld whose grip site creeps (``creep`` of the command) beyond world x ``creep_from``."""

    def __init__(self, creep_from, creep, **kw):
        super().__init__(**kw)
        self.creep_from, self.creep = creep_from, creep

    def step(self, action):
        a = np.asarray(action, float).copy()
        if self.p[0] >= self.creep_from:
            a[0:6] *= self.creep
        super().step(a)


class _ArmingExecutor(_FakeExecutor):
    """_FakeExecutor that records the early_stop settings each move() received."""

    def __init__(self, early_stop=True, **kw):
        super().__init__(**kw)
        self.motion_early_stop, self.armed = early_stop, []

    def move(self, position, rotation=None, **kw):
        self.armed.append(kw.get("early_stop", "absent"))
        return super().move(position, rotation, **kw)


RESISTED = dict(ok=False, reason="stopped_by_resistance", travelled_m=0.05)


class StageRunnerEarlyStopTests(unittest.TestCase):
    def models(self, stage, moves=(), early_stop=True):
        ex = _ArmingExecutor(early_stop=early_stop, moves=list(moves))
        StageRunner(ex).execute([stage])
        return [settings if settings in (None, "absent") else settings["model"] for settings in ex.armed], ex.armed

    def test_every_free_and_lift_motion_is_armed_and_no_contact_seeking_one(self):
        self.assertEqual(self.models({"kind": "move", "position_m": [1.2, 0.0, 1.0]})[0], ["free_cartesian"])
        self.assertEqual(self.models({"kind": "move", "position_m": [1.2, 0.0, 1.0], "orientation": "top_down"})[0],
                         ["free_joint"])                                    # the fake starts with the identity frame
        self.assertEqual(self.models({"kind": "move_relative", "delta_m": [0.0, 0.0, 0.1]})[0], ["free_cartesian"])
        models, armed_settings = self.models({"kind": "line", "direction": [1, 0, 0], "distance_m": 0.2,
                                              "min_progress_fraction": 0.4})
        self.assertEqual(models, ["line"])
        self.assertEqual((armed_settings[0]["distance_m"], armed_settings[0]["accept_travel_m"]), (0.2, 0.08))
        self.assertEqual(self.models({"kind": "grasp", "position_m": [1.2, 0.0, 1.0]})[0],
                         ["free_joint", "absent", "lift"])                           # pregrasp, approach, lift
        self.assertEqual(self.models({"kind": "place", "position_m": [1.2, 0.0, 0.95]},
                                     moves=[dict(ok=True, reason=None, travelled_m=0.05), RESISTED])[0],
                         ["free_cartesian", "absent", "free_cartesian"])             # preplace, lower, retreat
        self.assertEqual(self.models({"kind": "press", "position_m": [1.2, 0.0, 1.0], "normal": [0, 0, 1]},
                                     moves=[dict(ok=True, reason=None, travelled_m=0.05), RESISTED])[0],
                         ["free_joint", "absent", "free_joint"])     # standoff, press, withdraw (the fake never turns)

    def test_the_settings_are_the_cost_model_bound_from_the_measured_start(self):
        _, settings = self.models({"kind": "move", "position_m": [1.2, 0.0, 1.0]})
        self.assertEqual(settings[0], dict(C.slow_progress_bound("free_cartesian", 0.2), distance_m=0.2,
                                           stall_window_factor=1.0))
        ex = _ArmingExecutor()
        ex.speed_control = True
        StageRunner(ex).execute([{"kind": "move", "position_m": [1.2, 0.0, 1.0], "speed_preset": "slow"}])
        self.assertEqual(ex.armed[0], dict(C.slow_progress_bound("free_cartesian", 0.2, 1.25), distance_m=0.2,
                                           stall_window_factor=1.25))
        ex = _ArmingExecutor()
        ex.speed_control = True
        StageRunner(ex).execute([{"kind": "move", "position_m": [1.2, 0.0, 1.0], "speed_preset": "faster"}])
        self.assertEqual(ex.armed[0], dict(C.slow_progress_bound("free_cartesian", 0.2), distance_m=0.2,
                                           stall_window_factor=0.6667))

    def test_a_stage_turns_it_off_and_the_switch_off_arms_nothing(self):
        stage = {"kind": "grasp", "position_m": [1.2, 0.0, 1.0], "stall_guard": {"slow_progress": False}}
        self.assertEqual(self.models(stage)[0], ["absent"] * 3)
        for kind_stage in ({"kind": "move", "position_m": [1.2, 0.0, 1.0]},
                           {"kind": "grasp", "position_m": [1.2, 0.0, 1.0]}):
            with self.subTest(stage=kind_stage["kind"]):
                self.assertEqual(set(self.models(kind_stage, early_stop=False)[0]), {"absent"})
        # The replay mode arms every such motion and marks it observe.
        _, settings = self.models({"kind": "move", "position_m": [1.2, 0.0, 1.0]}, early_stop="observe")
        self.assertTrue(settings[0]["observe"])

    def test_a_creeping_move_stage_stops_and_backs_off_like_a_blocked_one(self):
        def run(early_stop):
            world = CreepWorld(creep_from=1.1, creep=0.004)
            ex = point_executor(world)
            ex.motion_early_stop = early_stop
            return StageRunner(ex).execute([{"kind": "move", "position_m": [1.4, 0.0, 1.0]}])["stages"][0]
        plain, stopped = run(False), run(True)
        self.assertEqual((plain["reason"], plain["steps"]), ("step_limit", 300))
        self.assertNotIn("backoff", plain)
        bound = C.slow_progress_bound("free_cartesian", 0.4)["overdue_after_steps"]
        self.assertEqual((stopped["reason"], stopped["steps"], stopped["stall_guard"]["fired_by"]),
                         ("blocked_or_stalled", bound, "slow_progress"))
        self.assertEqual(stopped["backoff"]["distance_m"], M.BACKOFF_M)

    def test_validation_accepts_slow_progress_only_with_the_switch_and_on_its_kinds(self):
        guard = {"stall_guard": {"slow_progress": False}}
        for kind in S.SLOW_PROGRESS_KINDS:
            stage = dict({"move": {"kind": "move", "position_m": [1, 0, 1]},
                          "move_relative": {"kind": "move_relative", "delta_m": [0, 0, 0.1]},
                          "line": {"kind": "line", "direction": [1, 0, 0], "distance_m": 0.1},
                          "grasp": {"kind": "grasp", "position_m": [1, 0, 1]},
                          "place": {"kind": "place", "position_m": [1, 0, 1]},
                          "press": {"kind": "press", "position_m": [1, 0, 1], "normal": [0, 0, 1]}}[kind], **guard)
            with self.subTest(kind=kind):
                validate([stage], early_stop=True)
                # Without the switch the key is an unknown stall_guard key, the text unchanged.
                with self.assertRaisesRegex(ValueError, r"^invalid_stage_field:stage_0\.stall_guard \(allowed keys: "
                                                        r"window_steps, min_progress_m\)$"):
                    validate([stage])
        for stage in ({"kind": "twist", "angle_deg": 30}, {"kind": "base", "delta": {"forward": 0.1}},
                      {"kind": "arc", "axis_point_m": [1, 0, 1], "axis_dir": [0, 0, 1], "angle_deg": 30}):
            with self.subTest(kind=stage["kind"]), self.assertRaisesRegex(ValueError, "allowed keys: window_steps, "
                                                                                      "min_progress_m\\)$"):
                validate([dict(stage, **guard)], early_stop=True)
        with self.assertRaisesRegex(ValueError, r"^invalid_stage_field:stage_0\.stall_guard\.slow_progress$"):
            validate([{"kind": "move", "position_m": [1, 0, 1], "stall_guard": {"slow_progress": 0}}], early_stop=True)
        # The stage runner validates with its executor's switch.
        stage = {"kind": "move", "position_m": [1.2, 0, 1], **guard}
        self.assertEqual(StageRunner(_ArmingExecutor()).execute([stage])["status"], "completed")
        with self.assertRaises(ValueError):
            StageRunner(_ArmingExecutor(early_stop=False)).execute([stage])


class RatchetReceiptTests(unittest.TestCase):
    TWISTS = [{"kind": "twist", "angle_deg": 90, "chunk_deg": 10}, {"kind": "twist", "angle_deg": 90},
              {"kind": "twist", "angle_deg": 30}, {"kind": "twist", "angle_deg": 200, "chunk_deg": 0}]

    def test_preview_rows_of_ratcheting_twists_report_their_chunks_and_steps(self):
        runner, _ = preview_runner(estimates=True)
        runner.ex.motion_early_stop = True
        rows = runner.preview(self.TWISTS)["stages"]
        small, default = rows[0]["ratchet"], rows[1]["ratchet"]
        self.assertEqual({key: small[key] for key in ("chunks", "chunk_deg", "extra_chunk_steps")},
                         dict(chunks=9, chunk_deg=10.0, extra_chunk_steps=118))   # 106.6 + 1.09 x 10 = 117.5
        self.assertEqual((default["chunks"], default["chunk_deg"], default["extra_chunk_steps"]), (2, 60.0, 172))
        for row, ratchet in ((rows[0], small), (rows[1], default)):
            # The same model and the same numbers as the preview estimate of the stage.
            self.assertEqual((ratchet["estimated_native_steps"], ratchet["estimated_native_steps_range"]),
                             (row["estimated_native_steps"], row["estimated_native_steps_range"]))
        term = C.sweep("twist", "twist", 90, chunks=9, chunk_deg=10.0)
        self.assertEqual(small["estimated_native_steps"], term["steps"])
        self.assertEqual(term["steps"], 1075)
        self.assertNotIn("ratchet", rows[2])                                # turns in one go
        self.assertNotIn("ratchet", rows[3])                                # chunk_deg 0
        # Without the switch nothing is added, with or without step estimates.
        for estimates in (True, False):
            runner, _ = preview_runner(estimates=estimates)
            self.assertEqual([row for row in runner.preview(self.TWISTS)["stages"] if "ratchet" in row], [])
            runner.ex.motion_early_stop = True
            self.assertEqual(runner.preview(self.TWISTS)["stages"][0]["ratchet"], small)

    def test_the_ratchet_estimate_follows_speed_and_step_economy_like_the_preview(self):
        runner, _ = preview_runner(estimates=True)
        runner.ex.motion_early_stop = runner.ex.speed_control = runner.ex.step_economy = True
        # A wait after the twist pays the hold its last waypoint owes, so the twist row holds only the twist.
        row = runner.preview([dict(self.TWISTS[0], speed_preset="slow"), {"kind": "wait", "steps": 5}])["stages"][0]
        self.assertEqual([term["term"] for term in row["estimate_terms"]], ["twist"])
        self.assertEqual((row["ratchet"]["estimated_native_steps"], row["ratchet"]["estimated_native_steps_range"]),
                         (row["estimated_native_steps"], row["estimated_native_steps_range"]))
        hold = speed_settings(dict(self.TWISTS[0], speed_preset="slow"))
        self.assertEqual(row["ratchet"]["estimated_native_steps"],
                         C.sweep("twist", "twist", 90, chunks=9, chunk_deg=10.0, hold_per_deg=0.0)["steps"])
        self.assertNotEqual(hold["post_motion_hold_steps"], 0)              # priced without its holds: economy

    def test_execute_rows_report_the_ratchet_and_it_runs_unchanged(self):
        def run(early_stop):
            ex = _FakeExecutor(holding=True, handle=True)
            ex.motion_early_stop = early_stop
            return StageRunner(ex).execute([self.TWISTS[0]])["stages"][0], ex.calls
        on, calls_on = run(True)
        off, calls_off = run(False)
        self.assertEqual(calls_on, calls_off)
        self.assertEqual({key: value for key, value in on.items() if key != "ratchet"}, off)
        self.assertEqual(on["ratchet"]["chunks"], 9)
        self.assertNotIn("ratchet", off)


ROOT = Path(__file__).resolve().parents[1]


class RoboCasaEarlyStopPlumbingTests(unittest.TestCase):
    """robocasa.motion_early_stop from the configuration to the worker, the queue and the robot_action contract."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_the_switch_defaults_off_needs_the_current_contract_and_is_free_under_the_profile(self):
        from auriga.core.config import (ROBOCASA_COMPLIANT_SETTINGS, Config, ConfigError,
                                        robocasa_compliance_violations)
        from test_config import COMPLIANT_V2, ROBOCASA_BACKEND, robocasa_file, with_setting
        self.assertIn("motion_early_stop", ROBOCASA_COMPLIANT_SETTINGS)
        self.assertFalse(Config.from_dict({"backend": ROBOCASA_BACKEND}).robocasa.motion_early_stop)
        # No condition file sets it (configs/robocasa-dev.json leaves it off too): it stays a switch for single-switch
        # arms.
        names = sorted(path.name for path in (ROOT / "configs").glob("robocasa*.json"))
        self.assertIn("robocasa-dev.json", names)
        for name in names:
            with self.subTest(condition=name):
                self.assertFalse(robocasa_file(name, self.root).robocasa.motion_early_stop)
        with self.assertRaisesRegex(ConfigError, "invalid_config_type:RoboCasaConfig.motion_early_stop"):
            Config.from_dict({"backend": ROBOCASA_BACKEND, "robocasa": {"motion_early_stop": "yes"}})
        parity = robocasa_file("robocasa-v1-parity.json", self.root).to_dict()
        with self.assertRaisesRegex(ConfigError, "robocasa_motion_switches_require_legacy_observation_contract_off"):
            Config.from_dict(with_setting(parity, "robocasa.motion_early_stop", True))
        self.assertEqual(robocasa_compliance_violations(Config.from_dict(
            with_setting(COMPLIANT_V2, "robocasa.motion_early_stop", True))), [])

    def test_frozen_checkouts_without_the_switch_run_it_only_off(self):
        from auriga.apps.evaluation import queue
        from test_config import robocasa_file, with_setting
        current = queue.runtime_config_schema(ROOT)
        older = {name: set(fields) for name, fields in current.items()}
        older["RoboCasaConfig"] -= {"motion_early_stop"}
        compliant = robocasa_file("robocasa-horizon.json", self.root).to_dict()
        omissions = []
        projected = queue.project_config_for_runtimes(compliant, [older], omissions)
        self.assertNotIn("motion_early_stop", projected["robocasa"])
        self.assertIn("robocasa.motion_early_stop", [item["key"] for item in omissions])
        with self.assertRaisesRegex(ValueError, "unified_config_incompatible:robocasa.motion_early_stop"):
            queue.project_config_for_runtimes(with_setting(compliant, "robocasa.motion_early_stop", True), [older])

    def test_the_host_passes_a_flag_only_when_on_and_the_worker_sets_its_executor(self):
        from auriga.robot.backends.factory import create_backend
        from auriga.robot.backends.robocasa import worker
        from test_robocasa_backend import robocasa_config

        def command(**robocasa):
            return create_backend(config=robocasa_config(self.root, robocasa=robocasa or None),
                                  run_dir=self.root / "w").command()
        off = command()
        self.assertNotIn("--motion-early-stop", off)
        self.assertEqual(command(motion_early_stop=True), off + ["--motion-early-stop"])
        self.assertEqual(command(speed_control=True, step_economy=True, motion_early_stop=True),
                         off + ["--speed-control", "--step-economy", "--motion-early-stop"])
        base = ["--task", "OpenDrawer", "--seed", "2", "--run-dir", str(self.root)]
        self.assertFalse(worker.parse_args(base).motion_early_stop)
        self.assertTrue(worker.parse_args(base + ["--motion-early-stop"]).motion_early_stop)

    def test_the_worker_refuses_slow_progress_without_the_switch_before_any_motion(self):
        from auriga.robot.backends.robocasa import worker
        from test_robocasa_worker import WorkerCase

        class Case(WorkerCase):
            def runTest(self):
                pass
        case = Case()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.assertIs(getattr(case.adapter().motion, "motion_early_stop", False), False)
        adapter = case.adapter(motion_early_stop=True)
        self.assertIs(adapter.motion.motion_early_stop, True)
        stages = [{"kind": "move_relative", "delta_m": [0, 0, 0.05], "stall_guard": {"slow_progress": False}}]
        action = dict(type="BackendPrimitiveAction", primitive="robot_stages", args=dict(stages=stages), timeout_s=60)
        receipt = case.adapter().execute(action, lambda value: None, threading.Event())
        self.assertEqual((receipt["status"], receipt["executed_native_steps"]), ("failed", 0))
        self.assertEqual(receipt["reason"], "invalid_stage_program:invalid_stage_field:stage_0.stall_guard (allowed "
                                            "keys: window_steps, min_progress_m)")
        self.assertTrue(worker.request_code(ValueError(receipt["reason"].split(":", 1)[1])))
        receipt = adapter.execute(action, lambda value: None, threading.Event())
        self.assertEqual(receipt["status"], "completed")

    @staticmethod
    def definition(**switches):
        from auriga.runtime.tools.plugins.robocasa import RoboCasaToolPort, make_robocasa_tools
        return make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=("agentview", "wrist"),
                                   **switches)[-1]

    def test_off_the_contract_is_unchanged_and_on_it_states_the_rule_and_its_constants(self):
        from auriga.runtime.tools.plugins.robocasa import RoboCasaToolPort, make_robocasa_tools
        plain = self.definition()
        self.assertEqual(json.dumps(plain.definition), json.dumps(self.definition(motion_early_stop=False).definition))
        for absent in ("slow_progress", "fired_by", "extra_chunk_steps", "Early stop"):
            self.assertNotIn(absent, json.dumps(plain.definition))
        spec = self.definition(motion_early_stop=True)
        self.assertEqual((plain.api_version, spec.api_version), ("2.0", "2.1"))
        fields = spec.definition["inputSchema"]["properties"]["stages"]["items"]["properties"]
        plain_fields = plain.definition["inputSchema"]["properties"]["stages"]["items"]["properties"]
        self.assertEqual(set(fields), set(plain_fields))                        # no new stage field
        self.assertEqual(set(fields["stall_guard"]["properties"]) - set(plain_fields["stall_guard"]["properties"]),
                         {"slow_progress"})
        self.assertEqual(fields["stall_guard"]["properties"]["slow_progress"]["type"], "boolean")
        self.assertIn("'slow_progress'", fields["stall_guard"]["description"])
        text = spec.definition["description"]
        for phrase in (f"B = ceil(max({M.SLOW_PROGRESS_P90_FACTOR:g} x (E + p90), E + "
                       f"{M.SLOW_PROGRESS_MIN_OVERDUE_STEPS}) x max(1, stall_window_factor))",
                       "a faster one keeps the bound of normal speed",
                       "steps + window_steps x remaining_m / window_progress_m > max_steps",
                       f"(max_steps, {M.ARM_MAX_STEPS['move']} for these motions)",
                       "never on a grasp's approach, a place's lower or probe or a press's push",
                       "fired_by 'slow_progress'", "fired_by 'no_progress'", "stall_guard.slow_progress false"):
            self.assertIn(phrase, text)
        for model in S.SLOW_PROGRESS_MODELS:
            fit = C.MOTIONS[model]
            self.assertIn(f"{model} {fit['fixed']:g} + {fit['per_m']:g}/m (p90 {fit['p90']:+g})", text)
        chunk = fields["chunk_deg"]["description"]
        ratchet = C.TWIST_RATCHET
        for phrase in (f"{ratchet['fixed']:g} + {ratchet['per_chunk_deg']:g} x chunk_deg control steps (p10 "
                       f"{ratchet['p10']:+g}, p90 {ratchet['p90']:+g})", "9 chunks, about 1075 control steps",
                       "2 chunks, about 307 control steps", "extra_chunk_steps"):
            self.assertIn(phrase, chunk)
        with self.assertRaisesRegex(ValueError, "robocasa_motion_switches_require_the_current_tool_contract"):
            make_robocasa_tools(RoboCasaToolPort(None, None, None), legacy_text=True, motion_early_stop=True)

    def test_the_tool_schema_refuses_slow_progress_without_the_switch_and_the_handler_on_other_kinds(self):
        from auriga.core.tool_errors import ToolInputError
        from test_robocasa_tools import RoboCasaToolHarness
        case = RoboCasaToolHarness()
        case.setUp()
        self.addCleanup(case.doCleanups)
        harness, robot, _ = case.harness(robocasa={})
        with self.assertRaises(ToolInputError) as raised:
            case.call(harness, "robot_action", {"stages": [{"kind": "move_relative", "delta_m": [0, 0, 0.05],
                                                            "stall_guard": {"slow_progress": False}}]})
        self.assertEqual(raised.exception.code, "invalid_tool_arguments")
        self.assertIn("/stages/0/stall_guard", raised.exception.field_path)
        harness, robot, _ = case.harness(robocasa=dict(motion_early_stop=True), motion_early_stop=True)
        reply = case.call(harness, "robot_action", {"stages": [{"kind": "twist", "angle_deg": 30,
                                                                "stall_guard": {"slow_progress": False}}]})
        self.assertIn("invalid_stage_program:invalid_stage_field:stage_0.stall_guard", json.dumps(reply))
        self.assertEqual(robot.executions, [])

    def test_the_workbench_catalogue_with_the_switch_states_every_bound(self):
        from unittest.mock import patch
        import auriga.core.config as config_module
        from auriga.apps.gateway.workbench import _robocasa_tool_specs
        from auriga.core.config import Config
        from test_tool_registry_prose_bounds import gaps
        for name in ("robocasa.json", "robocasa-horizon.json"):
            with self.subTest(condition=name), patch.object(config_module, "LOCAL_CONFIG_PATH",
                                                            self.root / "no-local-config.json"):
                config = Config.load(ROOT / "configs" / name, environ={}, overrides={"robocasa": {
                    "motion_early_stop": True}})
                specs = _robocasa_tool_specs(config, None)
                action = next(spec for spec in specs if spec.name == "robot_action")
                self.assertIn("Early stop is on.", action.definition["description"])
                problems = ["%s%s %s=%r" % (spec.name, path, keyword, value)
                            for spec in specs for path, keyword, value in gaps(spec.definition)]
                self.assertEqual(problems, [], "\n" + "\n".join(problems))


class ReplayProgressTraceTests(unittest.TestCase):
    """The replay probe's progress trace (auriga/apps/replay/robocasa_probe_worker.py)."""

    def test_the_trace_arms_every_motion_in_observe_mode_and_writes_one_line_per_record(self):
        import robocasa_fixture
        from auriga.apps.replay import robocasa_probe_worker as probe_worker
        from auriga.robot.backends.robocasa import worker
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            attach = worker.RoboCasaAdapter.__dict__["_attach"]
            for switch in (False, True):
                uninstall = probe_worker.install(progress_path=root / "progress.jsonl")
                try:
                    base = ["--task", "OpenDrawer", "--seed", "2", "--run-dir", str(root / f"w{switch}")]
                    arguments = worker.parse_args(base + (["--motion-early-stop"] if switch else []))
                    adapter = robocasa_fixture.fixture_adapter(arguments, robocasa_fixture.FixtureKitchen())
                finally:
                    uninstall()
                with self.subTest(switch=switch):
                    # A run with the switch keeps it; any other replay only observes.
                    self.assertEqual(adapter.motion.motion_early_stop, True if switch else "observe")
                    adapter.motion.progress_trace({"model": "free_cartesian", "switch": switch})
                self.assertIs(worker.RoboCasaAdapter.__dict__["_attach"], attach)
            lines = [json.loads(line) for line in (root / "progress.jsonl").read_text().splitlines()]
            self.assertEqual(lines, [{"model": "free_cartesian", "switch": False},
                                     {"model": "free_cartesian", "switch": True}])
            # The probe entry reads the trace file from its environment, alone or with the other probes.
            uninstall = probe_worker.install_from_environment({probe_worker.PROGRESS_ENVIRONMENT: str(root / "p")})
            self.assertIsNot(worker.RoboCasaAdapter.__dict__["_attach"], attach)
            uninstall()
            self.assertIs(worker.RoboCasaAdapter.__dict__["_attach"], attach)


if __name__ == "__main__":
    unittest.main()
