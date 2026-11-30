"""The Phase-2 switches together: per-stage step receipts and preview step estimates under the motion switches.

robocasa.stage_step_receipts and robocasa.preview_step_estimates count and price the executor that
robocasa.speed_control and robocasa.step_economy change. With the motion switches on, the stage rows still sum exactly
to the executed steps (a skipped open spends 0, an owed hold is paid by the steps of a later part and counted as that
part, the program's final hold is post_motion_hold of its last stage, no base calibration runs until a drive contradicts
the constant base command map, and then the next base stage's probe counts as base_calibration), and the estimate
follows the executor's own counts: an arm motion's hold at its stage's speed or, with step economy, none (the last row
adds the final hold still owed), an open by the skip and settle rule, the base calibration only after such a
contradiction, and a base drive at the carry profile only while the jaws are predicted to hold something. The contract
texts state the parts and the cost model as the switches change them. CPU only: the real MotionExecutor and StageRunner
over the point-mass world of test_robocasa_step_receipts and the scratch kinematics of test_robocasa_stages.
"""
import contextlib
import io
import json
import unittest

import numpy as np

from auriga.robot.backends.robocasa import motion as M
from auriga.robot.backends.robocasa import stages as S
from auriga.robot.backends.robocasa import step_costs as C
from auriga.robot.backends.robocasa.stages import StageRunner
from auriga.runtime.tools.plugins import robocasa as plugin
from auriga.runtime.tools.plugins.robocasa import RoboCasaToolPort, make_robocasa_tools
from test_robocasa_stages import _PreviewKinematics
from test_robocasa_step_receipts import PointWorld, point_executor

PROGRAM = [
    {"kind": "move", "position_m": [1.1, 0.0, 1.0], "speed_preset": "fast"},
    {"kind": "gripper", "command": "open"},                          # already open: skipped with step economy
    {"kind": "wait", "steps": 3},                                    # pays the move's owed hold
    {"kind": "base", "delta": {"forward": 0.2}},                     # the first base stage
    {"kind": "move_relative", "delta_m": [0.0, 0.1, 0.0], "speed_preset": "faster"},
]


def runner_on(world, speed_control=True, step_economy=True, receipts=True, estimates=False):
    ex = point_executor(world)
    ex.speed_control, ex.step_economy = speed_control, step_economy
    runner = StageRunner(ex)
    if receipts:
        runner.step_counter, ex.step_parts = (lambda: world.steps), {}
    if estimates:
        ex.kin = _PreviewKinematics()
        ex.base_pose = lambda: (np.zeros(3), 0.0)
        runner.step_estimates = True
    return runner, ex


class StepReceiptsUnderTheMotionSwitchesTests(unittest.TestCase):
    def test_the_rows_sum_exactly_to_the_program_with_speed_and_step_economy(self):
        world = PointWorld()
        runner, _ = runner_on(world)
        result = runner.execute(PROGRAM)
        self.assertEqual(result["status"], "completed")
        rows = result["stages"]
        self.assertEqual(sum(row["native_steps"] for row in rows), world.steps)
        for row in rows:
            with self.subTest(stage=row["index"]):
                self.assertEqual(sum(row["native_step_parts"].values()), row["native_steps"])
                self.assertLessEqual(set(row["native_step_parts"]), set(M.STEP_PARTS))
        move, opened, wait, base, last = rows
        # The move holds none of its own; the skipped open spends nothing; the wait pays the owed hold as wait steps.
        self.assertEqual((move["native_step_parts"], move["native_steps"]), ({"motion": move["steps"]}, move["steps"]))
        self.assertEqual((opened["open_end"], opened["native_steps"], opened["native_step_parts"]),
                         ("already_open", 0, {}))
        self.assertEqual(wait["native_step_parts"], {"wait": 3})
        # The constant base command map replaces the probe: no base_calibration part; the drive keeps its own hold.
        self.assertEqual(base["base_command_map"], "constant")
        self.assertEqual(base["native_step_parts"], {"motion": base["steps"], "post_motion_hold": M.BASE_HOLD_STEPS})
        # The program's final hold (the faster move's 1 step) is post_motion_hold of the last stage.
        faster = M.speed_terms(S.SPEED_PRESETS["faster"])["post_motion_hold_steps"]
        self.assertEqual((result["final_hold_steps"], faster), (1, 1))
        self.assertEqual(last["native_step_parts"], {"motion": last["steps"], "post_motion_hold": faster})

    def test_a_failed_program_counts_its_final_hold_in_the_failed_stage(self):
        # A move blocked by the wall fails the program: its backoff owes the hold, the program holds it after the
        # failed stage, and the row of that stage counts it; the stage after it never runs.
        world = PointWorld()
        runner, _ = runner_on(world, speed_control=False)
        result = runner.execute([{"kind": "move_relative", "delta_m": [0.3, 0.0, 0.0]}, {"kind": "wait", "steps": 3}])
        self.assertEqual((result["status"], result["failed_stage"], len(result["stages"])), ("failed", 0, 1))
        row, = result["stages"]
        self.assertEqual(row["native_steps"], world.steps)
        self.assertEqual(sum(row["native_step_parts"].values()), row["native_steps"])
        self.assertEqual(row["native_step_parts"].get("post_motion_hold", 0), result["final_hold_steps"])
        self.assertEqual(result["final_hold_steps"], M.POST_MOTION_HOLD_STEPS)
        self.assertIn("backoff", row["native_step_parts"])

    def test_speed_alone_holds_each_arm_motion_its_stage_hold(self):
        world = PointWorld()
        runner, _ = runner_on(world, step_economy=False)
        rows = runner.execute([PROGRAM[0], {"kind": "move_relative", "delta_m": [0.0, 0.1, 0.0],
                                            "speed_preset": "slow"}])["stages"]
        holds = [row["native_step_parts"]["post_motion_hold"] for row in rows]
        self.assertEqual(holds, [M.speed_terms(scale)["post_motion_hold_steps"]
                                 for scale in (S.SPEED_PRESETS["fast"], S.SPEED_PRESETS["slow"])])
        self.assertEqual(holds, [2, 3])
        self.assertEqual(sum(row["native_steps"] for row in rows), world.steps)


class EstimatesUnderTheMotionSwitchesTests(unittest.TestCase):
    @staticmethod
    def preview(program, **switches):
        runner, _ = runner_on(PointWorld(), receipts=False, estimates=True, **switches)
        return runner.preview(program)

    def test_step_economy_prices_no_motion_hold_skipped_opens_no_calibration_and_the_final_hold(self):
        out = self.preview(PROGRAM)
        terms = {row["index"]: row["estimate_terms"] for row in out["stages"]}
        fit = C.MOTIONS["free_cartesian"]
        self.assertEqual(terms[0][0]["steps"], round(fit["fixed"] + fit["per_m"] * 0.1))       # no hold of its own
        self.assertEqual(terms[1], [{"term": "open", "model": "open_skip", "steps": 0}])
        self.assertEqual(out["stages"][1]["estimated_native_steps_range"], [0, M.GRIP_OPEN_STEPS])
        self.assertEqual([term["term"] for term in terms[3]], ["drive"])                       # no calibration
        self.assertEqual(terms[3][0]["model"], "base_free")
        # The last row adds the faster move's final hold; the wait paid the first move's.
        self.assertEqual([term["term"] for term in terms[4]], ["move_relative", "final_hold"])
        self.assertEqual(terms[4][1], {"term": "final_hold", "steps": 1})
        self.assertEqual(out["estimated_native_steps"], sum(row["estimated_native_steps"] for row in out["stages"]))

    def test_an_open_after_a_close_is_priced_at_its_settle_cap_and_a_grasp_drives_carrying(self):
        out = self.preview([{"kind": "gripper", "command": "close"}, {"kind": "gripper", "command": "open"},
                            {"kind": "grasp", "position_m": [1.0, 0.0, 0.9]},
                            {"kind": "base", "delta": {"forward": 0.3}}])
        rows = out["stages"]
        self.assertEqual(rows[1]["estimate_terms"], [{"term": "open", "model": "open_settle",
                                                      "steps": M.GRIP_OPEN_STEPS}])
        self.assertEqual(rows[1]["estimated_native_steps_range"], [M.GRIP_MIN_OPEN_STEPS, M.GRIP_OPEN_STEPS])
        grasp = rows[2]["estimate_terms"]
        self.assertEqual((grasp[0]["term"], grasp[0]["model"]), ("open", "open_skip"))       # the stage opened it
        self.assertEqual(rows[3]["estimate_terms"][-1]["model"], "base_carry")              # the grasp holds
        # A close on nothing (a press) drives free with step economy, carrying without it.
        press = [{"kind": "press", "position_m": [1.0, 0.0, 1.0], "normal": [0, 0, 1]},
                 {"kind": "base", "delta": {"forward": 0.3}}]
        self.assertEqual(self.preview(press)["stages"][1]["estimate_terms"][-1]["model"], "base_free")
        self.assertEqual(self.preview(press, step_economy=False)["stages"][1]["estimate_terms"][-1]["model"],
                         "base_carry")

    def test_a_stage_speed_prices_its_motion_and_sweep_holds(self):
        speed = M.speed_terms(S.SPEED_PRESETS["faster"])
        out = self.preview([{"kind": "move", "position_m": [1.1, 0.0, 1.0], "speed_preset": "faster"},
                            {"kind": "arc", "axis_point_m": [0.8, 0.0, 0.9], "axis_dir": [0, 0, 1], "angle_deg": 60,
                             "speed_preset": "faster"},
                            {"kind": "arc", "axis_point_m": [0.8, 0.0, 0.9], "axis_dir": [0, 0, 1], "angle_deg": 60}],
                           step_economy=False)
        move, faster_arc, normal_arc = (row["estimate_terms"][0] for row in out["stages"])
        self.assertEqual(move, {key: value for key, value in C.motion("move", "free_cartesian", 0.1,
                                                                      hold=speed["post_motion_hold_steps"]).items()
                                if key not in ("low", "high")})
        step_deg = S.SWEEP_STEP_DEG * S.SPEED_PRESETS["faster"]
        per_deg = C.SWEEPS["arc"]["per_deg"] - M.POST_MOTION_HOLD_STEPS / C.SWEEP_FIT_STEP_DEG \
            + speed["post_motion_hold_steps"] / step_deg
        self.assertEqual(faster_arc["steps"], round(per_deg * 60))
        self.assertEqual(normal_arc["steps"], round(C.SWEEPS["arc"]["per_deg"] * 60))        # the fit at speed 1
        self.assertEqual(C.SWEEP_FIT_STEP_DEG, S.SWEEP_STEP_DEG)
        self.assertEqual(out["stages"][1]["effective_speed"]["sweep_step_deg"], step_deg)

    def test_exact_parts_equal_the_executed_steps_with_step_economy(self):
        program = [{"kind": "gripper", "command": "open"}, {"kind": "wait", "steps": 4},
                   {"kind": "base", "delta": {"forward": 0.2}}]
        runner, ex = runner_on(PointWorld(), receipts=False, estimates=True)
        rows = runner.preview(program)["stages"]
        world = PointWorld()
        executed, _ = runner_on(world)
        result = executed.execute(program)
        for row, done in zip(rows[:2], result["stages"][:2]):          # the skipped open and the wait are exact
            self.assertEqual(row["estimated_native_steps"], done["native_steps"])
        self.assertNotIn("base_calibration", result["stages"][2]["native_step_parts"])
        self.assertNotIn("base_calibration", json.dumps(rows))

    def test_without_the_motion_switches_the_estimates_are_the_fitted_ones(self):
        plain = self.preview(PROGRAM[1:4], speed_control=False, step_economy=False)
        terms = [row["estimate_terms"] for row in plain["stages"]]
        self.assertEqual(terms[0], [{"term": "open", "steps": M.GRIP_OPEN_STEPS}])
        self.assertEqual([term["term"] for term in terms[2]], ["base_calibration", "drive"])


class ContradictedConstantMapTests(unittest.TestCase):
    """Step economy, fail closed, through the stage runner: a base stage whose drive contradicts the constant base
    command map (the point-mass base strafes right on a positive lateral command) fails with the evidence on its row,
    the next base stage probes and counts it as base_calibration, and a preview prices the probe until it has run."""

    STAGE = {"kind": "base", "delta": {"lateral": 0.25}}

    def test_the_contradicting_stage_reports_it_and_the_next_base_stage_probes(self):
        world = PointWorld(lateral_sign=-1.0)
        runner, _ = runner_on(world)
        log = io.StringIO()
        with contextlib.redirect_stderr(log):                      # the probe's worker-log line
            result = runner.execute([self.STAGE, self.STAGE], continue_on_failure=True)
        self.assertIn('"matches_constant_map": false', log.getvalue())
        first, second = result["stages"]
        self.assertEqual((first["ok"], first["base_command_map"]), (False, "constant_contradicted"))
        self.assertEqual(first["base_command_map_check"]["desired_direction"], [0.0, 1.0])
        self.assertLess(first["base_command_map_check"]["along_desired_m"], -M.BASE_MAP_CONTRADICTION_M)
        self.assertEqual(first["native_step_parts"], {"motion": first["steps"], "post_motion_hold": M.BASE_HOLD_STEPS})
        self.assertEqual((second["ok"], second["base_command_map"]), (True, "calibrated"))
        self.assertEqual(second["native_step_parts"], {"motion": second["steps"], "post_motion_hold": M.BASE_HOLD_STEPS,
                                                       "base_calibration": M.BASE_CALIBRATION_STEPS})
        self.assertEqual(sum(row["native_steps"] for row in result["stages"]), world.steps)
        self.assertLessEqual(set(second["native_step_parts"]), set(M.step_parts(True, True)))

    def test_a_preview_prices_the_probe_only_after_a_contradiction(self):
        runner, ex = runner_on(PointWorld(lateral_sign=-1.0), receipts=False)
        runner.step_estimates, kin = True, ex.kin

        def priced(program):
            ex.kin = _PreviewKinematics()
            try:
                return [[term["term"] for term in row["estimate_terms"]] for row in runner.preview(program)["stages"]]
            finally:
                ex.kin = kin
        program = [{"kind": "base", "delta": {"forward": 0.2}}] * 2
        self.assertEqual(priced(program), [["drive"], ["drive"]])                      # the constant map stands
        runner.execute([self.STAGE])                                                   # contradicts it
        self.assertEqual(priced(program), [["base_calibration", "drive"], ["drive"]])  # the next base stage probes
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(runner.execute([self.STAGE])["status"], "completed")      # probes and arrives
        self.assertEqual(priced(program), [["drive"], ["drive"]])


class ContractUnderTheMotionSwitchesTests(unittest.TestCase):
    @staticmethod
    def action(**switches):
        return make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=("agentview", "wrist"),
                                   **switches)[-1]

    def test_the_step_parts_follow_the_motion_switches(self):
        self.assertEqual(M.step_parts(), M.STEP_PARTS)
        economy = M.step_parts(step_economy=True)
        self.assertIn("only in the first base stage after a drive contradicted the constant base command map",
                      economy["base_calibration"])
        self.assertNotEqual(economy["base_calibration"], M.STEP_PARTS["base_calibration"])
        self.assertIn("final_hold_steps", economy["post_motion_hold"])
        self.assertIn(f"at least {M.GRIP_OPEN_SKIP_MIN_M:g} m open", economy["gripper"])
        self.assertIn("effective_speed.post_motion_hold_steps", M.step_parts(speed_control=True)["post_motion_hold"])
        description = self.action(stage_steps=True, speed_control=True, step_economy=True).definition["description"]
        self.assertIn(plugin.stage_steps_text(True, True), description)
        self.assertNotIn(plugin.stage_steps_text(), description)

    def test_the_cost_model_states_how_it_follows_the_motion_switches(self):
        plain = C.contract_text()
        self.assertNotIn("open_skip", plain)
        self.assertNotIn("speed_scale 1", plain)
        both = C.contract_text(True, True)
        for phrase in ("open_skip", "open_settle", "final_hold",
                       "is priced only for the first base stage after a drive contradicted the constant base command map",
                       "effective_speed.post_motion_hold_steps", f"gripper open {M.GRIP_OPEN_STEPS}"):
            with self.subTest(phrase=phrase):
                self.assertEqual(phrase in both, phrase != f"gripper open {M.GRIP_OPEN_STEPS}")
        self.assertNotIn(f"calibration {M.BASE_CALIBRATION_STEPS}", both)
        description = self.action(step_estimates=True, speed_control=True, step_economy=True).definition["description"]
        self.assertIn(both, description)
        for word in ("success", "terminal", "episode end"):
            self.assertNotIn(word, both)


if __name__ == "__main__":
    unittest.main()
