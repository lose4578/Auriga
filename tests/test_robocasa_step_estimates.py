"""robocasa.preview_step_estimates: robot_action mode='preview' estimates the native control steps of every stage from
the data-fitted cost model of robot/backends/robocasa/step_costs.py, with the program totals and, with a declared native
step limit, the remaining native steps and a mark when the estimate exceeds them (never a refusal).

CPU only: the cost model itself, the real StageRunner preview over the point-mass executor of
test_robocasa_step_receipts (scratch kinematics of test_robocasa_stages), the real worker adapter on the fixture kitchen
and the real tool through the Harness. Switched off, every preview is the v1 preview.
"""
import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from auriga.core.config import Config, ConfigError
from auriga.core.storage.store import Store
from auriga.robot.backends.robocasa import motion as M
from auriga.robot.backends.robocasa import step_costs as C
from auriga.robot.backends.robocasa.stages import StageRunner
from auriga.runtime.harness import Harness
from auriga.runtime.tools.plugins import robocasa as plugin
from auriga.runtime.tools.plugins.robocasa import RoboCasaToolPort, make_robocasa_tools
from robocasa_fixture import InProcessRobot
from test_robocasa_backend import FixtureWorker, python310
from test_robocasa_stages import _PreviewKinematics
from test_robocasa_step_receipts import PointWorld, point_executor
from test_robocasa_worker import WorkerCase

ESTIMATE_KEYS = ("estimated_native_steps", "estimated_native_steps_range", "estimate_terms")


def without_estimates(value):
    return json.loads(json.dumps(value), object_hook=lambda row: {key: item for key, item in row.items()
                                                                  if key not in ESTIMATE_KEYS})


class CostModelTests(unittest.TestCase):
    def test_a_motion_is_fixed_plus_per_metre_plus_its_hold_with_the_residual_spread(self):
        fit = C.MOTIONS["free_cartesian"]
        term = C.motion("move", "free_cartesian", 0.5)
        expected = fit["fixed"] + fit["per_m"] * 0.5
        self.assertEqual(term["steps"], round(expected) + M.POST_MOTION_HOLD_STEPS)
        self.assertAlmostEqual(term["low"], expected + fit["p10"] + M.POST_MOTION_HOLD_STEPS)
        self.assertAlmostEqual(term["high"], expected + fit["p90"] + M.POST_MOTION_HOLD_STEPS)
        self.assertEqual((term["model"], term["distance_m"]), ("free_cartesian", 0.5))
        # A zero-length joint-path reorientation still costs its fixed part; no value is ever negative.
        self.assertEqual(C.motion("move", "free_joint", 0.0)["steps"], 45 + M.POST_MOTION_HOLD_STEPS)
        self.assertGreaterEqual(C.motion("lift", "lift", 0.0)["low"], M.POST_MOTION_HOLD_STEPS)
        self.assertEqual(C.motion("torso", "torso", 0.2)["height_change_m"], 0.2)

    def test_exact_parts_are_the_executors_own_counts(self):
        self.assertEqual(C.gripper_open(), dict(term="open", steps=M.GRIP_OPEN_STEPS, low=15, high=15))
        self.assertEqual(C.exact("base_calibration", M.BASE_CALIBRATION_STEPS)["steps"], 21)
        close = C.gripper_close("close", "grasp_close")
        self.assertEqual((close["steps"], close["low"], close["high"]), (13, 10, 18))
        self.assertGreaterEqual(C.gripper_close("close", "press_close")["low"], M.GRIP_MIN_CLOSE_STEPS)

    def test_a_base_drive_is_never_faster_than_its_profile(self):
        free = C.base_drive(False, 0.5, 0.0)
        fit = C.BASE_DRIVES["base_free"]
        self.assertEqual(free["steps"], round(fit["fixed"] + fit["per_m"] * 0.5) + M.BASE_HOLD_STEPS)
        carry = C.base_drive(True, 1.0, 0.0)          # the fit (89) is below 1 m at the carry profile's 0.2 m/s
        self.assertEqual(carry["steps"], 100 + M.BASE_HOLD_STEPS)
        self.assertEqual(carry["low"], 100 + M.BASE_HOLD_STEPS)
        turn = C.base_drive(True, 0.0, math.pi)
        self.assertGreaterEqual(turn["steps"], math.pi / M.BASE_CARRY["yaw_rate"] * M.CONTROL_HZ)

    def test_sweeps_are_priced_per_degree_and_a_ratchet_per_extra_chunk(self):
        arc = C.sweep("arc", "arc", -60)
        self.assertEqual((arc["steps"], arc["angle_deg"]), (204, 60.0))
        ratchet = C.sweep("twist", "twist", 120, chunks=2, chunk_deg=60)
        per_chunk = C.TWIST_RATCHET["fixed"] + C.TWIST_RATCHET["per_chunk_deg"] * 60
        self.assertEqual((ratchet["model"], ratchet["chunks"], ratchet["steps"]),
                         ("twist_ratchet", 2, round(1.5 * 120 + per_chunk)))

    def test_stage_and_program_totals_add_the_terms_and_their_ranges(self):
        terms = [C.gripper_open(), C.motion("pregrasp", "free_joint", 0.3), C.exact("rerecord_hold", 5)]
        stage = C.stage_estimate(terms)
        self.assertEqual(stage["estimated_native_steps"], sum(term["steps"] for term in terms))
        low, high = stage["estimated_native_steps_range"]
        self.assertTrue(low <= stage["estimated_native_steps"] <= high)
        self.assertEqual([term["term"] for term in stage["estimate_terms"]], ["open", "pregrasp", "rerecord_hold"])
        self.assertNotIn("low", json.dumps(stage["estimate_terms"]))
        total = C.program_estimate([stage, stage])
        self.assertEqual(total["estimated_native_steps"], 2 * stage["estimated_native_steps"])
        self.assertEqual(total["estimated_native_steps_range"], [2 * low, 2 * high])
        self.assertEqual(C.stage_estimate(None), dict(estimated_native_steps=None, estimate_terms=None))
        self.assertEqual(C.program_estimate([stage, C.stage_estimate(None)]), dict(estimated_native_steps=None))

    def test_the_contract_states_every_constant_with_its_spread_and_no_provenance(self):
        def number(value):
            return f"{value:+g}" if value < 0 else f"{value:g}"
        for switches in ((), (True, True)):
            text = C.contract_text(*switches)
            for table in (C.MOTIONS, C.BASE_DRIVES, C.SWEEPS, C.CLOSES, C.SIDE_ACTIONS, {"ratchet": C.TWIST_RATCHET},
                          {"backoff": C.BACKOFF}):
                for name, fit in table.items():
                    with self.subTest(constant=name, switches=switches):
                        for key in ("fixed", "per_m", "per_rad", "per_deg", "median"):
                            if key in fit:
                                self.assertIn(f"{fit[key]:g}", text)
                        self.assertIn(f"p10 {number(fit['p10'])}, p90 {number(fit['p90'])}", text)
                        # Provenance stays out of the model-visible text: what each term was fitted on.
                        self.assertNotIn(f"; {fit['fit']})", text)
            for name in (*C.MOTIONS, *C.BASE_DRIVES, *C.SWEEPS, *C.CLOSES, *C.SIDE_ACTIONS):
                self.assertIn(name + " ", text)
            self.assertIn(f"{C.TWIST_RATCHET['fixed']:g} + {C.TWIST_RATCHET['per_chunk_deg']:g} x chunk_deg", text)
            self.assertIn("estimates, never promises", text)
            self.assertIsNone(re.search(r"\bn \d", text))                  # no sample counts
            for word in (C.MODEL, "340", "receipts", "episode", "samples", "success", "terminal"):
                self.assertNotIn(word, text)


def preview_runner(estimates=True, base_map=None):
    world = PointWorld()
    ex = point_executor(world)
    ex.kin = _PreviewKinematics()
    ex.base_pose = lambda: (np.zeros(3), 0.0)
    ex.base_map = base_map
    runner = StageRunner(ex)
    runner.step_estimates = estimates
    return runner, world


PROGRAM = [
    {"kind": "move", "position_m": [1.1, 0.0, 1.0]},
    {"kind": "move_relative", "delta_m": [0.0, 0.2, 0.0]},
    {"kind": "grasp", "position_m": [1.0, 0.2, 0.9]},
    {"kind": "torso", "height_m": 0.3},
    {"kind": "base", "delta": {"forward": 0.5}},
    {"kind": "place", "position_m": [1.0, 0.0, 0.92]},
    {"kind": "base", "delta": {"yaw_rad": 0.5}},
    {"kind": "line", "direction": [0, 1, 0], "distance_m": 0.2},
    {"kind": "arc", "axis_point_m": [0.8, 0.0, 0.9], "axis_dir": [0, 0, 1], "angle_deg": 60},
    {"kind": "twist", "angle_deg": 30},
    {"kind": "press", "position_m": [1.0, 0.0, 1.0], "normal": [0, 0, 1]},
    {"kind": "gripper", "command": "open"},
    {"kind": "wait", "steps": 7},
]


class PreviewEstimateTests(unittest.TestCase):
    def test_every_stage_is_priced_from_its_planned_start(self):
        runner, world = preview_runner()
        out = runner.preview(PROGRAM)
        self.assertEqual(world.steps, 0)                                   # a preview never steps
        rows = out["stages"]
        self.assertEqual(out["estimated_native_steps"], sum(row["estimated_native_steps"] for row in rows))
        self.assertEqual(out["estimated_native_steps_range"],
                         [sum(row["estimated_native_steps_range"][0] for row in rows),
                          sum(row["estimated_native_steps_range"][1] for row in rows)])
        terms = {row["index"]: row["estimate_terms"] for row in rows}
        expected = {key: value for key, value in C.motion("move", "free_cartesian", 0.1).items()
                    if key not in ("low", "high")}
        self.assertEqual(terms[0], [expected])
        self.assertEqual(terms[1][0]["distance_m"], 0.2)                    # from where the previous move ends
        self.assertEqual([term["term"] for term in terms[2]],
                         ["open", "pregrasp", "approach", "close", "lift", "rerecord_hold"])
        self.assertEqual([term.get("model") for term in terms[2]][1:5],
                         ["free_cartesian", "approach", "grasp_close", "lift"])  # top-down from top-down: straight
        self.assertEqual(terms[3][0]["height_change_m"], 0.2)              # from the live torso height 0.1
        # Carrying the grasped object 0.5 m: the first base stage calibrates, checks the grasp and tucks.
        self.assertEqual([term["term"] for term in terms[4]], ["base_calibration", "carry_check", "tuck", "drive"])
        self.assertEqual((terms[4][-1]["model"], terms[4][-1]["distance_m"]), ("base_carry", 0.5))
        self.assertEqual([term["term"] for term in terms[5]], ["preplace", "lower", "release", "retreat"])
        self.assertEqual([term["term"] for term in terms[6]], ["tuck", "drive"])   # calibrated once; open: free
        self.assertEqual((terms[6][-1]["model"], terms[6][-1]["turn_rad"]), ("base_free", 0.5))
        self.assertEqual(terms[7], [{"term": "line", "model": "line", "distance_m": 0.2, "steps": 78}])
        self.assertEqual((terms[8][0]["angle_deg"], terms[9][0]["model"]), (60.0, "twist"))
        self.assertEqual([(term["term"], term.get("model")) for term in terms[10]][::2],
                         [("close", "press_close"), ("press", "press")])
        self.assertEqual(terms[11], [{"term": "open", "steps": M.GRIP_OPEN_STEPS}])
        self.assertEqual(terms[12], [{"term": "wait", "steps": 7}])
        for row in rows:
            low, high = row["estimated_native_steps_range"]
            self.assertTrue(low <= row["estimated_native_steps"] <= high, row)

    def test_a_reorientation_above_the_joint_path_threshold_is_priced_as_a_joint_path(self):
        runner, _ = preview_runner()
        rows = runner.preview([{"kind": "grasp", "position_m": [1.2, 0.0, 1.0], "approach": [1, 0, 0]},
                               {"kind": "move", "position_m": [1.3, 0.0, 1.0], "orientation": "top_down"}])["stages"]
        pregrasp = rows[0]["estimate_terms"][1]
        self.assertEqual((pregrasp["term"], pregrasp["model"]), ("pregrasp", "free_joint"))   # top-down to sideways
        self.assertEqual(rows[1]["estimate_terms"][0]["model"], "free_joint")                 # and back

    def test_switched_off_the_preview_is_the_v1_preview(self):
        on, _ = preview_runner()
        off, _ = preview_runner(estimates=False)
        a, b = on.preview(PROGRAM), off.preview(PROGRAM)
        self.assertNotIn("estimated_native_steps", json.dumps(b))
        self.assertEqual(without_estimates(a), b)

    def test_a_calibrated_base_and_a_preflight_add_nothing(self):
        runner, _ = preview_runner(base_map=dict(inverse=np.eye(2), direction=np.eye(2), yaw_sign=1.0))
        row, = runner.preview([{"kind": "base", "delta": {"forward": 0.2}}])["stages"]
        self.assertEqual([term["term"] for term in row["estimate_terms"]], ["drive"])
        # The execute preflight (a preview of the absolute arm targets) never estimates.
        check = runner.preflight([{"kind": "move", "position_m": [1.1, 0.0, 1.0], "orientation": "top_down"}])
        self.assertNotIn("estimated_native_steps", json.dumps(check))

    def test_a_ratcheting_twist_counts_its_chunks(self):
        runner, _ = preview_runner()
        rows = runner.preview([{"kind": "twist", "angle_deg": 120}, {"kind": "twist", "angle_deg": 55, "chunk_deg": 10},
                               {"kind": "twist", "angle_deg": 120, "chunk_deg": 0}])["stages"]
        self.assertEqual([(row["estimate_terms"][0]["model"], row["estimate_terms"][0].get("chunks")) for row in rows],
                         [("twist_ratchet", 2), ("twist_ratchet", 5), ("twist", None)])

    def test_an_unreachable_program_is_estimated_and_a_stage_without_a_model_is_null(self):
        runner, _ = preview_runner()
        runner.ex.kin.solve = lambda *a, **k: (np.zeros(7), 0.5, 0.0)
        out = runner.preview([{"kind": "move", "position_m": [1.4, 0.0, 1.0]}])
        self.assertEqual(out["status"], "unreachable")
        self.assertEqual(out["stages"][0]["estimate_terms"][0]["distance_m"], 0.4)
        self.assertEqual(runner._stage_estimate({"kind": "probe_articulation"}, "probe_articulation", np.zeros(3),
                                                np.eye(3), np.zeros(3), True),
                         dict(estimated_native_steps=None, estimate_terms=None))

    def test_exact_estimates_equal_the_steps_the_executor_spends(self):
        program = [{"kind": "gripper", "command": "open"}, {"kind": "wait", "steps": 4}]
        runner, world = preview_runner()
        estimate = runner.preview(program)["estimated_native_steps"]
        runner.step_counter, runner.ex.step_parts = (lambda: world.steps), {}
        result = runner.execute(program)
        self.assertEqual(estimate, sum(row["native_steps"] for row in result["stages"]))


class WorkerPreviewTests(WorkerCase):
    def test_the_worker_estimates_only_with_its_flag(self):
        stages = [{"kind": "wait", "steps": 5}, {"kind": "move_relative", "delta_m": [0.0, 0.0, 0.1]}]
        on = self.adapter(preview_step_estimates=True).query("preview_stages", {"stages": stages})
        off = self.adapter().query("preview_stages", {"stages": stages})
        self.assertEqual(on["stages"][0]["estimated_native_steps"], 5)
        self.assertEqual(on["estimated_native_steps"], 5 + on["stages"][1]["estimated_native_steps"])
        self.assertEqual(without_estimates(on), off)
        self.assertNotIn("estimated_native_steps", json.dumps(off))


class Python310PreviewTests(unittest.TestCase):
    """The estimating preview in the worker subprocess under the RoboCasa interpreter (Python 3.10)."""

    @classmethod
    def setUpClass(cls):
        cls.python, reason = python310()
        if reason:
            raise unittest.SkipTest(reason)

    def test_the_worker_subprocess_estimates_its_previews(self):
        fixture = FixtureWorker(self, python=self.python, robocasa=dict(preview_step_estimates=True))
        fixture.harness()
        self.assertEqual((fixture.command[0], fixture.command[-1]), (self.python, "--preview-step-estimates"))
        preview = fixture.backend.query("preview_stages", {"stages": [{"kind": "wait", "steps": 3},
                                                                      {"kind": "gripper", "command": "open"}]})
        self.assertEqual([row["estimated_native_steps"] for row in preview["stages"]], [3, M.GRIP_OPEN_STEPS])
        self.assertEqual(preview["estimated_native_steps"], 3 + M.GRIP_OPEN_STEPS)


def robocasa_config(root, **robocasa):
    return Config.from_dict({"backend": {"environment": "robocasa", "robot_model_id": "panda-omron", "root": str(root),
                                         "python": sys.executable},
                             "run": {"task": "OpenDrawer", "seed": 2},
                             "features": {"observation_profile": "rgb_proprio_v1", "completion_guidance": "none",
                                          "external_perception": False},
                             "robocasa": robocasa})


class ToolPreviewTests(unittest.TestCase):
    """The tool through the real Harness on the fixture kitchen with the official horizon (OpenDrawer: 750 steps)."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def harness(self, step_limit=True, **robocasa):
        config = robocasa_config(self.root, success_check="every_step", preview_step_estimates=True, **robocasa)
        robot = InProcessRobot(self.root / "robot", config)
        self.addCleanup(robot.close)
        store = Store(self.root / "run", dict(run_id="estimates", episode_id="ep", env_instance_id="env",
                                              env_generation=1))
        self.addCleanup(store.close)
        holder = {}
        specs = make_robocasa_tools(RoboCasaToolPort.bind(lambda: holder["harness"]), cameras=("agentview", "wrist"),
                                    step_limit=step_limit, step_estimates=True)
        harness = holder["harness"] = Harness(store, robot, observation_profile="rgb_proprio_v1", motion_review=False,
                                              config=config, tool_specs=specs)
        harness.thread_id = "thread"
        harness.start()
        return harness, robot

    def call(self, harness, arguments, call_id):
        response = harness.handle_tool(dict(threadId="thread", turnId="turn", callId=call_id, tool="robot_action",
                                            arguments=arguments))
        return json.loads(response["contentItems"][0]["text"])

    def test_a_program_over_the_remaining_steps_is_marked_never_refused(self):
        harness, robot = self.harness(horizon="official")
        small = self.call(harness, {"mode": "preview", "stages": [{"kind": "wait", "steps": 50}]}, "small")
        self.assertEqual((small["estimated_native_steps"], small["native_steps_remaining"],
                          small["estimate_exceeds_remaining"]), (50, 750, False))
        big = [{"kind": "wait", "steps": 100}] * 8
        marked = self.call(harness, {"mode": "preview", "stages": big}, "big")
        self.assertEqual((marked["estimated_native_steps"], marked["estimate_exceeds_remaining"]), (800, True))
        self.assertEqual(robot.adapter.native_steps, 0)                   # previews never step
        plan = dict(thread_id="thread", turn_id="turn", tool_call_id="plan")
        self.assertTrue(harness.invoke("task_plan", {"operation": "submit", "plan": "wait", "ledger": []}, plan,
                                       role="actor").success)
        executed = self.call(harness, {"stages": big}, "run")             # the mark refuses nothing
        self.assertEqual((executed["status"], executed["executed_native_steps"], executed["native_steps_remaining"]),
                         ("stopped", 750, 0))

    def test_without_a_declared_limit_the_preview_has_no_budget_fields(self):
        harness, _ = self.harness(step_limit=False)
        preview = self.call(harness, {"mode": "preview", "stages": [{"kind": "wait", "steps": 5}]}, "p")
        self.assertEqual(preview["estimated_native_steps"], 5)
        self.assertNotIn("native_steps_remaining", preview)
        self.assertNotIn("estimate_exceeds_remaining", preview)

    def test_the_budget_fields_follow_the_public_budget(self):
        self.assertEqual(plugin.estimate_budget(120, dict(native_steps_remaining=100)),
                         dict(native_steps_remaining=100, estimate_exceeds_remaining=True))
        self.assertEqual(plugin.estimate_budget(100, dict(native_steps_remaining=100)),
                         dict(native_steps_remaining=100, estimate_exceeds_remaining=False))
        for budget in ({}, None, dict(native_steps_remaining=None), dict(native_steps_remaining=True)):
            self.assertEqual(plugin.estimate_budget(50, budget),
                             dict(native_steps_remaining=None, estimate_exceeds_remaining=None))
        self.assertIsNone(plugin.estimate_budget(None, dict(native_steps_remaining=9))["estimate_exceeds_remaining"])


class ContractTests(unittest.TestCase):
    def description(self, **options):
        return make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=("agentview", "wrist"),
                                   **options)[0].definition["description"]

    def test_the_contract_documents_the_estimates_only_when_the_switch_is_on(self):
        off, on, limited = self.description(), self.description(step_estimates=True), self.description(
            step_estimates=True, step_limit=True)
        self.assertNotIn("estimated_native_steps", off)
        self.assertEqual(on.replace(plugin.step_estimates_text(), ""), off)
        self.assertIn(C.contract_text(), on)
        self.assertNotIn("estimate_exceeds_remaining", on)
        self.assertIn("estimate_exceeds_remaining (true when estimated_native_steps is above native_steps_remaining",
                      limited)
        with self.assertRaisesRegex(ValueError, "robocasa_preview_step_estimates_require_the_current_tool_contract"):
            make_robocasa_tools(RoboCasaToolPort(None, None, None), legacy_text=True, step_estimates=True)

    def test_the_switch_reaches_the_worker_only_when_on_and_refuses_the_v1_texts(self):
        from auriga.robot.backends.robocasa.backend import RobotBackend
        def command(**robocasa):
            config = Config.from_dict({"backend": {"environment": "robocasa", "robot_model_id": "panda-omron"},
                                       "features": {"observation_profile": "rgb_proprio_v1"}, "robocasa": robocasa})
            return RobotBackend(config=config, run_dir="/tmp/unused-robocasa-worker", gpu_id=None).command()
        self.assertNotIn("--preview-step-estimates", command())
        self.assertEqual(command(preview_step_estimates=True)[-1], "--preview-step-estimates")
        with self.assertRaisesRegex(ConfigError, "robocasa_preview_step_estimates_require_current_tool_contracts"):
            Config.from_dict({"backend": {"environment": "robocasa", "robot_model_id": "panda-omron"},
                              "robocasa": dict(preview_step_estimates=True, legacy_observation_contract=True,
                                               legacy_navview_camera=True, legacy_world_maps=True)})


if __name__ == "__main__":
    unittest.main()
