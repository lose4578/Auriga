"""robocasa.speed_control and robocasa.step_economy from the configuration to the worker and the tool contract.

Both default off, so the parity and Phase-1 compliant conditions keep their behaviour (their goldens are checked by
test_robocasa_identity_render, test_robocasa_workbench and test_robocasa_clearance); they need the current tool
contract, are free under the compliance profile, and an older frozen checkout runs them only off. The host passes each
to the worker as a flag only when it is on; the worker sets it on the executor, refuses the speed fields without
--speed-control and reports final_hold_steps with --step-economy. The robot_action contract publishes the speed fields
and states the step savings only with their switches; without speed control its schema refuses an actor's speed field
before the tool runs. CPU only (the fixture kitchen of tests/robocasa_fixture.py).
"""
import json
from pathlib import Path
import tempfile
import threading
import unittest

from auriga.core.config import ROBOCASA_COMPLIANT_SETTINGS, Config, ConfigError, robocasa_compliance_violations
from auriga.robot.backends.robocasa import motion as M
from auriga.robot.backends.robocasa import stages as S
from auriga.robot.backends.robocasa import worker
from auriga.robot.backends.robocasa.stages import speed_settings
from test_config import COMPLIANT_V2, ROBOCASA_BACKEND, robocasa_file, with_setting
from test_robocasa_worker import WorkerCase

ROOT = Path(__file__).resolve().parents[1]
# The two motion switches; the queue omits them at their defaults with the other settings added after the parity
# condition (ROBOCASA_COMPLIANT_SETTINGS).
ROBOCASA_MOTION_SETTINGS = ('speed_control', 'step_economy')


def program(stages):
    return dict(type="BackendPrimitiveAction", primitive="robot_stages", args=dict(stages=stages), timeout_s=60)


class MotionSwitchConfigTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_defaults_are_off_and_stay_out_of_snapshots(self):
        self.assertTrue(set(ROBOCASA_MOTION_SETTINGS) <= set(ROBOCASA_COMPLIANT_SETTINGS))
        settings = Config.from_dict({'backend': ROBOCASA_BACKEND}).robocasa
        self.assertEqual((settings.speed_control, settings.step_economy), (False, False))
        self.assertNotIn('robocasa', Config.from_dict({'backend': ROBOCASA_BACKEND}).to_dict())
        for name in ('robocasa-v1-parity.json', 'robocasa.json'):
            config = robocasa_file(name, self.root)
            with self.subTest(condition=name):
                self.assertEqual((config.robocasa.speed_control, config.robocasa.step_economy), (False, False))
        for name in ROBOCASA_MOTION_SETTINGS:
            with self.subTest(name=name), self.assertRaisesRegex(ConfigError, 'invalid_config_type:RoboCasaConfig.' + name):
                Config.from_dict({'backend': ROBOCASA_BACKEND, 'robocasa': {name: 'yes'}})

    def test_the_switches_need_the_current_tool_contract_and_are_free_under_the_profile(self):
        parity = robocasa_file('robocasa-v1-parity.json', self.root).to_dict()
        for name in ROBOCASA_MOTION_SETTINGS:
            with self.subTest(name=name), self.assertRaisesRegex(
                    ConfigError, 'robocasa_motion_switches_require_legacy_observation_contract_off'):
                Config.from_dict(with_setting(parity, 'robocasa.' + name, True))
        for switches in ({'speed_control': True}, {'step_economy': True}, {'speed_control': True, 'step_economy': True}):
            with self.subTest(switches=switches):
                document = json.loads(json.dumps(COMPLIANT_V2))
                document['robocasa'].update(switches)
                self.assertEqual(robocasa_compliance_violations(Config.from_dict(document)), [])
        Config.from_dict({'backend': ROBOCASA_BACKEND, 'robocasa': {'speed_control': True, 'step_economy': True}})

    def test_frozen_checkouts_without_the_switches_run_them_only_off(self):
        from auriga.apps.evaluation import queue
        current = queue.runtime_config_schema(ROOT)
        older = {name: set(fields) for name, fields in current.items()}
        older['RoboCasaConfig'] -= set(ROBOCASA_MOTION_SETTINGS)
        compliant = robocasa_file('robocasa.json', self.root).to_dict()
        omissions = []
        projected = queue.project_config_for_runtimes(compliant, [older], omissions)
        self.assertFalse(set(ROBOCASA_MOTION_SETTINGS) & set(projected['robocasa']))
        self.assertEqual(sorted(item['key'] for item in omissions),
                         sorted('robocasa.' + name for name in ROBOCASA_MOTION_SETTINGS))
        for name in ROBOCASA_MOTION_SETTINGS:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError,
                                                                 'unified_config_incompatible:robocasa.' + name):
                queue.project_config_for_runtimes(with_setting(compliant, 'robocasa.' + name, True), [older])


class BackendCommandLineTests(unittest.TestCase):
    def test_each_switch_is_a_flag_only_when_on(self):
        from auriga.robot.backends.factory import create_backend
        from test_robocasa_backend import robocasa_config
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def command(**robocasa):
                return create_backend(config=robocasa_config(root, robocasa=robocasa or None), run_dir=root / "w").command()
            off = command()
            self.assertFalse({"--speed-control", "--step-economy"} & set(off))
            self.assertEqual(command(speed_control=True), off + ["--speed-control"])
            self.assertEqual(command(step_economy=True), off + ["--step-economy"])
            self.assertEqual(command(speed_control=True, step_economy=True), off + ["--speed-control", "--step-economy"])
            parsed = worker.parse_args(command(speed_control=True, step_economy=True)[off.index("-m") + 2:])
            self.assertEqual((parsed.speed_control, parsed.step_economy), (True, True))


class WorkerSwitchTests(WorkerCase):
    def run_program(self, adapter, stages):
        return adapter.execute(program(stages), lambda value: None, threading.Event())

    def test_the_command_line_switches_reach_the_executor(self):
        base = ["--task", "OpenDrawer", "--seed", "2", "--run-dir", str(self.root)]
        defaults = worker.parse_args(base)
        self.assertEqual((defaults.speed_control, defaults.step_economy), (False, False))
        self.assertTrue(worker.parse_args(base + ["--speed-control"]).speed_control)
        self.assertTrue(worker.parse_args(base + ["--step-economy"]).step_economy)
        plain = self.adapter().motion
        self.assertFalse(getattr(plain, "speed_control", False) or getattr(plain, "step_economy", False))
        both = self.adapter(speed_control=True, step_economy=True).motion
        self.assertTrue(both.speed_control and both.step_economy)

    def test_without_speed_control_the_fields_fail_the_program_before_motion(self):
        stages = [{"kind": "move_relative", "delta_m": [0, 0, 0.05], "speed_preset": "fast"}]
        receipt = self.run_program(self.adapter(), stages)
        self.assertEqual((receipt["status"], receipt["reason"], receipt["executed_native_steps"]),
                         ("failed", "invalid_stage_program:speed_control_not_enabled", 0))
        receipt = self.run_program(self.adapter(speed_control=True), stages)
        self.assertEqual(receipt["status"], "completed")
        self.assertEqual(receipt["primitive_result"]["stages"][0]["effective_speed"],
                         json.loads(json.dumps(speed_settings(stages[0]))))
        receipt = self.run_program(self.adapter(speed_control=True), [dict(stages[0], speed_scale=1.25)])
        self.assertEqual(receipt["reason"], "invalid_stage_program:invalid_stage_field:stage_0.speed_preset (give "
                                            "speed_preset or speed_scale, not both)")

    def test_step_economy_reports_the_final_hold_in_the_receipt(self):
        stages = [{"kind": "wait", "steps": 2}]
        receipt = self.run_program(self.adapter(step_economy=True), stages)
        self.assertEqual((receipt["status"], receipt["executed_native_steps"]), ("completed", 2))
        self.assertEqual(receipt["primitive_result"]["final_hold_steps"], 0)
        self.assertNotIn("final_hold_steps", self.run_program(self.adapter(), stages)["primitive_result"])


class ContractTests(unittest.TestCase):
    """The current robot_action contract with and without the motion switches (the v1 texts refuse them)."""

    @staticmethod
    def definition(**switches):
        from auriga.runtime.tools.plugins.robocasa import RoboCasaToolPort, make_robocasa_tools
        return make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=("agentview", "wrist"),
                                   **switches)[-1].definition

    @staticmethod
    def fields(definition):
        return definition["inputSchema"]["properties"]["stages"]["items"]["properties"]

    def test_the_tool_version_marks_the_extended_contract(self):
        from auriga.runtime.tools.plugins.robocasa import RoboCasaToolPort, make_robocasa_tools
        def version(**switches):
            return make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=("agentview", "wrist"),
                                       **switches)[-1].api_version
        self.assertEqual((version(), version(speed_control=True), version(step_economy=True)), ("2.0", "2.1", "2.1"))
        # Every other Phase-2 extension of the current contract marks it too: per-stage step receipts, the remaining
        # native steps of a declared limit and the preview's step estimates.
        for switch in ("stage_steps", "step_limit", "step_estimates"):
            with self.subTest(switch=switch):
                self.assertEqual(version(**{switch: True}), "2.1")

    def test_off_the_contract_is_the_one_without_the_switches(self):
        plain = self.definition()
        self.assertEqual(json.dumps(plain), json.dumps(self.definition(speed_control=False, step_economy=False)))
        for absent in ("speed_preset", "speed_scale", "effective_speed", "final_hold_steps", "open_end",
                       "base_command_map", "closed_empty", "constant_contradicted"):
            self.assertNotIn(absent, json.dumps(plain))

    def test_speed_control_publishes_the_fields_with_their_mapping(self):
        definition = self.definition(speed_control=True)
        fields = self.fields(definition)
        self.assertEqual(fields["speed_preset"]["enum"], list(S.SPEED_PRESETS))
        self.assertEqual((fields["speed_scale"]["minimum"], fields["speed_scale"]["maximum"]), S.SPEED_SCALE_RANGE)
        text = fields["speed_scale"]["description"]
        for phrase in ("slow (speed_scale 0.8)", "normal (speed_scale 1)", "fast (speed_scale 1.25)",
                       "faster (speed_scale 1.5)", "move stall window 17", "never both", "effective_speed",
                       "1 hold step,", "2 hold steps"):
            self.assertIn(phrase, text)
        self.assertIn("effective_speed", definition["description"])
        self.assertEqual(set(fields) - set(self.fields(self.definition())), set(S.SPEED_FIELDS))
        # The step caps a speed does not scale and the reason a motion ends with at its cap.
        cap = M.ARM_MAX_STEPS
        for phrase in (f"every macro sub-step {cap['move']}, each arc/twist waypoint {cap['sweep']}, the place probe "
                       f"{cap['probe']}, a backoff {cap['backoff']}", f"lift {cap['carry_lift']}",
                       f"pull-in {cap['tuck']}", "ends with reason step_limit"):
            self.assertIn(phrase, text)
        # The tolerance and stall-guard defaults say they hold at speed_scale 1; without the switch they never do.
        plain = self.fields(self.definition())
        for name, nested in (("tolerance", None), ("stall_guard", "window_steps")):
            with self.subTest(field=name):
                on, off = fields[name], plain[name]
                if nested:
                    on, off = on["properties"][nested], off["properties"][nested]
                self.assertIn("at speed_scale 1, normal; the stage's effective_speed gives the value used",
                              on["description"])
                self.assertNotIn("speed_scale", off["description"])
        from auriga.runtime.tools.plugins.robocasa import RoboCasaToolPort, make_robocasa_tools
        for switches in ({"speed_control": True}, {"step_economy": True}):
            with self.subTest(switches=switches), self.assertRaisesRegex(
                    ValueError, "robocasa_motion_switches_require_the_current_tool_contract"):
                make_robocasa_tools(RoboCasaToolPort(None, None, None), legacy_text=True, **switches)

    def test_step_economy_states_each_saving(self):
        plain, economy = self.definition(), self.definition(step_economy=True)
        for present in ("final_hold_steps", "open_end", "base_command_map", "closed_empty", "constant_contradicted",
                        "base_command_map_check", "base_command_map 'calibrated'"):
            self.assertIn(present, json.dumps(economy))
        self.assertIn(f"more than {M.BASE_MAP_CONTRADICTION_M:g} m farther from its goal than it started",
                      economy["description"])
        self.assertIn(f"more than {M.BASE_MAP_CONTRADICTION_RAD:g} rad against the commanded turn",
                      economy["description"])
        fields = self.fields(economy)
        self.assertIn(f"at least {M.GRIP_OPEN_SKIP_MIN_M:g} m", fields["command"]["description"])
        self.assertIn("while the jaws hold something", fields["tuck"]["description"])
        self.assertEqual(self.fields(plain).keys(), fields.keys())          # no new field, only texts

    def test_without_the_switch_the_tool_schema_refuses_a_speed_field_before_the_handler(self):
        # The current contract without robocasa.speed_control has no speed fields (additionalProperties false), so the
        # registry's JSON schema refuses the actor's call; the worker's speed_control_not_enabled refusal is for a
        # program that reaches it another way (WorkerSwitchTests).
        from auriga.core.tool_errors import ToolInputError
        from test_robocasa_tools import RoboCasaToolHarness
        case = RoboCasaToolHarness()
        case.setUp()
        self.addCleanup(case.doCleanups)
        harness, robot, _ = case.harness(robocasa={})
        for field, value in (("speed_preset", "fast"), ("speed_scale", 1.25)):
            with self.subTest(field=field):
                with self.assertRaises(ToolInputError) as raised:
                    case.call(harness, "robot_action", {"stages": [{"kind": "move_relative", "delta_m": [0, 0, 0.05],
                                                                    field: value}]}, call_id=field)
                self.assertEqual((raised.exception.code, raised.exception.field_path),
                                 ("invalid_tool_arguments", f"/stages/0/{field}"))
        self.assertEqual(robot.executions, [])

    def test_the_handler_refuses_both_speed_fields_before_the_worker(self):
        from test_robocasa_tools import RoboCasaToolHarness
        case = RoboCasaToolHarness()
        case.setUp()
        self.addCleanup(case.doCleanups)
        harness, robot, _ = case.harness(robocasa=dict(speed_control=True), speed_control=True)
        reply = case.call(harness, "robot_action", {"stages": [{"kind": "move_relative", "delta_m": [0, 0, 0.05],
                                                                "speed_preset": "fast", "speed_scale": 1.25}]})
        self.assertIn("not both", json.dumps(reply))
        self.assertEqual(robot.executions, [])


if __name__ == "__main__":
    unittest.main()
