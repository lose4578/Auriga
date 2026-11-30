"""robocoliseum.stage_budget: formal check cadence, launcher-extracted StepOut limits, switch-off identity."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

from auriga.apps.robocoliseum.protocol import PACKAGE
from auriga.apps.robocoliseum.runner import policy_command
from auriga.apps.robocoliseum.stage_limits import extract_stage_step_limits, read_official_step_limits
from auriga.core.config import Config, ConfigError
from auriga.core.storage.store import Store
from auriga.robot.backends.robocoliseum import RobotBackend
from auriga.robot.backends.robocoliseum.protocol import Bridge
from auriga.robot.backends.robocoliseum.stage_budget import instructions, parse_limits, snapshot
from auriga.runtime.harness import Harness
from auriga.runtime.stage_budget_harness import StageBudgetHarness, harness_class
import test_robocoliseum_evaluation as fixtures
from test_robocoliseum_backend import Kinematics
from test_robocoliseum_protocol import command, request

PICK = {"Acts": [{"ActionList": [
    {"ActionSetWaitAny": [{"Follow": "obj_a|[0.1,0.2,0.1]|left_gripper"}, {"StepOut": 200}]},
    {"ActionSetWaitAny": [{"PickUpOnGripper": "obj_a|left_gripper"}, {"StepOut": 200}]}]}],
    "Init": [], "Objects": [], "Problem": "pick"}
ROUND = {"ActionSetWaitAny": [{"StepOut": 1500}, {"ActionList": [
    {"PickUpOnGripper": "c1,c2|right_gripper"},
    {"ActionSetWaitAll": [{"Inside": "{@placeholder_str1}|scanner|1.0"}, {"Upright": "{@placeholder_str1}|15.0"}]}]}]}
NESTED = {"Acts": [{"ActionSetWaitAny": [{"StepOut": 6000}, {"ActionList": [ROUND, ROUND]}]}], "Problem": "nested"}
SPATIAL = {"Acts": [{"ActionList": [{"ActionSetWaitAny": [
    {"MixedRules": {"check_interval": 1, "mode": "and", "rules": [{"name": "RelativePosition", "params": "a|b|rightof"}]}},
    {"Onfloor": "a|0"}, {"StepOut": 1200}]}]}], "Problem": "spatial"}


class SnapshotTests(unittest.TestCase):
    def test_off_is_absent_and_cadence_steps_follow_used_steps(self):
        self.assertIsNone(snapshot("off", [200], 10))
        self.assertEqual(instructions("off"), "")
        for used, last, nxt in ((0, None, 30), (29, None, 30), (30, 30, 60), (59, 30, 60), (61, 60, 90)):
            with self.subTest(used=used):
                self.assertEqual(snapshot("checks", None, used),
                                 dict(check_period_steps=30, last_check_step=last, next_check_step=nxt))

    def test_unknown_used_steps_stay_null(self):
        for used in (None, -1, True, 3.0):
            block = snapshot("official_step_limits", [200, 200], used)
            self.assertIsNone(block["last_check_step"])
            self.assertIsNone(block["next_check_step"])
            self.assertEqual(block["stage_step_limits"], [200, 200])

    def test_official_mode_reports_missing_limits_instead_of_guessing(self):
        block = snapshot("official_step_limits", None, 0)
        self.assertIsNone(block["stage_step_limits"])
        self.assertEqual(block["stage_step_limits_unavailable_reason"], "not_supplied_by_runner")
        self.assertNotIn("stage_step_limits", snapshot("checks", [200], 0))

    def test_limits_parse_only_canonical_positive_nesting(self):
        self.assertEqual(parse_limits('[200,200]'), [200, 200])
        self.assertEqual(parse_limits('[{"limit_steps":6000,"stages":[1500]}]'), [{"limit_steps": 6000, "stages": [1500]}])
        self.assertIsNone(parse_limits(None))
        for bad in ("[]", "[0]", "[200, 200]", '[{"limit_steps":1,"stages":[]}]', '[{"stages":[1],"limit_steps":1,"x":1}]',
                    "[1.5]", "[true]", "{}", "not json"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_limits(bad)

    def test_instructions_describe_every_model_visible_field(self):
        text = instructions("official_step_limits")
        for field in ("native_steps_used", "check_period_steps", "last_check_step", "next_check_step",
                      "stage_step_limits", "limit_steps", "stages", "stage_step_limits_unavailable_reason"):
            self.assertIn(field, text)
        self.assertNotIn("stage_step_limits", instructions("checks"))

    def test_config_switches_default_off_and_validate_choice(self):
        rc = Config().robocoliseum
        self.assertEqual((rc.stage_budget, rc.stage_step_limits, rc.evaluator_semantics_notes), ("off", None, False))
        with self.assertRaises(ConfigError):
            Config.from_dict({"robocoliseum": {"stage_budget": "on"}})


class ExtractionTests(unittest.TestCase):
    def test_flat_nested_and_exit_checker_trees(self):
        self.assertEqual(extract_stage_step_limits(PICK), [200, 200])
        self.assertEqual(extract_stage_step_limits(NESTED), [{"limit_steps": 6000, "stages": [1500, 1500]}])
        self.assertEqual(extract_stage_step_limits(SPATIAL), [1200])

    def test_genie36_dispatch_budget_checker_keeps_the_stepout_tree(self):
        budget = {"PolicyDispatchBudget": {"steps": [{"checker": "Follow", "points": 10},
                                                    {"checker": "PickUpOnGripper", "points": 40}]}}
        self.assertEqual(extract_stage_step_limits({**PICK, "ScoreCheckers": [budget]}), [200, 200])
        for checkers in ([budget, {"VLM": {}}], [{"VLM": {}}], {"PolicyDispatchBudget": {}}):
            with self.subTest(checkers=checkers), self.assertRaises(ValueError):
                extract_stage_step_limits({**PICK, "ScoreCheckers": checkers})

    def test_only_numbers_leave_the_problem(self):
        text = json.dumps(extract_stage_step_limits(NESTED))
        for secret in ("Inside", "Upright", "scanner", "c1", "right_gripper", "15.0"):
            self.assertNotIn(secret, text)

    def test_unsupported_shapes_fail_closed(self):
        two = deepcopy(PICK)
        two["Acts"][0]["ActionList"][0]["ActionSetWaitAny"].append({"StepOut": 100})
        wait_all = {"Acts": [{"ActionSetWaitAll": [{"Inside": "a|b|1"}, {"StepOut": 100}]}]}
        bare = {"Acts": [{"StepOut": 100}]}
        for problem in ({**PICK, "ScoringByRobot": {}}, {**PICK, "ScoreCheckers": []}, two, wait_all, bare,
                        {"Acts": [{"ActionList": [{"Follow": "a|[0.1,0.1,0.1]|left"}]}]}, {"Acts": []}, {}):
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                extract_stage_step_limits(problem)

    def test_parallel_alternative_and_unknown_budget_shapes_fail_closed(self):
        stage = lambda limit: {"ActionSetWaitAny": [{"Follow": "a|[0.1,0.1,0.1]|left"}, {"StepOut": limit}]}
        parallel = {"Acts": [{"ActionSetWaitAll": [stage(100), stage(200)]}]}
        alternatives = {"Acts": [{"ActionSetWaitAny": [stage(100), stage(300)]}]}
        enclosed_alternatives = {"Acts": [{"ActionSetWaitAny": [{"StepOut": 900}, stage(100), stage(300)]}]}
        wait_some = {"Acts": [{"ActionList": [stage(200), {"ActionSetWaitSome_1": [stage(900), {"Upright": "a|15"}]}]}]}
        for problem in (parallel, alternatives, enclosed_alternatives, wait_some):
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                extract_stage_step_limits(problem)
        # One budgeted child beside unbudgeted goals is still a single stage.
        single = {"Acts": [{"ActionSetWaitAll": [stage(100), {"Upright": "a|15"}]}]}
        self.assertEqual(extract_stage_step_limits(single), [100])

    def test_reads_selected_problem_by_instruction_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / PACKAGE / "benchmark/config/llm_task/pick_block_color/0"
            folder.mkdir(parents=True)
            (folder / "instructions.json").write_text(json.dumps({"instructions": [{"instruction": "a"}, {"instruction": "b"}]}))
            other = deepcopy(PICK)
            other["Acts"][0]["ActionList"][1]["ActionSetWaitAny"][1]["StepOut"] = 300
            (folder / "problems.json").write_text(json.dumps({"problem1": PICK, "problem2": other}))
            case = dict(native={"root": str(root)}, sub_task_name="pick_block_color", layout_id=0, instruction_index=1)
            limits, source = read_official_step_limits(case)
            self.assertEqual(limits, "[200,300]")
            self.assertEqual(source["problem"], "problem2")
            self.assertEqual(source["sha256"], hashlib.sha256((folder / "problems.json").read_bytes()).hexdigest())
            case["instruction_index"] = 2  # Genie selects problem{k % len(instructions) + 1}.
            self.assertEqual(read_official_step_limits(case)[0], "[200,200]")


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.case = fixtures.make_case(self.root)
        self.case["condition"] = "auriga"
        self.run = self.root / "run"
        self.run.mkdir()
        control = self.root / "control.json"
        control.write_text('{"version":1}')
        sdk = self.root / "sdk"
        sdk.mkdir()
        (sdk / "g2_solver.yaml").write_text("solver: original\n")
        (sdk / "G2_NO_GRIPPER.urdf").write_text("<robot/>\n")
        self.case["deployment_files"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (control, sdk / "g2_solver.yaml", sdk / "G2_NO_GRIPPER.urdf")}
        self.base = {"robocoliseum": {"control_binding": str(control), "ik_sdk": str(sdk)}}
        self.case["policy"]["command"] = [sys.executable, "-m", "auriga.apps.gateway", "--config", "{config_file}"]

    def launch(self, robocoliseum):
        template = self.root / "auriga-config.json"
        data = deepcopy(self.base)
        data["robocoliseum"].update(robocoliseum)
        template.write_text(json.dumps(data))
        self.case["policy"].update(config=str(template), config_snapshot=json.loads(template.read_text()),
            config_sha256=hashlib.sha256(template.read_bytes()).hexdigest())
        _, metadata = policy_command(self.case, self.run, {})
        return json.loads((self.run / "policy-config.json").read_text()), metadata

    def test_off_never_opens_task_files_and_keeps_launch_metadata(self):
        config, metadata = self.launch({})  # No problems.json exists in this fixture.
        self.assertIsNone(config["robocoliseum"]["stage_step_limits"])
        self.assertNotIn("stage_step_limits_source", metadata)
        config, _ = self.launch({"stage_budget": "checks"})
        self.assertIsNone(config["robocoliseum"]["stage_step_limits"])

    def test_official_mode_writes_limits_and_provenance_or_fails_launch(self):
        with self.assertRaises(FileNotFoundError):
            self.launch({"stage_budget": "official_step_limits"})
        folder = Path(self.case["native"]["root"]) / PACKAGE / "benchmark/config/llm_task/pick_block_color/0"
        folder.mkdir(parents=True)
        (folder / "instructions.json").write_text(json.dumps({"instructions": [{"instruction": "x"}]}))
        (folder / "problems.json").write_text(json.dumps({"problem1": PICK}))
        config, metadata = self.launch({"stage_budget": "official_step_limits"})
        self.assertEqual(config["robocoliseum"]["stage_step_limits"], "[200,200]")
        self.assertEqual(metadata["stage_step_limits_source"]["problem"], "problem1")

    def test_official_mode_refuses_limits_preset_in_template(self):
        # A template value would be shown as "official" for every case without being read from the case.
        folder = Path(self.case["native"]["root"]) / PACKAGE / "benchmark/config/llm_task/pick_block_color/0"
        folder.mkdir(parents=True)
        (folder / "instructions.json").write_text(json.dumps({"instructions": [{"instruction": "x"}]}))
        (folder / "problems.json").write_text(json.dumps({"problem1": PICK}))
        with self.assertRaisesRegex(ValueError, "stage_step_limits_preset_in_template"):
            self.launch({"stage_budget": "official_step_limits", "stage_step_limits": "[900]"})
        self.assertFalse((self.run / "policy-config.json").exists())


class HarnessTests(unittest.TestCase):
    def harness(self, robocoliseum):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
            'features': {'observation_profile': 'rgbd_proprio_calibrated_v1', 'external_perception': False,
                         'object_table': False, 'scene3d': False, 'completion_guidance': 'none', 'default_task_notes': False},
            'robocoliseum': robocoliseum})
        bridge = Bridge(); bridge.connect(); bridge.receive(request())
        backend = RobotBackend(config=config, run_dir=Path(directory.name)/'robot', bridge=bridge, kinematics=Kinematics())
        store = Store(Path(directory.name)/'store', dict(run_id='r', episode_id='ep', env_instance_id='env', env_generation=1))
        self.addCleanup(store.close); self.addCleanup(backend.close)
        kind, extra = harness_class(config)
        harness = kind(store, backend, config=config, **extra)
        backend.on_episode_end = harness._native_progress
        harness.start()
        return harness

    def execute(self, harness, rows=1, lose_ack=False):
        args = dict(mode='preview', observation_id=harness.latest['observation_id'], command=command(rows))
        plan = harness.invoke('robot_action', args, {'tool_call_id': 'preview'}, role='actor').data
        pool = ThreadPoolExecutor()
        try:
            future = pool.submit(harness.invoke, 'robot_action', dict(mode='execute', plan_id=plan['plan_id']),
                                 {'tool_call_id': 'execute'}, role='actor')
            for _ in range(rows):
                harness.robot.bridge.next_command()
                harness.robot.bridge.mark_sent()
                if lose_ack:
                    harness.robot.bridge.disconnect()
                    break
                harness.robot.bridge.receive(request())
            return future.result(timeout=5).data['receipt']
        finally:
            harness.robot.close(); pool.shutdown(wait=True)

    def test_off_uses_the_unchanged_base_harness(self):
        harness = self.harness({})
        self.assertIs(type(harness), Harness)
        self.assertNotIn('stage_budget', harness.action_budget())
        self.assertNotIn('stage_budget', self.execute(harness)['action_budget'])

    def test_on_adds_block_to_receipts_and_observations(self):
        harness = self.harness({'stage_budget': 'official_step_limits', 'stage_step_limits': '[200,200]'})
        self.assertIsInstance(harness, StageBudgetHarness)
        # Before the first confirmed row the harness reports native_steps_used as unknown (null).
        self.assertIsNone(harness.latest['action_budget']['native_steps_used'])
        self.assertIsNone(harness.latest['action_budget']['stage_budget']['next_check_step'])
        self.assertEqual(harness.latest['action_budget']['stage_budget']['stage_step_limits'], [200, 200])
        receipt = self.execute(harness, rows=2)
        self.assertEqual(receipt['status'], 'completed')
        block = receipt['action_budget']['stage_budget']
        self.assertEqual(receipt['action_budget']['native_steps_used'], 2)
        self.assertEqual(block, dict(check_period_steps=30, last_check_step=None, next_check_step=30,
                                     stage_step_limits=[200, 200]))
        self.assertEqual(harness.latest['action_budget']['stage_budget'], block)

    def test_lost_ack_makes_check_steps_unknown(self):
        harness = self.harness({'stage_budget': 'checks'})
        receipt = self.execute(harness, lose_ack=True)
        self.assertEqual(receipt['status'], 'unknown')
        block = receipt['action_budget']['stage_budget']
        self.assertIsNone(block['last_check_step'])
        self.assertIsNone(block['next_check_step'])

    def test_malformed_limits_refuse_construction(self):
        with self.assertRaises(ValueError):
            self.harness({'stage_budget': 'official_step_limits', 'stage_step_limits': '[200, 200]'})


if __name__ == "__main__":
    unittest.main()
