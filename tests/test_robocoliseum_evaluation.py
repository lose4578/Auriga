"""CPU-only regressions: official case binding and score/termination semantics."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from auriga.apps.robocoliseum.evaluation import read_evaluation, summarize
from auriga.apps.robocoliseum.native import install_selector, write_json
from auriga.apps.robocoliseum.protocol import CONDITIONS, identity, validate_case


def make_case(root):
    return {"version": 1, "case_id": "case-one", "condition": "agent2act",
        "task": "g2op_if_pick_block_color", "track": "instruction", "task_name": "table_task_1_g2_op",
        "evaluation_task_name": "table_task_1", "sub_task_name": "pick_block_color",
        "layout_id": 0, "instruction_index": 0, "task_file_index": 0, "seed": 1,
        "instruction": "Right arm picks up red block on the table", "cwd": str(root / "harness"),
        "run_dir": str(root / "run"), "budgets": deepcopy(CONDITIONS["agent2act"]),
        "native": {"root": str(root / "genie"), "python": "/native/python", "assets_root": "/assets",
                   "pause_physics_during_inference": True},
        "policy": {"root": str(root / "agent2act"), "python": "/policy/python", "port": 18901,
                   "endpoint_env": "MODEL_ENDPOINT", "api_key_env": "MODEL_KEY"},
        "native_files": {}, "sources": {"genie": {"revision": "frozen"}}}


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.case = make_case(self.root)
        self.run = Path(self.case["run_dir"])
        self.run.mkdir()
        self.source = Path(self.case["native"]["root"]) / "output/benchmark/task/evaluate_ret_00.json"
        self.source.parent.mkdir(parents=True)
        self.row = {"task_uid": "native-uid", "task_name": "table_task_1", "sub_task_name": "pick_block_color",
                    "task_instruction": self.case["instruction"], "instruction_mode": "full",
                    "end_time": "2026-11-06 12:00:00", "result": {"code": 0,
                    "scores": {"E2E": 0, "STEPS": [{"name": "PickUpOnGripper", "score": 0.25}]}}}
        self.binding = {"identity": identity(self.case), "case_id": self.case["case_id"],
                        "condition": "agent2act", "instruction": self.case["instruction"],
                        "task_uid": "native-uid", "result_file": str(self.source), "finalized": True,
                        "started_at": "2026-11-06T11:00:00+00:00", "finished_at": "2026-11-06T12:00:00+00:00"}
        self.save()

    def save(self, rows=None):
        write_json(self.source, {"details": [self.row] if rows is None else rows})
        write_json(self.run / "native-result-binding.json", self.binding)

    def result(self):
        return read_evaluation(self.case, self.run)

    def test_formal_failure_is_scored_and_original_is_read_only(self):
        before = (self.source.read_bytes(), self.source.stat().st_mtime_ns)
        result = self.result()
        self.assertTrue(result["valid_episode"])
        self.assertFalse(result["task_success"])
        self.assertEqual(result["normalized_score"], .25)
        self.assertEqual(before, (self.source.read_bytes(), self.source.stat().st_mtime_ns))

    def test_interruption_with_default_scores_stays_unknown(self):
        self.row["result"]["code"] = 1
        self.save()
        self.assertIsNone(self.result()["normalized_score"])
        self.assertEqual(self.result()["evaluation_integrity_error"], "native_episode_interrupted")

    def test_foreign_task_uid_or_instruction_rejected(self):
        for key, value in (("task_uid", "foreign"), ("task_instruction", "another instruction"),
                           ("task_name", "other_task"), ("instruction_mode", "subtask")):
            with self.subTest(key=key):
                old = self.row[key]
                self.row[key] = value
                self.save()
                self.assertFalse(self.result()["valid_episode"])
                self.row[key] = old

    def test_binding_checks_layout_seed_condition(self):
        for key in ("layout_id", "seed", "instruction_index"):
            with self.subTest(key=key):
                old = self.binding["identity"][key]
                self.binding["identity"][key] = old + 1
                self.save()
                self.assertEqual(self.result()["evaluation_integrity_error"], "native_result_identity_mismatch")
                self.binding["identity"][key] = old

    def test_multiple_native_rows_are_not_picked_by_score(self):
        other = deepcopy(self.row)
        other["result"]["scores"]["E2E"] = 1
        self.save([self.row, other])
        self.assertEqual(self.result()["evaluation_integrity_error"], "native_case_requires_exactly_one_result")

    def test_result_outside_unique_native_output_rejected(self):
        self.binding["result_file"] = str(self.root / "other-result.json")
        self.save()
        self.assertEqual(self.result()["evaluation_integrity_error"], "native_result_outside_case_output")

    def test_bad_numeric_scores_never_become_success(self):
        for value in (True, -1, 2, "1", None):
            with self.subTest(value=value):
                self.row["result"]["scores"]["STEPS"][0]["score"] = value
                self.save()
                self.assertFalse(self.result()["valid_episode"])

    def test_vlm_default_zero_is_unknown(self):
        self.row["result"]["scores"]["STEPS"][0]["name"] = "VLM"
        self.save()
        self.assertEqual(self.result()["evaluation_integrity_error"], "vlm_scoring_not_enabled_in_comparison")

    def test_missing_case_stays_in_denominator(self):
        missing = deepcopy(self.case)
        missing.update(case_id="missing", run_dir=str(self.root / "missing"))
        report = summarize([self.case, missing])["agent2act"]
        self.assertEqual((report["case_count"], report["scored_count"]), (2, 1))
        self.assertEqual(report["scored_mean"], .25)
        self.assertEqual(report["fixed_denominator_score_lower_bound"], .125)
        self.assertIsNone(report["rows"][1]["evaluation"]["normalized_score"])

    def test_budget_and_first_instruction_contract(self):
        validate_case(self.case, check_paths=False)
        self.case["budgets"]["episode_wall_limit_s"] = 1800
        with self.assertRaisesRegex(ValueError, "frozen_method"):
            validate_case(self.case, check_paths=False)
        self.case["budgets"] = deepcopy(CONDITIONS["agent2act"])
        self.case.update(instruction_index=1, layout_id=17)
        validate_case(self.case, check_paths=False)
        self.case["task_file_index"] = 1
        with self.assertRaisesRegex(ValueError, "only_original_task_file_zero_supported"):
            validate_case(self.case, check_paths=False)
        self.case.update(task_file_index=0, language_perturbation=False)
        with self.assertRaisesRegex(ValueError, "invalid_case_language_perturbation"):
            validate_case(self.case, check_paths=False)


class NativeTask:
    """Minimal llm_task stand-in: episode selection mirrors set_task / current_episode_id."""

    def __init__(self, instructions, segments=None):
        self.instructions, self._instruction_segments, self.current_episode_id = instructions, segments, 0

    def set_task(self, episode_id):
        self.current_episode_id = episode_id


class NativeSelectorTests(unittest.TestCase):
    def test_only_original_first_instruction_then_official_cache_then_shutdown(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = make_case(root)
            run = Path(case["run_dir"])
            run.mkdir()
            episode_file = root / "000.json"
            episode_file.write_text("{}")
            calls = []
            entries = [{"id": 23, "instruction": case["instruction"]}, {"id": 24, "instruction": "second"}]

            class Benchmark:
                def __init__(self):
                    self.args = SimpleNamespace(seed=1, sub_task_name=case["sub_task_name"], task_name=case["task_name"],
                                                num_episode=1, pause_physics_during_inference=True)
                    self.evaluate_summary = SimpleNamespace(file_path=str(root / "result.json"))

                def create_env(self, filename, instance):
                    self.env = SimpleNamespace(task=SimpleNamespace(instructions=entries),
                        init_task_config={"scene": {"scene_instance_id": instance}})

                def evaluate_episode(self, robot, evaluation):
                    calls.append("official_evaluate")
                    return 17

                def _cache_episode_result(self, evaluation, env, error=None):
                    calls.append("official_cache")

                def request_shutdown(self, reason):
                    calls.append(reason)

            install_selector(SimpleNamespace(TaskBenchmark=Benchmark), case, run)
            owner = Benchmark()
            owner.create_env(str(episode_file), 0)
            self.assertEqual(owner.env.task.instructions, entries[:1])
            self.assertEqual(len(entries), 2)
            evaluation = SimpleNamespace(task_instruction=case["instruction"], task_uid="native123",
                                         end_time="2026-11-06 20:00:00+08:00")
            self.assertEqual(owner.evaluate_episode("g2", evaluation), 17)
            owner._cache_episode_result(evaluation, owner.env)
            self.assertEqual(calls, ["official_evaluate", "official_cache", "selected_case_cached"])
            self.assertEqual(json.loads((run / "native-result-binding.json").read_text())["task_uid"], "native123")
            with self.assertRaisesRegex(ValueError, "multiple_episodes"):
                owner.evaluate_episode("g2", evaluation)

    def selector(self, case, entries, task_config=None, segments=None):
        root = Path(case["run_dir"]).parent
        Path(case["run_dir"]).mkdir(exist_ok=True)
        episode_file = root / "000.json"
        episode_file.write_text("{}")

        class Benchmark:
            def __init__(self):
                self.args = SimpleNamespace(seed=1, sub_task_name=case["sub_task_name"], task_name=case["task_name"],
                                            num_episode=1, pause_physics_during_inference=True)
                self.task_config = {} if task_config is None else task_config

            def create_env(self, filename, instance):
                self.env = SimpleNamespace(task=NativeTask(entries, segments),
                    init_task_config={"scene": {"scene_instance_id": instance}})

            def evaluate_episode(self, robot, evaluation):
                return None

            def _cache_episode_result(self, evaluation, env, error=None):
                pass

        install_selector(SimpleNamespace(TaskBenchmark=Benchmark), case, Path(case["run_dir"]))
        return Benchmark(), str(episode_file)

    def test_layout_zero_instruction_zero_selection_record_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            case = make_case(Path(directory))
            entries = [{"id": 23, "instruction": case["instruction"]}, {"id": 24, "instruction": "second"}]
            owner, episode_file = self.selector(case, entries)
            owner.create_env(episode_file, 0)
            self.assertEqual(json.loads((Path(case["run_dir"]) / "native-selection.json").read_text()), {
                "version": 1, "identity": identity(case), "instruction": case["instruction"],
                "original_instruction_count": 2, "selected_instruction_index": 0,
                "selected_task_file": str(Path(episode_file).resolve()), "task_file_count": 1,
                "selection": "original_instruction_zero_then_stop_after_first_result",
                "pause_physics_during_inference": True})

    def test_nonzero_layout_and_instruction_keep_only_selected_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            case = make_case(Path(directory))
            case.update(layout_id=17, instruction_index=2, instruction="third")
            entries = [{"id": 1, "instruction": "first"}, {"id": 2, "instruction": "second"},
                       {"id": 3, "instruction": "third"}]
            owner, episode_file = self.selector(case, entries, segments=[{"instruction": "step"}])
            with self.assertRaisesRegex(ValueError, "unexpected_layout"):
                owner.create_env(episode_file, 0)
            owner.create_env(episode_file, 17)
            # The full list is kept so native problem selection (episode id % count) stays aligned.
            self.assertEqual(owner.env.task.instructions, entries)
            selection = json.loads((Path(case["run_dir"]) / "native-selection.json").read_text())
            self.assertEqual((selection["selected_instruction_index"], selection["original_instruction_count"]), (2, 3))
            self.assertEqual(selection["selection"], "original_instruction_2_by_episode_offset_then_stop_after_first_result")
            self.assertNotIn("language_perturbation", selection)
            evaluation = SimpleNamespace(task_instruction="third", task_uid="native17", end_time=None)
            with self.assertRaisesRegex(ValueError, "actual_episode_mismatch"):
                owner.evaluate_episode("g2", evaluation)
            owner.env.task.set_task(0)
            self.assertEqual(owner.env.task.current_episode_id, 2)
            owner.evaluate_episode("g2", evaluation)

    def test_selected_instruction_resolves_its_own_problem_and_segments(self):
        entries = [{"id": n, "instruction": f"text{n}"} for n in range(4)]
        segments = [[{"instruction": f"seg{n}"}] for n in range(4)]
        for index in range(4):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as directory:
                case = make_case(Path(directory))
                case.update(instruction_index=index, instruction=f"text{index}")
                owner, episode_file = self.selector(case, entries, segments=segments)
                owner.create_env(episode_file, 0)
                owner.env.task.set_task(0)
                task = owner.env.task
                # Same expressions as llm_task.get_instruction / get_episode_segments and
                # action_parsing's problem<k+1> lookup.
                problem = task.current_episode_id % len(task.instructions) + 1
                self.assertEqual(problem, index + 1)
                self.assertEqual(task.instructions[problem - 1]["instruction"], f"text{index}")
                self.assertEqual(task._instruction_segments[task.current_episode_id][0]["instruction"], f"seg{index}")

    def test_selector_rejects_wrong_index_text_and_per_episode_segments(self):
        entries = [{"id": 1, "instruction": "first"}, {"id": 2, "instruction": "second"}]
        for index, text, segments in ((1, "first", None), (2, "second", None)):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as directory:
                case = make_case(Path(directory))
                case.update(instruction_index=index, instruction=text)
                owner, episode_file = self.selector(case, entries, segments=segments)
                with self.assertRaisesRegex(ValueError, "instruction_mismatch"):
                    owner.create_env(episode_file, 0)

    def test_instruction_perturbation_must_match_case(self):
        perturbed = [{"id": 1, "instruction": "Move your left hand to pick red blocks up"}]
        for case_flag, native_config, expected in ((True, {"language_perturbation": True}, None),
                                                   (None, {"language_perturbation": True}, "perturbation_mismatch"),
                                                   (True, {"language_perturbation": False}, "perturbation_mismatch"),
                                                   (True, {"language_perturbation": True,
                                                           "language_perturbation_config": "/other.json"},
                                                    "perturbation_mismatch")):
            with self.subTest(case_flag=case_flag, native_config=native_config), \
                    tempfile.TemporaryDirectory() as directory:
                case = make_case(Path(directory))
                case["instruction"] = perturbed[0]["instruction"]
                if case_flag:
                    case["language_perturbation"] = True
                owner, episode_file = self.selector(case, perturbed, task_config=native_config)
                if expected:
                    with self.assertRaisesRegex(ValueError, expected):
                        owner.create_env(episode_file, 0)
                    continue
                owner.create_env(episode_file, 0)
                selection = json.loads((Path(case["run_dir"]) / "native-selection.json").read_text())
                self.assertIs(selection["language_perturbation"], True)


if __name__ == "__main__":
    unittest.main()
