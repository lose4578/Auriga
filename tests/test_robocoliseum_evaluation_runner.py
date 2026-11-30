"""CPU-only process/configuration regressions; no native app or model is started."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from auriga.apps.robocoliseum.evaluation import archive_native_result, read_evaluation
from auriga.apps.robocoliseum.prepare import snapshot_source
from auriga.apps.robocoliseum.protocol import CONDITIONS, read_native_case, PACKAGE
from auriga.apps.robocoliseum.runner import _stop, policy_command, run_case, verify_sources
import test_robocoliseum_evaluation as fixtures


class PolicyCommandTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.case = fixtures.make_case(self.root)
        self.run = self.root / "run"
        self.run.mkdir()
        self.environment = {"MODEL_ENDPOINT": "https://example.invalid/v1", "MODEL_KEY": "test-only-secret"}

    def test_agent2act_preserves_recipe_and_changes_only_deployment(self):
        recipe = Path(self.case["policy"]["root"]) / "examples/g2_llm_recipe.json"
        recipe.parent.mkdir(parents=True)
        original = {"planner": {"model": "gpt-6-astra", "reasoning_effort": "high", "max_output_tokens": 16384,
                    "endpoint": "old", "api_key_env": "OLD", "max_retries": 20,
                    "rgb_camera_calibration": {"preserved": True}},
                    "execution": {"mode": "motion", "complete_hold_steps": 1000, "execute_steps": 10},
                    "server": {"host": "old", "port": 8999}, "ranked_motion_candidate_count": 5}
        recipe.write_text(json.dumps(original))
        before = recipe.read_bytes()
        command, info = policy_command(self.case, self.run, self.environment)
        final = json.loads((self.run / "agent2act.json").read_text())
        expected = deepcopy(original)
        expected["planner"].update(endpoint="https://example.invalid/v1/responses", api_key_env="MODEL_KEY")
        expected["server"] = {"host": "127.0.0.1", "port": 18901}
        self.assertEqual(final, expected)
        self.assertEqual(recipe.read_bytes(), before)
        self.assertNotIn("test-only-secret", json.dumps(info) + json.dumps(final))
        self.assertNotIn("--budget-s", command)

    def test_pyrualean_uses_own_model_output_and_wall_budget(self):
        self.case["condition"] = "pyrualean"
        command, _ = policy_command(self.case, self.run, self.environment)
        self.assertEqual(command[command.index("--model") + 1], "gpt-6.1-sol")
        self.assertEqual(command[command.index("--openai-max-tokens") + 1], "32000")
        self.assertEqual(command[command.index("--budget-s") + 1], "1800")
        self.assertNotIn("--max-programs", command)
        self.assertNotIn("test-only-secret", " ".join(command))

    def test_auriga_uses_structured_arguments_and_policy_subdirectory(self):
        self.case["condition"] = "auriga"
        template = self.root / "auriga-config.json"
        control = self.root / "control.json"
        control.write_text('{"version":1}')
        sdk = self.root / "sdk"
        sdk.mkdir()
        (sdk/"g2_solver.yaml").write_text("solver: original\n")
        (sdk/"G2_NO_GRIPPER.urdf").write_text("<robot/>\n")
        self.case["deployment_files"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (control, sdk/"g2_solver.yaml", sdk/"G2_NO_GRIPPER.urdf")}
        template.write_text(json.dumps({"model":{"native_memories":True,"max_completed_responses":180},
            "features":{"grasp_memory_dir":"/shared/memory"},
            "robocoliseum":{"control_binding":str(control),"ik_sdk":str(sdk)}}))
        self.case["policy"].update(config=str(template), config_snapshot=json.loads(template.read_text()),
            config_sha256=hashlib.sha256(template.read_bytes()).hexdigest())
        self.case["policy"]["command"] = [sys.executable, "-m", "auriga.apps.gateway", "--config", "{config_file}", "--run-dir", "{run_dir}", "--port", "{port}"]
        command, _ = policy_command(self.case, self.run, {"CUDA_VISIBLE_DEVICES": "5"})
        self.assertEqual(command[-3:], [str(self.run / "policy"), "--port", "18901"])
        config = json.loads((self.run / "policy-config.json").read_text())
        self.assertIsNone(config["model"]["max_completed_responses"])
        self.assertFalse(config["model"]["native_memories"])
        self.assertEqual(config["features"]["grasp_memory_dir"], str(self.run / "memory"))
        self.assertEqual(config["run"]["gpu"], 5)
        control.write_text("changed")
        with self.assertRaisesRegex(ValueError, "control_file_changed"):
            policy_command(self.case, self.run, {})
        template.write_text("{}")
        with self.assertRaisesRegex(ValueError, "config_template_changed"):
            policy_command(self.case, self.run, {})

    def test_auriga_environment_route_binds_endpoint_without_writing_key(self):
        self.case["condition"] = "auriga"
        template = self.root / "auriga-config.json"
        control = self.root / "control.json"
        control.write_text('{"version":1}')
        sdk = self.root / "sdk"
        sdk.mkdir()
        (sdk/"g2_solver.yaml").write_text("solver: original\n")
        (sdk/"G2_NO_GRIPPER.urdf").write_text("<robot/>\n")
        self.case["deployment_files"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (control, sdk/"g2_solver.yaml", sdk/"G2_NO_GRIPPER.urdf")}
        template.write_text(json.dumps({"model":{"codex_home":"/old/relay-provider"},
            "robocoliseum":{"control_binding":str(control),"ik_sdk":str(sdk)}}))
        self.case["policy"].update(config=str(template), config_snapshot=json.loads(template.read_text()),
            config_sha256=hashlib.sha256(template.read_bytes()).hexdigest(), model_route="environment")
        self.case["policy"]["command"] = [sys.executable, "-m", "auriga.apps.gateway", "--config", "{config_file}"]
        policy_command(self.case, self.run, self.environment)
        config = json.loads((self.run / "policy-config.json").read_text())
        home = Path(config["model"]["codex_home"])
        self.assertEqual(home, self.run / "private" / "model-provider")
        provider = (home / "config.toml").read_text()
        self.assertIn('base_url = "https://example.invalid/v1"', provider)
        self.assertIn('env_key = "MODEL_KEY"', provider)
        self.assertNotIn("test-only-secret", provider + json.dumps(config))
        policy_command(self.case, self.run, self.environment)  # identical rebind is idempotent
        with self.assertRaisesRegex(ValueError, "model_api_key_environment_missing"):
            policy_command(self.case, self.run, {"MODEL_ENDPOINT": "https://example.invalid/v1"})
        with self.assertRaisesRegex(ValueError, "model_provider_profile_conflict"):
            policy_command(self.case, self.run, {"MODEL_ENDPOINT": "https://other.invalid/v1", "MODEL_KEY": "k"})

    def test_missing_key_or_embedded_credentials_fail_before_launch(self):
        self.case["condition"] = "pyrualean"
        for environment in ({"MODEL_ENDPOINT": "https://example.invalid/v1"},
                            {"MODEL_ENDPOINT": "https://user:secret@example.invalid/v1", "MODEL_KEY": "key"}):
            with self.subTest(environment=list(environment)):
                with self.assertRaises(ValueError):
                    policy_command(self.case, self.run, environment)

    def test_normalized_wire_robot_does_not_override_actual_tool_variant(self):
        self.case['condition'] = 'auriga'
        self.case['native_robot_config'] = 'G2_omnipicker_scoop.json'
        template = self.root / 'config.json'
        value = {'robocoliseum': {'native_robot_config': 'G2_omnipicker.json'}}
        template.write_text(json.dumps(value))
        self.case['policy'].update(config=str(template), config_snapshot=value,
            config_sha256=hashlib.sha256(template.read_bytes()).hexdigest())
        with self.assertRaisesRegex(ValueError, 'native_robot_configuration_mismatch'):
            policy_command(self.case, self.run, {})

    def test_selector_checks_robot_binding_before_initializing_native_scene(self):
        from types import SimpleNamespace
        from auriga.apps.robocoliseum.native import install_selector
        self.case['native_robot_config'] = 'G2_omnipicker.json'
        native_file = self.root / '000.json'; native_file.write_text('{}')
        calls = []
        class Native:
            task_config = {'robot': {'robot_cfg': 'G2_omnipicker_scoop.json'}}
            def create_env(self, path, instance): calls.append('create')
            def evaluate_episode(self, *args): pass
            def _cache_episode_result(self, *args): pass
        install_selector(SimpleNamespace(TaskBenchmark=Native), self.case, self.run)
        with self.assertRaisesRegex(ValueError, 'robot_configuration_mismatch'):
            Native().create_env(str(native_file), self.case['layout_id'])
        self.assertEqual(calls, [])

    def test_invalid_case_does_not_start_any_process(self):
        bad = self.root / "bad.json"
        bad.write_text('{"version": 1}')
        with patch("auriga.apps.robocoliseum.runner.subprocess.Popen") as launch:
            with self.assertRaises(ValueError):
                run_case(bad, 4)
            launch.assert_not_called()


class SourceBindingTests(unittest.TestCase):
    def test_deployment_wrapper_bytes_are_verified_before_any_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native-python"
            path.write_text("original wrapper")
            case = {"sources": {}, "deployment_files": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()}}
            verify_sources(case)
            path.write_text("changed wrapper")
            with self.assertRaisesRegex(ValueError, "frozen_deployment_file_changed"):
                verify_sources(case)

    def test_dirty_and_untracked_source_changes_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / "tracked.py").write_text("value=1\n")
            subprocess.run(["git", "-C", str(root), "add", "tracked.py"], check=True)
            subprocess.run(["git", "-C", str(root), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                            "commit", "-qm", "fixture"], check=True)
            (root / "extra.py").write_text("value=2\n")
            source, _ = snapshot_source(root)
            case = {"sources": {"test": source}}
            verify_sources(case)
            (root / "extra.py").write_text("value=3\n")
            with self.assertRaisesRegex(ValueError, "source_file_changed"):
                verify_sources(case)
            (root / "extra.py").write_text("value=2\n")
            (root / "new.py").write_text("value=4\n")
            with self.assertRaisesRegex(ValueError, "untracked_source_set_changed"):
                verify_sources(case)

    def test_stop_only_owned_process_group(self):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        try:
            receipt = _stop(process, grace_s=2)
            self.assertTrue(receipt["process_exited"])
            self.assertTrue(receipt["process_group_exited"])
            self.assertFalse(receipt["forced"])
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    def test_native_mapping_reads_original_first_instruction_and_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {
                PACKAGE / "config/g2op_test.yaml": "benchmark:\n  task_name: eval_task\n  sub_task_name: native_task\n",
                PACKAGE / "benchmark/config/llm_task/native_task/0/instructions.json": json.dumps({"instructions": [{"id": 19, "instruction": "original"}, {"id": 20, "instruction": "second"}]}),
                PACKAGE / "benchmark/config/eval_tasks/eval_task.json": '{"task": "native_result_task", "robot": {"robot_cfg": "G2_omnipicker_scoop.json"}}',
            }
            for relative, text in paths.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            case = read_native_case(root, "g2op_test", "instruction")
            self.assertEqual((case["instruction_index"], case["instruction_id"], case["instruction"]), (0, 19, "original"))
            self.assertEqual(case["evaluation_task_name"], "native_result_task")
            self.assertEqual(case["native_robot_config"], "G2_omnipicker_scoop.json")
            self.assertEqual(len(case["native_files"]), 3)

    def native_tree(self, root, evaluator='{"task": "native_result_task", "robot": {"robot_cfg": "G2_omnipicker.json"}}',
                    perturbation=None, preset_extra=""):
        llm = PACKAGE / "benchmark/config/llm_task/native_task"
        paths = {
            PACKAGE / "config/g2op_test.yaml": "benchmark:\n  task_name: eval_task\n  sub_task_name: native_task\n" + preset_extra,
            llm / "0/instructions.json": json.dumps({"instructions": [{"id": 19, "instruction": "Right arm red"},
                                                                     {"id": 20, "instruction": "Right arm blue"}]}),
            llm / "17/instructions.json": json.dumps({"instructions": [{"id": 40, "instruction": "Left arm red"},
                                                                      {"id": 41, "instruction": "Left arm blue", "gripper": "left"}],
                                                     "subtask_steps": [{"instruction": "grasp"}]}),
            llm / "5/instructions.json": json.dumps({"instructions": [{"id": 50, "instruction": "one"}, {"id": 51, "instruction": "two"}],
                                                    "subtask_steps": [[{"instruction": "a"}], [{"instruction": "b"}]]}),
            PACKAGE / "benchmark/config/eval_tasks/eval_task.json": evaluator,
        }
        if perturbation is not None:
            paths[PACKAGE / "benchmark/config/instruction_perturbation.json"] = json.dumps(perturbation)
        for relative, text in paths.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return root.resolve()

    def test_native_mapping_layout_zero_bytes_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.native_tree(Path(directory))
            digest = lambda relative: hashlib.sha256((root / relative).read_bytes()).hexdigest()
            files = [str(PACKAGE / "config/g2op_test.yaml"),
                     str(PACKAGE / "benchmark/config/llm_task/native_task/0/instructions.json"),
                     str(PACKAGE / "benchmark/config/eval_tasks/eval_task.json")]
            expected = {"task": "g2op_test", "track": "instruction", "task_name": "eval_task",
                        "sub_task_name": "native_task", "layout_id": 0, "instruction_index": 0, "task_file_index": 0,
                        "seed": 1, "instruction": "Right arm red", "instruction_id": 19,
                        "evaluation_task_name": "native_result_task", "native_robot_config": "G2_omnipicker.json",
                        "native_files": {name: digest(name) for name in files}}
            self.assertEqual(json.dumps(read_native_case(root, "g2op_test", "instruction")), json.dumps(expected))
            self.assertEqual(json.dumps(read_native_case(root, "g2op_test", "instruction", layout_id=0,
                                                         instruction_index=0, task_file_index=0)), json.dumps(expected))

    def test_native_mapping_reads_selected_layout_and_instruction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.native_tree(Path(directory))
            case = read_native_case(root, "g2op_test", "instruction", layout_id=17, instruction_index=1)
            self.assertEqual((case["layout_id"], case["instruction_index"], case["instruction_id"], case["instruction"]),
                             (17, 1, 41, "Left arm blue"))
            self.assertIn(str(PACKAGE / "benchmark/config/llm_task/native_task/17/instructions.json"), case["native_files"])
            self.assertNotIn("language_perturbation", case)
            for arguments, error in (({"layout_id": 3}, "native_layout_instructions_missing"),
                                     ({"layout_id": 17, "instruction_index": 2}, "native_instruction_index_missing"),
                                     ({"task_file_index": 1}, "only_original_task_file_zero_supported")):
                with self.subTest(arguments=arguments), self.assertRaisesRegex(ValueError, error):
                    read_native_case(root, "g2op_test", "instruction", **arguments)
            self.assertEqual(read_native_case(root, "g2op_test", "instruction", layout_id=5)["instruction"], "one")

    def test_native_mapping_applies_instructgen_overlay_like_llm_task(self):
        evaluator = json.dumps({"task": "native_result_task", "generalization": {"instruction": {"enable": True}},
                                "robot": {"robot_cfg": "G2_omnipicker.json"}})
        overlay = {"native_task": {"17": [{"instruction": "Move your left hand to pick red blocks up"},
                                          {"instruction": "Use the left hand for the blue block"}],
                                   "0": [{"instruction": "only one entry"}]}}
        with tempfile.TemporaryDirectory() as directory:
            root = self.native_tree(Path(directory), evaluator=evaluator, perturbation=overlay)
            overlay_name = str(PACKAGE / "benchmark/config/instruction_perturbation.json")
            case = read_native_case(root, "g2op_test", "robust", layout_id=17, instruction_index=1)
            self.assertEqual((case["instruction"], case["instruction_id"], case["language_perturbation"]),
                             ("Use the left hand for the blue block", 41, True))
            self.assertEqual(list(case["native_files"])[-1], overlay_name)
            self.assertEqual(len(case["native_files"]), 4)
            # Native keeps canonical text when lengths differ or the layout has no overlay.
            self.assertEqual(read_native_case(root, "g2op_test", "robust")["instruction"], "Right arm red")
            self.assertEqual(read_native_case(root, "g2op_test", "robust", layout_id=5)["instruction"], "one")
            (root / overlay_name).unlink()
            with self.assertRaisesRegex(ValueError, "native_instruction_perturbation_missing"):
                read_native_case(root, "g2op_test", "robust", layout_id=17)
        with tempfile.TemporaryDirectory() as directory:
            root = self.native_tree(Path(directory), preset_extra="  language_perturbation: true\n")
            with self.assertRaisesRegex(ValueError, "language_perturbation_unsupported"):
                read_native_case(root, "g2op_test", "instruction")

    def test_validate_case_binds_case_layout_and_instruction_to_native_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = self.native_tree(root / "genie")
            case = fixtures.make_case(root)
            for name in ("python", "assets"):
                (root / name).write_text("")
            (root / "agent2act").mkdir()
            case["native"].update(root=str(native), python=str(root / "python"), assets_root=str(root / "assets"))
            case["policy"].update(root=str(root / "agent2act"), python=str(root / "python"))
            case.update(read_native_case(native, "g2op_test", "instruction", layout_id=17, instruction_index=1))
            from auriga.apps.robocoliseum.protocol import validate_case
            validate_case(case)
            for key, value in (("layout_id", 0), ("instruction_index", 0), ("instruction", "Left arm red")):
                with self.subTest(key=key):
                    changed = deepcopy(case)
                    changed[key] = value
                    with self.assertRaisesRegex(ValueError, "native_case_source_mismatch"):
                        validate_case(changed)
            changed = deepcopy(case)
            changed["language_perturbation"] = True
            with self.assertRaisesRegex(ValueError, "native_case_source_mismatch: language_perturbation"):
                validate_case(changed)


class ArchiveTests(unittest.TestCase):
    setUp = fixtures.EvaluationTests.setUp
    save = fixtures.EvaluationTests.save
    def test_official_archive_survives_native_worktree_removal(self):
        archive_native_result(self.case, self.run)
        original = self.source.read_bytes()
        self.source.unlink()
        self.assertEqual((self.run / "native-evaluation-original.json").read_bytes(), original)
        self.assertTrue(read_evaluation(self.case, self.run)["valid_episode"])

    def test_official_archive_tampering_rejected(self):
        archive_native_result(self.case, self.run)
        (self.run / "native-evaluation-original.json").write_text("{}")
        self.assertEqual(read_evaluation(self.case, self.run)["evaluation_integrity_error"], "native_result_archive_corrupt")


class FakeProcess:
    """Popen stand-in: ``alive()`` decides poll(); wait() exits only when allowed."""

    def __init__(self, pid, alive, on_wait=None, returncode=0):
        self.pid, self.alive, self.on_wait, self.exit_code = pid, alive, on_wait, returncode
        self.returncode = None

    def poll(self):
        if self.returncode is None and not self.alive():
            self.returncode = self.exit_code
        return self.returncode

    def wait(self, timeout=None):
        if self.on_wait is not None:
            self.on_wait()
        if self.poll() is None:
            raise subprocess.TimeoutExpired("fixture", timeout)
        return self.returncode


class RunnerLifecycleTests(unittest.TestCase):
    """A policy that holds until the native terminal is scored; an early exit is not."""

    def run_fixture(self, *, policy_holds, docker=None):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        case = fixtures.make_case(root)
        case.update(condition="auriga", budgets=deepcopy(CONDITIONS["auriga"]))
        run = Path(case["run_dir"])
        polls = {"native": 0}
        def native_alive():
            polls["native"] += 1
            return policy_holds and polls["native"] < 3 or not policy_holds
        def policy_wait():
            summary = run / "policy" / "summary.json"
            summary.parent.mkdir(parents=True, exist_ok=True)
            summary.write_text(json.dumps({"termination_detail": "policy_stopped_holding_until_native_terminal"}))
            policy_state["alive"] = False
        policy_state = {"alive": policy_holds}
        policy = FakeProcess(101, lambda: policy_state["alive"], on_wait=policy_wait if policy_holds else None)
        native = FakeProcess(102, native_alive, returncode=1 if docker else 0)
        evaluation = dict(valid_episode=policy_holds, normalized_score=0. if policy_holds else None,
                          task_success=False if policy_holds else None)
        progress = Mock()
        module = "auriga.apps.robocoliseum.runner."
        # With a fake docker, the real projection runs on a wrapper that exited
        # before writing identity.json (a timed-out docker create).
        stopped = dict(started=True, process_exited=True, forced=False, **(
            dict(process_group_exited=True, exit_code=1) if docker else {}))
        cleanup = (patch(module + "_docker", docker) if docker else
                   patch(module + "native_cleanup_projection", return_value=dict(status="completed")))
        with (patch(module + "load_case", return_value=case), patch(module + "verify_sources", return_value=[]),
              patch(module + "policy_command", return_value=(["policy"], {"method": "auriga"})),
              patch(module + "_wait_ready"), patch(module + "socket.socket"),
              patch(module + "subprocess.Popen", side_effect=[policy, native]),
              patch(module + "_stop", return_value=stopped), cleanup,
              patch(module + "archive_native_result"), patch(module + "read_evaluation", return_value=evaluation),
              patch(module + "read_native_validation_result", return_value=None),
              patch("auriga.apps.library.experiments.register_run"),
              patch("auriga.apps.evaluation.recording.ExperimentProgress", return_value=progress),
              patch("auriga.apps.robocoliseum.metrics.read_metrics", return_value={})):
            exit_code = run_case(root / "case.json", 0)
        self.run = run
        return exit_code, progress.finish.call_args.args[1]

    def test_policy_alive_until_native_exit_is_scored(self):
        exit_code, summary = self.run_fixture(policy_holds=True)
        self.assertEqual((exit_code, summary["status"], summary["termination_reason"]), (0, "completed", None))
        self.assertEqual(summary["policy_finalization"]["status"], "exited")
        self.assertEqual(summary["policy_termination_detail"], "policy_stopped_holding_until_native_terminal")
        self.assertEqual(summary["evaluation"]["normalized_score"], 0.)

    def test_policy_exit_before_native_terminal_still_fails(self):
        with patch("auriga.apps.robocoliseum.runner.time.sleep"):
            exit_code, summary = self.run_fixture(policy_holds=False)
        self.assertEqual(exit_code, 1)
        self.assertEqual(summary["termination_reason"], "RuntimeError: policy_exited_before_native_terminal")
        self.assertNotIn("policy_termination_detail", summary)

    def test_never_started_container_fails_only_this_case_with_confirmed_exit(self):
        replies = [subprocess.CompletedProcess([], 1, "[]", "Error: No such container: fixture")]
        docker = Mock(side_effect=lambda args, timeout_s: replies.pop(0))
        with patch("auriga.apps.robocoliseum.runner.time.sleep"):
            exit_code, summary = self.run_fixture(policy_holds=False, docker=docker)
        docker.assert_called_once()
        self.assertEqual(exit_code, 1)
        robot = summary["cleanup"]["robot"]
        self.assertTrue(robot["process_exit_confirmed"])
        self.assertEqual((robot["status"], robot["reason"]), ("failed", "native_container_never_started"))
        self.assertEqual(summary["cleanup_status"], "failed")
        cleanup = json.loads((self.run / "cleanup.json").read_text())
        self.assertEqual(cleanup["container_reconcile"]["outcome"], "absent")
        self.assertTrue((self.run / "private/native-container/reconcile.json").exists())


if __name__ == "__main__":
    unittest.main()
