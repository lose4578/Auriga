"""Scripted acceptance status is separate from the independent task score."""
from copy import deepcopy
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from auriga.apps.robocoliseum.runner import attempt_outcome, read_native_validation_result, run_case
import test_robocoliseum_evaluation as fixtures


class ValidationStatusTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.case = fixtures.make_case(self.root)
        self.case["native_validation"] = {"mode": "gripper"}
        self.run = Path(self.case["run_dir"])
        (self.run/"policy").mkdir(parents=True)
        self.manifest = {"task": self.case["task"], "native_validation": {"mode": "gripper"}}
        self.report = {"mode": "gripper", "status": "checks_completed", "checks": {"motion": {"status": "passed"}},
                       "finished_at": "2026-11-06T10:00:00+00:00", "completion": {"status": "native_terminal_received"}}
        self.policy = {"process_exited": True, "exit_code": 0}
        self.evaluation = {"valid_episode": True, "task_success": False, "normalized_score": 0., "status": "scored"}
        self.cleanup = {"status": "completed"}

    def save(self):
        (self.run/"policy/manifest.json").write_text(json.dumps(self.manifest))
        (self.run/"policy/acceptance.json").write_text(json.dumps(self.report))

    def result(self):
        self.save()
        return read_native_validation_result(self.case, self.run, self.policy)

    def test_failed_acceptance_exit_one_and_official_zero_is_failed_attempt(self):
        self.report.update(status="failed", checks={"gripper": {"status": "failed"}})
        self.policy["exit_code"] = 1
        original = deepcopy(self.evaluation)
        validation = self.result()
        self.assertEqual(attempt_outcome(self.case, None, self.evaluation, validation, self.cleanup),
                         ("failed", "native_validation_failed", 1))
        self.assertEqual(self.evaluation, original)
        self.assertEqual(validation["failed_checks"], ["gripper"])

    def test_failed_check_cannot_be_hidden_by_zero_process_exit(self):
        self.report["checks"]["motion"]["status"] = "failed"
        self.assertEqual(self.result()["status"], "failed")

    def test_nonzero_policy_cannot_be_hidden_by_completed_report(self):
        self.policy["exit_code"] = 1
        self.assertEqual(self.result()["status"], "failed")

    def test_missing_or_foreign_validation_report_is_not_success(self):
        self.assertEqual(read_native_validation_result(self.case, self.run, self.policy)["status"], "unverified")
        self.manifest["task"] = "foreign"
        self.assertEqual(self.result()["reason"], "native_validation_identity_mismatch")

    def test_unscored_task_does_not_fail_completed_native_probes(self):
        self.evaluation.update(valid_episode=False, normalized_score=None, task_success=None, status="unscored")
        self.assertEqual(attempt_outcome(self.case, None, self.evaluation, self.result(), self.cleanup),
                         ("completed", None, 0))

    def test_unverified_checks_are_preserved_without_claiming_passed(self):
        self.report["checks"]["calibration"] = {"status": "unverified", "max_error_px": None}
        validation = self.result()
        self.assertEqual(validation["status"], "checks_completed")
        self.assertEqual(validation["checks"]["calibration"]["status"], "unverified")

    def test_unconfirmed_cleanup_fails_acceptance_attempt(self):
        self.assertEqual(attempt_outcome(self.case, None, self.evaluation, self.result(), {"status": "unknown"}),
                         ("failed", "native_validation_cleanup_unconfirmed", 1))


class RunnerValidationIntegrationTests(unittest.TestCase):
    def test_policy_failed_after_formal_zero_never_becomes_completed_queue_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = fixtures.make_case(root)
            case["condition"] = "auriga"
            case["native_validation"] = {"mode": "gripper"}
            run = Path(case["run_dir"])
            policy = MagicMock()
            policy.poll.return_value = 1
            policy.returncode = 1
            policy.pid = 101
            native = MagicMock()
            native.poll.return_value = 0
            native.returncode = 0
            native.pid = 102
            official = {"valid_episode": True, "task_success": False, "normalized_score": 0.0,
                        "e2e_score": 0.0, "status": "scored", "success_authority": "robocoliseum_evaluator"}

            def fake_launch(command, **kwargs):
                if command == ["policy-fixture"]:
                    (run/"policy").mkdir()
                    (run/"policy/manifest.json").write_text(json.dumps({"task": case["task"],
                        "native_validation": case["native_validation"]}))
                    (run/"policy/acceptance.json").write_text(json.dumps({"mode": "gripper", "status": "failed",
                        "checks": {"gripper": {"status": "failed"}}, "finished_at": "2026-11-06T10:00:00Z"}))
                    return policy
                return native

            def fake_stop(process):
                return {"started": True, "process_exited": True, "exit_code": process.returncode, "forced": False}

            overrides = {
                "load_case": lambda _: case, "verify_sources": lambda _: [],
                "policy_command": lambda *_: (["policy-fixture"], {}), "_wait_ready": lambda *_: None,
                "subprocess.Popen": fake_launch, "_stop": fake_stop,
                "native_cleanup_projection": lambda *_: {"status": "completed", "process_exit_confirmed": True,
                    "native_close_acknowledged": True, "forced_termination": False,
                    "container_stopped_confirmed": True, "container_removed": True},
                "archive_native_result": lambda *_: None, "read_evaluation": lambda *_: deepcopy(official),
            }
            with ExitStack() as stack:
                for target, replacement in overrides.items():
                    stack.enter_context(patch("auriga.apps.robocoliseum.runner." + target, replacement))
                stack.enter_context(patch("auriga.apps.robocoliseum.runner.socket.socket"))
                stack.enter_context(patch("auriga.apps.robocoliseum.media.archive_native_media", return_value={"status": "no_native_videos_available"}))
                cache = stack.enter_context(patch("auriga.apps.robocoliseum.cache.release_cache", side_effect=OSError('cache filesystem failure')))
                code = run_case(root/"case.json", 4)
            summary = json.loads((run/"summary.json").read_text())
            self.assertEqual(code, 1)
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["termination_reason"], "native_validation_failed")
            self.assertEqual(summary["native_validation"]["policy_exit_code"], 1)
            self.assertEqual(summary["evaluation"], official)
            self.assertEqual(summary["native_evaluation_snapshot"], official)
            self.assertEqual(summary["normalized_score"], 0.0)
            self.assertTrue(summary["scored_episode"])
            cache.assert_called_once()
            self.assertEqual(summary['cache_release']['status'], 'not_released')
            self.assertEqual(summary['cleanup']['robot']['status'], 'completed')


if __name__ == "__main__":
    unittest.main()
