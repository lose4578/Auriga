"""native.vlm_scoring: VLM-scored official results and the scorer environment split."""
import unittest

from auriga.apps.robocoliseum.runner import VLM_SCORER_ENV, split_vlm_environment
from test_robocoliseum_evaluation import EvaluationTests

VLM = {"api_key_env": "SCORER_KEY", "base_url_env": "SCORER_URL", "model": "qwen3-vl-plus"}
JUDGEMENT = ("[auto_score] Input Token Consumption:\n[auto_score] VLM full output:\n====\nScore: 0.5\n====\n"
             "2026-11-13 12:00:00,1,1 INFO [logger.py:79] VLM checker: Description partially satisfied (score: 0.500)\n")


class VlmEvaluationTests(unittest.TestCase):
    # Reuse the official-result fixture without re-running EvaluationTests' own tests.
    save, result = EvaluationTests.save, EvaluationTests.result

    def setUp(self):
        EvaluationTests.setUp(self)
        self.row["result"]["scores"] = {"E2E": 0, "STEPS": [{"name": "PickUpOnGripper", "score": 1.0},
                                                             {"name": "VLM", "score": 0.5}]}
        self.save()

    def log(self, text):
        (self.run / "native-process.log").write_text(text)

    def test_vlm_step_without_configured_scorer_stays_unscored(self):
        self.log(JUDGEMENT)
        self.assertEqual(self.result()["evaluation_integrity_error"], "vlm_scoring_not_enabled_in_comparison")

    def test_complete_judgements_are_scored_with_evidence(self):
        self.case["native"]["vlm_scoring"] = VLM
        self.log("start\n" + JUDGEMENT * 3)
        result = self.result()
        self.assertEqual(result["status"], "scored")
        self.assertEqual(result["normalized_score"], .75)
        self.assertEqual(result["vlm_scoring"], {"valid": True, "reason": None, "judgements": 3,
                                                 "model_outputs": 3, "errors": 0, "model": "qwen3-vl-plus"})

    def test_any_scorer_error_or_missing_output_rejects_the_attempt(self):
        self.case["native"]["vlm_scoring"] = VLM
        for text in (JUDGEMENT + "[auto_score] call model failed: 401\nINFO VLM checker error: 401\n",
                     JUDGEMENT + "INFO VLM checker: Description partially satisfied (score: 0.500)\n",
                     JUDGEMENT + "[auto_score] cannot extract text from response\n"):
            with self.subTest(text=text[-40:]):
                self.log(text)
                result = self.result()
                self.assertEqual(result["status"], "unscored")
                self.assertEqual(result["evaluation_integrity_error"], "vlm_scorer_call_incomplete")
                self.assertFalse(result["vlm_scoring"]["valid"])

    def test_missing_log_rejects_and_unstarted_stage_keeps_official_zero(self):
        self.case["native"]["vlm_scoring"] = VLM
        self.assertEqual(self.result()["evaluation_integrity_error"], "native_log_missing")
        self.log("no VLM stage reached\n")
        self.assertEqual(self.result()["status"], "scored")
        self.assertEqual(self.result()["vlm_scoring"]["judgements"], 0)

    def test_non_vlm_results_ignore_the_log(self):
        self.case["native"]["vlm_scoring"] = VLM
        self.row["result"]["scores"] = {"E2E": 0, "STEPS": [{"name": "PickUpOnGripper", "score": 0.25}]}
        self.save()
        result = self.result()
        self.assertEqual(result["normalized_score"], .25)
        self.assertNotIn("vlm_scoring", result)


class VlmEnvironmentTests(unittest.TestCase):
    def test_without_vlm_scoring_both_environments_are_the_input(self):
        environ = {"PATH": "/bin", "SCORER_KEY": "k"}
        policy, native = split_vlm_environment({"native": {}}, environ)
        self.assertIs(policy, environ)
        self.assertIs(native, environ)

    def test_scorer_values_reach_only_the_native_process(self):
        environ = {"PATH": "/bin", "SCORER_KEY": "secret", "SCORER_URL": "https://scorer/v1", "API_KEY": "stale"}
        policy, native = split_vlm_environment({"native": {"vlm_scoring": VLM}}, environ)
        self.assertEqual(policy, {"PATH": "/bin"})
        self.assertEqual(native, {"PATH": "/bin", "API_KEY": "secret", "BASE_URL": "https://scorer/v1",
                                  "VL_MODEL": "qwen3-vl-plus", "AURIGA_RC_FORWARD_VLM_ENV": "1"})
        self.assertEqual(set(VLM_SCORER_ENV), {"API_KEY", "BASE_URL", "VL_MODEL"})

    def test_missing_scorer_environment_fails_before_launch(self):
        with self.assertRaisesRegex(ValueError, "vlm_scoring_environment_missing"):
            split_vlm_environment({"native": {"vlm_scoring": VLM}}, {"SCORER_KEY": "k"})


if __name__ == "__main__":
    unittest.main()
