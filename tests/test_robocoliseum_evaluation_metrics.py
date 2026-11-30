"""Model labels, token usage, tool calls and native rows stay separate."""
import json
from pathlib import Path
import tempfile
import unittest

from auriga.apps.robocoliseum.metrics import read_metrics


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_pyrualean_configured_model_never_fills_missing_reported_model(self):
        policy = self.root / "policy"
        policy.mkdir()
        (policy / "result.json").write_text(json.dumps({"generation": {"models": ["gpt-6.1-sol"]}}))
        events = [
            {"type": "request", "attempt": 1, "ok": False, "status_code": 429},
            {"type": "request", "attempt": 1, "ok": True, "status_code": 200},
            {"type": "assistant", "tool_calls": ["python"], "usage": {"prompt": 20, "completion": 10, "cached": 4, "reasoning": 7}},
        ]
        (policy / "openai_events.jsonl").write_text("".join(json.dumps(event)+"\n" for event in events))
        result = read_metrics({"condition": "pyrualean", "budgets": {"model": "gpt-6.1-sol"}}, self.root)
        self.assertEqual(result["reported_models"], [])
        self.assertEqual(result["model_label_status"], "unreported_or_partial")
        self.assertEqual((result["http_attempt_count"], result["retry_attempt_count"], result["model_response_count"]), (2, 1, 1))
        self.assertEqual(result["model_tool_call_count"], 1)
        self.assertIsNone(result["native_action_rows_confirmed"])
        self.assertEqual(result["tokens"]["input_tokens"], 20)

    def test_agent2act_duplicate_outer_response_is_counted_once(self):
        folder = self.root / "policy.trace/session/inference"
        folder.mkdir(parents=True)
        first = {"id": "r1", "model": "gpt-6-astra", "status": "completed",
                 "output": [{"type": "function_call"}], "usage": {"input_tokens": 10, "output_tokens": 3}}
        final = {"id": "r2", "model": "other-model", "status": "completed", "output": [],
                 "usage": {"input_tokens": 20, "output_tokens": 6}}
        (folder / "001-llm-tool-round-response.json").write_text(json.dumps({"body": first}))
        (folder / "002-llm-tool-round-response.json").write_text(json.dumps({"body": final}))
        (folder / "003-llm-response.json").write_text(json.dumps(final))
        events = [{"message": "llm_http_finished", "outcome": "ok"}] * 2
        events.append({"message": "runtime_event", "status": "issued", "issued_steps": 10})
        (self.root / "policy.jsonl").write_text("".join(json.dumps(event)+"\n" for event in events))
        result = read_metrics({"condition": "agent2act", "budgets": {"model": "gpt-6-astra"}}, self.root)
        self.assertEqual(result["model_response_count"], 2)
        self.assertEqual(result["tokens"]["input_tokens"], 30)
        self.assertEqual(result["model_tool_call_count"], 1)
        self.assertEqual(result["native_action_rows_issued"], 10)
        self.assertIsNone(result["native_action_rows_confirmed"])
        self.assertEqual(result["model_label_status"], "mismatch")

    def test_native_validation_has_zero_calls_and_no_requested_model(self):
        result = read_metrics({"native_validation": {"kind": "motion"}, "condition": "auriga",
                               "budgets": {"model": "gpt-6-astra"}}, self.root)
        self.assertEqual(result["model_calls"], 0)
        self.assertIsNone(result["requested_model"])
        self.assertEqual(result["reported_models"], [])

    def test_missing_telemetry_does_not_invent_zero_usage(self):
        result = read_metrics({"condition": "agent2act", "budgets": {"model": "gpt-6-astra"}}, self.root)
        self.assertFalse(result["telemetry_available"])
        self.assertIsNone(result["model_response_count"])
        self.assertIsNone(result["tokens"]["input_tokens"])


if __name__ == "__main__":
    unittest.main()
