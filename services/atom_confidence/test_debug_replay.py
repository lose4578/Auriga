"""Exercise the operator CLI on good and corrupted records without loading a checkpoint."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from .debug_replay import main, tensor_error
from .test_raw_replay import FixturePolicy, raw_observation
from .test_mc import L2
from .utils import AtomKVForward, record_raw_decision
from .wallx import export_policy_expert


class ManualAuditTest(unittest.TestCase):
    def test_each_record_has_its_own_reference_and_result(self):
        policy = FixturePolicy(torch.device("cpu"))
        expert = export_policy_expert(policy, policy_id="test-policy")
        runner = AtomKVForward(policy, expert, "cpu")
        obs = raw_observation()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            decisions = []
            for i in range(6):
                path = root / f"{i}.pt"
                identity = dict(episode_id="ep", subtask_id="sub", index=i)
                record_raw_decision(policy, expert, obs, 9, device="cpu", path=path, **identity)
                raw = torch.load(path, weights_only=True)
                entry = dict(index=i, raw_record=path.name)
                decisions.append(entry)
                if i == 0:
                    raw["entering_action"][0, 0, 0] += 1
                if i == 1:
                    raw["format"] = "atom-l2-request-v1"
                    raw["executed_candidate"] = policy.expected["candidate"] + 2
                    for key in ("flow_times", "flow_route", "entering_action"):
                        del raw[key]
                if i in (2, 3):
                    cache = dict(policy.expected, **identity, format="atom-l2-decision-v1", refiner=False,
                                 remaining_steps=9, subtask=L2, policy_id=expert["policy_id"],
                                 layer_ids=expert["layer_ids"])
                    entry["record"] = f"cache-{i}.pt"
                    if i == 2:
                        k, v = cache["kv"][0]
                        cache["kv"] = [(k, v + 3)]
                    else:
                        cache["index"] = 0
                    torch.save(cache, root / entry["record"])
                if i == 4:
                    del entry["raw_record"]
                torch.save(raw, path)
            manifest = root / "manifest.jsonl"
            row = dict(episode_id="ep", subtask_id="sub", subtask=L2, policy_id=expert["policy_id"],
                       decisions=decisions)
            manifest.write_text("bad json\n" + json.dumps(row) + "\n", encoding="utf-8")
            torch.save(expert, root / "expert.pt")
            report = root / "results.jsonl"
            args = ["--manifest", str(manifest), "--atom-config", "fixture", "--expert-file",
                    str(root / "expert.pt"), "--device", "cpu", "--report", str(report)]
            with patch.object(AtomKVForward, "from_config", return_value=runner), redirect_stderr(StringIO()):
                before = policy.calls
                self.assertEqual(main(args), 1)
                self.assertEqual(policy.calls - before, 9)
                bad_row, latent, legacy, cache, wrong_id, missing, good, summary = [
                    json.loads(s) for s in report.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(bad_row["kind"], "manifest_error")
                self.assertEqual(latent["status"], "fail")
                full = latent["comparisons"]["full_solve"]
                self.assertAlmostEqual(full["entering_action"]["max_abs"], 1.0, places=5)
                self.assertEqual(full["entering_action"]["max_at"], [0, 0, 0])
                self.assertGreater(full["candidate"]["outside_tolerance"], 0)
                self.assertAlmostEqual(legacy["comparisons"]["recorded_candidate"]["candidate"]["max_abs"], 2., places=5)
                self.assertEqual(cache["status"], "fail")
                self.assertTrue(cache["comparisons"]["full_solve"]["candidate"]["ok"])
                key = f"layer_{expert['layer_ids'][0]}.v"
                self.assertAlmostEqual(cache["comparisons"]["recorded_capture"][key]["max_abs"], 3., places=5)
                self.assertIn("index", wrong_id["error"])
                self.assertIn("raw_record", missing["error"])
                self.assertEqual(good["status"], "pass")
                self.assertEqual([summary[k] for k in ("decisions", "passed", "failed", "errors", "manifest_errors")],
                                 [6, 1, 3, 2, 1])

                row["decisions"] = [decisions[-1]]
                manifest.write_text(json.dumps(row), encoding="utf-8")
                args[-1] = str(root / "good.jsonl")
                self.assertEqual(main(args), 0)

    def test_tolerance_and_invalid_tensors(self):
        self.assertTrue(tensor_error(torch.tensor([0.5]), torch.zeros(1), 0., .5)["ok"])
        self.assertFalse(tensor_error(torch.zeros(2), torch.zeros(1), 0., 0.)["ok"])
        invalid = tensor_error(torch.tensor([float("inf")]), torch.zeros(1), 0., 0.)
        self.assertFalse(invalid["ok"])
        self.assertEqual(invalid["nonfinite_elements"], 1)
