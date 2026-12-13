"""CPU coverage for the two disjoint KV reads and the production L2 entry points."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import serve, train
from .debug_replay import compare_sample
from .install_atom_hooks import _edit_context
from .judge import JudgeCross, MCJudge, load_expert, load_judge
from .test_mc import L2, OBS, layer_fixture
from .test_raw_replay import FixturePolicy, raw_observation
from .utils import AtomKVForward, MissingDecisionInputs, record_raw_decision
from .wallx import (begin_pass, capture_decision, export_expert, export_policy_expert, finish_candidate,
                    observe_context, observe_kv, write_decision)


CONFIG = SimpleNamespace(image_token_id=10, video_token_id=11)


class MaskedPolicy(FixturePolicy):
    def get_action(self):
        # This miniature solver emits three KV positions, including two actions.
        ids = torch.tensor([[1, 20, 20]])
        observe_context(ids, ids == 20, CONFIG)
        return super().get_action()


class JudgeCrossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.layers = [layer_fixture(), layer_fixture()]
        for i, layer in enumerate(self.layers):
            layer.self_attn.layer_idx = i
        self.expert = export_expert(self.layers, policy_id="test", refiner=False)
        self.model = JudgeCross(self.expert, [2, 3], rank=2)

    def capture(self):
        with capture_decision(self.expert, 15, OBS) as capture:
            # Interleaved text, image, padding, proprio, video and two action tokens.
            ids = torch.tensor([[1, 10, 0, 2, 11, 20, 20]])
            observe_context(ids, ids == 20, CONFIG)
            for _ in range(2):
                begin_pass(torch.randn(1, 3), ids != 0)
                for layer in self.layers:
                    kv = torch.randn(1, 1, 7, 2, requires_grad=True)
                    observe_kv(layer.self_attn, kv, kv + 1)
            finish_candidate(torch.randn(1, 2, 3, requires_grad=True))
        return capture["sample"]

    def test_hook_upgrades_both_solver_routes_and_reverses_for_digest_check(self):
        site = '        action_mask = input_ids == self.action_token_id_set["action_token_id"]\n'
        source = ("from atom_confidence.wallx import begin_pass, cached_single_step_input, "
                  "finish_candidate, integrate_flow\n" + site * 2)
        self.assertEqual(_edit_context(source, reverse=True), source)
        updated = _edit_context(source)
        self.assertEqual(updated.count("observe_context(input_ids, action_mask, self.config)"), 2)
        self.assertEqual(_edit_context(updated, reverse=True), source)
        with self.assertRaisesRegex(ValueError, "unexpected token layout"):
            _edit_context(source.removesuffix(site))

    def test_attention_partition_and_token_only_backward(self):
        sample = self.capture()
        self.assertEqual(sample["context_mask"].tolist(), [True, False, True, False, False, False])
        self.assertEqual(self.model.head[-1].bias.item(), 0.)
        self.assertFalse(hasattr(self.model, "readout"))
        with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
            z = self.model(self.expert, sample)
        self.assertEqual(z.ndim, 0)
        self.assertEqual(sdpa.call_count, 2 * len(self.layers))
        for i, pair in enumerate(sample["kv"]):
            joint, context = sdpa.call_args_list[2 * i:2 * i + 2]
            for j, native in enumerate(pair, 1):
                # Only self-attention appends the judgment token.
                torch.testing.assert_close(joint.args[j][:, :-1], native[:, [1, 3, 4, 5]])
                torch.testing.assert_close(context.args[j], native[:, [0, 2]])
        altered = dict(sample, candidate=sample["candidate"] + 123, remaining_steps=1)
        torch.testing.assert_close(self.model(self.expert, altered), z, rtol=0, atol=0)
        altered = dict(sample, kv=[(k, v + sample["context_mask"][None, :, None] * 5.)
                                   for k, v in sample["kv"]])
        self.assertFalse(torch.allclose(self.model(self.expert, altered), z))
        F.binary_cross_entropy_with_logits(z, z.new_tensor(1.)).backward()
        for param in (self.model.j0, self.model.head[-1].weight, *(a["v"].up.weight for a in self.model.adapters)):
            self.assertGreater(param.grad.abs().sum().item(), 0.)
        for layer in self.layers:
            self.assertIsNone(layer.self_attn.q_proj_action.weight.grad)

    def test_bad_layout_is_rejected_and_legacy_mc_is_unchanged(self):
        sample = self.capture()
        legacy = MCJudge(self.expert, [2, 3], rank=2)
        expected = legacy(self.expert, sample)
        mask = sample.pop("context_mask")
        torch.testing.assert_close(legacy(self.expert, sample), expected, rtol=0, atol=0)
        for invalid in (None, mask.float(), mask[None], mask[:-1], torch.ones_like(mask), torch.zeros_like(mask)):
            with self.subTest(mask=invalid), self.assertRaisesRegex(ValueError, "context_mask"):
                self.model(self.expert, dict(sample, context_mask=invalid))
        sample["kv"][-1] = tuple(t[:, :-1] for t in sample["kv"][-1])
        with self.assertRaisesRegex(ValueError, "every unpadded"):
            self.model(self.expert, dict(sample, context_mask=mask))

    def test_train_replay_cache_reload_and_score(self):
        policy = MaskedPolicy(torch.device("cpu"))
        policy.cached = True
        export = export_policy_expert(policy, policy_id="test")
        with TemporaryDirectory() as tmp, patch.object(train, "oss_checkpoint_root", return_value=Path(tmp)):
            root = Path(tmp)
            config, base, manifest = root / "atom.json", root / "expert.pt", root / "manifest.jsonl"
            torch.save(export, base)
            config.write_text(json.dumps(dict(policy_id="test")), encoding="utf-8")
            expert = load_expert(base, "cpu")
            runner = AtomKVForward(policy, expert, "cpu")
            rows = []
            for split in ("train", "val"):
                decisions = []
                for idx in (0, 1):
                    identity = dict(episode_id=split, subtask_id="s", index=idx)
                    raw, cache = root / f"{split}{idx}-raw.pt", root / f"{split}{idx}.pt"
                    obs = raw_observation(idx)
                    record_raw_decision(policy, expert, obs, 15, device="cpu", path=raw, **identity)
                    sample = runner.read_raw(raw, split, "s", L2, idx)
                    saved = dict(sample)
                    if idx == 0:  # Legacy capture. Cross must replay, MC can still use the cache.
                        del saved["context_mask"]
                    write_decision(cache, {"sample": saved}, **identity)
                    decisions.append(dict(index=idx, record=cache.name, raw_record=raw.name))
                rows.append(dict(episode_id=split, case_id=split, split=split, subtask_id="s", subtask=L2,
                                 policy_id="test", controller="atom_only", scored_subtask=True,
                                 subtask_success=split == "train", decisions=decisions))
            manifest.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            entry = train.read_manifest(manifest, "test")["train"][0]
            with self.assertRaisesRegex(MissingDecisionInputs, "context_mask"):
                train.TrainingReader(None, expert, "cpu", judge_model="judge-cross").read(entry)
            self.assertNotIn("context_mask", train.TrainingReader(None, expert, "cpu").read(entry))
            data = train.read_capture(cache, "val", "s", L2, 1)
            checks = {}
            compare_sample(checks, sample, data, 0., 0.)
            self.assertTrue(checks["context_mask"]["ok"])
            compare_sample(checks, dict(sample, context_mask=~sample["context_mask"]), data, 0., 0.)
            self.assertFalse(checks["context_mask"]["ok"])

            for prefer_raw in (False, True):
                out = root / str(prefer_raw)
                with patch.object(AtomKVForward, "from_config", return_value=runner):
                    train.main(["--manifest", str(manifest), "--expert-file", str(base), "--atom-config", str(config),
                                "--judge-model", "judge-cross", "--no-direct-kv", str(prefer_raw).lower(),
                                "--device", "cpu", "--out", str(out), "--epochs", "1", "--rank", "2"])
                best = out / "best.pt"
                expected = {"raw_record": 2} if prefer_raw else {"raw_record": 1, "record": 1}
                for name in ("best.pt", "latest.pt"):
                    checkpoint = torch.load(out / name, weights_only=True)
                    self.assertEqual(checkpoint["judge_model"], "judge-cross")
                    self.assertEqual(checkpoint["metrics"]["train_sources"], expected)
                    self.assertEqual(checkpoint["metrics"]["val_sources"], expected)
                model = load_judge(best, expert, "cpu")
                self.assertIsInstance(model, JudgeCross)
                expected_z = load_judge(best, expert, "cpu", judge_model="judge-cross")(expert, data)
                torch.testing.assert_close(model(expert, sample), expected_z, rtol=0, atol=0)

            args = ["--atom-config", str(config), "--expert-file", str(base), "--judge-file", str(best),
                    "--device", "cpu", "--judge-model", "mc"]
            with patch.object(AtomKVForward, "from_config") as load, self.assertRaisesRegex(ValueError, "differs"):
                serve.main(args)
            load.assert_not_called()
            wrapper = serve.JudgedAtomPolicy(policy, model, expert)
            wrapper.update_obs(dict(obs, atom_l2_mc_v1={"remaining_steps": 15}))
            torch.set_rng_state(torch.load(raw, weights_only=True)["rng_state"]["cpu"])
            reply = wrapper.get_action()
            torch.testing.assert_close(reply["actions"][0], sample["candidate"], rtol=0, atol=0)
            self.assertAlmostEqual(reply["q_l2"], expected_z.sigmoid().item(), places=7)
