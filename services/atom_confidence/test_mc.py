"""CPU contract tests. Run in the isolated model environment with services on PYTHONPATH."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch
from torch import nn

from .judge import MCJudge, load_expert, load_judge
from .train import read_manifest, train
from .wallx import (begin_pass, capture_decision, export_expert, finish_candidate, infer_with_judge,
                    observe_kv, write_decision)


def layer_fixture():
    def norm(size):
        return SimpleNamespace(dense=nn.Linear(3, 3 * size), eps=1e-6)

    attn = SimpleNamespace(layer_idx=1, head_dim=2, q_proj_action=nn.Linear(4, 8),
                           k_proj_action=nn.Linear(4, 2), v_proj_action=nn.Linear(4, 2),
                           o_proj_action=nn.Linear(4, 4),
                           q_norm_action=nn.RMSNorm(2, eps=1e-6), k_norm_action=nn.RMSNorm(2, eps=1e-6))
    mlp = SimpleNamespace(gate_up_proj=nn.Linear(4, 12), down_proj=nn.Linear(6, 4), hidden_act="silu")
    return SimpleNamespace(layer_type="full_attention", self_attn=attn, mlp_action_expert=mlp,
                           input_layernorm_action=norm(4), post_attention_layernorm_action=norm(4))


class MCJudgeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.layer = layer_fixture()
        self.expert = export_expert([SimpleNamespace(layer_type="linear_attention"), self.layer],
                                    policy_id="fixture-ckpt/protocol", refiner=False)
        self.attn = self.layer.self_attn
        self.keys = torch.randn(1, 1, 3, 2, requires_grad=True)
        self.candidate = torch.randn(1, 2, 3, requires_grad=True)
        self.judge = MCJudge(self.expert, [2, 3], rank=2)

    def infer(self, obs):
        self.assertNotIn("atom_mc_v1", obs)
        for scale in (2, 1):
            begin_pass(torch.ones(1, 3), torch.tensor([[1, 0, 1]]))
            observe_kv(self.attn, self.keys * scale, self.keys * scale)
        finish_candidate(self.candidate)
        return {"actions": self.candidate}

    def test_trainable_token_and_read_only_last_pass(self):
        with capture_decision(self.expert, 15) as cap:
            self.infer({})
        sample = cap["sample"]
        torch.testing.assert_close(sample["kv"][0][0], self.keys[0, :, [0, 2]])
        self.judge(self.expert, sample).backward()
        self.assertGreater(self.judge.j0.grad.abs().sum().item(), 0)
        self.assertGreater(self.judge.adapters[0]["v"].up.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(self.candidate.grad)
        self.assertIsNone(self.keys.grad)
        self.assertIsNone(self.attn.q_proj_action.weight.grad)
        bare = infer_with_judge(self.infer, {}, self.judge, self.expert)
        scored = infer_with_judge(self.infer, {"atom_mc_v1": {"remaining_steps": 15}}, self.judge, self.expert)
        self.assertIs(scored["actions"], bare["actions"])
        self.assertAlmostEqual(scored["q_l3"], self.judge(self.expert, sample).sigmoid().item(), places=7)
        self.assertNotIn("q_l3", bare)

    def test_scoring_rejects_nonfinite_logits_before_sigmoid(self):
        request = {"atom_mc_v1": {"remaining_steps": 15}}
        for value in (float("inf"), float("-inf"), float("nan")):
            with self.subTest(logit=value):
                judge = Mock(return_value=torch.tensor(value))
                with self.assertRaisesRegex(ValueError, "non-finite Atom MC logit"):
                    infer_with_judge(self.infer, request, judge, self.expert)

        for value, probability in ((1000., 1.), (-1000., 0.), (0., .5)):
            with self.subTest(logit=value):
                judge = Mock(return_value=torch.tensor(value))
                result = infer_with_judge(self.infer, request, judge, self.expert)
                self.assertEqual(result["q_l3"], probability)

    def test_rejects_missing_capture_and_mismatched_refiner(self):
        with self.assertRaisesRegex(ValueError, "no complete"):
            infer_with_judge(lambda _: {}, {"atom_mc_v1": {"remaining_steps": 1}}, self.judge, self.expert)
        with capture_decision(dict(self.expert, refiner=True), 15):
            with self.assertRaisesRegex(ValueError, "refiner"):
                self.infer({})

    def test_mc_fit_reload_split_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "frozen.pt"
            torch.save(self.expert, base)
            rows = []
            for i in range(4):
                ep = f"ep-{i}"
                with capture_decision(self.expert, i + 1) as cap:
                    self.infer({})
                file = root / (ep + ".pt")
                write_decision(file, cap, episode_id=ep, index=0)
                with self.assertRaises(FileExistsError):
                    write_decision(file, cap, episode_id=ep, index=0)
                rows.append(dict(episode_id=ep, case_id=ep, split="train" if i < 2 else "val",
                                 policy_id=self.expert["policy_id"], controller="atom_only", scored_episode=True,
                                 task_success=bool(i % 2), decisions=[file.name]))
            manifest = root / "episodes.jsonl"
            def save(records):
                manifest.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
            save(rows)
            checkpoint = train(manifest=manifest, expert_file=base, out=root / "run", device="cpu",
                               epochs=1, batch_size=2, lr=.01, rank=2, alpha=4., seed=0)
            expert = load_expert(base, "cpu")
            loaded = load_judge(checkpoint, expert, "cpu")
            self.assertTrue(0 < loaded(expert, cap["sample"]).sigmoid().item() < 1)
            self.assertEqual(torch.load(checkpoint, weights_only=True)["metrics"]["val_decisions"], 2)
            for change in (dict(case_id="ep-0"), dict(controller="auriga"), dict(scored_episode=False)):
                invalid = deepcopy(rows)
                invalid[2].update(change)
                save(invalid)
                with self.assertRaises(ValueError):
                    read_manifest(manifest, self.expert["policy_id"])
