"""Focused CPU checks for the L3 MC judge diagram, with synthetic decisions."""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from .judge import MCJudge
from .test_mc import layer_fixture
from .train import read_manifest, read_sample
from .wallx import capture_decision, begin_pass, export_expert, finish_candidate, observe_kv, write_decision


class DiagramTests(unittest.TestCase):
    def test_attention_readout_and_mc_update(self):
        torch.manual_seed(17)
        layers = [layer_fixture(), layer_fixture()]
        head_dim, kv_heads, query_heads = 2, 2, 4
        for i, layer in enumerate(layers):
            attn = layer.self_attn
            attn.layer_idx = i
            attn.q_proj_action = nn.Linear(4, 2 * query_heads * head_dim)
            attn.k_proj_action = nn.Linear(4, kv_heads * head_dim)
            attn.v_proj_action = nn.Linear(4, kv_heads * head_dim)
            attn.o_proj_action = nn.Linear(query_heads * head_dim, 4)
        expert = export_expert(layers, policy_id="diagram-fixture", refiner=False)
        model = MCJudge(expert, [2, 3], rank=2)
        candidate = torch.tensor([[[11., 12., 13.], [21., 22., 23.]]], requires_grad=True)
        with capture_decision(expert, 31) as capture:
            begin_pass(torch.tensor([[.2, -.1, .7]]), torch.tensor([[1, 0, 1]]))
            for layer in layers:
                keys = torch.randn(1, kv_heads, 3, head_dim, requires_grad=True)
                observe_kv(layer.self_attn, keys, torch.randn_like(keys))
            finish_candidate(candidate)

        # Compare every native grouped-query attention output to an explicit
        # softmax for each query head against only its assigned KV head.
        sdpa = F.scaled_dot_product_attention

        def checked_attention(q, k, v):
            result = sdpa(q, k, v)
            expected = torch.stack([
                torch.stack([((k[i] @ query / math.sqrt(head_dim)).softmax(0) @ v[i])
                             for query in q[i]]) for i in range(kv_heads)
            ])
            torch.testing.assert_close(result, expected)
            return result

        readout_inputs = []
        handle = model.readout[0].register_forward_pre_hook(
            lambda module, args: readout_inputs.append(args[0].detach().clone()))
        try:
            with patch.object(F, "scaled_dot_product_attention", side_effect=checked_attention) as attention:
                z = model(expert, capture["sample"])
        finally:
            handle.remove()
        self.assertEqual(attention.call_count, len(layers))
        self.assertEqual(z.shape, torch.Size([]))
        expected_tail = torch.tensor([11., 12., 13., 21., 22., 23., math.log1p(31)])
        torch.testing.assert_close(readout_inputs[0][0, 4:], expected_tail)
        self.assertEqual(readout_inputs[0].shape, (1, 4 + len(expected_tail)))

        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path = Path(tmp) / "0.pt"
            write_decision(path, capture, episode_id="ep", index=0)
            from_disk = read_sample((path, "ep", 0, True))
            torch.testing.assert_close(model(expert, from_disk), z.detach(), rtol=0, atol=0)

        initial = {name: p.detach().clone() for name, p in model.named_parameters()}
        expert_weights = [block["q.weight"].clone() for block in expert["blocks"]]
        loss = F.binary_cross_entropy_with_logits(z, torch.ones_like(z))
        loss.backward()
        torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=0.).step()
        changed = {name for name, p in model.named_parameters() if not torch.equal(initial[name], p)}
        self.assertIn("j0", changed)
        for i, block in enumerate(expert["blocks"]):
            self.assertTrue(any(name.startswith(f"adapters.{i}.") for name in changed))
            torch.testing.assert_close(block["q.weight"], expert_weights[i], rtol=0, atol=0)
            self.assertIsNone(layers[i].self_attn.q_proj_action.weight.grad)
        self.assertTrue(any(name.startswith("head.") for name in changed))
        self.assertTrue(any(name.startswith("readout.") for name in changed))
        self.assertIsNone(candidate.grad)

    def test_terminal_label_reaches_each_listed_decision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for ep, split, outcome in (("success", "train", True), ("failure", "val", False)):
                paths = []
                for idx in range(2):
                    path = root / ep / f"{idx}.pt"
                    sample = dict(policy_id="fixture", layer_ids=[0], refiner=False,
                                  kv=[(torch.zeros(1, 1, 2), torch.zeros(1, 1, 2))],
                                  candidate=torch.zeros(2, 3), condition=torch.zeros(3), remaining_steps=2 - idx)
                    write_decision(path, {"sample": sample}, episode_id=ep, index=idx)
                    paths.append(path.relative_to(root).as_posix())
                rows.append(dict(episode_id=ep, case_id=ep, split=split, policy_id="fixture",
                                 controller="atom_only", scored_episode=True, task_success=outcome, decisions=paths))
            manifest = root / "episodes.jsonl"
            manifest.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            entries = read_manifest(manifest, "fixture")
            for split, label in (("train", True), ("val", False)):
                actual = [(read_sample(entry)["index"], entry[-1]) for entry in entries[split]]
                self.assertEqual(actual, [(0, label), (1, label)])


if __name__ == "__main__":
    unittest.main()
