"""CPU contract tests. Run in the isolated model environment with services on PYTHONPATH."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from .judge import MCJudge, load_expert, load_judge
from .train import read_manifest, train, validate
from .wallx import (begin_pass, capture_decision, export_expert, export_policy_expert, finish_candidate, infer_policy, infer_with_judge,
                    observe_kv, write_decision)

L2 = "Place the red apple in the basket."
OBS = dict(instruction=L2, sub_tasks=[L2], omit_global_task=True)
SCORE_REQUEST = {**OBS, "atom_l2_mc_v1": {"remaining_steps": 15}}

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
        self.assertNotIn("atom_l2_mc_v1", obs)
        for scale in (2, 1):
            begin_pass(torch.ones(1, 3), torch.tensor([[1, 0, 1]]))
            observe_kv(self.attn, self.keys * scale, self.keys * scale)
        finish_candidate(self.candidate)
        return {"actions": self.candidate}

    def test_trainable_token_and_read_only_last_pass(self):
        with capture_decision(self.expert, 15, OBS) as cap:
            self.infer(OBS)
        sample = cap["sample"]
        torch.testing.assert_close(sample["kv"][0][0], self.keys[0, :, [0, 2]])
        self.judge(self.expert, sample).backward()
        self.assertGreater(self.judge.j0.grad.abs().sum().item(), 0)
        self.assertGreater(self.judge.adapters[0]["v"].up.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(self.candidate.grad)
        self.assertIsNone(self.keys.grad)
        self.assertIsNone(self.attn.q_proj_action.weight.grad)
        bare = infer_with_judge(self.infer, {}, self.judge, self.expert)
        scored = infer_with_judge(self.infer, SCORE_REQUEST, self.judge, self.expert)
        self.assertIs(scored["actions"], bare["actions"])
        self.assertAlmostEqual(scored["q_l2"], self.judge(self.expert, sample).sigmoid().item(), places=7)
        self.assertNotIn("q_l2", bare)

    def test_scoring_rejects_nonfinite_logits_before_sigmoid(self):
        request = SCORE_REQUEST
        for value in (float("inf"), float("-inf"), float("nan")):
            with self.subTest(logit=value):
                judge = Mock(return_value=torch.tensor(value))
                with self.assertRaisesRegex(ValueError, "non-finite Atom MC logit"):
                    infer_with_judge(self.infer, request, judge, self.expert)

        for value, probability in ((1000., 1.), (-1000., 0.), (0., .5)):
            with self.subTest(logit=value):
                judge = Mock(return_value=torch.tensor(value))
                result = infer_with_judge(self.infer, request, judge, self.expert)
                self.assertEqual(result["q_l2"], probability)

    def test_rejects_missing_capture_and_mismatched_refiner(self):
        with self.assertRaisesRegex(ValueError, "no complete"):
            infer_with_judge(lambda _: {}, SCORE_REQUEST, self.judge, self.expert)
        with capture_decision(dict(self.expert, refiner=True), 15, OBS):
            with self.assertRaisesRegex(ValueError, "refiner"):
                self.infer(OBS)

    def test_reject_legacy_request_and_mixed_prompts_before_forward(self):
        infer = Mock()
        for change in (dict(atom_mc_v1={}), dict(instruction="Finish the whole task"),
                       dict(sub_tasks=[]), dict(atom_task={"left": "hold"}),
                       dict(atom_task_sequence=[{"left": "hold"}]), dict(omit_global_task=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                infer_with_judge(infer, {**SCORE_REQUEST, **change}, self.judge, self.expert)
        infer.assert_not_called()

    def test_as_sent_scores_the_candidate_from_the_original_hierarchical_prompt(self):
        levels = dict(instruction="Pack the box", sub_tasks=["Place the cup"], omit_global_task=False,
                      atom_task={"left": "Grasp the cup", "right": None})
        request = dict(levels, atom_l2_mc_v1={"remaining_steps": 15, "prompt": "as_sent"})
        infer = Mock(wraps=self.infer)
        result = infer_with_judge(infer, request, self.judge, self.expert)
        infer.assert_called_once_with(levels)
        self.assertIs(result["actions"], self.candidate)
        self.assertTrue(0 <= result["q_l2"] <= 1)

    def test_step8000_service_refuses_unscored_candidates(self):
        from .serve_70k import JudgedAtomPolicy
        native = Mock()
        service = JudgedAtomPolicy(native, self.judge, self.expert)
        service.update_obs({**OBS, "atom_l2_mc_v1": {"prompt": "as_sent", "remaining_steps": 16}})
        with self.assertRaisesRegex(ValueError, "requires an as_sent"):
            service.update_obs(OBS)
        with self.assertRaisesRegex(ValueError, "missing current"):
            service.get_action()
        native.get_action.assert_not_called()
        self.assertFalse(service.supports_batch_infer)

    def test_mc_checkpoint_binds_the_exact_expert_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save(self.expert, root / "expert.pt")
            expert = load_expert(root / "expert.pt", "cpu")
            checkpoint = dict(format="atom-l2-mc-v1", policy_id=expert["policy_id"],
                              layer_ids=expert["layer_ids"], refiner=expert["refiner"],
                              config=self.judge.config, state=self.judge.state_dict(),
                              expert_sha256=expert["file_sha256"])
            torch.save(checkpoint, root / "judge.pt")
            self.assertIsInstance(load_judge(root / "judge.pt", expert, "cpu"), MCJudge)
            with self.assertRaisesRegex(ValueError, "differs from checkpoint"):
                load_judge(root / "judge.pt", expert, "cpu", judge_model="judge-cross")
            with self.assertRaisesRegex(ValueError, "matching frozen expert"):
                load_judge(root / "judge.pt", {**expert, "file_sha256": "another-export"}, "cpu")

    def test_native_policy_entry_and_unsupported_rtc(self):
        layers = [SimpleNamespace(layer_type="linear_attention"), self.layer]
        model = SimpleNamespace(language_model=SimpleNamespace(layers=layers))
        wrapper = SimpleNamespace(model_type="qwen3_5", model=SimpleNamespace(training=False, model=model))
        policy = Mock(model=wrapper)
        policy.server_capabilities.return_value = ("omit_global_task",)
        policy.policy_meta.return_value = {"refiner_enabled": False}
        frozen = export_policy_expert(policy, policy_id=self.expert["policy_id"])
        torch.testing.assert_close(frozen["blocks"][0]["q.weight"], self.expert["blocks"][0]["q.weight"])
        policy.get_action.side_effect = lambda: self.infer(OBS)
        with capture_decision(frozen, 15, OBS) as capture:
            result = infer_policy(policy, OBS)
        self.assertIs(result["actions"], self.candidate)
        self.assertEqual(capture["sample"]["subtask"], L2)
        policy.update_obs.assert_called_once_with(OBS)
        with capture_decision(frozen, 15, OBS), self.assertRaisesRegex(ValueError, "RTC"):
            begin_pass(torch.ones(1, 3), None, rtc=True)
        policy.server_capabilities.return_value = ()
        with self.assertRaisesRegex(ValueError, "L2-only"):
            export_policy_expert(policy, policy_id="policy")

    def test_mc_fit_reload_split_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp, patch(f"{train.__module__}.oss_checkpoint_root", return_value=Path(tmp)):
            root = Path(tmp)
            base = root / "frozen.pt"
            torch.save(self.expert, base)
            rows = []
            for i in range(4):
                ep = f"ep-{i}"
                with capture_decision(self.expert, i + 1, OBS) as cap:
                    self.infer(OBS)
                file = root / (ep + ".pt")
                write_decision(file, cap, episode_id=ep, subtask_id="s1", index=0)
                with self.assertRaises(FileExistsError):
                    write_decision(file, cap, episode_id=ep, subtask_id="s1", index=0)
                rows.append(dict(episode_id=ep, case_id=ep, split="train" if i < 2 else "val",
                                 policy_id=self.expert["policy_id"], controller="atom_only", subtask_id="s1",
                                 subtask=L2, scored_subtask=True, subtask_success=bool(i % 2),
                                 decisions=[dict(index=0, record=file.name)]))
            manifest = root / "episodes.jsonl"
            def save(records):
                manifest.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
            save(rows)
            with self.assertRaisesRegex(ValueError, "non-finite validation logit"):
                validate(Mock(return_value=torch.tensor(float("inf"))), self.expert,
                         read_manifest(manifest, self.expert["policy_id"])["val"])
            checkpoint = train(manifest=manifest, expert_file=base, out=root / "run", device="cpu",
                               epochs=1, batch_size=2, lr=.01, rank=2, alpha=4., seed=0)
            expert = load_expert(base, "cpu")
            loaded = load_judge(checkpoint, expert, "cpu")
            self.assertTrue(0 < loaded(expert, cap["sample"]).sigmoid().item() < 1)
            self.assertEqual(torch.load(checkpoint, weights_only=True)["metrics"]["val_decisions"], 2)
            blob = torch.load(checkpoint, weights_only=True)
            blob["format"] = "atom-l3-mc-v1"
            torch.save(blob, root / "old.pt")
            with self.assertRaises(ValueError):
                load_judge(root / "old.pt", expert, "cpu")
            for change in (dict(case_id="ep-0"), dict(controller="auriga"), dict(scored_subtask=False)):
                invalid = deepcopy(rows)
                invalid[2].update(change)
                save(invalid)
                with self.assertRaises(ValueError):
                    read_manifest(manifest, self.expert["policy_id"])
