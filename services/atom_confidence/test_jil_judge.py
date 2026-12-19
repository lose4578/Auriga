"""Unit tests for unified 32-layer JiL Judge loader (atom-jil-v1 1024/SiLU + atom-jil-paper-gelu-v1 256/GELU)."""
from pathlib import Path
import tempfile

import pytest
import torch
from torch import nn

from atom_confidence import wallx
from atom_confidence.jil_judge import (
    Config,
    FULL_LAYERS,
    JilJudge,
    JilJudgeWrapper,
    MODEL_SHA,
    build_jil_expert_stub,
    is_jil_checkpoint,
    load_jil_judge,
)


class _TinyRMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = 1e-6


class _TinyAdaNorm(nn.Module):
    def __init__(self, cond_dim: int, width: int):
        super().__init__()
        self.dense = nn.Linear(cond_dim, 3 * width)
        self.eps = 1e-6


class _TinyMLP(nn.Module):
    def __init__(self, width: int, ffn: int):
        super().__init__()
        self.gate_up_proj = nn.Linear(width, 2 * ffn, bias=False)
        self.down_proj = nn.Linear(ffn, width, bias=False)


class _TinySelfAttn(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.q_proj_action = nn.Linear(cfg.width, 2 * cfg.heads * cfg.head_dim, bias=False)
        self.k_proj_action = nn.Linear(cfg.width, cfg.kv_heads * cfg.head_dim, bias=False)
        self.v_proj_action = nn.Linear(cfg.width, cfg.kv_heads * cfg.head_dim, bias=False)
        self.o_proj_action = nn.Linear(cfg.heads * cfg.head_dim, cfg.width, bias=False)
        self.q_norm_action = _TinyRMSNorm(cfg.head_dim)
        self.k_norm_action = _TinyRMSNorm(cfg.head_dim)
        self.scaling = cfg.head_dim ** -0.5


class _TinyBlock(nn.Module):
    def __init__(self, idx: int, cfg: Config):
        super().__init__()
        self.layer_type = "full_attention" if idx in cfg.full else "linear_attention"
        self.input_layernorm_action = _TinyAdaNorm(cfg.width, cfg.width)
        self.post_attention_layernorm_action = _TinyAdaNorm(cfg.width, cfg.width)
        self.mlp_action_expert = _TinyMLP(cfg.width, cfg.ffn)
        if idx in cfg.full:
            self.self_attn = _TinySelfAttn(cfg)


@pytest.mark.parametrize(
    ("version", "hidden", "expected_act"),
    [
        ("atom-jil-v1", 1024, nn.SiLU),
        ("atom-jil-paper-gelu-v1", 256, nn.GELU),
    ],
)
def test_jil_judge_roundtrip_and_wallx_scoring(version, hidden, expected_act):
    cfg = Config(hidden=hidden)
    act_name = "gelu" if version == "atom-jil-paper-gelu-v1" else "silu"
    judge = JilJudge(cfg, activation=act_name)
    assert isinstance(judge.head[2], expected_act)

    blob = {
        "version": version,
        "cfg": {
            "layers": cfg.layers,
            "full": list(cfg.full),
            "width": cfg.width,
            "ffn": cfg.ffn,
            "heads": cfg.heads,
            "kv_heads": cfg.kv_heads,
            "head_dim": cfg.head_dim,
            "rank": cfg.rank,
            "alpha": cfg.alpha,
            "hidden": cfg.hidden,
        },
        "judge": judge.state_dict(),
        "meta": {"model_sha": MODEL_SHA, "epoch": 4},
    }
    assert is_jil_checkpoint(blob)

    with tempfile.TemporaryDirectory() as td:
        pt_path = Path(td) / "judge.pt"
        torch.save(blob, pt_path)
        loaded, meta, loaded_ver = load_jil_judge(pt_path, device="cpu")
        assert loaded_ver == version
        assert meta["model_sha"] == MODEL_SHA
        assert isinstance(loaded.head[2], expected_act)

    torch.manual_seed(0)
    layers = nn.ModuleList([_TinyBlock(i, cfg) for i in range(cfg.layers)]).eval()
    expert = build_jil_expert_stub(policy_id="test-jil-policy")
    wrapper = JilJudgeWrapper(loaded, layers, "cpu", version=loaded_ver, meta=meta)
    sample = {
        "policy_id": expert["policy_id"],
        "layer_ids": expert["layer_ids"],
        "refiner": False,
        "condition": torch.randn(cfg.width),
        "kv": [(torch.randn(cfg.kv_heads, 12, cfg.head_dim), torch.randn(cfg.kv_heads, 12, cfg.head_dim)) for _ in FULL_LAYERS],
        "candidate": torch.randn(32, 26),
        "remaining_steps": 120,
        "subtask": "Pick up the red mug.",
    }
    scored = wallx.score_response({"actions": [[0.0] * 26]}, wrapper, expert, {"sample": sample, "ode_vel_cv": 0.42})
    assert 0.0 <= scored["q_l2"] <= 1.0
    assert scored["ode_vel_cv"] == pytest.approx(0.42)


@pytest.mark.parametrize(
    ("ckpt_path", "expected_ver", "expected_hidden"),
    [
        ("/oss/jinjing/jil100k-paper-20261218/runs/4817/train/full/judge.pt", "atom-jil-paper-gelu-v1", 256),
        ("/oss/myx/MODELS/confidence/jinjing_mc2e_100k_20261218_r1/epoch_01_ema.pt", "atom-jil-v1", 1024),
    ],
)
def test_load_real_oss_jil_checkpoints_if_mounted(ckpt_path, expected_ver, expected_hidden):
    p = Path(ckpt_path)
    if not p.is_file():
        pytest.skip(f"{ckpt_path} not mounted on this host")
    model, meta, ver = load_jil_judge(p, device="cpu")
    assert ver == expected_ver
    assert model.cfg.hidden == expected_hidden
    assert meta["model_sha"] == MODEL_SHA
