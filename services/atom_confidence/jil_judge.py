"""Unified inference loader and wallx adapter for 32-layer Atom JiL Judges.

Supports both:
  * ``atom-jil-v1`` (e.g. ``hidden=1024`` + ``SiLU`` readout: ``jinjing_mc2e/epoch_01_ema.pt``, ``4805``)
  * ``atom-jil-paper-gelu-v1`` (JiL Appendix S2 ``hidden=256`` + ``GELU`` readout: Two-Fold Paper ``4817/judge.pt``)

Hooks into ``atom_confidence.wallx.score_response`` via ``JilJudgeWrapper(model, layers, device)`` without
modifying the frozen Atom policy forward pass or requiring a 765 MB ``frozen_expert.pt`` export.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

FULL_LAYERS = tuple(range(3, 32, 4))
MODEL_SHA = "72fea6cf25d062bbf19968db360be85129d3600f664c63a7ca880369f9b1505d"
SUPPORTED_JIL_VERSIONS = frozenset({"atom-jil-v1", "atom-jil-paper-gelu-v1"})


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


@dataclass(frozen=True)
class Config:
    layers: int = 32
    full: tuple[int, ...] = FULL_LAYERS
    width: int = 1280
    ffn: int = 2560
    heads: int = 16
    kv_heads: int = 4
    head_dim: int = 256
    rank: int = 16
    alpha: float = 32.0
    hidden: int = 1024


@dataclass
class Capture:
    # kv layout: [batch, full_layers, 2 (k/v), kv_heads, tokens, head_dim]
    kv: torch.Tensor
    cond: torch.Tensor
    valid: torch.Tensor | None = None


class Adapter(nn.Module):
    def __init__(self, src: int, dst: int, cfg: Config):
        super().__init__()
        self.a = nn.Parameter(torch.empty(cfg.rank, src))
        self.b = nn.Parameter(torch.zeros(dst, cfg.rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = cfg.alpha / cfg.rank

    def forward(self, proj, x):
        y = proj(x)
        delta = F.linear(F.linear(x, self.a), self.b)
        return y + delta.to(y.dtype) * self.scale


def adaptive(norm, x, cond):
    modulation = norm.dense(cond)
    if modulation.ndim == 2:
        modulation = modulation[:, None]
    scale, shift, gate = modulation.chunk(3, -1)
    h = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + norm.eps)
    return (h * (1 + scale.float()) + shift.float()).to(x.dtype), gate.to(x.dtype)


def qk_norm(norm, x):
    y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + norm.eps)
    return (y * (1 + norm.weight.float())).to(x.dtype)


class JilJudge(nn.Module):
    """32-layer read-only token-gated LoRA Judge for Qwen3.5 Atom MoT."""

    def __init__(self, config: Config = Config(), *, activation: str = "silu"):
        super().__init__()
        self.cfg = config
        c = config
        _require(c.heads % c.kv_heads == 0 and c.rank > 0, "Invalid GQA/LoRA config")
        _require(activation in ("silu", "gelu"), f"Unsupported JiL readout activation: {activation}")
        self.activation = activation
        self.token = nn.Parameter(torch.empty(1, 1, c.width))
        nn.init.normal_(self.token, std=0.02)
        self.adapters = nn.ModuleList()
        for i in range(c.layers):
            mods = {
                "gate_up": Adapter(c.width, 2 * c.ffn, c),
                "down": Adapter(c.ffn, c.width, c),
            }
            if i in c.full:
                mods.update(
                    q=Adapter(c.width, 2 * c.heads * c.head_dim, c),
                    k=Adapter(c.width, c.kv_heads * c.head_dim, c),
                    v=Adapter(c.width, c.kv_heads * c.head_dim, c),
                    o=Adapter(c.heads * c.head_dim, c.width, c),
                )
            self.adapters.append(nn.ModuleDict(mods))
        act_layer = nn.GELU() if activation == "gelu" else nn.SiLU()
        self.head = nn.Sequential(
            nn.LayerNorm(c.width),
            nn.Linear(c.width, c.hidden),
            act_layer,
            nn.Linear(c.hidden, 1),
        )
        nn.init.zeros_(self.head[-1].bias)

    def attention(self, attn, mods, x, kv, mask):
        c = self.cfg
        n = len(x)
        q, gate = (
            mods["q"](attn.q_proj_action, x)
            .view(n, c.heads, 2 * c.head_dim)
            .chunk(2, -1)
        )
        q = qk_norm(attn.q_norm_action, q).reshape(n, c.kv_heads, -1, c.head_dim)
        own_k = mods["k"](attn.k_proj_action, x).view(n, c.kv_heads, 1, c.head_dim)
        own_k = qk_norm(attn.k_norm_action, own_k)
        own_v = mods["v"](attn.v_proj_action, x).view_as(own_k)
        k = torch.cat((kv[:, 0], own_k.to(kv.dtype)), dim=2)
        v = torch.cat((kv[:, 1], own_v.to(kv.dtype)), dim=2)
        scale = getattr(attn, "scaling", c.head_dim ** -0.5)
        y = F.scaled_dot_product_attention(
            q.to(kv.dtype), k, v, attn_mask=mask, dropout_p=0.0, scale=scale
        )
        y = y.reshape(n, 1, -1) * torch.sigmoid(gate.reshape(n, 1, -1))
        return mods["o"](attn.o_proj_action, y)

    def forward(self, layers, cap: Capture):
        c = self.cfg
        kv, cond = cap.kv.detach(), cap.cond.detach()
        _require(
            len(layers) == c.layers and kv.ndim == 6 and kv.size(1) == len(c.full),
            "bad tap",
        )
        x = self.token.expand(len(kv), 1, -1)
        mask = None
        if cap.valid is not None:
            mask = F.pad(cap.valid.bool(), (0, 1), value=True)[:, None, None, :]
        full_index = 0
        for i, (block, mods) in enumerate(zip(layers, self.adapters)):
            h, gate = adaptive(block.input_layernorm_action, x, cond)
            if i in c.full:
                h = self.attention(block.self_attn, mods, h, kv[:, full_index], mask)
                full_index += 1
            x = x + gate * h
            h, gate = adaptive(block.post_attention_layernorm_action, x, cond)
            mlp = block.mlp_action_expert
            g, up = mods["gate_up"](mlp.gate_up_proj, h).chunk(2, -1)
            x = x + gate * mods["down"](mlp.down_proj, F.silu(g) * up)
        with torch.autocast(x.device.type, enabled=False):
            return self.head(x[:, 0].float()).flatten()


def is_jil_checkpoint(blob: dict) -> bool:
    return isinstance(blob, dict) and blob.get("version") in SUPPORTED_JIL_VERSIONS


def load_jil_judge(path, device="cuda:0", *, expected_model_sha: str | None = MODEL_SHA):
    """Load either ``atom-jil-v1`` (1024/SiLU) or ``atom-jil-paper-gelu-v1`` (256/GELU)."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    version = blob.get("version")
    _require(version in SUPPORTED_JIL_VERSIONS, f"unexpected JiL judge version: {version!r}")
    meta = dict(blob.get("meta") or {})
    if expected_model_sha is not None:
        _require(meta.get("model_sha") == expected_model_sha, f"wrong model_sha: {meta.get('model_sha')}")
    cfg_dict = dict(blob["cfg"])
    cfg_dict["full"] = tuple(cfg_dict["full"])
    cfg = Config(**cfg_dict)
    _require(cfg.full == FULL_LAYERS and cfg.layers == 32, "unexpected 32-layer full-attention schedule")
    if version == "atom-jil-paper-gelu-v1":
        _require(cfg.hidden == 256, f"expected hidden=256 for paper GELU judge, got {cfg.hidden}")
        activation = "gelu"
    else:
        activation = "silu"
    model = JilJudge(cfg, activation=activation)
    model.load_state_dict(blob["judge"], strict=True)
    model = model.to(device).eval().requires_grad_(False)
    return model, meta, version


def sample_to_capture(sample: dict, device, *, dtype=torch.bfloat16) -> Capture:
    kv_list = sample["kv"]
    _require(len(kv_list) == len(FULL_LAYERS), f"expected 8 full layers, got {len(kv_list)}")
    dev = torch.device(device)
    use_dtype = dtype if dev.type == "cuda" else torch.float32
    kv = torch.stack(
        [torch.stack((k, v), dim=0) for k, v in kv_list], dim=0
    ).unsqueeze(0).to(device=dev, dtype=use_dtype, non_blocking=(dev.type == "cuda"))
    cond = sample["condition"]
    _require(cond.ndim == 1 and cond.numel() == 1280, f"unexpected condition shape {tuple(cond.shape)}")
    cond = cond.reshape(1, 1280).to(device=dev, dtype=use_dtype, non_blocking=(dev.type == "cuda"))
    return Capture(kv=kv, cond=cond, valid=None)


def build_jil_expert_stub(*, policy_id: str = "atom-118_100000-norefiner-jil", refiner: bool = False) -> dict:
    """Lightweight expert metadata dict for ``wallx.capture_decision`` when using live 32-layer JiL blocks."""
    _require(isinstance(policy_id, str) and bool(policy_id.strip()), "policy_id must be a non-empty string")
    _require(refiner is False, "32-layer JiL judges require refiner=False")
    return dict(
        format="atom-full-attention-v1",
        policy_id=policy_id,
        refiner=False,
        layer_ids=list(FULL_LAYERS),
        file_sha256="jil-live-32layer-backbone",
    )


def validate_atom_backbone_for_jil(atom_model) -> list:
    """Verify the loaded Qwen3.5 Atom backbone matches the 32-layer JiL MoT contract and return its layers."""
    vla_cfg = atom_model.config.vla_config
    _require(
        not vla_cfg.action_linear_attention
        and not vla_cfg.causal_action_attention_mask
        and vla_cfg.use_mot
        and vla_cfg.mlp_moe
        and vla_cfg.norm_moe
        and vla_cfg.use_adarms,
        "unsupported Atom architecture for 32-layer JiL judge",
    )
    layers = atom_model.model.language_model.layers
    _require(
        len(layers) == 32 and tuple(i for i, b in enumerate(layers) if b.layer_type == "full_attention") == FULL_LAYERS,
        "unexpected Atom 32-layer attention schedule",
    )
    return layers


class JilJudgeWrapper:
    """Adapts a 32-layer ``JilJudge`` to ``wallx.score_response``'s ``judge(expert, sample) -> scalar logit``."""

    def __init__(self, model: JilJudge, layers, device, *, version: str | None = None, meta: dict | None = None):
        self.model = model
        self.layers = layers
        self.device = torch.device(device)
        self.version = version
        self.meta = dict(meta or {})

    @torch.inference_mode()
    def __call__(self, expert, sample) -> torch.Tensor:
        if self.device.type == "cuda":
            cap = sample_to_capture(sample, self.device, dtype=torch.bfloat16)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = self.model(self.layers, cap)
        else:
            cap = sample_to_capture(sample, self.device, dtype=torch.float32)
            z = self.model(self.layers, cap)
        if z.shape != (1,) or not torch.isfinite(z).all().item():
            raise ValueError(f"non-finite or non-scalar JiL judge logit: {z}")
        return z[0].float()
