"""A single read-only judgment token on the full-attention layers of a Wall-X action expert."""
from __future__ import annotations

import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F


class LowRank(nn.Module):
    def __init__(self, weight, rank):
        super().__init__()
        out_dim, in_dim = weight.shape
        self.down = nn.Linear(in_dim, rank, bias=False)
        self.up = nn.Linear(rank, out_dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.up(self.down(x))


def linear(block, name, x):
    return F.linear(x, block[name + ".weight"], block.get(name + ".bias"))


def modulate(x, block, name, condition):
    scale, shift, gate = linear(block, name, condition).chunk(3, dim=-1)
    unit = F.rms_norm(x, (x.shape[-1],), eps=block[name + ".eps"])
    return unit * (1 + scale) + shift, gate


def _query(block, projected):
    dim = block["head_dim"]
    q, gate = projected.reshape(-1, 2 * dim).chunk(2, dim=-1)
    q = F.rms_norm(q, (dim,), 1 + block["qn.weight"], block["qn.eps"])
    return q, gate


def _attend(q, gate, k, v):
    # Share native KV across each group of queries without repeating the sequence.
    queries = q.reshape(k.shape[0], q.shape[0] // k.shape[0], q.shape[-1])
    attended = F.scaled_dot_product_attention(queries, k, v)
    return (attended.reshape_as(gate) * gate.sigmoid()).reshape(1, -1)


class _TokenJudge(nn.Module):
    """Read-only Atom blocks. Only the judgment token sees the adapters."""

    cross_attention = False

    def __init__(self, expert, action_shape, rank=16, alpha=32.0):
        super().__init__()
        if type(rank) is not int or rank < 1 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("rank and alpha must be positive")
        if len(action_shape) != 2 or any(type(n) is not int or n < 1 for n in action_shape):
            raise ValueError("expected normalized candidate shape [horizon, action_dim]")
        self.config = dict(rank=rank, alpha=alpha, action_shape=list(action_shape))
        self.scale = alpha / rank
        width = expert["blocks"][0]["q.weight"].shape[1]
        self.j0 = nn.Parameter(torch.empty(1, width))
        nn.init.normal_(self.j0, std=0.02)
        self.adapters = nn.ModuleList(
            nn.ModuleDict({name: LowRank(block[name + ".weight"], rank)
                           for name in ("q", "k", "v", "out", "gate_up", "down")})
            for block in expert["blocks"])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU())

    def _token(self, expert, sample):
        """Read one unpadded decision from the exact inference that produced its candidate."""
        if (sample["policy_id"] != expert["policy_id"] or sample["layer_ids"] != expert["layer_ids"]
                or sample["refiner"] != expert["refiner"]):
            raise ValueError("decision and frozen expert disagree on policy or layers")
        if len(sample["kv"]) != len(self.adapters) or len(expert["blocks"]) != len(self.adapters):
            raise ValueError("incomplete final-pass KV")
        # Both variants enforce the same decision contract, even when the readout
        # does not consume the candidate values or remaining step count.
        if list(sample["candidate"].shape) != self.config["action_shape"]:
            raise ValueError("unexpected candidate shape")
        remaining = sample["remaining_steps"]
        if type(remaining) is not int or remaining <= 0:
            raise ValueError("expected positive remaining native steps before execution")
        device = self.j0.device
        x = self.j0
        condition = sample["condition"].detach().to(device=device, dtype=x.dtype).reshape(1, -1)
        if self.cross_attention:
            mask = sample.get("context_mask")
            if mask is None:
                raise ValueError("judge-cross needs context_mask; update Atom hooks and replay the raw decision")
            if not torch.is_tensor(mask) or mask.dtype != torch.bool or mask.ndim != 1:
                raise ValueError("judge-cross requires a boolean context_mask [visible_tokens]")
            # The partition is identical for every full-attention layer of this decision.
            context = mask.nonzero().flatten().to(device)
            joint = (~mask).nonzero().flatten().to(device)
            if not context.numel() or not joint.numel():
                raise ValueError("context_mask must select both context and visual/action tokens")
        for block, adapters, (keys, values) in zip(expert["blocks"], self.adapters, sample["kv"]):
            # Frozen tensors are moved once by load_expert. Only this branch sees the adapter.
            def project(name, h):
                return linear(block, name, h) + self.scale * adapters[name](h)

            h, residual_gate = modulate(x, block, "pre", condition)
            dim = block["head_dim"]
            q, gate = _query(block, project("q", h))
            k = project("k", h).reshape(-1, 1, dim)
            k = F.rms_norm(k, (dim,), 1 + block["kn.weight"], block["kn.eps"])
            v = project("v", h).reshape_as(k)
            if (keys.ndim != 3 or keys.shape != values.shape or keys.shape[0] != k.shape[0]
                    or keys.shape[1] < 1 or keys.shape[-1] != dim or q.shape[0] % k.shape[0]):
                raise ValueError("expected KV [num_kv_heads, visible_tokens, head_dim]")
            # Native context/action keys already carry RoPE. The judge's own Q/K use the identity position.
            keys, values = keys.detach().to(k), values.detach().to(v)
            if self.cross_attention:
                if keys.shape[1] != mask.numel():
                    raise ValueError("context_mask must align with every unpadded KV layer")
                context_k, context_v = keys.index_select(1, context), values.index_select(1, context)
                keys, values = keys.index_select(1, joint), values.index_select(1, joint)
            k, v = torch.cat((keys, k), dim=1), torch.cat((values, v), dim=1)
            x = x + residual_gate * project("out", _attend(q, gate, k, v))
            if self.cross_attention:
                # Atom has no separate Kairos cross block. Reuse frozen Q/O with the
                # native context K/V, without LoRA or self KV on this second read.
                h = F.rms_norm(x, (x.shape[-1],), eps=block["post.eps"])
                q, gate = _query(block, linear(block, "q", h))
                x = x + linear(block, "out", _attend(q, gate, context_k, context_v))
            h, residual_gate = modulate(x, block, "post", condition)
            gate, up = project("gate_up", h).chunk(2, dim=-1)
            x = x + residual_gate * project("down", F.silu(gate) * up)
        return x


class MCJudge(_TokenJudge):
    """Original L2 readout, including the normalized action and remaining steps."""

    def __init__(self, expert, action_shape, rank=16, alpha=32.0):
        super().__init__(expert, action_shape, rank, alpha)
        width = self.j0.shape[-1]
        self.readout = nn.Sequential(nn.Linear(width + math.prod(action_shape) + 1, width),
                                     nn.SiLU(), nn.Linear(width, 1))

    def forward(self, expert, sample):
        x = self._token(expert, sample)
        action, remaining = sample["candidate"], sample["remaining_steps"]
        features = torch.cat((self.head(x), action.detach().to(x).reshape(1, -1),
                              x.new_tensor([[math.log1p(remaining)]])), dim=-1)
        return self.readout(features).reshape(())


class JudgeCross(_TokenJudge):
    """JiL-style split attention and a token-only success head on the Atom expert."""

    cross_attention = True

    def __init__(self, expert, action_shape, rank=16, alpha=32.0):
        super().__init__(expert, action_shape, rank, alpha)
        self.head.append(nn.Linear(self.j0.shape[-1], 1))
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, expert, sample):
        return self.head(self._token(expert, sample)).reshape(())


JUDGE_MODELS = {"mc": MCJudge, "judge-cross": JudgeCross}


def build_judge(judge_model, expert, **config):
    if judge_model not in JUDGE_MODELS:
        raise ValueError(f"unknown Judge model: {judge_model!r}")
    return JUDGE_MODELS[judge_model](expert, **config)


def load_expert(path, device, *, expected_policy_id=None):
    with open(path, "rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
        source.seek(0)
        expert = torch.load(source, map_location="cpu", weights_only=True)
    expert["file_sha256"] = digest.hexdigest()
    if expert.get("format") != "atom-full-attention-v1":
        raise ValueError("unrecognized frozen expert export")
    if expected_policy_id is not None and expert["policy_id"] != expected_policy_id:
        raise ValueError("frozen expert does not match the active Atom checkpoint/protocol")
    for block in expert["blocks"]:
        for key, value in block.items():
            if isinstance(value, torch.Tensor):
                block[key] = value.detach().to(device=device, dtype=torch.float32)
    return expert


def load_judge(path, expert, device, *, judge_model=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    # Legacy MC and EMA checkpoints predate the architecture field.
    saved_model = checkpoint.get("judge_model", "mc")
    bound = (saved_model == "judge-cross" or checkpoint.get("format") == "atom-l2-judge-ema-v1"
             or "expert_sha256" in checkpoint)
    if bound and (not expert.get("file_sha256") or checkpoint.get("expert_sha256") != expert["file_sha256"]):
        raise ValueError("Judge checkpoint requires its matching frozen expert export")
    if (checkpoint.get("format") not in {"atom-l2-mc-v1", "atom-l2-judge-ema-v1"}
            or checkpoint["policy_id"] != expert["policy_id"]
            or checkpoint["layer_ids"] != expert["layer_ids"] or checkpoint["refiner"] != expert["refiner"]):
        raise ValueError("judge checkpoint does not match the frozen expert")
    if judge_model is not None and judge_model != saved_model:
        raise ValueError(f"requested Judge model {judge_model!r} differs from checkpoint {saved_model!r}")
    judge = build_judge(saved_model, expert, **checkpoint["config"])
    judge.load_state_dict(checkpoint["state"])
    return judge.to(device).eval()
