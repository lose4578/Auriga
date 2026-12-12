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


class MCJudge(nn.Module):
    """One logit per candidate. Frozen expert tensors are separate from the optimizer and checkpoint."""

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
        # Include the final normalized action in temporal order, and the public remaining native steps.
        self.readout = nn.Sequential(nn.Linear(width + math.prod(action_shape) + 1, width),
                                     nn.SiLU(), nn.Linear(width, 1))

    def forward(self, expert, sample):
        """Read one unpadded decision from the exact inference that produced its candidate."""
        if (sample["policy_id"] != expert["policy_id"] or sample["layer_ids"] != expert["layer_ids"]
                or sample["refiner"] != expert["refiner"]):
            raise ValueError("decision and frozen expert disagree on policy or layers")
        if len(sample["kv"]) != len(self.adapters) or len(expert["blocks"]) != len(self.adapters):
            raise ValueError("incomplete final-pass KV")
        action = sample["candidate"]
        if list(action.shape) != self.config["action_shape"]:
            raise ValueError("unexpected candidate shape")
        remaining = sample["remaining_steps"]
        if type(remaining) is not int or remaining <= 0:
            raise ValueError("expected positive remaining native steps before execution")
        device = self.j0.device
        x = self.j0
        condition = sample["condition"].detach().to(device=device, dtype=x.dtype).reshape(1, -1)
        for block, adapters, (keys, values) in zip(expert["blocks"], self.adapters, sample["kv"]):
            # Frozen tensors are moved once by load_expert. Only this branch sees the adapter.
            def project(name, h):
                return linear(block, name, h) + self.scale * adapters[name](h)

            h, residual_gate = modulate(x, block, "pre", condition)
            dim = block["head_dim"]
            q, gate = project("q", h).reshape(-1, 2 * dim).chunk(2, dim=-1)
            q = F.rms_norm(q, (dim,), 1 + block["qn.weight"], block["qn.eps"])
            k = project("k", h).reshape(-1, 1, dim)
            k = F.rms_norm(k, (dim,), 1 + block["kn.weight"], block["kn.eps"])
            v = project("v", h).reshape_as(k)
            if (keys.ndim != 3 or keys.shape != values.shape or keys.shape[0] != k.shape[0]
                    or keys.shape[1] < 1 or keys.shape[-1] != dim or q.shape[0] % k.shape[0]):
                raise ValueError("expected KV [num_kv_heads, visible_tokens, head_dim]")
            # Native context/action keys already carry RoPE. The judge's own Q/K use the identity position.
            k = torch.cat((keys.detach().to(k), k), dim=1)
            v = torch.cat((values.detach().to(v), v), dim=1)
            groups = q.shape[0] // k.shape[0]
            # Group the queries so the long native KV sequence is shared across GQA heads.
            attended = F.scaled_dot_product_attention(q.reshape(k.shape[0], groups, dim), k, v)
            attended = attended.reshape_as(gate) * gate.sigmoid()
            x = x + residual_gate * project("out", attended.reshape(1, -1))
            h, residual_gate = modulate(x, block, "post", condition)
            gate, up = project("gate_up", h).chunk(2, dim=-1)
            x = x + residual_gate * project("down", F.silu(gate) * up)
        features = torch.cat((self.head(x), action.detach().to(x).reshape(1, -1),
                              x.new_tensor([[math.log1p(remaining)]])), dim=-1)
        return self.readout(features).reshape(())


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


def load_judge(path, expert, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if ((checkpoint.get("format") == "atom-l2-judge-ema-v1" or "expert_sha256" in checkpoint)
            and (not expert.get("file_sha256") or checkpoint.get("expert_sha256") != expert["file_sha256"])):
        raise ValueError("Judge checkpoint requires its matching frozen expert export")
    if (checkpoint.get("format") not in {"atom-l2-mc-v1", "atom-l2-judge-ema-v1"}
            or checkpoint["policy_id"] != expert["policy_id"]
            or checkpoint["layer_ids"] != expert["layer_ids"] or checkpoint["refiner"] != expert["refiner"]):
        raise ValueError("judge checkpoint does not match the frozen expert")
    judge = MCJudge(expert, **checkpoint["config"])
    judge.load_state_dict(checkpoint["state"])
    return judge.to(device).eval()
