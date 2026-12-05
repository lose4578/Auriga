"""Bindings for the Qwen3.5 Wall-X MoT cached sampler. Hooks never write to model tensors."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def export_expert(layers, *, policy_id, refiner):
    """Export the frozen action projections used on the final pass, from the loaded policy."""
    if not isinstance(policy_id, str) or not policy_id.strip() or type(refiner) is not bool:
        raise ValueError("provide the frozen policy/protocol identifier and final-pass refiner setting")
    suffix = "_refiner" if refiner else ""
    ids, blocks = [], []
    for idx, layer in enumerate(layers):
        if layer.layer_type == "linear_attention":
            continue
        if layer.layer_type != "full_attention":
            raise ValueError(f"unsupported action mixer in layer {idx}")
        attn = layer.self_attn
        mlp = getattr(layer, "mlp_action_expert" + suffix)
        if mlp.hidden_act not in ("silu", "swish") or attn.layer_idx != idx:
            raise ValueError("expected Wall-X SiLU action expert in native layer order")
        block = {"head_dim": attn.head_dim}
        modules = {k: getattr(attn, k + "_proj_action" + suffix) for k in ("q", "k", "v")}
        modules.update(out=getattr(attn, "o_proj_action" + suffix),
                       gate_up=mlp.gate_up_proj, down=mlp.down_proj)
        for key, name in (("qn", "q_norm_action"), ("kn", "k_norm_action")):
            norm = getattr(attn, name + suffix)
            modules[key] = norm
            block[key + ".eps"] = norm.eps
        for key, name in (("pre", "input_layernorm_action"), ("post", "post_attention_layernorm_action")):
            norm = getattr(layer, name + suffix)
            modules[key] = norm.dense
            block[key + ".eps"] = norm.eps
        for key, module in modules.items():
            for name, tensor in module.state_dict().items():
                block[key + "." + name] = tensor.detach().cpu().clone()
        ids.append(idx)
        blocks.append(block)
    if not blocks:
        raise ValueError("no Wall-X full-attention action layers to export")
    return dict(format="atom-full-attention-v1", policy_id=policy_id, refiner=refiner,
                layer_ids=ids, blocks=blocks)


_active = ContextVar("atom_mc_decision", default=None)


@contextmanager
def capture_decision(expert, remaining_steps):
    """Wrap exactly one single-observation infer call in its own request context."""
    if _active.get() is not None:
        raise RuntimeError("nested Atom decision capture")
    if type(remaining_steps) is not int or remaining_steps < 1:
        raise ValueError("a positive native step budget is required")
    state = dict(expert=expert, remaining_steps=remaining_steps)
    token = _active.set(state)
    try:
        yield state
    finally:
        _active.reset(token)


def begin_pass(condition, attention_mask):
    state = _active.get()
    if state is None:
        return
    if "sample" in state:
        raise RuntimeError("multiple candidates in one decision capture")
    if condition.ndim not in (2, 3) or condition.numel() != condition.shape[-1]:
        raise ValueError("MC capture requires a single timestep conditioning vector")
    if attention_mask is not None and (attention_mask.ndim != 2 or attention_mask.shape[0] != 1):
        raise ValueError("expected original single-observation padding mask [1, sequence]")
    state.update(condition=condition.detach().reshape(-1), mask=attention_mask, kv={}, refiner={})


def observe_kv(attn, keys, values):
    """Tap native [1, KV heads, prefix+action tokens, head dim] after RoPE/cache concatenation."""
    state = _active.get()
    if state is None:
        return
    if "kv" not in state or keys.ndim != 4 or keys.shape[0] != 1 or keys.shape != values.shape:
        raise ValueError("missing pass context or unsupported native KV layout")
    if attn.layer_idx in state["kv"]:
        raise ValueError("duplicate layer in candidate pass")
    state["kv"][attn.layer_idx] = (keys.detach()[0], values.detach()[0])
    state["refiner"][attn.layer_idx] = attn.q_proj_action is getattr(attn, "q_proj_action_refiner", None)


def finish_candidate(candidate):
    """Pair the actual final normalized action chunk with the last pass of this same request."""
    state = _active.get()
    if state is None:
        return
    expert = state["expert"]
    if list(state.get("kv", {})) != expert["layer_ids"] or "sample" in state:
        raise ValueError("incomplete/repeated candidate capture")
    if any(mode != expert["refiner"] for mode in state["refiner"].values()):
        raise ValueError("final pass and exported base/refiner weights disagree")
    if candidate.ndim != 3 or candidate.shape[0] != 1:
        raise ValueError("expected candidate [1, horizon, action_dim]")
    kv = []
    mask = state.pop("mask")
    if mask is not None and not ((mask == 0) | (mask == 1)).all().item():
        raise ValueError("expected binary padding mask")
    for keys, values in state.pop("kv").values():
        if mask is not None:
            if mask.shape[1] != keys.shape[1]:
                raise ValueError("padding mask does not cover prefix and candidate")
            visible = mask[0].bool()
            keys, values = keys[:, visible], values[:, visible]
        kv.append((keys, values))
    state["sample"] = dict(policy_id=expert["policy_id"], layer_ids=expert["layer_ids"], refiner=expert["refiner"],
                           condition=state.pop("condition"), kv=kv, candidate=candidate.detach()[0],
                           remaining_steps=state["remaining_steps"])


@torch.inference_mode()
def score_response(response, judge, expert, capture):
    """Attach a Python probability to the native response for the request that was captured."""
    if "sample" not in capture:
        raise ValueError("no complete Atom candidate from this request")
    logit = judge(expert, capture["sample"])
    if not torch.isfinite(logit).item():
        raise ValueError("non-finite Atom MC logit")
    q = logit.sigmoid().item()
    if not 0 <= q <= 1:
        raise ValueError("non-finite Atom MC probability")
    return {**response, "q_l3": q}


def infer_with_judge(infer, observation, judge, expert):
    """Wrap the service's single-observation Atom callable after loading model and judge once."""
    if "atom_mc_v1" not in observation:
        return infer(observation)
    request = dict(observation)
    context = request.pop("atom_mc_v1")
    with capture_decision(expert, context["remaining_steps"]) as capture:
        response = infer(request)
    return score_response(response, judge, expert, capture)


def write_decision(path, capture, *, episode_id, index):
    """Persist a complete pre-execution decision before its episode outcome is known."""
    if not isinstance(episode_id, str) or not episode_id or type(index) is not int or index < 0:
        raise ValueError("invalid episode/decision identity")
    sample = capture["sample"]
    record = dict(sample, format="atom-decision-v1", episode_id=episode_id, index=index,
                  candidate=sample["candidate"].cpu(), condition=sample["condition"].cpu(),
                  kv=[(k.cpu(), v.cpu()) for k, v in sample["kv"]])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(record, tmp)
        os.link(tmp, path)  # Publish only complete captures and reject reuse of an existing decision path.
    finally:
        tmp.unlink(missing_ok=True)
