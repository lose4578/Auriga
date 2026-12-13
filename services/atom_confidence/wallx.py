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


def export_policy_expert(policy, *, policy_id):
    """Export once from a loaded Atom v2 RoboDojo serving policy, before inference."""
    if "omit_global_task" not in policy.server_capabilities():
        raise ValueError("Atom policy must support L2-only prompts")
    wrapper = policy.model
    if wrapper.model_type != "qwen3_5" or wrapper.model.training:
        raise ValueError("expected a loaded Qwen3.5 Atom policy in eval mode")
    model = wrapper.model.model
    if getattr(model, "_refiner_swapped", False):
        raise ValueError("export the policy before the refiner pass")
    return export_expert(model.language_model.layers, policy_id=policy_id,
                         refiner=policy.policy_meta()["refiner_enabled"])


def infer_policy(policy, observation):
    """One synchronous native decision. The caller holds the policy's existing lock."""
    policy.update_obs(observation)
    return policy.get_action()


_active = ContextVar("atom_mc_decision", default=None)


@contextmanager
def capture_decision(expert, remaining_steps, observation, *, record_flow=False, replay_flow=None,
                     capture_entering=False, prompt="l2_only"):
    """Capture the candidate under its original task levels for a hierarchical checkpoint."""
    if _active.get() is not None:
        raise RuntimeError("nested Atom decision capture")
    if replay_flow is not None and (record_flow or capture_entering):
        raise ValueError("capture an entering latent during a full solve, or replay a saved one")
    if type(remaining_steps) is not int or remaining_steps < 1:
        raise ValueError("a positive native step budget is required")
    subtasks = observation.get("sub_tasks")
    if (not isinstance(subtasks, list) or len(subtasks) != 1 or not isinstance(subtasks[0], str)
            or not subtasks[0].strip() or "atom_task_sequence" in observation):
        raise ValueError("L2 capture requires exactly one current subtask")
    subtask = subtasks[0]
    if prompt not in ("l2_only", "as_sent"):
        raise ValueError("invalid_atom_mc_prompt")
    if prompt == "l2_only" and (observation.get("instruction") != subtask
            or observation.get("omit_global_task") is not True or observation.get("atom_task") is not None):
        raise ValueError("L2 capture requires the current subtask as the only task prompt")
    state = dict(expert=expert, remaining_steps=remaining_steps, subtask=subtask,
                 record_flow=record_flow, replay_flow=replay_flow, keep_entering=record_flow or capture_entering)
    token = _active.set(state)
    try:
        yield state
    finally:
        _active.reset(token)


def _entering_action(state, action, times, route):
    """Save or restore the normalized model-space input of the final Euler interval."""
    if state.get("flow_used"):
        raise ValueError("multiple flow solves in one L2 decision")
    replay = state["replay_flow"]
    if replay is None:
        latent = action.detach()
    else:
        if replay.get("flow_route") != route or not torch.equal(replay["flow_times"], times.detach().cpu()):
            raise ValueError("recorded Atom flow route or time grid differs from the sampler")
        latent = replay["entering_action"]
    if (not torch.is_tensor(latent) or latent.shape != action.shape or latent.dtype != action.dtype
            or latent.ndim != 3 or latent.shape[0] != 1 or not torch.isfinite(latent).all().item()):
        raise ValueError("invalid final-step entering_action shape, dtype or values")
    if state["keep_entering"]:
        # Clone the slice: serializing a view could write the entire ODE trajectory.
        state["flow"] = dict(entering_action=latent.to("cpu", copy=True),
                             flow_times=times.detach().to("cpu", copy=True), flow_route=route)
    state["flow_used"] = True
    return latent.to(action.device)


def cached_single_step_input(action, times):
    """A one-interval cached sampler performs its only Euler evaluation during prefill."""
    state = _active.get()
    if state is not None and (state["keep_entering"] or state["replay_flow"] is not None):
        return _entering_action(state, action, times, "cached")
    return action


def integrate_flow(solver, velocity, action, times, *, cached):
    """Call native Euler on its usual grid, or just its final interval for v2 replay."""
    grid = times[1:] if cached else times
    route = "cached" if cached else "uncached"
    state = _active.get()
    if state is not None and state["replay_flow"] is not None:
        action = _entering_action(state, action, times, route)
        grid = grid[-2:]
    trajectory = solver(velocity, action, grid, method="euler")
    if state is not None and state["keep_entering"]:
        _entering_action(state, trajectory[-2], times, route)
    return trajectory


def observe_context(input_ids, action_mask, config):
    """Record the full token layout once, before either cached or uncached flow."""
    state = _active.get()
    if state is None or state["record_flow"]:
        return
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or action_mask.shape != input_ids.shape:
        raise ValueError("expected one Atom token sequence and its action mask")
    # Use Atom's own placeholder IDs. This keeps text, proprioception and delimiters
    # in native order even with interleaved memory frames and padded sequences.
    visual = (input_ids == config.image_token_id) | (input_ids == config.video_token_id)
    state["context_mask"] = ~(visual[0] | action_mask[0].bool())


def begin_pass(condition, attention_mask, *, rtc=False):
    state = _active.get()
    if state is None:
        return
    if "sample" in state or state.get("finished"):
        raise RuntimeError("multiple candidates in one decision capture")
    if rtc:
        raise ValueError("RTC prefix pinning is unsupported for L2 decision capture")
    if state["record_flow"]:
        return
    if (not isinstance(condition, torch.Tensor) or condition.ndim not in (2, 3)
            or condition.numel() != condition.shape[-1]):
        raise ValueError("MC capture requires a single timestep conditioning vector")
    if attention_mask is not None and (attention_mask.ndim != 2 or attention_mask.shape[0] != 1):
        raise ValueError("expected original single-observation padding mask [1, sequence]")
    state.update(condition=condition.detach().reshape(-1), mask=attention_mask, kv={}, refiner={})


def observe_kv(attn, keys, values):
    """Tap native [1, KV heads, prefix+action tokens, head dim] after RoPE/cache concatenation."""
    state = _active.get()
    if state is None or state["record_flow"]:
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
    if state["record_flow"]:
        if state.get("finished") or not torch.isfinite(candidate).all().item():
            raise ValueError("invalid or duplicate final Atom candidate")
        state["finished"] = True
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
    context_mask = state.pop("context_mask", None)
    for keys, values in state.pop("kv").values():
        if context_mask is not None and context_mask.numel() != keys.shape[1]:
            raise ValueError("Atom token layout does not cover native KV")
        if mask is not None:
            if mask.shape[1] != keys.shape[1]:
                raise ValueError("padding mask does not cover prefix and candidate")
            visible = mask[0].bool()
            keys, values = keys[:, visible], values[:, visible]
        kv.append((keys, values))
    state["sample"] = dict(policy_id=expert["policy_id"], layer_ids=expert["layer_ids"], refiner=expert["refiner"],
                           condition=state.pop("condition"), kv=kv, candidate=candidate.detach()[0],
                           remaining_steps=state["remaining_steps"], subtask=state["subtask"])
    if context_mask is not None:
        state["sample"]["context_mask"] = context_mask if mask is None else context_mask[mask[0].bool()]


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
    return {**response, "q_l2": q}


def infer_with_judge(infer, observation, judge, expert):
    """Wrap the service's single-observation Atom callable after loading model and judge once."""
    if "atom_mc_v1" in observation:
        raise ValueError("legacy L3 judge request; send an atom_l2_mc_v1 request with a current L2")
    if "atom_l2_mc_v1" not in observation:
        return infer(observation)
    request = dict(observation)
    context = request.pop("atom_l2_mc_v1")
    with capture_decision(expert, context["remaining_steps"], request, prompt=context.get("prompt", "l2_only")) as capture:
        response = infer(request)
    return score_response(response, judge, expert, capture)


def write_decision(path, capture, *, episode_id, subtask_id, index):
    """Persist a decision for one L2 attempt, at an episode-wide decision index."""
    if (not all(isinstance(k, str) and k.strip() for k in (episode_id, subtask_id))
            or type(index) is not int or index < 0):
        raise ValueError("invalid episode/subtask/decision identity")
    sample = capture["sample"]
    record = dict(sample, format="atom-l2-decision-v1", episode_id=episode_id, subtask_id=subtask_id, index=index,
                  candidate=sample["candidate"].cpu(), condition=sample["condition"].cpu(),
                  kv=[(k.cpu(), v.cpu()) for k, v in sample["kv"]])
    if "context_mask" in sample:
        record["context_mask"] = sample["context_mask"].cpu()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(record, tmp)
        os.link(tmp, path)  # Publish only complete captures and reject reuse of an existing decision path.
    finally:
        tmp.unlink(missing_ok=True)
