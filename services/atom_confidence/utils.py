"""Replay one raw L2 decision with the same frozen RoboDojo Atom policy and sampler."""
from pathlib import Path
import os
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .wallx import capture_decision, export_policy_expert, infer_policy
from .policy import load_atom_policy


def _observation_arrays(value, *, store):
    if isinstance(value, dict):
        return {k: _observation_arrays(v, store=store) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_observation_arrays(v, store=store) for v in value)
    if store and isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if not store and isinstance(value, torch.Tensor):
        return value.numpy()
    return value


def _rng_state(device):
    return dict(cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


class MissingDecisionInputs(ValueError):
    """The decision lacks data required by one reader; another source may supply it."""


def missing_input(value):
    if torch.is_tensor(value):
        return value.numel() == 0
    return value is None or (isinstance(value, (dict, list, tuple, str)) and len(value) == 0)


def require_fields(record, names, location):
    if missing_input(record):
        raise MissingDecisionInputs(f"{location}: missing data for {', '.join(names)}")
    if not isinstance(record, dict):
        raise ValueError(f"{location}: expected a mapping")
    for name in names:
        if missing_input(record.get(name)):
            raise MissingDecisionInputs(f"{location}: missing {name}")


def load_raw_request(path, episode_id, subtask_id, subtask, index, *, policy_id):
    """Validate a recorded request before allocating Atom or running the sampler."""
    raw = torch.load(path, map_location="cpu", weights_only=True)
    identity = dict(episode_id=episode_id, subtask_id=subtask_id, subtask=subtask, index=index, policy_id=policy_id)
    require_fields(raw, ("format", *identity), path)
    if any(raw[k] != v for k, v in identity.items()):
        raise ValueError(f"raw L2 request identity/prompt/order mismatch: {path}")
    version = raw["format"]
    if version == "atom-l2-request-v1":
        required = ("executed_candidate",)
    elif version == "atom-l2-request-v2":
        required = ("entering_action", "flow_times", "flow_route")
    else:
        raise ValueError(f"unsupported raw Atom record format: {version}")
    require_fields(raw, ("observation", "remaining_steps", "rng_state", *required), path)
    rng = raw["rng_state"]
    require_fields(rng, ("cpu",), path)
    if "cuda" not in rng:  # A recorded CPU sampler explicitly stores None.
        raise MissingDecisionInputs(f"{path}: missing rng_state.cuda")
    obs = raw["observation"]
    require_fields(obs, ("instruction", "sub_tasks", "omit_global_task", "vision", "atom_memory_v1", "sim_frame"), path)
    if obs["instruction"] != subtask:
        raise ValueError("raw observation prompt differs from the executed L2")
    vision = obs["vision"]
    for aliases in (("cam_head", "cam_high", "head_camera", "camera_front"),
                    ("cam_left_wrist", "left_camera", "camera_left"),
                    ("cam_right_wrist", "right_camera", "camera_right")):
        image = next((vision[k] for k in aliases if k in vision), None)
        if isinstance(image, dict):
            image = next((image[k] for k in ("color", "rgb", "image", "image_rgb") if k in image), None)
        if missing_input(image):
            raise MissingDecisionInputs(f"{path}: missing RGB image for {aliases[0]}")
    require_fields(obs.get("state", obs), ("left_ee_pose", "left_ee_joint_state",
                                           "right_ee_pose", "right_ee_joint_state"), path)
    memory = obs["atom_memory_v1"]
    require_fields(memory, ("version", "atom_index", "atoms"), path)
    if memory.get("recent") is None:  # An empty history at the first decision is valid.
        raise MissingDecisionInputs(f"{path}: missing atom_memory_v1.recent")
    for frames in (memory["atoms"], memory["recent"]):
        for frame in frames:
            require_fields(frame, ("sim_frame", "face_view"), path)
    return raw


def record_raw_decision(policy, expert, observation, remaining_steps, *, device, path,
                        episode_id, subtask_id, index):
    """Run the native policy once and persist its request and pre-final Euler latent."""
    device = torch.device(device)
    with capture_decision(expert, remaining_steps, observation, record_flow=True) as capture:
        raw = dict(format="atom-l2-request-v2", policy_id=expert["policy_id"], episode_id=episode_id,
                   subtask_id=subtask_id, subtask=observation["instruction"], index=index,
                   observation=_observation_arrays(observation, store=True), remaining_steps=remaining_steps,
                   rng_state=_rng_state(device))
        response = infer_policy(policy, observation)
    if "flow" not in capture or not capture.get("finished"):
        raise ValueError("missing final-step Atom capture; install the updated sampler hooks")
    raw.update(capture["flow"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(raw, tmp)
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return response


class AtomKVForward:
    """Own a frozen single-observation Atom for shuffled, independent L2 replay."""

    def __init__(self, policy, expert, device):
        self.device = torch.device(device)
        self.policy = policy
        self.expert = expert
        model = policy.model.model
        model.eval()
        model.requires_grad_(False)
        native = export_policy_expert(policy, policy_id=expert["policy_id"])
        if native["layer_ids"] != expert["layer_ids"] or native["refiner"] != expert["refiner"]:
            raise ValueError("Atom layer IDs or refiner differ from the frozen judge expert")
        for live, saved in zip(native["blocks"], expert["blocks"]):
            if live.keys() != saved.keys():
                raise ValueError("Atom and frozen expert have different projection fields")
            for name, value in live.items():
                equal = (torch.equal(value, saved[name].cpu()) if torch.is_tensor(value) else value == saved[name])
                if not equal:
                    raise ValueError(f"Atom weights differ from judge expert: {name}")

    @classmethod
    def from_config(cls, path, expert, device):
        """Load the matching native serving configuration once per training process."""
        policy = load_atom_policy(path, device, expected_policy_id=expert["policy_id"])
        return cls(policy, expert, device)

    def load_request(self, path, episode_id, subtask_id, subtask, index):
        """Load one raw decision and verify its manifest binding."""
        return load_raw_request(path, episode_id, subtask_id, subtask, index, policy_id=self.expert["policy_id"])

    def forward_request(self, raw, *, from_latent, capture_entering=False):
        """Restore the recorded RNG and run Atom. Return the sample and optional full-solve latent."""
        obs = _observation_arrays(raw["observation"], store=False)
        state = raw["rng_state"]
        if (state["cuda"] is not None) != (self.device.type == "cuda"):
            raise ValueError("replay requires the original sampler device type")
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.set_rng_state(state["cpu"])
            if devices:
                torch.cuda.set_rng_state(state["cuda"], self.device)
            with capture_decision(self.expert, raw["remaining_steps"], obs, replay_flow=raw if from_latent else None,
                                  capture_entering=capture_entering) as capture:
                infer_policy(self.policy, obs)
        if from_latent and not capture.get("flow_used"):
            raise ValueError("Atom did not consume the final-step latent; install the updated sampler hooks")
        if capture_entering and "flow" not in capture:
            raise ValueError("Atom did not capture the full solve's entering latent; check sampler hooks")
        if "sample" not in capture:
            raise ValueError("Atom did not capture a final candidate; check native sampler hooks")
        sample = capture["sample"]
        # Native serving may allocate inference-mode tensors. Normal CPU tensors can
        # safely be saved by Judge autograd and have the cached reader's layout.
        def cpu(t):
            return t.detach().to("cpu", copy=True)
        with torch.inference_mode(False):
            candidate = cpu(sample["candidate"])
            identity = {k: raw[k] for k in ("episode_id", "subtask_id", "subtask", "index")}
            result = dict(sample, **identity, format="atom-l2-decision-v1", candidate=candidate,
                          condition=cpu(sample["condition"]), kv=[(cpu(k), cpu(v)) for k, v in sample["kv"]])
            if "context_mask" in sample:
                result["context_mask"] = cpu(sample["context_mask"])
        return result, capture.get("flow")

    def read_raw(self, path, episode_id, subtask_id, subtask, index):
        raw = self.load_request(path, episode_id, subtask_id, subtask, index)
        return self.replay_request(raw, path)

    def replay_request(self, raw, path):
        legacy = raw["format"] == "atom-l2-request-v1"
        sample, _ = self.forward_request(raw, from_latent=not legacy)
        candidate = sample["candidate"]
        if not torch.isfinite(candidate).all():
            raise ValueError(f"non-finite reconstructed Atom candidate: {path}")
        if legacy:
            reference = raw["executed_candidate"]
            if (candidate.shape != reference.shape
                    or not torch.allclose(candidate.float(), reference.float(), rtol=1e-3, atol=1e-4)):
                raise ValueError(f"recomputed candidate differs from the executed L2 decision: {path}")
        return sample
