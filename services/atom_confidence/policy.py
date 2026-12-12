"""Shared native Atom loader for collection, raw replay and online Judge tests."""
import hashlib
import json
from pathlib import Path


CHECKPOINT_URI = ("oss://stellaredge-bj/jinjing/ckpt/"
                  "20261113_atoms_base_gpt_61_sol_relabeled_50k-continue100k/118_100000/")
CHECKPOINT_PATH = "/oss/" + CHECKPOINT_URI.split("/", 3)[3].rstrip("/")
POLICY_ID = "atom-v2-118_100000-norefiner-replan16-l2only-v1"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_atom_policy(path, device, *, expected_policy_id=None):
    """Load the policy described by an explicit config; paths are relative to that JSON.

    ``device`` is a torch device string (normally ``cuda:0``). No weights are
    downloaded: bjgpu uses the Beijing OSS mount. A supplied SHA pins the full
    single-file checkpoint before native model allocation.
    """
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    if expected_policy_id is not None and config["policy_id"] != expected_policy_id:
        raise ValueError("Atom configuration policy_id differs from dataset/expert")
    options = dict(config["policy"])
    for key in ("checkpoint_path", "train_config_path"):
        if options.get(key):
            options[key] = str((path.parent / options[key]).resolve())
    if "checkpoint_sha256" in config:
        weights = Path(options["checkpoint_path"])
        if weights.is_dir():
            weights = weights / "model.safetensors"
        if file_sha256(weights) != config["checkpoint_sha256"]:
            raise ValueError(f"full Atom checkpoint SHA-256 mismatch: {weights}")

    from wall_x.serving.robodojo.atom_policy import AtomMemoryConfig, AtomMemoryRoboDojoPolicy
    from wall_x.serving.robodojo.policy import RoboDojoPolicyConfig, build_infer_config

    policy_config = RoboDojoPolicyConfig(**{**options, "model_device": str(device)})
    infer = build_infer_config(policy_config)
    if infer.data_config.epilogue_processor_type != "atom_memory":
        raise ValueError("expected Atom memory training configuration")
    memory = AtomMemoryConfig.from_checkpoint(infer.data_config.epilogue_params, **config.get("memory", {}))
    return AtomMemoryRoboDojoPolicy(policy_config, infer, memory)
