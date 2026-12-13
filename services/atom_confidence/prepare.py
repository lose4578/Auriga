"""Prepare the shared 100k policy config and frozen expert on bjgpu."""
import argparse
import json
from pathlib import Path

import torch

from .policy import CHECKPOINT_PATH, CHECKPOINT_URI, POLICY_ID, file_sha256, load_atom_policy
from .wallx import export_policy_expert


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-config-path", type=Path, required=True,
                        help="native serving YAML used by the 100k collector, including processor/normalizer paths")
    parser.add_argument("--checkpoint-path", type=Path, default=Path(CHECKPOINT_PATH),
                        help="mounted 118_100000 directory (default: Beijing OSS); no download is performed")
    parser.add_argument("--out", type=Path, required=True, help="new directory for atom.json and frozen_expert.pt")
    parser.add_argument("--device", default="cuda:0", help="native Atom loading device (default: cuda:0)")
    args = parser.parse_args(argv)
    serving = args.train_config_path.resolve(strict=True)
    weights = args.checkpoint_path.resolve(strict=True)
    model = weights / "model.safetensors" if weights.is_dir() else weights
    config = dict(policy_id=POLICY_ID, checkpoint_uri=CHECKPOINT_URI, checkpoint_sha256=file_sha256(model),
                  policy=dict(checkpoint_path=str(weights), train_config_path=str(serving),
                              norm_key="robodojo_arx_x5", action_horizon=32, replan_steps=16,
                              image_resize="training"))
    args.out.mkdir(parents=True, exist_ok=False)
    config_path = args.out / "atom.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    policy = load_atom_policy(config_path, args.device, expected_policy_id=POLICY_ID)
    if policy.policy_meta()["refiner_enabled"] or policy.relative_action_frame != "body":
        raise ValueError("100k MC protocol requires the base policy without Refiner and body-frame actions")
    expert = export_policy_expert(policy, policy_id=POLICY_ID)
    expert.update(checkpoint_sha256=config["checkpoint_sha256"], checkpoint_uri=CHECKPOINT_URI)
    temp = args.out / "frozen_expert.pt.tmp"
    torch.save(expert, temp)
    temp.replace(args.out / "frozen_expert.pt")
    print(json.dumps(dict(atom_config=str(config_path), expert_file=str(args.out / "frozen_expert.pt"),
                          policy_id=POLICY_ID, checkpoint_uri=CHECKPOINT_URI)), flush=True)


if __name__ == "__main__":
    main()
