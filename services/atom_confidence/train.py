"""Train a read-only judgment token on terminal outcomes of autonomous Atom L3 rollouts."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .judge import MCJudge, load_expert


def read_manifest(path, policy_id):
    """JSONL, one complete formally scored episode per line, one split per underlying scene/seed."""
    splits = {"train": [], "val": []}
    seen, groups, paths = set(), {}, set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ep, group, split = row["episode_id"], row["case_id"], row["split"]
        if not all(isinstance(key, str) and key for key in (ep, group)) or ep in seen:
            raise ValueError("duplicate or invalid episode/case identity")
        if split not in splits or groups.setdefault(group, split) != split:
            raise ValueError(f"invalid split or case leakage: {group}")
        seen.add(ep)
        if (row["policy_id"] != policy_id or row["controller"] != "atom_only"
                or row["scored_episode"] is not True or type(row["task_success"]) is not bool):
            raise ValueError(f"{ep}: need a scored, uninterrupted rollout of the specified frozen policy")
        if not isinstance(row["decisions"], list) or not row["decisions"]:
            raise ValueError(f"{ep}: no executed decisions")
        for idx, filename in enumerate(row["decisions"]):
            file = (path.parent / filename).resolve()
            if file in paths or not file.is_file():
                raise ValueError(f"{ep}: reused or missing capture: {file}")
            paths.add(file)
            splits[split].append((file, ep, idx, row["task_success"]))
    for split, decisions in splits.items():
        if not decisions:
            raise ValueError(f"empty {split} split")
    return splits


def read_sample(entry):
    file, ep, idx, _ = entry
    sample = torch.load(file, map_location="cpu", weights_only=True)
    if (sample.get("format"), sample["episode_id"], sample["index"]) != ("atom-decision-v1", ep, idx):
        raise ValueError(f"capture identity/order mismatch: {file}")
    return sample


@torch.no_grad()
def validate(model, expert, entries):
    sums, episodes = [0.0, 0.0], {}
    for entry in entries:
        logit = model(expert, read_sample(entry))
        target = float(entry[-1])
        prob = logit.sigmoid().item()
        sums[0] += F.binary_cross_entropy_with_logits(logit, logit.new_tensor(target)).item()
        sums[1] += (prob - target) ** 2
        episodes.setdefault(entry[1], []).append((prob, target))
    # Weight each episode equally in calibration, then bin decisions by predicted probability.
    bins = [[0., 0.] for _ in range(10)]
    for decisions in episodes.values():
        for prob, target in decisions:
            if not math.isfinite(prob):
                raise ValueError("non-finite validation prediction")
            cell = bins[min(int(prob * 10), 9)]
            cell[0] += prob / len(decisions)
            cell[1] += target / len(decisions)
    return dict(val_bce=sums[0] / len(entries), val_brier=sums[1] / len(entries),
                val_episode_weighted_ece=sum(abs(p-y) for p, y in bins) / len(episodes),
                val_decisions=len(entries), val_episodes=len(episodes),
                val_successful_episodes=sum(decisions[0][1] == 1 for decisions in episodes.values()))


def train(*, manifest, expert_file, out, device, epochs, batch_size, lr, rank, alpha, seed):
    if min(epochs, batch_size) < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("epochs, batch size and learning rate must be positive")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    expert = load_expert(expert_file, device)
    splits = read_manifest(manifest, expert["policy_id"])
    shape = list(read_sample(splits["train"][0])["candidate"].shape)
    judge = MCJudge(expert, shape, rank=rank, alpha=alpha).to(device)
    optimizer = torch.optim.AdamW(judge.parameters(), lr=lr, weight_decay=0.)
    out.mkdir(parents=True, exist_ok=False)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        entries = splits["train"]
        rng.shuffle(entries)
        judge.train()
        for start in range(0, len(entries), batch_size):
            batch = entries[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            # A capture can be large. Accumulate the same mean BCE without padding KV across episodes.
            for entry in batch:
                logit = judge(expert, read_sample(entry))
                loss = F.binary_cross_entropy_with_logits(logit, logit.new_tensor(float(entry[-1])))
                (loss / len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(judge.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        metrics = validate(judge.eval(), expert, splits["val"])
        print(json.dumps(dict(epoch=epoch, **metrics)), flush=True)
        if metrics["val_bce"] < best:
            best = metrics["val_bce"]
            checkpoint = dict(format="atom-l3-mc-v1", policy_id=expert["policy_id"], layer_ids=expert["layer_ids"],
                              refiner=expert["refiner"], config=judge.config, state=judge.state_dict(),
                              epoch=epoch, metrics=metrics, seed=seed)
            tmp = out / "best.pt.tmp"
            torch.save(checkpoint, tmp)
            tmp.replace(out / "best.pt")
    return out / "best.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--expert-file", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new run directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.)
    parser.add_argument("--seed", type=int, default=0)
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
