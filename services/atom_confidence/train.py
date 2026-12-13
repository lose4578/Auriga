"""Train a read-only judgment token on terminal outcomes of individual Atom L2 attempts."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import random
import sys
from time import perf_counter
from pathlib import Path
from typing import NamedTuple

import torch
from torch.nn import functional as F

from .cli_args import add_no_direct_kv_argument
from .judge import JUDGE_MODELS, build_judge, load_expert
from .utils import AtomKVForward, MissingDecisionInputs, load_raw_request, missing_input, require_fields


class Decision(NamedTuple):
    path: Path
    episode_id: str
    subtask_id: str
    subtask: str
    index: int
    success: bool
    source: str = "record"
    alternate: Path | None = None


def read_manifest(path, policy_id, *, no_direct_kv=False, allow_fallback=False):
    """Keep case splits intact. Fixed-format consumers get only the requested source."""
    if type(no_direct_kv) is not bool:
        raise ValueError("no_direct_kv must be a boolean")
    splits = {"train": [], "val": []}
    fields = ("raw_record", "record") if no_direct_kv else ("record", "raw_record")
    if not allow_fallback:
        fields = fields[:1]
    attempts, groups, episodes, paths, decision_ids = set(), {}, {}, set(), set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ep, group, split = row["episode_id"], row["case_id"], row["split"]
        sid, prompt = row.get("subtask_id"), row.get("subtask")
        if not all(isinstance(key, str) and key.strip() for key in (ep, group, sid, prompt)):
            raise ValueError("L2 manifest requires episode_id, case_id, subtask_id and subtask text")
        if (ep, sid) in attempts:
            raise ValueError(f"{ep}/{sid}: duplicate L2 attempt")
        if (split not in splits or groups.setdefault(group, split) != split
                or episodes.setdefault(ep, group) != group):
            raise ValueError(f"invalid split or case leakage: {group}")
        attempts.add((ep, sid))
        if (row["policy_id"] != policy_id or row["controller"] != "atom_only"
                or row.get("scored_subtask") is not True or type(row.get("subtask_success")) is not bool):
            raise ValueError(f"{ep}/{sid}: need a confirmed pure-Atom L2 outcome")
        if not isinstance(row["decisions"], list) or not row["decisions"]:
            raise ValueError(f"{ep}: no executed decisions")
        last = -1
        for decision in row["decisions"]:
            if not isinstance(decision, dict):
                raise ValueError("L2 decisions require an episode-wide index and record path")
            idx = decision.get("index")
            if type(idx) is not int or idx <= last or (ep, idx) in decision_ids:
                raise ValueError(f"{ep}/{sid}: invalid or reused decision index")
            sources = []
            for field in fields:
                record = decision.get(field)
                if record is None or (isinstance(record, str) and not record.strip()):
                    continue
                if not isinstance(record, str):
                    raise ValueError(f"{ep}/{sid} decision {idx}: invalid {field} path")
                file = (path.parent / record).resolve()
                if file.is_file():
                    if file in paths:
                        raise ValueError(f"{ep}/{sid} decision {idx}: reused capture: {file}")
                    paths.add(file)
                    sources.append((field, file))
            if not sources:
                raise MissingDecisionInputs(f"{ep}/{sid} decision {idx}: missing {' or '.join(fields)} file")
            source, primary = sources[0]
            alternate = sources[1][1] if len(sources) == 2 else None
            last = idx
            decision_ids.add((ep, idx))
            splits[split].append(Decision(primary, ep, sid, prompt, idx, row["subtask_success"], source, alternate))
    for split, decisions in splits.items():
        if not decisions:
            raise ValueError(f"empty {split} split")
    return splits


def read_capture(path, episode_id, subtask_id, subtask, index):
    """Read one decision and verify its identity without passing labels to the backend."""
    sample = torch.load(path, map_location="cpu", weights_only=True)
    require_fields(sample, ("format", "episode_id", "subtask_id", "subtask", "index"), path)
    identity = tuple(sample.get(k) for k in ("format", "episode_id", "subtask_id", "subtask", "index"))
    expected = ("atom-l2-decision-v1", episode_id, subtask_id, subtask, index)
    if identity != expected:
        raise ValueError(f"L2 capture identity/prompt/order mismatch: {path}")
    require_fields(sample, ("policy_id", "layer_ids", "refiner", "kv", "candidate", "condition", "remaining_steps"), path)
    kv = sample["kv"]
    if not isinstance(kv, (list, tuple)):
        raise ValueError(f"{path}: invalid KV container")
    if not kv or len(kv) < len(sample["layer_ids"]):
        raise MissingDecisionInputs(f"{path}: missing final-pass KV layers")
    for pair in kv:
        if pair is None:
            raise MissingDecisionInputs(f"{path}: missing KV layer")
        if not isinstance(pair, (list, tuple)) or len(pair) > 2:
            raise ValueError(f"{path}: invalid KV pair")
        if len(pair) < 2 or any(missing_input(t) for t in pair):
            raise MissingDecisionInputs(f"{path}: missing key or value in KV")
    return sample


def decision_reader(*, no_direct_kv, atom_config, expert, device):
    """Fixed-source reader for callers auditing a specific capture or replay."""
    if type(no_direct_kv) is not bool:
        raise ValueError("no_direct_kv must be a boolean")
    if not no_direct_kv:
        return read_capture
    if not atom_config:
        raise ValueError("raw decision replay requires atom_config")
    return AtomKVForward.from_config(atom_config, expert, device).read_raw


class TrainingReader:
    """Choose a source for each decision, initializing the frozen Atom on first replay."""

    def __init__(self, atom_config, expert, device, *, judge_model="mc"):
        if judge_model not in JUDGE_MODELS:
            raise ValueError(f"unknown Judge model: {judge_model!r}")
        self.needs_context = JUDGE_MODELS[judge_model].cross_attention
        self.atom_config = atom_config
        self.expert = expert
        self.device = device
        self.atom = None
        self.atom_load_seconds = 0.
        self.counts = Counter()

    def read(self, entry):
        identity = (entry.episode_id, entry.subtask_id, entry.subtask, entry.index)
        other = "record" if entry.source == "raw_record" else "raw_record"
        reasons = []
        for field, path in ((entry.source, entry.path), (other, entry.alternate)):
            if path is None:
                reasons.append(f"{field}: no file")
                continue
            try:
                if field == "record":
                    sample = read_capture(path, *identity)
                else:
                    if not self.atom_config:
                        raise MissingDecisionInputs("raw decision replay requires --atom-config")
                    if self.atom is None and not Path(self.atom_config).is_file():
                        raise MissingDecisionInputs(f"missing --atom-config file: {self.atom_config}")
                    raw = load_raw_request(path, *identity, policy_id=self.expert["policy_id"])
            except (MissingDecisionInputs, FileNotFoundError) as exc:
                reasons.append(f"{field}: {exc}")
                continue
            if field == "raw_record":
                if self.atom is None:
                    start = perf_counter()
                    self.atom = AtomKVForward.from_config(self.atom_config, self.expert, self.device)
                    self.atom_load_seconds = perf_counter() - start
                sample = self.atom.replay_request(raw, path)
            if self.needs_context and missing_input(sample.get("context_mask")):
                reasons.append(f"{field}: judge-cross requires context_mask; update Atom hooks and replay raw_record")
                continue
            self.counts[field] += 1
            return sample
        raise MissingDecisionInputs(f"{entry.episode_id}/{entry.subtask_id} decision {entry.index}: "
                                    + "; ".join(reasons))


def read_sample(entry, reader=read_capture):
    if isinstance(reader, TrainingReader):
        return reader.read(entry)
    return reader(entry.path, entry.episode_id, entry.subtask_id, entry.subtask, entry.index)


@torch.no_grad()
def validate(model, expert, entries, reader=read_capture):
    sums, attempts = [0.0, 0.0], {}
    confusion = Counter()
    for entry in entries:
        logit = model(expert, read_sample(entry, reader))
        if not torch.isfinite(logit).item():
            raise ValueError(f"non-finite validation logit: {entry.path}")
        target = float(entry.success)
        prob = logit.sigmoid().item()
        confusion[(prob >= 0.5, bool(target))] += 1
        sums[0] += F.binary_cross_entropy_with_logits(logit, logit.new_tensor(target)).item()
        sums[1] += (prob - target) ** 2
        attempts.setdefault((entry.episode_id, entry.subtask_id), []).append((prob, target))
    # Each L2 attempt has equal weight across calibration bins.
    bins = [[0., 0.] for _ in range(10)]
    for decisions in attempts.values():
        for prob, target in decisions:
            cell = bins[min(int(prob * 10), 9)]
            cell[0] += prob / len(decisions)
            cell[1] += target / len(decisions)
    tp, tn = confusion[(True, True)], confusion[(False, False)]
    fp, fn = confusion[(True, False)], confusion[(False, True)]
    return dict(val_accuracy_at_0_5=(tp + tn) / len(entries),
                val_true_positive=tp, val_true_negative=tn, val_false_positive=fp, val_false_negative=fn,
                val_success_recall_at_0_5=tp / (tp + fn) if tp + fn else None,
                val_failure_recall_at_0_5=tn / (tn + fp) if tn + fp else None,
                val_bce=sums[0] / len(entries), val_brier=sums[1] / len(entries),
                val_subtask_weighted_ece=sum(abs(p-y) for p, y in bins) / len(attempts),
                val_decisions=len(entries), val_subtasks=len(attempts),
                val_successful_subtasks=sum(decisions[0][1] == 1 for decisions in attempts.values()))


WARMUP_STEPS = 50
VALIDATE_EVERY = 1000
SNAPSHOT_EVERY = 5000


def oss_checkpoint_root():
    mount = Path("/oss")
    if mount.is_mount() and (mount / "myx").is_dir():
        return mount / "myx/MODELS/confidence"
    raise RuntimeError("MC checkpoints require the mounted Beijing OSS bucket at /oss")


def checkpoint_run_dir(out):
    root = oss_checkpoint_root().resolve()
    if out is None:
        out = datetime.now(timezone.utc).strftime("mc-%Y%m%dT%H%M%S%fZ")
    path = (root / out).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f"--out must name a new run directory under {root}, got {path}")
    return path


def learning_rate_at(step, total_steps, peak_lr):
    """One-based optimizer step, with JiL's cosine floor at 5% of the peak."""
    if step <= WARMUP_STEPS:
        return peak_lr * step / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / (total_steps - WARMUP_STEPS)
    return peak_lr * (0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2)


def save_checkpoint(checkpoint, path):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(path)


def train(*, manifest, expert_file, out=None, device, epochs, batch_size, lr, rank, alpha, seed,
          no_direct_kv=False, atom_config=None, atom_device=None, judge_model="mc"):
    if min(epochs, batch_size) < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("epochs, batch size and learning rate must be positive")
    out = checkpoint_run_dir(out)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    policy_id = None
    if atom_config and Path(atom_config).is_file():
        policy_id = json.loads(Path(atom_config).read_text(encoding="utf-8"))["policy_id"]
    expert = load_expert(expert_file, device, expected_policy_id=policy_id)
    splits = read_manifest(manifest, expert["policy_id"], no_direct_kv=no_direct_kv, allow_fallback=True)
    reader = TrainingReader(atom_config, expert, atom_device or device, judge_model=judge_model)
    rng.shuffle(splits["train"])
    start_time = perf_counter()
    first_sample = read_sample(splits["train"][0], reader)
    shape = list(first_sample["candidate"].shape)
    judge = build_judge(judge_model, expert, action_shape=shape, rank=rank, alpha=alpha).to(device)
    optimizer = torch.optim.AdamW(judge.parameters(), lr=lr, weight_decay=0.)
    out.mkdir(parents=True, exist_ok=False)
    print(f"MC checkpoint directory: {out}", file=sys.stderr, flush=True)
    best = -float("inf")
    entries = splits["train"]
    total_steps = epochs * math.ceil(len(entries) / batch_size)
    step = 0
    interval_decisions = 0
    previous_load_seconds = 0.
    for epoch in range(1, epochs + 1):
        if epoch > 1:
            rng.shuffle(entries)
        judge.train()
        for start in range(0, len(entries), batch_size):
            batch = entries[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            # A capture can be large. Accumulate the same mean BCE without padding KV across episodes.
            for entry in batch:
                sample = first_sample if first_sample is not None else read_sample(entry, reader)
                first_sample = None
                logit = judge(expert, sample)
                loss = F.binary_cross_entropy_with_logits(logit, logit.new_tensor(float(entry.success)))
                (loss / len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(judge.parameters(), 1., error_if_nonfinite=True)
            step_lr = learning_rate_at(step + 1, total_steps, lr)
            for group in optimizer.param_groups:
                group["lr"] = step_lr
            optimizer.step()
            step += 1
            interval_decisions += len(batch)
            if step % VALIDATE_EVERY and step != total_steps and start + len(batch) < len(entries):
                continue

            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
            train_seconds = perf_counter() - start_time
            train_seconds -= reader.atom_load_seconds - previous_load_seconds
            train_sources = dict(reader.counts)
            reader.counts.clear()
            metrics = validate(judge.eval(), expert, splits["val"], reader)
            metrics.update(judge_model=judge_model, no_direct_kv=no_direct_kv, train_seconds=train_seconds,
                           train_decisions=interval_decisions, train_decisions_per_second=interval_decisions / train_seconds)
            metrics.update(train_sources=train_sources, val_sources=dict(reader.counts),
                           atom_load_seconds=reader.atom_load_seconds - previous_load_seconds)
            previous_load_seconds = reader.atom_load_seconds
            reader.counts.clear()
            print(json.dumps(dict(epoch=epoch, global_step=step, lr=step_lr, **metrics)), flush=True)
            checkpoint = dict(format="atom-l2-mc-v1", judge_model=judge_model,
                              policy_id=expert["policy_id"], layer_ids=expert["layer_ids"],
                              refiner=expert["refiner"], config=judge.config, state=judge.state_dict(), seed=seed,
                              epoch=epoch, global_step=step, total_steps=total_steps, lr=step_lr, metrics=metrics,
                              expert_sha256=expert["file_sha256"], selection_metric="val_accuracy_at_0_5",
                              selection_mode="max", decision_threshold=0.5)
            if metrics["val_accuracy_at_0_5"] > best:
                best = metrics["val_accuracy_at_0_5"]
                save_checkpoint(checkpoint, out / "best.pt")
            save_checkpoint(checkpoint, out / "latest.pt")
            if step % SNAPSHOT_EVERY == 0:
                save_checkpoint(checkpoint, out / f"step_{step}.pt")
            judge.train()
            interval_decisions = 0
            start_time = perf_counter()
    return out / "best.pt"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--expert-file", required=True, type=Path)
    parser.add_argument("--judge-model", choices=JUDGE_MODELS, default="mc",
                        help="mc: action and budget readout (default); judge-cross: split KV, token-only readout")
    parser.add_argument("--out", type=Path, help="new run under myx/MODELS/confidence on mounted OSS (default: UTC run name)")
    parser.add_argument("--device", default="cuda")
    add_no_direct_kv_argument(parser)
    parser.add_argument("--atom-config", type=Path, help="JSON with policy_id and native RoboDojo policy options")
    parser.add_argument("--atom-device", help="frozen Atom device in raw mode; defaults to --device")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3, help="peak learning rate at optimizer step 50")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.)
    parser.add_argument("--seed", type=int, default=0)
    train(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
