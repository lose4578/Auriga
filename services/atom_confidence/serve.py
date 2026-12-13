"""Serve the same configured Atom and frozen expert used for MC collection/training."""
import argparse
import asyncio
import json
import logging
from functools import partial
from pathlib import Path

import torch

from .judge import JUDGE_MODELS, load_expert, load_judge
from .utils import AtomKVForward
from .wallx import infer_policy, infer_with_judge


class JudgedAtomPolicy:
    """Require a scored L2 request; the native server owns its inference lock."""

    supports_batch_infer = False

    def __init__(self, policy, judge, expert):
        self.policy, self.judge, self.expert = policy, judge, expert
        self.observation = None

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def update_obs(self, observation):
        self.observation = None
        context = observation.get("atom_l2_mc_v1")
        if not isinstance(context, dict) or context.get("prompt", "l2_only") != "l2_only":
            raise ValueError("the configured raw MC policy requires an L2-only judge request for every chunk")
        self.observation = observation

    @torch.inference_mode()
    def get_action(self):
        observation, self.observation = self.observation, None
        if observation is None:
            raise ValueError("missing current Atom observation")
        return infer_with_judge(partial(infer_policy, self.policy), observation, self.judge, self.expert)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atom-config", type=Path, required=True, help="atom.json produced by atom_confidence.prepare")
    parser.add_argument("--expert-file", type=Path, required=True, help="frozen export from this configured Atom")
    parser.add_argument("--judge-file", type=Path, required=True, help="best.pt trained with this expert")
    parser.add_argument("--judge-model", choices=JUDGE_MODELS,
                        help="require this architecture; by default read it from the checkpoint (legacy: mc)")
    parser.add_argument("--device", default="cuda:0", help="Atom and Judge device (default: cuda:0)")
    parser.add_argument("--host", default="127.0.0.1", help="WebSocket bind address (default: loopback)")
    parser.add_argument("--port", type=int, default=19877, help="WebSocket TCP port (default: 19877)")
    args = parser.parse_args(argv)
    config = json.loads(args.atom_config.read_text(encoding="utf-8"))
    expert = load_expert(args.expert_file, args.device, expected_policy_id=config["policy_id"])
    metadata = torch.load(args.judge_file, map_location="cpu", weights_only=True)
    if metadata.get("expert_sha256") != expert["file_sha256"]:
        raise ValueError("Judge and frozen expert came from different exports; retrain for the active checkpoint")
    judge = load_judge(args.judge_file, expert, args.device, judge_model=args.judge_model)
    runner = AtomKVForward.from_config(args.atom_config, expert, args.device)
    from wall_x.serving.robodojo.serve import PolicyServer, PolicyServerConfig

    server = PolicyServer(JudgedAtomPolicy(runner.policy, judge, expert),
                          PolicyServerConfig(host=args.host, port=args.port))
    logging.basicConfig(level=logging.INFO)
    logging.info("Serving %s with %s using %s and %s", config["policy_id"],
                 metadata.get("judge_model", "mc"), args.atom_config, args.judge_file)
    asyncio.run(server.serve_forever())


if __name__ == "__main__":
    main()
