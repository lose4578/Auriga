"""Serve native single-observation Atom decisions with the step-8000 L2 judge."""
import asyncio
import hashlib
import logging
import os
from functools import partial
from pathlib import Path

import torch

from .judge import load_expert, load_judge
from .wallx import infer_policy, infer_with_judge


POLICY_ID = "atom-v2-4452-172_70000-norefiner-replan16-l3l2l1-gptlevels-v1"
JUDGE_SHA256 = "97b6fa4a08745ba26042d5f3e913c29f343f4af539dd2f35f62f115530b5becc"
EXPERT_SHA256 = "e4dd944702b79eae9ea710008fd828eccf6b1741f437bc35bd8d5b051a990bf8"


class JudgedAtomPolicy:
    """The native server holds its model lock across update_obs and get_action."""

    supports_batch_infer = False

    def __init__(self, policy, judge, expert):
        self.policy = policy
        self.judge = judge
        self.expert = expert
        self.observation = None

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def update_obs(self, observation):
        self.observation = None
        context = observation.get("atom_l2_mc_v1")
        if not isinstance(context, dict) or context.get("prompt") != "as_sent":
            raise ValueError("the step-8000 endpoint requires an as_sent L2 judge request for every chunk")
        self.observation = observation

    @torch.inference_mode()
    def get_action(self):
        observation, self.observation = self.observation, None
        if observation is None:
            raise ValueError("missing current Atom observation")
        return infer_with_judge(partial(infer_policy, self.policy), observation, self.judge, self.expert)


def main():
    from wall_x.serving.robodojo import serve
    from wall_x.serving.robodojo.atom_policy import AtomMemoryConfig, AtomMemoryRoboDojoPolicy

    args = serve.parse_args()
    logging.basicConfig(level=logging.INFO)
    config = serve.RoboDojoPolicyConfig(
        checkpoint_path=args.checkpoint_path, train_config_path=args.train_config_path, norm_key=args.norm_key,
        model_device=args.model_device, robot_type=args.robot_type, action_horizon=args.action_horizon,
        num_inference_timesteps=args.num_inference_timesteps, action_start_index=args.action_start_index,
        replan_steps=args.replan_steps, action_chunk_length=args.action_chunk_length, image_resize=args.image_resize,
        default_instruction=args.default_instruction, binarize_gripper=args.binarize_gripper,
        gripper_threshold=args.gripper_threshold)
    infer_config = serve.build_infer_config(config)
    if args.replan_steps != 16 or args.memory == "off" or not serve.trained_with_atom_memory(infer_config):
        raise ValueError("step-8000 judge requires the 70k Atom memory policy with replan_steps=16")
    memory = AtomMemoryConfig.from_checkpoint(infer_config.data_config.epilogue_params,
                                              capacity=args.memory_capacity, short_term=args.recent_frames)
    policy = AtomMemoryRoboDojoPolicy(config, infer_config, memory)
    if policy.policy_meta()["refiner_enabled"] or policy.relative_action_frame != "body":
        raise ValueError("step-8000 judge requires the native 70k base policy with no refiner")
    judge_path = Path(os.environ["JUDGE_FILE"])
    if hashlib.sha256(judge_path.read_bytes()).hexdigest() != JUDGE_SHA256:
        raise ValueError("JUDGE_FILE does not match the validated step-8000 judge")
    expert = load_expert(os.environ["EXPERT_FILE"], args.model_device, expected_policy_id=POLICY_ID)
    if expert["file_sha256"] != EXPERT_SHA256:
        raise ValueError("EXPERT_FILE does not match the frozen expert used to train this judge")
    judge = load_judge(judge_path, expert, args.model_device).eval()
    server = serve.PolicyServer(JudgedAtomPolicy(policy, judge, expert), serve.PolicyServerConfig(
        host=args.host, port=args.port, jpeg_ndarray_v1=args.enable_jpeg_ndarray_v1,
        ws_ping_interval_s=args.ws_ping_interval_s, ws_ping_timeout_s=args.ws_ping_timeout_s,
        ws_compression=None if args.ws_compression == "none" else "deflate"))
    logging.info("Serving Atom 70k, judge step 8000, replan 16 on %s:%s", args.host, args.port)
    asyncio.run(server.serve_forever())


if __name__ == "__main__":
    main()
