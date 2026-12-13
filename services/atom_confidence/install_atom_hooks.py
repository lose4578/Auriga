"""Check or install the L2 capture hooks in a matching Atom v2 source checkout."""
import argparse
import difflib
import hashlib
from pathlib import Path
import subprocess


# Line numbers refer to the unmodified sources identified by the digests below.
# Only our instrumentation ships with Auriga. Git builds/applies the complete
# change against the local checkout, without overwriting a different sampler.
MODEL_DIR = Path("wall_x/model/qact/qwen3_5")
HOOKS = {
    "qwen3_5_inference_mixin.py": (
        "04f8d7c25317f968224e0bdc0a821ec31791deb6247e03f80c00402f97cb4122",
        "a41f6f1ea8ad31fe4e704f914beecdb90c06a3db568692370a3c9680ae8dd4b1",
        {
            9: "from atom_confidence.wallx import begin_pass, finish_candidate",
            384: "        begin_pass(adarms_cond_0, attention_mask)",  # cached prefill
            415: "            begin_pass(adarms_cond, attention_mask)",  # cached postfix, original padding
            542: "        finish_candidate(predict_action_norm)",  # after optional refiner
            743: "            begin_pass(adarms_cond, attention_mask, rtc=use_rtc)",  # uncached full pass
            843: "        finish_candidate(predict_action_norm)",
        },
    ),
    "qwen3_5_vla_attention.py": (
        "c1501133a254394f05b3b245efd763031500d1195f60cc8d7c3078e2551b305b",
        "97d15d99dc6f7f0ee323184e8c2d76b4ce775cea382d8a6ce54618e8e0eba8bf",
        {
            7: "from atom_confidence.wallx import observe_kv",
            782: "        observe_kv(self, key_states, value_states)",  # after RoPE/cache, before dispatch
        },
    ),
}

# Upgrade the previous, digest-pinned instrumentation as well as clean checkouts.
# Keep gripper decoding, refiner, cache prefill and the native Euler integrator.
FLOW_EDITS = [
    ("from atom_confidence.wallx import begin_pass, finish_candidate",
     "from atom_confidence.wallx import begin_pass, cached_single_step_input, finish_candidate, integrate_flow"),
    ("        time_0 = times[0].unsqueeze(0).repeat(batch_size)",
     "        if num_inference_timesteps == 1:\n"
     "            noisy_action = cached_single_step_input(noisy_action, times)\n"
     "        time_0 = times[0].unsqueeze(0).repeat(batch_size)"),
    ('odeint(\n                step_with_kvcache,\n                noisy_action,\n'
     '                times[1:],\n                method="euler",\n            )',
     "integrate_flow(odeint, step_with_kvcache, noisy_action, times, cached=True)"),
    ('odeint(step, noisy_action, times, method="euler")',
     "integrate_flow(odeint, step, noisy_action, times, cached=False)"),
]


def _edit_context(source, *, reverse=False):
    """Both solve routes know the full token layout before prefill or denoising."""
    site = '        action_mask = input_ids == self.action_token_id_set["action_token_id"]\n'
    call = "        observe_context(input_ids, action_mask, self.config)\n"
    if reverse and call not in source:  # Earlier flow-only installation.
        return source
    for before, after, count in (
        ("finish_candidate, integrate_flow\n", "finish_candidate, integrate_flow, observe_context\n", 1),
        (site, site + call, 2),
    ):
        if reverse:
            before, after = after, before
        if source.count(before) != count:
            raise ValueError("Atom flow sampler has an unexpected token layout site")
        source = source.replace(before, after)
    return source


def _edit_flow(source, *, reverse=False):
    for before, after in FLOW_EDITS:
        if reverse:
            before, after = after, before
        if source.count(before) != 1:
            raise ValueError("Atom flow sampler has an unexpected integration site")
        source = source.replace(before, after)
    return source


def install(root, *, apply=False):
    root = Path(root).resolve()
    patch = []
    for filename, (original_digest, installed_digest, additions) in HOOKS.items():
        relative = (MODEL_DIR / filename).as_posix()
        original = (root / relative).read_bytes()
        source = original.decode("utf-8").replace("\r\n", "\n")
        digest = hashlib.sha256(source.encode()).hexdigest()
        lines = source.splitlines(keepends=True)
        if digest == original_digest:
            updated = lines.copy()
            for line, content in reversed(list(additions.items())):
                updated.insert(line - 1, content + "\n")
            previous = "".join(updated)
        elif digest == installed_digest:
            previous = source
        elif filename == "qwen3_5_inference_mixin.py":
            previous = _edit_flow(_edit_context(source, reverse=True), reverse=True)
        else:
            raise ValueError(f"unsupported or locally modified Atom source: {relative}")
        if hashlib.sha256(previous.encode()).hexdigest() != installed_digest:
            raise ValueError(f"unsupported or locally modified Atom source: {relative}")
        target = _edit_context(_edit_flow(previous)) if filename == "qwen3_5_inference_mixin.py" else previous
        if target == source:
            continue
        compile(target, relative, "exec")
        if b"\r\n" in original:
            target = target.replace("\n", "\r\n")
        patch.extend(difflib.unified_diff(original.decode("utf-8").splitlines(keepends=True),
                                          target.splitlines(keepends=True), "a/" + relative, "b/" + relative))
    if not patch:
        return "Atom v2 capture hooks already installed"
    command = ["git", "apply"]
    data = "".join(patch).encode()
    subprocess.run(command + ["--check", "-"], input=data, cwd=root, check=True)
    if apply:
        subprocess.run(command + ["-"], input=data, cwd=root, check=True)
        return "Atom v2 capture hooks installed"
    return "Atom v2 sources match; hooks can be installed with --apply"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atom_checkout", type=Path)
    parser.add_argument("--apply", action="store_true", help="apply both hooks to the local Atom checkout")
    args = parser.parse_args()
    print(install(args.atom_checkout, apply=args.apply))
