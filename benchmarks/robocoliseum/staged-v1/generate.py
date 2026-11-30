"""Generate the staged, nested, stratified RoboColiseum protocol (staged-v1).

Reads only the official Genie Sim configuration files of the 78 public G2 presets
(``config/g2op_{if,spatial,manip,robust}_*.yaml``), their eval-task JSON, every
``llm_task/<sub_task>/<layout>/instructions.json`` and the language-perturbation
table, plus the frozen representative-76 protocol. It starts no simulator, no
model and no network access, and writes no timestamps, so a re-run against the
same inputs reproduces ``protocol.json`` byte for byte.

The episode universe follows the official ``TaskBenchmark._evaluate_policy_impl``
loop: scene instances = digit directories of ``llm_task/<sub_task>``, sub-sampled
with ``np.random.RandomState(seed).choice(..., replace=False)`` (sorted) when
``0 < num_instances < len``; for every instance, every generated task file
(``TaskGenerator``: product of enabled pre-generated generalization ``num``), and
``num_episode * len(instructions)`` episodes with instruction ``episode_id %
len(instructions)``. The generator asserts the code lines it relies on, so a
semantic change upstream fails loudly instead of silently changing the universe.

Per config, the fixed order is: representative-76 picks (protocol order), then the
remaining episodes in a seeded permutation (seed 20261107), with the 76 protocol's
``excluded_layouts`` development layouts moved last. Level q takes the first
``min(q, n)`` episodes of every config, so levels are nested prefixes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zlib

import numpy as np

ORDER_SEED = 20261107
LEVELS = [("A", 1), ("B", 2), ("C", 4), ("D", 8), ("E", 16), ("F", "all")]
TRACKS = {"if": "instruction", "spatial": "spatial", "manip": "manip", "robust": "robust"}
TRACK_ORDER = ["instruction", "spatial", "manip", "robust"]
SKIP_FOR_NOW = {"g2op_manip_scoop_popcorn": "owner_skip_popcorn_for_now"}
PACKAGE = "source/geniesim_benchmark/src/geniesim_benchmark"
# Official code lines whose semantics define the universe enumerated below.
CODE_GUARDS = {
    PACKAGE + "/benchmark/task_benchmark.py": [
        'scene_instance_ids = sorted([int(name) for name in os.listdir(sub_task_path) if name.isdigit()])',
        'if num_instances > 0 and num_instances < len(scene_instance_ids):',
        'rng = np.random.RandomState(getattr(self.args, "seed", 0))',
        'rng.choice(scene_instance_ids, size=num_instances, replace=False).tolist()',
        'specific_task_files = sorted(glob.glob(task_folder + "/*.json"))',
        'for file_idx, episode_file in enumerate(specific_task_files):',
        'gen_seed = seed + instance_id * 1000 + file_idx',
        'episode_count = 1 if self.args.preview else len(self.env.task.instructions)',
        'episode_seed = seed + instance_id',
        'for episode_id in range(self.args.num_episode * episode_count):',
        'gen_instruction.get("enable", False)',
    ],
    PACKAGE + "/benchmark/tasks/llm_task.py": [
        'self.instructions = instr_info["instructions"]',
        'self.instructions = [""]',
        'idx = self.current_episode_id % len(self.instructions)',
        'if len(entries) != len(self.instructions):',
        'entries = table.get(sub_task_name, {}).get(str(instance_id))',
        'self.current_episode_id = episode_id',
    ],
    # The scoring problem follows the same episode index as the instruction text.
    PACKAGE + "/plugins/ader/action/action_parsing.py": [
        'idx = env.task.current_episode_id % len(env.task.instructions)',
        'problem = select_scoring_problem(problems["problem" + str(idx + 1)], robot_cfg)',
    ],
    PACKAGE + "/plugins/tgs/layout/task_generate.py": [
        'output_file = os.path.join(save_path, f"{task_name}_0.json")',
        'for _ in range(num_variants):',
    ],
    PACKAGE + "/config/params.py": [
        'num_instances: int = 0',
        'instance_ids: str = ""',
    ],
}


class Reader:
    def __init__(self, root):
        self.root, self.sha256 = root, {}

    def text(self, rel):
        data = (self.root / rel).read_bytes()
        self.sha256[rel] = hashlib.sha256(data).hexdigest()
        return data.decode()

    def json(self, rel):
        return json.loads(self.text(rel))


def scalar(text, name, default=None):
    block = re.search(r'^benchmark:\s*\n((?:[ \t].*\n|\n)*)', text, re.M)
    if not block:
        raise ValueError("missing benchmark block")
    values = re.findall(r'^  ' + re.escape(name) + r':\s*([^#\n]+)', block[1], re.M)
    if not values:
        return default
    if len(values) != 1 or not re.fullmatch(r'[A-Za-z0-9_.-]+', values[0].strip()):
        raise ValueError("ambiguous benchmark scalar: " + name)
    return values[0].strip()


def task_file_count(gen):
    """Number of files TaskGenerator.generate_tasks writes (product of enabled dims)."""
    def on(cfg):
        return bool(cfg.get("enable", False)) and cfg.get("num", 0) >= 1
    lights = gen.get("lights", {})
    has_values = any(isinstance(lights.get(k, []), list) and lights.get(k) for k in ("temperature", "intensity"))
    dims = []
    if on(lights) and has_values:
        dims.append(lights["num"])
    for key in ("init_base", "init_joint", "material", "joint_pd"):
        if on(gen.get(key, {})):
            dims.append(gen[key]["num"])
    camera = gen.get("camera", {})
    for key in ("noise", "drop_frame", "occlusion", "position"):
        if on(camera.get(key, {})):
            dims.append(camera[key]["num"])
    return int(np.prod(dims)) if dims else 1


def case_id(task, layout, instruction, task_file):
    suffix = "" if task_file == 0 else f"-task-file-{task_file}"
    return f"{task}-scene-{layout}-instruction-{instruction}{suffix}"


def enumerate_configs(reader):
    for rel, needles in CODE_GUARDS.items():
        text = reader.text(rel)
        missing = [n for n in needles if n not in text]
        if missing:
            raise ValueError(f"official code changed in {rel}: {missing}")
    conf = PACKAGE + "/benchmark/config"
    perturbation_rel = conf + "/instruction_perturbation.json"
    perturbation_table = None
    configs = []
    presets = sorted(p for p in (reader.root / PACKAGE / "config").glob("g2op_*.yaml")
                     if p.stem.split("_")[1] in TRACKS)
    for preset in presets:
        parts = preset.stem.split("_")
        track = TRACKS[parts[1]]
        text = reader.text(str(preset.relative_to(reader.root)))
        task_name, sub = scalar(text, "task_name"), scalar(text, "sub_task_name")
        seed, num_episode = int(scalar(text, "seed")), int(scalar(text, "num_episode"))
        num_instances = int(scalar(text, "num_instances", "0"))
        if scalar(text, "model_arc") != "corobot" or scalar(text, "instance_ids") is not None:
            raise ValueError("unsupported preset: " + preset.name)
        if scalar(text, "preview", "false") not in ("false", "False"):
            raise ValueError("preview preset: " + preset.name)
        eval_task = reader.json(f"{conf}/eval_tasks/{task_name}.json")
        robot = eval_task["robot"]["robot_cfg"]
        language = bool(eval_task.get("generalization", {}).get("instruction", {}).get("enable", False))
        files = task_file_count(eval_task.get("generalization", {}))
        scene_root = reader.root / conf / "llm_task" / sub
        all_layouts = sorted(int(p.name) for p in scene_root.iterdir() if p.is_dir() and p.name.isdigit())
        layouts = all_layouts
        if 0 < num_instances < len(all_layouts):
            layouts = sorted(np.random.RandomState(seed).choice(all_layouts, size=num_instances, replace=False).tolist())
        layouts = [int(x) for x in layouts]
        counts, fallback = {}, []
        for layout in layouts:
            rel = f"{conf}/llm_task/{sub}/{layout}/instructions.json"
            if (reader.root / rel).is_file():
                instructions = reader.json(rel)["instructions"]
            else:
                instructions = [""]  # official LLMTask fallback
            if not isinstance(instructions, list) or not instructions:
                raise ValueError("bad instructions: " + rel)
            counts[layout] = len(instructions)
            if language and instructions[0] != "":
                if perturbation_table is None:
                    perturbation_table = reader.json(perturbation_rel)
                entries = perturbation_table.get(sub, {}).get(str(layout))
                if not entries or len(entries) != len(instructions):
                    fallback.append(layout)
        episodes = []
        for layout in layouts:
            for f in range(files):
                for k in range(num_episode * counts[layout]):
                    episodes.append(dict(layout_id=layout, instruction_index=k % counts[layout], task_file_index=f,
                                         repeat_index=k // counts[layout]))
        if num_episode != 1:
            raise ValueError("num_episode != 1 needs repeat-aware case ids: " + preset.name)
        configs.append(dict(
            task=preset.stem, track=track, task_name=task_name, sub_task_name=sub,
            perturbation=parts[2] if track == "robust" else None, robot_config=robot, eval_seed=seed,
            num_episode=num_episode, num_instances=num_instances, available_layouts=len(all_layouts),
            layouts=layouts, task_files=files, language_perturbation=language,
            language_perturbation_fallback_layouts=fallback if language else None,
            skip_for_now=preset.stem in SKIP_FOR_NOW, skip_reason=SKIP_FOR_NOW.get(preset.stem),
            _episodes=episodes))
    found = {t: sum(c["track"] == t for c in configs) for t in TRACK_ORDER}
    if found != {"instruction": 10, "spatial": 8, "manip": 10, "robust": 50}:
        raise ValueError(f"unexpected preset counts: {found}")
    return configs


def build(reader, reference_path, revision):
    reference_bytes = reference_path.read_bytes()
    reference = json.loads(reference_bytes)
    configs = enumerate_configs(reader)
    by_task = {c["task"]: c for c in configs}
    if set(SKIP_FOR_NOW) - set(by_task):
        raise ValueError("unknown skip config")
    picks = {}
    for position, ref in enumerate(reference["cases"]):
        picks.setdefault(ref["task"], []).append((position, ref))
    mapping = {}
    for c in configs:
        key = ("robust:" + c["sub_task_name"]) if c["track"] == "robust" else c["task"]
        dev = set(reference["excluded_layouts"].get(c["sub_task_name"], []))
        canonical = c.pop("_episodes")
        ident = {(e["layout_id"], e["instruction_index"], e["task_file_index"]): e for e in canonical}
        head = []
        for position, ref in picks.get(c["task"], []):
            k = (ref["layout_id"], ref["instruction_index"], ref["task_file_index"])
            if k not in ident or ref["subtask"] != c["sub_task_name"] or ref["robot_config"] != c["robot_config"] \
                    or ref["eval_seed"] != c["eval_seed"]:
                raise ValueError("reference case outside official universe: " + ref["case_id"])
            if ref["layout_id"] in dev:
                raise ValueError("reference case on development layout: " + ref["case_id"])
            head.append((ident[k], "reference76", ref["case_id"]))
        taken = {id(e) for e, _, _ in head}
        rest = [e for e in canonical if id(e) not in taken]
        seed = [ORDER_SEED, zlib.crc32(key.encode())]
        perm = np.random.RandomState(seed).permutation(len(rest)).tolist()
        shuffled = [rest[i] for i in perm]
        tail = [(e, "shuffled", None) for e in shuffled if e["layout_id"] not in dev]
        tail += [(e, "development_layout", None) for e in shuffled if e["layout_id"] in dev]
        order = []
        for index, (e, source, ref_id) in enumerate(head + tail):
            row = dict(position=index + 1, case_id=case_id(c["task"], e["layout_id"], e["instruction_index"],
                                                             e["task_file_index"]),
                       layout_id=e["layout_id"], instruction_index=e["instruction_index"],
                       task_file_index=e["task_file_index"],
                       variant=f"full-instruction-{e['instruction_index']}-task-file-{e['task_file_index']}",
                       episode_seed=c["eval_seed"] + e["layout_id"],
                       generation_seed=c["eval_seed"] + e["layout_id"] * 1000 + e["task_file_index"],
                       source=source)
            if c["language_perturbation"]:
                row["instruction_overlay"] = e["layout_id"] not in c["language_perturbation_fallback_layouts"]
            order.append(row)
            if ref_id is not None:
                mapping[ref_id] = dict(config=c["task"], position=index + 1, case_id=row["case_id"])
        if len({r["case_id"] for r in order}) != len(order) or len(order) != len(canonical):
            raise ValueError("order is not a permutation: " + c["task"])
        c.update(order_key=key, development_layouts=sorted(dev & set(c["layouts"])), episodes=len(order),
                 order=order)
    if len(mapping) != len(reference["cases"]):
        raise ValueError("unmapped reference cases")
    for family in {c["sub_task_name"] for c in configs if c["track"] == "robust"}:
        rows = [c for c in configs if c["track"] == "robust" and c["sub_task_name"] == family]
        if len({json.dumps([(r["layout_id"], r["instruction_index"]) for r in c["order"]]) for c in rows}) != 1:
            raise ValueError("robust families are not paired: " + family)

    def counts(selector):
        out = {}
        for track in TRACK_ORDER + ["total"]:
            chosen = [c for c in configs if track in ("total", c["track"])]
            out[track] = dict(configs=len(chosen), episodes=sum(selector(c) for c in chosen),
                              runnable_configs=sum(not c["skip_for_now"] for c in chosen),
                              runnable_episodes=sum(selector(c) for c in chosen if not c["skip_for_now"]))
        return out

    levels = []
    for name, q in LEVELS:
        take = (lambda c: c["episodes"]) if q == "all" else (lambda c, q=q: min(q, c["episodes"]))
        cases, skipped = [], []
        for c in configs:
            (skipped if c["skip_for_now"] else cases).extend(r["case_id"] for r in c["order"][:take(c)])
        levels.append(dict(level=name, per_config=q, counts=counts(take), cases=cases, skipped_cases=skipped))
    generator = Path(__file__).resolve()
    return dict(
        version=1, name="staged-v1",
        description="RoboColiseum 官方 g2op 四赛道全体 episode 的分级、嵌套、分层评测协议；不含任何结果。",
        native_revision=revision, native_repository="https://github.com/AgibotTech/genie_sim",
        order_seed=ORDER_SEED, levels_per_config=[q for _, q in LEVELS],
        skip_for_now=[dict(task=t, reason=r) for t, r in sorted(SKIP_FOR_NOW.items())],
        reference_protocol=dict(path="inputs/representative-76-v1.json",
                                origin="Daedalus benchmarks/robocoliseum/representative-76-v1/protocol.json",
                                sha256=hashlib.sha256(reference_bytes).hexdigest(), cases=len(reference["cases"])),
        generator_sha256=hashlib.sha256(generator.read_bytes()).hexdigest(),
        universe=counts(lambda c: c["episodes"]),
        levels=[{k: v for k, v in lvl.items() if k not in ("cases", "skipped_cases")} for lvl in levels],
        reference_mapping=mapping,
        official_sources_sha256=dict(sorted(reader.sha256.items())),
        configs=configs,
        level_cases={lvl["level"]: dict(cases=lvl["cases"], skipped_cases=lvl["skipped_cases"]) for lvl in levels},
    )


def dump(value, indent=0):
    """Indented JSON in which flat rows (scalars or dicts of scalars) stay on one line each."""
    flat = lambda v: not isinstance(v, (dict, list)) or (isinstance(v, dict) and all(
        not isinstance(x, (dict, list)) or (isinstance(x, list) and all(not isinstance(y, (dict, list)) for y in x))
        for x in v.values()))
    pad, inner = " " * indent, " " * (indent + 1)
    if isinstance(value, dict) and value and not (flat(value) and len(json.dumps(value)) < 100):
        items = [f"{inner}{json.dumps(k, ensure_ascii=False)}: {dump(v, indent + 1)}" for k, v in value.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, list) and value and not (all(not isinstance(v, (dict, list)) for v in value)
                                                  and len(json.dumps(value)) < 100):
        if all(flat(v) for v in value):
            items = [inner + json.dumps(v, ensure_ascii=False) for v in value]
        else:
            items = [inner + dump(v, indent + 1) for v in value]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return json.dumps(value, ensure_ascii=False)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--genie-root", required=True, type=Path, help="Genie Sim checkout (or exact file subset)")
    parser.add_argument("--genie-revision", default="1c925cde6ebfef167d34e946d4641f134db89dd0")
    parser.add_argument("--reference", type=Path, default=here / "inputs/representative-76-v1.json")
    parser.add_argument("--output", type=Path, default=here / "protocol.json")
    args = parser.parse_args()
    root = args.genie_root.resolve()
    if (root / ".git").exists():
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        if head != args.genie_revision:
            raise SystemExit(f"genie checkout at {head}, expected {args.genie_revision}")
    result = build(Reader(root), args.reference, args.genie_revision)
    args.output.write_text(dump(result) + "\n")
    print(json.dumps({lvl["level"]: {t: lvl["counts"][t]["runnable_episodes"] for t in TRACK_ORDER + ["total"]}
                      for lvl in result["levels"]}, ensure_ascii=False))
    print(json.dumps({"universe": {t: result["universe"][t]["episodes"] for t in TRACK_ORDER + ["total"]}}))


if __name__ == "__main__":
    main()
