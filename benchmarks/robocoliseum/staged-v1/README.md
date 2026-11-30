# RoboColiseum staged nested evaluation protocol staged-v1

[`protocol.json`](protocol.json) freezes **every** episode of the four official g2op tracks and gives each task
configuration a fixed order. Taking the first q episodes of every configuration gives six nested evaluation levels,
A to F. The file holds only the protocol, no results. It is generated offline by [`generate.py`](generate.py): no
simulator, model or queue is started and no network is used, the output carries no timestamp, and a rerun is byte
for byte identical.

## Sources

- Genie Sim `1c925cde6ebfef167d34e946d4641f134db89dd0` (a clean checkout). The script reads the 78
  `config/g2op_{if,spatial,manip,robust}_*.yaml` files, the matching `benchmark/config/eval_tasks/<task_name>.json`,
  `llm_task/<sub_task>/<layout>/instructions.json` of every scene of the sub-tasks involved, and
  `instruction_perturbation.json`. The sha256 of each file is recorded in `official_sources_sha256` (814 files).
- The 76-case representative protocol: [`inputs/representative-76-v1.json`](inputs/representative-76-v1.json),
  copied byte for byte from Daedalus `benchmarks/robocoliseum/representative-76-v1/protocol.json` (commit `d9c887b`,
  sha256 `3710c7c7…2771`).

## The episode universe

The enumeration follows the official `TaskBenchmark._evaluate_policy_impl`. The script asserts that each official
code line it depends on is still present; when the upstream semantics change, the script fails instead of silently
changing the denominator.

1. Scenes are all numeric directories under `llm_task/<sub_task>`. When `0 < num_instances < number of scenes`, they
   are sampled with `np.random.RandomState(seed).choice(scenes, num_instances, replace=False)` and then sorted.
2. Each scene expands every generated task file. The number of generated files is the product of `num` over the
   enabled dimensions of `TaskGenerator`. In all 78 configurations the perturbations are sampled at run time
   (`num=0`), so each has exactly one file, `task_file_index=0`.
3. Each file runs `num_episode × len(instructions)` episodes, and episode `episode_id` uses instruction
   `episode_id % len(instructions)`. All 78 configurations have `num_episode` 1 and `seed` 1.

Identity fields recorded per episode: `task` (the preset name), `track`, `task_name`, `sub_task_name`, `layout_id`,
`instruction_index`, `task_file_index`, `eval_seed=1`, `variant`, `robot_config`, and the official derived seeds
`episode_seed = seed + layout` and `generation_seed = seed + layout×1000 + file`. Track names follow this repository's
`instruction / spatial / manip / robust`, which correspond to `if / spatial / manip / robust` in the 76-case protocol.

| Track | Configurations | Episodes | Notes |
| --- | ---: | ---: | --- |
| Instruction | 10 | 907 | every scene × every instruction; pick_block_number has 107 episodes, the others 100 or 50 |
| Spatial | 8 | 240 | 30 scenes × 1 instruction |
| Manipulation | 10 | 160 | includes 20 scoop_popcorn episodes (skipped for now) |
| Robustness | 50 | 1,760 | 10 IF tasks × 5 perturbations; `num_instances: 10` samples 10 **scenes**, each still runs every instruction, so each perturbation has 352 episodes |
| Total | 78 | **3,067** | 3,047 runnable |

Robustness is not 50 × 10 = 500 episodes. The official loop runs every instruction on each sampled scene, and
`num_instances` limits only the number of scenes. The five perturbations of one IF task sample the same scenes (all
use seed 1). The instructgen rewrite table covers all 100 sampled scenes with as many entries as the original
instructions, so it never falls back to the original instruction (`instruction_overlay=true` on every episode).

## The fixed order of each configuration

1. **The selections of the 76-case protocol** come first, in their order in that protocol. IF, Spatial and Manip
   have 2 cases per configuration; Robust has 1 case in each of the 20 configurations of 4 sub-tasks × 5
   perturbations (the matching IF anchors), and the other 30 Robust configurations have none.
2. **The remaining episodes**: starting from the canonical `(layout, task_file, instruction)` order, one permutation
   with `np.random.RandomState([20261107, crc32(order_key)])`. `order_key` is normally the preset name; Robust uses
   `robust:<sub_task>`, so the five perturbations of one sub-task have exactly the same order and can be compared
   pairwise (the script asserts this).
3. **The development scenes in the 76-case protocol's `excluded_layouts`** (layout 0 for most tasks; also
   pick_block_color 0–2, stack_bowls 0–2, place_block_into_box 0–3, pick_billiards_color 0/2,
   place_object_relative_position 0/6) keep their relative order after the permutation and move to the end as a
   block.

Each row's `source` field names its origin: `reference76`, `shuffled` or `development_layout`. `reference_mapping`
gives, for every case of the 76-case protocol, its configuration and position in the new protocol (counted from 1).

## Levels

Level q takes the first `min(q, n)` episodes of each configuration, so every lower level is a prefix of the higher
ones. `scoop_popcorn` stays in the universe but is marked `skip_for_now` (the popcorn task is skipped for now). Its
episodes are listed separately in `skipped_cases` at every level and are not counted as runnable.

| Level | Per configuration | Instruction | Spatial | Manip | Robust | Runnable total | With popcorn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1 | 10 | 8 | 9 | 50 | **77** | 78 |
| B | 2 | 20 | 16 | 18 | 100 | 154 | 156 |
| C | 4 | 40 | 32 | 36 | 200 | 308 | 312 |
| D | 8 | 80 | 64 | 72 | 400 | 616 | 624 |
| E | 16 | 160 | 128 | 120 | 740 | 1,148 | 1,164 |
| F | all | 907 | 240 | 140 | 1,760 | 3,047 | 3,067 |

- 48 episodes of A are exactly the first selections of the 76-case protocol: IF 10, Spatial 8, Manip 10 (popcorn
  skipped), Robust 20. The other 30 Robust configurations take the first episode after the permutation.
- B contains all 76 cases of the 76-case protocol.
- A to D contain no development scene; E contains 4 (configurations with only 10 scenes reach layout 0 at their
  10th episode), and F contains 141 runnable development-scene episodes.
- A configuration with fewer scenes than q takes all of them at that level: for example the four 10-scene Manip
  tasks at level E, and the 10 Robust configurations of pick_block_size and straighten_object.

## Regenerating and checking

```sh
# A full official checkout (the script checks its git HEAD)
"$AURIGA_PYTHON" -I benchmarks/robocoliseum/staged-v1/generate.py --genie-root <Genie Sim checkout>
```

`--genie-root` may also point at a subset holding only the files above, with the same directory layout; the git check
is then skipped. The frozen version was generated twice on each of two inputs, a full checkout (NumPy 2.5.3, Python
3.12) and a file subset (NumPy 1.26.3), and all four outputs are identical (sha256 `f9df62ea…2a53`).
`generator_sha256` records the script's own hash, so a change to the script changes the output.

This protocol only fixes **which episodes run and in which order**. At execution time, non-zero layouts, non-zero
instruction indices, the instructgen instruction rewrites, the scoop robot configuration and the asset snapshot are
still the responsibility of the harness and the asset preparation.
