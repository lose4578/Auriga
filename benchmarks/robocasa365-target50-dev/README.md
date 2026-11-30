# RoboCasa365 Target50 Development Protocol

Benchmark group name: **`robocasa365-target50-dev`**. It pins the development cells of the v1 Auriga RoboCasa release: all **50 Target50 tasks** (18 `atomic`, 16 `composite_seen`, 16 `composite_unseen`) × environment **seeds 1–50** on the RoboCasa **`target`** split, **layout 0**, one fresh worker process per cell — **2,500 cells** in total. Partition files select the smaller panels used for porting and iteration.

**This is not the official RoboCasa365 leaderboard protocol.** The official runner (`openpi` `examples/robocasa`) evaluates `split=pretrain` with `seed=7` and 50 sequential resets per task under the official per-task horizon. Results on this group are development measurements only and must never be reported as leaderboard results; see `reference_protocol.official_protocol_difference` in [`group.json`](group.json). The official protocol is the [`robocasa365-target50-official`](../robocasa365-target50-official/README.md) group (`robocasa.trial_protocol=official_sequential`); the generator refuses the official cells (split `pretrain` with seed 7) in every other group, and this group's adapter refuses a sequential trial protocol.

## Cases and Identity

[`cases.csv`](cases.csv) has one row per cell with columns `case_id, task, category, split, seed, layout_id`, in the released order (seed-major, tasks alphabetical). It is derived without any outcome-based filtering from `benchmarks/target50-2500.json` of the private repository `StellarEdge-AI/Auriga-Robocasa` at `e3313d6871cc5ea618f7d02004a615ad2667cc57` (sha256 `a741a49b22ab834989226ffb06d384cf818dfe40efe2f686163663dfff24ea62`) by [`derive_cases.py`](derive_cases.py), which also writes the partition files. The cases checksum and the source digest are recorded in [`group.json`](group.json).

| Field | Meaning |
| --- | --- |
| `case_id` | `<task>__<split>__g<seed>__l<layout_id>`, for example `OpenDrawer__target__g2__l0`. |
| `split` | RoboCasa dataset split (`target`); the library scene identity uses it as `variant`. |
| `seed` | RoboCasa environment seed of the episode; the library scene identity uses it as `eval_seed`. |
| `layout_id` | Always `0`: a case runs one seed of one task in a fresh process; there are no sequential resets. |
| `category` | `atomic`, `composite_seen` or `composite_unseen`; fixed per task and used for the 18/16/16 weighting. |

The generated queue manifest's `protocol_cases` carry `variant=split` and `eval_seed=seed`, so the Experiment Library pairs runs by `(task, target, seed, 0)`. RoboCasa can draw a different scene for the same seed on repeated runs: confirm scene identity (for example the first agent-view frame) before reading a paired difference as a method effect.

## Partitions

| File | Cells | Selection | Use |
| --- | ---: | --- | --- |
| [`partition-t340.json`](partition-t340.json) | 340 | atomic seeds 1–10, composite seeds 1–5 | The v1 baseline panel. Its baseline run was scored by the first scored result per cell; `scripts/robocasa_report.py` reports first attempts only, so compare first-attempt results with the baseline's first-attempt figures. |
| [`partition-t50-s2.json`](partition-t50-s2.json) | 50 | all 50 tasks, seed 2 | Port parity run. |
| [`partition-s50.json`](partition-s50.json) | 50 | all 50 tasks, seed 1 | Single-seed development set. |
| [`partition-s150.json`](partition-s150.json) | 150 | all 50 tasks, seeds 1–3 | Regression and confirmation set. |
| [`partition-w55.json`](partition-w55.json) | 55 | 11 weak composite tasks, seeds 1–5 | Fast iteration on the weakest tasks. |
| [`partition-w33.json`](partition-w33.json) | 33 | the same 11 tasks, seeds 1–3 | Quick re-checks. |

The weak tasks are the 11 composite tasks that were weakest under the v1 release condition on seeds 1–5: `CategorizeCondiments`, `GarnishPancake`, `HeatKebabSandwich`, `MakeIceLemonade`, `PackIdenticalLunches`, `SeparateFreezerRack`, `SteamInMicrowave`, `StirVegetables`, `StoreLeftoversInBowl`, `WaffleReheat`, `WashFruitColander`. A RoboCasa partition is a list of `blocks`, each a cartesian product of `tasks` × `seeds`; blocks may not overlap or name cells outside `cases.csv`, and the selected rows keep the canonical `cases.csv` order.

## Generating Manifests

Run from the root of the checkout that will be frozen for the queue, with a fresh run root per batch:

```sh
BATCH=parity-001
PANEL=robocasa365-target50-dev
CONFIG=/path/to/evaluated-robocasa-config.json   # resolves backend.environment=robocasa
RUN_ROOT="$HOME/exp/auriga/benchmark/$PANEL/$BATCH"
mamba run -n Auriga python scripts/benchmark_group.py \
  --group "$PANEL" \
  --partition "benchmarks/$PANEL/partition-t50-s2.json" \
  --config "$CONFIG" \
  --run-root "$RUN_ROOT/runs" \
  --output "$RUN_ROOT/queue-manifest.json" \
  --max-parallel 14 --max-cases-per-gpu 2
```

The RoboCasa adapter requires `backend.environment=robocasa` and `robocasa.split=target` in the resolved configuration (`auriga_adapter.required_config`, read from the resolved settings, defaults included), so a configuration with another split cannot produce cases labelled `target`; it rejects the ARX-only `pi05` tool, and validates every case with the queue's own command builder without starting anything. The group declares `grasp_memory_isolation: fresh_per_attempt`: every case receives its own grasp-memory directory under `--memory-root` (default `<run-root>/case-memories/<case_id>`), which must not exist yet and must neither contain nor sit inside a case run directory. The queue re-verifies at preflight and immediately before each launch that the directory is absent or empty, and gives a retry the fresh sibling `<grasp_memory_dir>.oom-retry-NN` (see [Configuration](../../docs/development/configuration.md#evaluation-queue-experiment-library-and-standalone-workflows)). `--max-cases-per-gpu` writes the queue's per-GPU case cap into the manifest. A configuration with `robocasa.compliance` set gets opaque directories instead (`case_naming: opaque_per_attempt`): every run and memory directory is a random case token and relaunches draw fresh ones, while titles, tags and `protocol_cases` keep the case identity for the report and the library; choose a run root that names no task, seed or split. Launch the manifest with `python -m auriga.apps.evaluation.queue` as described in the [Experiment Completion Hook](../../docs/development/experiment-completion-hook.md).

## Retries and Reporting

The queue retries a case only after an infrastructure failure the RoboCasa backend declares retryable — a corrupted offscreen render (`robot_render_corrupted`) or a native GPU allocation failure — and only into a fresh run and memory directory ([Benchmark OOM Retries](../../docs/development/benchmark-oom-retries.md)). Results are reported on the **first attempt only**: a retry never replaces the first attempt's outcome, and unscored or missing cells stay in every denominator as non-successes. The weighted score is `(18 × atomic + 16 × composite_seen + 16 × composite_unseen) / 50` over the category means of per-task fixed-denominator success rates (`reporting` in [`group.json`](group.json)).

[`scripts/robocasa_report.py`](../../scripts/robocasa_report.py) computes these figures offline from the generated manifest (or the queue's `config.json`) and each case's first-attempt `summary.json`, read through the shared scoring policy; retry directories are never read:

```sh
mamba run -n Auriga python scripts/robocasa_report.py \
  --manifest "$RUN_ROOT/queue-manifest.json" --queue /path/to/queue-output \
  --baseline /path/to/baseline-cells.csv --baseline-success-column success \
  --output /path/to/new-report.json --cells-csv /path/to/new-cells.csv
```

The primary view is `first_launch_strict` (each cell's first launch); with `--queue` the report adds `first_verdict` (the first attempt with a scored verdict in launch order; a cell without one counts as a failure) and `relaunches` (counts by phase, `pre_start` or `mid_episode`, and by the native failure behind them, plus the failures the compliant relaunch rule refused). `--scene-fingerprints` (a CSV of `task, seed, candidate, baseline` fingerprints) restricts the `--baseline` pairing to cells whose two runs drew the same scene and counts the excluded ones. The report keeps every protocol cell in the denominator (`success_rate`) and adds `process`: termination reasons, delivered model completions per episode, budget exhaustion, actor continuations and the provider-reported `served_models` of the first attempts, for comparisons that pre-register process tolerances. It reports scored coverage and the scored-only rate beside the success rate, and returns no weighted rate when a panel lacks one of the three categories. `--queue` attaches the queue's own first/final attempt records and lists any disagreement as a diagnostic. `--baseline` pairs the same `(task, seed)` cells with a per-cell CSV whose success column holds `1/0/true/false` (empty or `null` for unknown): only cells scored in this run and known in the baseline are paired, and the report gives the discordant cells, the net difference, an exact two-sided McNemar p-value and per-category counts, plus fixed-denominator successes over the shared cells. The `--cells-csv` output (`task, seed, category, case_id, success, outcome, run_dir`) is itself a valid baseline for the next comparison.

## Re-deriving the Cases

```sh
mamba run -n Auriga python -I benchmarks/robocasa365-target50-dev/derive_cases.py \
  /path/to/Auriga-Robocasa/benchmarks/target50-2500.json /tmp/robocasa-derived
AURIGA_ROBOCASA_V1_PROTOCOL=/path/to/Auriga-Robocasa/benchmarks/target50-2500.json PYTHONPATH=tests \
  mamba run -n Auriga python -m unittest test_benchmark_group
```

The script refuses a source whose sha256 differs from the pinned digest and never overwrites files. With `AURIGA_ROBOCASA_V1_PROTOCOL` set, `test_benchmark_group` re-derives `cases.csv` and every partition and compares them byte for byte; without it that one test is skipped and the remaining checks verify coverage, identity, categories, partitions and memory isolation offline.
