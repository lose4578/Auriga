# RoboCasa365 Target50 Sequential Protocol, Development Cells

Benchmark group name: **`robocasa365-target50-sequential-dev`**. Development cells of the official sequential protocol (`robocasa.trial_protocol=official_sequential`): all **50 Target50 tasks** × **trials 0–2** on the development split **`target`** with the development seed **11**, one queue chain per task: **150 trials**. They exercise the protocol's machinery (the official construction, the snapshot chain, the hold steps, queue chains, the report) with the model, on cells that are never the official ones.

**These are not the official RoboCasa365 cells.** The official protocol is split `pretrain`, seed 7, 50 trials per task: the [official group](../robocasa365-target50-official/README.md), the only group that may generate those cells. Results here are development measurements and are never reported as leaderboard results.

## Cases, Partitions and Identity

[`cases.csv`](cases.csv) has columns `case_id, task, category, split, seed, trial` (`<task>__target__s11__t<trial>`, task-major), derived by [`derive_cases.py`](derive_cases.py) from the Target50 task list of [`robocasa365-target50-dev/cases.csv`](../robocasa365-target50-dev/cases.csv). The identity is the official group's (`variant` split, `eval_seed` seed, `layout_id` 0, `trial_index` trial); trial k > 0 depends on trial k-1 and inherits its snapshot.

| File | Trials | Selection | Use |
| --- | ---: | --- | --- |
| [`partition-p4x3.json`](partition-p4x3.json) | 12 | `CloseFridge`, `PreSoakPan`, `RinseSinkBasin`, `TurnOnSinkFaucet` × trials 0–2 | The live protocol smoke: a fridge door and three sink tasks, whose counters exercise the geom order the protocol depends on. |

Partitions here select chain prefixes (trials `0..n-1` of each task), never a trial without its predecessors.

## GPU-Host Commands

With the paths of the [official group's commands](../robocasa365-target50-official/README.md#gpu-host-commands) set, and the stack check and the scene-equality check passed:

```sh
cd "$AURIGA" && RUN_ROOT="$OUT/benchmark/robocasa365-target50-sequential-dev/smoke-001" && mkdir -p "$RUN_ROOT" && \
python3 - "$AURIGA/configs/robocasa-sequential-dev.json" "$RUN_ROOT/condition.json" <<PY
import json, sys
condition = json.load(open(sys.argv[1]))
condition["backend"].update(python="$ROBOCASA_PYTHON", root="$RPENT")
condition["robocasa"].update(assets_path="$ASSETS", sam_endpoint="$SAM")
condition["model"]["codex_home"] = "$CODEX_HOME_DIR"
json.dump(condition, open(sys.argv[2], "x"), indent=2)
PY
PYTHONPATH="$AURIGA" "$AURIGA_PYTHON" scripts/benchmark_group.py --group robocasa365-target50-sequential-dev \
  --partition benchmarks/robocasa365-target50-sequential-dev/partition-p4x3.json --config "$RUN_ROOT/condition.json" \
  --run-root "$RUN_ROOT/runs" --output "$RUN_ROOT/queue-manifest.json" --max-parallel 4 --max-cases-per-gpu 2
PYTHONPATH="$AURIGA" "$AURIGA_PYTHON" -m auriga.apps.evaluation.queue "$RUN_ROOT/queue-manifest.json" --output "$RUN_ROOT/queue"
PYTHONPATH="$AURIGA" "$AURIGA_PYTHON" scripts/robocasa_official_report.py --manifest "$RUN_ROOT/queue-manifest.json" \
  --queue "$RUN_ROOT/queue" --output "$RUN_ROOT/report.json"
```

What the smoke must show, per trial (`summary.json` `trial_protocol`, the worker's `private/robot/trial_rng_snapshot*.json`): trial k's input snapshot is trial k-1's output (`chain_integrity.consistent`) and none is stale (`chain_integrity.stale_inputs` empty), `official_reset_ordinal` k+1 and `resets_in_process` 2, the hold steps after an actor that stopped (`padding`), also after a provider failure (listed in `infrastructure_errors` with its scored outcome), a verdict only after them, no trial term in the model's requests, and no chain break. Launch it through the completion hook ([Experiment Completion Hook](../../docs/development/experiment-completion-hook.md)) like any queue.
