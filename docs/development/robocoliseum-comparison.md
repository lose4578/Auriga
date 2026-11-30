# RoboColiseum: three-framework comparison

This integration prepares and runs the same eight native cases with Auriga,
PyRUA-Lean and Agent2Act. The experiment compares complete published systems;
it is not a single-variable ablation or a reproduction of the full leaderboard.
The checked-in protocol contains **no experiment results**.

## Frozen protocol and method settings

[`small-comparison-v1.json`](../../benchmarks/robocoliseum/small-comparison-v1.json)
was checked against Genie revision `1c925cde6ebfef167d34e946d4641f134db89dd0`.
Every row selects layout `0`, original instruction index `0`, original generated
task file index `0`, and seed `1`. Instruction index and native instruction `id`
are different: the original instruction object is preserved, including its ID.

| Track | Presets |
| --- | --- |
| Instruction | `g2op_if_pick_block_color`, `g2op_if_pick_block_number`, `g2op_if_straighten_object` |
| Spatial | `g2op_spatial_place_object_relative_position` |
| Manipulation | `g2op_manip_place_block_into_box`, `g2op_manip_pour_workpiece` |
| Robustness | `g2op_robust_camposgen_pick_block_color`, `g2op_robust_camqualgen_pick_block_color` |

| Method | Model / reasoning | Model output and wall budget |
| --- | --- | --- |
| Auriga | Astra / high | No comparison-added response or episode wall limit |
| PyRUA-Lean | Sol / high | Published `32000` output tokens, on-demand images, `1800 s` episode budget |
| Agent2Act | Astra / high | Published G2 recipe, `16384` output tokens; no comparison-added episode limit |

`null` means no added limit, not zero or an arbitrarily large replacement.
Native task budgets, checks and termination remain active. Agent2Act retains
five-candidate motion selection, raw-depth queries, its static-calibration
fallback, 10-row motion / 50-row body prefixes, 1000-row completion holds, and
its configured network retries. These are method differences, as are SAM and
the distinct model used by PyRUA-Lean. Record configured and actually reported
model identities separately. No API keys belong in case JSON or command lines.

All cases explicitly set native `pause_physics_during_inference=true`. The
current Genie default is false, so this is a declared common simulation
condition, not an assertion that the papers used the same flag. An environment
action row is not an LLM response or an Isaac physics tick. Native checks update
every 30 environment action rows. The runner does not issue extra holds,
replace a policy's completion behavior, or truncate its model calls.

## Preparing deployment bindings

Use the Miniforge `Auriga` environment for this repository. Genie/Isaac,
PyRUA-Lean and Agent2Act use their own pinned interpreters. Prepare isolated
Auriga and Genie worktrees for each case before calling the preparation command;
policy source checkouts must be frozen too. Native assets may be shared read-only.
The runner refuses a nonempty native `output/` directory.

The bindings JSON is an array with exactly one entry for each condition/task
pair (24 entries). Example shape, with real absolute deployment paths supplied
by the operator:

```json
{
  "condition": "agent2act",
  "task": "g2op_if_pick_block_color",
  "cwd": "/experiment/worktrees/agent2act-color/auriga",
  "native": {
    "root": "/experiment/worktrees/agent2act-color/genie",
    "python": "/deployment/isaac-python",
    "assets_root": "/deployment/geniesim-assets",
    "pause_physics_during_inference": true
  },
  "policy": {
    "root": "/experiment/worktrees/agent2act-color/genie/source/agent2act",
    "source_root": "/experiment/worktrees/agent2act-color/genie",
    "python": "/deployment/agent2act-python",
    "host": "127.0.0.1",
    "port": 18901,
    "endpoint_env": "API_BASE_URL",
    "api_key_env": "OPENAI_API_KEY"
  }
}
```

`root` is the process working directory. `source_root` identifies its Git
checkout when the working directory is a subdirectory. Interpreters may be
deployment wrappers, but they must preserve arguments, exit status, process
ownership and the shared absolute paths. Every case needs a distinct policy
port. SAM access uses the upstream PyRUA environment configuration; the
preparation step neither starts SAM nor changes the baseline implementation.

Auriga additionally supplies `policy.config`, an absolute configuration template,
and `policy.command` as an argument array for its gateway. Preparation freezes
the template content and checksum. The substitutions are `{run_dir}` (the private
policy subdirectory), `{case_file}`, `{config_file}`, `{host}`, and `{port}`.
No shell interpolation is used. The runner generates `policy-config.json` with
the selected case, queue GPU, bridge address, empty case-local memory,
`native_memories=false`, and `max_completed_responses=null`; it never inherits
a shared grasp-memory directory. Use `--config {config_file}` in the command.

```sh
mamba run -n Auriga python -m auriga.apps.robocoliseum.prepare \
  --protocol benchmarks/robocoliseum/small-comparison-v1.json \
  --bindings /deployment/comparison-bindings.json \
  --output /experiment/benchmark/comparison-attempt-01 \
  --registry /experiment/service/experiment-groups.json
```

The output directory must be new and inside the archive. The registry must
already exist at its canonical location. Preparation verifies native preset,
instruction and task-definition bytes, freezes source heads/dirty patches and
untracked source hashes, writes case JSON plus one queue manifest, and atomically
adds three separate registry groups. It rereads the registry under a writer lock
and preserves unrelated entries. Scores are not copied into the registry.

## Queue and single-case lifecycle

The queue dispatch field is `robocoliseum_case`, an absolute path to the frozen
case JSON. `queue_command` verifies its identity against the ordinary queue
fields and constructs:

```sh
mamba run -n Auriga python -m auriga.apps.robocoliseum \
  --case /experiment/benchmark/comparison-attempt-01/cases/CASE.json --gpu 4 --check
```

`--check` is read-only and starts nothing. Actual runs must be submitted through
`auriga.apps.evaluation.queue` with the completion hook configured; do not launch
this single-case command by hand to bypass queue admission. The generated
manifest requests GPU4–7, `max_parallel=4`, `max_cases_per_gpu=1`, and disables automatic OOM retries.
Follow the [completion-hook contract](experiment-completion-hook.md); stop the
agent turn after submission and inspect results only after its callback.

The case runner starts the policy, confirms its fresh listening port, and then
starts the official native application. The 180-second policy **startup**
timeout is an infrastructure check, not an episode/model reasoning deadline.
There is no new episode watchdog. Shutdown addresses only owned process groups;
forced cleanup and unresolved group exit are recorded explicitly.

Docker cleanup has a separate evidence boundary: the Python/Docker-client
wrapper exiting does not prove its container stopped. The wrapper records the
owned container ID, host PID/start ticks when available, inspected terminal
Docker state and confirmed removal. A passive native hook records the actual
`SimulationApp.close` call; normal return, interrupted exit and delivery failure
remain distinct. `native_cleanup_projection` combines matching case/container
receipts into `cleanup.robot` for the existing queue. Missing container stop
evidence leaves `process_exit_confirmed=false` and keeps GPU admission quarantined;
an exited wrapper PID is never substituted for the native worker identity.

The upstream CLI selects layouts but otherwise iterates all their instructions.
The native wrapper therefore restricts the first environment's original
instruction list to its first entry, verifies the actual instruction/seed/layout,
and requests shutdown only after the first official result is cached. It does
not edit native task files, checkers, physics or scores. `native-selection.json`,
`native-started.json`, and `native-result-binding.json` record these facts
privately. Native exit status and task success remain distinct.

Explicit `native_validation` cases also enable a private passive hook on native
observation capture. `private/native-diagnostics.jsonl` binds raw renderer
projection/view matrices, reference clocks, independently read Fabric base poses,
physical articulation gripper limits and the Fabric world poses of `arm_*_end_link` and `gripper_*_center_link` (with the centre's offset in the end-link frame, in metres) to the formal native `snapshot_id`. The acceptance driver's `finish` is `wait` (default, `robot_wait` actions) or `terminal_hold` (the backend finalization hold).
The hook returns the original observation object without extra fields and never
advances simulation. Its projection check catches focal-length and frame errors
without reusing the producer's K derivation. The active OpenCV pinhole lens is checked using independently read renderer intrinsics and all twelve coefficients. Unsupported lens models, missing clocks or unavailable readbacks remain unavailable; a self-consistent public K alone is not independent calibration evidence.

## Scoring and evidence

The evaluator accepts exactly one official `evaluate_ret*.json` detail row,
bound by native task UID, instruction, subtask, scene identity and condition.
The source must be inside that case's isolated native output. It preserves a
byte-identical result copy before worktrees are retired. Nonzero result codes,
missing/faulty bindings, duplicate rows, incomplete results and VLM scores without
supported execution evidence remain `null`; valid zero scores are retained.
The eight-case set excludes the VLM-scored popcorn task.

The primary per-case score is the arithmetic mean of official `STEPS`; `E2E`
is reported separately. Reports retain the full denominator, scored coverage,
per-track means, and a track macro mean only when all selected cases are scored.
The separately labelled fixed-denominator lower bound is not an imputed native
score. No result is selected by maximum score. Recoveries need new registered
attempts and the repository's first-formal-score rule.

After the completion callback:

```sh
mamba run -n Auriga python -m auriga.apps.robocoliseum.report \
  --manifest /experiment/benchmark/comparison-attempt-01/manifest.json \
  --output /experiment/reports/comparison-attempt-01.json
```

The report file must be new and outside all original runs. Model traces remain
under the private policy output. After native process exit is confirmed,
`archive_native_media` copies the original `.mp4`/`.webm` files into the outer
run's `native-media/` and writes `native-media.json` for the existing library
media reader. The original paths, bytes and modification times remain intact;
the report records byte-copy integrity separately from unverified decoding
quality. The helper refuses active-native copies, symlinks, or conflicting
existing evidence, and never rewrites the original summary or creates a Store.
Do not retire native worktrees before preserving recordings. The library indexes
each registered outer run and stops descending there, so nested Auriga gateway
metadata does not create another experiment. Task review reads the bound
archived official instruction from `case.json` when an outer run has no Store;
it does not read evaluator rules to fill that description.

CPU regressions live in `tests/test_robocoliseum_evaluation*.py` and cover source
binding, exact case selection, official failure versus interruption, immutable
scoring reads, missing denominators, baseline configuration preservation and
owned process cleanup. They do not launch Isaac, a model, or a benchmark.

Finite policy drivers get a post-native delivery window before owned-process cleanup: PyRUA up to its published 120-second verdict/teardown allowance, Auriga and native acceptance up to 30 seconds. This begins after the native process exits and cannot extend task execution. Agent2Act remains a persistent service stopped by its runner. Missing final policy artifacts stay unknown even when independent native scores are valid.


## Model transport used for the formal comparison

The successful baseline smoke runs exposed long SSH transport outages. The formal
comparison therefore uses a project-owned loopback TCP-to-Unix byte relay and a
reverse Unix-socket SSH forward to the same configured provider. A reconnect
replaces only that owned socket path; it does not wait for a stale remote TCP
listener to disappear. The relay does not parse, log or transform model bodies,
and never retries or replays requests. Provider authentication, framework models,
non-streaming settings and native timeout/retry policies stay unchanged.

The service plan, executable/unit source pins, unauthenticated connectivity test,
controlled reconnect and no-replay fixture are archived in the deployment
receipts. An authenticated model-catalog check verifies configured model names
without generating a model response. Actual response model labels and failures
are still checked after each case; transport readiness is not a guarantee of
uninterrupted future network access.


PyRUA's local external-simulator adapter uses a public injected session. The
runner publishes a private process-exit notice only after identity-matched
native container exit and a finalized official result. The injected benchmark
wrapper honors that notice only after the original episode-close message, then
ends the local reconnect grace so native result files can finish writing.
Online reconnect grace, policy prompts, planner budgets and control behavior
remain upstream-owned. A disconnect, unscored native failure, foreign case,
negative wrapper exit or symlinked evidence cannot trigger this notice.
