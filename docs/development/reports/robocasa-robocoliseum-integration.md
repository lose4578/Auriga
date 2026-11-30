# RoboCasa365 and RoboColiseum integration

## Sources and scope

This change targets `lose4578/Auriga/main` at `dc22d90` and brings in two forks developed in private repositories.
The integration was done on a private branch, `integrate/robocasa-robocoliseum`, as real merges that keep both
histories. It is published as one squashed commit with that branch's final tree: the fork histories still contain
the internal records and operator details removed below, so they stay in the private repositories. Commit hashes in
this report refer to the private branch and the source forks, and do not resolve in the public repository.

| Source | Branch and commit | What it brings |
| --- | --- | --- |
| `StellarEdge-AI/Auriga-Robocasa` (private) | `relay/c5-final` `48f64ee`: the code of the 340-cell development run (`5fd7cdd`, "v2 final") plus one step-economy fix (`48f64ee`: a base-calibration probe that cannot move the base leaves that drive on the constant map). 249 commits on top of `dc22d90`. | The RoboCasa365 Target50 backend (PandaOmron, MuJoCo worker), `configs/robocasa-*.json`, the groups `robocasa365-target50-{dev,official,sequential-dev}`, the step budget and step economy within the official horizon, public task rules v2, carry safety and the MuJoCo 3.3.1 official stack. |
| `StellarEdge-AI/Auriga-RoboColiseum` (private) | `s2-iter2` `ff2208d` (225 commits since its fork point `3e1be75`; it contains every other `s2-*` branch) and `s2-hosted-docker` `61715b1` (the one commit `s2-iter2` lacks). | The GenieSim CoRobot / RoboColiseum 2.0 Season II backend and embodiment profiles (G2 OmniPicker, G2 crsB 90d finemanip and wbc, G1 OmniPicker, ARX-One, Agilex, Wuji), hosted mode and `deploy/robocoliseum-hosted`, in-episode model route failover, submission compliance, VLM scoring, and the Season II default-off switches. |

Not merged: the RoboCasa branches `c6-int` and `c7-*`, the RoboColiseum branches `g2-stage-motion` and
`g2-step-domain`, and the history of the frozen RoboCasa v1 package (`Auriga-Robocasa` `main`, `e3313d6`). The RoboCasa
branch ported the v1 code it needs, reproduces the v1 condition as `configs/robocasa-v1-parity.json` and pins the v1
development cases.

Reference revisions for behaviour: RoboDojo and RoboCasa runs must behave as at `a74e905` (main plus RoboCasa,
whose tree is identical to `48f64ee`); RoboColiseum runs (`backend.environment=robocoliseum`) must behave as at
`ff2208d`. Codex stays the default agent backend and RoboDojo the default environment. The package version stays
`0.2.0`, and no CHANGELOG entry is added: release notes are written per release.

## Merge topology

First-parent history of the private integration branch, oldest first (published squashed onto `dc22d90`):

```text
dc22d90  main
a74e905  merge RoboCasa365 v2 (48f64ee); no conflicts, tree == 48f64ee
2dc83e7  merge RoboColiseum Season II (ff2208d); merge base 3e1be75, 26 conflicted files
0fdd087  merge s2-hosted-docker (61715b1): /reports/<name> answers 404 for unknown reports
193a165  test(terminal-policy): bind Workbench.flush_frame_retention on the stop fixture
2ae2ee7  fix(config,tools): RoboDojo/RoboCasa snapshot keys; declared robot_action replacement
b953dcc  fix(geometry,depth): per-robot-frame contract only for RoboColiseum
b1909d1  fix(integration): per-backend actor snapshot, budget ledger, summary provenance, relay builder
fd3e554  fix(geometry,depth): per_robot_frames backend fact; geometry.py byte-identical to ff2208d
24632a9  chore(hygiene): internal research records removed, operator hosts neutralized
815cf2a  docs: READMEs, guides and this report
```

For the RoboColiseum merge, "ours" is main's 16 commits since `3e1be75` (WALL-OSS delegation, `EEChunkAction`,
the Claude Code and OpenCode backends) plus RoboCasa365 v2, and "theirs" is RoboColiseum. Both forks had generalized
the same RoboDojo hardcodes. Each conflict was resolved onto one mechanism, never by keeping two.

## Conflicts and unified mechanisms

The 26 conflicted files of `2dc83e7`:

- `auriga/apps/evaluation/{episode,queue}.py`, `auriga/apps/gateway/{server,workbench}.py`,
  `auriga/apps/library/{experiment_comparisons,scoring}.py`
- `auriga/core/{config,contracts,observation_policy}.py`, `auriga/cortex/context/actor_instructions.py`,
  `auriga/cortex/session/{codex,model_proxy}.py`
- `auriga/robot/backends/factory.py`, `auriga/runtime/harness.py`, `auriga/runtime/programs/runner.py`,
  `auriga/runtime/tools/{builtins,definitions}.py`
- `docs/README.md`, `docs/development/{configuration,model-led-operation,validation}.md`
- `tests/{test_benchmark_queue,test_codex_native_preferences,test_codex_requests,test_compaction_tool_namespaces,test_experiment_hook}.py`

| Area | Resolution |
| --- | --- |
| Backend facts | RoboCasa's class-returning registry in [`robot/backends/factory.py`](../../../auriga/robot/backends/factory.py). `robocoliseum` registers its `RobotBackend`, which declares its facts as class attributes; the Workbench, Harness, Codex session, queue, audit and scoring read them instead of branching on the environment name. The full list with RoboColiseum's values is in [RoboColiseum Integration](../robocoliseum.md#backend-facts). |
| Model budget | One `model.max_completed_responses: int \| None`, default 180. `null` means no cap and needs the Codex backend (`uncapped_model_budget_requires_codex_backend`). RoboDojo benchmarks still require 180, RoboCasa requires a positive budget, and `ModelRequestProxy` keeps "unset" and "explicitly uncapped" apart. |
| Configuration | The `robocasa`, `robocoliseum` and `storage` sections are omitted from `to_dict()` at their defaults except under the environment that owns them (RoboColiseum runs always export `robocoliseum` and `storage`, as before); `Config.default_document()` restores them. Codex-only environments and model settings are table-driven (`CODEX_ONLY_ENVIRONMENTS`, `CODEX_ONLY_MODEL_SETTINGS`); RoboCasa's error codes are unchanged. `features.wall_oss` requires `backend.environment=robodojo`. |
| Codex session and relay | One `compaction_tool_namespaces` repair (RoboCasa's wire-adapter port). RoboColiseum's transport evidence and its rule against a silent re-POST on a stale keep-alive run only under the relay options its backend declares, so the RoboDojo and RoboCasa wire goldens are unchanged. |
| Contracts and observations | `contracts.validate_action` uses per-action-type early-return gates (RoboCasa's `BackendPrimitiveAction` and the RoboColiseum actions are disjoint). `observation_policy.actor_robot_state` has one union allowlist (`mobile_base`, `torso`, `opening_m`; `waist`, `head`, `chassis`, `capture_id`, `q_rad`, `pinch_point`). |
| Harness and programs | Optional backend ports are read with RoboDojo defaults; `ProgramServices.default_timeout` comes from the registered tool schema. |
| Tools | A built-in is replaced only through `ToolSpec.replaces_builtin`. Definition text that depends on the condition comes from keyword-only `public_definitions` variants chosen in `create_registry`. |
| Gateway | `actor_instructions(execution=...)` carries backend execution contracts. `serve()` has one native-terminal completion step, chosen by what the robot declares. The continuation policy is chosen per environment (the G2 text without the home reminder for RoboColiseum). |
| Evaluation and library | One `max_cases_per_gpu` implementation (RoboCasa's), a `runner_case()` predicate for runner cases in the queue, and one `terminal_authority()` resolver. The documentation takes the union of both forks. |

## Silent-merge hazards fixed

Some files merged without a textual conflict but were wrong:

- `pyproject.toml` had two `[project.optional-dependencies]` tables, which is invalid TOML. They are now one table
  with `claude` and `hosted`.
- `auriga/core/config.py` imported `re` twice.
- `AGENTS.md`, `README.md` and `README.zh-CN.md` keep main's text. The fork's repository-owner policy and its
  "Auriga-RoboColiseum" header do not come into main.
- RoboDojo leaks: auto-merged RoboColiseum commits had changed RoboDojo-visible behaviour unconditionally. Each one
  is now gated on the RoboColiseum backend:
  - `geometry_query` help and the `depth_query` frame schema, help and limits are selected by the backend fact
    `per_robot_frames`. The RGB-D observation text (`depth_runtime.INSTRUCTIONS`) is back to the RoboDojo text for
    every environment; RoboColiseum runs replace it with their own observation contract in the Workbench, as on
    `ff2208d`. `robot/model/geometry.py` keeps its `ff2208d` bytes,
    so RoboColiseum's geometry digests match that tree, and `runtime/tools/handlers.geometry_query` produces the
    `env_origin` help of RoboDojo and RoboCasa runs from the owner's reply.
  - The `/harness` source files. `actor_source.SOURCE_FILES` is the `a74e905` list again, and RoboColiseum adds its
    four G2 files through `actor_harness_source_files`.
  - Configuration snapshot keys. `features.persist_until_terminal`, `model.auto_compact_token_limit` and
    `model.route_failover` are omitted at their defaults outside RoboColiseum.
  - The model-request ledger, which only RoboColiseum (`model_budget_frozen_before_requests`) and uncapped runs
    now record before the first request.
  - Gripper-relative geometry, which is attached only for RoboColiseum.
- RoboColiseum's `robot_action` replacement declares `replaces_builtin=True` itself, and `create_registry`
  refuses a backend-built tool without the flag (`backend_tool_must_replace_builtin`). The catalogue order is
  unchanged for both environments.
- The episode summary's `runtime_protocol` now comes from `factory.run_provenance`, as the manifest's does. For
  RoboColiseum that is `robocoliseum-native-v1`, where `ff2208d` wrote `robodojo-native-v1`. The ended native
  terminal in the summary carries `authority="robodojo_environment"` (`native_terminal_authority`), so scoring
  classifies RoboColiseum episodes as `ff2208d` did.
- The live Codex `_prepare` and the offline G2 replay build the relay arguments and the actor snapshot through the
  same `CodexSession` helpers (`_model_proxy_arguments`, `_publish_actor_source`).
- A terminal-policy test fixture lacked `Workbench.flush_frame_retention`, which RoboColiseum's W2 storage calls
  at stop.

## Behaviour identity gates

| Gate | What it compares |
| --- | --- |
| [`test_geometry_depth_contract.py`](../../../tests/test_geometry_depth_contract.py) | For `Config()`, `configs/auriga.json`, `rgbd-numeric-v1` and `robocasa-official`, against `a74e905`, and for `robocoliseum-submission-s2` with and without `geometry_contract`, against `ff2208d`: the `geometry_query` and `depth_query` catalogue entries, the default public definitions, the geometry help and the depth help and `skill_help`, byte for byte including key order. The goldens were rendered read-only from those revisions with [`geometry_depth_contract_render.py`](../../../tests/geometry_depth_contract_render.py). The test also checks that the backend fact, not the environment name, selects the variant. |
| [`test_actor_source.py`](../../../tests/test_actor_source.py) with [`actor_source_trees.json`](../../../tests/fixtures/actor_source_trees.json) | The file list of the actor's Harness source snapshot per environment: RoboDojo and RoboCasa publish the `a74e905` tree, RoboColiseum the `ff2208d` tree; a snapshot of one environment is refused for another. |
| [`test_config.py`](../../../tests/test_config.py) `RoboColiseumSharedFieldSnapshotTests` with [`config_snapshot_keys_a74e905.json`](../../../tests/fixtures/config_snapshot_keys_a74e905.json) | The key structure of RoboDojo and RoboCasa configuration snapshots against `a74e905`; RoboColiseum snapshots carry the three shared fields as `ff2208d` wrote them, and `default_document()` restores them. |
| [`test_episode_summary_provenance.py`](../../../tests/test_episode_summary_provenance.py) | The summary's `runtime_protocol` equals the manifest provenance per environment; RoboColiseum's ended terminal keeps the Season II authority, and scored RoboColiseum failures classify as at `ff2208d`. |
| [`test_backend_selection.py`](../../../tests/test_backend_selection.py) | Every backend-class fact per environment, including that only RoboColiseum declares the snapshot, ledger, terminal and frame facts. |
| [`test_codex_requests.py`](../../../tests/test_codex_requests.py) | A RoboDojo zero-call run records its finite budget with the first request (the `a74e905` semantics); a RoboColiseum finite budget and an uncapped run are frozen before it. |
| RoboCasa identity goldens (`tests/fixtures/robocasa_*_startup.json`, `robocasa_v1_*.json`) | Unchanged from `48f64ee`: every RoboCasa condition's startup payload and the v1 parity payloads ([RoboCasa365 Backend](../robocasa.md#parity-evidence)). |
| Wire goldens (`test_wire_golden`) | The Codex relay bytes of RoboDojo and RoboCasa runs, unchanged by RoboColiseum's relay options. |
| G2 replay ([`g2_tool_replay`](../g2-tool-replay.md)) | On recorded RoboColiseum runs, a candidate tree with its switches off must replay byte-identical to the base tree ([Validation](../validation.md#flag-off-identity-on-recorded-g2-runs)). |

## Removed and neutralized content

The target is a public repository, so content that only the private forks needed was removed:

- 40 internal research records, none of which existed on `dc22d90`: 22 experiment notes under
  `docs/experiments/`, `docs/research/robocoliseum-history.md`, `docs/validation/robocoliseum-software-20261106.md`
  and 16 result tables under `results/`. No test, script or configuration read them, and the links to them were
  removed.
- Run-by-run result figures in the RoboCasa and RoboColiseum guides: success counts, score tables, drop
  statistics, calibration hit rates, iteration ledgers and incident timelines. Method, protocol, configuration,
  fitted constants and engineering evidence stay. Each guide now has one Results section
  ([RoboCasa](../robocasa.md#results), [RoboColiseum](../robocoliseum.md#results-season-ii)).
- Operator details: host names, personal paths, the relay domain and loopback ports, operator-side runner paths and
  most platform job ids. These were removed from docs, docstrings, comments and CLI help. `deploy/robocoliseum-hosted`'s `start_job.sh`
  and `supervise_job_v2.sh` take required environment variables instead of personal defaults. Job ids stay only
  where a test asserts them, where a fixture is named after its source job, and in the published Season II results.
- The Season II design plan and the `staged-v1` protocol README were translated to English.
- Protocol data (`cases.csv`, `group.json`, partitions, `protocol.json`) and test fixtures are unchanged.

## Known global changes

Relative to `dc22d90`, these changes reach RoboDojo runs or every host, not only the new environments. The first
three are RoboCasa v2 commits and so are already part of the `a74e905` reference; the completion-hook preflight,
the geometry implementation digest and the new dependency also differ from it:

- **Interpreter paths keep their symlinks** (`c9cdf5e`). `backend.python` and `policy.python` are made absolute
  but no longer resolved, because a virtualenv's `bin/python` is a symlink to the base interpreter. Other path
  settings still resolve.
- **Bounded programs** (`7e53407`). `unshare` and `setns` join the bounded-program deny list, so a seccomp profile
  that admits user namespaces for the agent sandbox does not let a program enter one. On Landlock ABI 1–3 the
  launcher leaves socket denial to seccomp instead of failing every program, and records the ABI and the effective
  network isolation.
- **Queue sandbox preflight** (`fb0766c`). Before it admits a case with the sandbox on, the evaluation queue checks
  bubblewrap >= 0.8, the system `python3`, the unprivileged user-namespace probe, Landlock ABI >= 1, a real actor
  sandbox and a bounded program. It refuses the rootful `sudo` fallback, which cannot disable nested user
  namespaces, and refuses the manifest with a message naming the host fix.
- **Completion-hook transport preflight** (`81edef8`). Before the native notification CLI runs, the completion
  process waits for its `unix://`, `ws://` or `wss://` endpoint to answer a WebSocket upgrade
  ([Experiment Completion Hook](../experiment-completion-hook.md)).
- **Not global: model-relay transport evidence** (one POST per counted attempt, private transport diagnostics, the
  pinned status classifier's retry verdict) runs only under the relay options the RoboColiseum backend declares; it
  is listed here because it lives in the shared relay.
- **Geometry implementation digest.** `robot/model/geometry.py` is RoboColiseum's file (registered-frame checks,
  `flange_relative` for robots without registered contact geometry). Every geometry result's `implementation_digest`
  is therefore that file's sha256, also for RoboDojo and RoboCasa runs, where it differs from `a74e905`. Their
  geometry help is byte-identical to `a74e905` (gate above).
- **Dependencies.** `msgpack==1.2.4` is a runtime dependency (the CoRobot wire), and the `hosted` extra pins
  `websockets>=15,<16` for hosted mode.

## Validation

Run on a Linux test host (CPU only) at `815cf2a`. The one later commit of the private branch changes comments,
documentation and the two operator scripts in `deploy/robocoliseum-hosted`; after it, `tests.test_robocoliseum_hosted_mode`
and `tests.test_robocoliseum_submission_compliance` were re-run (110 tests, no failure besides the git-metadata check
of an rsynced copy), and the published tree was validated once more with the full suite and the three gates. Interpreter: a Python 3.12.14 environment with `requirements.lock.txt` (which now includes
`msgpack==1.2.4`), `requirements-claude.lock.txt` (`claude-agent-sdk==0.2.180`), `websockets==15.0.1` (the `hosted`
extra) and Node 22.23.5. Model credentials and Auriga configuration variables were unset, and no test reached a real
model. Each checkout is a fresh git worktree, so tests that read git metadata ran as well.

| Check | Command | Result |
| --- | --- | --- |
| CPU suite, integration (`815cf2a`) | `PYTHONPATH=tests python -m unittest discover -s tests -v` | 5085 tests, 4 failures, 191 skipped |
| CPU suite, baselines | the same command on `main` `dc22d90`, `48f64ee` and `ff2208d` | each baseline's failures listed below |
| RoboDojo gate | `Workbench.actor_tools` and `Config.to_dict()` on `main` vs the integration tree, for `Config()`, `configs/auriga.json`, `configs/auriga.example.json`, `configs/rgbd-numeric-v1.json` and `configs/rgbd-skills-v3.json` | Actor tool catalogue byte-identical in all five. Config snapshots identical except for nine keys that RoboCasa v2 (`48f64ee`) added at values that reproduce `main`: `features.sandbox_bwrap=null`, `features.sandbox_package_egress=true`, `model.compaction_tool_namespaces=false`, `model.http_503_provider_unavailable=false`, `model.max_completed_responses=180`, `model.request_model_aliases=[]`, `run.inherited_artifact=null`, `run.inherited_artifact_sha256=null`, `run.trial_index=null`. These snapshots equal `a74e905`'s, and the queue projection lists the nine keys as omittable. |
| RoboCasa gate | `scripts/robocasa_identity_render.py render --condition <c> --ignore-local-config` on `48f64ee` and on the integration tree, then `compare --render` | 0 differences for `parity`, `compliant`, `compliant-rules`, `compliant-rules-v2`, `horizon` and `dev` (prompt, thread settings, developer instructions, dynamic tools, registry catalogue, first turn) |
| RoboColiseum gate | `scripts/s2_identity_render.py --out` on `ff2208d` and on the integration tree, then `--compare-all` | 528 renders, 0 differing (config, field) pairs (task prompt, developer instructions, tool definitions) |
| In-suite identity gates | `tests.test_geometry_depth_contract`, `tests.test_actor_source`, `tests.test_agent_source_snapshot`, `tests.test_config` (snapshot key fixtures), `tests.test_episode_summary_provenance`, `tests.test_wire_golden` | pass (part of the CPU suite) |
| Web | `npm ci --prefix web && npm run check --prefix web && npm run build --prefix web` | pass; built 5 assets and 2 pages |
| Wheel | `python scripts/build_package.py --output dist && python scripts/check_package.py dist/auriga_harness-0.2.0-py3-none-any.whl` | pass |
| Whitespace | `git diff --check dc22d90 HEAD` | clean |

The four CPU failures already occur without this branch:

- `test_agent_claude_code_conformance` `test_budget_denial_single_attempt` and `test_usage_accumulates`, and
  `test_agent_claude_session_smoke` `test_tool_turn_interrupt_and_close` (the pinned Claude Code binary on this host)
  fail the same way on `main` and on `48f64ee`.
- `test_agent_opencode_session_unit` `SteerTests.test_steer_written_while_a_reconcile_holds_the_final_snapshot_keeps_the_turn`
  is timing-dependent: run alone ten times it failed 3 of 10 times on `main` and 2 of 10 on the integration tree.

`test_read_models` `test_streamed_digest_cache_detects_same_size_mutation_and_scope` failed once on `48f64ee` and on the
merge commit and passed in the final run. The `ff2208d` baseline has 51 failures of its own on this host (its program
sandbox needs a passwordless `sudo` fallback, which the merged sandbox no longer uses); none of them fail on the
integration tree.

Not run: native simulator episodes (RoboDojo, RoboCasa or GenieSim), the official RoboCasa protocol and any leaderboard
submission. Tests that need the pinned OpenCode binary, the Genie IK SDK or a GenieSim 3.6 checkout were skipped and are
counted among the 191 skips.
