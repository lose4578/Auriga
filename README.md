<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/auriga-lockup-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/auriga-lockup-light.svg" />
  <img src="docs/assets/auriga-lockup-light.svg" alt="Auriga" width="320" />
</picture>

<p><b>An Agent Harness for Embodied Manipulation</b></p>

[![Project Page](https://img.shields.io/badge/Project%20Page-auriga.stelledge.com-0A66C2.svg)](https://auriga.stelledge.com/)
[![Demo](https://img.shields.io/badge/Demo-Videos%20%26%20Rollouts-008080.svg)](https://auriga.stelledge.com/demos.html)
[![Paper](https://img.shields.io/badge/Paper-arXiv-B31B1B.svg)](https://arxiv.org/abs/2611.01112)
[![Papers with Code: RoboDojo](https://paperswithcode.co/api/v1/papers/2611.01112/leaderboard-badge.svg?eval=47675&live=1)](https://paperswithcode.co/api/v1/papers/2611.01112/leaderboard-badge-link?eval=47675)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md) · [Tech Report (PDF)](docs/Auriga-Technical-Report.pdf) · [Demo](https://auriga.stelledge.com/demos.html) · [Documentation](docs/README.md) · [Contributor Guide](AGENTS.md) · [Contributing](CONTRIBUTING.md) · [Citation](#-citation)

</div>

---

**Auriga** is an agent harness for embodied robot manipulation. A model runs in a persistent agent session—Codex (default), Claude Code, or OpenCode—looks at camera images and robot state, plans, calls tools, writes and reviews small helper programs, and moves a robot—while the harness owns the execution boundary, the run state, and the evidence record. The default environment is the [RoboDojo](https://robodojo-benchmark.com/) simulation benchmark with a dual-arm **ARX X5**. Two more benchmarks have their own backends: **RoboCasa365** kitchens (Target50 tasks with a PandaOmron mobile manipulator in an Auriga-owned MuJoCo worker) and **RoboColiseum 2.0 Season II** on the GenieSim CoRobot protocol (G2, G1, ARX, Agilex and Wuji embodiments, run locally or as hosted leaderboard jobs).

Instead of hardcoding task-specific scripts or handing control to an open-loop policy, Auriga keeps **the model in the lead** and treats tools as scene-neutral instruments:
- **Deliberate before moving**: The model localizes objects in 3D via calibrated multi-view geometry and previews multi-stage dual-arm trajectories while the world is paused.
- **Closed-loop execution**: Every physical action goes through a single gateway (`Harness.execute`) that checks stage tolerances and grip guards in real time, pausing immediately on stalls or slips and returning fresh visual + state receipts so the model can recover in place.

<p align="center">
  <img src="docs/assets/auriga-teaser.png" alt="Auriga Episode Overview" width="100%" />
</p>

---

## Architecture

<p align="center">
  <img src="docs/assets/auriga-overview.png" alt="Auriga Architecture and Episode Loop" width="100%" />
</p>

A run is an **observe → decide → act → feedback** loop:
1. Before its first physical move, the model submits a short task plan (`task_plan`).
2. `robot_action(action="preview")` plans a batch of stages (single or dual arm, gripper moves, inter-arm dependencies, and optional checkpoints) without advancing the simulator.
3. `robot_action(action="execute", plan_id=...)` runs the cached plan through [`Harness.execute`](auriga/runtime/harness.py) and monitors arrival tolerances and grip guards.
4. In RoboDojo, simulated physics is paused while the model thinks and only advances through actions or explicit `robot_wait` calls. Task scores come strictly from the native evaluator.

**Backends.** `backend.environment` selects the environment: `robodojo` (default; Isaac Sim, dual-arm ARX X5), `robocasa` (RoboCasa365 kitchens; the kitchen advances only while `robot_action` executes, and episodes end at the native success check or the official per-task horizon) or `robocoliseum` (an official GenieSim CoRobot policy endpoint; GenieSim owns the simulator, task progression and scores). Per-backend behaviour is declared as facts on each backend class, which the Workbench, Harness, agent session, queue and scoring read through [`robot/backends/factory.py`](auriga/robot/backends/factory.py). Every physical action still goes through `Harness.execute`.

---

## Benchmark Results

### RoboDojo

Mean Score (0–100) and Success Rate (SR) on the 42-task [RoboDojo](https://robodojo-benchmark.com/) benchmark against representative baselines:

| Method | Type | Average (Score / SR) | Generalization | Precision | Long-Horizon | Memory | Open |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| WALL-OSS-1.0-lite | VLA | 42.6 / 35.0% | 46.7 | 38.2 | 49.9 | 57.4 | 20.8 |
| GO-3 Nano Preview | Agent + WAM | 61.9 / 56.4% | 36.5 | **78.7** | **68.2** | 64.5 | 61.7 |
| RoboProbe *(Ref. Harness)* | Agent | 29.0 / 22.5% | 33.4 | 12.7 | 21.5 | 43.0 | 34.4 |
| HexaShell-Preview | Agent | 53.2 / 46.9% | 39.2 | 41.3 | 42.9 | 84.5 | 58.0 |
| PyRUA-Lean | Agent | 55.3 / 50.4% | 48.3 | 44.8 | 54.3 | 68.4 | 60.6 |
| **Auriga (Ours)** | **Agent** | **64.0 / 57.7%** | **52.9** | 46.3 | 62.1 | **93.4** | **65.4** |

### RoboCasa365 Target50

Two results, measured under different conditions. They are **not directly comparable**: the technical-report condition
has no step limit and gives the actor ground-truth task feedback during the episode, the leaderboard-compliant
condition enforces the official per-task step limit and gives no success signal, and they differ in cameras, sandbox,
model route, simulator stack, panel and selection rule as well ([Step limits](docs/development/robocasa.md#step-limits)).

| Condition | Cells | Step limit | Success | Atomic | Composite-Seen | Composite-Unseen |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Technical report ([`configs/robocasa-report.json`](configs/robocasa-report.json)) | 50 tasks × seeds 1–50 (2,500) | none | **71.8%** (1,794 / 2,500)¹ | 92.9% | 60.5% | 59.25% |
| Leaderboard-compliant ([`configs/robocasa-dev.json`](configs/robocasa-dev.json)) | `partition-t340` (340) | official per-task horizon | **62.0%** task-weighted (220 / 340)² | 72.2% | 53.8% | 58.8% |

¹ Measured by the frozen v1 package of the technical report, which is not published;
[`configs/robocasa-report.json`](configs/robocasa-report.json) reproduces its model-visible behaviour (startup payload,
continuation turns and worker replies, checked byte for byte). As recorded with that evaluation, 98 designated
Composite-Seen cells use the outcome of their reruns. `gpt-6-astra`, effort `high`, 100 completed model responses per
episode; the live
task predicates and success flag on every result, and the episode ends at the first success read at the end of a stage
program.

² Development panel `partition-t340` of [`robocasa365-target50-dev`](benchmarks/robocasa365-target50-dev/README.md)
(split `target`; 18 atomic tasks × seeds 1–10 and 32 composite tasks × seeds 1–5): the official per-task horizon H
enforced, no privileged success signal during the episode (compliance profile `policy_observations_v2`), each task's
success conditions restated from RoboCasa's `_check_success` source listed in the prompt, observations beyond the
official RGB-only policy observation (simulator-rendered depth and camera parameters as world points, SAM 3.1 masks),
`gpt-6.2-astra` with reasoning effort `high` and 100 model completions per episode, first launch of every cell. A
development measurement, not an official leaderboard result: the official protocol (split `pretrain`, seed 7, 50
sequential trials per task) is the [`robocasa365-target50-official`](benchmarks/robocasa365-target50-official/README.md)
group, and no complete run of it is reported here.

See [RoboCasa365 Reproduction](docs/development/robocasa.md#result) for both conditions and how to run them.

### RoboColiseum 2.0 Season II

The RoboColiseum code in this repository is that of the hosted leaderboard evaluation `984582cd` on robocoliseum.ai (evaluated revision `59e0cb8`, `gpt-6.2-astra` with reasoning effort `high`) in [hosted mode](docs/development/robocoliseum-hosted.md) with the Season II submission configuration ([`configs/robocoliseum-submission-s2.json`](configs/robocoliseum-submission-s2.json) and its per-robot profiles), without the research options that evaluation left off. The evaluation completed all 50 tasks; its season score is **0.4231**, the mean of the four boards.

| Board | Evaluation 984582cd |
| :--- | :---: |
| Precision Manipulation (finemanip) | 0.6067 |
| Cross-Embodiment Transfer (crsemb) | 0.3706 |
| Whole-Body Coordination (wbc) | 0.5146 |
| Dexterous Manipulation (dexmanip) | 0.2007 |
| **Season (mean of boards)** | **0.4231** |

`scripts/s2_identity_render.py` checks that every served robot's session start (task prompt, instructions, tools, briefing, robot notes and episode configuration) renders identically to `59e0cb8`, and the [submission record](docs/submission/robocoliseum-season2-984582cd.md) lists what the evaluation ran and how to rebuild and rerun it.

---

## Tools

On Codex, ten core tools are visible upfront and the rest load on demand through native tool search; Claude Code and OpenCode publish the full catalog eagerly. Each tool declares its input/output schema, physical units (`m`, `rad`, `deg`, `s`), defaults, and bounds in [`auriga/runtime/tools/definitions.py`](auriga/runtime/tools/definitions.py).

| Tool | Purpose |
| :--- | :--- |
| `task_plan` | Submit and revise the task plan and attention list; re-injected before each decision. |
| `robot_observe` | Current camera images plus joint / end-effector / gripper state; optional zoomed ROI crops. |
| `robot_information`, `robot_capabilities` | Robot structure, URDF, camera calibration, native geometry, and runtime capabilities. |
| `robot_action` | Preview, execute, and inspect single- or dual-arm stage batches. |
| `robot_wait` | Advance simulation to watch motion or let objects settle. |
| `robot_action_status` | Query the original request and execution receipt of an action. |
| `program_run`, `program_status` | Run closed-loop helper or numeric programs; review the physical actions they request. |
| `geometry_query`, `robot_contact_overlay` | Calibrated 3D geometry (stereo triangulation, pixel-to-plane) and gripper contact overlays. |
| `vision_compare` | Measure local visual changes between two observations. |
| `history_*` | Inspect past actions, trajectories, and observations; attach annotations. |
| `operation_memory` | Query or record operating experience within the episode and across tasks. |
| *Optional*: `robotic_view`, `stereo_guide`, `vision_review`, `depth_query`, `robot_policy_step` | Wrist-camera viewpoint solver, epipolar guide, auxiliary visual review, RGB-D queries (explicit depth condition only), and local $\pi_{0.5}$ policy step. |

See [Unified Actions & Program Review](docs/development/unified-actions.md) and [Tool Contracts & Plugins](docs/development/tool-plugins.md).

---

## Requirements & Installation

### Prerequisites

- **OS & GPU**: Linux `x86_64` and an NVIDIA GPU capable of running Isaac Sim 5.1.
- **Conda / Mamba**: [Miniforge](https://github.com/conda-forge/miniforge) (`mamba`). The project uses a single conda environment named `Auriga` (Python 3.12, see [`environment.yml`](environment.yml)); do not create a `.venv`.
- **Node.js**: Node.js 22 and `npm` to build the Web UI.
- **RoboDojo**: RoboDojo with Isaac Sim, IsaacLab, and task assets, pinned and patched as described in [RoboDojo Environment Setup](docs/development/robodojo-setup.md) (runs in its own interpreter).
- **Optional RoboCasa365**: an RPent checkout with RoboCasa 1.0.1 and its own Python 3.10 interpreter (the official sequential protocol needs the MuJoCo 3.3.1 official stack), and the SAM 3.1 text-segmentation service for `object_table`; see [RoboCasa365 Reproduction](docs/development/robocasa.md).
- **Optional RoboColiseum**: a GenieSim checkout with its native runner and assets in their own Isaac interpreter, the G2 `ik_solver` wheel and `IK-SDK` from the same GenieSim source, and the SAM 3.1 service for object measurements. The CoRobot wire needs `msgpack`: `pip install -e '.[robocoliseum]'` (the environment's `requirements.lock.txt` already pins it); hosted jobs need `pip install -e '.[hosted]'` (`msgpack==1.2.4` and `websockets>=15,<16`) and a robocoliseum.ai job. See [RoboColiseum Integration](docs/development/robocoliseum.md) and [Hosted Mode](docs/development/robocoliseum-hosted.md).
- **Codex Home**: `~/.codex` (by default) with credentials for a Responses-compatible model provider. The default model is `gpt-6.1-sol` with reasoning effort `high`; the Codex SDK/CLI version is pinned in `requirements.lock.txt`.
- **Optional VGGT Service**: The [VGGT perception service](services/vggt_height/README.md) (`http://127.0.0.1:8331`) provides 3D object tables, point clouds, and height estimates. If the service is not running, those attachments are marked unavailable and the run continues; set `"external_perception": false` to disable it.

### Install

```bash
git clone https://github.com/lose4578/Auriga.git
cd Auriga

# 1. Create the Auriga conda environment
mamba env create -f environment.yml

# 2. Build the Web Workbench & Experiment Library UI
npm --prefix web ci && npm --prefix web run build

# 3. Run CPU checks (no GPU, simulator, or model needed)
mamba run -n Auriga python -m unittest discover -s tests
```

---

## Configuration

Settings merge in order: [`configs/auriga.json`](configs/auriga.json) → `configs/auriga.local.json` (git-ignored) → `--config <file>` → CLI flags.

Put machine-specific paths (RoboDojo interpreter/checkout, Codex home, model) in `configs/auriga.local.json`:

```json
{
  "version": 1,
  "model": {
    "name": "gpt-6.1-sol",
    "reasoning_effort": "high",
    "codex_home": "~/.codex"
  },
  "features": {
    "sandbox_enabled": false,
    "external_perception": true
  },
  "paths": {
    "runs_dir": "runs",
    "archive_root": "~/exp/auriga",
    "robodojo_python": "/path/to/miniforge3/envs/robodojo/bin/python",
    "robodojo_root": "/path/to/RoboDojo"
  }
}
```

Inspect the effective merged configuration without starting any service:

```bash
mamba run -n Auriga python -m auriga.apps.gateway --print-config
```

See the [Configuration Guide](docs/development/configuration.md) and the [annotated example](configs/auriga.example.json) for all fields.

### Choosing the agent runtime

Auriga drives the actor through a swappable agent runtime. `agent.backend` (or `--agent-backend` for one run) selects it: `codex` (default, `~/.codex`, Responses wire), `claude_code`, or `opencode`.

- **Claude Code**: `mamba run -n Auriga python -m pip install -e '.[claude]' -c requirements-claude.lock.txt` (pins `claude-agent-sdk==0.2.180`, which bundles Claude Code CLI `2.1.321`). Put the endpoint and key in `configs/claude.local.json` in the official Claude Code format (`{"env": {"ANTHROPIC_BASE_URL": ..., "ANTHROPIC_AUTH_TOKEN": ...}}`) and select it with `agent.claude_code.upstream = {"source": "claude_settings", "settings": "claude.local.json"}` in `configs/auriga.local.json` (other `env` entries, such as provider switches, are forwarded to the CLI; see [Agent Backends](docs/development/agent-backends.md#configuration-per-backend)); or use an explicit `anthropic_messages` endpoint (`base_url`, `api_key_env`).
- **OpenCode**: `npm i --prefix <install-dir> --save-exact opencode-ai@1.19.5`, then point `agent.opencode.executable` at the installed platform binary (absolute path, not the Node wrapper). Requires `ripgrep` (`rg`) on `PATH`. Set `agent.opencode.upstream` to a relay-served wire (`anthropic_messages` or `openai_responses`).

Upstream credentials are configured by environment variable **name**, never by value: `agent.<backend>.upstream.api_key_env` names the variable (e.g. `ANTHROPIC_API_KEY`) that the gateway process reads at launch; the agent process itself only ever sees a local placeholder key and the run's own relay/MCP endpoints.

For Claude Code, supply a model served by your Anthropic-compatible provider (the existing default remains a Codex model):

```bash
mamba run -n Auriga python -u -m auriga.apps.gateway \
  --agent-backend claude_code --model <provider-model-id> --effort high \
  --gpu 0 --port 8767 --run-dir runs/claude-first-task
```

See the [Agent Backends guide](docs/development/agent-backends.md) for the architecture, per-backend configuration, native capability policy, and the comparison protocol for harness experiments across backends.

Optional [WALL-OSS delegation](docs/design/policy-delegation.md) lets the selected agent call `robot_policy_delegate`
to hand a subtask to a configured action-model server. Enable `features.wall_oss` and configure `wall_oss` separately;
it is disabled by default. Policy chunks still execute through `Harness.execute`, and the agent receives the
recorded receipt and final observation. Software integration checks do not establish Claude Code + WALL-OSS task performance.

The L2 Monte Carlo judge can train on a mix of cached KV and raw Atom requests. Each decision uses the preferred source when available, and new raw records support final-step latent replay. It also supports a pre-execution handoff threshold. [Training and collection guide](services/atom_confidence/README.md)

The [JiL training guide](services/atom_confidence/JIL.zh-CN.md) covers no-KV MC, Self-TD and two-fold TD with optional EMA. The exported scalar L2 checkpoints load through the existing Atom Synergy v4 scorer.

---

## Quick Start

### 1. Run a Single Episode

Pick a free GPU and a new run directory:

```bash
mamba run -n Auriga python -u -m auriga.apps.gateway \
  --benchmark --task general_pickup --seed 0 --layout-id 0 \
  --gpu 0 --port 8767 --run-dir runs/my-first-task
```

Open **<http://127.0.0.1:8767>** to watch the cameras, the native agent terminal (when the selected backend supports one), action previews, and run record.

### 2. Replay, Browse & Render

```bash
# Read-only replay of an archived run directory (no GPU, no model)
mamba run -n Auriga python -m auriga.apps.gateway --replay --run-dir runs/my-first-task --port 8767

# Experiment library: browse runs, comparisons, and replays at http://127.0.0.1:8780
mamba run -n Auriga python -m auriga.apps.library

# Re-simulate an archived trajectory and render HD videos (needs simulator, never calls the model)
mamba run -n Auriga python -m auriga.apps.replay.hd_replay --source-run runs/my-first-task --output runs/my-first-task-hd
```

### 3. Batch Evaluation

Batch evaluation uses a manifest and the queue (`python -m auriga.apps.evaluation.queue`). Fixed benchmark suites in [`benchmarks/`](benchmarks) generate manifests:
- [`gpt-as-policy-10`](benchmarks/gpt-as-policy-10/README.md): 10 tasks × 5 scenes (50 cases).
- [`robodojo-42-15`](benchmarks/robodojo-42-15/README.md): All 42 official tasks × 15 scenes (630 cases).
- [`robocasa365-target50-dev`](benchmarks/robocasa365-target50-dev/README.md): RoboCasa365 Target50 development cells, 50 tasks × seeds 1–50 on the `target` split (2,500 cases, all of them cells of the technical-report result; `partition-t340.json` is the evaluated 340-case panel of the reported development result). Needs a RoboCasa backend configuration ([RoboCasa365 Reproduction](docs/development/robocasa.md)); not the official leaderboard protocol.
- [`robocasa365-target50-official`](benchmarks/robocasa365-target50-official/README.md): the official RoboCasa365 sequential protocol, 50 Target50 tasks × 50 trials on the `pretrain` split with seed 7 (2,500 trials, one queue chain per task) under [`configs/robocasa-official.json`](configs/robocasa-official.json); its report writes the leaderboard JSON for the complete protocol only.
- [`robocasa365-target50-sequential-dev`](benchmarks/robocasa365-target50-sequential-dev/README.md): development cells of that protocol, 50 tasks × trials 0–2 on the `target` split with seed 11 (150 trials), whose smoke partition is a precondition of an official run; never leaderboard results.
- RoboColiseum Season II: the case builder (`python -m auriga.apps.robocoliseum.season2`) writes one frozen case per Season II task ([`benchmarks/robocoliseum/season2-tasks.json`](benchmarks/robocoliseum/season2-tasks.json)) and instance for the local runner ([Local Season II cases](docs/development/robocoliseum.md#local-season-ii-cases)). Leaderboard jobs run in [hosted mode](docs/development/robocoliseum-hosted.md) instead.

See the [Running Guide](docs/development/running.md) for session resume, interactive control, batch scheduling, reports, and audits.

---

## Security

Generated code runs as your OS user by default (`features.sandbox_enabled=false`): native agent commands, sub-agents, and `program_run` have your user's file and network access, and only the harness's application-level boundaries apply (observation filtering, action admission, program review).

On Linux hosts with `bubblewrap` ≥ 0.8, unprivileged user namespaces, Landlock ABI ≥ 1, and `libseccomp`, you can enable OS isolation with `{"version": 1, "features": {"sandbox_enabled": true}}`; startup fails explicitly instead of downgrading when isolation is unavailable. See [Code Execution Sandbox](docs/development/configuration.md#code-execution-sandbox). Keep credentials in `~/.codex`, never in the repository.

---

## Repository Layout

```text
auriga/        Python package, six layers; module imports only point downward
  core/          contracts, configuration, information boundary, storage, model-facing presentation
  robot/         robot model and calibration, motion contracts and planners, RoboDojo, RoboCasa and RoboColiseum backends
  perception/    image measurement, overlays, optional external perception, RGB-D, scene store
  cortex/        agent session backends (Codex / Claude Code / OpenCode) and sandbox, actor startup context, turn supervision
  runtime/       Harness, robot_action orchestration, tool registry and plugins, programs, policy bridge
  apps/          gateway/workbench, experiment library, evaluation queue, HD, RoboCasa and G2 tool replay,
                 RoboColiseum runner and hosted mode, reference baseline
web/           workbench and experiment-library frontend (built into the package)
configs/       default configuration, full example, image settings, presets, pricing cards
benchmarks/    fixed benchmark groups (cases and partitions)
scripts/       packaging, benchmark-group generator, compatibility entry points, probes, RoboCasa/RoboColiseum tools
services/      optional VGGT 3D perception service
contracts/     protocol fixtures used by tests
tests/         CPU contract and regression tests
deploy/        container deployment of RoboColiseum hosted mode
third_party/   pinned third-party material with licenses (Codex model catalog, RoboProbe, RoboColiseum IK goal configuration)
docs/          development guides, design documents, and perception notes
```

**Code tour**: [`auriga/apps/gateway/cli.py`](auriga/apps/gateway/cli.py) builds a [`Workbench`](auriga/apps/gateway/workbench.py), which starts the configured agent session (`agent.backend`; [`auriga/cortex/agents/factory.py`](auriga/cortex/agents/factory.py) selects `CodexSession` in [`auriga/cortex/session/codex.py`](auriga/cortex/session/codex.py), `ClaudeCodeSession`, or `OpenCodeSession`) and the [`Harness`](auriga/runtime/harness.py). Tools are declared in [`auriga/runtime/tools/definitions.py`](auriga/runtime/tools/definitions.py) and assembled in [`auriga/runtime/tools/builtins.py`](auriga/runtime/tools/builtins.py); `robot_action` lives in [`auriga/runtime/actions/unified_actions.py`](auriga/runtime/actions/unified_actions.py). Physical execution goes from [`Harness.execute`](auriga/runtime/harness.py) over [`auriga/robot/backends/robodojo/robot_process.py`](auriga/robot/backends/robodojo/robot_process.py) to [`auriga/robot/backends/robodojo/robot_worker.py`](auriga/robot/backends/robodojo/robot_worker.py) inside the RoboDojo interpreter; RoboCasa365 kitchens use the same process owner with [`auriga/robot/backends/robocasa/worker.py`](auriga/robot/backends/robocasa/worker.py) ([RoboCasa365 Reproduction](docs/development/robocasa.md)). RoboColiseum's [`RobotBackend`](auriga/robot/backends/robocoliseum/backend.py) answers the official CoRobot requests of a GenieSim runner that it does not own ([RoboColiseum Integration](docs/development/robocoliseum.md)). See the [Agent Backends guide](docs/development/agent-backends.md) for how Claude Code and OpenCode fit the same contract.

---

## Where to Start

| You want to… | Read |
| :--- | :--- |
| Run tasks and benchmarks | [Running Guide](docs/development/running.md), [Configuration](docs/development/configuration.md), [RoboDojo Setup](docs/development/robodojo-setup.md), [RoboCasa365 Reproduction](docs/development/robocasa.md), [RoboColiseum Integration](docs/development/robocoliseum.md), [RoboColiseum Hosted Mode](docs/development/robocoliseum-hosted.md) |
| Understand how a call flows | [Implementation Architecture](docs/development/architecture.md), [Shared Protocol](docs/design/shared-protocol.md) |
| Add or change a tool | [Tool Contracts & Plugins](docs/development/tool-plugins.md), [Extension Guide](docs/development/extensions.md) |
| Add a robot or environment | [Robot & Environment Integration](docs/development/robot-environment-integration.md), [Backend Boundaries](docs/development/robot-backend-boundaries.md) |
| Know what the model may see | [Actor Information Boundary](docs/development/actor-information-boundary.md) |
| Work on 3D perception | [obs3d](docs/obs3d.md), [object_table](docs/object_table.md), [scene3d](docs/scene3d.md), [vggt_height](docs/vggt_height.md) |
| Pair System-2 Harness with VLA & Confidence Pareto Frontier | [**Whole-System v5 Guide (zh-CN)**](docs/ATOM_HARNESS_WHOLE_SYSTEM_V5.zh-CN.md), [Synergy v5 Judge & Pareto Report](docs/atom_synergy_v5_judge_and_pareto_report.md), [Policy Delegation](docs/design/policy-delegation.md) |
| Work on the Web UI | [web/README.md](web/README.md) |
| Browse and replay experiments | [Experiment Library](docs/development/experiment-library.md), [HD Replay](docs/development/hd-replay.md), [RoboCasa Tool Replay](docs/development/robocasa-tool-replay.md), [G2 Replay](docs/development/g2-tool-replay.md) |
| Contribute | [AGENTS.md](AGENTS.md), [Validation Guide](docs/development/validation.md), [CONTRIBUTING.md](CONTRIBUTING.md) |

Full index: [docs/README.md](docs/README.md).

---

## License & Third-Party Material

Auriga is released under the [MIT License](LICENSE). [`third_party/`](third_party) keeps upstream licenses and provenance for vendored material (Codex model catalog, RoboProbe reference code and the RoboColiseum G2 IK goal configuration from PyRUA-Lean, all Apache-2.0). RoboDojo, Isaac Sim, IsaacLab, cuRobo, RoboCasa, GenieSim and its assets, and model weights are not distributed with this repository.

---

## 🌟 Citation

If you use Auriga in your research or engineering work, please cite the repository:

```bibtex
@software{auriga2026code,
  title        = {Auriga: An Agent Harness for Embodied Manipulation},
  author       = {{StellarEdge AI Technical Team}},
  year         = {2026},
  url          = {https://github.com/lose4578/Auriga},
  version      = {0.2.0},
  license      = {MIT}
}
```
