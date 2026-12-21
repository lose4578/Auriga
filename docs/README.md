# Documentation Index

If you are new to Auriga, start with the main [README](../README.md) ([English](../README.md) / [简体中文](../README.zh-CN.md)) and the [Auriga Technical Report (PDF)](Auriga-Technical-Report.pdf).

The tables below organize all documentation by topic. Development rules and architectural boundaries are governed by [AGENTS.md](../AGENTS.md), while the authoritative runtime tool contracts live in [`auriga/runtime/tools/definitions.py`](../auriga/runtime/tools/definitions.py) and [`auriga/runtime/tools/builtins.py`](../auriga/runtime/tools/builtins.py).

---

## 🚀 Getting Started & Operations

| Document | What It Covers |
| :--- | :--- |
| [Running Guide](development/running.md) | Preparing the environment, starting interactive or benchmark runs, pausing/stopping, resuming sessions, replaying archives, and scheduling batch evaluations. |
| [RoboDojo Environment Setup](development/robodojo-setup.md) | Pinned RoboDojo / IsaacLab commits, required compatibility patches, and how Auriga locates the isolated RoboDojo interpreter. |
| [RoboCasa365 Reproduction](development/robocasa.md) | The two RoboCasa365 results (PandaOmron, MuJoCo worker) and why they are not comparable: the technical-report condition (71.8% on 2,500 episodes, measured by the frozen v1 package, whose model-visible behaviour `configs/robocasa-report.json` reproduces; no step limit, in-episode task feedback) and the leaderboard-compliant development result (220/340 on the t340 panel, 62.0% task-weighted, the official per-task step limit); the step limits; the technical-report condition's switches, disclosures and parity evidence; the development and official conditions and their stack, the compliance profile, the public task rules and their provenance, the execution switches (step receipts, step estimates, arm speed, step economy, carry safety), the official sequential protocol and the scene-equality check, how to run both, the identity gates that check a tree presents the evaluated condition byte for byte, and the limits. |
| [RoboCasa365 Official Protocol Group](../benchmarks/robocasa365-target50-official/README.md) | The 2,500 trials of the official openpi protocol (split pretrain, seed 7, 50 trials per task as queue chains), its report, and the GPU-host commands: the scene-equality check, the development smoke, the run, its continuation and the leaderboard fields. |
| [RoboColiseum Integration](development/robocoliseum.md) | The CoRobot backend (formal observations, action contracts, chunk dispatch, the backend facts), the switches of the Season II submission configuration, the local runner, the Season II case builder and native acceptance. |
| [RoboColiseum Hosted Mode](development/robocoliseum-hosted.md) | Serving robocoliseum.ai jobs: official tunnel client per agent process, a fresh Auriga episode per session, embodiment routing from the first request, the per-answer time budget and the no-error reply guarantee, launcher and tests. |
| [Configuration Guide](development/configuration.md) | Configuring models, machine paths, the OS sandbox, observation conditions, tool availability, video recording, the agent backend and its [evidence helper client](development/configuration.md#evidence-helpers-agentevidence). |
| [Experiment Library & Web Service](development/experiment-library.md) | Archiving, searching, live monitoring, side-by-side comparison, replay, and the optional `experiment-groups.json` registry format. |
| [HD Offline Replay](development/hd-replay.md) | Re-simulating archived trajectories in RoboDojo and exporting high-definition videos without calling the model. |
| [RoboCasa Tool Replay](development/robocasa-tool-replay.md) | Replaying a recorded RoboCasa run's tool calls through this tree's tools, Harness and worker without a model: reply identity and the first divergent call, A/B comparison of two trees on one recording, and the write guard. |
| [G2 Replay](development/g2-tool-replay.md) | Offline CPU replay of recorded RoboColiseum G2 runs (app-server traffic and native requests) against a source tree's gateway path; exact replay-vs-replay receipts for identity checks. |
| [RoboColiseum Season II Submission](submission/robocoliseum-season2-984582cd.md) | What the hosted evaluation 984582cd ran (revision, image, model, configuration, launch), what its image held (the vendored RoboDojo task recipes) and what the session records show, how to rebuild and rerun it, and its board scores. |
| [Experiment Completion Hook](development/experiment-completion-hook.md) | How the evaluation queue notifies callers when a batch finishes; the transport readiness window (`--wake-transport-ready-timeout-s`). |
| [Benchmark OOM Retries](development/benchmark-oom-retries.md) | When and how the queue schedules a fresh episode retry after a native infrastructure failure the backend declares retryable (GPU out-of-memory; RoboCasa render corruption). |
| [Token & Cost Accounting](development/token-accounting.md) | How token usage is metered and converted into cost estimates via pricing cards. |
| [Web Workbench & Validation](../web/README.md) | Building the frontend bundle and validating the terminal, phase timeline, and video replay in headless browsers. |

---

## 🛠 Architecture & Contributor Guides

| Document | Purpose |
| :--- | :--- |
| [AGENTS.md](../AGENTS.md) | Essential reading for developers and coding agents: architectural boundaries, first principles, experiment discipline, and delivery checks. |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Environment setup, CPU/web/package checks, and pull request guidelines. |
| [Implementation Architecture](development/architecture.md) | Six-layer package structure, call paths, state ownership, and module dependency rules. |
| [Agent Backends](development/agent-backends.md) | The swappable agent runtime (Codex / Claude Code / OpenCode): `AgentSession` contract, MCP tool transport, relay wire adapters, native capability policy per backend, comparison protocol for harness experiments, and known limitations; [prompt parity](development/reports/agent-backend-prompt-parity.md) and [spike findings](development/reports/agent-backend-spikes.md). |
| [Claude Code backport validation](development/reports/auriga-claude-backport.md) | Source commits, Auriga compatibility scope, CPU/Web/package results and environment limitations. |
| [Claude Code + WALL-OSS integration](development/reports/agent-wall-integration.md) | PR #5/#6 merge resolutions, delegation regression fixes and combined validation. |
| [RoboCasa365 + RoboColiseum integration](development/reports/robocasa-robocoliseum-integration.md) | What the RoboCasa365 and RoboColiseum Season II change adds to main and from which evaluated revisions, how the two code bases were unified on backend facts, what was removed for publication, the identity gates against main and both evaluated revisions, their scope and lifecycle (a one-time migration check before the reproduction tag), global changes, the review fixes, and validation. |
| [Extension Guide](development/extensions.md) | Choosing the right extension layer: operation memory, task notes, plugins, tools, or robot backends. |
| [Tool Contracts & Plugins](development/tool-plugins.md) | Declaring schemas, roles/effects, narrow `ToolContext` access, typed receipts, and dual actor/program regressions. |
| [Tool Output Contract](development/tool-output-contract.md) & [Cost Summary & Input Diagnostics](development/tool-input-output.md) | Structured tool responses, on-demand `help` requests, preview cost summaries, and actionable validation errors. |
| [Robot & Environment Integration](development/robot-environment-integration.md) | Onboarding a new manipulator or simulator/real-world environment and validating supported combinations. |
| [Robot Backend Boundaries](development/robot-backend-boundaries.md) | Separating pure validation, trajectory compilation, IPC transport, and native worker execution. |
| [Validation & Release Guide](development/validation.md) | Selecting test suites by change scope, host-capability gating of sandbox tests, distinguishing software checks from native task evidence, and cutting releases. |
| [Changelog](../CHANGELOG.md) | Version-by-version release notes and compatibility history. |

---

## 🤖 Runtime Interfaces & Manipulation Behavior

| Document | Topic |
| :--- | :--- |
| [Unified Actions & Program Review](development/unified-actions.md) | Task plans, multi-stage `robot_action` batches, inter-arm dependencies, program action review, and operation memory. |
| [Program & Task Result Semantics](development/program-result-semantics.md) | Distinguishing program exit status, physical motion completion, and native evaluator task scores. |
| [Robot Information Interface](development/robot-information.md) | Robot kinematic structure, URDF, native meshes, camera calibration, and physical specifications. |
| [Actor Information Boundary](development/actor-information-boundary.md) | What data the main model, auxiliary models, and helper programs are permitted to read—and how provenance metadata is stripped. |
| [Image Pipeline & Storage](development/image-pipeline.md) | Model-bound images, archive images, compression, deduplication, and video encoding. |
| [Adaptive Camera View Selection](development/adaptive-view-selection.md) | How post-action feedback selects relevant camera views. |
| [Dual-Arm Synchronized Motion](development/dual-arm-motion.md) & [In-Motion Gripper Commands](development/synchronized-gripper.md) | Coordinated dual-arm trajectories, handovers, and synchronized gripper actuation during motion. |
| [Per-Action Motion Speed](development/motion-speed.md) | Semantics, bounds, and defaults of stage speed scaling factors. |
| [Motion Planning Failure Feedback](development/motion-failure-feedback.md) | Planning diagnostics, candidate trajectory feedback, and partial execution receipts. |
| [Joint Travel Admission & Trajectory Evidence](development/motion-safety-and-trajectory-evidence.md) | Principal-branch joint constraints, safety admission checks, and executed trajectory evidence. |
| [Motion Cost & Contact Overlay](development/motion-cost-and-contact-overlay.md) | Preview cost summaries and `robot_contact_overlay` visual projections. |
| [Model-Led Operation](development/model-led-operation.md) | Division of responsibility between model transport, risk reference summaries, and optional visual verification. |
| [Turn Progress Supervision](development/actor-progress.md) | Bounded continuation policy when an actor ends a benchmark turn prematurely. |
| [Wrist Camera Viewpoint Solver](development/robotic-view.md) & [Stereo Epipolar Guide](development/stereo-guide.md) | Two optional geometric tools (disabled by default). |
| [RGB-D Numeric Tools](development/rgbd-numeric-tools.md) | Depth queries, limitations, and configuration under explicit RGB-D observation conditions. |
| [$\pi_{0.5}$ Inference Service](development/pi05-inference-service.md) | Interface and execution boundaries for the optional local policy bridge (disabled by default). |
| [Policy Delegation (WALL-OSS)](design/policy-delegation.md) | Whole-subtask delegation to WALL-OSS over the XPolicyLab websocket protocol: native EE chunks, stop conditions, receipt, the `pickplace_v9` / `naive_atomic_v1` gates with camera supervision, and delegation logging (disabled by default). |
| [**Clean-API Fair Benchmark, Official `18×5` / `16×50` All-Team Pareto Frontier & Technical Report 13-Model Panorama (简体中文)**](ATOM_CLEAN_API_BENCHMARK_AND_V6_REPORT.zh-CN.md) | **Same-host clean-API re-evaluation (`24×5`, `22×5`, `10×5`, `18×5` `990` ep) and Grand-Unified All-Team & Technical-Report Panorama (`pareto_grand_unified_{tokens,speed}`): combines our Clean-API `Atom Synergy v6` tiers, colleague `Yuheng`'s `16×50=800`-ep (`v6.3 52.25% @ 360k`, `P2_macro`, `P5`, `S2-only`) & 4 External System-1s (`Era-0`, `WorldScape-2.5`, `WALL-OSS 1.0 lite`, `GigaBrain-0.8`), colleague `SkyDive`'s Fast/Mid/Slow tiers (`27k / 5.3×` speedup to `53.2%`), and all 13 models from the `Auriga Technical Report` (`WALL-OSS`, `VPP2`, `Awomo-0.5`, `Simate-beta`, `Rex-M1`, `GO-3 Nano`, `WorldScape-R²SI`, `PhysicalRSI`, `RoboProbe`, `EmbodiedEvo`, `HexaShell`, `PyRUA-Lean`, `Auriga v1 GPT-6-Astra`).** |
| [**Auriga × StellarVLA-Atom Whole-System v5 Guide (简体中文)**](ATOM_HARNESS_WHOLE_SYSTEM_V5.zh-CN.md) | **End-to-end whole-system documentation (`Auriga` System-2 Harness + 3D SAM3.1/VGGT perception + Synergy v5 Policy Delegation / Trajectory Fusion Brake / Grasp-Snap / Zero-Token Call-Cap VLA Fallback + `StellarVLA-Atom` Policy & Action-Explicit MCJudge `mc_bj01/step_3000.pt` + Formula v5 `24/14` two-gear closed-loop), 2,240+-episode optimal results (`52.0%` pass / `0.6450` score / `-51.7%` uncached tokens), all 5 `10×5` Pareto frontier vertices (`P5`, `V5_P3`, `P2_macro`, `P1_macro`, `V5_P1`), dual Pareto charts, and full deployment quickstart.** |
| [**Atom Confidence All-History Experiments & Formulas Compendium (简体中文 · 论文数据总汇编)**](ATOM_CONFIDENCE_EXPERIMENTS_COMPENDIUM.zh-CN.md) | **Complete historical archive of every confidence experiment across Phases I–V (2026-12-08 to 12-20) for technical report writing: 9 checkpoints across 8-layer Action-Explicit `MCJudge` vs 32-layer State-Only `JiL/Paper`, naive hard-threshold gating & stitching post-mortems, GPU OOD counterfactuals, LOTO/5F-TGCV temperature/Platt scaling, `0.0ms` `ode_vel_cv` & $K=8$ multi-noise flow dispersion, 2,158-chunk 7-feature `S3b` hazard regression, DiD break-even economics, PR #14/#17 brake/Grasp-Snap A/B, 8-judge same-pass benchmark, `as_sent` `+1.7285` shift inversion, Formula `v3→v4.1→v5→v5.1` ablations, and negative results catalogue.** |
| [Atom Synergy v5: 8-Judge Calibration & 850-Episode `10×5` Pareto Report](atom_synergy_v5_judge_and_pareto_report.md) | 8-judge offline same-pass calibration (`0.9053` unseen-layout AUROC, `as_sent` `+1.7285` shift inversion), Formula v5 two-gear closed-loop (`soft_warn = 0.48`), zero-token call-cap Pure-VLA L3 fallback (`atom_finalize_vla_fallback`), and the `17 × 50 = 850`-episode aligned `Wave-1 10×5` Accuracy–Token & Accuracy–Speed Pareto frontiers. |
| [Atom Synergy v4 / v4.1 & Dual-Curve Pareto Frontier Report](atom_synergy_v4_pareto_report.md) | Multi-subtask autonomous queue (`subtask_queue`), Chunk-0 counterfactual arm arbitration with holding guard, One-Strike takeover circuit-breaker, `0`-token `PureVlaSession`, Full `42×5` (`1,050`-episode) 5-way matrix, and the `550`-episode 9-condition Micro-L1 vs Macro-L3/L2 concave Token–Accuracy Pareto frontier (`-100%` to `0%` tokens). |
| [Atom Synergy v3 Architecture & 840-Episode Benchmark Report](atom_synergy_v3_report.md) | Track-A P0 token/cache bug provenance, `new_4452` 73.7% gripper-bias forensics, 3-stage Confidence Engine (`T=5.30`, `0.0ms ode_vel_cv`, 7-feature `S3b`), dual-mode Green-Wave supervision, decoupled presets, and the 4-way aligned `10×5` (`200/200`) & `42×5` (`840/840`) `gpt-6.2-sol` RoboDojo results. |
| [Atom VLA & MCJudge v3 Training Handoff Guide](development/ATOM_TRAINING_HANDOFF_V3.zh-CN.md) | Root-cause training diagnostics (`segcap` 15.5:1 bundling, `filter_l1_qc` wipeout, 33.5% boundary spillover, `4511` BCE masked-proprio bug, `4473` Refiner bias amplification) and next-generation recipe & checkpoint gating checklist. |
| [Official Public Task Rules](development/public-task-rules.md) | Verbatim snapshot, prompt injection, and backward compatibility for the 42 official RoboDojo task specifications, and the RoboCasa365 Target50 success-condition catalogue. |
| [Atom L2 Monte Carlo judge](../services/atom_confidence/README.md) | Frozen expert export, per-decision fallback between cached KV and raw replay, L2 labels, training and pre-execution handoff. |
| [JiL-style no-KV training](../services/atom_confidence/JIL.zh-CN.md) | Run MC, Self-TD or layout-disjoint two-fold TD with optional EMA and evaluation on true L2 outcomes. |
| [Default Task Notes](development/task-notes.md) | General manipulation notes injected at startup, versioning, and feature toggles. |

---

## 👁 3D Perception & Context Notes

| Document | Topic |
| :--- | :--- |
| [obs3d](obs3d.md) | 3D scene perception attached to default observations. |
| [object_table](object_table.md), [scene3d](scene3d.md), [vggt_height](vggt_height.md) | Structured 3D object table, point-cloud handles (`scene3d_helpers`), and support-plane height estimation via the [VGGT Service](../services/vggt_height/README.md). |
| [held_perception](held_perception.md) | In-hand object state and geometry perception. |
| [pose_skill](pose_skill.md) | Pose targets and grasp geometry references. |
| [lean_context](lean_context.md) | Prompt-cache-preserving history projection (disabled by default). |
| [scene_truth](scene_truth.md) | Observer-only ground-truth recording for offline geometric auditing (never exposed to the model). |

---

## 📐 Historical & Foundational Design Specifications

The documents in `docs/design/` preserve the foundational architecture specifications. Where early design drafts mention standalone motion tools, templates, skills, or `scene_*` tool names, the current implementation has converged onto the unified `robot_action` and program review interface described above.

| Document | Scope |
| :--- | :--- |
| [Embodied Harness Design](design/embodied-harness-design.md) | Core philosophy, division of labor between the model and executor, observation boundaries, programs, and long-term roadmap. |
| [Shared Interface & Event Protocol](design/shared-protocol.md) | Run and action identities, `ObservationBundle`, `EEAction`, event streams, snapshots, and media references. |
| [Web Workbench & Codex Integration](design/web-workbench-and-codex.md) | Coupling native Codex sessions, PTY terminals, multi-camera robot views, and phase-synchronized history inspection. |
| [Local Scene & Short-Horizon Rollout](design/local-scene-and-rollout.md) | Constructing queryable 3D scenes and snapshots from permitted observations (full physical rollout worker remains future work). |
| [RoboColiseum Submission Compliance](design/robocoliseum-submission-compliance.md) | `robocoliseum.submission_compliance`: the official rule that checker requirements and step budgets stay out of inference requests, the class of every model-visible RoboColiseum text, the shipped Season II submission configuration, the unsandboxed alternatives (launch-time host guard, local-estimation waiver), the vendored RoboDojo task recipes left out of the hosted export and the session-record check of the evaluation. |

> [!NOTE]
> The live Cortex tool catalogue and input validation are assembled from [`auriga/runtime/tools/builtins.py`](../auriga/runtime/tools/builtins.py) and [`auriga/runtime/tools/definitions.py`](../auriga/runtime/tools/definitions.py). Availability at runtime depends on configuration, observation conditions, backend capabilities, and external service readiness. Models can pass `request={"kind": "help"}` to supported query tools for on-demand field documentation.
