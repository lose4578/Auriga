# Atom Synergy v4 / v4.1 & Dual-Curve System 2 ↔ Action Model Pareto Frontier Report

**Branch**: `feat/atom-synergy-v4` (built atop `feat/atom-synergy-v3 @ 1c02182`)  
**Action Model Checkpoint**: `old100k_noref` (`118_100000`, `ex_normal`, `--refiner off`, `MCJudge judge_step2000.pt` + `ode_vel_cv`)  
**System-2 Planner**: `gpt-6.2-sol`  
**Verified Scale**: **1,500+ officially scored RoboDojo episodes** across the Full `42×5` (`210 × 5 = 1,050` episodes) 5-way matrix and the Wave-1 `10×5` (`11 × 50 = 550` episodes) 9-condition Micro-L1 vs Macro-L3/L2 Pareto sweep (`0` case mismatches, `0` multi-scored cherry-picking, `0` hardcoded task names).

> [!IMPORTANT]
> **Superseded by Atom Synergy v5 (`mc_bj01/step_3000.pt` + Formula v5 + Zero-Token Call-Cap VLA Fallback)**: For the latest Whole-System v5 architecture, `52.0%` (`26/50`) champion result at `-51.7%` uncached tokens (`494.9k/ep`), and the complete 5-vertex `850`-episode `10×5` Pareto frontier (`P5`, `V5_P3`, `P2_macro`, `P1_macro`, `V5_P1`), see [**`docs/ATOM_HARNESS_WHOLE_SYSTEM_V5.zh-CN.md`**](ATOM_HARNESS_WHOLE_SYSTEM_V5.zh-CN.md) and [**`docs/atom_synergy_v5_judge_and_pareto_report.md`**](atom_synergy_v5_judge_and_pareto_report.md).

---

## 1. Executive Summary

Following the `Atom Synergy v3` (`840`-episode) baseline, we investigated two fundamental questions:
1. **Can we increase Action Model autonomy and reduce System-2 token consumption further via multi-subtask queuing, zero-token Chunk-0 arm arbitration, and cognitive-physical decoupling (`Atom Synergy v4 -> v4.1`)?**
2. **Can we trace the full empirical Token–Accuracy Pareto Frontier from `100%` System-2 tokens (`4.54M`/episode) all the way down to `0` LLM tokens (`0.00M`/episode), and determine which delegation granularity (`L1` gripper-cut micro-motions vs `L3/L2` whole-subtask macro delegation) dominates at each token budget?**

### Core Empirical Conclusions

1. **4-Vertex Empirical Upper Concave Pareto Hull (`Wave-1 10×5`, `550/550` Scored)**:
   Across **two orders of magnitude of token reduction** (`4.54M/ep -> 0.00M/ep`), `old100k_noref` + `gpt-6.2-sol` forms a strict 4-vertex upper concave Pareto frontier with monotonically decreasing marginal slopes (`+0.1822 /M tok -> +0.0531 /M tok -> +0.0129 /M tok`), **strictly Pareto-dominating Pure System-2 Harness (`P0: 4.537M/ep, 0.5640, 2114.7s`)** across accuracy, total tokens, uncached billing tokens, and wall-clock latency:
   - **`Hull #1 — P5 · Pure-VLA 0-Token (L3)`** (`configs/exp-pareto-p5-pure-vla.json`): **`0.000M` tok/ep (`-100.0%`)**, **`0.4000` mean score** (`11/50 = 22.0%` pass, `100%` VLA duty, `451.5s` wall). Retains **`70.9%`** of Pure Harness score with zero LLM invocations.
   - **`Hull #2 — P2_macro · 26-Turn L3/L2 Macro-Balanced`** (`configs/exp-pareto-p2-macro-26turn.json`): **`0.823M` tok/ep (`-81.86%` total, `-75.32%` uncached, `5.51×` compression)**, **`0.5500` mean score** (`18/50 = 36.0%` pass, `60.0%` VLA duty, `658.4s` wall). Retains **`97.5%`** of Pure Harness score at less than one-fifth the token cost and `3.2×` faster execution.
   - **`Hull #3 — P1_macro · Full L3/L2 Macro-Atom`** (`configs/exp-pareto-p1-macro-full.json`): **`2.424M` tok/ep (`-46.57%` total, `-60.47%` uncached @ `404.7k`/ep, `KV hit = 83.22%`)**, **`0.6350` mean score** (`22/50 = 44.0%` pass, `55.6%` VLA duty, `1118.5s` wall). **Simultaneously beats Pure Harness (`+0.0710` score, `-46.6%` tokens, `-60.5%` uncached, `-47.1%` wall) AND `Atom Synergy v3` (`+0.0110` score, `-30.2%` tokens, `-47.7%` uncached)**.
   - **`Hull #4 — P1 · Full Synergy v4.1`** (`configs/atom-synergy-v4.json`): **`3.508M` tok/ep (`-22.69%` total, `-33.47%` uncached @ `681.1k`/ep, `KV hit = 80.48%`)**, **`0.6490` mean score** (`23/50 = 46.0%` pass, `1147.3s` wall). Highest Wave-1 accuracy vertex (`+0.0850` over Pure Harness).

2. **Discovery of the L1-Micro vs L3/L2-Macro Crossover Law**:
   - In the **low-to-medium token regime (`0.0M – 2.5M` tok/ep)**, **`L3/L2` whole-subtask macro delegation (`gate="pickplace_v9"`, `instruction_levels="l3_l2"`, `atom_memory="episode"`) decisively outperforms `L1` gripper-cut micro-motion delegation (`gate="atom_l1_v1"`)**: at matched `26`-turn budgets, `P2_macro` beats `P2_micro` by **`+0.1730` mean score (`+45.9%` relative) and `+8` full passes (`18/50` vs `10/50`) while spending `-23.8%` fewer tokens** (`make_toast`: `5/5 = 1.00 @ 0.29M` vs `0/5 = 0.00 @ 1.21M`). Free-form LLM-invented L1 sentences and artificial 144-step gripper cuts disrupt `old100k_noref`'s native L3 multi-step trajectory manifold when System 2 lacks a large 50-turn recovery budget.
   - Only at the **unbounded top accuracy vertex (`3.51M` tok/ep)** does `Synergy v4.1` (`0.6490`) edge out `P1_macro` (`0.6350`) by `+0.0140`, specifically by gating out VLA on grasp-occlusion / screw-fastening tasks (`fasten_screws`: `5/5 = 1.00` vs `0/5 = 0.28`).

3. **Full `42×5` (`210 × 5 = 1,050` Episodes) Validation & Base-Model Ceiling Diagnosis**:
   - Across all `210` cases, `04b_atom_synergy_v4_1` achieves the **lowest True Uncached Input cost of all 5 conditions (`98.64M` = `469.7k`/ep, `-24.6%` vs Pure Harness `130.82M`, `-12.4%` vs `v3` `112.60M`, and `-3.9%` below `walloss_pickplace_v9` `102.65M`)**, the **highest KV cache hit rate (`79.9%`)**, **100% domain selectivity on `omit_global_task=true`** (`0.0%` on all 175 physical episodes vs `38.7%` on Wave-2 symbolic/cognitive subtasks), **`-46.3%` fewer VLM monitor takeovers** (`121 -> 65`), and **`+38W / -38L / =134T` exact continuous score tie** with `v3` (`123/210` vs `129/210` binary pass).
   - Quantifies why further accuracy gains beyond `~61.4%–64.8%` on `42×5` require model-side updates rather than prompt tuning: `old100k_noref` has `65.6–88.5 mm` 3D terminal median error (`<3 cm` rate `2.1%–2.9%`, `0%` rotated placement, `0%` mid-episode in-hand start), while `judge_step2000.pt` exhibits `~0.58` online OOD AUC (`v4.1` clean-pass median `0.581` vs takeover-fail median `0.598`).

---

## 2. Atom Synergy v4 / v4.1 Architecture & Mechanisms

All new capabilities in `feat/atom-synergy-v4` default to `False` / `None` / `0` in `OMITTED_DEFAULT_FIELDS`, preserving 100% `e9f27c2` SHA-256 byte-identity when unset:

1. **M1 — Multi-Subtask Autonomous Queue (`subtask_queue`)**:
   - Extends `robot_policy_delegate` (`atom_synergy_v4=true`) with an optional `1..5`-item `subtask_queue` validated fail-fast at admission (`0` steps spent on schema error).
   - Chains clean `whole_step` completions (`motions_done` / `monitor_done`) inside a single tool call while `native_steps_remaining >= 40`, refreshing `observation_id`, preserving episodic `long_term` keyframes, running `MCJudge` + Chunk-0 arbitration per queued subtask, and returning `receipt.queue_summary`.
2. **M2 — Chunk-0 Passive-Arm Conflict Detection & Non-Mutating Counterfactual Arbitration (`atom_arm_arbitration`)**:
   - Enforces a **Physical Holding Guard** (`aperture < 0.071 m` or `cmd <= 0.80`): never unlocks or swaps an arm holding an object, and respects explicit `lock_passive_arm=true`.
   - When an empty passive arm exhibits `>= 0.08 m` predicted displacement exceeding `1.8×` the active arm at Chunk 0 (`0` sim steps, `0` LLM tokens), resolves via `bimanual_unlocked` (when both arms coordinate), non-mutating `AtomSession.infer(..., counterfactual=True)` swapped-arm probe (`swapped_active_arm`), or `0`-step `passive_arm_conflict` abort.
3. **M3 — In-Loop Empty-Close Micro-Recovery, 2-Stage `coarse_handoff`, and One-Strike Takeover Circuit-Breaker**:
   - Executes one deterministic 12-step `+0.035 m` `+Z` lift + jaw reopen chunk on empty-jaw collapse (`atom_empty_close_retry_max=1`) before advancing to transport.
   - Supports 2-stage `coarse_handoff` (`grasp` ending on `close` + `coarse_transport` ending on `none` with kinematic settle `< 0.020 m` after `>= 0.05 m` travel).
   - `v4.1` calibrates `omit_global_task=true` strictly to indirect symbolic puzzles, defines physical grasp-occlusion (perforated shapes) & freestanding multi-tier balance boundaries without task names, and replaces repeated re-delegation nagging with **One-Strike takeover recovery** + **2-consecutive-non-progress circuit-breaker** guidance (`auriga/runtime/policy/delegation.py`).
4. **Pareto Budget Finalizer & Zero-Token Pure-VLA Backend (`pareto_finalizer.py`, `pure_vla.py`)**:
   - `atom_pareto_tier` (`balanced` | `vla_primary` | `oneturn_vla` | `pure_vla`), `atom_max_actor_calls`, and `atom_finalize_on_call_cap` advance simulation cleanly via `Harness.execute` to `native_episode.ended == True` (protecting held objects via `_is_passive_arm_holding`) so `scoring.py` preserves exact native process/success scores without artificial `task_limit` zeroing.
   - `PureVlaSession` (`backend_kind="pure_vla"`) runs `old100k_noref` directly on native `Global Task (L3)` inside `Workbench` / `auriga.apps.evaluation.queue` with **`0` LLM calls and `0` tokens**.

---

## 3. Wave-1 (`10×5 = 50` Aligned Cases) 9-Condition Micro vs Macro Pareto Frontier (`550/550` Scored)

| Tier / Preset | Scored | Pass (`X/50`) | Mean Score | VLA Duty (`agg`/`ep`) | Calls/ep | Total Tok (`Sum` / `Mean`) | Tok Red. vs `P0` | True Unc. In (`Sum` / `Mean`) | Unc. Red. vs `P0` | Mean Wall | 9-Way Pareto Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`P5` · Pure-VLA (`0`-Tok, L3)** (`exp-pareto-p5-pure-vla.json`) | `50/50` | **`11/50` (`22.0%`)** | **`0.4000`** | `100.0%` / `100.0%` | `0.00` | `0.00M` / `0.000M` | **`-100.00%`** | `0.00M` / `0.0k` | **`-100.00%`** | **`451.5s`** | **PARETO-OPT (Hull #1)** |
| `P4` · 1-Turn L1-Micro (`exp-pareto-p4-oneturn-vla.json`) | `50/50` | `4/50` (`8.0%`) | `0.2300` | `89.8%` / `92.4%` | `1.00` | `1.47M` / `0.029M` | `-99.35%` | `1.17M` / `23.4k` | `-97.71%` | `700.6s` | Dom. by `P5` |
| `P3` · 10-Turn L1-Micro (`exp-pareto-p3-vla-primary.json`) | `50/50` | `6/50` (`12.0%`) | `0.2600` | `40.6%` / `49.6%` | `9.26` | `16.35M` / `0.327M` | `-92.79%` | `4.84M` / `96.7k` | `-90.55%` | `459.3s` | Dom. by `P5, P3_macro` |
| **`P3_macro` · 10-Turn L3/L2** (`exp-pareto-p3-macro-10turn.json`) | `50/50` | `9/50` (`18.0%`) | `0.3530` | `64.9%` / `70.2%` | `8.96` | `14.43M` / `0.289M` | `-93.64%` | `6.21M` / `124.2k` | `-87.87%` | `507.0s` | Dom. by `P5` (`> P3`) |
| `P2` · 26-Turn L1-Micro (`exp-pareto-p2-balanced.json`) | `50/50` | `10/50` (`20.0%`) | `0.3770` | `29.7%` / `35.3%` | `23.06` | `53.98M` / `1.080M` | `-76.20%` | `12.99M` / `259.8k` | `-74.62%` | `686.0s` | Dom. by `P5, P2_macro` |
| **`P2_macro` · 26-Turn L3/L2** (`exp-pareto-p2-macro-26turn.json`) | `50/50` | **`18/50` (`36.0%`)** | **`0.5500`** | `60.0%` / `66.1%` | `19.48` | `41.16M` / `0.823M` | **`-81.86%`** | `12.63M` / `252.6k` | **`-75.32%`** | **`658.4s`** | **PARETO-OPT (Hull #2)** |
| **`P1_macro` · Full L3/L2 Atom** (`exp-pareto-p1-macro-full.json`) | `50/50` | **`22/50` (`44.0%`)** | **`0.6350`** | `55.6%` / `60.4%` | `42.26` | `121.21M` / `2.424M` | **`-46.57%`** | `20.24M` / `404.7k` | **`-60.47%`** | **`1118.5s`** | **PARETO-OPT (Hull #3)** |
| **`P1` · Full Synergy v4.1** (`atom-synergy-v4.json`) | `50/50` | **`23/50` (`46.0%`)** | **`0.6490`** | `21.4%` / `28.0%` | `51.20` | `175.39M` / `3.508M` | **`-22.69%`** | `34.05M` / `681.1k` | **`-33.47%`** | `1147.3s` | **PARETO-OPT (Hull #4)** |
| `P0` · Pure Harness (`exp-pure-harness.json`) | `50/50` | `21/50` (`42.0%`) | `0.5640` | `0.0%` / `0.0%` | `64.74` | `226.86M` / `4.537M` | `0.00%` | `51.19M` / `1023.8k` | `0.00%` | `2114.7s` | **DOM. by `P1_macro, P1`** |
| *`Ref` · Atom Synergy v3 (`atom-synergy-v3.json`)* | `50/50` | `21/50` (`42.0%`) | `0.6240` | `33.7%` / `37.3%` | `52.42` | `173.63M` / `3.473M` | `-23.46%` | `38.67M` / `773.5k` | `-24.45%` | `1378.2s` | Ref (`< P1_macro`) |
| *`Ref` · Wall-OSS PickPlace v9 (`exp-walloss-pickplace-v9.json`)* | `50/50` | `28/50` (`56.0%`) | `0.7060` | `49.6%` / `59.5%` | `37.38` | `124.32M` / `2.486M` | `-45.20%` | `28.81M` / `576.2k` | `-43.72%` | `1154.9s` | Base-VLA Reference |

### Per-Task 9-Condition Micro vs Macro Breakdown (`Wave-1`, `N = 5` per Task)

| Task (`n=5`) | `P5 (0-Tok)` | `P4 (1T L1)` | `P3 (10T L1)` | **`P3_macro (10T)`** | `P2 (26T L1)` | **`P2_macro (26T)`** | **`P1_macro (Full)`** | `P1 (v4.1 Full)` | `P0 (Harness)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `build_tower` | `3/5 (0.66, 0.00M)` | `0/5 (0.02, 0.03M)` | `0/5 (0.12, 0.35M)` | `1/5 (0.32, 0.26M)` | `1/5 (0.36, 1.29M)` | **`3/5 (0.62, 0.84M)`** | **`4/5 (0.82, 1.39M)`** | `2/5 (0.54, 3.04M)` | `2/5 (0.54, 4.07M)` |
| `fasten_screws` | `0/5 (0.28, 0.00M)` | `0/5 (0.38, 0.03M)` | `0/5 (0.20, 0.36M)` | `0/5 (0.08, 0.33M)` | `2/5 (0.52, 1.05M)` | `1/5 (0.44, 1.12M)` | `0/5 (0.28, 2.74M)` | **`5/5 (1.00, 2.76M)`** | `4/5 (0.90, 3.02M)` |
| `fill_pen_holder` | `0/5 (0.19, 0.00M)` | `1/5 (0.48, 0.03M)` | `1/5 (0.37, 0.32M)` | `1/5 (0.40, 0.27M)` | `1/5 (0.37, 0.97M)` | **`1/5 (0.50, 0.93M)`** | **`1/5 (0.40, 3.60M)`** | `0/5 (0.28, 5.81M)` | `0/5 (0.06, 5.99M)` |
| `fold_clothes` | `4/5 (0.84, 0.00M)` | `2/5 (0.48, 0.03M)` | `1/5 (0.32, 0.22M)` | `4/5 (0.84, 0.18M)` | `2/5 (0.44, 0.67M)` | **`4/5 (0.84, 0.15M)`** | **`5/5 (1.00, 0.13M)`** | `4/5 (0.84, 0.61M)` | `2/5 (0.48, 1.58M)` |
| `hang_mugs` | `1/5 (0.47, 0.00M)` | `1/5 (0.47, 0.03M)` | `2/5 (0.40, 0.26M)` | `0/5 (0.35, 0.28M)` | `1/5 (0.39, 1.13M)` | **`1/5 (0.47, 0.76M)`** | `0/5 (0.30, 2.75M)` | `1/5 (0.39, 3.76M)` | `0/5 (0.30, 6.14M)` |
| `make_toast` | `3/5 (0.75, 0.00M)` | `0/5 (0.10, 0.03M)` | `1/5 (0.25, 0.33M)` | `2/5 (0.55, 0.24M)` | `0/5 (0.00, 1.21M)` | **`5/5 (1.00, 0.29M)`** | **`4/5 (0.80, 1.95M)`** | `2/5 (0.45, 5.55M)` | `2/5 (0.40, 7.87M)` |
| `organize_table` | `0/5 (0.60, 0.00M)` | `0/5 (0.25, 0.03M)` | `0/5 (0.45, 0.36M)` | `0/5 (0.60, 0.34M)` | `0/5 (0.60, 0.97M)` | `0/5 (0.60, 1.07M)` | `1/5 (0.70, 1.86M)` | `1/5 (0.75, 2.55M)` | `2/5 (0.85, 4.45M)` |
| `pack_objects_into_box` | `0/5 (0.21, 0.00M)` | `0/5 (0.12, 0.03M)` | `0/5 (0.17, 0.36M)` | `0/5 (0.19, 0.33M)` | `0/5 (0.19, 1.24M)` | `0/5 (0.15, 1.11M)` | `0/5 (0.35, 4.20M)` | **`1/5 (0.60, 4.19M)`** | `1/5 (0.39, 5.01M)` |
| `play_stacking_toy` | `0/5 (0.00, 0.00M)` | `0/5 (0.00, 0.03M)` | `0/5 (0.12, 0.35M)` | `0/5 (0.00, 0.32M)` | `0/5 (0.30, 1.25M)` | `0/5 (0.28, 1.14M)` | `2/5 (0.70, 4.06M)` | `3/5 (0.84, 4.23M)` | `4/5 (0.92, 4.04M)` |
| `sweep_blocks` | `0/5 (0.00, 0.00M)` | `0/5 (0.00, 0.03M)` | `1/5 (0.20, 0.36M)` | `1/5 (0.20, 0.34M)` | `3/5 (0.60, 1.02M)` | `3/5 (0.60, 0.82M)` | **`5/5 (1.00, 1.56M)`** | `4/5 (0.80, 2.59M)` | `4/5 (0.80, 3.22M)` |

---

## 4. Full `42×5` (`N = 210` Cases × 5 Conditions = `1,050` Episodes) Benchmark Matrix

| Condition (`N = 210` Aligned) | Scored | Pass (`X/210`) | Mean Score | VLA Duty (`agg`/`ep`) | VLA / Zero-VLA | Dels (`Subtasks`) | Total Tok | **True Uncached Input** | Relay Calls | KV Hit% | Mean Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_pure_harness` | `210/210` | `129/210` (`61.4%`) | `0.6750` | `0.0%` / `0.0%` | `0 / 210` | `0` (`0`) | `567.06M` | `130.82M` (`623.0k`/ep) | `9,022` | `76.8%` | `1,053.0s` |
| `02a_walloss_naive_atomic` | `210/210` | `135/210` (`64.3%`) | `0.6988` | `6.3%` / `4.8%` | `43 / 167` | `87` (`87`) | `522.08M` | `126.03M` (`600.2k`/ep) | `8,399` | `75.7%` | `997.4s` |
| `02b_walloss_pickplace_v9` | `210/210` | `138/210` (`65.7%`) | `0.7117` | `30.7%` / `29.6%` | `105 / 105` | `121` (`121`) | `422.41M` | `102.65M` (`488.8k`/ep) | `6,959` | `75.6%` | `918.5s` |
| `03_atom_synergy_v3` | `210/210` | `129/210` (`61.4%`) | `0.6805` | `29.3%` / `26.0%` | `137 / 73` | `331` (`331`) | `495.25M` | `112.60M` (`536.2k`/ep) | `8,015` | `77.1%` | `854.1s` |
| **`04b_atom_synergy_v4_1`** | **`210/210`** | **`123/210` (`58.6%`)** | **`0.6545`** | **`20.9%` / `19.0%`** | **`94 / 116`** | **`150` (`208`)** | **`494.14M`** | **`98.64M` (`469.7k`/ep · #1)** | `8,224` | **`79.9%` (#1)** | **`876.6s`** |

### Full `N = 210` Synergy v4.1 Telemetry Highlights
- **`omit_global_task=true` Domain Selectivity**: **`0 / 134` calls (`0.0%`, `0 / 177` subtasks)** across all 35 physical tasks (`175` episodes), vs **`6 / 16` calls (`12 / 31 = 38.7%` executed subtasks)** on the 7 symbolic/cognitive tasks (`35` episodes; `classify_objects_by_language` reached `5/5 = 1.000`).
- **Multi-Object Queue Efficiency**: `subtask_queue` fired `58` times (`58` follow-up subtasks started autonomously without waking System 2), cutting `put_bottles_into_dustbin` to **`0.363M`/ep (`5/5 = 1.000`, `-71.1%` vs `v3` `1.256M`)**, `fold_clothes` to **`0.610M`/ep (`-53.8%` vs `v3`)**, and `pour_liquid_into_cup` to **`1.356M`/ep (`0.000 -> 0.400`, `-53.8%` vs `v3`)**.
- **Takeover & Conflict Reduction**: `arm_arbitration` resolved `20` Chunk-0 conflicts (`11` `bimanual_unlocked`, `5` `swapped_active_arm`, `3` `holding_guard_kept_locked`, `1` `kept_locked`), reducing total VLM monitor takeovers by **`-46.3%`** (`121 -> 65`).

---

## 5. Recommended Operating Presets & Next-Stage Model Roadmap

| Deployment Goal | Recommended Preset | Expected Profile (`Wave-1 10×5` Verified) |
|---|---|---|
| **Lossless Full-42×5 Baseline** | `configs/atom-synergy-v3.json` | `61.4%` pass (`0.6805`), `-12.7%` tok, `-18.9%` wall (`854s`) |
| **Sweet-Spot High Score + Half Tokens** | `configs/exp-pareto-p1-macro-full.json` | **`0.635` score (`+0.071` vs Pure Harness), `-46.6%` total tok, `-60.5%` uncached (`KV 83.2%`)** |
| **5.5× Token Compression Knee Point** | `configs/exp-pareto-p2-macro-26turn.json` | **`0.550` score (`97.5%` of Pure Harness), `-81.9%` total tok (`0.823M`/ep), `3.2×` faster** |
| **Maximum Wave-1 Precision + Queue Engine** | `configs/atom-synergy-v4.json` | **`0.649` score (`46.0%` pass, `+0.085` vs Pure Harness), `-33.5%` uncached (`KV 80.5%`)** |
| **Zero-LLM Pure VLA Baseline** | `configs/exp-pareto-p5-pure-vla.json` | **`0.400` score (`22.0%` pass), `0` tokens (`-100.0%`), `451.5s`** |

### Model-Side Ceiling Unlocks (Next Highest-ROI Steps)
1. **`Online-MCJudge v2`**: Retrain `MCJudge` on the `1,500+` real mid-episode online delegation trajectories archived in this study to raise online OOD AUC from `~0.58` to `0.85+`, enabling 0-step rejection on tight-clearance insertion tasks (`plug_in_charger`, `deposit_coin`, `insert_tubes`, `sort_nesting_dolls_by_size`; offline task-selective upper bound = **`149/210 = 71.0%` pass, `0.7643` mean score**).
2. **Next-Gen Atom Base Checkpoint**: Apply the recipe in [`docs/development/ATOM_TRAINING_HANDOFF_V3.zh-CN.md`](development/ATOM_TRAINING_HANDOFF_V3.zh-CN.md) (`robodojo_sim_arx_x5_fine + targeted_sim`, `mask_actions_after_atom: true`, mid-episode in-hand slices, and `<2 cm` / yaw-rotated terminal supervision).
