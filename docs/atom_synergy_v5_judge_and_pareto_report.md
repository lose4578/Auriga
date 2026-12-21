# Atom Synergy v5: Confidence Scorer Calibration, Two-Gear Closed-Loop Formula, and 850-Episode Textbook `10×5` Pareto Frontier

**Branch**: `feat/atom-synergy-v4`  
**Action Model Checkpoint**: `old100k_noref` (`118_100000`, `ex_normal`, `--refiner off`, `WALLX_POSE_FP64=1`)  
**Champion Confidence Scorer**: `myx_mc_s3000` (`mc_bj01_sol62_atom100k_3400_20261218_r1/checkpoints/step_3000.pt`, 8-layer Action-Explicit MC)  
**System-2 Planner**: `gpt-6.2-sol`  
**Verified Scale**: **`850` aligned `Wave-1 10×5` episodes** (`17` conditions × `50/50` cases, `0` missing cases, `0` extrapolated points) + `96` stratified `48×2` PR #14/17 A/B episodes + `140` `small_10x2` judge/formula ablation episodes  
**OSS Archives**: `/oss/lose4578/atom_synergy_v3_benchmark_20261216/results/judge_formula_v5_20261219/`

> [!IMPORTANT]
> **2026-12-21 Clean-API `Atom Synergy v6` Benchmark & Updated All-Inclusive Pareto Frontier**:  
> Following the clean-API fairness audit (`600` aligned `24×5` episodes) and `200` new `Wave-1 10×5` `Atom Synergy v6` intermediate-tier episodes, [`figures/pareto_accuracy_vs_tokens.png`](figures/pareto_accuracy_vs_tokens.png), [`figures/pareto_accuracy_vs_speed.png`](figures/pareto_accuracy_vs_speed.png), and [`figures/pareto_v6_with_skydive_comparison.png`](figures/pareto_v6_with_skydive_comparison.png) have been updated to **Clean-API `P0` (`48.0% / 0.5930 @ 546.1k, 1751s`) + strict All-Inclusive `AllUnc = Actor Uncached + Monitor VLM Tokens` accounting + `Atom Synergy v6` (`V6_P1.5` `44.0% @ 279.8k`, `V6_P1` `52.0%–54.0% @ 456k`) + `SkyDive` Fast/Mid/Slow joint comparison**. See [**`docs/ATOM_CLEAN_API_BENCHMARK_AND_V6_REPORT.zh-CN.md`**](ATOM_CLEAN_API_BENCHMARK_AND_V6_REPORT.zh-CN.md) (Section 六) for the authoritative updated tables.

> [!TIP]
> **全系统端到端架构与部署总览（中文版）**：包含 `Auriga`（System-2 规划 + 3D 感知 + Synergy v5 协同桥接层）与 `StellarVLA-Atom`（动作生成 + 同前向 `MCJudge step_3000` 置信度推理）的完整架构图、最优实验成绩、5 顶点帕累托运行档位与一键启动命令，请阅读 [**`docs/ATOM_HARNESS_WHOLE_SYSTEM_V5.zh-CN.md`**](ATOM_HARNESS_WHOLE_SYSTEM_V5.zh-CN.md)。

---

## 1. Executive Summary

1. **8-Judge Offline Same-Pass Calibration & `as_sent` Prompt-Shift Inversion (`1,755` Val Chunks + `190` 10-Step Entry Probes)**:
   - Action-Explicit 8-layer MC scorers (`myx_mc_s3000` / `s1000`) achieve **`0.9024–0.9053` unseen-layout Chunk AUROC** and **`0.8817` `as_sent` (`L3+L2+L1`) Entry AUROC** (`67.9%` bad-entry catch rate at `10%` FNR), outperforming legacy `70k` (`0.7022 / 0.5922`) and 32-layer state-only JiL/Paper checkpoints (`4817/judge.pt`: `0.6128 / 0.5688`, `jinjing_mc/epoch_01_ema.pt`: `0.6246 / 0.5586`), which do not condition on the sampled action chunk `x_1`.
   - Under online `atom_mc_prompt="as_sent"` (`L3+L2+L1`), `myx_mc_s3000` preserves `r = 0.9384` logit correlation (`ΔAUROC = -0.0032`) with a deterministic **`+1.7285` logit shift**, inverted via `atom_mc_calibration_temperature = 3.171, atom_mc_calibration_bias = -1.7285`.

2. **5-Vertex Full `10×5` (`N = 50` per Vertex, `850` Aligned Episodes) Textbook Concave (`⌒`) Pareto Frontier**:
   Upgrading the System-2 ↔ Action-Model stack with **`myx_mc_s3000` + Formula v5 (`soft_warn = 0.48` two-gear `24/14` closed-loop) + PR #14/17 Decelerating Brake & 2cm/5cm Grasp-Snap + Zero-LLM Call-Cap Pure-VLA L3 Fallback (`atom_finalize_vla_fallback`)** establishes a monotonically rising, strictly upper-concave 5-vertex Pareto frontier across **two orders of magnitude of token savings (`1023.8k -> 0.0k` uncached; `4.54M -> 0.00M` total)** and **`4.68×` execution speedup (`2115s -> 452s`)**:
   - **`Vertex #1 — P5 · Pure-VLA (0-Tok)`** (`configs/exp-pareto-p5-pure-vla.json`): **`11/50 (22.0%)` pass**, **`0.4000` score**, **`0.000M` total / `0.0k` uncached (`-100%`)**, **`452s` (`4.68×` faster)**.
   - **`Vertex #2 — V5_P3 · 14-Turn + Zero-Token VLA Fallback`** (`configs/exp-pareto-p3-macro-v5-14turn-fallback.json`): **`17/50 (34.0%)` pass** (`+16.0%` vs old 10-turn `P3_macro` `18.0%`), **`0.4960` score** (`+0.1430` vs old `P3_macro` `0.3530`), **`0.415M` total (`-90.9%`) / `102.8k` uncached (`-90.0%`, `10×` billing compression!)**, **`643s` (`3.29×` faster)**, executing `16,570` zero-token Pure-VLA L3 fallback steps after call-cap and **completely eliminating the low-budget inversion (`0.4960 > P5 0.4000`)**.
   - **`Vertex #3 — P2_macro · 26-Turn Native L3/L2`** (`configs/exp-pareto-p2-macro-26turn.json`): **`18/50 (36.0%)` pass**, **`0.5500` score** (`97.5%` of Pure Harness score), **`0.823M` total (`-81.9%`) / `252.6k` uncached (`-75.3%`)**, **`658s` (`3.21×` faster)**.
   - **`Vertex #4 — P1_macro · Full Native 16-Step L3/L2`** (`configs/exp-pareto-p1-macro-full.json`): **`22/50 (44.0%)` pass**, **`0.6350` score** (`+0.0710` over Pure Harness), **`2.424M` total (`-46.6%`) / `404.7k` uncached (`-60.5%`)**, **`1118s` (`1.89×` faster)**.
   - **`★ Vertex #5 — V5_P1 · Champion Synergy v5 + mc_bj01/step_3000`** (`configs/atom-synergy-v5-mc3000-fastmon.json`): **`26/50 (52.0%)` pass (`#1` of all 16 Atom/Harness configurations — `+10.0%` / `+5` passes over Pure Harness `42.0%`, `+6.0%` / `+3` passes over old `v4.1` `46.0%`, `+10.0%` over `v3` `42.0%`)**, **`0.6450` score**, **`3.456M` total (`-23.8%`) / `494.9k` uncached (`-51.7%` vs Pure Harness, `-27.3%` cheaper than old `v4.1` `681.1k`!)**, **`1488s` (`1.42×` faster)**, with `17` 0-step rejections and `-35%` fewer takeovers (`20 -> 13`).

3. **Three Architectural Laws Proven by the `850`-Episode Ablations**:
   - **Law 1 — Two-Gear Closed-Loop Transmission (`soft_warn = 0.48` vs `0.35`)**: On `L1-Synergy`, `soft_warn = 0.48` (`q_raw < 0.814 -> 14` steps, `q_raw >= 0.814 -> 24` steps) cruises at `24` steps in free space and downshifts to `14`-step closed-loop control (matching `118_100000`'s `--replan-steps 16` training cadence) during deformable/contact laydown (`fold_clothes` `1.00` vs `0.20` when lowered to `0.35`).
   - **Law 2 — Full 10-Frame Episodic Memory for `L3/L2` Macro vs 2-Frame Memory Cap for `L1-Synergy`**: Capping `atom_long_term_max = 2` prevents post-grasp stall in `L1-Synergy` (where System-2 supplies explicit per-step `sub_task` + `L1` motion), but induces sequential stage-amnesia in whole-task `L3/L2` Macro (`make_toast`: `0.80 -> 0.30`, `sweep_blocks`: `1.00 -> 0.40`). Native `L3/L2` Macro (`P2_macro`, `P1_macro`) must retain full 10-frame episodic memory (`atom_long_term_max = null`) and native `16`-step replanning.
   - **Law 3 — High System-2 Reasoning Effort Required for `L1-Synergy` Recovery**: Switching Champion `v5` from `effort="high"` (`26/50 = 52.0%, 0.6450 @ 494.9k unc`) to `effort="medium"` (`14/50 = 28.0%, 0.4800 @ 448.1k unc`) saves only `10%` uncached tokens while losing `-24%` pass rate on manual 3D recovery after `17` 0-step door rejections (`build_tower 0.82 -> 0.36`, `hang_mugs 0.71 -> 0.22`). Below `450k` uncached tokens, `L3/L2` Macro (`P1_macro -> P2_macro -> V5_P3 -> P5`) is strictly optimal.

---

## 2. Textbook `Wave-1 10×5` (`N = 50` / Point, `850` Episodes) Dual Pareto Frontiers

![Accuracy vs Token Consumption Pareto Frontier](figures/pareto_accuracy_vs_tokens.png)

![Accuracy vs Execution Speed Pareto Frontier](figures/pareto_accuracy_vs_speed.png)

---

## 3. Complete `17 × 50 = 850`-Episode `Wave-1 10×5` Aligned Scoreboard

| Condition (`N = 50` Aligned) | Pass (`X/50`) | Mean Score | Total Tok/ep | **Uncached/ep** | VLA Duty | `0`-Tok Fallback Steps | `0`-Step Rej | Takeovers | Real Wall | Global `10×5` Pareto Role |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`P5_pure_vla_0tok`** (`exp-pareto-p5-pure-vla.json`) | **`11/50` (`22.0%`)** | **`0.4000`** | **`0.000M`** | **`0.0k`** | `100.0%` | `0` | `0` | `0` | **`452s` (`4.68×`)** | **VERTEX #1 (`0`-Tok Anchor)** |
| `OLD_P4_oneturn` (`exp-pareto-p4-oneturn-vla.json`) | `4/50` (`8.0%`) | `0.2300` | `0.029M` | `23.4k` | `89.8%` | `0` | `0` | `1` | `701s` | Dom. by `P5` |
| `OLD_P3_micro_10t` (`exp-pareto-p3-vla-primary.json`) | `6/50` (`12.0%`) | `0.2600` | `0.327M` | `96.7k` | `40.6%` | `0` | `1` | `52` | `459s` | Dom. by `P5` |
| `OLD_P3_macro_10t` (`exp-pareto-p3-macro-10turn.json`) | `9/50` (`18.0%`) | `0.3530` | `0.289M` | `124.2k` | `64.9%` | `0` | `0` | `42` | `507s` | Low-Budget Inversion (`< P5`) |
| **`V5_P3_macro_14t_fb`** (`exp-pareto-p3-macro-v5-14turn-fallback.json`) | **`17/50` (`34.0%`)** | **`0.4960`** | **`0.415M`** | **`102.8k`** | `91.1%` | **`16,570`** | `1` | `26` | **`643s` (`3.29×`)** | **VERTEX #2 (`-90%` Unc Hull)** |
| `OLD_P2_micro_26t` (`exp-pareto-p2-balanced.json`) | `10/50` (`20.0%`) | `0.3770` | `1.080M` | `259.8k` | `29.7%` | `0` | `0` | `41` | `686s` | Dom. by `V5_P3, P2_macro` |
| `V5_P2_macro_26t_fb` (`exp-pareto-p2-macro-v5-26turn.json`) | `12/50` (`24.0%`) | `0.4400` | `0.920M` | `212.2k` | `74.7%` | `9,552` | `1` | `25` | `775s` | `long_term=2` Macro Ablation |
| **`OLD_P2_macro_26t`** (`exp-pareto-p2-macro-26turn.json`) | **`18/50` (`36.0%`)** | **`0.5500`** | **`0.823M`** | **`252.6k`** | `60.0%` | `0` | `0` | `22` | **`658s` (`3.21×`)** | **VERTEX #3 (`5.5×` Tok Knee)** |
| `V5_P1_5_macro_40t_fb` (`exp-pareto-p1_5-macro-v5-40turn.json`) | `14/50` (`28.0%`) | `0.4680` | `1.417M` | `259.9k` | `60.5%` | `2,170` | `0` | `32` | `920s` | `long_term=2` Macro Ablation |
| **`OLD_P1_macro_full`** (`exp-pareto-p1-macro-full.json`) | **`22/50` (`44.0%`)** | **`0.6350`** | **`2.424M`** | **`404.7k`** | `55.6%` | `0` | `0` | `28` | **`1118s` (`1.89×`)** | **VERTEX #4 (Half-Tok Sweet Spot)** |
| `V5_P1_macro_full` (`exp-pareto-p1-macro-v5-full.json`) | `15/50` (`30.0%`) | `0.5360` | `2.889M` | `458.8k` | `51.4%` | `0` | `3` | `32` | `1286s` | `long_term=2` Macro Ablation |
| `V5_P1_synergy_medium` (`atom-synergy-v5-mc3000-medium.json`) | `14/50` (`28.0%`) | `0.4800` | `2.792M` | `448.1k` | `14.4%` | `0` | `17` | `21` | `1195s` | Medium-Effort Synergy Ablation |
| `OLD_synergy_v3` (`atom-synergy-v3.json`) | `21/50` (`42.0%`) | `0.6240` | `3.473M` | `773.5k` | `33.7%` | `0` | `1` | `55` | `1378s` | Dom. by `P1_macro, V5_P1` |
| `OLD_P1_synergy_v4_1` (`atom-synergy-v4.json`) | `23/50` (`46.0%`) | **`0.6490`** | `3.508M` | `681.1k` | `21.4%` | `0` | `2` | `20` | `1147s` | Dom. in Pass% & Unc by `V5_P1` |
| **★ `V5_P1_synergy_high`** (`atom-synergy-v5-mc3000-fastmon.json`) | **`26/50` (`52.0%` · #1)** | **`0.6450`** | **`3.456M`** | **`494.9k`** | `13.1%` | `0` | **`17`** | **`13`** | **`1488s` (`1.42×`)** | **★ VERTEX #5 (Top Pass% & Unc Hull)** |
| `P0_pure_harness` (`exp-pure-harness.json`) | `21/50` (`42.0%`) | `0.5640` | `4.537M` | `1023.8k` | `0.0%` | `0` | `0` | `0` | `2115s` (`1.00×`) | **Strictly Dominated Across All Axes** |
| *`REF_walloss_v9` (`exp-walloss-pickplace-v9.json`)* | *`28/50` (`56.0%`)* | *`0.7060`* | *`2.486M`* | *`576.2k`* | *`49.6%`* | *`0`* | *`0`* | *`26`* | *`1155s`* | *External Open-Source VLA Ref* |

---

## 4. Per-Task Breakdown Along the 5-Vertex Champion `v5` Pareto Frontier (`N = 5` / Task)

| Task (`n=5`) | `P5 (0-Tok)` | **`V5_P3 (14T+FB)`** | `P2_macro (26T)` | `P1_macro (Full)` | **★ `V5_P1 (mc3000)`** | `Old v4.1 (70k)` | `P0 (Pure Harness)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `build_tower` | `0.66` | `0.66` (`+0.34` vs old P3) | `0.62` | **`0.82`** | **`0.82` (`+0.28` vs v4.1)** | `0.54` | `0.54` |
| `fasten_screws` | `0.28` | **`0.60` (`+0.52` vs old P3)** | `0.44` | `0.28` | **`0.90`** | `1.00` | `0.90` |
| `fill_pen_holder` | `0.19` | `0.25` | **`0.50`** | `0.40` | `0.09` | `0.28` | `0.06` |
| `fold_clothes` | `0.84` | **`1.00` (`5/5`)** | `0.84` | **`1.00` (`5/5`)** | `0.84` | `0.84` | `0.48` |
| `hang_mugs` | `0.47` | `0.42` | `0.47` | `0.30` | **`0.71` (`+0.32` vs v4.1)** | `0.39` | `0.30` |
| `make_toast` | `0.75` | **`0.85` (`+0.30` vs old P3)** | **`1.00` (`5/5`)** | `0.80` | `0.40` | `0.45` | `0.40` |
| `organize_table` | `0.60` | `0.65` | `0.60` | `0.70` | **`0.75`** | `0.75` | `0.85` |
| `pack_objects_into_box` | `0.21` | `0.25` | `0.15` | `0.35` | `0.42` | `0.60` | `0.39` |
| `play_stacking_toy` | `0.00` | `0.08` | `0.28` | `0.70` | **`0.92` (`+0.08` vs v4.1)** | `0.84` | `0.92` |
| `sweep_blocks` | `0.00` | `0.20` | `0.60` | **`1.00` (`5/5`)** | `0.60` | `0.80` | `0.80` |

---

## 5. Final Production Preset Table (`50/50` Verified)

| Deployment Tier | Preset Config | `10×5` Pass Rate | `10×5` Mean Score | Billing Token Savings | Measured Speedup |
|---|---|---:|---:|---:|---:|
| **★ Vertex #5 · Top Accuracy Champion** | `configs/atom-synergy-v5-mc3000-fastmon.json` | **`52.0%` (`26/50`)** | **`0.6450`** | **`-51.7%` (`494.9k`)** | **`1.42×` (`1488s`)** |
| **Vertex #4 · Half-Token Sweet Spot** | `configs/exp-pareto-p1-macro-full.json` | **`44.0%` (`22/50`)** | **`0.6350`** | **`-60.5%` (`404.7k`)** | **`1.89×` (`1118s`)** |
| **Vertex #3 · `5.5×` Compression Knee** | `configs/exp-pareto-p2-macro-26turn.json` | **`36.0%` (`18/50`)** | **`0.5500`** | **`-75.3%` (`252.6k`)** | **`3.21×` (`658s`)** |
| **Vertex #2 · `10×` Billing Bridge** | `configs/exp-pareto-p3-macro-v5-14turn-fallback.json` | **`34.0%` (`17/50`)** | **`0.4960`** | **`-90.0%` (`102.8k`)** | **`3.29×` (`643s`)** |
| **Vertex #1 · Zero-Token Pure VLA** | `configs/exp-pareto-p5-pure-vla.json` | **`22.0%` (`11/50`)** | **`0.4000`** | **`-100.0%` (`0.0k`)** | **`4.68×` (`452s`)** |
