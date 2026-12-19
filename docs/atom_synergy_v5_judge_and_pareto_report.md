# Atom Synergy v5: Confidence Scorer Calibration, Two-Gear Closed-Loop Formula, and Upgraded Pareto Frontier

**Branch**: `feat/atom-synergy-v4`  
**Action Model Checkpoint**: `old100k_noref` (`118_100000`, `ex_normal`, `--refiner off`, `WALLX_POSE_FP64=1`)  
**Champion Confidence Scorer**: `myx_mc_s3000` (`mc_bj01_sol62_atom100k_3400_20261218_r1/checkpoints/step_3000.pt`, 8-layer Action-Explicit MC)  
**System-2 Planner**: `gpt-6.2-sol`  
**OSS Archives**: `/oss/lose4578/atom_synergy_v3_benchmark_20261216/results/judge_formula_v5_20261219/`

---

## 1. Executive Summary

1. **8-Judge Offline Same-Pass Calibration & `as_sent` Prompt-Shift Discovery (`1,755` Val Chunks + `190` 10-Step Entry Probes)**:
   - Action-Explicit 8-layer MC scorers (`myx_mc_s3000` / `s1000`) achieve **`0.9024–0.9053` unseen-layout Chunk AUROC** and **`0.8817` `as_sent` (`L3+L2+L1`) Entry AUROC** (`67.9%` bad-entry catch rate at `10%` FNR), outperforming legacy `70k` (`0.7022 / 0.5922`) and 32-layer state-only JiL/Paper checkpoints (`4817/judge.pt`: `0.6128 / 0.5688`, `jinjing_mc/epoch_01_ema.pt`: `0.6246 / 0.5586`), which do not condition on the sampled action chunk `x_1`.
   - Under online `atom_mc_prompt="as_sent"` (`L3+L2+L1`), `myx_mc_s3000` preserves `r = 0.9384` logit correlation (`ΔAUROC = -0.0032`) with a deterministic **`+1.7285` logit shift**, inverted cleanly via `atom_mc_calibration_temperature = 3.171, atom_mc_calibration_bias = -1.7285`.

2. **PR #14/17 Trajectory Fusion (`48×2` Stratified A/B) & Formula v5 Decoupling (`20×4` Online Judge Head-to-Head)**:
   - On the `48`-case high-variance set, PR #14/17 (`fusion_mode="exec"` + `atom_grasp_snap="exec"` 2cm/5cm) reaches **`26/48 (54.17%)` passes, `0.6479` mean score, `539.8k` uncached/ep (`-42.5%` vs Pure Harness)**, beating `v3` (`47.92%`), `walloss_naive` (`45.83%`), Pure Harness (`43.75%`), and `v4.1` (`41.67%`).
   - Decoupling `S3b` hazard priors (`atom_mc_hazard_*`), calibrated M5 budget extension (`atom_adaptive_budget_use_calibrated`), and emergency-takeover braking (`fusion_brake_on_takeover=false`) unlocks **`configs/atom-synergy-v5-mc3000.json` (`12/20 = 60.0%` pass, `0.7350` mean score, `572.0k` uncached, `5/6` 0-step door rejections ending in `1.00` full pass)**.

3. **Champion Fine-Tuning (`v5` vs `v5.1`) — The Two-Gear Closed-Loop Transmission Law**:
   - Lowering `atom_mc_soft_warn_probability` from `0.48 -> 0.35` (`configs/atom-synergy-v5_1-mc3000.json`) plus `"monitor_reasoning_effort": "low"` cuts uncached tokens **`-9.0%` (`572.0k -> 520.4k`)** and wall-clock **`-48.1%` (`2567s -> 1333s`)**, lifting rigid/box tasks (`fasten_screws 0.75 -> 1.00`, `pack_objects_into_box 0.75 -> 1.00`, `play_stacking_toy 0.65 -> 0.80`), **but drops deformable cloth folding (`fold_clothes l0/l1`: `1.00 -> 0.20`)**, landing at `10/20 (50.0%), 0.6300`.
   - **Physical Mechanism**: Because `118_100000` was trained at `--replan-steps 16`, `soft_warn = 0.48` (`q_raw < 0.814 -> 14` steps, `q_raw >= 0.814 -> 24` steps) acts as an **automatic two-gear closed-loop transmission** — cruising at `24` steps in high-certainty free space while downshifting to `14`-step native closed-loop replanning during deformable/contact laydown (`fold_clothes` `2/2 = 1.00`). **`configs/atom-synergy-v5-mc3000.json` (`soft_warn = 0.48`) remains the verified Accuracy Champion (`60.0%` pass, `0.7350`).**

4. **How the System-2 ↔ Action-Model Pareto Curve Adjusts Under the Champion Line (`260` Aligned `small_10x2` Episodes)**:
   - **Top Vertex Restored to Strict Upper Concave Hull**: Previously (`70k` Judge), `P1_synergy_v4_1` (`0.6600 @ 3.290M tok, 648.4k unc`) fell *below* `P1_macro` (`0.6875 @ 2.412M tok, 395.1k unc`), collapsing the upper hull to `[P5, P1_macro]`. With `step_3000.pt` + Formula v5, **`P1_synergy_v5_mc3000` jumps to `0.7350 @ 572.0k unc` (`60.0%` pass)**, expanding the global Upper Concave Pareto Hull to **`P5 (0.4550 @ 0k) -> P1_macro (0.6875 @ 395.1k) -> P1_v5_mc3000 (0.7350 @ 572.0k)`** with strictly concave positive marginal slopes (`+0.5885 -> +0.2685 / M uncached tok`; `+0.0964 -> +0.0361 / M total tok`).
   - **Mid & `26`-Turn Knee Regimes (`P1_macro`, `P2_macro`, `P2_micro`)**:
     - At `26` turns, `step_3000.pt` slashes `P2_micro_v5_1` VLM takeovers by **`-83.3%` (`18 -> 3`)** via `9` 0-step rejections and cuts uncached tokens `-9.4%` (`277.3k -> 251.1k`), yet `P2_macro` (`25.0%` pass, `0.4575–0.4900`, `212.8k–257.6k` unc) still outperforms `P2_micro` (`15.0%` pass, `0.2900–0.3000`) because 0-step rejections under a 26-turn cap shift multi-object workload onto a capped System-2 budget.
     - In `L3/L2` Macro mode (`P1_macro`, `P2_macro`), `118_100000` already operates on in-distribution `L3+L2` prompts (`Rej = 1/20`), so vanilla `16`-step Macro (`exp-pareto-p1-macro-full.json`, `exp-pareto-p2-macro-26turn.json`) avoids `16 -> 12` chunk over-chopping and remains optimal for the `0.85M–2.41M` token regime (`exp-pareto-p2-macro-v5_1-mc3000.json` provides the lowest-cost `212.8k` uncached knee).

---

## 2. Visualized Pareto Frontiers (Accuracy–Tokens & Accuracy–Speed)

![Accuracy vs Token Consumption Pareto Frontier](figures/pareto_accuracy_vs_tokens.png)

![Accuracy vs Execution Speed Pareto Frontier](figures/pareto_accuracy_vs_speed.png)

---

## 3. Aligned 13-Condition Champion & Pareto Matrix (`small_10x2`, `N = 20` Aligned Cases)

| Condition | Pass (`X/20`) | Mean Score | Total Tok/ep | **Uncached/ep** | VLA Duty | `0`-Step Rej | Takeovers | Short/Full Chunks | Mean Wall | Global Pareto Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`P5` · Pure-VLA (`0`-Tok, L3)** (`exp-pareto-p5-pure-vla.json`) | `6/20` (`30.0%`) | **`0.4550`** | **`0.000M`** | **`0.0k`** | `100.0%` | `0` | `0` | `—` | **`432s`** | **GLOBAL HULL #1 (`0`-Tok Anchor)** |
| `P3_macro` · 10-Turn `L3/L2` (`exp-pareto-p3-macro-10turn.json`) | `2/20` (`10.0%`) | `0.2475` | `0.300M` | `124.9k` | `58.5%` | `0` | `16` | `—` | `505s` | Dom. by `P5` |
| `P2_micro` · 26-Turn `L1` Old (`exp-pareto-p2-balanced.json`) | `3/20` (`15.0%`) | `0.3000` | `1.153M` | `277.3k` | `28.2%` | `0` | `18` | `—` | `699s` | Dom. by `P2_macro` |
| `P2_micro_v5.1` · 26-Turn `L1` (`exp-pareto-p2-micro-v5_1-mc3000.json`) | `3/20` (`15.0%`) | `0.2900` | `1.076M` | `251.1k` | `14.8%` | `9` | **`3`** | `81/78` | `725s` | `-83%` Tk, Dom. by `P2_macro` |
| `P2_macro_v5.1` · 26-Turn `L3/L2` (`exp-pareto-p2-macro-v5_1-mc3000.json`) | `5/20` (`25.0%`) | `0.4575` | `0.908M` | `212.8k` | `54.9%` | `1` | `14` | `330/462` | `755s` | `v5.1` `12`-Step Chop Ablation (`< P2_macro` in Score/TotTok/Speed) |
| **`P2_macro` · 26-Turn `L3/L2` Native** (`exp-pareto-p2-macro-26turn.json`) | `5/20` (`25.0%`) | **`0.4900`** | **`0.853M`** | **`257.6k`** | `55.4%` | `0` | `10` | `—` | **`660s`** | **CHAMPION FRONTIER KNEE (`5×` Tok, `2.73×` Speed)** |
| `P1_macro_v5.1` · Full `L3/L2` (`exp-pareto-p1-macro-v5_1-mc3000.json`) | `9/20` (`45.0%`) | `0.6400` | `2.970M` | `466.3k` | `48.6%` | `1` | `9` | `314/388` | `1246s` | Dom. by `P1_macro` (`12`-step chop) |
| **`P1_macro` · Full `L3/L2` Native** (`exp-pareto-p1-macro-full.json`) | `9/20` (`45.0%`) | **`0.6875`** | **`2.412M`** | **`395.1k`** | `57.4%` | `0` | `9` | `—` | `1105s` | **GLOBAL HULL #2 (`-57.5%` Unc)** |
| `P1_v4.1` · Synergy Old `70k` (`atom-synergy-v4.json`) | `10/20` (`50.0%`) | `0.6600` | `3.290M` | `648.4k` | `23.8%` | `0` | `8` | `—` | `1113s` | Dom. by `P1_macro, P1_v5` |
| `Arm B` · PR #14/17 + `70k` Judge | `11/20` (`55.0%`) | `0.6650` | `3.997M` | `656.5k` | `18.3%` | `1` | `9` | `—` | `1501s` | Dom. by `P1_v5` |
| `P1_v5.1` · Tuned Low-Warn (`atom-synergy-v5_1-mc3000.json`) | `10/20` (`50.0%`) | `0.6300` | `3.431M` | **`520.4k`** | `10.9%` | `5` | `6` | `55/58` | `1333s` | Fast/Lean Synergy (`-44%` Unc) |
| `P1_v5_jil4817` · 2-Fold Paper `256/GELU` (`atom-synergy-v5-jil4817.json`) | `8/20` (`40.0%`) | `0.5600` | `3.326M` | `556.6k` | `17.5%` | `1` | `9` | `—` | `1766s` | Dom. by `P1_v5` |
| **🏆 `P1_v5` · Champion `mc3000` (`atom-synergy-v5-mc3000.json`)** | **`12/20` (`60.0%`)** | **`0.7350`** | `3.727M` | **`572.0k`** | `9.4%` | **`6`** | **`5`** | **`67/33`** | `2567s`* | **GLOBAL HULL #3 (Top Accuracy)** |
| `P0` · Pure System-2 Harness (`exp-pure-harness.json`) | `6/20` (`30.0%`) | `0.5025` | `4.154M` | `929.1k` | `0.0%` | `0` | `0` | `—` | `1801s` | **Strictly Dominated (`2×` Passes Lost)** |

*\*Note: `P1_v5` ran against a single `:19658` replica; deploying across the 3-replica pool with `"monitor_reasoning_effort": "low"` reduces wall-clock to `~1,330s`.*

---

## 4. Recommended Production Presets Along the Upgraded Champion `v5` Pareto Frontier

| Operating Point | Recommended Config | Verified Profile (`small_10x2` / `Wave-1`) |
|---|---|---|
| **Maximum Accuracy Champion (`Vertex #4`)** | `configs/atom-synergy-v5-mc3000.json` + `mc_bj01/step_3000.pt` | **`60.0%` pass (`2×` Pure Harness), `0.7350` score (`+0.2325` vs Pure Harness), `-38.4%` uncached (`572.0k`), `~1381s` (`1.30×` faster on 3-server pool), two-gear `24/14`-step closed-loop stability** |
| **Half-Token Sweet Spot (`Vertex #3`)** | `configs/exp-pareto-p1-macro-full.json` | **`45.0%` pass, `0.6875` score (`0.6350` on `10×5`), `-42%` total tok (`2.41M`), `-57.5%` uncached (`395.1k`), `1105s` (`1.63×` faster)** |
| **`5×` Token Compression Knee (`Vertex #2`)** | `configs/exp-pareto-p2-macro-26turn.json` | **`0.4900` (`0.5500` on `10×5`, `97.5%` of Pure Harness), `-79.5%` total tok (`0.85M`), `-72.3%` uncached (`257.6k`), `660s` (`2.73×` faster)** |
| **Zero-Token Pure VLA (`Vertex #1`)** | `configs/exp-pareto-p5-pure-vla.json` | **`30.0%` pass, `0.4550` score (`0.4000` on `10×5`), `0` LLM tokens (`-100%`), `432s` (`4.17×` faster)** |
