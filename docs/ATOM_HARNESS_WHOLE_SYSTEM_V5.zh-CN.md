# Auriga × StellarVLA-Atom × MCJudge v5 全系统架构、最优结果与帕累托前沿总览

> **客户端规划与执行仓**：`lose4578/Auriga`（分支 **`feat/atom-synergy-v4`**）  
> **服务端策略与置信度推理仓**：`StellarEdge-AI/StellarVLA-Atom`（分支 **`feat/atom-v2-unified-mc`**）  
> **当前最优模型组合**：System-2 `gpt-6.2-sol` + Action Model `old100k_noref` (`118_100000`, `ex_normal`, `--refiner off`, `WALLX_POSE_FP64=1`) + 8 层动作显式置信度模型 **`mc_bj01/checkpoints/step_3000.pt`**  
> **累计对齐实测规模**：**2,240+ 局 RoboDojo 官方评分回合**（含 `Wave-1 10×5` **850 局** 17 组全集帕累托评测、`Full 42×5` **1,050 局** 5 组全基准矩阵、`48×2` **96 局**分层高波动轨迹融合 A/B、`small_10x2` **260 局**多置信度与公式消融）  
> **置信度全历史实验与论文数据汇编**：[`docs/ATOM_CONFIDENCE_EXPERIMENTS_COMPENDIUM.zh-CN.md`](ATOM_CONFIDENCE_EXPERIMENTS_COMPENDIUM.zh-CN.md)（完整收录五代 23+ 组单模型、流匹配内生离散度、7 维运动学经验公式及正负消融数据）

> [!IMPORTANT]
> **2026-12-21 Clean-API 公平基准重测、`Atom Synergy v6` 与全口径帕累托前沿更新**：  
> 针对 `12-14..12-18` 上游 API 中转窗口波动的同机干净重测（`5 × 120 = 600` 局）及基于 `v6` 代码 + 全口径 `AllUnc = Actor Uncached + Monitor VLM Tokens` 重算的 **`1,050` 局 `Wave-1 10×5` 最新双帕累托前沿（含 `SkyDive` 快/中/慢三档联合对比）** 已归档至 [**`docs/ATOM_CLEAN_API_BENCHMARK_AND_V6_REPORT.zh-CN.md`**](ATOM_CLEAN_API_BENCHMARK_AND_V6_REPORT.zh-CN.md)。文档内引用的 [`figures/pareto_accuracy_vs_tokens.png`](figures/pareto_accuracy_vs_tokens.png) 与 [`figures/pareto_accuracy_vs_speed.png`](figures/pareto_accuracy_vs_speed.png) 已同步更新为最新 Clean-API `v6` 全口径版本。

---

## 1. 顶层结论速览

围绕 **“让 Harness + 自研原子化 Action Model + 置信度评分器深度协同，同时超越纯 System-2 Harness 与开源 VLA 基线，并拉出从 100% 省 Token 到最高精度的平滑帕累托前沿”** 的核心目标，当前最新 `v5` 全系统的定版结论如下：

1. **最高精度冠军配置（[`configs/atom-synergy-v5-mc3000.json`](../configs/atom-synergy-v5-mc3000.json) / [`configs/atom-synergy-v5-mc3000-fastmon.json`](../configs/atom-synergy-v5-mc3000-fastmon.json)）**：
   - **`Wave-1 10×5`（50 局全集严格对齐）**：完全成功率达 **`26/50 (52.0%)`（全部 16 组 Atom/Harness 配置第 1）**，连续均分 **`0.6450`**；相比纯 System-2 Harness（`21/50 = 42.0%`, `0.5640`）**成功率提升 `+10.0%`（多过 5 局）、实际计费 Uncached Input Tokens 砍半（`494.9k` vs `1023.8k`, `-51.7%`）、实测单局耗时快 `1.42×`（`1488s` vs `2115s`）**；相比旧 `70k` Judge 版 `Synergy v4.1`（`23/50 = 46.0% @ 681.1k`）**成功率高 `+6.0%`、计费 Token 再省 `-27.3%`、VLM 报错接管再降 `-35%`（`20 -> 13`）**。
   - **`small_10x2`（20 局多 Judge 同台实测）**：拿下 **`12/20 (60.0%)` 成功率（纯 Harness `30.0%` 的 `2×`）** 与 **`0.7350` 均分**（`+0.2325` vs 纯 Harness `0.5025`），`6` 次首帧零步拒识中 `5` 次最终拿满 `1.00`。
   - **分层高波动 `48×2`（96 局 PR #14/17 轨迹融合与 Grasp-Snap 验证）**：成功率从纯 Harness `43.75%`（`21/48`）与 `v3` `47.92%`（`23/48`）提升至 **`54.17%`（`26/48`）、均分 `0.6479`、计费 Token 省 `-42.5%`**。
2. **完整的 5 顶点严格上凸（`⌒`）系统帕累托前沿（50 局/点，100% 实测无折算）**：
   - 从 **`0` Token（`-100%` 成本、`4.68×` 极速、`22.0%` 通过 / `0.400` 均分）** → **`102.8k` 计费（`-90.0%` 成本、`3.29×` 提速、`34.0%` 通过 / `0.496` 均分）** → **`252.6k` 计费（`-75.3%` 成本、`3.21×` 提速、`36.0%` 通过 / `0.550` 均分）** → **`404.7k` 计费（`-60.5%` 成本、`1.89×` 提速、`44.0%` 通过 / `0.635` 均分）** → **★ `494.9k` 计费（`-51.7%` 成本、`1.42×` 提速、`52.0%` 通过 / `0.645` 均分）**，通过配置即可一键切换工作点。

---

## 2. 全系统三层闭环架构

整个系统由 **System-2 认知规划与 3D 几何层**、**Synergy v5 协同控制与轨迹融合层**、**StellarVLA-Atom + Action-Explicit MCJudge 联合推理层** 构成单物理入口（`Harness.execute`）闭环：

```mermaid
flowchart TD
    subgraph L1["Layer 1 · System-2 认知规划与 3D 几何感知 (Auriga Cortex)"]
        LLM["gpt-6.2-sol Planner<br/>lean_v2 锚点保缓存投影 (KV Hit 80%~85%)"]
        PERC["3D 几何工具链<br/>SAM 3.1 (:8333) + VGGT 高度平面 (:8336) + obs3d/pose_skill"]
        LLM <--> PERC
    end

    subgraph L2["Layer 2 · Synergy v5 协同执行引擎 (Auriga Policy Delegation & Fusion)"]
        QUEUE["M1 多子任务队列 subtask_queue<br/>零 Token 连续串行推进"]
        GATE["首帧准入门控 & 双挡位闭环变速箱<br/>p_cal < 0.28: 0步秒拒回退 System-2<br/>0.28 ≤ p_cal < 0.48: 14步精控挡<br/>p_cal ≥ 0.48: 24步巡航挡 + 1.5× 续期"]
        ARB["M2 Chunk-0 被动臂冲突检测<br/>持物保护 (aperture<0.071m) + 零步反事实换臂仲裁"]
        SNAP["M4 轨迹融合: PR#17 2cm/5cm Grasp-Snap<br/>+ 被动臂位姿锁 + 抓空 +3.5cm 微恢复"]
        BRAKE["PR#14 交接平滑减速刹车 (4-row Brake)<br/>fusion_brake_on_takeover=false 紧急接管禁刹"]
        FALLBACK["M6 回合上限零 Token 兜底 (可选)<br/>atom_finalize_vla_fallback → Pure-VLA L3 收尾"]
        QUEUE --> GATE --> ARB --> SNAP --> BRAKE
    end

    subgraph L3["Layer 3 · VLA + 同前向置信度联合推理池 (StellarVLA-Atom)"]
        ATOM["StellarVLA-Atom 100k (118_100000)<br/>ex_normal | --refiner off | FP64 Pose | explicit_recent_v1"]
        JUDGE["8-Layer Action-Explicit MCJudge (mc_bj01/step_3000.pt)<br/>同次 Flow 前向捕获 8层 KV + 候选动作 x_1 + ode_vel_cv"]
        ATOM --> JUDGE
    end

    subgraph SIM["单物理执行边界 (Harness.execute → RoboDojo ARX-X5)"]
        EXEC["MuJoCo / Isaac 物理仿真 & 原生评测器"]
    end

    LLM -->|"robot_policy_delegate (L3+L2+L1 / grasp_point)"| QUEUE
    LLM -->|"精密插孔/旋拧/几何纠偏: robot_action"| EXEC
    GATE <-->|"WebSocket msgpack (as_sent)"| ATOM
    JUDGE -->|"q_l2 + ode_vel_cv (0额外VLM开销)"| GATE
    SNAP --> EXEC
    BRAKE --> EXEC
    FALLBACK --> EXEC
    EXEC -->|"实测残差回执 / 触顶切换 / 监控接管"| LLM
```

---

## 3. 模型选型与置信度公式 v5 定论

### 3.1 Action Model 选型与红线
- **生产锁定权重**：`old100k_noref`（`/oss/jinjing/ckpt/20261113_atoms_base_gpt_61_sol_relabeled_50k-continue100k/118_100000`）。
- **关键启动参数**：`--norm-key ex_normal --refiner off` + `WALLX_POSE_FP64=1` + `replan_steps=16`。
  - 早期新训 `new_4452` 存在 `73.7%` 异常闭爪偏置，且 `4473` Stage-2 Refiner 会进一步放大闭爪跳变（详见 [`atom_harness_training_gap_and_legacy_ckpt_guide.md`](atom_harness_training_gap_and_legacy_ckpt_guide.md) 与 [`development/ATOM_TRAINING_HANDOFF_V3.zh-CN.md`](development/ATOM_TRAINING_HANDOFF_V3.zh-CN.md)）；`118_100000 --refiner off` 在开放抓取、折叠衣物、清扫积木、吐司制作等任务上轨迹流形最干净。

### 3.2 8 款 Confidence Scorer 离线同前向校准与在线实测对比

在 `1,755` 个离线验证集 chunk（其中 `1,380` 个未见布局 novel-layout chunks / `95` 个新 L2 子任务）及 `190` 次 10 步 Flow `l2_only` vs `as_sent (L3+L2+L1)` 首帧对比探针上，配合统一加载器 [`services/atom_confidence/jil_judge.py`](../services/atom_confidence/jil_judge.py) 完成了 8 款评分器的对齐评测：

| 评分模型权重 | 架构与输入条件 | 未见布局 Chunk AUROC | `as_sent` 首帧 AUROC | `as_sent` Logit 偏移 | `10% FNR` 坏入口拦截率 | `small_10x2` 在线成功率 / 均分 |
|---|---|---:|---:|---:|---:|---:|
| **🏆 `myx_mc_s3000` (`mc_bj01/step_3000.pt`)** | **8层 KV + 显式动作 `x_1` + 剩余步数** | **`0.9024`** | **`0.8817` (#1)** | `+1.7285` | **`67.9%` (`19/28`)** | **`12/20 (60.0%)` / `0.7350` (#1)** |
| `myx_mc_s1000` (`mc_bj01/step_1000.pt`) | 8层 KV + 显式动作 `x_1` + 剩余步数 | `0.9005` | `0.8545` (#2) | `+0.4494` | `64.3%` (`18/28`) | `7/20 (35.0%)` / `0.5050` *(过拒有效局)* |
| `myx_mc_ema_s1000` (`mc_bj02/ema/step_1000.pt`) | 8层 KV + 显式动作 `x_1` (EMA) | **`0.9053` (#1)** | `0.7665` | `+0.6563` | `46.4%` (`13/28`) | — |
| `70k_baseline` (`judge_step2000.pt`) | 旧 70k 8层动作显式 MC | `0.7022` | `0.5922` | `+0.5207` | `17.9%` (`5/28`) | `11/20 (55.0%)` / `0.6650` *(Arm B)* |
| `jinjing_paper_4817` (`4817/train/full/judge.pt`) | 32层 VLM Hidden (`256/GELU` 2-Fold TD，**无动作输入**) | `0.6128` | `0.5688` | `+0.2202` | `7.1%` (`2/28`) | `8/20 (40.0%)` / `0.5600` |
| `jinjing_mc_ep1` (`jinjing_mc2e/epoch_01_ema.pt`) | 32层 VLM Hidden (`1024/SiLU`，**无动作输入**) | `0.6246` | `0.5586` | `+0.1394` | `14.3%` (`4/28`) | — |

> [!IMPORTANT]
> **核心机理**：32 层 JiL / Paper 模型仅读取 VLM 文本与图像隐藏态 $V(s)$，**完全不看本次 Flow 采样出的 32 步候选动作序列 $x_1$**，因此无法区分同一观测下的好轨迹与坏轨迹（AUROC 仅 `~0.61`）；而 8 层动作显式 `MCJudge` 直接评估 $Q(s, x_1, \text{rem})$，`step_3000.pt` 在在线 `as_sent` 下仍保持 **`0.8817` 首帧区分度**。

### 3.3 置信度与执行度公式 v5（四大解耦机制）

1. **`as_sent` 提示偏移反演校准**（[`confidence_signals.py`](../auriga/runtime/policy/confidence_signals.py)）：
   $$p_{\text{cal}} = \sigma\!\left(\frac{\operatorname{logit}(q_{\text{raw}}) + b}{T}\right), \quad T = 3.171,\; b = -1.7285$$
   精确抵消在线发送 `L3+L2+L1` 相对离线 `L2-only` 产生的 `+1.7285` 乐观偏移。
2. **双挡位闭环变速箱定律（`min_prob = 0.28`, `soft_warn = 0.48`）**：
   - **`p_cal < 0.28`（`q_raw < 0.220`）→ 0 步秒拒**：1 帧不走直接交回 System-2 用 `robot_action` 精确执行；
   - **`0.28 <= p_cal < 0.48`（`q_raw ∈ [0.220, 0.814)`）→ `14` 步闭环精控挡**：贴合 `118_100000` 原生 `16` 步闭环训练频率，在接触/布料折叠落点（如 `fold_clothes` 双臂折衣摆）时提前重观测，防止 `24` 步开环漂移（消融实测将 `soft_warn` 降至 `0.35` 会导致 `fold_clothes` 从 `1.00` 跌至 `0.20`）；
   - **`p_cal >= 0.48`（`q_raw >= 0.814`）→ `24` 步自由空间巡航挡 + `1.5×` 校准自适应步数续期**（`atom_adaptive_budget_use_calibrated = true`，健康执行时自动从 `144` 步扩至 `216` 步）。
3. **模型专属 `S3b` 运动学-置信度融合风险先验解耦**（`atom_mc_hazard_logit_mean = -1.241, std = 8.4904, drop_mean = 0.0969, drop_std = 0.1583`）：消除旧版硬编码 `70k` 先验（`+0.9817`）对 `100k` 评分器的虚假高危膨胀。
4. **交接减速刹车与紧急接管解耦**（[`trajectory_fusion.py`](../auriga/runtime/policy/trajectory_fusion.py)）：正常完成（`motions_done` / `monitor_done` / `max_policy_steps`）时执行 4 步平滑减速尾块抑制惯性过冲；当 VLM 判定偏航（`monitor_takeover`）时通过 `fusion_brake_on_takeover = false` **立即急停，严禁沿错误方向再滑行 4 步**。

---

## 4. 效果提升归因全景（从早期低效高耗到 `v5` 冠军）

| 归因类别 | 定位到的核心缺陷 / 提出的新机制 | 对应代码模块 | 量化收益 |
|---|---|---|---|
| **① Harness 自身历史缺陷修复** | 上下文图像滑窗反复滑移击穿 KV 缓存；工具目录冗余；缺少锚点保缓存裁剪 | `model_proxy.py` (`anchor_preserving`), `lean_v2`, `layered_v1` | KV Cache 命中率升至 **`80%~85%`**，单局计费 Token 直降 `-30%~-40%` |
| **② Action Model 适配缺陷修复** | `sim_step` 物理 tick（10x）与控制步单位错位导致 `Recent` 记忆全空；模 4 假重编号抹掉长时记忆 `[M_j]`；手工动作后陈旧关键帧卡死后续 VLA；单臂运动时闲置臂漂移松爪 | `xpolicylab_ws_client.py` (`explicit_recent_v1`), `ee_chunk_motion.py` (`atom_lock_passive_arm`), `atom_invalidate_memory_on_manual_action` | 解决中途调用卡死与闲置臂掉物，多段任务连贯率显著恢复 |
| **③ Harness + VLA + Confidence 联合创新 (`v3 → v5`)** | 1) `mc_bj01/step_3000` 同前向动作显式评分 + `as_sent` 校准双挡位 `24/14` 门控<br>2) PR #14 交接平滑刹车（紧急接管禁刹）+ PR #17 `2cm/5cm` Grasp-Snap 抓取点吸附<br>3) `subtask_queue` 多子任务队列 + Chunk-0 反事实双臂仲裁 + 抓空 `+3.5cm` 微恢复<br>4) 受限回合触顶零 Token `Pure-VLA L3` 自动兜底 (`atom_finalize_vla_fallback`) | `confidence_signals.py`, `delegation.py`, `trajectory_fusion.py`, `pareto_finalizer.py`, `jil_judge.py` | `10×5` 成功率冲上 **`52.0%`（全场第1）**、计费省 **`-51.7%`**；低预算段 `14` 轮以 **`1/10` 计费** 拿下 **`34.0% / 0.496`**，彻底消灭低轮次倒挂 |

---

## 5. 系统帕累托前沿与 5 个标准工作点

### 5.1 精度–Token 消耗 & 精度–执行速度 帕累托图（`Wave-1 10×5`，`850` 局实测）

![精度 vs Token 消耗帕累托前沿](figures/pareto_accuracy_vs_tokens.png)

![精度 vs 执行速度帕累托前沿](figures/pareto_accuracy_vs_speed.png)

### 5.2 帕累托曲线上的 5 个最优顶点配置与选型表（每点 `50/50` 局完整验证）

| 帕累托顶点 | 预设配置文件 | 核心工作机制 | 成功率 (`50`局) | 连续均分 | **实际计费 Token** (较纯 Harness) | 总上下文 Token | **实测单局耗时** (提速比) | 适用场景建议 |
|---|---|---|---:|---:|---:|---:|---:|---|
| **顶点 #1 · `P5`**<br>零 Token 纯 VLA | [`configs/exp-pareto-p5-pure-vla.json`](../configs/exp-pareto-p5-pure-vla.json) | `PureVlaSession` 直接驱动 Atom `L3` 闭环，`0` LLM / `0` 监督调用 | **`22.0%`** (`11/50`) | **`0.4000`** | **`0.0k` (`-100.0%`)** | `0.000M` (`-100%`) | **`452s` (`4.68×`)** | 离线纯模型能力摸底、零 API 成本边缘端部署 |
| **顶点 #2 · `V5_P3`**<br>十分之一计费桥接点 | [`configs/exp-pareto-p3-macro-v5-14turn-fallback.json`](../configs/exp-pareto-p3-macro-v5-14turn-fallback.json) | `14` 轮 `medium` `L3/L2` + PR#14 刹车 + **触顶零 Token `Pure-VLA L3` 自动收尾**（累计兜底 `16,570` 步） | **`34.0%`** (`17/50`) | **`0.4960`** | **`102.8k` (`-90.0%`)** | `0.415M` (`-90.9%`) | **`643s` (`3.29×`)** | 极低 API 预算大批量评测/数据采集（1/10 成本保留近 90% 纯 Harness 分数） |
| **顶点 #3 · `P2_macro`**<br>`5.5×` 压缩高性价比拐点 | [`configs/exp-pareto-p2-macro-26turn.json`](../configs/exp-pareto-p2-macro-26turn.json) | `26` 轮 `medium` 原生 `16` 步 `L3/L2` Macro + 完整 10 帧长时记忆 | **`36.0%`** (`18/50`) | **`0.5500`** | **`252.6k` (`-75.3%`)** | `0.823M` (`-81.9%`) | **`658s` (`3.21×`)** | 日常回归迭代甜点（不到 1/4 计费、3.2 倍速度逼近纯 Harness 97.5% 均分） |
| **顶点 #4 · `P1_macro`**<br>半 Token 甜点 | [`configs/exp-pareto-p1-macro-full.json`](../configs/exp-pareto-p1-macro-full.json) | 不限轮 `high` 原生 `16` 步 `L3/L2` Macro + 完整 10 帧长时记忆 | **`44.0%`** (`22/50`) | **`0.6350`** | **`404.7k` (`-60.5%`)** | `2.424M` (`-46.6%`) | **`1118s` (`1.89×`)** | 无需评分器服务时的高性价比主力档（精度/成本/速度全面超越纯 Harness） |
| **★ 顶点 #5 · `V5_P1`**<br>**最高精度冠军配置** | [`configs/atom-synergy-v5-mc3000.json`](../configs/atom-synergy-v5-mc3000.json) | **`Synergy v5` 全栈 + `mc_bj01/step_3000.pt` 双挡 `24/14` + PR#14 刹车 + PR#17 `2cm/5cm` Grasp-Snap + 队列/双臂仲裁** | **`52.0%` (`26/50` · #1)** | **`0.6450`** | **`494.9k` (`-51.7%`)** | **`3.456M` (`-23.8%`)** | **`1488s` (`1.42×`)** | **正式榜单冲刺与最高成功率生产模式（通过率高出纯 Harness `+10%`，成本砍半）** |
| *基线对照：`P0` 纯 Harness* | [`configs/exp-pure-harness.json`](../configs/exp-pure-harness.json) | 纯 `gpt-6.2-sol` 几何编程运动规划（无 VLA） | *`42.0%` (`21/50`)* | *`0.5640`* | *`1023.8k` (`0.0%`)* | *`4.537M` (`0.0%`)* | *`2115s` (`1.00×`)* | *被 `P1_macro` 与 `★ V5_P1` 在精度、成本、速度三维全面严格支配* |

---

## 6. 全系统一键启动与复现手册

### Step 1：启动 `StellarVLA-Atom + mc_bj01/step_3000.pt` 联合推理服务池（建议 3 副本打满 8 卡）

在 `StellarVLA-Atom`（分支 `feat/atom-v2-unified-mc`）环境下启动 WebSocket 策略与置信度服务（单副本显存约 `14.5 GiB`）：

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONUNBUFFERED=1 \
WALLX_POSE_FP64=1 \
ATOM_TORCH_THREADS=4 \
PYTHONPATH=/path/to/StellarVLA-Atom/services:/path/to/StellarVLA-Atom \
JUDGE_FILE=/oss/myx/MODELS/confidence/mc_bj01_sol62_atom100k_3400_20261218_r1/checkpoints/step_3000.pt \
EXPERT_FILE=/oss/myx/MODELS/confidence/mc_bj01_sol62_atom100k_3400_20261218_r1/frozen_expert.pt \
JUDGE_POLICY_ID=atom-118_100000-norefiner-sol62-seed0-replan16-l2only \
/home/lose4578/miniforge3/envs/atom/bin/python /path/to/StellarVLA-Atom/atom_serve_v2_mc.py \
  --ready-file /tmp/ready_19658.json \
  --checkpoint-path /oss/jinjing/ckpt/20261113_atoms_base_gpt_61_sol_relabeled_50k-continue100k/118_100000 \
  --norm-key ex_normal \
  --refiner off \
  --replan-steps 16 \
  --action-chunk-length 32 \
  --num-inference-timesteps 10 \
  --image-resize training \
  --ws-ping-interval-s none \
  --ws-ping-timeout-s none \
  --ws-compression deflate \
  --host 127.0.0.1 \
  --port 19658
```

*(高并发评测可在不同 GPU 上同时起 `:19658, :19659, :19660` 三个副本，并在 Auriga 配置中填入 `wall_oss.server_url` + `wall_oss.server_urls` 自动轮询负载均衡；单张 46G 纯容器卡按 `9000 MiB + 1000 MiB headroom = 10G/局` 可稳定跑满 `5` 路容器。)*

### Step 2：确认 3D 感知服务就绪（`SAM 3.1 :8333` + `VGGT :8336`）

详见 [`services/vggt_height/README.md`](../services/vggt_height/README.md)，确保 `http://127.0.0.1:8333` 与 `http://127.0.0.1:8336` 在线。

### Step 3：在 `Auriga` 中一键选择任意帕累托顶点运行

只需将 `--config` 指向第 5.2 节表中的任一预设 JSON（例如最高精度冠军 [`configs/atom-synergy-v5-mc3000.json`](../configs/atom-synergy-v5-mc3000.json) 或十分之一计费档 [`configs/exp-pareto-p3-macro-v5-14turn-fallback.json`](../configs/exp-pareto-p3-macro-v5-14turn-fallback.json)），并注入本机 `wall_oss.server_url`、`backend.root` 与 `model.codex_home` 即可运行单局或通过 `auriga.apps.evaluation.queue` 批量评测。

---

## 7. 跨仓核心代码模块地图

| 仓库与路径 | 核心职责 |
|---|---|
| `Auriga/auriga/core/config.py` | `WallOssConfig` 全量解耦开关（Formula v5 先验、校准自适应预算、紧急接管禁刹、`atom_finalize_vla_fallback` 等，默认值 100% 保持历史快照兼容） |
| `Auriga/auriga/runtime/policy/confidence_signals.py` | Platt/温度偏移反演校准、模型专属 `S3b` 7 维运动学+置信度风险融合、双挡位动态 `replan_steps` 选择、自适应绿波跳检 |
| `Auriga/auriga/runtime/policy/delegation.py` | `Synergy v5` 闭环主引擎：`subtask_queue`、Chunk-0 被动臂冲突反事实仲裁、抓空微恢复、`_has_current_l2` 兼容、`run_zero_llm_l3_fallback` |
| `Auriga/auriga/runtime/policy/trajectory_fusion.py` | PR #14 4 步减速刹车尾块（`brake_applies` 紧急接管禁刹）与 PR #17 `2cm/5cm` Grasp-Snap 抓取点平移吸附 |
| `Auriga/auriga/runtime/pareto_finalizer.py` | 帕累托回合上限收尾器：支持触顶后零 Token 切入 `Pure-VLA L3` 闭环推进至 `native_episode.ended` |
| `Auriga/auriga/cortex/session/pure_vla.py` | `P5` 零 LLM Token 纯 VLA 闭环会话驱动器 |
| `Auriga/services/atom_confidence/jil_judge.py` | 统一评分器推理适配器：自动识别并严格校验 8 层 `MCJudge`、32 层 `atom-jil-v1` (`1024/SiLU`) 与论文版 `atom-jil-paper-gelu-v1` (`256/GELU`) |
| `StellarVLA-Atom/atom_serve_v2_mc.py` & `wall_x/serving/robodojo/server.py` | 策略 + 置信度同进程 WebSocket 服务端：`load_atom_mc_from_env`、`infer_with_judge` 同次 Flow 前向 KV 捕获与 `ode_vel_cv` 透传 |

### 延伸专项报告索引
- 置信度选型与 850 局 `10×5` 帕累托实验详表：[`docs/atom_synergy_v5_judge_and_pareto_report.md`](atom_synergy_v5_judge_and_pareto_report.md)
- `Full 42×5` (`1,050` 局) 与 `v4 / v4.1` 机制报告：[`docs/atom_synergy_v4_pareto_report.md`](atom_synergy_v4_pareto_report.md)
- `v3` (`840` 局) 历史 Bug 溯源与闭爪偏置诊断：[`docs/atom_synergy_v3_report.md`](atom_synergy_v3_report.md)
- 下一代 Action Model & Online-MCJudge 训练交接指南：[`docs/development/ATOM_TRAINING_HANDOFF_V3.zh-CN.md`](development/ATOM_TRAINING_HANDOFF_V3.zh-CN.md)
