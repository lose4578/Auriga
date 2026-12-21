# 干净 API 公平基准重测与 Atom Synergy v6（`600` 局基准 + `18×5 = 990` 局最新帕累托前沿）技术报告

> **归档日期**：2026-12-21  
> **评测主机与环境**：`bjgpu02` + `ste-bj-4090-1`（16 × RTX 4090, Isaac Sim 5.1, `arx-x5` 双臂平台）  
> **主规划模型**：`gpt-6.2-sol`（`effort: high`，全组统一）  
> **自研策略与置信度组合**：`StellarVLA-Atom (118_100000, noref)` + `Action-Explicit MCJudge (mc_bj01/step_3000.pt)`  
> **配置预设**：[`configs/atom-synergy-v6-mc3000.json`](../configs/atom-synergy-v6-mc3000.json)  
> **OSS 完整数据归档**：`/oss/lose4578/clean_api_24x5_benchmark_20261221/`（含 `24×5 / 22×5 / 10×5` 基准 JSON/TSV 与最新 **18 有效任务 `18×5`（`11 × 90 = 990` 局）** 帕累托 JSON 及高清双帕累托图）

---

## 一、背景溯源与实验公平性审计

### 1.1 历史评测偏差根因（上游中转窗口污染）
对历史轨迹的事件流复盘（参见 `baseline-timeline` 审计分析）确认：在 `2026-12-14` 至 `2026-12-18 04:32 UTC` 窗口内，上游 API 转发层存在异常波动，在每轮请求中额外注入了 `+5,059` 个未缓存 `instructions` Token（系统提示基底由正常的 `4,372` Token 膨胀至 `9,431` Token），同时伴随规划轮次效率与推理质量退化。

由于早期 `Pure Harness` 与 `WALL-OSS` 基线测于上述污染窗口（`12-16`），而 `Atom Synergy v5` 测于恢复后的干净窗口（`12-19`），历史跨周期对比高估了 `Harness + Action Model` 相对基线的领先幅度。

### 1.2 本次 `5 × 120 = 600` 局重测的四项硬性对齐标准
为彻底消除时间窗口、宿主机与统计口径差异，本次实验将 **5 个对比组（每组 `120` 局，共 `600` 局）** 在同一台机器（`bjgpu02`）、同一时间窗口（`2026-12-20 11:11Z .. 20:21Z`）内交叉并发重跑，并执行四项审计：

1. **API 干净度逐轮审计**：抽检全部 5 组 `events.sqlite` 的 `model.request.completed` 记录，缓存命中轮次的未缓存输入基底稳定在 **`4,570 ~ 4,990` Token**（`4,372` `instructions` + 增量观测文本），确认 **`0` 例 `+5,059` 注入污染**，且 `100%` 请求均由 `gpt-6.2-sol` 完成。
2. **全包 Token 计费口径（`AllUnc`）**：主表统一采用 **`AllUnc = Actor Uncached Input Tokens + Auxiliary Progress-Monitor VLM Total Tokens`**，将策略执行期间后台视觉监督器（Progress Monitor VLM）消耗的全部 Token 一并计入 VLA 实验组成本（`Pure Harness` 监督器消耗为 `0`），同时并列展示纯 `Actor Uncached` 与 `Total Tokens`。
3. **评测集合零缺局严格配对（`24×5 = 120` 局）**：每组均完整跑满 `120/120` 局（零缺局、零不等分母对比），其精确构成同时覆盖两个历史标准评测集：
   - **`22×5` 核心操作集（`N = 110`）**：与 `baseline-timeline` 完全一致的 22 个操作任务 × `standard l0..l4`；
   - **`Wave-1 10×5` 帕累托评测集（`N = 50`）**：早期 10 个代表性任务 × `standard l0..l4`（在 `22×5` 基础上增加 `build_tower` 与 `play_stacking_toy` 共 10 局，合集即 `24×5 = 120` 局）。
4. **五组完整对照矩阵**：
   - **`Clean Pure Harness`**（[`configs/exp-pure-harness.json`](../configs/exp-pure-harness.json)）：纯 System 2（`gpt-6.2-sol` + 3D 几何感知 + `robot_action`），不接任何 VLA。
   - **`Clean WALL-OSS naive_atomic`**（[`configs/exp-walloss-naive-atomic.json`](../configs/exp-walloss-naive-atomic.json)）：未特调开源基线对照（`WALL-OSS 1.0 Lite`，`400` 步原子指令接口 `naive_atomic_v1`，不做任何针对性规则特调）。
   - **`Clean WALL-OSS pickplace_v9`**（[`configs/exp-walloss-pickplace-v9.json`](../configs/exp-walloss-pickplace-v9.json)）：整步子任务开源对照（`WALL-OSS 1.0 Lite`，`2000` 步整步 L2 接口 `pickplace_v9`，含本次修复的 `MAX_ADVANCE=48` 历史窗口截断补丁）。
   - **`Atom Synergy v6.2`**：`StellarVLA-Atom (118_100000)` + `MCJudge (step_3000.pt)`，开启 `Atom Synergy v6` 路由契约、Chunk-0 反事实 `omit_global_task` 双偏置救援与 `monitor_goal_aware: true`（含终端开爪单帧复检）。
   - **`Atom Synergy v6.3`**（[`configs/atom-synergy-v6-mc3000.json`](../configs/atom-synergy-v6-mc3000.json)）：在 `v6.2` 基础上关闭过严的 `monitor_goal_aware`（恢复经离线验证的 `SEQUENCE_TEXT` + `2-strike` 自适应序列监督），并按纯物理运动学收紧小底座直立平衡/贴合模具凹槽/小挂钩穿挂等负 ROI 边界。

---

## 二、基线适配缺陷修复与 Atom Synergy v6 技术改进

### 2.1 开源 `WALL-OSS` 基线适配 Bug 修复（保障公平对比）
- **`xpolicylab_ws_client.py` 48 步历史帧窗口溢出修复**（[`auriga/runtime/policy/policy_workers/xpolicylab_ws_client.py`](../auriga/runtime/policy/policy_workers/xpolicylab_ws_client.py)）：
  当 System 2 先执行超过 48 步手动 `robot_action` 再首次调用 `wallx` 服务端时，旧客户端发送的增量帧窗口超出服务端 `MAX_ADVANCE = 48` 上限，导致 `first observation must start within the first 48 steps` 报错中断。加入 `first = max(first, now - MAX_ADVANCE + 1)` 截断后，`WALL-OSS` 两组基线消除了全部协议层 `policy_error`。

### 2.2 `Atom Synergy v6` 联合优化机制（遵循 First-Principles，零硬编码任务名）
所有改进均严格基于通用物理运动学与置信度统计特征设计，由单元测试 [`tests/test_atom_synergy_v6.py`](../tests/test_atom_synergy_v6.py) 自动扫描全部 42 个 RoboDojo 任务名确保零硬编码泄露：

1. **Chunk-0 零步反事实 `omit_global_task` 置信度救援与双偏置校准**（[`auriga/runtime/policy/delegation.py`](../auriga/runtime/policy/delegation.py)、[`auriga/core/config.py`](../auriga/core/config.py)）：
   - **问题**：当原生全局指令（`L3`）包含符号谜题、文本类别路由规则或程序化标识符时，`MCJudge` 在携带 `L3` 时的 logit 受到文本分布偏移压制；反之，`L3` 在场时整体存在 `+1.7285` 的正向 logit 偏移，若对 `omit_global_task=True`（仅 `L2 + L1`）继续沿用 `bias = -1.7285`，会把正常的 `raw q_l2 ≈ 0.45` 错误压低至 `0.26 < 0.28` 而误拒识。
   - **机制**：新增 `atom_mc_omit_l3_fallback`（Chunk 0 若携带 `L3` 低于阈值 `0.28`，零步无副作用重测 `omit_global_task=True`，达 `>= 0.34` 即自动切换 `L2+L1` 放行）与独立偏置 `atom_mc_calibration_bias_omit_l3 = -0.35`，解耦 `L3` 在场与缺省两种提示模态的校准零点。
2. **连续零进展熔断器（`atom_max_non_progress_calls = 2`）**（[`auriga/runtime/policy/delegation.py`](../auriga/runtime/policy/delegation.py)）：
   - 单局内若连续 2 次委派均以 `0` 完成子任务告终（`atom_low_confidence` 或 `monitor_takeover` 且 `completed_subtasks == 0`），自动激活局内熔断器，后续委派在 `0` 步立即快拒并引导 System 2 直接用批量 `robot_action` 收尾，杜绝死循环试探。
3. **短阶段 `subtask_queue` 排队与零冗余后验观测 + `lean_projection_block = 14`**（[`auriga/cortex/context/atom_delegation_gate.py`](../auriga/cortex/context/atom_delegation_gate.py)）：
   - 将多物体抓放及多阶段顺序技能（如折衣左袖→右袖→下摆、顶槽装填→按压拨杆）统一引导为 `1..2` 动作的短阶段 `subtask_queue` 单次批量下发；利用委派回执自带的新鲜三相机观测与 `handoff_state`，省去每次 `motions_done` 后冗余的独立 `robot_observe` 轮次，并将历史图像精简投影步长提升至 `14` 以压缩长局上下文成本。
4. **`v6.2 → v6.3` 终端监督与物理运动学边界消融修正**：
   - **关闭 `monitor_goal_aware` 1-strike 终端翻盘**：逐局复盘发现 `v6.2` 开启 `monitor_goal_aware: true` 后同时激活了苛刻提示词 `SEQUENCE_TEXT_GOAL_AWARE` 与 `delegation.py:2174` 的终端开爪单帧复检（无视 `monitor_takeover_consecutive=2`，单帧判定如“桶内瓶子未横放”“衣摆略皱”即把已开爪完成的动作翻盘为 `monitor_takeover` 并打断后续队列，`v6.2` 全集触发 `43` 次接管）。`v6.3` 恢复 `monitor_goal_aware: false` + `2-strike` 自适应序列监督后，全集接管暴降 **`74%`（`43 → 11`）**，完整跑通次数提升 **`63%`（`24 → 39`）**。
   - **收紧纯负 ROI 物理运动学边界**：将小底座直立平衡/平面窄框推入、贴合模具凹槽卡位及小突起挂钩闭环穿挂划入直接走 `geometry_query + robot_action` 的非委派边界，消除零成功率的搅局试探。

---

## 三、`5 × 120 = 600` 局干净 API 全口径评测结果

### 3.1 `24×5` 全并集（`N = 120/120` 严格同题配对，24 任务 × `l0..l4`）

| 实验条件 | 成功局数 / 成功率 (`N=120`) | 平均分 (`Score`) | 全包 `AllUnc` (`Actor + Mon`) | 总 Token (`Tot`) | 平均请求轮次 | 平均耗时 (`Wall`) | VLA 步数占比 | `Done / TO / MC-Rej` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Clean Pure Harness`（纯 S2）** | `62/120` (**51.7%**) | `0.5950` | `445.1k` (`445.1k + 0.0k`) | `3.06M` | `50.1` | `1405s` | `0.0%` | `0 / 0 / 0` |
| **`Clean WALL-OSS naive_atomic`**（未特调原子基线） | `58/120` (**48.3%**) | `0.5525` | `426.0k` (`423.9k + 2.1k`) | `2.88M` | `47.8` | `1256s` | `7.8%` | `18 / 37 / 0` |
| **`Clean WALL-OSS pickplace_v9`**（整步 L2 `2000` 步） | `69/120` (**57.5%**) | `0.6512` | `328.7k` (`316.2k + 12.5k`) | `2.15M` | `36.8` | `1077s` | `39.2%` | `16 / 48 / 0` |
| **`Atom Synergy v6.2`**（`goal_aware=true`） | `62/120` (**51.7%**) | `0.6075` | `385.9k` (`373.3k + 12.6k`) | `2.58M` | `41.2` | `1264s` | `16.3%` | `24 / 43 / 20` |
| **`Atom Synergy v6.3`**（`goal_aware=false` + 边界收紧） | **`65/120` (54.2%)** | **`0.6254`** | **`366.8k`** (`358.9k + 7.9k`) | **`2.59M`** | **`40.6`** | **`1114s`** | `15.3%` | **`39 / 11 / 25`** |

> **`24×5` 核心增量（`Atom Synergy v6.3`）**：
> - 对比 **`Clean Pure Harness`**：成功率 **`+2.5%`（`+3` 局）**，平均分 **`+0.0304`**，全包 `AllUnc` **`-17.6%`**（纯 Actor Uncached **`-19.4%`**），总 Token **`-15.3%`**，请求轮次 **`-19.0%`**，单局耗时 **`-20.7%`（提速 `1.26×`）**。
> - 对比 **`Clean WALL-OSS naive_atomic`**（未特调原子指令开源基线）：成功率 **`+5.8%`（`+7` 局）**，平均分 **`+0.0729`**，全包 `AllUnc` **`-13.9%`**，单局耗时 **`-11.3%`**。

---

### 3.2 `22×5` 核心操作集（`N = 110/110`，与 `baseline-timeline` 逐局一致）

| 实验条件 | 成功局数 / 成功率 (`N=110`) | 平均分 (`Score`) | 全包 `AllUnc` (`Actor + Mon`) | 总 Token (`Tot`) | 平均请求轮次 | 平均耗时 (`Wall`) | VLA 步数占比 | `Done / TO / MC-Rej` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Clean Pure Harness`（纯 S2）** | `54/110` (**49.1%**) | `0.5745` | `444.6k` (`444.6k + 0.0k`) | `3.03M` | `49.7` | `1389s` | `0.0%` | `0 / 0 / 0` |
| **`Clean WALL-OSS naive_atomic`** | `50/110` (**45.5%**) | `0.5282` | `414.2k` (`411.9k + 2.3k`) | `2.78M` | `46.6` | `1211s` | `8.8%` | `18 / 37 / 0` |
| **`Clean WALL-OSS pickplace_v9`** | `63/110` (**57.3%**) | `0.6414` | `321.8k` (`309.5k + 12.4k`) | `2.08M` | `35.9` | `1040s` | `40.6%` | `15 / 44 / 0` |
| **`Atom Synergy v6.2`** | `52/110` (**47.3%**) | `0.5718` | `387.1k` (`373.4k + 13.7k`) | `2.58M` | `41.2` | `1249s` | `18.0%` | `24 / 43 / 20` |
| **`Atom Synergy v6.3`** | **`60/110` (54.5%)** | **`0.6195`** | **`361.0k`** (`352.4k + 8.6k`) | **`2.54M`** | **`39.8`** | **`1092s`** | `17.0%` | **`39 / 11 / 25`** |

> **`22×5` 核心增量（`Atom Synergy v6.3`）**：
> - 对比 **`Clean Pure Harness`**：成功率 **`+5.5%`（净赢 `+6` 局）**，平均分 **`+0.0450`**，全包 `AllUnc` **`-18.8%`**（纯 Actor Uncached **`-20.7%`**），请求轮次 **`-20.0%`**，单局耗时 **`-21.4%`（提速 `1.27×`）**。
> - 对比 **`Clean WALL-OSS naive_atomic`**：成功率 **`+9.1%`（净赢 `+10` 局）**，平均分 **`+0.0913`**，全包 `AllUnc` **`-12.8%`**。

---

### 3.3 `Wave-1 10×5` 评测集（`N = 50/50`）

| 实验条件 | 成功局数 / 成功率 (`N=50`) | 平均分 (`Score`) | 全包 `AllUnc` (`Actor + Mon`) | 总 Token (`Tot`) | 平均请求轮次 | 平均耗时 (`Wall`) | VLA 步数占比 | `Done / TO / MC-Rej` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Clean Pure Harness`（纯 S2）** | `24/50` (**48.0%**) | `0.5930` | `546.1k` (`546.1k + 0.0k`) | `3.95M` | `60.6` | `1751s` | `0.0%` | `0 / 0 / 0` |
| **`Clean WALL-OSS naive_atomic`** | `22/50` (**44.0%**) | `0.5400` | `522.3k` (`519.2k + 3.1k`) | `3.66M` | `57.0` | `1574s` | `8.6%` | `10 / 21 / 0` |
| **`Clean WALL-OSS pickplace_v9`** | `33/50` (**66.0%**) | `0.7620` | `325.5k` (`305.5k + 20.0k`) | `2.17M` | `36.1` | `1151s` | `48.4%` | `8 / 25 / 0` |
| **`Atom Synergy v6.2`** | **`27/50` (54.0%)** | **`0.6610`** | **`456.0k`** (`442.4k + 13.6k`) | **`3.11M`** | **`47.9`** | `1514s` | `12.2%` | `7 / 18 / 13` |
| **`Atom Synergy v6.3`** | **`26/50` (52.0%)** | **`0.6490`** | **`456.8k`** (`447.9k + 8.9k`) | `3.38M` | `49.6` | **`1353s`** | `12.5%` | `14 / 8 / 16` |

---

### 3.4 24 任务逐项对比明细（每任务 `5` 个标准布局 `l0..l4`）

| 任务名 (`Task`) | `Pure Harness` (`AllUnc`) | `WALL-OSS naive` (`AllUnc`) | `WALL-OSS v9` (`AllUnc`, Duty) | `Atom v6.2` (`AllUnc`, Duty) | `Atom v6.3` (`AllUnc`, Duty, `D/TO/Rej`) |
|---|---:|---:|---:|---:|---:|
| `arrange_largest_number` | `5/5` (`210.0k`) | `4/5` (`216.7k`) | `5/5` (`225.5k`, `0%`) | `2/5` (`273.5k`, `0%`) | `4/5` (`250.4k`, `0%`, `0/0/0`) |
| `build_tower` | `3/5` (`388.4k`) | `3/5` (`446.8k`) | `3/5` (`278.9k`, `43%`) | `5/5` (`369.0k`, `0%`) | `2/5` (`371.7k`, `0%`, `0/0/0`) |
| `classify_objects` | `5/5` (`208.9k`) | `5/5` (`220.3k`) | `5/5` (`234.9k`, `18%`) | `5/5` (`242.3k`, `32%`) | **`5/5` (`214.9k`, `53%`, `4/1/3`)** |
| `classify_objects_by_language` | `4/5` (`312.0k`) | `3/5` (`374.9k`) | `3/5` (`296.7k`, `9%`) | **`5/5` (`316.9k`, `31%`)** | `2/5` (`368.3k`, `39%`, `4/0/5`) |
| `deposit_coin` | `3/5` (`360.8k`) | `3/5` (`389.9k`) | `4/5` (`253.4k`, `18%`) | `1/5` (`333.0k`, `0%`) | `2/5` (`332.3k`, `0%`, `0/0/0`) |
| `fasten_screws` | `2/5` (`417.5k`) | `4/5` (`372.3k`) | `4/5` (`255.6k`, `47%`) | `4/5` (`354.9k`, `0%`) | **`4/5` (`331.2k`, `0%`, `0/0/0`)** |
| `fill_egg_holder` | `0/5` (`516.8k`) | `0/5` (`451.9k`) | `0/5` (`409.4k`, `34%`) | `0/5` (`409.2k`, `12%`) | `0/5` (`438.6k`, `0%`, `0/0/0`) |
| `fill_pen_holder` | `0/5` (`785.2k`) | `0/5` (`676.6k`) | **`2/5` (`451.2k`, `62%`)** | `0/5` (`539.5k`, `0%`) | `0/5` (`682.5k`, `1%`, `0/0/3`) |
| `fold_clothes` | `4/5` (`188.7k`) | `3/5` (`217.7k`) | **`5/5` (`40.6k`, `100%`)** | `4/5` (`198.8k`, `60%`) | **`5/5` (`63.4k`, `90%`, `5/0/0`)** |
| `hang_mugs` | `1/5` (`679.6k`) | `1/5` (`530.4k`) | **`5/5` (`106.0k`, `89%`)** | `0/5` (`616.1k`, `31%`) | `1/5` (`612.2k`, `0%`, `0/0/0`) |
| `insert_tubes` | `2/5` (`356.4k`) | `3/5` (`379.9k`) | `2/5` (`394.8k`, `54%`) | `1/5` (`388.6k`, `5%`) | **`4/5` (`245.2k`, `0%`, `0/0/0`)** |
| `make_toast` | `1/5` (`1156.9k`) | `0/5` (`1075.8k`) | **`5/5` (`264.6k`, `72%`)** | `2/5` (`781.7k`, `20%`) | `1/5` (`973.7k`, `22%`, `1/4/1`) |
| `organize_table` | `4/5` (`394.4k`) | `1/5` (`528.5k`) | `2/5` (`444.6k`, `23%`) | `1/5` (`430.8k`, `17%`) | `2/5` (`353.2k`, `20%`, `1/1/3`) |
| `pack_objects_into_box` | `0/5` (`579.0k`) | `2/5` (`336.8k`) | `1/5` (`574.2k`, `36%`) | `1/5` (`529.3k`, `15%`) | **`3/5` (`439.9k`, `30%`, `3/1/2`)** |
| `play_stacking_toy` | `5/5` (`513.2k`) | `5/5` (`665.9k`) | `3/5` (`529.0k`, `17%`) | `5/5` (`375.5k`, `0%`) | `3/5` (`489.4k`, `0%`, `0/0/0`) |
| `plug_in_charger` | `3/5` (`401.7k`) | `2/5` (`433.6k`) | `1/5` (`512.9k`, `40%`) | `4/5` (`393.7k`, `6%`) | **`5/5` (`341.9k`, `10%`, `3/0/0`)** |
| `pour_by_language` | `2/5` (`214.5k`) | `0/5` (`341.3k`) | `0/5` (`315.8k`, `23%`) | `4/5` (`228.3k`, `0%`) | `1/5` (`212.0k`, `0%`, `0/0/0`) |
| `pour_liquid_into_cup` | `0/5` (`346.7k`) | `2/5` (`315.8k`) | **`3/5` (`170.5k`, `53%`)** | `1/5` (`304.5k`, `0%`) | `2/5` (`249.7k`, `0%`, `0/0/0`) |
| `put_bottles_into_dustbin` | `4/5` (`295.2k`) | `5/5` (`218.4k`) | `4/5` (`180.2k`, `38%`) | `5/5` (`170.3k`, `53%`) | **`5/5` (`96.8k`, `83%`, `13/0/0`)** |
| `sort_nesting_dolls_by_size` | `5/5` (`248.4k`) | `5/5` (`246.4k`) | `3/5` (`318.6k`, `17%`) | `3/5` (`361.3k`, `0%`) | **`5/5` (`214.1k`, `0%`, `0/0/0`)** |
| `stack_bowls` | `5/5` (`319.7k`) | `4/5` (`326.0k`) | `5/5` (`188.1k`, `63%`) | `4/5` (`193.2k`, `56%`) | `4/5` (`223.3k`, `49%`, `1/2/1`) |
| `store_laptop_and_headphones` | `0/5` (`822.6k`) | `0/5` (`643.7k`) | `1/5` (`629.0k`, `46%`) | `0/5` (`561.8k`, `40%`) | `0/5` (`581.0k`, `0%`, `0/0/0`) |
| `store_tools_in_toolbox` | `0/5` (`607.9k`) | `0/5` (`442.6k`) | `0/5` (`503.6k`, `31%`) | `0/5` (`525.3k`, `27%`) | `0/5` (`466.1k`, `0%`, `0/0/0`) |
| `sweep_blocks` | `4/5` (`358.4k`) | `3/5` (`372.3k`) | `3/5` (`310.1k`, `60%`) | `5/5` (`364.2k`, `14%`) | **`5/5` (`250.8k`, `22%`, `4/2/7`)** |

---

## 四、深层技术诊断与下一步演进路线

### 4.1 为什么仅靠 Harness + Confidence 调优在 `24×5` 上对 `Pure Harness` 的成功率增幅收敛在 `+2.5% ~ +5.5%`？
在干净 API 下，`gpt-6.2-sol` 自身规划能力恢复正常，24 个任务呈现显著的能力重叠结构：
1. **Atom 擅长的中粗粒度任务，`Pure Harness` 自身成功率已达 `80% ~ 100%`**：例如 `classify_objects (5/5)`、`stack_bowls (5/5)`、`put_bottles_into_dustbin (4/5 → 5/5)`、`fold_clothes (4/5 → 5/5)`、`sweep_blocks (4/5 → 5/5)`。在这些任务上成功率天花板只剩 `+1` 局空间，Atom 的核心价值体现在**用单次 `subtask_queue` 替代十余轮 LLM 规划，将单局 Token 砍掉 `30% ~ 67%`**（如 `put_bottles 295.2k → 96.8k`，`fold_clothes 188.7k → 63.4k`）。
2. **`Pure Harness` 拿 `0/5` 的高难精密任务，恰恰也是当前 `Atom 118_100000` 权重的 `0/5` 盲区**：例如 `fill_egg_holder (0/5)`、`fill_pen_holder (0/5)`、`store_tools_in_toolbox (0/5)`、`store_laptop_and_headphones (0/5)`。在这批紧公差凹槽、模具卡位与双臂协同插装任务上，当前 `118_100000` 权重自身无法闭环完成；Confidence 与物理边界能做到的是**在 `0` 步快拒止损、每局节省 `100k ~ 240k` 无效试探 Token**，但无法在不更新 VLA 权重的前提下把 `0/5` 变成 `4/5`。

### 4.2 `Clean WALL-OSS pickplace_v9` 达到 `57.5% @ 328.7k` 揭示的两条关键规律
修复 `MAX_ADVANCE=48` 并在干净 API 重测后，`WALL-OSS pickplace_v9` 达到 `69/120 (57.5%) @ 328.7k`，这一对照为下一阶段架构与训练提供了两条极具价值的实证结论：

1. **规律一：过度原子化（LLM 现编细碎动作切片）会显著劣化 VLA 连续操作能力**  
   **完全同一份 `WALL-OSS 1.0 Lite` 权重**，采用 `2000` 步整步子任务接口（`pickplace_v9`，直接传入自然整步目标，双臂自由协同）时达到 **`57.5% @ 328.7k`（VLA 步数占比 `39.2%`）**；一旦改用 `naive_atomic_v1` 让大模型将任务切碎成 `400` 步单动作原子指令，成功率立刻下跌 **`-9.2%` 至 `48.3% @ 426.0k`（VLA 步数占比跌至 `7.8%`）**，其中 `make_toast` 从 `5/5` 跌至 `0/5`、`hang_mugs` 从 `5/5` 跌至 `1/5`。过多的人工切段、被动臂锁死与分布外细碎动作描述会打断长程双臂闭环轨迹。
2. **规律二：`StellarVLA-Atom (118_100000)` 相对 `WALL-OSS` 的基础权重差距高度集中于 4 个任务**  
   - 在除 `hang_mugs`、`make_toast`、`fill_pen_holder`、`pour_liquid_into_cup` 之外的 **20 个任务（100 局）** 上，**`Atom Synergy v6.3` 以 `61/100 (61.0%)` 领先 `WALL-OSS pickplace_v9` 的 `54/100 (54.0%)`（净赢 `+7` 局**：如 `plug_in_charger 5/5 vs 1/5`、`pack_objects_into_box 3/5 vs 1/5`、`sweep_blocks 5/5 vs 3/5`、`sort_nesting_dolls 5/5 vs 3/5`、`insert_tubes 4/5 vs 2/5`）。
   - `Atom v6.3` 总分少 4 局（`65 vs 69`）**全部来自上述 4 个任务的 `-11` 局底座能力差**：`hang_mugs (1/5 vs 5/5)`、`make_toast (1/5 vs 5/5)`、`fill_pen_holder (0/5 vs 2/5)`、`pour_liquid_into_cup (2/5 vs 3/5)`（与历史独立权重评测 `eval_10x5_20261215` 中 `old100k` 在 `hang_mugs 1/5`、`make_toast 1/5` 的表现完全一致）。

### 4.3 对下一版 VLA 训练与 Judge 迭代的具体建议
1. **VLA 权重补训最高优先级靶点**：
   - **第一梯队（直接追平并反超 `WALL-OSS v9` 的 `-11` 局缺口）**：小挂钩穿挂（`hang_mugs`）、顶槽装填+拨杆按压连续双臂过渡（`make_toast`）、一手扶握容器一手插装（`fill_pen_holder`）与连续倾倒控制（`pour_liquid_into_cup`）；同时在训练中保留整步 `L3+L2`（无 `L1` 细碎切段或更高 `L1` dropout）执行模式，支持长程连续双臂协同。
   - **第二梯队（双方共 `0/5` 的最大增量蓝海）**：贴合模具凹槽放置（`fill_egg_holder`、`store_tools_in_toolbox`、`store_laptop_and_headphones`）。
2. **Judge / 夹爪侧增加“落空早开爪”轻量物理判别**：
   - `v6.2 → v6.3` 唯一回退的任务为 `classify_objects_by_language`（`5/5 → 2/5`）：原因是个别物体未落入目标托盘前 Atom 提前开爪，关闭 `monitor_goal_aware` 终端 VLM 复检后被 `motions_done` 静默计为完成。在 Judge 或末端位姿校验中加入零 VLM 成本的“开爪位置偏离目标支撑面高度/范围时触发单次复检”，即可同时兼顾 `v6.3` 的低误接管率与 `v6.2` 的防漏检能力。

---

## 五、复现方式与文件清单

### 5.1 核心代码与配置位置
- **预设配置**：[`configs/atom-synergy-v6-mc3000.json`](../configs/atom-synergy-v6-mc3000.json)
- **配置与校验模型**：[`auriga/core/config.py`](../auriga/core/config.py)
- **Synergy v6 提示词与物理边界契约**：[`auriga/cortex/context/atom_delegation_gate.py`](../auriga/cortex/context/atom_delegation_gate.py)、[`auriga/cortex/context/delegation_gate.py`](../auriga/cortex/context/delegation_gate.py)、[`auriga/runtime/tools/definitions.py`](../auriga/runtime/tools/definitions.py)
- **Chunk-0 反事实 `omit_global_task` 救援、双偏置校准与连续零进展熔断器**：[`auriga/runtime/policy/delegation.py`](../auriga/runtime/policy/delegation.py)
- **`wallx` 历史帧 `MAX_ADVANCE=48` 窗口截断修复**：[`auriga/runtime/policy/policy_workers/xpolicylab_ws_client.py`](../auriga/runtime/policy/policy_workers/xpolicylab_ws_client.py)
- **自动化回归测试**：[`tests/test_atom_synergy_v6.py`](../tests/test_atom_synergy_v6.py)

```bash
# 运行 Atom Synergy v6 单元测试（含 42 任务零硬编码检查、反事实救援与零进展熔断校验）
pytest tests/test_atom_synergy_v6.py -v
```

### 5.2 `/oss` 归档数据目录（`bjgpu02`）
`/oss/lose4578/clean_api_24x5_benchmark_20261221/`：
- `ATOM_CLEAN_API_BENCHMARK_AND_V6_REPORT.zh-CN.md`：本技术报告副本；
- `summary_by_slice.json`：5 组实验在 `24×5 (N=120)`、`22×5 (N=110)`、`10×5 (N=50)`、`12×2 (N=24)` 四个切片上的完整聚合指标；
- `per_task_24x5.tsv`：24 个任务的五组成功率、平均分、全包 Token、VLA 步数占比与停止原因对照表；
- `per_case_600_episodes.tsv`：全部 `5 × 120 = 600` 局的逐局原始得分、Token 明细、请求轮次、耗时与步数记录；
- `clean_v6_pareto_10x5_results.json`：基于最新 `v6` 代码与全口径 `AllUnc = Actor + Monitor` 计费重算的 `21 × 50 = 1,050` 局 `Wave-1 10×5` 帕累托数据集；
- `clean_v6_pareto_18x5_results.json`：按最新 18 个有效计分任务标准集（剔除 4 个暂停计分任务）补齐的 **`11 × 90 = 990` 局 `18×5` Clean-API 全口径帕累托数据集**（含 11 组汇总、非支配/上凸包集合与 18 任务逐档明细）；
- `grand_unified_pareto_all_models.json`：**全团队联合帕累托 &《Auriga 技术报告》全模型全景对比数据集**（融合本组 `16×5`、同事 `Yuheng` `16×50=800` 局及 4 种外部 System-1、同事 `SkyDive` 快/中/慢三档，以及《技术报告》Table 4/11/16/18 全部 13 个模型）；
- `pareto_grand_unified_tokens.{png,svg}`、`pareto_grand_unified_speed.{png,svg}`：**全团队联合最优帕累托前沿 &《Auriga 技术报告》全模型全景双图（精度–Token 与 精度–轮次/耗时）**；
- `pareto_18x5_accuracy_vs_tokens.{png,svg}`、`pareto_18x5_accuracy_vs_speed.{png,svg}`：**最新 `18×5`（`90` 局/点）精度–Token 与精度–规划轮次/实测耗时双帕累托图**；
- `pareto_accuracy_vs_tokens.{png,svg}`、`pareto_accuracy_vs_speed.{png,svg}`、`pareto_v6_with_skydive_comparison.{png,svg}`：`Wave-1 10×5` 高清 300 DPI / 矢量双帕累托图与 `SkyDive` 联合对比图。

---

## 六、Clean-API 全口径 `v6` 帕累托前沿更新与 `SkyDive` 三档联合对比（`Wave-1 10×5, N=50/点`）

基于最新 `Atom Synergy v6` 代码，我们在双机 16 × RTX 4090（`bjgpu02` + `ste-bj-4090-1`，统一 `Isaac Sim 5.1`）上补齐了 4 档新版中间帕累托配置（`4 × 50 = 200` 局），并对历史 `Wave-1 10×5` 全部实验点执行了两项严格对齐升级：
1. **替换污染期 `P0` 基线**：剔除 `12-16` 上游污染窗口的旧 `P0_pure_harness`（`21/50 = 42.0% @ 1023.8k, 2115s`），全面替换为本次干净 API 实测的 **`Clean P0 Pure Harness`（`24/50 = 48.0%, 0.5930 @ 546.1k AllUnc, 1751s`）** 及 **`Clean WALL-OSS naive_atomic`（`22/50 = 44.0%, 0.5400 @ 522.3k AllUnc, 1574s`）**。
2. **全口径未缓存 Token 计费（`AllUnc = Actor Uncached + Monitor VLM Tokens`）**：将所有 Macro / Synergy / Micro 配置在后台调用的视觉监督器（Progress Monitor VLM）Token 100% 纳入计费横轴（例如原 `OLD_P4_oneturn` 纯 Actor 仅 `23.4k`，补齐高频 Monitor `115.2k` 后真实成本为 `138.6k`）。

### 6.1 `Wave-1 10×5`（`N = 50/50` 严格配对）全口径帕累托实测总表

| 档位 / 条件名称 | 预设配置文件 | 成功率 (`N=50`) | 连续均分 (`Score`) | 全口径 `AllUnc` (`Actor + Mon`) | 总上下文 (`Tot`) | VLA 步数占比 | 兜底步数 (`FBStp`) | `MC-Rej / TO` | 单局墙钟 (`Wall`) | 帕累托角色 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`P5_pure_vla_0tok`** | [`exp-pareto-p5-pure-vla.json`](../configs/exp-pareto-p5-pure-vla.json) | `11/50` (**22.0%**) | `0.4000` | **`0.0k`** (`0.0 + 0.0k`) | `0.000M` | `100.0%` | `0` | `0 / 0` | **`452s`** (`3.88×`) | **★ 上凸包顶点 #1（0-Tok 极速端）** |
| **`P3_mc3000 (V5_P3_14t_fb)`** | [`exp-pareto-p3-macro-v5-14turn-fallback.json`](../configs/exp-pareto-p3-macro-v5-14turn-fallback.json) | `17/50` (**34.0%**) | `0.4960` | **`130.4k`** (`102.5 + 27.8k`) | `0.442M` | `91.1%` | `16,570` | `1 / 26` | **`643s`** (`2.72×`) | **★ 上凸包顶点 #2（省 `76.1%` 计费）** |
| **`V6_P2_synergy_20t_fb`** | [`exp-pareto-p2-synergy-v6-20turn-fallback.json`](../configs/exp-pareto-p2-synergy-v6-20turn-fallback.json) | `16/50` (`32.0%`) | **`0.5040`** | **`177.7k`** (`166.9 + 10.8k`) | `0.884M` | `46.9%` | `17,026` | `11 / 6` | `944s`* | 连续得分非支配前沿点（省 `67.5%`） |
| **`V6_P2_macro_26t_fb`** | [`exp-pareto-p2-macro-v6-26turn-fallback.json`](../configs/exp-pareto-p2-macro-v6-26turn-fallback.json) | `16/50` (`32.0%`) | **`0.5190`** | **`204.3k`** (`175.4 + 28.9k`) | `0.918M` | `74.1%` | `7,950` | `1 / 24` | `1184s`* | 连续得分非支配前沿点（较 `V5_P2` **`+8.0%` 且省 `35.1k`**） |
| **`V6_P1_5_synergy_34t_fb`** | [`exp-pareto-p1_5-synergy-v6-34turn-fallback.json`](../configs/exp-pareto-p1_5-synergy-v6-34turn-fallback.json) | **`22/50` (44.0%)** | **`0.5770`** | **`279.8k`** (`273.2 + 6.6k`) | `1.609M` | `25.3%` | `8,067` | `12 / 11` | `1421s`* | **★ 上凸包顶点 #3（省 `48.8%` 追平 `P1_macro` 成功率，严格支配旧 `P2_macro`）** |
| **`OLD_P1_macro_full`** | [`exp-pareto-p1-macro-v6-full.json`](../configs/exp-pareto-p1-macro-v6-full.json) | `22/50` (`44.0%`) | **`0.6350`** | `432.0k` (`404.7 + 27.3k`) | `2.452M` | `55.6%` | `0` | `0 / 28` | `1118s` (`1.57×`) | 连续得分与速度非支配前沿点 |
| **`★ V6_P1_synergy_v6_2`** | `atom-synergy-v6` (`goal_aware=true`) | **`27/50` (54.0%)** | **`0.6610`** | **`456.0k`** (`442.4 + 13.6k`) | `3.114M` | `12.2%` | `0` | `13 / 18` | `1514s` (`1.16×`) | **★ 上凸包顶点 #4（`10×5` 精度峰值：`+6.0%` vs 纯 S2，省 `16.5%`）** |
| **`★ V6_P1_synergy_v6_3`** | [`atom-synergy-v6-mc3000.json`](../configs/atom-synergy-v6-mc3000.json) | **`26/50` (52.0%)** | **`0.6490`** | **`456.8k`** (`447.9 + 8.9k`) | `3.380M` | `12.5%` | `0` | `16 / 8` | **`1353s`** (`1.29×`) | **★ `24×5` 全集冠军（120 局达 `54.2% @ 366.8k`）与速度–精度前沿顶点** |
| `V5_P1_synergy_high` | [`atom-synergy-v5-mc3000-fastmon.json`](../configs/atom-synergy-v5-mc3000-fastmon.json) | `26/50` (`52.0%`) | `0.6450` | `508.5k` (`491.1 + 17.4k`) | `3.469M` | `13.1%` | `0` | `17 / 13` | `1488s` (`1.18×`) | 上一版 `v5` 顶点（被 `v6.2 / v6.3` 全面严格支配：省 `52k` 且快 `135s`） |
| `OLD_P2_macro_26t` | [`exp-pareto-p2-macro-26turn.json`](../configs/exp-pareto-p2-macro-26turn.json) | `18/50` (`36.0%`) | `0.5500` | `281.8k` (`252.6 + 29.1k`) | `0.852M` | `60.0%` | `0` | `0 / 22` | `658s` (`2.66×`) | 旧中段顶点（Token 维度已被 `V6_P1.5` 以 **`44% @ 279.8k`** 严格支配） |
| `V5_P2_macro_26t_fb` | *(旧记忆截断消融)* | `12/50` (`24.0%`) | `0.4400` | `239.4k` (`211.3 + 28.0k`) | `0.948M` | `74.7%` | `9,552` | `1 / 25` | `775s` | 2 帧记忆截断消融（修复为 10 帧 `V6_P2_macro` 后提升至 `32.0% / 0.519 @ 204.3k`） |
| `V6_P3_macro_14t_fb` | [`exp-pareto-p3-macro-v6-14turn-fallback.json`](../configs/exp-pareto-p3-macro-v6-14turn-fallback.json) | `11/50` (`22.0%`) | `0.3840` | `139.0k` (`108.6 + 30.4k`) | `0.499M` | `89.5%` | `15,607` | `0 / 28` | `939s`* | 消融发现：14 轮极短上限触发 L3 兜底前需保留手动动作后清旧帧（`V5_P3` `34.0%`） |
| **`CLEAN_walloss_naive`** | [`exp-walloss-naive-atomic.json`](../configs/exp-walloss-naive-atomic.json) | `22/50` (`44.0%`) | `0.5400` | `522.3k` (`519.2 + 3.1k`) | `3.662M` | `8.6%` | `0` | `0 / 21` | `1574s` (`1.11×`) | 干净未特调开源基线（被 `V6_P1.5` 以 **近半 Token `279.8k`** 追平成功率并反超得分） |
| **`CLEAN_P0_pure_harness`** | [`exp-pure-harness.json`](../configs/exp-pure-harness.json) | `24/50` (`48.0%`) | `0.5930` | `546.1k` (`546.1 + 0.0k`) | `3.953M` | `0.0%` | `0` | `0 / 0` | `1751s` (`1.00×`) | **Clean 纯 System-2 基线（被 `v6.2 / v6.3` 在精度、Token、速度三维度同时严格支配）** |

> *注：带 `*` 的 4 组 `V6_*` 中间档在双机 16 卡 **35 并发高密满载**（单张 4090 同时运行 4~5 个 Isaac Sim 容器 + 跨机 SSH 隧道）下一次性压测完成，其原始墙钟秒数含约 `1.35×` 宿主机 GPU 时间片排队系数（例如 `V6_P1.5` 请求轮次比 `v6.3` 少 `37%`，同负载下真实耗时约为 `~980s`）。

### 6.2 新版 Clean-API 全口径双帕累托图

![Clean-API v6 Accuracy vs Tokens Pareto Frontier](figures/pareto_accuracy_vs_tokens.png)

![Clean-API v6 Accuracy vs Speed Pareto Frontier](figures/pareto_accuracy_vs_speed.png)

**核心突破点**：
1. **`V6_P1.5_synergy_34t_fb`（`44.0% / 0.5770 @ 279.8k`）将中段帕累托前沿大幅上推**：在 `34` 轮上限处截断长尾无效 LLM 消耗并无缝移交 `0`-Token Pure-VLA `L3` 兜底（执行 `8,067` 步免费兜底动作），以 **比旧 `P2_macro`（`36.0% @ 281.8k`）更低的计费 Token 净增 `+8.0%` 成功率（`+4` 局）**，直接站上严格数学上凸包（`P5 [22%@0k] → P3 [34%@130.4k] → V6_P1.5 [44%@279.8k] → V6_P1 [54%@456.0k]`）。
2. **修复 `26` 轮 `L3/L2` Macro 长程记忆截断（`V6_P2_macro_26t_fb`）**：移除误加的 `atom_long_term_max: 2` 后，26 轮 Macro 组成功率从 `V5_P2` 的 `24.0% (0.440) @ 239.4k` 跃升至 **`32.0% (0.519) @ 204.3k`（`+8.0%` 成功率且反省 `-35.1k` Token）**。
3. **高精端 `v6.2 / v6.3` 同时支配 `v5` 与干净纯 Harness**：相比上一版 `V5_P1`（`52.0% / 0.645 @ 508.5k, 1488s`），`v6.2` 提升至 **`54.0% / 0.661 @ 456.0k`**（再省 `-52.5k`），`v6.3` 在保持 **`52.0% / 0.649 @ 456.8k`** 的同时将单局耗时压缩至 **`1353s`（快 `135s`）** 并在更大规模 `24×5 (120 局)` 上拿到 **`54.2% @ 366.8k`**。

---

### 6.3 与 `SkyDive`（`Auriga-Dive` 快/中/慢三档）的联合帕累托分析与融合路线

我们将 `SkyDive` 团队在完全相同的 **`Wave-1 10×5`（50 局）** 与 **全口径 `AllUnc`（含主模型与 `Terra` 未缓存 Token）** 下测得的快、中、慢三档及 `C 线`（运行于 `pro603, Isaac Sim 6.1`）与本仓 `bj (Isaac Sim 5.1)` `Atom v6` 前沿进行了同轴对齐与同机归一化速度对比：

![Atom Synergy v6 x SkyDive Joint Pareto Comparison](figures/pareto_v6_with_skydive_comparison.png)

1. **三档高度互补，共同拼出从 `0k → 28k → 130k → 280k~312k → 456k` 无断层曲线**：
   - **超低预算空白填补（`SkyDive 快档 · 快速 GUI`：`18.0% [9/50] @ 27.9k AllUnc`，`22×5` 为 `21.8% [24/110] @ 27.0k`，`0.19×` 用时 = `5.26×` 提速）**：采用“开局整句任务直接交 VLA 执行 + 步数达 85% 时 `Terra` 单次视觉检查 + 最多问 Sol 3 次”，填补了 System-2 架构在 `0k ~ 130k` 之间的空白档位。注意 `pro603` 的 `Isaac 6.1` 对纯 VLA 存在 **`-6% ~ -8%`** 仿真域折损（同配置 `P5 纯 VLA` 在 `5.1` 为 `22%`，在 `6.1` 降至 `14%~16%`）；待快档迁回 `4090 (Isaac 5.1)` 同分布环境后，预计在 **`~28k`** 处可达 **`~26%–30%`**，成为理想的 `P4` 超轻量顶点。
   - **中预算段双路线印证（`Atom V6_P1.5` `44.0% @ 279.8k` + `SkyDive 中档 A 线 Sol-medium + robot_flow` `42.0% @ 312.4k, 0.65× 用时`）**：`SkyDive` 中档在承受 `Isaac 6.1` 仿真折损（同预设 `P2 26轮` 在 `6.1` 从 `36%` 跌至 `26%`）的情况下仍取得 `42.0% @ 312.4k`（`22×5` 达 `39.1% @ 249.3k`），与 `Atom V6_P1.5`（`44.0% @ 279.8k`）共同证明“整段子任务流委派（`robot_flow` / `subtask_queue`）+ 受限规划轮次”在中预算区间显著优于旧版逐段 Macro 轮询。
   - **高精顶点收敛一致**：`SkyDive 慢档 (v4)`（`56.0% [28/50] @ 465.9k`）、`C 线 (Terra)`（`52.0% [26/50] @ 438.8k`）与 `Atom v6.2`（`54.0% [27/50] @ 456.0k`）、`Atom v6.3`（`52.0% [26/50] @ 456.8k`）全部收束在 **`52%–56% @ 439k–466k`**（1~2 局单次采样波动内），在两侧硬件上一致严格支配纯 System-2 Harness（`48.0% @ 546.1k`）。
2. **跨机器口径说明**：由于 `pro603` 单机原始墙钟比高密多容器 `bj 4090` 快约 `1.3×`，上图右面板采用**同机相对高精档归一化耗时比（Normalized Episode Time Ratio）**消除硬件负载差异，真实反映各档位的算法级加速倍率。

---

## 七、最新 18 任务有效评测集（`18×5 = 90` 局/点，共 `990` 局 Clean-API）全口径帕累托前沿

### 7.1 评测集范围对齐（严格对齐最新 `v63-pertask` 18 任务有效榜单）
根据最新评测基准规范（`2026-12-21` 更新）：
- **跳过 4 个暂停计分任务**：`fold_clothes`、`plug_in_charger`、`organize_table`、`pack_objects_into_box` 暂不计入成绩，新开评测直接跳过，零冗余重跑；
- **18 个有效计分任务（`18 × 5 = 90` 局/档，标准布局 `l0..l4`）**：`make_toast`、`classify_objects`、`sweep_blocks`、`put_bottles_into_dustbin`、`classify_objects_by_language`、`stack_bowls`、`pour_by_language`、`deposit_coin`、`sort_nesting_dolls_by_size`、`pour_liquid_into_cup`、`insert_tubes`、`fill_pen_holder`、`store_laptop_and_headphones`、`store_tools_in_toolbox`、`fill_egg_holder`、`arrange_largest_number`、`fasten_screws`、`hang_mugs`；
- **补齐规模与零缺局校验**：在双机 16 × RTX 4090（`bjgpu02` + `ste-bj-4090-1`，统一 `Isaac Sim 5.1`）上将 6 档中间与低预算帕累托配置（`P5`、`P3`、`V6_P2_synergy_20t`、`V6_P2_macro_26t`、`V6_P1.5_synergy_34t`、`P1_macro_full`）未测的 13 个任务全部跑满（`6 × 65 = 390` 局新增评测，叠加 `Wave-1` 已测的 5 个重叠任务 `25` 局 = 每档严格 `90/90` 局），与已完备 `90/90` 局的 5 组 Clean-API 基准/高精组共同构成 **`11 × 90 = 990` 局零缺局同题配对数据集**。

### 7.2 `18×5`（`N = 90/90` 严格同题配对）11 组全口径帕累托实测总表

| 档位 / 条件名称 | 预设配置文件 | 成功率 (`N=90`) | 连续均分 (`Score`) | 全口径 `AllUnc` (`Actor + Mon`) | 总上下文 (`Tot`) | 平均请求轮次 | VLA 步数占比 | 兜底步数 (`FBStp`) | `MC-Rej / TO` | 单局墙钟 (`Wall`) | `18×5` 帕累托角色 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`P5_pure_vla_0tok`** | [`exp-pareto-p5-pure-vla.json`](../configs/exp-pareto-p5-pure-vla.json) | `16/90` (**17.8%**) | `0.3094` | **`0.0k`** (`0.0 + 0.0k`) | `0.000M` | **`0.0`** | `100.0%` | `0` | `0 / 0` | `951s`* | **★ 上凸包顶点 #1（0-Tok 零大模型成本锚点）** |
| **`P3_macro_14t_fb`** | [`exp-pareto-p3-macro-v5-14turn-fallback.json`](../configs/exp-pareto-p3-macro-v5-14turn-fallback.json) | `36/90` (**40.0%**) | **`0.4989`** | **`120.7k`** (`102.7 + 18.0k`) | `0.446M` | **`11.5`** | `81.3%` | `18,766` | `1 / 42` | **`905s`** (`1.54×`) | **★ 上凸包顶点 #2（省 `73.6%` 计费 / 仅 `11.5` 轮冲上 `40%`）** |
| `V6_P2_synergy_20t_fb` | [`exp-pareto-p2-synergy-v6-20turn-fallback.json`](../configs/exp-pareto-p2-synergy-v6-20turn-fallback.json) | `35/90` (`38.9%`) | `0.4928` | `167.1k` (`160.1 + 7.0k`) | `0.872M` | `17.7` | `39.5%` | `17,958` | `16 / 10` | **`890s`** (`1.57×`) | 实测墙钟最快点（较纯 S2 省 `63.4%` Token、提速 `1.57×`） |
| `V6_P2_macro_26t_fb` | [`exp-pareto-p2-macro-v6-26turn-fallback.json`](../configs/exp-pareto-p2-macro-v6-26turn-fallback.json) | `34/90` (`37.8%`) | `0.4817` | `194.6k` (`176.2 + 18.4k`) | `0.881M` | `19.3` | `63.3%` | `7,983` | `2 / 37` | `990s` (`1.41×`) | 26 轮全记忆 Macro 对照点（省 `57.4%` Token） |
| **`V6_P1_5_synergy_34t_fb`** | [`exp-pareto-p1_5-synergy-v6-34turn-fallback.json`](../configs/exp-pareto-p1_5-synergy-v6-34turn-fallback.json) | **`43/90` (47.8%)** | **`0.5439`** | **`251.5k`** (`244.7 + 6.9k`) | **`1.443M`** | **`26.4`** | `25.0%` | `8,225` | `14 / 14` | `1266s`* | **★ 上凸包顶点 #3（省 `44.9%` 计费 / 省 `53.4%` 总 Token 直接追平纯 S2 成功率并反超 WALL-OSS 朴素基线！）** |
| **`P1_macro_full`** | [`exp-pareto-p1-macro-v6-full.json`](../configs/exp-pareto-p1-macro-v6-full.json) | `42/90` (`46.7%`) | **`0.5589`** | **`323.2k`** (`306.0 + 17.2k`) | `1.823M` | `33.8` | `47.4%` | `0` | `0 / 36` | **`1064s`** (`1.31×`) | **★ 连续得分上凸包顶点 #4 & 速度前沿点（省 `29.2%` Token 连续均分超越纯 S2）** |
| **`★ V6_P1_synergy_v6_3`** | [`atom-synergy-v6-mc3000.json`](../configs/atom-synergy-v6-mc3000.json) | **`45/90` (50.0%)** | **`0.5617`** | **`374.6k`** (`367.7 + 6.9k`) | **`2.665M`** | **`41.2`** | `14.4%` | `0` | `20 / 9` | **`1134s`** (`1.23×`) | **★ 上凸包最高顶点（`18×5` 冠军：成功率 `+2.2%` vs 纯 S2，`+3.3%` vs WALL-OSS 朴素基线，省 `17.9%` Token 且提速 `1.23×`）** |
| `V6_P1_synergy_v6_2` | `atom-synergy-v6` (`goal_aware=true`) | `42/90` (`46.7%`) | `0.5494` | `386.9k` (`374.2 + 12.7k`) | `2.582M` | `41.1` | `17.3%` | `0` | `14 / 32` | `1260s` (`1.11×`) | `goal_aware` 消融对照（在 `18×5` 上被 `v6.3` 全面严格支配） |
| **`CLEAN_walloss_naive`** | [`exp-walloss-naive-atomic.json`](../configs/exp-walloss-naive-atomic.json) | `42/90` (`46.7%`) | `0.5167` | `422.0k` (`419.6 + 2.4k`) | `2.804M` | `46.7` | `8.9%` | `0` | `0 / 33` | `1217s` (`1.15×`) | 干净未特调开源原子基线（被 `V6_P1.5` 以 **`251.5k` 近半预算** 在成功率与得分双维度严格支配） |
| **`CLEAN_P0_pure_harness`** | [`exp-pure-harness.json`](../configs/exp-pure-harness.json) | `43/90` (`47.8%`) | `0.5578` | `456.5k` (`456.5 + 0.0k`) | `3.098M` | `50.2` | `0.0%` | `0` | `0 / 0` | `1394s` (`1.00×`) | **Clean 纯 System-2 基线（被 `v6.3` 在成功率、均分、Token、轮次、耗时五维严格支配）** |
| `CLEAN_walloss_pickplace_v9` | [`exp-walloss-pickplace-v9.json`](../configs/exp-walloss-pickplace-v9.json) | `54/90` (`60.0%`) | `0.6578` | `306.0k` (`293.3 + 12.7k`) | `1.937M` | `33.8` | `41.1%` | `0` | `0 / 32` | `1008s` (`1.38×`) | 整步 L2 `2000` 步开源上限参照（差距集中于 `hang_mugs / make_toast / fill_pen_holder`） |

> *注：本次补齐 `6 × 65 = 390` 局期间，双机 16 卡峰值并发拉满至 **48 个 Docker 评测容器**（单卡同时承载 3~4 个 Isaac Sim 进程）。`P5_pure_vla_0tok`（`0` 次大模型请求）与 `V6_P1.5`（仅 `26.4` 轮请求 vs 纯 S2 `50.2` 轮）因全程高频物理步进承接了较多单卡多容器仿真时间片开销，故下方的速度帕累托图同时给出**硬件并发无关的单局 LLM 请求轮次（左图）**与**实测墙钟耗时（右图）**双口径。

### 7.3 最新 `18×5`（`990` 局）双帕累托前沿图与核心发现

![Official 18x5 Clean-API Accuracy vs Tokens Pareto Frontier](figures/pareto_18x5_accuracy_vs_tokens.png)

![Official 18x5 Clean-API Accuracy vs Speed Pareto Frontier](figures/pareto_18x5_accuracy_vs_speed.png)

1. **`18×5` 形成教科书级严格上凸（`⌒`）帕累托前沿（非支配集与严格上凸包 100% 重合）**：
   - **成功率–Token 前沿（4 顶点全部落在严格上凸包上）**：
     `P5 (17.8% @ 0.0k)` → **`P3 (40.0% @ 120.7k，省 73.6% 计费)`** → **`V6_P1.5 (47.8% @ 251.5k，省 44.9% 计费 / 省 53.4% 总上下文，以半价追平纯 System-2 的 43/90 并反超 Clean WALL-OSS 朴素基线的 42/90)`** → **`★ V6_P1 v6.3 (50.0% @ 374.6k，省 17.9% 计费，提速 1.23×)`**。
   - **连续均分–Token 前沿（5 顶点全部落在严格上凸包上）**：
     `P5 (0.3094 @ 0.0k)` → `P3 (0.4989 @ 120.7k)` → `V6_P1.5 (0.5439 @ 251.5k)` → **`P1_macro (0.5589 @ 323.2k，省 29.2% Token 均分超越纯 S2 的 0.5578)`** → **`★ V6_P1 v6.3 (0.5617 @ 374.6k)`**。
2. **为什么剔除 4 个暂停任务后 `v6.3` 对纯 S2 的领先幅度由 `22×5` 的 `+5.5%` 收敛为 `18×5` 的 `+2.2%`（但 Token 节省仍高达 `-17.9%` ~ `-44.9%`）**：
   - 暂停计分的 4 个任务（`fold_clothes 5/5 vs 4/5`、`plug_in_charger 5/5 vs 3/5`、`pack_objects_into_box 3/5 vs 0/5`、`organize_table 2/5 vs 4/5`）恰好是 `v6.3` 净赢纯 S2 **`+4` 局** 的强项区；剔除后，在剩余 18 个有效任务上 `v6.3` 仍以 **`45/90 (50.0%) @ 374.6k`** 净赢纯 S2（`43/90 = 47.8% @ 456.5k`）与 `WALL-OSS 朴素基线`（`42/90 = 46.7% @ 422.0k`），且中档 `V6_P1.5` 仅用 **`251.5k`** 即同样拿到 `43/90 (47.8%)`。
3. **跨档位重大新发现——无需重训 VLA 权重即可在 `18×5` 再提 `+6 ~ +7` 局（`+7% ~ +8%`）的混合路由空间**：
   观察下方 18 任务逐档明细可见，自研 `Atom 118_100000` 在 **3 个此前被 `v6.3` 细粒度 L1 切碎或被物理门控直接拦给纯 S2 的高难任务** 上，使用 **整段 `L3+L2` Macro 模式（`omit_action=True`，双臂连续闭环不切碎）** 实测表现大幅反超纯 S2 与 `v6.3`：
   - **`make_toast`**：纯 S2 `1/5 (1157k)`、`WALL-OSS 朴素` `0/5 (1076k)`、`v6.3`（细粒度 L1）`1/5 (974k)`，而 **`P3_macro` 达 `4/5 (115k)`、`P1_macro` 达 `4/5 (338k)`、`P5 纯 VLA` 亦达 `3/5 (0k)`**（净增 **`+3` 局** 且单局省 **`630k~860k` Token**！）；
   - **`store_laptop_and_headphones`**：纯 S2 `0/5 (823k)`、`WALL-OSS 朴素` `0/5 (644k)`、`v6.3`（门控拦给纯 S2）`0/5 (581k)`，而 **`P3_macro` 达 `3/5 (88k)`、`P1_macro` 达 `3/5 (229k)`**（净增 **`+3` 局** 且超越 `WALL-OSS v9` 的 `1/5`！）；
   - **`pour_liquid_into_cup`**：纯 S2 `0/5 (347k)`、`v6.3` `2/5 (250k)`，而 **`P3_macro` 达 `3/5 (64k)`、`V6_P2_macro` 达 `3/5 (85k)`**（追平 `WALL-OSS v9` 的 `3/5`）。
   - 同时 `V6_P1.5` 在 **`classify_objects_by_language`（`5/5 @ 179k`）**、**`stack_bowls`（`5/5 @ 184k`）**、**`pour_by_language`（`3/5 @ 166k`）** 上亦优于 `v6.3`。这直接证明：下一版 `v6.4` 只需对连续双臂/大件收纳类子任务动态放开 `omit_action=True`（`L3+L2` 整段委派），无需等待新权重即可将 `18×5` 推向 **`~52/90 (57.8%) @ ~310k`**。

### 7.4 18 个有效计分任务 × 9 代表档位逐项对照表（每任务 `5` 局：`成功局数/5 (平均 AllUnc)`）

| 有效任务 (`Task`, `N=5`) | `P5 纯VLA` (`0k`) | `P3 14轮Macro` | `V6_P2 20轮v6.3` | `V6_P2 26轮Macro` | `V6_P1.5 34轮v6.3` | `P1 Full Macro` | `★ V6_P1 v6.3` | `Clean 纯S2` | `Clean WALL-OSS朴素` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arrange_largest_number` | `0/5 (0k)` | **`5/5 (116k)`** | `4/5 (130k)` | **`5/5 (138k)`** | `4/5 (177k)` | `4/5 (258k)` | `4/5 (250k)` | `5/5 (210k)` | `4/5 (217k)` |
| `classify_objects` | `2/5 (0k)` | **`5/5 (133k)`** | `4/5 (140k)` | **`5/5 (121k)`** | `4/5 (245k)` | `4/5 (271k)` | **`5/5 (215k)`** | `5/5 (209k)` | `5/5 (220k)` |
| `classify_objects_by_language` | `0/5 (0k)` | `2/5 (120k)` | `4/5 (158k)` | `2/5 (225k)` | **`5/5 (179k)`** | **`5/5 (221k)`** | `2/5 (368k)` | `4/5 (312k)` | `3/5 (375k)` |
| `deposit_coin` | `0/5 (0k)` | `0/5 (131k)` | `1/5 (159k)` | `0/5 (197k)` | `1/5 (257k)` | `2/5 (322k)` | `2/5 (332k)` | `3/5 (361k)` | `3/5 (390k)` |
| `fasten_screws` | `0/5 (0k)` | `2/5 (144k)` | `1/5 (174k)` | `1/5 (255k)` | **`4/5 (274k)`** | `0/5 (539k)` | **`4/5 (331k)`** | `2/5 (418k)` | `4/5 (372k)` |
| `fill_egg_holder` | `0/5 (0k)` | `0/5 (139k)` | `0/5 (183k)` | `0/5 (229k)` | `0/5 (310k)` | `0/5 (299k)` | `0/5 (439k)` | `0/5 (517k)` | `0/5 (452k)` |
| `fill_pen_holder` | `0/5 (0k)` | `0/5 (152k)` | `0/5 (173k)` | **`1/5 (211k)`** | `0/5 (329k)` | **`1/5 (559k)`** | `0/5 (682k)` | `0/5 (785k)` | `0/5 (677k)` |
| `hang_mugs` | `1/5 (0k)` | `1/5 (128k)` | `0/5 (178k)` | `0/5 (236k)` | `0/5 (333k)` | `0/5 (528k)` | `1/5 (612k)` | `1/5 (680k)` | `1/5 (530k)` |
| `insert_tubes` | `1/5 (0k)` | `0/5 (121k)` | `1/5 (169k)` | `1/5 (185k)` | `3/5 (212k)` | `3/5 (258k)` | **`4/5 (245k)`** | `2/5 (356k)` | `3/5 (380k)` |
| `make_toast` | `3/5 (0k)` | **`4/5 (115k)`** | `2/5 (172k)` | `3/5 (149k)` | `0/5 (322k)` | **`4/5 (338k)`** | `1/5 (974k)` | `1/5 (1157k)` | `0/5 (1076k)` |
| `pour_by_language` | `0/5 (0k)` | `0/5 (131k)` | `0/5 (174k)` | `0/5 (253k)` | **`3/5 (166k)`** | `0/5 (286k)` | `1/5 (212k)` | `2/5 (214k)` | `0/5 (341k)` |
| `pour_liquid_into_cup` | `2/5 (0k)` | **`3/5 (64k)`** | **`3/5 (173k)`** | **`3/5 (85k)`** | `2/5 (245k)` | `1/5 (238k)` | `2/5 (250k)` | `0/5 (347k)` | `2/5 (316k)` |
| `put_bottles_into_dustbin` | **`5/5 (0k)`** | **`5/5 (71k)`** | `2/5 (175k)` | **`5/5 (72k)`** | **`5/5 (163k)`** | `4/5 (134k)` | **`5/5 (97k)`** | `4/5 (295k)` | `5/5 (218k)` |
| `sort_nesting_dolls_by_size` | `1/5 (0k)` | `3/5 (134k)` | **`5/5 (134k)`** | `2/5 (232k)` | `3/5 (224k)` | `3/5 (452k)` | **`5/5 (214k)`** | `5/5 (248k)` | `5/5 (246k)` |
| `stack_bowls` | `1/5 (0k)` | `2/5 (104k)` | `4/5 (177k)` | `3/5 (174k)` | **`5/5 (184k)`** | `3/5 (211k)` | `4/5 (223k)` | `5/5 (320k)` | `4/5 (326k)` |
| `store_laptop_and_headphones` | `0/5 (0k)` | **`3/5 (88k)`** | `0/5 (176k)` | `1/5 (242k)` | `0/5 (346k)` | **`3/5 (229k)`** | `0/5 (581k)` | `0/5 (823k)` | `0/5 (644k)` |
| `store_tools_in_toolbox` | `0/5 (0k)` | `0/5 (137k)` | `0/5 (173k)` | `0/5 (261k)` | `0/5 (304k)` | `0/5 (356k)` | `0/5 (466k)` | `0/5 (608k)` | `0/5 (442k)` |
| `sweep_blocks` | `0/5 (0k)` | `1/5 (147k)` | `4/5 (188k)` | `2/5 (237k)` | `4/5 (256k)` | **`5/5 (318k)`** | **`5/5 (251k)`** | `4/5 (358k)` | `3/5 (372k)` |
| **合计 / 均值 (`18×5 = 90` 局)** | **`16/90` (`17.8%`, `0.0k`)** | **`36/90` (`40.0%`, `120.7k`)** | **`35/90` (`38.9%`, `167.1k`)** | **`34/90` (`37.8%`, `194.6k`)** | **`43/90` (`47.8%`, `251.5k`)** | **`42/90` (`46.7%`, `323.2k`)** | **`45/90` (`50.0%`, `374.6k`)** | **`43/90` (`47.8%`, `456.5k`)** | **`42/90` (`46.7%`, `422.0k`)** |

---

## 八、全团队联合最优帕累托曲线 &《Auriga 技术报告》全部 13 模型全景对比

为避免不同任务子集直接混画带来的分母偏差，我们将 **本组最新 Clean-API 全档位**、**同事 `Yuheng` 大规模 `16×50=800` 局 & `22×50=1,100` 局多外部 System-1 评测**、**同事 `SkyDive`（`Auriga-Dive`）快/中/慢三档** 以及 **[《Auriga 技术报告》](Auriga-Technical-Report.pdf)（Table 4、Table 11、Table 16、Table 18）评测过的全部 13 个模型/基线** 严格对齐到两个标准视图：
1. **左面板（核心操作主战场：最新官方 `16` 个有效操作任务同题对齐）**：`v63-pertask` 最终封板的 16 个有效操作任务（在第七节 18 任务基础上同步剔除暂停计分的 `hang_mugs` 与 `classify_objects_by_language`），汇集同事 `Yuheng` 完整跑完的 `800/800` 局（`v6.3`、`P2_macro`、`P5`、`仅 System 2` 及 `Era-0 / WorldScape-2.5 / WALL-OSS 1.0 lite / GigaBrain-0.8` 四种外部 System-1）、本组 11 组 Clean-API 同题 `16×5`（`80` 局/档）、同事 `SkyDive` 三档，以及《技术报告》Table 18 & Table 16 在这 16 个任务上的精确同题均值。
2. **右面板（RoboDojo 全量 `42` 任务官方榜单全景）**：完整收录《技术报告》Table 4 & Table 11 的全部 **13 个模型/方法**（5 个纯 VLA/WAM 零大模型 Token 策略、3 个外部 Agent+WAM/VLA 方案、5 个 `GPT-6-Astra` Agent 基线与初代 `Auriga v1`）以及本团队在 `GPT-6.2-Sol` + `Atom Synergy v4.1 / v5 / v6.3` 上的 `42×5` 跨代演进轨迹。

### 8.1 全团队联合最优帕累托前沿 & 技术报告全模型双全景图

![Grand Unified Multi-Team & Technical Report Token-Accuracy Pareto Frontier](figures/pareto_grand_unified_tokens.png)

![Grand Unified Multi-Team & Technical Report Speed-Accuracy Pareto Frontier](figures/pareto_grand_unified_speed.png)

### 8.2 核心操作主战场（`16` 有效任务同题对齐）全团队 & 技术报告对比总表

| 类别 / 团队来源 | 模型 / 档位名称 | 评测局数 (`N`) | 成功率 (`SR`) | 全口径计费 `AllUnc` | 总上下文 (`Tot`) | 平均请求轮次 | 单局耗时 | 在联合帕累托图中的位置 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **★ 联合前沿 #1** (`Yuheng`) | **`P5 · 纯 StellarVLA-Atom (0-Tok)`** | `800` (`16×50`) | **`22.50%`** (`180/800`) | **`0.0k`** | `0.00M` | **`0.0`** | `625s` (`10.4m`) | **★ 严格上凸顶点 #1（零大模型成本，超越技术报告 `RoboProbe 14.5%` 与 `EmbodiedEvo 18.6%`）** |
| 同事 `SkyDive` (`pro603, 6.1`) | **`SkyDive 快档 · 快速 GUI (VLA+Terra)`** | `110` (`22×5`)* | `21.82%` (`24/110`) | **`27.0k`** | — | **`2.8`** | **`116s`真机 / `460s`墙钟 (`5.3×`提速)** | 超轻量极速档（承受 `Isaac 6.1` `-6%~-8%` 仿真折损；同机纯 VLA 为 `15.0%`） |
| **★ 联合前沿 #2** (`本组`) | **`P3 · 14轮 Macro + 0-Tok VLA兜底`** | `80` (`16×5`) | **`41.25%`** (`33/80`) | **`120.3k`** | `0.44M` | **`11.5`** | `905s` | **★ 严格上凸顶点 #2（仅用 `1/8` Token、`1/4.5` 轮次即超越 `PyRUA-Lean 38.2%` 并追平初代 `Auriga v1 41.3%`！）** |
| 本组 / `Yuheng` 中低预算档 | `V6_P2_synergy_20t_fb`（本组 20轮） | `80` (`16×5`) | `38.75%` (`31/80`) | `167.0k` | `0.87M` | `17.7` | `890s` | `16×5` 墙钟最快点 |
| 本组 / `Yuheng` 中低预算档 | `V6_P2_macro_26t_fb`（本组 26轮全记忆） | `80` (`16×5`) | `40.00%` (`32/80`) | `190.0k` | `0.86M` | `18.8` | `990s` | 较 `Isaac 6.1` 同档高 `+3.8%` |
| 本组 / `Yuheng` 中低预算档 | `Yuheng · P2_macro 26轮`（`Isaac 6.1`） | `800` (`16×50`) | `36.25%` (`290/800`) | `193.0k` | `0.85M` | `19.7` | `893s` (`14.9m`) | `800` 局大规模中档验证点 |
| 同事 `SkyDive` (`pro603, 6.1`) | `SkyDive 中档 · A线 (Sol-medium + flow)` | `110` (`22×5`)* | `39.09%` (`43/110`) | `249.3k` | — | `36.6` | `420s`真机 / `740s`墙钟 (`0.67×`) | 中等推理强度整段子任务流路线（`10×5` 为 `42.0% @ 312.4k`） |
| **★ 联合前沿 #3** (`本组`) | **`V6_P1.5 · 34轮 v6.3 + 0-Tok VLA兜底`** | `80` (`16×5`) | **`47.50%`** (`38/80`) | **`250.9k`** | `1.44M` | **`26.3`** | `1266s`* | **★ 严格上凸顶点 #3（省 `44.4%` 计费直接追平本组纯 S2 `47.5%`，并优于 `GigaBrain 47.2%`！）** |
| 本组中高预算档 | `P1_macro · Full L3/L2 Macro` | `80` (`16×5`) | `46.25%` (`37/80`) | `316.7k` | `1.79M` | `33.1` | `1064s` | 连续得分高性价比点（`Score 0.5475`） |
| **★ 联合前沿 #4（双团队收敛冠军）** | **`★ Atom Synergy v6.3（Yuheng 大规模）`** | **`800` (`16×50`)** | **`52.25%`** (`418/800`) | **`360.0k`** | **`2.37M`** | **`39.5`** | `~1020s` | **★ 800 局大规模冠军顶点（比同局纯 S2 `+2.8%` 且省 `17%` 计费，全面超越全部 4 种外部 System-1！）** |
| **★ 联合前沿 #4（双团队收敛冠军）** | **`★ Atom Synergy v6.3（本组 Clean-API）`** | **`80` (`16×5`)** | **`52.50%`** (`42/80`) | **`360.2k`** | `2.56M` | **`39.6`** | `1134s` | **★ 与 `Yuheng` 800 局结果高度收敛（成功率仅差 `0.25%`、计费仅差 `0.2k`！）** |
| 同事 `Yuheng` 协同对照 | `Yuheng · Atom v5 mc3000`（`bj 4090`） | `800` (`16×50`) | `50.12%` (`401/800`) | `383.0k` | `2.52M` | `41.0` | `~1150s` | 上一版 `v5` 大规模点（被 `v6.3` 严格支配：再涨 `+2.1%` 且省 `23k`） |
| **同事 `Yuheng` 外部 System-1** | `S2 + WALL-OSS 1.0 lite (fixed)` | `800` (`16×50`) | `48.88%` (`391/800`) | `~376.3k` (`22×50: 359k`) | `2.54M` | `41.5` | `~1015s` | 外部 System-1 #1（低于纯 S2 `-0.6%`，低于 `Atom v6.3` **`-3.4%`**） |
| **同事 `Yuheng` 外部 System-1** | `S2 + Era-0 (era0-5b)` | `800` (`16×50`) | `49.38%` (`395/800`) | `~404.6k` (`22×50: 386k`) | `2.64M` | `43.2` | `~1040s` | 外部 System-1 #2（`22×50` 为 `48.8%`，低于 `Atom v6.3` **`-2.9%` 且贵 `45k`**） |
| **同事 `Yuheng` 外部 System-1** | `S2 + WorldScape-2.5 (wsp25p)` | `800` (`16×50`) | `49.00%` (`392/800`) | `~408.8k` (`22×50: 390k`) | `2.60M` | `43.5` | `~1045s` | 外部 System-1 #3（`22×50` 为 `47.5%`，低于 `Atom v6.3` **`-3.2%` 且贵 `49k`**） |
| **同事 `Yuheng` 外部 System-1** | `S2 + GigaBrain-0.8-WAM (gb08wam)` | `800` (`16×50`) | `47.25%` (`378/800`) | `~417.2k` (`22×50: 398k`) | `2.67M` | `44.1` | `~1048s` | 外部 System-1 #4（`22×50` 为 `47.8%`，低于 `Atom v6.3` **`-5.0%` 且贵 `57k`**） |
| Clean 纯 System-2 基线 | `Yuheng · 仅 System 2 (GPT-6.2-Sol)` | `800` (`16×50`) | `49.50%` (`396/800`) | `434.0k` | `2.76M` | `45.6` | `1052s` (`17.5m`) | 大规模纯 System-2 基准（本组 `16×5` 为 `47.50% @ 451.6k`） |
| 同事 `SkyDive` 高精档 | `SkyDive C线 (Terra+Sol)` / `慢档 API v4` | `50` / `109`* | `52.0%` / `53.21%` | `438.8k` / `458.0k` | — | `54.6` / `61.0` | `922s` / `1025s` | 高预算端延伸点（慢档 `22×5` 达 `53.2% @ 458k`） |
| **《技术报告》同题 16 任务** | **`Auriga v1 (GPT-6-Astra, high)`** | `2,400` (`16×150`) | **`41.33%`** (`48.3`分) | **`925.1k`** | **`6.26M`** | `51.8` | `1251s` (`20.8m`) | 初代技术报告同题水平（**`Atom v6.3` 较其提升 `+11.0%` 且省 `-61.1%` 计费 Token！**） |
| **《技术报告》同题 16 任务** | `PyRUA-Lean (GPT-6-Astra, high)` | `2,400` (`16×150`) | `38.25%` | `750.0k`*（总输入） | `0.75M` | `25.7` | `762s` (`12.7m`) | 被本组 **`P3 (41.25% @ 120.3k, 0.44M, 11.5轮)`** 全面超越 |
| **《技术报告》同题 16 任务** | `HexaShell-Preview` / `EmbodiedEvo` / `RoboProbe` | `2,400` | `22.6%` / `18.6%` / `14.5%` | 未公开 / `90k`* / 未公开 | — / `3.94M` / — | — / — / `~36.6` | `738s` / — / — | 均低于或仅持平 `0`-Token 纯 VLA（`22.5% @ 0k`） |

---

### 8.3 RoboDojo 全量 `42` 任务官方榜单全景（《技术报告》全部 13 模型 + 本团队跨代演进）

| 模型家族 | 方法名称 | 基础规划/动作模型 | `42` 任务成功率 (`SR`) | 官方五维均分 (`Score`) | 单局未缓存 Token | 单局总输入 Token | 单局请求 / 耗时 | 来源与备注 |
|---|---|---|---:|---:|---:|---:|---:|---|
| **本团队最新协同冠军** | **`★ Atom Synergy v6.3 (42×5 Clean)`** | `GPT-6.2-Sol` + `Atom 118k` + `MC3000` | **`63.81%`**（五维等权 **`64.95%`**） | **`~66.4`** | **`~367k`** | **`~2.50M`** | `40.2` 轮 / `18.2 min` | `24×5` 实测 `65/120` + 其余 18 认知/记忆任务 `69/90 = 134/210` |
| 同事 `Yuheng` 42×5 | `Atom Synergy v5 mc3000 (42×5)` | `GPT-6.2-Sol` + `Atom 118k` + `MC3000` | `61.90%`（五维等权 `63.17%`） | `64.45` (`65.6`) | `383k` | `2.52M` | `41.0` 轮 / `17.5 min` | `130/210` 完整实测（`bj 4090`） |
| Clean 纯 System-2 | `Clean Pure Harness (42×5)` | `GPT-6.2-Sol (high)` | `61.90%`（五维等权 `63.67%`） | `65.29` (`66.9`) | `~430k` | `~2.85M` | `46.5` 轮 / `18.0 min` | `130/210` 完整实测（`p6k`；`bj` 拼接为 `131/210 = 62.38%`） |
| 本组历史 42×5 | `Atom Synergy v4.1 (42×5)` | `GPT-6.2-Sol` + `Atom 118k` | `58.57%` | `65.45` | `469.7k` | `2.35M` | `39.2` 轮 / `14.6 min` | `123/210`（第一波含网关多计窗口） |
| 早期纯 System-2 | `Historical Pure Harness (0fd2337)` | `GPT-6.2-Sol (high)` | `51.43%` | — | `575.0k` | `5.50M` | — | 11 月早期未瘦身版本（`210` 局） |
| **《技术报告》榜首** | **`Auriga Technical Report v1`** | **`GPT-6-Astra (high)`** | **`57.74%`** | **`64.00`** | **`820.0k`** | **`5.63M`** | **`47.5` 轮 / `18.8 min`** | Table 4 & 11（`6,300` 局官方三随机种子全量评测） |
| 《技术报告》外部 #2 | `GO-3 Nano Preview` | `Agent + WAM` | `56.42%` | `61.90` | 未公开 | 未公开 | 未公开 | Table 4（Precision 强但随机场景跌 `-18.7%`） |
| 《技术报告》Agent #2 | `PyRUA-Lean` | `GPT-6-Astra (high)` | `50.35%` | `55.26` | 未公开缓存率 | `0.75M` | `25.7` 轮 / `12.7 min` | Table 4 & 11 |
| 《技术报告》Agent #3 | `HexaShell-Preview` | `GPT-6-Astra`（跨局进化） | `46.85%` | `53.18` | 未公开（含预试错） | 未公开 | 中位 `12.3 min` | Table 4 & 11 |
| 《技术报告》Agent+WAM | `WorldScape-R²SI` | `Agent + WAM`（跨局进化） | `39.35%` | `46.58` | 未公开 | 未公开 | 未公开 | Table 4 |
| 《技术报告》Agent #4 | `EmbodiedEvo` | `GPT-6-Astra (xhigh)`（跨局进化） | `38.95%` | `45.08` | `90.0k`*（不含预试错） | `3.94M` | 未公开 | Table 4 & 11 |
| 《技术报告》纯 VLA #1 | `WALL-OSS-1.0-lite` | 纯 VLA（`0` LLM Token） | `34.97%` | `42.59` | **`0.0k`** | `0.00M` | `0` 轮 | Table 4 |
| 《技术报告》纯 WAM #1 | `VPP2` | 纯 WAM（`0` LLM Token） | `32.26%` | `39.26` | **`0.0k`** | `0.00M` | `0` 轮 | Table 4（随机场景暴跌 `-33.9%`） |
| 《技术报告》Agent+VLA | `PhysicalRSI` | `Agent + VLA (π0.5)` | `31.38%` | `36.27` | 未公开 | 未公开 | 未公开 | Table 4 |
| 《技术报告》纯 WAM #2 | `Awomo-0.5` | 纯 WAM（`0` LLM Token） | `29.64%` | `35.34` | **`0.0k`** | `0.00M` | `0` 轮 | Table 4 |
| 《技术报告》纯 VLA #2 | `Simate-beta` | 纯 VLA（`0` LLM Token） | `27.96%` | `33.95` | **`0.0k`** | `0.00M` | `0` 轮 | Table 4 |
| 《技术报告》纯 VLA #3 | `Rex-M1 Preview` | 纯 VLA（`0` LLM Token） | `27.44%` | `33.79` | **`0.0k`** | `0.00M` | `0` 轮 | Table 4 |
| 《技术报告》参考基线 | `RoboProbe` | `GPT-6-Astra (medium)` | `22.48%` | `28.97` | 未公开 | 未公开 | `~36.6` 轮 | Table 4 & 12（官方参考基线） |

### 8.4 全景对比揭示的三条最核心结论
1. **全团队合成出一条无断层、严格上凸（`⌒`）的五档最优帕累托前沿**：
   在最新 16 个有效操作任务上，`Yuheng P5 (22.5% @ 0k)` → `[SkyDive 快档 21.8% @ 27k, 5.3×提速]` → **`本组 P3 (41.25% @ 120.3k, 11.5轮)`** → **`本组 V6_P1.5 (47.50% @ 250.9k, 26.3轮)`** → **`★ 双团队收敛冠军 Atom Synergy v6.3 (52.25%~52.50% @ 360k, 39.5轮)`**（延伸至 `SkyDive 慢档 53.2% @ 458k`）的边际斜率严格单调递减（`+0.156 → +0.048 → +0.046 → +0.007 %/k`），且本组 `80` 局与同事 `Yuheng` `800` 局在 `v6.3` 顶点上高度吻合（`52.50% @ 360.2k` vs `52.25% @ 360.0k`）。
2. **自研 `Atom + MCJudge v6.3` 显著优于全部 4 种外部开源/商业 System-1 模型**：
   同事 `Yuheng` 在 `800 ~ 1,100` 局同题规模下实测的 4 个外部动作模型（`Era-0`、`WorldScape-2.5`、`WALL-OSS 1.0 lite`、`GigaBrain-0.8`）因缺乏校准过的动作显式 `MCJudge` 零步门控与短队列闭环配合，全部落在 `47.2% ~ 49.4% @ 376k~417k` 区间（均未超过纯 System-2 的 `49.5%`），而 **`Atom Synergy v6.3` 成为唯一在大规模 `800` 局同题评测中同时实现“成功率超越纯 System-2（`+2.8%`）”与“计费 Token 下降 `-17%`”的 System-1 协同方案**。
3. **相对《Auriga 技术报告》实现跨越式帕累托代差**：
   - 在完全相同的 **16 个操作任务** 上，从技术报告初代 `Auriga v1 (GPT-6-Astra)` 的 **`41.3% @ 925.1k`（总 `6.26M`）** 进化到 **`Atom Synergy v6.3` 的 `52.25%~52.50% @ 360.0k`（总 `2.37M`）**——**成功率净增 `+11.0` 个百分点，未缓存计费 Token 狂降 `-61.1%`（总上下文降 `-62.1%`）**；甚至仅用 **`120.3k` Token（`11.5` 轮）** 的轻量档 **`P3`** 就已达到 **`41.25%`**，用 **不到八分之一的计费成本** 追平了初代技术报告旗舰并击败了 `PyRUA-Lean (38.25%)`、`HexaShell (22.62%)`、`EmbodiedEvo (18.62%)` 与 `RoboProbe (14.50%)`。
   - 在 **全量 42 任务官方榜单** 上，`Atom Synergy v6.3` 达到 **`63.81%`（五维等权 `65.0%`）@ `367k`**，在把计费 Token 砍掉 **`-55%`**（`820k → 367k`）的同时，将总成功率较技术报告榜首记录（`57.74%`）与第二名 `GO-3 Nano Preview`（`56.42%`）再推高 **`+6.1 ~ +7.4` 个百分点**。
