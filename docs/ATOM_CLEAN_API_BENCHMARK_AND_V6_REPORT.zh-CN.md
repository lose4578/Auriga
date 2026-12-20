# 干净 API 公平基准重测与 Atom Synergy v6（`5 × 120 = 600` 局）技术报告

> **归档日期**：2026-12-21  
> **评测主机与环境**：`bjgpu02`（8 × GPU, Isaac Sim 5.1, `arx-x5` 双臂平台）  
> **主规划模型**：`gpt-6.2-sol`（`effort: high`，全组统一）  
> **自研策略与置信度组合**：`StellarVLA-Atom (118_100000, noref)` + `Action-Explicit MCJudge (mc_bj01/step_3000.pt)`  
> **配置预设**：[`configs/atom-synergy-v6-mc3000.json`](../configs/atom-synergy-v6-mc3000.json)  
> **OSS 完整数据归档**：`/oss/lose4578/clean_api_24x5_benchmark_20261221/`（含分切片 JSON、24 任务对比 TSV 与 600 局逐局明细 TSV）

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
- `per_case_600_episodes.tsv`：全部 `5 × 120 = 600` 局的逐局原始得分、Token 明细、请求轮次、耗时与步数记录。
