# Atom 团队接口清单｜L2 子任务成功概率 Judge

Atom 团队好，我们正在一起确定供 Atom 和 Auriga 使用的置信度预测器。每次 Atom 为**当前 L2 子任务**提出动作块，Judge 估计按约定执行这个候选的前缀、随后继续由同一 Atom 策略执行时，在可用步数内完成该 L2 的概率 `q_l2`。Auriga 用这个分数决定是否接管当前委托。采集和在线评分共用同一次 Atom 前向；任务文本只给当前 L2 原文。L3 可留在 runner 的整局记录中。

**当前先确定预测器框架。** 下文的 `q_l2` 和按 L2 记录的结果清单是本次修正后的目标接口。框架定稿后，我们再与 Atom 团队约定首批数据的内容和格式。用约定的数据训练出 Judge 权重后，双方再联调在线评分。

## 默认 mc 分支的数据流

训练和推理均可用 [`--judge-model judge-cross`](../../services/atom_confidence/README.md#选择-judge-模型) 选择 JiL 风格的分支。
这一分支在每个全注意力层分两次读取视觉与动作 KV、上下文 KV，读出头只看最终 token。
两种模型使用同一冻结专家、L2 结果和在线 `q_l2` 协议，分别训练权重和校准阈值。

实线表示一次 Atom 决策的在线评分，虚线表示离线 Monte Carlo（MC）训练。两条路径使用同一个 Judge。图中的阈值 τ 在 Auriga 启用接管时生效。

```mermaid
flowchart TB
    obs["当前 L2 指令、三视角 RGB、本体状态<br/>决策前可用的记忆"] --> atom["冻结的 Atom 为当前 L2 生成候选"]

    subgraph judge["只读 Judge"]
        token["共享的可学习 token j0"] --> layers["逐层读取原生 KV 与 token 自身的 KV<br/>冻结的动作专家投影 + token 专用 LoRA"]
        layers -->|"最终 token 特征"| readout["拼接特征，送入读出 MLP"]
        readout --> z["当前 L2 的成功 logit z"]
    end

    atom -->|"最终动作计算的 full-attention 层 KV<br/>及采样时间条件"| layers
    atom -->|"按时间顺序展平的最终归一化动作块"| readout
    budget["整局剩余原生控制步数 b"] -->|"log(1+b)"| readout

    z --> q["在线概率 q_l2 = sigmoid(z)"]
    q -->|"q_l2 ≥ τ"| run["Harness 执行约定前缀<br/>若当前 L2 继续，用新观测重规划"]
    q -->|"q_l2 < τ"| handback["该候选执行 0 行<br/>结束当前委托，交回 Auriga"]

    subgraph mc["离线 MC 训练"]
        outcome["Atom 执行当前 L2 的结果<br/>成功 y=1，失败 y=0"] -.-> loss["对该 L2 中每个已执行决策<br/>计算 BCEWithLogits(z, y)"]
        loss -.-> update["更新 j0、各层 LoRA 和读出头"]
    end
    z -.-> loss
```

Atom 侧的 KV、采样时间条件和最终动作块来自**同一次推理**，其中包含当时给 Atom 的 L2 指令。启用 Refiner 时，取最终候选及其对应的最后一次计算。Runner 用 `(episode_id, index)` 将候选与实际执行回执关联，并标明它属于哪一次 L2 执行。同一次 L2 执行中的决策共用一个结果标签 `y`；切换到下一个 L2 就开始一组新的样本。

## 1. 当前方案的策略接口

| 当前实现使用的资料 | 内容 |
|---|---|
| 冻结专家 `frozen_expert.pt` | 从**已加载目标 checkpoint** 的模型导出。当前格式为 `atom-full-attention-v1`，顶层字段为 `format, policy_id, refiner, layer_ids, blocks`。按原顺序导出最终动作计算使用的各个 full-attention 层。每层包括动作 Q/K/V/O、MLP 的 gate-up/down、Q/K norm 及其 epsilon、动作层前后条件归一化的投影及 epsilon、`head_dim`。保留模块实际存在的 bias。启用 Refiner 时取最后一次计算使用的 Refiner 权重。整批轨迹共用这一份文件。 |
| 策略说明 | `policy_id` 对应一组固定的 checkpoint、源码 commit、模型类和采样入口、Refiner 开关、采样配置、指令与历史记忆配置、动作归一化和后处理版本、重规划及执行前缀规则。指令配置记录当前 L2 原文的来源。评分请求只把这一条指令送入 Atom。策略或执行协议变化时，用新的 `policy_id` 标记。 |

当前 Atom v2 的单观测 RoboDojo 服务已核对。加载目标 policy 后用 `export_policy_expert(policy, policy_id=...)` 导出。Auriga 提供 `python -m atom_confidence.install_atom_hooks /path/to/Atom` 检查采集点，加 `--apply` 安装。采集覆盖 cached 和普通 uncached flow，包含开启 Refiner 时的最后一次计算。团队可保留完整 checkpoint，仅交付冻结导出与样例。

## 2. 每次决策存一份模型记录，执行后补一条回执

直接存 KV 的数据集用 `capture_decision` 采集同一次 Atom 推理的最终候选，用 `write_decision` 将下表张量以 CPU 格式落盘。训练时重算 KV 的数据集使用本节下方的 `raw_record` 格式。

| 决策文件字段 | 取值与含义 |
|---|---|
| `format, policy_id, episode_id, subtask_id, subtask, index` | `format="atom-l2-decision-v1"`。`policy_id` 与专家导出一致。`subtask` 是采集时的 L2 文本，须与清单中同一 L2 实例完全一致。`index` 是该局已执行决策的顺序，从 0 起。 |
| `layer_ids, refiner` | 层编号、顺序和最终计算分支与冻结专家一致。 |
| `kv` | 按 `layer_ids` 排列的 `[(K, V), ...]`。取**生成这个候选的最后一次动作计算**中可见的上下文与动作 token。每个张量形状为 `[KV头数, 有效token数, head_dim]`，K 已经过原生 RoPE，K/V 同形状。参考实现按本次 attention mask 去掉 padding，以采集时的精度落盘。 |
| `condition` | 同一次最终计算的采样时间条件向量，去掉单样本的 batch 维后为 `[C]`。 |
| `context_mask` | `judge-cross` 必需。布尔向量 `[有效token数]`，各层共用。按 KV 的去 padding 顺序，图像、视频和动作位置为 False，其余位置（含 L2、本体及格式标记）为 True。更新后的 Atom 钩子根据原始输入生成。旧缓存缺少这一字段时需要同一次决策的原始记录重放。 |
| `candidate` | 该请求经过最后一次采样或 Refiner 后、**反归一化之前**的完整动作块，形状 `[H, D]`。客户端每行 16 个控制值，模型内部的 `H,D` 和各动作维含义以实际模型为准。 |
| `remaining_steps` | 当前参考实现取决策前整局剩余原生控制步数，作为 L2 评分的预算上下文。若执行协议另设 L2 时限，双方在定稿时约定其口径。它与上面的采样时间条件是两个独立输入。 |

在这套方案中，Runner 用同一 `(episode_id, index)` 关联决策文件和执行回执。每条包括决策前原生步号 `step`、该候选对应的客户端 `actions`（可给文件引用）、提交执行的前缀行数，以及回执确认的 `executed_native_steps`。若执行提前停止，保留停止原因和实际执行范围。训练清单按顺序列出确认已执行的决策。

### 训练时需要重算 KV 的数据集

清单用 `decisions[].raw_record` 指向 `atom-l2-request-v2`。每个决策保存当时的三视角、机器人状态、L2 原文、可见记忆、剩余原生步数、推理前随机状态，以及 **最后一次 Euler 去噪之前**的动作 latent（`entering_action`，原精度的 `[1,H,D]`）、时间网格和采样路径。采集端把最终动作回给执行器；落盘保留 latent 和执行回执，省去完整候选、客户端完整动作序列和 KV。冻结的 Atom 离线重建前缀、完成最后一步及原有后处理，为 Judge 生成配套的候选和 KV。字段细节和旧格式兼容方式见[原决策重放](../../services/atom_confidence/README.md#选择数据读取方式)。

## 3. 每次 L2 执行对应一个结果

例如，L3 是“把两个苹果都放进篮子”。Atom 完成了“把红苹果放进篮子”，随后在“把绿苹果放进篮子”时失败。即使整局最终失败，第一个 L2 的决策仍全部标为 1，第二个 L2 的决策标为 0。下面的 JSONL 示例采用 MC reader 的字段，每行表示一次 L2 执行。

```jsonl
{"episode_id":"ep-001","case_id":"taskA/layout2/seed17","split":"train","policy_id":"atom-example-v1","subtask_id":"s1","subtask":"Put the red apple in the basket.","controller":"atom_only","scored_subtask":true,"subtask_success":true,"decisions":[{"index":0,"record":"ep-001/0.pt"},{"index":1,"record":"ep-001/1.pt"}]}
{"episode_id":"ep-001","case_id":"taskA/layout2/seed17","split":"train","policy_id":"atom-example-v1","subtask_id":"s2","subtask":"Put the green apple in the basket.","controller":"atom_only","scored_subtask":true,"subtask_success":false,"decisions":[{"index":2,"record":"ep-001/2.pt"}]}
```

`subtask` 是给 Atom 的 L2 原文，`(episode_id, subtask_id)` 标识这一次执行。同一条 L2 指令后续重试时使用新的实例标识。`decisions` 按原顺序引用本次执行的候选和回执。双方在约定数据时确定 L2 的完成判据和结果来源。`subtask_success` 只用于训练和评估；评分时只使用决策前可见的信息。

若 Auriga 在 L2 结果确定前接管，或该段执行记录中断，该次 L2 的纯 Atom 结果记为未知，跳过其 MC 监督。此前已完成并有结果的 L2 仍可使用。训练与验证按 `case_id` 分组，同一任务实例下的所有 L2 及重试进入同一个划分。

## 4. 框架定稿后的首包与训练后的联调

| 阶段与样例 | 双方怎样核对 |
|---|---|
| **首包示例（若采用当前方案）**。一份冻结 Atom 专家导出和策略说明，一次带有明确结果的 L2 执行，其中有两个相邻的已执行决策及回执。 | **MC** 用该 L2 的 0/1 结果监督其已执行决策，检查 logits、BCE 和 Judge 梯度。若后续联调 **TD**，teacher 只读取同次 L2 的下一决策，在本 L2 结束处使用其结果。 |
| **L2 的指令来源**。沿用已有实际请求或运行记录，将本次 L2 原文、下发方与首个决策对应。评分输入由该 L2 原文构成。 | Auriga 可以下发 L2；`controller="atom_only"` 指从收到这个 L2 到其结果确定，约定前缀和后续动作均由 Atom 独立执行。双方结合该段的指令记录与执行回执核对这一点。 |
| **同一决策的一次动作对照**。任选首包中的一步，在同一观测、L2 指令、记忆、采样随机状态和配置下，各跑一次关闭和开启采集的推理。附两份客户端动作，或附形状、最大绝对差及所用数值容差。 | 核对只读采集保持原有动作。该对照可在模型服务端完成，两次结果仅用于比对，训练清单只索引实际执行的那次。 |
| **跑完整训练入口时再补**。现有 MC 命令读取 `train` 和 `val`，各需至少一个不同的 `case_id`。首包若用作 train，再补一个独立 val 实例即可。若还要联调 cross-TD，再提供第二个独立的 train 实例，供两个训练折使用。 | MC 可走完训练、验证、保存和重载。本地 TD 入口可读取同一批缓存。请为每局给出正式 `step_limit`，训练实例附场景级 `fold`（1 或 2），供转换清单和验证对折 teacher。首包验收关注字段、时序和梯度，概率校准留给后续独立评测集。 |

**Judge 训练完成后的在线联调。** 双方选同一次 L2 执行中的同一个候选，以 `(episode_id, index)` 关联其落盘记录、L2 实例、Atom `policy_id` 和 Judge 权重版本。在线端记录 Auriga 收到的 `q_l2`，我们用同一份权重和同一条决策记录离线重算 `q_l2`。双方按届时的推理精度约定容差，比对两个分数的绝对差。
