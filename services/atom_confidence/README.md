# Atom 的 L2 Monte Carlo Judge

当前采集、训练和测试统一使用 **bjgpu + Atom 100k**：
`oss://stellaredge-bj/jinjing/ckpt/20261113_atoms_base_gpt_61_sol_relabeled_50k-continue100k/118_100000/`，
北京挂载路径为 `/oss/jinjing/ckpt/20261113_atoms_base_gpt_61_sol_relabeled_50k-continue100k/118_100000/`。
历史 70k KV 权重的联调记录保留在[在线接入 README](README.integration.zh-CN.md)，不能作为这次 100k 的 Judge 或专家导出。

## bjgpu 上的 100k 工作流

在已安装 Atom 依赖及采集钩子的模型环境中运行。将本仓库的 `services` 和实际 Atom 源码加入 `PYTHONPATH`。
先使用 **100k 采集端实际使用的 serving YAML** 生成一份固定配置并从已加载的 100k 模型重新导出专家。
YAML 中的模型配置、processor、动作归一化及记忆配置必须是本次采集所用的版本。
`prepare` 默认使用上面的北京 checkpoint，只读现有挂载，不下载权重；`--out` 必须是新目录。
如果同一权重挂在其他位置，可传 `--checkpoint-path`，并在运行记录中保留生成的完整权重哈希。

```sh
export PYTHONPATH="$PWD/services:/path/to/StellarVLA-Atom${PYTHONPATH:+:$PYTHONPATH}"
python -m atom_confidence.install_atom_hooks /path/to/StellarVLA-Atom --apply
POLICY_DIR=/oss/myx/DATA/confidence/atom-100k-policy
python -m atom_confidence.prepare --train-config-path /path/to/100k-serving.yml --out "$POLICY_DIR"
export ATOM_CONFIG="$POLICY_DIR/atom.json"
export EXPERT_FILE="$POLICY_DIR/frozen_expert.pt"
```

生成的 `atom.json` 固定 checkpoint 的完整 SHA-256、原生 serving YAML 和
`policy_id=atom-v2-118_100000-norefiner-replan16-l2only-v1`。它沿用本模块无 KV 采集的 L2-only 协议、
关闭 Refiner、按 16 步重规划；更换这些设置时须使用新的策略标识和数据。
采集时通过同一个加载器取得原生 policy，再接入下文的 `record_raw_decision`：

```python
import os
from atom_confidence.judge import load_expert
from atom_confidence.policy import POLICY_ID
from atom_confidence.utils import AtomKVForward

expert = load_expert(os.environ["EXPERT_FILE"], "cpu", expected_policy_id=POLICY_ID)
policy = AtomKVForward.from_config(os.environ["ATOM_CONFIG"], expert, "cuda:0").policy
# 用这个 policy 和 expert 调用下文的 record_raw_decision，保留原生采集/执行/正式评分流程。
```

新数据写入独立的 100k 目录。旧 102 局 70k 数据、旧冻结专家和旧 Judge 不能改名为 100k；
读取器会校验清单、记录、策略标识及完整专家权重。以下训练、回放验收和在线测试使用同一配置：

```sh
MANIFEST=/oss/myx/DATA/confidence/train_noKV_latent_100k/mc_manifest.jsonl
python -m atom_confidence.debug_replay --manifest "$MANIFEST" --atom-config "$ATOM_CONFIG" \
    --expert-file "$EXPERT_FILE" --device cuda:0 --report replay-100k.jsonl
python -m atom_confidence.train --manifest "$MANIFEST" --atom-config "$ATOM_CONFIG" \
    --expert-file "$EXPERT_FILE" --no-direct-kv --device cuda:0 --epochs 5 --out atom-100k-mc-001
python -m atom_confidence.serve --atom-config "$ATOM_CONFIG" --expert-file "$EXPERT_FILE" \
    --judge-file /oss/myx/MODELS/confidence/atom-100k-mc-001/best.pt --device cuda:0
```

训练产物只写北京 `/oss/myx/MODELS/confidence/`，对应 `oss://stellaredge-bj/myx/MODELS/confidence/`。
在线服务同时核对配置的完整模型哈希、从实际模型导出的专家投影、Judge 保存的专家文件哈希。
使用 [`configs/atom-100k-judge.json`](../../configs/atom-100k-judge.json) 进行 Auriga 联调。先用
`task_plan.l2_subtasks` 登记目标，再用 `l2_id` 委托当前 L2，省略 L1 动作。初始阈值为 `0.0`，
先记录分数，再用新的 100k 验证数据选择接管阈值。
`serve_70k`、旧配置中的 `0.852/0.898` 阈值和 step-8000 权重只供历史复现。

每个 Atom 决策点生成一个 `q_l2`。它估计在当前剩余步数内，执行这次候选动作块约定的前缀、随后持续使用同一 Atom 策略，完成当前 L2 子任务的概率。该数值只对训练数据所用的 checkpoint、指令与记忆格式、Refiner、动作后处理、执行前缀和任务时限有解释力。

## 选择 Judge 模型

训练和在线服务共用 `--judge-model`。两个分支都冻结 Atom，训练共享 token、每层 6 组 LoRA 和读出头。
两者都按纯 Atom 的当前 L2 最终成败做 MC 监督，推理时返回 `q_l2 = sigmoid(z)`。

| 参数值 | 每个 full-attention 层如何读取 KV | 读出头 |
| --- | --- | --- |
| `mc`（训练默认） | 一次注意力读取所有可见 KV 和自身 KV | token 投影、展平的归一化动作和 `log1p(remaining_steps)` 拼接后送入 MLP |
| `judge-cross` | 先读图像、视频、动作和自身 KV，再用更新后的 token 交叉读取上下文 KV，最后过 FFN | 仅末层 token，依次经过 LayerNorm、Linear、SiLU、Linear，输出标量 |

在上文配置好 `MANIFEST`、`ATOM_CONFIG` 和 `EXPERT_FILE` 后，训练并启动新分支的示例为

```sh
python -m atom_confidence.train --judge-model judge-cross --no-direct-kv \
    --manifest "$MANIFEST" --atom-config "$ATOM_CONFIG" --expert-file "$EXPERT_FILE" \
    --device cuda:0 --out atom-100k-cross-001
python -m atom_confidence.serve --judge-model judge-cross --atom-config "$ATOM_CONFIG" \
    --expert-file "$EXPERT_FILE" --judge-file /oss/myx/MODELS/confidence/atom-100k-cross-001/best.pt \
    --device cuda:0
```

所有新 checkpoint 都保存顶层字段 `judge_model`。服务省略参数时从权重自动识别，旧权重默认按 `mc` 加载。
指定值与权重不符时，服务会在加载 Atom 前报错。切换架构需使用对应分支训练的权重，两个分支可复用同一份冻结专家导出。
请分别在留出集校准接管阈值。历史 `serve_70k` 仍只服务其固定的旧权重。

### judge-cross 的输入和移植差异

- 重新运行上文的 `install_atom_hooks ... --apply`，重启使用该源码的进程。采集、原始重放和在线服务使用相同的钩子。
  已有 `raw_record` 可在重放时重建分组，不必为新增字段重新执行仿真。
- 新的 `record` 额外保存布尔张量 `context_mask[S]`，按与 KV 相同的顺序去掉 padding。
  `True` 对应当前 L2、本体状态及其余非视觉、非动作位置（含格式标记），`False` 对应图像、视频或动作。
  该分组由 Atom 的原始 token ID 和动作掩码产生。训练、验证和服务都校验长度以及两组非空。
- 旧 KV 缓存缺少掩码时，`mc` 仍可直接使用。`judge-cross` 需要同一决策的 `raw_record` 和 `--atom-config`
  才能自动重放。两种来源都缺少必要信息时会报告具体决策。掩码类型或长度错误时直接报错。
- JiL 的 Kairos 有独立的交叉注意力权重。Atom 版在所有已导出的全注意力层上复用冻结的 Q/O 投影和原生上下文 K/V。
  第二次读取先对更新后的 token 做 RMSNorm，再做门控 GQA 和残差相加，不加 LoRA 或自身 KV。
  仍使用 Atom 的采样条件和 SwiGLU，没有额外构造线性注意力层的 KV。动作和步数保留在决策协议中供配对校验。
  `judge-cross` 选择网络结构，与 JiL 的跨折 TD 训练选项相互独立。本训练入口仅提供 MC。

## Review 路径

| 入口 | 核对内容 |
| --- | --- |
| [judge.py](judge.py) | 一个可学习向量 `j0`，每个 full-attention 动作层的 token 专用 LoRA、成功读出头。优化器只持有 Judge 参数。 |
| [wallx.py](wallx.py) 与 [Atom v2 采集安装器](install_atom_hooks.py) | 从已加载的动作专家导出冻结权重，从同一次推理取得最后一次动作计算的可见 KV、时间条件、最终归一化动作块。 |
| [train.py](train.py) | 将纯 Atom 本次 L2 执行的正式成败用作每个已执行决策的 MC 标签，用 `BCEWithLogits` 优化一个 logit。 |
| [客户端](../../auriga/runtime/policy/policy_workers/xpolicylab_ws_client.py) 与 [委托循环](../../auriga/runtime/policy/delegation.py) | 传递正式剩余 native steps 和概率，低于阈值时结束当前委托并将控制权交回 Auriga。 |

### 模型输入和输出

- 上下文来自 Atom 本身收到的当前 L2 原文、相机、本体与因果记忆。Judge 读取它们和当前候选动作在冻结动作专家中产生的 KV。每层输入形状为 `[KV heads, 有效 token 数, head_dim]`，键已经过原生 RoPE，padding 在记录时去除。
- `j0` 在各个 full-attention 层读取 KV 与自身的 KV。用原动作专家的 Q/K/V/O 和门控 MLP 权重，加上专属 LoRA 增量。冻结网络的动作 token 看不到 `j0`。只有 `mc` 读出头同时接收最终归一化动作 `[horizon, action_dim]` 和 `log1p(剩余 native steps)`。
- 每个输入对应一个 logit。服务端做一次 sigmoid，返回浮点 `q_l2`。训练集和验证集按任务实例分组。验证以 `q_l2 >= 0.5` 预测成功，输出预测准确率、混淆矩阵、成功/失败召回率，同时记录 BCE、Brier 和按 L2 实例等权的 10-bin ECE。最优 checkpoint 按 `val_accuracy_at_0_5` 最大值选择，相同准确率保留先前版本。

### 当前支持的模型路径

当前适配对应 Atom v2 的单观测 Qwen3.5 flow 策略，已对照团队的 `feat/atom-v2-unified` 分支。采集覆盖 cached prefill、postfix 和普通 uncached flow。最终归一化候选在可选夹爪解码及 Refiner 完成后取得。带 RTC 前缀固定的决策会报错。旧的公开 Wall-X cached sampler 继续使用单独的 `wallx-cached-sampler.patch`。

## 在 Atom 环境导出与记录

将 Auriga 的 `services` 加入 Atom 进程的 `PYTHONPATH`。在加载模型前执行以下命令。第一条校验本地源码，第二条将采集调用安装到这份 checkout。两条命令都核对采样器和 attention 文件的版本。

```sh
python -m atom_confidence.install_atom_hooks /path/to/Atom
python -m atom_confidence.install_atom_hooks /path/to/Atom --apply
```

`policy` 是已加载 checkpoint 的单观测 Atom RoboDojo policy。每个固定策略及执行协议只导出一次权重。数据采集和评分在服务原有的锁与推理线程内运行。`infer_policy` 依次调用原生的 `update_obs` 和 `get_action`，保留服务的动作与记忆回包。

```python
import torch
from atom_confidence.wallx import capture_decision, export_policy_expert, infer_policy, write_decision

expert = export_policy_expert(policy, policy_id=policy_id)
torch.save(expert, frozen_expert_path)
observation = dict(observation, instruction=subtask, sub_tasks=[subtask], omit_global_task=True)
with capture_decision(expert, remaining_steps, observation) as capture:
    response = infer_policy(policy, observation)
write_decision(decision_path, capture, episode_id=episode_id, subtask_id=subtask_id, index=decision_index)
```

只在一次 L2 执行有正式结果后将其列入训练清单。每行一个 L2 实例；决策索引在父 episode 内唯一，按本次 L2 的执行顺序列出，路径相对于清单。`case_id` 对同一 task、variant、layout、seed 的重复尝试使用同一个值。验证日志列出成功 L2 实例数，可以核对两类结果的覆盖。截断后结局未知、发生人工或 Auriga 接管、候选未获执行的记录不能提供该 MC 标签。缓存包含每层 KV，磁盘配额应先按一条真实 episode 的实际大小估算。

```json
{"episode_id":"example-01","case_id":"taskA/variant0/layout2/seed17","split":"train","policy_id":"your-frozen-policy-protocol-id","controller":"atom_only","subtask_id":"s1","subtask":"Place the red apple in the basket.","scored_subtask":true,"subtask_success":true,"decisions":[{"index":0,"record":"example-01/0.pt"},{"index":1,"record":"example-01/1.pt"}]}
```

## 训练与推理

### 选择数据读取方式

训练和验证按每条决策选择数据来源，同一清单可以混用两种记录。省略参数或传
`--no-direct-kv false` 时优先读 `record` 中的 KV；缺少文件、KV 或其他必需输入时改用 `raw_record`。
单写 `--no-direct-kv` 或传 `--no-direct-kv true` 时优先重放 `raw_record`，即使同一条另有完整的 KV。
缺少重放文件、必需字段或 `--atom-config` 时改用完整的 `record`。两边都缺输入时，错误会标出具体决策。
已提供的记录身份、L2 指令、权重或 V1 候选校验失败时会直接报错。
每次验证输出的 `train_sources` 统计上一次验证以来的训练决策来源，`val_sources` 统计本次完整验证集的来源，`no_direct_kv` 记录请求的偏好。
第一次实际重放时才加载冻结 Atom；`atom_load_seconds` 单独记录本轮加载时间。
重放使用当前 L2 原文、该步观测、历史和采样状态调用冻结 Atom 的 `update_obs/get_action`。对新版记录，动作求解器直接从已存的 latent
完成最后一个 Euler 区间。同一 L2 下的多个决策各自生成 KV。
两种模式均返回 `atom-l2-decision-v1`，
包含同一次采样最终的 KV、时间条件、归一化动作块和决策前原生剩余步数。

用 [utils.py](utils.py) 的 `record_raw_decision` 包住采集端原来的推理调用。
它接收已加载的 policy、expert、完整 L2 请求、原生剩余步数，以及关键字参数
`device, path, episode_id, subtask_id, index`，返回原有动作回包。文件内保留三视角、
本体状态、因果记忆和推理前 CPU/CUDA RNG。采集端写入 `atom-l2-request-v2`：

| 每次决策新增字段 | 含义 |
| --- | --- |
| `entering_action` | 最后一个 Euler 区间起点的动作 latent，原生浮点精度，含单样本维度 `[1, horizon, action_dim]`。只复制这一帧张量到 CPU。 |
| `flow_times` | 本次原生去噪时间网格（一维，无物理时间单位）。末两个值确定重放的起止时刻。 |
| `flow_route` | 本次使用的动作采样器路径，取 `cached` 或 `uncached`。 |

完整候选动作只在内存中返回给执行端。重放时保留原采样状态，供原生初始噪声和无效动作维的速度使用。
cached 路径先重建观测前缀缓存；若本来只有一个区间，就在这次 prefill 中完成唯一的更新。
夹爪解码及 Refiner 仍按原配置执行，Judge 读取最后一次动作计算的 KV、时间条件和最终归一化候选。
采集端和训练端的 Atom 都须安装上文新版钩子；安装器支持升级已装的旧版。
确认执行并取得该 L2 的正式结果后，才把请求列入清单。例如
`{"index":0,"raw_record":"requests/ep1/0.pt","remaining_steps":400}`。
已有 `atom-l2-request-v1` 继续从初始噪声完整重放并核对原候选。缓存 KV 的 `record` 继续走原读取方式。
只有最终动作或 KV 的历史包缺少最后一步的输入，不能直接改名转为新版记录。

模型环境中先安装上文列出的采集钩子。`--atom-config` 是 JSON，包含与清单一致的
`policy_id` 及 `policy` 对象，其字段对应原服务的 `RoboDojoPolicyConfig`
（含 `checkpoint_path, train_config_path, norm_key` 及实际服务的采样和预处理选项）。
相对路径从该 JSON 所在目录解析。可用顶层 `checkpoint_sha256` 固定完整单文件权重，加载前按字节校验。
部署使用显式记忆覆盖项时，在 `memory` 中给出相同的
`short_term, capacity` 等配置。训练器加载完整 Atom 一次，并逐层比对冻结专家。
例如在仅暴露物理 GPU 3、4 的进程中，以下命令分别将 Atom 和 Judge 放在第一、第二张可见卡上。

```sh
CUDA_VISIBLE_DEVICES=3,4 PYTHONPATH=services python -m atom_confidence.train \
    --no-direct-kv --atom-config /data/atom-policy.json --atom-device cuda:0 --device cuda:1 \
    --manifest /data/manifest.jsonl --expert-file /data/frozen_expert.pt --out raw-001 --epochs 1
```

模型环境中从 Auriga 仓库根目录运行。MC 的所有 checkpoint 都写入北京挂载的 OSS 桶 `/oss/myx/MODELS/confidence/`。每次训练单独建一个子目录；省略 `--out` 时用 UTC 时间命名，指定 `--out atom-mc-001` 时就用该名字。也可传该根目录内的绝对路径。挂载不可用或指定目录已存在时，训练报错。

```sh
export PYTHONPATH="$PWD/services${PYTHONPATH:+:$PYTHONPATH}"
python -m atom_confidence.train --manifest /data/episodes.jsonl --expert-file /data/frozen.pt \
    --out atom-mc-001 --device cuda --rank 16 --alpha 32 --batch-size 32 --epochs 5
```

默认训练 5 个 epoch，每批 32 个决策，最后一个不足 32 的批次也更新一次。步数按全程 optimizer 更新次数计算。前 50 步线性预热，第 50 步达到峰值（默认 `--lr 1e-3`），之后按余弦衰减至峰值的 5%。整个训练不足 50 步时只执行相应的预热步数。

每个 epoch 结束时在清单的完整 `val` 划分上验证，epoch 内每 1000 步也验证；重合时只验证一次。即使全程不足 1000 步，5 个 epoch 也各自验证。训练跑满指定的 epoch。每次验证覆盖 `latest.pt`；`val_accuracy_at_0_5` 严格提高时更新 `best.pt`，BCE 只用于优化和诊断。每 5000 步另外保留 `step_5000.pt`、`step_10000.pt` 等独立快照。三种文件均包含 Judge 权重、配置、epoch、全局步数、学习率、验证指标、专家哈希和选模标准。

请用当前 L2 prompt 对应的决策记录和 L2 成败训练。服务启动时加载选定的 Judge 和同一策略的冻结导出。在服务器已有的**单观测推理处理函数**中，将原 `atom_infer(observation)` 调用替换为下例最后一行，保留原有锁、动作转换和回包，并透传 `q_l2`。该调用须包住实际执行模型 forward 的线程。

```python
from atom_confidence.judge import load_expert, load_judge
from functools import partial
from atom_confidence.wallx import infer_policy, infer_with_judge

expert = load_expert(frozen_expert_path, "cuda", expected_policy_id=active_policy_id)
judge = load_judge(best_checkpoint_path, expert, "cuda")
response = infer_with_judge(partial(infer_policy, policy), observation, judge, expert)
```

Auriga 的 `wall_oss.adapter` 设为 `atom`。`wall_oss.atom_mc_min_probability` 默认为 `null`。设为 `0` 可以记录评分；部署接管时填入用独立验证数据选出的阈值。评分请求使用 `atom_l2_mc_v1` 和已知整局剩余步数。客户端从委托或明确的 Sub Task 取得当前 L2，把原文写入 `instruction` 和单元素 `sub_tasks`，设置 `omit_global_task=true`。只有 L3、或同时下发 L1 动作时，评分请求报错。采集和部署使用相同的 L2 提示协议及对应 policy_id。有效 `q_l2` 大于等于阈值时继续原执行流程，低于阈值时返回 `atom_low_confidence`，该候选执行 0 行。启用后遇到缺分、非法概率或预算未知会返回 `policy_error`。这里接入的是 Auriga 现有委托循环；跨委托的恢复策略由现有 actor 决定。

## 收到数据后手动检查逐条重放误差

在 Atom 模型环境中，从 Auriga 仓库根目录运行。允许清单仅含一个 episode 或一个 split；验收只需要决策索引、策略、L2 指令和记录路径。每次指定一个新的报告文件。

```sh
PYTHONPATH=services python -m atom_confidence.debug_replay \
  --manifest /data/manifest.jsonl --atom-config /data/atom-policy.json \
  --expert-file /data/frozen_expert.pt --device cuda:0 --report replay-errors.jsonl
```

| 报告里的参考来源 | 比较内容 |
| --- | --- |
| `full_solve`（v2） | 同一决策做两次独立前向，每次恢复原观测及 RNG。第一次从头去噪，记录实际到达的末步 latent 和输出；第二次从文件中的 latent 接着算。报告比较两份 latent、最终归一化动作、时间条件以及每层 K/V。这能检验末步重放相对完整重算的误差。 |
| `recorded_candidate`（v1） | 完整重算的归一化动作与采集时落盘的原候选相比。 |
| `recorded_capture`（清单同时有 `record`） | 将同一决策的重放输出与采集时缓存的动作、时间条件和逐层 K/V 直接比较。只有 KV 而缺少 `raw_record` 的决策会报告无法重放。 |

每条 JSON 包含 `episode_id`、`subtask_id`、`index`、参考来源和各张量的最大绝对误差、平均绝对误差、RMSE、越界元素数。`max_at` 是最大绝对误差的张量坐标，从 0 开始；对最终动作，它给出 chunk 内的时间步和动作维度。逐元素标准为 `abs(重放值 − 参考值) <= atol + rtol * abs(参考值)`，默认 `--atol 1e-4 --rtol 1e-3`。比较发现形状不符、非有限值或超差时记为 `fail`，文件缺失和推理异常记为 `error`，继续检查下一条。最后一行汇总结果。全部通过时退出码为 0，空清单或有问题时为非零。此命令由操作者单独运行，训练启动时不会触发。

## 已归档的 Atom 自由重采样方案

取指定帧的三视角、本体状态、当前 L2 指令和决策前可用的记忆，用新的随机状态生成候选及其 KV。
这种样本可用于前向和测速。要提供 MC 标签，需实际执行新候选的约定前缀，由同一 Atom 继续完成本次
L2 并取得正式结果。当前训练入口的 `--no-direct-kv` 优先使用上面的原决策重放。

## 回归验证

```sh
PYTHONPATH=services python -m unittest discover -s services/atom_confidence -t services -v
mamba run -n Auriga python -m unittest discover -s tests -p 'test_atom_delegate.py'
# 下面使用安装了 msgpack、msgpack-numpy 和 websockets 的 policy-client 解释器。
python -m unittest discover -s tests -p 'test_atom_client.py'
```

评分会在 sigmoid 前拒绝非有限 logit。合成 fixture 覆盖这一检查、梯度、MC 标签、checkpoint 和读分协议。正式启用前，用团队 checkpoint 在同一观测、记忆和随机种子上逐项比较有无采集时的实际动作，再对比在线分数与落盘重放分数。真实校准和接管收益取决于独立的纯 Atom 与混合系统评测。
