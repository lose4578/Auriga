# Atom 的 L3 Monte Carlo Judge

每个 Atom 决策点生成一个 `q_l3`。它估计在当前剩余步数内，执行这次候选动作块约定的前缀、随后持续使用同一 Atom 策略，最终完成原始 L3 任务的概率。该数值只对训练数据所用的 checkpoint、指令与记忆格式、Refiner、动作后处理、执行前缀和任务时限有解释力。

## Review 路径

| 入口 | 核对内容 |
| --- | --- |
| [judge.py](judge.py) | 一个可学习向量 `j0`，每个 full-attention 动作层的 token 专用 LoRA、成功读出头。优化器只持有 Judge 参数。 |
| [wallx.py](wallx.py) 与 [采样器补丁](wallx-cached-sampler.patch) | 从已加载的动作专家导出冻结权重，从同一次推理取得最后一次动作计算的可见 KV、时间条件、最终归一化动作块。 |
| [train.py](train.py) | 将纯 Atom 整局的正式成败用作每个已执行决策的 MC 标签，用 `BCEWithLogits` 优化一个 logit。 |
| [客户端](../../auriga/runtime/policy/policy_workers/xpolicylab_ws_client.py) 与 [委托循环](../../auriga/runtime/policy/delegation.py) | 传递正式剩余 native steps 和概率，低于阈值时结束当前委托并将控制权交回 Auriga。 |

### 模型输入和输出

- 上下文来自 Atom 本身收到的可见 L3 指令、相机、本体与因果记忆。Judge 读取它们和当前候选动作在冻结动作专家中产生的 KV。每层输入形状为 `[KV heads, 有效 token 数, head_dim]`，键已经过原生 RoPE，padding 在记录时去除。
- `j0` 在各个 full-attention 层读取 KV 与自身的 KV。用原动作专家的 Q/K/V/O 和门控 MLP 权重，加上专属 LoRA 增量。冻结网络的动作 token 看不到 `j0`。读出头同时接收最终归一化动作 `[horizon, action_dim]` 和 `log1p(剩余 native steps)`。
- 每个输入对应一个 logit。服务端做一次 sigmoid，返回浮点 `q_l3`。训练集和验证集按任务实例分组，验证输出 decision BCE、Brier 和按 episode 等权的 10-bin ECE。最优 checkpoint 按验证 BCE 选择。

### 当前支持的模型路径

本适配按公开 Wall-X Qwen3.5 MoT 的单样本 cached sampler 编写，对应 `starrick/memory-refiner@70009767`。只读分支经过 full-attention 层。原模型的线性注意力层仍参与生成候选。开启 Refiner 时，导出 twin 权重，采集最后一次 Refiner 计算。代码会检查采样层次顺序、base/refiner 是否匹配和动作维度。与 JiL 的 Kairos 实现相比，这一版增加了最终动作与预算读出。团队 StellarVLA-Atom 服务端仍需核对模型类、cached sampler、最终候选和回包入口。[参考采样器](https://github.com/StarrickLiu/wall-x/blob/70009767adb752006c317ba882ac085167a06c19/wall_x/model/qact/qwen3_5/qwen3_5_inference_mixin.py)

## 在 Atom 环境导出与记录

使用模型环境的 PyTorch 2.5 或更高版本。将本仓的 `services` 放在该进程的 `PYTHONPATH` 上。在匹配的模型仓运行 `git apply --check /path/to/Auriga/services/atom_confidence/wallx-cached-sampler.patch`，核对后再应用。补丁在 prefill、每个 postfix 和最终候选三个位置关联请求，在 full-attention 原生内核执行前读取 KV。其他模型版本需确认这些位置和张量语义。

以下示例中的 `vla` 指已加载 checkpoint 的原模型。导出在原模型完成加载且位于常规权重状态时执行一次。`policy_id` 应由实际 checkpoint 标识、代码版本和执行协议共同生成，记录在每条轨迹和服务配置里。

```python
import torch
from atom_confidence.wallx import capture_decision, export_expert, write_decision

expert = export_expert(vla.model.language_model.layers, policy_id=policy_id, refiner=use_refiner)
torch.save(expert, frozen_expert_path)
# 在纯 Atom runner 的单次决策中，remaining_steps 取整局剩余的原生控制步数。
with capture_decision(expert, remaining_steps) as capture:
    response = atom_infer(observation)
# 将本记录和实际执行的候选关联。episode 结束后只索引有效并执行的决策。
write_decision(decision_path, capture, episode_id=episode_id, index=decision_index)
```

只在 episode 有正式 L3 结果后发布清单。每行一个 episode，`decisions` 按执行顺序从索引 0 开始，路径相对于清单。`case_id` 对同一 task、variant、layout、seed 的重复尝试使用同一个值。验证日志列出成功 episode 数，可以核对两类结果的覆盖。截断后结局未知、发生人工或 Auriga 接管、候选未获执行的记录不能提供该 MC 标签。缓存包含每层 KV，磁盘配额应先按一条真实 episode 的实际大小估算。

```json
{"episode_id":"example-01","case_id":"taskA/variant0/layout2/seed17","split":"train","policy_id":"your-frozen-policy-protocol-id","controller":"atom_only","scored_episode":true,"task_success":true,"decisions":["example-01/0.pt","example-01/1.pt"]}
```

## 训练与推理

模型环境中从 Auriga 仓库根目录运行，`--out` 指向新的运行目录。

```sh
export PYTHONPATH="$PWD/services${PYTHONPATH:+:$PYTHONPATH}"
python -m atom_confidence.train --manifest /data/episodes.jsonl --expert-file /data/frozen.pt \
    --out /runs/atom-mc-001 --device cuda --rank 16 --alpha 32 --batch-size 8 --epochs 5
```

训练只产出 Judge 权重 `best.pt` 及其配置与验证指标。服务启动时加载 Judge 和同一策略的冻结导出。在服务器已有的**单观测推理处理函数**中，将原 `atom_infer(observation)` 调用替换为下例最后一行，保留原有锁、动作转换和回包，并透传 `q_l3`。该调用须包住实际执行模型 forward 的线程。

```python
from atom_confidence.judge import load_expert, load_judge
from atom_confidence.wallx import infer_with_judge

expert = load_expert(frozen_expert_path, "cuda", expected_policy_id=active_policy_id)
judge = load_judge(best_checkpoint_path, expert, "cuda")
response = infer_with_judge(atom_infer, observation, judge, expert)
```

Auriga 的 `wall_oss.adapter` 设为 `atom`。`wall_oss.atom_mc_min_probability` 默认为 `null`。设为 `0` 可以记录评分；部署接管时填入用独立验证数据选出的阈值。请求必须包含实际 L3 和已知整局剩余步数。有效 `q_l3` 大于等于阈值时继续原执行流程，低于阈值时返回 `atom_low_confidence`，该候选执行 0 行。启用后遇到缺分、非法概率或预算未知会返回 `policy_error`。这里接入的是 Auriga 现有委托循环；跨委托的恢复策略由现有 actor 决定。

## 回归验证

```sh
PYTHONPATH=services python -m unittest -v atom_confidence.test_mc atom_confidence.test_diagram
mamba run -n Auriga python -m unittest discover -s tests -p 'test_atom_delegate.py'
# 下面使用安装了 msgpack、msgpack-numpy 和 websockets 的 policy-client 解释器。
python -m unittest discover -s tests -p 'test_atom_client.py'
```

评分会在 sigmoid 前拒绝非有限 logit。合成 fixture 覆盖这一检查、梯度、MC 标签、checkpoint 和读分协议。正式启用前，用团队 checkpoint 在同一观测、记忆和随机种子上逐项比较有无采集时的实际动作，再对比在线分数与落盘重放分数。真实校准和接管收益取决于独立的纯 Atom 与混合系统评测。
