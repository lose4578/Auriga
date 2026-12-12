# 历史 70k KV Judge 与 Atom/Auriga 联调记录

当前 100k 采集、训练和测试共用 `118_100000` 配置和重新导出的冻结专家。请按 [100k 工作流](README.md#bjgpu-上的-100k-工作流)运行 `atom_confidence.prepare` 和 `atom_confidence.serve`。本页的 70k 权重、参考分数和阈值用于原配置复现。

Judge 跑在 **Atom 推理进程**。Auriga 委托一个 L2 后，Atom 生成候选动作块，Judge 在同一次前向上读取 KV 并给出 `q_l2`。Atom 通过原 WebSocket 在动作旁返回这个分数。Auriga 在提交执行前比较阈值，决定执行候选前缀，还是把当前观测交回 actor。

`q_l2` 估计的是执行当前候选的约定前缀、随后由同一 Atom 策略继续时，当前 L2 在可用控制步数内完成的概率。训练文件里的 KV 到此完成了训练用途，在线评分直接读取服务内存中的 KV。

```mermaid
flowchart LR
    A["Auriga 委托当前 L2"] -->|"原生观测、任务层级、记忆、剩余步数"| B["Atom 生成候选"]
    B -->|"同一次推理的最终 KV、时间条件、归一化候选"| J["L2 Judge"]
    B --> R["同一条 infer_result"]
    J -->|"q_l2"| R
    R --> G{"Auriga 检查 q_l2"}
    G -->|"大于等于阈值"| E["执行约定前缀，按新观测重规划"]
    G -->|"低于阈值"| H["本候选执行 0 行，交回 Auriga actor"]
```

## 1. 取本次训练的两份权重

在 Atom 服务机器上准备北京 KV 训练产物。使用 70k 服务入口时，选择固定的 step 8000 Judge 文件和对应的冻结专家导出。独立联调其他 checkpoint 时，记录实际加载的 `global_step` 和文件哈希，因为训练中的 `best.pt` 会随验证 BCE 改善而更新。

| 文件 | 需要准备的产物 | 服务里的用途 |
| --- | --- | --- |
| Judge | step 8000 的 checkpoint | 包含 `j0`、LoRA、读出头和构造参数 |
| 冻结专家 | 采集时的 `frozen_expert.pt` | 提供 Judge 复用的 Atom 投影及归一化权重，SHA-256 为 `e4dd944702b79eae9ea710008fd828eccf6b1741f437bc35bd8d5b051a990bf8` |

这批 KV 的 `policy_id` 是 `atom-v2-4452-172_70000-norefiner-replan16-l3l2l1-gptlevels-v1`。Atom 服务使用相应的 `172_70000` 策略、关闭 Refiner、按 16 步重规划，并沿用采集时的层级提示与记忆配置。

在 Atom 的 Python 环境设置路径。下面的变量仅供本页代码读取。

```sh
export AURIGA_ROOT=/path/to/Auriga
export ATOM_ROOT=/path/to/StellarVLA-Atom
export PYTHONPATH="$AURIGA_ROOT/services${PYTHONPATH:+:$PYTHONPATH}"
export JUDGE_FILE=/path/to/step-8000-judge.pt
export EXPERT_FILE=/path/to/frozen_expert.pt
sha256sum "$JUDGE_FILE" "$EXPERT_FILE"
python -m atom_confidence.install_atom_hooks "$ATOM_ROOT"
```

最后一条检查实际运行的 Atom checkout。如果输出 `hooks can be installed`，在该 checkout 执行 `python -m atom_confidence.install_atom_hooks "$ATOM_ROOT" --apply` 后再启动服务。[安装器](install_atom_hooks.py)

## 2. 在 Atom 返回动作前打分

北京 KV 快照使用 GPT 提供的任务层级，预测目标是当前 L2。70k 预设使用 `atom_mc_prompt: "as_sent"`，服务入口对每个候选打分并校验两份权重。启动参数见 [70k 配置说明](../../docs/development/configuration.md#atom-70k-with-the-step-8000-l2-judge)。也可以按下表在自有服务中复用这套协议。

| 接点 | 北京 KV 版本的接法 |
| --- | --- |
| Auriga，`AtomSession.infer` | 评分时保留这次实际发送的 L3、当前 L2、可选 L1 和原有的 `omit_global_task` 设置。确认 `sub_tasks` 只有一个当前 L2，再附加 `atom_l2_mc_v1={"remaining_steps": N, "prompt": "as_sent"}`。其中 `N` 是本次决策前整局剩余的 native steps。 |
| Atom，`capture_decision` | `infer_with_judge` 按请求的 `prompt` 选择校验规则，从单元素 `sub_tasks` 取当前 L2。策略接收去掉评分元数据后的原生观测。已有 L2-only 权重沿用默认的 `l2_only` 模式。 |

例如 actor 给出的 L3 是 “Store the laptop and headphones.”，当前 L2 是 “Close the laptop lid.”。沿用该次普通请求里的 `instruction` 和 `sub_tasks`，若该次调用还提供了 L1，也原样透传。评分协议只在原请求上增加下面的字段；响应中的 `q_l2` 与 `actions`、`atom_memory_v1` 同级。此处的步数与概率仅示意字段位置。

```text
infer.payload.observation.atom_l2_mc_v1 = {"remaining_steps": 144, "prompt": "as_sent"}
infer_result.payload.q_l2              = 0.81
```

**在自有服务中加载一次。** 在 Atom 创建好 `policy` 和 `PolicyServer` 后、开始处理请求前执行。这里的 `active_policy_id` 取自部署所选的 Atom 策略与提示配置；本版预期值见第 1 节。北京训练产物在 MC checkpoint 中保存了 `expert_sha256`，可以在启动时核对。使用 [70k 服务入口](serve_70k.py) 时，由入口完成这一步和下一段的请求评分。

```python
import os
import torch
from atom_confidence.judge import load_expert, load_judge

device = "cuda:0"  # 当前 Atom worker 使用的设备
expert = load_expert(os.environ["EXPERT_FILE"], device, expected_policy_id=active_policy_id)
metadata = torch.load(os.environ["JUDGE_FILE"], map_location="cpu", weights_only=True)
if metadata["expert_sha256"] != expert["file_sha256"]:
    raise ValueError("Judge and frozen expert came from different exports")
server.mc_expert = expert
server.mc_judge = load_judge(os.environ["JUDGE_FILE"], expert, device)
print("L2 Judge", expert["policy_id"], "step", metadata["global_step"])
```

**每个决策评分一次。** 在 Atom 的 `wall_x/serving/robodojo/server.py`，单观测入口是 `PolicyServer._handle_infer`。在已有模型锁内，用下面的函数体替换同步分支 `run_legacy_infer` 的内容，沿用原来的 `await self._run_sync(run_legacy_infer)` 和回包逻辑。这样采集上下文、`update_obs` 和 `get_action` 位于同一推理线程。以下调用使用上一表已对齐该策略的 `capture_decision`。

```python
from functools import partial
from atom_confidence.wallx import infer_policy, infer_with_judge

def run_legacy_infer():
    return infer_with_judge(
        partial(infer_policy, self.model), observation, self.mc_judge, self.mc_expert
    )
```

如果部署的是**当时采集北京 KV 的服务**，且已有本次前向的 `capture["sample"]`，接点更短。在单观测处理函数中，用评分请求传入的 `remaining_steps` 建立本次 capture，在得到原生 `response` 的位置直接打分。这条路径复用采集时的提示和候选，Auriga 侧仍按上表保留原请求层级。

```python
from atom_confidence.wallx import score_response
if "atom_l2_mc_v1" in observation:  # observation 指原始线上请求
    return score_response(response, self.mc_judge, self.mc_expert, capture)
return response
```

返回值保留 `actions` 和 `atom_memory_v1`，并在 **同一层 payload** 加上 Python 浮点数 `q_l2`。Judge 看到的是最后一次动作计算的可见 KV、时间条件、最终归一化的 `[32, 26]` 候选和剩余步数。`score_response` 已做一次 sigmoid，Auriga 直接使用概率。[在线评分实现](wallx.py) · [模型输入和读出](judge.py)

## 3. 在 Auriga 先看分数，再启用接管

从 [70k 预设](../../configs/atom-70k-judge8000.json) 启动，或在现有可运行的 RoboDojo + Atom 分层委托配置里合入以下字段。将 `server_url` 换成上一步的服务地址，并清除 `atom_mc_task_thresholds`，以便对所有任务只读分数。若配置了多个 `server_urls`，各实例加载同一版本的 Judge。

```json
{
  "features": {"wall_oss": true},
  "wall_oss": {
    "adapter": "atom",
    "server_url": "ws://atom-host:8000",
    "replan_steps": 16,
    "atom_mc_prompt": "as_sent",
    "atom_mc_min_probability": 0.0
  }
}
```

| `atom_mc_min_probability` | 一个候选动作块的处理结果 |
| --- | --- |
| `null` | 关闭评分请求，同时把服务切回普通 Atom 端点。70k Judge 专用端点要求每个候选都携带评分请求。 |
| `0.0` | 每个有当前 L2 的评分请求都要求返回有限的 `q_l2 ∈ [0,1]`。所有有效分数继续走原执行流程，可在 `policy_prediction` 工件的 `prediction.q_l2` 查看。 |
| 验证集选定的 `τ` | `q_l2 >= τ` 时继续执行约定前缀；`q_l2 < τ` 时，本候选 `executed_rows=0`，委托回执的 `stop_reason="atom_low_confidence"`，由 Auriga actor 根据最新观测决定下一步。先前已执行的块照常计入步数。 |

恢复 70k 预设后，默认阈值为 0.852，`pack_objects_into_box` 为 0.898。评分开启时，缺分、分数越界或原生剩余预算未知会以 `policy_error` 结束当前委托。离线报告里的 0.5 是分类评估用的阈值；接管阈值可按验证集上的误接管率和漏接管率选取。[阈值配置](../../auriga/core/config.py) · [执行前的判断与回执](../../auriga/runtime/policy/delegation.py)

## 4. 联调时验收同一个候选

1. 先离线复算一条已知决策。北京 step 2,000 的 Judge（SHA-256 `69a19da5a16e6cd753fb52514cb249bf29d75c2420af734226f6fb63eed74fee`）对 `f3-store_laptop_and_headphones-s1076-a0 / s2 / 6`、指令 “Close the laptop lid.” 的参考值为 **0.9447**（四舍五入）。选择其他 checkpoint 时，用该版本重算参考分。
2. 在线用 `τ=0.0` 跑一次 L2，取同次前向生成的 sample，按下例复算，比较同一候选在线与离线的分数。用 `episode_id / subtask_id / index`、Judge 哈希和 `remaining_steps` 对齐。请求里的层级文本和记忆也应与关闭评分时一致；比较候选动作时固定观测、记忆和随机状态。
3. 验证执行边界。用已知分数或委托测试夹具分别覆盖 `q_l2 >= τ` 和 `q_l2 < τ`。核对后者的回执及原生执行步数，确保当前候选贡献 0 步、控制回到 actor。[委托测试](../../tests/test_atom_delegate.py) · [WebSocket 客户端测试](../../tests/test_atom_client.py)

离线命令在第 1 节的环境中运行，以训练清单里该决策的 `record` 文件为输入。

```sh
export DECISION_FILE=/path/to/captures/f3-store_laptop_and_headphones-s1076-a0/6.pt
python - <<'PY'
import os
import torch
from atom_confidence.judge import load_expert, load_judge
from atom_confidence.wallx import score_response

sample = torch.load(os.environ["DECISION_FILE"], map_location="cpu", weights_only=True)
expert = load_expert(os.environ["EXPERT_FILE"], "cpu", expected_policy_id=sample["policy_id"])
judge = load_judge(os.environ["JUDGE_FILE"], expert, "cpu")
print(score_response({}, judge, expert, {"sample": sample})["q_l2"])
PY
```
