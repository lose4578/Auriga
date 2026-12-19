<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/auriga-lockup-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/auriga-lockup-light.svg" />
  <img src="docs/assets/auriga-lockup-light.svg" alt="Auriga" width="320" />
</picture>

<p><b>面向具身操作的智能体执行框架（Agent Harness for Embodied Manipulation）</b></p>

[![Project Page](https://img.shields.io/badge/Project%20Page-auriga.stelledge.com-0A66C2.svg)](https://auriga.stelledge.com/)
[![Demo](https://img.shields.io/badge/Demo-Videos%20%26%20Rollouts-008080.svg)](https://auriga.stelledge.com/demos.html)
[![Paper](https://img.shields.io/badge/Paper-arXiv-B31B1B.svg)](https://arxiv.org/abs/2611.01112)
[![Papers with Code: RoboDojo](https://paperswithcode.co/api/v1/papers/2611.01112/leaderboard-badge.svg?eval=47675&live=1)](https://paperswithcode.co/api/v1/papers/2611.01112/leaderboard-badge-link?eval=47675)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md) · [技术报告 (PDF)](docs/Auriga-Technical-Report.pdf) · [演示视频 (Demo)](https://auriga.stelledge.com/demos.html) · [文档索引](docs/README.md) · [开发约定](AGENTS.md) · [参与贡献](CONTRIBUTING.md) · [引用](#-引用)

</div>

---

**Auriga** 是面向具身机器人操作的智能体执行框架（agent harness）。模型在持续的智能体会话中——Codex（默认）、Claude Code 或 OpenCode——查看相机图像和机器人状态、制定计划、调用工具、编写并审批小程序、控制机器人；Harness 负责执行边界、运行状态和证据记录。当前默认运行环境是 [RoboDojo](https://robodojo-benchmark.com/) 仿真基准与双臂 **ARX X5**。另有两个基准拥有各自的后端：**RoboCasa365** 厨房任务（Target50，PandaOmron 移动机械臂，运行在 Auriga 自管的 MuJoCo worker 中）与基于 GenieSim CoRobot 协议的 **RoboColiseum 2.0 Season II**（G2、G1、ARX、Agilex 与 Wuji 等本体，支持本地运行与托管榜单任务）。

不同于为特定任务编写固定脚本或直接交给开环策略，Auriga 的核心思路是**由模型主导决策，由 Harness 提供与具体任务无关的闭环感知与执行边界**：
- **先推演再执行**：模型通过标定多视角几何与三维点云定位目标，在仿真暂停状态下预览双臂多阶段候选轨迹，确认无误后再真正驱动机械臂。
- **单入口闭环与原位恢复**：所有物理动作统一经过 `Harness.execute`，执行中实时校验阶段到位容差与夹爪门禁；一旦发生卡阻或抓空滑脱即刻暂停，并返回最新画面与实测残差回执，让模型在当前状态下直接修正恢复。

<p align="center">
  <img src="docs/assets/auriga-teaser.png" alt="Auriga 单局闭环操作概览" width="100%" />
</p>

---

## 架构与运行流程

<p align="center">
  <img src="docs/assets/auriga-overview.png" alt="Auriga 系统架构与闭环流程" width="100%" />
</p>

一次运行围绕 **观察 → 判断 → 行动 → 反馈** 循环展开：
1. 首次物理动作前，模型提交简短的任务计划（`task_plan`）。
2. `robot_action(action="preview")` 先整批预览各阶段（单/双臂运动、夹爪动作、依赖关系、可选观察检查点），不推进仿真世界。
3. `robot_action(action="execute", plan_id=...)` 按 `plan_id` 经 [`Harness.execute`](auriga/runtime/harness.py) 执行同一缓存计划，并实时监控到位容差与夹爪门禁。
4. RoboDojo 中模型思考期间物理世界保持暂停，仅通过动作或显式 `robot_wait` 推进时间。任务分数来自原生 evaluator，不采信模型自报。

**后端。** `backend.environment` 选择运行环境：`robodojo`（默认；Isaac Sim、双臂 ARX X5）、`robocasa`（RoboCasa365 厨房；仅在 `robot_action` 执行期间推进，回合在原生成功判定或官方逐任务 horizon 处结束）或 `robocoliseum`（官方 GenieSim CoRobot 策略端点；仿真器、任务推进与评分均由 GenieSim 负责）。各后端的差异以事实的形式声明在后端类上，Workbench、Harness、智能体会话、队列与评分通过 [`robot/backends/factory.py`](auriga/robot/backends/factory.py) 读取。所有物理动作仍经过 `Harness.execute`。

---

## 基准结果

### RoboDojo

在 [RoboDojo](https://robodojo-benchmark.com/) 42 个任务上的五个能力维度平均得分（Score, 0–100）与总成功率（SR）对比：

| 方法 | 类型 | 平均 (Score / SR) | Generalization | Precision | Long-Horizon | Memory | Open |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| WALL-OSS-1.0-lite | VLA | 42.6 / 35.0% | 46.7 | 38.2 | 49.9 | 57.4 | 20.8 |
| GO-3 Nano Preview | Agent + WAM | 61.9 / 56.4% | 36.5 | **78.7** | **68.2** | 64.5 | 61.7 |
| RoboProbe *(参考基线)* | Agent | 29.0 / 22.5% | 33.4 | 12.7 | 21.5 | 43.0 | 34.4 |
| HexaShell-Preview | Agent | 53.2 / 46.9% | 39.2 | 41.3 | 42.9 | 84.5 | 58.0 |
| PyRUA-Lean | Agent | 55.3 / 50.4% | 48.3 | 44.8 | 54.3 | 68.4 | 60.6 |
| **Auriga (Ours)** | **Agent** | **64.0 / 57.7%** | **52.9** | 46.3 | 62.1 | **93.4** | **65.4** |

### RoboCasa365 Target50

两个结果在不同条件下测得，**不能直接比较**：技术报告条件没有步数限制，并在回合中向 actor 提供真值任务反馈；榜单合规条件强制官方逐任务步数上限，不提供成功信号；两者在相机、沙箱、模型路由、仿真栈、面板和选取规则上也不同（见 [步数限制](docs/development/robocasa.md#step-limits)）。

| 条件 | Cell | 步数限制 | 成功率 | Atomic | Composite-Seen | Composite-Unseen |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 技术报告（[`configs/robocasa-report.json`](configs/robocasa-report.json)） | 50 个任务 × seed 1–50（2,500） | 无 | **71.8%**（1,794 / 2,500）¹ | 92.9% | 60.5% | 59.25% |
| 榜单合规（[`configs/robocasa-dev.json`](configs/robocasa-dev.json)） | `partition-t340`（340） | 官方逐任务 horizon | **62.0%** 任务加权（220 / 340）² | 72.2% | 53.8% | 58.8% |

¹ 由技术报告所用的冻结 v1 包测得，该包不公开；[`configs/robocasa-report.json`](configs/robocasa-report.json) 复现其模型可见行为（启动载荷、续轮与 worker 回复，逐字节核对）。按该次评测的记录，98 个指定的 Composite-Seen cell 采用其重跑结果。模型 `gpt-6-astra`，推理档位 `high`，每回合 100 次完成的模型响应；每个结果都附带实时任务谓词和成功标志，回合在 stage 程序结束时首次读到成功即结束。

² [`robocasa365-target50-dev`](benchmarks/robocasa365-target50-dev/README.md) 的开发面板 `partition-t340`（`target` split；18 个 atomic 任务 × seed 1–10，32 个 composite 任务 × seed 1–5）：强制官方逐任务 horizon H，回合中不提供特权成功信号（合规档 `policy_observations_v2`），提示中列出由 RoboCasa `_check_success` 源码转述的各任务成功条件，观测超出官方仅 RGB 的策略观测（仿真渲染深度与相机参数换算的世界坐标点、SAM 3.1 掩码），模型 `gpt-6.2-astra`（推理档位 `high`，每回合 100 次模型完成），每个 cell 取首次启动结果。这是开发测量，不是官方榜单结果：官方协议（`pretrain` split、seed 7、每任务 50 个顺序 trial）对应 [`robocasa365-target50-official`](benchmarks/robocasa365-target50-official/README.md) 任务组，此处未报告其完整运行。

两种条件及其运行方法见 [RoboCasa365 复现](docs/development/robocasa.md#result)。

### RoboColiseum 2.0 Season II

本仓库的 RoboColiseum 代码就是 robocoliseum.ai 上托管榜单评测 `984582cd` 的代码（被评测版本 `59e0cb8`，`gpt-6.2-astra`，推理强度 `high`），以[托管模式](docs/development/robocoliseum-hosted.md)运行 Season II 提交配置（[`configs/robocoliseum-submission-s2.json`](configs/robocoliseum-submission-s2.json) 及其按机器人的 profile），去掉了该评测未开启的研究选项。该评测完成了全部 50 个任务，赛季分 **0.4231**，为四个榜单的平均。

| 榜单 | 评测 984582cd |
| :--- | :---: |
| Precision Manipulation（finemanip） | 0.6067 |
| Cross-Embodiment Transfer（crsemb） | 0.3706 |
| Whole-Body Coordination（wbc） | 0.5146 |
| Dexterous Manipulation（dexmanip） | 0.2007 |
| **赛季（各榜平均）** | **0.4231** |

`scripts/s2_identity_render.py` 检查每个所服务机器人的会话开头（任务提示、指令、工具、自我简报、机器人说明与回合配置）与 `59e0cb8` 渲染一致；[提交记录](docs/submission/robocoliseum-season2-984582cd.md)列出该评测运行了什么，以及如何重建和重跑。

---

## 工具列表

在 Codex 上，初始会话中直接暴露 10 个核心工具，其余工具通过原生工具搜索按需加载；Claude Code 与 OpenCode 会一次性发布完整工具目录。每个工具在 [`auriga/runtime/tools/definitions.py`](auriga/runtime/tools/definitions.py) 中声明输入/输出 schema、物理单位（`m`、`rad`、`deg`、`s`）、默认值和范围。

| 工具 | 作用 |
| :--- | :--- |
| `task_plan` | 提交和修订任务计划与关注清单；每次决策前重新注入。 |
| `robot_observe` | 当前图像及关节 / 末端 / 夹爪状态；支持按需局部放大裁剪。 |
| `robot_information`, `robot_capabilities` | 机器人结构、URDF、相机标定、原生几何与运行时能力。 |
| `robot_action` | 单/双臂阶段批次的预览、执行与证据检查。 |
| `robot_wait` | 推进仿真，观察运动或等待物体落稳。 |
| `robot_action_status` | 查询动作的原始请求与执行回执。 |
| `program_run`, `program_status` | 运行闭环反馈或数值程序，审批其请求的物理动作。 |
| `geometry_query`, `robot_contact_overlay` | 标定三维几何（双目三角化、像素—平面交点）与夹爪接触参考叠加图。 |
| `vision_compare` | 量化两次观察之间的局部图像变化。 |
| `history_*` | 回看动作、轨迹和观察，并添加注释。 |
| `operation_memory` | 查询或记录当前任务与跨任务的操作经验。 |
| *可选*：`robotic_view`, `stereo_guide`, `vision_review`, `depth_query`, `robot_policy_step` | 腕部相机视点解算、双目极线引导、辅助视觉复核、RGB-D 数值查询（仅限显式深度条件）、$\pi_{0.5}$ 局部策略。 |

详见 [Unified Actions](docs/development/unified-actions.md) 和 [Tool Plugins](docs/development/tool-plugins.md)。

---

## 环境要求与安装

### 运行要求

- **系统与 GPU**：Linux `x86_64`，能运行 Isaac Sim 5.1 的 NVIDIA GPU。
- **Conda / Mamba**：[Miniforge](https://github.com/conda-forge/miniforge)（`mamba`）。项目统一使用名为 `Auriga` 的 conda 环境（Python 3.12，见 [`environment.yml`](environment.yml)），不要创建 `.venv`。
- **Node.js**：Node.js 22 和 `npm`（用于构建前端网页）。
- **RoboDojo**：按 [RoboDojo 环境配置](docs/development/robodojo-setup.md) 固定版本并打好补丁的 RoboDojo、Isaac Sim、IsaacLab 与任务资产（使用其独立解释器）。
- **可选 RoboCasa365**：带 RoboCasa 1.0.1 的 RPent checkout 及其独立的 Python 3.10 解释器（官方顺序协议需要 MuJoCo 3.3.1 官方栈），以及供 `object_table` 使用的 SAM 3.1 文本分割服务；见 [RoboCasa365 复现](docs/development/robocasa.md)。
- **可选 RoboColiseum**：GenieSim checkout 及其原生 runner 与资产（使用其独立 Isaac 解释器），来自同一 GenieSim 源码的 G2 `ik_solver` wheel 与 `IK-SDK`，以及用于物体测量的 SAM 3.1 服务。CoRobot 通信需要 `msgpack`：`pip install -e '.[robocoliseum]'`（环境的 `requirements.lock.txt` 已固定该版本）；托管任务需要 `pip install -e '.[hosted]'`（`msgpack==1.2.4` 与 `websockets>=15,<16`）和一个 robocoliseum.ai 任务。见 [RoboColiseum Integration](docs/development/robocoliseum.md) 与 [Hosted Mode](docs/development/robocoliseum-hosted.md)。
- **Codex 配置**：默认 `~/.codex`，配置支持 Responses 协议的模型供应商凭据。默认模型为 `gpt-6.1-sol`（推理档位 `high`），SDK/CLI 版本固定在 `requirements.lock.txt`。
- **可选 VGGT 感知服务**：[VGGT 感知服务](services/vggt_height/README.md)（默认访问 `http://127.0.0.1:8331`）提供三维对象表、点云与高度估计。服务未启动时相应附加结果标为不可用，运行继续；无需使用时可设 `"external_perception": false`。

### 安装步骤

```bash
git clone https://github.com/lose4578/Auriga.git
cd Auriga

# 1. 创建 Auriga conda 环境
mamba env create -f environment.yml

# 2. 构建 Web 工作台与实验库前端
npm --prefix web ci && npm --prefix web run build

# 3. 运行 CPU 检查（无需 GPU、仿真器或模型）
mamba run -n Auriga python -m unittest discover -s tests
```

---

## 配置说明

配置按以下顺序合并覆盖：[`configs/auriga.json`](configs/auriga.json) → `configs/auriga.local.json`（Git 忽略）→ `--config <file>` → 命令行参数。

将本机相关路径（RoboDojo 解释器与目录、Codex home、模型）写入 `configs/auriga.local.json`：

```json
{
  "version": 1,
  "model": {
    "name": "gpt-6.1-sol",
    "reasoning_effort": "high",
    "codex_home": "~/.codex"
  },
  "features": {
    "sandbox_enabled": false,
    "external_perception": true
  },
  "paths": {
    "runs_dir": "runs",
    "archive_root": "~/exp/auriga",
    "robodojo_python": "/path/to/miniforge3/envs/robodojo/bin/python",
    "robodojo_root": "/path/to/RoboDojo"
  }
}
```

只打印合并后的有效配置（不启动任何服务）：

```bash
mamba run -n Auriga python -m auriga.apps.gateway --print-config
```

全部可配字段见 [Configuration Guide](docs/development/configuration.md) 和 [完整示例](configs/auriga.example.json)。

### 选择智能体运行时

Auriga 通过可替换的智能体运行时驱动 actor。`agent.backend`（单次运行可用 `--agent-backend` 覆盖）决定使用哪一个：`codex`（默认，`~/.codex`，Responses 协议）、`claude_code` 或 `opencode`。

- **Claude Code**：`mamba run -n Auriga python -m pip install -e '.[claude]' -c requirements-claude.lock.txt`（固定 `claude-agent-sdk==0.2.180`，其内置 Claude Code CLI `2.1.321`）。将 `agent.claude_code.upstream` 设为显式的 `anthropic_messages` 端点（`base_url`、`api_key_env`），或通过 `source: "claude_settings"` 和 `settings: "claude.local.json"` 读取 `configs/claude.local.json` 中的官方 Claude Code 配置格式。后者支持转发供应商环境参数，真实凭据由网关保管。
- **OpenCode**：`npm i --prefix <安装目录> --save-exact opencode-ai@1.19.5`，然后将 `agent.opencode.executable` 指向安装得到的平台二进制文件的绝对路径（不是 Node 包装脚本）。需要 `PATH` 中有 `ripgrep`（`rg`）。将 `agent.opencode.upstream` 设为经 relay 代理的协议（`anthropic_messages` 或 `openai_responses`）。

上游凭据只配置环境变量的**名称**，绝不配置其值：`agent.<backend>.upstream.api_key_env` 指定网关进程启动时读取的变量名（例如 `ANTHROPIC_API_KEY`）；智能体进程本身只会看到本地占位密钥以及本次运行自己的 relay/MCP 端点。

启动时指定供应商实际提供的模型名（默认配置仍使用 Codex 模型）：

```bash
mamba run -n Auriga python -u -m auriga.apps.gateway \
  --agent-backend claude_code --model <provider-model-id> --effort high \
  --gpu 0 --port 8767 --run-dir runs/claude-first-task
```

架构、各后端配置、原生能力策略以及跨后端对比实验的协议，见 [Agent Backends 指南](docs/development/agent-backends.md)。

可选的 [WALL-OSS 委托](docs/design/policy-delegation.md)允许所选智能体通过 `robot_policy_delegate`，将子任务交给配置好的动作模型服务器。
需单独启用 `features.wall_oss` 并配置 `wall_oss`，默认关闭。策略动作仍经过 `Harness.execute`，智能体接收真实回执和最终观测。
软件集成检查不代表已经验证 Claude Code 与 WALL-OSS 组合的任务表现。

---

## 快速开始

### 1. 运行单局任务

选择空闲 GPU 和新的运行目录：

```bash
mamba run -n Auriga python -u -m auriga.apps.gateway \
  --benchmark --task general_pickup --seed 0 --layout-id 0 \
  --gpu 0 --port 8767 --run-dir runs/my-first-task
```

打开 **<http://127.0.0.1:8767>** 查看相机画面、原生智能体终端（取决于所选后端是否提供）、动作预览与运行记录。

### 2. 回放、检索与高清导出

```bash
# 只读回放运行目录（无需 GPU 和模型）
mamba run -n Auriga python -m auriga.apps.gateway --replay --run-dir runs/my-first-task --port 8767

# 实验库：在 http://127.0.0.1:8780 检索运行、对比方案与回放录像
mamba run -n Auriga python -m auriga.apps.library

# 按归档动作重新仿真并导出高清视频（需要仿真器，不调用模型）
mamba run -n Auriga python -m auriga.apps.replay.hd_replay --source-run runs/my-first-task --output runs/my-first-task-hd
```

### 3. 批量评测

批量评测使用 manifest 和队列（`python -m auriga.apps.evaluation.queue`）；[`benchmarks/`](benchmarks) 中的固定任务组可生成 manifest：
- [`gpt-as-policy-10`](benchmarks/gpt-as-policy-10/README.md)：10 个任务 × 5 个场景（50 个 case）。
- [`robodojo-42-15`](benchmarks/robodojo-42-15/README.md)：官方 42 个任务 × 15 个场景（630 个 case）。
- [`robocasa365-target50-dev`](benchmarks/robocasa365-target50-dev/README.md)：RoboCasa365 Target50 开发集，50 个任务 × `target` split 上的 seed 1–50（2,500 个 case，即技术报告结果的全部 cell；`partition-t340.json` 是已报告开发结果所用的 340 个 case 的评测分区）。需要 RoboCasa 后端配置（见 [RoboCasa365 复现](docs/development/robocasa.md)），不是官方榜单协议。
- [`robocasa365-target50-official`](benchmarks/robocasa365-target50-official/README.md)：官方 RoboCasa365 顺序协议，50 个 Target50 任务 × `pretrain` split 上 seed 7 的 50 个 trial（2,500 个 trial，每个任务一条队列链），使用 [`configs/robocasa-official.json`](configs/robocasa-official.json)；其报告只在协议完整时写出榜单 JSON。
- [`robocasa365-target50-sequential-dev`](benchmarks/robocasa365-target50-sequential-dev/README.md)：该协议的开发 cell，50 个任务 × `target` split 上 seed 11 的 trial 0–2（150 个 trial）；从不作为榜单结果。
- RoboColiseum Season II：case 生成器（`python -m auriga.apps.robocoliseum.season2`）为每个 Season II 任务（[`benchmarks/robocoliseum/season2-tasks.json`](benchmarks/robocoliseum/season2-tasks.json)）及实例写出一个冻结的本地 runner case（[本地 Season II case](docs/development/robocoliseum.md#local-season-ii-cases)）。榜单任务改用[托管模式](docs/development/robocoliseum-hosted.md)。

会话恢复、交互控制、批量运行、报告与审计见 [Running Guide](docs/development/running.md)。

---

## 安全边界

生成的代码默认以启动用户的身份运行（`features.sandbox_enabled=false`）：原生智能体命令、子代理和 `program_run` 可访问当前用户有权访问的文件和网络，由 Harness 的应用层边界负责隔离（观察过滤、动作准入、程序审核）。

在具备 `bubblewrap` ≥ 0.8、非特权用户命名空间、Landlock ABI ≥ 1 和 `libseccomp` 的 Linux 主机上，可通过 `{"version": 1, "features": {"sandbox_enabled": true}}` 开启 OS 级沙箱；隔离条件不满足时启动直接失败，不会静默降级。详见 [Code Execution Sandbox](docs/development/configuration.md#code-execution-sandbox)。请将凭据保存在 `~/.codex`，不要提交到仓库。

---

## 目录结构

```text
auriga/        Python 包，六层结构；模块级 import 只指向下层
  core/          协议契约、配置、信息边界、存储、模型侧展示
  robot/         机器人模型与标定、动作契约与运动规划算法、RoboDojo、RoboCasa 与 RoboColiseum 后端
  perception/    图像测量、叠加图、可选外部感知、RGB-D、场景存储
  cortex/        智能体会话后端（Codex / Claude Code / OpenCode）与沙箱、actor 启动上下文、回合监督
  runtime/       Harness、robot_action 编排、工具注册与插件、程序、策略桥接
  apps/          网关/工作台、实验库、评测队列、高清重放与 RoboCasa、G2 工具回放、
                 RoboColiseum runner 与托管模式、参考基线
web/           工作台与实验库前端（构建后打入包内）
configs/       默认配置、完整示例、图像设置、预设与价格卡
benchmarks/    固定 benchmark 任务组（case 与分组）
scripts/       打包、任务组生成器、兼容入口与开发探针、RoboCasa/RoboColiseum 工具
services/      可选 VGGT 三维感知服务
contracts/     测试使用的协议夹具
tests/         CPU 契约与回归测试
deploy/        RoboColiseum 托管模式的容器部署
third_party/   带许可证的第三方固定资料（Codex 模型目录、RoboProbe、RoboColiseum IK 目标配置）
docs/          英文开发指南、设计文档与感知说明
```

**代码导读**：[`auriga/apps/gateway/cli.py`](auriga/apps/gateway/cli.py) 构建 [`Workbench`](auriga/apps/gateway/workbench.py)，并启动所配置的智能体会话（由 `agent.backend` 决定；[`auriga/cortex/agents/factory.py`](auriga/cortex/agents/factory.py) 据此选择 [`auriga/cortex/session/codex.py`](auriga/cortex/session/codex.py) 中的 `CodexSession`、`ClaudeCodeSession` 或 `OpenCodeSession`）以及 [`Harness`](auriga/runtime/harness.py)。工具在 [`auriga/runtime/tools/definitions.py`](auriga/runtime/tools/definitions.py) 声明、由 [`auriga/runtime/tools/builtins.py`](auriga/runtime/tools/builtins.py) 装配；`robot_action` 位于 [`auriga/runtime/actions/unified_actions.py`](auriga/runtime/actions/unified_actions.py)。物理执行从 [`Harness.execute`](auriga/runtime/harness.py) 经 [`auriga/robot/backends/robodojo/robot_process.py`](auriga/robot/backends/robodojo/robot_process.py) 发往在 RoboDojo 解释器中运行的 [`auriga/robot/backends/robodojo/robot_worker.py`](auriga/robot/backends/robodojo/robot_worker.py)；RoboCasa365 厨房使用同一进程管理器与 [`auriga/robot/backends/robocasa/worker.py`](auriga/robot/backends/robocasa/worker.py)（[RoboCasa365 后端](docs/development/robocasa.md)）。RoboColiseum 的 [`RobotBackend`](auriga/robot/backends/robocoliseum/backend.py) 应答其不拥有的 GenieSim runner 发来的官方 CoRobot 请求（[RoboColiseum Integration](docs/development/robocoliseum.md)）。各智能体后端如何适配同一契约，见 [Agent Backends 指南](docs/development/agent-backends.md)。

---

## 文档入口

| 你想要…… | 阅读 |
| :--- | :--- |
| 运行任务和 benchmark | [Running Guide](docs/development/running.md)、[Configuration](docs/development/configuration.md)、[RoboDojo Setup](docs/development/robodojo-setup.md)、[RoboCasa365 Reproduction](docs/development/robocasa.md)、[RoboColiseum Integration](docs/development/robocoliseum.md)、[RoboColiseum Hosted Mode](docs/development/robocoliseum-hosted.md) |
| 理解一次调用怎样完成 | [Implementation Architecture](docs/development/architecture.md)、[Shared Protocol](docs/design/shared-protocol.md) |
| 新增或修改工具 | [Tool Contracts & Plugins](docs/development/tool-plugins.md)、[Extension Guide](docs/development/extensions.md) |
| 接入新机械臂或环境 | [Robot & Environment Integration](docs/development/robot-environment-integration.md)、[Backend Boundaries](docs/development/robot-backend-boundaries.md) |
| 了解模型能看到什么 | [Actor Information Boundary](docs/development/actor-information-boundary.md) |
| 了解三维感知 | [obs3d](docs/obs3d.md)、[object_table](docs/object_table.md)、[scene3d](docs/scene3d.md)、[vggt_height](docs/vggt_height.md) |
| 协同 VLA 动作模型与置信度帕累托前沿 | [**全系统技术文档 (Synergy v5)**](docs/ATOM_HARNESS_WHOLE_SYSTEM_V5.zh-CN.md)、[Synergy v5 帕累托评测报告](docs/atom_synergy_v5_judge_and_pareto_report.md)、[Policy Delegation](docs/design/policy-delegation.md) |
| 开发网页 | [web/README.md](web/README.md) |
| 检索和回放实验 | [Experiment Library](docs/development/experiment-library.md)、[HD Replay](docs/development/hd-replay.md)、[RoboCasa Tool Replay](docs/development/robocasa-tool-replay.md)、[G2 Replay](docs/development/g2-tool-replay.md) |
| 参与贡献 | [AGENTS.md](AGENTS.md)、[Validation Guide](docs/development/validation.md)、[CONTRIBUTING.md](CONTRIBUTING.md) |

完整索引见 [docs/README.md](docs/README.md)。

---

## 许可证与第三方资料

Auriga 以 [MIT 许可证](LICENSE) 发布。[`third_party/`](third_party) 保留随仓库分发的第三方资料的上游许可证和来源（Codex 模型目录、RoboProbe 参考代码与来自 PyRUA-Lean 的 RoboColiseum G2 IK 目标配置，均为 Apache-2.0）。RoboDojo、Isaac Sim、IsaacLab、cuRobo、RoboCasa、GenieSim 及其资产和模型权重不随本仓库分发。

---

## 🌟 引用

如果本项目对你的工作有帮助，欢迎引用：

```bibtex
@software{auriga2026code,
  title        = {Auriga: An Agent Harness for Embodied Manipulation},
  author       = {{StellarEdge AI Technical Team}},
  year         = {2026},
  url          = {https://github.com/lose4578/Auriga},
  version      = {0.2.0},
  license      = {MIT}
}
```
