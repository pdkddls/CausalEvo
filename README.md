<div align="center">

# 🧬 CausalEvo

**让多个 AI Agent 分工修复真实代码仓库的 Bug，并从执行轨迹中自动进化协作技能**

![Python](https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square&logo=python&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)
![Tests](https://img.shields.io/badge/tests-63%20passed-brightgreen?style=flat-square)
![Status](https://img.shields.io/badge/status-research%20demo-orange?style=flat-square)

<p>
  <b>中文</b> | <a href="README_EN.md">English</a> | <a href="docs/TECHNICAL_REPORT.md">技术报告</a>
</p>

</div>

---

多 Agent 系统的协作方式（什么时候交接、给多少上下文、失败后从哪重来）通常由人凭经验写死。让 LLM 自己改进这些策略听起来很美好，但实际上很容易出现两种情况：**看起来进步了，其实没有**；或者**为了让指标好看，悄悄放弃难题**。

我们想回答一个问题：

> **能不能让多 Agent 团队自动进化协作方式，同时保证它不会越进化越差？**

CausalEvo 是围绕这个问题构建的工程原型：

- 🤝 **多角色分工**：`Explorer` 定位、`ReproBuilder` 复现、`Patcher` 修复、`Verifier` 验证，每个角色的工具权限和上下文互相隔离
- 📦 **结构化交接**：角色之间传递的是带文件、函数、行号和代码片段的证据包，而不是整段对话
- 🧩 **可执行的技能**：协作策略写成类型安全的 `事件 → 条件 → 动作` 规则，而不是一段自由文本 Prompt
- 🔁 **轨迹驱动的自动进化**：对比成功与失败轨迹，由 LLM 诊断原因并生成新版技能
- 🛡️ **安全晋升门禁**：新技能必须和无技能基线、上一代技能同时对照，没有真实收益就自动拒绝上线
- ⏪ **检查点与回滚**：基于 Git 的工作区快照，任意交接点都能分叉重放

---

## 🏗️ 架构

```mermaid
flowchart LR
    subgraph A["🤝 多 Agent 执行"]
        direction TB
        E["Explorer<br/>定位"] --> R["ReproBuilder<br/>复现"]
        R --> P["Patcher<br/>修复"]
        P --> V["Verifier<br/>验证"]
        V -. 失败返工 .-> P
    end

    subgraph B["🧬 技能自进化"]
        direction TB
        T["执行轨迹"] --> C["对比轨迹卡"]
        C --> L["LLM Proposer<br/>诊断并生成新技能"]
    end

    subgraph G["🛡️ 安全门禁"]
        direction TB
        X["三方对照<br/>基线 / 上一代 / 新一代"] --> D{"有真实收益?"}
    end

    A -- 记录 --> T
    L --> X
    D -- 是 --> S["上线新技能"]
    D -- 否 --> N["自动拒绝"]
    S -. 控制协作行为 .-> A
```

---

## 🚀 快速开始

### 安装

```bash
git clone https://github.com/pdkddls/CausalEvo.git
cd CausalEvo
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,mcp]"
```

### 运行测试（无需 API Key）

```bash
pytest -q
```

### 最小示例：定义并校验一条技能

下面这条技能是系统在真实运行中**由 LLM 自动进化出来的**：当 Explorer 交接给 Patcher 时，限制 Patcher 最多读取 2 个代码锚点，并允许一次回退放行。

```python
from causalevo.v3.skill_dsl import validate_skill_g0, matches_skill, Observation

skill = {
    "trigger": "HANDOFF_READY",
    "conditions": [{"field": "anchor_count", "op": "ge", "value": 1}],
    "actions": [
        {"op": "constrain_reads", "max_reads": 2, "scope": "anchors", "allow_single_fallback": True},
        {"op": "select_evidence", "mode": "issue_match", "top_k": 4},
    ],
}

result = validate_skill_g0(skill)        # 静态安全校验
print(result.valid, result.program_hash[:8])
# True df283e09

obs = Observation(event="HANDOFF_READY", anchor_count=3)
print(matches_skill(result.program, obs))
# True  -> 运行时会触发这条技能
```

不合法的技能会在上线前被直接拦下：

```python
bad = {
    "trigger": "HANDOFF_READY",
    "conditions": [{"field": "anchor_count", "op": "ge", "value": 1}],
    "actions": [{"op": "set_repair_origin", "origin": "base"}],
}
print(validate_skill_g0(bad).errors)
# ("action[0]: op 'set_repair_origin' forbidden for trigger 'HANDOFF_READY'",)
```

### 接入真实模型（可选）

```bash
cp .env.example .env      # 填入 DEEPSEEK_API_KEY / OPENAI_API_KEY 等
python scripts/run_benchmark.py --live-preflight --env-file .env
```

---

## 🧬 自进化是如何工作的

```mermaid
flowchart LR
    S1["① 运行<br/>多 Agent 执行任务<br/>记录完整轨迹"] --> S2["② 对比<br/>提取成功与失败的<br/>行为差异"]
    S2 --> S3["③ 变异<br/>LLM 诊断原因<br/>生成新版技能"]
    S3 --> S4["④ 把关<br/>静态校验 → 回放 →<br/>三方对照门禁"]
    S4 -- 通过 --> S5["上线"]
    S4 -- 拒绝 --> S1
```

**技能是什么样的？** 每条技能由三部分组成：

| 组成 | 含义 | 示例 |
|---|---|---|
| **事件** | 在协作流程的哪个节点触发 | `HANDOFF_READY`（交接完成）、`REPAIR_READY`（准备返工） |
| **条件** | 根据运行时观测决定是否执行 | `anchor_count >= 1`、`turns_left >= 6` |
| **动作** | 执行哪些受控操作 | 限制读取、回滚起点、打回 Explorer 重新定位 |

系统共支持 6 种事件、20 种观测字段和 8 种动作，覆盖从定位交接到失败返工的完整协作链路。

**为什么需要门禁？** 自动进化最常见的两个陷阱：

- **假进步**：新一代只是把上一代多花的成本省了回来，跟不用技能的基线相比并没有更好。所以必须**三方同时对照**。
- **刷指标**：遇到难题直接放弃，平均成本反而变低。所以对未解决的任务采用**保守成本计算**，放弃不算省钱。

---

## 📂 项目结构

```text
causalevo/
├── v3/            # 核心：证据交接、复现、技能 DSL、自进化、门禁
├── runtime/       # 多 Agent 状态机、角色执行、上下文隔离、Git 检查点
├── mcp_proxy/     # 基于 MCP 的角色权限代理
├── evaluation/    # 本地 SWE-bench 评测环境与指标
├── attribution/   # 早期版本的依赖图与策略学习
└── dashboard/     # 本地可视化面板
scripts/           # 实验运行脚本
tests/             # 63 项自动化测试
docs/              # 技术报告
```

---

<details>
<summary><b>📊 Demo 验证说明</b></summary>

<br/>

本项目在 5 个真实开源 Python 仓库（`sympy`、`sphinx`、`pylint`、`flask`、`requests`）上搭建了本地 SWE-bench 评测环境（61 道经过本地验证的任务），使用 `deepseek-chat` 跑通了完整流程：

- 多 Agent 协作、复现校准、检查点分叉重放端到端可运行；
- LLM Proposer 在没有人工提示的情况下，自主诊断出人工技能"读取次数卡得过死"的问题，并生成了修正版技能；
- 安全门禁在新技能出现边界退化时，自动拒绝了上线。

由于任务数量较少，以上结果用于验证**机制可行性**，不代表统计意义上的性能结论。详细过程见 [技术报告](docs/TECHNICAL_REPORT.md)。

</details>

<details>
<summary><b>💡 设计动机</b></summary>

<br/>

早期版本尝试过两种常见思路：基于执行依赖图学习"失败后回滚到哪一步"，以及进化宏观动作的路由权重。实践发现，仅调整宏观策略很难突破执行层面的瓶颈（例如定位信息在交接中丢失、Patcher 读完文件却不修改）。

因此 v3 做了两个关键调整：

1. 先把多 Agent 执行基座做扎实（结构化交接、复现校准、空补丁拦截）；
2. 把进化对象从"Prompt 文本 / 权重"换成"可执行、可审计、可回滚的协作规则"，并为其配套严格的上线门禁。

</details>

---

## 🗺️ Roadmap

- [x] 角色隔离的多 Agent 执行基座
- [x] 可执行技能 DSL 与静态校验
- [x] 轨迹驱动的 LLM 自动变异
- [x] 三方对照的安全晋升门禁
- [ ] 执行中的停滞检测触发（只在 Agent 卡住时干预，不打扰正常流程）
- [ ] 更大规模、更多仓库的评测
- [ ] 可视化面板接入技能进化谱系

---

## 📄 文档

- [技术报告](docs/TECHNICAL_REPORT.md)：架构细节、技能 DSL 规范、门禁设计与验证过程

## 🙏 致谢

本项目的评测基于 [SWE-bench](https://github.com/swe-bench/SWE-bench)，执行适配参考了 [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent)，工具层基于 [Model Context Protocol](https://github.com/modelcontextprotocol/python-sdk)。

## 🪪 License

本项目采用 [MIT License](LICENSE) 开源。
