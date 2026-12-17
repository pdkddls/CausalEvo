# CausalEvo

**面向真实代码修复的多 Agent 协同、可执行技能自进化与防作弊回归治理框架**

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Pydantic](https://img.shields.io/badge/Pydantic-v2%20Strict-green)
![Protocol](https://img.shields.io/badge/MCP-v2.3%20RBAC-purple)
![Benchmark](https://img.shields.io/badge/SWE--bench-61%20Gold--Verified%20Tasks-orange)
![Tests](https://img.shields.io/badge/Tests-63%20Automated%20Gates-brightgreen)

**CausalEvo** 是一个在真实 SWE-bench Python 开源仓库上端到端运行的工程与研究框架，核心探索如何将 **角色隔离的多 Agent 协同** 与 **符号化可执行技能自进化（Executable Skill Self-Evolution）** 结合，并在真实成本与质量约束下防止“假进化”和负迁移。

与市面上依赖松散对话编排或自由文本 Prompt 改写的玩具方案不同，CausalEvo 将系统解耦为三个独立平面：
1. **多 Agent 执行平面（Execution Plane）**：由 4 个权限严格隔离的角色（`Explorer`、`ReproBuilder`、`Patcher`、`Verifier`）协同完成定位、Base 校准复现、代码修复与隔离验证；通过结构化 `EvidencePacket` 交接、真实 MCP v2.3 RBAC 工具代理与 Bare Git 检查点仓库支撑任意步态分叉与回滚。
2. **可执行技能自进化控制平面（Self-Evolution Control Plane）**：从历史对比轨迹中自动抽取 `Contrastive Trace Cards`，由自主 LLM Proposer 提出可证伪假设，并生成强类型 Pydantic **ECA（Event–Condition–Action）技能规则**，在运行时直接驱动 8 个受控原语（跨 Agent 交接路由、限读预算、单次放行回退、回滚起点控制、定向重定位等）。
3. **反事实评测与防作弊治理平面（Counterfactual Governance Plane）**：基于共享前缀检查点（`PreHandoffCheckpoint`）执行 **三臂配对实验（`V3-Static` vs `Gen-0` 人工父代 vs `Gen-1` 自动变异）**，结合双账本核算、保守 `Guarded Cost` 指标与 `G0 -> G1 -> G2 -> G3` 冻结晋升门禁，自动拦截虚假降本与负迁移候选。

---

## 系统三平面架构

```mermaid
flowchart LR
    subgraph P1["Plane 1: 多 Agent 执行平面"]
        direction TB
        Issue["SWE-bench Issue + Git 仓库"] --> Exp["Explorer (只读 MCP 定位)"]
        Exp -- "EvidencePacket\n(锚点/符号/行区间)" --> Ckpt(("PreHandoffCheckpoint\nBare Git 检查点仓库"))
        Issue --> Repro["ReproBuilder\n(Base 校准复现脚本)"]
        Ckpt --> Pat["Patcher\n(编辑 MCP + 空补丁/末轮保护)"]
        Pat -- "仅传递确定性 Git Diff" --> Ver["Verifier\n(CoT 隔离验证 + 独立隐藏评测)"]
        Ver -- "REPAIR_READY\n(栈帧 + Diff 反馈)" --> Pat
        Exp & Pat & Ver <--> Proxy["RoleMCPProxy\n(MCP v2.3 RBAC + 限额 + 审计)"]
    end

    subgraph P2["Plane 2: 可执行技能自进化平面"]
        direction TB
        DB[("SQLite 轨迹账本\n& 内容寻址产物库")] --> Cards["Contrastive Trace Cards\n(对比轨迹卡)"]
        Cards --> Prop["自主 LLM Proposer\n(可证伪假设 + 变异归因)"]
        Prop --> DSL["强类型 ECA 技能 DSL\n(6 事件 x 20 观测 x 8 原语)"]
        DSL -- "G0 静态安全校验" --> Prim["Typed Primitive Executor\n(限读/单次放行/回滚/重定位)"]
    end

    subgraph P3["Plane 3: 反事实评测与治理平面"]
        direction TB
        Arms["共享前缀三臂配对回放\nV3-Static | Gen-0 | Gen-1"] --> Ledger["Dual Cost Ledger\n(物理支出 + 部署等价 + Guarded Cost)"]
        Ledger --> Gates["双层晋升门禁\nG1 回放 -> G2 Dev -> G3 盲测"]
        Gates -- "PASS: 不可变快照" --> Reg[("版本化技能库\n+ 审计回滚")]
        Gates -- "REJECT_SAFETY: 自动拦截" --> Audit["治理审计报告\n(保护 Unseen 集)"]
    end

    Proxy --> DB
    Ckpt --> Arms
    Prim -. "运行时协同控制 Hook" .-> Pat
    Prim -. "失败返工路由 Hook" .-> Ver
    Reg --> Prim
```

---

## 核心技术亮点：多 Agent 协同 × 自进化治理

### 1. 强隔离多 Agent 协同执行基座（`causalevo/runtime/`、`causalevo/mcp_proxy/`、`causalevo/v3/`）
- **真实 MCP v2.3 RBAC 角色代理（`RoleMCPProxy`）**：基于标准 `mcp.server.mcpserver.MCPServer` 与 `mcp.Client` 实现 8 个非 Shell 工具（含 Python AST 符号大纲与行切片 Artifact 读取）；强制执行按角色工具白名单、大小写不敏感测试文件/符号链接写保护、读取配额拦截与全链路工具审计。
- **结构化 `EvidencePacket` 跨角色交接（`causalevo/v3/evidence.py`）**：`Explorer` 不再直接倾倒长对话历史，而是提取带文件路径、精确符号、可编辑行区间和真实代码片段的结构化锚点交给 `Patcher`；`RoleContextCompiler` 在物理层面将 `Patcher` 的思维链（CoT）从 `Verifier` 上下文中彻底隔离。
- **Base 校准复现验证器（`causalevo/v3/repro_builder.py`）**：在补丁测试前先在未修改的 Base 代码上执行校准，过滤语法错误、导入错误或原本就通过的无效复现脚本。
- **Bare Git 检查点仓库（`causalevo/runtime/checkpoint.py`）**：将工作区、Git Index、未跟踪文件、FSM 状态与剩余预算持久化到独立裸仓 `checkpoint_vault.git`（无宿主机 `alternates` 依赖，通过 `10/10` 一致性不变量测试，本地 Windows 恢复延迟 `P50=595ms, P95=635ms`）。

### 2. 符号化可执行技能自进化（`causalevo/v3/skill_dsl.py`、`primitives.py`、`trace_cards.py`、`proposer.py`）
- **受约束 ECA 技能 DSL（而非自由文本 Prompt 改写）**：每条技能都是受 Pydantic v2 严格校验的符号规则（`WHEN 协同事件 IF 观测条件 THEN 受控原语`），覆盖 **6 个协同生命周期事件**（`HANDOFF_READY`、`PATCH_PROGRESS`、`PATCH_PROPOSED`、`REPRO_CALIBRATED`、`VERIFY_COMPLETED`、`REPAIR_READY`）、**20 个运行时观测特征** 与 **8 个确定性执行原语**：
  - `select_evidence`、`constrain_reads`（内置不可逆三态 `allow_single_fallback` 单次放行机制）、`request_edit`、`build_repro`、`select_verification`、`handoff_to_explorer_with_evidence`、`force_repro_diff_feedback_to_patcher`、`set_repair_origin`。
- **对比轨迹卡 + 自主 LLM Proposer**：自动汇总基线与父代技能的成败差异，驱动 LLM Proposer 在零人工提示下自主诊断根因、生成可证伪假设与合法变异技能，经 `G0` 静态安全门禁和 `G1` 历史配对回放验证后才进入 Dev 评测。
- **完整架构演进链路（`v1 -> v2 -> v3`）**：
  - **v1（`causalevo/attribution/`）**：分层证据执行依赖图 v2（`BFS + Reverse Topo DP`）+ 精确 $O(K\cdot N)$ Top-$K$ 倾向得分 DP + 多头 IPS 离线恢复点策略学习。
  - **v2（`causalevo/attribution/action_evolver.py`）**：动作族 Dirichlet 自进化 + 两级验证门禁 + 3×2 因果对照矩阵。
  - **v3（`causalevo/v3/`）**：执行平面与技能控制平面解耦 + 可执行 ECA 技能自进化 + 三臂防作弊回归治理。

### 3. 防作弊反事实评测与安全治理（`causalevo/v3/gates.py`）
- **三臂配对对照（`V3-Static` vs `Gen-0` vs `Gen-1`）**：将“相对无技能强基线的系统净收益（`System Gate`）”与“相对人工父代的进化收益（`Evolution Gate`）”解耦，专门识破“子代看似大幅降本、实则仅抵消父代自身额外开销”的伪进化陷阱。
- **双账本与保守 `Guarded Cost`**：使用 `Decimal` 精确核算物理 API 支出与部署等价成本（`prefix + suffix`）；对候选未解决的任务强制按 `guarded_cost = max(C_candidate, C_baseline)` 计费，彻底杜绝通过“提前放弃难题、交空补丁”来刷低平均成本的作弊行为。
- **预算隔离与盲测集保护**：通过冻结 `sha256` 切分清单与独立预算隔舱（`BudgetCompartmentGuard`），确保未通过 Dev 门禁的候选绝不污染独立 Unseen 测试集。

---

## 真实仓库端到端验证（SWE-bench 小规模 Demo）

> **说明**：本项目定位为面向真实代码仓库的**多 Agent 协同与自进化机制工程原型（Demo）**，以下验证聚焦于在真实 SWE-bench Python 仓库（`sympy`、`sphinx`、`pylint`、`flask`、`requests`）上使用真实模型（`deepseek/deepseek-chat`）跑通全链路闭环，不作大规模统计显著性结论。

- **零 Docker 本地真实评测底座**：基于本地裸 Git 镜像与独立 Python 3.10 虚拟环境，在 5 个开源 Python 仓库上完成 **61 道本地 Gold-Verified 任务**的环境隔离与官方 `FAIL_TO_PASS` 隐藏评测接入。
- **多 Agent 协同与复现闭环验证**：完整跑通 `Explorer -> EvidencePacket -> ReproBuilder -> Patcher -> Verifier` 协同链路及 Bare Git 检查点分叉回放（通过 `10/10` 一致性不变量，本地恢复延迟 `P50=595ms`）；Base 校准复现机制达到 `90%` 有效复现率，并在审计中定位出边界测试过度约束风险后将其降级为 `SHADOW ONLY` 影子模式。
- **自进化变异与安全门禁闭环验证**：端到端跑通 `Contrastive Trace Cards -> 自主 LLM Proposer 变异 -> G0 静态校验 -> G1 配对回放 -> G2 安全门禁`：
  - LLM Proposer 在零人工提示下自主诊断出人工种子 `max_reads=1` 导致的上下文饥饿问题，自动生成可执行 ECA 技能 `Gen-1`（`HANDOFF_READY ∧ anchor_count >= 1 -> constrain_reads(max_reads=2, scope="anchors", allow_single_fallback=True)`）并同步收紧 L2 失败返工规则；
  - 运行时成功触发单次放行回退（`allow_single_fallback`）与受控原语执行；同时 `Guarded Cost` 与 G2 双层安全门禁在检测到边界零编辑退化后自动拦截上线（`REJECT_SAFETY`）并保护独立 Unseen 测试集，验证了“防负进化”安全治理机制的真实可用性。
- **零成本可复现工程验证**：全仓库包含 **17 个测试模块、63 项自动化单元测试与回归门禁测试**，不依赖外部 API 即可在本地完整验证架构、DSL、检查点回放与门禁逻辑。

---

## 目录结构

```text
causalevo/
├── core/schemas.py                  # Pydantic 核心协议（Checkpoint、StepEvent、RecoveryRecord、PolicySnapshot）
├── mcp_proxy/
│   ├── server.py                    # MCP v2.3 服务端（8 个非 Shell 工作区 / AST / pytest 工具）
│   └── role_proxy.py                # 按角色 RBAC 白名单、符号链接与测试写保护、读配额拦截与审计日志
├── runtime/
│   ├── checkpoint.py                # Bare Git 检查点捕获/恢复与嵌套分叉隔离
│   ├── context_manager.py           # CoT 隔离的角色上下文编译器与观察遮罩
│   ├── role_runner.py               # 动作前快照、轮次 Hook 与步前预算硬检查
│   ├── controller.py                # 确定性多角色 Python 状态机与任意检查点恢复
│   └── llm_policy.py                # 零重框架依赖 OpenAI 兼容策略适配器与严格 Provider 密钥隔离
├── v3/                              # 执行平面 + 可执行技能自进化 + 反事实治理核心模块
│   ├── evidence.py                  # 结构化 EvidencePacket 锚点提取与主锚点质量评估
│   ├── repro_builder.py             # Base 校准复现脚本生成与三方审计
│   ├── skill_dsl.py                 # Pydantic v2 严格 ECA 技能 DSL（6 事件 x 20 观测 x 8 原语）+ G0 校验
│   ├── primitives.py                # 强类型运行时原语执行器（含不可逆三态单次放行状态机）
│   ├── trace_cards.py               # 成对执行日志对比轨迹卡抽取器
│   ├── proposer.py                  # 自主 LLM Proposer（Gen-0 -> Gen-1 变异与谱系追踪）
│   ├── gates.py                     # DualCostLedger、Decimal Guarded Cost 与 G1-G3 双层门禁
│   └── repair_loop.py               # 同构 V3RepairLoop 与 PreHandoffCheckpoint 共享前缀分叉回放
├── attribution/                     # v1/v2 执行依赖图 v2、精确 Top-K 倾向得分 DP 与 IPS/Dirichlet 进化器
├── evaluation/                      # 零 Docker SWE-bench 评测底座、预算账本、统计指标与一致性测试
├── memory/store.py                  # SQLite 单一事实源与不可变版本化策略仓库
├── tracing/artifacts.py             # 内容寻址大产物卸载与行切片读取
└── dashboard/                       # 本地 REST API 与交互式依赖图 / Recovery@B / 策略回滚面板
scripts/
├── run_v3_phase1a.py                # Phase 1A：Base / Bad / Gold 三方复现审计脚本
├── run_v3_phase1b.py                # Phase 1B：边界复现增量与配对反事实技能回放脚本
├── run_v3_phase2.py                 # Phase 2：三臂自进化全流程运行器（Train -> Proposer -> Dev G2 -> Unseen G3）
├── build_phase2_split_manifest.py   # 冻结 Train / Dev / Unseen 切分清单生成器
├── prepare_v3_fresh_tasks.py        # 零 API 成本 SWE-bench 新任务本地 Gold 验证脚本
├── run_benchmark.py                 # v1/v2 模拟与真实跨仓评测入口
└── run_dashboard.py                 # 启动交互式可观测性面板（http://127.0.0.1:8765）
tests/                               # 17 个测试模块（63 项全自动化单测、一致性与防回归门禁测试）
```

---

## 快速开始

### 1. 环境安装（Python 3.11+）
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[dev]"
```

### 2. 运行全量自动化验证套件（63 项测试，零 API 花费）
```powershell
.\.venv\Scripts\pytest.exe -v
```

### 3. 运行确定性跨仓模拟基准（零 API 花费）
```powershell
.\.venv\Scripts\python.exe scripts\run_benchmark.py `
  --mode simulated `
  --output-dir .causalevo_data/demo `
  --lambdas 0.0,2.0,10.0 `
  --experiment-id causalevo_demo
```

### 4. 启动本地交互式可观测性面板
```powershell
.\.venv\Scripts\python.exe scripts\run_dashboard.py --data-dir .causalevo_data/demo --port 8765
```
浏览器打开 `http://127.0.0.1:8765`，可交互查看执行依赖图、Control vs Treatment 配对记录、Recovery@B 曲线与历史策略快照一键回滚。

### 5. 接入真实 LLM 运行 Phase 2 自进化闭环（如 `deepseek/deepseek-chat`）
将 `.env.example` 复制为 `.env` 并填入对应 Provider 的模型与 API Key（`DEEPSEEK_API_KEY`、`OPENAI_API_KEY`、`DASHSCOPE_API_KEY` 或 `OPENROUTER_API_KEY`，严格禁止跨 Provider 隐式回退）：
```powershell
# 预检模型连通性与计费协议（约 50 tokens）
.\.venv\Scripts\python.exe scripts\run_benchmark.py --live-preflight --env-file .env

# 运行 v3 Phase 2 端到端自进化与 G2 三臂门禁审计
.\.venv\Scripts\python.exe scripts\run_v3_phase2.py `
  --env-file .env `
  --manifest D:\causalevo_data\v3_phase2\split_manifest_r2_frozen.json `
  --output-dir D:\causalevo_data\v3_phase2\run_r2_frozen `
  --dev-only `
  --hard-cap-usd 1.50
```

---

## 演进路线图（`v3.1`）

Phase 2 治理审计清晰定位了当前事前限读规则未能超越强 `V3-Static` 基线的机理根因：`HANDOFF_READY` 观测特征在训练集上熵塌缩（`10/10` 为真），导致技能在 Dev 上以 `P(Fire) = 1.0` 全量触发，退化为无条件全局限流。下一阶段 `v3.1` 聚焦两个高价值方向：
- **事中停滞触发的选择性干预（`PATCH_PROGRESS`）**：对正常求解路径保持零干扰（`P(Fire) << 1`），仅在运行时检测到明确搜索停滞信号（如 `read_count >= 4 ∧ repeated_read_ratio >= 0.50 ∧ edit_count == 0 ∧ turns_left >= 2`）时再触发受控干预。
- **无选样偏差的执行架构盲测审计（`Phase 2B`）**：在独立新验证的 SWE-bench 任务上开展 `Legacy-Frozen` vs `V3-Static` 端到端配对审计，精确量化多 Agent 执行平面升级的纯解决率贡献。

---

## 技术文档

- 完整架构设计、反事实统计方法与全量实测审计报告：[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
