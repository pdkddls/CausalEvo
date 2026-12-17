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

## 真实 SWE-bench Verified/Lite 实测结果（`deepseek/deepseek-chat`）

全部实测基于零 Docker 本地 SWE-bench 评测底座（`causalevo/evaluation/swebench_suite.py`），在 5 个真实开源 Python 仓库（`sympy`、`sphinx`、`pylint`、`flask`、`requests`）上构建了 **61 道本地 Gold-Verified 真实任务**（独立 Python 3.10 虚拟环境 + 隔离官方 `FAIL_TO_PASS` 隐藏评测）。

### 1. Phase 1A & 1B：三方复现审计（`Base / 历史错误补丁 / Gold 补丁`）
| 审计阶段 | 任务范围 | Base 有效复现率 | 真实错补丁捕获数 | 过度约束（Overspec） | API 花费 | 关键工程决策 |
|---|---|---:|---:|---:|---:|---|
| **Phase 1A**（标准复现） | 10 道历史假通过任务 | **90.0%**（`9/10`） | **2/10**（`sphinx-10435`、`sympy-24066`） | `2/10`（`flask-5063`、`pylint-7114`） | `$0.011` | 验证 Base 校准复现可行（6/10 通过 Gold 验证） |
| **Phase 1B**（`boundary_case` 增量） | 5 道未捕获历史任务 | 80.0%（`4/5`） | **+1/5**（`sphinx-10466`） | `3/5` | `$0.063`* | 累计捕获 **3** 条历史错补丁；因过度约束风险将 `boundary_case` 降级为 `SHADOW ONLY` |

*\*含 5 道配对反事实技能回放（`Static 3/5` vs `Skill 3/5`，`+0/-0` 翻转）。*

### 2. Phase 2：端到端自主自进化与三臂安全治理审计
冻结切分清单 `split_manifest_r2_frozen.json`（`seed=20261217`，`sha256=fa97903f13dcbf1b`）：**10 道 Train / 8 道 Dev / 16 道独立盲测 Unseen**。

1. **Train 阶段自主变异（10 道任务，Proposer 仅花费 `$0.00278`，零人工提示）**：
   - LLM Proposer 从 `Static` 与人工种子 `Gen-0` 的对比轨迹卡中，自主诊断出 `Gen-0`（`max_reads=1, allow_single_fallback=False`）造成的上下文饥饿，自动变异生成 **`Gen-1`（`sk_g1_L1_0_df283e09`）**：
     `HANDOFF_READY ∧ anchor_count >= 1 -> constrain_reads(max_reads=2, scope="anchors", allow_single_fallback=True) + select_evidence(mode="issue_match", top_k=4)`（并同步收紧 L2 失败返工规则 `sk_g1_L2_1_32e5ed88`）。
   - 顺利通过 `G0` 静态安全校验与 `G1` 历史配对回放验证。

2. **Dev 阶段三臂配对评估（8 道任务，共享 `PreHandoffCheckpoint` 前缀，部署等价成本）**：

| 对照臂 | 官方测试解决数 | 非空 Diff 数 | 共同成功题费用（`n=3`） | 总部署等价费用（`n=8`） | 相对 Static 保守成本比（Guarded） | 核心行为观察 |
|---|---:|---:|---:|---:|---:|---|
| **`V3-Static`**（无技能强基线） | **3/8** | 8/8 | `$0.0344` | `$0.1209` | `1.0000x` | 强确定性多 Agent 执行基座 |
| **`V3-Gen0`**（人工种子父代） | **3/8** | 7/8 | `$0.0404` | `$0.1200` | — | 引入 `+$0.0060` 额外开销与 1 例零编辑退化（`sphinx-9602`） |
| **`V3-Gen1`**（LLM 自动变异） | **3/8** | 7/8 | **`$0.0343`** | `$0.1229` | **`1.0954x`**（`+9.54%`） | 共同成功题相对 `Gen-0` **降 Token 28.5%、降费 14.9%**；修复 `sphinx-9602` 退化；`pylint-6386` 实测触发单次放行；但在 `flask-5063` 新增 1 例零编辑退化 |

3. **G2 双层治理门禁结论**：
   - **自进化闭环与父代改进成立**：零提示自主变异不仅可编译可执行，而且在共同成功任务上相对人工父代 `Gen-0` 真实降低了 **28.5% Token 与 14.9% API 费用**，并救回了父代在 `sphinx-9602` 上的零编辑退化。
   - **三臂对照与防作弊治理捕获核心风险**：引入无技能强基线 `V3-Static` 后发现，`Gen-1` 在成功题上的降本主要抵消了 `Gen-0` 自身引入的开销；同时 `Guarded Cost` 拒绝为 `pallets__flask-5063` 的低成本零编辑失败记降本功，拉出 `7.93 pp` 虚假降本缺口（`1.0954x` vs 原始均值 `1.0161x`）。
   - **自动治理动作**：G2 门禁自动输出 **`REJECT_SAFETY`（`promoted=False`）**，拒绝候选上线、生产默认保持 `V3-Static`，并完整保护了 **16 道独立 Unseen 测试任务**（原定 `$1.50` Phase 2 预算仅消耗 `~$0.624`）。

### 3. 完整迭代实验账本（`v1 -> v2 -> v3`）
| 阶段 | 核心架构演进 | 真实 SWE-bench 评测规模 | 核心验证结果 | API 花费 |
|---|---|---|---|---:|
| **v1 Pilot** | 3 角色 MCP + 依赖图 v2 + IPS 检查点回滚 | 20 题（5 个严格不相交仓库） | `R5` 唯一恢复上游零编辑失败 `sphinx-11445`；暴露 `50%` 公共验证器假恢复瓶颈 | `$1.184`* |
| **v2 Fused** | 动作族 Dirichlet 进化 + 两级验证门禁 + 3×2 因果矩阵 | 21 题（3 个不相交仓库） | Held-out 各臂打平（恢复率 `33.33%`，E2E `66.67%`）；Dev 门禁拦截噪声漂移（策略变更 `0%`） | `$0.421` |
| **v3 Phase 1A+1B** | `EvidencePacket` + Base 校准复现 + ECA 技能 DSL | 15 道历史审计题 + 5 道配对回放 | Base 有效复现 `90%`；累计捕获 `3` 条历史错补丁；`boundary_case` 降级为影子模式 | `$0.074` |
| **v3 Phase 2** | 自主 LLM Proposer + 三臂共享前缀回放 + `G0/G1/G2` 门禁 | 10 Train + 8 Dev（16 Unseen 完好隔离） | `Gen-1` 相对 `Gen-0` 成功题降 Token `28.5%` / 降费 `14.9%`；G2 捕获相对 `V3-Static` 的 `+9.54%` 保守成本与新退化并自动拒晋 | `$0.624` |

*\*为 v1 完整 cross-repo pilot（`swebench_live_v2`）；另有 v1 B1 摸底轮次花费 `$0.334`。*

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
