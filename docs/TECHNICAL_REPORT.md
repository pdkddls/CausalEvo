# CausalEvo 技术架构与实测审计报告

## 1. 研究动机与三代架构演进（`v1 -> v2 -> v3`）

多 Agent 软件工程系统在真实代码仓库中的失败具有高度结构异质性：既可能是上游 `Explorer` 定位偏差，也可能是中游 `Patcher` 空补丁或局部误改，或是下游 `Verifier` 局部复现假通过。常见的“文本反思 / 自由改写 Prompt”类自进化方法存在两大核心顽疾：
1. **归因失真**：缺少对照组时，极易把模型采样波动或“子代修补父代自身引入的额外开销”误判为自进化净增益；
2. **指标作弊（Reward / Cost Gaming）**：通过提前放弃困难任务、减少工具调用来压低平均 Token/费用，表面降本实则损害解题质量。

`CausalEvo` 在真实 SWE-bench Verified/Lite Python 开源仓库（`deepseek/deepseek-chat`，零 Docker 本地隔离虚拟环境）上完成了三代由真实实验数据驱动的演进：

1. **v1（`causalevo/attribution/`）— 反事实恢复点学习**：构建 Bare Git 动作前检查点仓库（`checkpoint_vault.git`）、MCP v2.3 RBAC 工具代理、分层证据执行依赖图 v2（`BFS + Reverse Topo DP`）、精确 $O(K\cdot N)$ Top-$K$ 倾向得分 DP 与多头 IPS 离线策略学习。20 题真实跨仓 Pilot（`$1.184`）验证了 `R5` 独有恢复上游零编辑失败（`sphinx-11445`）的能力，同时也暴露出真实仓中高达 `50%` 的公共验证器假恢复率（False Recovery Rate）。
2. **v2（`causalevo/attribution/action_evolver.py`、`evaluation/v2_runner.py`）— 融合动作族 Dirichlet 进化**：引入两级验证门禁、切分动作缓存与 3×2 预注册因果对照矩阵（21 题，`$0.421`）。Dev 门禁成功拦住噪声漂移（策略变更率 `0%`），并揭示仅调宏观动作路由权重无法突破底层执行平面瓶颈。
3. **v3（`causalevo/v3/`）— 执行平面解耦 + 可执行 ECA 技能自进化 + 反事实安全治理**：
   - **多 Agent 执行平面**：升级结构化 `EvidencePacket` 代码锚点交接、Base 校准 `ReproBuilder`、空补丁拦截与最后一轮强制编辑协议；
   - **技能自进化控制平面**：以严格 Pydantic v2 **ECA（Event–Condition–Action）符号规则 DSL**（6 事件 × 20 观测 × 8 受控原语）替代软文本 Prompt 改写，由 `Contrastive Trace Cards` 与自主 LLM Proposer 驱动可证伪变异；
   - **防作弊治理平面**：引入共享前缀 `PreHandoffCheckpoint` 三臂配对回放（`V3-Static` vs `Gen-0` vs `Gen-1`）、`Decimal` 双账本、保守 `Guarded Cost` 与 `G0 -> G1 -> G2 -> G3` 冻结晋升门禁。

---

## 2. 多 Agent 协同架构设计

### 2.1 角色权限隔离与 MCP v2.3 RBAC 代理
系统不依赖重型外部编排框架，直接通过确定性 Python 状态机（`DeterministicController` / `V3RepairLoop`）与真实 MCP v2.3 代理（`causalevo/mcp_proxy/`）实现四个角色的物理隔离：

| 角色 | MCP v2.3 工具权限（RBAC） | 上下文窗口隔离策略 | 核心职责 |
|---|---|---|---|
| **`Explorer`** | 严格只读（`list_files`、`search_text`、`read_file`、`get_symbol_outline`、`read_artifact`） | Issue 描述 + 仓库大纲 + 失败栈帧（仅在打回重定位时） | 定位根因并产出结构化 `EvidencePacket`（文件路径、精确符号、可编辑行区间、代码锚点） |
| **`ReproBuilder`** | 在独立沙箱中生成并执行复现脚本 | Issue 契约与目标报错描述 | 合成针对目标 Issue 的 Python 复现脚本，并强制在未修改的 Base 代码上执行校准（拒绝语法/导入错误或 Base 直接通过的脚本） |
| **`Patcher`** | 受控编辑（`apply_file_edit`）+ 有配额读取（强制拦截测试文件与符号链接修改） | `EvidencePacket` 锚点 + 运行时技能约束 + Verifier 栈帧/Diff 反馈 | 产出最小化、非空 Git Diff；内置空补丁拦截与末轮强制编辑保护 |
| **`Verifier`** | 本地复现执行 + 受控 `run_pytest`（严格非 Shell） | **物理剔除 Patcher 思维链（CoT）**，仅接收确定性 Git Diff 与复现输出 | 执行本地验证并输出结构化失败诊断触发 `REPAIR_READY`；最终成败由完全隔离的 SWE-bench 官方隐藏测试集判定 |

### 2.2 Bare Git 检查点仓库与共享前缀分叉回放
- 每次动作前状态及 `PreHandoffCheckpoint`（工作区、真实 Git Index、未跟踪文件、FSM 状态、剩余预算及跨角色产物授权）均存入独立裸仓 `checkpoint_vault.git`（`causalevo/runtime/checkpoint.py`），不依赖宿主机 `alternates` 路径（通过 `10/10` 零 LLM 一致性不变量测试，本地 Windows 恢复耗时 `P50=595ms, P95=635ms`）。
- Phase 2 中，`V3-Static`、`V3-Gen0`、`V3-Gen1` 三个对照臂从**同一个 `PreHandoffCheckpoint`** 分叉执行，既消除上游定位随机方差，又通过 `DualCostLedger` 同时记录物理实际花费与完整部署等价成本（`prefix_cost + suffix_cost`）。

---

## 3. 可执行技能自进化机制

### 3.1 严格 Pydantic v2 ECA 技能 DSL（`causalevo/v3/skill_dsl.py`）
每条进化产物都是一段确定性、可序列化、可静态审计的符号规则（`ConfigDict(extra="forbid", strict=True, frozen=True)`）：

- **6 个协同生命周期事件**：`HANDOFF_READY`、`PATCH_PROGRESS`、`PATCH_PROPOSED`、`REPRO_CALIBRATED`、`VERIFY_COMPLETED`、`REPAIR_READY`。
- **20 个运行时观测字段**：涵盖 `attempt`、`turns_left`、`anchor_count`、`candidate_files`、`repeated_read_ratio`、`edit_count`、`diff_files`、`diff_lines`、`repro_status`、`repro_failure_kind`、`target_in_diff`、`failure_signature_unchanged`、`has_exact_symbol`、`has_editable_span` 等。
- **8 个强类型执行原语**（`causalevo/v3/primitives.py`）：
  1. `select_evidence(mode, top_k)`：按指定策略筛选交给 `Patcher` 的代码锚点。
  2. `constrain_reads(max_reads, scope, allow_single_fallback)`：限制 `Patcher` 读取配额，支持绑定在 `TaskSkillRuntimeState` 上的不可逆三态单次放行（`allow_single_fallback`）。
  3. `request_edit(mode)`：约束最小修改、函数级替换或多点修改模式。
  4. `build_repro(strategy)`：选择示例复现、异常契约、相邻测试变体或边界测试（影子模式）策略。
  5. `select_verification(scope)`：控制复现优先、相邻测试或变更模块验证范围。
  6. `handoff_to_explorer_with_evidence(focus, max_turns)`：携带失败证据打回给 `Explorer` 进行定向重定位（`caller`、`callee`、`alternative_location`、`contract`、`failure_frame`）。
  7. `force_repro_diff_feedback_to_patcher(mode)`：在二轮修复时强制注入复现预期/实际差异与历史 Diff 反馈。
  8. `set_repair_origin(origin)`：控制二轮修复是从干净 `base` 重启还是基于 `current_patch` 续修。

### 3.2 闭环变异与多阶段防作弊门禁
1. **对比轨迹卡（`causalevo/v3/trace_cards.py`）**：从 `Train` 配对运行日志中提取 `Static` 与父代技能的成败差异、读取次数、Diff 状态、复现结果与费用差。
2. **自主 LLM Proposer（`causalevo/v3/proposer.py`）**：在无人工定向提示的前提下阅读对比轨迹卡，输出变异后的 ECA 规则及完整的 `hypothesis`、`predicted_benefit`、`predicted_harm`、`falsifiable_prediction` 与 `mutation_rationale`。
3. **分级治理门禁（`causalevo/v3/gates.py`）**：
   - **G0（静态安全校验）**：强校验 Schema、事件-原语白名单及训练集非平凡状态覆盖率。
   - **G1（历史配对反事实回放）**：从冻结的 Train 检查点回放候选变异，验证是否消除父代退化后再消耗 Dev 预算。
   - **G2（Dev 双层三臂门禁）**：
     - **System Gate（`Gen-1` vs `V3-Static`）**：检验官方解决率净胜（`wins / losses`）、零编辑退化（`diff_harm`）及 `Decimal` 保守 **`Guarded Cost`**（对未解决任务取 `max(C_candidate, C_baseline)`，禁止廉价失败骗取降本信用）。
     - **Evolution Gate（`Gen-1` vs `Gen-0`）**：评估相对人工父代的进化收益（`recovered_parent_diff_harms`、共同成功题降本/降 Token 与父代回归保护）。
   - **G3（独立盲测 Unseen 审计）**：配置独立预算隔舱（`$1.50` 中预留 `$0.864`），仅当 G2 正式晋升后才允许触碰 Unseen 测试集。

---

## 4. 小规模真实仓库端到端验证（SWE-bench Demo）

> **实验定位**：本节记录小规模真实开源仓库上的机制与工程闭环验证（`deepseek/deepseek-chat`），旨在证明多 Agent 协同、复现校准、自主技能变异与防作弊门禁在真实代码库中端到端可运行，暂不作大规模统计显著性结论。

### 4.1 本地 SWE-bench 评测底座
通过 `causalevo/evaluation/swebench_suite.py` 与 `scripts/prepare_v3_fresh_tasks.py` 构建了零 Docker 本地多仓测试底座（裸 Git 镜像 + 独立 Python 3.10 虚拟环境），跨 `sympy`、`sphinx`、`pylint`、`flask`、`requests` 5 个仓库完成 **61 道任务的本地 Gold-Patch 真实验证**（`base_rc != 0 -> gold_rc == 0`），包括 41 道历史任务与 20 道全新未触碰任务。

### 4.2 复现校准审计（`Base / Bad / Gold` 三方校验）
- 在 10 道历史假通过任务上，Base 校准复现机制达到 **`90.0%`（`9/10`）有效复现率**，并在两阶段审计中累计识别出 3 条历史错误补丁。
- 同时发现 `boundary_case` 策略存在较高的过度约束风险（可能误杀正确补丁），工程上将其降级为 **`SHADOW ONLY`**（仅作诊断记录，不作阻断门禁）。

### 4.3 自主技能变异与安全治理闭环验证
- **自主变异跑通**：基于冻结切分清单 `split_manifest_r2_frozen.json`（`seed=20261217`），LLM Proposer 仅阅读对比轨迹卡（零人工提示），自主诊断出人工种子 `max_reads=1, allow_single_fallback=False` 的上下文饥饿问题，并变异生成合法可执行的 **`Gen-1`** 规则：
  - `sk_g1_L1_0_df283e09`：`HANDOFF_READY ∧ anchor_count >= 1 -> constrain_reads(max_reads=2, scope="anchors", allow_single_fallback=True) + select_evidence(mode="issue_match", top_k=4)`
  - `sk_g1_L2_1_32e5ed88`：`REPAIR_READY ∧ repro_status == PATCH_FAIL ∧ failure_signature_unchanged == True ∧ turns_left >= 6 -> set_repair_origin("base") + handoff_to_explorer_with_evidence("failure_frame", max_turns=1) + force_repro_diff_feedback_to_patcher("trace_and_diff")`
- **运行时原语与门禁机制验证**：
  - `allow_single_fallback=True` 在真实任务 `pylint-6386` 上按预期触发（`reads_before=2 -> after=1`）；
  - G2 双层门禁与 `Guarded Cost` 成功识别出 `pallets__flask-5063` 的边界零编辑退化，自动输出 **`REJECT_SAFETY`（`promoted=False`）** 阻止上线，并完整保护了全部 **16 道 Unseen 盲测任务**；
  - 机理分析同时定位了 `HANDOFF_READY` 存在性特征熵塌缩（导致 `P(Fire) = 1.0` 全量触发）的问题，直接指导 `v3.1` 转向 `PATCH_PROGRESS` 事中停滞触发设计。

---

## 5. 自动化测试与回归门禁矩阵（17 个模块，63 项全绿）

| 测试模块 | 覆盖的核心不变量与防回归能力 |
|---|---|
| `tests/test_v3_skill_dsl_and_repro.py` | Pydantic v2 严格 ECA DSL 校验、G0 安全规则、`EvidencePacket` 锚点选择、Base 校准 `ReproBuilder`、受控原语执行器 |
| `tests/test_v3_phase2_evolution.py` | Contrastive Trace Cards、LLM Proposer 谱系与变异解析、`V3RepairLoop` 同构性、G1/G2/G3 门禁逻辑 |
| `tests/test_v3_phase2_r2_frozen.py` | 14 项冻结规格契约 + `Decimal` `Guarded Cost` 精度、三态不可逆单次放行、`DualCostLedger`、预算隔舱守卫、System+Evolution 双层门禁、`boundary_case` 影子隔离 |
| `tests/test_v2_fused_architecture.py` | 动作族 Dirichlet 进化、两级验证门禁、切分动作缓存、3×2 因果对照矩阵 |
| `tests/test_snapshot_conformance.py`、`test_miniswe_adapter.py`、`test_budget_and_store.py` | 10 项 Bare Git 检查点一致性不变量、动作前分叉恢复、硬预算上限、SQLite 不可变策略回滚 |
| `tests/test_w2_mcp_proxy.py`、`test_w2_context_and_team.py`、`test_w3_admission_gates.py` | 真实 MCP v2.3 RBAC 白名单、符号链接/测试写保护、CoT 隔离上下文编译、W1–W2 P0 回归门禁（含 `UNVERIFIED_PASS_CLAIM` 优先校验） |
| `tests/test_w3_attribution_and_recovery.py`、`test_w3_5_codex_hardening.py` | 执行依赖图 v2（`BFS + Reverse Topo DP`）、精确 $O(K\cdot N)$ Top-$K$ 倾向得分 DP 穷举校验、臂序随机交换、对数空间 McNemar 检验 |
| `tests/test_w4_policy_evolution.py`、`test_w4_5_codex_hardening.py` | 多头 IPS L2 求解器（Armijo 线搜索、无截距收缩中心化 Ridge）、任务簇内均衡、SQL 唯一激活约束 |
| `tests/test_w5_llm_and_benchmark.py`、`test_w5_5_live_pilot_hardening.py`、`test_w6_dashboard.py` | 严格 Provider 密钥隔离、JSON/Bool 容错修复、MCP 工具契约校验、模拟/真实基准运行器、本地面板 REST API 与发布态回滚校验（`200` vs `409`） |

---

## 6. 下一阶段研究规划（`v3.1`）

1. **事中停滞触发的选择性自进化（`PATCH_PROGRESS`）**：放弃全量事前限读（`P(Fire) = 1.0`），转向运行时停滞检测（如 `read_count >= 4 ∧ repeated_read_ratio >= 0.50 ∧ edit_count == 0 ∧ turns_left >= 2`），结合文件版本与重叠行区间识别真实无效重读，在不干扰健康路径的前提下实现净增益。
2. **独立架构盲测审计（`Phase 2B`）**：在独立未用于开发的新 SWE-bench 任务上开展 `Legacy-Frozen` vs `V3-Static` 配对端到端实验，无选样偏差地量化 v3 多 Agent 执行架构升级的独立解决率收益。
