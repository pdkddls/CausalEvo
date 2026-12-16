# CausalEvo

**Execution-Dependency-Driven Counterfactual Failure Recovery & Feedback-Based Policy Evolution for Multi-Agent Software Engineering**

CausalEvo is a reproducible, end-to-end engineering framework studying a concrete, falsifiable systems question:

> *Under a fixed incremental inference budget $B$, can tiered execution-dependency graph features and same-checkpoint paired replay feedback learn a cross-repository recovery-point selection policy that outperforms last-step retry, random rollback, flat-log LLM judges, and hand-crafted graph heuristics?*

Built without heavy orchestration wrappers, CausalEvo pairs a deterministic 3-role SWE state machine (`Explorer`, `Patcher`, `Verifier` + Python `DeterministicController`) with real MCP v2 tool mediation, pre-action workspace snapshot vaults, tiered-evidence dependency graphs, exact without-replacement Top-$K$ propensity DP, multi-head IPS-weighted offline policy learning, immutable versioned snapshots with one-click rollback, and a zero-dependency interactive observability dashboard.

---

## System Architecture

```mermaid
flowchart LR
    Issue["Issue + Git Repo"] --> Ctrl["DeterministicController (Python FSM)"]
    Ctrl --> Exp["Explorer (Read-Only MCP)"]
    Exp -- "FindingPacket" --> Pat["Patcher (Edit MCP, Test-Protected)"]
    Pat -- "Deterministic Git Diff Only" --> Ver["Verifier (Pytest MCP, CoT Isolated)"]
    Exp & Pat & Ver <--> Proxy["RoleMCPProxy (MCP v2.3 RBAC + Audit + Offload)"]
    Proxy --> DB[("SQLite Store + Content-Addressed Artifacts")]
    Ctrl -- "Pre-Action S_{t-1}" --> Vault[("Bare Git Checkpoint Vault")]
    DB --> Graph["ExecutionDependencyGraph v2 (BFS + Reverse Topo DP)"]
    Graph --> Ranker["CandidateRanker (R1..R5) + Exact Top-K Propensity DP"]
    Vault & Ranker --> CF["CounterfactualRecoveryRunner (Paired Control vs Treatment)"]
    CF -- "split=train, offline_collection" --> DB
    DB --> Evolver["PolicyEvolver (Multi-Head IPS L2 Logistic + Centered Ridge)"]
    Evolver -- "Non-Degradation Gate + Immutable Version" --> Snap[("PolicySnapshot Registry + Rollback")]
    Snap --> Ranker
    DB & Snap --> Dash["Interactive Dashboard (127.0.0.1:8765)"]
```

---

## Core Engineering & Research Contributions

1. **Pre-Action Workspace Snapshot Vault & Resumable FSM (`causalevo/runtime/`)**
   - Captures pre-action checkpoints $S_{t-1}$ (working tree + real git index + untracked files + full serialized FSM state + remaining budget + per-role artifact authorizations) into a persistent bare `checkpoint_vault.git` with zero host `alternates` paths and nested-fork closure verification (`10/10` conformance invariants; measured local Windows restore latency `P50=595ms, P95=635ms`).
2. **Real MCP v2.3 RBAC Proxy & Context Isolation (`causalevo/mcp_proxy/`, `causalevo/runtime/context_manager.py`)**
   - Standard `mcp.server.mcpserver.MCPServer` + `mcp.Client` with 8 non-shell tools (including Python AST `get_symbol_outline` and line-sliced `read_artifact`).
   - Enforces per-role tool allowlists, case-insensitive test-file write protection (blocking symlinks and test configs), explicit cross-role artifact authorization, and hard Verifier `run_pytest` proof (`UNVERIFIED_PASS_CLAIM` override).
   - `RoleContextCompiler` physically excludes Patcher chain-of-thought from Verifier windows, applies observation masking + artifact offloading, and preserves prompt-prefix cache stability.
3. **Tiered-Evidence Execution Dependency Graph v2 (`causalevo/attribution/dependency_graph.py`)**
   - Constructs a strict forward-time DAG purely from online-visible execution traces (zero hidden-test leakage), stitching full ancestor prefixes across forked branches.
   - Separates exact shortest hop distance (multi-source reverse BFS) from exact max-product evidence path (reverse topological DP, immune to edge-order bias), calibrates `write_to_test` evidence against actual test references, isolates failed/denied accesses from effective reads, and extracts 9 repo-agnostic candidate features.
4. **Control-Calibrated Counterfactual Recovery & Exact Propensity DP (`causalevo/attribution/ranker.py`, `interventions.py`, `evaluation/baselines.py`)**
   - Strictly separates **online budget-constrained recovery** (`recover_under_budget`, zero Control branches, zero training-table contamination, hard USD + token caps propagated into every forked branch and `LLMJudgeRanker`, immediate early stopping strictly on public Verifier pass) from **offline counterfactual data collection** (`collect_counterfactual_data`, paired Control vs Treatment with randomized arm order and honest labels `PositiveEffect / NegativeEffect / Recovered / Inconclusive`).
   - Computes exact $O(K\cdot N)$ marginal Top-$K$ inclusion probabilities $\pi_i$ under sequential without-replacement $\varepsilon$-greedy exploration (`epsilon_inclusion_probabilities`, verified against full-path enumeration).
5. **Multi-Head IPS Offline Policy Evolution & Immutable Rollback (`causalevo/attribution/policy_evolver.py`)**
   - Avoids high-variance `lift / cost` ratio regression by independently fitting:
     - Treatment recovery probability $\hat{p}_T(x) = \sigma(w_T^\top x + b_T)$ (damped Newton/IRLS L2 logistic with standardization, Armijo line search, and constant-label safety),
     - Control baseline $\hat{p}_C(x) = \sigma(w_C^\top x + b_C)$ (independent Control-subset weights),
     - Expected incremental cost $\hat{c}_T(x) = \max(0, w_{\text{cost}}^\top x + b_{\text{cost}})$ (exact weighted-centered L2 ridge with zero intercept shrinkage).
   - Uses clipped self-normalized IPS with strict within-`(repo, task_id)` cluster normalization (1:1 equal task weight), hard `train/dev/heldout` repository disjointness, frozen shared validation manifests, non-degradation promotion gates, SQL single-active uniqueness, immutable snapshot history, and one-click rollback strictly to historically published versions.

---

## Project Layout

```text
causalevo/
├── core/schemas.py                # Pydantic contracts (Checkpoint, StepEvent, RecoveryRecord, PolicySnapshot)
├── tracing/artifacts.py           # Content-addressed artifact offloading & line slicing
├── memory/store.py                # SQLite single source of truth + immutable PolicySnapshot store
├── mcp_proxy/
│   ├── server.py                  # MCP v2.3 server (8 non-shell workspace/AST/pytest tools)
│   └── role_proxy.py              # RBAC, symlink/test guards, audit log, artifact authorization
├── runtime/
│   ├── checkpoint.py              # Bare Git vault checkpoint capture/restore + nested forks
│   ├── context_manager.py         # Role-isolated context compiler & observation masking
│   ├── role_runner.py             # Pre-action snapshotting + hard pre-step budget checks
│   ├── controller.py              # 3-role deterministic Python FSM + arbitrary checkpoint resume
│   ├── llm_policy.py              # Zero-dep OpenAI-compatible RolePolicy & LLM Judge adapter
│   └── miniswe_adapter.py         # mini-swe-agent v2 execution contract adapter
├── attribution/
│   ├── dependency_graph.py        # ExecutionDependencyGraph v2 (BFS + Reverse Topo DP + 9 features)
│   ├── ranker.py                  # R1..R5 rankers + exact O(K*N) Top-K marginal propensity DP
│   ├── interventions.py           # Paired Control vs Treatment counterfactual runner
│   └── policy_evolver.py          # Multi-head IPS L2 solvers, validation gates & rollback
├── evaluation/
│   ├── budget.py                  # Unified USD/token/step/wall ledger with unknown-pricing guard
│   ├── conformance_test.py        # 10-invariant zero-LLM snapshot conformance harness
│   ├── fault_injection.py         # Controlled single-point Pass->Fail injection harness
│   ├── baselines.py               # Online recover_under_budget (R0..R5) & offline collector
│   ├── metrics.py                 # Recovery@B attempt curves, log-space McNemar, paired bootstrap CI
│   ├── task_suite.py              # 10-task 3-split repo-isolated SWE suite (external hidden tests)
│   └── benchmark_runner.py        # Stage 1 (train) -> Stage 2 (dev Pareto/gate) -> Stage 3 (heldout)
└── dashboard/
    ├── data_loader.py             # SQLite & benchmark report query layer
    ├── server.py                  # Local-only ThreadingHTTPServer REST API
    └── static/index.html          # Interactive DAG, Recovery@B SVG, Records & Rollback UI
scripts/
├── run_benchmark.py               # CLI for simulated benchmark, live benchmark, or --live-smoke
└── run_dashboard.py               # CLI to launch interactive dashboard on http://127.0.0.1:8765
tests/                             # 37 automated tests (W1-W6 + W5.5 live-pilot & strong-baseline gates)
```

---

## Quickstart

### 1. Environment Setup (Python 3.11+)

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[dev]"
```

### 2. Run Automated Verification Suite (37 Tests)

```powershell
.\.venv\Scripts\pytest -v
```

### 3. Run the 10-Task Cross-Repo Benchmark (Zero-API Deterministic Simulation)

```powershell
.\.venv\Scripts\python.exe scripts\run_benchmark.py `
  --mode simulated `
  --output-dir .causalevo_data/w5_demo `
  --lambdas 0.0,2.0,10.0 `
  --experiment-id causalevo_10task_demo
```

**Measured 10-Task Simulated Cross-Repo Demo Output** (`train=['org/billing_core', 'org/text_pipeline']` -> `dev=['org/sched_core']` -> unseen `heldout=['org/cache_kv', 'org/graph_ops']`, `top_k=1`, external hidden pytest):

| Method | Selected Recovery | Oracle Recovery | Mean Extra Cost (USD) | Mean Extra Tokens |
|---|---:|---:|---:|---:|
| `R0_global_retry` | 0.00% | 0.00% | $0.000450 | 1137.5 |
| `R1_last_step` | 0.00% | 0.00% | $0.000071 | 170.0 |
| `R2_random` | 0.00% | 0.00% | $0.000216 | 548.8 |
| `R3_llm_judge` | 25.00% | 25.00% | $0.000660 | 1748.8 |
| `R4_dependency_graph_heuristic` | 0.00% | 0.00% | $0.000285 | 728.8 |
| `R5_evolved_recovery_budget` | **75.00%** | **75.00%** | **$0.000392** | **975.0** |
| `R5_ablation_control_lift` | 75.00% | 75.00% | $0.000392 | 975.0 |

> **Honest Scope Disclosure**: The table above is generated under `--mode simulated` (multi-failure-mode deterministic policies validating the end-to-end pipeline, graph extraction, IPS evolution, Pareto gating, and cross-repo generalization mechanics; $n=4$ held-out tasks gives paired `R5 vs R4`: 3 wins / 0 losses, exact McNemar $p=0.2500$, bootstrap 95% CI `[+25%, +100%]`). Live LLM generalization requires running `--mode live` across larger real SWE task sets.

### 4. Run Live LLM Pilot (DeepSeek / OpenAI / Qwen / OpenRouter)

Copy `.env.example` to `.env`, set `CAUSALEVO_MODEL` and the **matching provider-bound key** (`DEEPSEEK_API_KEY`, `DASHSCOPE_API_KEY`, `OPENAI_API_KEY`, or `OPENROUTER_API_KEY` — cross-provider key fallback is strictly blocked), then follow the 3-level live pilot ladder:

```powershell
# Level 1 (~20 tokens): verify auth, wire model, JSON protocol & usage reporting
.\.venv\Scripts\python.exe scripts\run_benchmark.py --live-preflight --env-file .env

# Level 2 (1 task, isolated run dir, hard $0.50 cap): verify real 3-role MCP execution & hidden eval
.\.venv\Scripts\python.exe scripts\run_benchmark.py --live-smoke --env-file .env --output-dir .causalevo_data/live_smoke --max-total-cost-usd 0.50

# Level 3 (full 3-split live cross-repo pilot with global USD stop-loss & dual metrics)
.\.venv\Scripts\python.exe scripts\run_benchmark.py --mode live --env-file .env --output-dir .causalevo_data/live_bench --max-total-cost-usd 1.00
```

> **Live-Pilot Safeguards**: `RoleContextCompiler` injects exact MCP v2 JSON parameter schemas (`path`, `old_text`, `new_text`, `target`, `extra_args`) into every role prompt; `RoleMCPProxy` validates arguments against live MCP schemas before execution; `CrossRepoBenchmarkRunner` reports **Dual Metrics** (Conditional `Recovery@B` marked `N/A` when 0 failures + End-to-End Resolution), **`False Recovery Rate`** ($P(\text{Hidden Fail}\mid\text{Public Pass})$), and strong baselines (`R1b_last_effective_write`, `R1c_last_patcher`, `R5_ablation_no_ips`).

### 5. Launch the Interactive Dashboard

```powershell
.\.venv\Scripts\python.exe scripts\run_dashboard.py --data-dir .causalevo_data/w5_demo --port 8765
```

Open `http://127.0.0.1:8765` to inspect:
1. **Recovery@B Curves & Paired Statistical Tables** (Dev Pareto frontier, McNemar exact $p$, bootstrap 95% CI).
2. **Interactive Execution Dependency Graph** (click any step node to inspect its 9-dim features, files, checkpoint ID, and evidence edges).
3. **Control vs Treatment Recovery Records** (propensities $\pi_i$, lift $\widehat{\Delta}$, costs, and honest labels).
4. **Immutable Policy Snapshot Registry & One-Click Rollback** (9-dim weight bars + audited rollback restricted to previously published snapshots).

---

## Documentation

- Detailed architectural & statistical design notes: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
