# CausalEvo

**Multi-Agent Software Engineering with Executable Skill Self-Evolution & Anti-Cheat Regression Governance**

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Pydantic](https://img.shields.io/badge/Pydantic-v2%20Strict-green)
![Protocol](https://img.shields.io/badge/MCP-v2.3%20RBAC-purple)
![Benchmark](https://img.shields.io/badge/SWE--bench-61%20Gold--Verified%20Tasks-orange)
![Tests](https://img.shields.io/badge/Tests-63%20Automated%20Gates-brightgreen)

**CausalEvo** is an end-to-end systems engineering framework combining **role-isolated Multi-Agent Software Engineering** with **symbolic, executable Skill Self-Evolution** and **counterfactual regression governance** on real-world SWE-bench Python repositories.

Instead of relying on unstructured agent chats or brittle free-text prompt rewrites, CausalEvo separates the system into three decoupled planes:
1. **Multi-Agent Execution Plane**: Four strictly scoped roles (`Explorer`, `ReproBuilder`, `Patcher`, `Verifier`) coordinated via structured `EvidencePacket` handoffs, real MCP v2.3 RBAC tool mediation, Base-calibrated reproduction verification, and a bare Git checkpoint vault for mid-execution branching.
2. **Executable Self-Evolution Control Plane**: Extracts paired `Contrastive Trace Cards` from live runs, invokes an autonomous LLM Proposer to generate falsifiable hypotheses and strict Pydantic **ECA (Event–Condition–Action) skill programs** over 8 typed runtime control primitives (governing cross-agent handoffs, read quotas, single-fallback release, rollback origins, and targeted re-exploration).
3. **Counterfactual Evaluation & Anti-Cheat Governance Plane**: Evaluates evolved candidates via shared-prefix forked replay (`PreHandoffCheckpoint`), **3-arm paired comparisons (`V3-Static` vs `Gen-0` Manual Seeds vs `Gen-1` Evolved)**, dual cost ledgers, conservative `Guarded Cost`, and frozen multi-stage promotion gates (`G0 -> G1 -> G2 -> G3`) that automatically block unsafe or illusory self-evolution.

---

## System Architecture

```mermaid
flowchart TB
    subgraph P1["Plane 1: Multi-Agent Execution Plane"]
        Issue["SWE-bench Issue + Git Repo"] --> Exp["Explorer (Read-Only MCP)"]
        Exp -- "EvidencePacket (anchors / symbols / spans)" --> Ckpt(("PreHandoffCheckpoint\nBare Git Vault"))
        Issue --> Repro["ReproBuilder (Base-Calibrated Script)"]
        Ckpt --> Pat["Patcher (Edit MCP + Empty-Diff & Last-Turn Guards)"]
        Pat -- "Deterministic Git Diff Only" --> Ver["Verifier (CoT-Isolated Local Repro + Hidden Eval)"]
        Ver -- "REPAIR_READY (trace + diff)" --> Pat
        Exp & Pat & Ver <--> Proxy["RoleMCPProxy (MCP v2.3 RBAC + Quota + Audit)"]
    end

    subgraph P2["Plane 2: Executable Skill Self-Evolution Plane"]
        DB[("SQLite Trace Ledger\n& Content-Addressed Artifacts")] --> Cards["Contrastive Trace Cards"]
        Cards --> Prop["Autonomous LLM Proposer\n(Hypothesis + Mutation Rationale)"]
        Prop --> DSL["Typed ECA Skill DSL\n(6 Events x 20 Obs x 8 Primitives)"]
        DSL -- "G0 Static Safety & Schema" --> Prim["Typed Primitive Executor\n(constrain_reads / fallback / rollback / handoff)"]
    end

    subgraph P3["Plane 3: Counterfactual Evaluation & Governance Plane"]
        Ckpt -- "Shared-Prefix 3-Arm Fork" --> Arms["Paired 3-Arm Replay\nV3-Static | Gen-0 Seeds | Gen-1 Evolved"]
        Arms --> Ledger["Dual Cost Ledger\n(Physical vs Deploy-Equiv + Guarded Cost)"]
        Ledger --> Gates["Two-Layer Promotion Gates\nG1 Replay -> G2 Dev (System + Evolution) -> G3 Blind Unseen"]
        Gates -- "PASS: Immutable Snapshot" --> Reg[("Versioned Skill Registry\n+ Audited Rollback")]
        Gates -- "REJECT_SAFETY: Halt & Preserve Unseen" --> Audit["Governance Audit Report"]
    end

    Proxy --> DB
    Prim -. "Runtime Control Hooks" .-> Pat
    Prim -. "Repair Routing Hooks" .-> Ver
    Reg --> Prim
```

---

## Core Innovations: Multi-Agent Collaboration + Self-Evolution

### 1. Role-Isolated Multi-Agent Collaboration (`causalevo/runtime/`, `causalevo/mcp_proxy/`, `causalevo/v3/`)
- **Strict Role Separation & MCP v2.3 RBAC (`RoleMCPProxy`)**: Built on standard `mcp.server.mcpserver.MCPServer` + `mcp.Client` with 8 non-shell workspace/AST/pytest tools. Enforces per-role tool allowlists, symlink & test-file write protection, read-quota interception, and full tool-edge audit logging.
- **Structured `EvidencePacket` Cross-Agent Handoff (`causalevo/v3/evidence.py`)**: `Explorer` hands off deterministic code anchors (`file_path`, exact `symbol`, editable line span, snippet) rather than raw conversation dumps; `RoleContextCompiler` physically isolates `Patcher` chain-of-thought from `Verifier` windows.
- **Base-Calibrated `ReproBuilder` (`causalevo/v3/repro_builder.py`)**: Synthesizes issue-specific Python reproduction scripts and validates them against the unmodified Base repository before patch testing (rejecting syntax/import errors or already-passing scripts).
- **Bare Git Checkpoint Vault (`causalevo/runtime/checkpoint.py`)**: Captures immutable pre-action and `PreHandoffCheckpoint` snapshots (working tree + index + untracked files + FSM state + remaining budget) into a standalone bare `checkpoint_vault.git` (`10/10` conformance invariants; local Windows restore latency `P50=595ms, P95=635ms`).

### 2. Executable Symbolic Skill Self-Evolution (`causalevo/v3/skill_dsl.py`, `primitives.py`, `trace_cards.py`, `proposer.py`)
- **Executable Control-Plane DSL (Not Free-Text Prompt Rewriting)**: Skills are strict Pydantic v2 ECA rules (`WHEN Event IF Conditions THEN Typed Actions`) spanning **6 lifecycle events** (`HANDOFF_READY`, `PATCH_PROGRESS`, `PATCH_PROPOSED`, `REPRO_CALIBRATED`, `VERIFY_COMPLETED`, `REPAIR_READY`), **20 runtime observation fields**, and **8 executable primitives**:
  - `select_evidence`, `constrain_reads` (with irreversible 3-state `allow_single_fallback` release), `request_edit`, `build_repro`, `select_verification`, `handoff_to_explorer_with_evidence`, `force_repro_diff_feedback_to_patcher`, `set_repair_origin`.
- **Contrastive Trace Cards + Autonomous LLM Proposer**: Automatically distills execution contrasts between baseline and parent runs into structured trace cards; the Proposer generates a falsifiable hypothesis, predicted benefit/harm, and mutated ECA skill candidate verified against `G0` schema/safety checks and `G1` paired replay.
- **Evolutionary Lineage (`v1 -> v2 -> v3`)**:
  - **v1 (`causalevo/attribution/`)**: Execution-Dependency Graph v2 (`BFS + Reverse Topo DP`) + exact $O(K\cdot N)$ Top-$K$ propensity DP + multi-head IPS offline recovery-point learning.
  - **v2 (`causalevo/attribution/action_evolver.py`)**: Action-family Dirichlet evolution + two-tier verifier gate + 3×2 causal contrast matrix.
  - **v3 (`causalevo/v3/`)**: Decoupled Execution Plane + Symbolic ECA Skill Self-Evolution + 3-Arm Anti-Cheat Governance Gates.

### 3. Anti-Cheat Counterfactual Governance (`causalevo/v3/gates.py`)
- **3-Arm Paired Evaluation (`V3-Static` vs `Gen-0` vs `Gen-1`)**: Separates *genuine system improvement over an unassisted strong baseline* (`System Gate`) from *evolutionary progress over the manual parent* (`Evolution Gate`), exposing cases where an evolved child only cancels overhead introduced by its own parent.
- **Dual Cost Ledger & Conservative `Guarded Cost`**: Tracks exact physical API spend alongside deployment-equivalent `prefix + suffix` cost in `Decimal`. On unsolved tasks, `guarded_cost = max(C_candidate, C_baseline)` prevents agents from gaming cost metrics by abandoning hard tasks early with zero edits.
- **Budget Compartmentalization & Frozen Blind Unseen Protection**: Strict `Train / Dev / Unseen` manifest hashing (`sha256`) with isolated budget compartments so rejected Dev candidates never contaminate held-out Unseen tasks.

---

## Live SWE-bench Verified/Lite Empirical Results (`deepseek/deepseek-chat`)

All live experiments ran on real open-source Python repositories (`sympy/sympy`, `sphinx-doc/sphinx`, `pylint-dev/pylint`, `pallets/flask`, `psf/requests`) using our zero-Docker local SWE-bench harness (`61` locally Gold-verified tasks with isolated Python 3.10 virtualenvs and side-effect-free official `FAIL_TO_PASS` evaluation).

### 1. Phase 1A & 1B: Tripartite Reproduction Audit (`Base / Historical Bad Patch / Gold Patch`)
| Audit Stage | Tasks | Base Valid Rate | Validated Bad-Patch Catches | Overspec / Wrong Spec | API Spend | Key Engineering Decision |
|---|---:|---:|---:|---:|---:|---|
| **Phase 1A** (Standard Repro) | 10 historical P1 | **90.0%** (`9/10`) | **2/10** (`sphinx-10435`, `sympy-24066`) | `2/10` (`flask-5063`, `pylint-7114`) | `$0.011` | Base-calibrated reproduction works reliably (`90%`), 6/10 Gold-validated |
| **Phase 1B** (`boundary_case` Delta) | 5 missed P1 | 80.0% (`4/5`) | **+1/5** (`sphinx-10466`) | `3/5` | `$0.063`* | Cumulative **3** bad patches caught; downgraded `boundary_case` to `SHADOW ONLY` due to overspec risk |

*\*Includes 5 paired counterfactual skill replays (`Static 3/5` vs `Skill 3/5`, `+0/-0` flips).*

### 2. Phase 2: End-to-End Autonomous Self-Evolution & 3-Arm Governance Audit
Frozen manifest `split_manifest_r2_frozen.json` (`seed=20261217`, `sha256=fa97903f13dcbf1b`): **10 Train / 8 Dev / 16 Blind Unseen**.

1. **Autonomous Mutation on Train (`10` tasks, Proposer spend `$0.00278`, zero prompt hints)**:
   - From paired `Static` vs `Gen-0` Contrastive Trace Cards, the LLM Proposer autonomously diagnosed context starvation from `Gen-0`'s `max_reads=1, allow_single_fallback=False` rule and synthesized **`Gen-1` (`sk_g1_L1_0_df283e09`)**:
     `HANDOFF_READY ∧ anchor_count >= 1 -> constrain_reads(max_reads=2, scope="anchors", allow_single_fallback=True) + select_evidence(mode="issue_match", top_k=4)` (alongside tightened L2 repair routing `sk_g1_L2_1_32e5ed88`).
   - Passed `G0` static schema/safety validation and `G1` paired replay checks.

2. **3-Arm Paired Evaluation on Dev (`8` tasks, shared `PreHandoffCheckpoint` prefix, deployment-equivalent cost)**:

| Evaluation Arm | Official Resolved | Diff Non-Empty | Common Solved Cost (`n=3`) | Total Deploy Cost (`n=8`) | Guarded Cost Ratio vs Static | Key Behavioral Signal |
|---|---:|---:|---:|---:|---:|---|
| **`V3-Static`** (No Skills) | **3/8** | 8/8 | `$0.0344` | `$0.1209` | `1.0000x` | Strong deterministic multi-agent execution plane |
| **`V3-Gen0`** (Manual Seeds) | **3/8** | 7/8 | `$0.0404` | `$0.1200` | — | Added `+$0.0060` solved overhead + `1` zero-edit regression (`sphinx-9602`) |
| **`V3-Gen1`** (LLM Evolved) | **3/8** | 7/8 | **`$0.0343`** | `$0.1229` | **`1.0954x`** (`+9.54%`) | **-28.5% tokens / -14.9% USD vs `Gen-0`** on solved tasks; recovered `sphinx-9602`; triggered live single-fallback on `pylint-6386`; introduced `1` new zero-edit regression (`flask-5063`) |

3. **Governance Verdict (`G2` Two-Layer Gate)**:
   - **Evolution Progress Proven**: Autonomous mutation genuinely improved over its manual `Gen-0` parent on solved tasks (`-28.5%` tokens, `-14.9%` API cost) and recovered `Gen-0`'s zero-edit harm on `sphinx-9602`.
   - **Anti-Cheat Governance Discovery**: Adding the `V3-Static` control arm revealed that `Gen-1`'s solved-task savings largely cancelled `Gen-0`'s self-inflicted overhead rather than surpassing `V3-Static`. Meanwhile, `Guarded Cost` caught a `7.93 pp` fake-saving illusion from the cheap zero-edit failure on `pallets__flask-5063` (`1.0954x` guarded vs `1.0161x` raw).
   - **Automated Gate Action**: **`G2 = REJECT_SAFETY` (`promoted=False`)** — promotion halted automatically, default production stays on `V3-Static`, and all **16 independent Unseen tasks remain 100% untouched** (`~$0.876` remaining from the `$1.50` Phase 2 budget).

### 3. Complete Iteration Ledger (`v1 -> v2 -> v3`, Total Live API Spend `~$1.45`)
| Version | Core Architecture | Live Benchmark Scope | Verified Outcome | Spend |
|---|---|---|---|---:|
| **v1 Pilot** | 3-role MCP + Dependency Graph v2 + IPS checkpoint rollback | 20 tasks (5 disjoint repos) | `R5` uniquely recovered upstream failure `sphinx-11445`; exposed `50%` public Verifier False Recovery Rate | `$1.184`* |
| **v2 Fused** | Action-family Dirichlet evolution + 2-tier verifier gate + 3×2 causal matrix | 21 tasks (3 disjoint repos) | Held-out all arms tied (`33.33%` recovery, `66.67%` E2E); Dev gate blocked noisy policy drift (`0%` change) | `$0.421` |
| **v3 Phase 1A+1B** | `EvidencePacket` + Base-calibrated `ReproBuilder` + ECA Skill DSL | 15 historical audit tasks + 5 paired replays | `90%` Base repro validity; `3` historical bad patches caught; `boundary_case` moved to `SHADOW ONLY` | `$0.074` |
| **v3 Phase 2** | Full closed-loop LLM Proposer + 3-arm paired replay + `G0/G1/G2` gates | 10 Train + 8 Dev (`16` Unseen preserved) | Autonomous `Gen-1` beat `Gen-0` by `-28.5%` tokens on solved tasks; G2 caught `+9.54%` guarded cost vs `V3-Static` & halted unsafe promotion | `$0.624` |

*\*Earlier v1 full pilot (`swebench_live_v2`); v1 B1-only calibration pass spent `$0.334`.*

---

## Project Layout

```text
causalevo/
├── core/schemas.py                  # Pydantic contracts (Checkpoint, StepEvent, RecoveryRecord, PolicySnapshot)
├── mcp_proxy/
│   ├── server.py                    # MCP v2.3 server (8 non-shell workspace/AST/pytest tools)
│   └── role_proxy.py                # Per-role RBAC allowlists, symlink/test guards, read quotas & audit log
├── runtime/
│   ├── checkpoint.py                # Bare Git vault capture/restore + nested-fork isolation
│   ├── context_manager.py           # CoT-isolated RoleContextCompiler & observation masking
│   ├── role_runner.py               # Pre-action snapshotting, turn hooks & hard pre-step budget checks
│   ├── controller.py                # Deterministic multi-role Python FSM + arbitrary checkpoint resume
│   └── llm_policy.py                # Zero-dep OpenAI-compatible RolePolicy & strict provider key isolation
├── v3/                              # Execution Plane + Executable Skill Self-Evolution + Governance
│   ├── evidence.py                  # Structured EvidencePacket, anchor extraction & primary anchor quality
│   ├── repro_builder.py             # Base-calibrated reproduction synthesis & tripartite audit
│   ├── skill_dsl.py                 # Strict Pydantic v2 ECA Skill DSL (6 events x 20 obs x 8 primitives) + G0
│   ├── primitives.py                # Typed runtime executor (incl. irreversible 3-state single fallback)
│   ├── trace_cards.py               # Contrastive Trace Card extractor from paired execution logs
│   ├── proposer.py                  # Autonomous LLM Proposer (Gen-0 -> Gen-1 mutation + lineage tracking)
│   ├── gates.py                     # DualCostLedger, Decimal Guarded Cost, System+Evolution Gates (G1-G3)
│   └── repair_loop.py               # Isomorphic V3RepairLoop & PreHandoffCheckpoint shared-prefix replay
├── attribution/                     # v1/v2 Dependency Graph v2, Top-K Propensity DP & IPS/Dirichlet Evolvers
├── evaluation/                      # Zero-Docker SWE-bench harness, budget ledger, metrics & conformance
├── memory/store.py                  # SQLite single source of truth + immutable versioned policy store
├── tracing/artifacts.py             # Content-addressed artifact offloading & line slicing
└── dashboard/                       # Local REST API + interactive DAG, Recovery@B & rollback UI
scripts/
├── run_v3_phase1a.py                # Tripartite Base/Bad/Gold reproduction audit
├── run_v3_phase1b.py                # Boundary-case delta & paired counterfactual skill replay
├── run_v3_phase2.py                 # Full 3-arm self-evolution runner (Train -> Proposer -> Dev G2 -> Unseen G3)
├── build_phase2_split_manifest.py   # Deterministic frozen Train/Dev/Unseen split builder
├── prepare_v3_fresh_tasks.py        # Local zero-API Gold verification for fresh SWE-bench tasks
├── run_benchmark.py                 # v1/v2 simulated & live cross-repo benchmark runner
└── run_dashboard.py                 # Interactive observability dashboard (http://127.0.0.1:8765)
tests/                               # 17 test modules (63 automated unit, conformance & gate regression tests)
```

---

## Quickstart

### 1. Installation (Python 3.11+)
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[dev]"
```

### 2. Run Full Automated Verification Suite (63 Tests, Zero API Cost)
```powershell
.\.venv\Scripts\pytest.exe -v
```

### 3. Run Deterministic Simulated Cross-Repo Benchmark (Zero API Cost)
```powershell
.\.venv\Scripts\python.exe scripts\run_benchmark.py `
  --mode simulated `
  --output-dir .causalevo_data/demo `
  --lambdas 0.0,2.0,10.0 `
  --experiment-id causalevo_demo
```

### 4. Launch the Interactive Observability Dashboard
```powershell
.\.venv\Scripts\python.exe scripts\run_dashboard.py --data-dir .causalevo_data/demo --port 8765
```
Open `http://127.0.0.1:8765` to inspect Execution Dependency Graphs, paired Control/Treatment records, Recovery@B curves, and audited snapshot rollbacks.

### 5. Live LLM Execution & Phase 2 Self-Evolution (`deepseek/deepseek-chat`)
Copy `.env.example` to `.env` and configure `CAUSALEVO_MODEL` with the matching provider-bound API key (`DEEPSEEK_API_KEY`, `OPENAI_API_KEY`, `DASHSCOPE_API_KEY`, or `OPENROUTER_API_KEY`):
```powershell
# Preflight check (~50 tokens)
.\.venv\Scripts\python.exe scripts\run_benchmark.py --live-preflight --env-file .env

# Run v3 Phase 2 closed-loop self-evolution (Train -> LLM Proposer -> Dev G2 3-Arm Gate)
.\.venv\Scripts\python.exe scripts\run_v3_phase2.py `
  --env-file .env `
  --manifest D:\causalevo_data\v3_phase2\split_manifest_r2_frozen.json `
  --output-dir D:\causalevo_data\v3_phase2\run_r2_frozen `
  --dev-only `
  --hard-cap-usd 1.50
```

---

## Research Roadmap (`v3.1`)

Our Phase 2 governance diagnosis identified why pre-emptive `HANDOFF_READY` read caps hit zero net gain against a strong `V3-Static` execution plane (zero-entropy presence predicates yielded `P(Fire) = 1.0`, turning a conditional skill into a global override). The next planned iteration (`v3.1`) targets **selective mid-execution intervention**:
- **Reactive Stagnation Triggers (`PATCH_PROGRESS`)**: Keep healthy solve paths completely untouched (`P(Fire) << 1`), intervening only when runtime stagnation is observed (e.g., `read_count >= 4 ∧ repeated_read_ratio >= 0.50 ∧ edit_count == 0 ∧ turns_left >= 2`).
- **Independent Architecture Audit**: Paired end-to-end evaluation (`Legacy-Frozen` vs `V3-Static`) on fresh Gold-verified SWE-bench tasks to quantify pure execution-plane resolution lift without selection bias.

---

## Documentation

- Full architecture, statistical methodology, and live empirical audit: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
