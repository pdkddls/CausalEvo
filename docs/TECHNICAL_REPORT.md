# CausalEvo Technical Architecture & Empirical Audit Report

## 1. Executive Summary & Architectural Evolution (`v1 -> v2 -> v3`)

Multi-agent software engineering systems fail across heterogeneous failure modes—upstream localization errors (`Explorer`), flawed or missing edits (`Patcher`), and noisy local verification (`Verifier`). Early self-evolution attempts that rewrite free-text prompts or optimize macroscopic routing weights suffer from two chronic failure modes: **(a) lack of causal attribution** (confusing sampling noise or parent-policy self-inflicted overhead with genuine improvement) and **(b) metric gaming** (reducing average cost by abandoning hard tasks early).

CausalEvo evolved across three empirically driven iterations on real SWE-bench Verified/Lite Python repositories (`deepseek/deepseek-chat`, zero-Docker isolated virtual environments):

1. **v1 (`causalevo/attribution/`) — Counterfactual Recovery-Point Learning**: Built bare-Git pre-action checkpointing (`checkpoint_vault.git`), MCP v2.3 RBAC mediation, Tiered-Evidence Execution Dependency Graph v2 (`BFS + Reverse Topo DP`), exact $O(K\cdot N)$ Top-$K$ inclusion propensity DP, and multi-head IPS offline policy learning. Live 20-task cross-repo pilot (`$1.184`) demonstrated unique upstream recovery (`sphinx-11445`) while exposing a `50%` real-world public Verifier False Recovery Rate.
2. **v2 (`causalevo/attribution/action_evolver.py`, `evaluation/v2_runner.py`) — Fused Action-Family Dirichlet Evolution**: Added two-tier verification gates, split action caching, and a 3×2 pre-registered causal contrast matrix across 21 tasks (`$0.421`). Dev gating properly blocked noisy policy drift (`0%` policy change rate) and showed that coarse routing-weight evolution alone cannot overcome execution-plane bottlenecks.
3. **v3 (`causalevo/v3/`) — Decoupled Execution Plane + Executable ECA Skill Self-Evolution + Anti-Cheat Governance**:
   - **Execution Plane**: Upgraded cross-agent collaboration with structured `EvidencePacket` anchor handoffs, Base-calibrated `ReproBuilder`, empty-patch guards, and last-turn mandatory edit protocols.
   - **Self-Evolution Control Plane**: Replaced soft prompt rewriting with a strict Pydantic v2 **ECA (Event–Condition–Action) Skill DSL** (6 lifecycle events × 20 runtime observation fields × 8 executable primitives), driven by `Contrastive Trace Cards` and an autonomous LLM Proposer producing falsifiable hypotheses.
   - **Anti-Cheat Governance Plane**: Introduced shared-prefix 3-arm paired replay (`V3-Static` vs `Gen-0` Manual Seeds vs `Gen-1` Evolved), dual physical/deployment-equivalent `Decimal` cost ledgers, conservative `Guarded Cost`, and frozen two-layer promotion gates (`G0 -> G1 -> G2 -> G3`).

---

## 2. Multi-Agent Collaboration Architecture

### 2.1 Strict Role Separation & MCP v2.3 RBAC Mediation
CausalEvo enforces mechanical separation across four roles without heavy orchestration frameworks (`causalevo/mcp_proxy/`, `causalevo/runtime/`, `causalevo/v3/`):

| Role | Tool Access (MCP v2.3 RBAC) | Context Window Isolation | Primary Responsibility |
|---|---|---|---|
| **`Explorer`** | Read-only (`list_files`, `search_text`, `read_file`, `get_symbol_outline`, `read_artifact`) | Issue statement + repo outline + failure trace (on re-handoff) | Localize root cause and emit structured `EvidencePacket` (`file_path`, exact `symbol`, editable line span, code anchors) |
| **`ReproBuilder`** | Isolated script synthesis & execution against unmodified Base commit | Issue contract + target error description | Synthesize executable Python reproduction script; calibrated strictly to fail on Base with target failure (rejecting syntax/import/env errors) |
| **`Patcher`** | Controlled edit (`apply_file_edit`) + bounded read tools (test-file & symlink write protection enforced) | `EvidencePacket` anchors + runtime skill constraints + Verifier trace/diff feedback | Produce minimal, non-empty git diff; guarded by empty-diff interception and last-turn edit protocol |
| **`Verifier`** | Local reproduction runner + targeted `run_pytest` (strictly non-shell) | **Physically excludes Patcher CoT** (receives deterministic git diff + reproduction output only) | Validate candidate patch locally and emit structured failure frames to trigger `REPAIR_READY`; final scoring uses an isolated hidden SWE-bench `FAIL_TO_PASS` harness |

### 2.2 Bare Git Checkpoint Vault & Shared-Prefix Forked Replay
- Every pre-action step and `PreHandoffCheckpoint` (working tree, real git index, untracked files, serialized FSM state, remaining budget, and per-role artifact authorizations) is stored in a standalone bare `checkpoint_vault.git` (`causalevo/runtime/checkpoint.py`) with zero host `alternates` dependencies (`10/10` conformance invariants; measured local Windows restore latency `P50=595ms, P95=635ms`).
- In Phase 2, all three evaluation arms (`V3-Static`, `V3-Gen0`, `V3-Gen1`) fork from the **exact same `PreHandoffCheckpoint`**, eliminating upstream localization variance while accounting for full deployment-equivalent cost (`prefix_cost + suffix_cost`) via `DualCostLedger`.

---

## 3. Executable Skill Self-Evolution Mechanism

### 3.1 Strict Pydantic v2 ECA Skill DSL (`causalevo/v3/skill_dsl.py`)
Every evolved skill is a deterministic, auditable, serializable ECA rule validated under `ConfigDict(extra="forbid", strict=True, frozen=True)`:

- **6 Lifecycle Triggers**: `HANDOFF_READY`, `PATCH_PROGRESS`, `PATCH_PROPOSED`, `REPRO_CALIBRATED`, `VERIFY_COMPLETED`, `REPAIR_READY`.
- **20 Runtime Observation Fields**: Including `attempt`, `turns_left`, `anchor_count`, `candidate_files`, `repeated_read_ratio`, `edit_count`, `diff_files`, `diff_lines`, `repro_status`, `repro_failure_kind`, `target_in_diff`, `failure_signature_unchanged`, `has_exact_symbol`, `has_editable_span`, etc.
- **8 Executable Control Primitives** (`causalevo/v3/primitives.py`):
  1. `select_evidence(mode, top_k)` — rank and filter code anchors handed to `Patcher`.
  2. `constrain_reads(max_reads, scope, allow_single_fallback)` — bound `Patcher` file reads with an irreversible 3-state single-fallback release mechanism bound to `TaskSkillRuntimeState`.
  3. `request_edit(mode)` — enforce minimal, single-function, or multi-site edit discipline.
  4. `build_repro(strategy)` — choose issue-example, exception-contract, existing-test-variant, or boundary-case (shadow-only) reproduction strategy.
  5. `select_verification(scope)` — select repro-first, targeted-neighbor, or changed-module verification.
  6. `handoff_to_explorer_with_evidence(focus, max_turns)` — route failed repair attempts back to `Explorer` with targeted focus (`caller`, `callee`, `alternative_location`, `contract`, `failure_frame`).
  7. `force_repro_diff_feedback_to_patcher(mode)` — inject structured expected/actual trace and diff feedback on Attempt 2.
  8. `set_repair_origin(origin)` — reset Attempt 2 cleanly to `base` or continue from `current_patch`.

### 3.2 Closed-Loop Mutation & Anti-Cheat Promotion Pipeline
1. **Contrastive Trace Cards (`causalevo/v3/trace_cards.py`)**: Extracts paired task outcomes, read counts, diff status, repro status, and cost deltas between `Static` and parent skill trajectories on `Train`.
2. **Autonomous LLM Proposer (`causalevo/v3/proposer.py`)**: Reads trace cards (with zero hand-written hints) and outputs mutated ECA skill candidates paired with an explicit `hypothesis`, `predicted_benefit`, `predicted_harm`, `falsifiable_prediction`, and `mutation_rationale`.
3. **Multi-Stage Governance Gates (`causalevo/v3/gates.py`)**:
   - **G0 (Static Safety & Schema)**: Enforces strict Pydantic types, event-to-primitive allowlists, and non-trivial Train state coverage.
   - **G1 (Paired Counterfactual Replay)**: Replays candidate mutations from frozen Train snapshots to verify elimination of parent regressions before spending Dev budget.
   - **G2 (Two-Layer Dev Gate, 3-Arm Paired)**:
     - **System Gate (`Gen-1` vs `V3-Static`)**: Evaluates official resolution delta (`wins / losses`), zero-edit regression (`diff_harm`), and `Decimal` conservative **`Guarded Cost`** (for any task unsolved by the candidate, `guarded_cost = max(C_candidate, C_baseline)` so cheap early abandonment can never earn cost-reduction credit).
     - **Evolution Gate (`Gen-1` vs `Gen-0`)**: Measures evolutionary progress over the manual parent (`recovered_parent_diff_harms`, solved-task cost/token efficiency, and parent-regression guard).
   - **G3 (Blind Unseen Audit)**: Isolated budget compartment (`$0.864` reserved out of `$1.50`); executes **only** if G2 promotes.

---

## 4. Live Empirical Results (`deepseek/deepseek-chat`, Real SWE-bench Tasks)

### 4.1 Local SWE-bench Verification Infrastructure
Built a zero-Docker SWE-bench harness (`causalevo/evaluation/swebench_suite.py`, `scripts/prepare_v3_fresh_tasks.py`) with bare local Git mirrors and isolated Python 3.10 virtualenvs across 5 pure-Python repositories (`sympy`, `sphinx`, `pylint`, `flask`, `requests`). **61 tasks** passed empirical Gold-patch verification locally (`base_rc != 0 -> gold_rc == 0`): 41 historical + 20 fresh untouched tasks.

### 4.2 Phase 1A & 1B: Tripartite Reproduction Audit (`Base / Historical Bad Patch / Gold Patch`)
- **Phase 1A** (`10` historical false-pass tasks, `$0.01055`):
  - **Base Valid Rate**: **`9/10` (`90.0%`)**
  - **Validated Bad-Patch Catch Rate** (`Base FAIL ∧ Bad FAIL ∧ Gold PASS`): **`2/10` (`20.0%`)** (`sphinx-doc__sphinx-10435`, `sympy__sympy-24066`)
  - **Gold-Validated Repros**: `6/10` | **Overspec / Wrong Spec**: `2/10` (`pallets__flask-5063`, `pylint-dev__pylint-7114`) | **Infra Error**: `1/10`
- **Phase 1B** (`5` missed P1 tasks for `boundary_case` delta + `5` paired counterfactual skill replays, `$0.06320`):
  - Caught **`+1/5`** additional historical bad patch (`sphinx-doc__sphinx-10466`), bringing cumulative validated catches to **3**.
  - However, `3/5` boundary-case scripts over-constrained the Gold patch (`OVERSPEC_OR_WRONG_SPEC`), prompting a key governance decision: **`boundary_case` was downgraded to `SHADOW ONLY`** (logged for diagnostics, prohibited from blocking patches).
  - Paired counterfactual skill replays (`5` checkpoints): `V3-Static = 3/5` vs `V3-Skill = 3/5` (`+0 / -0` flips; single-task cost reductions observed on `sympy-24066` and `sympy-22456`).

### 4.3 Phase 2: Autonomous Self-Evolution & 3-Arm Governance Audit (Frozen Split `seed=20261217`)
Manifest: `split_manifest_r2_frozen.json` (`sha256=fa97903f13dcbf1b`) — **10 Train / 8 Dev / 16 Blind Unseen** (total Phase 2 physical spend `~$0.624` of `$1.50` cap).

#### Train & Autonomous LLM Mutation (`$0.318` Train + G1; Proposer `$0.00278`)
- On 10 Train tasks (`Static 4/10` vs frozen manual seeds `Gen-0 3/10`), `Gen-0` achieved `-42.3%` cost on `sympy-22456` (`$0.0189 -> $0.0109`), but caused a solve regression on `sphinx-9658`, a zero-edit harm on `sympy-21930`, and cost blowup on `sympy-23413`.
- Given only Contrastive Trace Cards (zero human hints), the LLM Proposer autonomously diagnosed `max_reads=1` + `allow_single_fallback=false` context starvation and synthesized **`Gen-1`**:
  - `sk_g1_L1_0_df283e09`: `HANDOFF_READY ∧ anchor_count >= 1 -> constrain_reads(max_reads=2, scope="anchors", allow_single_fallback=True) + select_evidence(mode="issue_match", top_k=4)`
  - `sk_g1_L2_1_32e5ed88`: `REPAIR_READY ∧ repro_status == PATCH_FAIL ∧ failure_signature_unchanged == True ∧ turns_left >= 6 -> set_repair_origin("base") + handoff_to_explorer_with_evidence("failure_frame", max_turns=1) + force_repro_diff_feedback_to_patcher("trace_and_diff")`

#### Dev 3-Arm Paired Evaluation (`8` Tasks, Deployment-Equivalent Cost = `prefix + suffix`, Physical Spend `$0.30607`)

| Metric | `V3-Static` (No Skills) | `V3-Gen0` (Manual Seeds) | `V3-Gen1` (LLM Evolved) | `Gen-1` vs `Gen-0` | `Gen-1` vs `V3-Static` |
|---|---:|---:|---:|---:|---:|
| **Official Resolved** | **3/8** | **3/8** | **3/8** | `+0 / -0` (`p=1.0`) | `+0 / -0` (`p=1.0`) |
| **Non-Empty Diffs** | 8/8 | 7/8 (`sphinx-9602` harm) | 7/8 (`flask-5063` harm) | Recovered `sphinx-9602` (`+1`), new harm (`-1`) | `diff_harm = 1` (`flask-5063`) |
| **Common Solved Cost (`n=3`)** | `$0.0344` | `$0.0404` | **`$0.0343`** | **`0.8509x` (`-14.9%`)** | `0.9990x` (`-0.1%`) |
| **Common Solved Token Ratio** | `1.0000x` | — | — | **`0.7153x` (`-28.5%`)** | `1.0221x` (`+2.2%`) |
| **Total Deploy Cost (`n=8`)** | `$0.1209` | `$0.1200` | `$0.1229` | `1.0243x` (raw) | `1.0161x` (raw) |
| **Guarded Cost Ratio (`n=8`)** | `1.0000x` | — | — | **`1.1270x`** | **`1.0954x` (`+9.54%`)** |
| **G2 Gate Verdict** | Default Active | Parent Reference | **`REJECT_SAFETY`** | `REJECT_PARENT_REGRESSION` | `REJECT_SAFETY` |

#### Three Key Scientific Findings from Phase 2
1. **Why 3-Arm Evaluation Is Mandatory**: Without `V3-Static`, a 2-arm `Gen-0 vs Gen-1` comparison would appear to show a `-28.5%` token / `-14.9%` USD self-evolution win on solved tasks. Comparing all three arms exposed that `Gen-1`'s `-$0.0061` solved-task reduction almost completely offset the `+$0.0060` overhead introduced by `Gen-0` itself.
2. **`Guarded Cost` Eliminates Cheap-Failure Gaming**: On `pallets__flask-5063`, `Gen-1` abandoned the task with zero edits at `$0.0083` (vs `V3-Static` `$0.0181`). Under raw averages this masked cost growth (`1.0161x`); `Guarded Cost` denied cost credit on unsolved tasks, exposing a `7.93 pp` gap (`1.0954x`) and triggering automatic rejection.
3. **Root Cause of Zero Net Gain over `V3-Static` (Actionable for `v3.1`)**:
   - **Zero-Entropy Observation Collapse**: On `10/10` Train tasks, `has_exact_symbol` and `has_editable_span` were uniformly `True` ($H=0$), so `HANDOFF_READY ∧ anchor_count >= 1` fired on `8/8` (`100%`) Dev tasks—turning a conditional skill into an unconditional global read cap that penalized healthy 1-attempt tasks (e.g., `sympy-22714`, `1 -> 2` attempts, `+44.7%` cost).
   - **Honest Fallback Attribution**: Live single-fallback release executed cleanly on `pylint-6386` (`reads_before=2 -> after=1`), whereas `sphinx-9602`'s diff recovery occurred with `fallback_used=False` (attributable to `max_reads=1 -> 2` or sampling, not fallback).
   - **Blind Unseen Protection**: Because `G2 = REJECT_SAFETY`, all **16 Unseen tasks** in `split_manifest_r2_frozen.json` remain strictly untouched.

---

## 5. Historical v1 & v2 Live Baselines (For Full Traceability)

- **v1 Live SWE-bench Pilot (`swebench_live_v2`, 20 tasks across 5 disjoint repos, `$1.1842`)**:
  - `R5_evolved_recovery_budget` (trained strictly on `sympy + requests`) uniquely recovered upstream localization failure `sphinx-doc__sphinx-11445` where `R1 / R1b / R1c / R2 / R3 / R4` all failed (`16.67%` vs `0.00%` against `R1/R4`), while `R1b_last_effective_write` recovered downstream failure `sphinx-10466` at `$0.00465` (`0%` false recovery) and `R0_global_retry` recovered both (`33.33%`).
- **v2 Fused Benchmark (`swebench_live_v2_fused`, 21 tasks across 3 disjoint repos, `$0.42101`)**:
  - Held-out 3×2 matrix (`R0/R6/R5v2@1` and `R0/R6_cascade/R7_evolved@2`) tied at `33.33%` recovery (`66.67%` E2E); Dev gate returned `INSUFFICIENT_EVIDENCE` (`0%` policy change), motivating the v3 shift from macro action-weight routing to executable ECA skill control and execution-plane upgrades.

---

## 6. Automated Verification Matrix (`63` Tests Across `17` Modules)

| Test Suite | Scope & Invariants Verified |
|---|---|
| `tests/test_v3_skill_dsl_and_repro.py` | Strict Pydantic v2 ECA DSL schema, G0 safety rules, `EvidencePacket` anchor selection, Base-calibrated `ReproBuilder`, typed primitive executor |
| `tests/test_v3_phase2_evolution.py` | Contrastive Trace Cards, LLM Proposer lineage & mutation parsing, `V3RepairLoop` isomorphism, G1/G2/G3 gate logic |
| `tests/test_v3_phase2_r2_frozen.py` | 14 Codex Round-2 frozen spec contracts + `Decimal` `Guarded Cost` precision, 3-state irreversible single fallback, `DualCostLedger`, `BudgetCompartmentGuard`, System+Evolution two-layer gating, `boundary_case` shadow-only isolation |
| `tests/test_v2_fused_architecture.py` | Action-family Dirichlet evolution, two-tier verifier gate, split action cache, 3×2 causal contrast matrix |
| `tests/test_snapshot_conformance.py`, `test_miniswe_adapter.py`, `test_budget_and_store.py` | 10-invariant bare-Git snapshot conformance, pre-action fork-to-pass, hard budget caps, SQLite immutable policy rollback |
| `tests/test_w2_mcp_proxy.py`, `test_w2_context_and_team.py`, `test_w3_admission_gates.py` | Real MCP v2.3 RBAC allowlists, symlink/test write protection, CoT-isolated `RoleContextCompiler`, W1–W2 P0 regression gates |
| `tests/test_w3_attribution_and_recovery.py`, `test_w3_5_codex_hardening.py` | ExecutionDependencyGraph v2 (`BFS + Reverse Topo DP`), exact $O(K\cdot N)$ Top-$K$ propensity DP brute-force check, arm-order swap, log-space McNemar |
| `tests/test_w4_policy_evolution.py`, `test_w4_5_codex_hardening.py` | Multi-head IPS L2 solvers (Armijo line search, exact centered Ridge), within-cluster task balancing, immutable SQL unique-active policy store |
| `tests/test_w5_llm_and_benchmark.py`, `test_w5_5_live_pilot_hardening.py`, `test_w6_dashboard.py` | Strict provider key isolation, JSON/bool repair, MCP tool contract validation, simulated & live benchmark runners, local observability dashboard REST API & rollback (`200` vs `409`) |

---

## 7. Next-Generation Research Directions (`v3.1`)

1. **Reactive Stagnation-Triggered Evolution (`PATCH_PROGRESS`)**: Shift skill activation from unconditional pre-handoff caps (`P(Fire) = 1.0`) to mid-execution stagnation detection (e.g., `read_count >= 4 ∧ repeated_read_ratio >= 0.50 ∧ edit_count == 0 ∧ turns_left >= 2`), tracking overlapping line-span re-reads of unchanged files so healthy runs remain completely unperturbed.
2. **Selection-Bias-Free Architecture Audit (`Phase 2B`)**: Execute a paired end-to-end 2-arm audit (`Legacy-Frozen` vs `V3-Static`) on fresh Gold-verified SWE-bench tasks to isolate the pure solve-rate contribution of v3's Multi-Agent Execution Plane independently of skill evolution.
