# CausalEvo Technical Architecture & Methodology Report

## 1. Problem Formulation & Honest Research Boundaries

Multi-agent software engineering pipelines fail in structurally diverse ways: upstream localization mistakes (`Explorer`), flawed code edits (`Patcher`), or verification errors (`Verifier`). Naive global retry (`R0`) wastes budget re-running valid prefixes, while last-step retry (`R1`) cannot undo upstream localization errors.

CausalEvo formulates **budget-constrained counterfactual recovery** as a strictly defined, falsifiable policy learning problem:

1. **Online Execution & Pre-Action Checkpointing**: Every role step $t$ captures an immutable pre-action workspace + FSM + budget checkpoint $S_{t-1}$ into a bare Git vault (`checkpoint_vault.git`).
2. **Tiered-Evidence Execution Dependency Graph**: On failure, an online-only forward-time DAG $G = (V, E)$ is constructed from audited MCP tool edges, structured handoffs, and content-addressed artifact references — **never** reading hidden tests or gold patches.
3. **Offline Feedback Collection (Control vs Treatment)**: On `train_repos`, an $\varepsilon$-greedy without-replacement selector picks $K$ candidate checkpoints while recording exact marginal Top-$K$ inclusion probabilities $\pi_i$. At each candidate $S_{t-1}$, paired **Control** (original policy replay) and **Treatment** (role-specific Oracle-free intervention) branches are executed under randomized arm order.
4. **Multi-Head Offline Policy Learning**: Rather than regressing on high-variance `lift / max(cost, 1e-6)` ratios or conflating maximum causal lift with maximum `Recovery@B`, CausalEvo independently fits:
   - $\hat{p}_T(x) = \sigma(w_T^\top x + b_T)$: recovery success probability under intervention;
   - $\hat{p}_C(x) = \sigma(w_C^\top x + b_C)$: natural-retry baseline probability (Control subset);
   - $\hat{c}_T(x) = \max(0, w_{\text{cost}}^\top x + b_{\text{cost}})$: expected incremental USD cost.
   Online deployment uses the budget-aware Lagrangian surrogate $S(x) = \hat{p}_T(x) - \lambda \hat{c}_T(x)$ (`recovery_budget`), with $\lambda$ calibrated on disjoint `dev_repos`, while $S_\Delta(x) = \hat{p}_T(x) - \hat{p}_C(x) - \lambda \hat{c}_T(x)$ (`control_calibrated_lift`) serves as an explicit causal-lift ablation.
5. **Strict Non-Goals & Scope Honesty**:
   - `ExecutionDependencyGraph` is **not** claimed to be a proven causal graph prior to intervention; only paired Control/Treatment lift establishes empirical `PositiveEffect` vs `NegativeEffect` vs `Recovered`.
   - Single-candidate $S(x)$ scoring is a practical proxy for multi-step sequential `Recovery@B`, not a dynamic-programming optimal policy over correlated trials.
   - Observed-subset offline Top-1 re-ranking (`observed_subset_top1_recovery`) is explicitly distinguished from full-candidate policy value and rejected when $K = 1$.

---

## 2. Adversarial Engineering Hardening Log (Codex Cross-Audit Trail)

CausalEvo underwent three dedicated rounds of adversarial code and methodology audits during development, with every P0 defect fixed and locked under automated regression tests:

| Audit Stage | Key Defects Caught & Hardened | Regression Gate |
|---|---|---|
| **W1–W2 Audit (9 P0s)** | Mid-role FSM resumption; persistent bare `checkpoint_vault.git` (zero `alternates`, survives parent cleanup); branch traversal/clobber guards; case-insensitive test-file + symlink protection; Verifier `run_pytest` proof (`UNVERIFIED_PASS_CLAIM`); composite `(root_run_id, branch_id)` SQL isolation & inherited branch budget; pre-step `>=` budget check & `UnknownModelPricingError`; failed writes excluded from effective edges; per-role artifact authorization. | `tests/test_w3_admission_gates.py` (5 gates) |
| **W3 Audit (7 P0s + Method)** | Replaced BFS `best_ev` propagation bug with exact reverse-topological DP; downgraded `write_to_test` from `1.00` to `0.85` (referenced) / `0.50` (unreferenced); excluded resolved historical failures from terminal anchors; built exact $O(K\cdot N)$ marginal Top-$K$ inclusion DP (`epsilon_inclusion_probabilities`); separated online `recover_under_budget` from offline `collect_counterfactual_data`; pushed hard USD & token caps into forked branches & `LLMJudgeRanker`; recorded `RecoveryAttempt` history for exact `Recovery@B`; switched McNemar to log-space `math.lgamma`; replaced string-guessed GT step ID with `res.overridden_step_id`. | `tests/test_w3_5_codex_hardening.py` (5 suites) |
| **W4 Audit (7 P0s + Math)** | Enforced immutable `INSERT` policy store + SQL `ux_one_active_policy` partial unique index; blocked rollback to never-activated snapshots; required explicit validation evidence in `promote_with_gate`; hard-rejected validation repo/record leakage & $K=1$ offline gates; built frozen shared validation manifests; replaced record-count division with exact within-`(repo, task_id)` cluster IPS normalization (1:1 task weight); centered Ridge for zero intercept shrinkage; handled all-0/all-1 logistic degeneracy + Armijo line search. | `tests/test_w4_5_codex_hardening.py` (16 assertions) |
| **W5–W6 Integration** | Resolved relative `--output-dir` hidden-test paths in `materialize_task_repo`; verified OpenAI-compatible cached-token & Judge billing; verified all Dashboard REST & rollback HTTP `200`/`409` contracts. | `tests/test_w5_llm_and_benchmark.py`, `tests/test_w6_dashboard.py` |

---

## 3. Verification Matrix (31 Automated Tests)

| Test Module | Coverage |
|---|---|
| `tests/test_budget_and_store.py` | Budget hard cap, SQLite policy rollback, JSONL export, artifact line-slicing |
| `tests/test_snapshot_conformance.py` | 10-invariant zero-LLM snapshot conformance (staged/unstaged/untracked/nested fork) |
| `tests/test_miniswe_adapter.py` | Pre-action checkpoint fork-to-pass & mini-swe-agent v2 contract |
| `tests/test_w2_mcp_proxy.py` | Real MCP v2 RBAC allowlist, non-shell enforcement, test write protection, audit edges |
| `tests/test_w2_context_and_team.py` | 3-role controller, Verifier CoT isolation, observation masking, paired B0/B1 |
| `tests/test_w3_admission_gates.py` | 5 W1–W2 Codex P0 regression gates |
| `tests/test_w3_attribution_and_recovery.py` | Ancestor-stitched dependency graph, fault injection, Control calibration, R0–R4, metrics |
| `tests/test_w3_5_codex_hardening.py` | 4-node DAG max-product counterexample, exact Top-$K$ DP brute-force check, arm-order swap, hard budget propagation, log-space McNemar |
| `tests/test_w4_policy_evolution.py` | Codex max-lift vs Recovery@B counterexample, degradation gate, unseen-repo closed-loop evolution |
| `tests/test_w4_5_codex_hardening.py` | Immutable policy store, 5 P0 promotion gate guards, finite-diff gradient, exact centered Ridge, binomial equivalence, within-cluster task balancing |
| `tests/test_w5_llm_and_benchmark.py` | `.env` provider config, fake-transport OpenAI 3-role & Judge billing, 3-split cross-repo benchmark |
| `tests/test_w6_dashboard.py` | Dashboard HTML UI, all REST endpoints, published-only rollback (`200` vs `409`) |

---

## 4. Reproducing Full Experiments & Live LLM Evaluation

1. **Deterministic 10-task cross-repo benchmark** (zero API cost):
   `scripts/run_benchmark.py --mode simulated --output-dir .causalevo_data/w5_demo --lambdas 0.0,2.0,10.0`
2. **Live LLM pilot** (requires `DEEPSEEK_API_KEY` or `OPENAI_API_KEY` in `.env`):
   `scripts/run_benchmark.py --live-smoke --env-file .env --output-dir .causalevo_data/live_smoke`
3. **Interactive visual inspection**:
   `scripts/run_dashboard.py --data-dir .causalevo_data/w5_demo --port 8765`
