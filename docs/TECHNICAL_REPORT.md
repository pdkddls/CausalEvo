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
   Online deployment uses the budget-aware Lagrangian surrogate $S(x) = \hat{p}_T(x) - \lambda \hat{c}_T(x)$ (`recovery_budget`), with $\lambda$ calibrated on disjoint `dev_repos`, while $S_\Delta(x) = \hat{p}_T(x) - \hat{p}_C(x) - \lambda \hat{c}_T(x)$ (`control_calibrated_lift`) and uniform-weight `R5_ablation_no_ips` serve as explicit controlled ablations.
5. **Strict Non-Goals & Scope Honesty**:
   - `ExecutionDependencyGraph` is **not** claimed to be a proven causal graph prior to intervention; only paired Control/Treatment lift establishes empirical `PositiveEffect` vs `NegativeEffect` vs `Recovered`.
   - Single-candidate $S(x)$ scoring is a practical proxy for multi-step sequential `Recovery@B`, not a dynamic-programming optimal policy over correlated trials.
   - Observed-subset offline Top-1 re-ranking (`observed_subset_top1_recovery`) is explicitly distinguished from full-candidate policy value and rejected when $K = 1$.

---

## 2. Live LLM SWE-bench Verified/Lite Cross-Repo Pilot (`deepseek/deepseek-chat`)

To evaluate CausalEvo beyond deterministic simulation, we built a zero-Docker local SWE-bench harness (`causalevo/evaluation/swebench_suite.py`) backed by local bare Git mirrors, isolated per-repository Python 3.10 virtual environments, and side-effect-free official `FAIL_TO_PASS` hidden evaluation. Across 5 strictly disjoint open-source Python repositories, 41 tasks passed empirical Gold-Patch verification (`base_rc == 1 -> gold_rc == 0` locally), and 20 tasks were executed end-to-end with live **`deepseek/deepseek-chat`** (`experiment_id=swebench_live_v2`, total spend **`$1.1842`**, hard extra recovery cap `$0.04` / `160,000` tokens, `top_k=1`):

- **Train Repos (Disjoint)**: `psf/requests` (2 tasks), `sympy/sympy` (6 tasks) — B1 resolved `4/8 (50.0%)`, leaving `4` natural failures (`psf__requests-6028`, `psf__requests-5414`, `sympy__sympy-24443`, `sympy__sympy-24066`). Offline paired collection (`collect_top_k=3`) produced 12 valid counterfactual records (`ESS=12.0`, `treatment_logloss=0.3736`, `cost_rmse=$0.00194`), naturally spanning all four honest labels: `PositiveEffect=1` (`sympy-24066`), `NegativeEffect=1` (`sympy-24443`), `Recovered=3` (`requests-5414`), `Inconclusive=7`.
- **Dev Repo (Disjoint)**: `pylint-dev/pylint` (4 tasks) — B1 resolved `1/4 (25.0%)`, leaving `3` natural failures. Pareto sweep over $\lambda \in \{0.0, 2.0\}$ selected and promoted `evolved_rec_lam2_0` (lower dev recovery cost `$0.0162` vs `$0.0187` at $\lambda=0.0$, zero regression vs `R4`).
- **Held-Out Unseen Repos (Disjoint)**: `pallets/flask` (3 tasks), `sphinx-doc/sphinx` (5 tasks) — B1 resolved `2/8 (25.0%)` (`pallets__flask-5014`, `sphinx-doc__sphinx-10449`), leaving `6` natural failures evaluated identically across all 10 methods:

| Method | Cond. Recovery (`n=6`) | End-to-End Solve (`n=8`) | False Recovery `P(Hidden Fail \| Public Pass)` | Mean Extra USD | Mean Extra Tokens | Unseen Task Recovered |
|---|---:|---:|---:|---:|---:|---|
| `R0_global_retry` | **33.33%** (2/6) | **50.00%** (4/8) | 50.00% (2/4) | $0.014816 | 106,239 | `sphinx-11445`, `sphinx-10466` |
| `R1_last_step` | 0.00% (0/6) | 25.00% (2/8) | N/A (0/0) | $0.000860 | 6,405 | — |
| `R1b_last_effective_write` | 16.67% (1/6) | 37.50% (3/8) | **0.00%** (0/1) | **$0.004654** | 31,005 | `sphinx-10466` |
| `R1c_last_patcher` | 16.67% (1/6) | 37.50% (3/8) | 50.00% (1/2) | $0.006675 | 47,070 | `sphinx-10466` |
| `R2_random` | 16.67% (1/6) | 37.50% (3/8) | 50.00% (1/2) | $0.011514 | 81,474 | `sphinx-10466` |
| `R3_llm_judge` | 16.67% (1/6) | 37.50% (3/8) | 50.00% (1/2) | $0.006601 | 41,221 | `sphinx-10466` |
| `R4_dependency_graph_heuristic` | 0.00% (0/6) | 25.00% (2/8) | N/A (0/0) | $0.003021 | 21,306 | — |
| `R5_evolved_recovery_budget` | 16.67% (1/6) | 37.50% (3/8) | 50.00% (1/2) | $0.015078 | 104,333 | **`sphinx-11445`** |
| `R5_ablation_control_lift` | 0.00% (0/6) | 25.00% (2/8) | 100.00% (1/1) | $0.002403 | 17,288 | — |
| `R5_ablation_no_ips` | 16.67% (1/6) | 37.50% (3/8) | 50.00% (1/2) | $0.015576 | 109,862 | `sphinx-10466` |

### Key Empirical Takeaways & Honest Limitations

1. **Failure-Mode Complementarity Discovered in the Wild**:
   - On `sphinx-doc__sphinx-11445` (an **upstream localization / zero-edit B1 failure**), `R5_evolved_recovery_budget` (trained strictly on `sympy + requests`) rolled back to upstream `Explorer` and **succeeded where every downstream and flat-log baseline (`R1`, `R1b`, `R1c`, `R2`, `R3`, `R4`, `R5_control_lift`, `R5_no_ips`) failed**.
   - On `sphinx-doc__sphinx-10466` (a **downstream Patcher bug** where an effective edit already existed), the simple strong baseline `R1b_last_effective_write` recovered at **1/3 the cost** (`$0.00465` vs `$0.01508`) with `0%` false recovery.
   - `R0_global_retry` recovered both tasks (`33.33%`, lifting End-to-End solve rate from `25.0%` to `50.0%`), demonstrating that small-sample (`n_train=12`) 9-dim structural learning alone does not yet dominate full restart across mixed failure modes without trajectory-level failure-mode / semantic features (`has_effective_write`, traceback overlap) and larger training pools.
2. **Real-World False Recovery Bottleneck**: Because SWE-bench `base_commit` repositories pass existing regression tests even when a patch fails to fix the target issue, `50%` of public Verifier `pass` verdicts on held-out recovery branches failed hidden `FAIL_TO_PASS` tests (`False Recovery Rate = 50%` for `R0`/`R5`/`R3`/`R1c`/`R2`, `100%` for `R5_control_lift`). Reducing premature Verifier acceptance is a first-order priority for v2.
3. **Statistical Honesty**: With $n=6$ held-out natural failures, all pairwise McNemar tests yield $p = 1.0000$; this pilot establishes real-world end-to-end feasibility, cost structure, and failure mechanisms rather than claiming statistically significant superiority over strong baselines.

---

## 3. Verification Matrix (37 Automated Tests)

| Test Module | Coverage |
|---|---|
| `tests/test_budget_and_store.py` | Budget hard cap, SQLite policy rollback, JSONL export, artifact line-slicing |
| `tests/test_snapshot_conformance.py` | 10-invariant zero-LLM snapshot conformance (staged/unstaged/untracked/nested fork) |
| `tests/test_miniswe_adapter.py` | Pre-action checkpoint fork-to-pass & mini-swe-agent v2 contract |
| `tests/test_w2_mcp_proxy.py` | Real MCP v2 RBAC allowlist, non-shell enforcement, test write protection, audit edges |
| `tests/test_w2_context_and_team.py` | 3-role controller, Verifier CoT isolation, observation masking, paired B0/B1 |
| `tests/test_w3_admission_gates.py` | 5 W1–W2 P0 regression gates |
| `tests/test_w3_attribution_and_recovery.py` | Ancestor-stitched dependency graph, fault injection, Control calibration, R0–R4, metrics |
| `tests/test_w3_5_codex_hardening.py` | 4-node DAG max-product counterexample, exact Top-$K$ DP brute-force check, arm-order swap, hard budget propagation, log-space McNemar |
| `tests/test_w4_policy_evolution.py` | Max-lift vs Recovery@B counterexample, degradation gate, unseen-repo closed-loop evolution |
| `tests/test_w4_5_codex_hardening.py` | Immutable policy store, 5 P0 promotion gate guards, finite-diff gradient, exact centered Ridge, binomial equivalence, within-cluster task balancing |
| `tests/test_w5_llm_and_benchmark.py` | `.env` provider config, fake-transport OpenAI 3-role & Judge billing, 3-split cross-repo benchmark |
| `tests/test_w5_5_live_pilot_hardening.py` | MCP v2 `input_schema` injection & argument validation, strict provider key isolation, capabilities, JSON/bool repair, missing-usage guard, selective HTTP retry, `LastEffectiveWrite`/`LastPatcher`, `False Recovery Rate`, empty-failure safety, global cost stop-loss, `No-IPS` |
| `tests/test_w6_dashboard.py` | Dashboard HTML UI, all REST endpoints, published-only rollback (`200` vs `409`) |

---

## 4. Reproducing Full Experiments & Live LLM Evaluation

1. **Deterministic 10-task cross-repo simulation** (zero API cost):
   `scripts/run_benchmark.py --mode simulated --output-dir .causalevo_data/w5_demo --lambdas 0.0,2.0,10.0`
2. **Level-1 live preflight & Level-2 live smoke** (requires matching provider key in `.env`):
   `scripts/run_benchmark.py --live-preflight --env-file .env`
   `scripts/run_benchmark.py --live-smoke --env-file .env --output-dir .causalevo_data/live_smoke --max-total-cost-usd 0.50`
3. **Real SWE-bench Verified/Lite live cross-repo pilot**:
   `scripts/run_benchmark.py --mode live --suite swebench --env-file .env --output-dir D:\causalevo_data\live_swebench_v2 --max-tasks-per-split "train=8,dev=4,heldout=8" --max-extra-cost-usd 0.04 --max-extra-tokens 160000 --max-total-cost-usd 2.00`
4. **Interactive visual inspection**:
   `scripts/run_dashboard.py --data-dir D:\causalevo_data\live_swebench_v2 --port 8765`

---

## Appendix: Adversarial Engineering Hardening Log

| Stage | Key Defects Caught & Hardened | Regression Gate |
|---|---|---|
| **W1–W2 Hardening** | Mid-role FSM resumption; persistent bare `checkpoint_vault.git` (zero `alternates`, survives parent cleanup); branch traversal/clobber guards; case-insensitive test-file + symlink protection; Verifier `run_pytest` proof (`UNVERIFIED_PASS_CLAIM`); composite `(root_run_id, branch_id)` SQL isolation & inherited branch budget; pre-step `>=` budget check & `UnknownModelPricingError`; failed writes excluded from effective edges; per-role artifact authorization. | `tests/test_w3_admission_gates.py` |
| **W3 Hardening** | Exact reverse-topological DP for `best_ev`; calibrated `write_to_test` weights (`0.85` referenced / `0.50` unreferenced); excluded resolved historical failures from terminal anchors; exact $O(K\cdot N)$ marginal Top-$K$ inclusion DP (`epsilon_inclusion_probabilities`); separated online `recover_under_budget` from offline `collect_counterfactual_data`; pushed hard USD & token caps into forked branches & `LLMJudgeRanker`; `RecoveryAttempt` history for exact `Recovery@B`; log-space `math.lgamma` McNemar; `res.overridden_step_id`. | `tests/test_w3_5_codex_hardening.py` |
| **W4 Hardening** | Immutable `INSERT` policy store + SQL `ux_one_active_policy` partial unique index; blocked rollback to never-activated snapshots; explicit validation evidence required in `promote_with_gate`; validation repo/record leakage & $K=1$ offline gates; frozen shared validation manifests; exact within-`(repo, task_id)` cluster IPS normalization; centered Ridge (zero intercept shrinkage); constant-label logistic fallback + Armijo line search. | `tests/test_w4_5_codex_hardening.py` |
| **W5.5 & Live SWE-bench Hardening** | Fixed MCP v2 `Tool.input_schema` discovery & injected compact JSON tool contracts into `RoleContextCompiler`; runtime `INVALID_TOOL_ARGUMENTS` validation; strict provider-bound API keys; explicit `wire_model` & `ModelCapabilities`; strict JSON/bool parsing + 1-shot repair retry; missing-usage guard; selective HTTP/SSL retry + fail-fast on transport errors; preserved file LF line endings in `apply_file_edit`; turn-budget visibility & safe `run_pytest -k`/node-ID support. | `tests/test_w5_5_live_pilot_hardening.py` |
