from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from causalevo.attribution.dependency_graph import RANKER_FEATURE_NAMES
from causalevo.attribution.ranker import DEFAULT_HEURISTIC_POLICY, LinearPolicyRanker
from causalevo.core.schemas import PolicySnapshot, RecoveryRecord
from causalevo.evaluation.metrics import PairedComparisonReport, paired_comparison
from causalevo.memory.store import SQLiteStore


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _softplus(z: float) -> float:
    if z > 0.0:
        return z + math.log1p(math.exp(-z))
    return math.log1p(math.exp(z))


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Exact Gaussian elimination with partial pivoting for small dense systems (10x10)."""
    n = len(b)
    mat = [list(row) + [float(b[i])] for i, row in enumerate(a)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot_row][col]) < 1e-14:
            raise ValueError(f"Singular linear system at column {col}")
        if pivot_row != col:
            mat[col], mat[pivot_row] = mat[pivot_row], mat[col]

        piv = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= piv

        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                mat[r][j] -= factor * mat[col][j]

    return [mat[i][n] for i in range(n)]


def fit_weighted_logistic_l2(
    x_rows: list[list[float]],
    y_vals: list[float],
    sample_weights: list[float],
    *,
    l2_alpha: float = 1.0,
    max_iter: int = 60,
    tol: float = 1e-8,
) -> tuple[list[float], float, float]:
    """Fit L2-regularized weighted logistic regression (unpenalized intercept) via damped Newton/IRLS.

    Minimizes:
        (1 / W) * sum_i w_i * [softplus(z_i) - y_i * z_i] + (l2_alpha / 2) * ||w||_2^2
    where z_i = w^T x_i + b and y_i in [0, 1].

    Returns: (weights, intercept, weighted_logloss)
    """
    if not x_rows or len(x_rows) != len(y_vals) or len(x_rows) != len(sample_weights):
        raise ValueError("Mismatched or empty inputs for weighted logistic regression")
    if l2_alpha <= 0.0:
        raise ValueError(f"l2_alpha must be > 0 for strict convexity, got {l2_alpha}")

    n = len(x_rows)
    p = len(x_rows[0])
    d = p + 1  # last coordinate is unpenalized intercept
    w_sum = sum(sample_weights)
    if w_sum <= 0.0:
        raise ValueError("Sum of sample_weights must be > 0")

    aug_x = [[*row, 1.0] for row in x_rows]
    # Initialize intercept at weighted log-odds of y for fast convergence
    y_mean = sum(w * y for w, y in zip(sample_weights, y_vals)) / w_sum
    y_clip = min(1.0 - 1e-6, max(1e-6, y_mean))
    theta = [0.0] * p + [math.log(y_clip / (1.0 - y_clip))]

    def _objective(th: list[float]) -> float:
        loss = 0.0
        for row, y, sw in zip(aug_x, y_vals, sample_weights):
            z = sum(t * xv for t, xv in zip(th, row))
            loss += sw * (_softplus(z) - y * z)
        reg = 0.5 * l2_alpha * sum(th[j] * th[j] for j in range(p))
        return (loss / w_sum) + reg

    cur_obj = _objective(theta)
    for _ in range(max_iter):
        grad = [0.0] * d
        hess = [[0.0] * d for _ in range(d)]

        for row, y, sw in zip(aug_x, y_vals, sample_weights):
            z = sum(t * xv for t, xv in zip(theta, row))
            prob = _sigmoid(z)
            err = sw * (prob - y) / w_sum
            h_w = sw * max(prob * (1.0 - prob), 1e-9) / w_sum
            for j in range(d):
                xj = row[j]
                grad[j] += err * xj
                if xj == 0.0:
                    continue
                for k in range(j, d):
                    hess[j][k] += h_w * xj * row[k]

        # Symmetrize & add L2 penalty on feature weights (intercept unpenalized, tiny stabilizer)
        for j in range(d):
            for k in range(j):
                hess[j][k] = hess[k][j]
            if j < p:
                grad[j] += l2_alpha * theta[j]
                hess[j][j] += l2_alpha
            else:
                hess[j][j] += 1e-8

        delta = _solve_linear_system(hess, grad)
        max_step = max(abs(v) for v in delta)

        # Backtracking line search for guaranteed monotonic descent
        step_size = 1.0
        next_theta = theta
        next_obj = cur_obj
        for _ in range(25):
            cand = [t - step_size * dv for t, dv in zip(theta, delta)]
            cand_obj = _objective(cand)
            if cand_obj <= cur_obj + 1e-12:
                next_theta = cand
                next_obj = cand_obj
                break
            step_size *= 0.5

        theta = next_theta
        if abs(cur_obj - next_obj) < tol and max_step * step_size < tol:
            cur_obj = next_obj
            break
        cur_obj = next_obj

    # Compute pure unregularized weighted log-loss for diagnostics
    logloss = 0.0
    for row, y, sw in zip(aug_x, y_vals, sample_weights):
        z = sum(t * xv for t, xv in zip(theta, row))
        logloss += sw * (_softplus(z) - y * z)
    logloss /= w_sum
    return theta[:p], theta[p], logloss


def fit_weighted_ridge(
    x_rows: list[list[float]],
    y_vals: list[float],
    sample_weights: list[float],
    *,
    l2_alpha: float = 1.0,
) -> tuple[list[float], float, float]:
    """Closed-form weighted L2 ridge regression (unpenalized intercept) for expected cost c_T(x).

    Returns: (weights, intercept, weighted_rmse)
    """
    if not x_rows or len(x_rows) != len(y_vals) or len(x_rows) != len(sample_weights):
        raise ValueError("Mismatched or empty inputs for weighted ridge regression")
    if l2_alpha <= 0.0:
        raise ValueError(f"l2_alpha must be > 0, got {l2_alpha}")

    p = len(x_rows[0])
    d = p + 1
    w_sum = sum(sample_weights)
    if w_sum <= 0.0:
        raise ValueError("Sum of sample_weights must be > 0")

    aug_x = [[*row, 1.0] for row in x_rows]
    xtx = [[0.0] * d for _ in range(d)]
    xty = [0.0] * d

    for row, y, sw in zip(aug_x, y_vals, sample_weights):
        wt = sw / w_sum
        for j in range(d):
            xj = row[j]
            xty[j] += wt * xj * y
            for k in range(j, d):
                xtx[j][k] += wt * xj * row[k]

    for j in range(d):
        for k in range(j):
            xtx[j][k] = xtx[k][j]
        xtx[j][j] += l2_alpha if j < p else 1e-9

    theta = _solve_linear_system(xtx, xty)
    mse = 0.0
    for row, y, sw in zip(aug_x, y_vals, sample_weights):
        pred = sum(t * xv for t, xv in zip(theta, row))
        mse += sw * ((pred - y) ** 2)
    rmse = math.sqrt(mse / w_sum)
    return theta[:p], theta[p], rmse


@dataclass
class OfflineValidationReport:
    policy_version: str
    n_runs: int
    n_records: int
    top1_expected_recovery: float
    top1_expected_lift: float | None
    pairwise_ranking_auc: float
    mean_treatment_logloss: float


@dataclass
class EvolutionResult:
    candidate_policy: PolicySnapshot
    incumbent_policy: PolicySnapshot
    promoted: bool
    reason: str
    incumbent_val: OfflineValidationReport | None = None
    candidate_val: OfflineValidationReport | None = None
    live_comparison: PairedComparisonReport | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


class PolicyEvolver:
    """Offline execution-feedback policy evolver for CausalEvo (W4).

    Design aligned with Codex W3/W3.5 review:
    1. Strictly reads ONLY `split='train' AND purpose='offline_collection'` records with verified
       `hidden_eval_present=True`, enforcing disjoint `train_repos` vs `held_out_repos`.
    2. NEVER regresses on extreme `lift / max(cost, 1e-6)`! Instead separately fits:
       - Treatment recovery probability head:  p_T(x) = sigma(w_T^T x + b_T)
       - Control baseline probability head:    p_C(x) = sigma(w_C^T x + b_C)
       - Expected incremental cost head:       c_T(x) = max(0, w_cost^T x + b_cost)
       using clipped self-normalized IPS (exact Top-K `marginal_inclusion_prob`) + task-cluster balancing.
    3. Combines heads according to explicit `objective_mode`:
       - `recovery_budget`:         p_T(x) - cost_lambda * c_T(x)           (maximizes Recovery@B)
       - `control_calibrated_lift`: p_T(x) - p_C(x) - cost_lambda * c_T(x)  (causal lift ablation)
    4. Gates promotion on non-degradation over incumbent policy and supports one-click SQLite rollback.
    """

    def __init__(
        self,
        store: SQLiteStore,
        *,
        feature_names: list[str] | None = None,
        min_propensity: float = 1e-3,
        max_ips_weight: float = 10.0,
        balance_by_task: bool = True,
        min_train_records: int = 4,
    ) -> None:
        self.store = store
        self.feature_names = list(feature_names or RANKER_FEATURE_NAMES)
        self.min_propensity = min_propensity
        self.max_ips_weight = max_ips_weight
        self.balance_by_task = balance_by_task
        self.min_train_records = min_train_records

    def ensure_baseline_policy_registered(self) -> PolicySnapshot:
        """Ensure Round-0 `DEFAULT_HEURISTIC_POLICY` exists and is active if no policy is stored."""
        active = self.store.get_active_policy()
        if active is not None:
            return active
        self.store.save_policy_snapshot(DEFAULT_HEURISTIC_POLICY, activate=True)
        return DEFAULT_HEURISTIC_POLICY.model_copy(update={"is_active": True})

    def _extract_feature_vector(self, rec: RecoveryRecord) -> list[float]:
        vec: list[float] = []
        for fname in self.feature_names:
            if fname not in rec.graph_features:
                raise KeyError(
                    f"Record {rec.record_id!r} missing required feature {fname!r}"
                )
            vec.append(float(rec.graph_features[fname]))
        return vec

    def compute_sample_weights(self, records: list[RecoveryRecord]) -> tuple[list[float], float]:
        """Compute clipped self-normalized IPS * task-balanced weights and Kish Effective Sample Size."""
        task_counts: dict[str, int] = {}
        for rec in records:
            task_counts[rec.task_id] = task_counts.get(rec.task_id, 0) + 1

        raw_weights: list[float] = []
        for rec in records:
            pi = float(rec.marginal_inclusion_prob)
            if pi <= 0.0:
                raise ValueError(
                    f"Record {rec.record_id!r} has non-positive marginal_inclusion_prob={pi}"
                )
            ips = min(1.0 / max(pi, self.min_propensity), self.max_ips_weight)
            if self.balance_by_task:
                ips /= float(task_counts[rec.task_id])
            raw_weights.append(ips)

        total = sum(raw_weights)
        n = float(len(records))
        norm = [w * (n / total) for w in raw_weights] if total > 0.0 else [1.0] * len(records)
        sum_w = sum(norm)
        sum_w2 = sum(w * w for w in norm)
        ess = (sum_w * sum_w) / sum_w2 if sum_w2 > 0.0 else 0.0
        return norm, ess

    def load_isolated_training_records(
        self,
        *,
        train_repos: set[str] | None = None,
        held_out_repos: set[str] | None = None,
        experiment_id: str | None = None,
    ) -> list[RecoveryRecord]:
        """Load strictly isolated training records (`split='train'`, `purpose='offline_collection'`)."""
        if train_repos is not None and held_out_repos is not None:
            overlap = train_repos & held_out_repos
            if overlap:
                raise ValueError(
                    f"Repo leakage detected: overlap between train_repos and held_out_repos: {sorted(overlap)}"
                )

        raw = self.store.list_training_recovery_records(
            allowed_repos=train_repos,
            excluded_repos=held_out_repos,
            experiment_id=experiment_id,
        )
        valid: list[RecoveryRecord] = []
        for rec in raw:
            if not rec.hidden_eval_present:
                continue
            if rec.treatment_pass_rate is None and not rec.raw_treatment_outcomes:
                continue
            if not all(f in rec.graph_features for f in self.feature_names):
                continue
            valid.append(rec)
        return valid

    def fit_candidate_policy(
        self,
        *,
        policy_version: str,
        train_repos: set[str] | None = None,
        held_out_repos: set[str] | None = None,
        experiment_id: str | None = None,
        objective_mode: Literal["recovery_budget", "control_calibrated_lift"] = "recovery_budget",
        l2_alpha: float = 1.0,
        cost_lambda: float = 0.0,
        parent_version: str | None = None,
    ) -> PolicySnapshot:
        """Fit a new regularized multi-head PolicySnapshot from isolated offline training records."""
        if cost_lambda < 0.0:
            raise ValueError(f"cost_lambda must be >= 0, got {cost_lambda}")

        records = self.load_isolated_training_records(
            train_repos=train_repos,
            held_out_repos=held_out_repos,
            experiment_id=experiment_id,
        )
        if len(records) < self.min_train_records:
            raise ValueError(
                f"Insufficient valid training records: got {len(records)}, require >= {self.min_train_records}"
            )

        x_rows = [self._extract_feature_vector(r) for r in records]
        y_trt = [
            (
                sum(1.0 for ok in r.raw_treatment_outcomes if ok) / float(len(r.raw_treatment_outcomes))
                if r.raw_treatment_outcomes
                else float(r.treatment_pass_rate or 0.0)
            )
            for r in records
        ]
        costs = [
            (
                sum(r.raw_treatment_costs_usd) / float(len(r.raw_treatment_costs_usd))
                if r.raw_treatment_costs_usd
                else float(r.cost_usd)
            )
            for r in records
        ]
        sample_weights, ess = self.compute_sample_weights(records)

        # 1. Fit Treatment probability head p_T(x)
        w_t, b_t, trt_logloss = fit_weighted_logistic_l2(
            x_rows, y_trt, sample_weights, l2_alpha=l2_alpha
        )

        # 2. Fit Control baseline probability head p_C(x) on records with Control replay
        ctrl_indices = [
            i
            for i, r in enumerate(records)
            if r.raw_control_outcomes or r.control_pass_rate is not None
        ]
        w_c: list[float] = []
        b_c = 0.0
        ctrl_logloss: float | None = None
        if ctrl_indices:
            x_ctrl = [x_rows[i] for i in ctrl_indices]
            y_ctrl = [
                (
                    sum(1.0 for ok in records[i].raw_control_outcomes if ok)
                    / float(len(records[i].raw_control_outcomes))
                    if records[i].raw_control_outcomes
                    else float(records[i].control_pass_rate or 0.0)
                )
                for i in ctrl_indices
            ]
            sw_ctrl = [sample_weights[i] for i in ctrl_indices]
            w_c, b_c, ctrl_logloss = fit_weighted_logistic_l2(
                x_ctrl, y_ctrl, sw_ctrl, l2_alpha=l2_alpha
            )
        elif objective_mode == "control_calibrated_lift":
            raise ValueError(
                "objective_mode='control_calibrated_lift' requires training records with Control replays"
            )

        # 3. Fit Expected incremental cost head c_T(x)
        w_cost, b_cost, cost_rmse = fit_weighted_ridge(
            x_rows, costs, sample_weights, l2_alpha=l2_alpha
        )

        incumbent = self.store.get_active_policy()
        eff_parent = parent_version or (incumbent.policy_version if incumbent else None)
        used_repos = sorted({r.repo for r in records})
        used_tasks = sorted({r.task_id for r in records})

        return PolicySnapshot(
            policy_version=policy_version,
            parent_version=eff_parent,
            policy_type="regularized_linear",
            objective_mode=objective_mode,
            feature_names=list(self.feature_names),
            weights=[round(v, 8) for v in w_t],
            intercept=round(b_t, 8),
            control_weights=[round(v, 8) for v in w_c],
            control_intercept=round(b_c, 8),
            cost_weights=[round(v, 8) for v in w_cost],
            cost_intercept=round(b_cost, 8),
            cost_lambda=float(cost_lambda),
            l2_alpha=float(l2_alpha),
            train_record_ids=[r.record_id for r in records],
            train_repos=used_repos,
            metrics={
                "n_train_records": len(records),
                "n_control_records": len(ctrl_indices),
                "n_train_tasks": len(used_tasks),
                "n_train_repos": len(used_repos),
                "effective_sample_size": round(ess, 4),
                "treatment_logloss": round(trt_logloss, 6),
                "control_logloss": round(ctrl_logloss, 6) if ctrl_logloss is not None else None,
                "cost_rmse_usd": round(cost_rmse, 8),
                "treatment_weights": {
                    fname: round(wv, 6) for fname, wv in zip(self.feature_names, w_t)
                },
                "control_weights": {
                    fname: round(wv, 6) for fname, wv in zip(self.feature_names, w_c)
                },
                "cost_weights": {
                    fname: round(wv, 6) for fname, wv in zip(self.feature_names, w_cost)
                },
            },
            is_active=False,
        )

    def evaluate_policy_offline(
        self,
        policy: PolicySnapshot,
        val_records: list[RecoveryRecord],
    ) -> OfflineValidationReport:
        """Evaluate a frozen PolicySnapshot on held-out validation RecoveryRecords (grouped by run_id)."""
        valid = [
            r
            for r in val_records
            if r.hidden_eval_present
            and (r.raw_treatment_outcomes or r.treatment_pass_rate is not None)
            and all(f in r.graph_features for f in policy.feature_names)
        ]
        if not valid:
            raise ValueError("No valid validation records available for offline policy evaluation")

        ranker = LinearPolicyRanker(policy)
        by_run: dict[str, list[RecoveryRecord]] = {}
        for r in valid:
            by_run.setdefault(r.run_id, []).append(r)

        top1_rec_sum = 0.0
        top1_lifts: list[float] = []
        pair_correct = 0.0
        pair_total = 0.0
        ll_sum = 0.0

        for run_recs in by_run.values():
            scored: list[tuple[float, float, RecoveryRecord]] = []
            for r in run_recs:
                comp = ranker.predict_components(r.graph_features)
                y_t = (
                    sum(1.0 for ok in r.raw_treatment_outcomes if ok) / float(len(r.raw_treatment_outcomes))
                    if r.raw_treatment_outcomes
                    else float(r.treatment_pass_rate or 0.0)
                )
                p_t = min(1.0 - 1e-9, max(1e-9, comp["p_treatment"]))
                ll_sum += -(y_t * math.log(p_t) + (1.0 - y_t) * math.log(1.0 - p_t))
                scored.append((comp["score"], y_t, r))

            scored.sort(key=lambda item: (item[0], item[2].step_idx, item[2].record_id), reverse=True)
            best_rec = scored[0][2]
            top1_rec_sum += scored[0][1]
            if best_rec.estimated_lift is not None:
                top1_lifts.append(float(best_rec.estimated_lift))

            # Within-run pairwise ranking concordance (AUC)
            for i in range(len(scored)):
                for j in range(i + 1, len(scored)):
                    yi = scored[i][1]
                    yj = scored[j][1]
                    if abs(yi - yj) < 1e-12:
                        continue
                    pair_total += 1.0
                    si, sj = scored[i][0], scored[j][0]
                    if (yi > yj and si > sj) or (yj > yi and sj > si):
                        pair_correct += 1.0
                    elif abs(si - sj) < 1e-12:
                        pair_correct += 0.5

        n_runs = len(by_run)
        return OfflineValidationReport(
            policy_version=policy.policy_version,
            n_runs=n_runs,
            n_records=len(valid),
            top1_expected_recovery=top1_rec_sum / float(n_runs),
            top1_expected_lift=(
                sum(top1_lifts) / float(len(top1_lifts)) if top1_lifts else None
            ),
            pairwise_ranking_auc=(pair_correct / pair_total) if pair_total > 0.0 else 0.5,
            mean_treatment_logloss=ll_sum / float(len(valid)),
        )

    def promote_with_gate(
        self,
        candidate: PolicySnapshot,
        *,
        val_records: list[RecoveryRecord] | None = None,
        live_incumbent_outcomes: dict[str, bool] | None = None,
        live_candidate_outcomes: dict[str, bool] | None = None,
        max_allowed_regression: float = 0.0,
    ) -> EvolutionResult:
        """Promote candidate policy ONLY if it passes non-degradation gate against incumbent.

        Persists candidate to SQLite in both cases (with `is_active=True` iff promoted) for full auditability.
        """
        incumbent = self.ensure_baseline_policy_registered()
        train_ids = set(candidate.train_record_ids)
        train_repos = set(candidate.train_repos)

        inc_val: OfflineValidationReport | None = None
        cand_val: OfflineValidationReport | None = None
        live_cmp: PairedComparisonReport | None = None

        promoted = True
        reasons: list[str] = []

        if val_records is not None:
            # Verify validation records do NOT overlap training record IDs!
            leaked_ids = {r.record_id for r in val_records} & train_ids
            if leaked_ids:
                raise ValueError(
                    f"Validation leakage detected: {len(leaked_ids)} validation records also in train_record_ids"
                )
            inc_val = self.evaluate_policy_offline(incumbent, val_records)
            cand_val = self.evaluate_policy_offline(candidate, val_records)
            delta_rec = cand_val.top1_expected_recovery - inc_val.top1_expected_recovery
            if delta_rec < -max_allowed_regression - 1e-12:
                promoted = False
                reasons.append(
                    f"offline_top1_regression ({cand_val.top1_expected_recovery:.4f} < "
                    f"{inc_val.top1_expected_recovery:.4f})"
                )
            else:
                reasons.append(
                    f"offline_top1_ok ({inc_val.top1_expected_recovery:.4f} -> "
                    f"{cand_val.top1_expected_recovery:.4f})"
                )

        if live_incumbent_outcomes is not None or live_candidate_outcomes is not None:
            if live_incumbent_outcomes is None or live_candidate_outcomes is None:
                raise ValueError(
                    "Both live_incumbent_outcomes and live_candidate_outcomes must be supplied together"
                )
            live_cmp = paired_comparison(
                candidate.policy_version,
                live_candidate_outcomes,
                incumbent.policy_version,
                live_incumbent_outcomes,
            )
            if live_cmp.effect_delta < -max_allowed_regression - 1e-12:
                promoted = False
                reasons.append(
                    f"live_recovery_regression (delta={live_cmp.effect_delta:+.4f}, "
                    f"p={live_cmp.mcnemar_exact_p:.4f})"
                )
            else:
                reasons.append(
                    f"live_recovery_ok (delta={live_cmp.effect_delta:+.4f}, "
                    f"p={live_cmp.mcnemar_exact_p:.4f})"
                )

        if val_records is None and live_cmp is None:
            reasons.append("no_validation_gate_configured_direct_promote")

        reason_str = "; ".join(reasons)
        updated_metrics = {
            **candidate.metrics,
            "promotion_decision": "promoted" if promoted else "rejected_degradation",
            "promotion_reason": reason_str,
            "val_repos": sorted({r.repo for r in val_records}) if val_records else [],
            "val_repo_disjoint_from_train": (
                not bool({r.repo for r in val_records} & train_repos) if val_records else None
            ),
        }
        final_candidate = candidate.model_copy(update={"metrics": updated_metrics})
        self.store.save_policy_snapshot(final_candidate, activate=promoted)
        stored_cand = self.store.get_policy(final_candidate.policy_version) or final_candidate

        return EvolutionResult(
            candidate_policy=stored_cand,
            incumbent_policy=incumbent,
            promoted=promoted,
            reason=reason_str,
            incumbent_val=inc_val,
            candidate_val=cand_val,
            live_comparison=live_cmp,
            diagnostics=updated_metrics,
        )

    def rollback_to(self, policy_version: str) -> PolicySnapshot:
        """One-click rollback to any previously stored PolicySnapshot."""
        return self.store.activate_policy(policy_version)

    def rollback_to_parent(self) -> PolicySnapshot:
        """One-click rollback from current active PolicySnapshot to its parent_version."""
        active = self.store.get_active_policy()
        if active is None:
            raise ValueError("No active policy snapshot found in store")
        if not active.parent_version:
            raise ValueError(f"Active policy {active.policy_version!r} has no parent_version to roll back to")
        return self.store.activate_policy(active.parent_version)
