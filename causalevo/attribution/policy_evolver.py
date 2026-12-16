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
    """Exact Gaussian elimination with partial pivoting for small dense systems."""
    n = len(b)
    if n == 0:
        return []
    mat = [list(row) + [float(b[i])] for i, row in enumerate(a)]
    max_scale = max((abs(v) for row in a for v in row), default=1.0)
    piv_tol = max(1e-14, 1e-12 * max_scale)

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot_row][col]) < piv_tol:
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


def _validate_regression_inputs(
    x_rows: list[list[float]],
    y_vals: list[float],
    sample_weights: list[float],
    *,
    l2_alpha: float,
    require_unit_interval_y: bool = False,
) -> tuple[int, int, float]:
    """Shared numerical validator rejecting NaN/Inf, negative weights, ragged rows, and invalid y."""
    if not x_rows or len(x_rows) != len(y_vals) or len(x_rows) != len(sample_weights):
        raise ValueError("Mismatched or empty inputs for weighted regression")
    if not math.isfinite(l2_alpha) or l2_alpha <= 0.0:
        raise ValueError(f"l2_alpha must be finite and > 0, got {l2_alpha!r}")

    p = len(x_rows[0])
    if p == 0:
        raise ValueError("Feature rows must be non-empty")

    w_sum = 0.0
    for i, (row, y, sw) in enumerate(zip(x_rows, y_vals, sample_weights)):
        if len(row) != p:
            raise ValueError(f"Inconsistent feature dimension at row {i}: {len(row)} != {p}")
        if any(not math.isfinite(v) for v in row):
            raise ValueError(f"Non-finite feature value at row {i}")
        if not math.isfinite(y):
            raise ValueError(f"Non-finite label value at row {i}: {y!r}")
        if require_unit_interval_y and not (0.0 <= y <= 1.0):
            raise ValueError(f"Logistic label must be in [0, 1] at row {i}, got {y!r}")
        if not math.isfinite(sw) or sw < 0.0:
            raise ValueError(f"Sample weight must be finite and >= 0 at row {i}, got {sw!r}")
        w_sum += sw

    if w_sum <= 0.0:
        raise ValueError("Sum of sample_weights must be > 0")
    return len(x_rows), p, w_sum


def _standardize_weighted(
    x_rows: list[list[float]],
    sample_weights: list[float],
    w_sum: float,
) -> tuple[list[list[float]], list[float], list[float], list[int]]:
    """Standardize non-constant columns on training set; zero-variance columns are excluded safely."""
    p = len(x_rows[0])
    means = [0.0] * p
    for row, sw in zip(x_rows, sample_weights):
        wt = sw / w_sum
        for j in range(p):
            means[j] += wt * row[j]

    stds = [0.0] * p
    for row, sw in zip(x_rows, sample_weights):
        wt = sw / w_sum
        for j in range(p):
            diff = row[j] - means[j]
            stds[j] += wt * diff * diff
    stds = [math.sqrt(v) for v in stds]

    active_cols = [j for j in range(p) if stds[j] > 1e-12]
    scaled = [
        [(row[j] - means[j]) / stds[j] for j in active_cols]
        for row in x_rows
    ]
    return scaled, means, stds, active_cols


@dataclass
class LogisticFitResult:
    weights: list[float]
    intercept: float
    logloss: float
    converged: bool
    n_iter: int
    grad_inf_norm: float
    termination_reason: str
    degenerate_constant: bool = False


@dataclass
class RidgeFitResult:
    weights: list[float]
    intercept: float
    rmse: float
    residual_norm: float


def fit_weighted_logistic_l2_detailed(
    x_rows: list[list[float]],
    y_vals: list[float],
    sample_weights: list[float],
    *,
    l2_alpha: float = 1.0,
    max_iter: int = 60,
    tol: float = 1e-8,
) -> LogisticFitResult:
    """Fit L2-regularized weighted logistic regression with standardization, Armijo line search,
    degenerate all-0/all-1 handling, and explicit convergence diagnostics (W4.5 Codex P1-01..P1-04).
    """
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}")

    n, p, w_sum = _validate_regression_inputs(
        x_rows, y_vals, sample_weights, l2_alpha=l2_alpha, require_unit_interval_y=True
    )

    y_mean = sum(sw * y for sw, y in zip(sample_weights, y_vals)) / w_sum
    # P1-01 Fix: Handle all-0 / all-1 degenerate weighted labels cleanly without b -> +/-inf!
    if y_mean <= 1e-12 or y_mean >= 1.0 - 1e-12:
        # Laplace-smoothed bounded constant probability model
        smooth_p = (y_mean * float(n) + 0.5) / (float(n) + 1.0)
        b_const = math.log(smooth_p / (1.0 - smooth_p))
        ll = sum(sw * (_softplus(b_const) - y * b_const) for sw, y in zip(sample_weights, y_vals)) / w_sum
        return LogisticFitResult(
            weights=[0.0] * p,
            intercept=b_const,
            logloss=ll,
            converged=True,
            n_iter=0,
            grad_inf_norm=0.0,
            termination_reason="degenerate_constant_labels",
            degenerate_constant=True,
        )

    scaled_x, means, stds, active_cols = _standardize_weighted(x_rows, sample_weights, w_sum)
    q = len(active_cols)
    if q == 0:
        # All features are zero-variance: exact closed-form intercept
        b_only = math.log(y_mean / (1.0 - y_mean))
        ll = sum(sw * (_softplus(b_only) - y * b_only) for sw, y in zip(sample_weights, y_vals)) / w_sum
        return LogisticFitResult(
            weights=[0.0] * p,
            intercept=b_only,
            logloss=ll,
            converged=True,
            n_iter=0,
            grad_inf_norm=0.0,
            termination_reason="zero_variance_features",
            degenerate_constant=True,
        )

    d = q + 1  # last coordinate is unpenalized intercept
    aug_x = [[*row, 1.0] for row in scaled_x]
    y_clip = min(1.0 - 1e-6, max(1e-6, y_mean))
    theta = [0.0] * q + [math.log(y_clip / (1.0 - y_clip))]

    def _objective(th: list[float]) -> float:
        loss = 0.0
        for row, y, sw in zip(aug_x, y_vals, sample_weights):
            z = sum(t * xv for t, xv in zip(th, row))
            loss += sw * (_softplus(z) - y * z)
        reg = 0.5 * l2_alpha * sum(th[j] * th[j] for j in range(q))
        return (loss / w_sum) + reg

    cur_obj = _objective(theta)
    converged = False
    n_iter = 0
    grad_inf = float("inf")
    term_reason = "max_iter_reached"

    for it in range(1, max_iter + 1):
        n_iter = it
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

        for j in range(d):
            for k in range(j):
                hess[j][k] = hess[k][j]
            if j < q:
                grad[j] += l2_alpha * theta[j]
                hess[j][j] += l2_alpha
            else:
                hess[j][j] += 1e-8

        grad_inf = max(abs(g) for g in grad)
        if grad_inf < tol:
            converged = True
            term_reason = "grad_norm_converged"
            break

        delta = _solve_linear_system(hess, grad)
        dir_deriv = sum(g * dv for g, dv in zip(grad, delta))
        if dir_deriv <= 0.0:
            # Fallback to steepest descent direction if numerical damping distorted curvature
            delta = list(grad)
            dir_deriv = sum(g * g for g in grad)

        # P1-02 Fix: Strict Armijo sufficient decrease with explicit `accepted` flag
        step_size = 1.0
        accepted = False
        next_theta = theta
        next_obj = cur_obj
        for _ in range(30):
            cand = [t - step_size * dv for t, dv in zip(theta, delta)]
            cand_obj = _objective(cand)
            if math.isfinite(cand_obj) and cand_obj <= cur_obj - 1e-4 * step_size * dir_deriv:
                next_theta = cand
                next_obj = cand_obj
                accepted = True
                break
            step_size *= 0.5

        if not accepted:
            term_reason = "line_search_failed"
            converged = grad_inf < 1e-5
            break

        max_param_delta = max(abs(a - b) for a, b in zip(next_theta, theta))
        obj_drop = cur_obj - next_obj
        theta = next_theta
        cur_obj = next_obj
        if obj_drop < tol and max_param_delta < tol:
            converged = True
            term_reason = "step_and_obj_converged"
            break

    # Map standardized weights back to original feature space exactly!
    orig_w = [0.0] * p
    orig_b = theta[q]
    for idx_s, orig_j in enumerate(active_cols):
        wj = theta[idx_s] / stds[orig_j]
        orig_w[orig_j] = wj
        orig_b -= wj * means[orig_j]

    logloss = 0.0
    for row, y, sw in zip(x_rows, y_vals, sample_weights):
        z = orig_b + sum(w * xv for w, xv in zip(orig_w, row))
        logloss += sw * (_softplus(z) - y * z)
    logloss /= w_sum

    return LogisticFitResult(
        weights=orig_w,
        intercept=orig_b,
        logloss=logloss,
        converged=converged,
        n_iter=n_iter,
        grad_inf_norm=grad_inf,
        termination_reason=term_reason,
        degenerate_constant=False,
    )


def fit_weighted_logistic_l2(
    x_rows: list[list[float]],
    y_vals: list[float],
    sample_weights: list[float],
    *,
    l2_alpha: float = 1.0,
    max_iter: int = 60,
    tol: float = 1e-8,
) -> tuple[list[float], float, float]:
    """Convenience wrapper returning `(weights, intercept, weighted_logloss)`."""
    res = fit_weighted_logistic_l2_detailed(
        x_rows, y_vals, sample_weights, l2_alpha=l2_alpha, max_iter=max_iter, tol=tol
    )
    return res.weights, res.intercept, res.logloss


def fit_weighted_ridge_detailed(
    x_rows: list[list[float]],
    y_vals: list[float],
    sample_weights: list[float],
    *,
    l2_alpha: float = 1.0,
) -> RidgeFitResult:
    """Weighted L2 ridge regression using exact weighted centering for ZERO intercept shrinkage
    (W4.5 Codex P1-04 & P1-05 fix).
    """
    _, p, w_sum = _validate_regression_inputs(
        x_rows, y_vals, sample_weights, l2_alpha=l2_alpha, require_unit_interval_y=False
    )

    y_bar = sum(sw * y for sw, y in zip(sample_weights, y_vals)) / w_sum
    scaled_x, means, stds, active_cols = _standardize_weighted(x_rows, sample_weights, w_sum)
    q = len(active_cols)

    orig_w = [0.0] * p
    if q > 0:
        xtx = [[0.0] * q for _ in range(q)]
        xty = [0.0] * q
        for row, y, sw in zip(scaled_x, y_vals, sample_weights):
            wt = sw / w_sum
            yc = y - y_bar
            for j in range(q):
                xj = row[j]
                xty[j] += wt * xj * yc
                for k in range(j, q):
                    xtx[j][k] += wt * xj * row[k]
        for j in range(q):
            for k in range(j):
                xtx[j][k] = xtx[k][j]
            xtx[j][j] += l2_alpha

        w_std = _solve_linear_system(xtx, xty)
        # Compute normal-equation residual norm for stability check
        res_sq = 0.0
        for j in range(q):
            lhs = sum(xtx[j][k] * w_std[k] for k in range(q))
            res_sq += (lhs - xty[j]) ** 2
        res_norm = math.sqrt(res_sq)

        for idx_s, orig_j in enumerate(active_cols):
            orig_w[orig_j] = w_std[idx_s] / stds[orig_j]
    else:
        res_norm = 0.0

    # Exact unpenalized intercept: b = y_bar - w^T x_bar
    orig_b = y_bar - sum(orig_w[j] * means[j] for j in range(p))

    mse = 0.0
    for row, y, sw in zip(x_rows, y_vals, sample_weights):
        pred = orig_b + sum(w * xv for w, xv in zip(orig_w, row))
        mse += sw * ((pred - y) ** 2)
    rmse = math.sqrt(mse / w_sum)
    return RidgeFitResult(
        weights=orig_w,
        intercept=orig_b,
        rmse=rmse,
        residual_norm=res_norm,
    )


def fit_weighted_ridge(
    x_rows: list[list[float]],
    y_vals: list[float],
    sample_weights: list[float],
    *,
    l2_alpha: float = 1.0,
) -> tuple[list[float], float, float]:
    """Convenience wrapper returning `(weights, intercept, weighted_rmse)`."""
    res = fit_weighted_ridge_detailed(x_rows, y_vals, sample_weights, l2_alpha=l2_alpha)
    return res.weights, res.intercept, res.rmse


@dataclass
class SampleWeightDiagnostics:
    weights: list[float]
    ess_before_clip: float
    ess_after_clip: float
    ips_clip_fraction: float
    propensity_min: float


@dataclass
class OfflineValidationReport:
    policy_version: str
    n_runs: int
    n_records: int
    observed_subset_top1_recovery: float  # Honest scope: conditional re-ranking over observed candidates
    top1_expected_lift: float | None
    pairwise_ranking_auc: float | None
    n_comparable_pairs: int
    mean_treatment_logloss: float

    @property
    def top1_expected_recovery(self) -> float:
        """Backward-compatible alias for `observed_subset_top1_recovery`."""
        return self.observed_subset_top1_recovery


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
    """Offline execution-feedback policy evolver for CausalEvo (W4 + W4.5 Codex Hardening).

    Hard invariants enforced:
    1. Reads ONLY `split='train' AND purpose='offline_collection'` records with `hidden_eval_present=True`,
       refusing any overlap between `train_repos` and `held_out_repos`.
    2. Separately fits Treatment probability p_T(x), Control baseline p_C(x), and Expected cost c_T(x)
       using clipped self-normalized IPS + strict within-(repo, task_id)-cluster normalization so every
       task contributes equal total weight (with Control subset balanced independently).
    3. Promotion gate REQUIRES explicit validation evidence (offline multi-candidate or live paired),
       enforces strict validation repo/record/task disjointness from BOTH candidate and incumbent training
       data, scores both policies on the EXACT SAME frozen validation manifest, rejects non-converged or
       duplicate-version candidates, and protects the immutable active snapshot store.
    4. One-click rollback defaults strictly to historically published/activated snapshots.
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
        if not math.isfinite(min_propensity) or not (0.0 < min_propensity <= 1.0):
            raise ValueError(f"min_propensity must be in (0, 1], got {min_propensity!r}")
        if not math.isfinite(max_ips_weight) or max_ips_weight < 1.0:
            raise ValueError(f"max_ips_weight must be >= 1.0, got {max_ips_weight!r}")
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
        existing_base = self.store.get_policy(DEFAULT_HEURISTIC_POLICY.policy_version)
        if existing_base is not None:
            return self.store.activate_policy(existing_base.policy_version)
        self.store.save_policy_snapshot(DEFAULT_HEURISTIC_POLICY, activate=True)
        return DEFAULT_HEURISTIC_POLICY.model_copy(update={"is_active": True})

    def _extract_feature_vector(
        self, rec: RecoveryRecord, feature_names: list[str] | None = None
    ) -> list[float]:
        fnames = feature_names or self.feature_names
        vec: list[float] = []
        for fname in fnames:
            if fname not in rec.graph_features:
                raise KeyError(
                    f"Record {rec.record_id!r} missing required feature {fname!r}"
                )
            val = float(rec.graph_features[fname])
            if not math.isfinite(val):
                raise ValueError(
                    f"Record {rec.record_id!r} has non-finite feature {fname!r}={val!r}"
                )
            vec.append(val)
        return vec

    @staticmethod
    def _kish_ess(weights: list[float]) -> float:
        s1 = sum(weights)
        s2 = sum(w * w for w in weights)
        return (s1 * s1) / s2 if s2 > 0.0 else 0.0

    def compute_sample_weights_detailed(
        self,
        records: list[RecoveryRecord],
        *,
        trial_counts: list[int] | None = None,
        trial_weighting: Literal["candidate_balanced", "binomial_likelihood"] = "candidate_balanced",
        use_ips: bool = True,
    ) -> SampleWeightDiagnostics:
        """Compute clipped self-normalized IPS (or uniform No-IPS ablation) with strict
        within-(repo, task_id) cluster normalization.

        W4.5 Codex A3 Fix:
        When `balance_by_task=True`, normalizes weights WITHIN each `(repo, task_id)` cluster so
        every task receives identical total weight regardless of propensity differences across tasks.
        """
        if not records:
            raise ValueError("Cannot compute sample weights for empty record list")
        if trial_counts is not None and len(trial_counts) != len(records):
            raise ValueError("trial_counts length must match records length")

        unclipped_ips: list[float] = []
        clipped_ips: list[float] = []
        clipped_count = 0
        min_pi = 1.0

        for idx, rec in enumerate(records):
            pi = float(rec.marginal_inclusion_prob)
            if not math.isfinite(pi) or not (0.0 < pi <= 1.0 + 1e-12):
                raise ValueError(
                    f"Record {rec.record_id!r} has invalid marginal_inclusion_prob={pi!r}"
                )
            pi_clamped = min(1.0, pi)
            min_pi = min(min_pi, pi_clamped)
            if use_ips:
                raw = 1.0 / max(pi_clamped, self.min_propensity)
                if raw > self.max_ips_weight:
                    clipped_count += 1
                    cip = self.max_ips_weight
                else:
                    cip = raw
            else:
                raw = 1.0
                cip = 1.0

            if trial_weighting == "binomial_likelihood" and trial_counts is not None:
                tc = max(1, int(trial_counts[idx]))
                raw *= float(tc)
                cip *= float(tc)

            unclipped_ips.append(raw)
            clipped_ips.append(cip)

        if self.balance_by_task:
            # Strict within-(repo, task_id) cluster normalization -> exact equal weight per task!
            cluster_sum_unclipped: dict[tuple[str, str], float] = {}
            cluster_sum_clipped: dict[tuple[str, str], float] = {}
            for rec, u, c in zip(records, unclipped_ips, clipped_ips):
                ckey = (rec.repo, rec.task_id)
                cluster_sum_unclipped[ckey] = cluster_sum_unclipped.get(ckey, 0.0) + u
                cluster_sum_clipped[ckey] = cluster_sum_clipped.get(ckey, 0.0) + c

            bal_unclipped = [
                u / cluster_sum_unclipped[(r.repo, r.task_id)]
                for r, u in zip(records, unclipped_ips)
            ]
            bal_clipped = [
                c / cluster_sum_clipped[(r.repo, r.task_id)]
                for r, c in zip(records, clipped_ips)
            ]
        else:
            bal_unclipped = unclipped_ips
            bal_clipped = clipped_ips

        total = sum(bal_clipped)
        n = float(len(records))
        norm = [w * (n / total) for w in bal_clipped] if total > 0.0 else [1.0] * len(records)

        return SampleWeightDiagnostics(
            weights=norm,
            ess_before_clip=self._kish_ess(bal_unclipped),
            ess_after_clip=self._kish_ess(norm),
            ips_clip_fraction=clipped_count / float(len(records)),
            propensity_min=min_pi,
        )

    def compute_sample_weights(self, records: list[RecoveryRecord]) -> tuple[list[float], float]:
        """Backward-compatible wrapper returning `(weights, ess_after_clip)`."""
        diag = self.compute_sample_weights_detailed(records)
        return diag.weights, diag.ess_after_clip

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
        trial_weighting: Literal["candidate_balanced", "binomial_likelihood"] = "candidate_balanced",
        use_ips: bool = True,
    ) -> PolicySnapshot:
        """Fit a new regularized multi-head PolicySnapshot from isolated offline training records."""
        if not policy_version.strip():
            raise ValueError("policy_version must be non-empty")
        if self.store.get_policy(policy_version) is not None:
            raise ValueError(
                f"Policy version {policy_version!r} already exists in store; choose a new version ID."
            )
        if not math.isfinite(cost_lambda) or cost_lambda < 0.0:
            raise ValueError(f"cost_lambda must be finite and >= 0, got {cost_lambda!r}")
        if not math.isfinite(l2_alpha) or l2_alpha <= 0.0:
            raise ValueError(f"l2_alpha must be finite and > 0, got {l2_alpha!r}")

        # Ensure baseline exists BEFORE selecting parent_version so Round-1 always chains to heuristic_v0!
        incumbent = self.ensure_baseline_policy_registered()
        eff_parent = parent_version if parent_version is not None else incumbent.policy_version
        if eff_parent == policy_version:
            raise ValueError(f"Self-loop parent_version rejected for {policy_version!r}")
        if eff_parent is not None and self.store.get_policy(eff_parent) is None:
            raise KeyError(f"Specified parent_version {eff_parent!r} does not exist in store")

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
        trt_trial_counts = [max(1, len(r.raw_treatment_outcomes)) for r in records]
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
        if any(not math.isfinite(c) or c < 0.0 for c in costs):
            raise ValueError("Training records contain invalid (negative or non-finite) cost values")

        trt_w_diag = self.compute_sample_weights_detailed(
            records,
            trial_counts=trt_trial_counts,
            trial_weighting=trial_weighting,
            use_ips=use_ips,
        )

        # 1. Fit Treatment probability head p_T(x)
        trt_fit = fit_weighted_logistic_l2_detailed(
            x_rows, y_trt, trt_w_diag.weights, l2_alpha=l2_alpha
        )

        # 2. Fit Control baseline probability head p_C(x) with INDEPENDENT Control-subset weights (A4 Fix!)
        ctrl_indices = [
            i
            for i, r in enumerate(records)
            if r.raw_control_outcomes or r.control_pass_rate is not None
        ]
        w_c: list[float] = []
        b_c = 0.0
        ctrl_fit: LogisticFitResult | None = None
        ctrl_ess: float | None = None
        if ctrl_indices:
            ctrl_recs = [records[i] for i in ctrl_indices]
            x_ctrl = [x_rows[i] for i in ctrl_indices]
            ctrl_trial_counts = [max(1, len(r.raw_control_outcomes)) for r in ctrl_recs]
            y_ctrl = [
                (
                    sum(1.0 for ok in r.raw_control_outcomes if ok) / float(len(r.raw_control_outcomes))
                    if r.raw_control_outcomes
                    else float(r.control_pass_rate or 0.0)
                )
                for r in ctrl_recs
            ]
            ctrl_w_diag = self.compute_sample_weights_detailed(
                ctrl_recs,
                trial_counts=ctrl_trial_counts,
                trial_weighting=trial_weighting,
                use_ips=use_ips,
            )
            ctrl_fit = fit_weighted_logistic_l2_detailed(
                x_ctrl, y_ctrl, ctrl_w_diag.weights, l2_alpha=l2_alpha
            )
            w_c = ctrl_fit.weights
            b_c = ctrl_fit.intercept
            ctrl_ess = ctrl_w_diag.ess_after_clip
        elif objective_mode == "control_calibrated_lift":
            raise ValueError(
                "objective_mode='control_calibrated_lift' requires training records with Control replays"
            )

        # 3. Fit Expected incremental cost head c_T(x) (exact weighted-centered ridge)
        cost_fit = fit_weighted_ridge_detailed(
            x_rows, costs, trt_w_diag.weights, l2_alpha=l2_alpha
        )

        # Compute deployed clipped-cost RMSE alongside raw linear ridge RMSE (P1-06 transparency)
        deployed_cost_mse = 0.0
        w_sum = sum(trt_w_diag.weights)
        for row, c_true, sw in zip(x_rows, costs, trt_w_diag.weights):
            c_pred = max(0.0, cost_fit.intercept + sum(w * xv for w, xv in zip(cost_fit.weights, row)))
            deployed_cost_mse += sw * ((c_pred - c_true) ** 2)
        deployed_cost_rmse = math.sqrt(deployed_cost_mse / w_sum)

        used_repos = sorted({r.repo for r in records})
        used_tasks = sorted({(r.repo, r.task_id) for r in records})

        return PolicySnapshot(
            policy_version=policy_version,
            parent_version=eff_parent,
            policy_type="regularized_linear",
            objective_mode=objective_mode,
            feature_names=list(self.feature_names),
            weights=[round(v, 8) for v in trt_fit.weights],
            intercept=round(trt_fit.intercept, 8),
            control_weights=[round(v, 8) for v in w_c],
            control_intercept=round(b_c, 8),
            cost_weights=[round(v, 8) for v in cost_fit.weights],
            cost_intercept=round(cost_fit.intercept, 8),
            cost_lambda=float(cost_lambda),
            l2_alpha=float(l2_alpha),
            train_record_ids=[r.record_id for r in records],
            train_repos=used_repos,
            metrics={
                "n_train_records": len(records),
                "n_control_records": len(ctrl_indices),
                "n_train_tasks": len(used_tasks),
                "n_train_repos": len(used_repos),
                "trial_weighting": trial_weighting,
                "use_ips": use_ips,
                "effective_sample_size": round(trt_w_diag.ess_after_clip, 4),
                "ess_before_clip": round(trt_w_diag.ess_before_clip, 4),
                "ips_clip_fraction": round(trt_w_diag.ips_clip_fraction, 4),
                "propensity_min": trt_w_diag.propensity_min,
                "control_effective_sample_size": round(ctrl_ess, 4) if ctrl_ess is not None else None,
                "treatment_logloss": round(trt_fit.logloss, 6),
                "treatment_converged": trt_fit.converged,
                "treatment_n_iter": trt_fit.n_iter,
                "treatment_termination": trt_fit.termination_reason,
                "treatment_degenerate_constant": trt_fit.degenerate_constant,
                "control_logloss": round(ctrl_fit.logloss, 6) if ctrl_fit is not None else None,
                "control_converged": ctrl_fit.converged if ctrl_fit is not None else None,
                "cost_rmse_usd": round(cost_fit.rmse, 8),
                "deployed_cost_rmse_usd": round(deployed_cost_rmse, 8),
                "treatment_weights": {
                    fname: round(wv, 6) for fname, wv in zip(self.feature_names, trt_fit.weights)
                },
                "control_weights": {
                    fname: round(wv, 6) for fname, wv in zip(self.feature_names, w_c)
                },
                "cost_weights": {
                    fname: round(wv, 6) for fname, wv in zip(self.feature_names, cost_fit.weights)
                },
            },
            is_active=False,
        )

    def _build_frozen_validation_manifest(
        self,
        val_records: list[RecoveryRecord],
        required_features: set[str],
    ) -> list[RecoveryRecord]:
        """Build ONE immutable validation manifest shared by BOTH incumbent and candidate (P0-04 Fix).

        Refuses missing features or missing hidden evaluation instead of silently filtering differently per policy!
        """
        if not val_records:
            raise ValueError("Validation records list is empty")
        frozen: list[RecoveryRecord] = []
        for r in val_records:
            if not r.hidden_eval_present:
                raise ValueError(
                    f"Validation record {r.record_id!r} lacks hidden_eval_present=True"
                )
            if r.treatment_pass_rate is None and not r.raw_treatment_outcomes:
                raise ValueError(
                    f"Validation record {r.record_id!r} has no treatment outcome"
                )
            missing = [f for f in sorted(required_features) if f not in r.graph_features]
            if missing:
                raise KeyError(
                    f"Validation record {r.record_id!r} missing required features: {missing}"
                )
            for f in required_features:
                if not math.isfinite(float(r.graph_features[f])):
                    raise ValueError(
                        f"Validation record {r.record_id!r} has non-finite feature {f!r}"
                    )
            frozen.append(r)
        return frozen

    def evaluate_policy_offline(
        self,
        policy: PolicySnapshot,
        val_records: list[RecoveryRecord],
        *,
        require_multi_candidate: bool = False,
    ) -> OfflineValidationReport:
        """Evaluate a frozen PolicySnapshot on a shared validation manifest (diagnostic observed-subset re-ranking)."""
        frozen = self._build_frozen_validation_manifest(val_records, set(policy.feature_names))
        ranker = LinearPolicyRanker(policy)

        by_run: dict[str, list[RecoveryRecord]] = {}
        for r in frozen:
            by_run.setdefault(r.run_id, []).append(r)

        if require_multi_candidate and all(len(recs) < 2 for recs in by_run.values()):
            raise ValueError(
                "Offline validation gate requires >= 2 candidates in at least one run; "
                "K=1 observed-subset re-ranking cannot discriminate between policies."
            )

        top1_rec_sum = 0.0
        top1_lifts: list[float] = []
        pair_correct = 0.0
        pair_total = 0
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

            # Identical deterministic tie-break to LinearPolicyRanker: (score, step_idx, step/record_id)
            scored.sort(key=lambda item: (item[0], item[2].step_idx, item[2].record_id), reverse=True)
            best_rec = scored[0][2]
            top1_rec_sum += scored[0][1]
            if best_rec.estimated_lift is not None:
                top1_lifts.append(float(best_rec.estimated_lift))

            # Pairwise concordance (check tie tolerance FIRST before direction — P2-12/P2-13 Fix!)
            for i in range(len(scored)):
                for j in range(i + 1, len(scored)):
                    yi = scored[i][1]
                    yj = scored[j][1]
                    if abs(yi - yj) <= 1e-12:
                        continue
                    pair_total += 1
                    si, sj = scored[i][0], scored[j][0]
                    if abs(si - sj) <= 1e-12:
                        pair_correct += 0.5
                    elif (yi > yj and si > sj) or (yj > yi and sj > si):
                        pair_correct += 1.0

        n_runs = len(by_run)
        return OfflineValidationReport(
            policy_version=policy.policy_version,
            n_runs=n_runs,
            n_records=len(frozen),
            observed_subset_top1_recovery=top1_rec_sum / float(n_runs),
            top1_expected_lift=(
                sum(top1_lifts) / float(len(top1_lifts)) if top1_lifts else None
            ),
            pairwise_ranking_auc=(pair_correct / float(pair_total)) if pair_total > 0 else None,
            n_comparable_pairs=pair_total,
            mean_treatment_logloss=ll_sum / float(len(frozen)),
        )

    def promote_with_gate(
        self,
        candidate: PolicySnapshot,
        *,
        val_records: list[RecoveryRecord] | None = None,
        live_incumbent_outcomes: dict[str, bool] | None = None,
        live_candidate_outcomes: dict[str, bool] | None = None,
        max_allowed_regression: float = 0.0,
        expected_incumbent_version: str | None = None,
    ) -> EvolutionResult:
        """Strict promotion gate (W4.5 Codex P0-01..P0-07 Fixes).

        - REQUIRES validation evidence (raises ValueError if both offline & live gates omitted).
        - REJECTS duplicate policy_version BEFORE touching store (never overwrites active incumbent!).
        - REJECTS validation repo or record leakage against BOTH candidate and incumbent training sets.
        - Scores incumbent and candidate on ONE identical frozen validation manifest (rejecting K=1).
        - Validates finite tolerance & non-empty exact-matched live paired dicts.
        - Rejects non-converged candidate policies.
        - Enforces optimistic concurrency check on expected_incumbent_version.
        """
        if not math.isfinite(max_allowed_regression) or not (0.0 <= max_allowed_regression <= 1.0):
            raise ValueError(
                f"max_allowed_regression must be finite and in [0.0, 1.0], got {max_allowed_regression!r}"
            )
        if val_records is None and live_incumbent_outcomes is None and live_candidate_outcomes is None:
            raise ValueError(
                "Promotion refused: explicit validation evidence (val_records or live paired outcomes) is required."
            )
        if self.store.get_policy(candidate.policy_version) is not None:
            raise ValueError(
                f"Policy version {candidate.policy_version!r} already exists; cannot overwrite existing snapshot."
            )
        if candidate.metrics.get("treatment_converged") is False:
            raise ValueError(
                f"Candidate policy {candidate.policy_version!r} did not converge and cannot be promoted."
            )

        incumbent = self.ensure_baseline_policy_registered()
        if expected_incumbent_version is not None and incumbent.policy_version != expected_incumbent_version:
            raise RuntimeError(
                f"Stale incumbent promotion rejected: expected {expected_incumbent_version!r}, "
                f"active is {incumbent.policy_version!r}"
            )

        inc_val: OfflineValidationReport | None = None
        cand_val: OfflineValidationReport | None = None
        live_cmp: PairedComparisonReport | None = None

        gate_checks: list[bool] = []
        reasons: list[str] = []

        if val_records is not None:
            # P0-02 Fix: Hard-reject BOTH record_id overlap AND repo overlap against train sets!
            train_ids = set(candidate.train_record_ids) | set(incumbent.train_record_ids)
            leaked_ids = {r.record_id for r in val_records} & train_ids
            if leaked_ids:
                raise ValueError(
                    f"Validation record leakage detected: {len(leaked_ids)} record_ids overlap training set"
                )
            val_repos = {r.repo for r in val_records}
            train_repos_union = set(candidate.train_repos) | set(incumbent.train_repos)
            leaked_repos = val_repos & train_repos_union
            if leaked_repos:
                raise ValueError(
                    f"Validation repo leakage detected: {sorted(leaked_repos)} overlap training repos"
                )

            # P0-04 Fix: Freeze ONE common validation manifest for BOTH policies!
            shared_features = set(incumbent.feature_names) | set(candidate.feature_names)
            frozen_val = self._build_frozen_validation_manifest(val_records, shared_features)

            inc_val = self.evaluate_policy_offline(
                incumbent, frozen_val, require_multi_candidate=True
            )
            cand_val = self.evaluate_policy_offline(
                candidate, frozen_val, require_multi_candidate=True
            )
            delta_rec = cand_val.observed_subset_top1_recovery - inc_val.observed_subset_top1_recovery
            if not math.isfinite(delta_rec) or delta_rec < -max_allowed_regression - 1e-12:
                gate_checks.append(False)
                reasons.append(
                    f"offline_top1_regression ({cand_val.observed_subset_top1_recovery:.4f} < "
                    f"{inc_val.observed_subset_top1_recovery:.4f})"
                )
            else:
                gate_checks.append(True)
                reasons.append(
                    f"offline_top1_ok ({inc_val.observed_subset_top1_recovery:.4f} -> "
                    f"{cand_val.observed_subset_top1_recovery:.4f})"
                )

        if live_incumbent_outcomes is not None or live_candidate_outcomes is not None:
            if live_incumbent_outcomes is None or live_candidate_outcomes is None:
                raise ValueError(
                    "Both live_incumbent_outcomes and live_candidate_outcomes must be supplied together"
                )
            if not live_candidate_outcomes or not live_incumbent_outcomes:
                raise ValueError("Live paired evaluation dicts must be non-empty")
            if live_candidate_outcomes.keys() != live_incumbent_outcomes.keys():
                raise ValueError("Unmatched task keys in live paired evaluation")

            live_cmp = paired_comparison(
                candidate.policy_version,
                live_candidate_outcomes,
                incumbent.policy_version,
                live_incumbent_outcomes,
            )
            if not math.isfinite(live_cmp.effect_delta) or (
                live_cmp.effect_delta < -max_allowed_regression - 1e-12
            ):
                gate_checks.append(False)
                reasons.append(
                    f"live_recovery_regression (delta={live_cmp.effect_delta:+.4f}, "
                    f"p={live_cmp.mcnemar_exact_p:.4f})"
                )
            else:
                gate_checks.append(True)
                reasons.append(
                    f"live_recovery_ok (delta={live_cmp.effect_delta:+.4f}, "
                    f"p={live_cmp.mcnemar_exact_p:.4f})"
                )

        # P0-01 Fix: Default promoted=False; promote ONLY if >= 1 gate executed AND ALL gates passed!
        promoted = bool(gate_checks) and all(gate_checks)
        reason_str = "; ".join(reasons)

        updated_metrics: dict[str, Any] = {
            **candidate.metrics,
            "promotion_decision": "promoted" if promoted else "rejected_degradation",
            "promotion_reason": reason_str,
            "incumbent_version_at_gate": incumbent.policy_version,
            "max_allowed_regression": max_allowed_regression,
            "val_repos": sorted({r.repo for r in val_records}) if val_records else [],
        }
        if inc_val is not None and cand_val is not None:
            updated_metrics["offline_gate_report"] = {
                "n_runs": cand_val.n_runs,
                "n_records": cand_val.n_records,
                "incumbent_observed_top1": inc_val.observed_subset_top1_recovery,
                "candidate_observed_top1": cand_val.observed_subset_top1_recovery,
                "incumbent_auc": inc_val.pairwise_ranking_auc,
                "candidate_auc": cand_val.pairwise_ranking_auc,
            }
        if live_cmp is not None:
            updated_metrics["live_gate_report"] = {
                "n_paired": live_cmp.n_paired,
                "a_wins": live_cmp.a_wins,
                "b_wins": live_cmp.b_wins,
                "effect_delta": live_cmp.effect_delta,
                "mcnemar_exact_p": live_cmp.mcnemar_exact_p,
                "ci95": [live_cmp.bootstrap_ci95_low, live_cmp.bootstrap_ci95_high],
            }

        final_candidate = candidate.model_copy(
            update={"metrics": updated_metrics, "is_active": promoted}
        )
        self.store.save_policy_snapshot(
            final_candidate,
            activate=promoted,
            expected_active_version=incumbent.policy_version if promoted else None,
        )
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

    def rollback_to(
        self,
        policy_version: str,
        *,
        require_previously_activated: bool = True,
    ) -> PolicySnapshot:
        """One-click rollback to a historically published/activated PolicySnapshot."""
        return self.store.activate_policy(
            policy_version, require_previously_activated=require_previously_activated
        )

    def rollback_to_parent(self) -> PolicySnapshot:
        """One-click rollback from current active PolicySnapshot to its published parent_version."""
        active = self.store.get_active_policy()
        if active is None:
            raise ValueError("No active policy snapshot found in store")
        if not active.parent_version:
            raise ValueError(f"Active policy {active.policy_version!r} has no parent_version to roll back to")
        return self.store.activate_policy(active.parent_version, require_previously_activated=True)
