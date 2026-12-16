from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass
class RankingMetrics:
    n_cases: int
    top1_accuracy: float
    recall_at_k: float
    k: int
    mrr: float
    pruned_out_rate: float  # Structural candidate-generation miss rate (GT absent from entire candidate list)


@dataclass(frozen=True)
class RecoveryAttempt:
    """Single executed recovery attempt with monotonic cumulative spend for exact Recovery@B."""

    attempt_idx: int
    candidate_step_id: str | None
    cumulative_cost_usd: float
    cumulative_tokens: int
    public_passed: bool
    hidden_passed: bool
    selected: bool


@dataclass
class TaskRecoveryOutcome:
    task_id: str
    method: str
    selected_recovered: bool
    oracle_recovered: bool
    extra_cost_usd: float
    extra_tokens: int
    control_pass_rate: float | None = None
    estimated_lift: float | None = None
    attempts: tuple[RecoveryAttempt, ...] = field(default_factory=tuple)
    termination_reason: str = ""
    research_control_cost_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.selected_recovered and not self.oracle_recovered:
            raise ValueError(
                f"Invariant violated for {self.task_id}/{self.method}: "
                "selected_recovered cannot be True when oracle_recovered is False"
            )


@dataclass
class RecoveryCurvePoint:
    budget_cap: float
    selected_recovery_rate: float
    oracle_recovery_rate: float
    n_selected_recovered: int
    n_oracle_recovered: int
    n_total: int


@dataclass
class PairedComparisonReport:
    method_a: str
    method_b: str
    n_paired: int
    a_wins: int  # A passes, B fails (n10)
    b_wins: int  # B passes, A fails (n01)
    both_pass: int
    both_fail: int
    rate_a: float
    rate_b: float
    effect_delta: float
    mcnemar_exact_p: float
    bootstrap_ci95_low: float
    bootstrap_ci95_high: float


@dataclass(frozen=True)
class FalseRecoverySummary:
    """Measures premature online stop rate: P(Hidden Fail | Public Verifier Pass)."""

    n_total: int
    n_public_selected: int
    n_false_recoveries: int
    false_recovery_rate: float | None  # None (N/A) when n_public_selected == 0


@dataclass(frozen=True)
class EndToEndResolutionSummary:
    """Dual evaluation view separating conditional Recovery@B from End-to-End task resolution."""

    total_tasks: int
    b1_resolved: int
    b1_failed: int
    recovered_from_failed: int
    end_to_end_resolved: int
    b1_resolution_rate: float | None
    conditional_recovery_rate: float | None  # None (N/A) when b1_failed == 0
    end_to_end_resolution_rate: float | None


def compute_false_recovery_rate(outcomes: list[TaskRecoveryOutcome]) -> FalseRecoverySummary:
    """Compute False Recovery Rate = P(Hidden Fail | Public Pass) over recovery outcomes."""
    n_pub = 0
    n_false = 0
    for o in outcomes:
        pub_selected = (
            any(a.selected for a in o.attempts)
            if o.attempts
            else (o.termination_reason == "public_selected" or o.selected_recovered)
        )
        if pub_selected:
            n_pub += 1
            if not o.selected_recovered:
                n_false += 1
    rate = (n_false / float(n_pub)) if n_pub > 0 else None
    return FalseRecoverySummary(
        n_total=len(outcomes),
        n_public_selected=n_pub,
        n_false_recoveries=n_false,
        false_recovery_rate=round(rate, 4) if rate is not None else None,
    )


def compute_end_to_end_resolution(
    *,
    total_tasks: int,
    b1_resolved: int,
    recovery_outcomes: list[TaskRecoveryOutcome],
) -> EndToEndResolutionSummary:
    """Compute both conditional Recovery@B (N/A when 0 failures) and End-to-End Resolution."""
    if total_tasks < 0 or b1_resolved < 0 or b1_resolved > total_tasks:
        raise ValueError(f"Invalid task counts: total_tasks={total_tasks}, b1_resolved={b1_resolved}")
    b1_failed = total_tasks - b1_resolved
    if len(recovery_outcomes) != b1_failed:
        raise ValueError(
            f"Mismatch between b1_failed ({b1_failed}) and len(recovery_outcomes) ({len(recovery_outcomes)})"
        )
    rec = sum(1 for o in recovery_outcomes if o.selected_recovered)
    e2e = b1_resolved + rec
    return EndToEndResolutionSummary(
        total_tasks=total_tasks,
        b1_resolved=b1_resolved,
        b1_failed=b1_failed,
        recovered_from_failed=rec,
        end_to_end_resolved=e2e,
        b1_resolution_rate=round(b1_resolved / float(total_tasks), 4) if total_tasks > 0 else None,
        conditional_recovery_rate=round(rec / float(b1_failed), 4) if b1_failed > 0 else None,
        end_to_end_resolution_rate=round(e2e / float(total_tasks), 4) if total_tasks > 0 else None,
    )


def compute_ranking_metrics(
    ranked_step_id_lists: list[list[str]],
    ground_truth_step_ids: list[str],
    *,
    k: int = 2,
) -> RankingMetrics:
    """Compute Top-1, Hit/Recall@K, MRR, and structural candidate-pruned-out rate.

    W3.5 Codex M01/M02 Fix:
    - Validates k >= 1.
    - Deduplicates ranked lists preserving order.
    - Separates structural `pruned_out_rate` (GT absent from entire candidate list) from
      ranking miss (`pos > k`, which is already `1 - recall_at_k`).
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if len(ranked_step_id_lists) != len(ground_truth_step_ids):
        raise ValueError("ranked_step_id_lists and ground_truth_step_ids must have equal length")
    n = len(ground_truth_step_ids)
    if n == 0:
        raise ValueError("Cannot compute ranking metrics on empty case list")

    top1 = 0
    rec_k = 0
    rr_sum = 0.0
    structurally_pruned = 0

    for ranked, gt in zip(ranked_step_id_lists, ground_truth_step_ids):
        deduped = list(dict.fromkeys(ranked))
        if gt in deduped:
            pos = deduped.index(gt) + 1
            if pos == 1:
                top1 += 1
            if pos <= k:
                rec_k += 1
            rr_sum += 1.0 / float(pos)
        else:
            structurally_pruned += 1

    return RankingMetrics(
        n_cases=n,
        top1_accuracy=top1 / float(n),
        recall_at_k=rec_k / float(n),
        k=k,
        mrr=rr_sum / float(n),
        pruned_out_rate=structurally_pruned / float(n),
    )


def compute_recovery_curve(
    outcomes: list[TaskRecoveryOutcome],
    budget_grid: list[float],
    *,
    use_tokens: bool = False,
) -> list[RecoveryCurvePoint]:
    """Compute cumulative Recovery@B curve across a sorted grid of extra budget caps.

    W3.5 Codex M03/M04 Fix:
    - Uses per-attempt cumulative spend (`outcome.attempts`) when present so earlier Oracle or
      Selected successes at lower budget caps B are accurately preserved without information loss.
    - Rejects duplicate task_ids or negative budget caps.
    """
    if not budget_grid:
        raise ValueError("budget_grid must be non-empty")
    if any(b < 0 for b in budget_grid):
        raise ValueError("budget_grid values must be >= 0")

    n = len(outcomes)
    if n == 0:
        raise ValueError("Cannot compute recovery curve on empty outcomes list")

    task_ids = [o.task_id for o in outcomes]
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("Duplicate task_id entries found in outcomes for recovery curve")

    points: list[RecoveryCurvePoint] = []
    for cap in budget_grid:
        sel = 0
        ora = 0
        for o in outcomes:
            if o.attempts:
                within = [
                    a
                    for a in o.attempts
                    if float(a.cumulative_tokens if use_tokens else a.cumulative_cost_usd)
                    <= cap + 1e-12
                ]
                if any(a.selected and a.hidden_passed for a in within):
                    sel += 1
                if any(a.hidden_passed for a in within):
                    ora += 1
            else:
                spend = float(o.extra_tokens if use_tokens else o.extra_cost_usd)
                if spend <= cap + 1e-12:
                    if o.selected_recovered:
                        sel += 1
                    if o.oracle_recovered:
                        ora += 1
        points.append(
            RecoveryCurvePoint(
                budget_cap=cap,
                selected_recovery_rate=sel / float(n),
                oracle_recovery_rate=ora / float(n),
                n_selected_recovered=sel,
                n_oracle_recovered=ora,
                n_total=n,
            )
        )
    return points


def exact_mcnemar_two_sided(n10: int, n01: int) -> float:
    """Exact two-sided binomial McNemar p-value computed in log-space (zero scipy dependency).

    W3.5 Codex M05 Fix:
    - Uses `math.lgamma` in log-space so large discordant counts like (1000, 1000) never overflow
      or underflow `0.5 ** total`.
    - Preserves full floating-point precision so tiny exact p-values like (22, 0) -> 2**-21
      are never prematurely rounded to 0.0.
    """
    if n10 < 0 or n01 < 0:
        raise ValueError(f"Discordant counts must be >= 0, got ({n10}, {n01})")
    total = n10 + n01
    if total == 0:
        return 1.0
    k = min(n10, n01)
    log_half_n = -float(total) * math.log(2.0)
    lg_total = math.lgamma(total + 1)

    log_terms: list[float] = []
    for i in range(0, k + 1):
        log_p = lg_total - math.lgamma(i + 1) - math.lgamma(total - i + 1) + log_half_n
        log_terms.append(log_p)

    # Numerically stable log-sum-exp for one-sided tail
    max_log = max(log_terms)
    tail = math.exp(max_log) * sum(math.exp(lp - max_log) for lp in log_terms)
    return min(1.0, 2.0 * tail)


def _linear_quantile(sorted_vals: list[float], q: float) -> float:
    """Standard linear-interpolation quantile (NumPy/Hyndman-Fan type 7)."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * float(n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - float(lo)
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def paired_comparison(
    method_a: str,
    outcomes_a: dict[str, bool],
    method_b: str,
    outcomes_b: dict[str, bool],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
    allow_intersection: bool = False,
) -> PairedComparisonReport:
    """Paired win/loss/tie, net effect size, exact McNemar p-value, and paired bootstrap 95% CI.

    W3.5 Codex M06/M07 Fix:
    - Refuses silently dropping unmatched tasks unless `allow_intersection=True`.
    - Strictly rejects non-bool outcome values (e.g. `"False"` or `None`).
    - Validates `n_bootstrap >= 1` and computes exact linearly interpolated 2.5% / 97.5% quantiles.
    """
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}")

    keys_a = set(outcomes_a.keys())
    keys_b = set(outcomes_b.keys())
    if not allow_intersection and keys_a != keys_b:
        raise ValueError(
            f"Unpaired task sets between {method_a!r} and {method_b!r}: "
            f"only_in_a={sorted(keys_a - keys_b)[:5]}, only_in_b={sorted(keys_b - keys_a)[:5]}"
        )

    shared_ids = sorted(keys_a & keys_b)
    n = len(shared_ids)
    if n == 0:
        raise ValueError("No overlapping task IDs between outcomes_a and outcomes_b")

    a_wins = 0
    b_wins = 0
    both_pass = 0
    both_fail = 0
    diffs: list[int] = []

    for tid in shared_ids:
        raw_a = outcomes_a[tid]
        raw_b = outcomes_b[tid]
        if type(raw_a) is not bool or type(raw_b) is not bool:
            raise TypeError(
                f"Outcome values for task {tid!r} must be strict bool, got "
                f"({type(raw_a).__name__}, {type(raw_b).__name__})"
            )
        if raw_a and not raw_b:
            a_wins += 1
            diffs.append(1)
        elif raw_b and not raw_a:
            b_wins += 1
            diffs.append(-1)
        elif raw_a and raw_b:
            both_pass += 1
            diffs.append(0)
        else:
            both_fail += 1
            diffs.append(0)

    rate_a = (a_wins + both_pass) / float(n)
    rate_b = (b_wins + both_pass) / float(n)
    delta = rate_a - rate_b
    p_val = exact_mcnemar_two_sided(a_wins, b_wins)

    rng = random.Random(seed)
    boot_deltas: list[float] = []
    for _ in range(n_bootstrap):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        boot_deltas.append(s / float(n))
    boot_deltas.sort()
    ci_lo = _linear_quantile(boot_deltas, 0.025)
    ci_hi = _linear_quantile(boot_deltas, 0.975)

    return PairedComparisonReport(
        method_a=method_a,
        method_b=method_b,
        n_paired=n,
        a_wins=a_wins,
        b_wins=b_wins,
        both_pass=both_pass,
        both_fail=both_fail,
        rate_a=rate_a,
        rate_b=rate_b,
        effect_delta=delta,
        mcnemar_exact_p=p_val,
        bootstrap_ci95_low=ci_lo,
        bootstrap_ci95_high=ci_hi,
    )
