from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class RankingMetrics:
    n_cases: int
    top1_accuracy: float
    recall_at_k: float
    k: int
    mrr: float
    pruned_out_rate: float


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


@dataclass
class RecoveryCurvePoint:
    budget_cap: float
    selected_recovery_rate: float
    oracle_recovery_rate: float
    n_selected_recovered: int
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


def compute_ranking_metrics(
    ranked_step_id_lists: list[list[str]],
    ground_truth_step_ids: list[str],
    *,
    k: int = 2,
) -> RankingMetrics:
    if len(ranked_step_id_lists) != len(ground_truth_step_ids):
        raise ValueError("ranked_step_id_lists and ground_truth_step_ids must have equal length")
    n = len(ground_truth_step_ids)
    if n == 0:
        return RankingMetrics(0, 0.0, 0.0, k, 0.0, 0.0)

    top1 = 0
    rec_k = 0
    rr_sum = 0.0
    pruned = 0

    for ranked, gt in zip(ranked_step_id_lists, ground_truth_step_ids):
        if gt in ranked:
            pos = ranked.index(gt) + 1
            if pos == 1:
                top1 += 1
            if pos <= k:
                rec_k += 1
            else:
                pruned += 1
            rr_sum += 1.0 / pos
        else:
            pruned += 1

    return RankingMetrics(
        n_cases=n,
        top1_accuracy=round(top1 / n, 4),
        recall_at_k=round(rec_k / n, 4),
        k=k,
        mrr=round(rr_sum / n, 4),
        pruned_out_rate=round(pruned / n, 4),
    )


def compute_recovery_curve(
    outcomes: list[TaskRecoveryOutcome],
    budget_grid: list[float],
    *,
    use_tokens: bool = False,
) -> list[RecoveryCurvePoint]:
    """Compute cumulative Recovery@B curve across a sorted grid of extra budget caps."""
    n = len(outcomes)
    if n == 0:
        return [RecoveryCurvePoint(b, 0.0, 0.0, 0, 0) for b in budget_grid]

    points: list[RecoveryCurvePoint] = []
    for cap in budget_grid:
        sel = 0
        ora = 0
        for o in outcomes:
            spend = float(o.extra_tokens if use_tokens else o.extra_cost_usd)
            if spend <= cap + 1e-12:
                if o.selected_recovered:
                    sel += 1
                if o.oracle_recovered:
                    ora += 1
        points.append(
            RecoveryCurvePoint(
                budget_cap=cap,
                selected_recovery_rate=round(sel / n, 4),
                oracle_recovery_rate=round(ora / n, 4),
                n_selected_recovered=sel,
                n_total=n,
            )
        )
    return points


def exact_mcnemar_two_sided(n10: int, n01: int) -> float:
    """Exact two-sided binomial McNemar p-value (zero scipy dependency)."""
    total = n10 + n01
    if total == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(total, i) for i in range(0, k + 1)) * (0.5 ** total)
    return min(1.0, round(2.0 * tail, 6))


def paired_comparison(
    method_a: str,
    outcomes_a: dict[str, bool],
    method_b: str,
    outcomes_b: dict[str, bool],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> PairedComparisonReport:
    """Paired win/loss/tie, net effect size, exact McNemar p-value, and paired bootstrap 95% CI."""
    shared_ids = sorted(set(outcomes_a.keys()) & set(outcomes_b.keys()))
    n = len(shared_ids)
    if n == 0:
        raise ValueError("No overlapping task IDs between outcomes_a and outcomes_b")

    a_wins = 0
    b_wins = 0
    both_pass = 0
    both_fail = 0
    diffs: list[int] = []

    for tid in shared_ids:
        a = bool(outcomes_a[tid])
        b = bool(outcomes_b[tid])
        if a and not b:
            a_wins += 1
            diffs.append(1)
        elif b and not a:
            b_wins += 1
            diffs.append(-1)
        elif a and b:
            both_pass += 1
            diffs.append(0)
        else:
            both_fail += 1
            diffs.append(0)

    rate_a = (a_wins + both_pass) / n
    rate_b = (b_wins + both_pass) / n
    delta = rate_a - rate_b
    p_val = exact_mcnemar_two_sided(a_wins, b_wins)

    rng = random.Random(seed)
    boot_deltas: list[float] = []
    for _ in range(n_bootstrap):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        boot_deltas.append(s / n)
    boot_deltas.sort()
    lo_idx = max(0, int(0.025 * n_bootstrap))
    hi_idx = min(n_bootstrap - 1, int(0.975 * n_bootstrap))

    return PairedComparisonReport(
        method_a=method_a,
        method_b=method_b,
        n_paired=n,
        a_wins=a_wins,
        b_wins=b_wins,
        both_pass=both_pass,
        both_fail=both_fail,
        rate_a=round(rate_a, 4),
        rate_b=round(rate_b, 4),
        effect_delta=round(delta, 4),
        mcnemar_exact_p=p_val,
        bootstrap_ci95_low=round(boot_deltas[lo_idx], 4),
        bootstrap_ci95_high=round(boot_deltas[hi_idx], 4),
    )
