from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Literal

from causalevo.attribution.action_families import reference_action
from causalevo.core.schemas import (
    ActionFamily,
    ActionPolicyRevision,
    DevGateDecisionV2,
    StructuralBucket,
)
from causalevo.evaluation.action_cache import canonical_json_sha256
from causalevo.memory.store import SQLiteStore


BUCKETS_V2: tuple[StructuralBucket, ...] = ("restart_only", "repairable")

CHALLENGERS_BY_BUCKET: dict[StructuralBucket, tuple[ActionFamily, ...]] = {
    "restart_only": ("A2_failure_aware_restart",),
    "repairable": ("A0_clean_restart", "A2_failure_aware_restart"),
}


@dataclass(frozen=True)
class PairedActionObservation:
    """Offline training pair comparing challenger `a` against structural prior `r(bucket)` on ONE task.

    Strict anti-self-reinforcement contract (Codex Pitfall #2):
    - `label_source` MUST be `"train_oracle"` (isolated training hidden evaluator).
    - NEVER constructed from online verifier `VERIFIED_PROXY` outputs!
    """

    task_id: str
    repo: str
    bucket: StructuralBucket
    reference_action: ActionFamily
    challenger_action: ActionFamily
    ref_oracle_passed: bool
    challenger_oracle_passed: bool
    ref_cost_usd: float
    challenger_cost_usd: float
    ref_execution_key: str = ""
    challenger_execution_key: str = ""
    label_source: Literal["train_oracle"] = "train_oracle"

    def __post_init__(self) -> None:
        if self.label_source != "train_oracle":
            raise ValueError(
                f"PairedActionObservation requires label_source='train_oracle', got {self.label_source!r}. "
                "Training on online verifier outputs causes self-reinforcement bias."
            )
        if self.reference_action == self.challenger_action:
            raise ValueError("reference_action and challenger_action must differ")
        if self.ref_cost_usd < 0.0 or self.challenger_cost_usd < 0.0:
            raise ValueError("costs must be >= 0")

    @property
    def paired_diff(self) -> int:
        return int(self.challenger_oracle_passed) - int(self.ref_oracle_passed)

    def normalized_cost_delta(self, budget_reference_usd: float = 0.04) -> float:
        return (self.challenger_cost_usd - self.ref_cost_usd) / float(budget_reference_usd)


@dataclass(frozen=True)
class ChallengerPosteriorStats:
    bucket: StructuralBucket
    reference_action: ActionFamily
    challenger_action: ActionFamily
    n_tasks: int
    wins: int
    ties: int
    losses: int
    posterior_delta_p: float
    posterior_delta_c: float
    posterior_gain: float
    prob_gain_positive: float
    sensitivity_gains: dict[str, float]
    eligible_to_override: bool
    override_reject_reason: str = ""


def _bayesian_bootstrap_prob_gain_positive(
    paired_diffs: list[int],
    norm_cost_deltas: list[float],
    *,
    beta: float,
    prior_strength: float = 6.0,
    n_draws: int = 4000,
    seed: int = 42,
) -> float:
    """Task-level joint Bayesian bootstrap over (outcome diff, normalized cost delta) + zero-gain prior atom.

    Draws exact Dirichlet weights:
      w_i ~ Exp(1) for i=1..N  (N observed tasks)
      w_0 ~ Gamma(prior_strength, 1) on the (d=0, dc=0) pseudo-observation atom
    Then G_draw = sum_i w_i * (d_i - beta * dc_i) / (w_0 + sum_i w_i).
    Exact ties (|G_draw| <= 1e-12) receive symmetric 0.5 weight.
    """
    n = len(paired_diffs)
    if n == 0:
        return 0.5

    net_vals = [float(d) - float(beta) * float(dc) for d, dc in zip(paired_diffs, norm_cost_deltas)]
    rng = random.Random(seed)
    pos_score = 0.0

    for _ in range(n_draws):
        num = 0.0
        w_obs = 0.0
        for v in net_vals:
            wi = rng.expovariate(1.0)
            num += wi * v
            w_obs += wi
        # Prior atom at (0, 0) has weight Gamma(prior_strength, 1) — contributes 0 to numerator, >0 to denom
        w_prior = rng.gammavariate(prior_strength, 1.0) if prior_strength > 0.0 else 0.0
        denom = w_obs + w_prior
        g_draw = num / denom if denom > 0.0 else 0.0
        if g_draw > 1e-12:
            pos_score += 1.0
        elif abs(g_draw) <= 1e-12:
            pos_score += 0.5

    return round(pos_score / float(n_draws), 4)


def compute_challenger_posterior(
    observations: list[PairedActionObservation],
    *,
    bucket: StructuralBucket,
    challenger_action: ActionFamily,
    beta: float = 0.1,
    prior_strength: float = 6.0,
    budget_reference_usd: float = 0.04,
    min_tasks: int = 5,
    min_discordant: int = 2,
    min_prob_positive: float = 0.80,
    sensitivity_betas: tuple[float, ...] = (0.0, 0.1, 0.2),
    bootstrap_draws: int = 4000,
    seed: int = 42,
) -> ChallengerPosteriorStats:
    """Exact Codex Paired Counterfactual Dirichlet(1, 4, 1) Shrinkage estimator."""
    ref = reference_action(bucket)
    matched = [
        obs
        for obs in observations
        if obs.bucket == bucket and obs.challenger_action == challenger_action
    ]
    # Enforce task-level deduplication (one independent observation per task_id)
    seen_tasks: set[str] = set()
    unique_obs: list[PairedActionObservation] = []
    for obs in matched:
        if obs.task_id in seen_tasks:
            raise ValueError(
                f"Duplicate task_id {obs.task_id!r} for ({bucket}, {challenger_action}); "
                "replicates of the same task must be aggregated before task-level inference."
            )
        seen_tasks.add(obs.task_id)
        unique_obs.append(obs)

    n = len(unique_obs)
    diffs = [o.paired_diff for o in unique_obs]
    dc_vals = [o.normalized_cost_delta(budget_reference_usd) for o in unique_obs]

    wins = sum(1 for d in diffs if d == 1)
    ties = sum(1 for d in diffs if d == 0)
    losses = sum(1 for d in diffs if d == -1)

    denom = float(n) + float(prior_strength)
    delta_p = (wins - losses) / denom
    delta_c = sum(dc_vals) / denom
    gain = delta_p - float(beta) * delta_c

    sens = {
        f"beta_{b:.1f}": round(delta_p - float(b) * delta_c, 6)
        for b in sensitivity_betas
    }
    prob_pos = _bayesian_bootstrap_prob_gain_positive(
        diffs,
        dc_vals,
        beta=beta,
        prior_strength=prior_strength,
        n_draws=bootstrap_draws,
        seed=seed,
    )

    reject_reason = ""
    eligible = True
    if n < min_tasks:
        eligible = False
        reject_reason = f"insufficient_tasks ({n} < {min_tasks})"
    elif (wins + losses) < min_discordant:
        eligible = False
        reject_reason = f"insufficient_discordant_pairs ({wins + losses} < {min_discordant})"
    elif gain <= 0.0:
        eligible = False
        reject_reason = f"non_positive_gain ({gain:+.4f})"
    elif prob_pos < min_prob_positive:
        eligible = False
        reject_reason = f"posterior_prob_below_threshold ({prob_pos:.4f} < {min_prob_positive:.2f})"

    return ChallengerPosteriorStats(
        bucket=bucket,
        reference_action=ref,
        challenger_action=challenger_action,
        n_tasks=n,
        wins=wins,
        ties=ties,
        losses=losses,
        posterior_delta_p=round(delta_p, 6),
        posterior_delta_c=round(delta_c, 6),
        posterior_gain=round(gain, 6),
        prob_gain_positive=prob_pos,
        sensitivity_gains=sens,
        eligible_to_override=eligible,
        override_reject_reason=reject_reason,
    )


class ActionFamilyPolicy:
    """Executable v2 first-action policy backed by an immutable ActionPolicyRevision."""

    def __init__(self, revision: ActionPolicyRevision) -> None:
        self.revision = revision.model_copy(deep=True)
        self.policy_version = self.revision.policy_version

    @classmethod
    def structural_prior_r6(cls, policy_version: str = "r6_structural_prior_v2") -> ActionFamilyPolicy:
        decisions = {b: reference_action(b) for b in BUCKETS_V2}
        rev = ActionPolicyRevision(
            policy_version=policy_version,
            parent_policy_version=None,
            parent_policy_hash=None,
            policy_hash=canonical_json_sha256({"decisions": decisions, "version": policy_version}),
            old_decisions=dict(decisions),
            new_decisions=dict(decisions),
            policy_change_rate=0.0,
            prior_override_count=0,
            is_active=True,
        )
        return cls(rev)

    def choose_first_action(
        self,
        bucket: StructuralBucket,
        legal_actions: tuple[ActionFamily, ...],
    ) -> ActionFamily:
        chosen = self.revision.new_decisions.get(bucket, reference_action(bucket))
        if chosen in legal_actions:
            return chosen  # type: ignore[return-value]
        ref = reference_action(bucket)
        if ref in legal_actions:
            return ref
        return legal_actions[0]


# --- Three-State Dev Promotion Gate (Exact Codex v2 Contract) ---


@dataclass(frozen=True)
class BaselineGuardMetrics:
    baseline_name: str
    baseline_recovery_count: int
    baseline_total_cost_usd: float
    candidate_recovery_count: int
    candidate_total_cost_usd: float
    new_false_recoveries_vs_baseline: int = 0

    @property
    def strictly_dominated_by_baseline(self) -> bool:
        d_rec = self.candidate_recovery_count - self.baseline_recovery_count
        d_cost = self.candidate_total_cost_usd - self.baseline_total_cost_usd
        return d_rec <= 0 and d_cost >= 0.0 and (d_rec < 0 or d_cost > 1e-12)

    @property
    def passed(self) -> bool:
        return (not self.strictly_dominated_by_baseline) and (self.new_false_recoveries_vs_baseline <= 0)


@dataclass(frozen=True)
class DevGateInputV2:
    complete_paired_eval: bool
    n_tasks: int
    wins: int
    losses: int
    ties: int
    incumbent_successes: int
    candidate_successes: int
    incumbent_total_cost_usd: float
    candidate_total_cost_usd: float
    new_false_recoveries: int
    budget_violation: bool = False
    beta: float = 0.1
    budget_reference_usd: float = 0.04
    max_cost_ratio: float = 1.25
    cost_saving_ratio: float = 0.80
    baseline_guards: tuple[BaselineGuardMetrics, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class DevGateReportV2:
    decision: DevGateDecisionV2
    promoted: bool
    reason_code: str
    delta_recovery: float
    delta_cost_usd: float
    delta_utility: float
    cost_ratio: float | None
    baseline_guards_pass: bool
    details: dict[str, Any]


def evaluate_three_state_dev_gate(m: DevGateInputV2) -> DevGateReportV2:
    """Exact Codex three-state Dev promotion gate preventing zero-gain & dominated promotions.

    Precedence:
    1. Incomplete paired eval -> INSUFFICIENT_EVIDENCE
    2. Budget violation OR new_false_recoveries > 0 -> REJECT_DOMINATED
    3. Strictly dominated by incumbent (delta_rec <= 0 and delta_cost >= 0 and strict on >=1) -> REJECT_DOMINATED
    4. wins >= 2 and wins > losses and delta_utility > 0 and cost_ratio <= 1.25 and baseline_guards_pass -> PROMOTE_EXPLORATORY
    5. wins == losses and cost_ratio <= 0.80 and incumbent_successes > 0 and baseline_guards_pass -> PROMOTE_EXPLORATORY
    6. Otherwise -> INSUFFICIENT_EVIDENCE
    """
    n = max(1, m.n_tasks)
    delta_rec = (m.candidate_successes - m.incumbent_successes) / float(n)
    delta_cost = m.candidate_total_cost_usd - m.incumbent_total_cost_usd
    mean_norm_dc = (delta_cost / float(n)) / float(m.budget_reference_usd)
    delta_utility = delta_rec - float(m.beta) * mean_norm_dc

    if m.incumbent_total_cost_usd > 1e-12:
        cost_ratio: float | None = m.candidate_total_cost_usd / m.incumbent_total_cost_usd
    elif m.candidate_total_cost_usd <= 1e-12:
        cost_ratio = 1.0
    else:
        cost_ratio = float("inf")

    guards_pass = all(g.passed for g in m.baseline_guards)
    guard_details = [
        {
            "baseline": g.baseline_name,
            "passed": g.passed,
            "strictly_dominated": g.strictly_dominated_by_baseline,
            "new_false_recoveries": g.new_false_recoveries_vs_baseline,
        }
        for g in m.baseline_guards
    ]
    details = {
        "n_tasks": m.n_tasks,
        "wins": m.wins,
        "losses": m.losses,
        "ties": m.ties,
        "incumbent_successes": m.incumbent_successes,
        "candidate_successes": m.candidate_successes,
        "incumbent_total_cost_usd": round(m.incumbent_total_cost_usd, 6),
        "candidate_total_cost_usd": round(m.candidate_total_cost_usd, 6),
        "new_false_recoveries": m.new_false_recoveries,
        "budget_violation": m.budget_violation,
        "baseline_guards": guard_details,
    }

    def _out(dec: DevGateDecisionV2, code: str) -> DevGateReportV2:
        return DevGateReportV2(
            decision=dec,
            promoted=(dec == "PROMOTE_EXPLORATORY"),
            reason_code=code,
            delta_recovery=round(delta_rec, 6),
            delta_cost_usd=round(delta_cost, 6),
            delta_utility=round(delta_utility, 6),
            cost_ratio=round(cost_ratio, 4) if (cost_ratio is not None and math.isfinite(cost_ratio)) else None,
            baseline_guards_pass=guards_pass,
            details=details,
        )

    if not m.complete_paired_eval or m.n_tasks <= 0:
        return _out("INSUFFICIENT_EVIDENCE", "incomplete_paired_eval")

    if m.budget_violation:
        return _out("REJECT_DOMINATED", "budget_violation")

    if m.new_false_recoveries > 0:
        return _out("REJECT_DOMINATED", "safety_new_false_recoveries")

    if delta_rec <= 0.0 and delta_cost >= 0.0 and (delta_rec < 0.0 or delta_cost > 1e-12):
        return _out("REJECT_DOMINATED", "strictly_dominated_by_incumbent")

    if not guards_pass:
        return _out("REJECT_DOMINATED", "failed_baseline_guard")

    if (
        m.wins >= 2
        and m.wins > m.losses
        and delta_utility > 0.0
        and cost_ratio is not None
        and cost_ratio <= m.max_cost_ratio + 1e-12
    ):
        return _out("PROMOTE_EXPLORATORY", "exploratory_recovery_and_utility_gain")

    # Zero-both-sides recovery NEVER promotes even with 90% cost reduction (incumbent_successes > 0 required!)
    if (
        m.wins == m.losses
        and m.incumbent_successes > 0
        and cost_ratio is not None
        and cost_ratio <= m.cost_saving_ratio + 1e-12
    ):
        return _out("PROMOTE_EXPLORATORY", "exploratory_equal_recovery_cost_reduction")

    if m.incumbent_successes == 0 and m.candidate_successes == 0:
        return _out("INSUFFICIENT_EVIDENCE", "zero_recovery_on_both_sides")

    return _out("INSUFFICIENT_EVIDENCE", "evidence_below_promotion_threshold")


class PairedActionPolicyEvolver:
    """v2 Self-Evolution Engine: Paired Counterfactual Dirichlet Shrinkage + Three-State Gate."""

    def __init__(
        self,
        store: SQLiteStore,
        *,
        beta: float = 0.1,
        prior_strength: float = 6.0,
        budget_reference_usd: float = 0.04,
        min_tasks: int = 5,
        min_discordant: int = 2,
        min_prob_positive: float = 0.80,
        bootstrap_draws: int = 4000,
        seed: int = 42,
    ) -> None:
        self.store = store
        self.beta = float(beta)
        self.prior_strength = float(prior_strength)
        self.budget_reference_usd = float(budget_reference_usd)
        self.min_tasks = int(min_tasks)
        self.min_discordant = int(min_discordant)
        self.min_prob_positive = float(min_prob_positive)
        self.bootstrap_draws = int(bootstrap_draws)
        self.seed = int(seed)

    def ensure_prior_registered(self) -> ActionPolicyRevision:
        active = self.store.get_active_action_policy_revision()
        if active is not None:
            return active
        prior = ActionFamilyPolicy.structural_prior_r6().revision
        self.store.save_action_policy_revision(prior, activate=True)
        return prior

    def fit_candidate_revision(
        self,
        *,
        policy_version: str,
        observations: list[PairedActionObservation],
        experiment_id: str = "",
        parent_revision: ActionPolicyRevision | None = None,
    ) -> ActionPolicyRevision:
        """Fit a new auditable ActionPolicyRevision from paired offline train_oracle observations."""
        if not policy_version.strip():
            raise ValueError("policy_version must be non-empty")
        incumbent = parent_revision or self.ensure_prior_registered()
        old_decisions = {
            b: incumbent.new_decisions.get(b, reference_action(b)) for b in BUCKETS_V2
        }

        new_decisions: dict[str, str] = {}
        posterior_stats: dict[str, Any] = {}
        prior_overrides = 0

        for b_idx, bucket in enumerate(BUCKETS_V2):
            ref = reference_action(bucket)
            eligible: list[tuple[float, ActionFamily]] = []
            bucket_stats: dict[str, Any] = {}
            for c_idx, chall in enumerate(CHALLENGERS_BY_BUCKET[bucket]):
                st = compute_challenger_posterior(
                    observations,
                    bucket=bucket,
                    challenger_action=chall,
                    beta=self.beta,
                    prior_strength=self.prior_strength,
                    budget_reference_usd=self.budget_reference_usd,
                    min_tasks=self.min_tasks,
                    min_discordant=self.min_discordant,
                    min_prob_positive=self.min_prob_positive,
                    bootstrap_draws=self.bootstrap_draws,
                    seed=self.seed + b_idx * 100 + c_idx * 17,
                )
                bucket_stats[chall] = {
                    "n_tasks": st.n_tasks,
                    "wins": st.wins,
                    "ties": st.ties,
                    "losses": st.losses,
                    "posterior_delta_p": st.posterior_delta_p,
                    "posterior_delta_c": st.posterior_delta_c,
                    "posterior_gain": st.posterior_gain,
                    "prob_gain_positive": st.prob_gain_positive,
                    "sensitivity_gains": st.sensitivity_gains,
                    "eligible_to_override": st.eligible_to_override,
                    "override_reject_reason": st.override_reject_reason,
                }
                if st.eligible_to_override:
                    eligible.append((st.posterior_gain, chall))

            posterior_stats[bucket] = bucket_stats
            if eligible:
                eligible.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
                chosen = eligible[0][1]
            else:
                chosen = ref

            new_decisions[bucket] = chosen
            if chosen != ref:
                prior_overrides += 1

        changed = sum(1 for b in BUCKETS_V2 if new_decisions[b] != old_decisions[b])
        change_rate = changed / float(len(BUCKETS_V2))

        train_task_ids = sorted({o.task_id for o in observations})
        train_repos = sorted({o.repo for o in observations})
        exec_keys = sorted(
            {
                k
                for o in observations
                for k in (o.ref_execution_key, o.challenger_execution_key)
                if k
            }
        )
        paired_summary = [
            {
                "task_id": o.task_id,
                "repo": o.repo,
                "bucket": o.bucket,
                "reference": o.reference_action,
                "challenger": o.challenger_action,
                "diff": o.paired_diff,
                "norm_cost_delta": round(o.normalized_cost_delta(self.budget_reference_usd), 4),
            }
            for o in observations
        ]

        policy_hash = canonical_json_sha256(
            {
                "policy_version": policy_version,
                "new_decisions": new_decisions,
                "posterior_statistics": posterior_stats,
                "beta": self.beta,
                "prior_strength": self.prior_strength,
            }
        )
        return ActionPolicyRevision(
            policy_version=policy_version,
            parent_policy_version=incumbent.policy_version,
            parent_policy_hash=incumbent.policy_hash,
            policy_hash=policy_hash,
            experiment_id=experiment_id,
            beta=self.beta,
            prior_strength=self.prior_strength,
            budget_reference_usd=self.budget_reference_usd,
            min_tasks=self.min_tasks,
            min_discordant=self.min_discordant,
            min_prob_positive=self.min_prob_positive,
            training_task_ids=train_task_ids,
            training_repos=train_repos,
            counterfactual_execution_keys=exec_keys,
            paired_outcomes=paired_summary,
            posterior_statistics=posterior_stats,
            old_decisions=old_decisions,
            new_decisions=new_decisions,
            policy_change_rate=round(change_rate, 4),
            prior_override_count=prior_overrides,
            is_active=False,
        )

    def apply_dev_gate_and_persist(
        self,
        candidate: ActionPolicyRevision,
        gate_input: DevGateInputV2,
    ) -> tuple[ActionPolicyRevision, DevGateReportV2]:
        """Run strict three-state Dev gate, persist revision, and activate ONLY on PROMOTE_EXPLORATORY."""
        gate_report = evaluate_three_state_dev_gate(gate_input)
        updated = candidate.model_copy(
            update={
                "dev_gate_result": {
                    "decision": gate_report.decision,
                    "promoted": gate_report.promoted,
                    "reason_code": gate_report.reason_code,
                    "delta_recovery": gate_report.delta_recovery,
                    "delta_cost_usd": gate_report.delta_cost_usd,
                    "delta_utility": gate_report.delta_utility,
                    "cost_ratio": gate_report.cost_ratio,
                    "baseline_guards_pass": gate_report.baseline_guards_pass,
                    "details": gate_report.details,
                },
                "is_active": gate_report.promoted,
            }
        )
        self.store.save_action_policy_revision(updated, activate=gate_report.promoted)
        return updated, gate_report
