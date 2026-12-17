from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

from causalevo.attribution.dependency_graph import (
    RANKER_FEATURE_NAMES,
    ExecutionDependencyGraph,
)
from causalevo.core.schemas import PolicySnapshot
from causalevo.evaluation.budget import BudgetExceededError, BudgetLedger


@dataclass
class RankedCandidate:
    step_id: str
    step_idx: int
    checkpoint_id: str
    role: str
    score: float
    propensity: float = 1.0  # Unbiased Top-K marginal inclusion probability pi_i
    step_conditional_propensity: float = 1.0  # Step-t conditional selection probability q_t(i|H_{t-1})
    marginal_inclusion_prob: float = 1.0  # Exact marginal inclusion probability pi_i in Top-K
    is_exploration: bool = False
    features: dict[str, float] = field(default_factory=dict)
    rationale: str = ""


class CandidateRanker(Protocol):
    name: str
    policy_version: str

    def rank(self, graph: ExecutionDependencyGraph) -> list[RankedCandidate]: ...


def epsilon_inclusion_probabilities(n: int, k: int, epsilon: float) -> list[float]:
    """Exact O(K*N) DP for marginal Top-K inclusion probabilities under sequential without-replacement
    epsilon-greedy sampling over an ordered candidate list [0..n-1].

    At each pick t (with m remaining items):
      - With probability (1 - epsilon): pick the lowest-index remaining item (greedy head).
      - With probability epsilon:       pick uniformly among all m remaining items (including greedy head).
      - Remove the picked item and repeat without replacement for k picks.

    Satisfies exact mathematical invariants:
      - sum(pi) == min(k, n)
      - k >= n  => pi_i == 1.0 for all i
      - eps == 1.0 => pi_i == k / n for all i
      - eps == 0.0 => pi_0..pi_{k-1} == 1.0, rest == 0.0
      - For n=3, k=2, eps=0.3 => [0.970, 0.795, 0.235] (matches full-path enumeration)
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if not (0.0 <= epsilon <= 1.0):
        raise ValueError(f"epsilon must be in [0.0, 1.0], got {epsilon}")
    if n == 0:
        return []
    if k <= 0:
        return [0.0] * n
    if k >= n:
        return [1.0] * n

    # dp[a] = probability that an unpicked item with `a` unpicked items strictly ahead of it
    #         gets included during the remaining `t` picks (when m = n - k + t items remain).
    dp = [0.0] * n
    for t in range(1, k + 1):
        m = n - k + t
        next_dp = [0.0] * m
        p_unif = epsilon / float(m)
        # a == 0: item IS the current greedy head
        p_self_head = (1.0 - epsilon) + p_unif
        p_after_head = epsilon * float(m - 1) / float(m)
        next_dp[0] = p_self_head + p_after_head * dp[0]
        # 1 <= a <= m - 1: some item ahead is the current greedy head
        for a in range(1, m):
            p_ahead = (1.0 - epsilon) + (float(a) * p_unif)
            p_after = float(m - 1 - a) * p_unif
            tail_term = p_after * dp[a] if a < len(dp) else 0.0
            next_dp[a] = p_unif + p_ahead * dp[a - 1] + tail_term
        dp = next_dp
    return dp


DEFAULT_HEURISTIC_POLICY = PolicySnapshot(
    policy_version="heuristic_v0",
    parent_version=None,
    policy_type="heuristic",
    feature_names=list(RANKER_FEATURE_NAMES),
    weights=[
        1.20,  # inv_dist_to_failure
        1.50,  # max_path_evidence
        0.80,  # out_degree_high_ev
        1.10,  # symptom_severity
        0.35,  # is_role_explorer
        0.55,  # is_role_patcher
        0.10,  # is_role_verifier
        0.15,  # relative_pos
        -0.30,  # remaining_steps_frac (prefer cheaper recovery unless upstream evidence dominates)
    ],
    intercept=0.0,
    l2_alpha=1.0,
    is_active=True,
)


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


class LinearPolicyRanker:
    """Scores intervenable nodes using an immutable frozen PolicySnapshot (Round 0 heuristic OR W4 evolved).

    Supports three explicit decision objectives:
    - `linear`:                  w^T x + b                                (Round-0 heuristic)
    - `recovery_budget`:         sigma(w_T^T x + b_T) - lambda * c_T(x)   (W4 Recovery@B default)
    - `control_calibrated_lift`: sigma(w_T^T x + b_T) - sigma(w_C^T x + b_C) - lambda * c_T(x)
    """

    def __init__(
        self,
        policy: PolicySnapshot | None = None,
        *,
        name: str | None = None,
        budget_scale_usd: float = 1.0,
    ) -> None:
        if budget_scale_usd <= 0.0 or not math.isfinite(budget_scale_usd):
            raise ValueError(f"budget_scale_usd must be finite and > 0, got {budget_scale_usd!r}")
        src = policy or DEFAULT_HEURISTIC_POLICY
        if len(src.feature_names) != len(src.weights):
            raise ValueError(
                f"PolicySnapshot feature_names/weights length mismatch: "
                f"{len(src.feature_names)} != {len(src.weights)}"
            )
        if src.control_weights and len(src.control_weights) != len(src.feature_names):
            raise ValueError(
                f"PolicySnapshot control_weights length mismatch: "
                f"{len(src.control_weights)} != {len(src.feature_names)}"
            )
        if src.cost_weights and len(src.cost_weights) != len(src.feature_names):
            raise ValueError(
                f"PolicySnapshot cost_weights length mismatch: "
                f"{len(src.cost_weights)} != {len(src.feature_names)}"
            )
        if src.objective_mode == "control_calibrated_lift" and not src.control_weights:
            raise ValueError(
                "objective_mode='control_calibrated_lift' requires non-empty control_weights"
            )
        # Deep-copy to isolate ranker from any external mutation of the PolicySnapshot
        self.policy = src.model_copy(deep=True)
        self.policy_version = self.policy.policy_version
        self.budget_scale_usd = float(budget_scale_usd)
        self.name = name or (
            "R4_dependency_graph_heuristic"
            if self.policy.policy_type == "heuristic"
            else f"R5_evolved_{self.policy.policy_version}"
        )

    def _dot(self, feat: dict[str, float], weights: list[float], intercept: float) -> float:
        total = float(intercept)
        for fname, w in zip(self.policy.feature_names, weights):
            if fname not in feat:
                raise KeyError(f"Required feature {fname!r} missing from candidate feature vector")
            total += float(w) * float(feat[fname])
        return total

    def predict_components(self, feat: dict[str, float]) -> dict[str, float]:
        """Return decomposed predictions: p_treatment, p_control, expected_cost_usd, score."""
        raw_t = self._dot(feat, self.policy.weights, self.policy.intercept)
        if self.policy.objective_mode == "linear":
            return {
                "p_treatment": _sigmoid(raw_t),
                "p_control": 0.0,
                "expected_cost_usd": 0.0,
                "score": raw_t,
            }

        p_t = _sigmoid(raw_t)
        p_c = (
            _sigmoid(self._dot(feat, self.policy.control_weights, self.policy.control_intercept))
            if self.policy.control_weights
            else 0.0
        )
        c_hat = (
            max(0.0, self._dot(feat, self.policy.cost_weights, self.policy.cost_intercept))
            if self.policy.cost_weights
            else 0.0
        )
        lam = float(self.policy.cost_lambda)
        norm_cost = c_hat / self.budget_scale_usd
        if self.policy.objective_mode == "recovery_budget":
            score = p_t - lam * norm_cost
        elif self.policy.objective_mode == "control_calibrated_lift":
            score = (p_t - p_c) - lam * norm_cost
        else:
            raise ValueError(f"Unsupported objective_mode: {self.policy.objective_mode!r}")

        return {
            "p_treatment": p_t,
            "p_control": p_c,
            "expected_cost_usd": c_hat,
            "score": score,
        }

    def _score(self, feat: dict[str, float]) -> float:
        return self.predict_components(feat)["score"]

    def rank(self, graph: ExecutionDependencyGraph) -> list[RankedCandidate]:
        feat_map = graph.extract_features()
        ranked: list[RankedCandidate] = []
        for node in graph.intervenable_nodes():
            if node.step_id not in feat_map:
                raise KeyError(f"Feature vector missing for intervenable step {node.step_id!r}")
            feats = feat_map[node.step_id]
            sc = self._score(feats)
            ranked.append(
                RankedCandidate(
                    step_id=node.step_id,
                    step_idx=node.step_idx,
                    checkpoint_id=str(node.checkpoint_id),
                    role=node.role,
                    score=sc,
                    propensity=1.0,
                    step_conditional_propensity=1.0,
                    marginal_inclusion_prob=1.0,
                    is_exploration=False,
                    features=dict(feats),
                    rationale=f"policy={self.policy_version} score={sc:.4f}",
                )
            )
        # Deterministic tie-breaker: higher score first, then later step_idx, then step_id
        ranked.sort(key=lambda c: (c.score, c.step_idx, c.step_id), reverse=True)
        return ranked


class LastStepRanker:
    """R1 baseline: always rank intervenable steps in strict reverse chronological order."""

    name = "R1_last_step"
    policy_version = "baseline_last_step"

    def rank(self, graph: ExecutionDependencyGraph) -> list[RankedCandidate]:
        feat_map = graph.extract_features()
        nodes = list(reversed(graph.intervenable_nodes()))
        return [
            RankedCandidate(
                step_id=n.step_id,
                step_idx=n.step_idx,
                checkpoint_id=str(n.checkpoint_id),
                role=n.role,
                score=float(n.step_idx),
                propensity=1.0,
                step_conditional_propensity=1.0,
                marginal_inclusion_prob=1.0,
                features=dict(feat_map.get(n.step_id, {})),
                rationale="reverse chronological (last-step retry)",
            )
            for n in nodes
        ]


class LastEffectiveWriteRanker:
    """R1b strong simple baseline: prioritize most recent effective file write, then reverse chronological."""

    name = "R1b_last_effective_write"
    policy_version = "baseline_last_effective_write"

    def rank(self, graph: ExecutionDependencyGraph) -> list[RankedCandidate]:
        feat_map = graph.extract_features()
        intervenable = graph.intervenable_nodes()
        writes = [n for n in reversed(intervenable) if n.written_files]
        others = [n for n in reversed(intervenable) if not n.written_files]
        ordered = writes + others
        total = max(1, len(ordered))
        return [
            RankedCandidate(
                step_id=n.step_id,
                step_idx=n.step_idx,
                checkpoint_id=str(n.checkpoint_id),
                role=n.role,
                score=float(total - pos) / float(total),
                propensity=1.0,
                step_conditional_propensity=1.0,
                marginal_inclusion_prob=1.0,
                features=dict(feat_map.get(n.step_id, {})),
                rationale=(
                    f"effective write ({sorted(n.written_files)})"
                    if n.written_files
                    else "fallback reverse chronological"
                ),
            )
            for pos, n in enumerate(ordered)
        ]


class LastPatcherRanker:
    """R1c strong simple baseline: prioritize most recent Patcher checkpoint, then reverse chronological."""

    name = "R1c_last_patcher"
    policy_version = "baseline_last_patcher"

    def rank(self, graph: ExecutionDependencyGraph) -> list[RankedCandidate]:
        feat_map = graph.extract_features()
        intervenable = graph.intervenable_nodes()
        patcher_nodes = [n for n in reversed(intervenable) if n.role == "patcher"]
        others = [n for n in reversed(intervenable) if n.role != "patcher"]
        ordered = patcher_nodes + others
        total = max(1, len(ordered))
        return [
            RankedCandidate(
                step_id=n.step_id,
                step_idx=n.step_idx,
                checkpoint_id=str(n.checkpoint_id),
                role=n.role,
                score=float(total - pos) / float(total),
                propensity=1.0,
                step_conditional_propensity=1.0,
                marginal_inclusion_prob=1.0,
                features=dict(feat_map.get(n.step_id, {})),
                rationale="last patcher checkpoint" if n.role == "patcher" else "fallback reverse chronological",
            )
            for pos, n in enumerate(ordered)
        ]


class RandomRanker:
    """R2 baseline: deterministic seeded uniform permutation over intervenable candidates."""

    name = "R2_random"
    policy_version = "baseline_random"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def rank(self, graph: ExecutionDependencyGraph, *, top_k: int | None = None) -> list[RankedCandidate]:
        feat_map = graph.extract_features()
        nodes = list(graph.intervenable_nodes())
        rng = random.Random(f"{self.seed}:{graph.run_id}:{graph.branch_id}")
        rng.shuffle(nodes)
        n = max(1, len(nodes))
        k_eff = min(n, top_k) if top_k is not None else 1
        marg_prob = min(1.0, float(k_eff) / float(n))
        return [
            RankedCandidate(
                step_id=node.step_id,
                step_idx=node.step_idx,
                checkpoint_id=str(node.checkpoint_id),
                role=node.role,
                score=float(n - pos) / float(n),
                propensity=marg_prob,
                step_conditional_propensity=1.0 / float(n - pos),
                marginal_inclusion_prob=marg_prob,
                is_exploration=True,
                features=dict(feat_map.get(node.step_id, {})),
                rationale=f"seeded random (seed={self.seed})",
            )
            for pos, node in enumerate(nodes)
        ]


@dataclass
class JudgeCallOutput:
    ranked_step_ids: list[str]
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reported_cost_usd: float | None = None
    model_name: str = ""
    rationale: str = ""


class LLMJudgeRanker:
    """R3 baseline: flat-log LLM Judge with preflight budget enforcement and explicit cost attribution."""

    name = "R3_llm_judge"
    policy_version = "baseline_llm_judge"

    def __init__(
        self,
        judge_fn: Callable[[str, list[str]], JudgeCallOutput],
        *,
        budget: BudgetLedger | None = None,
    ) -> None:
        self.judge_fn = judge_fn
        self.budget = budget
        self.last_call_cost_usd: float = 0.0
        self.last_call_tokens: int = 0

    @staticmethod
    def _serialize_flat_trace(graph: ExecutionDependencyGraph) -> str:
        lines: list[str] = []
        for sid in graph.ordered_step_ids:
            n = graph.nodes[sid]
            lines.append(
                f"[{n.step_id}] idx={n.step_idx} role={n.role} action={n.action_type} "
                f"files={sorted(n.target_files)} symptoms={sorted(n.symptom_tags)}"
            )
        return "\n".join(lines)

    def rank(
        self,
        graph: ExecutionDependencyGraph,
        *,
        billing_run_id: str | None = None,
        max_cost_usd: float | None = None,
        max_tokens: int | None = None,
    ) -> list[RankedCandidate]:
        self.last_call_cost_usd = 0.0
        self.last_call_tokens = 0
        intervenable = graph.intervenable_nodes()
        if not intervenable:
            return []

        # W3.5 B02 / Chunk B P0-05: Preflight budget check BEFORE making ANY paid judge call!
        if max_cost_usd is not None and max_cost_usd <= 0.0:
            raise BudgetExceededError("LLMJudgeRanker refused: remaining USD budget <= 0")
        if max_tokens is not None and max_tokens <= 0:
            raise BudgetExceededError("LLMJudgeRanker refused: remaining token budget <= 0")

        feat_map = graph.extract_features()
        by_id = {n.step_id: n for n in intervenable}
        candidate_ids = [n.step_id for n in intervenable]

        t0 = time.perf_counter()
        out = self.judge_fn(self._serialize_flat_trace(graph), candidate_ids)
        wall_s = time.perf_counter() - t0

        bill_id = billing_run_id or graph.run_id
        if self.budget is not None:
            entry = self.budget.record(
                run_id=bill_id,
                root_run_id=graph.run_id,
                branch_id=graph.branch_id,
                step_idx=0,
                role="llm_judge",
                phase="ranking",
                model_name=out.model_name,
                input_tokens=out.input_tokens,
                cached_input_tokens=out.cached_input_tokens,
                output_tokens=out.output_tokens,
                reported_cost_usd=out.reported_cost_usd,
                wall_clock_seconds=wall_s,
                enforce_limit=False,
            )
            self.last_call_cost_usd = entry.model_cost_usd
            self.last_call_tokens = entry.input_tokens + entry.output_tokens
        else:
            self.last_call_cost_usd = float(out.reported_cost_usd or 0.0)
            self.last_call_tokens = int(out.input_tokens + out.output_tokens)

        ordered: list[str] = []
        seen: set[str] = set()
        for sid in out.ranked_step_ids:
            if sid in by_id and sid not in seen:
                ordered.append(sid)
                seen.add(sid)

        # W3.5 P1-11: Do NOT silently disguise completely invalid Judge output as valid ranking!
        if not ordered:
            raise ValueError(
                f"LLMJudgeRanker returned zero valid candidate step IDs out of {len(out.ranked_step_ids)} items"
            )

        for sid in candidate_ids:
            if sid not in seen:
                ordered.append(sid)

        total = len(ordered)
        return [
            RankedCandidate(
                step_id=sid,
                step_idx=by_id[sid].step_idx,
                checkpoint_id=str(by_id[sid].checkpoint_id),
                role=by_id[sid].role,
                score=float(total - idx) / float(total),
                propensity=1.0,
                step_conditional_propensity=1.0,
                marginal_inclusion_prob=1.0,
                features=dict(feat_map.get(sid, {})),
                rationale=out.rationale or "flat-log LLM judge ranking",
            )
            for idx, sid in enumerate(ordered)
        ]


class EpsilonExplorationSelector:
    """Anti-selection-bias without-replacement Top-K selector for W4 offline data collection.

    W3.5 Codex P0-01 Fix:
    - Computes EXACT marginal Top-K inclusion probabilities pi_i via O(K*N) DP
      (`epsilon_inclusion_probabilities`), satisfying sum(pi_i) == min(k, N).
    - Records BOTH `step_conditional_propensity` q_t(i|H_{t-1}) AND `marginal_inclusion_prob` pi_i
      with full float precision (no premature round(..., 6) that can underflow tiny propensities to 0).
    - Sets `propensity = marginal_inclusion_prob` for unbiased candidate-level IPS weighting in W4.
    """

    def __init__(self, epsilon: float = 0.25, seed: int = 123) -> None:
        if not (0.0 <= epsilon <= 1.0):
            raise ValueError("epsilon must be in [0.0, 1.0]")
        self.epsilon = epsilon
        self.seed = seed

    def select_k(
        self,
        ranked: list[RankedCandidate],
        k: int = 2,
        *,
        run_key: str = "",
    ) -> list[RankedCandidate]:
        if not ranked or k <= 0:
            return []

        eff_key = run_key
        if not eff_key:
            # Deterministic fallback derived from candidate identities (avoid constant empty key)
            eff_key = hashlib.sha256("|".join(c.step_id for c in ranked).encode("utf-8")).hexdigest()[:16]

        k_eff = min(k, len(ranked))
        marginal_probs = epsilon_inclusion_probabilities(len(ranked), k_eff, self.epsilon)
        marg_by_step = {cand.step_id: marginal_probs[idx] for idx, cand in enumerate(ranked)}

        rng = random.Random(f"{self.seed}:{eff_key}")
        remaining = list(ranked)
        selected: list[RankedCandidate] = []

        for _ in range(k_eff):
            n = len(remaining)
            explore = rng.random() < self.epsilon
            if explore:
                pick_idx = rng.randrange(n)
                picked = remaining.pop(pick_idx)
                is_greedy_slot = pick_idx == 0
                cond_prob = (
                    (1.0 - self.epsilon) + (self.epsilon / float(n))
                    if is_greedy_slot
                    else (self.epsilon / float(n))
                )
            else:
                picked = remaining.pop(0)
                is_greedy_slot = True
                cond_prob = (1.0 - self.epsilon) + (self.epsilon / float(n))

            marg_prob = marg_by_step[picked.step_id]
            selected.append(
                RankedCandidate(
                    step_id=picked.step_id,
                    step_idx=picked.step_idx,
                    checkpoint_id=picked.checkpoint_id,
                    role=picked.role,
                    score=picked.score,
                    propensity=marg_prob,
                    step_conditional_propensity=cond_prob,
                    marginal_inclusion_prob=marg_prob,
                    is_exploration=(not is_greedy_slot),
                    features=dict(picked.features),
                    rationale=f"{picked.rationale} [explore={not is_greedy_slot}]",
                )
            )
        return selected
