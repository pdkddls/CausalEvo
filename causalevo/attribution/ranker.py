from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from causalevo.attribution.dependency_graph import (
    RANKER_FEATURE_NAMES,
    ExecutionDependencyGraph,
)
from causalevo.core.schemas import PolicySnapshot
from causalevo.evaluation.budget import BudgetLedger


@dataclass
class RankedCandidate:
    step_id: str
    step_idx: int
    checkpoint_id: str
    role: str
    score: float
    propensity: float = 1.0
    is_exploration: bool = False
    features: dict[str, float] = field(default_factory=dict)
    rationale: str = ""


class CandidateRanker(Protocol):
    name: str
    policy_version: str

    def rank(self, graph: ExecutionDependencyGraph) -> list[RankedCandidate]: ...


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


class LinearPolicyRanker:
    """Scores intervenable nodes using a frozen PolicySnapshot (Round 0 heuristic OR W4 evolved)."""

    def __init__(
        self,
        policy: PolicySnapshot | None = None,
        *,
        name: str | None = None,
    ) -> None:
        self.policy = policy or DEFAULT_HEURISTIC_POLICY
        self.policy_version = self.policy.policy_version
        self.name = name or (
            "R4_dependency_graph_heuristic"
            if self.policy.policy_type == "heuristic"
            else f"R5_evolved_{self.policy.policy_version}"
        )

    def _score(self, feat: dict[str, float]) -> float:
        total = self.policy.intercept
        for fname, w in zip(self.policy.feature_names, self.policy.weights):
            total += w * feat.get(fname, 0.0)
        return round(total, 6)

    def rank(self, graph: ExecutionDependencyGraph) -> list[RankedCandidate]:
        feat_map = graph.extract_features()
        ranked: list[RankedCandidate] = []
        for node in graph.intervenable_nodes():
            feats = feat_map.get(node.step_id, {})
            sc = self._score(feats)
            ranked.append(
                RankedCandidate(
                    step_id=node.step_id,
                    step_idx=node.step_idx,
                    checkpoint_id=str(node.checkpoint_id),
                    role=node.role,
                    score=sc,
                    propensity=1.0,
                    is_exploration=False,
                    features=feats,
                    rationale=f"policy={self.policy_version} score={sc:.3f}",
                )
            )
        # Stable tie-breaker: higher score first, then later step_idx (cheaper replay)
        ranked.sort(key=lambda c: (c.score, c.step_idx), reverse=True)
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
                features=feat_map.get(n.step_id, {}),
                rationale="reverse chronological (last-step retry)",
            )
            for n in nodes
        ]


class RandomRanker:
    """R2 baseline: deterministic seeded uniform permutation over intervenable candidates."""

    name = "R2_random"
    policy_version = "baseline_random"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def rank(self, graph: ExecutionDependencyGraph) -> list[RankedCandidate]:
        feat_map = graph.extract_features()
        nodes = list(graph.intervenable_nodes())
        rng = random.Random(f"{self.seed}:{graph.run_id}:{graph.branch_id}")
        rng.shuffle(nodes)
        n = max(1, len(nodes))
        return [
            RankedCandidate(
                step_id=node.step_id,
                step_idx=node.step_idx,
                checkpoint_id=str(node.checkpoint_id),
                role=node.role,
                score=round(float(n - pos) / n, 6),
                propensity=round(1.0 / n, 6),
                features=feat_map.get(node.step_id, {}),
                rationale=f"seeded random (seed={self.seed})",
            )
            for pos, node in enumerate(nodes)
        ]


@dataclass
class JudgeCallOutput:
    ranked_step_ids: list[str]
    input_tokens: int = 0
    output_tokens: int = 0
    reported_cost_usd: float | None = None
    model_name: str = ""
    rationale: str = ""


class LLMJudgeRanker:
    """R3 baseline: flat-log LLM Judge whose own inference cost is billed to BudgetLedger."""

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

    def rank(self, graph: ExecutionDependencyGraph) -> list[RankedCandidate]:
        intervenable = graph.intervenable_nodes()
        if not intervenable:
            return []
        feat_map = graph.extract_features()
        by_id = {n.step_id: n for n in intervenable}
        candidate_ids = [n.step_id for n in intervenable]

        t0 = time.perf_counter()
        out = self.judge_fn(self._serialize_flat_trace(graph), candidate_ids)
        wall_s = time.perf_counter() - t0

        if self.budget is not None:
            self.budget.record(
                run_id=graph.run_id,
                step_idx=-1,
                role="llm_judge",
                phase="ranking",
                model_name=out.model_name,
                input_tokens=out.input_tokens,
                output_tokens=out.output_tokens,
                reported_cost_usd=out.reported_cost_usd,
                wall_clock_seconds=wall_s,
                enforce_limit=False,
            )

        ordered: list[str] = []
        seen: set[str] = set()
        for sid in out.ranked_step_ids:
            if sid in by_id and sid not in seen:
                ordered.append(sid)
                seen.add(sid)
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
                score=round((total - idx) / float(total), 6),
                propensity=1.0,
                features=feat_map.get(sid, {}),
                rationale=out.rationale or "flat-log LLM judge ranking",
            )
            for idx, sid in enumerate(ordered)
        ]


class EpsilonExplorationSelector:
    """Anti-selection-bias candidate selector for W4 training data collection.

    With probability (1 - epsilon), picks the greedy top candidate; with probability epsilon,
    samples uniformly over all candidates and logs exact selection propensity.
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
        rng = random.Random(f"{self.seed}:{run_key}")
        remaining = list(ranked)
        selected: list[RankedCandidate] = []

        for _ in range(min(k, len(remaining))):
            n = len(remaining)
            explore = rng.random() < self.epsilon
            if explore:
                pick_idx = rng.randrange(n)
                picked = remaining.pop(pick_idx)
                is_greedy_slot = pick_idx == 0
                prop = (1.0 - self.epsilon) + (self.epsilon / n) if is_greedy_slot else (self.epsilon / n)
                selected.append(
                    RankedCandidate(
                        step_id=picked.step_id,
                        step_idx=picked.step_idx,
                        checkpoint_id=picked.checkpoint_id,
                        role=picked.role,
                        score=picked.score,
                        propensity=round(prop, 6),
                        is_exploration=(not is_greedy_slot),
                        features=dict(picked.features),
                        rationale=f"{picked.rationale} [explore={not is_greedy_slot}]",
                    )
                )
            else:
                picked = remaining.pop(0)
                prop = (1.0 - self.epsilon) + (self.epsilon / n)
                selected.append(
                    RankedCandidate(
                        step_id=picked.step_id,
                        step_idx=picked.step_idx,
                        checkpoint_id=picked.checkpoint_id,
                        role=picked.role,
                        score=picked.score,
                        propensity=round(prop, 6),
                        is_exploration=False,
                        features=dict(picked.features),
                        rationale=picked.rationale,
                    )
                )
        return selected
