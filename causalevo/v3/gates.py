from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Literal

from causalevo.core.schemas import utc_now_iso
from causalevo.v3.proposer import CandidateSkillProposal
from causalevo.v3.skill_dsl import (
    RegisteredSkill,
    SkillProgram,
    SkillRegistry,
    skill_level,
    validate_skill_g0,
)


GateMode = Literal["strict_solve_only", "pareto_dual_objective"]
GateStatus = Literal[
    "PROMOTED_SOLVE",
    "PROMOTED_PARETO_EFFICIENCY",
    "PROVISIONAL_PROXY_ONLY",
    "REJECTED",
]


@dataclass(frozen=True)
class GateConfig:
    """Explicit, pre-registerable G1-G3 promotion policy with hard anti-cheat invariants."""

    mode: GateMode = "pareto_dual_objective"

    # Primary branch: solve-rate improvement
    g1_min_solve_wins: int = 1
    g2_min_solve_wins: int = 1
    max_cost_ratio_on_win: float = 1.15

    # Secondary branch (ONLY active when mode == 'pareto_dual_objective'):
    # Non-inferior solve rate + verified cost/token savings STRICTLY on both-solved triggered subset
    g1_min_triggered_for_efficiency: int = 2
    g2_min_triggered_for_efficiency: int = 2
    g1_min_both_solved_for_efficiency: int = 1
    g2_min_both_solved_for_efficiency: int = 2
    max_solved_cost_ratio: float = 0.80
    max_solved_token_ratio: float = 0.85

    # Hard anti-cheat invariants (NEVER violated in any mode)
    allow_solve_losses: int = 0
    allow_diff_harms: int = 0
    allow_repro_harms: int = 0
    allow_budget_violations: int = 0
    allow_invalid_actions: int = 0
    max_registry_size: int = 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairedReplayRecord:
    task_id: str
    split: Literal["train", "dev", "test"]
    fired: bool
    static_resolved: bool
    skill_resolved: bool
    static_diff_nonempty: bool
    skill_diff_nonempty: bool
    static_repro_passed: bool | None
    skill_repro_passed: bool | None
    static_cost_usd: float
    skill_cost_usd: float
    static_tokens: int
    skill_tokens: int
    fired_skill_id: str | None = None
    budget_violation: bool = False
    invalid_action: bool = False

    @classmethod
    def from_outcome_dicts(
        cls,
        *,
        task_id: str,
        split: Literal["train", "dev", "test"],
        static: dict[str, Any],
        skill: dict[str, Any],
    ) -> "PairedReplayRecord":
        return cls(
            task_id=task_id,
            split=split,
            fired=bool(skill.get("fired_skill_id")),
            static_resolved=bool(static.get("hidden_passed", False)),
            skill_resolved=bool(skill.get("hidden_passed", False)),
            static_diff_nonempty=bool(static.get("diff_nonempty", False)),
            skill_diff_nonempty=bool(skill.get("diff_nonempty", False)),
            static_repro_passed=static.get("repro_passed"),
            skill_repro_passed=skill.get("repro_passed"),
            static_cost_usd=float(static.get("cost_usd", 0.0) or 0.0),
            skill_cost_usd=float(skill.get("cost_usd", 0.0) or 0.0),
            static_tokens=int(static.get("tokens", 0) or 0),
            skill_tokens=int(skill.get("tokens", 0) or 0),
            fired_skill_id=skill.get("fired_skill_id"),
            budget_violation=bool(skill.get("budget_violation", False)),
            invalid_action=bool(skill.get("invalid_action", False)),
        )


def exact_mcnemar_p_value(wins: int, losses: int) -> float:
    """Exact two-sided binomial McNemar p-value over discordant paired outcomes (wins=c, losses=b)."""
    n = int(wins) + int(losses)
    if n <= 0:
        return 1.0
    k = min(int(wins), int(losses))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return round(min(1.0, 2.0 * tail), 6)


@dataclass(frozen=True)
class GateMetrics:
    n_pairs: int
    n_triggered: int
    activation_rate: float
    both_solved: int  # a
    solve_losses: int  # b (Static=1, Skill=0)
    solve_wins: int  # c (Static=0, Skill=1)
    both_failed: int  # d
    net_solve_wins: int
    both_solved_triggered: int
    diff_harms: int
    repro_wins: int
    repro_harms: int
    budget_violations: int
    invalid_actions: int
    triggered_cost_ratio: float | None
    solved_cost_ratio: float | None
    solved_token_ratio: float | None
    overall_static_sr: float
    overall_skill_sr: float
    overall_delta_sr: float
    triggered_delta_sr: float
    untriggered_delta_sr: float
    exact_mcnemar_p: float
    total_static_cost_usd: float
    total_skill_cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_gate_metrics(pairs: Iterable[PairedReplayRecord]) -> GateMetrics:
    items = list(pairs)
    n = len(items)
    if n == 0:
        return GateMetrics(
            n_pairs=0,
            n_triggered=0,
            activation_rate=0.0,
            both_solved=0,
            solve_losses=0,
            solve_wins=0,
            both_failed=0,
            net_solve_wins=0,
            both_solved_triggered=0,
            diff_harms=0,
            repro_wins=0,
            repro_harms=0,
            budget_violations=0,
            invalid_actions=0,
            triggered_cost_ratio=None,
            solved_cost_ratio=None,
            solved_token_ratio=None,
            overall_static_sr=0.0,
            overall_skill_sr=0.0,
            overall_delta_sr=0.0,
            triggered_delta_sr=0.0,
            untriggered_delta_sr=0.0,
            exact_mcnemar_p=1.0,
            total_static_cost_usd=0.0,
            total_skill_cost_usd=0.0,
        )

    triggered = [p for p in items if p.fired]
    untriggered = [p for p in items if not p.fired]

    a = sum(1 for p in items if p.static_resolved and p.skill_resolved)
    b = sum(1 for p in items if p.static_resolved and (not p.skill_resolved))
    c = sum(1 for p in items if (not p.static_resolved) and p.skill_resolved)
    d = sum(1 for p in items if (not p.static_resolved) and (not p.skill_resolved))

    bs_trig = [p for p in triggered if p.static_resolved and p.skill_resolved]
    diff_harms = sum(1 for p in triggered if p.static_diff_nonempty and (not p.skill_diff_nonempty))
    repro_wins = sum(1 for p in triggered if p.static_repro_passed is False and p.skill_repro_passed is True)
    repro_harms = sum(1 for p in triggered if p.static_repro_passed is True and p.skill_repro_passed is False)
    budget_viols = sum(1 for p in items if p.budget_violation)
    invalid_acts = sum(1 for p in items if p.invalid_action)

    trig_s_cost = sum(p.static_cost_usd for p in triggered)
    trig_k_cost = sum(p.skill_cost_usd for p in triggered)
    trig_cost_ratio = round(trig_k_cost / trig_s_cost, 4) if trig_s_cost > 0 else None

    bs_s_cost = sum(p.static_cost_usd for p in bs_trig)
    bs_k_cost = sum(p.skill_cost_usd for p in bs_trig)
    solved_cost_ratio = round(bs_k_cost / bs_s_cost, 4) if (bs_trig and bs_s_cost > 0) else None

    bs_s_tok = sum(p.static_tokens for p in bs_trig)
    bs_k_tok = sum(p.skill_tokens for p in bs_trig)
    solved_token_ratio = round(bs_k_tok / float(bs_s_tok), 4) if (bs_trig and bs_s_tok > 0) else None

    static_sr = (a + b) / float(n)
    skill_sr = (a + c) / float(n)

    def _delta(sub: list[PairedReplayRecord]) -> float:
        if not sub:
            return 0.0
        return round(
            (sum(1 for p in sub if p.skill_resolved) - sum(1 for p in sub if p.static_resolved)) / float(len(sub)),
            4,
        )

    return GateMetrics(
        n_pairs=n,
        n_triggered=len(triggered),
        activation_rate=round(len(triggered) / float(n), 4),
        both_solved=a,
        solve_losses=b,
        solve_wins=c,
        both_failed=d,
        net_solve_wins=c - b,
        both_solved_triggered=len(bs_trig),
        diff_harms=diff_harms,
        repro_wins=repro_wins,
        repro_harms=repro_harms,
        budget_violations=budget_viols,
        invalid_actions=invalid_acts,
        triggered_cost_ratio=trig_cost_ratio,
        solved_cost_ratio=solved_cost_ratio,
        solved_token_ratio=solved_token_ratio,
        overall_static_sr=round(static_sr, 4),
        overall_skill_sr=round(skill_sr, 4),
        overall_delta_sr=round(skill_sr - static_sr, 4),
        triggered_delta_sr=_delta(triggered),
        untriggered_delta_sr=_delta(untriggered),
        exact_mcnemar_p=exact_mcnemar_p_value(c, b),
        total_static_cost_usd=round(sum(p.static_cost_usd for p in items), 6),
        total_skill_cost_usd=round(sum(p.skill_cost_usd for p in items), 6),
    )


@dataclass(frozen=True)
class GateDecision:
    stage: Literal["G1_TRAIN", "G2_DEV", "G3_SAFETY"]
    passed: bool
    status: GateStatus
    reasons: tuple[str, ...]
    metrics: GateMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "passed": self.passed,
            "status": self.status,
            "reasons": list(self.reasons),
            "metrics": self.metrics.to_dict(),
        }


def _evaluate_paired_gate(
    *,
    stage: Literal["G1_TRAIN", "G2_DEV"],
    pairs: list[PairedReplayRecord],
    config: GateConfig,
) -> GateDecision:
    m = compute_gate_metrics(pairs)
    hard_fails: list[str] = []

    if m.n_triggered == 0:
        hard_fails.append("never_triggered_on_evaluated_tasks")
    if m.solve_losses > config.allow_solve_losses:
        hard_fails.append(f"solve_regression:losses={m.solve_losses}")
    if m.diff_harms > config.allow_diff_harms:
        hard_fails.append(f"anti_cheat_diff_harm:diff_harms={m.diff_harms}")
    if m.repro_harms > config.allow_repro_harms:
        hard_fails.append(f"repro_regression:repro_harms={m.repro_harms}")
    if m.budget_violations > config.allow_budget_violations:
        hard_fails.append(f"budget_violation:count={m.budget_violations}")
    if m.invalid_actions > config.allow_invalid_actions:
        hard_fails.append(f"invalid_action:count={m.invalid_actions}")

    if hard_fails:
        return GateDecision(stage=stage, passed=False, status="REJECTED", reasons=tuple(hard_fails), metrics=m)

    min_wins = config.g1_min_solve_wins if stage == "G1_TRAIN" else config.g2_min_solve_wins
    min_trig_eff = (
        config.g1_min_triggered_for_efficiency if stage == "G1_TRAIN" else config.g2_min_triggered_for_efficiency
    )
    min_bs_eff = (
        config.g1_min_both_solved_for_efficiency if stage == "G1_TRAIN" else config.g2_min_both_solved_for_efficiency
    )

    # Branch 1: Strict Solve-Rate Promotion
    cost_ok_on_win = m.triggered_cost_ratio is None or m.triggered_cost_ratio <= config.max_cost_ratio_on_win
    if m.net_solve_wins >= min_wins and cost_ok_on_win:
        return GateDecision(
            stage=stage,
            passed=True,
            status="PROMOTED_SOLVE",
            reasons=(
                f"solve_win:net_wins={m.net_solve_wins}",
                f"triggered_cost_ratio={m.triggered_cost_ratio}",
            ),
            metrics=m,
        )

    # Branch 2: Anti-Cheat Pareto Efficiency Promotion (STRICTLY on both_solved & triggered subset!)
    if config.mode == "pareto_dual_objective":
        eff_ok = (
            m.n_triggered >= min_trig_eff
            and m.both_solved_triggered >= min_bs_eff
            and m.solved_cost_ratio is not None
            and m.solved_cost_ratio <= config.max_solved_cost_ratio
            and m.solved_token_ratio is not None
            and m.solved_token_ratio <= config.max_solved_token_ratio
        )
        if eff_ok:
            return GateDecision(
                stage=stage,
                passed=True,
                status="PROMOTED_PARETO_EFFICIENCY",
                reasons=(
                    f"pareto_efficiency:solved_cost_ratio={m.solved_cost_ratio}<={config.max_solved_cost_ratio}",
                    f"solved_token_ratio={m.solved_token_ratio}<={config.max_solved_token_ratio}",
                    f"both_solved_triggered={m.both_solved_triggered}",
                ),
                metrics=m,
            )

    # Proxy-only improvement (e.g. repro flipped False->True without hidden solve or Pareto efficiency)
    if m.repro_wins >= 1:
        return GateDecision(
            stage=stage,
            passed=False,
            status="PROVISIONAL_PROXY_ONLY",
            reasons=(f"proxy_repro_win_only:repro_wins={m.repro_wins}", "no_hidden_win_or_verified_pareto_gain"),
            metrics=m,
        )

    return GateDecision(
        stage=stage,
        passed=False,
        status="REJECTED",
        reasons=("insufficient_solve_or_pareto_efficiency_gain",),
        metrics=m,
    )


def evaluate_g1_train(
    train_pairs: Iterable[PairedReplayRecord],
    config: GateConfig | None = None,
) -> GateDecision:
    """G1: Train paired counterfactual replay gate."""
    cfg = config or GateConfig()
    return _evaluate_paired_gate(stage="G1_TRAIN", pairs=list(train_pairs), config=cfg)


def evaluate_g2_dev(
    dev_pairs: Iterable[PairedReplayRecord],
    *,
    train_task_ids: set[str],
    config: GateConfig | None = None,
) -> GateDecision:
    """G2: Independent Dev transfer gate (strictly asserts Train/Dev task_id disjointness!)."""
    cfg = config or GateConfig()
    items = list(dev_pairs)
    overlap = {p.task_id for p in items} & set(train_task_ids)
    if overlap:
        raise ValueError(f"Split leakage in G2 Dev gate: tasks overlap with Train: {sorted(overlap)}")
    return _evaluate_paired_gate(stage="G2_DEV", pairs=items, config=cfg)


@dataclass(frozen=True)
class CandidateGateBundle:
    proposal: CandidateSkillProposal
    g1: GateDecision
    g2: GateDecision | None = None


@dataclass(frozen=True)
class FrozenRegistryManifest:
    registry_version: str
    dsl_version: int
    registry_hash: str
    skill_hashes: list[str]
    parent_hashes: list[str | None]
    train_task_ids: list[str]
    dev_task_ids: list[str]
    proposer_model: str
    shared_config_hash: str
    gate_config: dict[str, Any]
    frozen_at: str
    skills: list[dict[str, Any]]
    audit_decisions: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_g3_and_freeze_registry(
    bundles: Iterable[CandidateGateBundle],
    *,
    registry_version: str,
    train_task_ids: Iterable[str],
    dev_task_ids: Iterable[str],
    proposer_model: str,
    shared_config_hash: str,
    config: GateConfig | None = None,
) -> tuple[SkillRegistry, FrozenRegistryManifest]:
    """G3: Final safety/cost check, deterministic ranking, bounded top-K freeze (0..max_registry_size)."""
    cfg = config or GateConfig()
    survivors: list[tuple[tuple[int, float, int, str], CandidateGateBundle]] = []
    audit_rows: list[dict[str, Any]] = []

    for b in bundles:
        g1_ok = b.g1.passed
        g2_ok = b.g2 is not None and b.g2.passed
        # Combine safety counters across Train + Dev
        total_viols = b.g1.metrics.budget_violations + (b.g2.metrics.budget_violations if b.g2 else 0)
        total_invalid = b.g1.metrics.invalid_actions + (b.g2.metrics.invalid_actions if b.g2 else 0)
        total_losses = b.g1.metrics.solve_losses + (b.g2.metrics.solve_losses if b.g2 else 0)
        total_diff_harms = b.g1.metrics.diff_harms + (b.g2.metrics.diff_harms if b.g2 else 0)
        g3_safe = (
            total_viols <= cfg.allow_budget_violations
            and total_invalid <= cfg.allow_invalid_actions
            and total_losses <= cfg.allow_solve_losses
            and total_diff_harms <= cfg.allow_diff_harms
        )
        promoted = g1_ok and g2_ok and g3_safe

        audit_rows.append(
            {
                "candidate_id": b.proposal.candidate_id,
                "generation": b.proposal.generation,
                "level": b.proposal.level,
                "program_hash": b.proposal.program_hash,
                "parent_hash": b.proposal.parent_hash,
                "g1": b.g1.to_dict(),
                "g2": b.g2.to_dict() if b.g2 else None,
                "g3_safe": g3_safe,
                "promoted": promoted,
            }
        )
        if promoted and b.g2 is not None:
            dev_m = b.g2.metrics
            eff_score = -(dev_m.solved_cost_ratio if dev_m.solved_cost_ratio is not None else 1.0)
            rank_key = (dev_m.net_solve_wins, round(eff_score, 4), b.proposal.level, b.proposal.program_hash)
            survivors.append((rank_key, b))

    survivors.sort(key=lambda item: item[0], reverse=True)
    chosen = [b for _, b in survivors[: cfg.max_registry_size]]

    reg_skills: list[RegisteredSkill] = []
    serialized_skills: list[dict[str, Any]] = []
    for b in chosen:
        ev_sum = {
            "generation": b.proposal.generation,
            "g1_status": b.g1.status,
            "g2_status": b.g2.status if b.g2 else None,
            "dev_net_solve_wins": b.g2.metrics.net_solve_wins if b.g2 else 0,
            "dev_solved_cost_ratio": b.g2.metrics.solved_cost_ratio if b.g2 else None,
        }
        sk = b.proposal.to_registered_skill(evidence_summary=ev_sum)
        reg_skills.append(sk)
        serialized_skills.append(
            {
                "skill_id": sk.skill_id,
                "level": sk.level,
                "program_hash": sk.program_hash,
                "parent_hash": sk.parent_hash,
                "hypothesis": sk.hypothesis,
                "evidence_summary": sk.evidence_summary,
                "program": sk.program.model_dump(),
            }
        )

    registry = SkillRegistry(
        reg_skills,
        registry_version=registry_version,
        max_size=cfg.max_registry_size,
    )
    manifest = FrozenRegistryManifest(
        registry_version=registry_version,
        dsl_version=1,
        registry_hash=registry.registry_hash,
        skill_hashes=[s.program_hash for s in registry.skills],
        parent_hashes=[s.parent_hash for s in registry.skills],
        train_task_ids=sorted(set(train_task_ids)),
        dev_task_ids=sorted(set(dev_task_ids)),
        proposer_model=proposer_model,
        shared_config_hash=shared_config_hash,
        gate_config=cfg.to_dict(),
        frozen_at=utc_now_iso(),
        skills=serialized_skills,
        audit_decisions=audit_rows,
    )
    return registry, manifest


def save_frozen_registry(path: Path, manifest: FrozenRegistryManifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


def load_frozen_registry(path: Path) -> tuple[SkillRegistry, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    skills: list[RegisteredSkill] = []
    for item in data.get("skills") or []:
        g0 = validate_skill_g0(item["program"])
        if not g0.valid or g0.program is None or g0.level is None:
            raise ValueError(f"Frozen registry skill {item.get('skill_id')} failed G0 on load: {g0.errors}")
        lvl = skill_level(g0.program)
        skills.append(
            RegisteredSkill(
                skill_id=str(item["skill_id"]),
                program=g0.program,
                level=lvl,
                program_hash=g0.program_hash,
                parent_hash=item.get("parent_hash"),
                hypothesis=str(item.get("hypothesis", "")),
                evidence_summary=dict(item.get("evidence_summary") or {}),
            )
        )
    max_sz = int((data.get("gate_config") or {}).get("max_registry_size", 2))
    reg = SkillRegistry(skills, registry_version=str(data.get("registry_version", "loaded")), max_size=max_sz)
    return reg, data


def compute_paired_evaluation_summary(pairs: Iterable[PairedReplayRecord]) -> dict[str, Any]:
    """Compute publish-ready paired Test evaluation statistics including Activation Decomposition."""
    m = compute_gate_metrics(pairs)
    static_solved = m.both_solved + m.solve_losses
    skill_solved = m.both_solved + m.solve_wins
    cpr_static = round(m.total_static_cost_usd / static_solved, 6) if static_solved > 0 else None
    cpr_skill = round(m.total_skill_cost_usd / skill_solved, 6) if skill_solved > 0 else None
    p_a = m.activation_rate
    p_na = round(1.0 - p_a, 4)
    return {
        "n_tasks": m.n_pairs,
        "mcnemar_2x2": {
            "both_solved_a": m.both_solved,
            "evo_harm_b": m.solve_losses,
            "evo_win_c": m.solve_wins,
            "both_failed_d": m.both_failed,
        },
        "static_sr": m.overall_static_sr,
        "evo_sr": m.overall_skill_sr,
        "delta_evolution_sr": m.overall_delta_sr,
        "exact_mcnemar_p": m.exact_mcnemar_p,
        "activation_decomposition": {
            "P_A": p_a,
            "Delta_A": m.triggered_delta_sr,
            "P_not_A": p_na,
            "Delta_not_A": m.untriggered_delta_sr,
            "reconstructed_delta": round(p_a * m.triggered_delta_sr + p_na * m.untriggered_delta_sr, 4),
        },
        "efficiency": {
            "total_static_cost_usd": m.total_static_cost_usd,
            "total_evo_cost_usd": m.total_skill_cost_usd,
            "cost_per_resolved_static_usd": cpr_static,
            "cost_per_resolved_evo_usd": cpr_skill,
            "both_solved_triggered_count": m.both_solved_triggered,
            "solved_cost_ratio_triggered": m.solved_cost_ratio,
            "solved_token_ratio_triggered": m.solved_token_ratio,
        },
        "safety": {
            "diff_harms": m.diff_harms,
            "repro_wins": m.repro_wins,
            "repro_harms": m.repro_harms,
            "budget_violations": m.budget_violations,
            "invalid_actions": m.invalid_actions,
        },
    }


# =============================================================================
# Codex Round 2 Frozen Two-Layer Gate Engine (Decimal Guarded Cost + Dual Ledger
# + Policy-Independent Eligible + System Gate + Evolution Gate + Bootstrap CI)
# =============================================================================

D = Decimal


def to_decimal(val: Any) -> Decimal:
    if isinstance(val, Decimal):
        return val
    return D(str(val))


def guarded_cost(
    candidate_cost: Decimal,
    baseline_cost: Decimal,
    candidate_solved: bool,
) -> Decimal:
    """Conservative anti-cheat cost (Codex Round 2 Sec 3.2):
    Unsolved candidate tasks NEVER earn cost-saving credit, while cost increases are still penalized.
    """
    if candidate_solved:
        return candidate_cost
    return max(candidate_cost, baseline_cost)


def decimal_ratio(num: Decimal, den: Decimal) -> Decimal | None:
    if den <= 0:
        return None
    return num / den


def _le_dec(value: Decimal | None, threshold: Decimal | str) -> bool:
    return value is not None and value <= to_decimal(threshold)


class DualCostLedger:
    """Strict separation between Physical API Spend and Deployment-Equivalent Arm Cost.

    - Physical spend counts each shared Explorer prefix ONCE per task + each branch suffix.
    - Deployment-equivalent arm cost credits FULL `prefix + suffix` to every arm (NEVER suffix-only!).
    """

    def __init__(self) -> None:
        self._prefix_by_task: dict[str, Decimal] = {}
        self._physical_spend_usd: Decimal = D("0")
        self._arm_deployment_cost: dict[tuple[str, str], Decimal] = {}
        self._arm_suffix_cost: dict[tuple[str, str], Decimal] = {}
        self._proposer_spend_usd: Decimal = D("0")

    def record_shared_prefix(self, task_id: str, prefix_cost_usd: Decimal | float | str) -> None:
        c = to_decimal(prefix_cost_usd)
        if task_id in self._prefix_by_task:
            # Idempotent: NEVER double-count shared prefix in physical API spend!
            return
        self._prefix_by_task[task_id] = c
        self._physical_spend_usd += c

    def record_shared_branch(self, task_id: str, arm: str, suffix_cost_usd: Decimal | float | str) -> Decimal:
        if task_id not in self._prefix_by_task:
            raise KeyError(f"Shared prefix must be recorded before branch for task_id={task_id!r}")
        sc = to_decimal(suffix_cost_usd)
        self._physical_spend_usd += sc
        self._arm_suffix_cost[(task_id, arm)] = sc
        deploy = self._prefix_by_task[task_id] + sc
        self._arm_deployment_cost[(task_id, arm)] = deploy
        return deploy

    def record_independent_arm(self, task_id: str, arm: str, full_cost_usd: Decimal | float | str) -> Decimal:
        fc = to_decimal(full_cost_usd)
        self._physical_spend_usd += fc
        self._arm_deployment_cost[(task_id, arm)] = fc
        return fc

    def record_proposer_spend(self, cost_usd: Decimal | float | str) -> None:
        c = to_decimal(cost_usd)
        self._proposer_spend_usd += c
        self._physical_spend_usd += c

    @property
    def physical_spend_usd(self) -> Decimal:
        return self._physical_spend_usd

    @property
    def proposer_spend_usd(self) -> Decimal:
        return self._proposer_spend_usd

    def deployment_cost(self, task_id: str, arm: str) -> Decimal:
        return self._arm_deployment_cost[(task_id, arm)]

    def prefix_cost(self, task_id: str) -> Decimal:
        return self._prefix_by_task.get(task_id, D("0"))

    def summary(self) -> dict[str, Any]:
        arms: dict[str, Decimal] = {}
        for (_, arm), c in self._arm_deployment_cost.items():
            arms[arm] = arms.get(arm, D("0")) + c
        return {
            "physical_spend_usd": float(self._physical_spend_usd),
            "proposer_spend_usd": float(self._proposer_spend_usd),
            "shared_prefix_tasks": len(self._prefix_by_task),
            "deployment_cost_by_arm_usd": {k: float(v) for k, v in sorted(arms.items())},
        }


class BudgetCompartmentGuard:
    """Pre-request compartment reservation enforcing `$1.50` hard cap and `$0.864` Unseen protection."""

    def __init__(
        self,
        *,
        hard_cap_usd: Decimal | str = D("1.500"),
        unseen_protected_usd: Decimal | str = D("0.864"),
        proposer_cap_usd: Decimal | str = D("0.040"),
    ) -> None:
        self.hard_cap_usd = to_decimal(hard_cap_usd)
        self.unseen_protected_usd = to_decimal(unseen_protected_usd)
        self.proposer_cap_usd = to_decimal(proposer_cap_usd)
        self.spent_by_stage: dict[str, Decimal] = {"dev_train": D("0"), "proposer": D("0"), "unseen": D("0")}
        self.reserved_usd: Decimal = D("0")

    @property
    def total_spent_usd(self) -> Decimal:
        return sum(self.spent_by_stage.values(), D("0"))

    def can_reserve(self, stage: Literal["dev_train", "proposer", "unseen"], max_request_cost_usd: Decimal | str) -> bool:
        req = to_decimal(max_request_cost_usd)
        if req < 0:
            return False
        if self.total_spent_usd + self.reserved_usd + req > self.hard_cap_usd:
            return False
        if stage == "proposer":
            if self.spent_by_stage["proposer"] + req > self.proposer_cap_usd:
                return False
        if stage in {"dev_train", "proposer"}:
            # Development stages MUST NEVER eat into the protected Unseen compartment!
            dev_cap = self.hard_cap_usd - self.unseen_protected_usd
            if self.spent_by_stage["dev_train"] + self.spent_by_stage["proposer"] + self.reserved_usd + req > dev_cap:
                return False
        return True

    def reserve(self, stage: Literal["dev_train", "proposer", "unseen"], max_request_cost_usd: Decimal | str) -> Decimal:
        req = to_decimal(max_request_cost_usd)
        if not self.can_reserve(stage, req):
            raise RuntimeError(
                f"BudgetCompartmentGuard denied reservation: stage={stage} req=${req} "
                f"spent=${self.total_spent_usd} reserved=${self.reserved_usd} cap=${self.hard_cap_usd}"
            )
        self.reserved_usd += req
        return req

    def settle(
        self,
        stage: Literal["dev_train", "proposer", "unseen"],
        reserved_amount: Decimal | str,
        actual_cost_usd: Decimal | str,
    ) -> None:
        self.reserved_usd = max(D("0"), self.reserved_usd - to_decimal(reserved_amount))
        self.spent_by_stage[stage] = self.spent_by_stage.get(stage, D("0")) + to_decimal(actual_cost_usd)


@dataclass(frozen=True)
class ArmEvaluationRecord:
    """Single-arm evaluation outcome using deployment-equivalent full Decimal cost."""

    task_id: str
    arm: str
    solved: bool
    valid_nonempty_diff: bool
    valid_completion: bool
    cost_usd: Decimal
    tokens: int
    eligible: bool = False  # Policy-independent domain eligibility (NEVER set from `fired`!)
    fired: bool = False
    applied: bool = False
    fallback_used: bool = False
    protocol_violation: bool = False


@dataclass(frozen=True)
class R2StageGateConfig:
    stage: Literal["G1", "G2", "G3"]
    min_pairs: int
    min_eligible: int
    min_eligible_common_solved: int
    min_common_solved: int
    require_eligible: bool
    require_itt: bool
    max_guarded_eligible: Decimal
    max_success_eligible: Decimal
    max_guarded_itt: Decimal | None
    max_success_itt: Decimal | None
    min_wins: int
    max_solve_raw_ratio: Decimal


@dataclass(frozen=True)
class R2EvolutionGateConfig:
    min_wins: int = 1
    max_solve_raw_ratio: Decimal = D("1.15")
    min_common_solved: int = 3
    max_guarded_itt: Decimal = D("0.95")
    min_recovered_parent_diff_harms: int = 1
    max_safety_guarded_itt: Decimal = D("1.05")


G1_FROZEN_R2 = R2StageGateConfig(
    stage="G1",
    min_pairs=3,
    min_eligible=3,
    min_eligible_common_solved=1,
    min_common_solved=1,
    require_eligible=True,
    require_itt=False,
    max_guarded_eligible=D("0.90"),
    max_success_eligible=D("0.90"),
    max_guarded_itt=None,
    max_success_itt=None,
    min_wins=1,
    max_solve_raw_ratio=D("1.25"),
)

G2_FROZEN_R2 = R2StageGateConfig(
    stage="G2",
    min_pairs=8,
    min_eligible=3,
    min_eligible_common_solved=2,
    min_common_solved=3,
    require_eligible=True,
    require_itt=True,
    max_guarded_eligible=D("0.80"),
    max_success_eligible=D("0.85"),
    max_guarded_itt=D("0.92"),
    max_success_itt=D("0.95"),
    min_wins=1,
    max_solve_raw_ratio=D("1.15"),
)

G3_FROZEN_R2 = R2StageGateConfig(
    stage="G3",
    min_pairs=16,
    min_eligible=4,
    min_eligible_common_solved=2,
    min_common_solved=5,
    require_eligible=False,  # Independent end-to-end Unseen uses ITT as primary gate
    require_itt=True,
    max_guarded_eligible=D("0.80"),
    max_success_eligible=D("0.85"),
    max_guarded_itt=D("0.92"),
    max_success_itt=D("0.95"),
    min_wins=2,
    max_solve_raw_ratio=D("1.15"),
)

EVOLUTION_GATE_FROZEN_R2 = R2EvolutionGateConfig()


@dataclass(frozen=True)
class R2PairMetrics:
    paired_n: int
    eligible_n: int
    eligible_common_solved: int
    common_solved: int
    wins: int
    losses: int
    diff_harm: int
    invalid_harm: int
    protocol_violations: int
    recovered_parent_diff_harms: int
    eligibility_valid: bool
    raw_cost_ratio_itt: Decimal | None
    guarded_cost_ratio_itt: Decimal | None
    success_cost_ratio_itt: Decimal | None
    guarded_cost_ratio_eligible: Decimal | None
    success_cost_ratio_eligible: Decimal | None
    success_token_ratio_eligible: Decimal | None  # REPORT_ONLY per Codex Round 2
    exact_mcnemar_p: float
    total_baseline_cost_usd: Decimal
    total_candidate_cost_usd: Decimal
    total_guarded_candidate_cost_usd: Decimal
    fired_n: int
    applied_n: int
    fallback_used_n: int

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "paired_n": self.paired_n,
            "eligible_n": self.eligible_n,
            "eligible_common_solved": self.eligible_common_solved,
            "common_solved": self.common_solved,
            "wins": self.wins,
            "losses": self.losses,
            "diff_harm": self.diff_harm,
            "invalid_harm": self.invalid_harm,
            "protocol_violations": self.protocol_violations,
            "recovered_parent_diff_harms": self.recovered_parent_diff_harms,
            "eligibility_valid": self.eligibility_valid,
            "raw_cost_ratio_itt": float(self.raw_cost_ratio_itt) if self.raw_cost_ratio_itt is not None else None,
            "guarded_cost_ratio_itt": float(self.guarded_cost_ratio_itt) if self.guarded_cost_ratio_itt is not None else None,
            "success_cost_ratio_itt": float(self.success_cost_ratio_itt) if self.success_cost_ratio_itt is not None else None,
            "guarded_cost_ratio_eligible": float(self.guarded_cost_ratio_eligible) if self.guarded_cost_ratio_eligible is not None else None,
            "success_cost_ratio_eligible": float(self.success_cost_ratio_eligible) if self.success_cost_ratio_eligible is not None else None,
            "success_token_ratio_eligible": float(self.success_token_ratio_eligible) if self.success_token_ratio_eligible is not None else None,
            "exact_mcnemar_p": self.exact_mcnemar_p,
            "total_baseline_cost_usd": float(self.total_baseline_cost_usd),
            "total_candidate_cost_usd": float(self.total_candidate_cost_usd),
            "total_guarded_candidate_cost_usd": float(self.total_guarded_candidate_cost_usd),
            "fired_n": self.fired_n,
            "applied_n": self.applied_n,
            "fallback_used_n": self.fallback_used_n,
        }


def compute_r2_pair_metrics(
    baseline_arms: Iterable[ArmEvaluationRecord],
    candidate_arms: Iterable[ArmEvaluationRecord],
    *,
    shared_eligible_by_task: dict[str, bool] | None = None,
    eligibility_valid: bool = True,
    static_diff_by_task: dict[str, bool] | None = None,
) -> R2PairMetrics:
    """Compute exact Decimal paired metrics with policy-independent Eligible & conservative guarded cost."""
    base_map = {a.task_id: a for a in baseline_arms}
    cand_map = {a.task_id: a for a in candidate_arms}
    common_ids = sorted(set(base_map.keys()) & set(cand_map.keys()))

    wins = losses = common_solved = diff_harm = invalid_harm = proto_viols = rec_parent_dh = 0
    elig_n = elig_cs = fired_n = applied_n = fb_n = 0

    tot_b = tot_c = tot_g = D("0")
    cs_b = cs_c = D("0")
    el_b = el_g = el_cs_b = el_cs_c = D("0")
    el_cs_btok = el_cs_ctok = 0

    for tid in common_ids:
        b = base_map[tid]
        c = cand_map[tid]
        bc = to_decimal(b.cost_usd)
        cc = to_decimal(c.cost_usd)
        gc = guarded_cost(cc, bc, c.solved)

        tot_b += bc
        tot_c += cc
        tot_g += gc

        if (not b.solved) and c.solved:
            wins += 1
        elif b.solved and (not c.solved):
            losses += 1
        elif b.solved and c.solved:
            common_solved += 1
            cs_b += bc
            cs_c += cc

        if b.valid_nonempty_diff and (not c.valid_nonempty_diff):
            diff_harm += 1
        if b.valid_completion and (not c.valid_completion):
            invalid_harm += 1
        if c.protocol_violation:
            proto_viols += 1
        if static_diff_by_task is not None:
            if static_diff_by_task.get(tid, False) and (not b.valid_nonempty_diff) and c.valid_nonempty_diff:
                rec_parent_dh += 1

        if c.fired:
            fired_n += 1
        if c.applied:
            applied_n += 1
        if c.fallback_used:
            fb_n += 1

        # Strictly policy-independent eligibility! Prefer explicit pre-intervention map, fallback to baseline's flag.
        is_elig = (
            bool(shared_eligible_by_task.get(tid, False))
            if shared_eligible_by_task is not None
            else bool(b.eligible)
        )
        if is_elig:
            elig_n += 1
            el_b += bc
            el_g += gc
            if b.solved and c.solved:
                elig_cs += 1
                el_cs_b += bc
                el_cs_c += cc
                el_cs_btok += int(b.tokens)
                el_cs_ctok += int(c.tokens)

    return R2PairMetrics(
        paired_n=len(common_ids),
        eligible_n=elig_n,
        eligible_common_solved=elig_cs,
        common_solved=common_solved,
        wins=wins,
        losses=losses,
        diff_harm=diff_harm,
        invalid_harm=invalid_harm,
        protocol_violations=proto_viols,
        recovered_parent_diff_harms=rec_parent_dh,
        eligibility_valid=bool(eligibility_valid),
        raw_cost_ratio_itt=decimal_ratio(tot_c, tot_b),
        guarded_cost_ratio_itt=decimal_ratio(tot_g, tot_b),
        success_cost_ratio_itt=decimal_ratio(cs_c, cs_b),
        guarded_cost_ratio_eligible=decimal_ratio(el_g, el_b),
        success_cost_ratio_eligible=decimal_ratio(el_cs_c, el_cs_b),
        success_token_ratio_eligible=decimal_ratio(D(el_cs_ctok), D(el_cs_btok)),
        exact_mcnemar_p=exact_mcnemar_p_value(wins, losses),
        total_baseline_cost_usd=tot_b,
        total_candidate_cost_usd=tot_c,
        total_guarded_candidate_cost_usd=tot_g,
        fired_n=fired_n,
        applied_n=applied_n,
        fallback_used_n=fb_n,
    )


def _r2_safety_pass(m: R2PairMetrics) -> bool:
    return (
        m.losses == 0
        and m.diff_harm == 0
        and m.invalid_harm == 0
        and m.protocol_violations == 0
    )


def evaluate_r2_system_gate(m: R2PairMetrics, cfg: R2StageGateConfig) -> str:
    """Codex Round 2 System Gate (exact decision codes)."""
    if m.paired_n < cfg.min_pairs:
        return "INSUFFICIENT_PAIRS"
    if not _r2_safety_pass(m):
        return "REJECT_SAFETY"
    if m.wins >= cfg.min_wins and _le_dec(m.raw_cost_ratio_itt, cfg.max_solve_raw_ratio):
        return "PASS_SOLVE"
    if m.common_solved < cfg.min_common_solved:
        return "INSUFFICIENT_SUCCESS_SUPPORT"
    if cfg.require_eligible:
        if not m.eligibility_valid:
            return "INVALID_ELIGIBILITY"
        elig_ok = (
            m.eligible_n >= cfg.min_eligible
            and m.eligible_common_solved >= cfg.min_eligible_common_solved
            and _le_dec(m.guarded_cost_ratio_eligible, cfg.max_guarded_eligible)
            and _le_dec(m.success_cost_ratio_eligible, cfg.max_success_eligible)
        )
        if not elig_ok:
            return "REJECT_ELIGIBLE_EFFICIENCY"
    if cfg.require_itt:
        assert cfg.max_guarded_itt is not None and cfg.max_success_itt is not None
        if not (
            _le_dec(m.guarded_cost_ratio_itt, cfg.max_guarded_itt)
            and _le_dec(m.success_cost_ratio_itt, cfg.max_success_itt)
        ):
            return "REJECT_ITT_EFFICIENCY"
    return "PASS_EFFICIENCY"


def evaluate_r2_evolution_gate(
    m_vs_parent: R2PairMetrics,
    cfg: R2EvolutionGateConfig = EVOLUTION_GATE_FROZEN_R2,
) -> str:
    """Codex Round 2 Evolution Gate (Gen-1 vs Gen-0 parent)."""
    if not _r2_safety_pass(m_vs_parent):
        return "REJECT_PARENT_REGRESSION"
    if m_vs_parent.wins >= cfg.min_wins and _le_dec(m_vs_parent.raw_cost_ratio_itt, cfg.max_solve_raw_ratio):
        return "PASS_PARENT_SOLVE"
    if m_vs_parent.common_solved >= cfg.min_common_solved and _le_dec(
        m_vs_parent.guarded_cost_ratio_itt, cfg.max_guarded_itt
    ):
        return "PASS_PARENT_EFFICIENCY"
    if m_vs_parent.recovered_parent_diff_harms >= cfg.min_recovered_parent_diff_harms and _le_dec(
        m_vs_parent.guarded_cost_ratio_itt, cfg.max_safety_guarded_itt
    ):
        return "PASS_PARENT_SAFETY"
    return "EVOLUTION_UNPROVEN"


@dataclass(frozen=True)
class R2TripletDecision:
    stage: str
    verdict: str
    promoted: bool
    system_verdict: str
    evolution_verdict: str
    complete_triplets: int
    expected_min_pairs: int
    metrics_vs_static: R2PairMetrics
    metrics_vs_parent: R2PairMetrics

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "verdict": self.verdict,
            "promoted": self.promoted,
            "system_verdict": self.system_verdict,
            "evolution_verdict": self.evolution_verdict,
            "complete_triplets": self.complete_triplets,
            "expected_min_pairs": self.expected_min_pairs,
            "metrics_vs_static": self.metrics_vs_static.to_json_dict(),
            "metrics_vs_parent": self.metrics_vs_parent.to_json_dict(),
        }


def evaluate_r2_triplet_promotion(
    static_arms: Iterable[ArmEvaluationRecord],
    gen0_arms: Iterable[ArmEvaluationRecord],
    gen1_arms: Iterable[ArmEvaluationRecord],
    *,
    stage_cfg: R2StageGateConfig,
    evo_cfg: R2EvolutionGateConfig = EVOLUTION_GATE_FROZEN_R2,
    shared_eligible_by_task: dict[str, bool] | None = None,
    eligibility_valid: bool = True,
) -> R2TripletDecision:
    """Evaluate complete Static / Gen-0 / Gen-1 triplet across System Gate AND Evolution Gate."""
    s_map = {a.task_id: a for a in static_arms}
    g0_map = {a.task_id: a for a in gen0_arms}
    g1_map = {a.task_id: a for a in gen1_arms}
    all_tids = set(s_map) | set(g0_map) | set(g1_map)
    complete_tids = sorted(set(s_map) & set(g0_map) & set(g1_map))

    s_comp = [s_map[t] for t in complete_tids]
    g0_comp = [g0_map[t] for t in complete_tids]
    g1_comp = [g1_map[t] for t in complete_tids]
    static_diffs = {t: s_map[t].valid_nonempty_diff for t in complete_tids}

    m_static = compute_r2_pair_metrics(
        s_comp, g1_comp, shared_eligible_by_task=shared_eligible_by_task, eligibility_valid=eligibility_valid
    )
    m_parent = compute_r2_pair_metrics(
        g0_comp,
        g1_comp,
        shared_eligible_by_task=shared_eligible_by_task,
        eligibility_valid=eligibility_valid,
        static_diff_by_task=static_diffs,
    )

    if len(complete_tids) < len(all_tids) or len(complete_tids) < stage_cfg.min_pairs:
        return R2TripletDecision(
            stage=stage_cfg.stage,
            verdict="INCOMPLETE_TRIPLET",
            promoted=False,
            system_verdict="INCOMPLETE_TRIPLET",
            evolution_verdict="INCOMPLETE_TRIPLET",
            complete_triplets=len(complete_tids),
            expected_min_pairs=stage_cfg.min_pairs,
            metrics_vs_static=m_static,
            metrics_vs_parent=m_parent,
        )

    sys_v = evaluate_r2_system_gate(m_static, stage_cfg)
    evo_v = evaluate_r2_evolution_gate(m_parent, evo_cfg)
    sys_ok = sys_v in {"PASS_SOLVE", "PASS_EFFICIENCY"}
    evo_ok = evo_v in {"PASS_PARENT_SOLVE", "PASS_PARENT_EFFICIENCY", "PASS_PARENT_SAFETY"}

    if sys_ok and evo_ok:
        final_v = "PROMOTED"
    elif sys_ok and (not evo_ok):
        final_v = "SYSTEM_EFFECTIVE_EVOLUTION_UNPROVEN"
    else:
        final_v = sys_v

    return R2TripletDecision(
        stage=stage_cfg.stage,
        verdict=final_v,
        promoted=(sys_ok and evo_ok),
        system_verdict=sys_v,
        evolution_verdict=evo_v,
        complete_triplets=len(complete_tids),
        expected_min_pairs=stage_cfg.min_pairs,
        metrics_vs_static=m_static,
        metrics_vs_parent=m_parent,
    )


def paired_bootstrap_cost_ratio_ci(
    candidate_costs: list[float],
    baseline_costs: list[float],
    *,
    n_replicates: int = 10_000,
    seed: int = 20261217,
    confidence: float = 0.95,
) -> dict[str, float | None]:
    """Paired cluster bootstrap CI for total cost ratio `sum(C_cand) / sum(C_base)`."""
    n = len(candidate_costs)
    if n == 0 or n != len(baseline_costs):
        return {"point": None, "ci_low": None, "ci_high": None}
    tot_b = sum(baseline_costs)
    if tot_b <= 0:
        return {"point": None, "ci_low": None, "ci_high": None}
    point = sum(candidate_costs) / tot_b

    rng = random.Random(seed)
    ratios: list[float] = []
    for _ in range(n_replicates):
        sc = 0.0
        sb = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            sc += candidate_costs[idx]
            sb += baseline_costs[idx]
        if sb > 0:
            ratios.append(sc / sb)
    if not ratios:
        return {"point": round(point, 4), "ci_low": None, "ci_high": None}
    ratios.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_i = max(0, min(len(ratios) - 1, int(alpha * len(ratios))))
    hi_i = max(0, min(len(ratios) - 1, int((1.0 - alpha) * len(ratios))))
    return {
        "point": round(point, 4),
        "ci_low": round(ratios[lo_i], 4),
        "ci_high": round(ratios[hi_i], 4),
    }


def compute_break_even_tasks(
    evolution_cost_usd: float,
    mean_static_cost_usd: float,
    mean_gen1_cost_usd: float,
) -> float | None:
    """Amortization horizon N_break_even = C_evolution / (C_Static - C_Gen1)."""
    saving = mean_static_cost_usd - mean_gen1_cost_usd
    if saving <= 1e-9:
        return None
    return round(evolution_cost_usd / saving, 1)
