from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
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
