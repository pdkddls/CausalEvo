from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from causalevo.core.schemas import BudgetLimits, EvidenceRef, FindingPacket, VerifyVerdict
from causalevo.evaluation.budget import BudgetLedger
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.context_manager import CompiledContext
from causalevo.runtime.role_runner import MCPToolCallResult, RoleStepDecision
from causalevo.tracing.artifacts import ContentAddressedArtifactStore
from causalevo.v3.evidence import attach_code_anchors_to_finding, compute_primary_anchor_quality
from causalevo.v3.gates import (
    EVOLUTION_GATE_FROZEN_R2,
    G1_FROZEN_R2,
    G2_FROZEN_R2,
    G3_FROZEN_R2,
    ArmEvaluationRecord,
    BudgetCompartmentGuard,
    DualCostLedger,
    compute_r2_pair_metrics,
    decimal_ratio,
    evaluate_r2_evolution_gate,
    evaluate_r2_system_gate,
    evaluate_r2_triplet_promotion,
    guarded_cost,
)
from causalevo.v3.primitives import ConstrainedReadProxyWrapper
from causalevo.v3.repair_loop import (
    V3RepairLoop,
    V3SharedConfig,
    build_frozen_gen0_seed_registry,
)
from causalevo.v3.skill_dsl import (
    ConstrainReadsAction,
    RegisteredSkill,
    SkillProgram,
    SkillRegistry,
    TaskSkillRuntimeState,
    validate_skill_g0,
)

D = Decimal


def _init_git(repo_dir: Path, files: dict[str, str]) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = repo_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=str(repo_dir), check=True)


class _DummyProxy:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def list_allowed_tools(self, role: str) -> list[dict[str, Any]]:
        return []

    def authorize_artifact(self, **kw: Any) -> None:
        pass

    def get_authorized_artifacts_map(self, **kw: Any) -> dict[str, list[str]]:
        return {}

    def load_authorized_artifacts_map(self, **kw: Any) -> None:
        pass

    def call_tool(self, *, tool_name: str, arguments: dict[str, Any], **kw: Any) -> MCPToolCallResult:
        self.calls.append(f"{tool_name}:{arguments.get('path', '')}")
        return MCPToolCallResult(
            tool_name=tool_name, allowed=True, succeeded=True, raw_output="ok", compact_output="ok"
        )


def test_prefix_fork_isolation_and_full_attribution(tmp_path: Path) -> None:
    """Covers `test_prefix_fork_isolation` and `test_prefix_cost_full_attribution`."""
    base_dir = tmp_path / "repo"
    _init_git(base_dir, {"pkg/calc.py": "def calc(x):\n    return x + 1\n"})

    class _ExpPol:
        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            if local_turn == 0:
                return RoleStepDecision(
                    thought="read", tool_name="read_file_lines",
                    tool_args={"path": "pkg/calc.py", "start_line": 1, "end_line": 2},
                    input_tokens=100, output_tokens=50, reported_cost_usd=0.006, model_name="mock",
                )
            return RoleStepDecision(
                thought="done", done=True,
                finding=FindingPacket(
                    suspected_files=["pkg/calc.py"],
                    root_cause_hypothesis="wrong op",
                    evidence=[EvidenceRef(path="pkg/calc.py", start_line=1, end_line=2, symbol="calc")],
                ),
                input_tokens=100, output_tokens=50, reported_cost_usd=0.0, model_name="mock",
            )

    def _make_patcher(new_text: str, cost: float):
        class _Pat:
            def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
                if local_turn == 0:
                    return RoleStepDecision(
                        thought="edit", tool_name="apply_file_edit",
                        tool_args={"path": "pkg/calc.py", "old_text": "return x + 1", "new_text": new_text},
                        input_tokens=100, output_tokens=50, reported_cost_usd=cost, model_name="mock",
                    )
                return RoleStepDecision(thought="done", done=True, patch_summary="ok", reported_cost_usd=0.0)
        return _Pat

    class _NoopVer:
        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            return RoleStepDecision(thought="stop", done=True, verdict=VerifyVerdict(decision="stop", tests_passed=False))

    d = tmp_path / "run"
    st = SQLiteStore(d / "r.db")
    ar = ContentAddressedArtifactStore(d / "a")
    ck = CheckpointManager(st, ar, d / "b")
    bd = BudgetLedger(st, limits=BudgetLimits(max_cost_usd=1.0, max_tokens=500_000))
    cfg = V3SharedConfig(explorer_turns=2, patcher_attempt1_turns=2, max_patch_attempts=1, enable_verifier_llm=False)

    loop = V3RepairLoop(store=st, artifacts=ar, checkpoints=ck, budget=bd, shared_config=cfg, registry=None)
    pre = loop.run_explorer_prefix(
        task_id="t_iso", repo="t/r", issue_prompt="calc(3)==6", base_repo_dir=base_dir, explorer_factory=_ExpPol
    )
    assert pre.prefix_cost_usd == D("0.006")
    assert pre.has_exact_symbol is True and pre.has_editable_span is True

    # Fork two independent branches from identical PreHandoffCheckpoint — zero worktree contamination!
    out_a = loop.run_task(
        task_id="t_iso", repo="t/r", issue_prompt="calc(3)==6", base_repo_dir=base_dir,
        explorer_factory=_ExpPol, patcher_factory=_make_patcher("return x * 2", 0.009),
        verifier_factory=_NoopVer, pre_handoff_checkpoint=pre,
        hidden_eval_fn=lambda p: "return x * 2" in (p / "pkg/calc.py").read_text(),
    )
    out_b = loop.run_task(
        task_id="t_iso", repo="t/r", issue_prompt="calc(3)==6", base_repo_dir=base_dir,
        explorer_factory=_ExpPol, patcher_factory=_make_patcher("return x * 3", 0.0054),
        verifier_factory=_NoopVer, pre_handoff_checkpoint=pre,
        hidden_eval_fn=lambda p: "return x * 3" in (p / "pkg/calc.py").read_text(),
    )
    # Branch A edit did NOT leak into Branch B worktree (both started from clean `return x + 1`!)
    assert out_a.resolved is True and out_b.resolved is True
    assert "return x * 2" in out_a.final_diff and "return x * 3" not in out_a.final_diff
    assert "return x * 3" in out_b.final_diff and "return x * 2" not in out_b.final_diff
    # Full deployment-equivalent cost attribution (`prefix + suffix`)
    assert out_a.prefix_cost_usd == 0.006 and out_a.suffix_cost_usd == 0.009 and out_a.cost_usd == 0.015
    assert out_b.prefix_cost_usd == 0.006 and out_b.suffix_cost_usd == 0.0054 and out_b.cost_usd == 0.0114


def test_physical_spend_no_double_count_and_fixed_decimal_ratios() -> None:
    """Covers `test_physical_spend_no_double_count` + Codex fixed-number Decimal regressions."""
    ledger = DualCostLedger()
    ledger.record_shared_prefix("t1", D("0.006"))
    ledger.record_shared_prefix("t1", D("0.006"))  # idempotent!
    dep_s = ledger.record_shared_branch("t1", "static", D("0.009"))
    dep_g0 = ledger.record_shared_branch("t1", "gen0", D("0.009"))
    dep_g1 = ledger.record_shared_branch("t1", "gen1", D("0.0054"))

    assert ledger.physical_spend_usd == D("0.0294")  # 0.006 + 0.009 + 0.009 + 0.0054 (NO double count!)
    assert dep_s == D("0.015")
    assert dep_g0 == D("0.015")
    assert dep_g1 == D("0.0114")
    # Codex Round 2 fixed-number regression: (0.006 + 0.0054) / (0.006 + 0.009) == Decimal("0.76")
    assert decimal_ratio(dep_g1, dep_s) == D("0.76")


def test_failed_branch_no_saving_credit() -> None:
    """Covers `test_failed_branch_no_saving_credit` + Codex fixed-number cheap-failure regression."""
    assert guarded_cost(D("0.003"), D("0.015"), candidate_solved=False) == D("0.015")
    assert guarded_cost(D("0.020"), D("0.015"), candidate_solved=False) == D("0.020")
    assert guarded_cost(D("0.008"), D("0.015"), candidate_solved=True) == D("0.008")

    # Even if candidate cuts cost by 80% on unsolved tasks, guarded ratio stays 1.00 -> REJECT!
    base = [
        ArmEvaluationRecord("t1", "static", True, True, True, D("0.015"), 20000, eligible=True),
        ArmEvaluationRecord("t2", "static", False, True, True, D("0.015"), 20000, eligible=True),
        ArmEvaluationRecord("t3", "static", False, True, True, D("0.015"), 20000, eligible=True),
    ]
    cand = [
        ArmEvaluationRecord("t1", "gen1", True, True, True, D("0.015"), 20000, eligible=True, fired=True),
        ArmEvaluationRecord("t2", "gen1", False, True, True, D("0.003"), 5000, eligible=True, fired=True),
        ArmEvaluationRecord("t3", "gen1", False, True, True, D("0.003"), 5000, eligible=True, fired=True),
    ]
    m = compute_r2_pair_metrics(base, cand)
    assert m.guarded_cost_ratio_eligible == D("1")
    assert evaluate_r2_system_gate(m, G1_FROZEN_R2) == "REJECT_ELIGIBLE_EFFICIENCY"


def test_eligible_is_policy_independent_and_empty_not_pass() -> None:
    """Covers `test_eligible_is_policy_independent` and `test_eligible_empty_not_pass`."""
    # Pre-registered shared eligibility includes t1, t2, t3 — Gen-1 tightening `fired` to ONLY t1 CANNOT shrink eligible!
    shared_elig = {"t1": True, "t2": True, "t3": True}
    base = [
        ArmEvaluationRecord("t1", "static", True, True, True, D("0.015"), 20000, eligible=True),
        ArmEvaluationRecord("t2", "static", True, True, True, D("0.015"), 20000, eligible=True),
        ArmEvaluationRecord("t3", "static", False, True, True, D("0.015"), 20000, eligible=True),
    ]
    cand = [
        ArmEvaluationRecord("t1", "gen1", True, True, True, D("0.009"), 12000, eligible=False, fired=True),
        ArmEvaluationRecord("t2", "gen1", True, True, True, D("0.015"), 20000, eligible=False, fired=False),
        ArmEvaluationRecord("t3", "gen1", False, True, True, D("0.015"), 20000, eligible=False, fired=False),
    ]
    m = compute_r2_pair_metrics(base, cand, shared_eligible_by_task=shared_elig)
    assert m.eligible_n == 3 and m.fired_n == 1
    # Guarded eligible = (0.009 + 0.015 + 0.015) / 0.045 = 0.039 / 0.045 = 0.8667 (> 0.80 G2 cap!)
    assert m.guarded_cost_ratio_eligible is not None and m.guarded_cost_ratio_eligible > D("0.80")

    # Empty eligible set MUST NOT pass G1 local efficiency gate!
    m_empty = compute_r2_pair_metrics(base, cand, shared_eligible_by_task={"t1": False, "t2": False, "t3": False})
    assert m_empty.eligible_n == 0
    assert evaluate_r2_system_gate(m_empty, G1_FROZEN_R2) == "REJECT_ELIGIBLE_EFFICIENCY"


def test_parent_regression_blocks_evolution_and_safety_recovery_passes() -> None:
    """Covers `test_parent_regression_blocks_evolution` + Evolution Gate PASS_PARENT_SAFETY."""
    # Case 1: Gen-1 beats Static (0.90 <= 0.92), but is WORSE than Gen-0 (0.85) -> SYSTEM_EFFECTIVE_EVOLUTION_UNPROVEN!
    elig = {f"d{i}": (i < 4) for i in range(8)}
    static_arms = [ArmEvaluationRecord(f"d{i}", "static", i < 4, True, True, D("0.015"), 20000, eligible=elig[f"d{i}"]) for i in range(8)]
    gen0_arms = [
        ArmEvaluationRecord(f"d{i}", "gen0", i < 4, True, True, D("0.010") if i < 4 else D("0.015"), 15000, eligible=elig[f"d{i}"], fired=i < 4)
        for i in range(8)
    ]
    gen1_arms = [
        ArmEvaluationRecord(f"d{i}", "gen1", i < 4, True, True, D("0.0115") if i < 4 else D("0.015"), 16000, eligible=elig[f"d{i}"], fired=i < 4)
        for i in range(8)
    ]
    dec = evaluate_r2_triplet_promotion(
        static_arms, gen0_arms, gen1_arms, stage_cfg=G2_FROZEN_R2, evo_cfg=EVOLUTION_GATE_FROZEN_R2, shared_eligible_by_task=elig
    )
    assert dec.system_verdict == "PASS_EFFICIENCY"
    assert dec.evolution_verdict == "EVOLUTION_UNPROVEN"
    assert dec.verdict == "SYSTEM_EFFECTIVE_EVOLUTION_UNPROVEN"
    assert dec.promoted is False

    # Case 2: Gen-0 suffered a sphinx-11445 diff_harm on d5; Gen-1 keeps Gen-0 efficiency on d0..d3 and recovers d5 cleanly!
    gen0_harm = list(gen0_arms)
    gen0_harm[5] = ArmEvaluationRecord("d5", "gen0", False, False, True, D("0.010"), 10000, eligible=False, fired=True)
    # 2a. If Gen-1 fixes d5 BUT blows >1.05 guarded ITT cost vs Gen-0 (1.105 > 1.05) -> still blocked!
    gen1_too_costly = list(gen1_arms)
    gen1_too_costly[5] = ArmEvaluationRecord("d5", "gen1", False, True, True, D("0.014"), 18000, eligible=False, fired=True, fallback_used=True)
    m_costly = compute_r2_pair_metrics(
        gen0_harm, gen1_too_costly, static_diff_by_task={f"d{i}": True for i in range(8)}
    )
    assert m_costly.recovered_parent_diff_harms == 1
    assert evaluate_r2_evolution_gate(m_costly, EVOLUTION_GATE_FROZEN_R2) == "EVOLUTION_UNPROVEN"

    # 2b. When Gen-1 preserves Gen-0 efficiency and only spends +$0.004 on d5 (ratio 1.042 <= 1.05) -> PASS_PARENT_SAFETY!
    gen1_fixed = list(gen0_arms)
    gen1_fixed[5] = ArmEvaluationRecord("d5", "gen1", False, True, True, D("0.014"), 18000, eligible=False, fired=True, fallback_used=True)
    m_par = compute_r2_pair_metrics(
        gen0_harm, gen1_fixed, static_diff_by_task={f"d{i}": True for i in range(8)}
    )
    assert m_par.recovered_parent_diff_harms == 1
    assert evaluate_r2_evolution_gate(m_par, EVOLUTION_GATE_FROZEN_R2) == "PASS_PARENT_SAFETY"


def test_fallback_default_false_once_per_execution_and_no_budget_reset() -> None:
    """Covers `test_fallback_default_false`, `test_fallback_once_per_execution`, `test_fallback_no_budget_reset`."""
    # 1. Default allow_single_fallback is False (Gen-0 identical)
    act = ConstrainReadsAction(op="constrain_reads", max_reads=1, scope="anchors")
    assert act.allow_single_fallback is False
    gen0 = build_frozen_gen0_seed_registry()
    l1_act = next(a for a in gen0.skills[0].program.actions if a.op == "constrain_reads")
    assert getattr(l1_act, "allow_single_fallback") is False

    # 2. Fallback triggers ONCE when diff is empty & turns>1 & budget>0, without resetting reads_used!
    inner = _DummyProxy()
    rt = TaskSkillRuntimeState()
    rem_turns = [4]
    rem_bud = [0.5]
    has_diff = [False]
    w1 = ConstrainedReadProxyWrapper(
        inner, max_reads=1, scope="anchors", anchor_files={"a.py"},
        allow_single_fallback=True, runtime_state=rt,
        has_nonempty_diff_fn=lambda: has_diff[0],
        remaining_turns_fn=lambda: rem_turns[0],
        remaining_budget_fn=lambda: rem_bud[0],
    )
    assert w1.call_tool(run_id="r", step_idx=0, role="patcher", tool_name="read_file_lines", arguments={"path": "a.py"}).allowed is True
    assert w1.reads_used == 1 and rt.fallback_used is False
    # 2nd read would be blocked -> triggers irreversible single fallback!
    r2 = w1.call_tool(run_id="r", step_idx=1, role="patcher", tool_name="read_file_lines", arguments={"path": "b.py"})
    assert r2.allowed is True and rt.fallback_used is True and rt.reads_before_fallback == 1 and w1.reads_used == 2
    assert rem_turns[0] == 4 and rem_bud[0] == 0.5  # NO budget or turn reset!

    # 3. Across a new handoff wrapper sharing the same TaskSkillRuntimeState, fallback CANNOT re-arm / repeat!
    w2 = ConstrainedReadProxyWrapper(
        inner, max_reads=0, scope="anchors", anchor_files={"a.py"},
        allow_single_fallback=True, runtime_state=rt,
    )
    assert w2.read_constraint_active is False  # Already irreversibly in FALLBACK_RELEASED!

    # 4. Refuses fallback if diff is already nonempty OR remaining_turns <= 1 OR budget <= 0
    rt_blk = TaskSkillRuntimeState()
    w_blk = ConstrainedReadProxyWrapper(
        inner, max_reads=0, scope="anchors", anchor_files={"a.py"},
        allow_single_fallback=True, runtime_state=rt_blk,
        has_nonempty_diff_fn=lambda: True,
        remaining_turns_fn=lambda: 3,
        remaining_budget_fn=lambda: 0.5,
    )
    assert w_blk.call_tool(run_id="r", step_idx=0, role="patcher", tool_name="read_file_lines", arguments={"path": "a.py"}).allowed is False
    assert rt_blk.fallback_used is False


def test_empty_library_equivalence_v2_and_primary_anchor_combination_guard(tmp_path: Path) -> None:
    """Covers `test_empty_library_equivalence_v2` and single-primary-anchor anti-loophole semantics."""
    repo = tmp_path / "repo"
    _init_git(repo, {"tests/test_x.py": "def real_sym():\n    pass\n", "pkg/mod.py": "x = 1\ny = 2\n"})
    # Anchor 0 has exact symbol in protected test file (NOT editable!); Anchor 1 is editable without symbol.
    # Evaluating BOTH booleans on the SAME primary anchor prevents (True, True) cross-anchor loophole!
    anchors = [
        {"path": "tests/test_x.py", "start_line": 1, "end_line": 2, "symbol": "real_sym"},
        {"path": "pkg/mod.py", "start_line": 1, "end_line": 2, "symbol": ""},
    ]
    has_sym, has_span = compute_primary_anchor_quality(anchors, repo)
    assert has_sym is True and has_span is False

    # G0 accepts new DSL fields
    res = validate_skill_g0(
        {
            "version": 1,
            "trigger": "HANDOFF_READY",
            "conditions": [
                {"field": "has_exact_symbol", "op": "eq", "value": True},
                {"field": "has_editable_span", "op": "eq", "value": True},
            ],
            "actions": [
                {"op": "constrain_reads", "max_reads": 1, "scope": "anchor_files", "allow_single_fallback": True}
            ],
        }
    )
    assert res.valid is True and res.level == 1


def test_budget_reservation_before_request_and_incomplete_triplet() -> None:
    """Covers `test_budget_reservation_before_request` and `test_incomplete_triplet_not_promoted`."""
    guard = BudgetCompartmentGuard(hard_cap_usd=D("1.500"), unseen_protected_usd=D("0.864"), proposer_cap_usd=D("0.040"))
    # Dev+Train max allowed = 1.500 - 0.864 = 0.636
    assert guard.can_reserve("dev_train", D("0.600")) is True
    r = guard.reserve("dev_train", D("0.600"))
    assert guard.can_reserve("dev_train", D("0.050")) is False  # Would breach protected Unseen!
    with pytest.raises(RuntimeError, match="BudgetCompartmentGuard denied"):
        guard.reserve("dev_train", D("0.050"))
    guard.settle("dev_train", r, D("0.550"))
    # Unseen CAN use its protected compartment!
    assert guard.can_reserve("unseen", D("0.864")) is True
    # Proposer hard cap 0.040 enforced independently
    assert guard.can_reserve("proposer", D("0.045")) is False

    # Incomplete triplet (e.g., Unseen budget stopped at 12/16 or missing one arm) MUST NOT promote!
    s_arms = [ArmEvaluationRecord(f"u{i}", "static", True, True, True, D("0.015"), 20000) for i in range(12)]
    g0_arms = [ArmEvaluationRecord(f"u{i}", "gen0", True, True, True, D("0.015"), 20000) for i in range(12)]
    g1_arms = [ArmEvaluationRecord(f"u{i}", "gen1", True, True, True, D("0.010"), 12000) for i in range(11)]
    dec = evaluate_r2_triplet_promotion(s_arms, g0_arms, g1_arms, stage_cfg=G3_FROZEN_R2, eligibility_valid=False)
    assert dec.verdict == "INCOMPLETE_TRIPLET" and dec.promoted is False


def test_shadow_boundary_non_interference(tmp_path: Path) -> None:
    """Covers `test_shadow_boundary_non_interference`: boundary_case logged as shadow, NEVER alters execution."""
    base_dir = tmp_path / "repo_sh"
    _init_git(base_dir, {"m.py": "def f(x):\n    return x + 1\n"})

    seen_strategies: list[str] = []

    @dataclass
    class _FakeResp:
        content: str
        input_tokens: int = 50
        cached_input_tokens: int = 0
        output_tokens: int = 30
        reported_cost_usd: float = 0.0001

    class _SpyReproLLM:
        def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> _FakeResp:
            joined = "\n".join(m["content"] for m in messages)
            if "Strategy: boundary_case" in joined:
                seen_strategies.append("boundary_case")
            elif "Strategy: issue_example" in joined:
                seen_strategies.append("issue_example")
            return _FakeResp(
                json.dumps(
                    {
                        "issue_requirement": "f(2)==4",
                        "expected_behavior": "f(2)==4",
                        "bug_manifests_as": "assertion",
                        "script": "import m\nprint('CAUSALEVO_ASSERTION_REACHED')\nassert m.f(2) == 4\n",
                    }
                )
            )

    class _Exp:
        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            return RoleStepDecision(
                thought="done", done=True,
                finding=FindingPacket(suspected_files=["m.py"], root_cause_hypothesis="bug"),
            )

    class _Pat:
        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            if local_turn == 0:
                return RoleStepDecision(
                    thought="edit", tool_name="apply_file_edit",
                    tool_args={"path": "m.py", "old_text": "return x + 1", "new_text": "return x * 2"},
                )
            return RoleStepDecision(thought="done", done=True, patch_summary="ok")

    class _Ver:
        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            return RoleStepDecision(thought="stop", done=True, verdict=VerifyVerdict(decision="stop", tests_passed=False))

    bnd_prog = SkillProgram.model_validate(
        {
            "version": 1,
            "trigger": "PATCH_PROPOSED",
            "conditions": [{"field": "diff_files", "op": "ge", "value": 1}],
            "actions": [{"op": "build_repro", "strategy": "boundary_case"}],
        }
    )
    reg = SkillRegistry(
        [RegisteredSkill(skill_id="sk_bnd_shadow", program=bnd_prog, level=1, program_hash=bnd_prog.program_hash())],
        registry_version="shadow-test",
    )

    d = tmp_path / "run_sh"
    st = SQLiteStore(d / "s.db")
    ar = ContentAddressedArtifactStore(d / "a")
    ck = CheckpointManager(st, ar, d / "b")
    bd = BudgetLedger(st, limits=BudgetLimits(max_cost_usd=1.0, max_tokens=500_000))
    cfg = V3SharedConfig(
        explorer_turns=2, patcher_attempt1_turns=2, max_patch_attempts=1,
        enable_verifier_llm=False, boundary_case_shadow_only=True,
    )
    out = V3RepairLoop(store=st, artifacts=ar, checkpoints=ck, budget=bd, shared_config=cfg, registry=reg).run_task(
        task_id="sh1", repo="t/r", issue_prompt="f(2)==4", base_repo_dir=base_dir,
        explorer_factory=_Exp, patcher_factory=_Pat, verifier_factory=_Ver,
        repro_llm_client=_SpyReproLLM(),
    )
    assert out.shadow_boundary_logged is True
    assert out.repro_strategy == "issue_example"
    assert seen_strategies == ["issue_example"]  # boundary_case NEVER executed online!
