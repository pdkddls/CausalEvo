from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from causalevo.attribution.dependency_graph import (
    RANKER_FEATURE_NAMES,
    build_execution_dependency_graph,
)
from causalevo.attribution.interventions import CounterfactualRecoveryRunner
from causalevo.attribution.ranker import (
    EpsilonExplorationSelector,
    JudgeCallOutput,
    LastStepRanker,
    LinearPolicyRanker,
    LLMJudgeRanker,
    RandomRanker,
    RankedCandidate,
)
from causalevo.core.schemas import BudgetLimits, EvidenceRef, FindingPacket, VerifyVerdict
from causalevo.evaluation.baselines import FailedTaskSpec, RecoveryBaselineSuite
from causalevo.evaluation.budget import BudgetLedger
from causalevo.evaluation.fault_injection import FaultInjectionHarness
from causalevo.evaluation.metrics import (
    TaskRecoveryOutcome,
    compute_recovery_curve,
    exact_mcnemar_two_sided,
    paired_comparison,
)
from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.context_manager import CompiledContext
from causalevo.runtime.controller import DeterministicController
from causalevo.runtime.role_runner import RoleStepDecision
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


def _make_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "math_mod.py").write_text(
        "def cube(x: int) -> int:\n    return x * x\n", encoding="utf-8"
    )
    (repo / "tests" / "test_math_mod.py").write_text(
        "from src.math_mod import cube\n\ndef test_cube():\n    assert cube(3) == 27\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


def _hidden_pytest(r: Path) -> bool:
    return (
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q"], cwd=str(r), capture_output=True
        ).returncode
        == 0
    )


class _ExplorerOK:
    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        if local_turn == 0:
            return RoleStepDecision(
                thought="parse AST",
                tool_name="get_symbol_outline",
                tool_args={"path": "src/math_mod.py"},
                input_tokens=200,
                output_tokens=30,
                model_name="deepseek/deepseek-chat",
            )
        return RoleStepDecision(
            thought="found cube bug",
            done=True,
            finding=FindingPacket(
                suspected_files=["src/math_mod.py"],
                root_cause_hypothesis="cube multiplies x*x instead of x*x*x",
                evidence=[EvidenceRef(path="src/math_mod.py", start_line=2, end_line=2, symbol="cube")],
                confidence=0.9,
            ),
            input_tokens=220,
            output_tokens=45,
            model_name="deepseek/deepseek-chat",
        )


class _PatcherGood:
    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        if local_turn == 0:
            return RoleStepDecision(
                thought="read target",
                tool_name="read_file_lines",
                tool_args={"path": "src/math_mod.py", "start_line": 1, "end_line": 5},
                input_tokens=200,
                output_tokens=25,
                model_name="deepseek/deepseek-chat",
            )
        if local_turn == 1:
            return RoleStepDecision(
                thought="apply right fix",
                tool_name="apply_file_edit",
                tool_args={"path": "src/math_mod.py", "old_text": "return x * x", "new_text": "return x * x * x"},
                input_tokens=260,
                output_tokens=40,
                model_name="deepseek/deepseek-chat",
            )
        return RoleStepDecision(
            thought="done", done=True, input_tokens=100, output_tokens=15, model_name="deepseek/deepseek-chat"
        )


class _PatcherBad:
    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        # If Oracle-free intervention prompt was injected, switch to the right fix!
        last_user = compiled.messages[-1]["content"] if compiled.messages else ""
        if "[ORACLE-FREE INTERVENTION:" in last_user:
            return RoleStepDecision(
                thought="rethinking under intervention -> x * x * x",
                tool_name="apply_file_edit",
                tool_args={"path": "src/math_mod.py", "old_text": "return x * x", "new_text": "return x * x * x"},
                input_tokens=280,
                output_tokens=40,
                model_name="deepseek/deepseek-chat",
            )
        if local_turn == 0:
            return RoleStepDecision(
                thought="read target",
                tool_name="read_file_lines",
                tool_args={"path": "src/math_mod.py", "start_line": 1, "end_line": 5},
                input_tokens=200,
                output_tokens=25,
                model_name="deepseek/deepseek-chat",
            )
        if local_turn == 1:
            return RoleStepDecision(
                thought="wrong edit",
                tool_name="apply_file_edit",
                tool_args={"path": "src/math_mod.py", "old_text": "return x * x", "new_text": "return x * 3"},
                input_tokens=250,
                output_tokens=40,
                model_name="deepseek/deepseek-chat",
            )
        return RoleStepDecision(
            thought="done", done=True, input_tokens=100, output_tokens=15, model_name="deepseek/deepseek-chat"
        )


class _VerifierStd:
    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        if local_turn == 0:
            return RoleStepDecision(
                thought="run pytest",
                tool_name="run_pytest",
                tool_args={"target": "tests/test_math_mod.py", "extra_args": "-q"},
                input_tokens=220,
                output_tokens=30,
                model_name="deepseek/deepseek-chat",
            )
        ok = "returncode=0" in compiled.messages[-1]["content"]
        return RoleStepDecision(
            thought="verdict",
            done=True,
            verdict=VerifyVerdict(
                decision="pass" if ok else "stop",
                tests_passed=ok,
                failure_diagnosis="" if ok else "cube(3) != 27",
                symptom_tags=[] if ok else ["TEST_FAILURE"],
            ),
            input_tokens=180,
            output_tokens=35,
            model_name="deepseek/deepseek-chat",
        )


def test_w3_dependency_graph_fault_injection_and_rankers(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_repo(repo)
    store = SQLiteStore(tmp_path / "db.sqlite")
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    ckpts = CheckpointManager(store, arts, tmp_path / "branches")
    budget = BudgetLedger(store, limits=BudgetLimits(max_tokens=100_000, max_cost_usd=2.0))
    proxy = RoleMCPProxy(repo_dir=repo, store=store, artifacts=arts)
    controller = DeterministicController(
        store=store, artifacts=arts, checkpoints=ckpts, budget=budget, mcp_proxy=proxy,
        repo_dir=repo, max_patch_attempts=1,
    )

    # 1. Run a passing trajectory first
    good_run = controller.run_task(
        task_id="cube_1", repo="demo/math", issue_prompt="Fix cube(3)==27",
        explorer_policy=_ExplorerOK(), patcher_policy=_PatcherGood(), verifier_policy=_VerifierStd(),
        hidden_eval_fn=_hidden_pytest,
    )
    assert good_run.run_record.resolved is True

    # 2. Controlled single-point fault injection at Patcher's edit step (local_turn=1)
    good_ckpts = store.list_checkpoints(good_run.run_record.run_id)
    pat_edit_ckpt = next(
        c for c in good_ckpts if c.fsm_state.get("stage") == "patcher" and c.fsm_state.get("local_turn") == 1
    )
    corrupt = RoleStepDecision(
        thought="injected wrong formula",
        tool_name="apply_file_edit",
        tool_args={"path": "src/math_mod.py", "old_text": "return x * x", "new_text": "return x + 3"},
        input_tokens=200, output_tokens=35, model_name="deepseek/deepseek-chat",
    )
    fi_harness = FaultInjectionHarness(store=store, controller=controller)
    case = fi_harness.inject_single_point_fault(
        origin_run_id=good_run.run_record.run_id,
        target_checkpoint_id=pat_edit_ckpt.checkpoint_id,
        fault_type="patcher_wrong_edit",
        corrupted_decision=corrupt,
        explorer_policy=_ExplorerOK(),
        patcher_policy=_PatcherGood(),
        verifier_policy=_VerifierStd(),
        hidden_eval_fn=_hidden_pytest,
    )
    assert case.flipped_to_fail is True

    # 3. Inspect ExecutionDependencyGraph on the injected failing trajectory (must include FULL ancestor prefix!)
    graph = build_execution_dependency_graph(store, case.injected_run_id, branch_id=case.branch_id)
    assert "TEST_FAILURE" in graph.run_symptoms
    assert len(graph.ordered_step_ids) == 7
    assert any(graph.nodes[sid].role == "explorer" for sid in graph.ordered_step_ids)
    feats = graph.extract_features()
    assert len(feats) == 7
    for fvec in feats.values():
        assert list(fvec.keys()) == RANKER_FEATURE_NAMES

    # 4. Evaluate Random, Last, LLMJudge (with budget billing!), and HeuristicGraph rankers
    judge_ranker = LLMJudgeRanker(
        judge_fn=lambda trace, cands: JudgeCallOutput(
            ranked_step_ids=list(reversed(cands)),
            input_tokens=600,
            output_tokens=80,
            model_name="deepseek/deepseek-chat",
        ),
        budget=budget,
    )
    metrics_by_ranker = fi_harness.evaluate_rankers(
        [case],
        [LastStepRanker(), RandomRanker(seed=7), judge_ranker, LinearPolicyRanker()],
        k=2,
    )
    assert metrics_by_ranker["R4_dependency_graph_heuristic"].recall_at_k == 1.0
    # Verify LLM Judge's own inference cost was billed into BudgetLedger!
    judge_entries = [e for e in store.list_budget_entries(case.injected_run_id) if e.phase == "ranking"]
    assert len(judge_entries) == 1 and judge_entries[0].input_tokens == 600


def test_w3_control_calibration_positive_effect_vs_randomness_and_r0_to_r4(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_repo(repo)
    store = SQLiteStore(tmp_path / "db.sqlite")
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    ckpts = CheckpointManager(store, arts, tmp_path / "branches")
    budget = BudgetLedger(store, limits=BudgetLimits(max_tokens=100_000, max_cost_usd=2.0))
    proxy = RoleMCPProxy(repo_dir=repo, store=store, artifacts=arts)
    controller = DeterministicController(
        store=store, artifacts=arts, checkpoints=ckpts, budget=budget, mcp_proxy=proxy,
        repo_dir=repo, max_patch_attempts=1,
    )

    failed = controller.run_task(
        task_id="cube_fail", repo="demo/math", issue_prompt="Fix cube(3)==27",
        explorer_policy=_ExplorerOK(), patcher_policy=_PatcherBad(), verifier_policy=_VerifierStd(),
        hidden_eval_fn=_hidden_pytest,
    )
    assert failed.run_record.resolved is False

    graph = build_execution_dependency_graph(store, failed.run_record.run_id)
    ranked = LinearPolicyRanker().rank(graph)
    # Epsilon-exploration propensity test
    selected = EpsilonExplorationSelector(epsilon=0.25, seed=9).select_k(ranked, k=2, run_key="cube_fail")
    assert len(selected) == 2
    assert all(0.0 < c.propensity <= 1.0 for c in selected)

    # Case A: Genuine PositiveEffect (Control fails 0.0, Treatment under Oracle-free intervention passes 1.0)
    pat_edit_cand = next(c for c in ranked if c.role == "patcher" and c.step_idx == 3)
    rec_runner = CounterfactualRecoveryRunner(store=store, controller=controller)
    ev_pos = rec_runner.evaluate_candidate(
        graph=graph,
        candidate=pat_edit_cand,
        candidate_set=[c.step_id for c in ranked],
        policy_version="heuristic_v0",
        explorer_factory=_ExplorerOK,
        patcher_factory=_PatcherBad,
        verifier_factory=_VerifierStd,
        n_control=1,
        n_treatment=1,
        hidden_eval_fn=_hidden_pytest,
    )
    assert ev_pos.recovery_record.control_pass_rate == 0.0
    assert ev_pos.recovery_record.treatment_pass_rate == 1.0
    assert ev_pos.recovery_record.estimated_lift == 1.0
    assert ev_pos.recovery_record.label == "PositiveEffect"
    assert ev_pos.selected_passed is True

    # Case B: Control ALSO passes (natural sampling randomness) -> MUST label `Recovered`, NOT `PositiveEffect`!
    ev_rand = rec_runner.evaluate_candidate(
        graph=graph,
        candidate=pat_edit_cand,
        candidate_set=[c.step_id for c in ranked],
        policy_version="heuristic_v0",
        explorer_factory=_ExplorerOK,
        patcher_factory=_PatcherGood,  # Control itself passes!
        verifier_factory=_VerifierStd,
        n_control=1,
        n_treatment=1,
        hidden_eval_fn=_hidden_pytest,
    )
    assert ev_rand.recovery_record.control_pass_rate == 1.0
    assert ev_rand.recovery_record.estimated_lift == 0.0
    assert ev_rand.recovery_record.label == "Recovered"

    # Case C: Without Control replay (n_control=0), MUST NEVER label PositiveEffect!
    ev_no_ctrl = rec_runner.evaluate_candidate(
        graph=graph,
        candidate=pat_edit_cand,
        candidate_set=[c.step_id for c in ranked],
        policy_version="heuristic_v0",
        explorer_factory=_ExplorerOK,
        patcher_factory=_PatcherBad,
        verifier_factory=_VerifierStd,
        n_control=0,
        n_treatment=1,
        hidden_eval_fn=_hidden_pytest,
    )
    assert ev_no_ctrl.recovery_record.control_pass_rate is None
    assert ev_no_ctrl.recovery_record.estimated_lift is None
    assert ev_no_ctrl.recovery_record.label == "Recovered"
    assert ev_no_ctrl.public_selected is True

    # Zero hidden-test peeking in early stopping: if public Verifier passes but strict hidden test fails,
    # suite MUST stop after that candidate instead of peeking at hidden failure and trying more candidates!
    strict_fail_calls = 0

    def _strict_hidden_fail(r: Path) -> bool:
        nonlocal strict_fail_calls
        strict_fail_calls += 1
        return False

    suite = RecoveryBaselineSuite(store=store, controller=controller)
    all_ckpts = store.list_checkpoints(failed.run_record.run_id)
    spec = FailedTaskSpec(
        task_id="cube_fail",
        repo="demo/math",
        failed_run_id=failed.run_record.run_id,
        branch_id="main",
        issue_prompt="Fix cube(3)==27",
        first_checkpoint_id=all_ckpts[0].checkpoint_id,
    )
    r4_strict = suite.run_ranker_recovery(
        spec=spec,
        ranker=LinearPolicyRanker(),
        explorer_factory=_ExplorerOK,
        patcher_factory=_PatcherBad,
        verifier_factory=_VerifierStd,
        hidden_eval_fn=_strict_hidden_fail,
        top_k=3,
        n_control=0,
    )
    assert r4_strict.selected_recovered is False
    assert r4_strict.termination_reason == "public_selected"
    assert strict_fail_calls < 3  # Stopped immediately on first public Verifier pass (never tried candidate #3)!

    # Unified R0..R4 Baseline Suite on the exact same failed task
    r0_out = suite.run_r0_global_retry(
        spec=spec,
        explorer_factory=_ExplorerOK,
        patcher_factory=_PatcherBad,
        verifier_factory=_VerifierStd,
        hidden_eval_fn=_hidden_pytest,
    )
    r1_out = suite.run_ranker_recovery(
        spec=spec,
        ranker=LastStepRanker(),
        explorer_factory=_ExplorerOK,
        patcher_factory=_PatcherBad,
        verifier_factory=_VerifierStd,
        hidden_eval_fn=_hidden_pytest,
        top_k=1,
    )
    r4_out = suite.run_ranker_recovery(
        spec=spec,
        ranker=LinearPolicyRanker(),
        explorer_factory=_ExplorerOK,
        patcher_factory=_PatcherBad,
        verifier_factory=_VerifierStd,
        hidden_eval_fn=_hidden_pytest,
        top_k=2,
    )
    assert r0_out.selected_recovered is False
    assert r1_out.selected_recovered is False  # Last step is verifier finish, can't fix bad patch!
    assert r4_out.selected_recovered is True
    assert r4_out.extra_cost_usd > 0

    curve = compute_recovery_curve([r4_out], budget_grid=[0.0, 0.0001, 0.01])
    assert curve[0].selected_recovery_rate == 0.0
    assert curve[-1].selected_recovery_rate == 1.0


def test_metrics_exact_mcnemar_and_paired_bootstrap() -> None:
    # Matches Codex Round 1 math check: n10=8, n01=3 -> exact two-sided p ≈ 0.226562
    p = exact_mcnemar_two_sided(8, 3)
    assert abs(p - 0.226562) < 1e-4

    a = {f"t{i}": (i < 15) for i in range(20)}
    b = {f"t{i}": (i < 7) for i in range(20)}
    rep = paired_comparison("R4", a, "R1", b)
    assert rep.a_wins == 8 and rep.b_wins == 0
    assert rep.effect_delta == 0.4
    assert rep.mcnemar_exact_p < 0.01
    assert rep.bootstrap_ci95_low > 0.0
