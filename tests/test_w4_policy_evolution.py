from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from causalevo.attribution.dependency_graph import (
    RANKER_FEATURE_NAMES,
    build_execution_dependency_graph,
)
from causalevo.attribution.policy_evolver import (
    PolicyEvolver,
    fit_weighted_logistic_l2,
    fit_weighted_ridge,
)
from causalevo.attribution.ranker import (
    DEFAULT_HEURISTIC_POLICY,
    EpsilonExplorationSelector,
    LinearPolicyRanker,
)
from causalevo.core.schemas import (
    BudgetLimits,
    EvidenceRef,
    FindingPacket,
    PolicySnapshot,
    RecoveryRecord,
    VerifyVerdict,
)
from causalevo.evaluation.baselines import FailedTaskSpec, RecoveryBaselineSuite
from causalevo.evaluation.budget import BudgetLedger
from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.context_manager import CompiledContext
from causalevo.runtime.controller import DeterministicController
from causalevo.runtime.role_runner import RoleStepDecision
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


def _make_dual_module_repo(repo: Path) -> None:
    """Repo with two modules where Explorer can mislocalize to decoy.py instead of real_calc.py."""
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "decoy.py").write_text(
        "def helper(x: int) -> int:\n    return x + 1\n", encoding="utf-8"
    )
    (repo / "src" / "real_calc.py").write_text(
        "def quad(x: int) -> int:\n    return x * 2\n", encoding="utf-8"
    )
    (repo / "tests" / "test_calc.py").write_text(
        "from src.real_calc import quad\n\ndef test_quad():\n    assert quad(5) == 20\n",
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


class _ExplorerMislocalizesUnlessIntervened:
    """Normally blames `src/decoy.py`. Under Explorer intervention, finds `src/real_calc.py`!"""

    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        last_user = compiled.messages[-1]["content"] if compiled.messages else ""
        if "[ORACLE-FREE INTERVENTION:" in last_user:
            return RoleStepDecision(
                thought="competing hypothesis -> inspect real_calc.py",
                done=True,
                finding=FindingPacket(
                    suspected_files=["src/real_calc.py"],
                    root_cause_hypothesis="quad returns x*2 instead of x*4",
                    evidence=[EvidenceRef(path="src/real_calc.py", start_line=2, end_line=2, symbol="quad")],
                    confidence=0.95,
                ),
                input_tokens=160,
                output_tokens=40,
                model_name="deepseek/deepseek-chat",
            )
        if local_turn == 0:
            return RoleStepDecision(
                thought="look at decoy first",
                tool_name="get_symbol_outline",
                tool_args={"path": "src/decoy.py"},
                input_tokens=130,
                output_tokens=20,
                model_name="deepseek/deepseek-chat",
            )
        return RoleStepDecision(
            thought="blaming decoy.py",
            done=True,
            finding=FindingPacket(
                suspected_files=["src/decoy.py"],
                root_cause_hypothesis="bug in decoy.helper",
                evidence=[EvidenceRef(path="src/decoy.py", start_line=2, end_line=2, symbol="helper")],
                confidence=0.8,
            ),
            input_tokens=150,
            output_tokens=35,
            model_name="deepseek/deepseek-chat",
        )


class _PatcherFollowsExplorer:
    """Faithfully patches whichever file Explorer's FindingPacket identified!

    - If Explorer pointed to `src/decoy.py`: Patcher edits `decoy.py` (even under Patcher intervention!).
    - If Explorer pointed to `src/real_calc.py`: Patcher fixes `quad(x) -> x * 4` -> PASSES!
    This models a genuine upstream Explorer-localization root cause where patching late CANNOT recover!
    """

    def __init__(self) -> None:
        self._edited = False

    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        ctx_blob = "\n".join(m["content"] for m in compiled.messages)
        if not self._edited:
            self._edited = True
            if "src/real_calc.py" in ctx_blob:
                return RoleStepDecision(
                    thought="fix quad in real_calc.py",
                    tool_name="apply_file_edit",
                    tool_args={
                        "path": "src/real_calc.py",
                        "old_text": "return x * 2",
                        "new_text": "return x * 4",
                    },
                    input_tokens=180,
                    output_tokens=35,
                    model_name="deepseek/deepseek-chat",
                )
            return RoleStepDecision(
                thought="edit decoy.py per explorer finding",
                tool_name="apply_file_edit",
                tool_args={
                    "path": "src/decoy.py",
                    "old_text": "return x + 1",
                    "new_text": "return x + 2",
                },
                input_tokens=180,
                output_tokens=35,
                model_name="deepseek/deepseek-chat",
            )
        return RoleStepDecision(
            thought="done", done=True, input_tokens=90, output_tokens=15, model_name="deepseek/deepseek-chat"
        )


class _VerifierStd:
    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        if local_turn == 0:
            return RoleStepDecision(
                thought="run pytest",
                tool_name="run_pytest",
                tool_args={"target": "tests/test_calc.py", "extra_args": "-q"},
                input_tokens=150,
                output_tokens=25,
                model_name="deepseek/deepseek-chat",
            )
        ok = "returncode=0" in compiled.messages[-1]["content"]
        return RoleStepDecision(
            thought="verdict",
            done=True,
            verdict=VerifyVerdict(
                decision="pass" if ok else "stop",
                tests_passed=ok,
                failure_diagnosis="" if ok else "quad(5) != 20",
                symptom_tags=[] if ok else ["TEST_FAILURE"],
            ),
            input_tokens=120,
            output_tokens=25,
            model_name="deepseek/deepseek-chat",
        )


def _synth_record(
    *,
    rec_id: str,
    task_id: str,
    repo: str,
    run_id: str,
    step_idx: int,
    role: str,
    features: dict[str, float],
    ctrl_outcomes: list[bool],
    trt_outcomes: list[bool],
    cost_usd: float = 0.01,
    marginal_pi: float = 0.5,
    split: str = "train",
    purpose: str = "offline_collection",
    experiment_id: str = "exp1",
) -> RecoveryRecord:
    ctrl_rate = sum(ctrl_outcomes) / len(ctrl_outcomes)
    trt_rate = sum(trt_outcomes) / len(trt_outcomes)
    return RecoveryRecord(
        record_id=rec_id,
        task_id=task_id,
        repo=repo,
        run_id=run_id,
        checkpoint_id=f"ckpt_{rec_id}",
        role=role,
        step_idx=step_idx,
        state_hash="h",
        split=split,  # type: ignore[arg-type]
        purpose=purpose,  # type: ignore[arg-type]
        experiment_id=experiment_id,
        graph_features=features,
        selection_propensity=marginal_pi,
        step_conditional_propensity=marginal_pi,
        marginal_inclusion_prob=marginal_pi,
        control_pass_rate=ctrl_rate,
        treatment_pass_rate=trt_rate,
        raw_control_outcomes=ctrl_outcomes,
        raw_treatment_outcomes=trt_outcomes,
        raw_treatment_costs_usd=[cost_usd] * len(trt_outcomes),
        hidden_eval_present=True,
        estimated_lift=trt_rate - ctrl_rate,
        cost_usd=cost_usd,
        label="PositiveEffect" if trt_rate > ctrl_rate else ("Recovered" if trt_rate > 0 else "Inconclusive"),
    )


def _feat(explorer: float = 0.0, patcher: float = 0.0, inv_d: float = 0.5, ev: float = 0.5) -> dict[str, float]:
    return {
        "inv_dist_to_failure": inv_d,
        "max_path_evidence": ev,
        "out_degree_high_ev": 0.33,
        "symptom_severity": 0.0,
        "is_role_explorer": explorer,
        "is_role_patcher": patcher,
        "is_role_verifier": 0.0 if (explorer or patcher) else 1.0,
        "relative_pos": 0.2 if explorer else 0.7,
        "remaining_steps_frac": 0.8 if explorer else 0.3,
    }


def test_w4_solvers_and_codex_max_lift_vs_recovery_counterexample(tmp_path: Path) -> None:
    """Directly validates Codex's counterexample:
    Candidate A: p_C=0.80, p_T=0.90 (lift=+0.10)
    Candidate B: p_C=0.05, p_T=0.40 (lift=+0.35)
    - `recovery_budget` MUST pick A (maximizes Recovery@B: 0.90 > 0.40).
    - `control_calibrated_lift` MUST pick B (maximizes lift: +0.35 > +0.10).
    """
    # 1. Sanity check logistic + ridge solvers on separable data
    w, b, ll = fit_weighted_logistic_l2(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
        [1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        l2_alpha=0.1,
    )
    assert w[0] > 0.0 and w[1] < 0.0 and ll < 0.3

    rw, rb, rmse = fit_weighted_ridge(
        [[1.0], [2.0], [3.0]], [0.10, 0.20, 0.30], [1.0, 1.0, 1.0], l2_alpha=1e-4
    )
    assert rw[0] == pytest.approx(0.10, abs=1e-2)
    assert rb == pytest.approx(0.0, abs=1e-2)
    assert rmse < 1e-2

    # 2. Populate SQLite with Codex's exact A vs B distribution (20 trials each)
    store = SQLiteStore(tmp_path / "db.sqlite")
    feat_a = _feat(explorer=0.0, patcher=1.0, inv_d=1.0, ev=0.9)
    feat_b = _feat(explorer=1.0, patcher=0.0, inv_d=0.5, ev=0.6)

    for i in range(20):
        store.save_recovery_record(
            _synth_record(
                rec_id=f"a_{i}", task_id=f"ta_{i}", repo="org/train_a", run_id=f"ra_{i}",
                step_idx=3, role="patcher", features=feat_a,
                ctrl_outcomes=[i < 16],  # 16/20 = 0.80
                trt_outcomes=[i < 18],   # 18/20 = 0.90
                cost_usd=0.02, marginal_pi=0.8,
            )
        )
        store.save_recovery_record(
            _synth_record(
                rec_id=f"b_{i}", task_id=f"tb_{i}", repo="org/train_a", run_id=f"rb_{i}",
                step_idx=1, role="explorer", features=feat_b,
                ctrl_outcomes=[i < 1],   # 1/20 = 0.05
                trt_outcomes=[i < 8],    # 8/20 = 0.40
                cost_usd=0.02, marginal_pi=0.4,
            )
        )

    # Also insert a poisoned `test` / `online_eval` record on held-out repo that MUST NEVER be read!
    store.save_recovery_record(
        _synth_record(
            rec_id="poison_test", task_id="t_poison", repo="org/heldout_b", run_id="r_p",
            step_idx=1, role="explorer", features=feat_b,
            ctrl_outcomes=[False], trt_outcomes=[True],
            split="test", purpose="online_eval",
        )
    )

    evolver = PolicyEvolver(store, min_train_records=4)

    # Repo leakage guard MUST raise!
    with pytest.raises(ValueError, match="Repo leakage detected"):
        evolver.fit_candidate_policy(
            policy_version="leak",
            train_repos={"org/train_a", "org/heldout_b"},
            held_out_repos={"org/heldout_b"},
        )

    # Fit `recovery_budget` policy vs `control_calibrated_lift` policy
    pol_rec = evolver.fit_candidate_policy(
        policy_version="v1_recovery",
        train_repos={"org/train_a"},
        held_out_repos={"org/heldout_b"},
        objective_mode="recovery_budget",
        l2_alpha=0.05,
        cost_lambda=0.0,
    )
    pol_lift = evolver.fit_candidate_policy(
        policy_version="v1_lift",
        train_repos={"org/train_a"},
        held_out_repos={"org/heldout_b"},
        objective_mode="control_calibrated_lift",
        l2_alpha=0.05,
        cost_lambda=0.0,
    )
    assert "poison_test" not in pol_rec.train_record_ids
    assert pol_rec.train_repos == ["org/train_a"]
    assert pol_rec.metrics["effective_sample_size"] > 10.0

    rank_rec = LinearPolicyRanker(pol_rec)
    rank_lift = LinearPolicyRanker(pol_lift)

    comp_rec_a = rank_rec.predict_components(feat_a)
    comp_rec_b = rank_rec.predict_components(feat_b)
    assert comp_rec_a["p_treatment"] > comp_rec_b["p_treatment"]
    assert comp_rec_a["score"] > comp_rec_b["score"]  # recovery_budget picks A (0.90 > 0.40)!

    comp_lift_a = rank_lift.predict_components(feat_a)
    comp_lift_b = rank_lift.predict_components(feat_b)
    assert comp_lift_b["score"] > comp_lift_a["score"]  # control_calibrated_lift picks B (+0.35 > +0.10)!


def test_w4_degradation_gate_rejection_and_one_click_rollback(tmp_path: Path) -> None:
    """Verifies non-degradation gate rejects regressed candidate, promotes improved policy,
    and one-click rollback restores parent policy cleanly."""
    store = SQLiteStore(tmp_path / "db.sqlite")
    evolver = PolicyEvolver(store, min_train_records=4)
    base = evolver.ensure_baseline_policy_registered()
    assert base.policy_version == "heuristic_v0"

    feat_exp = _feat(explorer=1.0, patcher=0.0, inv_d=0.5, ev=0.6)
    feat_pat = _feat(explorer=0.0, patcher=1.0, inv_d=1.0, ev=0.9)

    # Validation set where Explorer fixes the bug and Patcher does NOT
    val_recs = [
        _synth_record(
            rec_id=f"val_e_{i}", task_id=f"vt_{i}", repo="org/val_repo", run_id=f"vr_{i}",
            step_idx=1, role="explorer", features=feat_exp,
            ctrl_outcomes=[False], trt_outcomes=[True], split="val", purpose="offline_collection",
        )
        for i in range(4)
    ] + [
        _synth_record(
            rec_id=f"val_p_{i}", task_id=f"vt_{i}", repo="org/val_repo", run_id=f"vr_{i}",
            step_idx=3, role="patcher", features=feat_pat,
            ctrl_outcomes=[False], trt_outcomes=[False], split="val", purpose="offline_collection",
        )
        for i in range(4)
    ]

    # 1. Good evolved policy (favors explorer) -> PROMOTED!
    good_pol = PolicySnapshot(
        policy_version="v1_good",
        parent_version="heuristic_v0",
        policy_type="regularized_linear",
        objective_mode="recovery_budget",
        feature_names=list(RANKER_FEATURE_NAMES),
        weights=[0.0, 0.0, 0.0, 0.0, 3.0, -3.0, 0.0, 0.0, 0.0],
        intercept=0.0,
        train_record_ids=["tr_1"],
        train_repos=["org/train_repo"],
    )
    res_promote = evolver.promote_with_gate(good_pol, val_records=val_recs)
    assert res_promote.promoted is True
    assert res_promote.candidate_val is not None and res_promote.incumbent_val is not None
    assert res_promote.candidate_val.top1_expected_recovery == 1.0
    assert res_promote.incumbent_val.top1_expected_recovery == 0.0
    assert store.get_active_policy().policy_version == "v1_good"  # type: ignore[union-attr]

    # 2. Bad evolved policy (regresses back to patcher) -> REJECTED by gate, incumbent stays v1_good!
    bad_pol = PolicySnapshot(
        policy_version="v2_regressed",
        parent_version="v1_good",
        policy_type="regularized_linear",
        objective_mode="recovery_budget",
        feature_names=list(RANKER_FEATURE_NAMES),
        weights=[0.0, 0.0, 0.0, 0.0, -3.0, 3.0, 0.0, 0.0, 0.0],
        intercept=0.0,
        train_record_ids=["tr_2"],
        train_repos=["org/train_repo"],
    )
    res_reject = evolver.promote_with_gate(bad_pol, val_records=val_recs)
    assert res_reject.promoted is False
    assert "offline_top1_regression" in res_reject.reason
    assert store.get_active_policy().policy_version == "v1_good"  # type: ignore[union-attr]
    # Rejected snapshot still persisted for auditability with is_active=False
    stored_bad = store.get_policy("v2_regressed")
    assert stored_bad is not None and stored_bad.is_active is False

    # 3. One-click rollback from v1_good -> heuristic_v0
    rolled = evolver.rollback_to_parent()
    assert rolled.policy_version == "heuristic_v0"
    assert store.get_active_policy().policy_version == "heuristic_v0"  # type: ignore[union-attr]


def test_w4_end_to_end_closed_loop_mcp_to_graph_to_evolution_on_unseen_repo(tmp_path: Path) -> None:
    """Full W4 closed-loop demonstration on real git repos:
    MCP tool calls -> ExecutionDependencyGraph -> Offline Control/Treatment collection (train_repo)
    -> PolicyEvolver fits v1 -> Frozen R5_evolved outperforms R4_heuristic on UNSEEN held_out_repo!
    """
    train_repo = tmp_path / "train_repo"
    heldout_repo = tmp_path / "heldout_repo"
    _make_dual_module_repo(train_repo)
    _make_dual_module_repo(heldout_repo)

    store = SQLiteStore(tmp_path / "db.sqlite")
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    ckpts = CheckpointManager(store, arts, tmp_path / "branches")
    budget = BudgetLedger(store, limits=BudgetLimits(max_tokens=300_000, max_cost_usd=5.0))

    train_proxy = RoleMCPProxy(repo_dir=train_repo, store=store, artifacts=arts)
    train_ctrl = DeterministicController(
        store=store, artifacts=arts, checkpoints=ckpts, budget=budget, mcp_proxy=train_proxy,
        repo_dir=train_repo, max_patch_attempts=1,
    )
    train_suite = RecoveryBaselineSuite(store=store, controller=train_ctrl)

    # Round 0: Run 2 failing tasks on train_repo where Explorer mislocalized to decoy.py!
    r4_heuristic = LinearPolicyRanker(DEFAULT_HEURISTIC_POLICY)
    for t_idx in range(2):
        subprocess.run(["git", "checkout", "--", "."], cwd=train_repo, check=True)
        failed = train_ctrl.run_task(
            task_id=f"train_task_{t_idx}",
            repo="org/train_calc",
            issue_prompt="Fix quad(5) == 20",
            explorer_policy=_ExplorerMislocalizesUnlessIntervened(),
            patcher_policy=_PatcherFollowsExplorer(),
            verifier_policy=_VerifierStd(),
            split="train",
            hidden_eval_fn=_hidden_pytest,
        )
        assert failed.run_record.resolved is False
        ck0 = store.list_checkpoints(failed.run_record.run_id)[0].checkpoint_id
        spec = FailedTaskSpec(
            task_id=f"train_task_{t_idx}",
            repo="org/train_calc",
            failed_run_id=failed.run_record.run_id,
            branch_id="main",
            issue_prompt="Fix quad(5) == 20",
            first_checkpoint_id=ck0,
        )
        # Collect ALL candidates via uniform exploration (epsilon=1.0, k=5) so both Explorer & Patcher are observed!
        train_suite.collect_counterfactual_data(
            spec=spec,
            ranker=r4_heuristic,
            explorer_factory=_ExplorerMislocalizesUnlessIntervened,
            patcher_factory=_PatcherFollowsExplorer,
            verifier_factory=_VerifierStd,
            hidden_eval_fn=_hidden_pytest,
            selector=EpsilonExplorationSelector(epsilon=1.0, seed=10 + t_idx),
            top_k=5,
            n_control=1,
            n_treatment=1,
            split="train",
            experiment_id="w4_closed_loop",
        )

    # Round 1: Offline Policy Evolution strictly from org/train_calc (excluding org/heldout_calc!)
    evolver = PolicyEvolver(store, min_train_records=4)
    evolver.ensure_baseline_policy_registered()
    cand_v1 = evolver.fit_candidate_policy(
        policy_version="evolved_v1",
        train_repos={"org/train_calc"},
        held_out_repos={"org/heldout_calc"},
        experiment_id="w4_closed_loop",
        objective_mode="recovery_budget",
        l2_alpha=0.2,
        cost_lambda=0.0,
    )
    # Learned treatment head MUST assign positive weight to Explorer & negative weight to Patcher!
    assert cand_v1.metrics["treatment_weights"]["is_role_explorer"] > cand_v1.metrics["treatment_weights"]["is_role_patcher"]

    # Round 2: Frozen evaluation on UNSEEN heldout_repo under strict top_k=1!
    held_proxy = RoleMCPProxy(repo_dir=heldout_repo, store=store, artifacts=arts)
    held_ctrl = DeterministicController(
        store=store, artifacts=arts, checkpoints=ckpts, budget=budget, mcp_proxy=held_proxy,
        repo_dir=heldout_repo, max_patch_attempts=1,
    )
    held_suite = RecoveryBaselineSuite(store=store, controller=held_ctrl)

    held_fail = held_ctrl.run_task(
        task_id="heldout_task_0",
        repo="org/heldout_calc",
        issue_prompt="Fix quad(5) == 20",
        explorer_policy=_ExplorerMislocalizesUnlessIntervened(),
        patcher_policy=_PatcherFollowsExplorer(),
        verifier_policy=_VerifierStd(),
        split="test",
        hidden_eval_fn=_hidden_pytest,
    )
    assert held_fail.run_record.resolved is False
    held_spec = FailedTaskSpec(
        task_id="heldout_task_0",
        repo="org/heldout_calc",
        failed_run_id=held_fail.run_record.run_id,
        branch_id="main",
        issue_prompt="Fix quad(5) == 20",
        first_checkpoint_id=store.list_checkpoints(held_fail.run_record.run_id)[0].checkpoint_id,
    )

    # R4 heuristic (Top-1) picks late Patcher -> FAILS to recover Explorer mislocalization!
    out_r4 = held_suite.recover_under_budget(
        spec=held_spec,
        ranker=r4_heuristic,
        explorer_factory=_ExplorerMislocalizesUnlessIntervened,
        patcher_factory=_PatcherFollowsExplorer,
        verifier_factory=_VerifierStd,
        hidden_eval_fn=_hidden_pytest,
        top_k=1,
    )
    # R5 evolved_v1 (Top-1) picks upstream Explorer -> RECOVERS on unseen held-out repo!
    r5_evolved = LinearPolicyRanker(cand_v1)
    out_r5 = held_suite.recover_under_budget(
        spec=held_spec,
        ranker=r5_evolved,
        explorer_factory=_ExplorerMislocalizesUnlessIntervened,
        patcher_factory=_PatcherFollowsExplorer,
        verifier_factory=_VerifierStd,
        hidden_eval_fn=_hidden_pytest,
        top_k=1,
    )
    assert out_r4.selected_recovered is False
    assert out_r5.selected_recovered is True

    # Promote evolved_v1 using live paired comparison gate & confirm active in SQLite!
    promo = evolver.promote_with_gate(
        cand_v1,
        live_incumbent_outcomes={"heldout_task_0": out_r4.selected_recovered},
        live_candidate_outcomes={"heldout_task_0": out_r5.selected_recovered},
    )
    assert promo.promoted is True
    assert promo.live_comparison is not None and promo.live_comparison.effect_delta == 1.0
    assert store.get_active_policy().policy_version == "evolved_v1"  # type: ignore[union-attr]
