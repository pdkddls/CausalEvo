from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from causalevo.attribution.action_evolver import (
    ActionFamilyPolicy,
    BaselineGuardMetrics,
    DevGateInputV2,
    PairedActionObservation,
    PairedActionPolicyEvolver,
    compute_challenger_posterior,
    evaluate_three_state_dev_gate,
)
from causalevo.attribution.action_families import (
    diagnose_failed_trace,
    reference_action,
    select_second_cascade_action,
)
from causalevo.attribution.dependency_graph import (
    DependencyEdge,
    ExecutionDependencyGraph,
    GraphNode,
)
from causalevo.attribution.ranker import LinearPolicyRanker
from causalevo.core.schemas import (
    Checkpoint,
    PolicySnapshot,
    RunRecord,
    VerificationVerdictV2,
)
from causalevo.evaluation.action_cache import (
    CostAccountingLedger,
    compute_execution_key,
    verify_restoration_equivalence,
)
from causalevo.evaluation.v2_runner import BudgetSplitV2, CausalEvoV2Runner
from causalevo.evaluation.verifier_gate import (
    FrozenReproScript,
    VerifiedCandidateItem,
    compute_verification_reliability_metrics,
    evaluate_two_tier_verification,
    parse_pytest_output,
    run_layer1_deterministic_gate,
    select_best_verified_candidate,
)
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


def _init_mini_git_repo(repo_dir: Path, files: dict[str, str]) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = repo_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo_dir), check=True, capture_output=True, text=True
    ).stdout.strip()
    return head


def test_a1_anchor_evidence_first_and_no_verifier_fallback(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "test.db")
    run_id = "run_a1_anchor"
    store.save_run(RunRecord(run_id=run_id, task_id="t1", repo="org/repo", status="failed"))

    def _mk_ckpt(cid: str, step_idx: int, role: str, ws_hash: str) -> None:
        store.save_checkpoint(
            Checkpoint(
                checkpoint_id=cid,
                run_id=run_id,
                step_idx=step_idx,
                role=role,
                image_digest="local",
                source_repo_path=str(tmp_path),
                base_commit="abc123",
                workspace_tree_oid="oid_" + ws_hash,
                real_index_tree_oid="oid_" + ws_hash,
                pinned_ref="refs/test/" + cid,
                workspace_content_hash=ws_hash,
                fsm_state={"stage": role, "step_idx": step_idx, "issue_prompt": "fix bug"},
            )
        )

    _mk_ckpt("c0", 0, "explorer", "ws0")
    _mk_ckpt("c8", 8, "patcher", "ws1")
    _mk_ckpt("c14", 14, "patcher", "ws2")
    _mk_ckpt("c20", 20, "verifier", "ws3")

    # Case 1: s8 writes core.py (HIGH-EVIDENCE linked to failure s20), s14 writes helper.py (NOT linked).
    # Evidence-first contract MUST pick s8 even though s14 is more recent!
    g = ExecutionDependencyGraph(
        run_id=run_id,
        branch_id="main",
        nodes={
            "s0": GraphNode(step_id="s0", step_idx=0, role="explorer", checkpoint_id="c0", action_type="mcp_tool"),
            "s8": GraphNode(
                step_id="s8",
                step_idx=8,
                role="patcher",
                checkpoint_id="c8",
                action_type="mcp_tool",
                written_files={"src/core.py"},
            ),
            "s14": GraphNode(
                step_id="s14",
                step_idx=14,
                role="patcher",
                checkpoint_id="c14",
                action_type="mcp_tool",
                written_files={"src/helper.py"},
            ),
            "s20": GraphNode(step_id="s20", step_idx=20, role="verifier", checkpoint_id="c20", action_type="mcp_tool"),
        },
        ordered_step_ids=["s0", "s8", "s14", "s20"],
        edges=[
            DependencyEdge(
                src_step_id="s8",
                dst_step_id="s20",
                edge_kind="write_to_test",
                evidence_level="write_after_read",
                weight=0.85,
            )
        ],
        terminal_anchors=["s20"],
    )

    surviving_diff = (
        "diff --git a/src/core.py b/src/core.py\n+++ b/src/core.py\n+x = 1\n"
        "diff --git a/src/helper.py b/src/helper.py\n+++ b/src/helper.py\n+y = 2\n"
    )
    diag = diagnose_failed_trace(
        store=store, graph=g, s0_checkpoint_id="c0", final_patch_diff=surviving_diff
    )
    assert diag.bucket == "repairable"
    assert diag.has_effective_write is True
    assert diag.multi_write_edits is True
    assert diag.has_high_ev_write_path is True
    assert diag.a1_anchor is not None
    assert diag.a1_anchor.step_idx == 8
    assert diag.a1_anchor.linked_high_evidence is True
    assert "A1_write_local_repair" in diag.legal_actions

    # Case 2: Zero surviving source diff -> strictly restart_only, NO fallback to verifier s20!
    diag_zero = diagnose_failed_trace(
        store=store, graph=g, s0_checkpoint_id="c0", final_patch_diff=""
    )
    assert diag_zero.bucket == "restart_only"
    assert diag_zero.a1_anchor is None
    assert diag_zero.legal_actions == ("A0_clean_restart", "A2_failure_aware_restart")
    assert reference_action(diag_zero.bucket) == "A0_clean_restart"

    # Case 3: Shared heterogeneous second-action cascade rule
    assert (
        select_second_cascade_action(
            "A1_write_local_repair",
            legal_actions=diag.legal_actions,
            remaining_usd=0.015,
            remaining_tokens=40_000,
        )
        == "A0_clean_restart"
    )
    assert (
        select_second_cascade_action(
            "A0_clean_restart",
            legal_actions=diag_zero.legal_actions,
            remaining_usd=0.015,
            remaining_tokens=40_000,
        )
        == "A2_failure_aware_restart"
    )
    # Insufficient budget returns None
    assert (
        select_second_cascade_action(
            "A0_clean_restart",
            legal_actions=diag_zero.legal_actions,
            remaining_usd=0.001,
            remaining_tokens=40_000,
        )
        is None
    )


def test_paired_dirichlet_shrinkage_and_anti_verifier_training_guard(tmp_path: Path) -> None:
    # Codex Pitfall #2: Reject training on non-train_oracle labels
    with pytest.raises(ValueError, match="train_oracle"):
        PairedActionObservation(
            task_id="t1",
            repo="r1",
            bucket="restart_only",
            reference_action="A0_clean_restart",
            challenger_action="A2_failure_aware_restart",
            ref_oracle_passed=False,
            challenger_oracle_passed=True,
            ref_cost_usd=0.012,
            challenger_cost_usd=0.012,
            label_source="online_verifier",  # type: ignore[arg-type]
        )

    store = SQLiteStore(tmp_path / "evolver.db")
    evolver = PairedActionPolicyEvolver(store, beta=0.1, prior_strength=6.0, min_tasks=5, min_discordant=2)

    # Small sample (n=3 < min_tasks=5) MUST stay on structural prior R6 (policy_change_rate == 0)
    small_obs = [
        PairedActionObservation(
            task_id=f"s_{i}",
            repo="org/r",
            bucket="restart_only",
            reference_action="A0_clean_restart",
            challenger_action="A2_failure_aware_restart",
            ref_oracle_passed=False,
            challenger_oracle_passed=True,
            ref_cost_usd=0.014,
            challenger_cost_usd=0.014,
        )
        for i in range(3)
    ]
    rev_small = evolver.fit_candidate_revision(policy_version="rev_small", observations=small_obs)
    assert rev_small.policy_change_rate == 0.0
    assert rev_small.prior_override_count == 0
    assert rev_small.new_decisions["restart_only"] == "A0_clean_restart"

    # Strong paired evidence (N=6, W=5, T=1, L=0, identical cost) cleanly overrides R6 on restart_only!
    strong_obs = [
        PairedActionObservation(
            task_id=f"t_{i}",
            repo="org/r",
            bucket="restart_only",
            reference_action="A0_clean_restart",
            challenger_action="A2_failure_aware_restart",
            ref_oracle_passed=False,
            challenger_oracle_passed=(i < 5),
            ref_cost_usd=0.015,
            challenger_cost_usd=0.015,
            ref_execution_key=f"ek_r_{i}",
            challenger_execution_key=f"ek_c_{i}",
        )
        for i in range(6)
    ]
    st = compute_challenger_posterior(
        strong_obs,
        bucket="restart_only",
        challenger_action="A2_failure_aware_restart",
        beta=0.1,
        prior_strength=6.0,
    )
    assert st.wins == 5 and st.ties == 1 and st.losses == 0
    assert abs(st.posterior_delta_p - (5.0 / 12.0)) < 1e-6
    assert abs(st.posterior_delta_c - 0.0) < 1e-6
    assert st.prob_gain_positive >= 0.90
    assert st.eligible_to_override is True

    rev_strong = evolver.fit_candidate_revision(policy_version="rev_strong", observations=strong_obs)
    assert rev_strong.new_decisions["restart_only"] == "A2_failure_aware_restart"
    assert rev_strong.new_decisions["repairable"] == "A1_write_local_repair"
    assert rev_strong.prior_override_count == 1
    assert rev_strong.policy_change_rate == 0.5
    pol = ActionFamilyPolicy(rev_strong)
    assert (
        pol.choose_first_action("restart_only", ("A0_clean_restart", "A2_failure_aware_restart"))
        == "A2_failure_aware_restart"
    )


def test_three_state_dev_promotion_gate_exact_precedence() -> None:
    # 1. Reproduces our real v1 Dev bug (0/3 vs 0/3, 14.7x cost) -> MUST be REJECT_DOMINATED!
    rep_v1_bug = evaluate_three_state_dev_gate(
        DevGateInputV2(
            complete_paired_eval=True,
            n_tasks=3,
            wins=0,
            losses=0,
            ties=3,
            incumbent_successes=0,
            candidate_successes=0,
            incumbent_total_cost_usd=0.0011,
            candidate_total_cost_usd=0.0162,
            new_false_recoveries=0,
        )
    )
    assert rep_v1_bug.decision == "REJECT_DOMINATED"
    assert rep_v1_bug.promoted is False

    # 2. Both 0 successes even with 90% cost savings -> MUST NOT promote!
    rep_zero = evaluate_three_state_dev_gate(
        DevGateInputV2(
            complete_paired_eval=True,
            n_tasks=5,
            wins=0,
            losses=0,
            ties=5,
            incumbent_successes=0,
            candidate_successes=0,
            incumbent_total_cost_usd=0.050,
            candidate_total_cost_usd=0.005,
            new_false_recoveries=0,
        )
    )
    assert rep_zero.decision == "INSUFFICIENT_EVIDENCE"
    assert rep_zero.reason_code == "zero_recovery_on_both_sides"
    assert rep_zero.promoted is False

    # 3. Any new false recovery -> REJECT_DOMINATED even with +2 wins!
    rep_fr = evaluate_three_state_dev_gate(
        DevGateInputV2(
            complete_paired_eval=True,
            n_tasks=6,
            wins=2,
            losses=0,
            ties=4,
            incumbent_successes=1,
            candidate_successes=3,
            incumbent_total_cost_usd=0.06,
            candidate_total_cost_usd=0.06,
            new_false_recoveries=1,
        )
    )
    assert rep_fr.decision == "REJECT_DOMINATED"
    assert rep_fr.reason_code == "safety_new_false_recoveries"

    # 4. Strict dominance by baseline guard R0 -> REJECT_DOMINATED!
    rep_guard = evaluate_three_state_dev_gate(
        DevGateInputV2(
            complete_paired_eval=True,
            n_tasks=6,
            wins=2,
            losses=0,
            ties=4,
            incumbent_successes=0,
            candidate_successes=2,
            incumbent_total_cost_usd=0.06,
            candidate_total_cost_usd=0.065,
            new_false_recoveries=0,
            baseline_guards=(
                BaselineGuardMetrics(
                    baseline_name="R0@1",
                    baseline_recovery_count=3,
                    baseline_total_cost_usd=0.060,
                    candidate_recovery_count=2,
                    candidate_total_cost_usd=0.065,
                ),
            ),
        )
    )
    assert rep_guard.decision == "REJECT_DOMINATED"
    assert rep_guard.reason_code == "failed_baseline_guard"

    # 5. Valid exploratory promotion: +2 wins, cost_ratio <= 1.25, guards pass
    rep_ok = evaluate_three_state_dev_gate(
        DevGateInputV2(
            complete_paired_eval=True,
            n_tasks=6,
            wins=2,
            losses=0,
            ties=4,
            incumbent_successes=1,
            candidate_successes=3,
            incumbent_total_cost_usd=0.060,
            candidate_total_cost_usd=0.066,
            new_false_recoveries=0,
            baseline_guards=(
                BaselineGuardMetrics("R0@1", 2, 0.080, 3, 0.066),
                BaselineGuardMetrics("R6@1", 1, 0.060, 3, 0.066),
            ),
        )
    )
    assert rep_ok.decision == "PROMOTE_EXPLORATORY"
    assert rep_ok.promoted is True

    # 6. Valid equal-recovery >=20% cost saving promotion (requires incumbent_successes > 0!)
    rep_save = evaluate_three_state_dev_gate(
        DevGateInputV2(
            complete_paired_eval=True,
            n_tasks=6,
            wins=1,
            losses=1,
            ties=4,
            incumbent_successes=2,
            candidate_successes=2,
            incumbent_total_cost_usd=0.100,
            candidate_total_cost_usd=0.075,
            new_false_recoveries=0,
        )
    )
    assert rep_save.decision == "PROMOTE_EXPLORATORY"
    assert rep_save.reason_code == "exploratory_equal_recovery_cost_reduction"


def test_two_tier_verifier_gate_no_hard_veto_on_llm_repro_failure(tmp_path: Path) -> None:
    # Build real tiny Base (buggy) and Candidate (fixed) repos
    base_dir = tmp_path / "base_repo"
    cand_dir = tmp_path / "cand_repo"
    _init_mini_git_repo(base_dir, {"pkg.py": "def fn(x):\n    return 0 if x is None else x\n"})
    _init_mini_git_repo(cand_dir, {"pkg.py": "def fn(x):\n    return -1 if x is None else x\n"})
    diff_ok = "diff --git a/pkg.py b/pkg.py\n+++ b/pkg.py\n-    return 0 if x is None else x\n+    return -1 if x is None else x\n"

    # Layer 1 checks: empty diff -> REJECTED; 0 collected -> INCONCLUSIVE (NEVER REJECTED!)
    l1_empty, r_empty, _ = run_layer1_deterministic_gate(patch_diff="")
    assert l1_empty == "REJECTED" and r_empty == "no_effective_source_diff"

    pt_zero = parse_pytest_output("collected 0 items\nno tests ran in 0.01s", 5)
    l1_zero, r_zero, _ = run_layer1_deterministic_gate(patch_diff=diff_ok, candidate_pytest=pt_zero)
    assert l1_zero == "INCONCLUSIVE" and r_zero == "pytest_collected_zero"

    pt_pass = parse_pytest_output("collected 3 items\n3 passed in 0.02s", 0)

    # Layer 2a: Valid frozen repro fails reproducibly on Base and passes on Candidate -> VERIFIED_PROXY + early stop!
    good_repro = FrozenReproScript.from_code(
        "import pkg\nprint('CAUSALEVO_ASSERTION_REACHED')\nassert pkg.fn(None) == -1\n"
    )
    v_good = evaluate_two_tier_verification(
        patch_diff=diff_ok,
        candidate_repo_dir=cand_dir,
        base_repo_dir=base_dir,
        candidate_pytest=pt_pass,
        frozen_repro=good_repro,
    )
    assert v_good.status == "VERIFIED_PROXY"
    assert v_good.can_early_stop is True

    # Layer 2b: Over-specified LLM repro script fails on BOTH Base and valid Candidate -> MUST be UNVERIFIED (NO hard REJECT!)
    overspec_repro = FrozenReproScript.from_code(
        "import pkg\nprint('CAUSALEVO_ASSERTION_REACHED')\nassert pkg.fn(None) == -1 and pkg.fn('') == -1\n"
    )
    v_over = evaluate_two_tier_verification(
        patch_diff=diff_ok,
        candidate_repo_dir=cand_dir,
        base_repo_dir=base_dir,
        candidate_pytest=pt_pass,
        frozen_repro=overspec_repro,
    )
    assert v_over.status == "UNVERIFIED"
    assert v_over.reason_code == "repro_target_still_failing"
    assert v_over.can_early_stop is False

    # Candidate selection ordering & ABSTAIN
    v_clean_unver = VerificationVerdictV2(status="UNVERIFIED", reason_code="layer1_pass_no_repro", layer1_status="PASS")
    v_rej = VerificationVerdictV2(status="REJECTED", reason_code="no_effective_source_diff", layer1_status="REJECTED")
    picked = select_best_verified_candidate(
        [
            VerifiedCandidateItem("c_neg", 0, v_over, hidden_passed=False),
            VerifiedCandidateItem("c_clean", 1, v_clean_unver, hidden_passed=True),
        ]
    )
    assert picked is not None and picked.candidate_id == "c_clean"
    assert select_best_verified_candidate([VerifiedCandidateItem("c_r", 0, v_rej)]) is None

    rel = compute_verification_reliability_metrics([(v_good, True, True), (v_rej, False, True)])
    assert rel.false_recovery_rate == 0.0
    assert rel.false_reject_rate == 0.5
    assert rel.verification_coverage == 0.5


def test_execution_key_invariants_restoration_equivalence_and_cost_ledger(tmp_path: Path) -> None:
    # 1. Execution key invariants (Codex Pitfall #3)
    base_kw = dict(
        task_id="t1",
        repo="org/repo",
        base_commit="abc",
        checkpoint_state_hash="csh",
        workspace_hash="wsh",
        rendered_messages_hash="rmh",
        tool_schema_hash="tsh",
        model_wire_id="deepseek-chat",
        sampling_config={"temperature": 0.0},
        budget_usd_cap=0.018,
        budget_token_cap=75_000,
    )
    k_rep0 = compute_execution_key(**base_kw, replicate_id=0)
    k_rep1 = compute_execution_key(**base_kw, replicate_id=1)
    k_diff_bud = compute_execution_key(**{**base_kw, "budget_token_cap": 90_000}, replicate_id=0)
    assert k_rep0 != k_rep1
    assert k_rep0 != k_diff_bud

    # 2. Logical cost != 0 on cache hit while physical API spend == 0
    ledger = CostAccountingLedger()
    ledger.record_execution(method="R0@1", logical_cost_usd=0.015, logical_tokens=50_000, cache_hit=False)
    ledger.record_execution(method="R6@1", logical_cost_usd=0.015, logical_tokens=50_000, cache_hit=True)
    s = ledger.summary()
    assert s["logical_policy_cost_usd"]["R0@1"] == 0.015
    assert s["logical_policy_cost_usd"]["R6@1"] == 0.015
    assert s["physical_api_spend_usd"] == 0.015
    assert s["cache_hits"] == 1 and s["cache_misses"] == 1

    # 3. Restoration equivalence check (Codex Pitfall #1)
    repo_dir = tmp_path / "repo"
    _init_mini_git_repo(repo_dir, {"a.py": "x = 1\n"})
    store = SQLiteStore(tmp_path / "restore.db")
    artifacts = ContentAddressedArtifactStore(tmp_path / "artifacts")
    cm = CheckpointManager(store, artifacts, tmp_path / "branches")
    ckpt = cm.capture_pre_action(
        repo_dir=repo_dir,
        run_id="r1",
        step_idx=0,
        role="explorer",
        message_prefix=[{"role": "user", "content": "issue"}],
        authorized_artifacts_by_role={"explorer": ["sha1"]},
        fsm_state={"stage": "explorer", "step_idx": 0},
    )
    restored = cm.restore_to_branch(ckpt.checkpoint_id)
    try:
        eq_ok = verify_restoration_equivalence(
            ckpt, restored, [{"role": "user", "content": "issue"}], {"explorer": ["sha1"]}
        )
        assert eq_ok.passed is True
        eq_leak = verify_restoration_equivalence(
            ckpt,
            restored,
            [{"role": "user", "content": "issue"}, {"role": "assistant", "content": "FUTURE_LEAK"}],
            {"explorer": ["sha1"]},
        )
        assert eq_leak.passed is False and not eq_leak.messages_matches
    finally:
        restored.cleanup()

    # 4. Normalized budget scale on LinearPolicyRanker
    snap = PolicySnapshot(
        policy_version="test_norm",
        policy_type="regularized_linear",
        objective_mode="recovery_budget",
        feature_names=["x"],
        weights=[0.0],
        intercept=0.0,
        cost_weights=[0.0],
        cost_intercept=0.01,
        cost_lambda=0.2,
    )
    raw_ranker = LinearPolicyRanker(snap, budget_scale_usd=1.0)
    norm_ranker = LinearPolicyRanker(snap, budget_scale_usd=0.04)
    assert abs(raw_ranker.predict_components({"x": 0.0})["score"] - (0.5 - 0.002)) < 1e-6
    assert abs(norm_ranker.predict_components({"x": 0.0})["score"] - (0.5 - 0.05)) < 1e-6


def test_v2_runner_end_to_end_3x2_matrix_simulated(tmp_path: Path) -> None:
    from causalevo.evaluation.task_suite import get_default_benchmark_tasks

    all_tasks = get_default_benchmark_tasks()
    mini_tasks = [
        next(t for t in all_tasks if t.split == "train"),
        next(t for t in all_tasks if t.split == "dev"),
        next(t for t in all_tasks if t.split == "heldout"),
    ]
    runner = CausalEvoV2Runner(
        output_dir=tmp_path / "v2_sim",
        mode="simulated",
        tasks=mini_tasks,
        experiment_id="sim_v2_e2e",
        budget_split=BudgetSplitV2.from_total(total_usd=0.04, total_tokens=160_000),
        min_train_tasks=1,
        min_discordant=1,
        min_prob_positive=0.60,
    )
    rep = runner.run_full_v2_benchmark(n_variance_spot_checks=1)
    assert set(rep.heldout_method_summary.keys()) == {
        "R0@1",
        "R6@1",
        "R5v2@1",
        "R0@2",
        "R6_cascade@2",
        "R7_evolved@2",
    }
    assert len(rep.causal_contrasts) == 6
    assert rep.cost_accounting["cache_hits"] > 0
    assert (tmp_path / "v2_sim" / "v2_benchmark_report.json").exists()
    assert (tmp_path / "v2_sim" / "v2_benchmark_summary.md").exists()
    for task_row in rep.heldout_method_summary["R0@2"]["per_task"]:
        assert len(task_row["actions"]) == 2
        assert task_row["actions"] == ["A0_clean_restart", "A0_clean_restart"]
