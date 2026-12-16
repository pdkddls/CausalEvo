from __future__ import annotations

import math
from pathlib import Path

import pytest

from causalevo.attribution.dependency_graph import RANKER_FEATURE_NAMES
from causalevo.attribution.policy_evolver import (
    PolicyEvolver,
    _softplus,
    fit_weighted_logistic_l2_detailed,
    fit_weighted_ridge_detailed,
)
from causalevo.core.schemas import PolicySnapshot, RecoveryRecord
from causalevo.memory.store import SQLiteStore


def _feat(explorer: float = 0.0, patcher: float = 1.0, inv_d: float = 1.0) -> dict[str, float]:
    return {
        "inv_dist_to_failure": inv_d,
        "max_path_evidence": 0.85,
        "out_degree_high_ev": 0.33,
        "symptom_severity": 0.0,
        "is_role_explorer": explorer,
        "is_role_patcher": patcher,
        "is_role_verifier": 0.0,
        "relative_pos": 0.2 if explorer else 0.7,
        "remaining_steps_frac": 0.8 if explorer else 0.3,
    }


def _rec(
    rec_id: str,
    *,
    task_id: str = "t1",
    repo: str = "org/train",
    run_id: str = "r1",
    step_idx: int = 1,
    pi: float = 0.5,
    trt: list[bool] | None = None,
    ctrl: list[bool] | None = None,
    feats: dict[str, float] | None = None,
    split: str = "train",
    purpose: str = "offline_collection",
) -> RecoveryRecord:
    trt_vals = trt if trt is not None else [True]
    ctrl_vals = ctrl if ctrl is not None else [False]
    trt_rate = sum(trt_vals) / len(trt_vals)
    ctrl_rate = sum(ctrl_vals) / len(ctrl_vals)
    return RecoveryRecord(
        record_id=rec_id,
        task_id=task_id,
        repo=repo,
        run_id=run_id,
        checkpoint_id=f"ck_{rec_id}",
        role="explorer" if (feats or {}).get("is_role_explorer", 0.0) else "patcher",
        step_idx=step_idx,
        state_hash="h",
        split=split,  # type: ignore[arg-type]
        purpose=purpose,  # type: ignore[arg-type]
        graph_features=feats if feats is not None else _feat(),
        selection_propensity=pi,
        step_conditional_propensity=pi,
        marginal_inclusion_prob=pi,
        control_pass_rate=ctrl_rate,
        treatment_pass_rate=trt_rate,
        raw_control_outcomes=ctrl_vals,
        raw_treatment_outcomes=trt_vals,
        raw_treatment_costs_usd=[0.01] * len(trt_vals),
        hidden_eval_present=True,
        estimated_lift=trt_rate - ctrl_rate,
        cost_usd=0.01,
        label="PositiveEffect" if trt_rate > ctrl_rate else "Inconclusive",
    )


def test_w4_5_store_immutability_single_active_lineage_and_rollback(tmp_path: Path) -> None:
    """Covers Codex P0-05, P0-06, self-loop, missing parent, stale incumbent, and rollback to published-only."""
    store = SQLiteStore(tmp_path / "db.sqlite")
    evolver = PolicyEvolver(store, min_train_records=4)
    base = evolver.ensure_baseline_policy_registered()
    assert base.policy_version == "heuristic_v0"

    # 1. Self-loop rejected at schema level
    with pytest.raises(ValueError, match="Self-loop"):
        PolicySnapshot(
            policy_version="loop_v1",
            parent_version="loop_v1",
            feature_names=list(RANKER_FEATURE_NAMES),
            weights=[0.0] * len(RANKER_FEATURE_NAMES),
        )

    # 2. Missing parent rejected by store; active unchanged
    orphan = PolicySnapshot(
        policy_version="orphan_v1",
        parent_version="does_not_exist",
        feature_names=list(RANKER_FEATURE_NAMES),
        weights=[0.0] * len(RANKER_FEATURE_NAMES),
    )
    with pytest.raises(KeyError, match="Parent policy snapshot"):
        store.save_policy_snapshot(orphan, activate=False)
    assert store.get_active_policy().policy_version == "heuristic_v0"  # type: ignore[union-attr]

    # 3. activate=False MUST force is_active=False even if snapshot arrived with is_active=True (P0-06)
    sneaky = PolicySnapshot(
        policy_version="rejected_v1",
        parent_version="heuristic_v0",
        feature_names=list(RANKER_FEATURE_NAMES),
        weights=[0.1] * len(RANKER_FEATURE_NAMES),
        is_active=True,
    )
    store.save_policy_snapshot(sneaky, activate=False)
    stored_sneaky = store.get_policy("rejected_v1")
    assert stored_sneaky is not None and stored_sneaky.is_active is False
    assert store.get_active_policy().policy_version == "heuristic_v0"  # type: ignore[union-attr]

    # 4. Rollback refuses rolling back to a never-activated/rejected snapshot!
    with pytest.raises(ValueError, match="never published/activated"):
        evolver.rollback_to("rejected_v1")

    # 5. Duplicate policy_version NEVER overwrites active incumbent (P0-05)
    dup = PolicySnapshot(
        policy_version="heuristic_v0",
        feature_names=list(RANKER_FEATURE_NAMES),
        weights=[-99.0] * len(RANKER_FEATURE_NAMES),
    )
    with pytest.raises(ValueError, match="already exists"):
        store.save_policy_snapshot(dup, activate=False)
    active_after = store.get_active_policy()
    assert active_after is not None and active_after.policy_version == "heuristic_v0"
    assert active_after.weights[0] != -99.0

    # 6. Stale expected_incumbent_version rejected!
    v1 = PolicySnapshot(
        policy_version="v1_live",
        parent_version="heuristic_v0",
        feature_names=list(RANKER_FEATURE_NAMES),
        weights=[0.2] * len(RANKER_FEATURE_NAMES),
        train_repos=["org/train"],
    )
    with pytest.raises(RuntimeError, match="Stale incumbent"):
        evolver.promote_with_gate(
            v1,
            live_incumbent_outcomes={"t1": False},
            live_candidate_outcomes={"t1": True},
            expected_incumbent_version="wrong_incumbent",
        )
    assert store.get_active_policy().policy_version == "heuristic_v0"  # type: ignore[union-attr]


def test_w4_5_promotion_gates_p0_01_02_03_04_07(tmp_path: Path) -> None:
    """Covers Codex P0-01 (no-val refused), P0-02 (repo leakage refused), P0-03 (K=1 refused),
    P0-04 (missing feature refused instead of unequal subsets), P0-07 (NaN/empty/unmatched live refused)."""
    store = SQLiteStore(tmp_path / "db.sqlite")
    evolver = PolicyEvolver(store, min_train_records=4)
    evolver.ensure_baseline_policy_registered()

    cand = PolicySnapshot(
        policy_version="cand_v1",
        parent_version="heuristic_v0",
        policy_type="regularized_linear",
        objective_mode="recovery_budget",
        feature_names=list(RANKER_FEATURE_NAMES),
        weights=[0.0, 0.0, 0.0, 0.0, 2.0, -2.0, 0.0, 0.0, 0.0],
        train_record_ids=["tr_1"],
        train_repos=["org/train_repo"],
    )

    # P0-01: Zero validation evidence MUST raise ValueError; active unchanged
    with pytest.raises(ValueError, match="explicit validation evidence"):
        evolver.promote_with_gate(cand)
    assert store.get_active_policy().policy_version == "heuristic_v0"  # type: ignore[union-attr]

    # P0-02: Same repo as train_repos (even with brand new record_ids!) MUST raise ValueError
    same_repo_val = [
        _rec("new_v1", repo="org/train_repo", run_id="vr1", step_idx=1, feats=_feat(explorer=1.0, patcher=0.0)),
        _rec("new_v2", repo="org/train_repo", run_id="vr1", step_idx=2, feats=_feat(explorer=0.0, patcher=1.0), trt=[False]),
    ]
    with pytest.raises(ValueError, match="Validation repo leakage"):
        evolver.promote_with_gate(cand, val_records=same_repo_val)

    # P0-03: K=1 per validation run (zero ranking discrimination) MUST raise ValueError
    k1_val = [
        _rec("k1_a", repo="org/dev_repo", run_id="vr1", step_idx=1, feats=_feat(explorer=1.0, patcher=0.0)),
        _rec("k1_b", repo="org/dev_repo", run_id="vr2", step_idx=1, feats=_feat(explorer=0.0, patcher=1.0)),
    ]
    with pytest.raises(ValueError, match=">= 2 candidates"):
        evolver.promote_with_gate(cand, val_records=k1_val)

    # P0-04: Different feature coverage (missing feature on validation record) MUST raise KeyError
    bad_feat_rec = _rec("mf_1", repo="org/dev_repo", run_id="vr1", step_idx=1, feats={"inv_dist_to_failure": 1.0})
    good_feat_rec = _rec("mf_2", repo="org/dev_repo", run_id="vr1", step_idx=2, feats=_feat())
    with pytest.raises(KeyError, match="missing required features"):
        evolver.promote_with_gate(cand, val_records=[bad_feat_rec, good_feat_rec])

    # P0-07: NaN tolerance, empty live dict, unmatched keys MUST all raise ValueError
    with pytest.raises(ValueError, match="max_allowed_regression"):
        evolver.promote_with_gate(
            cand, live_incumbent_outcomes={"t1": False}, live_candidate_outcomes={"t1": True},
            max_allowed_regression=float("nan"),
        )
    with pytest.raises(ValueError, match="non-empty"):
        evolver.promote_with_gate(cand, live_incumbent_outcomes={}, live_candidate_outcomes={})
    with pytest.raises(ValueError, match="Unmatched task keys"):
        evolver.promote_with_gate(
            cand, live_incumbent_outcomes={"t1": False}, live_candidate_outcomes={"t2": True}
        )

    # Same-version candidate rejected BEFORE modifying active incumbent
    dup_cand = PolicySnapshot(
        policy_version="heuristic_v0",
        feature_names=list(RANKER_FEATURE_NAMES),
        weights=[0.0] * len(RANKER_FEATURE_NAMES),
    )
    with pytest.raises(ValueError, match="already exists"):
        evolver.promote_with_gate(
            dup_cand, live_incumbent_outcomes={"t1": True}, live_candidate_outcomes={"t1": False}
        )
    assert store.get_active_policy().policy_version == "heuristic_v0"  # type: ignore[union-attr]


def test_w4_5_solvers_numerical_gradients_constant_labels_binomial_and_cluster_balancing(
    tmp_path: Path,
) -> None:
    """Covers Codex A1 (binomial equivalence), A3 (exact task cluster equal weight),
    P1-01 (all-0/all-1 constant labels), P1-03 (NaN/Inf/neg weights), P1-05 (ridge exact unpenalized intercept)."""
    # 1. NaN / Inf / negative weights / invalid y rejected (P1-03)
    with pytest.raises(ValueError):
        fit_weighted_logistic_l2_detailed([[float("nan")]], [1.0], [1.0])
    with pytest.raises(ValueError):
        fit_weighted_logistic_l2_detailed([[1.0]], [1.0], [-0.5])
    with pytest.raises(ValueError):
        fit_weighted_logistic_l2_detailed([[1.0]], [1.5], [1.0])
    with pytest.raises(ValueError):
        fit_weighted_ridge_detailed([[1.0]], [float("inf")], [1.0])

    # 2. All-0 and All-1 degenerate logistic labels -> finite smoothed constant model (P1-01)
    fit_all1 = fit_weighted_logistic_l2_detailed(
        [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]
    )
    assert fit_all1.converged is True and fit_all1.degenerate_constant is True
    assert math.isfinite(fit_all1.intercept) and fit_all1.intercept > 0.0
    assert fit_all1.weights == [0.0, 0.0]

    fit_all0 = fit_weighted_logistic_l2_detailed(
        [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
    )
    assert fit_all0.converged is True and fit_all0.degenerate_constant is True
    assert math.isfinite(fit_all0.intercept) and fit_all0.intercept < 0.0

    # 3. Finite-difference gradient check at optimum of fit_weighted_logistic_l2_detailed
    xs = [[0.2, 1.0], [0.8, 0.1], [0.1, 0.9], [0.9, 0.2], [0.5, 0.5], [0.7, 0.3]]
    ys = [0.0, 1.0, 0.0, 1.0, 0.5, 1.0]
    sws = [1.0, 2.0, 1.0, 1.5, 1.0, 0.5]
    alpha = 0.3
    res = fit_weighted_logistic_l2_detailed(xs, ys, sws, l2_alpha=alpha, tol=1e-10)
    assert res.converged is True

    # Verify numerical finite-difference gradient with respect to intercept is ~0 at optimum
    w_sum = sum(sws)
    eps = 1e-6

    def _obj_b(b_val: float) -> float:
        return sum(
            sw * (_softplus(b_val + sum(w * x for w, x in zip(res.weights, r))) - y * (b_val + sum(w * x for w, x in zip(res.weights, r))))
            for r, y, sw in zip(xs, ys, sws)
        ) / w_sum

    fd_b = (_obj_b(res.intercept + eps) - _obj_b(res.intercept - eps)) / (2.0 * eps)
    assert abs(fd_b) < 1e-5

    # 4. Ridge constant labels recover EXACT unpenalized intercept (P1-05)
    r_const = fit_weighted_ridge_detailed(
        [[1.0, 100.0], [2.0, 200.0], [3.0, 300.0]], [5.0, 5.0, 5.0], [1.0, 2.0, 3.0], l2_alpha=10.0
    )
    assert r_const.intercept == pytest.approx(5.0, abs=1e-12)
    assert r_const.weights == pytest.approx([0.0, 0.0], abs=1e-12)

    # 5. Strict within-cluster task balancing (Codex A3 counterexample: Task A pi=1.0 vs Task B pi=0.1)
    store = SQLiteStore(tmp_path / "db.sqlite")
    evolver = PolicyEvolver(store, balance_by_task=True, min_train_records=4)
    recs_a = [_rec(f"a_{i}", task_id="task_A", repo="org/r", pi=1.0) for i in range(10)]
    recs_b = [_rec(f"b_{i}", task_id="task_B", repo="org/r", pi=0.1) for i in range(10)]
    w_diag = evolver.compute_sample_weights_detailed(recs_a + recs_b)
    sum_a = sum(w_diag.weights[:10])
    sum_b = sum(w_diag.weights[10:])
    assert sum_a == pytest.approx(sum_b, rel=1e-9)  # Exact 1:1 task weight equality!

    # Invalid propensity rejected
    with pytest.raises(ValueError, match="marginal_inclusion_prob"):
        evolver.compute_sample_weights_detailed([_rec("bad_pi", pi=0.0)])

    # 6. Binomial likelihood mode matches exact expanded independent trials (Codex A1)
    store_b = SQLiteStore(tmp_path / "db_binom.sqlite")
    evolver_b = PolicyEvolver(store_b, balance_by_task=False, min_train_records=2)
    f1 = _feat(explorer=1.0, patcher=0.0, inv_d=0.6)
    f2 = _feat(explorer=0.0, patcher=1.0, inv_d=1.0)
    # Compact: rec1 has 3 trials [T, T, F], rec2 has 1 trial [F]
    store_b.save_recovery_record(_rec("c1", task_id="t1", run_id="r1", pi=0.5, trt=[True, True, False], feats=f1))
    store_b.save_recovery_record(_rec("c2", task_id="t2", run_id="r2", pi=0.5, trt=[False], feats=f2))
    pol_compact = evolver_b.fit_candidate_policy(
        policy_version="binom_compact", l2_alpha=0.5, trial_weighting="binomial_likelihood"
    )
    # Expanded: 3 separate single-trial records for f1 ([T], [T], [F]) + 1 single-trial record for f2 ([F])
    store_e = SQLiteStore(tmp_path / "db_exp.sqlite")
    evolver_e = PolicyEvolver(store_e, balance_by_task=False, min_train_records=2)
    for idx, ok in enumerate([True, True, False]):
        store_e.save_recovery_record(_rec(f"e1_{idx}", task_id=f"te1_{idx}", run_id="r1", pi=0.5, trt=[ok], feats=f1))
    store_e.save_recovery_record(_rec("e2", task_id="te2", run_id="r2", pi=0.5, trt=[False], feats=f2))
    pol_expanded = evolver_e.fit_candidate_policy(
        policy_version="binom_expanded", l2_alpha=0.5, trial_weighting="candidate_balanced"
    )
    assert pol_compact.weights == pytest.approx(pol_expanded.weights, abs=1e-6)
    assert pol_compact.intercept == pytest.approx(pol_expanded.intercept, abs=1e-6)

    # 7. First-round auto-baseline registration enables direct rollback_to_parent() -> heuristic_v0
    evolver_b.promote_with_gate(
        pol_compact,
        live_incumbent_outcomes={"v1": False},
        live_candidate_outcomes={"v1": True},
    )
    assert pol_compact.parent_version == "heuristic_v0"
    rolled = evolver_b.rollback_to_parent()
    assert rolled.policy_version == "heuristic_v0"
