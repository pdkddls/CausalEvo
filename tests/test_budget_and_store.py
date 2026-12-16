from __future__ import annotations

import json
from pathlib import Path

import pytest

from causalevo.core.schemas import BudgetLimits, PolicySnapshot, RecoveryRecord, RunRecord
from causalevo.evaluation.budget import BudgetExceededError, BudgetLedger
from causalevo.memory.store import SQLiteStore
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


def test_budget_ledger_accounting_and_hard_cap(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "causalevo.db")
    ledger = BudgetLedger(
        store,
        limits=BudgetLimits(max_tokens=1000, max_cost_usd=0.10, max_steps=5),
    )
    ledger.record(
        run_id="r1",
        step_idx=0,
        role="explorer",
        model_name="deepseek/deepseek-chat",
        input_tokens=400,
        cached_input_tokens=100,
        output_tokens=100,
        sandbox_seconds=1.2,
        wall_clock_seconds=2.5,
    )
    summary = ledger.summary("r1")
    assert summary.total_tokens == 500
    assert summary.remaining_tokens == 500
    assert summary.model_cost_usd > 0
    assert not summary.is_exhausted

    with pytest.raises(BudgetExceededError):
        ledger.record(
            run_id="r1",
            step_idx=1,
            role="patcher",
            model_name="deepseek/deepseek-chat",
            input_tokens=500,
            output_tokens=200,
        )


def test_sqlite_store_policy_rollback_and_jsonl_export(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "causalevo.db")
    store.save_run(RunRecord(run_id="r1", task_id="t1", repo="demo/repo"))
    store.save_recovery_record(
        RecoveryRecord(
            record_id="rec1",
            task_id="t1",
            repo="demo/repo",
            run_id="r1",
            checkpoint_id="ckpt_1",
            role="patcher",
            step_idx=2,
            state_hash="abc",
            symptom_tags=["NO_EFFECTIVE_EDIT"],
            candidate_set=["s1", "s2"],
            selection_propensity=0.5,
            control_pass_rate=0.0,
            treatment_pass_rate=1.0,
            estimated_lift=1.0,
            cost_usd=0.02,
            cost_normalized_utility=50.0,
            label="PositiveEffect",
        )
    )

    p0 = PolicySnapshot(policy_version="heuristic_v0", policy_type="heuristic")
    p1 = PolicySnapshot(
        policy_version="linear_v1",
        parent_version="heuristic_v0",
        policy_type="regularized_linear",
        feature_names=["dep_degree", "symptom_repeat"],
        weights=[0.8, 0.5],
        train_record_ids=["rec1"],
        train_repos=["demo/repo"],
    )
    store.save_policy_snapshot(p0, activate=True)
    store.save_policy_snapshot(p1, activate=True)
    assert store.get_active_policy().policy_version == "linear_v1"

    # One-click rollback to heuristic_v0
    rolled = store.activate_policy("heuristic_v0")
    assert rolled.policy_version == "heuristic_v0"
    assert store.get_active_policy().policy_version == "heuristic_v0"

    out_jsonl = tmp_path / "exports" / "recovery_records.jsonl"
    n = store.export_table_jsonl("recovery_records", out_jsonl)
    assert n == 1
    row = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
    assert row["record_id"] == "rec1"
    assert row["selection_propensity"] == 0.5


def test_artifact_offload_and_line_slice(tmp_path: Path) -> None:
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    big = "\n".join(f"line-{i}" for i in range(200))
    compact, handle = arts.offload_if_large(big, max_chars=200, head_lines=3, tail_lines=3)
    assert handle is not None
    assert handle.uri in compact
    sliced = arts.read_lines(handle.sha256, 10, 12)
    assert "10: line-9" in sliced
    assert "12: line-11" in sliced
