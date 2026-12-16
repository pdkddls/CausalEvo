from __future__ import annotations

from causalevo.evaluation.conformance_test import run_snapshot_conformance_suite


def test_zero_llm_snapshot_conformance_all_invariants() -> None:
    report = run_snapshot_conformance_suite(iterations=5)
    failed = [c for c in report.checks if not c.passed]
    assert report.all_passed, f"Conformance checks failed: {failed}"
    assert len(report.checks) == 10
    assert report.restore_ms_p50 > 0
    assert report.restore_ms_p95 >= report.restore_ms_p50
