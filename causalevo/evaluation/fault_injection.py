from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from causalevo.attribution.dependency_graph import build_execution_dependency_graph
from causalevo.attribution.ranker import CandidateRanker
from causalevo.evaluation.metrics import RankingMetrics, compute_ranking_metrics
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.controller import DeterministicController, TeamRunResult
from causalevo.runtime.role_runner import RolePolicy, RoleStepDecision


@dataclass
class InjectedFaultCase:
    case_id: str
    origin_run_id: str
    injected_run_id: str
    branch_id: str
    fault_type: str
    ground_truth_role: str
    ground_truth_step_idx: int
    ground_truth_step_id: str
    origin_passed: bool
    flipped_to_fail: bool


class FaultInjectionHarness:
    """Controlled single-point fault injection from verified passing trajectories (Codex Risk C Layer 1).

    W3.5 Codex F01-F05 Fixes:
    - Validates `origin.resolved is True` AND checkpoint ownership before injecting.
    - Reads real executed `gt_step_id = res.overridden_step_id` from Controller and verifies its
      persistence in SQLite (NEVER guesses step_id string format).
    - Cleans up restored branches in `try/finally`.
    - Rejects duplicate ranker names and empty flipped-case sets during evaluation.
    """

    def __init__(self, *, store: SQLiteStore, controller: DeterministicController) -> None:
        self.store = store
        self.controller = controller

    def _checkpoint_belongs_to_origin(self, ckpt_run_id: str, origin_run_id: str) -> bool:
        if ckpt_run_id == origin_run_id:
            return True
        cur = self.store.get_run(origin_run_id)
        seen: set[str] = set()
        while cur is not None and cur.parent_checkpoint_id and cur.run_id not in seen:
            seen.add(cur.run_id)
            p_ckpt = self.store.get_checkpoint(cur.parent_checkpoint_id)
            if p_ckpt is None:
                break
            if p_ckpt.run_id == ckpt_run_id:
                return True
            cur = self.store.get_run(p_ckpt.run_id)
        return False

    def inject_single_point_fault(
        self,
        *,
        origin_run_id: str,
        target_checkpoint_id: str,
        fault_type: str,
        corrupted_decision: RoleStepDecision,
        explorer_policy: RolePolicy,
        patcher_policy: RolePolicy,
        verifier_policy: RolePolicy,
        hidden_eval_fn: Callable[[Path], bool],
        cleanup_branch: bool = True,
    ) -> InjectedFaultCase:
        origin = self.store.get_run(origin_run_id)
        if origin is None:
            raise KeyError(f"Origin run not found: {origin_run_id}")
        if origin.resolved is not True:
            raise ValueError(
                f"Origin run {origin_run_id!r} must be verified passing (resolved=True), "
                f"got resolved={origin.resolved!r}"
            )

        ckpt = self.store.get_checkpoint(target_checkpoint_id)
        if ckpt is None:
            raise KeyError(f"Checkpoint not found: {target_checkpoint_id}")
        if not self._checkpoint_belongs_to_origin(ckpt.run_id, origin_run_id):
            raise ValueError(
                f"Checkpoint {target_checkpoint_id!r} (run={ckpt.run_id!r}) does not belong "
                f"to origin trajectory {origin_run_id!r}"
            )

        branch_name = f"fi_{fault_type}_{uuid.uuid4().hex[:8]}"
        res: TeamRunResult | None = None
        try:
            res = self.controller.resume_from_checkpoint(
                target_checkpoint_id,
                explorer_policy=explorer_policy,
                patcher_policy=patcher_policy,
                verifier_policy=verifier_policy,
                override_first_decision=corrupted_decision,
                branch_name=branch_name,
                phase="baseline",
                mode=f"fault_injected_{fault_type}",
                hidden_eval_fn=hidden_eval_fn,
            )
        finally:
            if cleanup_branch and res is not None and res.restored_branch is not None:
                res.restored_branch.cleanup()

        # F01 Fix: Use actual persisted overridden_step_id reported by Controller!
        gt_step_id = res.overridden_step_id
        if gt_step_id is None:
            raise RuntimeError(
                f"Injected corrupted_decision at checkpoint {target_checkpoint_id!r} was never executed"
            )
        persisted_steps = self.store.list_steps(res.run_record.run_id, branch_id=branch_name)
        step_by_id = {s.step_id: s for s in persisted_steps}
        if gt_step_id not in step_by_id:
            raise RuntimeError(f"Overridden step_id {gt_step_id!r} missing from persisted trace")
        gt_step = step_by_id[gt_step_id]
        if gt_step.role != ckpt.role or gt_step.run_id != res.run_record.run_id:
            raise RuntimeError(
                f"Persisted GT step mismatch: role={gt_step.role!r} vs {ckpt.role!r}, "
                f"run_id={gt_step.run_id!r} vs {res.run_record.run_id!r}"
            )

        flipped = bool(origin.resolved is True and res.hidden_eval_passed is False)
        return InjectedFaultCase(
            case_id=f"case_{uuid.uuid4().hex[:10]}",
            origin_run_id=origin_run_id,
            injected_run_id=res.run_record.run_id,
            branch_id=branch_name,
            fault_type=fault_type,
            ground_truth_role=gt_step.role,
            ground_truth_step_idx=gt_step.step_idx,
            ground_truth_step_id=gt_step_id,
            origin_passed=True,
            flipped_to_fail=flipped,
        )

    def evaluate_rankers(
        self,
        cases: list[InjectedFaultCase],
        rankers: list[CandidateRanker],
        *,
        k: int = 2,
    ) -> dict[str, RankingMetrics]:
        """Evaluate multiple rankers on the EXACT same verified Pass->Fail injected fault cases."""
        names = [r.name for r in rankers]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate ranker names provided: {names}")

        valid = [c for c in cases if c.origin_passed and c.flipped_to_fail]
        if not valid:
            raise ValueError("No verified Pass->Fail flipped fault cases available to evaluate")

        graphs = [
            build_execution_dependency_graph(
                self.store, c.injected_run_id, branch_id=c.branch_id
            )
            for c in valid
        ]
        gt_ids = [c.ground_truth_step_id for c in valid]

        results: dict[str, RankingMetrics] = {}
        for ranker in rankers:
            preds = [[cand.step_id for cand in ranker.rank(g)] for g in graphs]
            results[ranker.name] = compute_ranking_metrics(preds, gt_ids, k=k)
        return results
