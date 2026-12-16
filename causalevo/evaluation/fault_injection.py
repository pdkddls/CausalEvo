from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from causalevo.attribution.dependency_graph import build_execution_dependency_graph
from causalevo.attribution.ranker import CandidateRanker
from causalevo.evaluation.metrics import RankingMetrics, compute_ranking_metrics
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.controller import DeterministicController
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
    flipped_to_fail: bool


class FaultInjectionHarness:
    """Controlled single-point fault injection from passing trajectories (Codex Risk C Layer 1).

    NOTE: Synthetic fault injection measures static ranking localization accuracy (Recall@2 / MRR)
    and MUST be reported separately from natural failure recovery (Recovery@B).
    """

    def __init__(self, *, store: SQLiteStore, controller: DeterministicController) -> None:
        self.store = store
        self.controller = controller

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
        ckpt = self.store.get_checkpoint(target_checkpoint_id)
        if ckpt is None:
            raise KeyError(f"Checkpoint not found: {target_checkpoint_id}")

        branch_name = f"fi_{fault_type}_{uuid.uuid4().hex[:6]}"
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
        if cleanup_branch and res.restored_branch is not None:
            res.restored_branch.cleanup()

        root_id = res.run_record.root_run_id or res.run_record.run_id
        gt_step_id = f"st_{root_id}_{branch_name}_{ckpt.step_idx}"
        return InjectedFaultCase(
            case_id=f"case_{uuid.uuid4().hex[:8]}",
            origin_run_id=origin_run_id,
            injected_run_id=res.run_record.run_id,
            branch_id=branch_name,
            fault_type=fault_type,
            ground_truth_role=ckpt.role,
            ground_truth_step_idx=ckpt.step_idx,
            ground_truth_step_id=gt_step_id,
            flipped_to_fail=(res.run_record.resolved is False),
        )

    def evaluate_rankers(
        self,
        cases: list[InjectedFaultCase],
        rankers: list[CandidateRanker],
        *,
        k: int = 2,
    ) -> dict[str, RankingMetrics]:
        """Evaluate multiple rankers on the EXACT same verified Pass->Fail injected fault cases."""
        valid = [c for c in cases if c.flipped_to_fail]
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
