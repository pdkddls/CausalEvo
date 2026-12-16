from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from causalevo.attribution.dependency_graph import build_execution_dependency_graph
from causalevo.attribution.interventions import CounterfactualRecoveryRunner
from causalevo.attribution.ranker import CandidateRanker, RankedCandidate
from causalevo.evaluation.metrics import TaskRecoveryOutcome
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.controller import DeterministicController
from causalevo.runtime.role_runner import RolePolicy, RoleStepDecision


@dataclass
class FailedTaskSpec:
    task_id: str
    repo: str
    failed_run_id: str
    branch_id: str
    issue_prompt: str
    first_checkpoint_id: str  # S_0 checkpoint for fair R0 global full retry from clean start


class RecoveryBaselineSuite:
    """Unified R0 / R1 / R2 / R3 / R4 (and W4 R5) budget-constrained recovery harness.

    Invariants:
    1. All methods operate on the EXACT SAME failed trajectories & checkpoint pool.
    2. Ranker/Judge costs + intervention costs + downstream replay costs are ALL charged
       into the same extra budget cap `max_extra_cost_usd` / `max_extra_tokens`.
    3. Reports BOTH Selected Recovery (chosen via public Verifier pass only) and Oracle Recovery.
    """

    def __init__(
        self,
        *,
        store: SQLiteStore,
        controller: DeterministicController,
    ) -> None:
        self.store = store
        self.controller = controller
        self.recovery_runner = CounterfactualRecoveryRunner(store=store, controller=controller)

    def run_r0_global_retry(
        self,
        *,
        spec: FailedTaskSpec,
        explorer_factory: Callable[[], RolePolicy],
        patcher_factory: Callable[[], RolePolicy],
        verifier_factory: Callable[[], RolePolicy],
        hidden_eval_fn: Callable[[Path], bool],
        n_retries: int = 1,
        max_extra_cost_usd: float = 1.0,
    ) -> TaskRecoveryOutcome:
        """R0: Re-execute the entire team workflow from S_0 (global retry)."""
        total_cost = 0.0
        total_tokens = 0
        sel_rec = False
        ora_rec = False

        for idx in range(max(1, n_retries)):
            if total_cost >= max_extra_cost_usd:
                break
            res = self.controller.resume_from_checkpoint(
                spec.first_checkpoint_id,
                explorer_policy=explorer_factory(),
                patcher_policy=patcher_factory(),
                verifier_policy=verifier_factory(),
                branch_name=f"r0_{spec.task_id}_{idx}_{uuid.uuid4().hex[:5]}",
                phase="intervention",
                mode="R0_global_retry",
                hidden_eval_fn=hidden_eval_fn,
            )
            if res.restored_branch is not None:
                res.restored_branch.cleanup()
            total_cost += res.budget_summary.model_cost_usd
            total_tokens += res.budget_summary.total_tokens
            if res.run_record.resolved:
                ora_rec = True
            if res.verdict and res.verdict.decision == "pass" and res.verdict.tests_passed:
                sel_rec = bool(res.run_record.resolved)
                break

        return TaskRecoveryOutcome(
            task_id=spec.task_id,
            method="R0_global_retry",
            selected_recovered=sel_rec,
            oracle_recovered=ora_rec,
            extra_cost_usd=round(total_cost, 8),
            extra_tokens=total_tokens,
        )

    def run_ranker_recovery(
        self,
        *,
        spec: FailedTaskSpec,
        ranker: CandidateRanker,
        explorer_factory: Callable[[], RolePolicy],
        patcher_factory: Callable[[], RolePolicy],
        verifier_factory: Callable[[], RolePolicy],
        hidden_eval_fn: Callable[[Path], bool],
        intervention_override_fn: Callable[[RankedCandidate], RoleStepDecision | None] | None = None,
        top_k: int = 2,
        n_control: int = 1,
        n_treatment: int = 1,
        max_extra_cost_usd: float = 1.0,
    ) -> TaskRecoveryOutcome:
        """Run any ranker (R1 Last, R2 Random, R3 LLMJudge, R4 Graph, R5 Evolved) under budget B."""
        graph = build_execution_dependency_graph(
            self.store, spec.failed_run_id, branch_id=spec.branch_id
        )

        # Measure ranking overhead (e.g. R3 LLM Judge token cost!) before candidate replays
        before_rank_entries = self.store.list_budget_entries(spec.failed_run_id)
        before_rank_cost = sum(e.model_cost_usd for e in before_rank_entries if e.phase == "ranking")
        before_rank_toks = sum(
            e.input_tokens + e.output_tokens for e in before_rank_entries if e.phase == "ranking"
        )

        ranked = ranker.rank(graph)

        after_rank_entries = self.store.list_budget_entries(spec.failed_run_id)
        rank_cost = (
            sum(e.model_cost_usd for e in after_rank_entries if e.phase == "ranking")
            - before_rank_cost
        )
        rank_toks = (
            sum(e.input_tokens + e.output_tokens for e in after_rank_entries if e.phase == "ranking")
            - before_rank_toks
        )

        total_cost = max(0.0, rank_cost)
        total_tokens = max(0, rank_toks)
        sel_rec = False
        ora_rec = False
        best_ctrl: float | None = None
        best_lift: float | None = None

        candidate_set = [c.step_id for c in ranked]
        for cand in ranked[:top_k]:
            if total_cost >= max_extra_cost_usd:
                break
            ev = self.recovery_runner.evaluate_candidate(
                graph=graph,
                candidate=cand,
                candidate_set=candidate_set,
                policy_version=ranker.policy_version,
                explorer_factory=explorer_factory,
                patcher_factory=patcher_factory,
                verifier_factory=verifier_factory,
                intervention_override_fn=intervention_override_fn,
                n_control=n_control,
                n_treatment=n_treatment,
                hidden_eval_fn=hidden_eval_fn,
                cleanup_branches=True,
            )
            # Charge Treatment spend into extra recovery budget (Control tracked separately in ledger!)
            for trt_run in ev.treatment_runs:
                total_cost += trt_run.budget_summary.model_cost_usd
                total_tokens += trt_run.budget_summary.total_tokens

            if best_lift is None or (
                ev.recovery_record.estimated_lift is not None
                and ev.recovery_record.estimated_lift > best_lift
            ):
                best_lift = ev.recovery_record.estimated_lift
                best_ctrl = ev.recovery_record.control_pass_rate

            if ev.oracle_passed:
                ora_rec = True
            # Online early stopping MUST depend ONLY on public Verifier pass (ZERO hidden-test peeking!).
            # If the public Verifier approves a patch that later fails hidden tests, we still stop & accept that outcome.
            if ev.public_selected:
                sel_rec = ev.selected_passed
                break

        return TaskRecoveryOutcome(
            task_id=spec.task_id,
            method=ranker.name,
            selected_recovered=sel_rec,
            oracle_recovered=ora_rec,
            extra_cost_usd=round(total_cost, 8),
            extra_tokens=total_tokens,
            control_pass_rate=best_ctrl,
            estimated_lift=best_lift,
        )
