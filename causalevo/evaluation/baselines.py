from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from causalevo.attribution.dependency_graph import build_execution_dependency_graph
from causalevo.attribution.interventions import (
    CounterfactualRecoveryRunner,
    InterventionEvaluationResult,
)
from causalevo.attribution.ranker import (
    CandidateRanker,
    EpsilonExplorationSelector,
    LLMJudgeRanker,
    RankedCandidate,
)
from causalevo.core.schemas import BudgetLimits
from causalevo.evaluation.budget import BudgetExceededError
from causalevo.evaluation.metrics import RecoveryAttempt, TaskRecoveryOutcome
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.controller import DeterministicController, TeamRunResult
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
    """Unified R0 / R1 / R2 / R3 / R4 (and W4 R5) budget-constrained recovery & data-collection harness.

    W3.5 Codex Hardening (B01-B09 + P0-01/P0-02):
    1. Strictly separates ONLINE recovery (`run_r0_global_retry`, `run_ranker_recovery` / `recover_under_budget`)
       from OFFLINE counterfactual training data collection (`collect_counterfactual_data`).
       - Online recovery runs ZERO Control branches by default and NEVER writes to W4's training table.
       - Offline data collection explicitly writes `split='train', purpose='offline_collection'` with
         exact Top-K marginal inclusion probabilities from `EpsilonExplorationSelector`.
    2. Propagates TRUE remaining USD & token budgets (`extra_budget_limits`) into EVERY forked branch
       AND preflight-checks `LLMJudgeRanker` before making any paid call (B=0 => 0 paid calls).
    3. Records per-attempt cumulative spend (`RecoveryAttempt`) so `compute_recovery_curve` accurately
       evaluates Recovery@B at every cap B without information loss.
    4. Stops online recovery immediately on first `public_selected` (ZERO hidden-test peeking) and aligns
       `estimated_lift` / `control_pass_rate` to the selected candidate (never winner's-curse max).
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

    def _validate_failed_spec(self, spec: FailedTaskSpec) -> None:
        run_rec = self.store.get_run(spec.failed_run_id)
        if run_rec is None:
            raise KeyError(f"Failed run not found: {spec.failed_run_id}")
        ckpt0 = self.store.get_checkpoint(spec.first_checkpoint_id)
        if ckpt0 is None:
            raise KeyError(f"first_checkpoint_id not found: {spec.first_checkpoint_id}")
        if ckpt0.run_id != spec.failed_run_id:
            raise ValueError(
                f"first_checkpoint_id {spec.first_checkpoint_id!r} belongs to {ckpt0.run_id!r}, "
                f"not {spec.failed_run_id!r}"
            )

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
        max_extra_tokens: int = 200_000,
    ) -> TaskRecoveryOutcome:
        """R0: Re-execute the entire team workflow from S_0 under hard USD & token budget caps."""
        if n_retries < 1:
            raise ValueError(f"n_retries must be >= 1, got {n_retries}")
        if max_extra_cost_usd < 0.0 or max_extra_tokens < 0:
            raise ValueError("Budget limits must be >= 0")
        self._validate_failed_spec(spec)

        total_cost = 0.0
        total_tokens = 0
        sel_rec = False
        ora_rec = False
        attempts: list[RecoveryAttempt] = []
        term_reason = "exhausted_retries"

        for idx in range(n_retries):
            rem_usd = max_extra_cost_usd - total_cost
            rem_tok = max_extra_tokens - total_tokens
            if rem_usd <= 0.0 or rem_tok <= 0:
                term_reason = "budget_exhausted"
                break

            branch_lim = BudgetLimits(
                max_cost_usd=rem_usd,
                max_tokens=rem_tok,
                max_wall_clock_seconds=self.controller.budget.limits.max_wall_clock_seconds,
                max_steps=self.controller.budget.limits.max_steps,
            )
            res: TeamRunResult | None = None
            try:
                res = self.controller.resume_from_checkpoint(
                    spec.first_checkpoint_id,
                    explorer_policy=explorer_factory(),
                    patcher_policy=patcher_factory(),
                    verifier_policy=verifier_factory(),
                    branch_name=f"r0_{spec.task_id}_{idx}_{uuid.uuid4().hex[:8]}",
                    phase="intervention",
                    mode="R0_global_retry",
                    hidden_eval_fn=hidden_eval_fn,
                    extra_budget_limits=branch_lim,
                )
            finally:
                if res is not None and res.restored_branch is not None:
                    res.restored_branch.cleanup()

            if res.run_record.status == "error":
                err_detail = str(res.run_record.metadata.get("error", ""))
                if any(tok in err_detail for tok in ("URLError", "SSLError", "SSLEOFError", "LLMHTTPError", "TimeoutError")):
                    raise RuntimeError(
                        f"Transport error during R0 recovery for {spec.task_id}: {err_detail}"
                    )

            total_cost += float(res.budget_summary.model_cost_usd)
            total_tokens += int(res.budget_summary.total_tokens)
            hidden_ok = bool(res.hidden_eval_passed)
            public_ok = bool(
                res.verdict is not None
                and res.verdict.decision == "pass"
                and res.verdict.tests_passed
                and res.run_record.status != "budget_exhausted"
            )
            within_cap = (total_cost <= max_extra_cost_usd + 1e-12) and (
                total_tokens <= max_extra_tokens
            )
            if hidden_ok and within_cap:
                ora_rec = True

            is_selected = bool(public_ok and within_cap)
            attempts.append(
                RecoveryAttempt(
                    attempt_idx=idx,
                    candidate_step_id=None,
                    cumulative_cost_usd=round(total_cost, 8),
                    cumulative_tokens=total_tokens,
                    public_passed=public_ok,
                    hidden_passed=hidden_ok,
                    selected=is_selected,
                )
            )
            if is_selected:
                sel_rec = hidden_ok
                term_reason = "public_selected"
                break
            if res.run_record.status == "budget_exhausted":
                term_reason = "budget_exhausted"
                break

        return TaskRecoveryOutcome(
            task_id=spec.task_id,
            method="R0_global_retry",
            selected_recovered=sel_rec,
            oracle_recovered=ora_rec,
            extra_cost_usd=round(total_cost, 8),
            extra_tokens=total_tokens,
            attempts=tuple(attempts),
            termination_reason=term_reason,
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
        n_control: int = 0,
        n_treatment: int = 1,
        max_extra_cost_usd: float = 1.0,
        max_extra_tokens: int = 200_000,
        persist_eval_records: bool = False,
        experiment_id: str = "",
    ) -> TaskRecoveryOutcome:
        """Online budget-constrained recovery for R1..R5 under hard USD & token caps.

        - Defaults to `n_control=0` and `persist_eval_records=False` so online evaluation NEVER
          runs research-only Control branches and NEVER contaminates W4's training table.
        - Enforces real remaining USD & token budgets on BOTH `LLMJudgeRanker` and every replay branch.
        """
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        if n_control < 0 or n_treatment < 1:
            raise ValueError(f"Invalid n_control={n_control}, n_treatment={n_treatment}")
        if max_extra_cost_usd < 0.0 or max_extra_tokens < 0:
            raise ValueError("Budget limits must be >= 0")
        self._validate_failed_spec(spec)

        graph = build_execution_dependency_graph(
            self.store, spec.failed_run_id, branch_id=spec.branch_id
        )

        total_cost = 0.0
        total_tokens = 0
        research_ctrl_cost = 0.0
        attempts: list[RecoveryAttempt] = []
        sel_rec = False
        ora_rec = False
        selected_ctrl: float | None = None
        selected_lift: float | None = None
        term_reason = "exhausted_candidates"

        if top_k == 0 or max_extra_cost_usd <= 0.0 or max_extra_tokens <= 0:
            return TaskRecoveryOutcome(
                task_id=spec.task_id,
                method=ranker.name,
                selected_recovered=False,
                oracle_recovered=False,
                extra_cost_usd=0.0,
                extra_tokens=0,
                attempts=(),
                termination_reason="budget_exhausted" if top_k > 0 else "top_k_zero",
            )

        # Call ranker with dedicated call-level billing run ID & hard preflight budget cap (B02 / B06)
        rank_bill_id = f"{spec.failed_run_id}__rank_{ranker.name}_{uuid.uuid4().hex[:8]}"
        try:
            if isinstance(ranker, LLMJudgeRanker):
                ranked = ranker.rank(
                    graph,
                    billing_run_id=rank_bill_id,
                    max_cost_usd=max_extra_cost_usd,
                    max_tokens=max_extra_tokens,
                )
                total_cost += float(ranker.last_call_cost_usd)
                total_tokens += int(ranker.last_call_tokens)
            else:
                ranked = ranker.rank(graph)
        except BudgetExceededError:
            return TaskRecoveryOutcome(
                task_id=spec.task_id,
                method=ranker.name,
                selected_recovered=False,
                oracle_recovered=False,
                extra_cost_usd=round(total_cost, 8),
                extra_tokens=total_tokens,
                attempts=(),
                termination_reason="budget_exhausted_ranking",
            )

        # Deduplicate candidates by step_id while preserving ranking order (B09)
        dedup_ranked: list[RankedCandidate] = []
        seen_sids: set[str] = set()
        for c in ranked:
            if c.step_id not in seen_sids:
                seen_sids.add(c.step_id)
                dedup_ranked.append(c)

        candidate_set = [c.step_id for c in dedup_ranked]
        attempt_counter = 0

        for cand in dedup_ranked[:top_k]:
            # Execute one Treatment trial at a time so online early-stopping is strictly immediate (B05)
            stop_all = False
            for t_idx in range(n_treatment):
                rem_usd = max_extra_cost_usd - total_cost
                rem_tok = max_extra_tokens - total_tokens
                if rem_usd <= 0.0 or rem_tok <= 0:
                    term_reason = "budget_exhausted"
                    stop_all = True
                    break

                branch_lim = BudgetLimits(
                    max_cost_usd=rem_usd,
                    max_tokens=rem_tok,
                    max_wall_clock_seconds=self.controller.budget.limits.max_wall_clock_seconds,
                    max_steps=self.controller.budget.limits.max_steps,
                )
                ev = self.recovery_runner.evaluate_candidate(
                    graph=graph,
                    candidate=cand,
                    candidate_set=candidate_set,
                    policy_version=ranker.policy_version,
                    explorer_factory=explorer_factory,
                    patcher_factory=patcher_factory,
                    verifier_factory=verifier_factory,
                    intervention_override_fn=intervention_override_fn,
                    n_control=n_control if t_idx == 0 else 0,
                    n_treatment=1,
                    hidden_eval_fn=hidden_eval_fn,
                    cleanup_branches=True,
                    extra_budget_limits=branch_lim,
                    split="test",
                    purpose="online_eval",
                    experiment_id=experiment_id,
                    persist_record=persist_eval_records,
                )
                for ctrl_run in ev.control_runs:
                    research_ctrl_cost += float(ctrl_run.budget_summary.model_cost_usd)

                trt_run = ev.treatment_runs[0]
                if trt_run.run_record.status == "error":
                    err_detail = str(trt_run.run_record.metadata.get("error", ""))
                    if any(tok in err_detail for tok in ("URLError", "SSLError", "SSLEOFError", "LLMHTTPError", "TimeoutError")):
                        raise RuntimeError(
                            f"Transport error during {ranker.name} recovery for {spec.task_id}: {err_detail}"
                        )
                total_cost += float(trt_run.budget_summary.model_cost_usd)
                total_tokens += int(trt_run.budget_summary.total_tokens)

                within_cap = (total_cost <= max_extra_cost_usd + 1e-12) and (
                    total_tokens <= max_extra_tokens
                )
                hidden_ok = bool(trt_run.hidden_eval_passed)
                public_ok = bool(ev.public_selected)
                is_selected = bool(public_ok and within_cap)

                if hidden_ok and within_cap:
                    ora_rec = True

                attempts.append(
                    RecoveryAttempt(
                        attempt_idx=attempt_counter,
                        candidate_step_id=cand.step_id,
                        cumulative_cost_usd=round(total_cost, 8),
                        cumulative_tokens=total_tokens,
                        public_passed=public_ok,
                        hidden_passed=hidden_ok,
                        selected=is_selected,
                    )
                )
                attempt_counter += 1

                # Online early stopping depends ONLY on public Verifier pass within budget (ZERO hidden peeking!)
                if is_selected:
                    sel_rec = hidden_ok
                    selected_ctrl = ev.recovery_record.control_pass_rate
                    selected_lift = ev.recovery_record.estimated_lift
                    term_reason = "public_selected"
                    stop_all = True
                    break
                if trt_run.run_record.status == "budget_exhausted":
                    term_reason = "budget_exhausted"
                    stop_all = True
                    break
            if stop_all:
                break

        return TaskRecoveryOutcome(
            task_id=spec.task_id,
            method=ranker.name,
            selected_recovered=sel_rec,
            oracle_recovered=ora_rec,
            extra_cost_usd=round(total_cost, 8),
            extra_tokens=total_tokens,
            control_pass_rate=selected_ctrl,
            estimated_lift=selected_lift,
            attempts=tuple(attempts),
            termination_reason=term_reason,
            research_control_cost_usd=round(research_ctrl_cost, 8),
        )

    # Clear alias matching Codex A3.1 three-path architecture
    recover_under_budget = run_ranker_recovery

    def collect_counterfactual_data(
        self,
        *,
        spec: FailedTaskSpec,
        ranker: CandidateRanker,
        explorer_factory: Callable[[], RolePolicy],
        patcher_factory: Callable[[], RolePolicy],
        verifier_factory: Callable[[], RolePolicy],
        hidden_eval_fn: Callable[[Path], bool],
        intervention_override_fn: Callable[[RankedCandidate], RoleStepDecision | None] | None = None,
        selector: EpsilonExplorationSelector | None = None,
        top_k: int = 2,
        n_control: int = 1,
        n_treatment: int = 1,
        split: Literal["train", "val", "test", "smoke"] = "train",
        experiment_id: str = "",
        randomize_arm_order: bool = True,
        pair_seed: int = 42,
    ) -> list[InterventionEvaluationResult]:
        """Dedicated OFFLINE paired Control vs Treatment data collection path for W4 training.

        Writes strictly tagged `purpose='offline_collection'` records with exact Top-K marginal
        inclusion probabilities so W4 never mixes online evaluation logs into training.
        """
        if n_control < 1:
            raise ValueError("Offline counterfactual data collection requires n_control >= 1")
        self._validate_failed_spec(spec)

        graph = build_execution_dependency_graph(
            self.store, spec.failed_run_id, branch_id=spec.branch_id
        )
        ranked = ranker.rank(graph)
        candidate_set = [c.step_id for c in ranked]
        eff_selector = selector or EpsilonExplorationSelector(epsilon=0.25, seed=pair_seed)
        chosen = eff_selector.select_k(
            ranked, k=top_k, run_key=f"{experiment_id}:{spec.task_id}:{spec.failed_run_id}"
        )

        results: list[InterventionEvaluationResult] = []
        for cand in chosen:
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
                split=split,
                purpose="offline_collection",
                experiment_id=experiment_id,
                persist_record=True,
                randomize_arm_order=randomize_arm_order,
                pair_seed=pair_seed,
            )
            results.append(ev)
        return results
