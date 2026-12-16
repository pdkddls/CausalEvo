from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

from causalevo.attribution.dependency_graph import ExecutionDependencyGraph
from causalevo.attribution.ranker import RankedCandidate
from causalevo.core.schemas import RecoveryRecord
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.context_manager import CompiledContext
from causalevo.runtime.controller import DeterministicController, TeamRunResult
from causalevo.runtime.role_runner import RolePolicy, RoleStepDecision

# Fixed role -> structured Oracle-free intervention operator mapping (frozen in v1 per Codex R2)
ROLE_INTERVENTION_TEMPLATES: dict[str, dict[str, str]] = {
    "explorer": {
        "operator_name": "competing_localization_hypothesis",
        "instruction": (
            "Using ONLY the issue, current repository state, and observations visible before this step, "
            "propose a competing localization hypothesis that could falsify your prior assumption and "
            "perform one targeted read-only search or AST outline check."
        ),
    },
    "patcher": {
        "operator_name": "minimal_invariant_patch",
        "instruction": (
            "Using ONLY information visible before this step, abandon the previous patch direction, "
            "identify the invariant that must hold, and apply a minimal localized edit."
        ),
    },
    "verifier": {
        "operator_name": "independent_boundary_check",
        "instruction": (
            "Using ONLY the issue and deterministic git diff, check uncovered edge cases and execute "
            "pytest before issuing an objective VerifyVerdict."
        ),
    },
}


class InterventionPromptWrapper:
    """Wraps a base RolePolicy to prepend a role-specific Oracle-free intervention instruction on turn 0."""

    def __init__(self, base_policy: RolePolicy, *, role: str) -> None:
        self.base_policy = base_policy
        self.role = role
        spec = ROLE_INTERVENTION_TEMPLATES.get(
            role,
            {"operator_name": "generic_alternative", "instruction": "Try an alternative valid action."},
        )
        self.operator_name = spec["operator_name"]
        self.instruction = spec["instruction"]
        self._applied = False

    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        if not self._applied:
            self._applied = True
            augmented_messages = list(compiled.messages)
            augmented_messages.append(
                {
                    "role": "user",
                    "content": f"[ORACLE-FREE INTERVENTION: {self.operator_name}]\n{self.instruction}",
                }
            )
            patched_ctx = CompiledContext(
                role=compiled.role,
                messages=augmented_messages,
                metrics=compiled.metrics,
                referenced_artifacts=list(compiled.referenced_artifacts),
            )
            return self.base_policy.decide(patched_ctx, local_turn)
        return self.base_policy.decide(compiled, local_turn)


@dataclass
class InterventionEvaluationResult:
    candidate: RankedCandidate
    recovery_record: RecoveryRecord
    control_runs: list[TeamRunResult] = field(default_factory=list)
    treatment_runs: list[TeamRunResult] = field(default_factory=list)
    public_selected: bool = False  # True iff Verifier publicly issued pass (online stopping signal ONLY)
    selected_passed: bool = False  # True iff the publicly selected candidate also passed hidden_eval_fn
    oracle_passed: bool = False  # Any treatment run passed hidden_eval_fn (upper bound only)


class CounterfactualRecoveryRunner:
    """Executes paired Control vs Treatment counterfactual continuations from Checkpoint S_{t-1}.

    Computes:
        Delta_t^(q) = treatment_pass_rate - control_pass_rate
        U_t         = Delta_t^(q) / max(treatment_cost_usd, 1e-6)

    Labels strictly follow honest causal evidence:
        PositiveEffect  : treatment_pass_rate > control_pass_rate
        Recovered       : treatment_pass_rate > 0 and treatment_pass_rate <= control_pass_rate
        Inconclusive    : treatment_pass_rate == 0
    """

    def __init__(
        self,
        *,
        store: SQLiteStore,
        controller: DeterministicController,
    ) -> None:
        self.store = store
        self.controller = controller

    def evaluate_candidate(
        self,
        *,
        graph: ExecutionDependencyGraph,
        candidate: RankedCandidate,
        candidate_set: list[str],
        policy_version: str,
        explorer_factory: Callable[[], RolePolicy],
        patcher_factory: Callable[[], RolePolicy],
        verifier_factory: Callable[[], RolePolicy],
        intervention_override_fn: Callable[[RankedCandidate], RoleStepDecision | None] | None = None,
        n_control: int = 1,
        n_treatment: int = 1,
        hidden_eval_fn: Callable[[Path], bool] | None = None,
        cleanup_branches: bool = True,
    ) -> InterventionEvaluationResult:
        orig_run = self.store.get_run(graph.run_id)
        if orig_run is None:
            raise KeyError(f"Original run not found: {graph.run_id}")
        ckpt = self.store.get_checkpoint(candidate.checkpoint_id)
        if ckpt is None:
            raise KeyError(f"Checkpoint not found: {candidate.checkpoint_id}")

        node = graph.nodes[candidate.step_id]
        op_spec = ROLE_INTERVENTION_TEMPLATES.get(
            candidate.role, {"operator_name": "generic_alternative"}
        )

        # 1. Control replays (keep original role policy, NO intervention)
        control_runs: list[TeamRunResult] = []
        for idx in range(max(0, n_control)):
            res = self.controller.resume_from_checkpoint(
                candidate.checkpoint_id,
                explorer_policy=explorer_factory(),
                patcher_policy=patcher_factory(),
                verifier_policy=verifier_factory(),
                override_first_decision=None,
                branch_name=f"ctrl_{candidate.step_idx}_{idx}_{uuid.uuid4().hex[:5]}",
                phase="control",
                mode="control_replay",
                hidden_eval_fn=hidden_eval_fn,
            )
            control_runs.append(res)
            if cleanup_branches and res.restored_branch is not None:
                res.restored_branch.cleanup()

        # 2. Treatment replays (apply role-specific Oracle-free intervention at step S_{t-1})
        treatment_runs: list[TeamRunResult] = []
        selected_candidates: list[TeamRunResult] = []
        for idx in range(max(1, n_treatment)):
            exp_p = explorer_factory()
            pat_p = patcher_factory()
            ver_p = verifier_factory()
            override = intervention_override_fn(candidate) if intervention_override_fn else None

            if override is None:
                if candidate.role == "explorer":
                    exp_p = InterventionPromptWrapper(exp_p, role="explorer")
                elif candidate.role == "patcher":
                    pat_p = InterventionPromptWrapper(pat_p, role="patcher")
                elif candidate.role == "verifier":
                    ver_p = InterventionPromptWrapper(ver_p, role="verifier")

            res = self.controller.resume_from_checkpoint(
                candidate.checkpoint_id,
                explorer_policy=exp_p,
                patcher_policy=pat_p,
                verifier_policy=ver_p,
                override_first_decision=override,
                branch_name=f"trt_{candidate.step_idx}_{idx}_{uuid.uuid4().hex[:5]}",
                phase="intervention",
                mode="counterfactual_intervention",
                hidden_eval_fn=hidden_eval_fn,
            )
            treatment_runs.append(res)
            # Publicly selectable ONLY if independent Verifier observed passing pytest & issued pass!
            if res.verdict is not None and res.verdict.decision == "pass" and res.verdict.tests_passed:
                selected_candidates.append(res)
            if cleanup_branches and res.restored_branch is not None:
                res.restored_branch.cleanup()

        ctrl_rate: float | None = None
        if control_runs:
            ctrl_rate = sum(1 for r in control_runs if r.run_record.resolved) / float(len(control_runs))
        trt_rate = sum(1 for r in treatment_runs if r.run_record.resolved) / float(len(treatment_runs))

        trt_cost = sum(r.budget_summary.model_cost_usd for r in treatment_runs) / float(len(treatment_runs))
        lift: float | None = round(trt_rate - ctrl_rate, 6) if ctrl_rate is not None else None
        utility: float | None = round(lift / max(trt_cost, 1e-6), 4) if lift is not None else None

        # Honest causal labeling: PositiveEffect STRICTLY requires Control replay showing trt_rate > ctrl_rate!
        label: Literal["Suspected", "Recovered", "PositiveEffect", "Inconclusive"]
        if ctrl_rate is not None and trt_rate > ctrl_rate:
            label = "PositiveEffect"
        elif trt_rate > 0.0:
            label = "Recovered"
        else:
            label = "Inconclusive"

        # Selected Recovery@K: online selection depends ONLY on public Verifier pass (ZERO hidden-test peeking!)
        public_selected = bool(selected_candidates)
        selected_passed = bool(selected_candidates and selected_candidates[0].run_record.resolved)
        oracle_passed = any(bool(r.run_record.resolved) for r in treatment_runs)

        rec = RecoveryRecord(
            record_id=f"rec_{uuid.uuid4().hex[:10]}",
            task_id=orig_run.task_id,
            repo=orig_run.repo,
            run_id=graph.run_id,
            checkpoint_id=candidate.checkpoint_id,
            role=candidate.role,
            step_idx=candidate.step_idx,
            state_hash=ckpt.workspace_content_hash,
            symptom_tags=sorted(node.symptom_tags | graph.run_symptoms),
            graph_features=dict(candidate.features),
            candidate_set=list(candidate_set),
            selection_propensity=candidate.propensity,
            is_exploration=candidate.is_exploration,
            original_action=dict(node.metadata),
            alternative_action={"operator": op_spec["operator_name"]},
            intervention_type=op_spec["operator_name"],
            control_pass_rate=ctrl_rate,
            treatment_pass_rate=trt_rate,
            estimated_lift=lift,
            cost_usd=round(trt_cost, 8),
            cost_normalized_utility=utility,
            label=label,
            policy_version=policy_version,
        )
        self.store.save_recovery_record(rec)

        return InterventionEvaluationResult(
            candidate=candidate,
            recovery_record=rec,
            control_runs=control_runs,
            treatment_runs=treatment_runs,
            public_selected=public_selected,
            selected_passed=selected_passed,
            oracle_passed=oracle_passed,
        )
