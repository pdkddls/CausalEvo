from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from causalevo.attribution.dependency_graph import ExecutionDependencyGraph
from causalevo.attribution.ranker import RankedCandidate
from causalevo.core.schemas import BudgetLimits, ContextMetrics, RecoveryRecord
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

A2_TEMPLATE_VERSION = "a2_objective_failure_aware_v2"


def build_objective_failure_summary(
    *,
    has_effective_write: bool,
    multi_write_edits: bool,
    repeated_files: list[str],
    failure_cause: str,
    last_public_error_summary: str = "",
    max_chars: int = 900,
) -> str:
    """Build a strictly objective, bounded-length A2 failure summary (ZERO prior subjective CoT).

    Contract (Codex v2):
    - Contains ONLY auditable tool/state facts from the prior failed run.
    - Never inherits prior root-cause speculation, rejected patches, or hidden test details.
    """
    facts: list[str] = [
        f"- Prior attempt produced effective source diff: {'yes' if has_effective_write else 'no'}",
        f"- Prior attempt failure category: {failure_cause}",
    ]
    if multi_write_edits:
        facts.append("- Prior attempt made multiple source edits without passing verification.")
    if repeated_files:
        short_files = ", ".join(repeated_files[:4])
        facts.append(f"- Files repeatedly inspected in prior attempt (avoid looping): {short_files}")
    if last_public_error_summary.strip():
        clean_err = " ".join(last_public_error_summary.strip().split())[:220]
        facts.append(f"- Last public test/tool failure excerpt: {clean_err}")

    body = (
        "Previous attempt objective facts (do NOT assume prior conclusions were right):\n"
        + "\n".join(facts)
        + "\n\nRequired execution checklist:\n"
        "1. Quickly locate the minimal responsible source implementation without looping on the same files.\n"
        "2. Establish a minimal observable reproduction or targeted existing test check.\n"
        "3. Apply a minimal localized source fix before budget runs low.\n"
        "4. Run targeted pytest checks and confirm zero regressions."
    )
    return body[:max_chars]


class InterventionPromptWrapper:
    """Wraps a base RolePolicy to prepend a role-specific Oracle-free intervention instruction on first turn.

    W3.5 Codex P1-13 Fix: Synchronizes `CompiledContext.metrics` (`total_chars`, `estimated_tokens`,
    `message_count`) whenever the intervention message is appended.
    """

    def __init__(
        self,
        base_policy: RolePolicy,
        *,
        role: str,
        custom_operator_name: str | None = None,
        custom_instruction: str | None = None,
    ) -> None:
        self.base_policy = base_policy
        self.role = role
        spec = ROLE_INTERVENTION_TEMPLATES.get(
            role,
            {"operator_name": "generic_alternative", "instruction": "Try an alternative valid action."},
        )
        self.operator_name = custom_operator_name or spec["operator_name"]
        self.instruction = custom_instruction or spec["instruction"]
        self._applied = False
        self.applied_count = 0

    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        if not self._applied:
            self._applied = True
            self.applied_count += 1
            msg_content = f"[ORACLE-FREE INTERVENTION: {self.operator_name}]\n{self.instruction}"
            if compiled.messages and compiled.messages[-1]["role"] == "user":
                augmented_messages = [
                    *compiled.messages[:-1],
                    {
                        "role": "user",
                        "content": compiled.messages[-1]["content"] + "\n\n" + msg_content,
                    },
                ]
            else:
                augmented_messages = [*compiled.messages, {"role": "user", "content": msg_content}]
            added_chars = len(msg_content)
            new_raw = compiled.metrics.raw_chars + added_chars
            new_compiled = compiled.metrics.compiled_chars + added_chars
            new_ratio = round(new_compiled / float(new_raw), 4) if new_raw > 0 else 1.0
            updated_metrics = compiled.metrics.model_copy(
                update={
                    "raw_chars": new_raw,
                    "compiled_chars": new_compiled,
                    "compression_ratio": new_ratio,
                }
            )
            patched_ctx = CompiledContext(
                role=compiled.role,
                messages=augmented_messages,
                metrics=updated_metrics,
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
    arm_order: str = "control_first"


class CounterfactualRecoveryRunner:
    """Executes paired Control vs Treatment counterfactual continuations from Checkpoint S_{t-1}.

    W3.5 Codex Hardening:
    - Validates checkpoint/candidate ownership before replay (P0-03).
    - Isolates offline training records (`split`, `purpose`, `experiment_id`, `persist_record`)
      so online evaluation NEVER pollutes W4's training view (P0-02 / P0-04).
    - Distinguishes missing hidden evaluation (`hidden_eval_present=False`) from hidden failure (P0-02).
    - Separates `PositiveEffect`, `NegativeEffect`, `Recovered`, `Inconclusive`, `Suspected` (P1-16).
    - Records raw binary outcomes + real costs so W4 learns p_T(x), p_C(x), c_T(x) directly
      instead of regressing on extreme `lift / max(cost, 1e-6)` (P0-03 / P1-15).
    - Supports seeded arm-order randomization (`randomize_arm_order`) and `try/finally` branch cleanup.
    """

    def __init__(
        self,
        *,
        store: SQLiteStore,
        controller: DeterministicController,
    ) -> None:
        self.store = store
        self.controller = controller

    def _validate_candidate_checkpoint(
        self,
        graph: ExecutionDependencyGraph,
        candidate: RankedCandidate,
    ) -> tuple[Any, Any]:
        if candidate.step_id not in graph.nodes:
            raise ValueError(f"Candidate step_id {candidate.step_id!r} not in graph {graph.run_id!r}")
        node = graph.nodes[candidate.step_id]
        if node.checkpoint_id != candidate.checkpoint_id:
            raise ValueError(
                f"Candidate checkpoint mismatch for step {candidate.step_id!r}: "
                f"{candidate.checkpoint_id!r} != {node.checkpoint_id!r}"
            )
        ckpt = self.store.get_checkpoint(candidate.checkpoint_id)
        if ckpt is None:
            raise KeyError(f"Checkpoint not found: {candidate.checkpoint_id}")
        if ckpt.role != candidate.role or ckpt.step_idx != candidate.step_idx:
            raise ValueError(
                f"Checkpoint {ckpt.checkpoint_id!r} metadata ({ckpt.role}, {ckpt.step_idx}) "
                f"does not match candidate ({candidate.role}, {candidate.step_idx})"
            )
        return node, ckpt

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
        extra_budget_limits: BudgetLimits | None = None,
        split: Literal["train", "val", "test", "smoke"] = "smoke",
        purpose: Literal["offline_collection", "online_eval", "debug"] = "offline_collection",
        experiment_id: str = "",
        persist_record: bool = True,
        randomize_arm_order: bool = False,
        pair_seed: int | None = None,
        custom_intervention_instruction: str | None = None,
        custom_operator_name: str | None = None,
    ) -> InterventionEvaluationResult:
        if n_control < 0:
            raise ValueError(f"n_control must be >= 0, got {n_control}")
        if n_treatment < 1:
            raise ValueError(f"n_treatment must be >= 1, got {n_treatment}")

        orig_run = self.store.get_run(graph.run_id)
        if orig_run is None:
            raise KeyError(f"Original run not found: {graph.run_id}")
        node, ckpt = self._validate_candidate_checkpoint(graph, candidate)

        op_spec = ROLE_INTERVENTION_TEMPLATES.get(
            candidate.role, {"operator_name": "generic_alternative"}
        )
        effective_operator = custom_operator_name or op_spec["operator_name"]

        control_runs: list[TeamRunResult] = []
        treatment_runs: list[TeamRunResult] = []
        selected_candidates: list[TeamRunResult] = []
        logged_override_actions: list[dict[str, Any]] = []

        def _run_control_arm() -> None:
            for idx in range(n_control):
                res: TeamRunResult | None = None
                try:
                    res = self.controller.resume_from_checkpoint(
                        candidate.checkpoint_id,
                        explorer_policy=explorer_factory(),
                        patcher_policy=patcher_factory(),
                        verifier_policy=verifier_factory(),
                        override_first_decision=None,
                        branch_name=f"ctrl_{candidate.step_idx}_{idx}_{uuid.uuid4().hex[:8]}",
                        phase="control",
                        mode="control_replay",
                        hidden_eval_fn=hidden_eval_fn,
                        extra_budget_limits=extra_budget_limits,
                    )
                    control_runs.append(res)
                finally:
                    if cleanup_branches and res is not None and res.restored_branch is not None:
                        res.restored_branch.cleanup()

        def _run_treatment_arm() -> None:
            for idx in range(n_treatment):
                exp_p = explorer_factory()
                pat_p = patcher_factory()
                ver_p = verifier_factory()
                override = intervention_override_fn(candidate) if intervention_override_fn else None

                if override is not None:
                    logged_override_actions.append(
                        {
                            "mode": "override_first_decision",
                            "tool_name": override.tool_name,
                            "tool_args": dict(override.tool_args),
                            "done": override.done,
                            "thought": override.thought[:200],
                        }
                    )
                else:
                    if candidate.role == "explorer":
                        exp_p = InterventionPromptWrapper(
                            exp_p,
                            role="explorer",
                            custom_operator_name=custom_operator_name,
                            custom_instruction=custom_intervention_instruction,
                        )
                    elif candidate.role == "patcher":
                        pat_p = InterventionPromptWrapper(
                            pat_p,
                            role="patcher",
                            custom_operator_name=custom_operator_name,
                            custom_instruction=custom_intervention_instruction,
                        )
                    elif candidate.role == "verifier":
                        ver_p = InterventionPromptWrapper(
                            ver_p,
                            role="verifier",
                            custom_operator_name=custom_operator_name,
                            custom_instruction=custom_intervention_instruction,
                        )

                res: TeamRunResult | None = None
                try:
                    res = self.controller.resume_from_checkpoint(
                        candidate.checkpoint_id,
                        explorer_policy=exp_p,
                        patcher_policy=pat_p,
                        verifier_policy=ver_p,
                        override_first_decision=override,
                        branch_name=f"trt_{candidate.step_idx}_{idx}_{uuid.uuid4().hex[:8]}",
                        phase="intervention",
                        mode="counterfactual_intervention",
                        hidden_eval_fn=hidden_eval_fn,
                        extra_budget_limits=extra_budget_limits,
                    )
                    treatment_runs.append(res)
                    # Publicly selectable ONLY if independent Verifier observed passing pytest & issued pass!
                    if (
                        res.verdict is not None
                        and res.verdict.decision == "pass"
                        and res.verdict.tests_passed
                        and res.run_record.status != "budget_exhausted"
                    ):
                        selected_candidates.append(res)
                finally:
                    if cleanup_branches and res is not None and res.restored_branch is not None:
                        res.restored_branch.cleanup()

        # Optional seeded arm-order randomization to detect/remove order bias (Codex P0-05 / P1-14)
        treatment_first = False
        if randomize_arm_order and n_control > 0:
            rng = random.Random(
                f"{pair_seed if pair_seed is not None else 0}:{graph.run_id}:{candidate.step_id}"
            )
            treatment_first = rng.random() < 0.5

        if treatment_first:
            _run_treatment_arm()
            _run_control_arm()
            arm_order = "treatment_first"
        else:
            _run_control_arm()
            _run_treatment_arm()
            arm_order = "control_first"

        hidden_eval_present = hidden_eval_fn is not None
        raw_ctrl: list[bool] = []
        raw_trt: list[bool] = []
        raw_trt_costs = [float(r.budget_summary.model_cost_usd) for r in treatment_runs]
        trt_cost = sum(raw_trt_costs) / float(len(raw_trt_costs)) if raw_trt_costs else 0.0

        ctrl_rate: float | None = None
        trt_rate: float | None = None
        lift: float | None = None
        utility: float | None = None
        label: Literal["Suspected", "Recovered", "PositiveEffect", "NegativeEffect", "Inconclusive"]

        if hidden_eval_present:
            raw_ctrl = [bool(r.hidden_eval_passed) for r in control_runs]
            raw_trt = [bool(r.hidden_eval_passed) for r in treatment_runs]
            if raw_ctrl:
                ctrl_rate = sum(1 for x in raw_ctrl if x) / float(len(raw_ctrl))
            trt_rate = sum(1 for x in raw_trt if x) / float(len(raw_trt))
            if ctrl_rate is not None:
                lift = round(trt_rate - ctrl_rate, 6)
                # Diagnostic only: avoid extreme 1e6 blowup on $0 mock runs!
                if trt_cost > 0.0:
                    utility = round(lift / trt_cost, 4)

            # Honest causal labeling (explicitly distinguishes NegativeEffect!)
            if ctrl_rate is not None and trt_rate > ctrl_rate:
                label = "PositiveEffect"
            elif ctrl_rate is not None and trt_rate < ctrl_rate:
                label = "NegativeEffect"
            elif trt_rate > 0.0:
                label = "Recovered"
            else:
                label = "Inconclusive"
        else:
            # Missing hidden_eval_fn is NEVER mistaken for a hidden failure!
            label = "Suspected"

        # Selected Recovery@K: online selection depends ONLY on public Verifier pass (ZERO hidden peeking!)
        public_selected = bool(selected_candidates)
        selected_passed = bool(
            hidden_eval_present and selected_candidates and selected_candidates[0].hidden_eval_passed
        )
        oracle_passed = bool(
            hidden_eval_present and any(bool(r.hidden_eval_passed) for r in treatment_runs)
        )

        alt_action: dict[str, Any] = {
            "operator": effective_operator,
            "arm_order": arm_order,
        }
        if logged_override_actions:
            alt_action["overrides"] = logged_override_actions

        rec = RecoveryRecord(
            record_id=f"rec_{uuid.uuid4().hex[:12]}",
            task_id=orig_run.task_id,
            repo=orig_run.repo,
            run_id=graph.run_id,
            checkpoint_id=candidate.checkpoint_id,
            role=candidate.role,
            step_idx=candidate.step_idx,
            state_hash=ckpt.workspace_content_hash,
            split=split,
            purpose=purpose,
            experiment_id=experiment_id,
            symptom_tags=sorted(node.symptom_tags | graph.run_symptoms),
            graph_features=dict(candidate.features),
            candidate_set=list(candidate_set),
            selection_propensity=candidate.marginal_inclusion_prob,
            step_conditional_propensity=candidate.step_conditional_propensity,
            marginal_inclusion_prob=candidate.marginal_inclusion_prob,
            is_exploration=candidate.is_exploration,
            original_action=dict(node.metadata),
            alternative_action=alt_action,
            intervention_type=effective_operator,
            control_pass_rate=ctrl_rate,
            treatment_pass_rate=trt_rate,
            raw_control_outcomes=raw_ctrl,
            raw_treatment_outcomes=raw_trt,
            raw_treatment_costs_usd=raw_trt_costs,
            hidden_eval_present=hidden_eval_present,
            estimated_lift=lift,
            cost_usd=round(trt_cost, 8),
            cost_normalized_utility=utility,
            label=label,
            policy_version=policy_version,
        )
        if persist_record:
            self.store.save_recovery_record(rec)

        return InterventionEvaluationResult(
            candidate=candidate,
            recovery_record=rec,
            control_runs=control_runs,
            treatment_runs=treatment_runs,
            public_selected=public_selected,
            selected_passed=selected_passed,
            oracle_passed=oracle_passed,
            arm_order=arm_order,
        )
