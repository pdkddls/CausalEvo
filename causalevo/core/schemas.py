from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


DEFAULT_NON_RECOVERABLE_BOUNDARIES: list[str] = [
    "Files matched by .gitignore (e.g., __pycache__, .pytest_cache, local build caches)",
    "Symlinks outside workspace or untracked symlinks (rejected by security policy)",
    "OS/system-level mutations outside workspace (pip install, apt-get, /tmp, /etc, daemons)",
    "External network side effects (mitigated via network-disabled containers in eval)",
]


class ArtifactHandle(BaseModel):
    sha256: str
    uri: str
    size_bytes: int
    line_count: int = 0
    preview_head: str = ""
    preview_tail: str = ""
    media_type: str = "text/plain"
    metadata: dict[str, Any] = Field(default_factory=dict)


class UntrackedFileRecord(BaseModel):
    rel_path: str
    sha256: str
    size_bytes: int
    is_executable: bool = False


class BudgetLimits(BaseModel):
    max_tokens: int = 120_000
    max_cost_usd: float = 1.00
    max_wall_clock_seconds: float = 900.0
    max_steps: int = 60


class BudgetEntry(BaseModel):
    entry_id: str
    run_id: str
    root_run_id: str = ""
    branch_id: str = "main"
    step_idx: int
    role: str
    phase: Literal["baseline", "intervention", "control", "ranking", "eval"] = "baseline"
    model_name: str = ""
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    model_cost_usd: float = 0.0
    cost_source: Literal["api_reported", "estimated", "zero_llm"] = "estimated"
    sandbox_seconds: float = 0.0
    test_seconds: float = 0.0
    wall_clock_seconds: float = 0.0
    retry_count: int = 0
    timestamp: str = Field(default_factory=utc_now_iso)


class BudgetSummary(BaseModel):
    run_id: str
    root_run_id: str = ""
    branch_id: str = "main"
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    model_cost_usd: float = 0.0
    sandbox_seconds: float = 0.0
    test_seconds: float = 0.0
    wall_clock_seconds: float = 0.0
    retry_count: int = 0
    step_count: int = 0
    remaining_tokens: int = 0
    remaining_cost_usd: float = 0.0
    remaining_steps: int = 0
    is_exhausted: bool = False


class Checkpoint(BaseModel):
    """Immutable pre-action state snapshot S_{t-1} captured BEFORE step_idx executes."""

    checkpoint_id: str
    run_id: str
    root_run_id: str = ""
    branch_id: str = "main"
    parent_checkpoint_id: str | None = None
    step_idx: int
    role: str
    created_at: str = Field(default_factory=utc_now_iso)
    image_digest: str
    source_repo_path: str
    vault_repo_path: str = ""
    base_commit: str
    workspace_tree_oid: str
    real_index_tree_oid: str
    pinned_ref: str
    untracked_manifest: list[UntrackedFileRecord] = Field(default_factory=list)
    artifact_hashes: list[str] = Field(default_factory=list)
    authorized_artifacts_by_role: dict[str, list[str]] = Field(default_factory=dict)
    workspace_content_hash: str
    message_prefix: list[dict[str, Any]] = Field(default_factory=list)
    handoff_payload: dict[str, Any] | None = None
    fsm_state: dict[str, Any] = Field(default_factory=dict)
    remaining_budget: dict[str, Any] = Field(default_factory=dict)
    model_config_snapshot: dict[str, Any] = Field(default_factory=dict)
    tool_config_snapshot: dict[str, Any] = Field(default_factory=dict)
    non_recoverable_boundaries: list[str] = Field(
        default_factory=lambda: list(DEFAULT_NON_RECOVERABLE_BOUNDARIES)
    )


class RunRecord(BaseModel):
    run_id: str
    root_run_id: str = ""
    branch_id: str = "main"
    parent_checkpoint_id: str | None = None
    task_id: str
    repo: str
    split: Literal["train", "val", "test", "smoke"] = "smoke"
    mode: str = "B0_single"
    policy_version: str = "heuristic_v0"
    model_name: str = ""
    status: Literal["running", "passed", "failed", "budget_exhausted", "error"] = "running"
    resolved: bool | None = None
    started_at: str = Field(default_factory=utc_now_iso)
    finished_at: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class StepEvent(BaseModel):
    step_id: str
    run_id: str
    root_run_id: str = ""
    branch_id: str = "main"
    step_idx: int
    role: str
    pre_checkpoint_id: str | None = None
    action_type: str
    action_payload: dict[str, Any] = Field(default_factory=dict)
    observation_summary: str = ""
    artifact_handle: ArtifactHandle | None = None
    handoff_out: dict[str, Any] | None = None
    symptom_tags: list[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=utc_now_iso)


class RecoveryRecord(BaseModel):
    """Structured cross-task recovery experience calibrated with Control replay.

    W3.5 Codex Hardening:
    - Carries strict experiment isolation metadata (`split`, `purpose`, `experiment_id`).
    - Separates `step_conditional_propensity` q_t(i|H_{t-1}) from exact `marginal_inclusion_prob` pi_i.
    - Stores raw binary outcomes and actual costs so W4 learns p_T(x), p_C(x), c_T(x) directly
      instead of regressing on high-variance `lift / max(cost, 1e-6)`.
    - Distinguishes `NegativeEffect` (treatment worse than control) and explicit `hidden_eval_present`.
    """

    record_id: str
    task_id: str
    repo: str
    run_id: str
    checkpoint_id: str
    role: str
    step_idx: int
    state_hash: str
    split: Literal["train", "val", "test", "smoke"] = "smoke"
    purpose: Literal["offline_collection", "online_eval", "debug"] = "offline_collection"
    experiment_id: str = ""
    symptom_tags: list[str] = Field(default_factory=list)
    graph_features: dict[str, float] = Field(default_factory=dict)
    candidate_set: list[str] = Field(default_factory=list)
    selection_propensity: float = 1.0  # Backward-compatible alias for marginal_inclusion_prob
    step_conditional_propensity: float = 1.0
    marginal_inclusion_prob: float = 1.0
    is_exploration: bool = False
    original_action: dict[str, Any] = Field(default_factory=dict)
    alternative_action: dict[str, Any] = Field(default_factory=dict)
    intervention_type: str = ""
    control_pass_rate: float | None = None
    treatment_pass_rate: float | None = None
    raw_control_outcomes: list[bool] = Field(default_factory=list)
    raw_treatment_outcomes: list[bool] = Field(default_factory=list)
    raw_treatment_costs_usd: list[float] = Field(default_factory=list)
    hidden_eval_present: bool = False
    estimated_lift: float | None = None
    cost_usd: float = 0.0
    cost_normalized_utility: float | None = None  # Diagnostic only; DO NOT regress on lift/cost in W4!
    label: Literal[
        "Suspected", "Recovered", "PositiveEffect", "NegativeEffect", "Inconclusive"
    ] = "Suspected"
    policy_version: str = "heuristic_v0"
    created_at: str = Field(default_factory=utc_now_iso)


class PolicySnapshot(BaseModel):
    policy_version: str
    parent_version: str | None = None
    policy_type: Literal["heuristic", "regularized_linear"] = "heuristic"
    objective_mode: Literal["linear", "recovery_budget", "control_calibrated_lift"] = "linear"
    feature_names: list[str] = Field(default_factory=list)
    weights: list[float] = Field(default_factory=list)  # Linear score OR treatment head w_T
    intercept: float = 0.0  # Linear intercept OR treatment head b_T
    control_weights: list[float] = Field(default_factory=list)  # Control baseline head w_C
    control_intercept: float = 0.0
    cost_weights: list[float] = Field(default_factory=list)  # Expected incremental cost head w_cost
    cost_intercept: float = 0.0
    cost_lambda: float = 0.0  # Budget penalty lambda in p_T(x) - lambda * c_T(x)
    l2_alpha: float = 1.0
    train_record_ids: list[str] = Field(default_factory=list)
    train_repos: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    is_active: bool = False
    created_at: str = Field(default_factory=utc_now_iso)

    @model_validator(mode="after")
    def _validate_policy_contract(self) -> PolicySnapshot:
        if not self.policy_version.strip():
            raise ValueError("policy_version must be non-empty")
        if self.parent_version is not None and self.parent_version == self.policy_version:
            raise ValueError(f"Self-loop parent_version detected for {self.policy_version!r}")
        if len(self.feature_names) != len(self.weights):
            raise ValueError(
                f"feature_names/weights length mismatch: {len(self.feature_names)} != {len(self.weights)}"
            )
        if self.control_weights and len(self.control_weights) != len(self.feature_names):
            raise ValueError(
                f"control_weights length mismatch: {len(self.control_weights)} != {len(self.feature_names)}"
            )
        if self.cost_weights and len(self.cost_weights) != len(self.feature_names):
            raise ValueError(
                f"cost_weights length mismatch: {len(self.cost_weights)} != {len(self.feature_names)}"
            )
        if self.objective_mode == "control_calibrated_lift" and not self.control_weights:
            raise ValueError(
                "objective_mode='control_calibrated_lift' requires non-empty control_weights"
            )
        scalars = [
            ("intercept", self.intercept),
            ("control_intercept", self.control_intercept),
            ("cost_intercept", self.cost_intercept),
            ("cost_lambda", self.cost_lambda),
            ("l2_alpha", self.l2_alpha),
        ]
        for name, val in scalars:
            if not math.isfinite(val):
                raise ValueError(f"Non-finite PolicySnapshot field {name}={val!r}")
        if self.l2_alpha <= 0.0:
            raise ValueError(f"l2_alpha must be > 0, got {self.l2_alpha}")
        if self.cost_lambda < 0.0:
            raise ValueError(f"cost_lambda must be >= 0, got {self.cost_lambda}")
        for vec_name, vec in (
            ("weights", self.weights),
            ("control_weights", self.control_weights),
            ("cost_weights", self.cost_weights),
        ):
            if any(not math.isfinite(v) for v in vec):
                raise ValueError(f"Non-finite value in PolicySnapshot.{vec_name}")
        return self


# --- W2: Typed Multi-Agent Handoff Contracts, MCP Audit & Context Metrics ---


class EvidenceRef(BaseModel):
    path: str
    start_line: int | None = None
    end_line: int | None = None
    symbol: str | None = None
    artifact_sha256: str | None = None
    note: str = ""


class FindingPacket(BaseModel):
    """Structured handoff emitted by Explorer and consumed by Patcher."""

    suspected_files: list[str] = Field(default_factory=list)
    root_cause_hypothesis: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    code_anchors: list[dict[str, Any]] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    open_questions: list[str] = Field(default_factory=list)


class PatchProposal(BaseModel):
    """Structured handoff emitted by Patcher; Verifier sees diff/files, NEVER Patcher CoT."""

    modified_files: list[str] = Field(default_factory=list)
    patch_diff: str = ""
    change_summary: str = ""
    self_check_commands: list[str] = Field(default_factory=list)


class VerifyVerdict(BaseModel):
    """Structured decision emitted by independent Verifier to Deterministic Controller."""

    decision: Literal["pass", "retry", "stop"]
    tests_passed: bool
    test_returncode: int | None = None
    test_output_artifact_sha256: str | None = None
    blocking_issues: list[str] = Field(default_factory=list)
    failure_diagnosis: str = ""
    symptom_tags: list[str] = Field(default_factory=list)


class ToolAccessEdge(BaseModel):
    """Audited tool-access edge captured by RoleMCPProxy for W3 ExecutionDependencyGraph."""

    edge_id: str
    run_id: str
    root_run_id: str = ""
    branch_id: str = "main"
    step_idx: int
    source_step_id: str = ""
    role: str
    tool_name: str
    access_kind: Literal[
        "read", "write", "write_failed", "symbol_parse", "test", "artifact_read", "denied"
    ]
    target_path: str | None = None
    symbol_name: str | None = None
    artifact_sha256: str | None = None
    evidence_level: Literal[
        "explicit_artifact",
        "handoff_ref",
        "write_after_read",
        "file_access",
        "symbol_ast",
        "failed_attempt",
        "security_denial",
    ] = "file_access"
    allowed: bool = True
    succeeded: bool = True
    duration_ms: float = 0.0
    error: str = ""
    timestamp: str = Field(default_factory=utc_now_iso)


class MCPAuditRecord(BaseModel):
    audit_id: str
    run_id: str
    root_run_id: str = ""
    branch_id: str = "main"
    step_idx: int
    role: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    allowed: bool
    denial_reason: str = ""
    succeeded: bool = False
    duration_ms: float = 0.0
    raw_output_chars: int = 0
    returned_chars: int = 0
    artifact_sha256: str | None = None
    error: str = ""
    timestamp: str = Field(default_factory=utc_now_iso)


class ContextMetrics(BaseModel):
    role: str
    raw_chars: int = 0
    compiled_chars: int = 0
    compression_ratio: float = 0.0
    masked_observations: int = 0
    offloaded_artifacts: int = 0
    recalled_artifacts: int = 0


# --- v2: Action-Family Evolution, Split Execution/Eval Cache & Two-Tier Verification ---


ActionFamily = Literal["A0_clean_restart", "A1_write_local_repair", "A2_failure_aware_restart"]
StructuralBucket = Literal["restart_only", "repairable"]
VerificationStatusV2 = Literal["VERIFIED_PROXY", "UNVERIFIED", "REJECTED"]
Layer1StatusV2 = Literal["PASS", "INCONCLUSIVE", "REJECTED"]
DevGateDecisionV2 = Literal["PROMOTE_EXPLORATORY", "INSUFFICIENT_EVIDENCE", "REJECT_DOMINATED"]


class VerificationVerdictV2(BaseModel):
    """Two-tier safe-funnel online verification verdict (zero test_patch leakage)."""

    status: VerificationStatusV2
    reason_code: str
    can_early_stop: bool = False
    layer1_status: Layer1StatusV2 = "INCONCLUSIVE"
    layer1_details: dict[str, Any] = Field(default_factory=dict)
    layer2_status: str = "skipped"
    layer2_details: dict[str, Any] = Field(default_factory=dict)
    executed_tests_passed: int = 0
    new_regressions: int = 0
    verification_cost_usd: float = 0.0
    verification_tokens: int = 0
    wall_clock_seconds: float = 0.0


class ActionExecutionCacheEntry(BaseModel):
    """Persisted execution outcome keyed by canonical execution_key (separated from eval cache)."""

    execution_key: str
    task_id: str
    repo: str
    base_commit: str
    action_family: str  # Metadata only (not key discriminator)
    checkpoint_id: str
    checkpoint_state_hash: str
    workspace_hash: str
    rendered_messages_hash: str
    budget_usd_cap: float
    budget_token_cap: int
    replicate_id: int
    run_id: str
    status: str
    modified_files: list[str] = Field(default_factory=list)
    patch_diff: str = ""
    patch_hash: str = ""
    logical_cost_usd: float = 0.0
    logical_tokens: int = 0
    verifier_public_passed: bool = False
    observed_pytest_summary: dict[str, Any] = Field(default_factory=dict)
    hidden_eval_passed: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class ActionEvaluationCacheEntry(BaseModel):
    """Persisted verification outcome keyed by canonical evaluation_key (independent of execution)."""

    evaluation_key: str
    execution_key: str
    candidate_patch_hash: str
    verifier_version: str
    frozen_repro_hash: str = ""
    verdict: VerificationVerdictV2
    created_at: str = Field(default_factory=utc_now_iso)


class ActionPolicyRevision(BaseModel):
    """Fully auditable v2 self-evolution revision produced by paired counterfactual shrinkage."""

    policy_version: str
    parent_policy_version: str | None = None
    parent_policy_hash: str | None = None
    policy_hash: str
    experiment_id: str = ""
    beta: float = 0.1
    prior_strength: float = 6.0
    budget_reference_usd: float = 0.04
    min_tasks: int = 5
    min_discordant: int = 2
    min_prob_positive: float = 0.80
    training_task_ids: list[str] = Field(default_factory=list)
    training_repos: list[str] = Field(default_factory=list)
    counterfactual_execution_keys: list[str] = Field(default_factory=list)
    paired_outcomes: list[dict[str, Any]] = Field(default_factory=list)
    posterior_statistics: dict[str, Any] = Field(default_factory=dict)
    old_decisions: dict[str, str] = Field(default_factory=dict)
    new_decisions: dict[str, str] = Field(default_factory=dict)
    policy_change_rate: float = 0.0
    prior_override_count: int = 0
    dev_gate_result: dict[str, Any] = Field(default_factory=dict)
    is_active: bool = False
    created_at: str = Field(default_factory=utc_now_iso)
