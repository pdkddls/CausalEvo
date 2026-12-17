from __future__ import annotations

import subprocess
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

from causalevo.core.schemas import (
    BudgetLimits,
    FindingPacket,
    PatchProposal,
    RunRecord,
    VerifyVerdict,
    utc_now_iso,
)
from causalevo.evaluation.action_cache import canonical_json_sha256
from causalevo.evaluation.budget import BudgetExceededError, BudgetLedger
from causalevo.evaluation.verifier_gate import normalize_rel_path
from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.context_manager import RoleContextCompiler, WorkingTurn
from causalevo.runtime.controller import (
    DeterministicController,
    _deterministic_git_patch,
    _enforce_verifier_test_proof,
)
from causalevo.runtime.role_runner import RolePolicy, RoleRunner, ToolProxyProtocol
from causalevo.tracing.artifacts import ContentAddressedArtifactStore
from causalevo.v3.evidence import (
    attach_code_anchors_to_finding,
    compute_primary_anchor_quality,
    compute_repeated_read_ratio,
    select_code_anchors,
)
from causalevo.v3.gates import ArmEvaluationRecord, to_decimal
from causalevo.v3.primitives import (
    ConstrainedReadProxyWrapper,
    RepairSuffixOutcome,
    StructuredGuidancePolicyWrapper,
    build_repro_feedback_packet,
    execute_repair_ready_suffix,
)
from causalevo.v3.repro_builder import (
    CalibratedReproArtifact,
    ReproContract,
    ReproExecOutcome,
    build_and_calibrate_repro,
    execute_repro_script,
)
from causalevo.v3.skill_dsl import (
    CompiledEventPlan,
    FailureKind,
    Observation,
    RegisteredSkill,
    ReproStatus,
    SkillDispatcher,
    SkillProgram,
    SkillRegistry,
    TaskSkillRuntimeState,
    TestStatus,
)
from causalevo.v3.trace_cards import extract_issue_features


@dataclass(frozen=True)
class V3SharedConfig:
    """Frozen shared Execution Plane config — guaranteed identical across V3-Static and V3-Evo."""

    explorer_turns: int = 6
    patcher_attempt1_turns: int = 6
    patcher_attempt2_turns: int = 6
    verifier_turns: int = 4
    max_patch_attempts: int = 2
    max_anchor_count: int = 4
    max_evidence_chars: int = 7200
    max_repro_calibration_repairs: int = 1
    max_fires_per_task: int = 2
    max_repro_calls: int = 1
    per_task_budget_usd: float = 0.045
    per_task_budget_tokens: int = 200_000
    per_task_budget_steps: int = 40
    repro_timeout_seconds: float = 35.0
    enable_verifier_llm: bool = True
    boundary_case_shadow_only: bool = True

    def config_hash(self) -> str:
        return canonical_json_sha256(asdict(self))


@dataclass(frozen=True)
class PreHandoffCheckpoint:
    """Frozen, policy-independent Explorer checkpoint captured strictly BEFORE `HANDOFF_READY`.

    Guarantees `P(Z | X, pi_1) == P(Z | X, pi_0)` across Static / Gen-0 / Gen-1 branches on Train & Dev,
    while carrying exact `prefix_cost_usd` so every branch accounts full deployment-equivalent cost.
    """

    task_id: str
    repo: str
    issue_prompt: str
    base_commit: str
    worktree_hash: str
    finding: FindingPacket
    neighbor_tests: tuple[str, ...]
    has_exact_symbol: bool
    has_editable_span: bool
    has_issue_example: bool
    has_neighbor_test: bool
    issue_contract: str
    explorer_turns_used: int
    remaining_turn_budget: int
    prefix_cost_usd: Decimal
    prefix_tokens: int
    model_config_hash: str
    execution_config_hash: str
    checkpoint_hash: str
    domain_eligible: bool


def build_frozen_gen0_seed_registry() -> SkillRegistry:
    """Exact frozen Phase 1B manual seed library (`V3-Gen0`, Codex Round 2 Sec 5.2).

    - L1_constrain_reads_anchored: `allow_single_fallback=False` (default)
    - L2_rollback_reexplore_unchanged: rollback + Explorer re-localization on unchanged signature
    - boundary_case NOT included (SHADOW ONLY)
    """
    l1_prog = SkillProgram.model_validate(
        {
            "version": 1,
            "trigger": "HANDOFF_READY",
            "conditions": [{"field": "anchor_count", "op": "ge", "value": 1}],
            "actions": [
                {"op": "constrain_reads", "max_reads": 1, "scope": "anchors", "allow_single_fallback": False},
                {"op": "select_evidence", "mode": "issue_match", "top_k": 4},
            ],
        }
    )
    l2_prog = SkillProgram.model_validate(
        {
            "version": 1,
            "trigger": "REPAIR_READY",
            "conditions": [
                {"field": "repro_status", "op": "eq", "value": "PATCH_FAIL"},
                {"field": "failure_signature_unchanged", "op": "eq", "value": True},
                {"field": "turns_left", "op": "ge", "value": 4},
            ],
            "actions": [
                {"op": "set_repair_origin", "origin": "base"},
                {"op": "handoff_to_explorer_with_evidence", "focus": "alternative_location", "max_turns": 2},
                {"op": "force_repro_diff_feedback_to_patcher", "mode": "trace_and_diff"},
            ],
        }
    )
    return SkillRegistry(
        [
            RegisteredSkill(
                skill_id="L1_constrain_reads_anchored",
                program=l1_prog,
                level=1,
                program_hash=l1_prog.program_hash(),
                hypothesis="Phase 1B frozen Gen-0 manual L1 seed.",
            ),
            RegisteredSkill(
                skill_id="L2_rollback_reexplore_unchanged",
                program=l2_prog,
                level=2,
                program_hash=l2_prog.program_hash(),
                hypothesis="Phase 1B frozen Gen-0 manual L2 seed.",
            ),
        ],
        registry_version="v3-gen0-manual-seeds",
        max_size=2,
    )


@dataclass
class V3TaskRunOutcome:
    arm: str
    task_id: str
    repo: str
    split: str
    shared_config_hash: str
    registry_hash: str
    attempts: int
    resolved: bool
    diff_nonempty: bool
    modified_files: list[str]
    final_diff: str
    zero_edit_attempt1: bool
    repeated_read_ratio_attempt1: float
    first_edit_turn: int | None
    repro_base_valid: bool
    repro_strategy: str
    repro_attempt1_passed: bool | None
    repro_final_passed: bool | None
    public_attempt1_status: str
    public_final_status: str
    attempt2_triggered: bool
    attempt2_rescued: bool
    fired_skills: list[str]
    intervention_log: list[dict[str, Any]]
    observations_log: list[dict[str, Any]]
    cost_usd: float
    tokens: int
    repro_cost_usd: float
    repro_tokens: int
    prefix_cost_usd: float = 0.0
    suffix_cost_usd: float = 0.0
    shared_prefix_used: bool = False
    domain_eligible: bool = False
    applied_primitives: list[str] = field(default_factory=list)
    fallback_used: bool = False
    fallback_telemetry: dict[str, Any] = field(default_factory=dict)
    valid_completion: bool = True
    shadow_boundary_logged: bool = False
    budget_violation: bool = False
    invalid_action: bool = False
    error: str = ""
    replay_snapshot: dict[str, Any] | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("final_diff", None)
        d.pop("replay_snapshot", None)
        return d

    def to_arm_evaluation_record(self, *, eligible_override: bool | None = None) -> ArmEvaluationRecord:
        return ArmEvaluationRecord(
            task_id=self.task_id,
            arm=self.arm,
            solved=bool(self.resolved),
            valid_nonempty_diff=bool(self.diff_nonempty),
            valid_completion=bool(self.valid_completion),
            cost_usd=to_decimal(f"{self.cost_usd:.8f}"),
            tokens=int(self.tokens),
            eligible=self.domain_eligible if eligible_override is None else bool(eligible_override),
            fired=bool(self.fired_skills),
            applied=bool(self.applied_primitives),
            fallback_used=bool(self.fallback_used),
            protocol_violation=bool(self.budget_violation or self.invalid_action),
        )


def _count_diff_lines(diff_text: str) -> int:
    if not diff_text:
        return 0
    return sum(
        1
        for ln in diff_text.splitlines()
        if (ln.startswith("+") and not ln.startswith("+++")) or (ln.startswith("-") and not ln.startswith("---"))
    )


def _compute_anchor_overlap(finding: FindingPacket, modified_files: list[str]) -> tuple[bool, float]:
    anchor_files = [
        normalize_rel_path(str(a.get("path", "")))
        for a in finding.code_anchors
        if a.get("path")
    ]
    if not anchor_files:
        return False, 0.0
    mod_set = {normalize_rel_path(p) for p in modified_files}
    primary = anchor_files[0]
    target_in_diff = primary in mod_set
    touched = sum(1 for af in set(anchor_files) if af in mod_set)
    ratio = round(touched / float(len(set(anchor_files))), 4)
    return target_in_diff, ratio


def _first_edit_turn(turns: list[WorkingTurn]) -> int | None:
    for idx, t in enumerate(turns, start=1):
        if t.tool_name == "apply_file_edit" and t.succeeded:
            return idx
    return None


def _count_successful_edits(turns: list[WorkingTurn]) -> int:
    return sum(1 for t in turns if t.tool_name == "apply_file_edit" and t.succeeded)


def _normalize_failure_kind(kind: str) -> FailureKind:
    valid = {
        "NONE",
        "ASSERTION",
        "EXPECTED_EXCEPTION",
        "UNEXPECTED_EXCEPTION",
        "IMPORT_ERROR",
        "TIMEOUT",
        "ENV_ERROR",
    }
    if kind in valid:
        return kind  # type: ignore[return-value]
    return "UNEXPECTED_EXCEPTION"


def _extract_neighbor_tests(explorer_turns: list[WorkingTurn]) -> list[str]:
    found: list[str] = []
    for t in explorer_turns:
        if not t.succeeded:
            continue
        p = normalize_rel_path(str(t.tool_args.get("path", "")))
        if p and "test" in p.lower() and p.endswith(".py") and p not in found:
            found.append(p)
    return found


def _reset_worktree_to_base(work_dir: Path) -> None:
    subprocess.run(["git", "checkout", "--", "."], cwd=str(work_dir), check=True, capture_output=True)
    subprocess.run(["git", "clean", "-fd"], cwd=str(work_dir), check=True, capture_output=True)


def _verifier_scope_note(scope: str, neighbor_tests: list[str], modified_files: list[str]) -> str | None:
    if scope == "targeted_neighbor" and neighbor_tests:
        return (
            f"Verification Scope (`targeted_neighbor`): Prioritize running the observed neighbor test files "
            f"{neighbor_tests[:4]} via `run_pytest` before broader test modules."
        )
    if scope == "changed_module" and modified_files:
        return (
            f"Verification Scope (`changed_module`): Prioritize running tests covering modified source modules "
            f"{modified_files[:4]} via `run_pytest`."
        )
    return None


class V3RepairLoop:
    """Isomorphic End-to-End CausalEvo v3 Execution Plane.

    Guarantees EXACT Empty-Registry Equivalence:
    - `V3-Static` runs with `registry=None`
    - `V3-Evo` runs with `registry=frozen_registry`
    Both share identical code, config hash, primitives, repro calibration, budgets, and verifier guards.
    """

    def __init__(
        self,
        *,
        store: SQLiteStore,
        artifacts: ContentAddressedArtifactStore,
        checkpoints: CheckpointManager,
        budget: BudgetLedger,
        shared_config: V3SharedConfig | None = None,
        registry: SkillRegistry | None = None,
        context_compiler: RoleContextCompiler | None = None,
    ) -> None:
        self.store = store
        self.artifacts = artifacts
        self.checkpoints = checkpoints
        self.budget = budget
        self.config = shared_config or V3SharedConfig()
        self.registry = registry or SkillRegistry([], registry_version="v3-empty")
        self.context_compiler = context_compiler or RoleContextCompiler()
        self.dispatcher = SkillDispatcher(
            registry=self.registry,
            max_fires_per_task=self.config.max_fires_per_task,
            max_repro_calls=self.config.max_repro_calls,
        )

    @property
    def shared_config_hash(self) -> str:
        return self.config.config_hash()

    @property
    def arm_name(self) -> str:
        return "V3_Evo" if self.registry.skills else "V3_Static"

    def run_explorer_prefix(
        self,
        *,
        task_id: str,
        repo: str,
        issue_prompt: str,
        base_repo_dir: Path,
        explorer_factory: Callable[[], RolePolicy],
        split: str = "train",
        model_config_hash: str = "default",
        python_executable: str | None = None,
        pythonpath_sub: str = ".",
    ) -> PreHandoffCheckpoint:
        """Execute ONLY the policy-independent Explorer prefix and freeze a `PreHandoffCheckpoint`.

        - NEVER consults any SkillRegistry.
        - Records exact `prefix_cost_usd` (`Decimal`) and `prefix_tokens` for dual-ledger accounting.
        - Computes `has_exact_symbol` and `has_editable_span` on one deterministic primary anchor.
        """
        from causalevo.runtime.checkpoint import compute_workspace_content_hash

        cfg = self.config
        run_id = f"v3_prefix_{task_id}_{uuid.uuid4().hex[:8]}"
        self.budget.register_branch_limits(
            run_id,
            {
                "remaining_tokens": int(cfg.per_task_budget_tokens),
                "remaining_cost_usd": float(cfg.per_task_budget_usd),
                "remaining_wall_clock_seconds": 300.0,
                "remaining_steps": max(8, cfg.explorer_turns + 2),
            },
        )
        run_rec = RunRecord(
            run_id=run_id,
            root_run_id=run_id,
            branch_id="prefix",
            task_id=task_id,
            repo=repo,
            split="val" if split == "dev" else split,  # type: ignore[arg-type]
            mode="v3_shared_explorer_prefix",
            policy_version="policy_independent_prefix",
            status="running",
        )
        self.store.save_run(run_rec)

        with tempfile.TemporaryDirectory(prefix="causalevo_v3_prefix_") as tmp:
            work_dir = Path(tmp) / "repo"
            subprocess.run(
                ["git", "-c", "core.autocrlf=false", "clone", "-q", str(base_repo_dir), str(work_dir)],
                check=True,
            )
            subprocess.run(["git", "config", "core.autocrlf", "false"], cwd=str(work_dir), check=True)
            base_commit = (
                subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(work_dir), capture_output=True, text=True, check=True)
                .stdout.strip()
            )
            wt_hash = compute_workspace_content_hash(work_dir)
            base_proxy = RoleMCPProxy(
                repo_dir=work_dir,
                store=self.store,
                artifacts=self.artifacts,
                python_executable=python_executable,
                pythonpath_sub=pythonpath_sub,
            )
            runner = RoleRunner(
                store=self.store,
                artifacts=self.artifacts,
                checkpoints=self.checkpoints,
                budget=self.budget,
                mcp_proxy=base_proxy,
                context_compiler=self.context_compiler,
                repo_dir=str(work_dir),
            )
            exp_out = runner.run_role(
                run_id=run_id,
                root_run_id=run_id,
                branch_id="prefix",
                role="explorer",
                issue_prompt=issue_prompt,
                policy=explorer_factory(),
                start_step_idx=0,
                attempt=0,
                max_patch_attempts=cfg.max_patch_attempts,
                max_turns=cfg.explorer_turns,
                phase="baseline",
            )
            neighbor_tests = _extract_neighbor_tests(exp_out.working_turns)
            finding = exp_out.finding or FindingPacket(
                root_cause_hypothesis="Explorer finished without structured FindingPacket"
            )
            finding = attach_code_anchors_to_finding(
                finding,
                exp_out.working_turns,
                work_dir,
                max_anchors=cfg.max_anchor_count,
                max_total_chars=cfg.max_evidence_chars,
            )
            has_exact_sym, has_edit_span = compute_primary_anchor_quality(finding.code_anchors, work_dir)
            has_issue_ex, has_nb_test, issue_contract = extract_issue_features(issue_prompt, neighbor_tests)

        run_rec.status = "passed"
        run_rec.finished_at = utc_now_iso()
        self.store.save_run(run_rec)
        bsum = self.budget.summary(run_id)
        prefix_cost = to_decimal(f"{float(bsum.model_cost_usd):.8f}")
        ckpt_hash = canonical_json_sha256(
            {
                "task_id": task_id,
                "base_commit": base_commit,
                "worktree_hash": wt_hash,
                "finding": finding.model_dump(),
                "neighbor_tests": neighbor_tests,
                "execution_config_hash": self.shared_config_hash,
                "model_config_hash": model_config_hash,
            }
        )
        return PreHandoffCheckpoint(
            task_id=task_id,
            repo=repo,
            issue_prompt=issue_prompt,
            base_commit=base_commit,
            worktree_hash=wt_hash,
            finding=finding,
            neighbor_tests=tuple(neighbor_tests),
            has_exact_symbol=has_exact_sym,
            has_editable_span=has_edit_span,
            has_issue_example=has_issue_ex,
            has_neighbor_test=has_nb_test,
            issue_contract=issue_contract,
            explorer_turns_used=exp_out.turns_executed,
            remaining_turn_budget=cfg.patcher_attempt1_turns,
            prefix_cost_usd=prefix_cost,
            prefix_tokens=int(bsum.total_tokens),
            model_config_hash=model_config_hash,
            execution_config_hash=self.shared_config_hash,
            checkpoint_hash=ckpt_hash,
            domain_eligible=(len(finding.code_anchors) >= 1),
        )

    def run_task(
        self,
        *,
        task_id: str,
        repo: str,
        issue_prompt: str,
        base_repo_dir: Path,
        explorer_factory: Callable[[], RolePolicy],
        patcher_factory: Callable[[], RolePolicy],
        verifier_factory: Callable[[], RolePolicy],
        repro_llm_client: Any | None = None,
        hidden_eval_fn: Callable[[Path], bool] | None = None,
        split: str = "test",
        arm_override: str | None = None,
        pre_handoff_checkpoint: PreHandoffCheckpoint | None = None,
        python_executable: str | None = None,
        pythonpath_sub: str = ".",
    ) -> V3TaskRunOutcome:
        cfg = self.config
        arm = arm_override or self.arm_name
        run_id = f"v3_{arm}_{task_id}_{uuid.uuid4().hex[:8]}"
        branch_id = "main"

        self.budget.register_branch_limits(
            run_id,
            {
                "remaining_tokens": int(cfg.per_task_budget_tokens),
                "remaining_cost_usd": float(cfg.per_task_budget_usd),
                "remaining_wall_clock_seconds": 600.0,
                "remaining_steps": int(cfg.per_task_budget_steps),
            },
        )
        run_rec = RunRecord(
            run_id=run_id,
            root_run_id=run_id,
            branch_id=branch_id,
            task_id=task_id,
            repo=repo,
            split="val" if split == "dev" else split,  # type: ignore[arg-type]
            mode=f"v3_{arm}",
            policy_version=self.registry.registry_version,
            status="running",
            metadata={
                "shared_config_hash": self.shared_config_hash,
                "registry_hash": self.registry.registry_hash,
            },
        )
        self.store.save_run(run_rec)

        state = TaskSkillRuntimeState()
        observations_log: list[dict[str, Any]] = []
        repro_cost_usd = 0.0
        repro_tokens = 0
        repro_strategy_used = "issue_example"
        repro_artifact: CalibratedReproArtifact | None = None
        repro_att1_outcome: ReproExecOutcome | None = None
        repro_att1_passed: bool | None = None
        repro_final_passed: bool | None = None
        public_att1_status: TestStatus = "NOT_RUN"
        public_final_status: TestStatus = "NOT_RUN"
        zero_edit_att1 = True
        rep_read_ratio_att1 = 0.0
        first_edit_t: int | None = None
        attempt2_triggered = False
        attempts = 1
        final_mod_files: list[str] = []
        final_diff = ""
        resolved = False
        err_str = ""
        budget_violation = False
        valid_completion = True
        shadow_boundary_logged = False
        applied_primitives: list[str] = []
        domain_eligible = False
        shared_prefix_used = pre_handoff_checkpoint is not None
        prefix_cost_dec = pre_handoff_checkpoint.prefix_cost_usd if pre_handoff_checkpoint is not None else Decimal("0")
        prefix_tokens_val = pre_handoff_checkpoint.prefix_tokens if pre_handoff_checkpoint is not None else 0
        replay_snapshot: dict[str, Any] | None = None

        def _rem_cost_ratio() -> float:
            bs = self.budget.summary(run_id)
            spent = float(prefix_cost_dec) + float(bs.model_cost_usd) + repro_cost_usd
            rem = max(0.0, cfg.per_task_budget_usd - spent)
            return round(min(1.0, rem / max(1e-9, cfg.per_task_budget_usd)), 4)

        def _dispatch(obs: Observation) -> CompiledEventPlan:
            observations_log.append(asdict(obs))
            return self.dispatcher.dispatch(obs, state)

        with tempfile.TemporaryDirectory(prefix=f"causalevo_v3_{arm}_") as tmp:
            work_dir = Path(tmp) / "repo"
            subprocess.run(
                ["git", "-c", "core.autocrlf=false", "clone", "-q", str(base_repo_dir), str(work_dir)],
                check=True,
            )
            subprocess.run(["git", "config", "core.autocrlf", "false"], cwd=str(work_dir), check=True)

            base_proxy = RoleMCPProxy(
                repo_dir=work_dir,
                store=self.store,
                artifacts=self.artifacts,
                python_executable=python_executable,
                pythonpath_sub=pythonpath_sub,
            )

            def _make_runner(proxy: ToolProxyProtocol) -> RoleRunner:
                return RoleRunner(
                    store=self.store,
                    artifacts=self.artifacts,
                    checkpoints=self.checkpoints,
                    budget=self.budget,
                    mcp_proxy=proxy,
                    context_compiler=self.context_compiler,
                    repo_dir=str(work_dir),
                )

            next_step = 0
            last_ckpt: str | None = None
            finding = FindingPacket(root_cause_hypothesis="Uninitialized")
            neighbor_tests: list[str] = []
            verdict_att1: VerifyVerdict | None = None

            try:
                # --- STAGE 1: EXPLORER (or restore frozen Pre-Handoff Checkpoint for shared-prefix Train/Dev) ---
                exp_working_turns: list[WorkingTurn] = []
                if pre_handoff_checkpoint is not None:
                    finding = pre_handoff_checkpoint.finding.model_copy(deep=True)
                    neighbor_tests = list(pre_handoff_checkpoint.neighbor_tests)
                    has_exact_sym = pre_handoff_checkpoint.has_exact_symbol
                    has_edit_span = pre_handoff_checkpoint.has_editable_span
                    has_issue_ex = pre_handoff_checkpoint.has_issue_example
                    has_nb_test = pre_handoff_checkpoint.has_neighbor_test
                    issue_contract = pre_handoff_checkpoint.issue_contract  # type: ignore[assignment]
                    domain_eligible = pre_handoff_checkpoint.domain_eligible
                else:
                    runner = _make_runner(base_proxy)
                    exp_out = runner.run_role(
                        run_id=run_id,
                        root_run_id=run_id,
                        branch_id=branch_id,
                        role="explorer",
                        issue_prompt=issue_prompt,
                        policy=explorer_factory(),
                        start_step_idx=next_step,
                        attempt=0,
                        max_patch_attempts=cfg.max_patch_attempts,
                        max_turns=cfg.explorer_turns,
                        parent_checkpoint_id=last_ckpt,
                        phase="baseline",
                    )
                    bs_pre = self.budget.summary(run_id)
                    prefix_cost_dec = to_decimal(f"{float(bs_pre.model_cost_usd):.8f}")
                    prefix_tokens_val = int(bs_pre.total_tokens)
                    next_step = exp_out.last_step_idx + 1
                    last_ckpt = exp_out.last_checkpoint_id
                    exp_working_turns = list(exp_out.working_turns)
                    neighbor_tests = _extract_neighbor_tests(exp_working_turns)
                    finding = exp_out.finding or FindingPacket(
                        root_cause_hypothesis="Explorer finished without structured FindingPacket"
                    )
                    finding = attach_code_anchors_to_finding(
                        finding,
                        exp_working_turns,
                        work_dir,
                        max_anchors=cfg.max_anchor_count,
                        max_total_chars=cfg.max_evidence_chars,
                    )
                    has_exact_sym, has_edit_span = compute_primary_anchor_quality(finding.code_anchors, work_dir)
                    has_issue_ex, has_nb_test, issue_contract = extract_issue_features(issue_prompt, neighbor_tests)
                    domain_eligible = len(finding.code_anchors) >= 1

                # --- EVENT 1: HANDOFF_READY ---
                obs_handoff = Observation(
                    event="HANDOFF_READY",
                    attempt=1,
                    turns_left=cfg.patcher_attempt1_turns,
                    anchor_count=len(finding.code_anchors),
                    candidate_files=len(set(finding.suspected_files)),
                    remaining_cost_ratio=_rem_cost_ratio(),
                    has_issue_example=has_issue_ex,
                    has_neighbor_test=has_nb_test,
                    issue_contract=issue_contract,
                    has_exact_symbol=has_exact_sym,
                    has_editable_span=has_edit_span,
                )
                handoff_plan = _dispatch(obs_handoff)
                h_acts = {a.op: a for a in handoff_plan.actions}

                att1_pat_turns = cfg.patcher_attempt1_turns
                if "handoff_to_explorer_with_evidence" in h_acts:
                    applied_primitives.append("handoff_to_explorer_with_evidence")
                    h_exp = h_acts["handoff_to_explorer_with_evidence"]
                    extra_turns = int(getattr(h_exp, "max_turns", 1))
                    focus = str(getattr(h_exp, "focus", "caller"))
                    exp2_pol = StructuredGuidancePolicyWrapper(
                        explorer_factory(),
                        header=f"Targeted Follow-Up Exploration ({focus})",
                        body=f"Focus specifically on `{focus}` around suspected files {finding.suspected_files}.",
                    )
                    exp2_out = _make_runner(base_proxy).run_role(
                        run_id=run_id,
                        root_run_id=run_id,
                        branch_id=branch_id,
                        role="explorer",
                        issue_prompt=issue_prompt,
                        policy=exp2_pol,
                        start_step_idx=next_step,
                        attempt=0,
                        max_patch_attempts=cfg.max_patch_attempts,
                        max_turns=extra_turns,
                        parent_checkpoint_id=last_ckpt,
                        phase="baseline",
                    )
                    next_step = exp2_out.last_step_idx + 1
                    last_ckpt = exp2_out.last_checkpoint_id
                    att1_pat_turns = max(2, att1_pat_turns - exp2_out.turns_executed)
                    merged_turns = list(exp_working_turns) + list(exp2_out.working_turns)
                    finding = attach_code_anchors_to_finding(
                        exp2_out.finding or finding,
                        merged_turns,
                        work_dir,
                        max_anchors=cfg.max_anchor_count,
                        max_total_chars=cfg.max_evidence_chars,
                    )

                if "select_evidence" in h_acts:
                    se = h_acts["select_evidence"]
                    if not handoff_plan.is_default:
                        applied_primitives.append("select_evidence")
                    finding = select_code_anchors(
                        finding,
                        mode=str(getattr(se, "mode", "issue_match")),
                        top_k=int(getattr(se, "top_k", cfg.max_anchor_count)),
                        issue_prompt=issue_prompt,
                        neighbor_tests=neighbor_tests,
                    )

                pat1_proxy: ToolProxyProtocol = base_proxy
                pat1_turns_remaining_box = [att1_pat_turns]
                if "constrain_reads" in h_acts:
                    applied_primitives.append("constrain_reads")
                    cr = h_acts["constrain_reads"]
                    anchor_files = {str(a.get("path", "")) for a in finding.code_anchors if a.get("path")}
                    pat1_proxy = ConstrainedReadProxyWrapper(
                        base_proxy,
                        max_reads=int(getattr(cr, "max_reads", 2)),
                        scope=str(getattr(cr, "scope", "anchor_files")),
                        anchor_files=anchor_files,
                        allow_single_fallback=bool(getattr(cr, "allow_single_fallback", False)),
                        runtime_state=state,
                        has_nonempty_diff_fn=lambda: bool(_deterministic_git_patch(work_dir)[1].strip()),
                        remaining_turns_fn=lambda: pat1_turns_remaining_box[0],
                        remaining_budget_fn=_rem_cost_ratio,
                    )

                # --- STAGE 2: PATCHER ATTEMPT 1 (with mid-stage EVENT 2: PATCH_PROGRESS) ---
                progress_plan_box: list[CompiledEventPlan] = []
                paused_at_turn: list[int] = []

                def _on_pat1_turn(local_turn: int, wturns: list[WorkingTurn]) -> bool:
                    pat1_turns_remaining_box[0] = max(0, att1_pat_turns - (local_turn + 1))
                    # Only pause if an actual non-default PATCH_PROGRESS skill fires!
                    if local_turn + 1 >= att1_pat_turns:
                        return False
                    obs_prog = Observation(
                        event="PATCH_PROGRESS",
                        attempt=1,
                        turns_left=max(0, att1_pat_turns - (local_turn + 1)),
                        anchor_count=len(finding.code_anchors),
                        candidate_files=len(set(finding.suspected_files)),
                        repeated_read_ratio=compute_repeated_read_ratio(wturns, finding.code_anchors),
                        edit_count=_count_successful_edits(wturns),
                        remaining_cost_ratio=_rem_cost_ratio(),
                        has_issue_example=has_issue_ex,
                        has_neighbor_test=has_nb_test,
                        issue_contract=issue_contract,
                        has_exact_symbol=has_exact_sym,
                        has_editable_span=has_edit_span,
                    )
                    plan_p = _dispatch(obs_prog)
                    if not plan_p.is_default and plan_p.actions:
                        progress_plan_box.append(plan_p)
                        paused_at_turn.append(local_turn)
                        return True
                    return False

                pat1_policy = patcher_factory()
                pat1_out = _make_runner(pat1_proxy).run_role(
                    run_id=run_id,
                    root_run_id=run_id,
                    branch_id=branch_id,
                    role="patcher",
                    issue_prompt=issue_prompt,
                    policy=pat1_policy,
                    start_step_idx=next_step,
                    attempt=1,
                    max_patch_attempts=cfg.max_patch_attempts,
                    max_turns=att1_pat_turns,
                    parent_checkpoint_id=last_ckpt,
                    finding=finding,
                    phase="baseline",
                    on_turn_complete=_on_pat1_turn,
                )
                next_step = pat1_out.last_step_idx + 1
                last_ckpt = pat1_out.last_checkpoint_id
                pat1_turns_all = list(pat1_out.working_turns)

                # Resume Patcher Attempt 1 if a PATCH_PROGRESS skill fired mid-loop!
                if progress_plan_box:
                    p_acts = {a.op: a for a in progress_plan_box[0].actions}
                    resume_turn = paused_at_turn[0] + 1
                    resumed_proxy: ToolProxyProtocol = pat1_proxy
                    if "select_evidence" in p_acts:
                        se = p_acts["select_evidence"]
                        finding = select_code_anchors(
                            finding,
                            mode=str(getattr(se, "mode", "issue_match")),
                            top_k=int(getattr(se, "top_k", cfg.max_anchor_count)),
                            issue_prompt=issue_prompt,
                            neighbor_tests=neighbor_tests,
                        )
                    if "constrain_reads" in p_acts:
                        applied_primitives.append("constrain_reads")
                        cr = p_acts["constrain_reads"]
                        anchor_files = {str(a.get("path", "")) for a in finding.code_anchors if a.get("path")}
                        resumed_proxy = ConstrainedReadProxyWrapper(
                            base_proxy,
                            max_reads=int(getattr(cr, "max_reads", 1)),
                            scope=str(getattr(cr, "scope", "anchor_files")),
                            anchor_files=anchor_files,
                            allow_single_fallback=bool(getattr(cr, "allow_single_fallback", False)),
                            runtime_state=state,
                            has_nonempty_diff_fn=lambda: bool(_deterministic_git_patch(work_dir)[1].strip()),
                            remaining_turns_fn=lambda: max(0, att1_pat_turns - resume_turn),
                            remaining_budget_fn=_rem_cost_ratio,
                        )
                    resumed_pol: RolePolicy = patcher_factory()
                    if "request_edit" in p_acts:
                        applied_primitives.append("request_edit")
                        em = str(getattr(p_acts["request_edit"], "mode", "minimal"))
                        resumed_pol = StructuredGuidancePolicyWrapper(
                            resumed_pol,
                            header=f"Mid-Stage Edit Mode ({em})",
                            body="Stop redundant reads and apply a clean localized `apply_file_edit` directly.",
                        )
                    pat1_b = _make_runner(resumed_proxy).run_role(
                        run_id=run_id,
                        root_run_id=run_id,
                        branch_id=branch_id,
                        role="patcher",
                        issue_prompt=issue_prompt,
                        policy=resumed_pol,
                        start_step_idx=next_step,
                        attempt=1,
                        max_patch_attempts=cfg.max_patch_attempts,
                        max_turns=att1_pat_turns,
                        start_local_turn=resume_turn,
                        initial_working_turns=pat1_turns_all,
                        parent_checkpoint_id=last_ckpt,
                        finding=finding,
                        phase="baseline",
                    )
                    next_step = pat1_b.last_step_idx + 1
                    last_ckpt = pat1_b.last_checkpoint_id
                    pat1_turns_all = list(pat1_b.working_turns)

                rep_read_ratio_att1 = compute_repeated_read_ratio(pat1_turns_all, finding.code_anchors)
                first_edit_t = _first_edit_turn(pat1_turns_all)
                att1_mod_files, att1_diff = _deterministic_git_patch(work_dir)
                zero_edit_att1 = not bool(att1_diff.strip())
                target_in_diff, changed_anchor_ratio = _compute_anchor_overlap(finding, att1_mod_files)

                # --- STAGE 3: EVENT 3 (PATCH_PROPOSED) -> REPRO + VERIFY ---
                repro_status_obs: ReproStatus = "NOT_RUN"
                repro_fail_kind: FailureKind = "NONE"
                sig_unchanged = False
                ver_scope = "repro_first"

                if not zero_edit_att1:
                    obs_prop = Observation(
                        event="PATCH_PROPOSED",
                        attempt=1,
                        turns_left=cfg.patcher_attempt2_turns,
                        anchor_count=len(finding.code_anchors),
                        candidate_files=len(set(finding.suspected_files)),
                        repeated_read_ratio=rep_read_ratio_att1,
                        edit_count=_count_successful_edits(pat1_turns_all),
                        diff_files=len(att1_mod_files),
                        diff_lines=_count_diff_lines(att1_diff),
                        target_in_diff=target_in_diff,
                        changed_anchor_ratio=changed_anchor_ratio,
                        remaining_cost_ratio=_rem_cost_ratio(),
                        has_issue_example=has_issue_ex,
                        has_neighbor_test=has_nb_test,
                        issue_contract=issue_contract,
                    )
                    prop_plan = _dispatch(obs_prop)
                    pr_acts = {a.op: a for a in prop_plan.actions}
                    if "build_repro" in pr_acts:
                        req_strat = str(getattr(pr_acts["build_repro"], "strategy", "issue_example"))
                        if req_strat == "boundary_case" and cfg.boundary_case_shadow_only:
                            # Codex Round 2 Sec 5: boundary_case is SHADOW ONLY — NEVER alters online repair/rollback!
                            shadow_boundary_logged = True
                            repro_strategy_used = "issue_example"
                        else:
                            repro_strategy_used = req_strat
                    if "select_verification" in pr_acts:
                        ver_scope = str(getattr(pr_acts["select_verification"], "scope", "repro_first"))

                    # Base-only calibrated repro generation (STRICT ANTI-LEAKAGE: runs on clean `base_repo_dir`!)
                    if repro_llm_client is not None and state.repro_generation_calls < cfg.max_repro_calls:
                        state.repro_generation_calls += 1
                        repro_artifact = build_and_calibrate_repro(
                            task_id=task_id,
                            issue_prompt=issue_prompt,
                            finding=finding,
                            base_repo_dir=base_repo_dir,
                            llm_client=repro_llm_client,
                            budget_ledger=self.budget,
                            neighbor_tests=neighbor_tests,
                            strategy=repro_strategy_used,
                            python_executable=python_executable,
                            pythonpath_sub=pythonpath_sub,
                            max_calibration_repairs=cfg.max_repro_calibration_repairs,
                            timeout_seconds=cfg.repro_timeout_seconds,
                        )
                        if repro_artifact is not None:
                            repro_cost_usd += repro_artifact.total_cost_usd
                            repro_tokens += repro_artifact.total_tokens
                            if repro_artifact.is_valid_base:
                                repro_status_obs = "BASE_VALID"
                                repro_fail_kind = _normalize_failure_kind(repro_artifact.base_outcome_1.failure_kind)
                            elif repro_artifact.base_outcome_1.status == "PASSED":
                                repro_status_obs = "BASE_PASS"
                            else:
                                repro_status_obs = "INVALID"
                                repro_fail_kind = _normalize_failure_kind(repro_artifact.base_outcome_1.failure_kind)

                    # --- EVENT 4: REPRO_CALIBRATED ---
                    obs_rcal = Observation(
                        event="REPRO_CALIBRATED",
                        attempt=1,
                        turns_left=cfg.patcher_attempt2_turns,
                        anchor_count=len(finding.code_anchors),
                        candidate_files=len(set(finding.suspected_files)),
                        diff_files=len(att1_mod_files),
                        diff_lines=_count_diff_lines(att1_diff),
                        repro_status=repro_status_obs,
                        repro_failure_kind=repro_fail_kind,
                        target_in_diff=target_in_diff,
                        changed_anchor_ratio=changed_anchor_ratio,
                        remaining_cost_ratio=_rem_cost_ratio(),
                        has_issue_example=has_issue_ex,
                        has_neighbor_test=has_nb_test,
                        issue_contract=issue_contract,
                    )
                    rcal_plan = _dispatch(obs_rcal)
                    rc_acts = {a.op: a for a in rcal_plan.actions}
                    if "select_verification" in rc_acts:
                        ver_scope = str(getattr(rc_acts["select_verification"], "scope", ver_scope))

                    # Run frozen Base-valid repro against Attempt-1 candidate patch
                    if repro_artifact is not None and repro_artifact.is_valid_base:
                        repro_att1_outcome = execute_repro_script(
                            repro_artifact.script_code,
                            work_dir,
                            allowed_failure_kinds=repro_artifact.contract.allowed_failure_kinds,
                            python_executable=python_executable,
                            pythonpath_sub=pythonpath_sub,
                            timeout_seconds=cfg.repro_timeout_seconds,
                        )
                        repro_att1_passed = repro_att1_outcome.status == "PASSED"
                        repro_status_obs = "PATCH_PASS" if repro_att1_passed else "PATCH_FAIL"
                        repro_fail_kind = _normalize_failure_kind(repro_att1_outcome.failure_kind)
                        sig_unchanged = (
                            (not repro_att1_passed)
                            and repro_att1_outcome.failure_signature == repro_artifact.base_outcome_1.failure_signature
                        )
                    elif repro_artifact is not None:
                        repro_status_obs = "INCONCLUSIVE"

                    # Public verification via independent Verifier role
                    # In `repro_first`, if frozen repro ALREADY caught a failure, skip burning Verifier LLM turns on Attempt 1!
                    run_ver_att1 = cfg.enable_verifier_llm and not (
                        ver_scope == "repro_first" and repro_att1_passed is False
                    )
                    if run_ver_att1:
                        ver_pol = verifier_factory()
                        scope_note = _verifier_scope_note(ver_scope, neighbor_tests, att1_mod_files)
                        if scope_note:
                            ver_pol = StructuredGuidancePolicyWrapper(
                                ver_pol,
                                header="Verification Scope",
                                body=scope_note,
                            )
                        patch_prop1 = PatchProposal(
                            modified_files=att1_mod_files,
                            patch_diff=att1_diff,
                            change_summary=pat1_out.patch_summary,
                        )
                        ver1_out = _make_runner(base_proxy).run_role(
                            run_id=run_id,
                            root_run_id=run_id,
                            branch_id=branch_id,
                            role="verifier",
                            issue_prompt=issue_prompt,
                            policy=ver_pol,
                            start_step_idx=next_step,
                            attempt=1,
                            max_patch_attempts=cfg.max_patch_attempts,
                            max_turns=cfg.verifier_turns,
                            parent_checkpoint_id=last_ckpt,
                            patch_proposal=patch_prop1,
                            phase="baseline",
                        )
                        next_step = ver1_out.last_step_idx + 1
                        last_ckpt = ver1_out.last_checkpoint_id
                        verdict_att1 = _enforce_verifier_test_proof(
                            ver1_out.verdict,
                            ver1_out.observed_pytest_pass,
                            ver1_out.last_pytest_returncode,
                            ver1_out.last_pytest_artifact_sha256,
                            has_nonempty_diff=True,
                        )
                        if verdict_att1.decision == "pass" and verdict_att1.tests_passed:
                            public_att1_status = "PASS"
                        elif verdict_att1.test_returncode is not None and verdict_att1.test_returncode != 0:
                            public_att1_status = "FAIL"
                        else:
                            public_att1_status = "ERROR"

                # --- EVENT 5: VERIFY_COMPLETED ---
                obs_ver = Observation(
                    event="VERIFY_COMPLETED",
                    attempt=1,
                    turns_left=cfg.patcher_attempt2_turns,
                    anchor_count=len(finding.code_anchors),
                    candidate_files=len(set(finding.suspected_files)),
                    repeated_read_ratio=rep_read_ratio_att1,
                    edit_count=_count_successful_edits(pat1_turns_all),
                    diff_files=len(att1_mod_files),
                    diff_lines=_count_diff_lines(att1_diff),
                    repro_status=repro_status_obs,
                    public_status=public_att1_status,
                    repro_failure_kind=repro_fail_kind,
                    target_in_diff=target_in_diff,
                    changed_anchor_ratio=changed_anchor_ratio,
                    remaining_cost_ratio=_rem_cost_ratio(),
                    failure_signature_unchanged=sig_unchanged,
                    has_issue_example=has_issue_ex,
                    has_neighbor_test=has_nb_test,
                    issue_contract=issue_contract,
                )
                _dispatch(obs_ver)

                # Decide whether Attempt 1 succeeded cleanly or Attempt 2 is needed!
                att1_repro_ok = repro_att1_passed is not False
                att1_public_ok = (
                    public_att1_status == "PASS"
                    if cfg.enable_verifier_llm
                    else (repro_att1_passed is True)
                )
                att1_clean_pass = (not zero_edit_att1) and att1_repro_ok and att1_public_ok

                # Capture serializable Attempt-1 Replay Snapshot before Attempt 2 for G1/G2 counterfactual replay!
                if not att1_clean_pass:
                    replay_snapshot = {
                        "task_id": task_id,
                        "repo": repo,
                        "issue_prompt": issue_prompt,
                        "finding": finding.model_dump(),
                        "neighbor_tests": list(neighbor_tests),
                        "attempt1_diff": att1_diff,
                        "attempt1_modified_files": list(att1_mod_files),
                        "repro_artifact": asdict(repro_artifact) if repro_artifact is not None else None,
                        "repro_attempt1_outcome": asdict(repro_att1_outcome) if repro_att1_outcome is not None else None,
                        "verdict_attempt1": verdict_att1.model_dump() if verdict_att1 is not None else None,
                        "obs_repair_ready": asdict(
                            Observation(
                                event="REPAIR_READY",
                                attempt=2,
                                turns_left=cfg.patcher_attempt2_turns,
                                anchor_count=len(finding.code_anchors),
                                candidate_files=len(set(finding.suspected_files)),
                                repeated_read_ratio=rep_read_ratio_att1,
                                edit_count=_count_successful_edits(pat1_turns_all),
                                diff_files=len(att1_mod_files),
                                diff_lines=_count_diff_lines(att1_diff),
                                repro_status=repro_status_obs,
                                public_status=public_att1_status,
                                repro_failure_kind=repro_fail_kind,
                                target_in_diff=target_in_diff,
                                changed_anchor_ratio=changed_anchor_ratio,
                                remaining_cost_ratio=_rem_cost_ratio(),
                                failure_signature_unchanged=sig_unchanged,
                                has_issue_example=has_issue_ex,
                                has_neighbor_test=has_nb_test,
                                issue_contract=issue_contract,
                            )
                        ),
                    }

                # --- STAGE 4: EVENT 6 (REPAIR_READY) -> ATTEMPT 2 ---
                if (not att1_clean_pass) and cfg.max_patch_attempts >= 2 and _rem_cost_ratio() > 0.02:
                    attempt2_triggered = True
                    attempts = 2
                    obs_rep = Observation(
                        event="REPAIR_READY",
                        attempt=2,
                        turns_left=cfg.patcher_attempt2_turns,
                        anchor_count=len(finding.code_anchors),
                        candidate_files=len(set(finding.suspected_files)),
                        repeated_read_ratio=rep_read_ratio_att1,
                        edit_count=_count_successful_edits(pat1_turns_all),
                        diff_files=len(att1_mod_files),
                        diff_lines=_count_diff_lines(att1_diff),
                        repro_status=repro_status_obs,
                        public_status=public_att1_status,
                        repro_failure_kind=repro_fail_kind,
                        target_in_diff=target_in_diff,
                        changed_anchor_ratio=changed_anchor_ratio,
                        remaining_cost_ratio=_rem_cost_ratio(),
                        failure_signature_unchanged=sig_unchanged,
                        has_issue_example=has_issue_ex,
                        has_neighbor_test=has_nb_test,
                        issue_contract=issue_contract,
                        has_exact_symbol=has_exact_sym,
                        has_editable_span=has_edit_span,
                    )
                    rep_plan = _dispatch(obs_rep)
                    r_acts = {a.op: a for a in rep_plan.actions}
                    if not rep_plan.is_default:
                        applied_primitives.extend(a.op for a in rep_plan.actions)

                    repair_origin = str(getattr(r_acts.get("set_repair_origin"), "origin", "current_patch"))
                    if repair_origin == "base":
                        _reset_worktree_to_base(work_dir)

                    active_finding = finding
                    reexp_turns = 0
                    if "handoff_to_explorer_with_evidence" in r_acts:
                        exp_act = r_acts["handoff_to_explorer_with_evidence"]
                        focus = str(getattr(exp_act, "focus", "alternative_location"))
                        max_exp_t = int(getattr(exp_act, "max_turns", 2))
                        err_snip = (
                            repro_att1_outcome.stderr[:900]
                            if repro_att1_outcome is not None
                            else (verdict_att1.failure_diagnosis if verdict_att1 else "Attempt 1 produced no valid fix")
                        )
                        exp_brief = (
                            f"Cross-role re-localization request (focus=`{focus}`):\n"
                            f"Attempt-1 modified {att1_mod_files} with failure `{repro_status_obs}` / `{public_att1_status}`.\n"
                            f"Prior Diff:\n```diff\n{att1_diff[:1400]}\n```\n"
                            f"Error/Traceback:\n```\n{err_snip}\n```\n"
                            f"Inspect `{focus}` and emit an updated FindingPacket pinpointing the true responsible code."
                        )
                        exp_pol = StructuredGuidancePolicyWrapper(
                            explorer_factory(),
                            header=f"Cross-Role Re-Localization ({focus})",
                            body=exp_brief,
                        )
                        reexp_out = _make_runner(base_proxy).run_role(
                            run_id=run_id,
                            root_run_id=run_id,
                            branch_id=branch_id,
                            role="explorer",
                            issue_prompt=issue_prompt,
                            policy=exp_pol,
                            start_step_idx=next_step,
                            attempt=2,
                            max_patch_attempts=cfg.max_patch_attempts,
                            max_turns=max_exp_t,
                            parent_checkpoint_id=last_ckpt,
                            phase="baseline",
                        )
                        reexp_turns = reexp_out.turns_executed
                        next_step = reexp_out.last_step_idx + 1
                        last_ckpt = reexp_out.last_checkpoint_id
                        active_finding = attach_code_anchors_to_finding(
                            reexp_out.finding or active_finding,
                            reexp_out.working_turns,
                            work_dir,
                            max_anchors=cfg.max_anchor_count,
                            max_total_chars=cfg.max_evidence_chars,
                        )

                    if "select_evidence" in r_acts:
                        se = r_acts["select_evidence"]
                        active_finding = select_code_anchors(
                            active_finding,
                            mode=str(getattr(se, "mode", "failure_frame")),
                            top_k=int(getattr(se, "top_k", cfg.max_anchor_count)),
                            issue_prompt=issue_prompt,
                            failure_stderr=repro_att1_outcome.stderr if repro_att1_outcome else "",
                            neighbor_tests=neighbor_tests,
                        )

                    pat2_proxy: ToolProxyProtocol = base_proxy
                    if "constrain_reads" in r_acts:
                        cr = r_acts["constrain_reads"]
                        anchor_files = {str(a.get("path", "")) for a in active_finding.code_anchors if a.get("path")}
                        pat2_proxy = ConstrainedReadProxyWrapper(
                            base_proxy,
                            max_reads=int(getattr(cr, "max_reads", 2)),
                            scope=str(getattr(cr, "scope", "anchor_files")),
                            anchor_files=anchor_files,
                            allow_single_fallback=bool(getattr(cr, "allow_single_fallback", False)),
                            runtime_state=state,
                            has_nonempty_diff_fn=lambda: bool(_deterministic_git_patch(work_dir)[1].strip()),
                            remaining_turns_fn=lambda: max(2, cfg.patcher_attempt2_turns - reexp_turns),
                            remaining_budget_fn=_rem_cost_ratio,
                        )

                    fb_blocks: list[str] = []
                    if repro_artifact is not None and repro_att1_outcome is not None and "force_repro_diff_feedback_to_patcher" in r_acts:
                        fb_mode = str(getattr(r_acts["force_repro_diff_feedback_to_patcher"], "mode", "expected_actual"))
                        fb_blocks.append(
                            build_repro_feedback_packet(
                                mode=fb_mode,
                                repro=repro_artifact,
                                bad_outcome=repro_att1_outcome,
                                current_diff=att1_diff,
                                repro_origin=repair_origin,
                            )
                        )
                    elif zero_edit_att1:
                        fb_blocks.append(
                            "Attempt 1 produced ZERO source edits. Use the Verified Code Anchors above and apply a concrete `apply_file_edit`."
                        )
                    elif verdict_att1 is not None:
                        fb_blocks.append(
                            f"Attempt 1 failed public verification (`{public_att1_status}`): {verdict_att1.failure_diagnosis}\n"
                            f"Blocking issues: {verdict_att1.blocking_issues}"
                        )
                    if "request_edit" in r_acts:
                        em = str(getattr(r_acts["request_edit"], "mode", "minimal"))
                        fb_blocks.append(f"Edit Mode Requested: `{em}` — prioritize a clean direct edit.")

                    pat2_pol: RolePolicy = patcher_factory()
                    if fb_blocks:
                        pat2_pol = StructuredGuidancePolicyWrapper(
                            pat2_pol,
                            header="Attempt-2 Repair Feedback",
                            body="\n\n".join(fb_blocks),
                        )

                    eff_pat2_turns = max(2, cfg.patcher_attempt2_turns - reexp_turns)
                    pat2_out = _make_runner(pat2_proxy).run_role(
                        run_id=run_id,
                        root_run_id=run_id,
                        branch_id=branch_id,
                        role="patcher",
                        issue_prompt=issue_prompt,
                        policy=pat2_pol,
                        start_step_idx=next_step,
                        attempt=2,
                        max_patch_attempts=cfg.max_patch_attempts,
                        max_turns=eff_pat2_turns,
                        parent_checkpoint_id=last_ckpt,
                        finding=active_finding,
                        previous_verdict=verdict_att1,
                        phase="baseline",
                        retry_increment_on_first_step=1,
                    )
                    next_step = pat2_out.last_step_idx + 1
                    last_ckpt = pat2_out.last_checkpoint_id

                    final_mod_files, final_diff = _deterministic_git_patch(work_dir)

                    if final_diff.strip() and repro_artifact is not None and repro_artifact.is_valid_base:
                        rep_fin = execute_repro_script(
                            repro_artifact.script_code,
                            work_dir,
                            allowed_failure_kinds=repro_artifact.contract.allowed_failure_kinds,
                            python_executable=python_executable,
                            pythonpath_sub=pythonpath_sub,
                            timeout_seconds=cfg.repro_timeout_seconds,
                        )
                        repro_final_passed = rep_fin.status == "PASSED"
                    else:
                        repro_final_passed = repro_att1_passed if final_diff.strip() else False

                    if final_diff.strip() and cfg.enable_verifier_llm and _rem_cost_ratio() > 0.02:
                        patch_prop2 = PatchProposal(
                            modified_files=final_mod_files,
                            patch_diff=final_diff,
                            change_summary=pat2_out.patch_summary,
                        )
                        ver2_out = _make_runner(base_proxy).run_role(
                            run_id=run_id,
                            root_run_id=run_id,
                            branch_id=branch_id,
                            role="verifier",
                            issue_prompt=issue_prompt,
                            policy=verifier_factory(),
                            start_step_idx=next_step,
                            attempt=2,
                            max_patch_attempts=cfg.max_patch_attempts,
                            max_turns=cfg.verifier_turns,
                            parent_checkpoint_id=last_ckpt,
                            patch_proposal=patch_prop2,
                            phase="baseline",
                        )
                        v2 = _enforce_verifier_test_proof(
                            ver2_out.verdict,
                            ver2_out.observed_pytest_pass,
                            ver2_out.last_pytest_returncode,
                            ver2_out.last_pytest_artifact_sha256,
                            has_nonempty_diff=True,
                        )
                        public_final_status = "PASS" if (v2.decision == "pass" and v2.tests_passed) else "FAIL"
                    else:
                        public_final_status = "NOT_RUN" if final_diff.strip() else "FAIL"
                else:
                    final_mod_files, final_diff = att1_mod_files, att1_diff
                    repro_final_passed = repro_att1_passed
                    public_final_status = public_att1_status

                if hidden_eval_fn is not None:
                    resolved = bool(hidden_eval_fn(work_dir)) if final_diff.strip() else False
                else:
                    resolved = bool(
                        final_diff.strip()
                        and (repro_final_passed is not False)
                        and (public_final_status == "PASS" or (not cfg.enable_verifier_llm and repro_final_passed is True))
                    )
                run_rec.resolved = resolved
                run_rec.status = "passed" if resolved else "failed"

            except BudgetExceededError as exc:
                err_str = repr(exc)
                valid_completion = False
                # Recover any valid patch already written to work_dir before budget cap fired!
                final_mod_files, final_diff = _deterministic_git_patch(work_dir)
                if final_diff.strip():
                    if repro_artifact is not None and repro_artifact.is_valid_base:
                        rep_fin = execute_repro_script(
                            repro_artifact.script_code,
                            work_dir,
                            allowed_failure_kinds=repro_artifact.contract.allowed_failure_kinds,
                            python_executable=python_executable,
                            pythonpath_sub=pythonpath_sub,
                            timeout_seconds=cfg.repro_timeout_seconds,
                        )
                        repro_final_passed = rep_fin.status == "PASSED"
                    if hidden_eval_fn is not None:
                        resolved = bool(hidden_eval_fn(work_dir))
                run_rec.resolved = resolved
                run_rec.status = "passed" if resolved else "budget_exhausted"
            except Exception as exc:
                err_str = repr(exc)
                valid_completion = False
                final_mod_files, final_diff = _deterministic_git_patch(work_dir)
                run_rec.resolved = False
                run_rec.status = "error"
            finally:
                run_rec.finished_at = utc_now_iso()
                self.store.save_run(run_rec)

        bsum = self.budget.summary(run_id)
        if shared_prefix_used:
            # Physical incremental spend for this branch is bsum + repro; deployment-equivalent adds shared prefix!
            suffix_cost_dec = to_decimal(f"{float(bsum.model_cost_usd) + repro_cost_usd:.8f}")
            total_cost_dec = prefix_cost_dec + suffix_cost_dec
            total_tokens = prefix_tokens_val + int(bsum.total_tokens) + repro_tokens
        else:
            total_cost_dec = to_decimal(f"{float(bsum.model_cost_usd) + repro_cost_usd:.8f}")
            suffix_cost_dec = max(Decimal("0"), total_cost_dec - prefix_cost_dec)
            total_tokens = int(bsum.total_tokens) + repro_tokens

        total_cost = round(float(total_cost_dec), 6)
        if total_cost > cfg.per_task_budget_usd * 1.15:
            budget_violation = True

        return V3TaskRunOutcome(
            arm=arm,
            task_id=task_id,
            repo=repo,
            split=split,
            shared_config_hash=self.shared_config_hash,
            registry_hash=self.registry.registry_hash,
            attempts=attempts,
            resolved=resolved,
            diff_nonempty=bool(final_diff.strip()),
            modified_files=final_mod_files,
            final_diff=final_diff,
            zero_edit_attempt1=zero_edit_att1,
            repeated_read_ratio_attempt1=rep_read_ratio_att1,
            first_edit_turn=first_edit_t,
            repro_base_valid=bool(repro_artifact and repro_artifact.is_valid_base),
            repro_strategy=repro_strategy_used,
            repro_attempt1_passed=repro_att1_passed,
            repro_final_passed=repro_final_passed,
            public_attempt1_status=public_att1_status,
            public_final_status=public_final_status,
            attempt2_triggered=attempt2_triggered,
            attempt2_rescued=bool(attempt2_triggered and resolved),
            fired_skills=sorted(state.fired_skills),
            intervention_log=list(state.intervention_log),
            observations_log=observations_log,
            cost_usd=total_cost,
            tokens=total_tokens,
            repro_cost_usd=round(repro_cost_usd, 6),
            repro_tokens=repro_tokens,
            prefix_cost_usd=round(float(prefix_cost_dec), 6),
            suffix_cost_usd=round(float(suffix_cost_dec), 6),
            shared_prefix_used=shared_prefix_used,
            domain_eligible=domain_eligible,
            applied_primitives=sorted(set(applied_primitives)),
            fallback_used=state.fallback_used,
            fallback_telemetry={
                "fallback_requested": state.fallback_requested,
                "fallback_used": state.fallback_used,
                "fallback_reason": state.fallback_reason,
                "reads_before_fallback": state.reads_before_fallback,
                "reads_after_fallback": state.reads_after_fallback,
            },
            valid_completion=valid_completion,
            shadow_boundary_logged=shadow_boundary_logged,
            budget_violation=budget_violation,
            invalid_action=False,
            error=err_str[:240],
            replay_snapshot=replay_snapshot,
        )


def replay_attempt2_from_snapshot(
    *,
    snapshot: dict[str, Any],
    base_repo_dir: Path,
    registry: SkillRegistry | None,
    arm_name: str,
    controller: DeterministicController,
    explorer_factory: Callable[[], RolePolicy],
    patcher_factory: Callable[[], RolePolicy],
    verifier_factory: Callable[[], RolePolicy],
    hidden_eval_fn: Callable[[Path], bool],
    budget_usd_cap: float = 0.025,
    budget_token_cap: int = 120_000,
    patcher_max_turns: int = 6,
    python_executable: str | None = None,
    pythonpath_sub: str = ".",
) -> RepairSuffixOutcome:
    """Counterfactually replay Attempt-2 directly from a saved V3 Attempt-1 snapshot under ANY SkillRegistry."""
    obs_dict = dict(snapshot["obs_repair_ready"])
    obs = Observation(**obs_dict)
    dispatcher = SkillDispatcher(registry=registry)
    plan = dispatcher.dispatch(obs, TaskSkillRuntimeState())

    finding = FindingPacket.model_validate(snapshot["finding"])
    repro_d = snapshot.get("repro_artifact")
    bad_out_d = snapshot.get("repro_attempt1_outcome")

    if repro_d is not None and bad_out_d is not None:
        repro = CalibratedReproArtifact(
            task_id=repro_d["task_id"],
            script_code=repro_d["script_code"],
            script_sha256=repro_d["script_sha256"],
            contract=ReproContract(
                issue_requirement=repro_d["contract"]["issue_requirement"],
                expected_behavior=repro_d["contract"]["expected_behavior"],
                allowed_failure_kinds=tuple(repro_d["contract"]["allowed_failure_kinds"]),
                strategy=repro_d["contract"].get("strategy", "issue_example"),
            ),
            is_valid_base=bool(repro_d["is_valid_base"]),
            is_frozen=bool(repro_d["is_frozen"]),
            calibration_rounds=int(repro_d["calibration_rounds"]),
            base_outcome_1=ReproExecOutcome(**repro_d["base_outcome_1"]),
            base_outcome_2=ReproExecOutcome(**repro_d["base_outcome_2"]) if repro_d.get("base_outcome_2") else None,
            total_cost_usd=float(repro_d["total_cost_usd"]),
            total_tokens=int(repro_d["total_tokens"]),
        )
        bad_out = ReproExecOutcome(**bad_out_d)
    else:
        # Fallback placeholder when Attempt 1 failed without a Base-valid repro (e.g., empty diff)
        dummy_out = ReproExecOutcome(
            status="ENV_ERROR",
            returncode=-1,
            reached_target=False,
            failure_kind="NONE",
            failure_signature="NO_REPRO",
        )
        repro = CalibratedReproArtifact(
            task_id=str(snapshot["task_id"]),
            script_code="print('CAUSALEVO_ASSERTION_REACHED')\n",
            script_sha256="none",
            contract=ReproContract(
                issue_requirement=str(snapshot["issue_prompt"])[:200],
                expected_behavior="Fix issue cleanly",
                allowed_failure_kinds=("ASSERTION",),
            ),
            is_valid_base=False,
            is_frozen=True,
            calibration_rounds=0,
            base_outcome_1=dummy_out,
            base_outcome_2=None,
            total_cost_usd=0.0,
            total_tokens=0,
        )
        bad_out = dummy_out

    return execute_repair_ready_suffix(
        task_id=str(snapshot["task_id"]),
        repo=str(snapshot["repo"]),
        issue_prompt=str(snapshot["issue_prompt"]),
        base_repo_dir=base_repo_dir,
        prior_bad_diff=str(snapshot.get("attempt1_diff", "")),
        initial_finding=finding,
        repro=repro,
        bad_repro_outcome=bad_out,
        plan=plan,
        arm_name=arm_name,
        controller=controller,
        explorer_factory=explorer_factory,
        patcher_factory=patcher_factory,
        verifier_factory=verifier_factory,
        hidden_eval_fn=hidden_eval_fn,
        budget_usd_cap=budget_usd_cap,
        budget_token_cap=budget_token_cap,
        patcher_max_turns=patcher_max_turns,
        python_executable=python_executable,
        pythonpath_sub=pythonpath_sub,
    )
