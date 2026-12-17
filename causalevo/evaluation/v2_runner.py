from __future__ import annotations

import json
import subprocess
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from causalevo.attribution.action_evolver import (
    ActionFamilyPolicy,
    BaselineGuardMetrics,
    CHALLENGERS_BY_BUCKET,
    DevGateInputV2,
    DevGateReportV2,
    PairedActionObservation,
    PairedActionPolicyEvolver,
)
from causalevo.attribution.action_families import (
    TraceDiagnosticState,
    diagnose_failed_trace,
    reference_action,
    select_second_cascade_action,
)
from causalevo.attribution.dependency_graph import build_execution_dependency_graph
from causalevo.attribution.interventions import (
    A2_TEMPLATE_VERSION,
    ROLE_INTERVENTION_TEMPLATES,
    InterventionPromptWrapper,
)
from causalevo.core.schemas import (
    ActionEvaluationCacheEntry,
    ActionExecutionCacheEntry,
    ActionFamily,
    ActionPolicyRevision,
    BudgetLimits,
    VerificationVerdictV2,
)
from causalevo.evaluation.action_cache import (
    EXECUTOR_VERSION_V2,
    ActionCacheManager,
    CostAccountingLedger,
    canonical_json_sha256,
    compute_checkpoint_state_hash,
    compute_environment_digest,
    compute_evaluation_key,
    compute_execution_key,
    compute_patch_hash,
)
from causalevo.evaluation.baselines import FailedTaskSpec
from causalevo.evaluation.budget import BudgetExceededError, BudgetLedger
from causalevo.evaluation.metrics import (
    PairedComparisonReport,
    paired_comparison,
)
from causalevo.evaluation.swebench_suite import MaterializedTask
from causalevo.evaluation.task_suite import (
    get_default_benchmark_tasks,
    make_simulated_policy_factories,
    materialize_task_repo,
)
from causalevo.evaluation.verifier_gate import (
    VERIFIER_VERSION_V2,
    FrozenReproScript,
    PytestStructuredOutcome,
    VerifiedCandidateItem,
    VerificationReliabilitySummary,
    compute_verification_reliability_metrics,
    evaluate_two_tier_verification,
    generate_frozen_repro_script_llm,
    parse_pytest_output,
    select_best_verified_candidate,
)
from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.controller import (
    DeterministicController,
    TeamRunResult,
    _deterministic_git_patch,
)
from causalevo.runtime.llm_policy import OpenAICompatibleChatClient, OpenAIRolePolicy
from causalevo.runtime.role_runner import RolePolicy
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


@dataclass(frozen=True)
class BudgetSplitV2:
    """Unified fair budget split shared identically across all 6 methods in the 3x2 matrix."""

    total_usd: float = 0.040
    total_tokens: int = 160_000
    action1_usd: float = 0.018
    action1_tokens: int = 75_000
    action2_base_usd: float = 0.018
    action2_base_tokens: int = 75_000
    verify_reserve_usd: float = 0.004
    verify_reserve_tokens: int = 10_000
    min_action_usd: float = 0.002
    min_action_tokens: int = 8_000

    @classmethod
    def from_total(cls, total_usd: float = 0.040, total_tokens: int = 160_000) -> BudgetSplitV2:
        """Build a consistent unified split keeping Action1 + Action2 + Verify == Total."""
        if total_usd <= 0.0 or total_tokens <= 0:
            raise ValueError("total_usd and total_tokens must be > 0")
        verify_usd = round(total_usd * 0.10, 6)
        verify_tok = max(1_000, int(total_tokens * (10.0 / 160.0)))
        a1_usd = round((total_usd - verify_usd) / 2.0, 6)
        a2_usd = round(total_usd - verify_usd - a1_usd, 6)
        a1_tok = max(1_000, (total_tokens - verify_tok) // 2)
        a2_tok = max(1_000, total_tokens - verify_tok - a1_tok)
        return cls(
            total_usd=round(total_usd, 6),
            total_tokens=int(total_tokens),
            action1_usd=a1_usd,
            action1_tokens=a1_tok,
            action2_base_usd=a2_usd,
            action2_base_tokens=a2_tok,
            verify_reserve_usd=verify_usd,
            verify_reserve_tokens=verify_tok,
            min_action_usd=min(0.002, round(a1_usd * 0.15, 6)),
            min_action_tokens=min(8_000, max(500, a1_tok // 8)),
        )


@dataclass
class V2TaskExecutionResult:
    task_id: str
    repo: str
    bucket: str
    method: str
    actions_executed: list[str]
    execution_keys: list[str]
    verdicts: list[dict[str, Any]]
    selected_action: str | None
    selected_verdict_status: str
    declared_recovered: bool
    selected_recovered: bool
    oracle_recovered: bool
    early_stopped: bool
    logical_cost_usd: float
    logical_tokens: int
    verification_cost_usd: float
    budget_violation: bool = False
    candidate_pool_records: list[tuple[VerificationVerdictV2 | None, bool, bool]] = field(
        default_factory=list
    )


@dataclass
class V2BenchmarkReport:
    mode: Literal["simulated", "live"]
    experiment_id: str
    budget_split: dict[str, Any]
    train_repos: list[str]
    dev_repos: list[str]
    heldout_repos: list[str]
    baseline_total_counts: dict[str, int]
    baseline_resolved_counts: dict[str, int]
    baseline_failed_counts: dict[str, int]
    active_policy_version: str
    candidate_policy_version: str
    evolution_audit: dict[str, Any]
    dev_gate_report: dict[str, Any]
    heldout_method_summary: dict[str, dict[str, Any]]
    causal_contrasts: list[dict[str, Any]]
    interaction_effect: dict[str, Any]
    cost_accounting: dict[str, Any]
    variance_spot_checks: list[dict[str, Any]] = field(default_factory=list)


def _extract_observed_pytest_from_branch(
    store: SQLiteStore,
    artifacts: ContentAddressedArtifactStore,
    branch_run_id: str,
) -> PytestStructuredOutcome | None:
    """Extract structured pytest outcome from the last run_pytest MCP audit on a branch."""
    audits = [a for a in store.list_mcp_audits(branch_run_id) if a.tool_name == "run_pytest"]
    if not audits:
        return None
    last = audits[-1]
    raw_text = ""
    if last.artifact_sha256:
        try:
            raw_text = artifacts.read_text(last.artifact_sha256)
        except Exception:
            raw_text = ""
    if not raw_text and last.error:
        raw_text = last.error
    rc = 0 if last.succeeded else 1
    parsed = parse_pytest_output(raw_text, rc, timed_out=("timeout" in raw_text.lower()))
    # In simulated/mock tools where raw text lacks pytest summary lines, honor explicit tool success
    if parsed.collected == 0 and last.succeeded and not raw_text.strip():
        return PytestStructuredOutcome(
            returncode=0,
            collected=1,
            passed=1,
            failed=0,
            errors=0,
            skipped=0,
            xfailed=0,
            raw_summary="simulated_pytest_pass",
        )
    return parsed


def _apply_patch_to_temp_copy(base_repo_dir: Path, patch_diff: str, dest_dir: Path) -> bool:
    """Materialize a cached patch_diff onto a clean copy of base_repo_dir for cache-hit re-verification."""
    import shutil

    shutil.copytree(base_repo_dir, dest_dir, dirs_exist_ok=True)
    if not patch_diff.strip():
        return True
    proc = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=patch_diff,
        cwd=str(dest_dir),
        capture_output=True,
        text=True,
        timeout=20,
    )
    return proc.returncode == 0


class CausalEvoV2Runner:
    """Fused v2 3x2 Benchmark & Self-Evolution Pipeline (Codex-Aligned).

    6-Method 3x2 Matrix:
      - k=1: R0@1 (A0), R6@1 (structural prior), R5v2@1 (Dirichlet-shrunk evolved policy)
      - k=2: R0@2 (2 independent A0), R6_cascade@2 (R6 + fixed heterogeneous 2nd),
             R7_evolved@2 (R5v2 + same fixed heterogeneous 2nd)

    Strict Invariants Enforced:
      1. Split `execution_key` & `evaluation_key` caches (cache hits never discount logical policy cost!).
      2. `R0@2` runs `replicate_id=0` and `replicate_id=1` (NEVER collides on cache!).
      3. Second cascade action ALWAYS forks cleanly from initial failed trace (never polluted by Action 1).
      4. Online selection uses ONLY two-tier visible verification (`VERIFIED_PROXY > UNVERIFIED > REJECTED`).
      5. Offline training uses ONLY `train_oracle` labels (NEVER online verifier outputs).
      6. Strict three-state Dev gate (`PROMOTE_EXPLORATORY / INSUFFICIENT_EVIDENCE / REJECT_DOMINATED`)
         guarded against BOTH `R0` and `R6`.
    """

    def __init__(
        self,
        *,
        output_dir: str | Path,
        mode: Literal["simulated", "live"] = "simulated",
        llm_client: OpenAICompatibleChatClient | None = None,
        tasks: list[Any] | None = None,
        task_materializer: Callable[..., MaterializedTask] | None = None,
        experiment_id: str = "causalevo_v2_bench",
        budget_split: BudgetSplitV2 | None = None,
        max_total_cost_usd: float | None = None,
        max_turns_per_role: int = 8,
        max_patch_attempts: int = 1,
        beta: float = 0.1,
        prior_strength: float = 6.0,
        min_train_tasks: int = 5,
        min_discordant: int = 2,
        min_prob_positive: float = 0.80,
        enable_layer2_repro: bool = False,
        forbid_test_edits: bool = True,
        reuse_existing_b1: bool = False,
        seed: int = 42,
    ) -> None:
        if mode == "live" and llm_client is None:
            raise ValueError("mode='live' requires an OpenAICompatibleChatClient")
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.llm_client = llm_client
        self.tasks = tasks if tasks is not None else get_default_benchmark_tasks()
        self.task_materializer = task_materializer
        self.experiment_id = experiment_id
        self.budget_split = budget_split or BudgetSplitV2()
        self.max_total_cost_usd = max_total_cost_usd
        self.max_turns_per_role = max_turns_per_role
        self.max_patch_attempts = max_patch_attempts
        self.beta = float(beta)
        self.prior_strength = float(prior_strength)
        self.enable_layer2_repro = enable_layer2_repro
        self.forbid_test_edits = forbid_test_edits
        self.reuse_existing_b1 = reuse_existing_b1
        self.seed = seed

        self.store = SQLiteStore(self.output_dir / "causalevo_v2.db")
        self.artifacts = ContentAddressedArtifactStore(self.output_dir / "artifacts")
        self.checkpoints = CheckpointManager(
            self.store, self.artifacts, self.output_dir / "branches"
        )
        per_run_cap = min(20.0, max_total_cost_usd) if max_total_cost_usd else 20.0
        self.budget = BudgetLedger(
            self.store,
            limits=BudgetLimits(max_tokens=500_000, max_cost_usd=per_run_cap, max_steps=100),
        )
        self.cache = ActionCacheManager(self.store)
        self.ledger = CostAccountingLedger()
        self.evolver = PairedActionPolicyEvolver(
            self.store,
            beta=self.beta,
            prior_strength=self.prior_strength,
            budget_reference_usd=self.budget_split.total_usd,
            min_tasks=min_train_tasks,
            min_discordant=min_discordant,
            min_prob_positive=min_prob_positive,
            seed=seed,
        )
        self._frozen_repros: dict[str, FrozenReproScript | None] = {}

    def _check_global_cap(self, tag: str) -> None:
        if self.max_total_cost_usd is None:
            return
        spent = self.store.total_spent_usd()
        if spent >= self.max_total_cost_usd:
            raise BudgetExceededError(
                f"Global v2 cost stop-loss triggered before {tag}: "
                f"spent=${spent:.6f} >= cap=${self.max_total_cost_usd:.6f}"
            )

    def _model_signature(self) -> tuple[str, dict[str, Any]]:
        if self.mode == "live" and self.llm_client is not None:
            cfg = self.llm_client.config
            return (
                str(cfg.wire_model),
                {"temperature": float(cfg.temperature), "max_tokens": int(cfg.max_tokens)},
            )
        return ("simulated_deterministic_v2", {"temperature": 0.0, "seed": self.seed})

    def _policy_factories(
        self, task: Any
    ) -> tuple[Callable[[], RolePolicy], Callable[[], RolePolicy], Callable[[], RolePolicy]]:
        if self.mode == "live":
            assert self.llm_client is not None
            client = self.llm_client
            return (
                lambda: OpenAIRolePolicy(client, role="explorer"),
                lambda: OpenAIRolePolicy(client, role="patcher"),
                lambda: OpenAIRolePolicy(client, role="verifier"),
            )
        return make_simulated_policy_factories(task)

    def _materialize_task(self, task: Any, *, reuse_existing: bool = False) -> MaterializedTask:
        if self.task_materializer is not None:
            try:
                return self.task_materializer(task, self.output_dir, reuse_existing=reuse_existing)
            except TypeError:
                return self.task_materializer(task, self.output_dir)
        repo_dir, hidden_eval = materialize_task_repo(task, self.output_dir)
        return MaterializedTask(repo_dir=repo_dir, hidden_eval_fn=hidden_eval)

    def _get_or_freeze_repro(
        self,
        task: Any,
        base_repo_dir: Path,
    ) -> FrozenReproScript | None:
        if not self.enable_layer2_repro:
            return None
        if task.task_id in self._frozen_repros:
            return self._frozen_repros[task.task_id]
        repro: FrozenReproScript | None = None
        if self.mode == "live" and self.llm_client is not None:
            self._check_global_cap(f"repro:{task.task_id}")
            repro = generate_frozen_repro_script_llm(
                llm_client=self.llm_client,
                issue_prompt=task.issue_prompt,
                base_repo_dir=base_repo_dir,
                budget_ledger=self.budget,
                max_cost_usd=self.budget_split.verify_reserve_usd,
            )
            if repro is not None and (repro.generation_cost_usd > 0.0 or repro.generation_tokens > 0):
                self.budget.record(
                    run_id=f"repro_{task.task_id}",
                    root_run_id=f"repro_{task.task_id}",
                    branch_id="repro",
                    step_idx=0,
                    role="verifier",
                    phase="eval",
                    model_name=self.llm_client.config.model_name,
                    input_tokens=repro.generation_tokens,
                    output_tokens=0,
                    reported_cost_usd=repro.generation_cost_usd,
                    enforce_limit=False,
                )
                self.ledger.physical_api_spend_usd += repro.generation_cost_usd
                self.ledger.physical_api_tokens += repro.generation_tokens
            print(
                f"[V2 REPRO] {task.task_id:26s} frozen={repro is not None} "
                f"usd=${(repro.generation_cost_usd if repro else 0.0):.5f} "
                f"cum_usd=${self.store.total_spent_usd():.5f}",
                flush=True,
            )
        self._frozen_repros[task.task_id] = repro
        return repro

    def _run_initial_b1_split(
        self, split_tasks: list[Any]
    ) -> list[tuple[Any, FailedTaskSpec, TraceDiagnosticState, DeterministicController, MaterializedTask]]:
        failed: list[
            tuple[Any, FailedTaskSpec, TraceDiagnosticState, DeterministicController, MaterializedTask]
        ] = []
        existing_main: dict[tuple[str, str, str], Any] = {}
        if self.reuse_existing_b1:
            for r in self.store.list_runs():
                if r.branch_id == "main":
                    existing_main[(r.split, r.repo, r.task_id)] = r

        for task in split_tasks:
            db_split = {"train": "train", "dev": "val", "heldout": "test"}[task.split]
            ex = existing_main.get((db_split, task.repo, task.task_id))
            if self.reuse_existing_b1 and ex is not None:
                if ex.resolved:
                    continue
                ckpts = self.store.list_checkpoints(ex.run_id)
                if not ckpts:
                    continue
                mat = self._materialize_task(task, reuse_existing=True)
                proxy = RoleMCPProxy(
                    repo_dir=mat.repo_dir,
                    store=self.store,
                    artifacts=self.artifacts,
                    python_executable=mat.python_executable,
                    pythonpath_sub=mat.pythonpath_sub,
                )
                ctrl = DeterministicController(
                    store=self.store,
                    artifacts=self.artifacts,
                    checkpoints=self.checkpoints,
                    budget=self.budget,
                    mcp_proxy=proxy,
                    repo_dir=mat.repo_dir,
                    max_patch_attempts=self.max_patch_attempts,
                    max_turns_per_role=self.max_turns_per_role,
                )
                graph = build_execution_dependency_graph(self.store, ex.run_id, branch_id="main")
                diag = diagnose_failed_trace(
                    store=self.store,
                    graph=graph,
                    s0_checkpoint_id=ckpts[0].checkpoint_id,
                    repo_dir=mat.repo_dir,
                )
                spec = FailedTaskSpec(
                    task_id=task.task_id,
                    repo=task.repo,
                    failed_run_id=ex.run_id,
                    branch_id="main",
                    issue_prompt=task.issue_prompt,
                    first_checkpoint_id=ckpts[0].checkpoint_id,
                )
                failed.append((task, spec, diag, ctrl, mat))
                continue

            self._check_global_cap(f"B1[{task.split}:{task.task_id}]")
            mat = self._materialize_task(task, reuse_existing=False)
            proxy = RoleMCPProxy(
                repo_dir=mat.repo_dir,
                store=self.store,
                artifacts=self.artifacts,
                python_executable=mat.python_executable,
                pythonpath_sub=mat.pythonpath_sub,
            )
            ctrl = DeterministicController(
                store=self.store,
                artifacts=self.artifacts,
                checkpoints=self.checkpoints,
                budget=self.budget,
                mcp_proxy=proxy,
                repo_dir=mat.repo_dir,
                max_patch_attempts=self.max_patch_attempts,
                max_turns_per_role=self.max_turns_per_role,
            )
            exp_f, pat_f, ver_f = self._policy_factories(task)
            res = ctrl.run_task(
                task_id=task.task_id,
                repo=task.repo,
                issue_prompt=task.issue_prompt,
                explorer_policy=exp_f(),
                patcher_policy=pat_f(),
                verifier_policy=ver_f(),
                split=db_split,
                hidden_eval_fn=mat.hidden_eval_fn,
            )
            if res.run_record.status == "error":
                err_detail = str(res.run_record.metadata.get("error", ""))
                if any(
                    tok in err_detail
                    for tok in ("URLError", "SSLError", "SSLEOFError", "LLMHTTPError", "TimeoutError")
                ):
                    raise RuntimeError(
                        f"Transport error during B1 for {task.task_id}: {err_detail}"
                    )
            if self.mode == "live":
                print(
                    f"[V2 B1 {task.split:7s}] {task.task_id:26s} status={res.run_record.status:16s} "
                    f"hidden={res.hidden_eval_passed} tok={res.budget_summary.total_tokens:6d} "
                    f"usd=${res.budget_summary.model_cost_usd:.5f} cum_usd=${self.store.total_spent_usd():.5f}",
                    flush=True,
                )
            if not res.run_record.resolved:
                ckpts = self.store.list_checkpoints(res.run_record.run_id)
                if not ckpts:
                    continue
                graph = build_execution_dependency_graph(
                    self.store, res.run_record.run_id, branch_id="main"
                )
                diag = diagnose_failed_trace(
                    store=self.store,
                    graph=graph,
                    s0_checkpoint_id=ckpts[0].checkpoint_id,
                    repo_dir=mat.repo_dir,
                    final_patch_diff=res.patch_proposal.patch_diff if res.patch_proposal else None,
                )
                spec = FailedTaskSpec(
                    task_id=task.task_id,
                    repo=task.repo,
                    failed_run_id=res.run_record.run_id,
                    branch_id="main",
                    issue_prompt=task.issue_prompt,
                    first_checkpoint_id=ckpts[0].checkpoint_id,
                )
                failed.append((task, spec, diag, ctrl, mat))
        return failed

    def execute_and_verify_action(
        self,
        *,
        task: Any,
        spec: FailedTaskSpec,
        diag: TraceDiagnosticState,
        ctrl: DeterministicController,
        mat: MaterializedTask,
        action_family: ActionFamily,
        method_tag: str,
        budget_usd_cap: float,
        budget_token_cap: int,
        replicate_id: int = 0,
        is_evolution: bool = False,
    ) -> tuple[ActionExecutionCacheEntry, VerificationVerdictV2, bool]:
        """Execute ONE recovery action with split execution/evaluation caching & two-tier verification.

        Returns `(exec_entry, verdict_v2, was_exec_cache_hit)`.
        """
        if action_family == "A1_write_local_repair":
            if diag.a1_anchor is None:
                raise ValueError(
                    f"Action A1_write_local_repair is illegal for restart_only task {task.task_id}"
                )
            ckpt_id = diag.a1_anchor.checkpoint_id
            intervention_desc = {
                "type": "A1_write_local_repair",
                "operator": ROLE_INTERVENTION_TEMPLATES["patcher"]["operator_name"],
                "instruction": ROLE_INTERVENTION_TEMPLATES["patcher"]["instruction"],
            }
        elif action_family == "A2_failure_aware_restart":
            ckpt_id = diag.s0_checkpoint_id
            intervention_desc = {
                "type": "A2_failure_aware_restart",
                "operator": A2_TEMPLATE_VERSION,
                "instruction": diag.objective_a2_summary,
            }
        else:
            ckpt_id = diag.s0_checkpoint_id
            intervention_desc = {"type": "A0_clean_restart", "operator": "none", "instruction": ""}

        ckpt = self.store.get_checkpoint(ckpt_id)
        if ckpt is None:
            raise KeyError(f"Checkpoint not found for {action_family}: {ckpt_id}")

        model_wire, sampling_cfg = self._model_signature()
        env_digest = compute_environment_digest(
            python_executable=mat.python_executable,
            pythonpath_sub=mat.pythonpath_sub,
        )
        ckpt_state_hash = compute_checkpoint_state_hash(ckpt)
        rendered_msg_hash = canonical_json_sha256(
            {
                "issue_prompt": spec.issue_prompt,
                "message_prefix": ckpt.message_prefix,
                "intervention": intervention_desc,
            }
        )
        tool_schema_hash = canonical_json_sha256(ckpt.tool_config_snapshot)

        exec_key = compute_execution_key(
            task_id=task.task_id,
            repo=task.repo,
            base_commit=ckpt.base_commit,
            checkpoint_state_hash=ckpt_state_hash,
            workspace_hash=ckpt.workspace_content_hash,
            rendered_messages_hash=rendered_msg_hash,
            tool_schema_hash=tool_schema_hash,
            model_wire_id=model_wire,
            sampling_config=sampling_cfg,
            budget_usd_cap=budget_usd_cap,
            budget_token_cap=budget_token_cap,
            replicate_id=replicate_id,
            executor_version=EXECUTOR_VERSION_V2,
            environment_digest=env_digest,
        )

        frozen_repro = self._get_or_freeze_repro(task, mat.repo_dir)
        repro_hash = frozen_repro.script_sha256 if frozen_repro is not None else ""

        cached_exec = self.cache.get_execution(exec_key)
        if cached_exec is not None:
            self.ledger.record_execution(
                method=method_tag,
                logical_cost_usd=cached_exec.logical_cost_usd,
                logical_tokens=cached_exec.logical_tokens,
                cache_hit=True,
                is_evolution=is_evolution,
            )
            eval_key = compute_evaluation_key(
                execution_key=exec_key,
                candidate_patch_hash=cached_exec.patch_hash,
                verifier_version=VERIFIER_VERSION_V2,
                frozen_repro_hash=repro_hash,
                environment_digest=env_digest,
            )
            cached_eval = self.cache.get_evaluation(eval_key)
            if cached_eval is not None:
                self.ledger.record_verification(
                    method=method_tag,
                    logical_cost_usd=cached_eval.verdict.verification_cost_usd,
                    logical_tokens=cached_eval.verdict.verification_tokens,
                    cache_hit=True,
                )
                return cached_exec, cached_eval.verdict, True

            # Re-verify cached patch cleanly onto a temporary copy of Base without mutating Base!
            cand_pt = (
                PytestStructuredOutcome(**cached_exec.observed_pytest_summary)
                if cached_exec.observed_pytest_summary
                else None
            )
            with tempfile.TemporaryDirectory(prefix="causalevo_verify_hit_") as tmp:
                tmp_repo = Path(tmp) / "cand"
                applied = _apply_patch_to_temp_copy(mat.repo_dir, cached_exec.patch_diff, tmp_repo)
                verdict = evaluate_two_tier_verification(
                    patch_diff=cached_exec.patch_diff if applied else "",
                    modified_files=cached_exec.modified_files,
                    candidate_repo_dir=tmp_repo if applied else None,
                    base_repo_dir=mat.repo_dir,
                    candidate_pytest=cand_pt,
                    frozen_repro=frozen_repro,
                    python_executable=mat.python_executable,
                    pythonpath_sub=mat.pythonpath_sub,
                    forbid_test_edits=self.forbid_test_edits,
                )
            self.cache.put_evaluation(
                ActionEvaluationCacheEntry(
                    evaluation_key=eval_key,
                    execution_key=exec_key,
                    candidate_patch_hash=cached_exec.patch_hash,
                    verifier_version=VERIFIER_VERSION_V2,
                    frozen_repro_hash=repro_hash,
                    verdict=verdict,
                )
            )
            self.ledger.record_verification(
                method=method_tag,
                logical_cost_usd=verdict.verification_cost_usd,
                logical_tokens=verdict.verification_tokens,
                cache_hit=True,
            )
            return cached_exec, verdict, True

        # --- Cache MISS: execute cleanly from immutable checkpoint ---
        self._check_global_cap(f"{method_tag}:{action_family}:{task.task_id}:r{replicate_id}")
        exp_f, pat_f, ver_f = self._policy_factories(task)
        exp_p = exp_f()
        pat_p = pat_f()
        ver_p = ver_f()

        if action_family == "A1_write_local_repair":
            pat_p = InterventionPromptWrapper(pat_p, role="patcher")
        elif action_family == "A2_failure_aware_restart":
            exp_p = InterventionPromptWrapper(
                exp_p,
                role="explorer",
                custom_operator_name=A2_TEMPLATE_VERSION,
                custom_instruction=diag.objective_a2_summary,
            )
        # Note: A0_clean_restart deliberately uses clean base policies with ZERO wrapper!

        branch_lim = BudgetLimits(
            max_cost_usd=budget_usd_cap,
            max_tokens=budget_token_cap,
            max_wall_clock_seconds=ctrl.budget.limits.max_wall_clock_seconds,
            max_steps=ctrl.budget.limits.max_steps,
        )
        res: TeamRunResult | None = None
        verdict: VerificationVerdictV2
        patch_diff = ""
        mod_files: list[str] = []
        obs_pt: PytestStructuredOutcome | None = None

        try:
            res = ctrl.resume_from_checkpoint(
                ckpt_id,
                explorer_policy=exp_p,
                patcher_policy=pat_p,
                verifier_policy=ver_p,
                branch_name=f"v2_{action_family[:2].lower()}_r{replicate_id}_{uuid.uuid4().hex[:8]}",
                phase="intervention",
                mode=f"v2_{action_family}",
                hidden_eval_fn=mat.hidden_eval_fn,
                extra_budget_limits=branch_lim,
            )
            if res.run_record.status == "error":
                err_detail = str(res.run_record.metadata.get("error", ""))
                if any(
                    tok in err_detail
                    for tok in ("URLError", "SSLError", "SSLEOFError", "LLMHTTPError", "TimeoutError")
                ):
                    raise RuntimeError(
                        f"Transport error during {action_family} for {task.task_id}: {err_detail}"
                    )

            branch_dir = res.restored_branch.branch_dir if res.restored_branch else None
            if branch_dir is not None and branch_dir.exists():
                mod_files, patch_diff = _deterministic_git_patch(branch_dir)
            elif res.patch_proposal is not None:
                mod_files = list(res.patch_proposal.modified_files)
                patch_diff = res.patch_proposal.patch_diff

            obs_pt = _extract_observed_pytest_from_branch(
                self.store, self.artifacts, res.run_record.run_id
            )
            verdict = evaluate_two_tier_verification(
                patch_diff=patch_diff,
                modified_files=mod_files,
                candidate_repo_dir=branch_dir,
                base_repo_dir=mat.repo_dir,
                candidate_pytest=obs_pt,
                frozen_repro=frozen_repro,
                python_executable=mat.python_executable,
                pythonpath_sub=mat.pythonpath_sub,
                forbid_test_edits=self.forbid_test_edits,
            )
        finally:
            if res is not None and res.restored_branch is not None:
                res.restored_branch.cleanup()

        assert res is not None
        patch_hash = compute_patch_hash(patch_diff)
        verifier_pub = bool(
            res.verdict is not None
            and res.verdict.decision == "pass"
            and res.verdict.tests_passed
            and res.run_record.status != "budget_exhausted"
        )
        entry = ActionExecutionCacheEntry(
            execution_key=exec_key,
            task_id=task.task_id,
            repo=task.repo,
            base_commit=ckpt.base_commit,
            action_family=action_family,
            checkpoint_id=ckpt_id,
            checkpoint_state_hash=ckpt_state_hash,
            workspace_hash=ckpt.workspace_content_hash,
            rendered_messages_hash=rendered_msg_hash,
            budget_usd_cap=budget_usd_cap,
            budget_token_cap=budget_token_cap,
            replicate_id=replicate_id,
            run_id=res.run_record.run_id,
            status=res.run_record.status,
            modified_files=mod_files,
            patch_diff=patch_diff,
            patch_hash=patch_hash,
            logical_cost_usd=round(float(res.budget_summary.model_cost_usd), 8),
            logical_tokens=int(res.budget_summary.total_tokens),
            verifier_public_passed=verifier_pub,
            observed_pytest_summary=asdict(obs_pt) if obs_pt is not None else {},
            hidden_eval_passed=res.hidden_eval_passed,
            metadata={"intervention_operator": intervention_desc["operator"]},
        )
        self.cache.put_execution(entry)

        eval_key = compute_evaluation_key(
            execution_key=exec_key,
            candidate_patch_hash=patch_hash,
            verifier_version=VERIFIER_VERSION_V2,
            frozen_repro_hash=repro_hash,
            environment_digest=env_digest,
        )
        self.cache.put_evaluation(
            ActionEvaluationCacheEntry(
                evaluation_key=eval_key,
                execution_key=exec_key,
                candidate_patch_hash=patch_hash,
                verifier_version=VERIFIER_VERSION_V2,
                frozen_repro_hash=repro_hash,
                verdict=verdict,
            )
        )

        self.ledger.record_execution(
            method=method_tag,
            logical_cost_usd=entry.logical_cost_usd,
            logical_tokens=entry.logical_tokens,
            cache_hit=False,
            is_evolution=is_evolution,
        )
        self.ledger.record_verification(
            method=method_tag,
            logical_cost_usd=verdict.verification_cost_usd,
            logical_tokens=verdict.verification_tokens,
            cache_hit=True,
        )
        if self.mode == "live":
            print(
                f"[V2 ACT {method_tag:16s}] {task.task_id:24s} {action_family[:2]}(r{replicate_id}) "
                f"v={verdict.status:14s}({verdict.reason_code[:22]}) hid={entry.hidden_eval_passed} "
                f"tok={entry.logical_tokens:6d} usd=${entry.logical_cost_usd:.5f} "
                f"cum_usd=${self.store.total_spent_usd():.5f}",
                flush=True,
            )
        return entry, verdict, False

    def run_method_on_task(
        self,
        *,
        method_name: str,
        first_action: ActionFamily,
        top_k: int,
        is_r0_repeat: bool,
        task: Any,
        spec: FailedTaskSpec,
        diag: TraceDiagnosticState,
        ctrl: DeterministicController,
        mat: MaterializedTask,
        base_replicate_id: int = 0,
    ) -> V2TaskExecutionResult:
        """Execute a single method (k=1 or k=2) on a failed trace under the unified fair budget."""
        bs = self.budget_split
        actions_run: list[str] = []
        exec_keys: list[str] = []
        verdicts_json: list[dict[str, Any]] = []
        candidates: list[VerifiedCandidateItem] = []

        total_logical_usd = 0.0
        total_logical_tok = 0
        total_verify_usd = 0.0
        early_stopped = False

        # --- Action 1 (always uses identical Action 1 cap across k=1 and k=2 for exact attribution!) ---
        e1, v1, _ = self.execute_and_verify_action(
            task=task,
            spec=spec,
            diag=diag,
            ctrl=ctrl,
            mat=mat,
            action_family=first_action,
            method_tag=method_name,
            budget_usd_cap=bs.action1_usd,
            budget_token_cap=bs.action1_tokens,
            replicate_id=base_replicate_id,
        )
        actions_run.append(first_action)
        exec_keys.append(e1.execution_key)
        verdicts_json.append(v1.model_dump())
        total_logical_usd += e1.logical_cost_usd
        total_logical_tok += e1.logical_tokens
        total_verify_usd += v1.verification_cost_usd
        candidates.append(
            VerifiedCandidateItem(
                candidate_id=first_action,
                execution_order=0,
                verdict=v1,
                hidden_passed=bool(e1.hidden_eval_passed),
                payload=e1,
            )
        )

        # Unified early-stop rule shared across ALL methods
        if top_k >= 2 and v1.can_early_stop:
            early_stopped = True
        elif top_k >= 2:
            # Unused Action 1 budget carries over cleanly to Action 2 while keeping total <= total cap!
            rem_usd = max(0.0, bs.total_usd - total_logical_usd - max(bs.verify_reserve_usd, total_verify_usd))
            rem_tok = max(0, bs.total_tokens - total_logical_tok - bs.verify_reserve_tokens)

            second_action: ActionFamily | None
            second_rep: int
            if is_r0_repeat:
                # Codex Pitfall #3: R0@2 MUST execute an independent second replicate!
                if rem_usd >= bs.min_action_usd and rem_tok >= bs.min_action_tokens:
                    second_action = "A0_clean_restart"
                    second_rep = base_replicate_id + 1
                else:
                    second_action = None
                    second_rep = base_replicate_id + 1
            else:
                second_action = select_second_cascade_action(
                    first_action,
                    legal_actions=diag.legal_actions,
                    remaining_usd=rem_usd,
                    remaining_tokens=rem_tok,
                    min_action_usd=bs.min_action_usd,
                    min_action_tokens=bs.min_action_tokens,
                )
                second_rep = base_replicate_id

            if second_action is not None:
                # Action 2 ALWAYS forks cleanly from the original initial failure trace (never Action 1's workspace!)
                e2, v2, _ = self.execute_and_verify_action(
                    task=task,
                    spec=spec,
                    diag=diag,
                    ctrl=ctrl,
                    mat=mat,
                    action_family=second_action,
                    method_tag=method_name,
                    budget_usd_cap=round(rem_usd, 6),
                    budget_token_cap=int(rem_tok),
                    replicate_id=second_rep,
                )
                actions_run.append(second_action)
                exec_keys.append(e2.execution_key)
                verdicts_json.append(v2.model_dump())
                total_logical_usd += e2.logical_cost_usd
                total_logical_tok += e2.logical_tokens
                total_verify_usd += v2.verification_cost_usd
                candidates.append(
                    VerifiedCandidateItem(
                        candidate_id=second_action,
                        execution_order=1,
                        verdict=v2,
                        hidden_passed=bool(e2.hidden_eval_passed),
                        payload=e2,
                    )
                )

        # Final selection strictly by visible evidence (NEVER hidden_passed!)
        best = select_best_verified_candidate(candidates)
        total_cost_with_verify = round(total_logical_usd + total_verify_usd, 8)
        budget_viol = (total_cost_with_verify > bs.total_usd + 1e-6) or (
            total_logical_tok > bs.total_tokens
        )

        oracle_ok = any(c.hidden_passed for c in candidates)
        if best is None:
            selected_action = None
            selected_status = "ABSTAIN"
            declared_rec = False
            selected_rec = False
        else:
            selected_action = best.candidate_id
            selected_status = best.verdict.status
            # Declare recovery iff candidate passed Layer 1 (and wasn't negatively refuted by Layer 2)
            # AND the agent's own public verifier approved it (or Layer 2 verified_proxy passed).
            exec_entry: ActionExecutionCacheEntry = best.payload
            declared_rec = bool(
                best.verdict.status == "VERIFIED_PROXY"
                or (
                    best.verdict.layer1_status == "PASS"
                    and best.verdict.reason_code != "repro_target_still_failing"
                    and exec_entry.verifier_public_passed
                )
            )
            selected_rec = bool(best.hidden_passed and not budget_viol)

        pool_recs = [
            (
                c.verdict,
                bool(c is best and declared_rec),
                bool(c.hidden_passed),
            )
            for c in candidates
        ]
        return V2TaskExecutionResult(
            task_id=task.task_id,
            repo=task.repo,
            bucket=diag.bucket,
            method=method_name,
            actions_executed=actions_run,
            execution_keys=exec_keys,
            verdicts=verdicts_json,
            selected_action=selected_action,
            selected_verdict_status=selected_status,
            declared_recovered=declared_rec,
            selected_recovered=selected_rec,
            oracle_recovered=oracle_ok,
            early_stopped=early_stopped,
            logical_cost_usd=total_cost_with_verify,
            logical_tokens=total_logical_tok,
            verification_cost_usd=round(total_verify_usd, 8),
            budget_violation=budget_viol,
            candidate_pool_records=pool_recs,
        )

    def _summarize_method_outcomes(
        self,
        method_name: str,
        outcomes: list[V2TaskExecutionResult],
        *,
        total_split_tasks: int,
        b1_resolved: int,
    ) -> dict[str, Any]:
        n = len(outcomes)
        n_sel = sum(1 for o in outcomes if o.selected_recovered)
        n_ora = sum(1 for o in outcomes if o.oracle_recovered)
        n_early = sum(1 for o in outcomes if o.early_stopped)
        total_cost = sum(o.logical_cost_usd for o in outcomes)
        mean_cost = total_cost / float(n) if n > 0 else 0.0
        cost_per_rec = (total_cost / float(n_sel)) if n_sel > 0 else None
        rec_rate = (n_sel / float(n)) if n > 0 else None
        ora_rate = (n_ora / float(n)) if n > 0 else None
        e2e_rate = (b1_resolved + n_sel) / float(total_split_tasks) if total_split_tasks > 0 else None
        utility = (
            (rec_rate - self.beta * (mean_cost / self.budget_split.total_usd))
            if rec_rate is not None
            else None
        )

        # Task-level verification scorecard
        task_v_recs: list[tuple[VerificationVerdictV2 | None, bool, bool]] = []
        pool_v_recs: list[tuple[VerificationVerdictV2 | None, bool, bool]] = []
        for o in outcomes:
            sel_v = (
                VerificationVerdictV2.model_validate(o.verdicts[0])
                if (o.selected_action and o.verdicts)
                else None
            )
            if o.selected_action and len(o.verdicts) > 1 and o.actions_executed[-1] == o.selected_action:
                sel_v = VerificationVerdictV2.model_validate(o.verdicts[-1])
            task_v_recs.append((sel_v, o.declared_recovered, o.selected_recovered))
            pool_v_recs.extend(o.candidate_pool_records)

        task_rel = compute_verification_reliability_metrics(task_v_recs)
        pool_rel = compute_verification_reliability_metrics(pool_v_recs)

        return {
            "method": method_name,
            "n_failed_tasks": n,
            "n_selected_recovered": n_sel,
            "n_oracle_recovered": n_ora,
            "selected_recovery_rate": round(rec_rate, 4) if rec_rate is not None else None,
            "oracle_recovery_rate": round(ora_rate, 4) if ora_rate is not None else None,
            "end_to_end_resolution_rate": round(e2e_rate, 4) if e2e_rate is not None else None,
            "total_logical_cost_usd": round(total_cost, 6),
            "mean_logical_cost_usd": round(mean_cost, 6),
            "cost_per_recovery_usd": round(cost_per_rec, 6) if cost_per_rec is not None else None,
            "utility": round(utility, 6) if utility is not None else None,
            "n_declared_recovered": task_rel.n_declared_recovered,
            "n_false_recoveries": task_rel.n_false_recoveries,
            "false_recovery_rate": task_rel.false_recovery_rate,
            "false_reject_rate": pool_rel.false_reject_rate,
            "verification_coverage": task_rel.verification_coverage,
            "early_stop_count": n_early,
            "per_task": [
                {
                    "task_id": o.task_id,
                    "repo": o.repo,
                    "bucket": o.bucket,
                    "actions": o.actions_executed,
                    "selected_action": o.selected_action,
                    "verdict_status": o.selected_verdict_status,
                    "declared_recovered": o.declared_recovered,
                    "selected_recovered": o.selected_recovered,
                    "oracle_recovered": o.oracle_recovered,
                    "logical_cost_usd": round(o.logical_cost_usd, 6),
                }
                for o in outcomes
            ],
        }

    def run_full_v2_benchmark(self, *, n_variance_spot_checks: int = 0) -> V2BenchmarkReport:
        """Run full 3-stage Fused v2 Benchmark:
        Stage 1 (Train): Paired counterfactual collection across legal action families (train_oracle ONLY)
                         -> Dirichlet-shrinkage posterior update -> Candidate ActionPolicyRevision.
        Stage 2 (Dev):   Evaluate Incumbent (R6), Candidate (R5v2), and R0 on disjoint Dev tasks
                         -> Strict Three-State Dev Promotion Gate.
        Stage 3 (Test):  Frozen 3x2 Matrix (R0@1, R6@1, R5v2@1, R0@2, R6_cascade@2, R7_evolved@2)
                         + 6 Pre-registered Causal Contrasts + Interaction Effect + Self-Evolution Audit.
        """
        train_tasks = [t for t in self.tasks if t.split == "train"]
        dev_tasks = [t for t in self.tasks if t.split == "dev"]
        heldout_tasks = [t for t in self.tasks if t.split == "heldout"]

        train_repos = sorted({t.repo for t in train_tasks})
        dev_repos = sorted({t.repo for t in dev_tasks})
        heldout_repos = sorted({t.repo for t in heldout_tasks})

        # Strict cross-repo isolation check
        if (set(train_repos) & set(dev_repos)) or (set(train_repos) & set(heldout_repos)) or (set(dev_repos) & set(heldout_repos)):
            raise ValueError(
                f"Repo overlap detected across train={train_repos}, dev={dev_repos}, heldout={heldout_repos}"
            )

        # Register structural prior R6 as initial active incumbent
        incumbent_rev = self.evolver.ensure_prior_registered()
        r6_policy = ActionFamilyPolicy(incumbent_rev)

        # Stage 1: Train B1 + Paired Counterfactual Action-Family Collection (train_oracle ONLY!)
        train_failed = self._run_initial_b1_split(train_tasks)
        paired_obs: list[PairedActionObservation] = []
        train_exec_count = 0

        for task, spec, diag, ctrl, mat in train_failed:
            ref_act = reference_action(diag.bucket)
            ref_entry, _, _ = self.execute_and_verify_action(
                task=task,
                spec=spec,
                diag=diag,
                ctrl=ctrl,
                mat=mat,
                action_family=ref_act,
                method_tag="train_counterfactual",
                budget_usd_cap=self.budget_split.action1_usd,
                budget_token_cap=self.budget_split.action1_tokens,
                replicate_id=0,
                is_evolution=True,
            )
            train_exec_count += 1
            for chall in CHALLENGERS_BY_BUCKET[diag.bucket]:
                if chall not in diag.legal_actions:
                    continue
                ch_entry, _, _ = self.execute_and_verify_action(
                    task=task,
                    spec=spec,
                    diag=diag,
                    ctrl=ctrl,
                    mat=mat,
                    action_family=chall,
                    method_tag="train_counterfactual",
                    budget_usd_cap=self.budget_split.action1_usd,
                    budget_token_cap=self.budget_split.action1_tokens,
                    replicate_id=0,
                    is_evolution=True,
                )
                train_exec_count += 1
                paired_obs.append(
                    PairedActionObservation(
                        task_id=task.task_id,
                        repo=task.repo,
                        bucket=diag.bucket,
                        reference_action=ref_act,
                        challenger_action=chall,
                        ref_oracle_passed=bool(ref_entry.hidden_eval_passed),
                        challenger_oracle_passed=bool(ch_entry.hidden_eval_passed),
                        ref_cost_usd=ref_entry.logical_cost_usd,
                        challenger_cost_usd=ch_entry.logical_cost_usd,
                        ref_execution_key=ref_entry.execution_key,
                        challenger_execution_key=ch_entry.execution_key,
                        label_source="train_oracle",
                    )
                )

        cand_ver = f"r5v2_evolved_{self.experiment_id}"
        cand_rev = self.evolver.fit_candidate_revision(
            policy_version=cand_ver,
            observations=paired_obs,
            experiment_id=self.experiment_id,
            parent_revision=incumbent_rev,
        )
        cand_policy = ActionFamilyPolicy(cand_rev)

        # Stage 2: Independent Dev Split + Strict Three-State Promotion Gate (guarded vs R0 and R6!)
        dev_failed = self._run_initial_b1_split(dev_tasks)
        dev_r0_out: list[V2TaskExecutionResult] = []
        dev_r6_out: list[V2TaskExecutionResult] = []
        dev_cand_out: list[V2TaskExecutionResult] = []

        for task, spec, diag, ctrl, mat in dev_failed:
            dev_r0_out.append(
                self.run_method_on_task(
                    method_name="Dev_R0@1",
                    first_action="A0_clean_restart",
                    top_k=1,
                    is_r0_repeat=False,
                    task=task,
                    spec=spec,
                    diag=diag,
                    ctrl=ctrl,
                    mat=mat,
                )
            )
            dev_r6_out.append(
                self.run_method_on_task(
                    method_name="Dev_R6@1",
                    first_action=r6_policy.choose_first_action(diag.bucket, diag.legal_actions),
                    top_k=1,
                    is_r0_repeat=False,
                    task=task,
                    spec=spec,
                    diag=diag,
                    ctrl=ctrl,
                    mat=mat,
                )
            )
            dev_cand_out.append(
                self.run_method_on_task(
                    method_name="Dev_R5v2@1",
                    first_action=cand_policy.choose_first_action(diag.bucket, diag.legal_actions),
                    top_k=1,
                    is_r0_repeat=False,
                    task=task,
                    spec=spec,
                    diag=diag,
                    ctrl=ctrl,
                    mat=mat,
                )
            )

        wins = sum(
            1 for c, inc in zip(dev_cand_out, dev_r6_out) if c.selected_recovered and not inc.selected_recovered
        )
        losses = sum(
            1 for c, inc in zip(dev_cand_out, dev_r6_out) if inc.selected_recovered and not c.selected_recovered
        )
        ties = len(dev_failed) - wins - losses
        new_fr = sum(
            1
            for c, inc in zip(dev_cand_out, dev_r6_out)
            if (c.declared_recovered and not c.selected_recovered)
            and not (inc.declared_recovered and not inc.selected_recovered)
        )
        new_fr_vs_r0 = sum(
            1
            for c, r0 in zip(dev_cand_out, dev_r0_out)
            if (c.declared_recovered and not c.selected_recovered)
            and not (r0.declared_recovered and not r0.selected_recovered)
        )

        gate_in = DevGateInputV2(
            complete_paired_eval=(len(dev_failed) > 0 and len(dev_cand_out) == len(dev_r6_out)),
            n_tasks=len(dev_failed),
            wins=wins,
            losses=losses,
            ties=ties,
            incumbent_successes=sum(1 for x in dev_r6_out if x.selected_recovered),
            candidate_successes=sum(1 for x in dev_cand_out if x.selected_recovered),
            incumbent_total_cost_usd=sum(x.logical_cost_usd for x in dev_r6_out),
            candidate_total_cost_usd=sum(x.logical_cost_usd for x in dev_cand_out),
            new_false_recoveries=new_fr,
            budget_violation=any(x.budget_violation for x in dev_cand_out),
            beta=self.beta,
            budget_reference_usd=self.budget_split.total_usd,
            baseline_guards=(
                BaselineGuardMetrics(
                    baseline_name="R0@1",
                    baseline_recovery_count=sum(1 for x in dev_r0_out if x.selected_recovered),
                    baseline_total_cost_usd=sum(x.logical_cost_usd for x in dev_r0_out),
                    candidate_recovery_count=sum(1 for x in dev_cand_out if x.selected_recovered),
                    candidate_total_cost_usd=sum(x.logical_cost_usd for x in dev_cand_out),
                    new_false_recoveries_vs_baseline=new_fr_vs_r0,
                ),
                BaselineGuardMetrics(
                    baseline_name="R6@1",
                    baseline_recovery_count=sum(1 for x in dev_r6_out if x.selected_recovered),
                    baseline_total_cost_usd=sum(x.logical_cost_usd for x in dev_r6_out),
                    candidate_recovery_count=sum(1 for x in dev_cand_out if x.selected_recovered),
                    candidate_total_cost_usd=sum(x.logical_cost_usd for x in dev_cand_out),
                    new_false_recoveries_vs_baseline=new_fr,
                ),
            ),
        )
        persisted_cand_rev, gate_report = self.evolver.apply_dev_gate_and_persist(cand_rev, gate_in)
        active_rev = persisted_cand_rev if gate_report.promoted else incumbent_rev
        active_policy = ActionFamilyPolicy(active_rev)

        # Stage 3: Frozen Held-Out 3x2 Matrix (R0@1, R6@1, R5v2@1, R0@2, R6_cascade@2, R7_evolved@2)
        heldout_failed = self._run_initial_b1_split(heldout_tasks)
        method_outcomes: dict[str, list[V2TaskExecutionResult]] = {
            "R0@1": [],
            "R6@1": [],
            "R5v2@1": [],
            "R0@2": [],
            "R6_cascade@2": [],
            "R7_evolved@2": [],
        }

        for task, spec, diag, ctrl, mat in heldout_failed:
            a_r6 = r6_policy.choose_first_action(diag.bucket, diag.legal_actions)
            a_r5 = active_policy.choose_first_action(diag.bucket, diag.legal_actions)

            specs_6: list[tuple[str, ActionFamily, int, bool]] = [
                ("R0@1", "A0_clean_restart", 1, False),
                ("R6@1", a_r6, 1, False),
                ("R5v2@1", a_r5, 1, False),
                ("R0@2", "A0_clean_restart", 2, True),
                ("R6_cascade@2", a_r6, 2, False),
                ("R7_evolved@2", a_r5, 2, False),
            ]
            for mname, first_a, k_val, is_r0_rep in specs_6:
                method_outcomes[mname].append(
                    self.run_method_on_task(
                        method_name=mname,
                        first_action=first_a,
                        top_k=k_val,
                        is_r0_repeat=is_r0_rep,
                        task=task,
                        spec=spec,
                        diag=diag,
                        ctrl=ctrl,
                        mat=mat,
                    )
                )

        # Optional stratified stochasticity spot-check (replicate 0 vs replicate 1)
        spot_checks: list[dict[str, Any]] = []
        if n_variance_spot_checks > 0 and heldout_failed:
            # Stratify across restart_only and repairable buckets deterministically
            by_b: dict[str, list[Any]] = {"restart_only": [], "repairable": []}
            for item in heldout_failed:
                by_b[item[2].bucket].append(item)
            picked: list[Any] = []
            idx = 0
            while len(picked) < min(n_variance_spot_checks, len(heldout_failed)):
                added = False
                for bkey in ("restart_only", "repairable"):
                    if idx < len(by_b[bkey]) and len(picked) < n_variance_spot_checks:
                        picked.append(by_b[bkey][idx])
                        added = True
                if not added:
                    break
                idx += 1

            for task, spec, diag, ctrl, mat in picked:
                a_test = r6_policy.choose_first_action(diag.bucket, diag.legal_actions)
                r0_res = self.run_method_on_task(
                    method_name="SpotCheck_r0",
                    first_action=a_test,
                    top_k=1,
                    is_r0_repeat=False,
                    task=task,
                    spec=spec,
                    diag=diag,
                    ctrl=ctrl,
                    mat=mat,
                    base_replicate_id=0,
                )
                r1_res = self.run_method_on_task(
                    method_name="SpotCheck_r1",
                    first_action=a_test,
                    top_k=1,
                    is_r0_repeat=False,
                    task=task,
                    spec=spec,
                    diag=diag,
                    ctrl=ctrl,
                    mat=mat,
                    base_replicate_id=1,
                )
                spot_checks.append(
                    {
                        "task_id": task.task_id,
                        "bucket": diag.bucket,
                        "action": a_test,
                        "rep0_recovered": r0_res.selected_recovered,
                        "rep1_recovered": r1_res.selected_recovered,
                        "recovery_flipped": r0_res.selected_recovered != r1_res.selected_recovered,
                        "rep0_cost_usd": round(r0_res.logical_cost_usd, 6),
                        "rep1_cost_usd": round(r1_res.logical_cost_usd, 6),
                        "cost_delta_usd": round(r1_res.logical_cost_usd - r0_res.logical_cost_usd, 6),
                    }
                )

        # Build summaries, 6 pre-registered causal contrasts, and interaction effect
        b1_totals = {
            "train": len(train_tasks),
            "dev": len(dev_tasks),
            "heldout": len(heldout_tasks),
        }
        b1_failed_counts = {
            "train": len(train_failed),
            "dev": len(dev_failed),
            "heldout": len(heldout_failed),
        }
        b1_resolved_counts = {
            k: b1_totals[k] - b1_failed_counts[k] for k in ("train", "dev", "heldout")
        }

        heldout_summary = {
            m: self._summarize_method_outcomes(
                m,
                outs,
                total_split_tasks=b1_totals["heldout"],
                b1_resolved=b1_resolved_counts["heldout"],
            )
            for m, outs in method_outcomes.items()
        }

        contrasts_spec = [
            ("R6@1", "R0@1", "structural_routing"),
            ("R5v2@1", "R6@1", "single_action_self_evolution"),
            ("R0@2", "R0@1", "independent_repeat_attempt"),
            ("R6_cascade@2", "R6@1", "static_cascade_increment"),
            ("R7_evolved@2", "R6_cascade@2", "self_evolution_under_cascade"),
            ("R7_evolved@2", "R0@2", "equal_budget_overall_gain"),
        ]
        causal_contrasts: list[dict[str, Any]] = []
        if heldout_failed:
            for ma, mb, label in contrasts_spec:
                map_a = {o.task_id: o.selected_recovered for o in method_outcomes[ma]}
                map_b = {o.task_id: o.selected_recovered for o in method_outcomes[mb]}
                cmp_r: PairedComparisonReport = paired_comparison(ma, map_a, mb, map_b, seed=self.seed)
                cost_a = heldout_summary[ma]["mean_logical_cost_usd"]
                cost_b = heldout_summary[mb]["mean_logical_cost_usd"]
                causal_contrasts.append(
                    {
                        "contrast": f"{ma} - {mb}",
                        "attribution": label,
                        "n_paired": cmp_r.n_paired,
                        "a_wins": cmp_r.a_wins,
                        "b_wins": cmp_r.b_wins,
                        "ties": cmp_r.both_pass + cmp_r.both_fail,
                        "rate_delta": round(cmp_r.effect_delta, 4),
                        "mean_cost_delta_usd": round(cost_a - cost_b, 6),
                        "mcnemar_exact_p": round(cmp_r.mcnemar_exact_p, 4),
                    }
                )

        # Interaction effect I = (R7@2 - R6_cascade@2) - (R5v2@1 - R6@1)
        r5_rate = heldout_summary["R5v2@1"]["selected_recovery_rate"]
        r6_rate = heldout_summary["R6@1"]["selected_recovery_rate"]
        r7_rate = heldout_summary["R7_evolved@2"]["selected_recovery_rate"]
        r6c_rate = heldout_summary["R6_cascade@2"]["selected_recovery_rate"]
        if None not in (r5_rate, r6_rate, r7_rate, r6c_rate):
            inter_val = round((r7_rate - r6c_rate) - (r5_rate - r6_rate), 4)
        else:
            inter_val = None

        # Override audit on held-out tasks (comparing R5v2@1 vs R6@1 where actions actually differed)
        ovr_w = ovr_t = ovr_l = 0
        for o5, o6 in zip(method_outcomes["R5v2@1"], method_outcomes["R6@1"]):
            if o5.actions_executed != o6.actions_executed:
                if o5.selected_recovered and not o6.selected_recovered:
                    ovr_w += 1
                elif o6.selected_recovered and not o5.selected_recovered:
                    ovr_l += 1
                else:
                    ovr_t += 1

        evolution_audit = {
            "train_counterfactual_executions": train_exec_count,
            "n_paired_observations": len(paired_obs),
            "candidate_policy_version": persisted_cand_rev.policy_version,
            "active_policy_version": active_rev.policy_version,
            "old_decisions": persisted_cand_rev.old_decisions,
            "candidate_decisions": persisted_cand_rev.new_decisions,
            "deployed_decisions": active_rev.new_decisions,
            "policy_change_rate": persisted_cand_rev.policy_change_rate,
            "prior_override_count": persisted_cand_rev.prior_override_count,
            "heldout_override_wtl": {"wins": ovr_w, "ties": ovr_t, "losses": ovr_l},
            "posterior_statistics": persisted_cand_rev.posterior_statistics,
            "evolution_cost_usd": round(self.ledger.evolution_cost_usd, 6),
        }

        report = V2BenchmarkReport(
            mode=self.mode,
            experiment_id=self.experiment_id,
            budget_split=asdict(self.budget_split),
            train_repos=train_repos,
            dev_repos=dev_repos,
            heldout_repos=heldout_repos,
            baseline_total_counts=b1_totals,
            baseline_resolved_counts=b1_resolved_counts,
            baseline_failed_counts=b1_failed_counts,
            active_policy_version=active_rev.policy_version,
            candidate_policy_version=persisted_cand_rev.policy_version,
            evolution_audit=evolution_audit,
            dev_gate_report=asdict(gate_report),
            heldout_method_summary=heldout_summary,
            causal_contrasts=causal_contrasts,
            interaction_effect={
                "formula": "(R7_evolved@2 - R6_cascade@2) - (R5v2@1 - R6@1)",
                "value": inter_val,
            },
            cost_accounting=self.ledger.summary(),
            variance_spot_checks=spot_checks,
        )
        self._write_reports(report)
        return report

    def _write_reports(self, report: V2BenchmarkReport) -> None:
        json_path = self.output_dir / "v2_benchmark_report.json"
        md_path = self.output_dir / "v2_benchmark_summary.md"
        json_path.write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8")

        def _fp(v: float | None) -> str:
            return "N/A" if v is None else f"{v:.2%}"

        def _fu(v: float | None) -> str:
            return "N/A" if v is None else f"${v:.5f}"

        lines = [
            f"# CausalEvo v2 Fused Benchmark Report (`{report.experiment_id}`)",
            "",
            f"- **Mode**: `{report.mode}` | **Budget Cap**: `${report.budget_split['total_usd']:.3f}` / `{report.budget_split['total_tokens']}` tokens (Action1=`{report.budget_split['action1_tokens']}`, Action2=`{report.budget_split['action2_base_tokens']}`+carryover, Verify=`{report.budget_split['verify_reserve_tokens']}`)",
            f"- **Disjoint Splits**: Train={report.train_repos} (`{report.baseline_failed_counts['train']}/{report.baseline_total_counts['train']}` fails), Dev={report.dev_repos} (`{report.baseline_failed_counts['dev']}/{report.baseline_total_counts['dev']}` fails), Held-Out={report.heldout_repos} (`{report.baseline_failed_counts['heldout']}/{report.baseline_total_counts['heldout']}` fails)",
            f"- **Dev Gate**: `{report.dev_gate_report['decision']}` (`{report.dev_gate_report['reason_code']}`) | Active Policy: `{report.active_policy_version}` | Policy Change Rate: `{report.evolution_audit['policy_change_rate']:.0%}`",
            f"- **Physical API Spend**: `${report.cost_accounting['physical_api_spend_usd']:.5f}` (Cache hits={report.cost_accounting['cache_hits']}, misses={report.cost_accounting['cache_misses']}, Evolution cost=`${report.cost_accounting['evolution_cost_usd']:.5f}`)",
            "",
            "## Held-Out 3×2 Matrix",
            "| Method | Recovery@k | E2E Solve | Mean Logical Cost | Cost/Recovery | Utility | FRR | False Reject | Verif. Cov |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in ("R0@1", "R6@1", "R5v2@1", "R0@2", "R6_cascade@2", "R7_evolved@2"):
            s = report.heldout_method_summary[m]
            rec_txt = f"{s['n_selected_recovered']}/{s['n_failed_tasks']} ({_fp(s['selected_recovery_rate'])})"
            util_txt = "N/A" if s["utility"] is None else f"{s['utility']:+.4f}"
            lines.append(
                f"| `{m}` | {rec_txt} | {_fp(s['end_to_end_resolution_rate'])} | "
                f"{_fu(s['mean_logical_cost_usd'])} | {_fu(s['cost_per_recovery_usd'])} | {util_txt} | "
                f"{_fp(s['false_recovery_rate'])} | {_fp(s['false_reject_rate'])} | {_fp(s['verification_coverage'])} |"
            )

        if report.causal_contrasts:
            lines.extend([
                "",
                "## Pre-Registered Causal Contrasts",
                "| Contrast | Attribution | W / T / L | Rate Delta | Mean Cost Delta | Exact McNemar p |",
                "|---|---|---:|---:|---:|---:|",
            ])
            for c in report.causal_contrasts:
                lines.append(
                    f"| `{c['contrast']}` | {c['attribution']} | {c['a_wins']}/{c['ties']}/{c['b_wins']} | "
                    f"{c['rate_delta']:+.2%} | `${c['mean_cost_delta_usd']:+.5f}` | {c['mcnemar_exact_p']:.4f} |"
                )
            lines.append("")
            lines.append(
                f"- **Interaction Effect** `{report.interaction_effect['formula']}` = `{report.interaction_effect['value']}`"
            )

        lines.extend([
            "",
            "## Self-Evolution Audit",
            f"- Deployed decisions: `{report.evolution_audit['deployed_decisions']}` (prior overrides={report.evolution_audit['prior_override_count']}, held-out override W/T/L=`{report.evolution_audit['heldout_override_wtl']}`)",
        ])
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
