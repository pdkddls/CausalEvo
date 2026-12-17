from __future__ import annotations

import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from causalevo.core.schemas import (
    BudgetLimits,
    BudgetSummary,
    ContextMetrics,
    FindingPacket,
    PatchProposal,
    RunRecord,
    VerifyVerdict,
    utc_now_iso,
)
from causalevo.evaluation.budget import BudgetExceededError, BudgetLedger
from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager, RestoredBranch
from causalevo.runtime.context_manager import RoleContextCompiler, WorkingTurn
from causalevo.runtime.role_runner import (
    RolePolicy,
    RoleRunner,
    RoleStepDecision,
    ToolProxyProtocol,
)
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


@dataclass
class TeamRunResult:
    run_record: RunRecord
    finding: FindingPacket | None
    patch_proposal: PatchProposal | None
    verdict: VerifyVerdict | None
    budget_summary: BudgetSummary
    context_metrics: list[ContextMetrics] = field(default_factory=list)
    attempts: int = 0
    verifier_compiled_messages: list[dict[str, str]] = field(default_factory=list)
    restored_branch: RestoredBranch | None = None
    overridden_step_id: str | None = None
    hidden_eval_passed: bool | None = None


def _deterministic_git_patch(repo_dir: Path) -> tuple[list[str], str]:
    """Read actual modified files and `git diff HEAD` directly from git (covers staged + unstaged)."""
    status = subprocess.run(
        ["git", "status", "--porcelain", "-z"],
        cwd=str(repo_dir),
        capture_output=True,
        check=False,
    )
    if status.returncode != 0:
        raise RuntimeError(f"git status failed: {status.stderr.decode('utf-8', errors='replace')}")

    modified_files: list[str] = []
    for raw_entry in status.stdout.split(b"\x00"):
        if not raw_entry:
            continue
        entry = raw_entry.decode("utf-8", errors="surrogateescape")
        if len(entry) > 3:
            modified_files.append(entry[3:].strip())

    diff = subprocess.run(
        ["git", "diff", "HEAD"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if diff.returncode != 0:
        raise RuntimeError(f"git diff HEAD failed: {diff.stderr}")
    return sorted(set(modified_files)), diff.stdout


def _enforce_verifier_test_proof(
    verdict: VerifyVerdict | None,
    observed_pytest_pass: bool,
    last_pytest_rc: int | None,
    last_pytest_artifact_sha: str | None,
    *,
    has_nonempty_diff: bool = True,
) -> VerifyVerdict:
    """P0-5 & v3 Empty-Diff Guard: Verifier CANNOT claim pass without passing pytest AND non-empty diff."""
    if verdict is None:
        return VerifyVerdict(
            decision="stop",
            tests_passed=False,
            test_returncode=last_pytest_rc,
            test_output_artifact_sha256=last_pytest_artifact_sha,
            failure_diagnosis="Verifier finished without structured VerifyVerdict",
            symptom_tags=["VERIFICATION_MISSING"],
        )

    art_sha = verdict.test_output_artifact_sha256 or last_pytest_artifact_sha
    if (verdict.decision == "pass" or verdict.tests_passed) and not observed_pytest_pass:
        tags = sorted(set([*verdict.symptom_tags, "UNVERIFIED_PASS_CLAIM"]))
        return verdict.model_copy(
            update={
                "decision": "stop",
                "tests_passed": False,
                "test_returncode": last_pytest_rc,
                "test_output_artifact_sha256": art_sha,
                "blocking_issues": [
                    *verdict.blocking_issues,
                    "Verifier claimed pass without an observed passing run_pytest execution in this attempt.",
                ],
                "failure_diagnosis": (
                    verdict.failure_diagnosis
                    or "Rejected unverified pass claim: no passing run_pytest tool call recorded."
                ),
                "symptom_tags": tags,
            }
        )

    if (verdict.decision == "pass" or verdict.tests_passed) and not has_nonempty_diff:
        tags = sorted(set([*verdict.symptom_tags, "EMPTY_PATCH_DIFF"]))
        return verdict.model_copy(
            update={
                "decision": "retry",
                "tests_passed": False,
                "test_returncode": last_pytest_rc,
                "test_output_artifact_sha256": art_sha,
                "blocking_issues": [
                    *verdict.blocking_issues,
                    "Candidate workspace has an empty git diff; cannot declare pass with zero code edits.",
                ],
                "failure_diagnosis": (
                    verdict.failure_diagnosis
                    or "Rejected empty-diff pass claim: Patcher produced zero source edits."
                ),
                "symptom_tags": tags,
            }
        )

    return verdict.model_copy(
        update={
            "test_returncode": verdict.test_returncode if verdict.test_returncode is not None else last_pytest_rc,
            "test_output_artifact_sha256": art_sha,
        }
    )


class DeterministicController:
    """Pure Python state-machine controller for the 3-LLM-role SWE team.

    Fixes applied from Codex P0 review:
    - P0-1: Supports `resume_from_checkpoint()` to fork & resume the ENTIRE remaining team
      workflow from any historical mid-role checkpoint with inherited budget & branch isolation.
    - P0-5: Hard-verifies that Verifier actually ran `run_pytest` with rc=0 before accepting `pass`.
    - P0-7: Tracks retry_count on Patcher retries & hidden_eval_fn test_seconds in BudgetLedger.
    - P0-9: Explicitly authorizes cross-role handoff artifacts (Verifier test output -> Patcher).
    """

    def __init__(
        self,
        *,
        store: SQLiteStore,
        artifacts: ContentAddressedArtifactStore,
        checkpoints: CheckpointManager,
        budget: BudgetLedger,
        mcp_proxy: ToolProxyProtocol,
        repo_dir: str | Path,
        context_compiler: RoleContextCompiler | None = None,
        max_patch_attempts: int = 2,
        max_turns_per_role: int = 8,
    ) -> None:
        self.store = store
        self.artifacts = artifacts
        self.checkpoints = checkpoints
        self.budget = budget
        self.mcp_proxy = mcp_proxy
        self.repo_dir = Path(repo_dir).resolve()
        self.context_compiler = context_compiler or RoleContextCompiler()
        self.max_patch_attempts = max_patch_attempts
        self.max_turns_per_role = max_turns_per_role

        self.runner = RoleRunner(
            store=store,
            artifacts=artifacts,
            checkpoints=checkpoints,
            budget=budget,
            mcp_proxy=mcp_proxy,
            context_compiler=self.context_compiler,
            repo_dir=str(self.repo_dir),
        )

    def _execute_workflow(
        self,
        *,
        runner: RoleRunner,
        mcp_proxy: ToolProxyProtocol,
        repo_dir: Path,
        run_rec: RunRecord,
        issue_prompt: str,
        explorer_policy: RolePolicy,
        patcher_policy: RolePolicy,
        verifier_policy: RolePolicy,
        start_stage: str,
        start_attempt: int,
        start_local_turn: int,
        start_step_idx: int,
        initial_working_turns: list[WorkingTurn],
        initial_recalled_count: int,
        initial_finding: FindingPacket | None,
        initial_patch_proposal: PatchProposal | None,
        initial_verdict: VerifyVerdict | None,
        last_checkpoint_id: str | None,
        override_first_decision: RoleStepDecision | None,
        phase: str,
        hidden_eval_fn: Callable[[Path], bool] | None,
        restored_branch: RestoredBranch | None = None,
    ) -> TeamRunResult:
        rid = run_rec.run_id
        rr = run_rec.root_run_id or rid
        br = run_rec.branch_id

        context_metrics: list[ContextMetrics] = []
        finding = initial_finding
        patch_proposal = initial_patch_proposal
        verdict = initial_verdict
        verifier_messages: list[dict[str, str]] = []
        attempts = max(0, start_attempt - 1) if start_stage == "explorer" else start_attempt
        next_step = start_step_idx
        last_ckpt = last_checkpoint_id
        pending_override = override_first_decision
        pending_turns = initial_working_turns
        pending_local_turn = start_local_turn
        pending_recalled = initial_recalled_count
        overridden_step_id: str | None = None
        hidden_eval_passed: bool | None = None

        try:
            # Stage 1: Explorer (run only if starting at explorer)
            if start_stage == "explorer":
                exp_out = runner.run_role(
                    run_id=rid,
                    root_run_id=rr,
                    branch_id=br,
                    role="explorer",
                    issue_prompt=issue_prompt,
                    policy=explorer_policy,
                    start_step_idx=next_step,
                    attempt=0,
                    max_patch_attempts=self.max_patch_attempts,
                    max_turns=self.max_turns_per_role,
                    start_local_turn=pending_local_turn,
                    initial_working_turns=pending_turns,
                    initial_recalled_count=pending_recalled,
                    override_first_decision=pending_override,
                    parent_checkpoint_id=last_ckpt,
                    phase=phase,
                )
                if exp_out.overridden_step_id is not None:
                    overridden_step_id = exp_out.overridden_step_id
                pending_override = None
                pending_turns = []
                pending_local_turn = 0
                pending_recalled = 0

                context_metrics.append(exp_out.metrics)
                finding = exp_out.finding or FindingPacket(
                    root_cause_hypothesis="Explorer finished without structured FindingPacket"
                )
                # v3 Shared L0 Upgrade: Materialize verified real code anchors from Explorer's reads
                from causalevo.v3.evidence import attach_code_anchors_to_finding

                finding = attach_code_anchors_to_finding(
                    finding,
                    exp_out.working_turns,
                    repo_dir,
                    max_anchors=4,
                    max_total_chars=7200,
                )
                next_step = exp_out.last_step_idx + 1
                last_ckpt = exp_out.last_checkpoint_id
                first_attempt = 1
                skip_patcher_first = False
            elif start_stage == "patcher":
                first_attempt = max(1, start_attempt)
                skip_patcher_first = False
            elif start_stage == "verifier":
                first_attempt = max(1, start_attempt)
                skip_patcher_first = True
            else:
                raise ValueError(f"Unknown FSM stage: {start_stage!r}")

            # Stage 2: Patcher -> Verifier bounded retry loop
            for attempt in range(first_attempt, self.max_patch_attempts + 1):
                attempts = attempt

                if not (attempt == first_attempt and skip_patcher_first):
                    retry_inc = 1 if (attempt > 1 and pending_local_turn == 0) else 0
                    pat_out = runner.run_role(
                        run_id=rid,
                        root_run_id=rr,
                        branch_id=br,
                        role="patcher",
                        issue_prompt=issue_prompt,
                        policy=patcher_policy,
                        start_step_idx=next_step,
                        attempt=attempt,
                        max_patch_attempts=self.max_patch_attempts,
                        max_turns=self.max_turns_per_role,
                        start_local_turn=pending_local_turn,
                        initial_working_turns=pending_turns,
                        initial_recalled_count=pending_recalled,
                        override_first_decision=pending_override,
                        parent_checkpoint_id=last_ckpt,
                        finding=finding,
                        previous_verdict=verdict,
                        phase=phase,
                        retry_increment_on_first_step=retry_inc,
                    )
                    if pat_out.overridden_step_id is not None:
                        overridden_step_id = pat_out.overridden_step_id
                    pending_override = None
                    pending_turns = []
                    pending_local_turn = 0
                    pending_recalled = 0

                    context_metrics.append(pat_out.metrics)
                    next_step = pat_out.last_step_idx + 1
                    last_ckpt = pat_out.last_checkpoint_id

                    mod_files, diff_text = _deterministic_git_patch(repo_dir)
                    patch_proposal = PatchProposal(
                        modified_files=mod_files,
                        patch_diff=diff_text,
                        change_summary=pat_out.patch_summary,
                    )

                # Independent Verifier window (physically isolated from Patcher CoT)
                ver_out = runner.run_role(
                    run_id=rid,
                    root_run_id=rr,
                    branch_id=br,
                    role="verifier",
                    issue_prompt=issue_prompt,
                    policy=verifier_policy,
                    start_step_idx=next_step,
                    attempt=attempt,
                    max_patch_attempts=self.max_patch_attempts,
                    max_turns=self.max_turns_per_role,
                    start_local_turn=pending_local_turn,
                    initial_working_turns=pending_turns,
                    initial_recalled_count=pending_recalled,
                    override_first_decision=pending_override,
                    parent_checkpoint_id=last_ckpt,
                    patch_proposal=patch_proposal,
                    phase=phase,
                )
                if ver_out.overridden_step_id is not None:
                    overridden_step_id = ver_out.overridden_step_id
                pending_override = None
                pending_turns = []
                pending_local_turn = 0
                pending_recalled = 0

                context_metrics.append(ver_out.metrics)
                verifier_messages = list(ver_out.last_compiled.messages)
                next_step = ver_out.last_step_idx + 1
                last_ckpt = ver_out.last_checkpoint_id

                # P0-5 + v3 Empty-Diff Guard: Enforce real observed pytest pass & non-empty diff!
                has_diff = bool(patch_proposal and patch_proposal.patch_diff.strip())
                verdict = _enforce_verifier_test_proof(
                    ver_out.verdict,
                    ver_out.observed_pytest_pass,
                    ver_out.last_pytest_returncode,
                    ver_out.last_pytest_artifact_sha256,
                    has_nonempty_diff=has_diff,
                )

                # P0-9: Explicitly authorize Verifier's test output artifact for Patcher on retry
                if verdict.decision == "retry" and verdict.test_output_artifact_sha256:
                    mcp_proxy.authorize_artifact(
                        root_run_id=rr,
                        branch_id=br,
                        role="patcher",
                        sha256=verdict.test_output_artifact_sha256,
                    )

                if verdict.decision == "pass" and verdict.tests_passed:
                    break
                if verdict.decision == "stop":
                    break

            if hidden_eval_fn is not None:
                t_eval = time.perf_counter()
                passed = bool(hidden_eval_fn(repo_dir))
                eval_secs = time.perf_counter() - t_eval
                self.budget.record(
                    run_id=rid,
                    root_run_id=rr,
                    branch_id=br,
                    step_idx=next_step,
                    role="evaluator",
                    phase="eval",
                    test_seconds=eval_secs,
                    wall_clock_seconds=eval_secs,
                    enforce_limit=False,
                )
                hidden_eval_passed = passed
                run_rec.resolved = passed
                run_rec.status = "passed" if passed else "failed"
            else:
                passed = bool(verdict and verdict.decision == "pass" and verdict.tests_passed)
                run_rec.resolved = passed
                run_rec.status = "passed" if passed else "failed"

        except BudgetExceededError as exc:
            run_rec.status = "budget_exhausted"
            run_rec.resolved = False
            run_rec.metadata["budget_error"] = str(exc)
            if hidden_eval_fn is not None:
                hidden_eval_passed = False
        except Exception as exc:
            run_rec.status = "error"
            run_rec.resolved = False
            run_rec.metadata["error"] = repr(exc)
            if hidden_eval_fn is not None:
                hidden_eval_passed = False
        finally:
            run_rec.finished_at = utc_now_iso()
            self.store.save_run(run_rec)

        return TeamRunResult(
            run_record=run_rec,
            finding=finding,
            patch_proposal=patch_proposal,
            verdict=verdict,
            budget_summary=self.budget.summary(rid),
            context_metrics=context_metrics,
            attempts=attempts,
            verifier_compiled_messages=verifier_messages,
            restored_branch=restored_branch,
            overridden_step_id=overridden_step_id,
            hidden_eval_passed=hidden_eval_passed,
        )

    def run_task(
        self,
        *,
        task_id: str,
        repo: str,
        issue_prompt: str,
        explorer_policy: RolePolicy,
        patcher_policy: RolePolicy,
        verifier_policy: RolePolicy,
        run_id: str | None = None,
        split: str = "smoke",
        policy_version: str = "heuristic_v0",
        hidden_eval_fn: Callable[[Path], bool] | None = None,
    ) -> TeamRunResult:
        rid = run_id or f"run_{uuid.uuid4().hex[:10]}"
        run_rec = RunRecord(
            run_id=rid,
            root_run_id=rid,
            branch_id="main",
            task_id=task_id,
            repo=repo,
            split=split,  # type: ignore[arg-type]
            mode="B1_3role_controller",
            policy_version=policy_version,
            status="running",
        )
        self.store.save_run(run_rec)
        return self._execute_workflow(
            runner=self.runner,
            mcp_proxy=self.mcp_proxy,
            repo_dir=self.repo_dir,
            run_rec=run_rec,
            issue_prompt=issue_prompt,
            explorer_policy=explorer_policy,
            patcher_policy=patcher_policy,
            verifier_policy=verifier_policy,
            start_stage="explorer",
            start_attempt=1,
            start_local_turn=0,
            start_step_idx=0,
            initial_working_turns=[],
            initial_recalled_count=0,
            initial_finding=None,
            initial_patch_proposal=None,
            initial_verdict=None,
            last_checkpoint_id=None,
            override_first_decision=None,
            phase="baseline",
            hidden_eval_fn=hidden_eval_fn,
        )

    def resume_from_checkpoint(
        self,
        checkpoint_id: str,
        *,
        explorer_policy: RolePolicy,
        patcher_policy: RolePolicy,
        verifier_policy: RolePolicy,
        override_first_decision: RoleStepDecision | None = None,
        branch_name: str | None = None,
        phase: str = "intervention",
        mode: str = "counterfactual_resume",
        hidden_eval_fn: Callable[[Path], bool] | None = None,
        extra_budget_limits: BudgetLimits | None = None,
    ) -> TeamRunResult:
        """P0-1: Restore workspace + exact FSM state from ANY historical Checkpoint and finish team run."""
        ckpt = self.store.get_checkpoint(checkpoint_id)
        if ckpt is None:
            raise KeyError(f"Checkpoint not found: {checkpoint_id}")
        orig_run = self.store.get_run(ckpt.run_id)
        if orig_run is None:
            raise KeyError(f"Origin run not found: {ckpt.run_id}")

        fsm = ckpt.fsm_state
        if not fsm or "stage" not in fsm:
            raise ValueError(f"Checkpoint {checkpoint_id} lacks resumable fsm_state")

        restored = self.checkpoints.restore_to_branch(checkpoint_id, branch_name=branch_name)
        branch_id = restored.branch_id
        branch_run_id = f"{ckpt.root_run_id or ckpt.run_id}__{branch_id}"
        root_run_id = ckpt.root_run_id or ckpt.run_id

        # P0-6 / W3.5 B01-B03:
        # - When `extra_budget_limits` is supplied (online recovery under explicit extra cap B),
        #   bind the branch strictly to that remaining incremental budget (USD + tokens + steps + wall).
        # - Otherwise inherit the parent Checkpoint's exact remaining budget.
        if extra_budget_limits is not None:
            self.budget.register_branch_limits(
                branch_run_id,
                {
                    "remaining_tokens": max(0, int(extra_budget_limits.max_tokens)),
                    "remaining_cost_usd": max(0.0, float(extra_budget_limits.max_cost_usd)),
                    "remaining_wall_clock_seconds": max(
                        0.0, float(extra_budget_limits.max_wall_clock_seconds)
                    ),
                    "remaining_steps": max(0, int(extra_budget_limits.max_steps)),
                },
            )
        else:
            self.budget.register_branch_limits(branch_run_id, ckpt.remaining_budget)

        # Bind a fresh branch-isolated RoleMCPProxy (preserving repo Python runtime!) & restore grants
        branch_proxy = RoleMCPProxy(
            repo_dir=restored.branch_dir,
            store=self.store,
            artifacts=self.artifacts,
            python_executable=getattr(self.mcp_proxy, "python_executable", None),
            pythonpath_sub=getattr(self.mcp_proxy, "pythonpath_sub", "."),
        )
        branch_proxy.load_authorized_artifacts_map(
            root_run_id=root_run_id,
            branch_id=branch_id,
            mapping=ckpt.authorized_artifacts_by_role,
        )
        branch_runner = RoleRunner(
            store=self.store,
            artifacts=self.artifacts,
            checkpoints=self.checkpoints,
            budget=self.budget,
            mcp_proxy=branch_proxy,
            context_compiler=self.context_compiler,
            repo_dir=str(restored.branch_dir),
        )

        branch_run = RunRecord(
            run_id=branch_run_id,
            root_run_id=root_run_id,
            branch_id=branch_id,
            parent_checkpoint_id=checkpoint_id,
            task_id=orig_run.task_id,
            repo=orig_run.repo,
            split=orig_run.split,
            mode=mode,
            policy_version=orig_run.policy_version,
            status="running",
        )
        self.store.save_run(branch_run)

        init_turns = [WorkingTurn.from_dict(d) for d in fsm.get("working_turns", [])]
        init_finding = FindingPacket.model_validate(fsm["finding"]) if fsm.get("finding") else None
        init_patch = (
            PatchProposal.model_validate(fsm["patch_proposal"])
            if fsm.get("patch_proposal")
            else None
        )
        init_verdict = (
            VerifyVerdict.model_validate(fsm["previous_verdict"])
            if fsm.get("previous_verdict")
            else None
        )

        return self._execute_workflow(
            runner=branch_runner,
            mcp_proxy=branch_proxy,
            repo_dir=restored.branch_dir,
            run_rec=branch_run,
            issue_prompt=str(fsm["issue_prompt"]),
            explorer_policy=explorer_policy,
            patcher_policy=patcher_policy,
            verifier_policy=verifier_policy,
            start_stage=str(fsm["stage"]),
            start_attempt=int(fsm.get("attempt", 1)),
            start_local_turn=int(fsm.get("local_turn", 0)),
            start_step_idx=int(fsm.get("step_idx", ckpt.step_idx)),
            initial_working_turns=init_turns,
            initial_recalled_count=int(fsm.get("recalled_count", 0)),
            initial_finding=init_finding,
            initial_patch_proposal=init_patch,
            initial_verdict=init_verdict,
            last_checkpoint_id=checkpoint_id,
            override_first_decision=override_first_decision,
            phase=phase,
            hidden_eval_fn=hidden_eval_fn,
            restored_branch=restored,
        )
