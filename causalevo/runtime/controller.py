from __future__ import annotations

import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from causalevo.core.schemas import (
    BudgetSummary,
    ContextMetrics,
    FindingPacket,
    PatchProposal,
    RunRecord,
    VerifyVerdict,
    utc_now_iso,
)
from causalevo.evaluation.budget import BudgetExceededError, BudgetLedger
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.context_manager import RoleContextCompiler
from causalevo.runtime.role_runner import RolePolicy, RoleRunner, ToolProxyProtocol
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


def _deterministic_git_patch(repo_dir: Path) -> tuple[list[str], str]:
    """Read actual modified files and git diff directly from git — never trust Patcher prose."""
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    modified_files: list[str] = []
    for line in status.stdout.splitlines():
        if len(line) > 3:
            modified_files.append(line[3:].strip())

    diff = subprocess.run(
        ["git", "diff"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return sorted(set(modified_files)), diff.stdout


class DeterministicController:
    """Pure Python state-machine controller for the 3-LLM-role SWE team (replaces LLM Lead).

    Flow:
        Explorer (read-only isolated window) -> FindingPacket
          -> loop up to max_patch_attempts:
               Patcher (fresh window per retry) -> deterministic git diff PatchProposal
               -> Verifier (isolated window, NO Patcher CoT) -> VerifyVerdict (pass/retry/stop)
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
            task_id=task_id,
            repo=repo,
            split=split,  # type: ignore[arg-type]
            mode="B1_3role_controller",
            policy_version=policy_version,
            status="running",
        )
        self.store.save_run(run_rec)

        context_metrics: list[ContextMetrics] = []
        finding: FindingPacket | None = None
        patch_proposal: PatchProposal | None = None
        verdict: VerifyVerdict | None = None
        verifier_messages: list[dict[str, str]] = []
        attempts = 0
        next_step = 0
        last_ckpt: str | None = None

        try:
            # Stage 1: Explorer (isolated read-only window, discarded immediately after handoff)
            exp_out = self.runner.run_role(
                run_id=rid,
                role="explorer",
                issue_prompt=issue_prompt,
                policy=explorer_policy,
                start_step_idx=next_step,
                max_turns=self.max_turns_per_role,
                parent_checkpoint_id=last_ckpt,
            )
            context_metrics.append(exp_out.metrics)
            finding = exp_out.finding or FindingPacket(
                root_cause_hypothesis="Explorer finished without structured FindingPacket"
            )
            next_step = exp_out.last_step_idx + 1
            last_ckpt = exp_out.last_checkpoint_id

            # Stage 2: Patcher -> Verifier bounded retry loop
            for attempt in range(1, self.max_patch_attempts + 1):
                attempts = attempt

                # Fresh Patcher working window per attempt (never dumps prior failed CoT loop!)
                pat_out = self.runner.run_role(
                    run_id=rid,
                    role="patcher",
                    issue_prompt=issue_prompt,
                    policy=patcher_policy,
                    start_step_idx=next_step,
                    max_turns=self.max_turns_per_role,
                    parent_checkpoint_id=last_ckpt,
                    finding=finding,
                    previous_verdict=verdict,
                )
                context_metrics.append(pat_out.metrics)
                next_step = pat_out.last_step_idx + 1
                last_ckpt = pat_out.last_checkpoint_id

                # Deterministic diff capture directly from git (Patcher CoT excluded!)
                mod_files, diff_text = _deterministic_git_patch(self.repo_dir)
                patch_proposal = PatchProposal(
                    modified_files=mod_files,
                    patch_diff=diff_text,
                    change_summary=pat_out.patch_summary,
                )

                # Independent Verifier window (physically isolated from Patcher CoT)
                ver_out = self.runner.run_role(
                    run_id=rid,
                    role="verifier",
                    issue_prompt=issue_prompt,
                    policy=verifier_policy,
                    start_step_idx=next_step,
                    max_turns=self.max_turns_per_role,
                    parent_checkpoint_id=last_ckpt,
                    patch_proposal=patch_proposal,
                )
                context_metrics.append(ver_out.metrics)
                verifier_messages = list(ver_out.last_compiled.messages)
                next_step = ver_out.last_step_idx + 1
                last_ckpt = ver_out.last_checkpoint_id

                verdict = ver_out.verdict or VerifyVerdict(
                    decision="stop",
                    tests_passed=False,
                    failure_diagnosis="Verifier finished without structured VerifyVerdict",
                    symptom_tags=["VERIFICATION_MISSING"],
                )

                if verdict.decision == "pass" and verdict.tests_passed:
                    break
                if verdict.decision == "stop":
                    break

            # Optional external hidden test evaluator (strictly isolated from agent decisions!)
            if hidden_eval_fn is not None:
                passed = bool(hidden_eval_fn(self.repo_dir))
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
        except Exception as exc:
            run_rec.status = "error"
            run_rec.resolved = False
            run_rec.metadata["error"] = repr(exc)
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
        )
