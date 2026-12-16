from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from causalevo.core.schemas import (
    ArtifactHandle,
    ContextMetrics,
    FindingPacket,
    PatchProposal,
    StepEvent,
    VerifyVerdict,
)
from causalevo.evaluation.budget import BudgetLedger
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.context_manager import CompiledContext, RoleContextCompiler, WorkingTurn
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


@dataclass
class MCPToolCallResult:
    tool_name: str
    allowed: bool
    succeeded: bool
    raw_output: str
    compact_output: str
    artifact_handle: ArtifactHandle | None = None
    duration_seconds: float = 0.0
    error: str = ""


class ToolProxyProtocol(Protocol):
    def list_allowed_tools(self, role: str) -> list[dict[str, Any]]: ...

    def call_tool(
        self,
        *,
        run_id: str,
        step_idx: int,
        role: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> MCPToolCallResult: ...


@dataclass
class RoleStepDecision:
    thought: str
    tool_name: str | None = None
    tool_args: dict[str, Any] = field(default_factory=dict)
    done: bool = False
    finding: FindingPacket | None = None
    patch_summary: str = ""
    verdict: VerifyVerdict | None = None
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reported_cost_usd: float | None = None
    model_name: str = ""


class RolePolicy(Protocol):
    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision: ...


@dataclass
class RoleExecutionOutcome:
    role: str
    last_step_idx: int
    last_checkpoint_id: str | None
    last_compiled: CompiledContext
    metrics: ContextMetrics
    finding: FindingPacket | None = None
    patch_summary: str = ""
    verdict: VerifyVerdict | None = None
    turns_executed: int = 0
    artifact_hashes: list[str] = field(default_factory=list)


class RoleRunner:
    """Executes a single LLM role inside an isolated working window through RoleMCPProxy."""

    def __init__(
        self,
        *,
        store: SQLiteStore,
        artifacts: ContentAddressedArtifactStore,
        checkpoints: CheckpointManager,
        budget: BudgetLedger,
        mcp_proxy: ToolProxyProtocol,
        context_compiler: RoleContextCompiler,
        repo_dir: str,
    ) -> None:
        self.store = store
        self.artifacts = artifacts
        self.checkpoints = checkpoints
        self.budget = budget
        self.mcp_proxy = mcp_proxy
        self.context_compiler = context_compiler
        self.repo_dir = repo_dir

    def run_role(
        self,
        *,
        run_id: str,
        role: str,
        issue_prompt: str,
        policy: RolePolicy,
        start_step_idx: int,
        max_turns: int = 8,
        parent_checkpoint_id: str | None = None,
        finding: FindingPacket | None = None,
        patch_proposal: PatchProposal | None = None,
        previous_verdict: VerifyVerdict | None = None,
        phase: str = "baseline",
    ) -> RoleExecutionOutcome:
        allowed_tools = self.mcp_proxy.list_allowed_tools(role)
        working_turns: list[WorkingTurn] = []
        seen_artifacts: list[str] = []
        recalled_count = 0
        last_ckpt_id = parent_checkpoint_id
        current_step = start_step_idx

        final_finding: FindingPacket | None = None
        final_patch_summary = ""
        final_verdict: VerifyVerdict | None = None
        last_compiled: CompiledContext | None = None

        upstream_handoff: dict[str, Any] | None = None
        if role == "patcher" and finding is not None:
            upstream_handoff = finding.model_dump()
        elif role == "verifier" and patch_proposal is not None:
            upstream_handoff = {
                "modified_files": patch_proposal.modified_files,
                "patch_diff": patch_proposal.patch_diff,
            }

        for local_turn in range(max_turns):
            current_step = start_step_idx + local_turn
            t0 = time.perf_counter()

            compiled = self.context_compiler.compile(
                role=role,
                issue_prompt=issue_prompt,
                allowed_tool_specs=allowed_tools,
                working_turns=working_turns,
                finding=finding,
                patch_proposal=patch_proposal,
                previous_verdict=previous_verdict,
                recalled_artifact_count=recalled_count,
            )
            last_compiled = compiled

            # Capture S_{t-1} STRICTLY BEFORE the role decides/acts at current_step!
            ckpt = self.checkpoints.capture_pre_action(
                repo_dir=self.repo_dir,
                run_id=run_id,
                step_idx=current_step,
                role=role,
                parent_checkpoint_id=last_ckpt_id,
                artifact_hashes=sorted(set([*seen_artifacts, *compiled.referenced_artifacts])),
                message_prefix=compiled.messages,
                handoff_payload=upstream_handoff,
                remaining_budget=self.budget.remaining_dict(run_id),
                tool_config_snapshot={"allowed_tools": [t["name"] for t in allowed_tools]},
            )
            last_ckpt_id = ckpt.checkpoint_id

            decision = policy.decide(compiled, local_turn)

            if decision.done or not decision.tool_name:
                final_finding = decision.finding
                final_patch_summary = decision.patch_summary
                final_verdict = decision.verdict

                handoff_out: dict[str, Any] | None = None
                if final_finding is not None:
                    handoff_out = final_finding.model_dump()
                elif final_verdict is not None:
                    handoff_out = final_verdict.model_dump()
                elif final_patch_summary:
                    handoff_out = {"patch_summary": final_patch_summary}

                self.store.save_step(
                    StepEvent(
                        step_id=f"st_{run_id}_{current_step}",
                        run_id=run_id,
                        step_idx=current_step,
                        role=role,
                        pre_checkpoint_id=ckpt.checkpoint_id,
                        action_type=f"{role}_finish",
                        action_payload={"thought": decision.thought},
                        handoff_out=handoff_out,
                    )
                )
                self.budget.record(
                    run_id=run_id,
                    step_idx=current_step,
                    role=role,
                    phase=phase,  # type: ignore[arg-type]
                    model_name=decision.model_name,
                    input_tokens=decision.input_tokens,
                    cached_input_tokens=decision.cached_input_tokens,
                    output_tokens=decision.output_tokens,
                    reported_cost_usd=decision.reported_cost_usd,
                    wall_clock_seconds=time.perf_counter() - t0,
                )
                break

            res = self.mcp_proxy.call_tool(
                run_id=run_id,
                step_idx=current_step,
                role=role,
                tool_name=decision.tool_name,
                arguments=decision.tool_args,
            )
            if decision.tool_name == "read_artifact" and res.succeeded:
                recalled_count += 1
            if res.artifact_handle is not None:
                seen_artifacts.append(res.artifact_handle.sha256)

            working_turns.append(
                WorkingTurn(
                    step_idx=current_step,
                    thought=decision.thought,
                    tool_name=decision.tool_name,
                    tool_args=decision.tool_args,
                    raw_observation=res.raw_output,
                    compact_observation=res.compact_output,
                    artifact_handle=res.artifact_handle,
                    succeeded=res.succeeded,
                )
            )

            symptom_tags: list[str] = []
            if not res.allowed:
                symptom_tags.append("PERMISSION_DENIED")
            if len(working_turns) >= 2:
                prev = working_turns[-2]
                if prev.tool_name == decision.tool_name and prev.tool_args == decision.tool_args:
                    symptom_tags.append("REPEATED_ACTION")

            self.store.save_step(
                StepEvent(
                    step_id=f"st_{run_id}_{current_step}",
                    run_id=run_id,
                    step_idx=current_step,
                    role=role,
                    pre_checkpoint_id=ckpt.checkpoint_id,
                    action_type="mcp_tool",
                    action_payload={
                        "thought": decision.thought,
                        "tool_name": decision.tool_name,
                        "tool_args": decision.tool_args,
                        "allowed": res.allowed,
                        "succeeded": res.succeeded,
                    },
                    observation_summary=res.compact_output[:500],
                    artifact_handle=res.artifact_handle,
                    symptom_tags=symptom_tags,
                )
            )
            self.budget.record(
                run_id=run_id,
                step_idx=current_step,
                role=role,
                phase=phase,  # type: ignore[arg-type]
                model_name=decision.model_name,
                input_tokens=decision.input_tokens,
                cached_input_tokens=decision.cached_input_tokens,
                output_tokens=decision.output_tokens,
                reported_cost_usd=decision.reported_cost_usd,
                sandbox_seconds=res.duration_seconds,
                wall_clock_seconds=time.perf_counter() - t0,
            )

        # Final metrics compile snapshot to capture exact recalled/masked stats
        final_compiled = self.context_compiler.compile(
            role=role,
            issue_prompt=issue_prompt,
            allowed_tool_specs=allowed_tools,
            working_turns=working_turns,
            finding=finding,
            patch_proposal=patch_proposal,
            previous_verdict=previous_verdict,
            recalled_artifact_count=recalled_count,
        )
        return RoleExecutionOutcome(
            role=role,
            last_step_idx=current_step,
            last_checkpoint_id=last_ckpt_id,
            last_compiled=last_compiled or final_compiled,
            metrics=final_compiled.metrics,
            finding=final_finding,
            patch_summary=final_patch_summary,
            verdict=final_verdict,
            turns_executed=len(working_turns) + 1,
            artifact_hashes=sorted(set(seen_artifacts)),
        )
