from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from causalevo.core.schemas import BudgetLimits, FindingPacket, PatchProposal, VerifyVerdict
from causalevo.runtime.context_manager import CompiledContext
from causalevo.runtime.controller import (
    DeterministicController,
    TeamRunResult,
    _deterministic_git_patch,
)
from causalevo.runtime.role_runner import (
    MCPToolCallResult,
    RolePolicy,
    RoleRunner,
    RoleStepDecision,
    ToolProxyProtocol,
)
from causalevo.v3.evidence import attach_code_anchors_to_finding, render_evidence_anchors_markdown
from causalevo.v3.repro_builder import CalibratedReproArtifact, ReproExecOutcome, execute_repro_script
from causalevo.v3.skill_dsl import (
    CompiledEventPlan,
    Observation,
    SkillDispatcher,
    TaskSkillRuntimeState,
)


class ConstrainedReadProxyWrapper:
    """Enforces `constrain_reads(max_reads, scope, allow_single_fallback)` deterministically at MCP proxy layer.

    Finite state machine (Codex Round 2 Sec 6.3):
      UNCONSTRAINED -> READ_CONSTRAINED -> FALLBACK_RELEASED (irreversible, at most ONCE per task execution!)

    - When `allow_single_fallback=False` (default, Gen-0 equivalent): blocks excess / out-of-scope reads.
    - When `allow_single_fallback=True`: at the exact moment a read would be blocked, if
      `not runtime_state.fallback_used` AND `not has_nonempty_diff_fn()` AND `remaining_turns_fn() > 1`
      AND `remaining_budget_fn() > 0`, irreversibly releases the read constraint ONCE without adding
      budget, resetting turns, or resetting read counters.
    """

    READ_TOOLS = frozenset({"read_file_lines", "read_file_slice", "search_text", "list_files"})

    def __init__(
        self,
        inner: ToolProxyProtocol,
        *,
        max_reads: int,
        scope: str,
        anchor_files: set[str],
        allow_single_fallback: bool = False,
        runtime_state: TaskSkillRuntimeState | None = None,
        has_nonempty_diff_fn: Callable[[], bool] | None = None,
        remaining_turns_fn: Callable[[], int] | None = None,
        remaining_budget_fn: Callable[[], float] | None = None,
    ) -> None:
        self._inner = inner
        self.max_reads = int(max_reads)
        self.scope = scope
        self.anchor_files = {p.replace("\\", "/").lstrip("./") for p in anchor_files}
        self.allow_single_fallback = bool(allow_single_fallback)
        self.runtime_state = runtime_state if runtime_state is not None else TaskSkillRuntimeState()
        self._has_nonempty_diff_fn = has_nonempty_diff_fn
        self._remaining_turns_fn = remaining_turns_fn
        self._remaining_budget_fn = remaining_budget_fn
        self.reads_used = 0
        self.reads_blocked = 0
        # Irreversible FSM: if task already consumed its single fallback earlier, never re-enter constrained mode
        self.read_constraint_active = not self.runtime_state.fallback_used

    def list_allowed_tools(self, role: str) -> list[dict[str, Any]]:
        return self._inner.list_allowed_tools(role)

    def authorize_artifact(self, *, root_run_id: str, branch_id: str, role: str, sha256: str) -> None:
        self._inner.authorize_artifact(
            root_run_id=root_run_id, branch_id=branch_id, role=role, sha256=sha256
        )

    def get_authorized_artifacts_map(self, *, root_run_id: str, branch_id: str) -> dict[str, list[str]]:
        return self._inner.get_authorized_artifacts_map(root_run_id=root_run_id, branch_id=branch_id)

    def load_authorized_artifacts_map(
        self, *, root_run_id: str, branch_id: str, mapping: dict[str, list[str]]
    ) -> None:
        self._inner.load_authorized_artifacts_map(
            root_run_id=root_run_id, branch_id=branch_id, mapping=mapping
        )

    def _maybe_release_single_fallback(self, reason: str) -> bool:
        if not self.allow_single_fallback:
            return False
        self.runtime_state.fallback_requested = True
        if self.runtime_state.fallback_used:
            return False
        if self._has_nonempty_diff_fn is not None and self._has_nonempty_diff_fn():
            return False
        if self._remaining_turns_fn is not None and self._remaining_turns_fn() <= 1:
            return False
        if self._remaining_budget_fn is not None and self._remaining_budget_fn() <= 0.0:
            return False

        # Irreversible transition READ_CONSTRAINED -> FALLBACK_RELEASED (no budget/turn reset!)
        self.runtime_state.fallback_used = True
        self.runtime_state.fallback_reason = reason
        self.runtime_state.reads_before_fallback = self.reads_used
        self.read_constraint_active = False
        return True

    def call_tool(
        self,
        *,
        run_id: str,
        step_idx: int,
        role: str,
        tool_name: str,
        arguments: dict[str, Any],
        root_run_id: str | None = None,
        branch_id: str = "main",
    ) -> MCPToolCallResult:
        if role == "patcher" and tool_name in self.READ_TOOLS:
            if not self.read_constraint_active:
                self.reads_used += 1
                self.runtime_state.reads_after_fallback += 1
                return self._inner.call_tool(
                    run_id=run_id,
                    step_idx=step_idx,
                    role=role,
                    tool_name=tool_name,
                    arguments=arguments,
                    root_run_id=root_run_id,
                    branch_id=branch_id,
                )

            norm_path = str(arguments.get("path", "")).replace("\\", "/").lstrip("./")
            scope_blocked = (
                self.scope in {"anchors", "anchor_files"}
                and bool(self.anchor_files)
                and bool(norm_path)
                and norm_path not in self.anchor_files
            )
            limit_blocked = self.reads_used >= self.max_reads
            if limit_blocked or scope_blocked:
                block_reason = "scope_blocked" if scope_blocked else "max_reads_reached"
                if self._maybe_release_single_fallback(block_reason):
                    self.reads_used += 1
                    self.runtime_state.reads_after_fallback += 1
                    return self._inner.call_tool(
                        run_id=run_id,
                        step_idx=step_idx,
                        role=role,
                        tool_name=tool_name,
                        arguments=arguments,
                        root_run_id=root_run_id,
                        branch_id=branch_id,
                    )
                self.reads_blocked += 1
                msg = (
                    f"[SKILL CONSTRAINT: constrain_reads(max_reads={self.max_reads}, scope={self.scope}, "
                    f"allow_single_fallback={self.allow_single_fallback})] "
                    f"Read budget for Patcher reached ({self.reads_used}/{self.max_reads}) or path outside "
                    f"anchor files ({sorted(self.anchor_files)}). Use the Verified Code Anchors already provided "
                    "and call `apply_file_edit` directly."
                )
                return MCPToolCallResult(
                    tool_name=tool_name,
                    allowed=False,
                    succeeded=False,
                    raw_output=msg,
                    compact_output=msg,
                    error="CONSTRAIN_READS_LIMIT",
                )
            self.reads_used += 1
        return self._inner.call_tool(
            run_id=run_id,
            step_idx=step_idx,
            role=role,
            tool_name=tool_name,
            arguments=arguments,
            root_run_id=root_run_id,
            branch_id=branch_id,
        )


class StructuredGuidancePolicyWrapper:
    """Injects deterministic typed primitive guidance (NEVER free-form Reflexion prose) on Turn 0."""

    def __init__(self, base_policy: RolePolicy, *, header: str, body: str) -> None:
        self.base_policy = base_policy
        self.header = header
        self.body = body
        self._applied = False

    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        if not self._applied:
            self._applied = True
            block = f"\n\n## {self.header}\n{self.body}"
            msgs = list(compiled.messages)
            if msgs and msgs[-1]["role"] == "user":
                msgs[-1] = {"role": "user", "content": msgs[-1]["content"] + block}
            else:
                msgs.append({"role": "user", "content": block})
            patched = CompiledContext(
                role=compiled.role,
                messages=msgs,
                metrics=compiled.metrics,
                referenced_artifacts=list(compiled.referenced_artifacts),
            )
            return self.base_policy.decide(patched, local_turn)
        return self.base_policy.decide(compiled, local_turn)


def build_repro_feedback_packet(
    *,
    mode: str,
    repro: CalibratedReproArtifact,
    bad_outcome: ReproExecOutcome,
    current_diff: str,
    repro_origin: str,
) -> str:
    """Assemble structured feedback for `force_repro_diff_feedback_to_patcher(mode)`."""
    unchanged = bad_outcome.failure_signature == repro.base_outcome_1.failure_signature
    lines = [
        f"Repair Origin: `{repro_origin}` ({'workspace reset to clean Base; prior failed diff shown below as rejected' if repro_origin == 'base' else 'prior patch kept in workspace for incremental refinement'})",
        f"Issue Requirement: {repro.contract.issue_requirement}",
        f"Expected Behavior: {repro.contract.expected_behavior}",
        f"Base Repro Failure Signature: `{repro.base_outcome_1.failure_signature}`",
        f"Attempt-1 Repro Failure Signature: `{bad_outcome.failure_signature}` (unchanged={unchanged})",
    ]
    if mode in {"trace_and_diff", "contract_and_diff"}:
        if bad_outcome.stderr.strip():
            lines.append(f"Relevant Traceback:\n```\n{bad_outcome.stderr[:1000]}\n```")
        if current_diff.strip():
            lines.append(f"Prior Attempt-1 Diff (FAILED repro — do NOT repeat unchanged):\n```diff\n{current_diff[:1800]}\n```")
    if mode == "contract_and_diff":
        lines.append(
            "Violated Assumption Check: Verify whether your edited function/branch is actually executed by the failing case above."
        )
    return "\n".join(lines)


@dataclass
class RepairSuffixOutcome:
    arm: str
    task_id: str
    fired_skill_id: str | None
    actions_executed: list[str]
    repair_origin: str
    reexplored_turns: int
    diff_nonempty: bool
    repro_passed: bool | None
    hidden_passed: bool
    cost_usd: float
    tokens: int
    modified_files: list[str] = field(default_factory=list)
    error: str = ""


def execute_repair_ready_suffix(
    *,
    task_id: str,
    repo: str,
    issue_prompt: str,
    base_repo_dir: Path,
    prior_bad_diff: str,
    initial_finding: FindingPacket,
    repro: CalibratedReproArtifact,
    bad_repro_outcome: ReproExecOutcome,
    plan: CompiledEventPlan,
    arm_name: str,
    controller: DeterministicController,
    explorer_factory: Callable[[], RolePolicy],
    patcher_factory: Callable[[], RolePolicy],
    verifier_factory: Callable[[], RolePolicy],
    hidden_eval_fn: Callable[[Path], bool],
    budget_usd_cap: float = 0.025,
    budget_token_cap: int = 120_000,
    patcher_max_turns: int = 6,
    verifier_max_turns: int = 4,
    python_executable: str | None = None,
    pythonpath_sub: str = ".",
) -> RepairSuffixOutcome:
    """Execute a controlled, isolated Attempt-2 repair suffix directly driven by a CompiledEventPlan.

    Used identically by BOTH `V3-Static` (default plan) and `V3-Evo` (skill-overridden plan) on the
    EXACT same workspace/repro/budget/model so paired flips are strictly attributable to the plan!
    """
    import shutil
    import tempfile
    import uuid
    from causalevo.core.schemas import RunRecord
    from causalevo.mcp_proxy.role_proxy import RoleMCPProxy

    actions_map = {a.op: a for a in plan.actions}
    origin_act = actions_map.get("set_repair_origin")
    repair_origin = getattr(origin_act, "origin", "current_patch")
    explore_act = actions_map.get("handoff_to_explorer_with_evidence")
    feedback_act = actions_map.get("force_repro_diff_feedback_to_patcher")
    feedback_mode = getattr(feedback_act, "mode", "expected_actual")
    constrain_act = actions_map.get("constrain_reads")
    edit_act = actions_map.get("request_edit")

    run_id = f"v3_p1b_{arm_name}_{task_id}_{uuid.uuid4().hex[:8]}"
    branch_id = f"p1b_{arm_name}_{uuid.uuid4().hex[:6]}"
    controller.budget.register_branch_limits(
        run_id,
        {
            "remaining_tokens": int(budget_token_cap),
            "remaining_cost_usd": float(budget_usd_cap),
            "remaining_wall_clock_seconds": 300.0,
            "remaining_steps": 30,
        },
    )
    run_rec = RunRecord(
        run_id=run_id,
        root_run_id=run_id,
        branch_id=branch_id,
        task_id=task_id,
        repo=repo,
        split="val",
        mode=f"v3_phase1b_{arm_name}",
        policy_version=plan.fired_skill_id or "v3_static_default",
        status="running",
    )
    controller.store.save_run(run_rec)

    reexplored_turns = 0
    active_finding = initial_finding
    diff_text = ""
    mod_files: list[str] = []
    repro_ok: bool | None = None
    hidden_ok = False
    err_str = ""

    with tempfile.TemporaryDirectory(prefix=f"causalevo_p1b_{arm_name}_") as tmp:
        work_dir = Path(tmp) / "repo"
        subprocess.run(
            ["git", "-c", "core.autocrlf=false", "clone", "-q", str(base_repo_dir), str(work_dir)],
            check=True,
        )
        subprocess.run(["git", "config", "core.autocrlf", "false"], cwd=str(work_dir), check=True)

        # REAL Git state control for `set_repair_origin`:
        # - "current_patch": apply prior_bad_diff onto work_dir so Patcher refines incrementally
        # - "base": keep clean Base work_dir while passing prior_bad_diff as read-only rejected evidence
        if repair_origin == "current_patch" and prior_bad_diff.strip():
            subprocess.run(
                ["git", "apply", "--whitespace=nowarn", "-"],
                input=prior_bad_diff.encode("utf-8"),
                cwd=str(work_dir),
                capture_output=True,
                check=False,
            )

        base_proxy: ToolProxyProtocol = RoleMCPProxy(
            repo_dir=work_dir,
            store=controller.store,
            artifacts=controller.artifacts,
            python_executable=python_executable,
            pythonpath_sub=pythonpath_sub,
        )
        effective_proxy: ToolProxyProtocol = base_proxy
        if constrain_act is not None:
            anchor_files = {a.get("path", "") for a in active_finding.code_anchors if a.get("path")}
            effective_proxy = ConstrainedReadProxyWrapper(
                base_proxy,
                max_reads=int(getattr(constrain_act, "max_reads", 1)),
                scope=str(getattr(constrain_act, "scope", "anchors")),
                anchor_files=anchor_files,
                allow_single_fallback=bool(getattr(constrain_act, "allow_single_fallback", False)),
            )

        runner = RoleRunner(
            store=controller.store,
            artifacts=controller.artifacts,
            checkpoints=controller.checkpoints,
            budget=controller.budget,
            mcp_proxy=effective_proxy,
            context_compiler=controller.context_compiler,
            repo_dir=str(work_dir),
        )

        next_step = 0
        last_ckpt: str | None = None
        try:
            # 1. Optional Level-2 Cross-Role Handoff back to Explorer with failure evidence!
            if explore_act is not None:
                focus = str(getattr(explore_act, "focus", "alternative_location"))
                max_exp_turns = int(getattr(explore_act, "max_turns", 2))
                exp_brief = (
                    f"Cross-role escalation from Verifier (focus=`{focus}`):\n"
                    f"Prior Attempt-1 modified `{initial_finding.suspected_files}` with diff below, "
                    f"yet the Base-calibrated repro FAILED with signature `{bad_repro_outcome.failure_signature}` "
                    f"(Base signature: `{repro.base_outcome_1.failure_signature}`).\n"
                    f"Prior Diff:\n```diff\n{prior_bad_diff[:1400]}\n```\n"
                    f"Traceback:\n```\n{bad_repro_outcome.stderr[:900]}\n```\n"
                    f"Inspect `{focus}` in the repository and emit an updated FindingPacket pinpointing "
                    "the true responsible code location/lines."
                )
                exp_pol = StructuredGuidancePolicyWrapper(
                    explorer_factory(),
                    header=f"Cross-Role Re-Localization Request ({focus})",
                    body=exp_brief,
                )
                exp_out = runner.run_role(
                    run_id=run_id,
                    root_run_id=run_id,
                    branch_id=branch_id,
                    role="explorer",
                    issue_prompt=issue_prompt,
                    policy=exp_pol,
                    start_step_idx=next_step,
                    attempt=2,
                    max_patch_attempts=2,
                    max_turns=max_exp_turns,
                    phase="intervention",
                )
                reexplored_turns = exp_out.turns_executed
                next_step = exp_out.last_step_idx + 1
                last_ckpt = exp_out.last_checkpoint_id
                if exp_out.finding is not None:
                    active_finding = attach_code_anchors_to_finding(
                        exp_out.finding, exp_out.working_turns, work_dir, max_anchors=4, max_total_chars=7200
                    )
                else:
                    active_finding = attach_code_anchors_to_finding(
                        active_finding, exp_out.working_turns, work_dir, max_anchors=4, max_total_chars=7200
                    )

            # 2. Patcher Attempt 2 armed with structured Repro FeedbackPacket!
            fb_text = build_repro_feedback_packet(
                mode=feedback_mode,
                repro=repro,
                bad_outcome=bad_repro_outcome,
                current_diff=prior_bad_diff,
                repro_origin=repair_origin,
            )
            if edit_act is not None:
                fb_text += f"\nEdit Mode Requested: `{getattr(edit_act, 'mode', 'minimal')}` — prioritize a clean direct edit."

            pat_pol = StructuredGuidancePolicyWrapper(
                patcher_factory(),
                header=f"Attempt-2 Differential Repro Feedback ({feedback_mode})",
                body=fb_text,
            )
            # Deduct Explorer re-exploration turns from shared turn pool so total turns stay strictly fair!
            eff_pat_turns = max(2, patcher_max_turns - reexplored_turns)
            pat_out = runner.run_role(
                run_id=run_id,
                root_run_id=run_id,
                branch_id=branch_id,
                role="patcher",
                issue_prompt=issue_prompt,
                policy=pat_pol,
                start_step_idx=next_step,
                attempt=2,
                max_patch_attempts=2,
                max_turns=eff_pat_turns,
                parent_checkpoint_id=last_ckpt,
                finding=active_finding,
                phase="intervention",
            )
            next_step = pat_out.last_step_idx + 1
            last_ckpt = pat_out.last_checkpoint_id
            mod_files, diff_text = _deterministic_git_patch(work_dir)

            # 3. Independent deterministic frozen repro execution (runs even if LLM budget hits cap!)
            if diff_text.strip():
                if repro.is_valid_base:
                    repro_res = execute_repro_script(
                        repro.script_code,
                        work_dir,
                        allowed_failure_kinds=repro.contract.allowed_failure_kinds,
                        python_executable=python_executable,
                        pythonpath_sub=pythonpath_sub,
                    )
                    repro_ok = repro_res.status == "PASSED"
                else:
                    repro_ok = None
                hidden_ok = bool(hidden_eval_fn(work_dir))
            else:
                repro_ok = False if repro.is_valid_base else None
                hidden_ok = False

            run_rec.resolved = hidden_ok
            run_rec.status = "passed" if hidden_ok else "failed"
        except Exception as exc:
            err_str = repr(exc)
            # Even on budget exhaustion, check if Patcher already produced a valid fix on disk!
            mod_files, diff_text = _deterministic_git_patch(work_dir)
            if diff_text.strip():
                if repro.is_valid_base:
                    repro_res = execute_repro_script(
                        repro.script_code,
                        work_dir,
                        allowed_failure_kinds=repro.contract.allowed_failure_kinds,
                        python_executable=python_executable,
                        pythonpath_sub=pythonpath_sub,
                    )
                    repro_ok = repro_res.status == "PASSED"
                else:
                    repro_ok = None
                hidden_ok = bool(hidden_eval_fn(work_dir))
            run_rec.resolved = hidden_ok
            run_rec.status = "passed" if hidden_ok else "budget_exhausted"
        finally:
            controller.store.save_run(run_rec)

    bsum = controller.budget.summary(run_id)
    return RepairSuffixOutcome(
        arm=arm_name,
        task_id=task_id,
        fired_skill_id=plan.fired_skill_id,
        actions_executed=[a.op for a in plan.actions],
        repair_origin=repair_origin,
        reexplored_turns=reexplored_turns,
        diff_nonempty=bool(diff_text.strip()),
        repro_passed=repro_ok,
        hidden_passed=hidden_ok,
        cost_usd=round(float(bsum.model_cost_usd), 6),
        tokens=int(bsum.total_tokens),
        modified_files=mod_files,
        error=err_str[:200],
    )
