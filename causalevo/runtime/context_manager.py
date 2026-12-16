from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from causalevo.core.schemas import (
    ArtifactHandle,
    ContextMetrics,
    FindingPacket,
    PatchProposal,
    VerifyVerdict,
)


@dataclass(frozen=True)
class RoleViewPolicy:
    """Strict per-role context isolation & compaction rules."""

    role: str
    system_prompt: str
    max_context_chars: int = 24_000
    keep_recent_observations: int = 2
    allow_patcher_cot: bool = False


DEFAULT_ROLE_POLICIES: dict[str, RoleViewPolicy] = {
    "explorer": RoleViewPolicy(
        role="explorer",
        system_prompt=(
            "You are the Explorer agent (READ-ONLY). Locate the exact files, symbols, and root cause "
            "behind the issue using read-only MCP tools. Output a structured FindingPacket with exact "
            "file paths and line numbers. Never attempt to edit files."
        ),
        max_context_chars=24_000,
        keep_recent_observations=2,
        allow_patcher_cot=False,
    ),
    "patcher": RoleViewPolicy(
        role="patcher",
        system_prompt=(
            "You are the Patcher agent (SOLE CODE WRITER). Apply the minimal, clean fix using "
            "workspace edit MCP tools based on the Issue and Explorer's FindingPacket. "
            "You are strictly forbidden from modifying or skipping test files."
        ),
        max_context_chars=28_000,
        keep_recent_observations=2,
        allow_patcher_cot=True,
    ),
    "verifier": RoleViewPolicy(
        role="verifier",
        system_prompt=(
            "You are the independent Verifier agent. You are intentionally NOT shown the Patcher's "
            "reasoning or excuses. Inspect ONLY the Issue, deterministic git diff, source files, and "
            "real test execution results, then emit an objective VerifyVerdict (pass/retry/stop)."
        ),
        max_context_chars=24_000,
        keep_recent_observations=2,
        allow_patcher_cot=False,
    ),
}


@dataclass
class WorkingTurn:
    """One tool-call turn inside a single role's isolated working window."""

    step_idx: int
    thought: str
    tool_name: str
    tool_args: dict[str, Any]
    raw_observation: str
    compact_observation: str
    artifact_handle: ArtifactHandle | None = None
    succeeded: bool = True


@dataclass
class CompiledContext:
    role: str
    messages: list[dict[str, str]]
    metrics: ContextMetrics
    referenced_artifacts: list[str] = field(default_factory=list)


class RoleContextCompiler:
    """Compiles prefix-cache-friendly, role-isolated contexts with Observation Masking.

    Design invariants:
    1. Pure-function projection from persisted state + role working history (never shared chat soup).
    2. Prefix-cache layout: [System Prompt] -> [Static Issue & Structured Upstream Handoff] -> [Working History].
    3. Verifier is PHYSICALLY prevented from seeing Patcher's thoughts/CoT or message history.
    4. Observation Masking folds tool outputs older than `keep_recent_observations` into one-line
       stubs preserving tool name, target, status, and content-addressed artifact handle.
    """

    def __init__(self, policies: dict[str, RoleViewPolicy] | None = None) -> None:
        self.policies = {**DEFAULT_ROLE_POLICIES, **(policies or {})}

    def compile(
        self,
        *,
        role: str,
        issue_prompt: str,
        allowed_tool_specs: list[dict[str, Any]],
        working_turns: list[WorkingTurn],
        finding: FindingPacket | None = None,
        patch_proposal: PatchProposal | None = None,
        previous_verdict: VerifyVerdict | None = None,
        recalled_artifact_count: int = 0,
    ) -> CompiledContext:
        policy = self.policies[role]
        messages: list[dict[str, str]] = []
        raw_chars = 0
        masked_count = 0
        offloaded_count = 0
        referenced_artifacts: list[str] = []

        # 1. Stable cacheable prefix: System prompt + role-scoped MCP tool catalog
        tool_catalog = "\n".join(
            f"- {t['name']}({', '.join(t.get('params', []))}): {t.get('description', '')}"
            for t in allowed_tool_specs
        )
        system_content = f"{policy.system_prompt}\n\nAllowed MCP Tools:\n{tool_catalog}"
        messages.append({"role": "system", "content": system_content})
        raw_chars += len(system_content)

        # 2. Task & strictly filtered upstream handoff (Role View Isolation!)
        brief_sections: list[str] = [f"## Issue\n{issue_prompt}"]

        if role == "patcher":
            if finding is not None:
                brief_sections.append(
                    f"## Explorer FindingPacket\n{finding.model_dump_json(indent=2)}"
                )
            if previous_verdict is not None:
                # Fresh retry window: pass ONLY structured failure diagnosis, never prior failed CoT loop!
                brief_sections.append(
                    "## Previous Verifier Diagnosis (Fresh Retry Window)\n"
                    f"Decision: {previous_verdict.decision}\n"
                    f"Symptoms: {previous_verdict.symptom_tags}\n"
                    f"Blocking issues: {previous_verdict.blocking_issues}\n"
                    f"Diagnosis: {previous_verdict.failure_diagnosis}\n"
                    f"Test output artifact: {previous_verdict.test_output_artifact_sha256 or 'none'}"
                )
                if previous_verdict.test_output_artifact_sha256:
                    referenced_artifacts.append(previous_verdict.test_output_artifact_sha256)

        elif role == "verifier":
            # HARD ISOLATION: Verifier NEVER receives Patcher CoT, thought, or change_summary prose!
            # Only deterministic modified_files + deterministic git diff!
            if patch_proposal is not None:
                brief_sections.append(
                    "## Candidate Patch (Deterministic Git Diff Only — Patcher CoT Excluded)\n"
                    f"Modified files: {patch_proposal.modified_files}\n"
                    f"```diff\n{patch_proposal.patch_diff}\n```"
                )

        task_brief = "\n\n".join(brief_sections)
        messages.append({"role": "user", "content": task_brief})
        raw_chars += len(task_brief)

        # 3. Role-local working history with Observation Masking
        n_turns = len(working_turns)
        keep_from = max(0, n_turns - policy.keep_recent_observations)

        for idx, turn in enumerate(working_turns):
            assistant_text = (
                f"Thought: {turn.thought}\nTool: {turn.tool_name}({turn.tool_args})"
            )
            messages.append({"role": "assistant", "content": assistant_text})
            raw_chars += len(assistant_text) + len(turn.raw_observation)

            if turn.artifact_handle is not None:
                offloaded_count += 1
                referenced_artifacts.append(turn.artifact_handle.sha256)

            if idx < keep_from:
                masked_count += 1
                art_note = (
                    f" artifact={turn.artifact_handle.uri}"
                    if turn.artifact_handle is not None
                    else ""
                )
                status_tag = "ok" if turn.succeeded else "err"
                obs_text = (
                    f"[MASKED OBSERVATION step={turn.step_idx} tool={turn.tool_name} "
                    f"status={status_tag} orig_chars={len(turn.raw_observation)}{art_note}]"
                )
            else:
                obs_text = turn.compact_observation

            messages.append({"role": "user", "content": obs_text})

        # 4. Enforce hard character budget on older working messages if still over budget
        compiled_chars = sum(len(m["content"]) for m in messages)
        while compiled_chars > policy.max_context_chars and len(messages) > 4:
            # Drop the oldest assistant+user working pair while keeping system + task brief + latest turn
            messages.pop(2)
            messages.pop(2)
            compiled_chars = sum(len(m["content"]) for m in messages)

        compression_ratio = (
            round(max(0.0, 1.0 - (compiled_chars / raw_chars)), 4) if raw_chars > 0 else 0.0
        )

        metrics = ContextMetrics(
            role=role,
            raw_chars=raw_chars,
            compiled_chars=compiled_chars,
            compression_ratio=compression_ratio,
            masked_observations=masked_count,
            offloaded_artifacts=offloaded_count,
            recalled_artifacts=recalled_artifact_count,
        )
        return CompiledContext(
            role=role,
            messages=messages,
            metrics=metrics,
            referenced_artifacts=sorted(set(referenced_artifacts)),
        )
