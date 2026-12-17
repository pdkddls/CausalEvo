from __future__ import annotations

import json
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
        max_context_chars=28_000,
        keep_recent_observations=4,
        allow_patcher_cot=False,
    ),
    "patcher": RoleViewPolicy(
        role="patcher",
        system_prompt=(
            "You are the Patcher agent (SOLE CODE WRITER). Apply the minimal, clean fix using "
            "workspace edit MCP tools based on the Issue and Explorer's FindingPacket. "
            "You are strictly forbidden from modifying or skipping test files."
        ),
        max_context_chars=32_000,
        keep_recent_observations=4,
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
        keep_recent_observations=3,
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_idx": self.step_idx,
            "thought": self.thought,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "raw_observation": self.raw_observation,
            "compact_observation": self.compact_observation,
            "artifact_handle": self.artifact_handle.model_dump() if self.artifact_handle else None,
            "succeeded": self.succeeded,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkingTurn":
        raw_h = data.get("artifact_handle")
        handle = ArtifactHandle.model_validate(raw_h) if raw_h else None
        return cls(
            step_idx=int(data["step_idx"]),
            thought=str(data.get("thought", "")),
            tool_name=str(data["tool_name"]),
            tool_args=dict(data.get("tool_args", {})),
            raw_observation=str(data.get("raw_observation", "")),
            compact_observation=str(data.get("compact_observation", "")),
            artifact_handle=handle,
            succeeded=bool(data.get("succeeded", True)),
        )


@dataclass
class CompiledContext:
    role: str
    messages: list[dict[str, str]]
    metrics: ContextMetrics
    referenced_artifacts: list[str] = field(default_factory=list)


def _truncate_middle(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    marker = "\n...[TRUNCATED BY CONTEXT BUDGET]...\n"
    if max_len <= len(marker) + 10:
        return text[:max_len]
    keep = max_len - len(marker)
    head = keep // 2
    tail = keep - head
    return text[:head] + marker + text[-tail:]


def _compact_tool_parameters(tool_spec: dict[str, Any]) -> dict[str, Any]:
    """Build a compact JSON Schema parameter contract from live MCP input_schema."""
    raw_schema = tool_spec.get("input_schema")
    if isinstance(raw_schema, dict) and isinstance(raw_schema.get("properties"), dict):
        compact_props: dict[str, Any] = {}
        for pname, pinfo in raw_schema["properties"].items():
            if not isinstance(pinfo, dict):
                continue
            entry: dict[str, Any] = {}
            if "type" in pinfo:
                entry["type"] = pinfo["type"]
            elif "anyOf" in pinfo:
                entry["anyOf"] = [
                    {k: v for k, v in sub.items() if k != "title"}
                    for sub in pinfo["anyOf"]
                    if isinstance(sub, dict)
                ]
            if "default" in pinfo:
                entry["default"] = pinfo["default"]
            if "description" in pinfo:
                entry["description"] = pinfo["description"]
            compact_props[pname] = entry
        out: dict[str, Any] = {
            "type": "object",
            "properties": compact_props,
            "required": list(raw_schema.get("required") or []),
            "additionalProperties": False,
        }
        return out
    params = list(tool_spec.get("params") or [])
    return {
        "type": "object",
        "properties": {p: {} for p in params},
        "additionalProperties": False,
    }


def _render_tool_catalog(allowed_tool_specs: list[dict[str, Any]]) -> str:
    """Render deterministic, compact JSON tool contracts (single source of truth from MCP)."""
    contracts = [
        {
            "name": t["name"],
            "description": t.get("description", ""),
            "parameters": _compact_tool_parameters(t),
        }
        for t in allowed_tool_specs
    ]
    return (
        "Use ONLY the listed tool names and exact argument keys from each tool's parameters schema. "
        "Do NOT invent parameter names.\n"
        + json.dumps(contracts, ensure_ascii=False, separators=(",", ":"))
    )


class RoleContextCompiler:
    """Compiles prefix-cache-friendly, role-isolated contexts with Observation Masking & hard cap."""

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
        local_turn: int | None = None,
        max_turns: int | None = None,
    ) -> CompiledContext:
        policy = self.policies[role]
        messages: list[dict[str, str]] = []
        raw_chars = 0
        masked_count = 0
        offloaded_count = 0
        referenced_artifacts: list[str] = []

        # 1. Stable cacheable prefix: System prompt + full role-scoped MCP JSON tool contracts
        tool_catalog = _render_tool_catalog(allowed_tool_specs)
        system_content = f"{policy.system_prompt}\n\n## Allowed MCP Tools\n{tool_catalog}"
        messages.append({"role": "system", "content": system_content})
        raw_chars += len(system_content)

        # 2. Task & strictly filtered upstream handoff (Role View Isolation)
        brief_sections: list[str] = [f"## Issue\n{issue_prompt}"]

        if role == "patcher":
            if finding is not None:
                # Render compact FindingPacket metadata + verified real code anchors (eliminates redundant re-reading!)
                finding_meta = finding.model_copy(update={"code_anchors": []})
                brief_sections.append(
                    f"## Explorer FindingPacket\n{finding_meta.model_dump_json(indent=2)}"
                )
                if finding.code_anchors:
                    from causalevo.v3.evidence import render_evidence_anchors_markdown

                    rendered_anchors = render_evidence_anchors_markdown(finding.code_anchors)
                    if rendered_anchors:
                        brief_sections.append(rendered_anchors)
            if previous_verdict is not None:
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

        # Append lightweight turn-budget reminder ONLY to the latest user message (preserves prefix cache!)
        if local_turn is not None and max_turns is not None and max_turns > 0 and messages:
            rem = max(0, max_turns - 1 - local_turn)
            patcher_has_edit = (
                role == "patcher"
                and any(t.tool_name == "apply_file_edit" and t.succeeded for t in working_turns)
            )
            if rem == 0:
                if role == "patcher" and not patcher_has_edit:
                    # v3 Protocol Fix: NEVER force empty patcher_finish on final turn!
                    # Allow calling apply_file_edit on final turn (diff is auto-collected for verification).
                    reminder = (
                        f"\n\n[BUDGET NOTICE: FINAL TURN {local_turn + 1}/{max_turns} for patcher — "
                        "NO SOURCE EDIT APPLIED YET. You MUST either call `apply_file_edit` NOW to apply your "
                        "minimal fix (the workspace git diff will be auto-collected for verification), OR set "
                        "`done=true` ONLY if you are genuinely blocked and cannot form a valid edit. "
                        "Do NOT spend this final turn on read-only tools.]"
                    )
                else:
                    reminder = (
                        f"\n\n[BUDGET NOTICE: FINAL TURN {local_turn + 1}/{max_turns} for {role}. "
                        "You MUST set done=true NOW and emit your final structured output (finding / patch_summary / verdict).]"
                    )
            elif role == "patcher" and not patcher_has_edit and len(working_turns) >= 3:
                reminder = (
                    f"\n\n[EDIT NUDGE — Turn {local_turn + 1}/{max_turns} ({rem} turns left): "
                    f"You already executed {len(working_turns)} actions with 0 edits. Use the verified code anchors "
                    "above and call `apply_file_edit` now instead of re-reading files.]"
                )
            elif rem <= 2:
                action_hint = (
                    "apply your edit with apply_file_edit soon"
                    if role == "patcher"
                    else ("emit your FindingPacket soon" if role == "explorer" else "run_pytest and emit your verdict soon")
                )
                reminder = f"\n\n[Turn {local_turn + 1}/{max_turns} ({rem} turns left for {role}; {action_hint}.)]"
            else:
                reminder = ""
            if reminder and messages[-1]["role"] == "user":
                messages[-1] = {"role": "user", "content": messages[-1]["content"] + reminder}

        # 4. Enforce hard character budget: drop older turns first, then truncate oversized blocks
        compiled_chars = sum(len(m["content"]) for m in messages)
        while compiled_chars > policy.max_context_chars and len(messages) > 4:
            messages.pop(2)
            messages.pop(2)
            compiled_chars = sum(len(m["content"]) for m in messages)

        if compiled_chars > policy.max_context_chars:
            # Truncate longest non-system message(s) so final compiled_chars NEVER breaches cap
            overflow = compiled_chars - policy.max_context_chars
            for idx in range(len(messages) - 1, 0, -1):
                if overflow <= 0:
                    break
                msg_len = len(messages[idx]["content"])
                min_keep = 128
                reducible = max(0, msg_len - min_keep)
                cut = min(reducible, overflow)
                if cut > 0:
                    messages[idx]["content"] = _truncate_middle(
                        messages[idx]["content"], msg_len - cut
                    )
                    overflow -= cut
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
