from __future__ import annotations

import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from causalevo.attribution.dependency_graph import (
    HIGH_EVIDENCE_LEVELS,
    ExecutionDependencyGraph,
    GraphNode,
)
from causalevo.attribution.interventions import build_objective_failure_summary
from causalevo.core.schemas import ActionFamily, Checkpoint, StructuralBucket
from causalevo.evaluation.action_cache import compute_checkpoint_state_hash
from causalevo.evaluation.verifier_gate import (
    extract_modified_files_from_diff,
    is_source_file,
    normalize_rel_path,
)
from causalevo.memory.store import SQLiteStore


ALL_ACTION_FAMILIES: tuple[ActionFamily, ...] = (
    "A0_clean_restart",
    "A1_write_local_repair",
    "A2_failure_aware_restart",
)

# Fixed heterogeneous second-action priority map shared identically by R6_cascade@2 and R7_evolved@2
SECOND_ACTION_PRIORITY: dict[ActionFamily, tuple[ActionFamily, ...]] = {
    "A0_clean_restart": ("A1_write_local_repair", "A2_failure_aware_restart"),
    "A1_write_local_repair": ("A0_clean_restart", "A2_failure_aware_restart"),
    "A2_failure_aware_restart": ("A1_write_local_repair", "A0_clean_restart"),
}


@dataclass(frozen=True)
class AnchorSelection:
    step_id: str
    step_idx: int
    checkpoint_id: str
    role: str
    written_source_files: tuple[str, ...]
    linked_high_evidence: bool
    rationale: str


@dataclass(frozen=True)
class TraceDiagnosticState:
    """5-dim logged failure diagnostic state + structural bucket + A1 anchor.

    Per Codex v2 audit:
    - All 5 diagnostic fields are preserved in logs for error analysis and future scaling.
    - The v2 policy learner uses the clean 2-bucket structural state `bucket`
      (`repairable` iff a surviving, restorable source write anchor exists and differs from s0).
    """

    run_id: str
    task_id: str
    repo: str
    bucket: StructuralBucket
    has_effective_write: bool
    multi_write_edits: bool
    repeated_read_loop: float
    has_high_ev_write_path: bool
    failure_cause: str
    surviving_source_files: tuple[str, ...]
    repeated_inspected_files: tuple[str, ...]
    last_public_error_summary: str
    s0_checkpoint_id: str
    a1_anchor: AnchorSelection | None
    legal_actions: tuple[ActionFamily, ...]
    objective_a2_summary: str

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "task_id": self.task_id,
            "repo": self.repo,
            "bucket": self.bucket,
            "has_effective_write": int(self.has_effective_write),
            "multi_write_edits": int(self.multi_write_edits),
            "repeated_read_loop": round(self.repeated_read_loop, 4),
            "has_high_ev_write_path": int(self.has_high_ev_write_path),
            "failure_cause": self.failure_cause,
            "surviving_source_files": list(self.surviving_source_files),
            "repeated_inspected_files": list(self.repeated_inspected_files),
            "s0_checkpoint_id": self.s0_checkpoint_id,
            "a1_anchor_step_idx": self.a1_anchor.step_idx if self.a1_anchor else None,
            "a1_anchor_checkpoint_id": self.a1_anchor.checkpoint_id if self.a1_anchor else None,
            "a1_linked_high_ev": self.a1_anchor.linked_high_evidence if self.a1_anchor else False,
            "legal_actions": list(self.legal_actions),
        }


def reference_action(bucket: StructuralBucket) -> ActionFamily:
    """R6 structural prior router: zero-write -> A0 clean restart; repairable -> A1 write-local repair."""
    return "A1_write_local_repair" if bucket == "repairable" else "A0_clean_restart"


def _has_high_evidence_path_to_failure(graph: ExecutionDependencyGraph, src_step_id: str) -> bool:
    """Return True iff there is a directed path of HIGH_EVIDENCE_LEVELS edges from src to a failure anchor."""
    anchors = set(graph.terminal_anchors)
    if not anchors:
        return False
    if src_step_id in anchors:
        return True

    adj: dict[str, list[str]] = {}
    for e in graph.edges:
        if e.evidence_level in HIGH_EVIDENCE_LEVELS:
            adj.setdefault(e.src_step_id, []).append(e.dst_step_id)

    visited: set[str] = {src_step_id}
    stack: list[str] = [src_step_id]
    while stack:
        cur = stack.pop()
        for nxt in adj.get(cur, []):
            if nxt in anchors:
                return True
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return False


def _git_final_diff_files(repo_dir: Path | None) -> set[str] | None:
    """Return normalized surviving modified files in repo_dir via git diff, or None if unavailable."""
    if repo_dir is None or not repo_dir.exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "diff", "--name-only", "HEAD"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0:
            files = {
                normalize_rel_path(line.strip())
                for line in proc.stdout.splitlines()
                if line.strip()
            }
            return files
    except Exception:
        pass
    return None


def _extract_surviving_diff_files(
    store: SQLiteStore,
    run_id: str,
    repo_dir: Path | None = None,
    final_patch_diff: str | None = None,
) -> set[str]:
    """Determine which files actually survive in the final failed workspace diff."""
    if final_patch_diff is not None:
        return {normalize_rel_path(f) for f in extract_modified_files_from_diff(final_patch_diff)}

    git_files = _git_final_diff_files(repo_dir)
    if git_files is not None:
        return git_files

    # Fallback to persisted PatchProposal / step handoff diff if workspace was already cleaned up
    steps = store.list_steps(run_id)
    for st in reversed(steps):
        if st.handoff_out and isinstance(st.handoff_out, dict):
            pdiff = str(st.handoff_out.get("patch_diff", "") or "")
            if pdiff.strip():
                return {normalize_rel_path(f) for f in extract_modified_files_from_diff(pdiff)}
            mfiles = st.handoff_out.get("modified_files")
            if isinstance(mfiles, list) and mfiles:
                return {normalize_rel_path(str(f)) for f in mfiles if str(f).strip()}

    # Last fallback: succeeded apply_file_edit audits on this run
    audits = store.list_mcp_audits(run_id)
    return {
        normalize_rel_path(str(a.arguments.get("path", "")))
        for a in audits
        if a.tool_name == "apply_file_edit" and a.succeeded and a.arguments.get("path")
    }


def _classify_failure_cause(store: SQLiteStore, run_id: str, has_effective_write: bool) -> tuple[str, str]:
    run_rec = store.get_run(run_id)
    steps = store.list_steps(run_id)
    audits = store.list_mcp_audits(run_id)

    last_err = ""
    for a in reversed(audits):
        if a.tool_name == "run_pytest" and not a.succeeded:
            last_err = a.error or "pytest exited non-zero"
            break
    if not last_err:
        for st in reversed(steps):
            if st.action_type == "verifier_finish" and isinstance(st.action_payload, dict):
                diag = str(st.action_payload.get("failure_diagnosis", "") or "")
                if diag:
                    last_err = diag
                    break
            if st.observation_summary and ("FAIL" in st.observation_summary or "Error" in st.observation_summary):
                last_err = st.observation_summary
                break

    if run_rec is not None:
        if run_rec.status == "budget_exhausted":
            return "budget_exhausted", last_err
        if run_rec.status == "error":
            return "runtime_error", last_err

    if not has_effective_write:
        return "no_patch_emitted", last_err

    if any(a.tool_name == "run_pytest" and not a.succeeded for a in audits):
        return "test_failure", last_err

    if any(st.action_type == "verifier_finish" for st in steps):
        return "verifier_reject_or_hidden_fail", last_err

    return "unsolved_failure", last_err


def diagnose_failed_trace(
    *,
    store: SQLiteStore,
    graph: ExecutionDependencyGraph,
    s0_checkpoint_id: str,
    repo_dir: Path | None = None,
    final_patch_diff: str | None = None,
) -> TraceDiagnosticState:
    """Compute v2 5-dim diagnostic state + strict Codex A1 anchor contract.

    A1 Anchor Contract:
      W_valid = { w : source(w) AND survives(w) AND restorable(w) AND state(pre(w)) != state(s0) }
      linked  = [ w for w in W_valid if graph.has_high_evidence_path(w, failure_anchors) ]
      anchor  = max(linked or W_valid, key=lambda w: w.step_idx)

    NEVER falls back to a verifier node when no valid source write exists!
    """
    run_rec = store.get_run(graph.run_id)
    task_id = run_rec.task_id if run_rec else ""
    repo = run_rec.repo if run_rec else ""

    s0_ckpt = store.get_checkpoint(s0_checkpoint_id)
    if s0_ckpt is None:
        raise KeyError(f"s0 checkpoint not found: {s0_checkpoint_id}")
    s0_state_hash = compute_checkpoint_state_hash(s0_ckpt)

    surviving_all = _extract_surviving_diff_files(
        store, graph.run_id, repo_dir=repo_dir, final_patch_diff=final_patch_diff
    )
    surviving_sources = sorted(f for f in surviving_all if is_source_file(f))
    surviving_source_set = set(surviving_sources)

    # Identify all surviving, restorable source write nodes
    valid_writes: list[tuple[GraphNode, Checkpoint, tuple[str, ...], bool]] = []
    total_source_write_steps = 0
    for node in graph.intervenable_nodes():
        node_src_writes = sorted(
            normalize_rel_path(f) for f in node.written_files if is_source_file(f)
        )
        if not node_src_writes:
            continue
        total_source_write_steps += 1
        surviving_here = tuple(f for f in node_src_writes if f in surviving_source_set)
        if not surviving_here:
            continue
        if not node.checkpoint_id:
            continue
        ckpt = store.get_checkpoint(node.checkpoint_id)
        if ckpt is None or not ckpt.fsm_state or "stage" not in ckpt.fsm_state:
            continue
        # Merge equivalent states: if reverting to pre_checkpoint equals s0, it's A0, not A1!
        if compute_checkpoint_state_hash(ckpt) == s0_state_hash:
            continue
        linked = _has_high_evidence_path_to_failure(graph, node.step_id)
        valid_writes.append((node, ckpt, surviving_here, linked))

    # Evidence-first, recency-second selection (Codex v2 contract)
    linked_writes = [item for item in valid_writes if item[3]]
    has_high_ev_write_path = bool(linked_writes)
    a1_anchor: AnchorSelection | None = None
    if valid_writes:
        pool = linked_writes if linked_writes else valid_writes
        chosen_node, chosen_ckpt, chosen_files, is_linked = max(
            pool, key=lambda item: item[0].step_idx
        )
        a1_anchor = AnchorSelection(
            step_id=chosen_node.step_id,
            step_idx=chosen_node.step_idx,
            checkpoint_id=chosen_ckpt.checkpoint_id,
            role=chosen_node.role,
            written_source_files=chosen_files,
            linked_high_evidence=is_linked,
            rationale=(
                "edg_high_evidence_surviving_source_write"
                if is_linked
                else "latest_surviving_source_write"
            ),
        )

    # Compute repeated read/search loop diagnostic
    read_counts: Counter[str] = Counter()
    total_reads = 0
    for audit in store.list_mcp_audits(graph.run_id):
        if audit.tool_name in {"read_file_slice", "ast_outline", "search_text"} and audit.succeeded:
            target = normalize_rel_path(
                str(audit.arguments.get("path") or audit.arguments.get("query") or "")
            )
            if target:
                read_counts[target] += 1
                total_reads += 1
    repeated_hits = sum(c - 1 for c in read_counts.values() if c > 1)
    repeated_loop_ratio = (repeated_hits / float(total_reads)) if total_reads > 0 else 0.0
    repeated_files = tuple(f for f, c in read_counts.most_common(6) if c > 1)

    has_effective_write = bool(surviving_sources)
    multi_write_edits = total_source_write_steps >= 2
    failure_cause, last_err = _classify_failure_cause(store, graph.run_id, has_effective_write)

    bucket: StructuralBucket = "repairable" if a1_anchor is not None else "restart_only"
    legal_actions: tuple[ActionFamily, ...] = (
        ("A0_clean_restart", "A1_write_local_repair", "A2_failure_aware_restart")
        if bucket == "repairable"
        else ("A0_clean_restart", "A2_failure_aware_restart")
    )

    obj_summary = build_objective_failure_summary(
        has_effective_write=has_effective_write,
        multi_write_edits=multi_write_edits,
        repeated_files=list(repeated_files),
        failure_cause=failure_cause,
        last_public_error_summary=last_err,
    )

    return TraceDiagnosticState(
        run_id=graph.run_id,
        task_id=task_id,
        repo=repo,
        bucket=bucket,
        has_effective_write=has_effective_write,
        multi_write_edits=multi_write_edits,
        repeated_read_loop=round(repeated_loop_ratio, 4),
        has_high_ev_write_path=has_high_ev_write_path,
        failure_cause=failure_cause,
        surviving_source_files=tuple(surviving_sources),
        repeated_inspected_files=repeated_files,
        last_public_error_summary=last_err[:240],
        s0_checkpoint_id=s0_checkpoint_id,
        a1_anchor=a1_anchor,
        legal_actions=legal_actions,
        objective_a2_summary=obj_summary,
    )


def select_second_cascade_action(
    first_action: ActionFamily,
    *,
    legal_actions: tuple[ActionFamily, ...],
    remaining_usd: float,
    remaining_tokens: int,
    min_action_usd: float = 0.002,
    min_action_tokens: int = 8_000,
    reserve_usd: float = 0.0,
    reserve_tokens: int = 0,
) -> ActionFamily | None:
    """Shared fixed heterogeneous second-action selector (Codex v2 contract).

    Used identically by `R6_cascade@2` and `R7_evolved@2` so their difference cleanly isolates
    first-action self-evolution under identical cascade mechanics.
    """
    if remaining_usd < min_action_usd + reserve_usd:
        return None
    if remaining_tokens < min_action_tokens + reserve_tokens:
        return None

    legal_set = set(legal_actions)
    for cand in SECOND_ACTION_PRIORITY.get(first_action, ()):
        if cand != first_action and cand in legal_set:
            return cand
    return None
