from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from causalevo.core.schemas import FindingPacket
from causalevo.evaluation.verifier_gate import is_source_file, normalize_rel_path
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.context_manager import WorkingTurn


@dataclass(frozen=True)
class CodeAnchor:
    path: str
    start_line: int
    end_line: int
    symbol: str
    content_sha256: str
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "symbol": self.symbol,
            "content_sha256": self.content_sha256,
            "snippet": self.snippet,
        }


def _read_numbered_slice(repo_dir: Path, rel_path: str, start_line: int, end_line: int, max_lines: int = 80) -> tuple[int, int, str, str] | None:
    norm = normalize_rel_path(rel_path)
    full = (repo_dir / norm).resolve()
    try:
        full.relative_to(repo_dir.resolve())
    except ValueError:
        return None
    if not full.exists() or not full.is_file():
        return None
    try:
        raw_bytes = full.read_bytes()
    except OSError:
        return None
    sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
    lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
    if not lines:
        return None
    s = max(1, int(start_line))
    e = min(len(lines), max(s, int(end_line)))
    if (e - s + 1) > max_lines:
        e = s + max_lines - 1
    numbered = "\n".join(f"{ln:4d} | {lines[ln - 1]}" for ln in range(s, e + 1))
    return s, e, sha, numbered


def attach_code_anchors_to_finding(
    finding: FindingPacket,
    explorer_turns: list[WorkingTurn],
    repo_dir: Path,
    *,
    max_anchors: int = 4,
    max_total_chars: int = 7200,
) -> FindingPacket:
    """Deterministically materialize up to `max_anchors` verified source code snippets (~1,800 tokens)
    from Explorer's evidence refs & read turns so Patcher does NOT waste turns re-reading identical files.
    """
    candidates: list[tuple[int, str, int, int, str]] = []
    suspected_set = {normalize_rel_path(p) for p in finding.suspected_files}

    # Priority 1: Explicit FindingPacket.evidence items
    for ev in finding.evidence:
        rel = normalize_rel_path(ev.path)
        if not rel or not is_source_file(rel):
            continue
        s = ev.start_line or 1
        e = ev.end_line or (s + 50)
        prio = 2 if rel in suspected_set else 1
        candidates.append((prio, rel, s, e, ev.symbol or ""))

    # Priority 2: Successful Explorer read_file_lines calls (most recent first)
    for turn in reversed(explorer_turns):
        if not turn.succeeded:
            continue
        if turn.tool_name in {"read_file_lines", "read_file_slice"}:
            rel = normalize_rel_path(str(turn.tool_args.get("path", "")))
            if not rel or not is_source_file(rel):
                continue
            s = int(turn.tool_args.get("start_line", 1) or 1)
            e = int(turn.tool_args.get("end_line", s + 60) or (s + 60))
            prio = 2 if rel in suspected_set else 0
            candidates.append((prio, rel, s, e, ""))

    # Priority 3: Suspected files with no explicit line range yet
    for raw_p in finding.suspected_files:
        rel = normalize_rel_path(raw_p)
        if rel and is_source_file(rel):
            candidates.append((1, rel, 1, 60, ""))

    candidates.sort(key=lambda item: item[0], reverse=True)

    anchors: list[dict[str, Any]] = []
    seen_ranges: list[tuple[str, int, int]] = []
    used_chars = 0

    for _, rel, s, e, sym in candidates:
        if len(anchors) >= max_anchors or used_chars >= max_total_chars:
            break
        # Skip heavily overlapping duplicate slices of the same file
        if any(p == rel and not (e < rs or s > re_) for p, rs, re_ in seen_ranges):
            continue
        sliced = _read_numbered_slice(repo_dir, rel, s, e)
        if sliced is None:
            continue
        rs, re_, sha, text = sliced
        remaining = max_total_chars - used_chars
        if len(text) > remaining:
            if remaining < 240:
                break
            text = text[: remaining - 20] + "\n...[TRUNCATED]"
        anchors.append(
            CodeAnchor(
                path=rel,
                start_line=rs,
                end_line=re_,
                symbol=sym,
                content_sha256=sha,
                snippet=text,
            ).to_dict()
        )
        seen_ranges.append((rel, rs, re_))
        used_chars += len(text)

    return finding.model_copy(update={"code_anchors": anchors})


def select_primary_anchor_deterministically(
    code_anchors: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Select one stable, policy-independent primary anchor BEFORE any skill runs.

    Both `has_exact_symbol` and `has_editable_span` MUST be computed from this SAME anchor
    to prevent cross-anchor boolean combination loopholes (Codex Round 2 Sec 6.2).
    """
    for a in code_anchors:
        if isinstance(a, dict) and a.get("path"):
            return a
    return None


def compute_primary_anchor_quality(
    code_anchors: list[dict[str, Any]],
    repo_dir: Path,
) -> tuple[bool, bool]:
    """Deterministically compute `(has_exact_symbol, has_editable_span)` on the single primary anchor.

    - Zero LLM calls.
    - `has_exact_symbol`: True iff primary anchor carries a non-empty symbol name that resolves
      deterministically in the file's Python AST (def / async def / class) on disk.
    - `has_editable_span`: True iff primary anchor points to an existing editable source file
      (not a protected test file) with valid `1 <= start_line <= end_line <= file_line_count`.
    """
    import ast
    from causalevo.mcp_proxy.server import is_protected_test_path

    anchor = select_primary_anchor_deterministically(code_anchors)
    if anchor is None:
        return False, False

    rel = normalize_rel_path(str(anchor.get("path", "")))
    if not rel:
        return False, False

    root = Path(repo_dir).resolve()
    full = (root / rel).resolve()
    try:
        full.relative_to(root)
    except ValueError:
        return False, False
    if not full.exists() or not full.is_file():
        return False, False

    try:
        src = full.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False, False

    lines = src.splitlines()
    line_count = len(lines)
    start_ln = anchor.get("start_line")
    end_ln = anchor.get("end_line")
    editable = is_source_file(rel) and (not is_protected_test_path(rel))
    has_editable_span = bool(
        editable
        and isinstance(start_ln, int)
        and isinstance(end_ln, int)
        and line_count > 0
        and (1 <= start_ln <= end_ln <= line_count)
    )

    sym = str(anchor.get("symbol") or "").strip()
    has_exact_symbol = False
    if sym:
        short_sym = sym.split(".")[-1]
        try:
            tree = ast.parse(src)
            defined = {
                getattr(node, "name", "")
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
            has_exact_symbol = (sym in defined) or (short_sym in defined)
        except SyntaxError:
            has_exact_symbol = False

    return has_exact_symbol, has_editable_span


def select_code_anchors(
    finding: FindingPacket,
    *,
    mode: str = "issue_match",
    top_k: int = 4,
    issue_prompt: str = "",
    failure_stderr: str = "",
    neighbor_tests: list[str] | None = None,
) -> FindingPacket:
    """Deterministically execute `select_evidence(mode, top_k)` over verified code anchors.

    Re-ranks and truncates `finding.code_anchors` without calling any LLM:
      - `issue_match`: prioritizes anchors whose path/symbol/snippet shares identifiers with `issue_prompt`
      - `failure_frame`: prioritizes anchors whose path/line/symbol appears in `failure_stderr`
      - `definition`: prioritizes anchors containing class/def declarations
      - `call_chain`: prioritizes anchors with call sites/imports referencing other suspected files
      - `test_neighbor`: prioritizes anchors matching test module names in `neighbor_tests`
    """
    anchors = list(finding.code_anchors)
    if not anchors:
        return finding
    k = max(1, min(4, int(top_k)))

    import re

    issue_tokens = {tok.lower() for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", issue_prompt or "")}
    stderr_lower = (failure_stderr or "").lower()
    test_stems = {Path(p).stem.replace("test_", "").lower() for p in (neighbor_tests or []) if p}
    suspected_stems = {Path(p).stem.lower() for p in finding.suspected_files if p}

    def _score(idx_anchor: tuple[int, dict[str, Any]]) -> tuple[float, int]:
        orig_idx, a = idx_anchor
        path_l = str(a.get("path", "")).lower()
        sym_l = str(a.get("symbol", "")).lower()
        snip = str(a.get("snippet", ""))
        snip_l = snip.lower()
        score = 0.0

        if mode == "failure_frame":
            if path_l and path_l in stderr_lower:
                score += 10.0
            elif Path(path_l).name and Path(path_l).name in stderr_lower:
                score += 6.0
            if sym_l and sym_l in stderr_lower:
                score += 4.0
        elif mode == "definition":
            score += 3.0 * len(re.findall(r"^\s*\d+\s*\|\s*(?:def|class)\s+", snip, flags=re.MULTILINE))
            if sym_l:
                score += 2.0
        elif mode == "call_chain":
            score += 2.0 * sum(1 for st in suspected_stems if st and st in snip_l)
            score += 0.5 * len(re.findall(r"\b[a-z_][a-z0-9_]*\(", snip_l))
        elif mode == "test_neighbor":
            if any(st and st in path_l for st in test_stems):
                score += 8.0
            if any(st and st in snip_l for st in test_stems):
                score += 3.0
        else:  # issue_match (default)
            anchor_tokens = {tok.lower() for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", f"{path_l} {sym_l} {snip}")}
            overlap = len(issue_tokens & anchor_tokens)
            score += float(overlap)
            if sym_l and sym_l in issue_tokens:
                score += 5.0

        # Preserve original Explorer priority as stable tiebreaker
        return (score, -orig_idx)

    ranked = [a for _, a in sorted(enumerate(anchors), key=_score, reverse=True)][:k]
    return finding.model_copy(update={"code_anchors": ranked})


def render_evidence_anchors_markdown(code_anchors: list[dict[str, Any]]) -> str:
    """Render deterministic verified code anchors for Patcher brief (prevents redundant reading)."""
    if not code_anchors:
        return ""
    blocks = [
        "## Verified Code Anchors (Pre-read by Explorer — Do NOT re-read these exact lines unless you need surrounding context)"
    ]
    for idx, a in enumerate(code_anchors, start=1):
        sym_tag = f" symbol={a['symbol']}" if a.get("symbol") else ""
        blocks.append(
            f"### Anchor {idx}: `{a['path']}` (lines {a['start_line']}-{a['end_line']}{sym_tag}, sha={a.get('content_sha256', '')})\n"
            f"```python\n{a['snippet']}\n```"
        )
    return "\n\n".join(blocks)


def reconstruct_explorer_evidence_from_store(
    store: SQLiteStore,
    run_id: str,
    base_repo_dir: Path,
    *,
    max_anchors: int = 4,
    max_total_chars: int = 7200,
) -> tuple[FindingPacket, list[str]]:
    """Reconstruct ONLY Explorer's read-only FindingPacket + code anchors on clean Base repo.

    Strict anti-leakage guarantee for Phase 1A:
    - Reads ONLY steps/audits where `role == 'explorer'` on Base repo.
    - NEVER reads Patcher edits, Verifier outputs, Bad Patch, Gold Patch, or `test_patch`.
    """
    steps = [s for s in store.list_steps(run_id) if s.role == "explorer"]
    audits = [a for a in store.list_mcp_audits(run_id) if a.role == "explorer" and a.succeeded]

    finding: FindingPacket | None = None
    for st in reversed(steps):
        if st.handoff_out and isinstance(st.handoff_out, dict) and "root_cause_hypothesis" in st.handoff_out:
            try:
                finding = FindingPacket.model_validate(st.handoff_out)
                break
            except Exception:
                pass
    if finding is None:
        suspected = sorted(
            {
                normalize_rel_path(str(a.arguments.get("path", "")))
                for a in audits
                if a.arguments.get("path") and is_source_file(str(a.arguments.get("path", "")))
            }
        )[:4]
        finding = FindingPacket(
            suspected_files=suspected,
            root_cause_hypothesis="Reconstructed from read-only Explorer inspection trace.",
        )

    pseudo_turns: list[WorkingTurn] = []
    neighbor_tests: list[str] = []
    for a in audits:
        p = normalize_rel_path(str(a.arguments.get("path", "")))
        if p and ("test" in p.lower()) and p.endswith(".py") and p not in neighbor_tests:
            neighbor_tests.append(p)
        if a.tool_name in {"read_file_lines", "read_file_slice"}:
            pseudo_turns.append(
                WorkingTurn(
                    step_idx=a.step_idx,
                    thought="",
                    tool_name=a.tool_name,
                    tool_args=dict(a.arguments),
                    raw_observation="",
                    compact_observation="",
                    succeeded=True,
                )
            )

    enriched = attach_code_anchors_to_finding(
        finding,
        pseudo_turns,
        base_repo_dir,
        max_anchors=max_anchors,
        max_total_chars=max_total_chars,
    )
    return enriched, neighbor_tests


def compute_repeated_read_ratio(
    patcher_turns: list[WorkingTurn],
    handed_off_anchors: list[dict[str, Any]] | None = None,
) -> float:
    """Compute exact repeated source-line read ratio per Codex v3 spec.

    Counts lines Patcher re-read that were ALREADY visible (either handed off in EvidencePacket
    anchors or already read by Patcher in an earlier turn).
    """
    seen_lines: set[tuple[str, int]] = set()
    for a in handed_off_anchors or []:
        p = normalize_rel_path(str(a.get("path", "")))
        s = int(a.get("start_line", 1) or 1)
        e = int(a.get("end_line", s) or s)
        if p:
            for ln in range(s, e + 1):
                seen_lines.add((p, ln))

    total_read = 0
    repeated = 0
    for t in patcher_turns:
        if not t.succeeded or t.tool_name not in {"read_file_lines", "read_file_slice"}:
            continue
        p = normalize_rel_path(str(t.tool_args.get("path", "")))
        if not p:
            continue
        s = int(t.tool_args.get("start_line", 1) or 1)
        e = int(t.tool_args.get("end_line", s + 40) or (s + 40))
        for ln in range(s, max(s, e) + 1):
            total_read += 1
            if (p, ln) in seen_lines:
                repeated += 1
            else:
                seen_lines.add((p, ln))

    return round(repeated / float(total_read), 4) if total_read > 0 else 0.0
