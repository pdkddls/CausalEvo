from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

from causalevo.memory.store import SQLiteStore
from causalevo.v3.skill_dsl import EventName, IssueContractKind


PairType = Literal["same_checkpoint", "repro_strategy_contrast", "cross_task_contrast"]
EvidenceTier = Literal["tier1_counterfactual_pair", "tier2_strategy_delta", "tier3_cross_task"]
ContrastTag = Literal[
    "SOLVE_WIN",
    "SOLVE_HARM",
    "DIFF_HARM_NEGATIVE_TRANSFER",
    "SOLVED_EFFICIENCY_GAIN",
    "REPRO_FLIP_ONLY",
    "NO_FIRE_PRECISION",
    "REPRO_NEW_CATCH",
    "REPRO_OVERSPEC_HARM",
    "CROSS_TASK_CONTRAST",
    "TIE",
]

_FORBIDDEN_LEAKAGE_TOKENS = (
    "gold_patch",
    "test_patch",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
    "gold_signature",
)

_EXCEPTION_RE = re.compile(
    r"\b(traceback|exception|error|raise[sd]?|crash(?:es|ed|ing)?|uncaught|unhandled|systemexit|exit\s+code|typeerror|valueerror|attributeerror|keyerror|indexerror|runtimeerror)\b",
    re.IGNORECASE,
)
_BOUNDARY_RE = re.compile(
    r"\b(empty|none|null|zero|negative|duplicate[sd]?|order(?:ing|ed)?|nested|trailing|leading|unicode|escape|corner|edge\s+case|multiple|empty\s+string|boundary|whitespace)\b",
    re.IGNORECASE,
)
_VALUE_RE = re.compile(
    r"\b(return[sd]?|should\s+be|expected|output|render|format|produce[sd]?|result|evaluat(?:e|es)|==)\b",
    re.IGNORECASE,
)


def extract_issue_features(
    issue_prompt: str,
    neighbor_tests: Iterable[str] | None = None,
) -> tuple[bool, bool, IssueContractKind]:
    """Deterministically extract observable issue-level features at zero LLM cost.

    Returns:
        (has_issue_example, has_neighbor_test, issue_contract)
    """
    text = issue_prompt or ""
    has_example = bool(
        "```" in text
        or ">>>" in text
        or "Traceback (most recent call last)" in text
        or re.search(r"\bassert\s+\S+", text)
        or re.search(r"[A-Za-z_]\w*\([^)\n]{0,80}\)\s*(?:==|->|=>)", text)
    )
    has_neighbor = bool(list(neighbor_tests or []))

    exc_hits = len(_EXCEPTION_RE.findall(text))
    bnd_hits = len(_BOUNDARY_RE.findall(text))
    val_hits = len(_VALUE_RE.findall(text))

    if exc_hits >= 2 and exc_hits >= bnd_hits:
        contract: IssueContractKind = "exception"
    elif bnd_hits >= 2 and bnd_hits >= val_hits:
        contract = "boundary"
    elif val_hits >= 1:
        contract = "value"
    elif exc_hits >= 1:
        contract = "exception"
    elif bnd_hits >= 1:
        contract = "boundary"
    else:
        contract = "unknown"

    return has_example, has_neighbor, contract


@dataclass(frozen=True)
class ContrastiveTraceCard:
    """Compact counterfactual evidence card fed to the Skill Proposer (strictly leak-free)."""

    card_id: str
    pair_type: PairType
    evidence_tier: EvidenceTier
    task_id: str
    repo: str
    decision_event: EventName
    observable_state: dict[str, Any]
    control: dict[str, Any]
    intervention: dict[str, Any]
    cost_delta_usd: float
    token_delta: int
    contrast_tag: ContrastTag
    mechanism_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _classify_paired_contrast(static: dict[str, Any], skill: dict[str, Any]) -> tuple[ContrastTag, str]:
    fired = skill.get("fired_skill_id")
    s_hid = bool(static.get("hidden_passed", False))
    k_hid = bool(skill.get("hidden_passed", False))
    s_diff = bool(static.get("diff_nonempty", False))
    k_diff = bool(skill.get("diff_nonempty", False))
    s_repro = static.get("repro_passed")
    k_repro = skill.get("repro_passed")
    s_cost = float(static.get("cost_usd", 0.0) or 0.0)
    k_cost = float(skill.get("cost_usd", 0.0) or 0.0)
    s_tok = int(static.get("tokens", 0) or 0)
    k_tok = int(skill.get("tokens", 0) or 0)
    s_files = len(static.get("modified_files") or [])
    k_files = len(skill.get("modified_files") or [])

    if not fired:
        return (
            "NO_FIRE_PRECISION",
            "Skill condition did not fire (preserved default incremental path with matching outcome).",
        )
    if (not s_hid) and k_hid:
        return (
            "SOLVE_WIN",
            f"Intervention flipped task outcome Unresolved -> Resolved (cost ${s_cost:.4f} -> ${k_cost:.4f}).",
        )
    if s_hid and (not k_hid):
        return (
            "SOLVE_HARM",
            f"NEGATIVE TRANSFER: intervention regressed solved task Resolved -> Unresolved (actions={skill.get('actions_executed')}).",
        )
    if s_diff and (not k_diff):
        return (
            "DIFF_HARM_NEGATIVE_TRANSFER",
            f"NEGATIVE TRANSFER: intervention caused diff_nonempty True -> False (modified_files {s_files} -> 0); "
            "lower cost is a false saving from aborting edits and MUST be guarded against.",
        )
    if s_hid and k_hid and s_cost > 0 and (k_cost / s_cost) <= 0.85:
        pct = (1.0 - k_cost / s_cost) * 100.0
        tok_pct = ((1.0 - k_tok / s_tok) * 100.0) if s_tok > 0 else 0.0
        return (
            "SOLVED_EFFICIENCY_GAIN",
            f"Both arms resolved; intervention reduced cost by {pct:.1f}% (${s_cost:.4f} -> ${k_cost:.4f}), "
            f"tokens by {tok_pct:.1f}% ({s_tok} -> {k_tok}), modified_files {s_files} -> {k_files}.",
        )
    if s_repro is False and k_repro is True:
        return (
            "REPRO_FLIP_ONLY",
            f"Proxy signal improved (frozen repro False -> True with reexplored_turns={skill.get('reexplored_turns', 0)}), "
            "but hidden test remained unresolved.",
        )
    return (
        "TIE",
        f"Both arms matched outcome (resolved={k_hid}, diff={k_diff}, cost ${s_cost:.4f} -> ${k_cost:.4f}).",
    )


def mine_cards_from_paired_outcomes(
    paired_records: Iterable[dict[str, Any]],
    *,
    decision_event: EventName,
    observable_states_by_task: dict[str, dict[str, Any]] | None = None,
    allowed_task_ids: set[str] | None = None,
    exclude_task_ids: set[str] | None = None,
) -> list[ContrastiveTraceCard]:
    """Mine Tier-1 same-checkpoint contrastive cards from paired Static vs Skill outcomes."""
    cards: list[ContrastiveTraceCard] = []
    obs_map = observable_states_by_task or {}

    for idx, rec in enumerate(paired_records):
        tid = str(rec.get("task_id", ""))
        if not tid:
            continue
        if allowed_task_ids is not None and tid not in allowed_task_ids:
            continue
        if exclude_task_ids is not None and tid in exclude_task_ids:
            continue

        static = dict(rec.get("static") or {})
        skill = dict(rec.get("skill") or {})
        repo = str(rec.get("repo") or tid.split("__")[0].replace("-", "/"))

        s_cost = float(static.get("cost_usd", 0.0) or 0.0)
        k_cost = float(skill.get("cost_usd", 0.0) or 0.0)
        s_tok = int(static.get("tokens", 0) or 0)
        k_tok = int(skill.get("tokens", 0) or 0)
        tag, note = _classify_paired_contrast(static, skill)

        # Build strictly deployment-observable state (NO hidden/gold fields!)
        default_obs: dict[str, Any] = {
            "event": decision_event,
            "attempt": 2 if decision_event == "REPAIR_READY" else 1,
            "repro_status": "PATCH_FAIL" if decision_event == "REPAIR_READY" else "NOT_RUN",
            "failure_signature_unchanged": bool(skill.get("fired_skill_id")) if decision_event == "REPAIR_READY" else False,
            "turns_left": 6,
            "anchor_count": 2,
        }
        obs_state = dict(default_obs)
        if tid in obs_map:
            obs_state.update(obs_map[tid])
        elif isinstance(rec.get("observable_state"), dict):
            obs_state.update(rec["observable_state"])

        cards.append(
            ContrastiveTraceCard(
                card_id=f"pair_{decision_event.lower()}_{idx}_{tid}",
                pair_type="same_checkpoint",
                evidence_tier="tier1_counterfactual_pair",
                task_id=tid,
                repo=repo,
                decision_event=decision_event,
                observable_state=obs_state,
                control={
                    "arm": static.get("arm", "V3_Static"),
                    "actions": list(static.get("actions_executed") or []),
                    "repair_origin": static.get("repair_origin", "current_patch"),
                    "reexplored_turns": int(static.get("reexplored_turns", 0) or 0),
                    "diff_nonempty": bool(static.get("diff_nonempty", False)),
                    "repro_passed": static.get("repro_passed"),
                    "resolved": bool(static.get("hidden_passed", False)),
                    "cost_usd": round(s_cost, 6),
                    "tokens": s_tok,
                    "modified_files_count": len(static.get("modified_files") or []),
                },
                intervention={
                    "arm": skill.get("arm", "V3_Skill"),
                    "skill_id": skill.get("fired_skill_id"),
                    "actions": list(skill.get("actions_executed") or []),
                    "repair_origin": skill.get("repair_origin", "current_patch"),
                    "reexplored_turns": int(skill.get("reexplored_turns", 0) or 0),
                    "diff_nonempty": bool(skill.get("diff_nonempty", False)),
                    "repro_passed": skill.get("repro_passed"),
                    "resolved": bool(skill.get("hidden_passed", False)),
                    "cost_usd": round(k_cost, 6),
                    "tokens": k_tok,
                    "modified_files_count": len(skill.get("modified_files") or []),
                },
                cost_delta_usd=round(k_cost - s_cost, 6),
                token_delta=k_tok - s_tok,
                contrast_tag=tag,
                mechanism_note=note,
            )
        )
    return cards


def mine_cards_from_repro_audits(
    base_audits: Iterable[dict[str, Any]],
    alt_audits: Iterable[dict[str, Any]],
    *,
    alt_strategy: str = "boundary_case",
    base_strategy: str = "issue_example",
    issue_features_by_task: dict[str, tuple[bool, bool, IssueContractKind]] | None = None,
    allowed_task_ids: set[str] | None = None,
    exclude_task_ids: set[str] | None = None,
) -> list[ContrastiveTraceCard]:
    """Mine Tier-2 repro strategy delta cards (e.g., issue_example vs boundary_case).

    Strictly strips Gold Patch signatures and exposes ONLY aggregate validity/catch outcome +
    deterministic observable issue features.
    """
    base_by_tid = {str(r.get("task_id", "")): r for r in base_audits if r.get("task_id")}
    feat_map = issue_features_by_task or {}
    cards: list[ContrastiveTraceCard] = []

    for idx, alt in enumerate(alt_audits):
        tid = str(alt.get("task_id", ""))
        if not tid or tid not in base_by_tid:
            continue
        if allowed_task_ids is not None and tid not in allowed_task_ids:
            continue
        if exclude_task_ids is not None and tid in exclude_task_ids:
            continue

        base = base_by_tid[tid]
        b_cat = str(base.get("category", ""))
        a_cat = str(alt.get("category", ""))
        if b_cat == a_cat:
            continue

        b_cost = float(base.get("cost_usd", 0.0) or 0.0)
        a_cost = float(alt.get("cost_usd", 0.0) or 0.0)
        b_tok = int(base.get("tokens", 0) or 0)
        a_tok = int(alt.get("tokens", 0) or 0)

        if a_cat == "VALIDATED_CATCH" and b_cat != "VALIDATED_CATCH":
            tag: ContrastTag = "REPRO_NEW_CATCH"
            note = f"Strategy `{alt_strategy}` upgraded repro from `{b_cat}` to `VALIDATED_CATCH`."
        elif a_cat in {"OVERSPEC_OR_WRONG_SPEC", "BASE_INVALID"} and b_cat in {"MISSED_BAD_PATCH", "VALIDATED_CATCH"}:
            tag = "REPRO_OVERSPEC_HARM"
            note = (
                f"NEGATIVE TRANSFER: strategy `{alt_strategy}` degraded `{b_cat}` -> `{a_cat}` "
                "(over-specified or failed Base calibration; MUST restrict to matching issue_contract!)."
            )
        else:
            tag = "TIE"
            note = f"Strategy `{alt_strategy}` shifted category `{b_cat}` -> `{a_cat}`."

        has_ex, has_nb, icontract = feat_map.get(tid, (True, False, "unknown"))
        obs_state = {
            "event": "PATCH_PROPOSED",
            "attempt": 1,
            "has_issue_example": has_ex,
            "has_neighbor_test": has_nb,
            "issue_contract": icontract,
        }

        cards.append(
            ContrastiveTraceCard(
                card_id=f"repro_delta_{idx}_{tid}",
                pair_type="repro_strategy_contrast",
                evidence_tier="tier2_strategy_delta",
                task_id=tid,
                repo=str(alt.get("repo") or base.get("repo") or ""),
                decision_event="PATCH_PROPOSED",
                observable_state=obs_state,
                control={
                    "strategy": base_strategy,
                    "base_valid": bool(base.get("base_valid", False)),
                    "outcome_class": b_cat,
                    "cost_usd": round(b_cost, 6),
                    "tokens": b_tok,
                },
                intervention={
                    "strategy": alt_strategy,
                    "base_valid": bool(alt.get("base_valid", False)),
                    "outcome_class": a_cat,
                    "cost_usd": round(a_cost, 6),
                    "tokens": a_tok,
                },
                cost_delta_usd=round(a_cost - b_cost, 6),
                token_delta=a_tok - b_tok,
                contrast_tag=tag,
                mechanism_note=note,
            )
        )
    return cards


def mine_cards_from_phase1_reports(
    *,
    phase1a_report_path: Path | None = None,
    phase1b_report_path: Path | None = None,
    issue_features_by_task: dict[str, tuple[bool, bool, IssueContractKind]] | None = None,
    observable_states_by_task: dict[str, dict[str, Any]] | None = None,
    allowed_task_ids: set[str] | None = None,
    exclude_task_ids: set[str] | None = None,
) -> list[ContrastiveTraceCard]:
    """Convenience loader mining all Train contrastive cards from Phase 1A + Phase 1B JSON reports."""
    cards: list[ContrastiveTraceCard] = []
    p1a_data: dict[str, Any] = {}
    p1b_data: dict[str, Any] = {}
    if phase1a_report_path and phase1a_report_path.exists():
        p1a_data = json.loads(phase1a_report_path.read_text(encoding="utf-8"))
    if phase1b_report_path and phase1b_report_path.exists():
        p1b_data = json.loads(phase1b_report_path.read_text(encoding="utf-8"))

    if p1b_data:
        cards.extend(
            mine_cards_from_paired_outcomes(
                p1b_data.get("paired_l2_outcomes") or [],
                decision_event="REPAIR_READY",
                observable_states_by_task=observable_states_by_task,
                allowed_task_ids=allowed_task_ids,
                exclude_task_ids=exclude_task_ids,
            )
        )
        cards.extend(
            mine_cards_from_paired_outcomes(
                p1b_data.get("paired_l1_outcomes") or [],
                decision_event="HANDOFF_READY",
                observable_states_by_task=observable_states_by_task,
                allowed_task_ids=allowed_task_ids,
                exclude_task_ids=exclude_task_ids,
            )
        )
    if p1a_data and p1b_data:
        base_rows = p1a_data.get("results") or p1a_data.get("audits") or []
        alt_rows = p1b_data.get("boundary_results") or []
        if base_rows and alt_rows:
            cards.extend(
                mine_cards_from_repro_audits(
                    base_rows,
                    alt_rows,
                    alt_strategy="boundary_case",
                    base_strategy="issue_example",
                    issue_features_by_task=issue_features_by_task,
                    allowed_task_ids=allowed_task_ids,
                    exclude_task_ids=exclude_task_ids,
                )
            )
    return cards


def mine_cards_from_store_cross_task(
    store: SQLiteStore,
    *,
    allowed_task_ids: set[str] | None = None,
    exclude_task_ids: set[str] | None = None,
    max_cards: int = 3,
) -> list[ContrastiveTraceCard]:
    """Mine Tier-3 cross-task contrast cards (same-repo solved vs failed main runs)."""
    runs = [
        r
        for r in store.list_runs()
        if r.branch_id == "main"
        and (allowed_task_ids is None or r.task_id in allowed_task_ids)
        and (exclude_task_ids is None or r.task_id not in exclude_task_ids)
    ]
    by_repo: dict[str, dict[str, list[Any]]] = {}
    for r in runs:
        bucket = by_repo.setdefault(r.repo, {"ok": [], "fail": []})
        bucket["ok" if r.resolved else "fail"].append(r)

    cards: list[ContrastiveTraceCard] = []
    for repo, bucket in sorted(by_repo.items()):
        if not bucket["ok"] or not bucket["fail"]:
            continue
        for ok_r, fail_r in zip(bucket["ok"], bucket["fail"]):
            if len(cards) >= max_cards:
                return cards
            ok_steps = store.list_steps(ok_r.run_id)
            fail_steps = store.list_steps(fail_r.run_id)
            ok_edits = sum(
                1 for s in ok_steps if s.role == "patcher" and s.action_payload.get("tool_name") == "apply_file_edit"
            )
            fail_edits = sum(
                1
                for s in fail_steps
                if s.role == "patcher" and s.action_payload.get("tool_name") == "apply_file_edit"
            )
            ok_reads = sum(
                1
                for s in ok_steps
                if s.role == "patcher"
                and s.action_payload.get("tool_name") in {"read_file_lines", "read_file_slice", "search_text"}
            )
            fail_reads = sum(
                1
                for s in fail_steps
                if s.role == "patcher"
                and s.action_payload.get("tool_name") in {"read_file_lines", "read_file_slice", "search_text"}
            )
            cards.append(
                ContrastiveTraceCard(
                    card_id=f"xtask_{repo.replace('/', '_')}_{fail_r.task_id}_vs_{ok_r.task_id}",
                    pair_type="cross_task_contrast",
                    evidence_tier="tier3_cross_task",
                    task_id=fail_r.task_id,
                    repo=repo,
                    decision_event="PATCH_PROGRESS",
                    observable_state={
                        "event": "PATCH_PROGRESS",
                        "attempt": 1,
                        "edit_count": fail_edits,
                        "turns_left": max(0, 8 - fail_reads),
                    },
                    control={
                        "task_id": fail_r.task_id,
                        "patcher_reads": fail_reads,
                        "patcher_edits": fail_edits,
                        "resolved": False,
                    },
                    intervention={
                        "task_id": ok_r.task_id,
                        "patcher_reads": ok_reads,
                        "patcher_edits": ok_edits,
                        "resolved": True,
                    },
                    cost_delta_usd=0.0,
                    token_delta=0,
                    contrast_tag="CROSS_TASK_CONTRAST",
                    mechanism_note=(
                        f"Same-repo contrast ({repo}): failed task had {fail_reads} reads / {fail_edits} edits vs "
                        f"solved peer with {ok_reads} reads / {ok_edits} edits."
                    ),
                )
            )
    return cards


_TAG_PRIORITY: dict[str, int] = {
    "SOLVE_WIN": 100,
    "SOLVE_HARM": 95,
    "DIFF_HARM_NEGATIVE_TRANSFER": 90,
    "SOLVED_EFFICIENCY_GAIN": 85,
    "REPRO_NEW_CATCH": 80,
    "REPRO_OVERSPEC_HARM": 75,
    "REPRO_FLIP_ONLY": 60,
    "NO_FIRE_PRECISION": 50,
    "CROSS_TASK_CONTRAST": 30,
    "TIE": 10,
}


def select_balanced_cards_for_proposer(
    cards: Iterable[ContrastiveTraceCard],
    *,
    max_cards: int = 6,
) -> list[ContrastiveTraceCard]:
    """Select up to `max_cards` highest-signal cards preserving BOTH positive and negative-transfer evidence."""
    ranked = sorted(
        cards,
        key=lambda c: (_TAG_PRIORITY.get(c.contrast_tag, 0), c.evidence_tier == "tier1_counterfactual_pair", c.card_id),
        reverse=True,
    )
    return ranked[: max(1, int(max_cards))]


def render_cards_json_for_proposer(cards: Iterable[ContrastiveTraceCard]) -> str:
    """Serialize selected Trace Cards to compact JSON while enforcing strict anti-leakage checks."""
    payload = [c.to_dict() for c in cards]
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    lowered = text.lower()
    for bad in _FORBIDDEN_LEAKAGE_TOKENS:
        if bad.lower() in lowered:
            raise ValueError(f"Anti-leakage violation: forbidden token {bad!r} detected in proposer trace cards!")
    return text
