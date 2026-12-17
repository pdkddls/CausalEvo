from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal

from causalevo.v3.repro_builder import _call_llm_json
from causalevo.v3.skill_dsl import (
    EVENT_ALLOWED_OPS,
    LEVEL2_OPS,
    Observation,
    RegisteredSkill,
    SkillProgram,
    matches_skill,
    skill_level,
    validate_skill_g0,
)
from causalevo.v3.trace_cards import ContrastiveTraceCard, render_cards_json_for_proposer


@dataclass(frozen=True)
class CandidateSkillProposal:
    candidate_id: str
    generation: int
    parent_hash: str | None
    hypothesis: str
    program: SkillProgram
    program_hash: str
    level: Literal[1, 2]
    predicted_benefit: str
    predicted_harm: str
    falsifiable_prediction: str = ""
    mutation_rationale: str = ""
    matched_train_states: int = 0

    def to_registered_skill(self, *, evidence_summary: dict[str, Any] | None = None) -> RegisteredSkill:
        """Convert validated proposal into runtime RegisteredSkill.

        CRITICAL INVARIANT: ONLY `program` enters the Execution Plane.
        `hypothesis` / `predicted_benefit` / `predicted_harm` remain offline research metadata.
        """
        return RegisteredSkill(
            skill_id=self.candidate_id,
            program=self.program,
            level=self.level,
            program_hash=self.program_hash,
            parent_hash=self.parent_hash,
            hypothesis=self.hypothesis,
            evidence_summary=dict(evidence_summary or {}),
        )

    def to_lineage_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "generation": self.generation,
            "parent_hash": self.parent_hash,
            "level": self.level,
            "program_hash": self.program_hash,
            "hypothesis": self.hypothesis,
            "predicted_benefit": self.predicted_benefit,
            "predicted_harm": self.predicted_harm,
            "falsifiable_prediction": self.falsifiable_prediction,
            "mutation_rationale": self.mutation_rationale,
            "matched_train_states": self.matched_train_states,
            "program": self.program.model_dump(),
        }


@dataclass(frozen=True)
class RejectedCandidateRecord:
    generation: int
    parent_hash: str | None
    raw_candidate: dict[str, Any]
    stage: Literal["G0_SCHEMA_SEMANTIC", "G0_DUPLICATE", "G0_UNREACHABLE"]
    reasons: tuple[str, ...]
    program_hash: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "stage": self.stage,
            "reasons": list(self.reasons),
            "program_hash": self.program_hash,
            "trigger": (self.raw_candidate.get("program") or {}).get("trigger")
            if isinstance(self.raw_candidate, dict)
            else None,
        }


@dataclass
class ProposerBatchResult:
    generation: int
    accepted_g0: list[CandidateSkillProposal] = field(default_factory=list)
    rejected_g0: list[RejectedCandidateRecord] = field(default_factory=list)
    cost_usd: float = 0.0
    tokens: int = 0
    raw_candidate_count: int = 0


def build_dsl_reference_prompt() -> str:
    """Auto-generate concise authoritative DSL specification straight from `skill_dsl.py`."""
    compat_lines = [
        f"  - {ev}: {sorted(ops)}"
        for ev, ops in EVENT_ALLOWED_OPS.items()
    ]
    return "\n".join(
        [
            "## Strict Executable ECA Skill DSL (v1)",
            "Each `program` MUST match:",
            '  {"version": 1, "trigger": <Event>, "conditions": [<1..4 Conditions>], "actions": [<1..3 Actions>]}',
            "",
            "### 6 Observable Events & Allowed Actions:",
            *compat_lines,
            "",
            "### 20 Deployment-Observable Condition Fields (1-layer AND, ops: eq|ne|lt|le|gt|ge):",
            "  - bool (eq|ne ONLY): target_in_diff, failure_signature_unchanged, has_issue_example, has_neighbor_test, has_exact_symbol, has_editable_span",
            "  - int: attempt [1..2], turns_left [0..16], anchor_count [0..20], candidate_files [0..50], edit_count [0..50], diff_files [0..50], diff_lines [0..5000]",
            "  - float ratio [0.0..1.0]: repeated_read_ratio, changed_anchor_ratio, remaining_cost_ratio",
            "  - enum (eq|ne ONLY):",
            "      repro_status: NOT_RUN | BASE_VALID | BASE_PASS | INVALID | PATCH_PASS | PATCH_FAIL | INCONCLUSIVE",
            "      public_status: NOT_RUN | PASS | FAIL | ERROR",
            "      repro_failure_kind: NONE | ASSERTION | EXPECTED_EXCEPTION | UNEXPECTED_EXCEPTION | IMPORT_ERROR | TIMEOUT | ENV_ERROR",
            "      issue_contract: value | exception | boundary | unknown",
            "",
            "### 8 Typed Primitives (EXACT op & parameter values, NO extra fields, NO duplicate ops in same skill):",
            '  - {"op": "select_evidence", "mode": "issue_match"|"call_chain"|"definition"|"test_neighbor"|"failure_frame", "top_k": 1|2|3|4}',
            '  - {"op": "constrain_reads", "max_reads": 0|1|2|3, "scope": "anchors"|"anchor_files"|"unrestricted", "allow_single_fallback": false|true}',
            '  - {"op": "request_edit", "mode": "minimal"|"replace_function"|"multi_site"}',
            '  - {"op": "build_repro", "strategy": "issue_example"|"boundary_case"|"exception_contract"|"existing_test_variant"}',
            '  - {"op": "select_verification", "scope": "repro_first"|"targeted_neighbor"|"changed_module"}',
            f'  - Level-2 Cross-Role / Cross-Attempt ops ({sorted(LEVEL2_OPS)}):',
            '      {"op": "handoff_to_explorer_with_evidence", "focus": "caller"|"callee"|"alternative_location"|"contract"|"failure_frame", "max_turns": 1|2}',
            '      {"op": "force_repro_diff_feedback_to_patcher", "mode": "expected_actual"|"trace_and_diff"|"contract_and_diff"}',
            '      {"op": "set_repair_origin", "origin": "base"|"current_patch"}',
            "",
            "### Hard Semantic Rules (G0):",
            "  - Never request `force_repro_diff_feedback_to_patcher` when `repro_status` is NOT_RUN/INVALID/BASE_PASS.",
            "  - Never request `handoff_to_explorer_with_evidence` when `turns_left == 0`.",
            "  - Never include contradictory or unreachable conditions.",
            "  - ONLY `program` executes at runtime. Free-form prose NEVER enters agent prompts.",
        ]
    )


class SkillProposer:
    """Open-ended compositional policy synthesizer over the bounded CausalEvo v3 ECA DSL.

    Supports:
      - Gen-0 synthesis from Contrastive Trace Cards (from empty registry)
      - Gen-1+ feedback-driven mutation from real paired Train G1 replay evidence (parent -> child lineage)
    """

    def __init__(
        self,
        llm_client: Any,
        *,
        budget_ledger: Any | None = None,
        model_name: str = "",
    ) -> None:
        self.llm_client = llm_client
        self.budget_ledger = budget_ledger
        self.model_name = model_name or getattr(getattr(llm_client, "config", None), "model_name", "")

    def _validate_and_filter_raw_candidates(
        self,
        raw_candidates: list[Any],
        *,
        generation: int,
        default_parent_hash: str | None,
        existing_hashes: set[str],
        train_observations: list[Observation] | None,
        max_candidates: int,
    ) -> tuple[list[CandidateSkillProposal], list[RejectedCandidateRecord]]:
        accepted: list[CandidateSkillProposal] = []
        rejected: list[RejectedCandidateRecord] = []
        seen_hashes = set(existing_hashes)

        for idx, item in enumerate(raw_candidates):
            if len(accepted) >= max_candidates:
                break
            if not isinstance(item, dict) or not isinstance(item.get("program"), dict):
                rejected.append(
                    RejectedCandidateRecord(
                        generation=generation,
                        parent_hash=default_parent_hash,
                        raw_candidate=item if isinstance(item, dict) else {"raw": str(item)[:200]},
                        stage="G0_SCHEMA_SEMANTIC",
                        reasons=("missing_program_object",),
                    )
                )
                continue

            parent_hash = item.get("parent_hash") or default_parent_hash
            if parent_hash is not None:
                parent_hash = str(parent_hash)

            g0 = validate_skill_g0(item["program"])
            if not g0.valid or g0.program is None or g0.level is None:
                rejected.append(
                    RejectedCandidateRecord(
                        generation=generation,
                        parent_hash=parent_hash,
                        raw_candidate=item,
                        stage="G0_SCHEMA_SEMANTIC",
                        reasons=g0.errors or ("invalid_g0",),
                    )
                )
                continue

            if g0.program_hash in seen_hashes:
                rejected.append(
                    RejectedCandidateRecord(
                        generation=generation,
                        parent_hash=parent_hash,
                        raw_candidate=item,
                        stage="G0_DUPLICATE",
                        reasons=(f"duplicate_program_hash:{g0.program_hash[:12]}",),
                        program_hash=g0.program_hash,
                    )
                )
                continue

            matched = 0
            if train_observations is not None:
                matched = sum(1 for obs in train_observations if matches_skill(g0.program, obs))
                if matched == 0:
                    rejected.append(
                        RejectedCandidateRecord(
                            generation=generation,
                            parent_hash=parent_hash,
                            raw_candidate=item,
                            stage="G0_UNREACHABLE",
                            reasons=("matches_zero_observed_train_states",),
                            program_hash=g0.program_hash,
                        )
                    )
                    continue

            seen_hashes.add(g0.program_hash)
            lvl: Literal[1, 2] = 2 if g0.level == 2 else 1
            cid = f"sk_g{generation}_L{lvl}_{idx}_{g0.program_hash[:8]}"
            accepted.append(
                CandidateSkillProposal(
                    candidate_id=cid,
                    generation=generation,
                    parent_hash=parent_hash,
                    hypothesis=str(item.get("hypothesis", ""))[:400],
                    program=g0.program,
                    program_hash=g0.program_hash,
                    level=lvl,
                    predicted_benefit=str(item.get("predicted_benefit", ""))[:300],
                    predicted_harm=str(item.get("predicted_harm", ""))[:300],
                    falsifiable_prediction=str(item.get("falsifiable_prediction", ""))[:300],
                    mutation_rationale=str(item.get("mutation_rationale", ""))[:300],
                    matched_train_states=matched,
                )
            )

        return accepted, rejected

    def propose_gen0(
        self,
        train_cards: Iterable[ContrastiveTraceCard],
        *,
        train_observations: list[Observation] | None = None,
        existing_hashes: set[str] | None = None,
        rejected_summaries: list[dict[str, Any]] | None = None,
        max_candidates: int = 3,
    ) -> ProposerBatchResult:
        """Synthesize up to `max_candidates` Gen-0 skills from Train Contrastive Trace Cards."""
        cards_list = list(train_cards)
        cards_json = render_cards_json_for_proposer(cards_list)
        dsl_ref = build_dsl_reference_prompt()

        sys_msg = (
            "You are the CausalEvo v3 Evolution Plane Skill Proposer.\n"
            "Your task is to synthesize transferable, executable multi-agent coordination skills over the bounded ECA DSL "
            "that improve software repair solve rate OR achieve non-inferior solve rate with substantial cost/token reduction "
            "WITHOUT causing negative transfer (zero solve regressions, zero diff_nonempty True->False drops).\n\n"
            f"{dsl_ref}\n\n"
            "Respond with JSON ONLY in this exact structure:\n"
            '{"candidates": [\n'
            "  {\n"
            '    "hypothesis": "concise causal mechanism explaining why this decision beats V3-Static default",\n'
            '    "program": {"version": 1, "trigger": "...", "conditions": [...], "actions": [...]},\n'
            '    "predicted_benefit": "expected win or Pareto efficiency gain",\n'
            '    "predicted_harm": "specific scenario where this skill could cause negative transfer",\n'
            '    "falsifiable_prediction": "concrete paired counterfactual outcome that would refute this skill"\n'
            "  }\n"
            "]}"
        )

        user_parts = [
            f"Propose up to {max_candidates} distinct, high-leverage Gen-0 candidate skills.",
            "Prioritize:",
            "  1. Level-2 cross-role / cross-attempt coordination on `REPAIR_READY` (rollback vs incremental refine, Explorer re-localization, structured repro diff feedback) gated on deployment-observable failure signals.",
            "  2. Guarded Level-1 read-budget/early-edit skills on `HANDOFF_READY` or `PATCH_PROGRESS` that AVOID harming multi-file/weakly-anchored tasks (study DIFF_HARM_NEGATIVE_TRANSFER cards carefully!).",
            "  3. Conditional `PATCH_PROPOSED` repro strategy selection (`boundary_case` / `exception_contract`) ONLY when `issue_contract` matches, avoiding overspec harm.",
            "",
            "## Train Contrastive Trace Cards (Read-Only Telemetry):",
            cards_json,
        ]
        if rejected_summaries:
            user_parts.extend(
                [
                    "",
                    "## Previously Rejected Candidates (Do NOT repeat these errors):",
                    json.dumps(rejected_summaries[-8:], indent=2, ensure_ascii=False),
                ]
            )

        parsed, cost, tokens = _call_llm_json(
            self.llm_client,
            [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": "\n".join(user_parts)},
            ],
            budget_ledger=self.budget_ledger,
            max_tokens=1500,
        )
        raw_cands = list(parsed.get("candidates") or []) if isinstance(parsed, dict) else []
        accepted, rejected = self._validate_and_filter_raw_candidates(
            raw_cands,
            generation=0,
            default_parent_hash=None,
            existing_hashes=set(existing_hashes or set()),
            train_observations=train_observations,
            max_candidates=max_candidates,
        )
        return ProposerBatchResult(
            generation=0,
            accepted_g0=accepted,
            rejected_g0=rejected,
            cost_usd=round(cost, 8),
            tokens=tokens,
            raw_candidate_count=len(raw_cands),
        )

    def mutate_gen1(
        self,
        parent_feedbacks: list[dict[str, Any]],
        train_cards: Iterable[ContrastiveTraceCard],
        *,
        generation: int = 1,
        train_observations: list[Observation] | None = None,
        existing_hashes: set[str] | None = None,
        rejected_summaries: list[dict[str, Any]] | None = None,
        max_candidates: int = 3,
    ) -> ProposerBatchResult:
        """Mutate Gen-0 parent skills using REAL Train G1 paired counterfactual feedback.

        Each child MUST carry `parent_hash` and differ structurally from every existing program hash
        (e.g., tightening guard conditions to eliminate observed diff_harm / solve_harm, refining
        action parameters, or dropping harmful actions).
        """
        cards_json = render_cards_json_for_proposer(list(train_cards))
        dsl_ref = build_dsl_reference_prompt()

        sys_msg = (
            "You are the CausalEvo v3 Evolution Plane Feedback Mutator (Gen-1).\n"
            "You are given frozen Gen-0 parent skills together with their REAL paired Train counterfactual replay results "
            "(wins, losses, diff_harms, guarded cost ratios, and per-task observable telemetry).\n"
            "Mutate the parent skills to eliminate observed negative transfer or improve guarded cost efficiency / solve rate.\n"
            "Allowed structural mutations:\n"
            "  - add_condition / remove_condition / tighten_condition / relax_condition\n"
            "  - change_max_reads / change scope / enable_single_fallback / disable_single_fallback\n"
            "  - change_repair_origin / remove_existing_action / adjust Explorer focus or max_turns\n"
            "Forbidden mutations: no task_id or repo matching, no budget/attempt increases, no boundary_case strong interventions (boundary_case is SHADOW ONLY).\n"
            "EVERY child MUST specify `parent_hash` matching one of the provided parents and produce a NEW `program`.\n\n"
            f"{dsl_ref}\n\n"
            "Respond with JSON ONLY:\n"
            '{"candidates": [\n'
            "  {\n"
            '    "parent_hash": "<exact parent program_hash>",\n'
            '    "mutation_rationale": "what failed in the parent and exact structural edit applied",\n'
            '    "hypothesis": "updated causal mechanism",\n'
            '    "program": {"version": 1, "trigger": "...", "conditions": [...], "actions": [...]},\n'
            '    "predicted_benefit": "...",\n'
            '    "predicted_harm": "...",\n'
            '    "falsifiable_prediction": "..."\n'
            "  }\n"
            "]}"
        )

        user_parts = [
            f"Generate up to {max_candidates} mutated Generation-{generation} child skills.",
            "",
            "## Parent Skills + Real Train Counterfactual Feedback:",
            json.dumps(parent_feedbacks, indent=2, ensure_ascii=False),
            "",
            "## Train Contrastive Trace Cards:",
            cards_json,
        ]
        if rejected_summaries:
            user_parts.extend(
                [
                    "",
                    "## Recently Rejected Candidates:",
                    json.dumps(rejected_summaries[-8:], indent=2, ensure_ascii=False),
                ]
            )

        parsed, cost, tokens = _call_llm_json(
            self.llm_client,
            [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": "\n".join(user_parts)},
            ],
            budget_ledger=self.budget_ledger,
            max_tokens=1500,
        )
        raw_cands = list(parsed.get("candidates") or []) if isinstance(parsed, dict) else []
        parent_hashes = [str(p.get("parent_hash", "")) for p in parent_feedbacks if p.get("parent_hash")]
        fallback_parent = parent_hashes[0] if parent_hashes else None

        all_existing = set(existing_hashes or set()) | set(parent_hashes)
        accepted, rejected = self._validate_and_filter_raw_candidates(
            raw_cands,
            generation=generation,
            default_parent_hash=fallback_parent,
            existing_hashes=all_existing,
            train_observations=train_observations,
            max_candidates=max_candidates,
        )
        return ProposerBatchResult(
            generation=generation,
            accepted_g0=accepted,
            rejected_g0=rejected,
            cost_usd=round(cost, 8),
            tokens=tokens,
            raw_candidate_count=len(raw_cands),
        )


def save_skill_lineage(path: Path, batches: Iterable[ProposerBatchResult]) -> None:
    """Persist full offline skill synthesis & mutation lineage (for paper audit & reproducibility)."""
    payload = []
    for b in batches:
        payload.append(
            {
                "generation": b.generation,
                "cost_usd": b.cost_usd,
                "tokens": b.tokens,
                "raw_candidate_count": b.raw_candidate_count,
                "accepted_g0": [c.to_lineage_dict() for c in b.accepted_g0],
                "rejected_g0": [r.to_summary_dict() for r in b.rejected_g0],
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
