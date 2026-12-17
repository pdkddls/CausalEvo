from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from causalevo.evaluation.action_cache import canonical_json_sha256


EventName = Literal[
    "HANDOFF_READY",
    "PATCH_PROGRESS",
    "PATCH_PROPOSED",
    "REPRO_CALIBRATED",
    "VERIFY_COMPLETED",
    "REPAIR_READY",
]

ReproStatus = Literal[
    "NOT_RUN",
    "BASE_VALID",
    "BASE_PASS",
    "INVALID",
    "PATCH_PASS",
    "PATCH_FAIL",
    "INCONCLUSIVE",
]

TestStatus = Literal["NOT_RUN", "PASS", "FAIL", "ERROR"]

FailureKind = Literal[
    "NONE",
    "ASSERTION",
    "EXPECTED_EXCEPTION",
    "UNEXPECTED_EXCEPTION",
    "IMPORT_ERROR",
    "TIMEOUT",
    "ENV_ERROR",
]

IssueContractKind = Literal["value", "exception", "boundary", "unknown"]

ObservationField = Literal[
    "attempt",
    "turns_left",
    "anchor_count",
    "candidate_files",
    "repeated_read_ratio",
    "edit_count",
    "diff_files",
    "diff_lines",
    "repro_status",
    "public_status",
    "repro_failure_kind",
    "target_in_diff",
    "changed_anchor_ratio",
    "remaining_cost_ratio",
    "failure_signature_unchanged",
    "has_issue_example",
    "has_neighbor_test",
    "issue_contract",
    "has_exact_symbol",
    "has_editable_span",
]

ConditionOp = Literal["eq", "ne", "lt", "le", "gt", "ge"]


# --- Minimal Typed Executable Primitives (8 Fixed Primitives, Pydantic v2 Strict) ---


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class SelectEvidenceAction(StrictModel):
    op: Literal["select_evidence"]
    mode: Literal["issue_match", "call_chain", "definition", "test_neighbor", "failure_frame"]
    top_k: Literal[1, 2, 3, 4]


class ConstrainReadsAction(StrictModel):
    op: Literal["constrain_reads"]
    max_reads: Literal[0, 1, 2, 3]
    scope: Literal["anchors", "anchor_files", "unrestricted"]
    allow_single_fallback: bool = False


class RequestEditAction(StrictModel):
    op: Literal["request_edit"]
    mode: Literal["minimal", "replace_function", "multi_site"]


class BuildReproAction(StrictModel):
    op: Literal["build_repro"]
    strategy: Literal["issue_example", "boundary_case", "exception_contract", "existing_test_variant"]


class SelectVerificationAction(StrictModel):
    op: Literal["select_verification"]
    scope: Literal["repro_first", "targeted_neighbor", "changed_module"]


class HandoffToExplorerAction(StrictModel):
    op: Literal["handoff_to_explorer_with_evidence"]
    focus: Literal["caller", "callee", "alternative_location", "contract", "failure_frame"]
    max_turns: Literal[1, 2]


class ForceReproDiffFeedbackAction(StrictModel):
    op: Literal["force_repro_diff_feedback_to_patcher"]
    mode: Literal["expected_actual", "trace_and_diff", "contract_and_diff"]


class SetRepairOriginAction(StrictModel):
    op: Literal["set_repair_origin"]
    origin: Literal["base", "current_patch"]


Action = Annotated[
    Union[
        SelectEvidenceAction,
        ConstrainReadsAction,
        RequestEditAction,
        BuildReproAction,
        SelectVerificationAction,
        HandoffToExplorerAction,
        ForceReproDiffFeedbackAction,
        SetRepairOriginAction,
    ],
    Field(discriminator="op"),
]

LEVEL2_OPS: frozenset[str] = frozenset(
    {
        "handoff_to_explorer_with_evidence",
        "force_repro_diff_feedback_to_patcher",
        "set_repair_origin",
    }
)

EVENT_ALLOWED_OPS: dict[str, frozenset[str]] = {
    "HANDOFF_READY": frozenset({"select_evidence", "constrain_reads", "handoff_to_explorer_with_evidence"}),
    "PATCH_PROGRESS": frozenset({"select_evidence", "constrain_reads", "request_edit", "handoff_to_explorer_with_evidence"}),
    "PATCH_PROPOSED": frozenset({"build_repro", "select_verification"}),
    "REPRO_CALIBRATED": frozenset({"build_repro", "select_verification", "handoff_to_explorer_with_evidence"}),
    "VERIFY_COMPLETED": frozenset({"select_verification", "handoff_to_explorer_with_evidence", "force_repro_diff_feedback_to_patcher"}),
    "REPAIR_READY": frozenset(
        {
            "select_evidence",
            "constrain_reads",
            "request_edit",
            "handoff_to_explorer_with_evidence",
            "force_repro_diff_feedback_to_patcher",
            "set_repair_origin",
        }
    ),
}

# Fixed deterministic stage merge order for plan compilation
ACTION_STAGE_ORDER: dict[str, int] = {
    "set_repair_origin": 1,
    "handoff_to_explorer_with_evidence": 2,
    "select_evidence": 3,
    "force_repro_diff_feedback_to_patcher": 4,
    "constrain_reads": 5,
    "request_edit": 6,
    "build_repro": 7,
    "select_verification": 8,
}

_BOOL_FIELDS = frozenset(
    {
        "target_in_diff",
        "failure_signature_unchanged",
        "has_issue_example",
        "has_neighbor_test",
        "has_exact_symbol",
        "has_editable_span",
    }
)
_INT_FIELDS: dict[str, tuple[int, int]] = {
    "attempt": (1, 2),
    "turns_left": (0, 16),
    "anchor_count": (0, 20),
    "candidate_files": (0, 50),
    "edit_count": (0, 50),
    "diff_files": (0, 50),
    "diff_lines": (0, 5000),
}
_RATIO_FIELDS = frozenset({"repeated_read_ratio", "changed_anchor_ratio", "remaining_cost_ratio"})
_ENUM_FIELDS: dict[str, frozenset[str]] = {
    "repro_status": frozenset({"NOT_RUN", "BASE_VALID", "BASE_PASS", "INVALID", "PATCH_PASS", "PATCH_FAIL", "INCONCLUSIVE"}),
    "public_status": frozenset({"NOT_RUN", "PASS", "FAIL", "ERROR"}),
    "repro_failure_kind": frozenset({"NONE", "ASSERTION", "EXPECTED_EXCEPTION", "UNEXPECTED_EXCEPTION", "IMPORT_ERROR", "TIMEOUT", "ENV_ERROR"}),
    "issue_contract": frozenset({"value", "exception", "boundary", "unknown"}),
}


class Condition(StrictModel):
    field: ObservationField
    op: ConditionOp
    value: Union[bool, int, float, str]


class SkillProgram(StrictModel):
    version: Literal[1] = 1
    trigger: EventName
    conditions: list[Condition] = Field(min_length=1, max_length=4)
    actions: list[Action] = Field(min_length=1, max_length=3)

    def program_hash(self) -> str:
        return canonical_json_sha256(self.model_dump())


def skill_level(skill: SkillProgram) -> Literal[1, 2]:
    """Derive skill level strictly via static analysis (Proposer NEVER self-declares level)."""
    return 2 if any(a.op in LEVEL2_OPS for a in skill.actions) else 1


@dataclass(frozen=True)
class Observation:
    event: EventName
    attempt: int = 1
    turns_left: int = 8
    anchor_count: int = 0
    candidate_files: int = 0
    repeated_read_ratio: float = 0.0
    edit_count: int = 0
    diff_files: int = 0
    diff_lines: int = 0
    repro_status: ReproStatus = "NOT_RUN"
    public_status: TestStatus = "NOT_RUN"
    repro_failure_kind: FailureKind = "NONE"
    target_in_diff: bool = False
    changed_anchor_ratio: float = 0.0
    remaining_cost_ratio: float = 1.0
    failure_signature_unchanged: bool = False
    has_issue_example: bool = False
    has_neighbor_test: bool = False
    issue_contract: IssueContractKind = "unknown"
    has_exact_symbol: bool = False
    has_editable_span: bool = False


_CMP_OPS = {
    "eq": operator.eq,
    "ne": operator.ne,
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
}


def matches_skill(skill: SkillProgram, obs: Observation) -> bool:
    if skill.trigger != obs.event:
        return False
    for cond in skill.conditions:
        actual = getattr(obs, cond.field)
        if not _CMP_OPS[cond.op](actual, cond.value):
            return False
    return True


# --- G0: Schema + Semantic Validator (Zero Model Cost) ---


@dataclass(frozen=True)
class G0ValidationResult:
    valid: bool
    errors: tuple[str, ...] = ()
    program: SkillProgram | None = None
    level: int | None = None
    program_hash: str = ""


def _conditions_contradictory(conditions: list[Condition]) -> str | None:
    by_field: dict[str, list[Condition]] = {}
    for c in conditions:
        by_field.setdefault(c.field, []).append(c)

    for fname, clist in by_field.items():
        eq_vals = {c.value for c in clist if c.op == "eq"}
        ne_vals = {c.value for c in clist if c.op == "ne"}
        if len(eq_vals) > 1:
            return f"contradictory eq constraints on {fname}: {sorted(map(str, eq_vals))}"
        if eq_vals & ne_vals:
            return f"contradictory eq/ne on {fname}: {eq_vals & ne_vals}"

        if fname in _INT_FIELDS or fname in _RATIO_FIELDS:
            lo = -1e18
            hi = 1e18
            lo_strict = False
            hi_strict = False
            for c in clist:
                v = float(c.value)  # type: ignore[arg-type]
                if c.op == "eq":
                    lo = max(lo, v)
                    hi = min(hi, v)
                elif c.op == "ge":
                    if v > lo:
                        lo, lo_strict = v, False
                elif c.op == "gt":
                    if v >= lo:
                        lo, lo_strict = v, True
                elif c.op == "le":
                    if v < hi:
                        hi, hi_strict = v, False
                elif c.op == "lt":
                    if v <= hi:
                        hi, hi_strict = v, True
            if lo > hi or (lo == hi and (lo_strict or hi_strict)):
                return f"unsatisfiable numeric range on {fname}"
    return None


def validate_skill_g0(raw: SkillProgram | dict[str, Any] | str) -> G0ValidationResult:
    """Strict G0 schema + semantic validation rejecting unsafe, contradictory, or unreachable skills."""
    errors: list[str] = []
    if isinstance(raw, SkillProgram):
        prog = raw
    else:
        try:
            prog = (
                SkillProgram.model_validate_json(raw)
                if isinstance(raw, str)
                else SkillProgram.model_validate(raw)
            )
        except ValidationError as exc:
            return G0ValidationResult(valid=False, errors=(f"schema_error: {exc}",))

    # 1. Condition type, operator, and domain checks
    for idx, c in enumerate(prog.conditions):
        if c.field in _BOOL_FIELDS:
            if type(c.value) is not bool:
                errors.append(f"cond[{idx}]: bool field {c.field!r} requires bool value, got {type(c.value).__name__}")
            if c.op not in {"eq", "ne"}:
                errors.append(f"cond[{idx}]: bool field {c.field!r} disallows ordered op {c.op!r}")
        elif c.field in _ENUM_FIELDS:
            if type(c.value) is not str:
                errors.append(f"cond[{idx}]: enum field {c.field!r} requires str value")
            elif c.value not in _ENUM_FIELDS[c.field]:
                errors.append(f"cond[{idx}]: invalid enum value {c.value!r} for {c.field!r}")
            if c.op not in {"eq", "ne"}:
                errors.append(f"cond[{idx}]: enum field {c.field!r} disallows ordered op {c.op!r}")
        elif c.field in _INT_FIELDS:
            if type(c.value) is not int:
                errors.append(f"cond[{idx}]: int field {c.field!r} requires int value, got {type(c.value).__name__}")
            else:
                lo, hi = _INT_FIELDS[c.field]
                if not (lo <= c.value <= hi):
                    errors.append(f"cond[{idx}]: unreachable {c.field}={c.value} outside [{lo}, {hi}]")
                if c.field == "attempt" and ((c.op == "gt" and c.value >= 2) or (c.op == "lt" and c.value <= 1)):
                    errors.append(f"cond[{idx}]: unreachable attempt comparison {c.op} {c.value}")
        elif c.field in _RATIO_FIELDS:
            if type(c.value) not in (int, float) or type(c.value) is bool:
                errors.append(f"cond[{idx}]: ratio field {c.field!r} requires numeric value")
            elif not (0.0 <= float(c.value) <= 1.0):
                errors.append(f"cond[{idx}]: ratio {c.field}={c.value} outside [0.0, 1.0]")

    contra = _conditions_contradictory(prog.conditions)
    if contra:
        errors.append(contra)

    # 2. Event-action compatibility & duplicate-op conflict check
    allowed_ops = EVENT_ALLOWED_OPS[prog.trigger]
    seen_ops: set[str] = set()
    for idx, act in enumerate(prog.actions):
        if act.op not in allowed_ops:
            errors.append(f"action[{idx}]: op {act.op!r} forbidden for trigger {prog.trigger!r}")
        if act.op in seen_ops:
            errors.append(f"action[{idx}]: duplicate op {act.op!r} in same skill")
        seen_ops.add(act.op)

    # 3. Cross-field semantic guards (Codex G0 rules)
    cond_eq = {c.field: c.value for c in prog.conditions if c.op == "eq"}
    if "force_repro_diff_feedback_to_patcher" in seen_ops:
        if cond_eq.get("repro_status") in {"NOT_RUN", "INVALID", "BASE_PASS"}:
            errors.append("cannot request force_repro_diff_feedback_to_patcher when repro_status is invalid/not_run")
    if "handoff_to_explorer_with_evidence" in seen_ops:
        if cond_eq.get("turns_left") == 0:
            errors.append("cannot invoke handoff_to_explorer_with_evidence when turns_left == 0")

    if errors:
        return G0ValidationResult(valid=False, errors=tuple(errors))

    return G0ValidationResult(
        valid=True,
        errors=(),
        program=prog,
        level=skill_level(prog),
        program_hash=prog.program_hash(),
    )


# --- Versioned Skill Registry & Deterministic Dispatcher ---


@dataclass(frozen=True)
class RegisteredSkill:
    skill_id: str
    program: SkillProgram
    level: Literal[1, 2]
    program_hash: str
    parent_hash: str | None = None
    hypothesis: str = ""
    evidence_summary: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CompiledEventPlan:
    event: EventName
    actions: tuple[Action, ...]
    fired_skill_id: str | None = None
    fired_skill_hash: str | None = None
    is_default: bool = True


@dataclass
class TaskSkillRuntimeState:
    fired_skills: set[str] = field(default_factory=set)
    evo_fire_count: int = 0
    repro_generation_calls: int = 0
    fallback_used: bool = False
    fallback_requested: bool = False
    fallback_reason: str = ""
    reads_before_fallback: int = 0
    reads_after_fallback: int = 0
    intervention_log: list[dict[str, Any]] = field(default_factory=list)


class SkillRegistry:
    """Bounded immutable registry of G0-G3 promoted skills (max_size=2 for clean attribution)."""

    def __init__(
        self,
        skills: list[RegisteredSkill] | None = None,
        *,
        registry_version: str = "v3-empty",
        max_size: int = 2,
    ) -> None:
        items = list(skills or [])
        if len(items) > max_size:
            raise ValueError(f"SkillRegistry exceeds max_size={max_size}: got {len(items)}")
        seen_hashes: set[str] = set()
        for sk in items:
            g0 = validate_skill_g0(sk.program)
            if not g0.valid:
                raise ValueError(f"Skill {sk.skill_id!r} failed G0 validation: {g0.errors}")
            if sk.program_hash in seen_hashes:
                raise ValueError(f"Duplicate skill program_hash in registry: {sk.program_hash}")
            seen_hashes.add(sk.program_hash)
        self.skills: tuple[RegisteredSkill, ...] = tuple(items)
        self.registry_version = registry_version
        self.max_size = max_size

    @property
    def registry_hash(self) -> str:
        return canonical_json_sha256(
            {
                "version": self.registry_version,
                "skill_hashes": [s.program_hash for s in self.skills],
            }
        )


def default_static_actions(obs: Observation) -> tuple[Action, ...]:
    """Shared deterministic default policy (V3-Static) for each observable event."""
    if obs.event == "HANDOFF_READY":
        return (SelectEvidenceAction(op="select_evidence", mode="issue_match", top_k=4),)
    if obs.event == "PATCH_PROGRESS":
        return ()
    if obs.event == "PATCH_PROPOSED":
        return (
            BuildReproAction(op="build_repro", strategy="issue_example"),
            SelectVerificationAction(op="select_verification", scope="repro_first"),
        )
    if obs.event == "REPRO_CALIBRATED":
        return ()
    if obs.event == "VERIFY_COMPLETED":
        return ()
    if obs.event == "REPAIR_READY":
        # Shared V3-Static default: preserve current patch and refine locally with basic expected/actual feedback
        return (
            SetRepairOriginAction(op="set_repair_origin", origin="current_patch"),
            ForceReproDiffFeedbackAction(op="force_repro_diff_feedback_to_patcher", mode="expected_actual"),
        )
    return ()


def compile_plan(
    *,
    event: EventName,
    default_actions: tuple[Action, ...],
    overrides: list[Action],
    fired_skill_id: str | None = None,
    fired_skill_hash: str | None = None,
) -> CompiledEventPlan:
    """Merge override actions onto default actions in fixed deterministic stage order."""
    if not overrides:
        return CompiledEventPlan(
            event=event,
            actions=tuple(default_actions),
            fired_skill_id=None,
            fired_skill_hash=None,
            is_default=True,
        )
    merged: dict[str, Action] = {a.op: a for a in default_actions}
    for act in overrides:
        merged[act.op] = act
    ordered = tuple(sorted(merged.values(), key=lambda a: ACTION_STAGE_ORDER[a.op]))
    return CompiledEventPlan(
        event=event,
        actions=ordered,
        fired_skill_id=fired_skill_id,
        fired_skill_hash=fired_skill_hash,
        is_default=False,
    )


class SkillDispatcher:
    """Deterministic ECA skill dispatcher guaranteeing exact Empty-Registry Equivalence."""

    def __init__(
        self,
        registry: SkillRegistry | None = None,
        *,
        max_fires_per_task: int = 2,
        max_repro_calls: int = 1,
    ) -> None:
        self.registry = registry or SkillRegistry()
        self.max_fires_per_task = max_fires_per_task
        self.max_repro_calls = max_repro_calls

    def _preflight(self, plan: CompiledEventPlan, obs: Observation, state: TaskSkillRuntimeState) -> bool:
        for act in plan.actions:
            if act.op == "handoff_to_explorer_with_evidence" and obs.turns_left < act.max_turns:
                return False
            if act.op == "build_repro" and state.repro_generation_calls >= self.max_repro_calls:
                return False
            if act.op == "force_repro_diff_feedback_to_patcher" and obs.repro_status not in {
                "BASE_VALID",
                "PATCH_FAIL",
                "PATCH_PASS",
            }:
                return False
        return True

    def dispatch(self, obs: Observation, state: TaskSkillRuntimeState) -> CompiledEventPlan:
        default_acts = default_static_actions(obs)
        if not self.registry.skills or state.evo_fire_count >= self.max_fires_per_task:
            return compile_plan(event=obs.event, default_actions=default_acts, overrides=[])

        for sk in self.registry.skills:
            if sk.skill_id in state.fired_skills:
                continue
            if not matches_skill(sk.program, obs):
                continue
            cand_plan = compile_plan(
                event=obs.event,
                default_actions=default_acts,
                overrides=list(sk.program.actions),
                fired_skill_id=sk.skill_id,
                fired_skill_hash=sk.program_hash,
            )
            if not self._preflight(cand_plan, obs, state):
                continue
            state.fired_skills.add(sk.skill_id)
            state.evo_fire_count += 1
            state.intervention_log.append(
                {
                    "event": obs.event,
                    "skill_id": sk.skill_id,
                    "skill_hash": sk.program_hash,
                    "level": sk.level,
                    "actions": [a.model_dump() for a in cand_plan.actions],
                }
            )
            return cand_plan

        return compile_plan(event=obs.event, default_actions=default_acts, overrides=[])
