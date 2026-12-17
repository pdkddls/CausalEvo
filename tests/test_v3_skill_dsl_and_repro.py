from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from causalevo.core.schemas import EvidenceRef, FindingPacket, VerifyVerdict
from causalevo.runtime.context_manager import RoleContextCompiler, WorkingTurn
from causalevo.runtime.controller import _enforce_verifier_test_proof
from causalevo.v3.evidence import (
    attach_code_anchors_to_finding,
    compute_repeated_read_ratio,
)
from causalevo.v3.repro_builder import (
    build_and_calibrate_repro,
    evaluate_repro_tripartite,
)
from causalevo.v3.skill_dsl import (
    Observation,
    RegisteredSkill,
    SkillDispatcher,
    SkillProgram,
    SkillRegistry,
    TaskSkillRuntimeState,
    skill_level,
    validate_skill_g0,
)


def _init_git(repo_dir: Path, files: dict[str, str]) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = repo_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=str(repo_dir), check=True)


def test_g0_schema_and_all_semantic_rejection_rules() -> None:
    # 1. Valid Level-2 skill
    good = {
        "version": 1,
        "trigger": "REPAIR_READY",
        "conditions": [
            {"field": "repro_status", "op": "eq", "value": "PATCH_FAIL"},
            {"field": "target_in_diff", "op": "eq", "value": False},
            {"field": "turns_left", "op": "ge", "value": 4},
        ],
        "actions": [
            {"op": "set_repair_origin", "origin": "base"},
            {"op": "handoff_to_explorer_with_evidence", "focus": "alternative_location", "max_turns": 1},
            {"op": "force_repro_diff_feedback_to_patcher", "mode": "trace_and_diff"},
        ],
    }
    res = validate_skill_g0(good)
    assert res.valid is True
    assert res.level == 2
    assert res.program is not None
    assert skill_level(res.program) == 2

    # 2. Valid Level-1 skill
    good_l1 = {
        "version": 1,
        "trigger": "PATCH_PROGRESS",
        "conditions": [
            {"field": "edit_count", "op": "eq", "value": 0},
            {"field": "repeated_read_ratio", "op": "ge", "value": 0.5},
        ],
        "actions": [
            {"op": "constrain_reads", "max_reads": 0, "scope": "anchors"},
            {"op": "request_edit", "mode": "minimal"},
        ],
    }
    res_l1 = validate_skill_g0(good_l1)
    assert res_l1.valid is True and res_l1.level == 1

    # 3. Semantic rejections
    bad_cases = [
        # Ordered op on bool
        {
            "version": 1,
            "trigger": "REPAIR_READY",
            "conditions": [{"field": "target_in_diff", "op": "ge", "value": False}],
            "actions": [{"op": "set_repair_origin", "origin": "base"}],
        },
        # Out-of-range ratio
        {
            "version": 1,
            "trigger": "PATCH_PROGRESS",
            "conditions": [{"field": "repeated_read_ratio", "op": "ge", "value": 1.5}],
            "actions": [{"op": "request_edit", "mode": "minimal"}],
        },
        # Unreachable attempt > 2
        {
            "version": 1,
            "trigger": "REPAIR_READY",
            "conditions": [{"field": "attempt", "op": "gt", "value": 2}],
            "actions": [{"op": "set_repair_origin", "origin": "base"}],
        },
        # Contradictory numeric range
        {
            "version": 1,
            "trigger": "PATCH_PROGRESS",
            "conditions": [
                {"field": "turns_left", "op": "ge", "value": 5},
                {"field": "turns_left", "op": "le", "value": 3},
            ],
            "actions": [{"op": "request_edit", "mode": "minimal"}],
        },
        # Event-action mismatch (set_repair_origin forbidden at HANDOFF_READY)
        {
            "version": 1,
            "trigger": "HANDOFF_READY",
            "conditions": [{"field": "anchor_count", "op": "ge", "value": 1}],
            "actions": [{"op": "set_repair_origin", "origin": "base"}],
        },
        # Duplicate op conflict
        {
            "version": 1,
            "trigger": "REPAIR_READY",
            "conditions": [{"field": "attempt", "op": "eq", "value": 2}],
            "actions": [
                {"op": "set_repair_origin", "origin": "base"},
                {"op": "set_repair_origin", "origin": "current_patch"},
            ],
        },
        # Requesting repro feedback when repro_status == NOT_RUN
        {
            "version": 1,
            "trigger": "REPAIR_READY",
            "conditions": [{"field": "repro_status", "op": "eq", "value": "NOT_RUN"}],
            "actions": [{"op": "force_repro_diff_feedback_to_patcher", "mode": "trace_and_diff"}],
        },
        # Invoking Explorer with turns_left == 0
        {
            "version": 1,
            "trigger": "REPAIR_READY",
            "conditions": [{"field": "turns_left", "op": "eq", "value": 0}],
            "actions": [{"op": "handoff_to_explorer_with_evidence", "focus": "caller", "max_turns": 1}],
        },
    ]
    for bc in bad_cases:
        assert validate_skill_g0(bc).valid is False, f"Expected G0 rejection for {bc}"


def test_empty_registry_equivalence_and_bounded_dispatch() -> None:
    static_disp = SkillDispatcher(registry=None)
    evo_empty_disp = SkillDispatcher(registry=SkillRegistry([]))
    events = [
        "HANDOFF_READY",
        "PATCH_PROGRESS",
        "PATCH_PROPOSED",
        "REPRO_CALIBRATED",
        "VERIFY_COMPLETED",
        "REPAIR_READY",
    ]
    for ev in events:
        obs = Observation(event=ev, attempt=2, turns_left=5, repro_status="PATCH_FAIL")  # type: ignore[arg-type]
        p_static = static_disp.dispatch(obs, TaskSkillRuntimeState())
        p_empty = evo_empty_disp.dispatch(obs, TaskSkillRuntimeState())
        assert p_static == p_empty
        assert p_static.is_default is True

    # Test firing a promoted Level-2 skill once (and not twice!)
    prog = SkillProgram.model_validate(
        {
            "version": 1,
            "trigger": "REPAIR_READY",
            "conditions": [
                {"field": "repro_status", "op": "eq", "value": "PATCH_FAIL"},
                {"field": "target_in_diff", "op": "eq", "value": False},
            ],
            "actions": [
                {"op": "set_repair_origin", "origin": "base"},
                {"op": "handoff_to_explorer_with_evidence", "focus": "caller", "max_turns": 2},
            ],
        }
    )
    reg = SkillRegistry(
        [RegisteredSkill(skill_id="sk_rollback_reexplore", program=prog, level=2, program_hash=prog.program_hash())],
        registry_version="v3-gen1",
    )
    disp = SkillDispatcher(registry=reg)
    st = TaskSkillRuntimeState()

    # Preflight blocks when turns_left < max_turns (1 < 2)
    obs_low = Observation(event="REPAIR_READY", turns_left=1, repro_status="PATCH_FAIL", target_in_diff=False)
    p_low = disp.dispatch(obs_low, st)
    assert p_low.is_default is True

    # Fires when turns_left >= 2
    obs_ok = Observation(event="REPAIR_READY", turns_left=5, repro_status="PATCH_FAIL", target_in_diff=False)
    p_fired = disp.dispatch(obs_ok, st)
    assert p_fired.is_default is False
    assert p_fired.fired_skill_id == "sk_rollback_reexplore"
    assert p_fired.actions[0].op == "set_repair_origin"
    assert p_fired.actions[1].op == "handoff_to_explorer_with_evidence"
    assert st.evo_fire_count == 1

    # Same skill CANNOT fire twice on same task
    p_again = disp.dispatch(obs_ok, st)
    assert p_again.is_default is True


def test_evidence_packet_anchors_last_turn_protocol_and_empty_diff_guard(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    _init_git(repo_dir, {"pkg/calc.py": "def add(a, b):\n    return a - b\n"})

    finding = FindingPacket(
        suspected_files=["pkg/calc.py"],
        root_cause_hypothesis="add subtracts instead of adding",
        evidence=[EvidenceRef(path="pkg/calc.py", start_line=1, end_line=2, symbol="add")],
    )
    enriched = attach_code_anchors_to_finding(finding, [], repo_dir)
    assert len(enriched.code_anchors) == 1
    assert "return a - b" in enriched.code_anchors[0]["snippet"]

    # Repeated read ratio counts Patcher re-reading already handed-off anchor lines
    pturns = [
        WorkingTurn(
            step_idx=1,
            thought="",
            tool_name="read_file_lines",
            tool_args={"path": "pkg/calc.py", "start_line": 1, "end_line": 2},
            raw_observation="",
            compact_observation="",
            succeeded=True,
        )
    ]
    assert compute_repeated_read_ratio(pturns, enriched.code_anchors) == 1.0

    # Last-turn deadlock fix: Patcher on final turn with 0 edits is told to call apply_file_edit, NOT done=true!
    compiler = RoleContextCompiler()
    compiled = compiler.compile(
        role="patcher",
        issue_prompt="fix add",
        allowed_tool_specs=[{"name": "apply_file_edit", "description": "edit", "params": ["path"]}],
        working_turns=pturns,
        finding=enriched,
        local_turn=7,
        max_turns=8,
    )
    joined = "\n".join(m["content"] for m in compiled.messages)
    assert "Verified Code Anchors" in joined
    assert "return a - b" in joined
    assert "NO SOURCE EDIT APPLIED YET" in joined
    assert "call `apply_file_edit` NOW" in joined

    # Empty-diff pass guard rejects false pass on unmodified workspace
    v_in = VerifyVerdict(decision="pass", tests_passed=True)
    v_out = _enforce_verifier_test_proof(v_in, True, 0, "sha", has_nonempty_diff=False)
    assert v_out.decision == "retry"
    assert v_out.tests_passed is False
    assert "EMPTY_PATCH_DIFF" in v_out.symptom_tags


def test_repro_builder_bounded_base_calibration_and_tripartite_audit(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    _init_git(base_dir, {"math_mod.py": "def calc(x):\n    return x * 2 if x > 0 else 0\n"})

    bad_diff = (
        "diff --git a/math_mod.py b/math_mod.py\n"
        "--- a/math_mod.py\n"
        "+++ b/math_mod.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def calc(x):\n"
        "-    return x * 2 if x > 0 else 0\n"
        "+    return x * 2 if x >= 0 else 0\n"
    )
    gold_diff = (
        "diff --git a/math_mod.py b/math_mod.py\n"
        "--- a/math_mod.py\n"
        "+++ b/math_mod.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def calc(x):\n"
        "-    return x * 2 if x > 0 else 0\n"
        "+    return x * 2\n"
    )

    @dataclass
    class _FakeResp:
        content: str
        input_tokens: int = 100
        cached_input_tokens: int = 0
        output_tokens: int = 50
        reported_cost_usd: float = 0.0005

    class _MockLLM:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> _FakeResp:
            self.calls += 1
            if self.calls == 1:
                # Try 1: intentionally broken import -> triggers 1-round Base calibration!
                return _FakeResp(
                    json.dumps(
                        {
                            "issue_requirement": "calc should handle negative numbers",
                            "expected_behavior": "calc(-3) == -6",
                            "bug_manifests_as": "assertion",
                            "script": "import nonexistent_math_mod\nassert nonexistent_math_mod.calc(-3) == -6\n",
                        }
                    )
                )
            # Try 2: repaired using Base ImportError feedback!
            return _FakeResp(
                json.dumps(
                    {
                        "script": (
                            "import math_mod\n"
                            "print('CAUSALEVO_ASSERTION_REACHED')\n"
                            "assert math_mod.calc(-3) == -6\n"
                        )
                    }
                )
            )

    finding = attach_code_anchors_to_finding(
        FindingPacket(suspected_files=["math_mod.py"], root_cause_hypothesis="negative inputs return 0"),
        [],
        base_dir,
    )
    mock_llm = _MockLLM()
    repro = build_and_calibrate_repro(
        task_id="t_neg",
        issue_prompt="calc(-3) returns 0 instead of -6",
        finding=finding,
        base_repo_dir=base_dir,
        llm_client=mock_llm,
    )
    assert repro is not None
    assert repro.calibration_rounds == 1
    assert repro.is_valid_base is True
    assert mock_llm.calls == 2

    tri = evaluate_repro_tripartite(
        repro=repro,
        repo="org/math",
        base_repo_dir=base_dir,
        bad_patch_diff=bad_diff,
        gold_patch_diff=gold_diff,
    )
    assert tri.category == "VALIDATED_CATCH"
    assert tri.base_valid is True
    assert tri.bad_patch_status == "VALID_TARGET_FAIL"
    assert tri.gold_patch_status == "PASSED"


def test_constrained_read_proxy_wrapper_enforces_limit_and_scope() -> None:
    from causalevo.runtime.role_runner import MCPToolCallResult
    from causalevo.v3.primitives import ConstrainedReadProxyWrapper

    class _DummyProxy:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def list_allowed_tools(self, role: str):
            return []

        def authorize_artifact(self, **kw):
            pass

        def get_authorized_artifacts_map(self, **kw):
            return {}

        def load_authorized_artifacts_map(self, **kw):
            pass

        def call_tool(self, *, tool_name: str, arguments: dict, **kw):
            self.calls.append(f"{tool_name}:{arguments.get('path', '')}")
            return MCPToolCallResult(
                tool_name=tool_name, allowed=True, succeeded=True, raw_output="ok", compact_output="ok"
            )

    inner = _DummyProxy()
    wrapped = ConstrainedReadProxyWrapper(inner, max_reads=1, scope="anchors", anchor_files={"src/a.py"})
    # 1. Read outside anchor file -> blocked immediately without incrementing reads_used
    r_out = wrapped.call_tool(
        run_id="r", step_idx=0, role="patcher", tool_name="read_file_lines", arguments={"path": "src/other.py"}
    )
    assert r_out.allowed is False and r_out.error == "CONSTRAIN_READS_LIMIT"
    # 2. First read inside anchor file -> allowed
    r_ok = wrapped.call_tool(
        run_id="r", step_idx=1, role="patcher", tool_name="read_file_lines", arguments={"path": "src/a.py"}
    )
    assert r_ok.allowed is True and wrapped.reads_used == 1
    # 3. Second read inside anchor file -> blocked (max_reads=1)
    r_cap = wrapped.call_tool(
        run_id="r", step_idx=2, role="patcher", tool_name="read_file_lines", arguments={"path": "src/a.py"}
    )
    assert r_cap.allowed is False and wrapped.reads_blocked == 2
    # 4. Edit tool is NEVER blocked by constrain_reads
    r_edit = wrapped.call_tool(
        run_id="r", step_idx=3, role="patcher", tool_name="apply_file_edit", arguments={"path": "src/a.py"}
    )
    assert r_edit.allowed is True

