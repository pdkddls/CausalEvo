from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from causalevo.core.schemas import BudgetLimits, EvidenceRef, FindingPacket, VerifyVerdict
from causalevo.evaluation.budget import BudgetExceededError, BudgetLedger, UnknownModelPricingError
from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointError, CheckpointManager
from causalevo.runtime.context_manager import CompiledContext
from causalevo.runtime.controller import DeterministicController
from causalevo.runtime.role_runner import RoleStepDecision
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


def _make_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    (repo / "pyproject.toml").write_text("[tool.pytest.ini_options]\n", encoding="utf-8")
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "bug.py").write_text(
        "def square(x: int) -> int:\n    return x + x\n", encoding="utf-8"
    )
    (repo / "src" / "big.txt").write_text(
        "\n".join(f"row_{i}: data" for i in range(300)), encoding="utf-8"
    )
    (repo / "tests" / "test_bug.py").write_text(
        "from src.bug import square\n\ndef test_square():\n    assert square(5) == 25\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


# --- Gate 1: Resume full team workflow from arbitrary mid-team historical checkpoint ---
def test_gate1_resume_from_arbitrary_mid_team_checkpoint(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_repo(repo)
    store = SQLiteStore(tmp_path / "db.sqlite")
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    ckpts = CheckpointManager(store, arts, tmp_path / "branches")
    budget = BudgetLedger(store, limits=BudgetLimits(max_tokens=10_000, max_cost_usd=0.50))
    proxy = RoleMCPProxy(repo_dir=repo, store=store, artifacts=arts)
    controller = DeterministicController(
        store=store, artifacts=arts, checkpoints=ckpts, budget=budget, mcp_proxy=proxy,
        repo_dir=repo, max_patch_attempts=2,
    )

    explorer_calls = 0

    class _Explorer:
        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            nonlocal explorer_calls
            explorer_calls += 1
            return RoleStepDecision(
                thought="located src/bug.py",
                done=True,
                finding=FindingPacket(
                    suspected_files=["src/bug.py"],
                    root_cause_hypothesis="uses x + x instead of x * x",
                    evidence=[EvidenceRef(path="src/bug.py", start_line=2, end_line=2)],
                ),
                input_tokens=300, output_tokens=50, model_name="deepseek/deepseek-chat",
            )

    class _BadPatcher:
        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            if local_turn == 0:
                return RoleStepDecision(
                    thought="wrong edit",
                    tool_name="apply_file_edit",
                    tool_args={"path": "src/bug.py", "old_text": "return x + x", "new_text": "return x + 1"},
                    input_tokens=400, output_tokens=60, model_name="deepseek/deepseek-chat",
                )
            return RoleStepDecision(
                thought="done", done=True, input_tokens=100, output_tokens=20, model_name="deepseek/deepseek-chat"
            )

    class _Verifier:
        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            if local_turn == 0:
                return RoleStepDecision(
                    thought="run pytest", tool_name="run_pytest",
                    tool_args={"target": "tests/test_bug.py", "extra_args": "-q"},
                    input_tokens=250, output_tokens=30, model_name="deepseek/deepseek-chat",
                )
            ok = "returncode=0" in compiled.messages[-1]["content"]
            return RoleStepDecision(
                thought="judge",
                done=True,
                verdict=VerifyVerdict(
                    decision="pass" if ok else "retry",
                    tests_passed=ok,
                    failure_diagnosis="" if ok else "still failing",
                ),
                input_tokens=200, output_tokens=40, model_name="deepseek/deepseek-chat",
            )

    orig = controller.run_task(
        task_id="sq_1", repo="demo/sq", issue_prompt="Fix square(5)==25",
        explorer_policy=_Explorer(), patcher_policy=_BadPatcher(), verifier_policy=_Verifier(),
    )
    assert orig.run_record.resolved is False
    assert explorer_calls == 1
    orig_steps_before = store.list_steps(orig.run_record.run_id)

    # Pick exact pre-action checkpoint of Patcher Attempt 1 local_turn=0 (before wrong edit)
    all_ckpts = store.list_checkpoints(orig.run_record.run_id)
    pat_ckpt = next(
        c for c in all_ckpts if c.fsm_state.get("stage") == "patcher" and c.fsm_state.get("attempt") == 1 and c.fsm_state.get("local_turn") == 0
    )

    # Resume with substituted good decision at that exact step!
    good_override = RoleStepDecision(
        thought="counterfactual fix: x * x",
        tool_name="apply_file_edit",
        tool_args={"path": "src/bug.py", "old_text": "return x + x", "new_text": "return x * x"},
        input_tokens=400, output_tokens=60, model_name="deepseek/deepseek-chat",
    )

    class _FinishPatcher:
        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            return RoleStepDecision(
                thought="done", done=True, input_tokens=100, output_tokens=20, model_name="deepseek/deepseek-chat"
            )

    resumed = controller.resume_from_checkpoint(
        pat_ckpt.checkpoint_id,
        explorer_policy=_Explorer(),
        patcher_policy=_FinishPatcher(),
        verifier_policy=_Verifier(),
        override_first_decision=good_override,
        branch_name="cf_branch_1",
        hidden_eval_fn=lambda r: subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=str(r), capture_output=True).returncode == 0,
    )
    try:
        assert resumed.run_record.resolved is True
        assert explorer_calls == 1  # Explorer was NOT re-run!
        assert store.list_steps(orig.run_record.run_id) == orig_steps_before  # Original steps untouched!
        assert resumed.run_record.root_run_id == orig.run_record.run_id
        # Inherited remaining budget is strictly less than original max_tokens (no fresh budget reset!)
        inherited_lim = budget._limits_for(resumed.run_record.run_id)
        assert inherited_lim.max_tokens < 10_000
        # Root summary aggregates spend across BOTH main and forked branch
        root_sum = budget.root_summary(orig.run_record.run_id)
        assert root_sum.total_tokens > orig.budget_summary.total_tokens
    finally:
        if resumed.restored_branch:
            resumed.restored_branch.cleanup()


# --- Gate 2: Nested fork succeeds AFTER parent branch cleanup + branch collision blocked ---
def test_gate2_nested_fork_after_parent_cleanup_and_branch_guards(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_repo(repo)
    store = SQLiteStore(tmp_path / "db.sqlite")
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    ckpts = CheckpointManager(store, arts, tmp_path / "branches")

    c1 = ckpts.capture_pre_action(repo_dir=repo, run_id="r1", step_idx=0, role="patcher")
    br_a = ckpts.restore_to_branch(c1.checkpoint_id, branch_name="br_a")

    # Duplicate branch name or path escape MUST raise CheckpointError (never clobber!)
    with pytest.raises(CheckpointError):
        ckpts.restore_to_branch(c1.checkpoint_id, branch_name="br_a")
    with pytest.raises(CheckpointError):
        ckpts.restore_to_branch(c1.checkpoint_id, branch_name="../escape")

    # Edit inside br_a, capture c2, then DELETE br_a completely!
    (br_a.branch_dir / "src" / "bug.py").write_text("def square(x: int) -> int:\n    return x * x\n", encoding="utf-8")
    c2 = ckpts.capture_pre_action(repo_dir=br_a.branch_dir, run_id="r1", branch_id="br_a", step_idx=1, role="verifier", parent_checkpoint_id=c1.checkpoint_id)
    br_a.cleanup()
    assert not br_a.branch_dir.exists()

    # Restoring c2 into br_c MUST succeed via persistent bare vault!
    br_c = ckpts.restore_to_branch(c2.checkpoint_id, branch_name="br_c")
    try:
        assert "return x * x" in (br_c.branch_dir / "src" / "bug.py").read_text(encoding="utf-8")
        assert not (br_c.branch_dir / ".git" / "objects" / "info" / "alternates").exists()
    finally:
        br_c.cleanup()


# --- Gate 3: Budget precheck blocks at exact cap + unknown model pricing refused ---
def test_gate3_budget_precheck_and_unknown_model_refused(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "db.sqlite")
    ledger = BudgetLedger(store, limits=BudgetLimits(max_tokens=500, max_cost_usd=1.0, max_steps=10))

    with pytest.raises(UnknownModelPricingError):
        ledger.record(
            run_id="r_unk", step_idx=0, role="explorer",
            model_name="totally-unknown/model-x", input_tokens=100, output_tokens=50,
        )

    # Spend exactly 500 tokens (reaches cap) -> precheck MUST block next step before execution!
    ledger.record(
        run_id="r_cap", step_idx=0, role="explorer",
        model_name="deepseek/deepseek-chat", input_tokens=400, output_tokens=100,
    )
    with pytest.raises(BudgetExceededError):
        ledger.precheck_before_step("r_cap")


# --- Gate 4: Failed write emits ZERO effective write edges + role-scoped write_after_read ---
def test_gate4_failed_write_zero_effective_edges_and_role_scoped_read(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_repo(repo)
    store = SQLiteStore(tmp_path / "db.sqlite")
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    proxy = RoleMCPProxy(repo_dir=repo, store=store, artifacts=arts)

    # Explorer reads src/bug.py -> must NOT count as Patcher reading it!
    proxy.call_tool(
        run_id="r4", step_idx=0, role="explorer", tool_name="read_file_lines",
        arguments={"path": "src/bug.py", "start_line": 1, "end_line": 5},
    )
    # Patcher attempts FAILED edit (old_text not found) -> MUST emit write_failed / failed_attempt!
    fail_edit = proxy.call_tool(
        run_id="r4", step_idx=1, role="patcher", tool_name="apply_file_edit",
        arguments={"path": "src/bug.py", "old_text": "DOES_NOT_EXIST", "new_text": "X"},
    )
    assert fail_edit.allowed and not fail_edit.succeeded

    # Patcher succeeds WITHOUT having read src/bug.py itself -> MUST be file_access, NOT write_after_read!
    ok_edit1 = proxy.call_tool(
        run_id="r4", step_idx=2, role="patcher", tool_name="apply_file_edit",
        arguments={"path": "src/bug.py", "old_text": "return x + x", "new_text": "return x * x"},
    )
    assert ok_edit1.succeeded

    # Patcher reads then edits -> NOW emits write_after_read!
    proxy.call_tool(
        run_id="r4", step_idx=3, role="patcher", tool_name="read_file_lines",
        arguments={"path": "src/bug.py", "start_line": 1, "end_line": 5},
    )
    ok_edit2 = proxy.call_tool(
        run_id="r4", step_idx=4, role="patcher", tool_name="apply_file_edit",
        arguments={"path": "src/bug.py", "old_text": "return x * x", "new_text": "return x ** 2"},
    )
    assert ok_edit2.succeeded

    edges = store.list_tool_edges("r4")
    e1, e2, e4 = edges[1], edges[2], edges[4]
    assert e1.access_kind == "write_failed" and e1.evidence_level == "failed_attempt" and not e1.succeeded
    assert e2.access_kind == "write" and e2.evidence_level == "file_access" and e2.succeeded
    assert e4.access_kind == "write" and e4.evidence_level == "write_after_read" and e4.succeeded


# --- Gate 5: Cross-role artifact denied + case-insensitive test/config guard + Verifier test proof ---
def test_gate5_cross_role_artifact_denied_case_guard_and_verifier_proof(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_repo(repo)
    store = SQLiteStore(tmp_path / "db.sqlite")
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    ckpts = CheckpointManager(store, arts, tmp_path / "branches")
    budget = BudgetLedger(store)
    proxy = RoleMCPProxy(repo_dir=repo, store=store, artifacts=arts, max_output_chars=500)

    # Explorer offloads large file -> Explorer authorized, Verifier DENIED!
    big = proxy.call_tool(
        run_id="r5", step_idx=0, role="explorer", tool_name="read_file_lines",
        arguments={"path": "src/big.txt", "start_line": 1, "end_line": 300},
    )
    assert big.artifact_handle is not None
    sha = big.artifact_handle.sha256

    exp_read = proxy.call_tool(
        run_id="r5", step_idx=1, role="explorer", tool_name="read_artifact",
        arguments={"sha256": sha, "start_line": 1, "end_line": 5},
    )
    assert exp_read.allowed and exp_read.succeeded

    ver_sneak = proxy.call_tool(
        run_id="r5", step_idx=2, role="verifier", tool_name="read_artifact",
        arguments={"sha256": sha, "start_line": 1, "end_line": 5},
    )
    assert not ver_sneak.allowed and not ver_sneak.succeeded

    # Case-insensitive protected test/config guards & pytest flag injection guard
    for bad_path in ("TESTS/test_bug.py", "pyproject.toml"):
        d = proxy.call_tool(
            run_id="r5", step_idx=3, role="patcher", tool_name="apply_file_edit",
            arguments={"path": bad_path, "old_text": "a", "new_text": "b"},
        )
        assert not d.allowed

    d_flag = proxy.call_tool(
        run_id="r5", step_idx=4, role="verifier", tool_name="run_pytest",
        arguments={"target": "-k", "extra_args": "-q"},
    )
    assert not d_flag.allowed

    # Verifier claiming pass WITHOUT calling run_pytest MUST be overridden by Controller!
    class _DoneRole:
        def __init__(self, verdict: VerifyVerdict | None = None, finding: FindingPacket | None = None):
            self._v = verdict
            self._f = finding

        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            return RoleStepDecision(
                thought="instant", done=True, finding=self._f, verdict=self._v,
                input_tokens=50, output_tokens=20, model_name="deepseek/deepseek-chat",
            )

    controller = DeterministicController(
        store=store, artifacts=arts, checkpoints=ckpts, budget=budget, mcp_proxy=proxy, repo_dir=repo, max_patch_attempts=1
    )
    res = controller.run_task(
        task_id="unver_1", repo="demo/sq", issue_prompt="Fix square",
        explorer_policy=_DoneRole(finding=FindingPacket(root_cause_hypothesis="x")),
        patcher_policy=_DoneRole(),
        verifier_policy=_DoneRole(verdict=VerifyVerdict(decision="pass", tests_passed=True)),
    )
    assert res.run_record.resolved is False
    assert res.verdict is not None
    assert res.verdict.decision == "stop"
    assert res.verdict.tests_passed is False
    assert "UNVERIFIED_PASS_CLAIM" in res.verdict.symptom_tags
