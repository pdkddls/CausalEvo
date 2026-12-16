from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from causalevo.core.schemas import BudgetLimits, EvidenceRef, FindingPacket, VerifyVerdict
from causalevo.evaluation.budget import BudgetLedger
from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.context_manager import CompiledContext, RoleContextCompiler, RoleViewPolicy
from causalevo.runtime.controller import DeterministicController
from causalevo.runtime.miniswe_adapter import AgentTurnProposal, InstrumentedSWERunner
from causalevo.runtime.role_runner import RoleStepDecision
from causalevo.runtime.sandbox import LocalSubprocessSandbox
from causalevo.tracing.artifacts import ContentAddressedArtifactStore

PATCHER_SECRET_COT = "PATCHER_PRIVATE_EXCUSE_DO_NOT_LEAK_TO_VERIFIER_99123"


def _create_multifile_buggy_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "discount.py").write_text(
        "def apply_discount(price: float, pct: float) -> float:\n"
        "    # BUG: adds discount instead of subtracting!\n"
        "    return price * (1.0 + pct)\n",
        encoding="utf-8",
    )
    (repo / "src" / "pricing.py").write_text(
        "from src.discount import apply_discount\n\n"
        "def final_total(price: float, pct: float) -> float:\n"
        "    return round(apply_discount(price, pct), 2)\n",
        encoding="utf-8",
    )
    (repo / "src" / "noisy_log.txt").write_text(
        "\n".join(f"noise line {i}: KEY_CLUE_{i}" for i in range(300)),
        encoding="utf-8",
    )
    (repo / "tests" / "test_pricing.py").write_text(
        "from src.pricing import final_total\n\n"
        "def test_final_total():\n"
        "    assert final_total(100.0, 0.2) == 80.0\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init pricing bug"], cwd=repo, check=True, capture_output=True)


class _ExplorerScript:
    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        if local_turn == 0:
            return RoleStepDecision(
                thought="Inspect pricing.py AST",
                tool_name="get_symbol_outline",
                tool_args={"path": "src/pricing.py"},
                input_tokens=300,
                output_tokens=40,
                model_name="deepseek/deepseek-chat",
            )
        if local_turn == 1:
            return RoleStepDecision(
                thought="Read large noisy log to trigger offloading & masking",
                tool_name="read_file_lines",
                tool_args={"path": "src/noisy_log.txt", "start_line": 1, "end_line": 300},
                input_tokens=450,
                output_tokens=40,
                model_name="deepseek/deepseek-chat",
            )
        if local_turn == 2:
            # Recall offloaded artifact by sha256!
            sha = compiled.referenced_artifacts[0]
            return RoleStepDecision(
                thought="Recall key line from offloaded artifact",
                tool_name="read_artifact",
                tool_args={"sha256": sha, "start_line": 150, "end_line": 152},
                input_tokens=400,
                output_tokens=35,
                model_name="deepseek/deepseek-chat",
            )
        if local_turn == 3:
            return RoleStepDecision(
                thought="Read discount.py",
                tool_name="read_file_lines",
                tool_args={"path": "src/discount.py", "start_line": 1, "end_line": 20},
                input_tokens=420,
                output_tokens=35,
                model_name="deepseek/deepseek-chat",
            )
        return RoleStepDecision(
            thought="Found bug in src/discount.py",
            done=True,
            finding=FindingPacket(
                suspected_files=["src/discount.py"],
                root_cause_hypothesis="apply_discount adds pct instead of subtracting pct",
                evidence=[EvidenceRef(path="src/discount.py", start_line=3, end_line=3, symbol="apply_discount")],
                confidence=0.95,
            ),
            input_tokens=380,
            output_tokens=70,
            model_name="deepseek/deepseek-chat",
        )


class _PatcherScript:
    def __init__(self) -> None:
        self.attempt_seen = 0

    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        if local_turn == 0:
            self.attempt_seen += 1
            return RoleStepDecision(
                thought=f"{PATCHER_SECRET_COT}: read target file before editing",
                tool_name="read_file_lines",
                tool_args={"path": "src/discount.py", "start_line": 1, "end_line": 10},
                input_tokens=300,
                output_tokens=30,
                model_name="deepseek/deepseek-chat",
            )
        if local_turn == 1:
            if self.attempt_seen == 1:
                # Attempt 1: intentionally apply a WRONG edit + embed secret CoT string
                return RoleStepDecision(
                    thought=f"{PATCHER_SECRET_COT}: trying half discount first",
                    tool_name="apply_file_edit",
                    tool_args={
                        "path": "src/discount.py",
                        "old_text": "return price * (1.0 + pct)",
                        "new_text": "return price * (1.0 - pct / 2.0)",
                    },
                    input_tokens=500,
                    output_tokens=60,
                    model_name="deepseek/deepseek-chat",
                )
            # Attempt 2: fresh retry window receives Verifier's diagnosis -> apply real fix
            task_brief = compiled.messages[1]["content"]
            assert "Previous Verifier Diagnosis" in task_brief
            return RoleStepDecision(
                thought=f"{PATCHER_SECRET_COT}: fixing formula based on verifier diagnosis",
                tool_name="apply_file_edit",
                tool_args={
                    "path": "src/discount.py",
                    "old_text": "return price * (1.0 - pct / 2.0)",
                    "new_text": "return price * (1.0 - pct)",
                },
                input_tokens=520,
                output_tokens=60,
                model_name="deepseek/deepseek-chat",
            )
        return RoleStepDecision(
            thought=f"{PATCHER_SECRET_COT}: done editing",
            done=True,
            patch_summary=f"{PATCHER_SECRET_COT}: summary should NOT leak to verifier",
            input_tokens=200,
            output_tokens=30,
            model_name="deepseek/deepseek-chat",
        )


class _VerifierScript:
    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        # Assert HARD isolation: Patcher CoT / prose NEVER appears in Verifier's context!
        all_text = "\n".join(m["content"] for m in compiled.messages)
        assert PATCHER_SECRET_COT not in all_text

        if local_turn == 0:
            return RoleStepDecision(
                thought="Run pytest via MCP",
                tool_name="run_pytest",
                tool_args={"target": "tests/test_pricing.py", "extra_args": "-q"},
                input_tokens=350,
                output_tokens=35,
                model_name="deepseek/deepseek-chat",
            )
        last_obs = compiled.messages[-1]["content"]
        passed = "returncode=0" in last_obs
        return RoleStepDecision(
            thought="Evaluate pytest output objectively",
            done=True,
            verdict=VerifyVerdict(
                decision="pass" if passed else "retry",
                tests_passed=passed,
                test_returncode=0 if passed else 1,
                blocking_issues=[] if passed else ["final_total(100.0, 0.2) did not equal 80.0"],
                failure_diagnosis="" if passed else "apply_discount still returns wrong price; check pct multiplier",
                symptom_tags=[] if passed else ["TEST_FAILURE"],
            ),
            input_tokens=320,
            output_tokens=60,
            model_name="deepseek/deepseek-chat",
        )


def test_w2_3role_controller_context_isolation_compression_and_paired_b0_b1(tmp_path: Path) -> None:
    repo_b1 = tmp_path / "repo_b1"
    repo_b0 = tmp_path / "repo_b0"
    _create_multifile_buggy_repo(repo_b1)
    _create_multifile_buggy_repo(repo_b0)

    store = SQLiteStore(tmp_path / "causalevo.db")
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    ckpts = CheckpointManager(store, arts, tmp_path / "branches")
    budget = BudgetLedger(store, limits=BudgetLimits(max_tokens=100_000, max_cost_usd=1.0))

    # --- B1: 3-role team + Deterministic Controller + RoleMCPProxy ---
    proxy = RoleMCPProxy(repo_dir=repo_b1, store=store, artifacts=arts, max_output_chars=600)
    compiler = RoleContextCompiler(
        policies={
            "explorer": RoleViewPolicy(
                role="explorer", system_prompt="Explorer", keep_recent_observations=1
            )
        }
    )
    controller = DeterministicController(
        store=store,
        artifacts=arts,
        checkpoints=ckpts,
        budget=budget,
        mcp_proxy=proxy,
        repo_dir=repo_b1,
        context_compiler=compiler,
        max_patch_attempts=2,
    )

    def hidden_eval(r: Path) -> bool:
        return (
            subprocess.run(
                [sys.executable, "-m", "pytest", "-q"],
                cwd=str(r),
                capture_output=True,
            ).returncode
            == 0
        )

    b1_res = controller.run_task(
        task_id="pricing_001",
        repo="demo/pricing",
        issue_prompt="final_total(100.0, 0.2) returns 120.0 instead of 80.0.",
        explorer_policy=_ExplorerScript(),
        patcher_policy=_PatcherScript(),
        verifier_policy=_VerifierScript(),
        hidden_eval_fn=hidden_eval,
    )

    assert b1_res.run_record.status == "passed"
    assert b1_res.run_record.resolved is True
    assert b1_res.attempts == 2  # Failed attempt 1 -> Verifier triggered retry -> Passed attempt 2!
    assert b1_res.budget_summary.total_tokens > 0
    assert b1_res.budget_summary.model_cost_usd > 0

    # Verify Verifier context had ZERO Patcher CoT leakage
    ver_dump = "\n".join(m["content"] for m in b1_res.verifier_compiled_messages)
    assert PATCHER_SECRET_COT not in ver_dump
    assert "return price * (1.0 - pct)" in ver_dump

    # Verify ContextManager measurable non-toy metrics on Explorer
    exp_metrics = b1_res.context_metrics[0]
    assert exp_metrics.role == "explorer"
    assert exp_metrics.masked_observations >= 2
    assert exp_metrics.offloaded_artifacts >= 1
    assert exp_metrics.recalled_artifacts == 1
    assert exp_metrics.compression_ratio > 0.35

    # Verify checkpoints & MCP audit edges recorded for W3 DependencyGraph
    b1_ckpts = store.list_checkpoints(b1_res.run_record.run_id)
    assert len(b1_ckpts) >= 10
    edges = store.list_tool_edges(b1_res.run_record.run_id)
    assert any(e.evidence_level == "symbol_ast" for e in edges)
    assert any(e.evidence_level == "explicit_artifact" for e in edges)
    assert any(e.evidence_level == "write_after_read" for e in edges)

    # --- Paired B0: single-agent baseline on identical task & budget limits ---
    class _SinglePolicy:
        def next_action(self, messages: list[dict[str, Any]], step_idx: int) -> AgentTurnProposal:
            if step_idx == 0:
                return AgentTurnProposal(
                    thought="fix discount directly",
                    command=(
                        f'"{sys.executable}" -c '
                        '"p=\'src/discount.py\'; s=open(p).read().replace(\'1.0 + pct\',\'1.0 - pct\'); open(p,\'w\').write(s)"'
                    ),
                    input_tokens=400,
                    output_tokens=60,
                    model_name="deepseek/deepseek-chat",
                )
            return AgentTurnProposal(
                thought="done", command=None, done=True, input_tokens=200, output_tokens=20, model_name="deepseek/deepseek-chat"
            )

    b0_runner = InstrumentedSWERunner(
        store=store,
        artifacts=arts,
        checkpoints=ckpts,
        budget=budget,
        sandbox=LocalSubprocessSandbox(repo_b0),
    )
    b0_res = b0_runner.run(
        task_id="pricing_001",
        repo="demo/pricing",
        issue_prompt="final_total(100.0, 0.2) returns 120.0 instead of 80.0.",
        policy=_SinglePolicy(),
        verify_fn=lambda sb: hidden_eval(sb.workdir),
    )
    assert b0_res.resolved is True
    b0_sum = budget.summary(b0_res.run_id)
    assert b0_sum.total_tokens < b1_res.budget_summary.total_tokens
