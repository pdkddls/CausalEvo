from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from causalevo.core.schemas import BudgetLimits
from causalevo.evaluation.budget import BudgetLedger
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.miniswe_adapter import (
    AgentTurnProposal,
    InstrumentedSWERunner,
    MiniSWEModelPolicy,
)
from causalevo.runtime.sandbox import LocalSubprocessSandbox
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


class _ScriptedPolicy:
    def __init__(self, proposals: list[AgentTurnProposal]) -> None:
        self._proposals = proposals

    def next_action(self, messages: list[dict[str, Any]], step_idx: int) -> AgentTurnProposal:
        return self._proposals[min(step_idx, len(self._proposals) - 1)]


def test_instrumented_runner_captures_pre_action_checkpoints_and_forks_to_pass(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "app.py").write_text("def mul(a, b):\n    return a + b\n", encoding="utf-8")
    (repo / "test_app.py").write_text(
        "from app import mul\ndef test_mul():\n    assert mul(3, 4) == 12\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    store = SQLiteStore(tmp_path / "db.sqlite")
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    ckpts = CheckpointManager(store, arts, tmp_path / "branches")
    budget = BudgetLedger(store, limits=BudgetLimits(max_tokens=50000, max_cost_usd=1.0))

    # Original failing run: step 0 reads file, step 1 writes WRONG patch, step 2 finishes
    bad_policy = _ScriptedPolicy(
        [
            AgentTurnProposal(thought="inspect", command=f'"{sys.executable}" -c "print(open(\'app.py\').read())"', input_tokens=200, output_tokens=40, model_name="deepseek/deepseek-chat"),
            AgentTurnProposal(thought="bad edit", command=f'"{sys.executable}" -c "open(\'app.py\',\'w\').write(\'def mul(a, b):\\n    return a - b\\n\')"', input_tokens=300, output_tokens=50, model_name="deepseek/deepseek-chat"),
            AgentTurnProposal(thought="done", command=None, done=True, input_tokens=100, output_tokens=20, model_name="deepseek/deepseek-chat"),
        ]
    )

    def verify(sb: LocalSubprocessSandbox) -> bool:
        return sb.execute(f'"{sys.executable}" -m pytest -q').returncode == 0

    runner = InstrumentedSWERunner(
        store=store,
        artifacts=arts,
        checkpoints=ckpts,
        budget=budget,
        sandbox=LocalSubprocessSandbox(repo),
    )
    orig = runner.run(
        task_id="demo_mul",
        repo="demo/mul",
        issue_prompt="Fix mul()",
        policy=bad_policy,
        verify_fn=verify,
    )
    assert orig.status == "failed"
    assert orig.resolved is False

    # Now fork from S_{0} (checkpoint captured strictly BEFORE bad edit step_idx=1!)
    run_ckpts = store.list_checkpoints(orig.run_id)
    assert len(run_ckpts) == 3
    ckpt_before_bad_edit = run_ckpts[1]
    assert ckpt_before_bad_edit.step_idx == 1

    branch = ckpts.restore_to_branch(ckpt_before_bad_edit.checkpoint_id)
    try:
        # Verify restored branch has ORIGINAL buggy file (a + b), NOT bad edit (a - b)!
        assert "return a + b" in (branch.branch_dir / "app.py").read_text(encoding="utf-8")

        # Counterfactual continuation: substitute step 1 with CORRECT edit!
        fix_policy = _ScriptedPolicy(
            [
                AgentTurnProposal(thought="unused", command=None, done=True),
                AgentTurnProposal(thought="good edit", command=f'"{sys.executable}" -c "open(\'app.py\',\'w\').write(\'def mul(a, b):\\n    return a * b\\n\')"', input_tokens=280, output_tokens=45, model_name="deepseek/deepseek-chat"),
                AgentTurnProposal(thought="done", command=None, done=True, input_tokens=90, output_tokens=15, model_name="deepseek/deepseek-chat"),
            ]
        )
        fork_runner = InstrumentedSWERunner(
            store=store,
            artifacts=arts,
            checkpoints=ckpts,
            budget=budget,
            sandbox=LocalSubprocessSandbox(branch.branch_dir),
        )
        recovered = fork_runner.run(
            task_id="demo_mul",
            repo="demo/mul",
            issue_prompt="Fix mul()",
            policy=fix_policy,
            start_step_idx=1,
            initial_messages=ckpt_before_bad_edit.message_prefix,
            initial_artifact_hashes=ckpt_before_bad_edit.artifact_hashes,
            parent_checkpoint_id=ckpt_before_bad_edit.checkpoint_id,
            mode="counterfactual_fork",
            phase="intervention",
            verify_fn=verify,
        )
        assert recovered.status == "passed", f"Fork failed: {recovered.metadata}"
        assert recovered.resolved is True
        # Original repo still untouched on disk
        assert "return a - b" in (repo / "app.py").read_text(encoding="utf-8")
    finally:
        branch.cleanup()


def test_miniswe_v2_model_policy_contract() -> None:
    class _FakeMiniSWEv2Model:
        def query(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
            assert messages[0]["role"] == "system"
            return {
                "role": "assistant",
                "content": "Let me inspect git status",
                "extra": {
                    "actions": [{"command": "git status -s"}],
                    "cost": 0.0012,
                    "response": {
                        "usage": {
                            "prompt_tokens": 500,
                            "completion_tokens": 60,
                            "prompt_tokens_details": {"cached_tokens": 120},
                        }
                    },
                },
            }

    policy = MiniSWEModelPolicy(_FakeMiniSWEv2Model(), model_name="deepseek/deepseek-chat")
    prop = policy.next_action([{"role": "user", "content": "check repo"}], step_idx=0)
    assert prop.command == "git status -s"
    assert prop.done is False
    assert prop.input_tokens == 500
    assert prop.cached_input_tokens == 120
    assert prop.output_tokens == 60
    assert prop.reported_cost_usd == 0.0012
