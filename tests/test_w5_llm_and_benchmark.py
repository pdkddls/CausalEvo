from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from causalevo.attribution.dependency_graph import build_execution_dependency_graph
from causalevo.attribution.ranker import LLMJudgeRanker
from causalevo.core.schemas import BudgetLimits
from causalevo.evaluation.benchmark_runner import CrossRepoBenchmarkRunner
from causalevo.evaluation.budget import BudgetLedger
from causalevo.evaluation.task_suite import (
    get_default_benchmark_tasks,
    materialize_task_repo,
)
from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.controller import DeterministicController
from causalevo.runtime.llm_policy import (
    LLMConfig,
    OpenAICompatibleChatClient,
    OpenAIRolePolicy,
    load_llm_config_from_env,
    make_openai_llm_judge,
)
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


def test_load_llm_config_from_env_providers_and_missing_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for k in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "OPENROUTER_API_KEY", "OPENAI_BASE_URL", "CAUSALEVO_MODEL"):
        monkeypatch.delenv(k, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "CAUSALEVO_MODEL=deepseek/deepseek-chat\nDEEPSEEK_API_KEY=sk-test-123\n",
        encoding="utf-8",
    )
    cfg = load_llm_config_from_env(env_path=env_file)
    assert cfg.model_name == "deepseek/deepseek-chat"
    assert cfg.wire_model == "deepseek-chat"
    assert cfg.base_url == "https://api.deepseek.com/v1"
    assert cfg.api_key == "sk-test-123"

    # OpenRouter preserves provider prefix in wire_model
    or_cfg = LLMConfig(
        model_name="deepseek/deepseek-chat",
        api_key="sk-or",
        base_url="https://openrouter.ai/api/v1",
    )
    assert or_cfg.wire_model == "deepseek/deepseek-chat"

    # Missing API key raises RuntimeError
    empty_env = tmp_path / ".env.empty"
    empty_env.write_text("CAUSALEVO_MODEL=openai/gpt-4o-mini\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Missing API key"):
        load_llm_config_from_env(env_path=empty_env)


def test_openai_compatible_role_policy_and_judge_with_fake_transport(tmp_path: Path) -> None:
    """Tests OpenAICompatibleChatClient + OpenAIRolePolicy (3 roles) + make_openai_llm_judge
    end-to-end on a real git repo using a deterministic fake HTTP transport (zero network)."""
    task = get_default_benchmark_tasks()[0]  # billing_discount
    repo_dir, hidden_eval = materialize_task_repo(task, tmp_path)

    # Confirm external hidden test is strictly OUTSIDE repo_dir and initially FAILS
    assert not (repo_dir / "test_hidden.py").exists()
    assert hidden_eval(repo_dir) is False

    # Scripted OpenAI-compatible JSON responses (including cached_tokens & fenced JSON)
    scripted_responses: list[str] = [
        # Explorer turn 0: AST outline
        json.dumps(
            {
                "thought": "Check pricing.py AST",
                "done": False,
                "tool_name": "get_symbol_outline",
                "tool_args": {"path": "src/pricing.py"},
            }
        ),
        # Explorer turn 1: fenced JSON FindingPacket
        "```json\n"
        + json.dumps(
            {
                "thought": "Found > vs >= bug",
                "done": True,
                "finding": {
                    "suspected_files": ["src/pricing.py"],
                    "root_cause_hypothesis": "amount > 100.0 excludes 100.0",
                    "evidence": [{"path": "src/pricing.py", "start_line": 2, "end_line": 2, "symbol": "apply_discount"}],
                    "confidence": 0.95,
                },
            }
        )
        + "\n```",
        # Patcher turn 0: apply_file_edit
        json.dumps(
            {
                "thought": "Fix >= 100.0",
                "done": False,
                "tool_name": "apply_file_edit",
                "tool_args": {
                    "path": "src/pricing.py",
                    "old_text": "if amount > 100.0:",
                    "new_text": "if amount >= 100.0:",
                },
            }
        ),
        # Patcher turn 1: done
        json.dumps({"thought": "Edit done", "done": True, "patch_summary": "Fixed boundary >= 100.0"}),
        # Verifier turn 0: run_pytest
        json.dumps(
            {
                "thought": "Run pytest",
                "done": False,
                "tool_name": "run_pytest",
                "tool_args": {"target": task.public_test_path, "extra_args": "-q"},
            }
        ),
        # Verifier turn 1: pass verdict
        json.dumps(
            {
                "thought": "Tests pass",
                "done": True,
                "verdict": {
                    "decision": "pass",
                    "tests_passed": True,
                    "failure_diagnosis": "",
                    "symptom_tags": [],
                },
            }
        ),
    ]
    call_idx = 0

    def _fake_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
    ) -> dict[str, Any]:
        nonlocal call_idx
        assert url.endswith("/chat/completions")
        assert headers["Authorization"] == "Bearer sk-fake"
        assert payload["model"] == "deepseek-chat"
        content = scripted_responses[call_idx]
        call_idx += 1
        return {
            "choices": [{"message": {"content": content}}],
            "usage": {
                "prompt_tokens": 300,
                "completion_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 120},
            },
        }

    cfg = LLMConfig(
        model_name="deepseek/deepseek-chat",
        api_key="sk-fake",
        base_url="https://api.deepseek.com/v1",
    )
    client = OpenAICompatibleChatClient(cfg, transport_fn=_fake_transport)

    store = SQLiteStore(tmp_path / "db.sqlite")
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    ckpts = CheckpointManager(store, arts, tmp_path / "branches")
    budget = BudgetLedger(store, limits=BudgetLimits(max_tokens=50_000, max_cost_usd=1.0))
    proxy = RoleMCPProxy(repo_dir=repo_dir, store=store, artifacts=arts)
    controller = DeterministicController(
        store=store, artifacts=arts, checkpoints=ckpts, budget=budget,
        mcp_proxy=proxy, repo_dir=repo_dir, max_patch_attempts=1,
    )

    res = controller.run_task(
        task_id=task.task_id,
        repo=task.repo,
        issue_prompt=task.issue_prompt,
        explorer_policy=OpenAIRolePolicy(client, role="explorer"),
        patcher_policy=OpenAIRolePolicy(client, role="patcher"),
        verifier_policy=OpenAIRolePolicy(client, role="verifier"),
        hidden_eval_fn=hidden_eval,
    )
    assert res.run_record.resolved is True
    assert res.hidden_eval_passed is True
    assert res.budget_summary.cached_input_tokens == 6 * 120
    assert res.budget_summary.model_cost_usd > 0.0

    # Test make_openai_llm_judge + malformed JSON resilience
    def _judge_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
    ) -> dict[str, Any]:
        # Extract candidate IDs from user prompt
        user_msg = payload["messages"][-1]["content"]
        first_line = user_msg.splitlines()[1]
        cands = json.loads(first_line)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"ranked_step_ids": list(reversed(cands)), "rationale": "fake judge"}
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 400, "completion_tokens": 40},
        }

    judge_client = OpenAICompatibleChatClient(cfg, transport_fn=_judge_transport)
    graph = build_execution_dependency_graph(store, res.run_record.run_id)
    judge_ranker = LLMJudgeRanker(make_openai_llm_judge(judge_client), budget=budget)
    ranked = judge_ranker.rank(graph, billing_run_id="judge_bill_1")
    assert len(ranked) == len(graph.intervenable_nodes())
    assert judge_ranker.last_call_tokens == 440
    assert judge_ranker.last_call_cost_usd > 0.0


def test_w5_cross_repo_3split_benchmark_runner_and_reports(tmp_path: Path) -> None:
    """Runs a 6-task strictly disjoint 3-split benchmark (2 train, 2 dev, 2 heldout)
    verifying train -> dev Pareto & gate -> frozen heldout R0..R5 + report generation."""
    all_tasks = get_default_benchmark_tasks()
    # Select 2 train (1 explorer + 1 patcher? pick 2 explorer + 1 patcher = 3 train so learner sees explorer dominance!)
    # Plus 2 dev (org/sched_core) and 2 heldout (1 explorer + 1 patcher across unseen repos!)
    selected_ids = {
        "billing_discount",  # train, org/billing_core, explorer
        "text_slug",         # train, org/text_pipeline, explorer
        "text_tokenizer",    # train, org/text_pipeline, patcher
        "sched_window",      # dev,   org/sched_core, explorer
        "sched_backoff",     # dev,   org/sched_core, patcher
        "cache_lru",         # heldout, org/cache_kv, explorer
        "graph_topo",        # heldout, org/graph_ops, explorer
    }
    subset = [t for t in all_tasks if t.task_id in selected_ids]

    out_dir = tmp_path / "bench_out"
    runner = CrossRepoBenchmarkRunner(
        output_dir=out_dir,
        mode="simulated",
        tasks=subset,
        experiment_id="w5_test_bench",
        max_extra_cost_usd=0.05,
        max_extra_tokens=20_000,
        top_k=1,
        seed=42,
    )
    report = runner.run(lambda_grid=[0.0, 2.0], l2_alpha=0.25, collect_top_k=5)

    # 1. Strict 3-way repo disjointness
    assert set(report.train_repos).isdisjoint(report.dev_repos)
    assert set(report.train_repos).isdisjoint(report.heldout_repos)
    assert set(report.dev_repos).isdisjoint(report.heldout_repos)

    # 2. Promotion gate passed on dev_repos
    assert report.promotion_passed is True
    assert report.promoted_policy_version.startswith("evolved_rec_")

    # 3. Held-out unseen repos: R5_evolved_recovery_budget beats R0, R1, R3, R4 under strict top_k=1!
    r5 = report.heldout_method_summary["R5_evolved_recovery_budget"]["selected_recovery_rate"]
    r4 = report.heldout_method_summary["R4_dependency_graph_heuristic"]["selected_recovery_rate"]
    r1 = report.heldout_method_summary["R1_last_step"]["selected_recovery_rate"]
    r0 = report.heldout_method_summary["R0_global_retry"]["selected_recovery_rate"]
    assert r5 == 1.0
    assert r5 > r4
    assert r5 > r1
    assert r5 > r0

    # 4. Zero training-table leakage from dev/heldout online evals
    train_recs = runner.store.list_training_recovery_records(experiment_id="w5_test_bench")
    assert all(r.repo in set(report.train_repos) for r in train_recs)
    assert all(r.split == "train" and r.purpose == "offline_collection" for r in train_recs)

    # 5. Artifacts generated cleanly
    assert (out_dir / "benchmark_report.json").exists()
    assert (out_dir / "benchmark_summary.md").exists()
    assert (out_dir / "causalevo_bench.db").exists()
