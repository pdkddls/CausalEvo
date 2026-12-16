from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from causalevo.attribution.dependency_graph import (
    ExecutionDependencyGraph,
    GraphNode,
    build_execution_dependency_graph,
)
from causalevo.attribution.policy_evolver import PolicyEvolver
from causalevo.attribution.ranker import (
    LLMJudgeRanker,
    LastEffectiveWriteRanker,
    LastPatcherRanker,
)
from causalevo.core.schemas import BudgetLimits, RecoveryRecord
from causalevo.evaluation.benchmark_runner import (
    CrossRepoBenchmarkRunner,
    GlobalBudgetStopError,
)
from causalevo.evaluation.budget import BudgetLedger
from causalevo.evaluation.metrics import (
    RecoveryAttempt,
    TaskRecoveryOutcome,
    compute_end_to_end_resolution,
    compute_false_recovery_rate,
)
from causalevo.evaluation.task_suite import get_default_benchmark_tasks, materialize_task_repo
from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.context_manager import RoleContextCompiler
from causalevo.runtime.llm_policy import (
    LLMConfig,
    LLMHTTPError,
    LLMProtocolError,
    ModelCapabilities,
    OpenAICompatibleChatClient,
    OpenAIRolePolicy,
    UsageValidationError,
    infer_model_capabilities,
    load_llm_config_from_env,
    make_openai_llm_judge,
    preflight_check,
)
from causalevo.tracing.artifacts import ContentAddressedArtifactStore

_CLI_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_benchmark.py"
_CLI_SPEC = importlib.util.spec_from_file_location("run_benchmark_cli", _CLI_PATH)
assert _CLI_SPEC is not None and _CLI_SPEC.loader is not None
_CLI_MOD = importlib.util.module_from_spec(_CLI_SPEC)
_CLI_SPEC.loader.exec_module(_CLI_MOD)
EXIT_CONFIG_OR_PROTOCOL = _CLI_MOD.EXIT_CONFIG_OR_PROTOCOL
cli_main = _CLI_MOD.main


def _init_tiny_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


def test_p0_01_mcp_tool_json_schemas_injected_and_validated(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_tiny_repo(repo)
    store = SQLiteStore(tmp_path / "s.db")
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    proxy = RoleMCPProxy(repo_dir=repo, store=store, artifacts=arts)
    compiler = RoleContextCompiler()

    # 1. Context compiler injects exact MCP JSON parameter schemas into system prompt
    patcher_tools = proxy.list_allowed_tools("patcher")
    compiled = compiler.compile(
        role="patcher",
        issue_prompt="Fix add()",
        allowed_tool_specs=patcher_tools,
        working_turns=[],
    )
    sys_msg = compiled.messages[0]["content"]
    assert '"name":"apply_file_edit"' in sys_msg
    assert '"old_text"' in sys_msg and '"new_text"' in sys_msg and '"path"' in sys_msg
    assert '"additionalProperties":false' in sys_msg

    verifier_tools = proxy.list_allowed_tools("verifier")
    v_sys = compiler.compile(
        role="verifier",
        issue_prompt="Verify add()",
        allowed_tool_specs=verifier_tools,
        working_turns=[],
    ).messages[0]["content"]
    assert '"name":"run_pytest"' in v_sys
    assert '"target"' in v_sys and '"extra_args"' in v_sys

    # 2. Hallucinated arg names rejected structurally WITHOUT mutating file
    bad = proxy.call_tool(
        run_id="r1",
        step_idx=0,
        role="patcher",
        tool_name="apply_file_edit",
        arguments={"file_path": "src/app.py", "old_string": "a - b", "new_string": "a + b"},
    )
    assert bad.allowed is True
    assert bad.succeeded is False
    err = json.loads(bad.raw_output)
    assert err["error"] == "INVALID_TOOL_ARGUMENTS"
    assert set(err["missing"]) == {"path", "old_text", "new_text"}
    assert set(err["unexpected"]) == {"file_path", "old_string", "new_string"}
    assert "return a - b" in (repo / "src" / "app.py").read_text(encoding="utf-8")

    # 3. Wrong arg type (bool or str for int) rejected cleanly
    bad_type = proxy.call_tool(
        run_id="r1",
        step_idx=1,
        role="patcher",
        tool_name="read_file_lines",
        arguments={"path": "src/app.py", "start_line": True, "end_line": 10},
    )
    assert bad_type.allowed is True and bad_type.succeeded is False
    err_t = json.loads(bad_type.raw_output)
    assert err_t["error"] == "INVALID_TOOL_ARGUMENTS"
    assert any("start_line" in x for x in err_t["type_errors"])


def test_p0_02_03_04_strict_provider_keys_repr_and_capabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for k in (
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "DASHSCOPE_API_KEY",
        "OPENROUTER_API_KEY",
        "CAUSALEVO_CUSTOM_API_KEY",
        "OPENAI_BASE_URL",
        "DEEPSEEK_BASE_URL",
        "DASHSCOPE_BASE_URL",
        "OPENROUTER_BASE_URL",
        "CAUSALEVO_BASE_URL",
        "CAUSALEVO_MODEL",
        "CAUSALEVO_PROVIDER",
        "CAUSALEVO_WIRE_MODEL",
        "CAUSALEVO_JSON_MODE",
        "CAUSALEVO_SUPPORTS_TEMPERATURE",
        "CAUSALEVO_TOKEN_LIMIT_FIELD",
    ):
        monkeypatch.delenv(k, raising=False)

    # 1. Cross-provider key fallback is STRICTLY forbidden!
    env1 = tmp_path / ".env1"
    env1.write_text(
        "CAUSALEVO_MODEL=deepseek/deepseek-chat\nOPENAI_API_KEY=sk-openai-secret\nOPENAI_BASE_URL=https://hijack.example/v1\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        load_llm_config_from_env(env_path=env1)

    # 2. Global OPENAI_BASE_URL NEVER hijacks DeepSeek route; repr() hides api_key
    env2 = tmp_path / ".env2"
    env2.write_text(
        "CAUSALEVO_MODEL=deepseek/deepseek-chat\nDEEPSEEK_API_KEY=sk-ds-topsecret\nOPENAI_BASE_URL=https://hijack.example/v1\n",
        encoding="utf-8",
    )
    cfg = load_llm_config_from_env(env_path=env2)
    assert cfg.base_url == "https://api.deepseek.com/v1"
    assert cfg.wire_model == "deepseek-chat"
    assert "sk-ds-topsecret" not in repr(cfg)
    assert "sk-ds-topsecret" not in json.dumps(cfg.sanitized_summary())

    # 3. OpenRouter strips leading `openrouter/` prefix cleanly & preserves vendor/model
    env3 = tmp_path / ".env3"
    env3.write_text(
        "CAUSALEVO_MODEL=openrouter/deepseek/deepseek-chat\nOPENROUTER_API_KEY=sk-or-1\n",
        encoding="utf-8",
    )
    or_cfg = load_llm_config_from_env(env_path=env3)
    assert or_cfg.effective_provider == "openrouter"
    assert or_cfg.wire_model == "deepseek/deepseek-chat"

    # 4. Bare deepseek-reasoner routes to deepseek (NOT openai!) & infers reasoning capabilities
    env4 = tmp_path / ".env4"
    env4.write_text(
        "CAUSALEVO_MODEL=deepseek-reasoner\nDEEPSEEK_API_KEY=sk-ds-2\n",
        encoding="utf-8",
    )
    rs_cfg = load_llm_config_from_env(env_path=env4)
    assert rs_cfg.effective_provider == "deepseek"
    assert rs_cfg.effective_capabilities.supports_temperature is False
    assert rs_cfg.effective_capabilities.supports_json_object is False

    # 5. OpenAI o3-mini uses max_completion_tokens & omits temperature in payload
    o3_caps = infer_model_capabilities("openai", "o3-mini")
    assert o3_caps.token_limit_field == "max_completion_tokens"
    assert o3_caps.supports_temperature is False

    captured_payloads: list[dict[str, Any]] = []

    def _cap_transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        captured_payloads.append(payload)
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    o3_cfg = LLMConfig(model_name="openai/o3-mini", api_key="sk-x", base_url="https://api.openai.com/v1")
    preflight_check(OpenAICompatibleChatClient(o3_cfg, transport_fn=_cap_transport))
    assert "temperature" not in captured_payloads[0]
    assert "max_completion_tokens" in captured_payloads[0]
    assert "max_tokens" not in captured_payloads[0]

    # 6. Remote insecure http:// rejected
    with pytest.raises(ValueError, match="Insecure non-HTTPS"):
        LLMConfig(model_name="openai/gpt-4o-mini", api_key="sk-x", base_url="http://remote.example/v1")


def test_p0_05_06_07_and_p1_01_02_03_04_protocol_repair_usage_and_retries() -> None:
    compiler = RoleContextCompiler()
    compiled = compiler.compile(role="verifier", issue_prompt="Check", allowed_tool_specs=[], working_turns=[])

    # 1. P0-06 + P0-05: String "false" for done triggers controlled 1-shot repair & bills BOTH calls!
    replies = [
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "thought": "oops string bool",
                                "done": "false",
                                "tool_name": "run_pytest",
                                "tool_args": {"target": "tests"},
                            }
                        )
                    },
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        },
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "thought": "repaired strict bool",
                                "done": False,
                                "tool_name": "run_pytest",
                                "tool_args": {"target": "tests"},
                            }
                        )
                    },
                }
            ],
            "usage": {"prompt_tokens": 140, "completion_tokens": 25},
        },
    ]
    idx = 0

    def _repair_transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        nonlocal idx
        out = replies[idx]
        idx += 1
        return out

    cfg = LLMConfig(model_name="deepseek/deepseek-chat", api_key="sk-test", base_url="https://api.deepseek.com/v1")
    client = OpenAICompatibleChatClient(cfg, transport_fn=_repair_transport)
    dec = OpenAIRolePolicy(client, role="verifier").decide(compiled, local_turn=0)
    assert dec.done is False
    assert dec.tool_name == "run_pytest"
    assert dec.input_tokens == 240
    assert dec.output_tokens == 45
    assert idx == 2

    # 2. P1-02: finish_reason="length" triggers LLM_OUTPUT_TRUNCATED tag when repair also truncated
    def _trunc_transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        return {
            "choices": [{"finish_reason": "length", "message": {"content": '{"done": false, "tool_args": {'}}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 64},
        }

    trunc_dec = OpenAIRolePolicy(
        OpenAICompatibleChatClient(cfg, transport_fn=_trunc_transport), role="verifier", max_repair_attempts=1
    ).decide(compiled, local_turn=0)
    assert trunc_dec.done is True
    assert trunc_dec.verdict is not None
    assert trunc_dec.verdict.decision == "stop"
    assert "LLM_OUTPUT_TRUNCATED" in trunc_dec.verdict.symptom_tags
    assert trunc_dec.input_tokens == 160 and trunc_dec.output_tokens == 128

    # 3. P0-07: Missing usage raises UsageValidationError (never billed as 0 free tokens)
    def _no_usage_transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        return {"choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}]}

    with pytest.raises(UsageValidationError):
        preflight_check(OpenAICompatibleChatClient(cfg, transport_fn=_no_usage_transport))

    # 4. P1-01: HTTP 401 fails IMMEDIATELY (1 call, 0 retries), while HTTP 429 retries and recovers
    calls_401 = 0

    def _401_transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        nonlocal calls_401
        calls_401 += 1
        raise LLMHTTPError(401, "HTTP 401 unauthorized")

    with pytest.raises(LLMHTTPError) as exc_info:
        OpenAICompatibleChatClient(cfg, transport_fn=_401_transport, sleep_fn=lambda _: None).complete(
            [{"role": "user", "content": "hi"}]
        )
    assert exc_info.value.status_code == 401
    assert calls_401 == 1

    calls_429 = 0

    def _429_then_ok(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        nonlocal calls_429
        calls_429 += 1
        if calls_429 == 1:
            raise LLMHTTPError(429, "rate limited", retry_after=0.01)
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4},
        }

    res_ok = preflight_check(OpenAICompatibleChatClient(cfg, transport_fn=_429_then_ok, sleep_fn=lambda _: None))
    assert res_ok.ok is True
    assert calls_429 == 2

    # 5. P1-04: Hardened judge repairs string ranked_step_ids & preserves cached_input_tokens
    j_calls = 0

    def _judge_repair(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        nonlocal j_calls
        j_calls += 1
        assert "<UNTRUSTED_EXECUTION_TRACE>" in payload["messages"][1]["content"]
        if j_calls == 1:
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"ranked_step_ids": "s1"}'}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 50}},
            }
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": '{"ranked_step_ids": ["s2", "s1"], "rationale": "ok"}'}}],
            "usage": {"prompt_tokens": 250, "completion_tokens": 15, "prompt_tokens_details": {"cached_tokens": 80}},
        }

    judge_fn = make_openai_llm_judge(OpenAICompatibleChatClient(cfg, transport_fn=_judge_repair))
    j_out = judge_fn("trace text", ["s1", "s2"])
    assert j_out.ranked_step_ids == ["s2", "s1"]
    assert j_out.input_tokens == 450
    assert j_out.cached_input_tokens == 130
    assert j_out.output_tokens == 25


def test_strong_baselines_false_recovery_and_cli_conflict_guards() -> None:
    # 1. LastEffectiveWriteRanker & LastPatcherRanker orderings
    n0 = GraphNode(step_id="s0", step_idx=0, role="explorer", checkpoint_id="c0", action_type="mcp_tool")
    n1 = GraphNode(step_id="s1", step_idx=1, role="patcher", checkpoint_id="c1", action_type="mcp_tool", written_files={"src/a.py"})
    n2 = GraphNode(step_id="s2", step_idx=2, role="patcher", checkpoint_id="c2", action_type="patcher_finish")
    n3 = GraphNode(step_id="s3", step_idx=3, role="verifier", checkpoint_id="c3", action_type="mcp_tool")
    g = ExecutionDependencyGraph(
        run_id="r",
        branch_id="main",
        nodes={"s0": n0, "s1": n1, "s2": n2, "s3": n3},
        ordered_step_ids=["s0", "s1", "s2", "s3"],
        edges=[],
        terminal_anchors=["s3"],
    )
    assert LastEffectiveWriteRanker().rank(g)[0].step_id == "s1"
    assert LastPatcherRanker().rank(g)[0].step_id == "s2"

    # 2. False Recovery Rate & End-to-End Resolution metrics
    outcomes = [
        TaskRecoveryOutcome(
            task_id="t1",
            method="M",
            selected_recovered=True,
            oracle_recovered=True,
            extra_cost_usd=0.01,
            extra_tokens=100,
            attempts=(RecoveryAttempt(0, "s1", 0.01, 100, True, True, True),),
            termination_reason="public_selected",
        ),
        TaskRecoveryOutcome(
            task_id="t2",
            method="M",
            selected_recovered=False,
            oracle_recovered=False,
            extra_cost_usd=0.01,
            extra_tokens=100,
            attempts=(RecoveryAttempt(0, "s2", 0.01, 100, True, False, True),),
            termination_reason="public_selected",
        ),
        TaskRecoveryOutcome(
            task_id="t3",
            method="M",
            selected_recovered=False,
            oracle_recovered=False,
            extra_cost_usd=0.01,
            extra_tokens=100,
            attempts=(RecoveryAttempt(0, "s3", 0.01, 100, False, False, False),),
            termination_reason="exhausted_candidates",
        ),
    ]
    fr = compute_false_recovery_rate(outcomes)
    assert fr.n_public_selected == 2
    assert fr.n_false_recoveries == 1
    assert fr.false_recovery_rate == 0.5

    e2e = compute_end_to_end_resolution(total_tasks=5, b1_resolved=2, recovery_outcomes=outcomes)
    assert e2e.b1_resolution_rate == 0.4
    assert e2e.conditional_recovery_rate == pytest.approx(1 / 3, abs=1e-4)
    assert e2e.end_to_end_resolution_rate == 0.6

    # Zero failures -> conditional_recovery_rate is None (N/A), NEVER 0.0!
    e2e_zero = compute_end_to_end_resolution(total_tasks=4, b1_resolved=4, recovery_outcomes=[])
    assert e2e_zero.conditional_recovery_rate is None
    assert e2e_zero.end_to_end_resolution_rate == 1.0
    assert compute_false_recovery_rate([]).false_recovery_rate is None

    # 3. CLI flag conflicts rejected cleanly with exit code 2
    assert cli_main(["--mode", "simulated", "--live-smoke"]) == EXIT_CONFIG_OR_PROTOCOL
    assert cli_main(["--mode", "simulated", "--live-preflight"]) == EXIT_CONFIG_OR_PROTOCOL


def test_benchmark_empty_failure_set_safety_and_global_cost_stoploss(tmp_path: Path) -> None:
    """When B1 resolves 100% of tasks on train/dev/heldout, runner must NOT crash,
    must NOT promote a policy, and must report N/A (None) conditional recovery + 100% E2E."""
    subset = [
        t
        for t in get_default_benchmark_tasks()
        if t.task_id in {"billing_discount", "sched_window", "cache_lru"}
    ]

    # Case A: All B1 pass (simulate via monkeypatching _run_initial_split -> [])
    runner_empty = CrossRepoBenchmarkRunner(
        output_dir=tmp_path / "all_pass",
        mode="simulated",
        tasks=subset,
        experiment_id="w5_5_all_pass",
    )
    runner_empty._run_initial_split = lambda split_tasks: []  # type: ignore[method-assign]
    rep = runner_empty.run(lambda_grid=[0.0, 2.0])
    assert rep.evolution_status == "skipped_insufficient_train_data"
    assert rep.heldout_status == "skipped_no_failures"
    assert rep.promotion_passed is False
    assert rep.selected_lambda is None
    assert rep.dev_pareto_frontier == []
    assert rep.paired_comparisons == []
    assert rep.heldout_recovery_curves == {}
    r5 = rep.heldout_method_summary["R5_evolved_recovery_budget"]
    assert r5["selected_recovery_rate"] is None
    assert r5["end_to_end_resolution_rate"] == 1.0
    assert r5["false_recovery_rate"] is None
    md = (tmp_path / "all_pass" / "benchmark_summary.md").read_text(encoding="utf-8")
    assert "| N/A |" in md

    # Case B: Global cost stop-loss triggers cleanly before burning unbounded budget
    runner_cap = CrossRepoBenchmarkRunner(
        output_dir=tmp_path / "cap_stop",
        mode="simulated",
        tasks=subset,
        experiment_id="w5_5_cap",
        max_total_cost_usd=1e-6,
    )
    with pytest.raises(GlobalBudgetStopError):
        runner_cap.run(lambda_grid=[0.0])


def test_policy_evolver_no_ips_ablation_flag(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "ev.db")
    ev = PolicyEvolver(store, min_train_records=4)
    recs = [
        RecoveryRecord(
            record_id=f"r{i}",
            task_id="t1",
            repo="org/a",
            run_id="run1",
            checkpoint_id=f"c{i}",
            state_hash=f"hash_{i}",
            role="explorer" if i < 2 else "patcher",
            step_idx=i,
            split="train",
            purpose="offline_collection",
            experiment_id="exp1",
            marginal_inclusion_prob=0.1 if i == 0 else 0.9,
            treatment_pass_rate=1.0 if i < 2 else 0.0,
            raw_treatment_outcomes=[i < 2],
            cost_usd=0.01,
            hidden_eval_present=True,
            label="Recovered" if i < 2 else "Inconclusive",
            graph_features={
                "inv_dist_to_failure": 0.5,
                "max_path_evidence": 0.8 if i < 2 else 0.2,
                "out_degree_high_ev": 0.3,
                "symptom_severity": 0.0,
                "is_role_explorer": 1.0 if i < 2 else 0.0,
                "is_role_patcher": 0.0 if i < 2 else 1.0,
                "is_role_verifier": 0.0,
                "relative_pos": 0.2 * i,
                "remaining_steps_frac": 1.0 - 0.2 * i,
            },
        )
        for i in range(4)
    ]
    for r in recs:
        store.save_recovery_record(r)

    w_ips = ev.compute_sample_weights_detailed(recs, use_ips=True)
    w_no_ips = ev.compute_sample_weights_detailed(recs, use_ips=False)
    assert w_ips.weights[0] > w_ips.weights[1]
    assert all(abs(w - 1.0) < 1e-9 for w in w_no_ips.weights)

    pol = ev.fit_candidate_policy(
        policy_version="no_ips_v1",
        experiment_id="exp1",
        use_ips=False,
    )
    assert pol.metrics["use_ips"] is False
