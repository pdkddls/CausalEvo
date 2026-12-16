from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from causalevo.attribution.dependency_graph import RANKER_FEATURE_NAMES
from causalevo.attribution.policy_evolver import PolicyEvolver
from causalevo.core.schemas import (
    BudgetLimits,
    PolicySnapshot,
    RecoveryRecord,
)
from causalevo.dashboard.server import create_dashboard_server
from causalevo.evaluation.budget import BudgetLedger
from causalevo.evaluation.task_suite import (
    get_default_benchmark_tasks,
    make_simulated_policy_factories,
    materialize_task_repo,
)
from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.controller import DeterministicController
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


def _http_get_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=10) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any]) -> tuple[int, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_w6_dashboard_api_graph_benchmark_and_rollback(tmp_path: Path) -> None:
    db_path = tmp_path / "causalevo_bench.db"
    report_path = tmp_path / "benchmark_report.json"

    store = SQLiteStore(db_path)
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    ckpts = CheckpointManager(store, arts, tmp_path / "branches")
    budget = BudgetLedger(store, limits=BudgetLimits(max_tokens=100_000, max_cost_usd=2.0))

    # Populate 1 real failing trajectory + recovery record + 3 policies (base, active v1, rejected v2)
    task = get_default_benchmark_tasks()[0]
    repo_dir, hidden_eval = materialize_task_repo(task, tmp_path)
    proxy = RoleMCPProxy(repo_dir=repo_dir, store=store, artifacts=arts)
    controller = DeterministicController(
        store=store, artifacts=arts, checkpoints=ckpts, budget=budget,
        mcp_proxy=proxy, repo_dir=repo_dir, max_patch_attempts=1,
    )
    exp_f, pat_f, ver_f = make_simulated_policy_factories(task)
    run_res = controller.run_task(
        task_id=task.task_id,
        repo=task.repo,
        issue_prompt=task.issue_prompt,
        explorer_policy=exp_f(),
        patcher_policy=pat_f(),
        verifier_policy=ver_f(),
        split="train",
        hidden_eval_fn=hidden_eval,
    )

    store.save_recovery_record(
        RecoveryRecord(
            record_id="rec_dash_1",
            task_id=task.task_id,
            repo=task.repo,
            run_id=run_res.run_record.run_id,
            checkpoint_id=store.list_checkpoints(run_res.run_record.run_id)[0].checkpoint_id,
            role="explorer",
            step_idx=0,
            state_hash="abc",
            split="train",
            purpose="offline_collection",
            marginal_inclusion_prob=0.5,
            control_pass_rate=0.0,
            treatment_pass_rate=1.0,
            raw_control_outcomes=[False],
            raw_treatment_outcomes=[True],
            hidden_eval_present=True,
            estimated_lift=1.0,
            cost_usd=0.001,
            label="PositiveEffect",
        )
    )

    evolver = PolicyEvolver(store)
    evolver.ensure_baseline_policy_registered()
    v1 = PolicySnapshot(
        policy_version="evolved_v1",
        parent_version="heuristic_v0",
        policy_type="regularized_linear",
        objective_mode="recovery_budget",
        feature_names=list(RANKER_FEATURE_NAMES),
        weights=[0.1, 0.2, 0.3, 0.4, 2.0, -1.0, 0.0, 0.0, 0.0],
        train_repos=[task.repo],
    )
    evolver.promote_with_gate(
        v1,
        live_incumbent_outcomes={"d1": False},
        live_candidate_outcomes={"d1": True},
    )
    v2_rej = PolicySnapshot(
        policy_version="rejected_v2",
        parent_version="evolved_v1",
        policy_type="regularized_linear",
        objective_mode="recovery_budget",
        feature_names=list(RANKER_FEATURE_NAMES),
        weights=[-1.0] * len(RANKER_FEATURE_NAMES),
        train_repos=[task.repo],
    )
    evolver.promote_with_gate(
        v2_rej,
        live_incumbent_outcomes={"d1": True},
        live_candidate_outcomes={"d1": False},
    )

    report_path.write_text(
        json.dumps({"experiment_id": "dash_test", "mode": "simulated", "heldout_method_summary": {}}),
        encoding="utf-8",
    )

    server = create_dashboard_server(db_path=db_path, report_path=report_path, port=0)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    try:
        # 1. HTML UI loads cleanly
        with urllib.request.urlopen(f"{base_url}/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "CausalEvo Observability" in html

        # 2. Overview, runs, dependency graph, recovery records, benchmark, policies
        ov = _http_get_json(f"{base_url}/api/overview")
        assert ov["active_policy_version"] == "evolved_v1"
        assert ov["n_recovery_records"] == 1
        assert ov["n_policies"] == 3

        runs = _http_get_json(f"{base_url}/api/runs?main_only=true")["runs"]
        assert len(runs) == 1
        rid = runs[0]["run_id"]

        graph = _http_get_json(f"{base_url}/api/runs/{rid}/graph")
        assert graph["graph_version"] == "v2"
        assert len(graph["nodes"]) >= 4
        assert len(graph["edges"]) >= 2

        recs = _http_get_json(f"{base_url}/api/recovery_records")["records"]
        assert len(recs) == 1 and recs[0]["label"] == "PositiveEffect"

        bench = _http_get_json(f"{base_url}/api/benchmark")
        assert bench["experiment_id"] == "dash_test"

        # 3. Rollback to never-activated `rejected_v2` MUST return HTTP 409 Conflict!
        status_rej, body_rej = _http_post_json(
            f"{base_url}/api/policies/rollback", {"policy_version": "rejected_v2"}
        )
        assert status_rej == 409
        assert "never published" in body_rej["error"]

        # 4. Rollback to published `heuristic_v0` succeeds with HTTP 200!
        status_ok, body_ok = _http_post_json(
            f"{base_url}/api/policies/rollback", {"policy_version": "heuristic_v0"}
        )
        assert status_ok == 200
        assert body_ok["active_policy_version"] == "heuristic_v0"
        assert store.get_active_policy().policy_version == "heuristic_v0"  # type: ignore[union-attr]
    finally:
        server.shutdown()
        server.server_close()
