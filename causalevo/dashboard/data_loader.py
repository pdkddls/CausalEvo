from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from causalevo.attribution.dependency_graph import (
    RANKER_FEATURE_NAMES,
    build_execution_dependency_graph,
)
from causalevo.attribution.policy_evolver import PolicyEvolver
from causalevo.memory.store import SQLiteStore


class DashboardDataService:
    """Read-only trace/graph/benchmark query layer + audited policy rollback endpoint."""

    def __init__(self, *, db_path: Path, report_path: Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.report_path = Path(report_path) if report_path else self.db_path.parent / "benchmark_report.json"
        self.store = SQLiteStore(self.db_path)
        self.evolver = PolicyEvolver(self.store)

    def get_benchmark_report(self) -> dict[str, Any] | None:
        if not self.report_path.exists():
            return None
        return json.loads(self.report_path.read_text(encoding="utf-8"))

    def get_overview(self) -> dict[str, Any]:
        runs = self.store.list_runs()
        recs = self.store.list_recovery_records()
        policies = self.store.list_policies()
        active = self.store.get_active_policy()
        report = self.get_benchmark_report()

        label_counts: dict[str, int] = {}
        for r in recs:
            label_counts[r.label] = label_counts.get(r.label, 0) + 1

        return {
            "db_path": str(self.db_path),
            "n_runs": len(runs),
            "n_main_runs": sum(1 for r in runs if r.branch_id == "main"),
            "n_forked_runs": sum(1 for r in runs if r.branch_id != "main"),
            "n_recovery_records": len(recs),
            "recovery_label_counts": label_counts,
            "n_policies": len(policies),
            "active_policy_version": active.policy_version if active else None,
            "has_benchmark_report": report is not None,
            "experiment_id": report.get("experiment_id") if report else None,
            "mode": report.get("mode") if report else None,
        }

    def list_runs(self, *, main_only: bool = False) -> list[dict[str, Any]]:
        runs = self.store.list_runs()
        out: list[dict[str, Any]] = []
        for r in runs:
            if main_only and r.branch_id != "main":
                continue
            entries = self.store.list_budget_entries(r.run_id)
            tot_tok = sum(e.input_tokens + e.output_tokens for e in entries)
            tot_usd = sum(e.model_cost_usd for e in entries)
            steps = self.store.list_steps(r.run_id, branch_id=r.branch_id)
            out.append(
                {
                    "run_id": r.run_id,
                    "root_run_id": r.root_run_id,
                    "branch_id": r.branch_id,
                    "parent_checkpoint_id": r.parent_checkpoint_id,
                    "task_id": r.task_id,
                    "repo": r.repo,
                    "split": r.split,
                    "mode": r.mode,
                    "policy_version": r.policy_version,
                    "status": r.status,
                    "resolved": r.resolved,
                    "n_steps": len(steps),
                    "total_tokens": tot_tok,
                    "model_cost_usd": round(tot_usd, 8),
                    "started_at": r.started_at,
                }
            )
        return out

    def get_run_graph(self, run_id: str) -> dict[str, Any]:
        run_rec = self.store.get_run(run_id)
        if run_rec is None:
            raise KeyError(f"Run not found: {run_id}")
        graph = build_execution_dependency_graph(self.store, run_id, branch_id=run_rec.branch_id)
        dist_map, ev_map = graph.reverse_reachability()
        feats = graph.extract_features()

        nodes_json: list[dict[str, Any]] = []
        for pos, sid in enumerate(graph.ordered_step_ids):
            n = graph.nodes[sid]
            nodes_json.append(
                {
                    "step_id": n.step_id,
                    "pos": pos,
                    "step_idx": n.step_idx,
                    "role": n.role,
                    "action_type": n.action_type,
                    "tool_name": n.metadata.get("tool_name"),
                    "checkpoint_id": n.checkpoint_id,
                    "is_intervenable": n.is_intervenable,
                    "is_anchor": sid in graph.terminal_anchors,
                    "dist_to_anchor": dist_map.get(sid),
                    "max_path_evidence": round(ev_map.get(sid, 0.0), 4),
                    "written_files": sorted(n.written_files),
                    "read_files": sorted(n.read_files),
                    "failed_files": sorted(n.failed_files),
                    "symptom_tags": sorted(n.symptom_tags),
                    "features": feats.get(sid, {}),
                    "observation_summary": n.observation_summary[:300],
                }
            )

        edges_json = [
            {
                "src_step_id": e.src_step_id,
                "dst_step_id": e.dst_step_id,
                "edge_kind": e.edge_kind,
                "evidence_level": e.evidence_level,
                "weight": e.weight,
                "detail": e.detail,
            }
            for e in graph.edges
        ]

        return {
            "run_id": graph.run_id,
            "branch_id": graph.branch_id,
            "task_id": run_rec.task_id,
            "repo": run_rec.repo,
            "status": run_rec.status,
            "resolved": run_rec.resolved,
            "graph_version": graph.graph_version,
            "feature_names": list(RANKER_FEATURE_NAMES),
            "terminal_anchors": list(graph.terminal_anchors),
            "run_symptoms": sorted(graph.run_symptoms),
            "nodes": nodes_json,
            "edges": edges_json,
        }

    def list_recovery_records(self) -> list[dict[str, Any]]:
        recs = self.store.list_recovery_records()
        return [
            {
                "record_id": r.record_id,
                "task_id": r.task_id,
                "repo": r.repo,
                "run_id": r.run_id,
                "checkpoint_id": r.checkpoint_id,
                "role": r.role,
                "step_idx": r.step_idx,
                "split": r.split,
                "purpose": r.purpose,
                "experiment_id": r.experiment_id,
                "intervention_type": r.intervention_type,
                "marginal_inclusion_prob": round(r.marginal_inclusion_prob, 6),
                "step_conditional_propensity": round(r.step_conditional_propensity, 6),
                "is_exploration": r.is_exploration,
                "control_pass_rate": r.control_pass_rate,
                "treatment_pass_rate": r.treatment_pass_rate,
                "estimated_lift": r.estimated_lift,
                "cost_usd": r.cost_usd,
                "label": r.label,
                "policy_version": r.policy_version,
                "original_action": r.original_action,
                "alternative_action": r.alternative_action,
                "created_at": r.created_at,
            }
            for r in recs
        ]

    def list_policies(self) -> list[dict[str, Any]]:
        policies = self.store.list_policies()
        # Query was_activated directly so UI knows which versions are legitimately rollback-eligible
        was_act: dict[str, bool] = {}
        with self.store._connect() as conn:
            for row in conn.execute("SELECT policy_version, was_activated FROM policy_snapshots").fetchall():
                was_act[row["policy_version"]] = bool(row["was_activated"])

        out: list[dict[str, Any]] = []
        for p in policies:
            out.append(
                {
                    "policy_version": p.policy_version,
                    "parent_version": p.parent_version,
                    "policy_type": p.policy_type,
                    "objective_mode": p.objective_mode,
                    "feature_names": p.feature_names,
                    "weights": p.weights,
                    "intercept": p.intercept,
                    "control_weights": p.control_weights,
                    "control_intercept": p.control_intercept,
                    "cost_weights": p.cost_weights,
                    "cost_intercept": p.cost_intercept,
                    "cost_lambda": p.cost_lambda,
                    "l2_alpha": p.l2_alpha,
                    "train_repos": p.train_repos,
                    "n_train_records": len(p.train_record_ids),
                    "metrics": p.metrics,
                    "is_active": p.is_active,
                    "was_activated": was_act.get(p.policy_version, False),
                    "created_at": p.created_at,
                }
            )
        return out

    def rollback_policy(self, policy_version: str) -> dict[str, Any]:
        restored = self.evolver.rollback_to(policy_version, require_previously_activated=True)
        return {
            "status": "ok",
            "active_policy_version": restored.policy_version,
            "parent_version": restored.parent_version,
            "objective_mode": restored.objective_mode,
        }
