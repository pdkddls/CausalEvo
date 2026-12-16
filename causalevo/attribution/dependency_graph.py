from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from causalevo.core.schemas import Checkpoint, StepEvent, ToolAccessEdge
from causalevo.memory.store import SQLiteStore

# Explicit evidence-tier weights (Codex Review 4.1: file read != causal proof)
EVIDENCE_WEIGHTS: dict[str, float] = {
    "explicit_artifact": 1.00,
    "handoff_ref": 0.95,
    "write_after_read": 0.85,
    "read_after_write": 0.85,
    "symbol_ast": 0.75,
    "file_overlap": 0.50,
    "temporal_loop": 0.40,
    "temporal_adj": 0.20,
}

# Fixed, repo-agnostic feature order shared by Round 0 Heuristic & W4 Regularized Linear Ranker
RANKER_FEATURE_NAMES: list[str] = [
    "inv_dist_to_failure",
    "max_path_evidence",
    "out_degree_high_ev",
    "symptom_severity",
    "is_role_explorer",
    "is_role_patcher",
    "is_role_verifier",
    "relative_pos",
    "remaining_steps_frac",
]


@dataclass
class GraphNode:
    step_id: str
    step_idx: int
    role: str
    checkpoint_id: str | None
    action_type: str
    target_files: set[str] = field(default_factory=set)
    written_files: set[str] = field(default_factory=set)
    symbols: set[str] = field(default_factory=set)
    produced_artifacts: set[str] = field(default_factory=set)
    read_artifacts: set[str] = field(default_factory=set)
    symptom_tags: set[str] = field(default_factory=set)
    is_intervenable: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DependencyEdge:
    src_step_id: str
    dst_step_id: str
    edge_kind: str
    evidence_level: str
    weight: float
    detail: str = ""


@dataclass
class ExecutionDependencyGraph:
    """Tiered-evidence execution dependency graph (NOT an unproven causal graph)."""

    run_id: str
    branch_id: str
    nodes: dict[str, GraphNode]
    ordered_step_ids: list[str]
    edges: list[DependencyEdge]
    terminal_anchors: list[str]
    run_symptoms: set[str] = field(default_factory=set)

    def outgoing(self, step_id: str) -> list[DependencyEdge]:
        return [e for e in self.edges if e.src_step_id == step_id]

    def incoming(self, step_id: str) -> list[DependencyEdge]:
        return [e for e in self.edges if e.dst_step_id == step_id]

    def intervenable_nodes(self) -> list[GraphNode]:
        return [
            self.nodes[sid]
            for sid in self.ordered_step_ids
            if self.nodes[sid].is_intervenable and self.nodes[sid].checkpoint_id is not None
        ]

    def reverse_reachability(self) -> tuple[dict[str, int], dict[str, float]]:
        """Reverse BFS from online-visible terminal failure anchors -> (hop_distance, best_evidence_path)."""
        dist: dict[str, int] = {}
        best_ev: dict[str, float] = {}
        rev_adj: dict[str, list[DependencyEdge]] = {sid: [] for sid in self.nodes}
        for e in self.edges:
            if e.dst_step_id in rev_adj and e.src_step_id in self.nodes:
                rev_adj[e.dst_step_id].append(e)

        q: deque[str] = deque()
        for anc in self.terminal_anchors:
            if anc in self.nodes:
                dist[anc] = 0
                best_ev[anc] = 1.0
                q.append(anc)

        while q:
            cur = q.popleft()
            cur_d = dist[cur]
            cur_ev = best_ev[cur]
            for edge in rev_adj.get(cur, []):
                src = edge.src_step_id
                cand_ev = round(cur_ev * edge.weight, 4)
                if src not in dist:
                    dist[src] = cur_d + 1
                    best_ev[src] = cand_ev
                    q.append(src)
                else:
                    if cur_d + 1 < dist[src]:
                        dist[src] = cur_d + 1
                    if cand_ev > best_ev[src]:
                        best_ev[src] = cand_ev

        return dist, best_ev

    def extract_features(self) -> dict[str, dict[str, float]]:
        """Extract low-dimensional, repo-agnostic feature vectors for all intervenable nodes."""
        dist_map, ev_map = self.reverse_reachability()
        total_steps = max(1, len(self.ordered_step_ids))
        high_ev_levels = {"explicit_artifact", "handoff_ref", "write_after_read", "read_after_write", "symbol_ast"}

        features_by_step: dict[str, dict[str, float]] = {}
        for pos, sid in enumerate(self.ordered_step_ids):
            node = self.nodes[sid]
            if not node.is_intervenable or node.checkpoint_id is None:
                continue

            d = dist_map.get(sid)
            is_test_failure_detector = (
                node.role == "verifier"
                and ("TEST_FAILURE" in node.symptom_tags or sid in self.terminal_anchors)
                and "UNVERIFIED_PASS_CLAIM" not in node.symptom_tags
            )
            if is_test_failure_detector:
                # Failure-detector sink is the backtracking origin, NOT an upstream cause!
                inv_dist = 0.0
                max_ev = 0.0
            elif d is not None and d >= 1:
                inv_dist = 1.0 / float(d)
                max_ev = ev_map.get(sid, 0.0)
            elif d == 0:
                inv_dist = 1.0
                max_ev = ev_map.get(sid, 0.0)
            else:
                inv_dist = 0.0
                max_ev = 0.0
            out_high = sum(1 for e in self.outgoing(sid) if e.evidence_level in high_ev_levels)
            out_high_norm = min(1.0, out_high / 3.0)
            sym_sev = 0.0 if is_test_failure_detector else min(1.0, len(node.symptom_tags) / 2.0)
            rel_pos = pos / max(1, total_steps - 1)
            rem_frac = (total_steps - pos) / float(total_steps)

            features_by_step[sid] = {
                "inv_dist_to_failure": round(inv_dist, 4),
                "max_path_evidence": round(max_ev, 4),
                "out_degree_high_ev": round(out_high_norm, 4),
                "symptom_severity": round(sym_sev, 4),
                "is_role_explorer": 1.0 if node.role == "explorer" else 0.0,
                "is_role_patcher": 1.0 if node.role == "patcher" else 0.0,
                "is_role_verifier": 1.0 if node.role == "verifier" else 0.0,
                "relative_pos": round(rel_pos, 4),
                "remaining_steps_frac": round(rem_frac, 4),
            }
        return features_by_step


def build_execution_dependency_graph(
    store: SQLiteStore,
    run_id: str,
    *,
    branch_id: str | None = None,
) -> ExecutionDependencyGraph:
    """Construct an ExecutionDependencyGraph purely from persisted online-visible execution traces.

    NEVER reads hidden test traces or gold patches.
    """
    run_rec = store.get_run(run_id)
    effective_branch = branch_id or (run_rec.branch_id if run_rec is not None else "main")

    # Stitch full ancestor prefix for forked branches (e.g. FaultInjectionHarness or nested forks)
    # so the graph contains the COMPLETE trajectory [0 .. fork-1] + [fork .. end], not a truncated suffix!
    segments: list[tuple[str, str, int | None]] = [(run_id, effective_branch, None)]
    visited_runs: set[str] = {run_id}
    cur_run = run_rec
    running_cap: int | None = None
    while cur_run is not None and cur_run.parent_checkpoint_id:
        p_ckpt = store.get_checkpoint(cur_run.parent_checkpoint_id)
        if p_ckpt is None or p_ckpt.run_id in visited_runs:
            break
        parent_run = store.get_run(p_ckpt.run_id)
        if parent_run is None:
            break
        visited_runs.add(parent_run.run_id)
        running_cap = p_ckpt.step_idx if running_cap is None else min(running_cap, p_ckpt.step_idx)
        segments.append((parent_run.run_id, p_ckpt.branch_id, running_cap))
        cur_run = parent_run
    segments.reverse()

    steps: list[StepEvent] = []
    edges_by_step_key: dict[tuple[str, str, int], list[ToolAccessEdge]] = {}
    ckpt_by_id: dict[str, Checkpoint] = {}
    for seg_run_id, seg_branch_id, max_step_excl in segments:
        seg_steps = store.list_steps(seg_run_id, branch_id=seg_branch_id)
        seg_edges = store.list_tool_edges(seg_run_id, branch_id=seg_branch_id)
        for c in store.list_checkpoints(seg_run_id):
            ckpt_by_id[c.checkpoint_id] = c
        for st in seg_steps:
            if max_step_excl is None or st.step_idx < max_step_excl:
                steps.append(st)
        for te in seg_edges:
            if max_step_excl is None or te.step_idx < max_step_excl:
                edges_by_step_key.setdefault((seg_run_id, seg_branch_id, te.step_idx), []).append(te)

    nodes: dict[str, GraphNode] = {}
    ordered_ids: list[str] = []
    run_symptoms: set[str] = set()

    if run_rec is not None and run_rec.status == "budget_exhausted":
        run_symptoms.add("BUDGET_EXHAUSTED")

    any_effective_write = False
    any_pytest_run = False

    for st in steps:
        node = GraphNode(
            step_id=st.step_id,
            step_idx=st.step_idx,
            role=st.role,
            checkpoint_id=st.pre_checkpoint_id if st.pre_checkpoint_id in ckpt_by_id else None,
            action_type=st.action_type,
            symptom_tags=set(st.symptom_tags),
            is_intervenable=(st.pre_checkpoint_id in ckpt_by_id),
            metadata=dict(st.action_payload),
        )
        if st.artifact_handle is not None:
            node.produced_artifacts.add(st.artifact_handle.sha256)

        for te in edges_by_step_key.get((st.run_id, st.branch_id, st.step_idx), []):
            if te.target_path:
                node.target_files.add(te.target_path)
            if te.symbol_name:
                node.symbols.add(te.symbol_name)
            if te.artifact_sha256:
                if te.access_kind == "artifact_read":
                    node.read_artifacts.add(te.artifact_sha256)
                else:
                    node.produced_artifacts.add(te.artifact_sha256)
            if te.access_kind == "write" and te.succeeded:
                any_effective_write = True
                if te.target_path:
                    node.written_files.add(te.target_path)
            elif te.access_kind == "write_failed":
                node.symptom_tags.add("FAILED_WRITE_ATTEMPT")
                run_symptoms.add("FAILED_WRITE_ATTEMPT")
            elif te.access_kind == "denied":
                node.symptom_tags.add("PERMISSION_DENIED")
                run_symptoms.add("PERMISSION_DENIED")
            elif te.access_kind == "test" and te.allowed:
                any_pytest_run = True

        # Check step-level pytest failure or handoff symptoms (online-visible only!)
        if st.action_payload.get("tool_name") == "run_pytest":
            rc = st.action_payload.get("pytest_returncode")
            if rc is not None and rc != 0:
                node.symptom_tags.add("TEST_FAILURE")
                run_symptoms.add("TEST_FAILURE")

        if st.handoff_out and isinstance(st.handoff_out, dict):
            for tag in st.handoff_out.get("symptom_tags", []) or []:
                node.symptom_tags.add(str(tag))
                run_symptoms.add(str(tag))
            for fp in st.handoff_out.get("suspected_files", []) or []:
                node.target_files.add(str(fp))

        run_symptoms.update(node.symptom_tags)
        nodes[st.step_id] = node
        ordered_ids.append(st.step_id)

    if not any_effective_write and steps:
        run_symptoms.add("NO_EFFECTIVE_EDIT")
    if not any_pytest_run and steps:
        run_symptoms.add("VERIFICATION_MISSING")

    dep_edges: list[DependencyEdge] = []
    seen_edge_keys: set[tuple[str, str, str]] = set()

    def _add_edge(src: str, dst: str, kind: str, level: str, detail: str = "") -> None:
        if src == dst:
            return
        key = (src, dst, kind)
        if key in seen_edge_keys:
            return
        seen_edge_keys.add(key)
        dep_edges.append(
            DependencyEdge(
                src_step_id=src,
                dst_step_id=dst,
                edge_kind=kind,
                evidence_level=level,
                weight=EVIDENCE_WEIGHTS[level],
                detail=detail,
            )
        )

    # Track producers for explicit artifacts, file writes, file reads, AST symbols, and role handoffs
    artifact_producer: dict[str, str] = {}
    last_writer_by_file: dict[str, str] = {}
    last_reader_by_file: dict[str, str] = {}
    last_symbol_step_by_file: dict[str, str] = {}
    last_role_finish: dict[str, str] = {}
    last_step_of_role: dict[str, str] = {}
    prev_role: str | None = None

    for sid in ordered_ids:
        n = nodes[sid]
        entering_new_role = (prev_role != n.role)

        # 1. Explicit artifact reference edges (highest evidence)
        for sha in n.read_artifacts:
            prod = artifact_producer.get(sha)
            if prod:
                _add_edge(prod, sid, "artifact_ref", "explicit_artifact", f"sha={sha[:10]}")

        # 2. Cross-role structured handoff edges (enter the first step of the downstream role only,
        #    avoiding artificial out-degree fanout on *_finish nodes) & direct write-to-test edges.
        if entering_new_role:
            if n.role == "patcher" and "explorer" in last_role_finish:
                _add_edge(last_role_finish["explorer"], sid, "handoff_finding", "handoff_ref", "explorer->patcher")
            if n.role == "patcher" and "verifier" in last_role_finish:
                _add_edge(last_role_finish["verifier"], sid, "handoff_retry_diag", "handoff_ref", "verifier->patcher")
            if n.role == "verifier" and "patcher" in last_role_finish:
                _add_edge(last_role_finish["patcher"], sid, "handoff_patch", "handoff_ref", "patcher->verifier")
        # Every run_pytest execution directly tests the exact modified files written upstream (explicit artifact!)
        if n.metadata.get("tool_name") == "run_pytest":
            for fpath, writer_sid in last_writer_by_file.items():
                _add_edge(writer_sid, sid, "write_to_test", "explicit_artifact", fpath)

        # 3. File write-after-read / read-after-write / AST symbol / file overlap edges
        for fpath in n.written_files:
            if fpath in last_reader_by_file:
                _add_edge(last_reader_by_file[fpath], sid, "write_after_read", "write_after_read", fpath)
            if fpath in last_symbol_step_by_file:
                _add_edge(last_symbol_step_by_file[fpath], sid, "symbol_to_write", "symbol_ast", fpath)
            if fpath in last_writer_by_file:
                _add_edge(last_writer_by_file[fpath], sid, "write_after_write", "read_after_write", fpath)

        for fpath in n.target_files:
            if fpath in last_writer_by_file and fpath not in n.written_files:
                _add_edge(last_writer_by_file[fpath], sid, "read_after_write", "read_after_write", fpath)
            elif fpath in last_symbol_step_by_file and not n.symbols:
                _add_edge(last_symbol_step_by_file[fpath], sid, "symbol_overlap", "symbol_ast", fpath)
            elif fpath in last_reader_by_file and fpath not in n.written_files:
                _add_edge(last_reader_by_file[fpath], sid, "file_overlap", "file_overlap", fpath)

        # 4. Intra-role sequential / repeated-action loop edges
        prev_same = last_step_of_role.get(n.role)
        if prev_same is not None:
            if "REPEATED_ACTION" in n.symptom_tags:
                _add_edge(prev_same, sid, "repeated_loop", "temporal_loop", "repeated_action")
            else:
                _add_edge(prev_same, sid, "role_seq", "temporal_adj", n.role)

        # Update trackers AFTER linking incoming edges
        for sha in n.produced_artifacts:
            artifact_producer[sha] = sid
        for fpath in n.written_files:
            last_writer_by_file[fpath] = sid
        for fpath in n.target_files:
            if fpath not in n.written_files:
                last_reader_by_file[fpath] = sid
            if n.symbols:
                last_symbol_step_by_file[fpath] = sid
        if n.action_type.endswith("_finish"):
            last_role_finish[n.role] = sid
        last_step_of_role[n.role] = sid
        prev_role = n.role

    # Online-deployable terminal failure anchors (ZERO hidden test leakage!)
    anchors: list[str] = []
    for sid in reversed(ordered_ids):
        n = nodes[sid]
        if "TEST_FAILURE" in n.symptom_tags or "FAILED_WRITE_ATTEMPT" in n.symptom_tags or "UNVERIFIED_PASS_CLAIM" in n.symptom_tags:
            anchors.append(sid)
            if len(anchors) >= 2:
                break
    if not anchors and ordered_ids:
        anchors.append(ordered_ids[-1])

    return ExecutionDependencyGraph(
        run_id=run_id,
        branch_id=effective_branch,
        nodes=nodes,
        ordered_step_ids=ordered_ids,
        edges=dep_edges,
        terminal_anchors=anchors,
        run_symptoms=run_symptoms,
    )
