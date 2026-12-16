from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from causalevo.core.schemas import Checkpoint, StepEvent, ToolAccessEdge
from causalevo.memory.store import SQLiteStore

GRAPH_SCHEMA_VERSION = "v2"

# Explicit evidence-tier weights (Codex Review 4.1 + W3.5 Chunk A hardening)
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

HIGH_EVIDENCE_LEVELS: frozenset[str] = frozenset(
    {"explicit_artifact", "handoff_ref", "write_after_read", "read_after_write", "symbol_ast"}
)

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
    read_files: set[str] = field(default_factory=set)
    written_files: set[str] = field(default_factory=set)
    failed_files: set[str] = field(default_factory=set)
    suspected_files: set[str] = field(default_factory=set)
    symbol_files: set[str] = field(default_factory=set)
    symbols: set[str] = field(default_factory=set)
    produced_artifacts: set[str] = field(default_factory=set)
    read_artifacts: set[str] = field(default_factory=set)
    symptom_tags: set[str] = field(default_factory=set)
    is_intervenable: bool = True
    observation_summary: str = ""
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
    """Tiered-evidence execution dependency DAG (NOT an unproven causal graph)."""

    run_id: str
    branch_id: str
    nodes: dict[str, GraphNode]
    ordered_step_ids: list[str]
    edges: list[DependencyEdge]
    terminal_anchors: list[str]
    run_symptoms: set[str] = field(default_factory=set)
    graph_version: str = GRAPH_SCHEMA_VERSION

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
        """Compute exact (shortest_hop_distance, max_product_evidence_path) from terminal anchors.

        W3.5 Codex P0-01 Fix:
        - `dist`: exact unweighted multi-source reverse BFS.
        - `best_ev`: exact max-product path via reverse topological DP on DAG (with cycle-safe
          fixed-point relaxation fallback for manually constructed graphs), preserving full float
          precision without intermediate rounding or edge-order dependence.
        """
        dist: dict[str, int] = {}
        rev_adj: dict[str, list[DependencyEdge]] = {sid: [] for sid in self.nodes}
        out_adj: dict[str, list[DependencyEdge]] = {sid: [] for sid in self.nodes}
        for e in self.edges:
            if e.dst_step_id in rev_adj and e.src_step_id in out_adj:
                rev_adj[e.dst_step_id].append(e)
                out_adj[e.src_step_id].append(e)

        # 1. Exact shortest hop distance (multi-source reverse BFS)
        q: deque[str] = deque()
        valid_anchors = [anc for anc in self.terminal_anchors if anc in self.nodes]
        for anc in valid_anchors:
            if anc not in dist:
                dist[anc] = 0
                q.append(anc)

        while q:
            cur = q.popleft()
            cur_d = dist[cur]
            for edge in rev_adj.get(cur, []):
                src = edge.src_step_id
                if src not in dist:
                    dist[src] = cur_d + 1
                    q.append(src)

        # 2. Exact max-product evidence path (reverse DP over topological order if DAG)
        best_ev: dict[str, float] = {anc: 1.0 for anc in valid_anchors}
        pos_map = {sid: idx for idx, sid in enumerate(self.ordered_step_ids)}
        is_ordered_dag = all(
            pos_map.get(e.src_step_id, -1) < pos_map.get(e.dst_step_id, -1)
            for e in self.edges
            if e.src_step_id in pos_map and e.dst_step_id in pos_map
        )

        if is_ordered_dag:
            for sid in reversed(self.ordered_step_ids):
                best = best_ev.get(sid, 0.0)
                for edge in out_adj.get(sid, []):
                    dst_ev = best_ev.get(edge.dst_step_id)
                    if dst_ev is not None:
                        cand = dst_ev * edge.weight
                        if cand > best:
                            best = cand
                if best > 0.0:
                    best_ev[sid] = best
        else:
            # General relaxation fallback (handles arbitrary edge order / non-ordered graphs)
            for _ in range(len(self.nodes)):
                changed = False
                for e in self.edges:
                    dst_ev = best_ev.get(e.dst_step_id)
                    if dst_ev is None:
                        continue
                    cand = dst_ev * e.weight
                    if cand > best_ev.get(e.src_step_id, 0.0) + 1e-15:
                        best_ev[e.src_step_id] = cand
                        changed = True
                if not changed:
                    break

        return dist, best_ev

    @staticmethod
    def _is_pure_test_failure_observer(node: GraphNode) -> bool:
        """Pure test-execution observation node (tool_name=='run_pytest' returning non-zero).

        W3.5 Codex P1-10 Fix:
        - Bound to actual `run_pytest` observation step regardless of role, NOT to `verifier` role
          in general. `verifier_finish` decision nodes (which may falsely claim pass or wrongly stop)
          are NEVER masked out as pure observers.
        """
        return (
            node.metadata.get("tool_name") == "run_pytest"
            and "TEST_FAILURE" in node.symptom_tags
            and "PERMISSION_DENIED" not in node.symptom_tags
        )

    def extract_features(self) -> dict[str, dict[str, float]]:
        """Extract low-dimensional, repo-agnostic feature vectors for all intervenable nodes (O(V+E))."""
        dist_map, ev_map = self.reverse_reachability()
        total_steps = max(1, len(self.ordered_step_ids))

        # Pre-index outgoing high-evidence DISTINCT target nodes (fixes O(VE) & double counting)
        high_ev_targets: dict[str, set[str]] = {sid: set() for sid in self.nodes}
        for e in self.edges:
            if e.evidence_level in HIGH_EVIDENCE_LEVELS and e.src_step_id in high_ev_targets:
                high_ev_targets[e.src_step_id].add(e.dst_step_id)

        features_by_step: dict[str, dict[str, float]] = {}
        for pos, sid in enumerate(self.ordered_step_ids):
            node = self.nodes[sid]
            if not node.is_intervenable or node.checkpoint_id is None:
                continue

            d = dist_map.get(sid)
            is_observer = self._is_pure_test_failure_observer(node)
            if is_observer:
                # Pure test-execution observer is the backtracking origin, not an upstream code edit.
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

            out_high = len(high_ev_targets.get(sid, set()))
            out_high_norm = min(1.0, out_high / 3.0)
            sym_sev = 0.0 if is_observer else min(1.0, len(node.symptom_tags) / 2.0)
            rel_pos = pos / max(1, total_steps - 1)
            rem_frac = (total_steps - pos) / float(total_steps)

            features_by_step[sid] = {
                "inv_dist_to_failure": round(inv_dist, 6),
                "max_path_evidence": round(max_ev, 6),
                "out_degree_high_ev": round(out_high_norm, 6),
                "symptom_severity": round(sym_sev, 6),
                "is_role_explorer": 1.0 if node.role == "explorer" else 0.0,
                "is_role_patcher": 1.0 if node.role == "patcher" else 0.0,
                "is_role_verifier": 1.0 if node.role == "verifier" else 0.0,
                "relative_pos": round(rel_pos, 6),
                "remaining_steps_frac": round(rem_frac, 6),
            }
        return features_by_step


def _file_referenced_in_test_step(fpath: str, test_node: GraphNode) -> bool:
    """Check whether `fpath` (or its stem/basename) appears in online-visible pytest target or output."""
    norm = fpath.replace("\\", "/")
    base = Path(norm).name
    stem = Path(norm).stem
    haystack = " ".join(
        [
            str(test_node.metadata.get("tool_args", {})),
            test_node.observation_summary or "",
        ]
    ).replace("\\", "/")
    if norm in haystack or base in haystack:
        return True
    # Match module-style import reference (e.g. `src.math_mod` or `math_mod` in traceback/test file name)
    if stem and len(stem) >= 3 and stem in haystack:
        return True
    return False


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

    # Stitch full ancestor prefix for forked branches along parent_checkpoint_id chain
    segments: list[tuple[str, str, int | None]] = [(run_id, effective_branch, None)]
    visited_runs: set[str] = {run_id}
    cur_run = run_rec
    running_cap: int | None = None
    while cur_run is not None and cur_run.parent_checkpoint_id:
        p_ckpt = store.get_checkpoint(cur_run.parent_checkpoint_id)
        if p_ckpt is None:
            raise ValueError(
                f"Broken ancestor chain: parent checkpoint {cur_run.parent_checkpoint_id!r} not found"
            )
        if p_ckpt.run_id in visited_runs:
            raise ValueError(f"Cycle detected in ancestor checkpoint chain at run {p_ckpt.run_id!r}")
        parent_run = store.get_run(p_ckpt.run_id)
        if parent_run is None:
            raise ValueError(f"Broken ancestor chain: parent run {p_ckpt.run_id!r} not found")
        visited_runs.add(parent_run.run_id)
        running_cap = p_ckpt.step_idx if running_cap is None else min(running_cap, p_ckpt.step_idx)
        segments.append((parent_run.run_id, p_ckpt.branch_id, running_cap))
        cur_run = parent_run
    segments.reverse()

    segment_run_ids = {seg[0] for seg in segments}
    steps: list[StepEvent] = []
    edges_by_step_key: dict[tuple[str, str, int], list[ToolAccessEdge]] = {}
    ckpt_by_id: dict[str, Checkpoint] = {}
    for seg_run_id, seg_branch_id, max_step_excl in segments:
        seg_steps = sorted(
            store.list_steps(seg_run_id, branch_id=seg_branch_id),
            key=lambda s: (s.step_idx, s.timestamp),
        )
        seg_edges = store.list_tool_edges(seg_run_id, branch_id=seg_branch_id)
        for c in store.list_checkpoints(seg_run_id):
            if c.run_id in segment_run_ids:
                ckpt_by_id[c.checkpoint_id] = c
        for st in seg_steps:
            if max_step_excl is None or st.step_idx < max_step_excl:
                steps.append(st)
        for te in seg_edges:
            if max_step_excl is None or te.step_idx < max_step_excl:
                edges_by_step_key.setdefault((seg_run_id, seg_branch_id, te.step_idx), []).append(te)

    nodes: dict[str, GraphNode] = {}
    ordered_ids: list[str] = []
    pos_by_id: dict[str, int] = {}
    run_symptoms: set[str] = set()

    if run_rec is not None and run_rec.status == "budget_exhausted":
        run_symptoms.add("BUDGET_EXHAUSTED")

    any_effective_write = False
    any_pytest_run = False
    last_pytest_pass_pos = -1

    for st in steps:
        if st.step_id in nodes:
            raise ValueError(f"Duplicate step_id detected while stitching trajectory: {st.step_id!r}")

        pre_ckpt = ckpt_by_id.get(st.pre_checkpoint_id) if st.pre_checkpoint_id else None
        valid_ckpt_id = (
            pre_ckpt.checkpoint_id
            if pre_ckpt is not None and pre_ckpt.run_id == st.run_id and pre_ckpt.step_idx == st.step_idx
            else None
        )

        node = GraphNode(
            step_id=st.step_id,
            step_idx=st.step_idx,
            role=st.role,
            checkpoint_id=valid_ckpt_id,
            action_type=st.action_type,
            symptom_tags=set(st.symptom_tags),
            is_intervenable=(valid_ckpt_id is not None),
            observation_summary=st.observation_summary or "",
            metadata=dict(st.action_payload) if isinstance(st.action_payload, dict) else {},
        )
        if st.artifact_handle is not None:
            node.produced_artifacts.add(st.artifact_handle.sha256)

        for te in edges_by_step_key.get((st.run_id, st.branch_id, st.step_idx), []):
            if te.artifact_sha256:
                if te.access_kind == "artifact_read" and te.allowed and te.succeeded:
                    node.read_artifacts.add(te.artifact_sha256)
                elif te.allowed and te.succeeded:
                    node.produced_artifacts.add(te.artifact_sha256)

            # P0-03 Fix: strictly separate effective reads, effective writes, symbol parses, and failed/denied accesses!
            if te.access_kind == "write" and te.allowed and te.succeeded:
                any_effective_write = True
                if te.target_path:
                    node.written_files.add(te.target_path)
                    node.target_files.add(te.target_path)
            elif te.access_kind == "read" and te.allowed and te.succeeded:
                if te.target_path:
                    node.read_files.add(te.target_path)
                    node.target_files.add(te.target_path)
            elif te.access_kind == "symbol_parse" and te.allowed and te.succeeded:
                if te.target_path:
                    node.read_files.add(te.target_path)
                    node.symbol_files.add(te.target_path)
                    node.target_files.add(te.target_path)
                if te.symbol_name:
                    node.symbols.add(te.symbol_name)
            elif te.access_kind == "write_failed":
                if te.target_path:
                    node.failed_files.add(te.target_path)
                node.symptom_tags.add("FAILED_WRITE_ATTEMPT")
                run_symptoms.add("FAILED_WRITE_ATTEMPT")
            elif te.access_kind == "denied" or not te.allowed:
                if te.target_path:
                    node.failed_files.add(te.target_path)
                node.symptom_tags.add("PERMISSION_DENIED")
                run_symptoms.add("PERMISSION_DENIED")
            elif te.access_kind == "test" and te.allowed:
                any_pytest_run = True

        # Check step-level pytest outcome (online-visible only!)
        if node.metadata.get("tool_name") == "run_pytest" and node.metadata.get("allowed", True):
            any_pytest_run = True
            rc = node.metadata.get("pytest_returncode")
            if rc is not None and rc != 0:
                node.symptom_tags.add("TEST_FAILURE")
                run_symptoms.add("TEST_FAILURE")
            elif rc == 0:
                last_pytest_pass_pos = len(ordered_ids)

        if st.handoff_out and isinstance(st.handoff_out, dict):
            for tag in st.handoff_out.get("symptom_tags", []) or []:
                node.symptom_tags.add(str(tag))
                run_symptoms.add(str(tag))
            for fp in st.handoff_out.get("suspected_files", []) or []:
                node.suspected_files.add(str(fp))
                node.target_files.add(str(fp))
            # Detect Verifier false-negative decision (issued stop/retry despite passing pytest)
            if (
                st.action_type == "verifier_finish"
                and st.handoff_out.get("decision") in {"stop", "retry"}
                and last_pytest_pass_pos >= 0
                and last_pytest_pass_pos == len(ordered_ids) - 1
            ):
                node.symptom_tags.add("FALSE_NEGATIVE_VERDICT")
                run_symptoms.add("FALSE_NEGATIVE_VERDICT")

        run_symptoms.update(node.symptom_tags)
        pos_by_id[st.step_id] = len(ordered_ids)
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
        # Enforce strict forward-time DAG invariant (P0-05)
        if pos_by_id.get(src, -1) >= pos_by_id.get(dst, -1):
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

    # Track producers for artifacts, effective file reads/writes, per-file AST symbols, and active handoffs
    artifact_producer: dict[str, str] = {}
    last_writer_by_file: dict[str, str] = {}
    last_reader_by_file: dict[str, str] = {}
    last_symbol_step_by_file: dict[str, str] = {}
    unconsumed_role_finish: dict[str, str] = {}
    prev_step_id: str | None = None
    prev_role: str | None = None

    for sid in ordered_ids:
        n = nodes[sid]
        entering_new_role = prev_role != n.role

        # 1. Explicit content-addressed artifact reference edges (highest evidence = 1.00)
        for sha in sorted(n.read_artifacts):
            prod = artifact_producer.get(sha)
            if prod:
                _add_edge(prod, sid, "artifact_ref", "explicit_artifact", f"sha={sha[:10]}")

        # 2. Cross-role structured handoff edges (consume once per downstream activation)
        if entering_new_role:
            if n.role == "patcher" and "explorer" in unconsumed_role_finish:
                _add_edge(
                    unconsumed_role_finish.pop("explorer"),
                    sid,
                    "handoff_finding",
                    "handoff_ref",
                    "explorer->patcher",
                )
            if n.role == "patcher" and "verifier" in unconsumed_role_finish:
                _add_edge(
                    unconsumed_role_finish.pop("verifier"),
                    sid,
                    "handoff_retry_diag",
                    "handoff_ref",
                    "verifier->patcher",
                )
            if n.role == "verifier" and "patcher" in unconsumed_role_finish:
                _add_edge(
                    unconsumed_role_finish.pop("patcher"),
                    sid,
                    "handoff_patch",
                    "handoff_ref",
                    "patcher->verifier",
                )

        # 2b. Calibrated write-to-test edges (P0-02 Fix: NEVER blindly assign explicit_artifact=1.00!)
        #     - If modified file appears in test target/output -> read_after_write (0.85)
        #     - Otherwise (merely modified prior to test)      -> file_overlap (0.50)
        if n.metadata.get("tool_name") == "run_pytest":
            for fpath in sorted(last_writer_by_file.keys()):
                writer_sid = last_writer_by_file[fpath]
                if _file_referenced_in_test_step(fpath, n):
                    _add_edge(writer_sid, sid, "write_to_test_referenced", "read_after_write", fpath)
                else:
                    _add_edge(writer_sid, sid, "write_to_test_prior", "file_overlap", fpath)

        # 3. File write-after-read / read-after-write / AST symbol / file overlap (effective accesses ONLY)
        for fpath in sorted(n.written_files):
            if fpath in last_reader_by_file:
                _add_edge(last_reader_by_file[fpath], sid, "write_after_read", "write_after_read", fpath)
            if fpath in last_symbol_step_by_file:
                _add_edge(last_symbol_step_by_file[fpath], sid, "symbol_to_write", "symbol_ast", fpath)
            if fpath in last_writer_by_file:
                _add_edge(last_writer_by_file[fpath], sid, "write_after_write", "read_after_write", fpath)

        for fpath in sorted(n.read_files | n.suspected_files):
            if fpath in n.written_files:
                continue
            if fpath in last_writer_by_file:
                _add_edge(last_writer_by_file[fpath], sid, "read_after_write", "read_after_write", fpath)
            elif fpath in last_symbol_step_by_file and fpath not in n.symbol_files:
                _add_edge(last_symbol_step_by_file[fpath], sid, "symbol_overlap", "symbol_ast", fpath)
            elif fpath in last_reader_by_file:
                _add_edge(last_reader_by_file[fpath], sid, "file_overlap", "file_overlap", fpath)

        # 4. Intra-activation sequential edges ONLY (P1-12 Fix: no cross-retry P->V->P direct edge)
        if not entering_new_role and prev_step_id is not None:
            if "REPEATED_ACTION" in n.symptom_tags:
                _add_edge(prev_step_id, sid, "repeated_loop", "temporal_loop", "repeated_action")
            else:
                _add_edge(prev_step_id, sid, "role_seq", "temporal_adj", n.role)

        # Update trackers AFTER linking incoming edges
        for sha in sorted(n.produced_artifacts):
            artifact_producer[sha] = sid
        for fpath in sorted(n.written_files):
            last_writer_by_file[fpath] = sid
        for fpath in sorted(n.read_files):
            if fpath not in n.written_files:
                last_reader_by_file[fpath] = sid
        for fpath in sorted(n.symbol_files):
            last_symbol_step_by_file[fpath] = sid
        if n.action_type.endswith("_finish"):
            unconsumed_role_finish[n.role] = sid
        prev_step_id = sid
        prev_role = n.role

    # P0-04 Fix: Online-deployable UNRESOLVED terminal failure anchors only!
    # Never anchor historical failures already resolved by a later passing run_pytest,
    # never fabricate a failure anchor on a resolved/passing run, and do not double-anchor
    # a `verifier_finish` step that merely echoes an already-observed `run_pytest` failure
    # (while STILL anchoring genuine Verifier decision faults: UNVERIFIED_PASS_CLAIM / FALSE_NEGATIVE_VERDICT).
    anchors: list[str] = []
    decision_fault_tags = {
        "FAILED_WRITE_ATTEMPT",
        "UNVERIFIED_PASS_CLAIM",
        "PERMISSION_DENIED",
        "FALSE_NEGATIVE_VERDICT",
    }
    for pos in range(len(ordered_ids) - 1, -1, -1):
        if pos < last_pytest_pass_pos:
            break  # Everything strictly before the latest passing pytest was already resolved!
        sid = ordered_ids[pos]
        n = nodes[sid]
        is_test_fail_obs = (
            n.metadata.get("tool_name") == "run_pytest" and "TEST_FAILURE" in n.symptom_tags
        )
        has_direct_fault = bool(n.symptom_tags & decision_fault_tags)
        if is_test_fail_obs or has_direct_fault:
            anchors.append(sid)
            if len(anchors) >= 2:
                break

    if not anchors and ordered_ids:
        is_known_pass = run_rec is not None and run_rec.resolved is True
        if not is_known_pass and last_pytest_pass_pos < len(ordered_ids) - 1:
            # Only anchor last step if the run did NOT succeed
            if run_rec is None or run_rec.resolved is False:
                anchors.append(ordered_ids[-1])

    return ExecutionDependencyGraph(
        run_id=run_id,
        branch_id=effective_branch,
        nodes=nodes,
        ordered_step_ids=ordered_ids,
        edges=dep_edges,
        terminal_anchors=anchors,
        run_symptoms=run_symptoms,
        graph_version=GRAPH_SCHEMA_VERSION,
    )
