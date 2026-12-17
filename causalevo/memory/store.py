from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterator

from causalevo.core.schemas import (
    ActionEvaluationCacheEntry,
    ActionExecutionCacheEntry,
    ActionPolicyRevision,
    BudgetEntry,
    Checkpoint,
    MCPAuditRecord,
    PolicySnapshot,
    RecoveryRecord,
    RunRecord,
    StepEvent,
    ToolAccessEdge,
)

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    root_run_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    repo TEXT NOT NULL,
    split TEXT NOT NULL,
    mode TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    model_name TEXT NOT NULL,
    status TEXT NOT NULL,
    resolved INTEGER,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_root ON runs(root_run_id, branch_id);

CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    root_run_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    step_idx INTEGER NOT NULL,
    role TEXT NOT NULL,
    workspace_tree_oid TEXT NOT NULL,
    workspace_content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_checkpoints_run_step ON checkpoints(run_id, step_idx);
CREATE INDEX IF NOT EXISTS idx_checkpoints_root_branch ON checkpoints(root_run_id, branch_id, step_idx);

CREATE TABLE IF NOT EXISTS steps (
    step_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    root_run_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    step_idx INTEGER NOT NULL,
    role TEXT NOT NULL,
    pre_checkpoint_id TEXT,
    action_type TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_steps_run_step ON steps(run_id, step_idx);
CREATE INDEX IF NOT EXISTS idx_steps_root_branch ON steps(root_run_id, branch_id, step_idx);

CREATE TABLE IF NOT EXISTS budget_ledger (
    entry_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    root_run_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    step_idx INTEGER NOT NULL,
    role TEXT NOT NULL,
    phase TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    cached_input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    model_cost_usd REAL NOT NULL,
    sandbox_seconds REAL NOT NULL,
    test_seconds REAL NOT NULL,
    wall_clock_seconds REAL NOT NULL,
    retry_count INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_budget_run ON budget_ledger(run_id);
CREATE INDEX IF NOT EXISTS idx_budget_root ON budget_ledger(root_run_id, branch_id);

CREATE TABLE IF NOT EXISTS recovery_records (
    record_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    repo TEXT NOT NULL,
    run_id TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL,
    role TEXT NOT NULL,
    step_idx INTEGER NOT NULL,
    split TEXT NOT NULL DEFAULT 'smoke',
    purpose TEXT NOT NULL DEFAULT 'offline_collection',
    experiment_id TEXT NOT NULL DEFAULT '',
    label TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_recovery_repo ON recovery_records(repo);
CREATE INDEX IF NOT EXISTS idx_recovery_split_purpose ON recovery_records(split, purpose);

CREATE TABLE IF NOT EXISTS policy_snapshots (
    policy_version TEXT PRIMARY KEY,
    parent_version TEXT,
    policy_type TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0,
    was_activated INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_one_active_policy
    ON policy_snapshots(is_active) WHERE is_active = 1;

CREATE TABLE IF NOT EXISTS mcp_audit (
    audit_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    root_run_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    step_idx INTEGER NOT NULL,
    role TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    allowed INTEGER NOT NULL,
    succeeded INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mcp_audit_run ON mcp_audit(run_id, branch_id, step_idx);

CREATE TABLE IF NOT EXISTS tool_edges (
    edge_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    root_run_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    step_idx INTEGER NOT NULL,
    role TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    access_kind TEXT NOT NULL,
    target_path TEXT,
    evidence_level TEXT NOT NULL,
    succeeded INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tool_edges_run ON tool_edges(run_id, branch_id, step_idx);

CREATE TABLE IF NOT EXISTS action_execution_cache (
    execution_key TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    repo TEXT NOT NULL,
    replicate_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_exec_cache_task ON action_execution_cache(task_id, replicate_id);

CREATE TABLE IF NOT EXISTS action_evaluation_cache (
    evaluation_key TEXT PRIMARY KEY,
    execution_key TEXT NOT NULL,
    verifier_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_eval_cache_exec ON action_evaluation_cache(execution_key);

CREATE TABLE IF NOT EXISTS action_policy_revisions (
    policy_version TEXT PRIMARY KEY,
    parent_policy_version TEXT,
    policy_hash TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_one_active_action_policy
    ON action_policy_revisions(is_active) WHERE is_active = 1;
"""


class SQLiteStore:
    """SQLite single source of truth for CausalEvo traces, checkpoints, budget, and policies."""

    VALID_TABLES = {
        "runs",
        "checkpoints",
        "steps",
        "budget_ledger",
        "recovery_records",
        "policy_snapshots",
        "mcp_audit",
        "tool_edges",
        "action_execution_cache",
        "action_evaluation_cache",
        "action_policy_revisions",
    }

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    # --- Runs ---
    def save_run(self, run: RunRecord) -> None:
        root_id = run.root_run_id or run.run_id
        normalized = run if run.root_run_id else run.model_copy(update={"root_run_id": root_id})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs
                (run_id, root_run_id, branch_id, task_id, repo, split, mode, policy_version, model_name,
                 status, resolved, started_at, finished_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    normalized.run_id,
                    normalized.root_run_id,
                    normalized.branch_id,
                    normalized.task_id,
                    normalized.repo,
                    normalized.split,
                    normalized.mode,
                    normalized.policy_version,
                    normalized.model_name,
                    normalized.status,
                    None if normalized.resolved is None else int(normalized.resolved),
                    normalized.started_at,
                    normalized.finished_at,
                    normalized.model_dump_json(),
                ),
            )

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            return RunRecord.model_validate_json(row["payload_json"]) if row else None

    def list_runs(self, *, split: str | None = None) -> list[RunRecord]:
        with self._connect() as conn:
            if split is None:
                rows = conn.execute(
                    "SELECT payload_json FROM runs ORDER BY started_at ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM runs WHERE split = ? ORDER BY started_at ASC",
                    (split,),
                ).fetchall()
            return [RunRecord.model_validate_json(r["payload_json"]) for r in rows]

    # --- Checkpoints ---
    def save_checkpoint(self, ckpt: Checkpoint) -> None:
        root_id = ckpt.root_run_id or ckpt.run_id
        normalized = ckpt if ckpt.root_run_id else ckpt.model_copy(update={"root_run_id": root_id})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints
                (checkpoint_id, run_id, root_run_id, branch_id, parent_checkpoint_id, step_idx, role,
                 workspace_tree_oid, workspace_content_hash, created_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    normalized.checkpoint_id,
                    normalized.run_id,
                    normalized.root_run_id,
                    normalized.branch_id,
                    normalized.parent_checkpoint_id,
                    normalized.step_idx,
                    normalized.role,
                    normalized.workspace_tree_oid,
                    normalized.workspace_content_hash,
                    normalized.created_at,
                    normalized.model_dump_json(),
                ),
            )

    def get_checkpoint(self, checkpoint_id: str) -> Checkpoint | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)
            ).fetchone()
            return Checkpoint.model_validate_json(row["payload_json"]) if row else None

    def list_checkpoints(self, run_id: str) -> list[Checkpoint]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM checkpoints WHERE run_id = ? ORDER BY step_idx ASC, created_at ASC",
                (run_id,),
            ).fetchall()
            return [Checkpoint.model_validate_json(r["payload_json"]) for r in rows]

    # --- Steps ---
    def save_step(self, step: StepEvent) -> None:
        root_id = step.root_run_id or step.run_id
        normalized = step if step.root_run_id else step.model_copy(update={"root_run_id": root_id})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO steps
                (step_id, run_id, root_run_id, branch_id, step_idx, role, pre_checkpoint_id, action_type, timestamp, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    normalized.step_id,
                    normalized.run_id,
                    normalized.root_run_id,
                    normalized.branch_id,
                    normalized.step_idx,
                    normalized.role,
                    normalized.pre_checkpoint_id,
                    normalized.action_type,
                    normalized.timestamp,
                    normalized.model_dump_json(),
                ),
            )

    def list_steps(self, run_id: str, *, branch_id: str | None = None) -> list[StepEvent]:
        with self._connect() as conn:
            if branch_id is None:
                rows = conn.execute(
                    "SELECT payload_json FROM steps WHERE run_id = ? ORDER BY step_idx ASC, timestamp ASC",
                    (run_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM steps WHERE run_id = ? AND branch_id = ? ORDER BY step_idx ASC, timestamp ASC",
                    (run_id, branch_id),
                ).fetchall()
            return [StepEvent.model_validate_json(r["payload_json"]) for r in rows]

    # --- Budget Ledger ---
    def append_budget_entry(self, entry: BudgetEntry) -> None:
        root_id = entry.root_run_id or entry.run_id
        normalized = entry if entry.root_run_id else entry.model_copy(update={"root_run_id": root_id})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO budget_ledger
                (entry_id, run_id, root_run_id, branch_id, step_idx, role, phase,
                 input_tokens, cached_input_tokens, output_tokens, model_cost_usd,
                 sandbox_seconds, test_seconds, wall_clock_seconds, retry_count, timestamp, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    normalized.entry_id,
                    normalized.run_id,
                    normalized.root_run_id,
                    normalized.branch_id,
                    normalized.step_idx,
                    normalized.role,
                    normalized.phase,
                    normalized.input_tokens,
                    normalized.cached_input_tokens,
                    normalized.output_tokens,
                    normalized.model_cost_usd,
                    normalized.sandbox_seconds,
                    normalized.test_seconds,
                    normalized.wall_clock_seconds,
                    normalized.retry_count,
                    normalized.timestamp,
                    normalized.model_dump_json(),
                ),
            )

    def list_budget_entries(self, run_id: str) -> list[BudgetEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM budget_ledger WHERE run_id = ? ORDER BY timestamp ASC",
                (run_id,),
            ).fetchall()
            return [BudgetEntry.model_validate_json(r["payload_json"]) for r in rows]

    def list_budget_entries_by_root(self, root_run_id: str) -> list[BudgetEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM budget_ledger WHERE root_run_id = ? ORDER BY timestamp ASC",
                (root_run_id,),
            ).fetchall()
            return [BudgetEntry.model_validate_json(r["payload_json"]) for r in rows]

    # --- Recovery Records ---
    def save_recovery_record(self, rec: RecoveryRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO recovery_records
                (record_id, task_id, repo, run_id, checkpoint_id, role, step_idx,
                 split, purpose, experiment_id, label, policy_version, created_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.record_id,
                    rec.task_id,
                    rec.repo,
                    rec.run_id,
                    rec.checkpoint_id,
                    rec.role,
                    rec.step_idx,
                    rec.split,
                    rec.purpose,
                    rec.experiment_id,
                    rec.label,
                    rec.policy_version,
                    rec.created_at,
                    rec.model_dump_json(),
                ),
            )

    def list_recovery_records(
        self,
        repo: str | None = None,
        *,
        split: str | None = None,
        purpose: str | None = None,
        experiment_id: str | None = None,
    ) -> list[RecoveryRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if repo is not None:
            clauses.append("repo = ?")
            params.append(repo)
        if split is not None:
            clauses.append("split = ?")
            params.append(split)
        if purpose is not None:
            clauses.append("purpose = ?")
            params.append(purpose)
        if experiment_id is not None:
            clauses.append("experiment_id = ?")
            params.append(experiment_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT payload_json FROM recovery_records {where} ORDER BY created_at ASC",
                tuple(params),
            ).fetchall()
            return [RecoveryRecord.model_validate_json(r["payload_json"]) for r in rows]

    def list_training_recovery_records(
        self,
        *,
        allowed_repos: set[str] | None = None,
        excluded_repos: set[str] | None = None,
        experiment_id: str | None = None,
    ) -> list[RecoveryRecord]:
        """Strict W4 training view: ONLY `split='train'` AND `purpose='offline_collection'`."""
        records = self.list_recovery_records(
            split="train", purpose="offline_collection", experiment_id=experiment_id
        )
        out: list[RecoveryRecord] = []
        for rec in records:
            if allowed_repos is not None and rec.repo not in allowed_repos:
                continue
            if excluded_repos is not None and rec.repo in excluded_repos:
                continue
            out.append(rec)
        return out

    # --- Policy Snapshots & Rollback ---
    def save_policy_snapshot(
        self,
        policy: PolicySnapshot,
        *,
        activate: bool = False,
        expected_active_version: str | None = None,
    ) -> None:
        """Persist an IMMUTABLE PolicySnapshot (W4.5 Codex P0-05 & P0-06 fixes).

        - Refuses overwriting any existing `policy_version` (immutable asset store).
        - Forces `is_active = bool(activate)` so rejected snapshots can NEVER sneak in active.
        - Validates lineage (parent_version != policy_version and parent exists in store).
        - Optionally enforces optimistic concurrency guard `expected_active_version` on activation.
        """
        if policy.parent_version is not None and policy.parent_version == policy.policy_version:
            raise ValueError(f"Self-loop parent_version rejected: {policy.policy_version!r}")

        normalized = policy.model_copy(update={"is_active": bool(activate)})
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT 1 FROM policy_snapshots WHERE policy_version = ?",
                (normalized.policy_version,),
            ).fetchone()
            if existing is not None:
                raise ValueError(
                    f"Policy snapshot {normalized.policy_version!r} already exists; "
                    "historical snapshots are immutable and cannot be overwritten."
                )

            if normalized.parent_version is not None:
                parent_row = conn.execute(
                    "SELECT 1 FROM policy_snapshots WHERE policy_version = ?",
                    (normalized.parent_version,),
                ).fetchone()
                if parent_row is None:
                    raise KeyError(
                        f"Parent policy snapshot {normalized.parent_version!r} not found in store"
                    )

            if activate:
                if expected_active_version is not None:
                    cur_rows = conn.execute(
                        "SELECT policy_version FROM policy_snapshots WHERE is_active = 1"
                    ).fetchall()
                    cur_active = cur_rows[0]["policy_version"] if cur_rows else None
                    if cur_active != expected_active_version:
                        raise RuntimeError(
                            f"Stale incumbent promotion rejected: expected active "
                            f"{expected_active_version!r}, found {cur_active!r}"
                        )
                # Sync both SQL column and JSON payload of previous active row
                prev_rows = conn.execute(
                    "SELECT policy_version, payload_json FROM policy_snapshots WHERE is_active = 1"
                ).fetchall()
                for pr in prev_rows:
                    deact = PolicySnapshot.model_validate_json(pr["payload_json"]).model_copy(
                        update={"is_active": False}
                    )
                    conn.execute(
                        "UPDATE policy_snapshots SET is_active = 0, payload_json = ? WHERE policy_version = ?",
                        (deact.model_dump_json(), pr["policy_version"]),
                    )

            conn.execute(
                """
                INSERT INTO policy_snapshots
                (policy_version, parent_version, policy_type, is_active, was_activated, created_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    normalized.policy_version,
                    normalized.parent_version,
                    normalized.policy_type,
                    int(bool(activate)),
                    int(bool(activate)),
                    normalized.created_at,
                    normalized.model_dump_json(),
                ),
            )

    def activate_policy(
        self,
        policy_version: str,
        *,
        require_previously_activated: bool = False,
    ) -> PolicySnapshot:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT was_activated, payload_json FROM policy_snapshots WHERE policy_version = ?",
                (policy_version,),
            ).fetchone()
            if not row:
                raise KeyError(f"Policy snapshot not found: {policy_version}")
            if require_previously_activated and not bool(row["was_activated"]):
                raise ValueError(
                    f"Rollback refused: policy {policy_version!r} was never published/activated"
                )
            prev_rows = conn.execute(
                "SELECT policy_version, payload_json FROM policy_snapshots WHERE is_active = 1"
            ).fetchall()
            for pr in prev_rows:
                deact = PolicySnapshot.model_validate_json(pr["payload_json"]).model_copy(
                    update={"is_active": False}
                )
                conn.execute(
                    "UPDATE policy_snapshots SET is_active = 0, payload_json = ? WHERE policy_version = ?",
                    (deact.model_dump_json(), pr["policy_version"]),
                )
            policy = PolicySnapshot.model_validate_json(row["payload_json"]).model_copy(
                update={"is_active": True}
            )
            conn.execute(
                "UPDATE policy_snapshots SET is_active = 1, was_activated = 1, payload_json = ? WHERE policy_version = ?",
                (policy.model_dump_json(), policy_version),
            )
            return policy

    def get_policy(self, policy_version: str) -> PolicySnapshot | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT is_active, payload_json FROM policy_snapshots WHERE policy_version = ?",
                (policy_version,),
            ).fetchone()
            if not row:
                return None
            return PolicySnapshot.model_validate_json(row["payload_json"]).model_copy(
                update={"is_active": bool(row["is_active"])}
            )

    def list_policies(self) -> list[PolicySnapshot]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT is_active, payload_json FROM policy_snapshots ORDER BY created_at ASC"
            ).fetchall()
            return [
                PolicySnapshot.model_validate_json(r["payload_json"]).model_copy(
                    update={"is_active": bool(r["is_active"])}
                )
                for r in rows
            ]

    def get_active_policy(self) -> PolicySnapshot | None:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM policy_snapshots WHERE is_active = 1"
            ).fetchall()
            if len(rows) > 1:
                raise RuntimeError(
                    f"Database integrity error: {len(rows)} active policy snapshots found"
                )
            return PolicySnapshot.model_validate_json(rows[0]["payload_json"]) if rows else None

    # --- W2: MCP Audit & Tool Access Edges ---
    def append_mcp_audit(self, record: MCPAuditRecord) -> None:
        root_id = record.root_run_id or record.run_id
        normalized = record if record.root_run_id else record.model_copy(update={"root_run_id": root_id})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO mcp_audit
                (audit_id, run_id, root_run_id, branch_id, step_idx, role, tool_name, allowed, succeeded, timestamp, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    normalized.audit_id,
                    normalized.run_id,
                    normalized.root_run_id,
                    normalized.branch_id,
                    normalized.step_idx,
                    normalized.role,
                    normalized.tool_name,
                    int(normalized.allowed),
                    int(normalized.succeeded),
                    normalized.timestamp,
                    normalized.model_dump_json(),
                ),
            )

    def list_mcp_audits(self, run_id: str, *, branch_id: str | None = None) -> list[MCPAuditRecord]:
        with self._connect() as conn:
            if branch_id is None:
                rows = conn.execute(
                    "SELECT payload_json FROM mcp_audit WHERE run_id = ? ORDER BY step_idx ASC, timestamp ASC",
                    (run_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM mcp_audit WHERE run_id = ? AND branch_id = ? ORDER BY step_idx ASC, timestamp ASC",
                    (run_id, branch_id),
                ).fetchall()
            return [MCPAuditRecord.model_validate_json(r["payload_json"]) for r in rows]

    def append_tool_edge(self, edge: ToolAccessEdge) -> None:
        root_id = edge.root_run_id or edge.run_id
        normalized = edge if edge.root_run_id else edge.model_copy(update={"root_run_id": root_id})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO tool_edges
                (edge_id, run_id, root_run_id, branch_id, step_idx, role, tool_name, access_kind,
                 target_path, evidence_level, succeeded, timestamp, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    normalized.edge_id,
                    normalized.run_id,
                    normalized.root_run_id,
                    normalized.branch_id,
                    normalized.step_idx,
                    normalized.role,
                    normalized.tool_name,
                    normalized.access_kind,
                    normalized.target_path,
                    normalized.evidence_level,
                    int(normalized.succeeded),
                    normalized.timestamp,
                    normalized.model_dump_json(),
                ),
            )

    def list_tool_edges(self, run_id: str, *, branch_id: str | None = None) -> list[ToolAccessEdge]:
        with self._connect() as conn:
            if branch_id is None:
                rows = conn.execute(
                    "SELECT payload_json FROM tool_edges WHERE run_id = ? ORDER BY step_idx ASC, timestamp ASC",
                    (run_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM tool_edges WHERE run_id = ? AND branch_id = ? ORDER BY step_idx ASC, timestamp ASC",
                    (run_id, branch_id),
                ).fetchall()
            return [ToolAccessEdge.model_validate_json(r["payload_json"]) for r in rows]

    def total_spent_usd(self) -> float:
        """Return total cumulative USD recorded across ALL runs and branches in this database."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(model_cost_usd), 0.0) AS total_usd FROM budget_ledger"
            ).fetchone()
            return float(row["total_usd"]) if row is not None else 0.0

    # --- v2: Split Action Execution & Evaluation Caches ---
    def get_cached_execution(self, execution_key: str) -> ActionExecutionCacheEntry | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM action_execution_cache WHERE execution_key = ?",
                (execution_key,),
            ).fetchone()
            return ActionExecutionCacheEntry.model_validate_json(row["payload_json"]) if row else None

    def save_cached_execution(self, entry: ActionExecutionCacheEntry) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO action_execution_cache
                (execution_key, task_id, repo, replicate_id, created_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.execution_key,
                    entry.task_id,
                    entry.repo,
                    int(entry.replicate_id),
                    entry.created_at,
                    entry.model_dump_json(),
                ),
            )

    def get_cached_evaluation(self, evaluation_key: str) -> ActionEvaluationCacheEntry | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM action_evaluation_cache WHERE evaluation_key = ?",
                (evaluation_key,),
            ).fetchone()
            return ActionEvaluationCacheEntry.model_validate_json(row["payload_json"]) if row else None

    def save_cached_evaluation(self, entry: ActionEvaluationCacheEntry) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO action_evaluation_cache
                (evaluation_key, execution_key, verifier_version, created_at, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    entry.evaluation_key,
                    entry.execution_key,
                    entry.verifier_version,
                    entry.created_at,
                    entry.model_dump_json(),
                ),
            )

    # --- v2: Auditable Action Policy Revisions ---
    def save_action_policy_revision(
        self,
        revision: ActionPolicyRevision,
        *,
        activate: bool = False,
    ) -> None:
        with self._connect() as conn:
            if activate:
                conn.execute("UPDATE action_policy_revisions SET is_active = 0 WHERE is_active = 1")
            stored = revision.model_copy(update={"is_active": bool(activate)})
            conn.execute(
                """
                INSERT OR REPLACE INTO action_policy_revisions
                (policy_version, parent_policy_version, policy_hash, is_active, created_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    stored.policy_version,
                    stored.parent_policy_version,
                    stored.policy_hash,
                    int(stored.is_active),
                    stored.created_at,
                    stored.model_dump_json(),
                ),
            )

    def get_action_policy_revision(self, policy_version: str) -> ActionPolicyRevision | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM action_policy_revisions WHERE policy_version = ?",
                (policy_version,),
            ).fetchone()
            return ActionPolicyRevision.model_validate_json(row["payload_json"]) if row else None

    def get_active_action_policy_revision(self) -> ActionPolicyRevision | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM action_policy_revisions WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            return ActionPolicyRevision.model_validate_json(row["payload_json"]) if row else None

    def list_action_policy_revisions(self) -> list[ActionPolicyRevision]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM action_policy_revisions ORDER BY created_at ASC"
            ).fetchall()
            return [ActionPolicyRevision.model_validate_json(r["payload_json"]) for r in rows]

    # --- Reproducible JSONL Export ---
    def export_table_jsonl(self, table: str, out_path: str | Path) -> int:
        if table not in self.VALID_TABLES:
            raise ValueError(f"Unsupported table: {table}. Must be one of {sorted(self.VALID_TABLES)}")
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with self._connect() as conn, out.open("w", encoding="utf-8") as f:
            for row in conn.execute(f"SELECT payload_json FROM {table}"):
                obj: dict[str, Any] = json.loads(row["payload_json"])
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                count += 1
        return count
