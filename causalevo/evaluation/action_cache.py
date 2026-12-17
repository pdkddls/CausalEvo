from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from causalevo.core.schemas import (
    ActionEvaluationCacheEntry,
    ActionExecutionCacheEntry,
    Checkpoint,
)
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import RestoredBranch, compute_workspace_content_hash


EXECUTOR_VERSION_V2 = "causalevo_v2_2026_12"


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 JSON serialization preserving exact semantic values."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def canonical_json_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def compute_patch_hash(patch_diff: str) -> str:
    return hashlib.sha256((patch_diff or "").encode("utf-8")).hexdigest()


def compute_checkpoint_state_hash(ckpt: Checkpoint) -> str:
    """Hash complete pre-action checkpoint content (NOT just checkpoint_id!).

    Captures workspace content, message prefix, FSM working state, handoffs, and tool grants
    so two checkpoints with identical effective state can be recognized as equivalent.
    """
    payload = {
        "base_commit": ckpt.base_commit,
        "workspace_tree_oid": ckpt.workspace_tree_oid,
        "workspace_content_hash": ckpt.workspace_content_hash,
        "message_prefix": ckpt.message_prefix,
        "handoff_payload": ckpt.handoff_payload,
        "fsm_state": ckpt.fsm_state,
        "authorized_artifacts_by_role": {
            k: sorted(v) for k, v in sorted(ckpt.authorized_artifacts_by_role.items())
        },
        "tool_config_snapshot": ckpt.tool_config_snapshot,
    }
    return canonical_json_sha256(payload)


def compute_environment_digest(
    *,
    python_executable: str | None = None,
    pythonpath_sub: str = ".",
) -> str:
    payload = {
        "python_executable": str(python_executable or sys.executable),
        "pythonpath_sub": str(pythonpath_sub or "."),
        "platform": sys.platform,
    }
    return canonical_json_sha256(payload)


def compute_execution_key(
    *,
    task_id: str,
    repo: str,
    base_commit: str,
    checkpoint_state_hash: str,
    workspace_hash: str,
    rendered_messages_hash: str,
    tool_schema_hash: str,
    model_wire_id: str,
    sampling_config: dict[str, Any],
    budget_usd_cap: float,
    budget_token_cap: int,
    replicate_id: int,
    executor_version: str = EXECUTOR_VERSION_V2,
    environment_digest: str = "",
) -> str:
    """Canonical execution cache key per Codex v2 audit.

    IMPORTANT invariants:
    - `action_family` and `policy_id` are metadata, NOT part of the key: if two policies produce
      identical inputs/checkpoint/prompt/budget/replicate, they share the same execution sample.
    - Different `budget_usd_cap`, `budget_token_cap`, or `replicate_id` ALWAYS produce distinct keys
      so independent retries (e.g. R0@2) NEVER collide and smaller budgets never alias larger ones.
    """
    if replicate_id < 0:
        raise ValueError(f"replicate_id must be >= 0, got {replicate_id}")
    if budget_usd_cap < 0.0 or budget_token_cap < 0:
        raise ValueError("budget caps must be >= 0")

    payload = {
        "task_id": str(task_id),
        "repo": str(repo),
        "base_commit": str(base_commit),
        "checkpoint_state_hash": str(checkpoint_state_hash),
        "workspace_hash": str(workspace_hash),
        "rendered_messages_hash": str(rendered_messages_hash),
        "tool_schema_hash": str(tool_schema_hash),
        "executor_version": str(executor_version),
        "environment_digest": str(environment_digest),
        "model_wire_id": str(model_wire_id),
        "sampling_config": sampling_config,
        "budget_usd_cap": round(float(budget_usd_cap), 8),
        "budget_token_cap": int(budget_token_cap),
        "replicate_id": int(replicate_id),
    }
    return canonical_json_sha256(payload)


def compute_evaluation_key(
    *,
    execution_key: str,
    candidate_patch_hash: str,
    verifier_version: str,
    frozen_repro_hash: str = "",
    test_manifest_hash: str = "",
    environment_digest: str = "",
) -> str:
    """Separate evaluation cache key so verifier upgrades never invalidate execution traces."""
    payload = {
        "execution_key": str(execution_key),
        "candidate_patch_hash": str(candidate_patch_hash),
        "verifier_version": str(verifier_version),
        "frozen_repro_hash": str(frozen_repro_hash),
        "test_manifest_hash": str(test_manifest_hash),
        "environment_digest": str(environment_digest),
    }
    return canonical_json_sha256(payload)


@dataclass(frozen=True)
class RestorationEquivalenceCheck:
    """Explicit post-restore state audit preventing future-information leakage (Codex Pitfall #1)."""

    workspace_matches: bool
    messages_matches: bool
    tool_grants_matches: bool
    expected_workspace_hash: str
    actual_workspace_hash: str
    expected_messages_hash: str
    actual_messages_hash: str
    expected_tool_state_hash: str
    actual_tool_state_hash: str

    @property
    def passed(self) -> bool:
        return self.workspace_matches and self.messages_matches and self.tool_grants_matches


def verify_restoration_equivalence(
    ckpt: Checkpoint,
    restored: RestoredBranch,
    restored_messages: list[dict[str, Any]],
    restored_authorized_artifacts: dict[str, list[str]],
) -> RestorationEquivalenceCheck:
    """Assert that a restored branch matches checkpoint S_{t-1} with zero future state leakage."""
    actual_ws_hash = compute_workspace_content_hash(restored.branch_dir)
    expected_msg_hash = canonical_json_sha256(ckpt.message_prefix)
    actual_msg_hash = canonical_json_sha256(restored_messages)
    expected_tool_hash = canonical_json_sha256(
        {k: sorted(v) for k, v in sorted(ckpt.authorized_artifacts_by_role.items())}
    )
    actual_tool_hash = canonical_json_sha256(
        {k: sorted(v) for k, v in sorted(restored_authorized_artifacts.items())}
    )
    return RestorationEquivalenceCheck(
        workspace_matches=(actual_ws_hash == ckpt.workspace_content_hash),
        messages_matches=(actual_msg_hash == expected_msg_hash),
        tool_grants_matches=(actual_tool_hash == expected_tool_hash),
        expected_workspace_hash=ckpt.workspace_content_hash,
        actual_workspace_hash=actual_ws_hash,
        expected_messages_hash=expected_msg_hash,
        actual_messages_hash=actual_msg_hash,
        expected_tool_state_hash=expected_tool_hash,
        actual_tool_state_hash=actual_tool_hash,
    )


@dataclass
class CostAccountingLedger:
    """Separates logical policy cost (for fair evaluation) from physical API spend (with cache hits)."""

    logical_policy_cost_usd: dict[str, float] = field(default_factory=dict)
    logical_policy_tokens: dict[str, int] = field(default_factory=dict)
    verification_cost_usd: dict[str, float] = field(default_factory=dict)
    physical_api_spend_usd: float = 0.0
    physical_api_tokens: int = 0
    evolution_cost_usd: float = 0.0
    evolution_tokens: int = 0
    cache_hits: int = 0
    cache_misses: int = 0

    def record_execution(
        self,
        *,
        method: str,
        logical_cost_usd: float,
        logical_tokens: int,
        cache_hit: bool,
        is_evolution: bool = False,
    ) -> None:
        self.logical_policy_cost_usd[method] = (
            self.logical_policy_cost_usd.get(method, 0.0) + float(logical_cost_usd)
        )
        self.logical_policy_tokens[method] = (
            self.logical_policy_tokens.get(method, 0) + int(logical_tokens)
        )
        if cache_hit:
            self.cache_hits += 1
        else:
            self.cache_misses += 1
            self.physical_api_spend_usd += float(logical_cost_usd)
            self.physical_api_tokens += int(logical_tokens)
            if is_evolution:
                self.evolution_cost_usd += float(logical_cost_usd)
                self.evolution_tokens += int(logical_tokens)

    def record_verification(
        self,
        *,
        method: str,
        logical_cost_usd: float,
        logical_tokens: int,
        cache_hit: bool,
    ) -> None:
        self.verification_cost_usd[method] = (
            self.verification_cost_usd.get(method, 0.0) + float(logical_cost_usd)
        )
        self.logical_policy_cost_usd[method] = (
            self.logical_policy_cost_usd.get(method, 0.0) + float(logical_cost_usd)
        )
        self.logical_policy_tokens[method] = (
            self.logical_policy_tokens.get(method, 0) + int(logical_tokens)
        )
        if not cache_hit:
            self.physical_api_spend_usd += float(logical_cost_usd)
            self.physical_api_tokens += int(logical_tokens)

    def summary(self) -> dict[str, Any]:
        return {
            "logical_policy_cost_usd": {
                k: round(v, 6) for k, v in sorted(self.logical_policy_cost_usd.items())
            },
            "logical_policy_tokens": dict(sorted(self.logical_policy_tokens.items())),
            "verification_cost_usd": {
                k: round(v, 6) for k, v in sorted(self.verification_cost_usd.items())
            },
            "physical_api_spend_usd": round(self.physical_api_spend_usd, 6),
            "physical_api_tokens": int(self.physical_api_tokens),
            "evolution_cost_usd": round(self.evolution_cost_usd, 6),
            "evolution_tokens": int(self.evolution_tokens),
            "cache_hits": int(self.cache_hits),
            "cache_misses": int(self.cache_misses),
        }


class ActionCacheManager:
    """Thin SQLite-backed manager enforcing split execution & evaluation caches."""

    def __init__(self, store: SQLiteStore) -> None:
        self.store = store

    def get_execution(self, execution_key: str) -> ActionExecutionCacheEntry | None:
        return self.store.get_cached_execution(execution_key)

    def put_execution(self, entry: ActionExecutionCacheEntry) -> None:
        self.store.save_cached_execution(entry)

    def get_evaluation(self, evaluation_key: str) -> ActionEvaluationCacheEntry | None:
        return self.store.get_cached_evaluation(evaluation_key)

    def put_evaluation(self, entry: ActionEvaluationCacheEntry) -> None:
        self.store.save_cached_evaluation(entry)
