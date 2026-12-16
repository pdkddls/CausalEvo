from __future__ import annotations

import uuid
from dataclasses import dataclass
from threading import Lock
from typing import Any, Literal

from causalevo.core.schemas import BudgetEntry, BudgetLimits, BudgetSummary
from causalevo.memory.store import SQLiteStore


class BudgetExceededError(RuntimeError):
    """Raised when a run breaches its hard token, USD cost, step, or wall-clock budget cap."""


class UnknownModelPricingError(ValueError):
    """Raised when token usage is recorded for a model with no known pricing and no API-reported cost."""


@dataclass(frozen=True)
class ModelPricing:
    """Per-million-token USD pricing table for cost estimation when provider omits cost."""

    input_per_m: float
    cached_input_per_m: float
    output_per_m: float


DEFAULT_PRICING: dict[str, ModelPricing] = {
    "deepseek/deepseek-chat": ModelPricing(0.27, 0.07, 1.10),
    "deepseek/deepseek-reasoner": ModelPricing(0.55, 0.14, 2.19),
    "openai/gpt-4o-mini": ModelPricing(0.15, 0.075, 0.60),
    "openai/gpt-4o": ModelPricing(2.50, 1.25, 10.00),
    "openai/gpt-4.1-mini": ModelPricing(0.40, 0.10, 1.60),
    "qwen/qwen-plus": ModelPricing(0.40, 0.10, 1.20),
    "qwen/qwen-turbo": ModelPricing(0.05, 0.0125, 0.20),
    "qwen/qwen-max": ModelPricing(1.60, 0.40, 6.40),
    "qwen/qwen2.5-coder-32b-instruct": ModelPricing(0.30, 0.075, 0.90),
    "anthropic/claude-sonnet": ModelPricing(3.00, 0.30, 15.00),
}


class BudgetLedger:
    """Unified per-task & per-branch budget ledger with pre-execution enforcement.

    Fixes applied from Codex P0-6 & P0-7 review:
    - Tracks `root_run_id` + `branch_id` so global spend across all forks AND per-branch
      inherited caps are both accurately enforced (forking never grants a fresh full budget!).
    - `precheck_before_step()` uses `>=` BEFORE executing the next LLM/tool call so an
      exhausted budget stops immediately instead of running an extra step.
    - Refuses silent `$0.00` estimation for unknown models when tokens > 0 and API cost omitted.
    - Thread-safe reservation/recording lock for parallel branch execution.
    """

    def __init__(
        self,
        store: SQLiteStore,
        limits: BudgetLimits | None = None,
        pricing: dict[str, ModelPricing] | None = None,
        *,
        allow_unknown_model_zero_cost: bool = False,
    ) -> None:
        self.store = store
        self.limits = limits or BudgetLimits()
        self.pricing = {**DEFAULT_PRICING, **(pricing or {})}
        self.allow_unknown_model_zero_cost = allow_unknown_model_zero_cost
        self._branch_limits: dict[str, BudgetLimits] = {}
        self._lock = Lock()

    def register_branch_limits(self, run_id: str, inherited_remaining: dict[str, Any]) -> BudgetLimits:
        """Bind a forked branch's run_id to inherited remaining budget from its parent Checkpoint."""
        lim = BudgetLimits(
            max_tokens=int(inherited_remaining.get("remaining_tokens", self.limits.max_tokens)),
            max_cost_usd=float(inherited_remaining.get("remaining_cost_usd", self.limits.max_cost_usd)),
            max_wall_clock_seconds=float(
                inherited_remaining.get("remaining_wall_clock_seconds", self.limits.max_wall_clock_seconds)
            ),
            max_steps=int(inherited_remaining.get("remaining_steps", self.limits.max_steps)),
        )
        with self._lock:
            self._branch_limits[run_id] = lim
        return lim

    def _limits_for(self, run_id: str) -> BudgetLimits:
        return self._branch_limits.get(run_id, self.limits)

    def estimate_cost_usd(
        self,
        model_name: str,
        input_tokens: int,
        cached_input_tokens: int,
        output_tokens: int,
    ) -> float:
        rate = self.pricing.get(model_name)
        if rate is None:
            if (input_tokens > 0 or output_tokens > 0) and not self.allow_unknown_model_zero_cost:
                raise UnknownModelPricingError(
                    f"Unknown model pricing for {model_name!r}; register pricing or pass reported_cost_usd."
                )
            return 0.0
        uncached = max(0, input_tokens - cached_input_tokens)
        return (
            (uncached / 1_000_000.0) * rate.input_per_m
            + (cached_input_tokens / 1_000_000.0) * rate.cached_input_per_m
            + (output_tokens / 1_000_000.0) * rate.output_per_m
        )

    def _aggregate(self, entries: list[BudgetEntry], limits: BudgetLimits, run_id: str, root_run_id: str = "", branch_id: str = "main") -> BudgetSummary:
        in_tok = sum(e.input_tokens for e in entries)
        cached_tok = sum(e.cached_input_tokens for e in entries)
        out_tok = sum(e.output_tokens for e in entries)
        total_tok = in_tok + out_tok
        cost_usd = sum(e.model_cost_usd for e in entries)
        sandbox_s = sum(e.sandbox_seconds for e in entries)
        test_s = sum(e.test_seconds for e in entries)
        wall_s = sum(e.wall_clock_seconds for e in entries)
        retries = sum(e.retry_count for e in entries)
        counted_steps = sum(1 for e in entries if e.phase != "eval")

        rem_tok = max(0, limits.max_tokens - total_tok)
        rem_cost = max(0.0, limits.max_cost_usd - cost_usd)
        rem_steps = max(0, limits.max_steps - counted_steps)
        exhausted = (
            total_tok >= limits.max_tokens
            or cost_usd >= limits.max_cost_usd
            or wall_s >= limits.max_wall_clock_seconds
            or counted_steps >= limits.max_steps
        )
        return BudgetSummary(
            run_id=run_id,
            root_run_id=root_run_id or run_id,
            branch_id=branch_id,
            input_tokens=in_tok,
            cached_input_tokens=cached_tok,
            output_tokens=out_tok,
            total_tokens=total_tok,
            model_cost_usd=round(cost_usd, 8),
            sandbox_seconds=round(sandbox_s, 4),
            test_seconds=round(test_s, 4),
            wall_clock_seconds=round(wall_s, 4),
            retry_count=retries,
            step_count=counted_steps,
            remaining_tokens=rem_tok,
            remaining_cost_usd=round(rem_cost, 8),
            remaining_steps=rem_steps,
            is_exhausted=exhausted,
        )

    def precheck_before_step(self, run_id: str, *, root_run_id: str | None = None) -> BudgetSummary:
        """Enforce hard budget caps STRICTLY BEFORE executing the next step (`>=`)."""
        with self._lock:
            lim = self._limits_for(run_id)
            s = self._aggregate(self.store.list_budget_entries(run_id), lim, run_id, root_run_id or run_id)
            if s.total_tokens >= lim.max_tokens:
                raise BudgetExceededError(
                    f"Precheck blocked {run_id}: tokens exhausted ({s.total_tokens} >= {lim.max_tokens})"
                )
            if s.model_cost_usd >= lim.max_cost_usd:
                raise BudgetExceededError(
                    f"Precheck blocked {run_id}: cost exhausted (${s.model_cost_usd:.4f} >= ${lim.max_cost_usd:.4f})"
                )
            if s.wall_clock_seconds >= lim.max_wall_clock_seconds:
                raise BudgetExceededError(
                    f"Precheck blocked {run_id}: wall-clock exhausted ({s.wall_clock_seconds:.1f}s >= {lim.max_wall_clock_seconds:.1f}s)"
                )
            if s.step_count >= lim.max_steps:
                raise BudgetExceededError(
                    f"Precheck blocked {run_id}: steps exhausted ({s.step_count} >= {lim.max_steps})"
                )
            return s

    def record(
        self,
        *,
        run_id: str,
        step_idx: int,
        role: str,
        root_run_id: str | None = None,
        branch_id: str = "main",
        phase: Literal["baseline", "intervention", "control", "ranking", "eval"] = "baseline",
        model_name: str = "",
        input_tokens: int = 0,
        cached_input_tokens: int = 0,
        output_tokens: int = 0,
        reported_cost_usd: float | None = None,
        sandbox_seconds: float = 0.0,
        test_seconds: float = 0.0,
        wall_clock_seconds: float = 0.0,
        retry_count: int = 0,
        enforce_limit: bool = True,
    ) -> BudgetEntry:
        if reported_cost_usd is not None:
            cost_usd = float(reported_cost_usd)
            cost_source: Literal["api_reported", "estimated", "zero_llm"] = "api_reported"
        elif input_tokens == 0 and output_tokens == 0:
            cost_usd = 0.0
            cost_source = "zero_llm"
        else:
            cost_usd = self.estimate_cost_usd(
                model_name, input_tokens, cached_input_tokens, output_tokens
            )
            cost_source = "estimated"

        entry = BudgetEntry(
            entry_id=f"be_{uuid.uuid4().hex[:12]}",
            run_id=run_id,
            root_run_id=root_run_id or run_id,
            branch_id=branch_id,
            step_idx=step_idx,
            role=role,
            phase=phase,
            model_name=model_name,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=output_tokens,
            model_cost_usd=round(cost_usd, 8),
            cost_source=cost_source,
            sandbox_seconds=round(sandbox_seconds, 4),
            test_seconds=round(test_seconds, 4),
            wall_clock_seconds=round(wall_clock_seconds, 4),
            retry_count=retry_count,
        )
        with self._lock:
            self.store.append_budget_entry(entry)
            if enforce_limit:
                self._check_post_limit_unlocked(run_id)
        return entry

    def _check_post_limit_unlocked(self, run_id: str) -> BudgetSummary:
        lim = self._limits_for(run_id)
        s = self._aggregate(self.store.list_budget_entries(run_id), lim, run_id)
        if s.total_tokens > lim.max_tokens:
            raise BudgetExceededError(
                f"Run {run_id} exceeded max_tokens ({s.total_tokens} > {lim.max_tokens})"
            )
        if s.model_cost_usd > lim.max_cost_usd:
            raise BudgetExceededError(
                f"Run {run_id} exceeded max_cost_usd (${s.model_cost_usd:.4f} > ${lim.max_cost_usd:.4f})"
            )
        if s.wall_clock_seconds > lim.max_wall_clock_seconds:
            raise BudgetExceededError(
                f"Run {run_id} exceeded max_wall_clock_seconds ({s.wall_clock_seconds:.1f}s > {lim.max_wall_clock_seconds:.1f}s)"
            )
        if s.step_count > lim.max_steps:
            raise BudgetExceededError(
                f"Run {run_id} exceeded max_steps ({s.step_count} > {lim.max_steps})"
            )
        return s

    def summary(self, run_id: str) -> BudgetSummary:
        with self._lock:
            lim = self._limits_for(run_id)
            entries = self.store.list_budget_entries(run_id)
            rr = entries[0].root_run_id if entries else run_id
            br = entries[0].branch_id if entries else "main"
            return self._aggregate(entries, lim, run_id, rr, br)

    def root_summary(self, root_run_id: str) -> BudgetSummary:
        """Total actual spend across main run AND ALL forked branches under root_run_id."""
        with self._lock:
            entries = self.store.list_budget_entries_by_root(root_run_id)
            return self._aggregate(entries, self.limits, root_run_id, root_run_id, "all_branches")

    def check_limits(self, run_id: str) -> BudgetSummary:
        with self._lock:
            return self._check_post_limit_unlocked(run_id)

    def remaining_dict(self, run_id: str) -> dict[str, float | int]:
        s = self.summary(run_id)
        lim = self._limits_for(run_id)
        return {
            "remaining_tokens": s.remaining_tokens,
            "remaining_cost_usd": s.remaining_cost_usd,
            "remaining_steps": s.remaining_steps,
            "remaining_wall_clock_seconds": round(max(0.0, lim.max_wall_clock_seconds - s.wall_clock_seconds), 4),
            "used_tokens": s.total_tokens,
            "used_cost_usd": s.model_cost_usd,
        }
