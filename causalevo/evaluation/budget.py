from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Literal

from causalevo.core.schemas import BudgetEntry, BudgetLimits, BudgetSummary
from causalevo.memory.store import SQLiteStore


class BudgetExceededError(RuntimeError):
    """Raised when a run breaches its hard token, USD cost, or wall-clock budget cap."""


@dataclass(frozen=True)
class ModelPricing:
    """Per-million-token USD pricing table for cost estimation when provider omits cost."""

    input_per_m: float
    cached_input_per_m: float
    output_per_m: float


DEFAULT_PRICING: dict[str, ModelPricing] = {
    # Reference rates; always prefer API-reported cost when available.
    "deepseek/deepseek-chat": ModelPricing(0.27, 0.07, 1.10),
    "deepseek/deepseek-reasoner": ModelPricing(0.55, 0.14, 2.19),
    "openai/gpt-4o-mini": ModelPricing(0.15, 0.075, 0.60),
    "anthropic/claude-sonnet": ModelPricing(3.00, 0.30, 15.00),
}


class BudgetLedger:
    """Unified per-task budget ledger accounting for ALL roles, retries, controls, and forks."""

    def __init__(
        self,
        store: SQLiteStore,
        limits: BudgetLimits | None = None,
        pricing: dict[str, ModelPricing] | None = None,
    ) -> None:
        self.store = store
        self.limits = limits or BudgetLimits()
        self.pricing = {**DEFAULT_PRICING, **(pricing or {})}

    def estimate_cost_usd(
        self,
        model_name: str,
        input_tokens: int,
        cached_input_tokens: int,
        output_tokens: int,
    ) -> float:
        rate = self.pricing.get(model_name)
        if rate is None:
            return 0.0
        uncached = max(0, input_tokens - cached_input_tokens)
        return (
            (uncached / 1_000_000.0) * rate.input_per_m
            + (cached_input_tokens / 1_000_000.0) * rate.cached_input_per_m
            + (output_tokens / 1_000_000.0) * rate.output_per_m
        )

    def record(
        self,
        *,
        run_id: str,
        step_idx: int,
        role: str,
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
        self.store.append_budget_entry(entry)

        if enforce_limit:
            self.check_limits(run_id)
        return entry

    def summary(self, run_id: str) -> BudgetSummary:
        entries = self.store.list_budget_entries(run_id)
        in_tok = sum(e.input_tokens for e in entries)
        cached_tok = sum(e.cached_input_tokens for e in entries)
        out_tok = sum(e.output_tokens for e in entries)
        total_tok = in_tok + out_tok
        cost_usd = sum(e.model_cost_usd for e in entries)
        sandbox_s = sum(e.sandbox_seconds for e in entries)
        test_s = sum(e.test_seconds for e in entries)
        wall_s = sum(e.wall_clock_seconds for e in entries)
        retries = sum(e.retry_count for e in entries)

        rem_tok = max(0, self.limits.max_tokens - total_tok)
        rem_cost = max(0.0, self.limits.max_cost_usd - cost_usd)
        exhausted = (
            total_tok > self.limits.max_tokens
            or cost_usd > self.limits.max_cost_usd
            or wall_s > self.limits.max_wall_clock_seconds
            or len(entries) > self.limits.max_steps
        )
        return BudgetSummary(
            run_id=run_id,
            input_tokens=in_tok,
            cached_input_tokens=cached_tok,
            output_tokens=out_tok,
            total_tokens=total_tok,
            model_cost_usd=round(cost_usd, 8),
            sandbox_seconds=round(sandbox_s, 4),
            test_seconds=round(test_s, 4),
            wall_clock_seconds=round(wall_s, 4),
            retry_count=retries,
            step_count=len(entries),
            remaining_tokens=rem_tok,
            remaining_cost_usd=round(rem_cost, 8),
            is_exhausted=exhausted,
        )

    def check_limits(self, run_id: str) -> BudgetSummary:
        s = self.summary(run_id)
        if s.total_tokens > self.limits.max_tokens:
            raise BudgetExceededError(
                f"Run {run_id} exceeded max_tokens ({s.total_tokens} > {self.limits.max_tokens})"
            )
        if s.model_cost_usd > self.limits.max_cost_usd:
            raise BudgetExceededError(
                f"Run {run_id} exceeded max_cost_usd (${s.model_cost_usd:.4f} > ${self.limits.max_cost_usd:.4f})"
            )
        if s.wall_clock_seconds > self.limits.max_wall_clock_seconds:
            raise BudgetExceededError(
                f"Run {run_id} exceeded max_wall_clock_seconds ({s.wall_clock_seconds:.1f}s > {self.limits.max_wall_clock_seconds:.1f}s)"
            )
        if s.step_count > self.limits.max_steps:
            raise BudgetExceededError(
                f"Run {run_id} exceeded max_steps ({s.step_count} > {self.limits.max_steps})"
            )
        return s

    def remaining_dict(self, run_id: str) -> dict[str, float | int]:
        s = self.summary(run_id)
        return {
            "remaining_tokens": s.remaining_tokens,
            "remaining_cost_usd": s.remaining_cost_usd,
            "remaining_steps": max(0, self.limits.max_steps - s.step_count),
            "used_tokens": s.total_tokens,
            "used_cost_usd": s.model_cost_usd,
        }
