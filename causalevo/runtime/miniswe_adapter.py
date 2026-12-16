from __future__ import annotations

import importlib.util
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from causalevo.core.schemas import RunRecord, StepEvent, utc_now_iso
from causalevo.evaluation.budget import BudgetExceededError, BudgetLedger
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.sandbox import Sandbox
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


@dataclass
class AgentTurnProposal:
    """Normalized model output for a single SWE bash step (compatible with mini-swe-agent)."""

    thought: str
    command: str | None
    done: bool = False
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reported_cost_usd: float | None = None
    model_name: str = ""


class StepPolicy(Protocol):
    def next_action(self, messages: list[dict[str, Any]], step_idx: int) -> AgentTurnProposal: ...


def is_minisweagent_installed() -> bool:
    return importlib.util.find_spec("minisweagent") is not None


class MiniSWEModelPolicy:
    """Bridges a mini-swe-agent v2 `Model` (duck-typed `.query(messages)`) into CausalEvo.

    Follows mini-swe-agent v2 message contract (`extra.actions`, `extra.cost`, `extra.response.usage`).
    """

    def __init__(
        self,
        model: Any,
        *,
        model_name: str = "",
        system_prompt: str = (
            "You are a software engineering agent fixing a repository issue. "
            "Emit one concise bash command per turn, or return no actions when finished."
        ),
    ) -> None:
        self.model = model
        self.model_name = model_name or getattr(getattr(model, "config", None), "model_name", "")
        self.system_prompt = system_prompt

    @classmethod
    def from_model_name(cls, model_name: str, **model_kwargs: Any) -> "MiniSWEModelPolicy":
        if not is_minisweagent_installed():
            raise RuntimeError(
                "mini-swe-agent is not installed. Run `pip install -e \".[swe]\"` "
                "(tip: if C: disk space is tight, place your venv on D:)."
            )
        from minisweagent.models import get_model  # type: ignore[import-not-found]

        model = get_model(model_name, model_kwargs or None)
        return cls(model=model, model_name=model_name)

    def next_action(self, messages: list[dict[str, Any]], step_idx: int) -> AgentTurnProposal:
        full_messages = [{"role": "system", "content": self.system_prompt}, *messages]
        msg: dict[str, Any] = self.model.query(full_messages)
        extra = msg.get("extra", {}) if isinstance(msg, dict) else {}
        actions = extra.get("actions", []) or []
        usage = (extra.get("response") or {}).get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}

        cmd: str | None = None
        if actions:
            first = actions[0]
            cmd = first.get("command") if isinstance(first, dict) else str(first)

        cost = extra.get("cost")
        return AgentTurnProposal(
            thought=str(msg.get("content", "")),
            command=cmd,
            done=(cmd is None),
            input_tokens=int(usage.get("prompt_tokens", 0) or 0),
            cached_input_tokens=int(prompt_details.get("cached_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
            reported_cost_usd=float(cost) if cost is not None else None,
            model_name=self.model_name,
        )


class InstrumentedSWERunner:
    """Thin mini-swe-agent-compatible single-agent runner (B0 baseline & fork replay core).

    Wraps a minimal bash-loop execution model with:
    1. Pre-action Checkpoint capture (S_{t-1}) before every command executes;
    2. Unified BudgetLedger accounting & hard budget enforcement;
    3. Automatic large-output offloading to ContentAddressedArtifactStore.
    """

    def __init__(
        self,
        *,
        store: SQLiteStore,
        artifacts: ContentAddressedArtifactStore,
        checkpoints: CheckpointManager,
        budget: BudgetLedger,
        sandbox: Sandbox,
        role: str = "single_agent",
        max_output_chars: int = 4000,
    ) -> None:
        self.store = store
        self.artifacts = artifacts
        self.checkpoints = checkpoints
        self.budget = budget
        self.sandbox = sandbox
        self.role = role
        self.max_output_chars = max_output_chars

    def run(
        self,
        *,
        task_id: str,
        repo: str,
        issue_prompt: str,
        policy: StepPolicy,
        run_id: str | None = None,
        split: str = "smoke",
        mode: str = "B0_single",
        max_steps: int = 20,
        start_step_idx: int = 0,
        initial_messages: list[dict[str, Any]] | None = None,
        initial_artifact_hashes: list[str] | None = None,
        parent_checkpoint_id: str | None = None,
        phase: str = "baseline",
        verify_fn: Callable[[Sandbox], bool] | None = None,
    ) -> RunRecord:
        rid = run_id or f"run_{uuid.uuid4().hex[:10]}"
        run_rec = RunRecord(
            run_id=rid,
            task_id=task_id,
            repo=repo,
            split=split,  # type: ignore[arg-type]
            mode=mode,
            status="running",
        )
        self.store.save_run(run_rec)

        messages: list[dict[str, Any]] = (
            list(initial_messages)
            if initial_messages is not None
            else [{"role": "user", "content": issue_prompt}]
        )
        seen_artifacts: list[str] = list(initial_artifact_hashes or [])
        last_ckpt_id = parent_checkpoint_id

        try:
            for offset in range(max_steps):
                step_idx = start_step_idx + offset
                t_step = time.perf_counter()

                # Capture S_{t-1} STRICTLY BEFORE step_idx executes!
                ckpt = self.checkpoints.capture_pre_action(
                    repo_dir=self.sandbox.workdir,
                    run_id=rid,
                    step_idx=step_idx,
                    role=self.role,
                    parent_checkpoint_id=last_ckpt_id,
                    artifact_hashes=seen_artifacts,
                    message_prefix=messages,
                    remaining_budget=self.budget.remaining_dict(rid),
                    tool_config_snapshot={"sandbox_workdir": str(self.sandbox.workdir)},
                )
                last_ckpt_id = ckpt.checkpoint_id

                proposal = policy.next_action(messages, step_idx)
                run_rec.model_name = proposal.model_name or run_rec.model_name

                if proposal.done or not proposal.command:
                    self.budget.record(
                        run_id=rid,
                        step_idx=step_idx,
                        role=self.role,
                        phase=phase,  # type: ignore[arg-type]
                        model_name=proposal.model_name,
                        input_tokens=proposal.input_tokens,
                        cached_input_tokens=proposal.cached_input_tokens,
                        output_tokens=proposal.output_tokens,
                        reported_cost_usd=proposal.reported_cost_usd,
                        wall_clock_seconds=time.perf_counter() - t_step,
                    )
                    self.store.save_step(
                        StepEvent(
                            step_id=f"st_{rid}_{step_idx}",
                            run_id=rid,
                            step_idx=step_idx,
                            role=self.role,
                            pre_checkpoint_id=ckpt.checkpoint_id,
                            action_type="finish",
                            action_payload={"thought": proposal.thought},
                        )
                    )
                    break

                exec_res = self.sandbox.execute(proposal.command)
                compact_obs, handle = self.artifacts.offload_if_large(
                    exec_res.combined_output,
                    max_chars=self.max_output_chars,
                    metadata={"run_id": rid, "step_idx": step_idx, "command": proposal.command},
                )
                if handle is not None:
                    seen_artifacts.append(handle.sha256)

                messages.append(
                    {"role": "assistant", "content": f"Thought: {proposal.thought}\nCommand: {proposal.command}"}
                )
                messages.append(
                    {"role": "user", "content": f"[rc={exec_res.returncode}]\n{compact_obs}"}
                )

                self.store.save_step(
                    StepEvent(
                        step_id=f"st_{rid}_{step_idx}",
                        run_id=rid,
                        step_idx=step_idx,
                        role=self.role,
                        pre_checkpoint_id=ckpt.checkpoint_id,
                        action_type="bash",
                        action_payload={
                            "thought": proposal.thought,
                            "command": proposal.command,
                            "returncode": exec_res.returncode,
                            "timed_out": exec_res.timed_out,
                        },
                        observation_summary=compact_obs[:500],
                        artifact_handle=handle,
                    )
                )

                self.budget.record(
                    run_id=rid,
                    step_idx=step_idx,
                    role=self.role,
                    phase=phase,  # type: ignore[arg-type]
                    model_name=proposal.model_name,
                    input_tokens=proposal.input_tokens,
                    cached_input_tokens=proposal.cached_input_tokens,
                    output_tokens=proposal.output_tokens,
                    reported_cost_usd=proposal.reported_cost_usd,
                    sandbox_seconds=exec_res.duration_seconds,
                    wall_clock_seconds=time.perf_counter() - t_step,
                )

            if verify_fn is not None:
                t_ver = time.perf_counter()
                passed = bool(verify_fn(self.sandbox))
                self.budget.record(
                    run_id=rid,
                    step_idx=start_step_idx + max_steps,
                    role="evaluator",
                    phase="eval",
                    test_seconds=time.perf_counter() - t_ver,
                    wall_clock_seconds=time.perf_counter() - t_ver,
                    enforce_limit=False,
                )
                run_rec.resolved = passed
                run_rec.status = "passed" if passed else "failed"
            else:
                run_rec.status = "passed"
        except BudgetExceededError as exc:
            run_rec.status = "budget_exhausted"
            run_rec.resolved = False
            run_rec.metadata["budget_error"] = str(exc)
        except Exception as exc:
            run_rec.status = "error"
            run_rec.resolved = False
            run_rec.metadata["error"] = repr(exc)
        finally:
            run_rec.finished_at = utc_now_iso()
            self.store.save_run(run_rec)

        return run_rec
