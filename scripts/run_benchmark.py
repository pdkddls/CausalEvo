from __future__ import annotations

import argparse
import sys
from pathlib import Path

from causalevo.evaluation.benchmark_runner import CrossRepoBenchmarkRunner
from causalevo.evaluation.task_suite import (
    get_default_benchmark_tasks,
    materialize_task_repo,
)
from causalevo.evaluation.budget import BudgetLedger
from causalevo.core.schemas import BudgetLimits
from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.controller import DeterministicController
from causalevo.runtime.llm_policy import (
    OpenAICompatibleChatClient,
    OpenAIRolePolicy,
    load_llm_config_from_env,
)
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


def _run_live_smoke(output_dir: Path, env_path: Path | None, model: str | None) -> int:
    cfg = load_llm_config_from_env(env_path=env_path, model_override=model)
    client = OpenAICompatibleChatClient(cfg)
    task = get_default_benchmark_tasks()[0]

    output_dir.mkdir(parents=True, exist_ok=True)
    store = SQLiteStore(output_dir / "live_smoke.db")
    arts = ContentAddressedArtifactStore(output_dir / "artifacts")
    ckpts = CheckpointManager(store, arts, output_dir / "branches")
    budget = BudgetLedger(store, limits=BudgetLimits(max_tokens=40_000, max_cost_usd=0.50))
    repo_dir, hidden_eval = materialize_task_repo(task, output_dir)
    proxy = RoleMCPProxy(repo_dir=repo_dir, store=store, artifacts=arts)
    controller = DeterministicController(
        store=store, artifacts=arts, checkpoints=ckpts, budget=budget,
        mcp_proxy=proxy, repo_dir=repo_dir, max_patch_attempts=2, max_turns_per_role=6,
    )

    res = controller.run_task(
        task_id=task.task_id,
        repo=task.repo,
        issue_prompt=task.issue_prompt,
        explorer_policy=OpenAIRolePolicy(client, role="explorer"),
        patcher_policy=OpenAIRolePolicy(client, role="patcher"),
        verifier_policy=OpenAIRolePolicy(client, role="verifier"),
        split="smoke",
        hidden_eval_fn=hidden_eval,
    )
    print(f"[LIVE SMOKE] task={task.task_id} model={cfg.model_name}")
    print(f"  status={res.run_record.status} hidden_passed={res.hidden_eval_passed}")
    print(
        f"  tokens={res.budget_summary.total_tokens} (cached={res.budget_summary.cached_input_tokens}) "
        f"cost_usd=${res.budget_summary.model_cost_usd:.6f}"
    )
    print(f"  db={output_dir / 'live_smoke.db'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CausalEvo W5 reproducible cross-repo benchmark runner (train -> dev Pareto/gate -> heldout R0..R5)."
    )
    parser.add_argument("--mode", choices=["simulated", "live"], default="simulated")
    parser.add_argument("--live-smoke", action="store_true", help="Run a single live LLM smoke task.")
    parser.add_argument("--output-dir", type=Path, default=Path(".causalevo_data/w5_benchmark"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--model", type=str, default=None, help="Override CAUSALEVO_MODEL in live mode.")
    parser.add_argument("--experiment-id", type=str, default="causalevo_w5_bench")
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--max-extra-cost-usd", type=float, default=0.05)
    parser.add_argument("--max-extra-tokens", type=int, default=25_000)
    parser.add_argument("--lambdas", type=str, default="0.0,2.0,10.0")
    parser.add_argument("--l2-alpha", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    env_path = args.env_file if args.env_file.exists() else None
    if args.live_smoke:
        return _run_live_smoke(args.output_dir, env_path, args.model)

    llm_client: OpenAICompatibleChatClient | None = None
    if args.mode == "live":
        cfg = load_llm_config_from_env(env_path=env_path, model_override=args.model)
        llm_client = OpenAICompatibleChatClient(cfg)

    lambda_grid = [float(x.strip()) for x in args.lambdas.split(",") if x.strip()]
    runner = CrossRepoBenchmarkRunner(
        output_dir=args.output_dir,
        mode=args.mode,
        llm_client=llm_client,
        experiment_id=args.experiment_id,
        max_extra_cost_usd=args.max_extra_cost_usd,
        max_extra_tokens=args.max_extra_tokens,
        top_k=args.top_k,
        seed=args.seed,
    )
    report = runner.run(lambda_grid=lambda_grid, l2_alpha=args.l2_alpha)
    print(f"Benchmark completed -> {args.output_dir / 'benchmark_summary.md'}")
    print(f"Promoted policy: {report.promoted_policy_version} (passed={report.promotion_passed}, lambda={report.selected_lambda})")
    for mname, info in report.heldout_method_summary.items():
        print(
            f"  {mname:32s}  selected={info['selected_recovery_rate']:.2%}  "
            f"oracle={info['oracle_recovery_rate']:.2%}  cost=${info['mean_extra_cost_usd']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
