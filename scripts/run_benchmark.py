from __future__ import annotations

import argparse
import sys
import urllib.error
import uuid
from datetime import datetime, timezone
from pathlib import Path

from causalevo.core.schemas import BudgetLimits
from causalevo.evaluation.benchmark_runner import (
    CrossRepoBenchmarkRunner,
    GlobalBudgetStopError,
)
from causalevo.evaluation.budget import BudgetExceededError, BudgetLedger, UnknownModelPricingError
from causalevo.evaluation.swebench_suite import (
    DEFAULT_SWEBENCH_ENVS,
    DEFAULT_SWEBENCH_MANIFEST,
    DEFAULT_SWEBENCH_MIRRORS,
    load_verified_swebench_tasks,
    materialize_swebench_task,
)
from causalevo.evaluation.v2_runner import BudgetSplitV2, CausalEvoV2Runner
from causalevo.evaluation.task_suite import (
    get_default_benchmark_tasks,
    materialize_task_repo,
)
from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.controller import DeterministicController
from causalevo.runtime.llm_policy import (
    LLMHTTPError,
    LLMProtocolError,
    OpenAICompatibleChatClient,
    OpenAIRolePolicy,
    UsageValidationError,
    load_llm_config_from_env,
    preflight_check,
)
from causalevo.tracing.artifacts import ContentAddressedArtifactStore

# Explicit CLI exit codes (W5.5 Codex P0-08):
EXIT_OK = 0
EXIT_TASK_FAILED = 1
EXIT_CONFIG_OR_PROTOCOL = 2
EXIT_BUDGET_OR_BILLING = 3
EXIT_TRANSPORT_ERROR = 4


def _fmt_opt_pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.2%}"


def _fmt_opt_usd(val: float | None) -> str:
    return "N/A" if val is None else f"${val:.6f}"


def _run_live_preflight(
    env_path: Path | None,
    model: str | None,
    provider: str | None,
    wire_model: str | None,
) -> int:
    try:
        cfg = load_llm_config_from_env(
            env_path=env_path,
            model_override=model,
            provider_override=provider,
            wire_model_override=wire_model,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"[LIVE PREFLIGHT CONFIG ERROR] {exc}", file=sys.stderr)
        return EXIT_CONFIG_OR_PROTOCOL

    summary = cfg.sanitized_summary()
    print(
        f"[LIVE PREFLIGHT] provider={summary['provider']} host={summary['host']} "
        f"model={summary['model_name']} wire_model={summary['wire_model']} "
        f"json_object={summary['supports_json_object']} temp_supported={summary['supports_temperature']}"
    )
    client = OpenAICompatibleChatClient(cfg)
    try:
        res = preflight_check(client)
    except UsageValidationError as exc:
        print(f"[LIVE PREFLIGHT BILLING ERROR] {exc}", file=sys.stderr)
        return EXIT_BUDGET_OR_BILLING
    except LLMProtocolError as exc:
        print(f"[LIVE PREFLIGHT PROTOCOL ERROR] {exc.tag}: {exc}", file=sys.stderr)
        return EXIT_CONFIG_OR_PROTOCOL
    except (LLMHTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[LIVE PREFLIGHT TRANSPORT ERROR] {exc}", file=sys.stderr)
        return EXIT_TRANSPORT_ERROR

    print(
        f"[LIVE PREFLIGHT OK] protocol={res.protocol_mode} finish_reason={res.finish_reason} "
        f"tokens=({res.input_tokens} in / {res.cached_input_tokens} cached / {res.output_tokens} out) "
        f"usage_status={res.usage_status}"
    )
    return EXIT_OK


def _run_live_smoke(
    output_dir: Path,
    env_path: Path | None,
    model: str | None,
    provider: str | None,
    wire_model: str | None,
    *,
    max_cost_usd: float,
    max_tokens: int,
    reuse_output_dir: bool,
) -> int:
    try:
        cfg = load_llm_config_from_env(
            env_path=env_path,
            model_override=model,
            provider_override=provider,
            wire_model_override=wire_model,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"[LIVE SMOKE CONFIG ERROR] {exc}", file=sys.stderr)
        return EXIT_CONFIG_OR_PROTOCOL

    summary = cfg.sanitized_summary()
    if reuse_output_dir:
        run_dir = output_dir.resolve()
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = (output_dir / f"smoke_{ts}_{uuid.uuid4().hex[:6]}").resolve()

    print(
        f"[LIVE SMOKE START] provider={summary['provider']} host={summary['host']} "
        f"model={summary['model_name']} wire_model={summary['wire_model']} "
        f"budget=(${max_cost_usd:.4f}, {max_tokens} tokens) run_dir={run_dir}"
    )
    client = OpenAICompatibleChatClient(cfg)
    task = get_default_benchmark_tasks()[0]

    run_dir.mkdir(parents=True, exist_ok=True)
    store = SQLiteStore(run_dir / "live_smoke.db")
    arts = ContentAddressedArtifactStore(run_dir / "artifacts")
    ckpts = CheckpointManager(store, arts, run_dir / "branches")
    budget = BudgetLedger(store, limits=BudgetLimits(max_tokens=max_tokens, max_cost_usd=max_cost_usd))
    repo_dir, hidden_eval = materialize_task_repo(task, run_dir)
    proxy = RoleMCPProxy(repo_dir=repo_dir, store=store, artifacts=arts)
    controller = DeterministicController(
        store=store,
        artifacts=arts,
        checkpoints=ckpts,
        budget=budget,
        mcp_proxy=proxy,
        repo_dir=repo_dir,
        max_patch_attempts=2,
        max_turns_per_role=6,
    )

    try:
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
    except (UsageValidationError, UnknownModelPricingError, BudgetExceededError) as exc:
        print(f"[LIVE SMOKE BILLING/BUDGET ERROR] {exc}", file=sys.stderr)
        return EXIT_BUDGET_OR_BILLING
    except (LLMHTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[LIVE SMOKE TRANSPORT ERROR] {exc}", file=sys.stderr)
        return EXIT_TRANSPORT_ERROR

    print(f"[LIVE SMOKE] task={task.task_id} model={cfg.model_name}")
    print(f"  status={res.run_record.status} hidden_passed={res.hidden_eval_passed}")
    print(
        f"  tokens={res.budget_summary.total_tokens} (cached={res.budget_summary.cached_input_tokens}) "
        f"cost_usd=${res.budget_summary.model_cost_usd:.6f}"
    )
    print(f"  db={run_dir / 'live_smoke.db'}")

    if res.run_record.status == "budget_exhausted":
        return EXIT_BUDGET_OR_BILLING
    if res.run_record.status == "error":
        err_text = str(res.run_record.metadata.get("error", ""))
        print(f"  error={err_text}", file=sys.stderr)
        if "UnknownModelPricingError" in err_text or "UsageValidationError" in err_text:
            return EXIT_BUDGET_OR_BILLING
        if "LLMHTTPError" in err_text or "URLError" in err_text or "TimeoutError" in err_text:
            return EXIT_TRANSPORT_ERROR
        return EXIT_CONFIG_OR_PROTOCOL
    if res.budget_summary.total_tokens <= 0:
        print("  error=zero billed tokens recorded for live smoke", file=sys.stderr)
        return EXIT_BUDGET_OR_BILLING
    if res.run_record.status == "passed" and res.hidden_eval_passed is True:
        return EXIT_OK
    return EXIT_TASK_FAILED


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CausalEvo reproducible cross-repo benchmark runner (train -> dev Pareto/gate -> heldout R0..R5)."
    )
    parser.add_argument(
        "--mode",
        choices=["simulated", "live"],
        default=None,
        help="Execution mode (default: simulated unless --live-preflight or --live-smoke is set).",
    )
    parser.add_argument(
        "--live-preflight",
        action="store_true",
        help="Level-1 live API connectivity, JSON protocol & usage probe (~20 tokens).",
    )
    parser.add_argument(
        "--live-smoke",
        action="store_true",
        help="Level-2 single-task live LLM smoke test in an isolated run directory.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(".causalevo_data/w5_benchmark"))
    parser.add_argument(
        "--reuse-output-dir",
        action="store_true",
        help="For --live-smoke, write directly into --output-dir instead of creating an isolated subdir.",
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--model", type=str, default=None, help="Override CAUSALEVO_MODEL in live mode.")
    parser.add_argument("--provider", type=str, default=None, help="Override CAUSALEVO_PROVIDER in live mode.")
    parser.add_argument("--wire-model", type=str, default=None, help="Override CAUSALEVO_WIRE_MODEL in live mode.")
    parser.add_argument(
        "--suite",
        choices=["synthetic", "swebench"],
        default="synthetic",
        help="Task suite: 10-task built-in synthetic suite OR verified local SWE-bench suite.",
    )
    parser.add_argument("--swebench-manifest", type=Path, default=DEFAULT_SWEBENCH_MANIFEST)
    parser.add_argument("--swebench-mirrors", type=Path, default=DEFAULT_SWEBENCH_MIRRORS)
    parser.add_argument("--swebench-envs", type=Path, default=DEFAULT_SWEBENCH_ENVS)
    parser.add_argument(
        "--max-tasks-per-split",
        type=str,
        default="",
        help="Optional split caps for swebench, e.g. 'train=8,dev=5,heldout=8'.",
    )
    parser.add_argument("--max-turns-per-role", type=int, default=8)
    parser.add_argument("--collect-top-k", type=int, default=4)
    parser.add_argument(
        "--b1-only",
        action="store_true",
        help="Run only initial B1 passes across train/dev/heldout to calibrate natural failure rate.",
    )
    parser.add_argument(
        "--reuse-existing-b1",
        action="store_true",
        help="Reuse already-persisted B1 main runs in --output-dir without re-spending on B1.",
    )
    parser.add_argument(
        "--reuse-existing-train-collection",
        action="store_true",
        help="Reuse already-persisted Stage-1 train counterfactual records in --output-dir.",
    )
    parser.add_argument("--experiment-id", type=str, default="causalevo_w5_bench")
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--max-extra-cost-usd", type=float, default=0.05)
    parser.add_argument("--max-extra-tokens", type=int, default=25_000)
    parser.add_argument(
        "--max-total-cost-usd",
        type=float,
        default=None,
        help="Hard global USD stop-loss for live benchmark / smoke (defaults to 1.00 in live mode, 0.50 in smoke).",
    )
    parser.add_argument("--lambdas", type=str, default="0.0,2.0,10.0")
    parser.add_argument("--l2-alpha", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--v2",
        action="store_true",
        help="Run Fused CausalEvo v2 3x2 benchmark (Dirichlet-shrunk action-family evolution + two-tier verification + split cache).",
    )
    parser.add_argument(
        "--v2-enable-repro",
        action="store_true",
        help="Enable Layer-2 frozen public-issue differential reproducer in --v2 mode.",
    )
    parser.add_argument(
        "--v2-spot-checks",
        type=int,
        default=0,
        help="Number of stratified replicate-0 vs replicate-1 stochasticity spot-checks in --v2 mode.",
    )
    parser.add_argument("--v2-beta", type=float, default=0.1)
    parser.add_argument("--v2-min-train-tasks", type=int, default=5)
    parser.add_argument(
        "--exclude-tasks-from-db",
        type=Path,
        default=None,
        help="Optional SQLite DB path whose already-used B1 task_ids should be excluded (for fresh untouched evaluation).",
    )
    args = parser.parse_args(argv)

    # Reject explicit flag conflicts (P0: `--mode simulated --live-smoke` must NEVER hit real APIs!)
    if args.mode == "simulated" and (args.live_smoke or args.live_preflight):
        print(
            "[CLI ERROR] Conflicting flags: --mode simulated cannot be combined with "
            "--live-preflight or --live-smoke.",
            file=sys.stderr,
        )
        return EXIT_CONFIG_OR_PROTOCOL
    if args.live_preflight and args.live_smoke:
        print(
            "[CLI ERROR] Choose either --live-preflight (Level 1) or --live-smoke (Level 2).",
            file=sys.stderr,
        )
        return EXIT_CONFIG_OR_PROTOCOL

    env_path = args.env_file if args.env_file.exists() else None
    if args.live_preflight:
        return _run_live_preflight(env_path, args.model, args.provider, args.wire_model)

    if args.live_smoke:
        smoke_cap = 0.50 if args.max_total_cost_usd is None else args.max_total_cost_usd
        return _run_live_smoke(
            args.output_dir,
            env_path,
            args.model,
            args.provider,
            args.wire_model,
            max_cost_usd=smoke_cap,
            max_tokens=40_000,
            reuse_output_dir=args.reuse_output_dir,
        )

    eff_mode = args.mode or "simulated"
    llm_client: OpenAICompatibleChatClient | None = None
    max_total_cost = args.max_total_cost_usd
    if eff_mode == "live":
        try:
            cfg = load_llm_config_from_env(
                env_path=env_path,
                model_override=args.model,
                provider_override=args.provider,
                wire_model_override=args.wire_model,
            )
        except (ValueError, RuntimeError) as exc:
            print(f"[LIVE BENCHMARK CONFIG ERROR] {exc}", file=sys.stderr)
            return EXIT_CONFIG_OR_PROTOCOL
        if max_total_cost is None:
            max_total_cost = 1.00
        summary = cfg.sanitized_summary()
        print(
            f"[LIVE BENCHMARK START] provider={summary['provider']} host={summary['host']} "
            f"model={summary['model_name']} wire_model={summary['wire_model']} "
            f"max_total_cost_usd=${max_total_cost:.4f}"
        )
        llm_client = OpenAICompatibleChatClient(cfg)

    lambda_grid = [float(x.strip()) for x in args.lambdas.split(",") if x.strip()]
    if not lambda_grid:
        print("[CLI ERROR] --lambdas must specify at least one numeric value.", file=sys.stderr)
        return EXIT_CONFIG_OR_PROTOCOL

    tasks_arg = None
    materializer_arg = None
    if args.suite == "swebench":
        if eff_mode != "live":
            print(
                "[CLI ERROR] --suite swebench requires --mode live (real repositories have no simulated policy).",
                file=sys.stderr,
            )
            return EXIT_CONFIG_OR_PROTOCOL
        caps: dict[str, int] | None = None
        if args.max_tasks_per_split.strip():
            caps = {}
            for tok in args.max_tasks_per_split.split(","):
                if "=" in tok:
                    sk, sv = tok.split("=", 1)
                    caps[sk.strip()] = int(sv.strip())
        exclude_ids: set[str] | None = None
        if args.exclude_tasks_from_db is not None and args.exclude_tasks_from_db.exists():
            from causalevo.memory.store import SQLiteStore as _ExStore

            ex_store = _ExStore(args.exclude_tasks_from_db)
            exclude_ids = {r.task_id for r in ex_store.list_runs() if r.branch_id == "main"}
            print(f"[SWEBENCH SUITE] excluding {len(exclude_ids)} previously used task_ids", flush=True)
        tasks_arg = load_verified_swebench_tasks(
            manifest_path=args.swebench_manifest,
            mirror_root=args.swebench_mirrors,
            env_root=args.swebench_envs,
            max_per_split=caps,
            exclude_instance_ids=exclude_ids,
        )
        if not tasks_arg:
            print("[CLI ERROR] No verified SWE-bench tasks loaded from manifest.", file=sys.stderr)
            return EXIT_CONFIG_OR_PROTOCOL
        materializer_arg = materialize_swebench_task
        print(f"[SWEBENCH SUITE] loaded {len(tasks_arg)} verified tasks across splits", flush=True)

    if args.v2:
        v2_usd = args.max_extra_cost_usd if args.max_extra_cost_usd != 0.05 else 0.045
        v2_tok = args.max_extra_tokens if args.max_extra_tokens != 25_000 else 250_000
        v2_runner = CausalEvoV2Runner(
            output_dir=args.output_dir,
            mode=eff_mode,  # type: ignore[arg-type]
            llm_client=llm_client,
            tasks=tasks_arg,
            task_materializer=materializer_arg,
            experiment_id=args.experiment_id,
            budget_split=BudgetSplitV2.from_total(total_usd=v2_usd, total_tokens=v2_tok),
            max_total_cost_usd=max_total_cost,
            max_turns_per_role=args.max_turns_per_role,
            beta=args.v2_beta,
            min_train_tasks=args.v2_min_train_tasks,
            enable_layer2_repro=args.v2_enable_repro,
            reuse_existing_b1=args.reuse_existing_b1,
            seed=args.seed,
        )
        try:
            v2_rep = v2_runner.run_full_v2_benchmark(n_variance_spot_checks=args.v2_spot_checks)
        except BudgetExceededError as exc:
            print(f"[GLOBAL COST STOP-LOSS] {exc}", file=sys.stderr)
            return EXIT_BUDGET_OR_BILLING
        print(f"CausalEvo v2 Benchmark completed -> {args.output_dir / 'v2_benchmark_summary.md'}")
        print(
            f"Dev Gate: {v2_rep.dev_gate_report['decision']} ({v2_rep.dev_gate_report['reason_code']}) | "
            f"Active Policy: {v2_rep.active_policy_version} | "
            f"Physical API Spend: ${v2_rep.cost_accounting['physical_api_spend_usd']:.5f} "
            f"(cache hits={v2_rep.cost_accounting['cache_hits']})"
        )
        for mname in ("R0@1", "R6@1", "R5v2@1", "R0@2", "R6_cascade@2", "R7_evolved@2"):
            info = v2_rep.heldout_method_summary[mname]
            print(
                f"  {mname:16s}  rec={info['n_selected_recovered']}/{info['n_failed_tasks']} "
                f"({_fmt_opt_pct(info['selected_recovery_rate']):>7s})  "
                f"frr={_fmt_opt_pct(info['false_recovery_rate']):>7s}  "
                f"cost={_fmt_opt_usd(info['mean_logical_cost_usd'])}"
            )
        return EXIT_OK

    runner = CrossRepoBenchmarkRunner(
        output_dir=args.output_dir,
        mode=eff_mode,  # type: ignore[arg-type]
        llm_client=llm_client,
        tasks=tasks_arg,
        task_materializer=materializer_arg,
        experiment_id=args.experiment_id,
        max_extra_cost_usd=args.max_extra_cost_usd,
        max_extra_tokens=args.max_extra_tokens,
        max_total_cost_usd=max_total_cost,
        max_turns_per_role=args.max_turns_per_role,
        top_k=args.top_k,
        seed=args.seed,
    )
    try:
        report = runner.run(
            lambda_grid=lambda_grid,
            l2_alpha=args.l2_alpha,
            collect_top_k=args.collect_top_k,
            b1_only=args.b1_only,
            reuse_existing_b1=args.reuse_existing_b1,
            reuse_existing_train_collection=args.reuse_existing_train_collection,
        )
    except GlobalBudgetStopError as exc:
        print(f"[GLOBAL COST STOP-LOSS] {exc}", file=sys.stderr)
        return EXIT_BUDGET_OR_BILLING

    print(f"Benchmark completed -> {args.output_dir / 'benchmark_summary.md'}")
    print(
        f"Evolution: {report.evolution_status} | Held-out: {report.heldout_status} | "
        f"Promoted: {report.promoted_policy_version} (passed={report.promotion_passed}, lambda={report.selected_lambda})"
    )
    for mname, info in report.heldout_method_summary.items():
        print(
            f"  {mname:32s}  cond={_fmt_opt_pct(info['selected_recovery_rate']):>7s}  "
            f"e2e={_fmt_opt_pct(info['end_to_end_resolution_rate']):>7s}  "
            f"false_rec={_fmt_opt_pct(info['false_recovery_rate']):>7s}  "
            f"cost={_fmt_opt_usd(info['mean_extra_cost_usd'])}"
        )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
