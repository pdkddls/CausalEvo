from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from causalevo.attribution.policy_evolver import EvolutionResult, PolicyEvolver
from causalevo.attribution.ranker import (
    DEFAULT_HEURISTIC_POLICY,
    CandidateRanker,
    EpsilonExplorationSelector,
    LastStepRanker,
    LinearPolicyRanker,
    LLMJudgeRanker,
    RandomRanker,
)
from causalevo.core.schemas import BudgetLimits, PolicySnapshot
from causalevo.evaluation.baselines import FailedTaskSpec, RecoveryBaselineSuite
from causalevo.evaluation.budget import BudgetLedger
from causalevo.evaluation.metrics import (
    PairedComparisonReport,
    RecoveryCurvePoint,
    TaskRecoveryOutcome,
    compute_recovery_curve,
    paired_comparison,
)
from causalevo.evaluation.task_suite import (
    BenchmarkTask,
    get_default_benchmark_tasks,
    make_simulated_llm_judge,
    make_simulated_policy_factories,
    materialize_task_repo,
)
from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.controller import DeterministicController
from causalevo.runtime.llm_policy import (
    OpenAICompatibleChatClient,
    OpenAIRolePolicy,
    make_openai_llm_judge,
)
from causalevo.runtime.role_runner import RolePolicy
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


@dataclass
class ParetoPoint:
    cost_lambda: float
    policy_version: str
    dev_selected_recovery_rate: float
    dev_mean_extra_cost_usd: float
    dev_outcomes: dict[str, bool]


@dataclass
class BenchmarkReport:
    mode: Literal["simulated", "live"]
    experiment_id: str
    train_repos: list[str]
    dev_repos: list[str]
    heldout_repos: list[str]
    baseline_failed_counts: dict[str, int]
    dev_pareto_frontier: list[ParetoPoint]
    selected_lambda: float
    promoted_policy_version: str
    promotion_passed: bool
    promotion_reason: str
    heldout_method_summary: dict[str, dict[str, Any]]
    heldout_recovery_curves: dict[str, list[dict[str, Any]]]
    paired_comparisons: list[dict[str, Any]]
    policy_weights_summary: dict[str, Any] = field(default_factory=dict)


class CrossRepoBenchmarkRunner:
    """Reproducible 3-stage scientific benchmark pipeline (W5):

    Stage 1 (`train_repos`):   Run B1 -> collect offline Control+Treatment counterfactual records
                               with exact Top-K marginal inclusion probabilities (`EpsilonExplorationSelector`).
    Stage 2 (`dev_repos`):     Sweep `cost_lambda` on disjoint `dev_repos` to build Recovery-Cost Pareto
                               frontier, choose optimal lambda, and enforce `PolicyEvolver.promote_with_gate()`.
    Stage 3 (`heldout_repos`): Single FROZEN evaluation comparing R0, R1, R2, R3, R4, R5_recovery_budget,
                               and R5_control_calibrated_lift on identical failed trajectories & hard budget B.
    """

    def __init__(
        self,
        *,
        output_dir: str | Path,
        mode: Literal["simulated", "live"] = "simulated",
        llm_client: OpenAICompatibleChatClient | None = None,
        tasks: list[BenchmarkTask] | None = None,
        experiment_id: str = "causalevo_w5_bench",
        max_extra_cost_usd: float = 0.05,
        max_extra_tokens: int = 25_000,
        top_k: int = 1,
        seed: int = 42,
    ) -> None:
        if mode == "live" and llm_client is None:
            raise ValueError("mode='live' requires an OpenAICompatibleChatClient")
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.llm_client = llm_client
        self.tasks = tasks or get_default_benchmark_tasks()
        self.experiment_id = experiment_id
        self.max_extra_cost_usd = max_extra_cost_usd
        self.max_extra_tokens = max_extra_tokens
        self.top_k = top_k
        self.seed = seed

        self.store = SQLiteStore(self.output_dir / "causalevo_bench.db")
        self.artifacts = ContentAddressedArtifactStore(self.output_dir / "artifacts")
        self.checkpoints = CheckpointManager(
            self.store, self.artifacts, self.output_dir / "branches"
        )
        self.budget = BudgetLedger(
            self.store,
            limits=BudgetLimits(max_tokens=500_000, max_cost_usd=20.0, max_steps=100),
        )
        self.evolver = PolicyEvolver(self.store, min_train_records=4)

    def _policy_factories(
        self, task: BenchmarkTask
    ) -> tuple[Callable[[], RolePolicy], Callable[[], RolePolicy], Callable[[], RolePolicy]]:
        if self.mode == "live":
            assert self.llm_client is not None
            client = self.llm_client
            return (
                lambda: OpenAIRolePolicy(client, role="explorer"),
                lambda: OpenAIRolePolicy(client, role="patcher"),
                lambda: OpenAIRolePolicy(client, role="verifier"),
            )
        return make_simulated_policy_factories(task)

    def _judge_fn(self) -> Callable[[str, list[str]], Any]:
        if self.mode == "live":
            assert self.llm_client is not None
            return make_openai_llm_judge(self.llm_client)
        return make_simulated_llm_judge()

    def _run_initial_split(
        self, split_tasks: list[BenchmarkTask]
    ) -> list[tuple[BenchmarkTask, FailedTaskSpec, DeterministicController, Callable[[Path], bool]]]:
        failed_items: list[
            tuple[BenchmarkTask, FailedTaskSpec, DeterministicController, Callable[[Path], bool]]
        ] = []
        for task in split_tasks:
            repo_dir, hidden_eval = materialize_task_repo(task, self.output_dir)
            proxy = RoleMCPProxy(repo_dir=repo_dir, store=self.store, artifacts=self.artifacts)
            controller = DeterministicController(
                store=self.store,
                artifacts=self.artifacts,
                checkpoints=self.checkpoints,
                budget=self.budget,
                mcp_proxy=proxy,
                repo_dir=repo_dir,
                max_patch_attempts=1,
            )
            exp_f, pat_f, ver_f = self._policy_factories(task)
            db_split = {"train": "train", "dev": "val", "heldout": "test"}[task.split]
            res = controller.run_task(
                task_id=task.task_id,
                repo=task.repo,
                issue_prompt=task.issue_prompt,
                explorer_policy=exp_f(),
                patcher_policy=pat_f(),
                verifier_policy=ver_f(),
                split=db_split,
                hidden_eval_fn=hidden_eval,
            )
            if not res.run_record.resolved:
                ckpts = self.store.list_checkpoints(res.run_record.run_id)
                spec = FailedTaskSpec(
                    task_id=task.task_id,
                    repo=task.repo,
                    failed_run_id=res.run_record.run_id,
                    branch_id="main",
                    issue_prompt=task.issue_prompt,
                    first_checkpoint_id=ckpts[0].checkpoint_id,
                )
                failed_items.append((task, spec, controller, hidden_eval))
        return failed_items

    def _eval_ranker_on_items(
        self,
        items: list[tuple[BenchmarkTask, FailedTaskSpec, DeterministicController, Callable[[Path], bool]]],
        ranker: CandidateRanker,
    ) -> list[TaskRecoveryOutcome]:
        outcomes: list[TaskRecoveryOutcome] = []
        for task, spec, controller, hidden_eval in items:
            suite = RecoveryBaselineSuite(store=self.store, controller=controller)
            exp_f, pat_f, ver_f = self._policy_factories(task)
            out = suite.recover_under_budget(
                spec=spec,
                ranker=ranker,
                explorer_factory=exp_f,
                patcher_factory=pat_f,
                verifier_factory=ver_f,
                hidden_eval_fn=hidden_eval,
                top_k=self.top_k,
                max_extra_cost_usd=self.max_extra_cost_usd,
                max_extra_tokens=self.max_extra_tokens,
                experiment_id=self.experiment_id,
            )
            outcomes.append(out)
        return outcomes

    def run(
        self,
        *,
        lambda_grid: list[float] | None = None,
        l2_alpha: float = 0.25,
        collect_top_k: int = 5,
    ) -> BenchmarkReport:
        train_tasks = [t for t in self.tasks if t.split == "train"]
        dev_tasks = [t for t in self.tasks if t.split == "dev"]
        heldout_tasks = [t for t in self.tasks if t.split == "heldout"]

        train_repos = {t.repo for t in train_tasks}
        dev_repos = {t.repo for t in dev_tasks}
        heldout_repos = {t.repo for t in heldout_tasks}
        if (train_repos & dev_repos) or (train_repos & heldout_repos) or (dev_repos & heldout_repos):
            raise ValueError("Benchmark splits must have strictly disjoint repository sets!")

        base_policy = self.evolver.ensure_baseline_policy_registered()
        r4_heuristic = LinearPolicyRanker(base_policy)

        # --- STAGE 1: Train split initial runs + offline Control/Treatment counterfactual collection ---
        train_failed = self._run_initial_split(train_tasks)
        for idx, (task, spec, controller, hidden_eval) in enumerate(train_failed):
            suite = RecoveryBaselineSuite(store=self.store, controller=controller)
            exp_f, pat_f, ver_f = self._policy_factories(task)
            suite.collect_counterfactual_data(
                spec=spec,
                ranker=r4_heuristic,
                explorer_factory=exp_f,
                patcher_factory=pat_f,
                verifier_factory=ver_f,
                hidden_eval_fn=hidden_eval,
                selector=EpsilonExplorationSelector(epsilon=1.0, seed=self.seed + idx),
                top_k=collect_top_k,
                n_control=1,
                n_treatment=1,
                split="train",
                experiment_id=self.experiment_id,
                pair_seed=self.seed + idx,
            )

        # --- STAGE 2: Dev split lambda Pareto sweep & strict promotion gate ---
        dev_failed = self._run_initial_split(dev_tasks)
        dev_incumbent_outcomes = self._eval_ranker_on_items(dev_failed, r4_heuristic)
        dev_inc_map = {o.task_id: o.selected_recovered for o in dev_incumbent_outcomes}

        lambdas = lambda_grid if lambda_grid is not None else [0.0, 2.0, 10.0]
        pareto_points: list[ParetoPoint] = []
        cand_by_version: dict[str, PolicySnapshot] = {}

        for lam in lambdas:
            ver = f"evolved_rec_lam{str(lam).replace('.', '_')}"
            cand = self.evolver.fit_candidate_policy(
                policy_version=ver,
                train_repos=train_repos,
                held_out_repos=dev_repos | heldout_repos,
                experiment_id=self.experiment_id,
                objective_mode="recovery_budget",
                l2_alpha=l2_alpha,
                cost_lambda=lam,
            )
            cand_by_version[ver] = cand
            dev_outs = self._eval_ranker_on_items(dev_failed, LinearPolicyRanker(cand))
            dev_rate = (
                sum(1 for o in dev_outs if o.selected_recovered) / float(len(dev_outs))
                if dev_outs
                else 0.0
            )
            dev_cost = (
                sum(o.extra_cost_usd for o in dev_outs) / float(len(dev_outs))
                if dev_outs
                else 0.0
            )
            pareto_points.append(
                ParetoPoint(
                    cost_lambda=lam,
                    policy_version=ver,
                    dev_selected_recovery_rate=dev_rate,
                    dev_mean_extra_cost_usd=round(dev_cost, 8),
                    dev_outcomes={o.task_id: o.selected_recovered for o in dev_outs},
                )
            )

        # Pick best dev Pareto point: highest dev recovery rate, tie-break lowest mean cost!
        best_pt = max(
            pareto_points,
            key=lambda p: (p.dev_selected_recovery_rate, -p.dev_mean_extra_cost_usd, -p.cost_lambda),
        )
        best_cand = cand_by_version[best_pt.policy_version]
        evo_res: EvolutionResult = self.evolver.promote_with_gate(
            best_cand,
            live_incumbent_outcomes=dev_inc_map,
            live_candidate_outcomes=best_pt.dev_outcomes,
            max_allowed_regression=0.0,
        )
        active_policy = self.store.get_active_policy() or base_policy

        # Also fit control_calibrated_lift ablation policy on exact same train split (NOT promoted)
        lift_ablation_pol = self.evolver.fit_candidate_policy(
            policy_version=f"ablation_lift_lam{str(best_pt.cost_lambda).replace('.', '_')}",
            train_repos=train_repos,
            held_out_repos=dev_repos | heldout_repos,
            experiment_id=self.experiment_id,
            objective_mode="control_calibrated_lift",
            l2_alpha=l2_alpha,
            cost_lambda=best_pt.cost_lambda,
        )

        # --- STAGE 3: SINGLE FROZEN EVALUATION ON UNSEEN HELD-OUT REPOS ---
        heldout_failed = self._run_initial_split(heldout_tasks)
        outcomes_by_method: dict[str, list[TaskRecoveryOutcome]] = {}

        # R0 Global Retry
        r0_outs: list[TaskRecoveryOutcome] = []
        for task, spec, controller, hidden_eval in heldout_failed:
            suite = RecoveryBaselineSuite(store=self.store, controller=controller)
            exp_f, pat_f, ver_f = self._policy_factories(task)
            r0_outs.append(
                suite.run_r0_global_retry(
                    spec=spec,
                    explorer_factory=exp_f,
                    patcher_factory=pat_f,
                    verifier_factory=ver_f,
                    hidden_eval_fn=hidden_eval,
                    n_retries=1,
                    max_extra_cost_usd=self.max_extra_cost_usd,
                    max_extra_tokens=self.max_extra_tokens,
                )
            )
        outcomes_by_method["R0_global_retry"] = r0_outs

        # R1..R5 rankers
        rankers: list[CandidateRanker] = [
            LastStepRanker(),
            RandomRanker(seed=self.seed),
            LLMJudgeRanker(self._judge_fn(), budget=self.budget),
            r4_heuristic,
            LinearPolicyRanker(active_policy, name="R5_evolved_recovery_budget"),
            LinearPolicyRanker(lift_ablation_pol, name="R5_ablation_control_lift"),
        ]
        for rk in rankers:
            outcomes_by_method[rk.name] = self._eval_ranker_on_items(heldout_failed, rk)

        # Build unified Recovery@B curves & paired statistical comparisons
        all_costs = [
            o.extra_cost_usd for outs in outcomes_by_method.values() for o in outs
        ]
        max_c = max(all_costs) if all_costs else self.max_extra_cost_usd
        budget_grid = sorted(
            {
                0.0,
                round(max_c * 0.25, 6),
                round(max_c * 0.50, 6),
                round(max_c * 0.75, 6),
                round(max_c, 6),
                self.max_extra_cost_usd,
            }
        )

        method_summary: dict[str, dict[str, Any]] = {}
        curves_json: dict[str, list[dict[str, Any]]] = {}
        for mname, outs in outcomes_by_method.items():
            n = max(1, len(outs))
            sel_rate = sum(1 for o in outs if o.selected_recovered) / float(n)
            ora_rate = sum(1 for o in outs if o.oracle_recovered) / float(n)
            mean_usd = sum(o.extra_cost_usd for o in outs) / float(n)
            mean_tok = sum(o.extra_tokens for o in outs) / float(n)
            method_summary[mname] = {
                "n_failed_tasks": len(outs),
                "selected_recovery_rate": round(sel_rate, 4),
                "oracle_recovery_rate": round(ora_rate, 4),
                "mean_extra_cost_usd": round(mean_usd, 8),
                "mean_extra_tokens": round(mean_tok, 1),
                "per_task_selected": {o.task_id: o.selected_recovered for o in outs},
            }
            pts: list[RecoveryCurvePoint] = compute_recovery_curve(outs, budget_grid)
            curves_json[mname] = [asdict(p) for p in pts]

        r5_map = {o.task_id: o.selected_recovered for o in outcomes_by_method["R5_evolved_recovery_budget"]}
        comparisons: list[dict[str, Any]] = []
        for baseline_name in [
            "R0_global_retry",
            "R1_last_step",
            "R2_random",
            "R3_llm_judge",
            "R4_dependency_graph_heuristic",
            "R5_ablation_control_lift",
        ]:
            b_map = {o.task_id: o.selected_recovered for o in outcomes_by_method[baseline_name]}
            rep: PairedComparisonReport = paired_comparison(
                "R5_evolved_recovery_budget", r5_map, baseline_name, b_map, seed=self.seed
            )
            comparisons.append(asdict(rep))

        report = BenchmarkReport(
            mode=self.mode,
            experiment_id=self.experiment_id,
            train_repos=sorted(train_repos),
            dev_repos=sorted(dev_repos),
            heldout_repos=sorted(heldout_repos),
            baseline_failed_counts={
                "train": len(train_failed),
                "dev": len(dev_failed),
                "heldout": len(heldout_failed),
            },
            dev_pareto_frontier=pareto_points,
            selected_lambda=best_pt.cost_lambda,
            promoted_policy_version=active_policy.policy_version,
            promotion_passed=evo_res.promoted,
            promotion_reason=evo_res.reason,
            heldout_method_summary=method_summary,
            heldout_recovery_curves=curves_json,
            paired_comparisons=comparisons,
            policy_weights_summary=dict(active_policy.metrics.get("treatment_weights", {})),
        )
        self._write_reports(report)
        return report

    def _write_reports(self, report: BenchmarkReport) -> None:
        json_path = self.output_dir / "benchmark_report.json"
        json_path.write_text(
            json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8"
        )

        lines = [
            f"# CausalEvo W5 Cross-Repo Benchmark Report (`{report.experiment_id}`)",
            "",
            f"- **Mode**: `{report.mode}`",
            f"- **Train Repos**: `{report.train_repos}` (failed tasks: {report.baseline_failed_counts['train']})",
            f"- **Dev Repos**: `{report.dev_repos}` (failed tasks: {report.baseline_failed_counts['dev']})",
            f"- **Held-Out Repos (Unseen)**: `{report.heldout_repos}` (failed tasks: {report.baseline_failed_counts['heldout']})",
            f"- **Promoted Policy**: `{report.promoted_policy_version}` (`promoted={report.promotion_passed}`, `lambda={report.selected_lambda}`)",
            f"- **Gate Reason**: `{report.promotion_reason}`",
            "",
            "## Held-Out Recovery Results (Fixed Extra Budget)",
            "",
            "| Method | Selected Recovery | Oracle Recovery | Mean Extra Cost (USD) | Mean Extra Tokens |",
            "|---|---:|---:|---:|---:|",
        ]
        for mname, info in report.heldout_method_summary.items():
            lines.append(
                f"| `{mname}` | {info['selected_recovery_rate']:.2%} | {info['oracle_recovery_rate']:.2%} "
                f"| ${info['mean_extra_cost_usd']:.6f} | {info['mean_extra_tokens']:.1f} |"
            )

        lines.extend(
            [
                "",
                "## Paired Comparisons (`R5_evolved_recovery_budget` vs Baselines)",
                "",
                "| Baseline | n | R5 Wins | Base Wins | Delta | Exact McNemar p | Bootstrap 95% CI |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for cmp in report.paired_comparisons:
            lines.append(
                f"| `{cmp['method_b']}` | {cmp['n_paired']} | {cmp['a_wins']} | {cmp['b_wins']} "
                f"| {cmp['effect_delta']:+.2%} | {cmp['mcnemar_exact_p']:.4f} "
                f"| [{cmp['bootstrap_ci95_low']:+.2%}, {cmp['bootstrap_ci95_high']:+.2%}] |"
            )

        (self.output_dir / "benchmark_summary.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
