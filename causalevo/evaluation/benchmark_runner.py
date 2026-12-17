from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from causalevo.attribution.policy_evolver import EvolutionResult, PolicyEvolver
from causalevo.attribution.ranker import (
    CandidateRanker,
    EpsilonExplorationSelector,
    LastEffectiveWriteRanker,
    LastPatcherRanker,
    LastStepRanker,
    LinearPolicyRanker,
    LLMJudgeRanker,
    RandomRanker,
)
from causalevo.core.schemas import BudgetLimits, PolicySnapshot
from causalevo.evaluation.baselines import FailedTaskSpec, RecoveryBaselineSuite
from causalevo.evaluation.budget import BudgetExceededError, BudgetLedger
from causalevo.evaluation.metrics import (
    PairedComparisonReport,
    RecoveryCurvePoint,
    TaskRecoveryOutcome,
    compute_end_to_end_resolution,
    compute_false_recovery_rate,
    compute_recovery_curve,
    paired_comparison,
)
from causalevo.evaluation.swebench_suite import MaterializedTask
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


class GlobalBudgetStopError(BudgetExceededError):
    """Raised when cumulative benchmark spend hits the configured `--max-total-cost-usd` stop-loss."""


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
    selected_lambda: float | None
    promoted_policy_version: str
    promotion_passed: bool
    promotion_reason: str
    heldout_method_summary: dict[str, dict[str, Any]]
    heldout_recovery_curves: dict[str, list[dict[str, Any]]]
    paired_comparisons: list[dict[str, Any]]
    policy_weights_summary: dict[str, Any] = field(default_factory=dict)
    baseline_total_counts: dict[str, int] = field(default_factory=dict)
    baseline_resolved_counts: dict[str, int] = field(default_factory=dict)
    evolution_status: str = "completed"
    heldout_status: str = "completed"
    total_benchmark_cost_usd: float = 0.0
    policy_diagnostics: dict[str, Any] = field(default_factory=dict)


def _fmt_opt_pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.2%}"


def _fmt_opt_usd(val: float | None) -> str:
    return "N/A" if val is None else f"${val:.6f}"


def _fmt_opt_num(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.1f}"


class CrossRepoBenchmarkRunner:
    """Reproducible 3-stage scientific benchmark pipeline (W5 + W5.5 Hardening):

    Stage 1 (`train_repos`):   Run B1 -> collect offline Control+Treatment counterfactual records
                               with exact Top-K marginal inclusion probabilities (`EpsilonExplorationSelector`).
    Stage 2 (`dev_repos`):     Sweep `cost_lambda` on disjoint `dev_repos` to build Recovery-Cost Pareto
                               frontier, choose optimal lambda, and enforce `PolicyEvolver.promote_with_gate()`.
    Stage 3 (`heldout_repos`): Single FROZEN evaluation comparing R0, R1, R1b (`LastEffectiveWrite`),
                               R1c (`LastPatcher`), R2, R3, R4, R5_recovery_budget, R5_control_lift,
                               and R5_no_ips on identical failed trajectories & hard budget B.

    W5.5 Safeguards:
    - Enforces optional global USD stop-loss (`max_total_cost_usd`) across all runs and forks.
    - Gracefully handles high-pass-rate live models (zero failures on train, dev, or heldout)
      reporting N/A instead of fabricating 0.0% recovery rates or promoting without dev evidence.
    - Reports Dual Metrics (Conditional Recovery@B + End-to-End Resolution) & False Recovery Rate.
    """

    def __init__(
        self,
        *,
        output_dir: str | Path,
        mode: Literal["simulated", "live"] = "simulated",
        llm_client: OpenAICompatibleChatClient | None = None,
        tasks: list[Any] | None = None,
        task_materializer: Callable[[Any, Path], MaterializedTask] | None = None,
        experiment_id: str = "causalevo_w5_bench",
        max_extra_cost_usd: float = 0.05,
        max_extra_tokens: int = 25_000,
        max_total_cost_usd: float | None = None,
        max_turns_per_role: int = 8,
        max_patch_attempts: int = 1,
        top_k: int = 1,
        seed: int = 42,
    ) -> None:
        if mode == "live" and llm_client is None:
            raise ValueError("mode='live' requires an OpenAICompatibleChatClient")
        if max_total_cost_usd is not None and max_total_cost_usd <= 0.0:
            raise ValueError(f"max_total_cost_usd must be > 0, got {max_total_cost_usd!r}")
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.llm_client = llm_client
        self.tasks = tasks if tasks is not None else get_default_benchmark_tasks()
        self.task_materializer = task_materializer
        self.experiment_id = experiment_id
        self.max_extra_cost_usd = max_extra_cost_usd
        self.max_extra_tokens = max_extra_tokens
        self.max_total_cost_usd = max_total_cost_usd
        self.max_turns_per_role = max_turns_per_role
        self.max_patch_attempts = max_patch_attempts
        self.top_k = top_k
        self.seed = seed
        self._reuse_existing_b1 = False

        self.store = SQLiteStore(self.output_dir / "causalevo_bench.db")
        self.artifacts = ContentAddressedArtifactStore(self.output_dir / "artifacts")
        self.checkpoints = CheckpointManager(
            self.store, self.artifacts, self.output_dir / "branches"
        )
        per_run_cap = (
            min(20.0, max_total_cost_usd) if max_total_cost_usd is not None else 20.0
        )
        self.budget = BudgetLedger(
            self.store,
            limits=BudgetLimits(max_tokens=500_000, max_cost_usd=per_run_cap, max_steps=100),
        )
        self.evolver = PolicyEvolver(self.store, min_train_records=4)

    def _check_global_cost_cap(self, context: str) -> None:
        if self.max_total_cost_usd is None:
            return
        spent = self.store.total_spent_usd()
        if spent >= self.max_total_cost_usd:
            raise GlobalBudgetStopError(
                f"Global live cost stop-loss triggered before {context}: "
                f"spent=${spent:.6f} >= cap=${self.max_total_cost_usd:.6f}"
            )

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

    def _materialize_task(self, task: Any, *, reuse_existing: bool = False) -> MaterializedTask:
        if self.task_materializer is not None:
            try:
                return self.task_materializer(task, self.output_dir, reuse_existing=reuse_existing)  # type: ignore[call-arg]
            except TypeError:
                return self.task_materializer(task, self.output_dir)
        repo_dir, hidden_eval = materialize_task_repo(task, self.output_dir)
        return MaterializedTask(repo_dir=repo_dir, hidden_eval_fn=hidden_eval)

    def _run_initial_split(
        self, split_tasks: list[Any]
    ) -> list[tuple[Any, FailedTaskSpec, DeterministicController, Callable[[Path], bool]]]:
        failed_items: list[
            tuple[Any, FailedTaskSpec, DeterministicController, Callable[[Path], bool]]
        ] = []
        reuse_existing_b1 = self._reuse_existing_b1
        existing_main_by_key: dict[tuple[str, str, str], Any] = {}
        if reuse_existing_b1:
            for r in self.store.list_runs():
                if r.branch_id == "main":
                    existing_main_by_key[(r.split, r.repo, r.task_id)] = r

        for task in split_tasks:
            db_split = {"train": "train", "dev": "val", "heldout": "test"}[task.split]
            existing_run = existing_main_by_key.get((db_split, task.repo, task.task_id))
            if reuse_existing_b1 and existing_run is not None:
                if self.mode == "live":
                    print(
                        f"[B1 REUSE {task.split:7s}] {task.task_id:28s} status={existing_run.status:16s} "
                        f"resolved={existing_run.resolved}",
                        flush=True,
                    )
                if existing_run.resolved:
                    continue
                ckpts = self.store.list_checkpoints(existing_run.run_id)
                if not ckpts:
                    continue
                mat = self._materialize_task(task, reuse_existing=True)
                proxy = RoleMCPProxy(
                    repo_dir=mat.repo_dir,
                    store=self.store,
                    artifacts=self.artifacts,
                    python_executable=mat.python_executable,
                    pythonpath_sub=mat.pythonpath_sub,
                )
                controller = DeterministicController(
                    store=self.store,
                    artifacts=self.artifacts,
                    checkpoints=self.checkpoints,
                    budget=self.budget,
                    mcp_proxy=proxy,
                    repo_dir=mat.repo_dir,
                    max_patch_attempts=self.max_patch_attempts,
                    max_turns_per_role=self.max_turns_per_role,
                )
                spec = FailedTaskSpec(
                    task_id=task.task_id,
                    repo=task.repo,
                    failed_run_id=existing_run.run_id,
                    branch_id="main",
                    issue_prompt=task.issue_prompt,
                    first_checkpoint_id=ckpts[0].checkpoint_id,
                )
                failed_items.append((task, spec, controller, mat.hidden_eval_fn))
                continue

            self._check_global_cost_cap(f"B1[{task.split}:{task.task_id}]")
            mat = self._materialize_task(task, reuse_existing=False)
            proxy = RoleMCPProxy(
                repo_dir=mat.repo_dir,
                store=self.store,
                artifacts=self.artifacts,
                python_executable=mat.python_executable,
                pythonpath_sub=mat.pythonpath_sub,
            )
            controller = DeterministicController(
                store=self.store,
                artifacts=self.artifacts,
                checkpoints=self.checkpoints,
                budget=self.budget,
                mcp_proxy=proxy,
                repo_dir=mat.repo_dir,
                max_patch_attempts=self.max_patch_attempts,
                max_turns_per_role=self.max_turns_per_role,
            )
            exp_f, pat_f, ver_f = self._policy_factories(task)
            res = controller.run_task(
                task_id=task.task_id,
                repo=task.repo,
                issue_prompt=task.issue_prompt,
                explorer_policy=exp_f(),
                patcher_policy=pat_f(),
                verifier_policy=ver_f(),
                split=db_split,
                hidden_eval_fn=mat.hidden_eval_fn,
            )
            if self.mode == "live":
                print(
                    f"[B1 {task.split:7s}] {task.task_id:28s} status={res.run_record.status:16s} "
                    f"hidden={res.hidden_eval_passed} tokens={res.budget_summary.total_tokens} "
                    f"usd=${res.budget_summary.model_cost_usd:.5f} cum_usd=${self.store.total_spent_usd():.5f}",
                    flush=True,
                )
            if not res.run_record.resolved:
                ckpts = self.store.list_checkpoints(res.run_record.run_id)
                if not ckpts:
                    continue
                spec = FailedTaskSpec(
                    task_id=task.task_id,
                    repo=task.repo,
                    failed_run_id=res.run_record.run_id,
                    branch_id="main",
                    issue_prompt=task.issue_prompt,
                    first_checkpoint_id=ckpts[0].checkpoint_id,
                )
                failed_items.append((task, spec, controller, mat.hidden_eval_fn))
        return failed_items

    def _eval_ranker_on_items(
        self,
        items: list[tuple[BenchmarkTask, FailedTaskSpec, DeterministicController, Callable[[Path], bool]]],
        ranker: CandidateRanker,
    ) -> list[TaskRecoveryOutcome]:
        outcomes: list[TaskRecoveryOutcome] = []
        for task, spec, controller, hidden_eval in items:
            self._check_global_cost_cap(f"eval[{ranker.name}:{task.task_id}]")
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
            if self.mode == "live":
                print(
                    f"[EVAL {ranker.name:28s}] {task.task_id:24s} sel={out.selected_recovered} "
                    f"ora={out.oracle_recovered} term={out.termination_reason} "
                    f"usd=${out.extra_cost_usd:.5f} cum_usd=${self.store.total_spent_usd():.5f}",
                    flush=True,
                )
        return outcomes

    def run(
        self,
        *,
        lambda_grid: list[float] | None = None,
        l2_alpha: float = 0.25,
        collect_top_k: int = 5,
        b1_only: bool = False,
        reuse_existing_b1: bool = False,
        reuse_existing_train_collection: bool = False,
    ) -> BenchmarkReport:
        lambdas = [0.0, 2.0, 10.0] if lambda_grid is None else list(lambda_grid)
        if not lambdas:
            raise ValueError("lambda_grid must be non-empty")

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

        self._reuse_existing_b1 = reuse_existing_b1
        # --- STAGE 1: Train split initial runs + offline Control/Treatment counterfactual collection ---
        train_failed = self._run_initial_split(train_tasks)
        existing_train_task_ids: set[str] = set()
        if reuse_existing_train_collection:
            for rec in self.evolver.load_isolated_training_records(
                train_repos=train_repos,
                held_out_repos=dev_repos | heldout_repos,
                experiment_id=self.experiment_id,
            ):
                existing_train_task_ids.add(rec.task_id)
        if not b1_only:
            for idx, (task, spec, controller, hidden_eval) in enumerate(train_failed):
                if reuse_existing_train_collection and task.task_id in existing_train_task_ids:
                    if self.mode == "live":
                        print(f"[COLLECT REUSE] {task.task_id:28s} reusing persisted train records", flush=True)
                    continue
                self._check_global_cost_cap(f"collect_counterfactual[{task.task_id}]")
                suite = RecoveryBaselineSuite(store=self.store, controller=controller)
                exp_f, pat_f, ver_f = self._policy_factories(task)
                recs = suite.collect_counterfactual_data(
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
                if self.mode == "live":
                    n_pos = sum(1 for r in recs if r.recovery_record.label == "PositiveEffect")
                    n_rec = sum(1 for r in recs if (r.recovery_record.treatment_pass_rate or 0.0) > 0.0)
                    print(
                        f"[COLLECT train] {task.task_id:28s} candidates={len(recs)} "
                        f"trt_recovered={n_rec} pos_effect={n_pos} cum_usd=${self.store.total_spent_usd():.5f}",
                        flush=True,
                    )

        # --- STAGE 2: Dev split lambda Pareto sweep & strict promotion gate ---
        dev_failed = self._run_initial_split(dev_tasks)
        valid_train_recs = self.evolver.load_isolated_training_records(
            train_repos=train_repos,
            held_out_repos=dev_repos | heldout_repos,
            experiment_id=self.experiment_id,
        )

        pareto_points: list[ParetoPoint] = []
        selected_lambda: float | None = None
        promotion_passed = False
        promotion_reason = ""
        evolution_status = "completed"
        active_policy: PolicySnapshot = base_policy
        lift_ablation_pol: PolicySnapshot | None = None
        no_ips_ablation_pol: PolicySnapshot | None = None

        if b1_only:
            evolution_status = "skipped_b1_only"
            promotion_reason = "skipped: --b1-only calibration pass"
        elif len(valid_train_recs) < self.evolver.min_train_records:
            evolution_status = "skipped_insufficient_train_data"
            promotion_reason = (
                f"skipped: only {len(valid_train_recs)} valid train counterfactual records "
                f"(require >= {self.evolver.min_train_records}; train_failed={len(train_failed)})"
            )
        elif not dev_failed:
            evolution_status = "skipped_zero_dev_failures"
            promotion_reason = (
                "skipped: zero dev failures (no validation evidence for lambda selection or promotion gate)"
            )
        else:
            dev_incumbent_outcomes = self._eval_ranker_on_items(dev_failed, r4_heuristic)
            dev_inc_map = {o.task_id: o.selected_recovered for o in dev_incumbent_outcomes}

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
                dev_rate = sum(1 for o in dev_outs if o.selected_recovered) / float(len(dev_outs))
                dev_cost = sum(o.extra_cost_usd for o in dev_outs) / float(len(dev_outs))
                pareto_points.append(
                    ParetoPoint(
                        cost_lambda=lam,
                        policy_version=ver,
                        dev_selected_recovery_rate=dev_rate,
                        dev_mean_extra_cost_usd=round(dev_cost, 8),
                        dev_outcomes={o.task_id: o.selected_recovered for o in dev_outs},
                    )
                )

            # Pick best dev Pareto point: highest dev recovery rate, tie-break lowest mean cost
            best_pt = max(
                pareto_points,
                key=lambda p: (
                    p.dev_selected_recovery_rate,
                    -p.dev_mean_extra_cost_usd,
                    -p.cost_lambda,
                ),
            )
            selected_lambda = best_pt.cost_lambda
            best_cand = cand_by_version[best_pt.policy_version]
            evo_res: EvolutionResult = self.evolver.promote_with_gate(
                best_cand,
                live_incumbent_outcomes=dev_inc_map,
                live_candidate_outcomes=best_pt.dev_outcomes,
                max_allowed_regression=0.0,
            )
            promotion_passed = evo_res.promoted
            promotion_reason = evo_res.reason
            active_policy = self.store.get_active_policy() or base_policy

            # Fit controlled ablations on exact same train split & selected lambda (NOT promoted)
            lam_tag = str(selected_lambda).replace(".", "_")
            lift_ablation_pol = self.evolver.fit_candidate_policy(
                policy_version=f"ablation_lift_lam{lam_tag}",
                train_repos=train_repos,
                held_out_repos=dev_repos | heldout_repos,
                experiment_id=self.experiment_id,
                objective_mode="control_calibrated_lift",
                l2_alpha=l2_alpha,
                cost_lambda=selected_lambda,
            )
            no_ips_ablation_pol = self.evolver.fit_candidate_policy(
                policy_version=f"ablation_no_ips_lam{lam_tag}",
                train_repos=train_repos,
                held_out_repos=dev_repos | heldout_repos,
                experiment_id=self.experiment_id,
                objective_mode="recovery_budget",
                l2_alpha=l2_alpha,
                cost_lambda=selected_lambda,
                use_ips=False,
            )

        # --- STAGE 3: SINGLE FROZEN EVALUATION ON UNSEEN HELD-OUT REPOS ---
        heldout_failed = self._run_initial_split(heldout_tasks)
        heldout_total = len(heldout_tasks)
        heldout_b1_resolved = heldout_total - len(heldout_failed)

        method_summary: dict[str, dict[str, Any]] = {}
        curves_json: dict[str, list[dict[str, Any]]] = {}
        comparisons: list[dict[str, Any]] = []

        if b1_only or not heldout_failed:
            heldout_status = "skipped_b1_only" if b1_only else "skipped_no_failures"
            method_names = [
                "R0_global_retry",
                "R1_last_step",
                "R1b_last_effective_write",
                "R1c_last_patcher",
                "R2_random",
                "R3_llm_judge",
                "R4_dependency_graph_heuristic",
                "R5_evolved_recovery_budget",
            ]
            if lift_ablation_pol is not None:
                method_names.append("R5_ablation_control_lift")
            if no_ips_ablation_pol is not None:
                method_names.append("R5_ablation_no_ips")
            b1_rate = round(heldout_b1_resolved / float(heldout_total), 4) if heldout_total > 0 else None
            for mname in method_names:
                method_summary[mname] = {
                    "n_total_tasks": heldout_total,
                    "n_b1_resolved": heldout_b1_resolved,
                    "n_failed_tasks": len(heldout_failed),
                    "selected_recovery_rate": None,
                    "oracle_recovery_rate": None,
                    "end_to_end_resolution_rate": b1_rate,
                    "n_public_selected": 0,
                    "n_false_recoveries": 0,
                    "false_recovery_rate": None,
                    "mean_extra_cost_usd": None,
                    "mean_extra_tokens": None,
                    "per_task_selected": {},
                    "status": heldout_status,
                }
        else:
            heldout_status = "completed"
            outcomes_by_method: dict[str, list[TaskRecoveryOutcome]] = {}

            # R0 Global Retry
            r0_outs: list[TaskRecoveryOutcome] = []
            for task, spec, controller, hidden_eval in heldout_failed:
                self._check_global_cost_cap(f"eval[R0_global_retry:{task.task_id}]")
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

            # R1, R1b, R1c, R2, R3, R4, R5 + controlled ablations
            rankers: list[CandidateRanker] = [
                LastStepRanker(),
                LastEffectiveWriteRanker(),
                LastPatcherRanker(),
                RandomRanker(seed=self.seed),
                LLMJudgeRanker(self._judge_fn(), budget=self.budget),
                r4_heuristic,
                LinearPolicyRanker(active_policy, name="R5_evolved_recovery_budget"),
            ]
            if lift_ablation_pol is not None:
                rankers.append(
                    LinearPolicyRanker(lift_ablation_pol, name="R5_ablation_control_lift")
                )
            if no_ips_ablation_pol is not None:
                rankers.append(
                    LinearPolicyRanker(no_ips_ablation_pol, name="R5_ablation_no_ips")
                )
            for rk in rankers:
                outcomes_by_method[rk.name] = self._eval_ranker_on_items(heldout_failed, rk)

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

            for mname, outs in outcomes_by_method.items():
                n = len(outs)
                sel_rate = sum(1 for o in outs if o.selected_recovered) / float(n)
                ora_rate = sum(1 for o in outs if o.oracle_recovered) / float(n)
                mean_usd = sum(o.extra_cost_usd for o in outs) / float(n)
                mean_tok = sum(o.extra_tokens for o in outs) / float(n)
                e2e = compute_end_to_end_resolution(
                    total_tasks=heldout_total,
                    b1_resolved=heldout_b1_resolved,
                    recovery_outcomes=outs,
                )
                fr = compute_false_recovery_rate(outs)
                method_summary[mname] = {
                    "n_total_tasks": heldout_total,
                    "n_b1_resolved": heldout_b1_resolved,
                    "n_failed_tasks": n,
                    "selected_recovery_rate": round(sel_rate, 4),
                    "oracle_recovery_rate": round(ora_rate, 4),
                    "end_to_end_resolution_rate": e2e.end_to_end_resolution_rate,
                    "n_public_selected": fr.n_public_selected,
                    "n_false_recoveries": fr.n_false_recoveries,
                    "false_recovery_rate": fr.false_recovery_rate,
                    "mean_extra_cost_usd": round(mean_usd, 8),
                    "mean_extra_tokens": round(mean_tok, 1),
                    "per_task_selected": {o.task_id: o.selected_recovered for o in outs},
                    "status": "completed",
                }
                pts: list[RecoveryCurvePoint] = compute_recovery_curve(outs, budget_grid)
                curves_json[mname] = [asdict(p) for p in pts]

            r5_map = {
                o.task_id: o.selected_recovered
                for o in outcomes_by_method["R5_evolved_recovery_budget"]
            }
            for baseline_name in [
                "R0_global_retry",
                "R1_last_step",
                "R1b_last_effective_write",
                "R1c_last_patcher",
                "R2_random",
                "R3_llm_judge",
                "R4_dependency_graph_heuristic",
                "R5_ablation_control_lift",
                "R5_ablation_no_ips",
            ]:
                if baseline_name not in outcomes_by_method:
                    continue
                b_map = {o.task_id: o.selected_recovered for o in outcomes_by_method[baseline_name]}
                rep: PairedComparisonReport = paired_comparison(
                    "R5_evolved_recovery_budget", r5_map, baseline_name, b_map, seed=self.seed
                )
                comparisons.append(asdict(rep))

        policy_diagnostics = {
            k: active_policy.metrics.get(k)
            for k in (
                "n_train_records",
                "n_train_tasks",
                "n_train_repos",
                "use_ips",
                "effective_sample_size",
                "ess_before_clip",
                "ips_clip_fraction",
                "propensity_min",
                "control_effective_sample_size",
                "treatment_logloss",
                "cost_rmse_usd",
            )
            if k in active_policy.metrics
        }

        report = BenchmarkReport(
            mode=self.mode,
            experiment_id=self.experiment_id,
            train_repos=sorted(train_repos),
            dev_repos=sorted(dev_repos),
            heldout_repos=sorted(heldout_repos),
            baseline_total_counts={
                "train": len(train_tasks),
                "dev": len(dev_tasks),
                "heldout": len(heldout_tasks),
            },
            baseline_resolved_counts={
                "train": len(train_tasks) - len(train_failed),
                "dev": len(dev_tasks) - len(dev_failed),
                "heldout": heldout_b1_resolved,
            },
            baseline_failed_counts={
                "train": len(train_failed),
                "dev": len(dev_failed),
                "heldout": len(heldout_failed),
            },
            dev_pareto_frontier=pareto_points,
            selected_lambda=selected_lambda,
            promoted_policy_version=active_policy.policy_version,
            promotion_passed=promotion_passed,
            promotion_reason=promotion_reason,
            evolution_status=evolution_status,
            heldout_status=heldout_status,
            total_benchmark_cost_usd=round(self.store.total_spent_usd(), 8),
            heldout_method_summary=method_summary,
            heldout_recovery_curves=curves_json,
            paired_comparisons=comparisons,
            policy_weights_summary=dict(active_policy.metrics.get("treatment_weights", {})),
            policy_diagnostics=policy_diagnostics,
        )
        self._write_reports(report)
        return report

    def _write_reports(self, report: BenchmarkReport) -> None:
        json_path = self.output_dir / "benchmark_report.json"
        json_path.write_text(
            json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8"
        )

        lines = [
            f"# CausalEvo Cross-Repo Benchmark Report (`{report.experiment_id}`)",
            "",
            f"- **Mode**: `{report.mode}`",
            f"- **Train Repos**: `{report.train_repos}` (failed/total: {report.baseline_failed_counts['train']}/{report.baseline_total_counts['train']})",
            f"- **Dev Repos**: `{report.dev_repos}` (failed/total: {report.baseline_failed_counts['dev']}/{report.baseline_total_counts['dev']})",
            f"- **Held-Out Repos (Unseen)**: `{report.heldout_repos}` (failed/total: {report.baseline_failed_counts['heldout']}/{report.baseline_total_counts['heldout']})",
            f"- **Evolution Status**: `{report.evolution_status}` | **Held-Out Status**: `{report.heldout_status}`",
            f"- **Promoted Policy**: `{report.promoted_policy_version}` (`promoted={report.promotion_passed}`, `lambda={report.selected_lambda}`)",
            f"- **Gate Reason**: `{report.promotion_reason}`",
            f"- **Total Benchmark Spend**: `${report.total_benchmark_cost_usd:.6f}`",
            "",
            "## Held-Out Recovery Results (Fixed Extra Budget)",
            "",
            "| Method | Cond. Recovery | Oracle Recovery | End-to-End Solve | False Recovery | Mean Extra Cost (USD) | Mean Extra Tokens |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for mname, info in report.heldout_method_summary.items():
            lines.append(
                f"| `{mname}` | {_fmt_opt_pct(info['selected_recovery_rate'])} "
                f"| {_fmt_opt_pct(info['oracle_recovery_rate'])} "
                f"| {_fmt_opt_pct(info['end_to_end_resolution_rate'])} "
                f"| {_fmt_opt_pct(info['false_recovery_rate'])} "
                f"| {_fmt_opt_usd(info['mean_extra_cost_usd'])} "
                f"| {_fmt_opt_num(info['mean_extra_tokens'])} |"
            )

        if report.paired_comparisons:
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
