from __future__ import annotations

import itertools
import subprocess
import sys
from pathlib import Path

import pytest

from causalevo.attribution.dependency_graph import (
    DependencyEdge,
    ExecutionDependencyGraph,
    GraphNode,
    build_execution_dependency_graph,
)
from causalevo.attribution.interventions import (
    CounterfactualRecoveryRunner,
    InterventionPromptWrapper,
)
from causalevo.attribution.ranker import (
    DEFAULT_HEURISTIC_POLICY,
    EpsilonExplorationSelector,
    JudgeCallOutput,
    LinearPolicyRanker,
    LLMJudgeRanker,
    epsilon_inclusion_probabilities,
)
from causalevo.core.schemas import (
    BudgetLimits,
    ContextMetrics,
    EvidenceRef,
    FindingPacket,
    PolicySnapshot,
    RecoveryRecord,
    StepEvent,
    ToolAccessEdge,
    VerifyVerdict,
)
from causalevo.evaluation.baselines import FailedTaskSpec, RecoveryBaselineSuite
from causalevo.evaluation.budget import BudgetLedger
from causalevo.evaluation.fault_injection import FaultInjectionHarness
from causalevo.evaluation.metrics import (
    RecoveryAttempt,
    TaskRecoveryOutcome,
    _linear_quantile,
    compute_ranking_metrics,
    compute_recovery_curve,
    exact_mcnemar_two_sided,
    paired_comparison,
)
from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.context_manager import CompiledContext
from causalevo.runtime.controller import DeterministicController
from causalevo.runtime.role_runner import RoleStepDecision
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


def _make_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    (repo / "README.md").write_text("demo\n", encoding="utf-8")
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "math_mod.py").write_text(
        "def cube(x: int) -> int:\n    return x * x\n", encoding="utf-8"
    )
    (repo / "tests" / "test_math_mod.py").write_text(
        "from src.math_mod import cube\n\ndef test_cube():\n    assert cube(3) == 27\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


def _hidden_pytest(r: Path) -> bool:
    return (
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q"], cwd=str(r), capture_output=True
        ).returncode
        == 0
    )


class _ExplorerSimple:
    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        if local_turn == 0:
            return RoleStepDecision(
                thought="outline",
                tool_name="get_symbol_outline",
                tool_args={"path": "src/math_mod.py"},
                input_tokens=120,
                output_tokens=20,
                model_name="deepseek/deepseek-chat",
            )
        return RoleStepDecision(
            thought="done",
            done=True,
            finding=FindingPacket(
                suspected_files=["src/math_mod.py"],
                root_cause_hypothesis="wrong cube",
                evidence=[EvidenceRef(path="src/math_mod.py", start_line=2, end_line=2, symbol="cube")],
                confidence=0.9,
            ),
            input_tokens=120,
            output_tokens=25,
            model_name="deepseek/deepseek-chat",
        )


class _PatcherGood:
    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        if local_turn == 0:
            return RoleStepDecision(
                thought="fix cube",
                tool_name="apply_file_edit",
                tool_args={"path": "src/math_mod.py", "old_text": "return x * x", "new_text": "return x * x * x"},
                input_tokens=150,
                output_tokens=30,
                model_name="deepseek/deepseek-chat",
            )
        return RoleStepDecision(
            thought="done", done=True, input_tokens=80, output_tokens=15, model_name="deepseek/deepseek-chat"
        )


class _PatcherDegradesUnderIntervention:
    """Control passes, but intervention causes a regression -> must label NegativeEffect!"""

    def __init__(self) -> None:
        self._edited = False

    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        last_user = compiled.messages[-1]["content"] if compiled.messages else ""
        if "[ORACLE-FREE INTERVENTION:" in last_user:
            self._edited = True
            return RoleStepDecision(
                thought="bad regression under intervention",
                tool_name="apply_file_edit",
                tool_args={"path": "src/math_mod.py", "old_text": "return x * x", "new_text": "return x + 1"},
                input_tokens=150,
                output_tokens=30,
                model_name="deepseek/deepseek-chat",
            )
        if not self._edited:
            self._edited = True
            return RoleStepDecision(
                thought="good edit",
                tool_name="apply_file_edit",
                tool_args={"path": "src/math_mod.py", "old_text": "return x * x", "new_text": "return x * x * x"},
                input_tokens=150,
                output_tokens=30,
                model_name="deepseek/deepseek-chat",
            )
        return RoleStepDecision(
            thought="done", done=True, input_tokens=80, output_tokens=15, model_name="deepseek/deepseek-chat"
        )


class _PatcherMultiFileFail:
    """Edits README.md AND src/math_mod.py wrongly, also tries a failed write."""

    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        last_user = compiled.messages[-1]["content"] if compiled.messages else ""
        if "[ORACLE-FREE INTERVENTION: minimal_invariant_patch]" in last_user:
            return RoleStepDecision(
                thought="fix cube properly",
                tool_name="apply_file_edit",
                tool_args={"path": "src/math_mod.py", "old_text": "return x * x", "new_text": "return x * x * x"},
                input_tokens=160,
                output_tokens=30,
                model_name="deepseek/deepseek-chat",
            )
        if local_turn == 0:
            return RoleStepDecision(
                thought="touch readme",
                tool_name="apply_file_edit",
                tool_args={"path": "README.md", "old_text": "demo", "new_text": "demo2"},
                input_tokens=120,
                output_tokens=20,
                model_name="deepseek/deepseek-chat",
            )
        if local_turn == 1:
            return RoleStepDecision(
                thought="wrong math edit",
                tool_name="apply_file_edit",
                tool_args={"path": "src/math_mod.py", "old_text": "return x * x", "new_text": "return x * 2"},
                input_tokens=140,
                output_tokens=25,
                model_name="deepseek/deepseek-chat",
            )
        return RoleStepDecision(
            thought="done", done=True, input_tokens=80, output_tokens=15, model_name="deepseek/deepseek-chat"
        )


class _VerifierStd:
    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        if local_turn == 0:
            return RoleStepDecision(
                thought="pytest",
                tool_name="run_pytest",
                tool_args={"target": "tests/test_math_mod.py", "extra_args": "-q"},
                input_tokens=140,
                output_tokens=25,
                model_name="deepseek/deepseek-chat",
            )
        ok = "returncode=0" in compiled.messages[-1]["content"]
        return RoleStepDecision(
            thought="verdict",
            done=True,
            verdict=VerifyVerdict(
                decision="pass" if ok else "stop",
                tests_passed=ok,
                failure_diagnosis="" if ok else "test failed",
                symptom_tags=[] if ok else ["TEST_FAILURE"],
            ),
            input_tokens=110,
            output_tokens=25,
            model_name="deepseek/deepseek-chat",
        )


class _VerifierFalseNegative:
    """Runs pytest (rc=0 PASS!) yet wrongly issues decision='stop'."""

    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        if local_turn == 0:
            return RoleStepDecision(
                thought="pytest",
                tool_name="run_pytest",
                tool_args={"target": "tests/test_math_mod.py", "extra_args": "-q"},
                input_tokens=140,
                output_tokens=25,
                model_name="deepseek/deepseek-chat",
            )
        return RoleStepDecision(
            thought="wrongly stopping despite rc=0",
            done=True,
            verdict=VerifyVerdict(
                decision="stop",
                tests_passed=False,
                failure_diagnosis="false alarm",
                symptom_tags=[],
            ),
            input_tokens=110,
            output_tokens=25,
            model_name="deepseek/deepseek-chat",
        )


def test_codex_chunk_a_reverse_reachability_max_product_counterexample() -> None:
    """Codex Chunk A P0-01 exact 4-node DAG counterexample."""
    ids = ["X", "A", "B", "F"]
    nodes = {
        sid: GraphNode(step_id=sid, step_idx=i, role="patcher", checkpoint_id=f"cp_{sid}", action_type="tool")
        for i, sid in enumerate(ids)
    }
    edges = [
        DependencyEdge("X", "A", "artifact_ref", "explicit_artifact", 1.0),
        DependencyEdge("A", "F", "role_seq", "temporal_adj", 0.2),
        DependencyEdge("A", "B", "handoff", "handoff_ref", 0.95),
        DependencyEdge("B", "F", "handoff", "handoff_ref", 0.95),
    ]
    g = ExecutionDependencyGraph(
        run_id="t", branch_id="main", nodes=nodes, ordered_step_ids=ids, edges=edges, terminal_anchors=["F"]
    )
    dist, best_ev = g.reverse_reachability()
    assert dist == {"F": 0, "A": 1, "B": 1, "X": 2}
    assert best_ev["A"] == pytest.approx(0.9025)
    assert best_ev["X"] == pytest.approx(0.9025)

    # Edge insertion order must NOT change best_ev!
    g_rev = ExecutionDependencyGraph(
        run_id="t", branch_id="main", nodes=nodes, ordered_step_ids=ids, edges=list(reversed(edges)), terminal_anchors=["F"]
    )
    _, best_ev_rev = g_rev.reverse_reachability()
    assert best_ev_rev["X"] == pytest.approx(0.9025)


def test_codex_chunk_a_write_to_test_calibration_passing_anchors_and_false_negative(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_repo(repo)
    store = SQLiteStore(tmp_path / "db.sqlite")
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    ckpts = CheckpointManager(store, arts, tmp_path / "branches")
    budget = BudgetLedger(store, limits=BudgetLimits(max_tokens=100_000, max_cost_usd=2.0))
    proxy = RoleMCPProxy(repo_dir=repo, store=store, artifacts=arts)
    controller = DeterministicController(
        store=store, artifacts=arts, checkpoints=ckpts, budget=budget, mcp_proxy=proxy,
        repo_dir=repo, max_patch_attempts=1,
    )

    # 1. Passing run MUST have empty terminal_anchors (P0-04)
    good = controller.run_task(
        task_id="pass_1", repo="demo/math", issue_prompt="Fix cube",
        explorer_policy=_ExplorerSimple(), patcher_policy=_PatcherGood(), verifier_policy=_VerifierStd(),
        hidden_eval_fn=_hidden_pytest,
    )
    assert good.run_record.resolved is True
    g_good = build_execution_dependency_graph(store, good.run_record.run_id)
    assert g_good.terminal_anchors == []

    # Reset repo for failing multi-file edit run
    subprocess.run(["git", "checkout", "--", "."], cwd=repo, check=True)
    fail = controller.run_task(
        task_id="fail_multi", repo="demo/math", issue_prompt="Fix cube",
        explorer_policy=_ExplorerSimple(), patcher_policy=_PatcherMultiFileFail(), verifier_policy=_VerifierStd(),
        hidden_eval_fn=_hidden_pytest,
    )
    assert fail.run_record.resolved is False
    g_fail = build_execution_dependency_graph(store, fail.run_record.run_id)

    # P0-02: README.md edit gets `file_overlap` (0.50), NOT explicit_artifact (1.00)!
    # Referenced `src/math_mod.py` edit gets `read_after_write` (0.85), NEVER 1.00!
    w2t_edges = [e for e in g_fail.edges if e.edge_kind.startswith("write_to_test")]
    by_detail = {e.detail: e for e in w2t_edges}
    assert by_detail["README.md"].evidence_level == "file_overlap"
    assert by_detail["README.md"].weight == 0.50
    assert by_detail["src/math_mod.py"].evidence_level == "read_after_write"
    assert by_detail["src/math_mod.py"].weight == 0.85
    assert all(e.weight < 1.0 for e in w2t_edges)

    # P1-10: Verifier false-negative decision (stop despite rc=0) IS anchored & intervenable!
    subprocess.run(["git", "checkout", "--", "."], cwd=repo, check=True)
    fn_run = controller.run_task(
        task_id="ver_fn", repo="demo/math", issue_prompt="Fix cube",
        explorer_policy=_ExplorerSimple(), patcher_policy=_PatcherGood(),
        verifier_policy=_VerifierFalseNegative(),
        hidden_eval_fn=None,  # without hidden eval, verdict=stop marks resolved=False
    )
    g_fn = build_execution_dependency_graph(store, fn_run.run_record.run_id)
    assert len(g_fn.terminal_anchors) == 1
    anchor_node = g_fn.nodes[g_fn.terminal_anchors[0]]
    assert anchor_node.action_type == "verifier_finish"
    assert "FALSE_NEGATIVE_VERDICT" in anchor_node.symptom_tags
    fn_feats = g_fn.extract_features()
    assert fn_feats[anchor_node.step_id]["inv_dist_to_failure"] == 1.0


def test_codex_chunk_b_exact_epsilon_inclusion_probabilities_and_bruteforce() -> None:
    """Codex Chunk B P0-01 exact enumeration and DP verification."""
    # Exact 3-candidate, k=2, eps=0.3 table from Codex
    actual = epsilon_inclusion_probabilities(n=3, k=2, epsilon=0.3)
    assert actual == pytest.approx([0.970, 0.795, 0.235])

    # Verify against brute-force enumeration of ALL ordered k-sequences for n=5, k=3, eps=0.35
    n_bf, k_bf, eps_bf = 5, 3, 0.35
    bf_probs = [0.0] * n_bf
    for seq in itertools.permutations(range(n_bf), k_bf):
        rem = list(range(n_bf))
        seq_p = 1.0
        for pick in seq:
            m = len(rem)
            head = rem[0]
            p = (1.0 - eps_bf) + eps_bf / m if pick == head else eps_bf / m
            seq_p *= p
            rem.remove(pick)
        for pick in seq:
            bf_probs[pick] += seq_p
    assert epsilon_inclusion_probabilities(n_bf, k_bf, eps_bf) == pytest.approx(bf_probs)

    # Invariants across ranges
    for n in [1, 2, 5, 20]:
        for eps in [0.0, 0.25, 1.0]:
            for k in range(n + 1):
                p = epsilon_inclusion_probabilities(n, k, eps)
                assert sum(p) == pytest.approx(float(k))
                assert all(-1e-12 <= x <= 1.0 + 1e-12 for x in p)

    assert epsilon_inclusion_probabilities(10, 3, 1.0) == pytest.approx([0.3] * 10)
    assert epsilon_inclusion_probabilities(5, 2, 0.0) == pytest.approx([1.0, 1.0, 0.0, 0.0, 0.0])
    assert epsilon_inclusion_probabilities(5, 5, 0.25) == pytest.approx([1.0] * 5)

    # Tiny propensity must NOT round to 0.0!
    p_tiny = epsilon_inclusion_probabilities(10_000, 1, 0.001)
    assert p_tiny[-1] > 0.0
    assert p_tiny[-1] == pytest.approx(1e-7)

    # LinearPolicyRanker validation & snapshot immutability
    with pytest.raises(ValueError):
        LinearPolicyRanker(PolicySnapshot(policy_version="bad", feature_names=["a", "b"], weights=[1.0]))
    snap = DEFAULT_HEURISTIC_POLICY.model_copy(deep=True)
    ranker = LinearPolicyRanker(snap)
    snap.weights[0] = 999.0  # External mutation must NOT affect already-built ranker!
    assert ranker.policy.weights[0] == DEFAULT_HEURISTIC_POLICY.weights[0]
    with pytest.raises(KeyError):
        ranker._score({"inv_dist_to_failure": 1.0})


def test_codex_chunk_b_isolation_negative_effect_arm_order_and_wrapper_metrics(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_repo(repo)
    store = SQLiteStore(tmp_path / "db.sqlite")
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    ckpts = CheckpointManager(store, arts, tmp_path / "branches")
    budget = BudgetLedger(store, limits=BudgetLimits(max_tokens=100_000, max_cost_usd=2.0))
    proxy = RoleMCPProxy(repo_dir=repo, store=store, artifacts=arts)
    controller = DeterministicController(
        store=store, artifacts=arts, checkpoints=ckpts, budget=budget, mcp_proxy=proxy,
        repo_dir=repo, max_patch_attempts=1,
    )

    failed = controller.run_task(
        task_id="t_iso", repo="demo/math", issue_prompt="Fix cube",
        explorer_policy=_ExplorerSimple(), patcher_policy=_PatcherMultiFileFail(),
        verifier_policy=_VerifierStd(), hidden_eval_fn=_hidden_pytest,
    )
    assert failed.run_record.resolved is False
    all_ckpts = store.list_checkpoints(failed.run_record.run_id)
    spec = FailedTaskSpec(
        task_id="t_iso",
        repo="demo/math",
        failed_run_id=failed.run_record.run_id,
        branch_id="main",
        issue_prompt="Fix cube",
        first_checkpoint_id=all_ckpts[0].checkpoint_id,
    )
    suite = RecoveryBaselineSuite(store=store, controller=controller)

    # 1. Online recovery MUST NOT pollute W4 training view (P0-02 / P0-04)
    online_out = suite.recover_under_budget(
        spec=spec,
        ranker=LinearPolicyRanker(),
        explorer_factory=_ExplorerSimple,
        patcher_factory=_PatcherMultiFileFail,
        verifier_factory=_VerifierStd,
        hidden_eval_fn=_hidden_pytest,
        top_k=2,
        persist_eval_records=True,  # Even if persisted as online_eval/test, MUST NEVER appear in training view!
    )
    assert online_out.selected_recovered is True
    assert store.list_training_recovery_records() == []

    # 2. Dedicated offline training data collection writes strictly tagged records with exact pi_i
    collected = suite.collect_counterfactual_data(
        spec=spec,
        ranker=LinearPolicyRanker(),
        explorer_factory=_ExplorerSimple,
        patcher_factory=_PatcherMultiFileFail,
        verifier_factory=_VerifierStd,
        hidden_eval_fn=_hidden_pytest,
        top_k=2,
        n_control=1,
        n_treatment=1,
        split="train",
        experiment_id="exp_w35",
    )
    train_recs = store.list_training_recovery_records(experiment_id="exp_w35")
    assert len(train_recs) == len(collected) == 2
    assert all(r.split == "train" and r.purpose == "offline_collection" for r in train_recs)
    assert all(r.hidden_eval_present is True and len(r.raw_control_outcomes) == 1 for r in train_recs)

    # 3. NegativeEffect (Control passes 1.0, Treatment degrades to 0.0) & missing hidden_eval_fn -> Suspected
    graph = build_execution_dependency_graph(store, failed.run_record.run_id)
    ranked = LinearPolicyRanker().rank(graph)
    pat_edit_cand = next(c for c in ranked if c.role == "patcher" and c.step_idx == 3)
    runner = CounterfactualRecoveryRunner(store=store, controller=controller)

    ev_neg = runner.evaluate_candidate(
        graph=graph, candidate=pat_edit_cand, candidate_set=[c.step_id for c in ranked],
        policy_version="heuristic_v0",
        explorer_factory=_ExplorerSimple,
        patcher_factory=_PatcherDegradesUnderIntervention,
        verifier_factory=_VerifierStd,
        n_control=1, n_treatment=1,
        hidden_eval_fn=_hidden_pytest,
        persist_record=False,
    )
    assert ev_neg.recovery_record.control_pass_rate == 1.0
    assert ev_neg.recovery_record.treatment_pass_rate == 0.0
    assert ev_neg.recovery_record.estimated_lift == -1.0
    assert ev_neg.recovery_record.label == "NegativeEffect"

    ev_no_hidden = runner.evaluate_candidate(
        graph=graph, candidate=pat_edit_cand, candidate_set=[c.step_id for c in ranked],
        policy_version="heuristic_v0",
        explorer_factory=_ExplorerSimple,
        patcher_factory=_PatcherGood,
        verifier_factory=_VerifierStd,
        n_control=1, n_treatment=1,
        hidden_eval_fn=None,
        persist_record=False,
    )
    assert ev_no_hidden.recovery_record.hidden_eval_present is False
    assert ev_no_hidden.recovery_record.label == "Suspected"
    assert ev_no_hidden.recovery_record.treatment_pass_rate is None

    # 4. Arm-order swap invariance test (Codex P0-05)
    ev_cf = runner.evaluate_candidate(
        graph=graph, candidate=pat_edit_cand, candidate_set=[c.step_id for c in ranked],
        policy_version="heuristic_v0",
        explorer_factory=_ExplorerSimple,
        patcher_factory=_PatcherMultiFileFail,
        verifier_factory=_VerifierStd,
        n_control=1, n_treatment=1,
        hidden_eval_fn=_hidden_pytest,
        persist_record=False,
        randomize_arm_order=False,
    )
    # Find a seed that triggers treatment_first
    ev_tf = None
    for s in range(50):
        cand_ev = runner.evaluate_candidate(
            graph=graph, candidate=pat_edit_cand, candidate_set=[c.step_id for c in ranked],
            policy_version="heuristic_v0",
            explorer_factory=_ExplorerSimple,
            patcher_factory=_PatcherMultiFileFail,
            verifier_factory=_VerifierStd,
            n_control=1, n_treatment=1,
            hidden_eval_fn=_hidden_pytest,
            persist_record=False,
            randomize_arm_order=True,
            pair_seed=s,
        )
        if cand_ev.arm_order == "treatment_first":
            ev_tf = cand_ev
            break
    assert ev_tf is not None
    assert ev_cf.recovery_record.control_pass_rate == ev_tf.recovery_record.control_pass_rate
    assert ev_cf.recovery_record.treatment_pass_rate == ev_tf.recovery_record.treatment_pass_rate
    assert ev_cf.recovery_record.label == ev_tf.recovery_record.label

    # 5. InterventionPromptWrapper synchronizes CompiledContext.metrics (P1-13)
    captured_ctx: list[CompiledContext] = []

    class _CapturePolicy:
        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            captured_ctx.append(compiled)
            return RoleStepDecision(thought="ok", done=True)

    wrap = InterventionPromptWrapper(_CapturePolicy(), role="patcher")
    base_ctx = CompiledContext(
        role="patcher",
        messages=[{"role": "system", "content": "sys"}],
        metrics=ContextMetrics(role="patcher", raw_chars=3, compiled_chars=3, compression_ratio=1.0),
    )
    wrap.decide(base_ctx, 0)
    assert len(captured_ctx[0].messages) == 2
    assert captured_ctx[0].metrics.compiled_chars > base_ctx.metrics.compiled_chars
    assert captured_ctx[0].metrics.raw_chars > base_ctx.metrics.raw_chars


def test_codex_chunk_c_hard_budgets_fi_guards_and_exact_metrics(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_repo(repo)
    store = SQLiteStore(tmp_path / "db.sqlite")
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    ckpts = CheckpointManager(store, arts, tmp_path / "branches")
    budget = BudgetLedger(store, limits=BudgetLimits(max_tokens=100_000, max_cost_usd=2.0))
    proxy = RoleMCPProxy(repo_dir=repo, store=store, artifacts=arts)
    controller = DeterministicController(
        store=store, artifacts=arts, checkpoints=ckpts, budget=budget, mcp_proxy=proxy,
        repo_dir=repo, max_patch_attempts=1,
    )

    failed = controller.run_task(
        task_id="t_bud", repo="demo/math", issue_prompt="Fix cube",
        explorer_policy=_ExplorerSimple(), patcher_policy=_PatcherMultiFileFail(),
        verifier_policy=_VerifierStd(), hidden_eval_fn=_hidden_pytest,
    )
    all_ckpts = store.list_checkpoints(failed.run_record.run_id)
    spec = FailedTaskSpec(
        task_id="t_bud",
        repo="demo/math",
        failed_run_id=failed.run_record.run_id,
        branch_id="main",
        issue_prompt="Fix cube",
        first_checkpoint_id=all_ckpts[0].checkpoint_id,
    )
    suite = RecoveryBaselineSuite(store=store, controller=controller)

    # 1. B=0 makes ZERO paid calls for both R0 and paid LLMJudgeRanker (B01/B02/B03)
    judge_calls = 0

    def _counting_judge(trace: str, cands: list[str]) -> JudgeCallOutput:
        nonlocal judge_calls
        judge_calls += 1
        return JudgeCallOutput(
            ranked_step_ids=list(cands), input_tokens=500, output_tokens=50, model_name="deepseek/deepseek-chat"
        )

    r0_zero = suite.run_r0_global_retry(
        spec=spec,
        explorer_factory=_ExplorerSimple,
        patcher_factory=_PatcherGood,
        verifier_factory=_VerifierStd,
        hidden_eval_fn=_hidden_pytest,
        max_extra_cost_usd=0.0,
    )
    assert r0_zero.extra_tokens == 0 and r0_zero.selected_recovered is False

    r3_zero = suite.run_ranker_recovery(
        spec=spec,
        ranker=LLMJudgeRanker(_counting_judge, budget=budget),
        explorer_factory=_ExplorerSimple,
        patcher_factory=_PatcherGood,
        verifier_factory=_VerifierStd,
        hidden_eval_fn=_hidden_pytest,
        max_extra_cost_usd=0.0,
    )
    assert judge_calls == 0
    assert r3_zero.selected_recovered is False

    # 2. Token cap propagated into branch: USD plenty, tiny token cap=50 halts inside branch!
    r4_tok_cap = suite.run_ranker_recovery(
        spec=spec,
        ranker=LinearPolicyRanker(),
        explorer_factory=_ExplorerSimple,
        patcher_factory=_PatcherMultiFileFail,
        verifier_factory=_VerifierStd,
        hidden_eval_fn=_hidden_pytest,
        max_extra_cost_usd=10.0,
        max_extra_tokens=50,
    )
    assert r4_tok_cap.selected_recovered is False
    assert r4_tok_cap.termination_reason == "budget_exhausted"

    # 3. FaultInjectionHarness rejects failed origin run (F02)
    fi = FaultInjectionHarness(store=store, controller=controller)
    with pytest.raises(ValueError, match="verified passing"):
        fi.inject_single_point_fault(
            origin_run_id=failed.run_record.run_id,
            target_checkpoint_id=all_ckpts[0].checkpoint_id,
            fault_type="bad_origin",
            corrupted_decision=RoleStepDecision(thought="x", done=True),
            explorer_policy=_ExplorerSimple(),
            patcher_policy=_PatcherGood(),
            verifier_policy=_VerifierStd(),
            hidden_eval_fn=_hidden_pytest,
        )

    # 4. Exact Recovery@B curve from RecoveryAttempt history (M03)
    out_oracle_early = TaskRecoveryOutcome(
        task_id="t1",
        method="R4",
        selected_recovered=False,
        oracle_recovered=True,
        extra_cost_usd=0.8,
        extra_tokens=800,
        attempts=(
            RecoveryAttempt(0, "s1", cumulative_cost_usd=0.3, cumulative_tokens=300, public_passed=False, hidden_passed=True, selected=False),
            RecoveryAttempt(1, "s2", cumulative_cost_usd=0.8, cumulative_tokens=800, public_passed=True, hidden_passed=False, selected=True),
        ),
    )
    pts = compute_recovery_curve([out_oracle_early], budget_grid=[0.2, 0.4, 1.0])
    assert pts[0].oracle_recovery_rate == 0.0
    assert pts[1].oracle_recovery_rate == 1.0  # Attempt 0 passed hidden test at $0.3 <= $0.4!
    assert pts[1].selected_recovery_rate == 0.0

    with pytest.raises(ValueError, match="selected_recovered cannot be True"):
        TaskRecoveryOutcome("bad", "R4", selected_recovered=True, oracle_recovered=False, extra_cost_usd=0.1, extra_tokens=10)

    # 5. Structural pruned_out_rate vs Recall@K (M01)
    rm = compute_ranking_metrics([["a", "b", "c"], ["a", "b"]], ["c", "z"], k=2)
    assert rm.recall_at_k == 0.0
    assert rm.pruned_out_rate == 0.5  # Only "z" was structurally absent; "c" was ranked 3rd!

    # 6. McNemar large-sample stability & tiny exact p-value (M05)
    assert exact_mcnemar_two_sided(0, 0) == 1.0
    assert exact_mcnemar_two_sided(5, 0) == pytest.approx(0.0625)
    assert exact_mcnemar_two_sided(1000, 1000) == pytest.approx(1.0)
    assert exact_mcnemar_two_sided(22, 0) == pytest.approx(2.0 ** -21)

    # 7. Paired comparison strict checks & linear quantile (M06/M07)
    with pytest.raises(ValueError, match="Unpaired task sets"):
        paired_comparison("A", {"t1": True, "t2": False}, "B", {"t1": True})
    with pytest.raises(TypeError, match="strict bool"):
        paired_comparison("A", {"t1": "False"}, "B", {"t1": False})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        paired_comparison("A", {"t1": True}, "B", {"t1": False}, n_bootstrap=0)
    assert _linear_quantile([0.0, 1.0, 2.0, 3.0, 4.0], 0.025) == pytest.approx(0.1)
    assert _linear_quantile([0.0, 1.0, 2.0, 3.0, 4.0], 0.975) == pytest.approx(3.9)
