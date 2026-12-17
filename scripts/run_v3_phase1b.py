from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causalevo.core.schemas import BudgetLimits, RunRecord
from causalevo.evaluation.budget import BudgetLedger
from causalevo.evaluation.swebench_suite import (
    DEFAULT_SWEBENCH_ENVS,
    DEFAULT_SWEBENCH_MANIFEST,
    DEFAULT_SWEBENCH_MIRRORS,
    load_verified_swebench_tasks,
    materialize_swebench_task,
)
from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.controller import DeterministicController, _deterministic_git_patch
from causalevo.runtime.llm_policy import OpenAICompatibleChatClient, OpenAIRolePolicy, load_llm_config_from_env
from causalevo.runtime.role_runner import RoleRunner, ToolProxyProtocol
from causalevo.tracing.artifacts import ContentAddressedArtifactStore
from causalevo.v3.evidence import reconstruct_explorer_evidence_from_store
from causalevo.v3.primitives import (
    ConstrainedReadProxyWrapper,
    RepairSuffixOutcome,
    StructuredGuidancePolicyWrapper,
    execute_repair_ready_suffix,
)
from causalevo.v3.repro_builder import (
    CalibratedReproArtifact,
    ReproContract,
    TripartiteAuditResult,
    build_and_calibrate_repro,
    evaluate_repro_tripartite,
    execute_repro_script,
)
from causalevo.v3.skill_dsl import (
    Observation,
    RegisteredSkill,
    SkillDispatcher,
    SkillProgram,
    SkillRegistry,
    TaskSkillRuntimeState,
)
from scripts.run_v3_phase1a import _discover_p1_runs, _extract_bad_patch_from_run


def _run_zero_edit_suffix(
    *,
    task_id: str,
    repo: str,
    issue_prompt: str,
    base_repo_dir: Path,
    finding,
    plan,
    arm_name: str,
    controller: DeterministicController,
    client: OpenAICompatibleChatClient,
    hidden_eval_fn,
    budget_usd_cap: float = 0.020,
    budget_token_cap: int = 100_000,
    patcher_max_turns: int = 6,
    python_executable: str | None = None,
    pythonpath_sub: str = ".",
) -> RepairSuffixOutcome:
    actions_map = {a.op: a for a in plan.actions}
    constrain_act = actions_map.get("constrain_reads")
    edit_act = actions_map.get("request_edit")

    run_id = f"v3_p1b_z_{arm_name}_{task_id}_{uuid.uuid4().hex[:8]}"
    branch_id = f"p1b_z_{arm_name}_{uuid.uuid4().hex[:6]}"
    controller.budget.register_branch_limits(
        run_id,
        {
            "remaining_tokens": int(budget_token_cap),
            "remaining_cost_usd": float(budget_usd_cap),
            "remaining_wall_clock_seconds": 300.0,
            "remaining_steps": 25,
        },
    )
    run_rec = RunRecord(
        run_id=run_id,
        root_run_id=run_id,
        branch_id=branch_id,
        task_id=task_id,
        repo=repo,
        split="val",
        mode=f"v3_phase1b_z_{arm_name}",
        policy_version=plan.fired_skill_id or "v3_static_default",
        status="running",
    )
    controller.store.save_run(run_rec)

    diff_text = ""
    mod_files: list[str] = []
    hidden_ok = False
    err_str = ""

    with tempfile.TemporaryDirectory(prefix=f"causalevo_p1b_z_{arm_name}_") as tmp:
        work_dir = Path(tmp) / "repo"
        subprocess.run(
            ["git", "-c", "core.autocrlf=false", "clone", "-q", str(base_repo_dir), str(work_dir)],
            check=True,
        )
        subprocess.run(["git", "config", "core.autocrlf", "false"], cwd=str(work_dir), check=True)

        base_proxy: ToolProxyProtocol = RoleMCPProxy(
            repo_dir=work_dir,
            store=controller.store,
            artifacts=controller.artifacts,
            python_executable=python_executable,
            pythonpath_sub=pythonpath_sub,
        )
        effective_proxy: ToolProxyProtocol = base_proxy
        if constrain_act is not None:
            anchor_files = {a.get("path", "") for a in finding.code_anchors if a.get("path")}
            effective_proxy = ConstrainedReadProxyWrapper(
                base_proxy,
                max_reads=int(getattr(constrain_act, "max_reads", 1)),
                scope=str(getattr(constrain_act, "scope", "anchors")),
                anchor_files=anchor_files,
            )

        runner = RoleRunner(
            store=controller.store,
            artifacts=controller.artifacts,
            checkpoints=controller.checkpoints,
            budget=controller.budget,
            mcp_proxy=effective_proxy,
            context_compiler=controller.context_compiler,
            repo_dir=str(work_dir),
        )
        pat_pol = OpenAIRolePolicy(client, role="patcher")
        if edit_act is not None:
            pat_pol = StructuredGuidancePolicyWrapper(  # type: ignore[assignment]
                pat_pol,
                header="Typed Skill Activation: request_edit(minimal) + constrain_reads",
                body=(
                    "Explorer's verified code anchors are already included above. "
                    "Do NOT waste turns re-reading anchor files; apply a minimal localized `apply_file_edit` directly."
                ),
            )
        try:
            runner.run_role(
                run_id=run_id,
                root_run_id=run_id,
                branch_id=branch_id,
                role="patcher",
                issue_prompt=issue_prompt,
                policy=pat_pol,
                start_step_idx=0,
                attempt=1,
                max_patch_attempts=2,
                max_turns=patcher_max_turns,
                finding=finding,
                phase="intervention",
            )
            mod_files, diff_text = _deterministic_git_patch(work_dir)
            hidden_ok = bool(hidden_eval_fn(work_dir)) if diff_text.strip() else False
            run_rec.resolved = hidden_ok
            run_rec.status = "passed" if hidden_ok else "failed"
        except Exception as exc:
            err_str = repr(exc)
            mod_files, diff_text = _deterministic_git_patch(work_dir)
            hidden_ok = bool(hidden_eval_fn(work_dir)) if diff_text.strip() else False
            run_rec.resolved = hidden_ok
            run_rec.status = "passed" if hidden_ok else "budget_exhausted"
        finally:
            controller.store.save_run(run_rec)

    bsum = controller.budget.summary(run_id)
    return RepairSuffixOutcome(
        arm=arm_name,
        task_id=task_id,
        fired_skill_id=plan.fired_skill_id,
        actions_executed=[a.op for a in plan.actions],
        repair_origin="base",
        reexplored_turns=0,
        diff_nonempty=bool(diff_text.strip()),
        repro_passed=None,
        hidden_passed=hidden_ok,
        cost_usd=round(float(bsum.model_cost_usd), 6),
        tokens=int(bsum.total_tokens),
        modified_files=mod_files,
        error=err_str[:200],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CausalEvo v3 Phase 1B: Boundary-case delta + Paired Skill Flips.")
    parser.add_argument("--v1-db", type=Path, default=Path(r"D:\causalevo_data\live_swebench_v2\causalevo_bench.db"))
    parser.add_argument("--v2-db", type=Path, default=Path(r"D:\causalevo_data\live_swebench_v2_fused\causalevo_v2.db"))
    parser.add_argument("--phase1a-dir", type=Path, default=Path(r"D:\causalevo_data\v3_phase1a"))
    parser.add_argument("--output-dir", type=Path, default=Path(r"D:\causalevo_data\v3_phase1b"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--max-cost-usd", type=float, default=0.30)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_llm_config_from_env(env_path=args.env_file if args.env_file.exists() else None)
    client = OpenAICompatibleChatClient(cfg)

    store = SQLiteStore(args.output_dir / "phase1b.db")
    artifacts = ContentAddressedArtifactStore(args.output_dir / "artifacts")
    checkpoints = CheckpointManager(store, artifacts, args.output_dir / "branches")
    budget = BudgetLedger(store, limits=BudgetLimits(max_cost_usd=args.max_cost_usd, max_tokens=1_000_000))

    all_swe = {
        t.task_id: t
        for t in load_verified_swebench_tasks(
            manifest_path=DEFAULT_SWEBENCH_MANIFEST,
            mirror_root=DEFAULT_SWEBENCH_MIRRORS,
            env_root=DEFAULT_SWEBENCH_ENVS,
        )
    }
    p1_runs = {task_id: (tag, dbp, rid, repo) for tag, dbp, rid, task_id, repo in _discover_p1_runs([("v1", args.v1_db), ("v2", args.v2_db)])}

    print(f"[V3 PHASE 1B START] model={cfg.model_name} hard_cap_usd=${args.max_cost_usd:.4f}", flush=True)

    # --- PART 1: Skill Family 3 (boundary_case strategy on the 6 non-caught P1 tasks) ---
    boundary_targets = [
        "pylint-dev__pylint-7228",
        "pallets__flask-4045",
        "sphinx-doc__sphinx-10466",
        "sympy__sympy-22080",
        "pylint-dev__pylint-7114",
        "pylint-dev__pylint-6506",
    ]
    boundary_results: list[TripartiteAuditResult] = []
    newly_caught: dict[str, tuple[CalibratedReproArtifact, str]] = {}
    repro_spent = 0.0

    print("\n=== PART 1: Skill Family 3 (boundary_case vs issue_example on 6 non-caught P1 tasks) ===", flush=True)
    for tid in boundary_targets:
        if repro_spent + store.total_spent_usd() >= args.max_cost_usd:
            break
        if tid not in p1_runs or tid not in all_swe:
            continue
        _, dbp, rid, repo = p1_runs[tid]
        swe_task = all_swe[tid]
        mat = materialize_swebench_task(swe_task, args.phase1a_dir, reuse_existing=True)
        hist_store = SQLiteStore(dbp)
        finding, neighbors = reconstruct_explorer_evidence_from_store(hist_store, rid, mat.repo_dir)
        bad_patch = _extract_bad_patch_from_run(hist_store, dbp.parent, rid)
        repro = build_and_calibrate_repro(
            task_id=tid,
            issue_prompt=swe_task.issue_prompt,
            finding=finding,
            base_repo_dir=mat.repo_dir,
            llm_client=client,
            budget_ledger=budget,
            neighbor_tests=neighbors,
            strategy="boundary_case",
            python_executable=str(mat.python_executable) if mat.python_executable else None,
            pythonpath_sub=mat.pythonpath_sub,
            max_calibration_repairs=1,
        )
        if repro is None:
            continue
        repro_spent += repro.total_cost_usd
        tri = evaluate_repro_tripartite(
            repro=repro,
            repo=repo,
            base_repo_dir=mat.repo_dir,
            bad_patch_diff=bad_patch,
            gold_patch_diff=swe_task.gold_patch,
            python_executable=str(mat.python_executable) if mat.python_executable else None,
            pythonpath_sub=mat.pythonpath_sub,
        )
        boundary_results.append(tri)
        if tri.category == "VALIDATED_CATCH":
            newly_caught[tid] = (repro, bad_patch)
            (args.output_dir / f"repro_boundary_{tid}.py").write_text(repro.script_code, encoding="utf-8")
        print(
            f"  [BOUNDARY] {tid:24s} cat={tri.category:22s} base={tri.base_status:17s} "
            f"bad={tri.bad_patch_status:17s} gold={tri.gold_patch_status:10s} cal={tri.calibration_rounds} usd=${tri.cost_usd:.5f}",
            flush=True,
        )

    # --- PART 2A: Level-2 Cross-Role Skill Paired Interventions on Caught P1 Checkpoints ---
    l2_prog = SkillProgram.model_validate(
        {
            "version": 1,
            "trigger": "REPAIR_READY",
            "conditions": [
                {"field": "repro_status", "op": "eq", "value": "PATCH_FAIL"},
                {"field": "failure_signature_unchanged", "op": "eq", "value": True},
                {"field": "turns_left", "op": "ge", "value": 4},
            ],
            "actions": [
                {"op": "set_repair_origin", "origin": "base"},
                {"op": "handoff_to_explorer_with_evidence", "focus": "alternative_location", "max_turns": 2},
                {"op": "force_repro_diff_feedback_to_patcher", "mode": "trace_and_diff"},
            ],
        }
    )
    l2_reg = SkillRegistry(
        [RegisteredSkill(skill_id="L2_rollback_reexplore_unchanged", program=l2_prog, level=2, program_hash=l2_prog.program_hash())],
        registry_version="p1b-l2",
    )
    static_disp = SkillDispatcher(registry=None)
    l2_disp = SkillDispatcher(registry=l2_reg)

    # Assemble caught P1 tasks (Phase 1A catches + any newly caught by boundary_case, up to 3!)
    p1_caught_ids = ["sphinx-doc__sphinx-10435", "sympy__sympy-24066"]
    for nt in newly_caught:
        if nt not in p1_caught_ids and len(p1_caught_ids) < 3:
            p1_caught_ids.append(nt)

    paired_l2_outcomes: list[dict[str, object]] = []
    print(f"\n=== PART 2A: Level-2 Cross-Role Skill Paired Interventions ({len(p1_caught_ids)} caught P1 tasks) ===", flush=True)
    for tid in p1_caught_ids:
        total_so_far = repro_spent + store.total_spent_usd()
        if total_so_far >= args.max_cost_usd - 0.04:
            print(f"  [STOP-LOSS] approaching cap (${total_so_far:.4f} / ${args.max_cost_usd:.2f})", flush=True)
            break
        _, dbp, rid, repo = p1_runs[tid]
        swe_task = all_swe[tid]
        mat = materialize_swebench_task(swe_task, args.phase1a_dir, reuse_existing=True)
        hist_store = SQLiteStore(dbp)
        finding, _ = reconstruct_explorer_evidence_from_store(hist_store, rid, mat.repo_dir)

        if tid in newly_caught:
            repro, bad_patch = newly_caught[tid]
        else:
            bad_patch = _extract_bad_patch_from_run(hist_store, dbp.parent, rid)
            repro_code = (args.phase1a_dir / "repros" / f"{tid}.py").read_text(encoding="utf-8")
            base_out = execute_repro_script(
                repro_code,
                mat.repo_dir,
                allowed_failure_kinds=("ASSERTION", "EXPECTED_EXCEPTION"),
                python_executable=str(mat.python_executable) if mat.python_executable else None,
                pythonpath_sub=mat.pythonpath_sub,
            )
            repro = CalibratedReproArtifact(
                task_id=tid,
                script_code=repro_code,
                script_sha256="phase1a_frozen",
                contract=ReproContract(
                    issue_requirement=swe_task.issue_prompt[:200],
                    expected_behavior="Frozen Phase 1A validated repro script must exit 0",
                    allowed_failure_kinds=("ASSERTION", "EXPECTED_EXCEPTION"),
                ),
                is_valid_base=True,
                is_frozen=True,
                calibration_rounds=0,
                base_outcome_1=base_out,
                base_outcome_2=base_out,
                total_cost_usd=0.0,
                total_tokens=0,
            )

        # Evaluate Bad Patch repro outcome on clean temp clone
        with tempfile.TemporaryDirectory(prefix="causalevo_p1b_bad_") as tmp_b:
            bdir = Path(tmp_b) / "repo"
            subprocess.run(["git", "-c", "core.autocrlf=false", "clone", "-q", str(mat.repo_dir), str(bdir)], check=True)
            subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=bad_patch.encode("utf-8"), cwd=str(bdir), check=False, capture_output=True)
            bad_out = execute_repro_script(
                repro.script_code,
                bdir,
                allowed_failure_kinds=repro.contract.allowed_failure_kinds,
                python_executable=str(mat.python_executable) if mat.python_executable else None,
                pythonpath_sub=mat.pythonpath_sub,
            )

        obs = Observation(
            event="REPAIR_READY",
            attempt=2,
            turns_left=6,
            anchor_count=len(finding.code_anchors),
            repro_status="PATCH_FAIL",
            public_status="PASS",
            failure_signature_unchanged=(bad_out.failure_signature == repro.base_outcome_1.failure_signature),
        )
        p_static = static_disp.dispatch(obs, TaskSkillRuntimeState())
        p_l2 = l2_disp.dispatch(obs, TaskSkillRuntimeState())

        dummy_proxy = RoleMCPProxy(repo_dir=mat.repo_dir, store=store, artifacts=artifacts)
        ctrl = DeterministicController(
            store=store,
            artifacts=artifacts,
            checkpoints=checkpoints,
            budget=budget,
            mcp_proxy=dummy_proxy,
            repo_dir=mat.repo_dir,
        )

        out_static = execute_repair_ready_suffix(
            task_id=tid,
            repo=repo,
            issue_prompt=swe_task.issue_prompt,
            base_repo_dir=mat.repo_dir,
            prior_bad_diff=bad_patch,
            initial_finding=finding,
            repro=repro,
            bad_repro_outcome=bad_out,
            plan=p_static,
            arm_name="V3_Static",
            controller=ctrl,
            explorer_factory=lambda: OpenAIRolePolicy(client, role="explorer"),
            patcher_factory=lambda: OpenAIRolePolicy(client, role="patcher"),
            verifier_factory=lambda: OpenAIRolePolicy(client, role="verifier"),
            hidden_eval_fn=mat.hidden_eval_fn,
            budget_usd_cap=0.025,
            budget_token_cap=120_000,
            patcher_max_turns=6,
            python_executable=str(mat.python_executable) if mat.python_executable else None,
            pythonpath_sub=mat.pythonpath_sub,
        )
        out_l2 = execute_repair_ready_suffix(
            task_id=tid,
            repo=repo,
            issue_prompt=swe_task.issue_prompt,
            base_repo_dir=mat.repo_dir,
            prior_bad_diff=bad_patch,
            initial_finding=finding,
            repro=repro,
            bad_repro_outcome=bad_out,
            plan=p_l2,
            arm_name="V3_Skill_L2",
            controller=ctrl,
            explorer_factory=lambda: OpenAIRolePolicy(client, role="explorer"),
            patcher_factory=lambda: OpenAIRolePolicy(client, role="patcher"),
            verifier_factory=lambda: OpenAIRolePolicy(client, role="verifier"),
            hidden_eval_fn=mat.hidden_eval_fn,
            budget_usd_cap=0.025,
            budget_token_cap=120_000,
            patcher_max_turns=6,
            python_executable=str(mat.python_executable) if mat.python_executable else None,
            pythonpath_sub=mat.pythonpath_sub,
        )
        paired_l2_outcomes.append({"task_id": tid, "static": asdict(out_static), "skill": asdict(out_l2)})
        print(
            f"  [L2 PAIR] {tid:24s} Static(hid={out_static.hidden_passed}, repro={out_static.repro_passed}, ${out_static.cost_usd:.4f}) "
            f"vs SkillL2(hid={out_l2.hidden_passed}, repro={out_l2.repro_passed}, reexp={out_l2.reexplored_turns}, ${out_l2.cost_usd:.4f}) "
            f"cum=${repro_spent + store.total_spent_usd():.5f}",
            flush=True,
        )

    # --- PART 2B: Level-1 Read-Constraint + Edit Skill on 2 Real Z1/Z3 Zero-Edit Checkpoints ---
    l1_prog = SkillProgram.model_validate(
        {
            "version": 1,
            "trigger": "HANDOFF_READY",
            "conditions": [{"field": "anchor_count", "op": "ge", "value": 1}],
            "actions": [
                {"op": "constrain_reads", "max_reads": 1, "scope": "anchors"},
                {"op": "select_evidence", "mode": "issue_match", "top_k": 4},
            ],
        }
    )
    l1_reg = SkillRegistry(
        [RegisteredSkill(skill_id="L1_constrain_reads_anchored", program=l1_prog, level=1, program_hash=l1_prog.program_hash())],
        registry_version="p1b-l1",
    )
    l1_disp = SkillDispatcher(registry=l1_reg)

    # Pick 2 real historical Z1/Z3 zero-edit tasks with rich Explorer anchors
    z_candidates = [
        ("sphinx-doc__sphinx-11445", args.v1_db),
        ("sympy__sympy-22456", args.v2_db),
    ]
    paired_l1_outcomes: list[dict[str, object]] = []
    print("\n=== PART 2B: Level-1 Constrain-Reads Skill Paired Interventions (2 Z1/Z3 tasks) ===", flush=True)
    for tid, dbp in z_candidates:
        total_so_far = repro_spent + store.total_spent_usd()
        if total_so_far >= args.max_cost_usd - 0.04 or tid not in all_swe:
            break
        hist_store = SQLiteStore(dbp)
        mrun = next((r for r in hist_store.list_runs() if r.branch_id == "main" and r.task_id == tid), None)
        if mrun is None:
            continue
        swe_task = all_swe[tid]
        mat = materialize_swebench_task(swe_task, args.phase1a_dir, reuse_existing=True)
        finding, _ = reconstruct_explorer_evidence_from_store(hist_store, mrun.run_id, mat.repo_dir)
        obs = Observation(event="HANDOFF_READY", attempt=1, turns_left=6, anchor_count=len(finding.code_anchors))
        p_static = static_disp.dispatch(obs, TaskSkillRuntimeState())
        p_l1 = l1_disp.dispatch(obs, TaskSkillRuntimeState())

        dummy_proxy = RoleMCPProxy(repo_dir=mat.repo_dir, store=store, artifacts=artifacts)
        ctrl = DeterministicController(
            store=store,
            artifacts=artifacts,
            checkpoints=checkpoints,
            budget=budget,
            mcp_proxy=dummy_proxy,
            repo_dir=mat.repo_dir,
        )
        out_static = _run_zero_edit_suffix(
            task_id=tid,
            repo=swe_task.repo,
            issue_prompt=swe_task.issue_prompt,
            base_repo_dir=mat.repo_dir,
            finding=finding,
            plan=p_static,
            arm_name="V3_Static",
            controller=ctrl,
            client=client,
            hidden_eval_fn=mat.hidden_eval_fn,
            python_executable=str(mat.python_executable) if mat.python_executable else None,
            pythonpath_sub=mat.pythonpath_sub,
        )
        out_l1 = _run_zero_edit_suffix(
            task_id=tid,
            repo=swe_task.repo,
            issue_prompt=swe_task.issue_prompt,
            base_repo_dir=mat.repo_dir,
            finding=finding,
            plan=p_l1,
            arm_name="V3_Skill_L1",
            controller=ctrl,
            client=client,
            hidden_eval_fn=mat.hidden_eval_fn,
            python_executable=str(mat.python_executable) if mat.python_executable else None,
            pythonpath_sub=mat.pythonpath_sub,
        )
        paired_l1_outcomes.append({"task_id": tid, "static": asdict(out_static), "skill": asdict(out_l1)})
        print(
            f"  [L1 PAIR] {tid:24s} Static(diff={out_static.diff_nonempty}, hid={out_static.hidden_passed}, ${out_static.cost_usd:.4f}) "
            f"vs SkillL1(diff={out_l1.diff_nonempty}, hid={out_l1.hidden_passed}, ${out_l1.cost_usd:.4f}) "
            f"cum=${repro_spent + store.total_spent_usd():.5f}",
            flush=True,
        )

    # Summarize exact Phase 1B Go/No-Go metrics
    all_pairs = paired_l2_outcomes + paired_l1_outcomes
    flips_win = sum(1 for p in all_pairs if (not p["static"]["hidden_passed"]) and p["skill"]["hidden_passed"])
    flips_harm = sum(1 for p in all_pairs if p["static"]["hidden_passed"] and (not p["skill"]["hidden_passed"]))
    both_solved = sum(1 for p in all_pairs if p["static"]["hidden_passed"] and p["skill"]["hidden_passed"])
    total_spend = round(repro_spent + store.total_spent_usd(), 6)

    payload = {
        "total_cost_usd": total_spend,
        "repro_boundary_cost_usd": round(repro_spent, 6),
        "boundary_results": [asdict(r) for r in boundary_results],
        "n_new_boundary_catches": len(newly_caught),
        "paired_l2_outcomes": paired_l2_outcomes,
        "paired_l1_outcomes": paired_l1_outcomes,
        "summary": {
            "n_pairs": len(all_pairs),
            "skill_wins_over_static": flips_win,
            "skill_harms_vs_static": flips_harm,
            "both_solved": both_solved,
            "total_resolved_static": sum(1 for p in all_pairs if p["static"]["hidden_passed"]),
            "total_resolved_skill": sum(1 for p in all_pairs if p["skill"]["hidden_passed"]),
        },
    }
    (args.output_dir / "phase1b_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# CausalEvo v3 Phase 1B — Skill Family 3 & Paired Counterfactual Intervention Audit",
        "",
        f"- **Total Spend**: `${total_spend:.5f}` (Hard Cap `${args.max_cost_usd:.2f}`)",
        f"- **New Boundary-Case Catches (Skill Family 3)**: `{len(newly_caught)}/{len(boundary_results)}`",
        f"- **Paired Checkpoints**: `{len(all_pairs)}` | **Static Solved**: `{payload['summary']['total_resolved_static']}` | **Skill Solved**: `{payload['summary']['total_resolved_skill']}` | **Wins / Harms**: `+{flips_win} / -{flips_harm}`",
        "",
        "## Part 1: Skill Family 3 (`boundary_case` Repro Delta)",
        "| Task | Category | Base | Bad Patch | Gold Patch | Cal | Cost |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for r in boundary_results:
        lines.append(
            f"| `{r.task_id}` | **{r.category}** | `{r.base_status}` | `{r.bad_patch_status}` | `{r.gold_patch_status}` | {r.calibration_rounds} | `${r.cost_usd:.5f}` |"
        )
    lines.extend([
        "",
        "## Part 2: Paired Counterfactual Interventions (`V3-Static` vs `V3-Skill`)",
        "| Group | Task | Static (Diff / Repro / Hidden / Cost) | Skill (Actions / Diff / Repro / Hidden / Cost) | Flip |",
        "|---|---|---|---|---|",
    ])
    for grp, rows in [("L2-Repair", paired_l2_outcomes), ("L1-ZeroEdit", paired_l1_outcomes)]:
        for p in rows:
            s = p["static"]
            k = p["skill"]
            flip = "WIN (+1)" if (not s["hidden_passed"] and k["hidden_passed"]) else (
                "HARM (-1)" if (s["hidden_passed"] and not k["hidden_passed"]) else "TIE"
            )
            lines.append(
                f"| `{grp}` | `{p['task_id']}` | `{s['diff_nonempty']}` / `{s['repro_passed']}` / **{s['hidden_passed']}** / `${s['cost_usd']:.4f}` | "
                f"`{','.join(k['actions_executed'])}` / `{k['diff_nonempty']}` / `{k['repro_passed']}` / **{k['hidden_passed']}** / `${k['cost_usd']:.4f}` | **{flip}** |"
            )

    (args.output_dir / "phase1b_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"\n[PHASE 1B DONE] NewBoundaryCatches={len(newly_caught)}/{len(boundary_results)} | "
        f"StaticSolved={payload['summary']['total_resolved_static']}/{len(all_pairs)} vs "
        f"SkillSolved={payload['summary']['total_resolved_skill']}/{len(all_pairs)} "
        f"(+{flips_win}/-{flips_harm}) | TotalSpend=${total_spend:.5f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
