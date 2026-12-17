from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causalevo.core.schemas import BudgetLimits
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
from causalevo.runtime.controller import DeterministicController
from causalevo.runtime.llm_policy import OpenAICompatibleChatClient, OpenAIRolePolicy, load_llm_config_from_env
from causalevo.tracing.artifacts import ContentAddressedArtifactStore
from causalevo.v3.gates import (
    CandidateGateBundle,
    GateConfig,
    PairedReplayRecord,
    compute_paired_evaluation_summary,
    evaluate_g1_train,
    evaluate_g2_dev,
    evaluate_g3_and_freeze_registry,
    load_frozen_registry,
    save_frozen_registry,
)
from causalevo.v3.proposer import CandidateSkillProposal, ProposerBatchResult, SkillProposer, save_skill_lineage
from causalevo.v3.repair_loop import (
    V3RepairLoop,
    V3SharedConfig,
    V3TaskRunOutcome,
    replay_attempt2_from_snapshot,
)
from causalevo.v3.skill_dsl import Observation, RegisteredSkill, SkillRegistry
from causalevo.v3.trace_cards import (
    extract_issue_features,
    mine_cards_from_phase1_reports,
    select_balanced_cards_for_proposer,
)


def _load_split_manifest(path: Path) -> tuple[list[str], list[str], list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    train_ids = list(data.get("train_task_ids") or [])
    dev_ids = list(data.get("dev_task_ids") or [])
    test_ids = list(data.get("test_task_ids") or [])

    s_tr, s_dev, s_te = set(train_ids), set(dev_ids), set(test_ids)
    if s_tr & s_dev:
        raise ValueError(f"Split leakage between Train and Dev: {sorted(s_tr & s_dev)}")
    if s_tr & s_te:
        raise ValueError(f"Split leakage between Train and Test: {sorted(s_tr & s_te)}")
    if s_dev & s_te:
        raise ValueError(f"Split leakage between Dev and Test: {sorted(s_dev & s_te)}")
    return train_ids, dev_ids, test_ids


def _outcome_to_paired_record(
    *,
    task_id: str,
    split: str,
    static_out: V3TaskRunOutcome,
    evo_out: V3TaskRunOutcome,
) -> PairedReplayRecord:
    return PairedReplayRecord(
        task_id=task_id,
        split=split,  # type: ignore[arg-type]
        fired=bool(evo_out.fired_skills),
        static_resolved=static_out.resolved,
        skill_resolved=evo_out.resolved,
        static_diff_nonempty=static_out.diff_nonempty,
        skill_diff_nonempty=evo_out.diff_nonempty,
        static_repro_passed=static_out.repro_final_passed,
        skill_repro_passed=evo_out.repro_final_passed,
        static_cost_usd=static_out.cost_usd,
        skill_cost_usd=evo_out.cost_usd,
        static_tokens=static_out.tokens,
        skill_tokens=evo_out.tokens,
        fired_skill_id=evo_out.fired_skills[0] if evo_out.fired_skills else None,
        budget_violation=evo_out.budget_violation,
        invalid_action=evo_out.invalid_action,
    )


def _format_phase2_markdown(
    *,
    manifest_dict: dict[str, Any],
    test_eval_summary: dict[str, Any],
    test_rows: list[dict[str, Any]],
    total_spend_usd: float,
    hard_cap_usd: float,
) -> str:
    mc = test_eval_summary["mcnemar_2x2"]
    dec = test_eval_summary["activation_decomposition"]
    eff = test_eval_summary["efficiency"]
    saf = test_eval_summary["safety"]

    lines = [
        "# CausalEvo v3 Phase 2 — Counterfactual Skill Evolution & Paired Unseen Evaluation",
        "",
        f"- **Total Spend**: `${total_spend_usd:.5f}` (Hard Cap `${hard_cap_usd:.2f}`)",
        f"- **Registry Version**: `{manifest_dict['registry_version']}` (`{len(manifest_dict['skills'])}` promoted skills, hash `{manifest_dict['registry_hash'][:12]}`)",
        f"- **Shared Config Hash**: `{manifest_dict['shared_config_hash'][:12]}` (verified identical across V3-Static & V3-Evo)",
        "",
        "## 1. Paired Unseen Test Results (`V3-Static` vs `V3-Evo`)",
        f"- **Tasks Evaluated**: `{test_eval_summary['n_tasks']}`",
        f"- **V3-Static Solve Rate**: `{test_eval_summary['static_sr'] * 100:.1f}%`",
        f"- **V3-Evo Solve Rate**: `{test_eval_summary['evo_sr'] * 100:.1f}%`",
        f"- **Δ_evolution (SR)**: `{test_eval_summary['delta_evolution_sr'] * 100:+.1f} pp` (`exact McNemar p = {test_eval_summary['exact_mcnemar_p']:.4f}`)",
        f"- **McNemar 2×2**: both_solved=`{mc['both_solved_a']}`, evo_win=`+{mc['evo_win_c']}`, evo_harm=`-{mc['evo_harm_b']}`, both_failed=`{mc['both_failed_d']}`",
        f"- **Activation Decomposition**: `P(A)={dec['P_A']:.2f}`, `Δ_A={dec['Delta_A']:+.4f}`, `P(¬A)={dec['P_not_A']:.2f}`, `Δ_¬A={dec['Delta_not_A']:+.4f}`",
        f"- **Efficiency**: Static `${eff['total_static_cost_usd']:.4f}` vs Evo `${eff['total_evo_cost_usd']:.4f}` | "
        f"Both-Solved Triggered Cost Ratio=`{eff['solved_cost_ratio_triggered']}` | Token Ratio=`{eff['solved_token_ratio_triggered']}`",
        f"- **Safety**: diff_harms=`{saf['diff_harms']}`, repro_harms=`{saf['repro_harms']}`, budget_violations=`{saf['budget_violations']}`",
        "",
        "## 2. Per-Task Paired Breakdown",
        "| Task | Static (Res / Diff / Repro / Cost) | Evo (Skills / Res / Diff / Repro / Cost) | Flip |",
        "|---|---|---|---|",
    ]
    for r in test_rows:
        st = r["static"]
        ev = r["evo"]
        flip = (
            "WIN (+1)"
            if (not st["resolved"] and ev["resolved"])
            else ("HARM (-1)" if (st["resolved"] and not ev["resolved"]) else "TIE")
        )
        sk_tag = ",".join(ev["fired_skills"]) or "none"
        lines.append(
            f"| `{r['task_id']}` | `{st['resolved']}` / `{st['diff_nonempty']}` / `{st['repro_final_passed']}` / `${st['cost_usd']:.4f}` | "
            f"`{sk_tag}` / `{ev['resolved']}` / `{ev['diff_nonempty']}` / `{ev['repro_final_passed']}` / `${ev['cost_usd']:.4f}` | **{flip}** |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CausalEvo v3 Phase 2: Skill Evolution + Paired Unseen Test Eval.")
    parser.add_argument("--split-manifest", type=Path, required=True, help="JSON with disjoint train/dev/test task IDs.")
    parser.add_argument("--tasks-manifest", type=Path, default=DEFAULT_SWEBENCH_MANIFEST, help="Gold-verified SWE-bench tasks JSON.")
    parser.add_argument("--phase1a-report", type=Path, default=Path(r"D:\causalevo_data\v3_phase1a\phase1a_report.json"))
    parser.add_argument("--phase1b-report", type=Path, default=Path(r"D:\causalevo_data\v3_phase1b\phase1b_report.json"))
    parser.add_argument("--output-dir", type=Path, default=Path(r"D:\causalevo_data\v3_phase2"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--gate-mode", choices=["pareto_dual_objective", "strict_solve_only"], default="pareto_dual_objective")
    parser.add_argument("--frozen-registry", type=Path, default=None, help="Skip evolution and evaluate an existing frozen registry.")
    parser.add_argument("--evolve-only", action="store_true", help="Run Gen-0/Gen-1 evolution & freeze registry without running Test split.")
    parser.add_argument("--max-cost-usd", type=float, default=1.50)
    parser.add_argument("--per-task-cap-usd", type=float, default=0.045)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_ids, dev_ids, test_ids = _load_split_manifest(args.split_manifest)
    cfg_llm = load_llm_config_from_env(env_path=args.env_file if args.env_file.exists() else None)
    client = OpenAICompatibleChatClient(cfg_llm)

    store = SQLiteStore(args.output_dir / "phase2.db")
    artifacts = ContentAddressedArtifactStore(args.output_dir / "artifacts")
    checkpoints = CheckpointManager(store, artifacts, args.output_dir / "branches")
    budget = BudgetLedger(store, limits=BudgetLimits(max_cost_usd=args.max_cost_usd, max_tokens=4_000_000))
    shared_cfg = V3SharedConfig(per_task_budget_usd=args.per_task_cap_usd)
    gate_cfg = GateConfig(mode=args.gate_mode)

    all_swe = {
        t.task_id: t
        for t in load_verified_swebench_tasks(
            manifest_path=args.tasks_manifest,
            mirror_root=DEFAULT_SWEBENCH_MIRRORS,
            env_root=DEFAULT_SWEBENCH_ENVS,
        )
    }

    extra_api_spend = 0.0
    if args.frozen_registry is not None:
        frozen_reg, manifest_dict = load_frozen_registry(args.frozen_registry)
    else:
        # 1. Mine Train-only Contrastive Trace Cards (strictly excluding Dev & Test!)
        issue_feats = {
            tid: extract_issue_features(all_swe[tid].issue_prompt, [])
            for tid in train_ids
            if tid in all_swe
        }
        cards = mine_cards_from_phase1_reports(
            phase1a_report_path=args.phase1a_report,
            phase1b_report_path=args.phase1b_report,
            issue_features_by_task=issue_feats,
            exclude_task_ids=set(dev_ids) | set(test_ids),
        )
        selected_cards = select_balanced_cards_for_proposer(cards, max_cards=6)
        proposer = SkillProposer(client, budget_ledger=budget, model_name=cfg_llm.model_name)

        # 2. Gen-0 synthesis
        b0 = proposer.propose_gen0(selected_cards, max_candidates=3)
        extra_api_spend += b0.cost_usd
        batches: list[ProposerBatchResult] = [b0]
        all_candidates: list[CandidateSkillProposal] = list(b0.accepted_g0)

        # Collect Static baseline Attempt-1 snapshots on Train & Dev tasks
        static_loop = V3RepairLoop(
            store=store,
            artifacts=artifacts,
            checkpoints=checkpoints,
            budget=budget,
            shared_config=shared_cfg,
            registry=None,
        )

        def _collect_snapshots(tids: list[str], split_name: str) -> dict[str, tuple[Any, V3TaskRunOutcome]]:
            out_map: dict[str, tuple[Any, V3TaskRunOutcome]] = {}
            for tid in tids:
                if extra_api_spend + store.total_spent_usd() >= args.max_cost_usd * 0.45:
                    break
                if tid not in all_swe:
                    continue
                swe = all_swe[tid]
                mat = materialize_swebench_task(swe, args.output_dir / "workspaces", reuse_existing=True)
                res = static_loop.run_task(
                    task_id=tid,
                    repo=swe.repo,
                    issue_prompt=swe.issue_prompt,
                    base_repo_dir=mat.repo_dir,
                    explorer_factory=lambda: OpenAIRolePolicy(client, role="explorer"),
                    patcher_factory=lambda: OpenAIRolePolicy(client, role="patcher"),
                    verifier_factory=lambda: OpenAIRolePolicy(client, role="verifier"),
                    repro_llm_client=client,
                    hidden_eval_fn=mat.hidden_eval_fn,
                    split=split_name,
                    python_executable=str(mat.python_executable) if mat.python_executable else None,
                    pythonpath_sub=mat.pythonpath_sub,
                )
                extra_api_spend_local = res.repro_cost_usd
                nonlocal extra_api_spend
                extra_api_spend += extra_api_spend_local
                out_map[tid] = (mat, res)
            return out_map

        train_base = _collect_snapshots(train_ids[:4], "train")
        dev_base = _collect_snapshots(dev_ids[:4], "dev")

        def _replay_candidate_on_split(
            cand: CandidateSkillProposal,
            base_map: dict[str, tuple[Any, V3TaskRunOutcome]],
            split_name: str,
        ) -> list[PairedReplayRecord]:
            reg = SkillRegistry([cand.to_registered_skill()], registry_version=f"eval-{cand.candidate_id}", max_size=1)
            pairs: list[PairedReplayRecord] = []
            for tid, (mat, static_res) in base_map.items():
                if extra_api_spend + store.total_spent_usd() >= args.max_cost_usd * 0.55:
                    break
                if static_res.replay_snapshot is None:
                    continue
                dummy_proxy = RoleMCPProxy(repo_dir=mat.repo_dir, store=store, artifacts=artifacts)
                ctrl = DeterministicController(
                    store=store,
                    artifacts=artifacts,
                    checkpoints=checkpoints,
                    budget=budget,
                    mcp_proxy=dummy_proxy,
                    repo_dir=mat.repo_dir,
                )
                s_suf = replay_attempt2_from_snapshot(
                    snapshot=static_res.replay_snapshot,
                    base_repo_dir=mat.repo_dir,
                    registry=None,
                    arm_name="V3_Static",
                    controller=ctrl,
                    explorer_factory=lambda: OpenAIRolePolicy(client, role="explorer"),
                    patcher_factory=lambda: OpenAIRolePolicy(client, role="patcher"),
                    verifier_factory=lambda: OpenAIRolePolicy(client, role="verifier"),
                    hidden_eval_fn=mat.hidden_eval_fn,
                    python_executable=str(mat.python_executable) if mat.python_executable else None,
                    pythonpath_sub=mat.pythonpath_sub,
                )
                k_suf = replay_attempt2_from_snapshot(
                    snapshot=static_res.replay_snapshot,
                    base_repo_dir=mat.repo_dir,
                    registry=reg,
                    arm_name="V3_Evo",
                    controller=ctrl,
                    explorer_factory=lambda: OpenAIRolePolicy(client, role="explorer"),
                    patcher_factory=lambda: OpenAIRolePolicy(client, role="patcher"),
                    verifier_factory=lambda: OpenAIRolePolicy(client, role="verifier"),
                    hidden_eval_fn=mat.hidden_eval_fn,
                    python_executable=str(mat.python_executable) if mat.python_executable else None,
                    pythonpath_sub=mat.pythonpath_sub,
                )
                pairs.append(
                    PairedReplayRecord.from_outcome_dicts(
                        task_id=tid,
                        split=split_name,  # type: ignore[arg-type]
                        static=asdict(s_suf),
                        skill=asdict(k_suf),
                    )
                )
            return pairs

        # 3. G1 Train evaluation for Gen-0 + Gen-1 feedback mutation
        bundles: list[CandidateGateBundle] = []
        parent_feedbacks: list[dict[str, Any]] = []
        for cand in b0.accepted_g0:
            g1_pairs = _replay_candidate_on_split(cand, train_base, "train")
            g1_dec = evaluate_g1_train(g1_pairs, gate_cfg)
            parent_feedbacks.append(
                {
                    "parent_skill_id": cand.candidate_id,
                    "parent_hash": cand.program_hash,
                    "parent_program": cand.program.model_dump(),
                    "g1_status": g1_dec.status,
                    "g1_reasons": list(g1_dec.reasons),
                    "g1_metrics": g1_dec.metrics.to_dict(),
                }
            )
            g2_dec = None
            if g1_dec.passed:
                g2_pairs = _replay_candidate_on_split(cand, dev_base, "dev")
                g2_dec = evaluate_g2_dev(g2_pairs, train_task_ids=set(train_ids), config=gate_cfg)
            bundles.append(CandidateGateBundle(proposal=cand, g1=g1_dec, g2=g2_dec))

        if parent_feedbacks:
            b1 = proposer.mutate_gen1(
                parent_feedbacks,
                selected_cards,
                generation=1,
                existing_hashes={c.program_hash for c in all_candidates},
                rejected_summaries=[r.to_summary_dict() for r in b0.rejected_g0],
                max_candidates=2,
            )
            extra_api_spend += b1.cost_usd
            batches.append(b1)
            for child in b1.accepted_g0:
                g1_pairs = _replay_candidate_on_split(child, train_base, "train")
                g1_dec = evaluate_g1_train(g1_pairs, gate_cfg)
                g2_dec = None
                if g1_dec.passed:
                    g2_pairs = _replay_candidate_on_split(child, dev_base, "dev")
                    g2_dec = evaluate_g2_dev(g2_pairs, train_task_ids=set(train_ids), config=gate_cfg)
                bundles.append(CandidateGateBundle(proposal=child, g1=g1_dec, g2=g2_dec))

        save_skill_lineage(args.output_dir / "skill_lineage.json", batches)
        frozen_reg, manifest = evaluate_g3_and_freeze_registry(
            bundles,
            registry_version="v3-gen1",
            train_task_ids=train_ids,
            dev_task_ids=dev_ids,
            proposer_model=cfg_llm.model_name,
            shared_config_hash=shared_cfg.config_hash(),
            config=gate_cfg,
        )
        save_frozen_registry(args.output_dir / "frozen_registry.json", manifest)
        manifest_dict = manifest.to_dict()

    if args.evolve_only:
        print(f"[PHASE 2 EVOLVE DONE] frozen_skills={len(frozen_reg.skills)} spend=${extra_api_spend + store.total_spent_usd():.5f}")
        return 0

    # 4. Paired Unseen Test Evaluation (V3-Static vs V3-Evo, strictly isomorphic & order-balanced!)
    static_loop = V3RepairLoop(
        store=store,
        artifacts=artifacts,
        checkpoints=checkpoints,
        budget=budget,
        shared_config=shared_cfg,
        registry=None,
    )
    evo_loop = V3RepairLoop(
        store=store,
        artifacts=artifacts,
        checkpoints=checkpoints,
        budget=budget,
        shared_config=shared_cfg,
        registry=frozen_reg,
    )
    assert static_loop.shared_config_hash == evo_loop.shared_config_hash

    test_pairs: list[PairedReplayRecord] = []
    test_rows: list[dict[str, Any]] = []
    for idx, tid in enumerate(test_ids):
        if extra_api_spend + store.total_spent_usd() >= args.max_cost_usd - (2.0 * args.per_task_cap_usd):
            print(f"[STOP-LOSS] reserving full pair budget; stopping before {tid}", flush=True)
            break
        if tid not in all_swe:
            continue
        swe = all_swe[tid]
        mat = materialize_swebench_task(swe, args.output_dir / "workspaces", reuse_existing=True)

        def _run_arm(loop: V3RepairLoop, arm_tag: str) -> V3TaskRunOutcome:
            return loop.run_task(
                task_id=tid,
                repo=swe.repo,
                issue_prompt=swe.issue_prompt,
                base_repo_dir=mat.repo_dir,
                explorer_factory=lambda: OpenAIRolePolicy(client, role="explorer"),
                patcher_factory=lambda: OpenAIRolePolicy(client, role="patcher"),
                verifier_factory=lambda: OpenAIRolePolicy(client, role="verifier"),
                repro_llm_client=client,
                hidden_eval_fn=mat.hidden_eval_fn,
                split="test",
                arm_override=arm_tag,
                python_executable=str(mat.python_executable) if mat.python_executable else None,
                pythonpath_sub=mat.pythonpath_sub,
            )

        # Order-balanced pairing (even: Static->Evo; odd: Evo->Static)
        if idx % 2 == 0:
            st_out = _run_arm(static_loop, "V3_Static")
            ev_out = _run_arm(evo_loop, "V3_Evo")
        else:
            ev_out = _run_arm(evo_loop, "V3_Evo")
            st_out = _run_arm(static_loop, "V3_Static")

        extra_api_spend += st_out.repro_cost_usd + ev_out.repro_cost_usd
        test_pairs.append(_outcome_to_paired_record(task_id=tid, split="test", static_out=st_out, evo_out=ev_out))
        test_rows.append({"task_id": tid, "static": st_out.to_summary_dict(), "evo": ev_out.to_summary_dict()})

    total_spend = round(extra_api_spend + store.total_spent_usd(), 6)
    eval_summary = compute_paired_evaluation_summary(test_pairs)
    report = {
        "total_spend_usd": total_spend,
        "registry_manifest": manifest_dict,
        "test_evaluation_summary": eval_summary,
        "test_rows": test_rows,
    }
    (args.output_dir / "phase2_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.output_dir / "phase2_summary.md").write_text(
        _format_phase2_markdown(
            manifest_dict=manifest_dict,
            test_eval_summary=eval_summary,
            test_rows=test_rows,
            total_spend_usd=total_spend,
            hard_cap_usd=args.max_cost_usd,
        ),
        encoding="utf-8",
    )
    print(f"[PHASE 2 DONE] test_pairs={len(test_pairs)} delta_sr={eval_summary['delta_evolution_sr']:+.4f} spend=${total_spend:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
