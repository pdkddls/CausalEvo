from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causalevo.core.schemas import BudgetLimits
from causalevo.evaluation.budget import BudgetLedger
from causalevo.evaluation.swebench_suite import (
    DEFAULT_SWEBENCH_ENVS,
    DEFAULT_SWEBENCH_MIRRORS,
    load_verified_swebench_tasks,
    materialize_swebench_task,
)
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.llm_policy import OpenAICompatibleChatClient, OpenAIRolePolicy, load_llm_config_from_env
from causalevo.tracing.artifacts import ContentAddressedArtifactStore
from causalevo.v3.gates import (
    EVOLUTION_GATE_FROZEN_R2,
    G1_FROZEN_R2,
    G2_FROZEN_R2,
    G3_FROZEN_R2,
    ArmEvaluationRecord,
    BudgetCompartmentGuard,
    DualCostLedger,
    R2TripletDecision,
    compute_break_even_tasks,
    compute_r2_pair_metrics,
    evaluate_r2_system_gate,
    evaluate_r2_triplet_promotion,
    paired_bootstrap_cost_ratio_ci,
    to_decimal,
)
from causalevo.v3.proposer import CandidateSkillProposal, ProposerBatchResult, SkillProposer, save_skill_lineage
from causalevo.v3.repair_loop import (
    PreHandoffCheckpoint,
    V3RepairLoop,
    V3SharedConfig,
    V3TaskRunOutcome,
    build_frozen_gen0_seed_registry,
)
from causalevo.v3.skill_dsl import Observation, RegisteredSkill, SkillRegistry
from causalevo.v3.trace_cards import (
    mine_cards_from_paired_outcomes,
    select_balanced_cards_for_proposer,
)

DEFAULT_MERGED_MANIFEST = Path(r"D:\causalevo_data\swebench_cache\verified_windows_tasks_v3_all.json")
DEFAULT_SPLIT_MANIFEST = Path(r"D:\causalevo_data\v3_phase2\split_manifest_r2_frozen.json")
SEED = 20261217


def _load_split_manifest(path: Path) -> tuple[list[str], list[str], list[str], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    train_ids = list(data.get("train_task_ids") or [])
    dev_ids = list(data.get("dev_task_ids") or [])
    test_ids = list(data.get("test_task_ids") or [])
    s_tr, s_dev, s_te = set(train_ids), set(dev_ids), set(test_ids)
    if (s_tr & s_dev) or (s_tr & s_te) or (s_dev & s_te):
        raise ValueError("Split manifest violates pairwise disjointness across Train/Dev/Unseen!")
    return train_ids, dev_ids, test_ids, data


def _build_gen1_registry(
    gen0_reg: SkillRegistry,
    chosen_child: CandidateSkillProposal,
) -> SkillRegistry:
    """Replace the mutated parent skill inside Gen-0 while keeping untouched sibling skill(s) frozen."""
    skills: list[RegisteredSkill] = []
    replaced = False
    for sk in gen0_reg.skills:
        if chosen_child.parent_hash and sk.program_hash == chosen_child.parent_hash:
            skills.append(chosen_child.to_registered_skill(evidence_summary={"generation": 1}))
            replaced = True
        else:
            skills.append(sk)
    if not replaced:
        skills = [chosen_child.to_registered_skill(evidence_summary={"generation": 1})]
    return SkillRegistry(skills[:2], registry_version="v3-gen1-evolved", max_size=2)


def _format_triplet_report_md(
    *,
    manifest_info: dict[str, Any],
    gen0_reg: SkillRegistry,
    gen1_reg: SkillRegistry | None,
    dual_ledger: DualCostLedger,
    g2_decision: R2TripletDecision | None,
    g3_decision: R2TripletDecision | None,
    g3_bootstrap_vs_static: dict[str, float | None] | None,
    g3_bootstrap_vs_gen0: dict[str, float | None] | None,
    break_even: float | None,
    unseen_rows: list[dict[str, Any]],
) -> str:
    lines = [
        "# CausalEvo v3 Phase 2 (Round 2 Frozen) — 3-Arm Self-Evolution Audit",
        "",
        f"- **Split Manifest SHA-256**: `{str(manifest_info.get('manifest_sha256', ''))[:16]}` (`seed={manifest_info.get('split_seed')}`)",
        f"- **Gen-0 Seed Registry**: `{gen0_reg.registry_version}` (hash `{gen0_reg.registry_hash[:12]}`)",
        f"- **Gen-1 Evolved Registry**: `{gen1_reg.registry_version if gen1_reg else 'NONE'}` (hash `{gen1_reg.registry_hash[:12] if gen1_reg else 'none'}`)",
        f"- **Physical Total API Spend**: `${float(dual_ledger.physical_spend_usd):.5f}` (Proposer `${float(dual_ledger.proposer_spend_usd):.5f}`)",
        "",
    ]
    if g2_decision is not None:
        ms = g2_decision.metrics_vs_static
        mp = g2_decision.metrics_vs_parent
        lines.extend(
            [
                "## 1. Dev G2 Two-Layer Gate (8 Tasks, Shared Explorer Prefix, Deployment-Equivalent Cost)",
                f"- **Final G2 Verdict**: **`{g2_decision.verdict}`** (`promoted={g2_decision.promoted}`)",
                f"- **System Gate (Gen-1 vs Static)**: `{g2_decision.system_verdict}` | wins=`+{ms.wins}` losses=`-{ms.losses}` diff_harm=`{ms.diff_harm}` | "
                f"guarded_elig=`{float(ms.guarded_cost_ratio_eligible) if ms.guarded_cost_ratio_eligible is not None else None}` "
                f"guarded_itt=`{float(ms.guarded_cost_ratio_itt) if ms.guarded_cost_ratio_itt is not None else None}`",
                f"- **Evolution Gate (Gen-1 vs Gen-0)**: `{g2_decision.evolution_verdict}` | wins=`+{mp.wins}` losses=`-{mp.losses}` "
                f"recovered_parent_diff_harms=`{mp.recovered_parent_diff_harms}` guarded_itt=`{float(mp.guarded_cost_ratio_itt) if mp.guarded_cost_ratio_itt is not None else None}`",
                "",
            ]
        )
    if g3_decision is not None:
        ms = g3_decision.metrics_vs_static
        mp = g3_decision.metrics_vs_parent
        lines.extend(
            [
                "## 2. Unseen G3 Independent End-to-End 3-Arm Audit (16 Fresh Tasks)",
                f"- **Final G3 Verdict**: **`{g3_decision.verdict}`** (`complete_triplets={g3_decision.complete_triplets}/{g3_decision.expected_min_pairs}`)",
                f"- **System Gate (Gen-1 vs Static)**: `{g3_decision.system_verdict}` | wins=`+{ms.wins}` losses=`-{ms.losses}` diff_harm=`{ms.diff_harm}` "
                f"common_solved=`{ms.common_solved}` exact_McNemar_p=`{ms.exact_mcnemar_p:.4f}`",
                f"  - Guarded ITT Cost Ratio: `{float(ms.guarded_cost_ratio_itt) if ms.guarded_cost_ratio_itt is not None else None}` "
                f"(95% paired bootstrap CI: `{g3_bootstrap_vs_static}`)",
                f"- **Evolution Gate (Gen-1 vs Gen-0)**: `{g3_decision.evolution_verdict}` | wins=`+{mp.wins}` losses=`-{mp.losses}` "
                f"recovered_parent_diff_harms=`{mp.recovered_parent_diff_harms}`",
                f"  - Guarded ITT Cost Ratio vs Gen-0: `{float(mp.guarded_cost_ratio_itt) if mp.guarded_cost_ratio_itt is not None else None}` "
                f"(95% paired bootstrap CI: `{g3_bootstrap_vs_gen0}`)",
                f"- **Amortization Horizon**: `N_break_even = {break_even}` tasks",
                "",
                "### Per-Task Independent Unseen Triplet Results",
                "| Task | Static (Res/Diff/Cost) | Gen-0 (Res/Diff/Cost) | Gen-1 (Res/Diff/FB/Cost) |",
                "|---|---|---|---|",
            ]
        )
        for r in unseen_rows:
            s, g0, g1 = r["static"], r["gen0"], r["gen1"]
            lines.append(
                f"| `{r['task_id']}` | `{s['resolved']}`/`{s['diff_nonempty']}`/`${s['cost_usd']:.4f}` | "
                f"`{g0['resolved']}`/`{g0['diff_nonempty']}`/`${g0['cost_usd']:.4f}` | "
                f"`{g1['resolved']}`/`{g1['diff_nonempty']}`/`{g1['fallback_used']}`/`${g1['cost_usd']:.4f}` |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CausalEvo v3 Phase 2 (Round 2 Frozen 3-Arm Protocol).")
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--tasks-manifest", type=Path, default=DEFAULT_MERGED_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=Path(r"D:\causalevo_data\v3_phase2\run_r2_frozen"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--hard-cap-usd", type=float, default=1.50)
    parser.add_argument("--unseen-protected-usd", type=float, default=0.864)
    parser.add_argument("--per-task-cap-usd", type=float, default=0.045)
    parser.add_argument("--dev-only", action="store_true", help="Stop after Train + Gen-1 + Dev G2 gate without touching Unseen.")
    parser.add_argument("--dev-from-registry", type=Path, default=None, help="Skip Train/Proposer/G1, load frozen Gen-1 registry JSON, and run ONLY Dev 8-task 3-arm G2 (plus Unseen unless --dev-only).")
    parser.add_argument("--prior-dev-spend-usd", type=float, default=0.0, help="Already-spent Train/Proposer/G1 USD when resuming via --dev-from-registry.")
    parser.add_argument("--unseen-only", type=Path, default=None, help="Load a frozen Gen-1 registry JSON from --dev-only and run ONLY Unseen 16-task 3-arm G3.")
    parser.add_argument("--force-unseen-diagnostic", action="store_true", help="Run Unseen even if Dev G2 fails (clearly labeled diagnostic).")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_ids, dev_ids, unseen_ids, manifest_info = _load_split_manifest(args.split_manifest)
    cfg_llm = load_llm_config_from_env(env_path=args.env_file if args.env_file.exists() else None)
    client = OpenAICompatibleChatClient(cfg_llm)

    store = SQLiteStore(args.output_dir / "phase2_r2.db")
    artifacts = ContentAddressedArtifactStore(args.output_dir / "artifacts")
    checkpoints = CheckpointManager(store, artifacts, args.output_dir / "branches")
    budget = BudgetLedger(store, limits=BudgetLimits(max_cost_usd=args.hard_cap_usd, max_tokens=5_000_000))
    shared_cfg = V3SharedConfig(per_task_budget_usd=args.per_task_cap_usd, boundary_case_shadow_only=True)
    gen0_reg = build_frozen_gen0_seed_registry()

    dual_ledger = DualCostLedger()
    guard = BudgetCompartmentGuard(
        hard_cap_usd=to_decimal(f"{args.hard_cap_usd:.4f}"),
        unseen_protected_usd=to_decimal(f"{args.unseen_protected_usd:.4f}"),
        proposer_cap_usd=Decimal("0.040"),
    )
    if args.prior_dev_spend_usd > 0:
        guard.settle("dev_train", Decimal("0"), to_decimal(f"{args.prior_dev_spend_usd:.6f}"))

    all_swe = {
        t.task_id: t
        for t in load_verified_swebench_tasks(
            manifest_path=args.tasks_manifest,
            mirror_root=DEFAULT_SWEBENCH_MIRRORS,
            env_root=DEFAULT_SWEBENCH_ENVS,
        )
    }

    rng = random.Random(SEED)
    static_loop = V3RepairLoop(
        store=store, artifacts=artifacts, checkpoints=checkpoints, budget=budget, shared_config=shared_cfg, registry=None
    )
    gen0_loop = V3RepairLoop(
        store=store, artifacts=artifacts, checkpoints=checkpoints, budget=budget, shared_config=shared_cfg, registry=gen0_reg
    )
    assert static_loop.shared_config_hash == gen0_loop.shared_config_hash

    def _safe_reserve(stage: str, desired: Decimal) -> Decimal:
        """Reserve desired amount if available; otherwise reserve remaining stage headroom (never crash mid-pair!)."""
        if guard.can_reserve(stage, desired):  # type: ignore[arg-type]
            return guard.reserve(stage, desired)  # type: ignore[arg-type]
        if stage == "proposer":
            rem = max(Decimal("0"), guard.proposer_cap_usd - guard.spent_by_stage["proposer"])
        elif stage == "dev_train":
            dev_cap = guard.hard_cap_usd - guard.unseen_protected_usd
            rem = max(Decimal("0"), dev_cap - guard.spent_by_stage["dev_train"] - guard.spent_by_stage["proposer"] - guard.reserved_usd)
        else:
            rem = max(Decimal("0"), guard.hard_cap_usd - guard.total_spent_usd - guard.reserved_usd)
        if rem > Decimal("0") and guard.can_reserve(stage, rem):  # type: ignore[arg-type]
            return guard.reserve(stage, rem)  # type: ignore[arg-type]
        return Decimal("0")

    g1_audit: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    g2_decision: R2TripletDecision | None = None
    best_gen1_reg: SkillRegistry | None = None

    if args.unseen_only is not None:
        from causalevo.v3.gates import load_frozen_registry

        best_gen1_reg, _ = load_frozen_registry(args.unseen_only)
        print(f"[UNSEEN-ONLY RESUME] loaded Gen-1 registry {args.unseen_only} ({len(best_gen1_reg.skills)} skills)", flush=True)
    elif args.dev_from_registry is not None:
        from causalevo.v3.gates import load_frozen_registry

        best_gen1_reg, _ = load_frozen_registry(args.dev_from_registry)
        print(
            f"[DEV-RESUME] loaded Gen-1 registry {args.dev_from_registry} ({len(best_gen1_reg.skills)} skills) "
            f"prior_dev_spend=${args.prior_dev_spend_usd:.4f}",
            flush=True,
        )
    else:
        # =========================================================================
        # STAGE 1: TRAIN (10 tasks, shared Pre-Handoff Explorer prefix, Static vs Gen-0)
        # =========================================================================
        print(f"[PHASE 2 R2 START] model={cfg_llm.model_name} hard_cap=${args.hard_cap_usd:.2f} train={len(train_ids)} dev={len(dev_ids)} unseen={len(unseen_ids)}", flush=True)
        train_prefixes: dict[str, tuple[Any, PreHandoffCheckpoint]] = {}
        train_pairs_raw: list[dict[str, Any]] = []
        train_observations: list[Observation] = []
        train_static_arms: dict[str, ArmEvaluationRecord] = {}
        train_gen0_arms: dict[str, ArmEvaluationRecord] = {}

        for tid in train_ids:
            if tid not in all_swe:
                continue
            if not guard.can_reserve("dev_train", Decimal("0.046")):
                print(f"  [BUDGET GUARD] stopping Train before {tid} to protect Unseen compartment!", flush=True)
                break
            swe = all_swe[tid]
            mat = materialize_swebench_task(swe, args.output_dir / "workspaces", reuse_existing=True)

            r_pre = _safe_reserve("dev_train", Decimal("0.010"))
            prefix_ckpt = static_loop.run_explorer_prefix(
                task_id=tid,
                repo=swe.repo,
                issue_prompt=swe.issue_prompt,
                base_repo_dir=mat.repo_dir,
                explorer_factory=lambda: OpenAIRolePolicy(client, role="explorer"),
                split="train",
                model_config_hash=cfg_llm.model_name,
                python_executable=str(mat.python_executable) if mat.python_executable else None,
                pythonpath_sub=mat.pythonpath_sub,
            )
            guard.settle("dev_train", r_pre, prefix_ckpt.prefix_cost_usd)
            dual_ledger.record_shared_prefix(tid, prefix_ckpt.prefix_cost_usd)
            train_prefixes[tid] = (mat, prefix_ckpt)

            arms_order = ["static", "gen0"]
            rng.shuffle(arms_order)
            res_map: dict[str, V3TaskRunOutcome] = {}
            for arm_key in arms_order:
                loop = static_loop if arm_key == "static" else gen0_loop
                r_arm = _safe_reserve("dev_train", Decimal("0.018"))
                out = loop.run_task(
                    task_id=tid,
                    repo=swe.repo,
                    issue_prompt=swe.issue_prompt,
                    base_repo_dir=mat.repo_dir,
                    explorer_factory=lambda: OpenAIRolePolicy(client, role="explorer"),
                    patcher_factory=lambda: OpenAIRolePolicy(client, role="patcher"),
                    verifier_factory=lambda: OpenAIRolePolicy(client, role="verifier"),
                    repro_llm_client=client,
                    hidden_eval_fn=mat.hidden_eval_fn,
                    split="train",
                    arm_override=f"V3_{arm_key}",
                    pre_handoff_checkpoint=prefix_ckpt,
                    python_executable=str(mat.python_executable) if mat.python_executable else None,
                    pythonpath_sub=mat.pythonpath_sub,
                )
                guard.settle("dev_train", r_arm, to_decimal(f"{out.suffix_cost_usd:.8f}"))
                dual_ledger.record_shared_branch(tid, arm_key, to_decimal(f"{out.suffix_cost_usd:.8f}"))
                res_map[arm_key] = out
                for od in out.observations_log:
                    train_observations.append(Observation(**od))

            st_out, g0_out = res_map["static"], res_map["gen0"]
            train_static_arms[tid] = st_out.to_arm_evaluation_record(eligible_override=prefix_ckpt.domain_eligible)
            train_gen0_arms[tid] = g0_out.to_arm_evaluation_record(eligible_override=prefix_ckpt.domain_eligible)
            train_pairs_raw.append(
                {
                    "task_id": tid,
                    "repo": swe.repo,
                    "observable_state": {
                        "event": "HANDOFF_READY",
                        "anchor_count": len(prefix_ckpt.finding.code_anchors),
                        "candidate_files": len(set(prefix_ckpt.finding.suspected_files)),
                        "has_exact_symbol": prefix_ckpt.has_exact_symbol,
                        "has_editable_span": prefix_ckpt.has_editable_span,
                        "has_issue_example": prefix_ckpt.has_issue_example,
                        "has_neighbor_test": prefix_ckpt.has_neighbor_test,
                        "issue_contract": prefix_ckpt.issue_contract,
                    },
                    "static": {
                        "arm": "V3_Static",
                        "fired_skill_id": None,
                        "actions_executed": [],
                        "diff_nonempty": st_out.diff_nonempty,
                        "repro_passed": st_out.repro_final_passed,
                        "hidden_passed": st_out.resolved,
                        "cost_usd": st_out.cost_usd,
                        "tokens": st_out.tokens,
                        "modified_files": st_out.modified_files,
                    },
                    "skill": {
                        "arm": "V3_Gen0",
                        "fired_skill_id": g0_out.fired_skills[0] if g0_out.fired_skills else None,
                        "actions_executed": g0_out.applied_primitives,
                        "diff_nonempty": g0_out.diff_nonempty,
                        "repro_passed": g0_out.repro_final_passed,
                        "hidden_passed": g0_out.resolved,
                        "cost_usd": g0_out.cost_usd,
                        "tokens": g0_out.tokens,
                        "modified_files": g0_out.modified_files,
                    },
                }
            )
            print(
                f"  [TRAIN] {tid:24s} elig={prefix_ckpt.domain_eligible} sym={prefix_ckpt.has_exact_symbol} span={prefix_ckpt.has_editable_span} | "
                f"Static({st_out.resolved}/{st_out.diff_nonempty}/${st_out.cost_usd:.4f}) vs Gen0({g0_out.resolved}/{g0_out.diff_nonempty}/${g0_out.cost_usd:.4f}) "
                f"phys=${float(dual_ledger.physical_spend_usd):.4f}",
                flush=True,
            )

        # =========================================================================
        # STAGE 2: CONTRASTIVE TRACE CARDS -> PROPOSER GEN-1 (MAX 2 CANDIDATES) -> G1 REPLAY (3 TASKS/CAND)
        # =========================================================================
        train_cards = mine_cards_from_paired_outcomes(
            train_pairs_raw,
            decision_event="HANDOFF_READY",
            exclude_task_ids=set(dev_ids) | set(unseen_ids),
        )
        selected_cards = select_balanced_cards_for_proposer(train_cards, max_cards=6)
        gen0_vs_static_train = compute_r2_pair_metrics(
            list(train_static_arms.values()), list(train_gen0_arms.values())
        )
        parent_feedbacks = [
            {
                "parent_skill_id": sk.skill_id,
                "parent_hash": sk.program_hash,
                "parent_program": sk.program.model_dump(),
                "train_metrics_vs_static": gen0_vs_static_train.to_json_dict(),
            }
            for sk in gen0_reg.skills
        ]

        proposer = SkillProposer(client, budget_ledger=budget, model_name=cfg_llm.model_name)
        r_prop = _safe_reserve("proposer", Decimal("0.025"))
        b1: ProposerBatchResult = proposer.mutate_gen1(
            parent_feedbacks,
            selected_cards,
            generation=1,
            train_observations=train_observations or None,
            existing_hashes={sk.program_hash for sk in gen0_reg.skills},
            max_candidates=2,
        )
        guard.settle("proposer", r_prop, to_decimal(f"{b1.cost_usd:.8f}"))
        dual_ledger.record_proposer_spend(to_decimal(f"{b1.cost_usd:.8f}"))
        save_skill_lineage(args.output_dir / "skill_lineage.json", [b1])
        print(f"[PROPOSER GEN-1] accepted_g0={len(b1.accepted_g0)} rejected_g0={len(b1.rejected_g0)} cost=${b1.cost_usd:.5f}", flush=True)

        elig_train_tids = [t for t, (_, ck) in train_prefixes.items() if ck.domain_eligible]
        elig_train_tids.sort(
            key=lambda t: (
                int(train_static_arms[t].valid_nonempty_diff and (not train_gen0_arms[t].valid_nonempty_diff)),
                int(not train_gen0_arms[t].solved),
                int(train_static_arms[t].solved and train_gen0_arms[t].solved),
            ),
            reverse=True,
        )
        g1_replay_tids = elig_train_tids[:3]

        for cand in b1.accepted_g0[:2]:
            cand_reg = _build_gen1_registry(gen0_reg, cand)
            cand_loop = V3RepairLoop(
                store=store, artifacts=artifacts, checkpoints=checkpoints, budget=budget, shared_config=shared_cfg, registry=cand_reg
            )
            cand_arms: list[ArmEvaluationRecord] = []
            base_g0_arms: list[ArmEvaluationRecord] = []
            static_diffs_g1: dict[str, bool] = {}

            for tid in g1_replay_tids:
                if not guard.can_reserve("dev_train", Decimal("0.018")):
                    break
                mat, prefix_ckpt = train_prefixes[tid]
                swe = all_swe[tid]
                r_c = _safe_reserve("dev_train", Decimal("0.018"))
                out_c = cand_loop.run_task(
                    task_id=tid,
                    repo=swe.repo,
                    issue_prompt=swe.issue_prompt,
                    base_repo_dir=mat.repo_dir,
                    explorer_factory=lambda: OpenAIRolePolicy(client, role="explorer"),
                    patcher_factory=lambda: OpenAIRolePolicy(client, role="patcher"),
                    verifier_factory=lambda: OpenAIRolePolicy(client, role="verifier"),
                    repro_llm_client=client,
                    hidden_eval_fn=mat.hidden_eval_fn,
                    split="train",
                    arm_override=f"V3_G1_{cand.candidate_id}",
                    pre_handoff_checkpoint=prefix_ckpt,
                    python_executable=str(mat.python_executable) if mat.python_executable else None,
                    pythonpath_sub=mat.pythonpath_sub,
                )
                guard.settle("dev_train", r_c, to_decimal(f"{out_c.suffix_cost_usd:.8f}"))
                dual_ledger.record_shared_branch(tid, f"g1_{cand.candidate_id}", to_decimal(f"{out_c.suffix_cost_usd:.8f}"))
                cand_arms.append(out_c.to_arm_evaluation_record(eligible_override=prefix_ckpt.domain_eligible))
                base_g0_arms.append(train_gen0_arms[tid])
                static_diffs_g1[tid] = train_static_arms[tid].valid_nonempty_diff

            g1_m = compute_r2_pair_metrics(base_g0_arms, cand_arms, static_diff_by_task=static_diffs_g1)
            g1_v = evaluate_r2_system_gate(g1_m, G1_FROZEN_R2)
            g1_audit.append({"candidate_id": cand.candidate_id, "verdict": g1_v, "metrics_vs_gen0": g1_m.to_json_dict()})
            print(f"  [G1] {cand.candidate_id} verdict={g1_v} wins={g1_m.wins} losses={g1_m.losses} rec_dh={g1_m.recovered_parent_diff_harms}", flush=True)
            if best_gen1_reg is None or g1_v in {"PASS_SOLVE", "PASS_EFFICIENCY"} or g1_m.recovered_parent_diff_harms >= 1:
                best_gen1_reg = cand_reg

        if best_gen1_reg is not None:
            reg_payload = {
                "registry_version": best_gen1_reg.registry_version,
                "registry_hash": best_gen1_reg.registry_hash,
                "gate_config": {"max_registry_size": 2},
                "skills": [
                    {
                        "skill_id": s.skill_id,
                        "level": s.level,
                        "program_hash": s.program_hash,
                        "parent_hash": s.parent_hash,
                        "hypothesis": s.hypothesis,
                        "evidence_summary": s.evidence_summary,
                        "program": s.program.model_dump(),
                    }
                    for s in best_gen1_reg.skills
                ],
            }
            (args.output_dir / "frozen_gen1_registry.json").write_text(
                json.dumps(reg_payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    # =========================================================================
    # STAGE 3: DEV (8 tasks, shared Pre-Handoff Explorer prefix, 3-arm Static/Gen0/Gen1 -> G2)
    # =========================================================================
    if args.unseen_only is None and best_gen1_reg is not None:
        gen1_loop = V3RepairLoop(
            store=store, artifacts=artifacts, checkpoints=checkpoints, budget=budget, shared_config=shared_cfg, registry=best_gen1_reg
        )
        dev_s_arms: list[ArmEvaluationRecord] = []
        dev_g0_arms: list[ArmEvaluationRecord] = []
        dev_g1_arms: list[ArmEvaluationRecord] = []
        dev_elig_map: dict[str, bool] = {}

        for tid in dev_ids:
            if tid not in all_swe:
                continue
            if not guard.can_reserve("dev_train", Decimal("0.045")):
                print(f"  [BUDGET GUARD] stopping Dev before {tid} to protect Unseen compartment!", flush=True)
                break
            swe = all_swe[tid]
            mat = materialize_swebench_task(swe, args.output_dir / "workspaces", reuse_existing=True)

            r_pre = _safe_reserve("dev_train", Decimal("0.010"))
            prefix_ckpt = static_loop.run_explorer_prefix(
                task_id=tid,
                repo=swe.repo,
                issue_prompt=swe.issue_prompt,
                base_repo_dir=mat.repo_dir,
                explorer_factory=lambda: OpenAIRolePolicy(client, role="explorer"),
                split="val",
                model_config_hash=cfg_llm.model_name,
                python_executable=str(mat.python_executable) if mat.python_executable else None,
                pythonpath_sub=mat.pythonpath_sub,
            )
            guard.settle("dev_train", r_pre, prefix_ckpt.prefix_cost_usd)
            dual_ledger.record_shared_prefix(tid, prefix_ckpt.prefix_cost_usd)
            dev_elig_map[tid] = prefix_ckpt.domain_eligible

            arms_order = ["static", "gen0", "gen1"]
            rng.shuffle(arms_order)
            rmap: dict[str, V3TaskRunOutcome] = {}
            for ak in arms_order:
                lp = static_loop if ak == "static" else (gen0_loop if ak == "gen0" else gen1_loop)
                r_a = _safe_reserve("dev_train", Decimal("0.018"))
                out = lp.run_task(
                    task_id=tid,
                    repo=swe.repo,
                    issue_prompt=swe.issue_prompt,
                    base_repo_dir=mat.repo_dir,
                    explorer_factory=lambda: OpenAIRolePolicy(client, role="explorer"),
                    patcher_factory=lambda: OpenAIRolePolicy(client, role="patcher"),
                    verifier_factory=lambda: OpenAIRolePolicy(client, role="verifier"),
                    repro_llm_client=client,
                    hidden_eval_fn=mat.hidden_eval_fn,
                    split="val",
                    arm_override=f"V3_{ak}",
                    pre_handoff_checkpoint=prefix_ckpt,
                    python_executable=str(mat.python_executable) if mat.python_executable else None,
                    pythonpath_sub=mat.pythonpath_sub,
                )
                guard.settle("dev_train", r_a, to_decimal(f"{out.suffix_cost_usd:.8f}"))
                dual_ledger.record_shared_branch(tid, ak, to_decimal(f"{out.suffix_cost_usd:.8f}"))
                rmap[ak] = out

            dev_s_arms.append(rmap["static"].to_arm_evaluation_record(eligible_override=prefix_ckpt.domain_eligible))
            dev_g0_arms.append(rmap["gen0"].to_arm_evaluation_record(eligible_override=prefix_ckpt.domain_eligible))
            dev_g1_arms.append(rmap["gen1"].to_arm_evaluation_record(eligible_override=prefix_ckpt.domain_eligible))
            dev_rows.append(
                {
                    "task_id": tid,
                    "eligible": prefix_ckpt.domain_eligible,
                    "static": rmap["static"].to_summary_dict(),
                    "gen0": rmap["gen0"].to_summary_dict(),
                    "gen1": rmap["gen1"].to_summary_dict(),
                }
            )
            print(
                f"  [DEV] {tid:24s} S({rmap['static'].resolved}/{rmap['static'].diff_nonempty}/${rmap['static'].cost_usd:.4f}) "
                f"G0({rmap['gen0'].resolved}/{rmap['gen0'].diff_nonempty}/${rmap['gen0'].cost_usd:.4f}) "
                f"G1({rmap['gen1'].resolved}/{rmap['gen1'].diff_nonempty}/fb={rmap['gen1'].fallback_used}/${rmap['gen1'].cost_usd:.4f}) "
                f"dev_phys=${float(dual_ledger.physical_spend_usd):.4f}",
                flush=True,
            )

        g2_decision = evaluate_r2_triplet_promotion(
            dev_s_arms,
            dev_g0_arms,
            dev_g1_arms,
            stage_cfg=G2_FROZEN_R2,
            evo_cfg=EVOLUTION_GATE_FROZEN_R2,
            shared_eligible_by_task=dev_elig_map,
            eligibility_valid=True,
        )
        print(f"[G2 DEV VERDICT] {g2_decision.verdict} (sys={g2_decision.system_verdict}, evo={g2_decision.evolution_verdict})", flush=True)

    # =========================================================================
    # STAGE 4: UNSEEN (16 fresh tasks, 100% independent end-to-end 3-arm -> G3)
    # =========================================================================
    g3_decision: R2TripletDecision | None = None
    g3_boot_s: dict[str, float | None] | None = None
    g3_boot_g0: dict[str, float | None] | None = None
    break_even: float | None = None
    unseen_rows: list[dict[str, Any]] = []

    run_unseen = (
        (not args.dev_only)
        and best_gen1_reg is not None
        and (
            args.unseen_only is not None
            or (g2_decision is not None and (g2_decision.promoted or args.force_unseen_diagnostic))
        )
    )
    if run_unseen and best_gen1_reg is not None:
        gen1_loop = V3RepairLoop(
            store=store, artifacts=artifacts, checkpoints=checkpoints, budget=budget, shared_config=shared_cfg, registry=best_gen1_reg
        )
        u_s_arms: list[ArmEvaluationRecord] = []
        u_g0_arms: list[ArmEvaluationRecord] = []
        u_g1_arms: list[ArmEvaluationRecord] = []

        for tid in unseen_ids:
            if tid not in all_swe:
                continue
            # Reserve full 3-arm independent triplet budget upfront — NEVER run incomplete triplets!
            if not guard.can_reserve("unseen", Decimal("0.054")):
                print(f"  [BUDGET GUARD] halting Unseen before {tid} to prevent incomplete triplet!", flush=True)
                break
            swe = all_swe[tid]
            mat = materialize_swebench_task(swe, args.output_dir / "workspaces", reuse_existing=True)

            arms_order = ["static", "gen0", "gen1"]
            rng.shuffle(arms_order)
            rmap = {}
            for ak in arms_order:
                lp = static_loop if ak == "static" else (gen0_loop if ak == "gen0" else gen1_loop)
                r_u = _safe_reserve("unseen", Decimal("0.018"))
                out = lp.run_task(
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
                    arm_override=f"V3_{ak}",
                    pre_handoff_checkpoint=None,  # 100% independent end-to-end on Unseen!
                    python_executable=str(mat.python_executable) if mat.python_executable else None,
                    pythonpath_sub=mat.pythonpath_sub,
                )
                guard.settle("unseen", r_u, to_decimal(f"{out.cost_usd:.8f}"))
                dual_ledger.record_independent_arm(tid, ak, to_decimal(f"{out.cost_usd:.8f}"))
                rmap[ak] = out

            u_s_arms.append(rmap["static"].to_arm_evaluation_record())
            u_g0_arms.append(rmap["gen0"].to_arm_evaluation_record())
            u_g1_arms.append(rmap["gen1"].to_arm_evaluation_record())
            unseen_rows.append(
                {
                    "task_id": tid,
                    "static": rmap["static"].to_summary_dict(),
                    "gen0": rmap["gen0"].to_summary_dict(),
                    "gen1": rmap["gen1"].to_summary_dict(),
                }
            )
            print(
                f"  [UNSEEN] {tid:24s} S({rmap['static'].resolved}/${rmap['static'].cost_usd:.4f}) "
                f"G0({rmap['gen0'].resolved}/${rmap['gen0'].cost_usd:.4f}) "
                f"G1({rmap['gen1'].resolved}/${rmap['gen1'].cost_usd:.4f}) phys=${float(dual_ledger.physical_spend_usd):.4f}",
                flush=True,
            )

        g3_decision = evaluate_r2_triplet_promotion(
            u_s_arms,
            u_g0_arms,
            u_g1_arms,
            stage_cfg=G3_FROZEN_R2,
            evo_cfg=EVOLUTION_GATE_FROZEN_R2,
            eligibility_valid=False,  # Independent end-to-end Unseen -> diagnostic_only
        )
        if u_s_arms:
            g3_boot_s = paired_bootstrap_cost_ratio_ci(
                [float(a.cost_usd if a.solved else max(a.cost_usd, b.cost_usd)) for a, b in zip(u_g1_arms, u_s_arms)],
                [float(b.cost_usd) for b in u_s_arms],
                n_replicates=10_000,
                seed=SEED,
            )
            g3_boot_g0 = paired_bootstrap_cost_ratio_ci(
                [float(a.cost_usd if a.solved else max(a.cost_usd, b.cost_usd)) for a, b in zip(u_g1_arms, u_g0_arms)],
                [float(b.cost_usd) for b in u_g0_arms],
                n_replicates=10_000,
                seed=SEED,
            )
            evo_offline_cost = float(guard.spent_by_stage["dev_train"] + guard.spent_by_stage["proposer"])
            mean_s = sum(float(a.cost_usd) for a in u_s_arms) / len(u_s_arms)
            mean_g1 = sum(float(a.cost_usd) for a in u_g1_arms) / len(u_g1_arms)
            break_even = compute_break_even_tasks(evo_offline_cost, mean_s, mean_g1)

    report = {
        "version": "v3_phase2_r2_frozen",
        "split_manifest": manifest_info,
        "gen0_registry_hash": gen0_reg.registry_hash,
        "gen1_registry_hash": best_gen1_reg.registry_hash if best_gen1_reg else None,
        "gen1_skills": [
            {"skill_id": s.skill_id, "level": s.level, "program_hash": s.program_hash, "parent_hash": s.parent_hash, "program": s.program.model_dump()}
            for s in (best_gen1_reg.skills if best_gen1_reg else [])
        ],
        "dual_ledger": dual_ledger.summary(),
        "g1_audit": g1_audit,
        "g2_decision": g2_decision.to_json_dict() if g2_decision else None,
        "g3_decision": g3_decision.to_json_dict() if g3_decision else None,
        "g3_bootstrap_guarded_vs_static": g3_boot_s,
        "g3_bootstrap_guarded_vs_gen0": g3_boot_g0,
        "break_even_tasks": break_even,
        "dev_rows": dev_rows,
        "unseen_rows": unseen_rows,
    }
    (args.output_dir / "phase2_r2_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.output_dir / "phase2_r2_summary.md").write_text(
        _format_triplet_report_md(
            manifest_info=manifest_info,
            gen0_reg=gen0_reg,
            gen1_reg=best_gen1_reg,
            dual_ledger=dual_ledger,
            g2_decision=g2_decision,
            g3_decision=g3_decision,
            g3_bootstrap_vs_static=g3_boot_s,
            g3_bootstrap_vs_gen0=g3_boot_g0,
            break_even=break_even,
            unseen_rows=unseen_rows,
        ),
        encoding="utf-8",
    )
    print(f"[PHASE 2 R2 DONE] physical_spend=${float(dual_ledger.physical_spend_usd):.5f} g2={g2_decision.verdict if g2_decision else None} g3={g3_decision.verdict if g3_decision else None}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
