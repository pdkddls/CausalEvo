from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from causalevo.core.schemas import BudgetLimits, EvidenceRef, FindingPacket, VerifyVerdict
from causalevo.evaluation.budget import BudgetLedger
from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.context_manager import CompiledContext
from causalevo.runtime.controller import DeterministicController
from causalevo.runtime.role_runner import RoleStepDecision
from causalevo.tracing.artifacts import ContentAddressedArtifactStore
from causalevo.v3.evidence import attach_code_anchors_to_finding, select_code_anchors
from causalevo.v3.gates import (
    CandidateGateBundle,
    GateConfig,
    PairedReplayRecord,
    compute_paired_evaluation_summary,
    evaluate_g1_train,
    evaluate_g2_dev,
    evaluate_g3_and_freeze_registry,
    exact_mcnemar_p_value,
    load_frozen_registry,
    save_frozen_registry,
)
from causalevo.v3.proposer import SkillProposer, save_skill_lineage
from causalevo.v3.repair_loop import V3RepairLoop, V3SharedConfig, replay_attempt2_from_snapshot
from causalevo.v3.skill_dsl import Observation, RegisteredSkill, SkillProgram, SkillRegistry
from causalevo.v3.trace_cards import (
    ContrastiveTraceCard,
    extract_issue_features,
    mine_cards_from_paired_outcomes,
    mine_cards_from_repro_audits,
    render_cards_json_for_proposer,
    select_balanced_cards_for_proposer,
)


def _init_git(repo_dir: Path, files: dict[str, str]) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = repo_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=str(repo_dir), check=True)


def test_trace_cards_mining_from_phase1b_pattern_and_anti_leakage() -> None:
    # Deterministic issue feature extraction
    has_ex, has_nb, kind_exc = extract_issue_features(
        "Running CLI raises uncaught TypeError traceback:\n```python\ncli(['--bad'])\n```",
        ["tests/test_cli.py"],
    )
    assert has_ex is True and has_nb is True and kind_exc == "exception"

    _, _, kind_bnd = extract_issue_features("Duplicate entries and empty string order are not preserved on nested inputs.")
    assert kind_bnd == "boundary"

    _, _, kind_val = extract_issue_features("Function foo(3) should return 6, expected output == 6.")
    assert kind_val == "value"

    # Mine paired Phase 1B-style outcomes
    l2_pairs = [
        {
            "task_id": "sympy__sympy-24066",
            "static": {
                "arm": "V3_Static",
                "fired_skill_id": None,
                "actions_executed": ["set_repair_origin", "force_repro_diff_feedback_to_patcher"],
                "repair_origin": "current_patch",
                "reexplored_turns": 0,
                "diff_nonempty": True,
                "repro_passed": True,
                "hidden_passed": True,
                "cost_usd": 0.007255,
                "tokens": 41132,
                "modified_files": ["a.py", "b.py"],
            },
            "skill": {
                "arm": "V3_Skill_L2",
                "fired_skill_id": "L2_rollback_reexplore_unchanged",
                "actions_executed": [
                    "set_repair_origin",
                    "handoff_to_explorer_with_evidence",
                    "force_repro_diff_feedback_to_patcher",
                ],
                "repair_origin": "base",
                "reexplored_turns": 2,
                "diff_nonempty": True,
                "repro_passed": True,
                "hidden_passed": True,
                "cost_usd": 0.004269,
                "tokens": 22378,
                "modified_files": ["b.py"],
            },
        },
        {
            "task_id": "sphinx-doc__sphinx-10466",
            "static": {
                "arm": "V3_Static",
                "fired_skill_id": None,
                "actions_executed": ["set_repair_origin"],
                "diff_nonempty": True,
                "repro_passed": True,
                "hidden_passed": True,
                "cost_usd": 0.004056,
                "tokens": 29776,
                "modified_files": ["g.py"],
            },
            "skill": {
                "arm": "V3_Skill_L2",
                "fired_skill_id": None,
                "actions_executed": ["set_repair_origin"],
                "diff_nonempty": True,
                "repro_passed": True,
                "hidden_passed": True,
                "cost_usd": 0.003814,
                "tokens": 29644,
                "modified_files": ["g.py"],
            },
        },
        {
            "task_id": "sphinx-doc__sphinx-10435",
            "static": {
                "arm": "V3_Static",
                "fired_skill_id": None,
                "actions_executed": ["set_repair_origin"],
                "diff_nonempty": True,
                "repro_passed": False,
                "hidden_passed": False,
                "cost_usd": 0.005845,
                "tokens": 23659,
                "modified_files": ["l.py"],
            },
            "skill": {
                "arm": "V3_Skill_L2",
                "fired_skill_id": "L2_rollback_reexplore_unchanged",
                "actions_executed": ["set_repair_origin", "handoff_to_explorer_with_evidence"],
                "reexplored_turns": 2,
                "diff_nonempty": True,
                "repro_passed": True,
                "hidden_passed": False,
                "cost_usd": 0.006531,
                "tokens": 27662,
                "modified_files": ["l.py"],
            },
        },
    ]
    l1_pairs = [
        {
            "task_id": "sphinx-doc__sphinx-11445",
            "static": {
                "arm": "V3_Static",
                "fired_skill_id": None,
                "actions_executed": ["select_evidence"],
                "diff_nonempty": True,
                "repro_passed": None,
                "hidden_passed": False,
                "cost_usd": 0.008645,
                "tokens": 51008,
                "modified_files": ["rst.py"],
            },
            "skill": {
                "arm": "V3_Skill_L1",
                "fired_skill_id": "L1_constrain_reads_anchored",
                "actions_executed": ["select_evidence", "constrain_reads"],
                "diff_nonempty": False,
                "repro_passed": None,
                "hidden_passed": False,
                "cost_usd": 0.00574,
                "tokens": 24712,
                "modified_files": [],
            },
        }
    ]
    cards = mine_cards_from_paired_outcomes(l2_pairs, decision_event="REPAIR_READY")
    cards += mine_cards_from_paired_outcomes(l1_pairs, decision_event="HANDOFF_READY")
    tags = {c.task_id: c.contrast_tag for c in cards}
    assert tags["sympy__sympy-24066"] == "SOLVED_EFFICIENCY_GAIN"
    assert tags["sphinx-doc__sphinx-10466"] == "NO_FIRE_PRECISION"
    assert tags["sphinx-doc__sphinx-10435"] == "REPRO_FLIP_ONLY"
    assert tags["sphinx-doc__sphinx-11445"] == "DIFF_HARM_NEGATIVE_TRANSFER"

    # Mine repro strategy delta cards & verify Dev/Test exclusion
    base_aud = [
        {"task_id": "sphinx-doc__sphinx-10466", "repo": "sphinx/sphinx", "category": "MISSED_BAD_PATCH", "base_valid": True, "cost_usd": 0.0009, "tokens": 2000},
        {"task_id": "pylint-dev__pylint-7228", "repo": "pylint/pylint", "category": "MISSED_BAD_PATCH", "base_valid": True, "cost_usd": 0.0010, "tokens": 2100},
        {"task_id": "dev__secret-1", "repo": "dev/repo", "category": "MISSED_BAD_PATCH", "base_valid": True, "cost_usd": 0.0010, "tokens": 2100},
    ]
    alt_aud = [
        {"task_id": "sphinx-doc__sphinx-10466", "repo": "sphinx/sphinx", "category": "VALIDATED_CATCH", "base_valid": True, "cost_usd": 0.0013, "tokens": 2900},
        {"task_id": "pylint-dev__pylint-7228", "repo": "pylint/pylint", "category": "OVERSPEC_OR_WRONG_SPEC", "base_valid": True, "cost_usd": 0.0012, "tokens": 2800},
        {"task_id": "dev__secret-1", "repo": "dev/repo", "category": "VALIDATED_CATCH", "base_valid": True, "cost_usd": 0.0012, "tokens": 2800},
    ]
    rcards = mine_cards_from_repro_audits(
        base_aud,
        alt_aud,
        exclude_task_ids={"dev__secret-1"},
    )
    rtags = {c.task_id: c.contrast_tag for c in rcards}
    assert "dev__secret-1" not in rtags
    assert rtags["sphinx-doc__sphinx-10466"] == "REPRO_NEW_CATCH"
    assert rtags["pylint-dev__pylint-7228"] == "REPRO_OVERSPEC_HARM"

    balanced = select_balanced_cards_for_proposer(cards + rcards, max_cards=5)
    assert len(balanced) == 5
    rendered = render_cards_json_for_proposer(balanced)
    assert "DIFF_HARM_NEGATIVE_TRANSFER" in rendered

    # Anti-leakage guard MUST reject forbidden tokens
    leaky = ContrastiveTraceCard(
        card_id="bad",
        pair_type="same_checkpoint",
        evidence_tier="tier1_counterfactual_pair",
        task_id="t1",
        repo="r",
        decision_event="REPAIR_READY",
        observable_state={"event": "REPAIR_READY"},
        control={},
        intervention={},
        cost_delta_usd=0.0,
        token_delta=0,
        contrast_tag="TIE",
        mechanism_note="contains gold_patch leakage",
    )
    with pytest.raises(ValueError, match="Anti-leakage"):
        render_cards_json_for_proposer([leaky])


def test_proposer_gen0_g0_reachability_and_gen1_feedback_mutation(tmp_path: Path) -> None:
    @dataclass
    class _FakeResp:
        content: str
        input_tokens: int = 400
        cached_input_tokens: int = 0
        output_tokens: int = 250
        reported_cost_usd: float = 0.0008

    gen0_payload = {
        "candidates": [
            # Valid Level-2 skill (matches train_obs)
            {
                "hypothesis": "Rollback + re-explore avoids editing wrong file when signature is unchanged",
                "program": {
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
                },
                "predicted_benefit": "Narrows edits to true root cause and cuts token cost",
                "predicted_harm": "Could lose partial progress if signature changed slightly",
                "falsifiable_prediction": "Should achieve >=20% cost cut with 0 regressions",
            },
            # Invalid G0 candidate (ordered op on bool) -> MUST be rejected
            {
                "hypothesis": "Bad schema",
                "program": {
                    "version": 1,
                    "trigger": "REPAIR_READY",
                    "conditions": [{"field": "target_in_diff", "op": "ge", "value": False}],
                    "actions": [{"op": "set_repair_origin", "origin": "base"}],
                },
            },
            # Valid G0 but unreachable on observed Train states -> MUST be rejected by reachability!
            {
                "hypothesis": "Unreachable",
                "program": {
                    "version": 1,
                    "trigger": "HANDOFF_READY",
                    "conditions": [{"field": "anchor_count", "op": "ge", "value": 15}],
                    "actions": [{"op": "constrain_reads", "max_reads": 1, "scope": "anchors"}],
                },
            },
            # Valid Level-1 candidate (matches train_obs)
            {
                "hypothesis": "Constrain reads on anchored handoffs",
                "program": {
                    "version": 1,
                    "trigger": "HANDOFF_READY",
                    "conditions": [{"field": "anchor_count", "op": "ge", "value": 1}],
                    "actions": [{"op": "constrain_reads", "max_reads": 1, "scope": "anchors"}],
                },
                "predicted_benefit": "Cuts redundant reads",
                "predicted_harm": "Too strict on multi-file issues",
            },
        ]
    }

    class _MockProposerLLM:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> _FakeResp:
            self.calls += 1
            if self.calls == 1:
                return _FakeResp(json.dumps(gen0_payload))
            # Gen-1 returns 1 duplicate (rejected) + 1 tightened guarded child (accepted!)
            parent_l1_prog = gen0_payload["candidates"][3]["program"]
            p_hash = SkillProgram.model_validate(parent_l1_prog).program_hash()
            gen1_payload = {
                "candidates": [
                    {
                        "parent_hash": p_hash,
                        "mutation_rationale": "Exact duplicate test",
                        "hypothesis": "dup",
                        "program": parent_l1_prog,
                    },
                    {
                        "parent_hash": p_hash,
                        "mutation_rationale": "Guard L1 to single-file anchored tasks & relax scope to anchor_files (max_reads=2) to fix sphinx-11445 diff_harm",
                        "hypothesis": "Only constrain reads when candidate_files == 1 and anchor_count >= 1",
                        "program": {
                            "version": 1,
                            "trigger": "HANDOFF_READY",
                            "conditions": [
                                {"field": "anchor_count", "op": "ge", "value": 1},
                                {"field": "candidate_files", "op": "le", "value": 1},
                            ],
                            "actions": [{"op": "constrain_reads", "max_reads": 2, "scope": "anchor_files"}],
                        },
                        "predicted_benefit": "Eliminates diff_harm while keeping token reduction",
                        "predicted_harm": "Narrower activation rate",
                    },
                ]
            }
            return _FakeResp(json.dumps(gen1_payload))

    train_obs = [
        Observation(event="REPAIR_READY", attempt=2, turns_left=6, repro_status="PATCH_FAIL", failure_signature_unchanged=True),
        Observation(event="HANDOFF_READY", attempt=1, turns_left=6, anchor_count=2, candidate_files=1),
    ]
    dummy_card = ContrastiveTraceCard(
        card_id="c1",
        pair_type="same_checkpoint",
        evidence_tier="tier1_counterfactual_pair",
        task_id="sphinx-doc__sphinx-11445",
        repo="sphinx/sphinx",
        decision_event="HANDOFF_READY",
        observable_state={"event": "HANDOFF_READY", "anchor_count": 2, "candidate_files": 3},
        control={"diff_nonempty": True, "resolved": False, "cost_usd": 0.0086},
        intervention={"diff_nonempty": False, "resolved": False, "cost_usd": 0.0057},
        cost_delta_usd=-0.0029,
        token_delta=-26000,
        contrast_tag="DIFF_HARM_NEGATIVE_TRANSFER",
        mechanism_note="Unconditional max_reads=1 caused diff_nonempty True->False",
    )

    proposer = SkillProposer(_MockProposerLLM(), model_name="mock-deepseek")
    b0 = proposer.propose_gen0([dummy_card], train_observations=train_obs, max_candidates=3)
    assert len(b0.accepted_g0) == 2
    assert {c.level for c in b0.accepted_g0} == {1, 2}
    assert {r.stage for r in b0.rejected_g0} == {"G0_SCHEMA_SEMANTIC", "G0_UNREACHABLE"}

    l1_parent = next(c for c in b0.accepted_g0 if c.level == 1)
    b1 = proposer.mutate_gen1(
        [{"parent_skill_id": l1_parent.candidate_id, "parent_hash": l1_parent.program_hash, "g1_status": "REJECTED"}],
        [dummy_card],
        generation=1,
        train_observations=train_obs,
        existing_hashes={c.program_hash for c in b0.accepted_g0},
        max_candidates=2,
    )
    assert len(b1.accepted_g0) == 1
    assert b1.accepted_g0[0].parent_hash == l1_parent.program_hash
    assert b1.accepted_g0[0].generation == 1
    assert any(r.stage == "G0_DUPLICATE" for r in b1.rejected_g0)

    lineage_path = tmp_path / "skill_lineage.json"
    save_skill_lineage(lineage_path, [b0, b1])
    loaded = json.loads(lineage_path.read_text(encoding="utf-8"))
    assert len(loaded) == 2 and loaded[1]["accepted_g0"][0]["parent_hash"] == l1_parent.program_hash


def test_gates_anti_cheat_pareto_strict_modes_and_frozen_registry(tmp_path: Path) -> None:
    assert exact_mcnemar_p_value(5, 0) == 0.0625
    assert exact_mcnemar_p_value(0, 0) == 1.0
    assert exact_mcnemar_p_value(3, 1) == 0.625

    # Anti-cheat 1: sphinx-11445 style diff_harm MUST be rejected even with 43% solved savings elsewhere!
    pairs_diff_harm = [
        PairedReplayRecord(
            task_id="sympy-22456", split="train", fired=True,
            static_resolved=True, skill_resolved=True,
            static_diff_nonempty=True, skill_diff_nonempty=True,
            static_repro_passed=None, skill_repro_passed=None,
            static_cost_usd=0.0070, skill_cost_usd=0.0040,
            static_tokens=52267, skill_tokens=32553,
        ),
        PairedReplayRecord(
            task_id="sphinx-11445", split="train", fired=True,
            static_resolved=False, skill_resolved=False,
            static_diff_nonempty=True, skill_diff_nonempty=False,  # NEGATIVE TRANSFER!
            static_repro_passed=None, skill_repro_passed=None,
            static_cost_usd=0.0086, skill_cost_usd=0.0057,
            static_tokens=51008, skill_tokens=24712,
        ),
    ]
    dec_harm = evaluate_g1_train(pairs_diff_harm, GateConfig(mode="pareto_dual_objective"))
    assert dec_harm.passed is False and dec_harm.status == "REJECTED"
    assert any("anti_cheat_diff_harm" in r for r in dec_harm.reasons)

    # Anti-cheat 2: Saving cost ONLY on failed tasks (both_solved_triggered == 0) MUST be rejected!
    pairs_fail_only = [
        PairedReplayRecord(
            task_id="f1", split="train", fired=True,
            static_resolved=False, skill_resolved=False,
            static_diff_nonempty=True, skill_diff_nonempty=True,
            static_repro_passed=False, skill_repro_passed=False,
            static_cost_usd=0.010, skill_cost_usd=0.004,
            static_tokens=40000, skill_tokens=15000,
        ),
        PairedReplayRecord(
            task_id="f2", split="train", fired=True,
            static_resolved=False, skill_resolved=False,
            static_diff_nonempty=True, skill_diff_nonempty=True,
            static_repro_passed=False, skill_repro_passed=False,
            static_cost_usd=0.010, skill_cost_usd=0.004,
            static_tokens=40000, skill_tokens=15000,
        ),
    ]
    dec_fail = evaluate_g1_train(pairs_fail_only, GateConfig(mode="pareto_dual_objective"))
    assert dec_fail.passed is False and dec_fail.status == "REJECTED"

    # Anti-cheat 3: Cost drop without genuine token drop (cache artifact) MUST be rejected!
    pairs_cache_only = [
        PairedReplayRecord(
            task_id="c1", split="train", fired=True,
            static_resolved=True, skill_resolved=True,
            static_diff_nonempty=True, skill_diff_nonempty=True,
            static_repro_passed=True, skill_repro_passed=True,
            static_cost_usd=0.010, skill_cost_usd=0.006,
            static_tokens=40000, skill_tokens=39000,  # token ratio 0.975 > 0.85!
        ),
        PairedReplayRecord(
            task_id="c2", split="train", fired=True,
            static_resolved=True, skill_resolved=True,
            static_diff_nonempty=True, skill_diff_nonempty=True,
            static_repro_passed=True, skill_repro_passed=True,
            static_cost_usd=0.010, skill_cost_usd=0.006,
            static_tokens=40000, skill_tokens=39000,
        ),
    ]
    assert evaluate_g1_train(pairs_cache_only, GateConfig(mode="pareto_dual_objective")).passed is False

    # Valid Pareto efficiency win: clean 42% cost & 41% token reduction on both_solved triggered pairs!
    pairs_clean_pareto = [
        PairedReplayRecord(
            task_id="tr1", split="train", fired=True,
            static_resolved=True, skill_resolved=True,
            static_diff_nonempty=True, skill_diff_nonempty=True,
            static_repro_passed=True, skill_repro_passed=True,
            static_cost_usd=0.0073, skill_cost_usd=0.0043,
            static_tokens=41132, skill_tokens=22378,
        ),
        PairedReplayRecord(
            task_id="tr2", split="train", fired=True,
            static_resolved=True, skill_resolved=True,
            static_diff_nonempty=True, skill_diff_nonempty=True,
            static_repro_passed=True, skill_repro_passed=True,
            static_cost_usd=0.0070, skill_cost_usd=0.0040,
            static_tokens=52267, skill_tokens=32553,
        ),
    ]
    assert evaluate_g1_train(pairs_clean_pareto, GateConfig(mode="strict_solve_only")).passed is False
    dec_par = evaluate_g1_train(pairs_clean_pareto, GateConfig(mode="pareto_dual_objective"))
    assert dec_par.passed is True and dec_par.status == "PROMOTED_PARETO_EFFICIENCY"

    # Dev overlap leakage MUST raise ValueError
    with pytest.raises(ValueError, match="Split leakage"):
        evaluate_g2_dev(pairs_clean_pareto, train_task_ids={"tr1"}, config=GateConfig())

    # G3 promotion, freeze & reload round-trip
    dev_pairs = [
        PairedReplayRecord(
            task_id="dev1", split="dev", fired=True,
            static_resolved=False, skill_resolved=True,
            static_diff_nonempty=True, skill_diff_nonempty=True,
            static_repro_passed=False, skill_repro_passed=True,
            static_cost_usd=0.008, skill_cost_usd=0.007,
            static_tokens=30000, skill_tokens=26000,
        ),
        PairedReplayRecord(
            task_id="dev2", split="dev", fired=False,
            static_resolved=True, skill_resolved=True,
            static_diff_nonempty=True, skill_diff_nonempty=True,
            static_repro_passed=True, skill_repro_passed=True,
            static_cost_usd=0.005, skill_cost_usd=0.005,
            static_tokens=20000, skill_tokens=20000,
        ),
    ]
    g2_dec = evaluate_g2_dev(dev_pairs, train_task_ids={"tr1", "tr2"}, config=GateConfig())
    assert g2_dec.passed is True and g2_dec.status == "PROMOTED_SOLVE"

    from causalevo.v3.proposer import CandidateSkillProposal

    prog = SkillProgram.model_validate(
        {
            "version": 1,
            "trigger": "REPAIR_READY",
            "conditions": [{"field": "repro_status", "op": "eq", "value": "PATCH_FAIL"}],
            "actions": [{"op": "set_repair_origin", "origin": "base"}],
        }
    )
    cand = CandidateSkillProposal(
        candidate_id="sk_g1_L2_demo",
        generation=1,
        parent_hash="parent_abc",
        hypothesis="rollback",
        program=prog,
        program_hash=prog.program_hash(),
        level=2,
        predicted_benefit="win",
        predicted_harm="none",
    )
    reg, manifest = evaluate_g3_and_freeze_registry(
        [CandidateGateBundle(proposal=cand, g1=dec_par, g2=g2_dec)],
        registry_version="v3-gen1",
        train_task_ids=["tr1", "tr2"],
        dev_task_ids=["dev1", "dev2"],
        proposer_model="mock",
        shared_config_hash="cfg_sha",
    )
    assert len(reg.skills) == 1
    reg_file = tmp_path / "frozen_registry.json"
    save_frozen_registry(reg_file, manifest)
    reloaded, raw_m = load_frozen_registry(reg_file)
    assert reloaded.registry_hash == reg.registry_hash
    assert raw_m["parent_hashes"] == ["parent_abc"]

    # Activation decomposition identity on paired evaluation summary
    summary = compute_paired_evaluation_summary(dev_pairs)
    assert summary["delta_evolution_sr"] == 0.5
    assert summary["activation_decomposition"]["reconstructed_delta"] == 0.5


def test_select_code_anchors_deterministic_ranking() -> None:
    finding = FindingPacket(
        suspected_files=["pkg/a.py", "pkg/b.py"],
        root_cause_hypothesis="bug in calc",
        code_anchors=[
            {"path": "pkg/a.py", "start_line": 1, "end_line": 10, "symbol": "helper", "content_sha256": "1", "snippet": "   1 | x = 1"},
            {"path": "pkg/b.py", "start_line": 5, "end_line": 20, "symbol": "target_fn", "content_sha256": "2", "snippet": "   5 | def target_fn():\n   6 |     return 0"},
        ],
    )
    sel_frame = select_code_anchors(finding, mode="failure_frame", top_k=1, failure_stderr='File "pkg/b.py", line 6, in target_fn')
    assert len(sel_frame.code_anchors) == 1 and sel_frame.code_anchors[0]["path"] == "pkg/b.py"

    sel_def = select_code_anchors(finding, mode="definition", top_k=1)
    assert sel_def.code_anchors[0]["path"] == "pkg/b.py"


def test_end_to_end_empty_registry_equivalence_and_l2_counterfactual_rescue(tmp_path: Path) -> None:
    """Tests BOTH:
      1. Exact Empty-Registry Equivalence (`V3-Static` == `V3-Evo(registry=[])`)
      2. Genuine Level-2 cross-role rollback + Explorer re-localization flipping Static=False -> Evo=True
      3. Direct replay from saved Attempt-1 snapshot reproducing the exact +1 flip!
    """
    base_dir = tmp_path / "base_repo"
    _init_git(
        base_dir,
        {
            "pkg/__init__.py": "",
            "pkg/wrapper.py": "from pkg.helper import compute\n\ndef run(x):\n    return compute(x)\n",
            "pkg/helper.py": "def compute(x):\n    return x + 1\n",
            "tests/test_pkg.py": "from pkg.wrapper import run\n\ndef test_trivial():\n    assert run(1) == 2\n",
        },
    )

    def _hidden_eval(repo_dir: Path) -> bool:
        proc = subprocess.run(
            [sys.executable, "-c", "import sys; sys.path.insert(0, '.'); from pkg.wrapper import run; assert run(4) == 8; assert run(1) == 2"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
        )
        return proc.returncode == 0

    @dataclass
    class _FakeReproResp:
        content: str
        input_tokens: int = 80
        cached_input_tokens: int = 0
        output_tokens: int = 40
        reported_cost_usd: float = 0.0002

    class _MockReproLLM:
        def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> _FakeReproResp:
            return _FakeReproResp(
                json.dumps(
                    {
                        "issue_requirement": "run(4) should return 8",
                        "expected_behavior": "run(4) == 8",
                        "bug_manifests_as": "assertion",
                        "script": (
                            "from pkg.wrapper import run\n"
                            "print('CAUSALEVO_ASSERTION_REACHED')\n"
                            "assert run(4) == 8, f'got {run(4)}'\n"
                        ),
                    }
                )
            )

    class _ExplorerPol:
        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            joined = "\n".join(m["content"] for m in compiled.messages)
            is_reexplore = "Cross-Role Re-Localization" in joined
            if not is_reexplore:
                # Initial Explorer wrongly focuses on decoy wrapper.py
                if local_turn == 0:
                    return RoleStepDecision(
                        thought="read wrapper",
                        tool_name="read_file_lines",
                        tool_args={"path": "pkg/wrapper.py", "start_line": 1, "end_line": 10},
                        input_tokens=50, output_tokens=20, reported_cost_usd=0.0001, model_name="mock",
                    )
                return RoleStepDecision(
                    thought="handoff wrapper",
                    done=True,
                    finding=FindingPacket(
                        suspected_files=["pkg/wrapper.py"],
                        root_cause_hypothesis="Maybe wrapper needs adjustment",
                        evidence=[EvidenceRef(path="pkg/wrapper.py", start_line=1, end_line=4, symbol="run")],
                    ),
                    input_tokens=50, output_tokens=20, reported_cost_usd=0.0001, model_name="mock",
                )
            # Re-localized Explorer inspects true root cause pkg/helper.py!
            if local_turn == 0:
                return RoleStepDecision(
                    thought="read helper",
                    tool_name="read_file_lines",
                    tool_args={"path": "pkg/helper.py", "start_line": 1, "end_line": 10},
                    input_tokens=50, output_tokens=20, reported_cost_usd=0.0001, model_name="mock",
                )
            return RoleStepDecision(
                thought="handoff helper",
                done=True,
                finding=FindingPacket(
                    suspected_files=["pkg/helper.py"],
                    root_cause_hypothesis="compute(x) adds 1 instead of multiplying by 2",
                    evidence=[EvidenceRef(path="pkg/helper.py", start_line=1, end_line=2, symbol="compute")],
                ),
                input_tokens=50, output_tokens=20, reported_cost_usd=0.0001, model_name="mock",
            )

    class _PatcherPol:
        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            joined = "\n".join(m["content"] for m in compiled.messages)
            if local_turn == 0:
                if "pkg/helper.py" in joined and "return x + 1" in joined:
                    # Armed with re-localized helper anchor -> fixes true bug cleanly!
                    return RoleStepDecision(
                        thought="fix helper.compute",
                        tool_name="apply_file_edit",
                        tool_args={"path": "pkg/helper.py", "old_text": "return x + 1", "new_text": "return x * 2"},
                        input_tokens=60, output_tokens=25, reported_cost_usd=0.0001, model_name="mock",
                    )
                # Without helper anchor -> makes cosmetic/wrong edit on decoy wrapper.py
                if "return compute(x) + 0" not in joined:
                    return RoleStepDecision(
                        thought="edit decoy wrapper",
                        tool_name="apply_file_edit",
                        tool_args={"path": "pkg/wrapper.py", "old_text": "return compute(x)", "new_text": "return compute(x) + 0"},
                        input_tokens=60, output_tokens=25, reported_cost_usd=0.0001, model_name="mock",
                    )
            return RoleStepDecision(
                thought="done patch",
                done=True,
                patch_summary="applied edit",
                input_tokens=40, output_tokens=15, reported_cost_usd=0.0001, model_name="mock",
            )

    class _VerifierPol:
        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            if local_turn == 0:
                return RoleStepDecision(
                    thought="run pytest",
                    tool_name="run_pytest",
                    tool_args={"target": "tests/test_pkg.py"},
                    input_tokens=40, output_tokens=15, reported_cost_usd=0.0001, model_name="mock",
                )
            return RoleStepDecision(
                thought="verdict pass",
                done=True,
                verdict=VerifyVerdict(decision="pass", tests_passed=True),
                input_tokens=40, output_tokens=15, reported_cost_usd=0.0001, model_name="mock",
            )

    def _make_loop(name: str, registry: SkillRegistry | None) -> tuple[V3RepairLoop, SQLiteStore, ContentAddressedArtifactStore, CheckpointManager, BudgetLedger]:
        d = tmp_path / name
        st = SQLiteStore(d / "test.db")
        ar = ContentAddressedArtifactStore(d / "artifacts")
        ck = CheckpointManager(st, ar, d / "branches")
        bd = BudgetLedger(st, limits=BudgetLimits(max_cost_usd=1.0, max_tokens=500_000))
        cfg = V3SharedConfig(explorer_turns=3, patcher_attempt1_turns=3, patcher_attempt2_turns=4, verifier_turns=2)
        return V3RepairLoop(store=st, artifacts=ar, checkpoints=ck, budget=bd, shared_config=cfg, registry=registry), st, ar, ck, bd

    # 1. Empty-Registry Equivalence: V3-Static vs V3-Evo(registry=[])
    loop_static, st_s, ar_s, ck_s, bd_s = _make_loop("static", None)
    loop_empty, _, _, _, _ = _make_loop("empty_evo", SkillRegistry([], registry_version="v3-empty"))
    assert loop_static.shared_config_hash == loop_empty.shared_config_hash

    out_static = loop_static.run_task(
        task_id="toy__mul-1",
        repo="toy/pkg",
        issue_prompt="run(4) returns 5 instead of 8",
        base_repo_dir=base_dir,
        explorer_factory=_ExplorerPol,
        patcher_factory=_PatcherPol,
        verifier_factory=_VerifierPol,
        repro_llm_client=_MockReproLLM(),
        hidden_eval_fn=_hidden_eval,
        split="test",
    )
    out_empty = loop_empty.run_task(
        task_id="toy__mul-1",
        repo="toy/pkg",
        issue_prompt="run(4) returns 5 instead of 8",
        base_repo_dir=base_dir,
        explorer_factory=_ExplorerPol,
        patcher_factory=_PatcherPol,
        verifier_factory=_VerifierPol,
        repro_llm_client=_MockReproLLM(),
        hidden_eval_fn=_hidden_eval,
        split="test",
    )
    assert out_static.resolved is False and out_empty.resolved is False
    assert out_static.final_diff == out_empty.final_diff
    assert out_static.attempts == out_empty.attempts == 2
    assert out_static.fired_skills == out_empty.fired_skills == []
    assert [o["event"] for o in out_static.observations_log] == [o["event"] for o in out_empty.observations_log]
    assert out_static.replay_snapshot is not None

    # 2. Promoted Level-2 Skill rescues the task (`V3-Static=False` -> `V3-Evo=True`)!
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
    reg_l2 = SkillRegistry(
        [RegisteredSkill(skill_id="sk_L2_rollback_reexplore", program=l2_prog, level=2, program_hash=l2_prog.program_hash())],
        registry_version="v3-gen1",
    )
    loop_evo, _, _, _, _ = _make_loop("evo_l2", reg_l2)
    assert loop_evo.shared_config_hash == loop_static.shared_config_hash

    out_evo = loop_evo.run_task(
        task_id="toy__mul-1",
        repo="toy/pkg",
        issue_prompt="run(4) returns 5 instead of 8",
        base_repo_dir=base_dir,
        explorer_factory=_ExplorerPol,
        patcher_factory=_PatcherPol,
        verifier_factory=_VerifierPol,
        repro_llm_client=_MockReproLLM(),
        hidden_eval_fn=_hidden_eval,
        split="test",
    )
    assert out_evo.resolved is True
    assert out_evo.attempt2_rescued is True
    assert out_evo.fired_skills == ["sk_L2_rollback_reexplore"]
    assert out_evo.modified_files == ["pkg/helper.py"]  # wrapper.py was cleanly rolled back!
    assert out_evo.repro_final_passed is True

    # 3. Direct snapshot counterfactual replay from Static's Attempt-1 checkpoint reproduces exact +1 flip!
    dummy_proxy = RoleMCPProxy(repo_dir=base_dir, store=st_s, artifacts=ar_s)
    ctrl = DeterministicController(
        store=st_s, artifacts=ar_s, checkpoints=ck_s, budget=bd_s, mcp_proxy=dummy_proxy, repo_dir=base_dir
    )
    rep_static = replay_attempt2_from_snapshot(
        snapshot=out_static.replay_snapshot,
        base_repo_dir=base_dir,
        registry=None,
        arm_name="V3_Static",
        controller=ctrl,
        explorer_factory=_ExplorerPol,
        patcher_factory=_PatcherPol,
        verifier_factory=_VerifierPol,
        hidden_eval_fn=_hidden_eval,
        patcher_max_turns=4,
    )
    rep_evo = replay_attempt2_from_snapshot(
        snapshot=out_static.replay_snapshot,
        base_repo_dir=base_dir,
        registry=reg_l2,
        arm_name="V3_Evo",
        controller=ctrl,
        explorer_factory=_ExplorerPol,
        patcher_factory=_PatcherPol,
        verifier_factory=_VerifierPol,
        hidden_eval_fn=_hidden_eval,
        patcher_max_turns=4,
    )
    assert rep_static.hidden_passed is False
    assert rep_evo.hidden_passed is True
    assert rep_evo.fired_skill_id == "sk_L2_rollback_reexplore"
    assert rep_evo.repair_origin == "base"
    assert rep_evo.reexplored_turns == 2


def test_mid_stage_patch_progress_skill_fires_and_breaks_read_loop(tmp_path: Path) -> None:
    """Verify PATCH_PROGRESS fires mid-Patcher via `on_turn_complete` when Patcher keeps re-reading anchors."""
    base_dir = tmp_path / "base_prog"
    _init_git(base_dir, {"calc.py": "def double(x):\n    return x + 1\n"})

    def _hidden(repo_dir: Path) -> bool:
        proc = subprocess.run(
            [sys.executable, "-c", "import sys; sys.path.insert(0, '.'); import calc; assert calc.double(5) == 10"],
            cwd=str(repo_dir),
            capture_output=True,
        )
        return proc.returncode == 0

    class _Exp:
        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            if local_turn == 0:
                return RoleStepDecision(
                    thought="read", tool_name="read_file_lines",
                    tool_args={"path": "calc.py", "start_line": 1, "end_line": 2},
                )
            return RoleStepDecision(
                thought="done", done=True,
                finding=FindingPacket(
                    suspected_files=["calc.py"],
                    root_cause_hypothesis="wrong op",
                    evidence=[EvidenceRef(path="calc.py", start_line=1, end_line=2, symbol="double")],
                ),
            )

    class _StubbornPatcher:
        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            joined = "\n".join(m["content"] for m in compiled.messages)
            # Only switches to edit once Mid-Stage Edit Mode is injected by PATCH_PROGRESS skill!
            if "Mid-Stage Edit Mode" in joined:
                if "return x * 2" not in joined:
                    return RoleStepDecision(
                        thought="edit now",
                        tool_name="apply_file_edit",
                        tool_args={"path": "calc.py", "old_text": "return x + 1", "new_text": "return x * 2"},
                    )
                return RoleStepDecision(thought="finish", done=True, patch_summary="fixed")
            # Otherwise obsessively re-reads calc.py every turn (classic Z1 zero-edit loop!)
            return RoleStepDecision(
                thought="re-read",
                tool_name="read_file_lines",
                tool_args={"path": "calc.py", "start_line": 1, "end_line": 2},
            )

    class _NoopVer:
        def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
            return RoleStepDecision(thought="stop", done=True, verdict=VerifyVerdict(decision="stop", tests_passed=False))

    prog_skill = SkillProgram.model_validate(
        {
            "version": 1,
            "trigger": "PATCH_PROGRESS",
            "conditions": [
                {"field": "edit_count", "op": "eq", "value": 0},
                {"field": "repeated_read_ratio", "op": "ge", "value": 0.5},
            ],
            "actions": [
                {"op": "constrain_reads", "max_reads": 0, "scope": "anchors"},
                {"op": "request_edit", "mode": "minimal"},
            ],
        }
    )
    reg = SkillRegistry(
        [RegisteredSkill(skill_id="sk_L1_break_reread", program=prog_skill, level=1, program_hash=prog_skill.program_hash())],
        registry_version="v3-prog",
    )

    d = tmp_path / "run_prog"
    st = SQLiteStore(d / "p.db")
    ar = ContentAddressedArtifactStore(d / "a")
    ck = CheckpointManager(st, ar, d / "b")
    bd = BudgetLedger(st, limits=BudgetLimits(max_cost_usd=1.0, max_tokens=500_000))
    cfg = V3SharedConfig(
        explorer_turns=2, patcher_attempt1_turns=4, patcher_attempt2_turns=2, max_patch_attempts=1, enable_verifier_llm=False
    )

    out_static = V3RepairLoop(store=st, artifacts=ar, checkpoints=ck, budget=bd, shared_config=cfg, registry=None).run_task(
        task_id="z1_loop", repo="t/r", issue_prompt="double(5)==10", base_repo_dir=base_dir,
        explorer_factory=_Exp, patcher_factory=_StubbornPatcher, verifier_factory=_NoopVer, hidden_eval_fn=_hidden,
    )
    out_evo = V3RepairLoop(store=st, artifacts=ar, checkpoints=ck, budget=bd, shared_config=cfg, registry=reg).run_task(
        task_id="z1_loop", repo="t/r", issue_prompt="double(5)==10", base_repo_dir=base_dir,
        explorer_factory=_Exp, patcher_factory=_StubbornPatcher, verifier_factory=_NoopVer, hidden_eval_fn=_hidden,
    )
    assert out_static.zero_edit_attempt1 is True and out_static.resolved is False
    assert out_evo.zero_edit_attempt1 is False and out_evo.resolved is True
    assert out_evo.fired_skills == ["sk_L1_break_reread"]
