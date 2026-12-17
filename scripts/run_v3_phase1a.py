from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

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
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager
from causalevo.runtime.llm_policy import OpenAICompatibleChatClient, load_llm_config_from_env
from causalevo.tracing.artifacts import ContentAddressedArtifactStore
from causalevo.v3.evidence import reconstruct_explorer_evidence_from_store
from causalevo.v3.repro_builder import (
    TripartiteAuditResult,
    build_and_calibrate_repro,
    evaluate_repro_tripartite,
)


def _extract_bad_patch_from_run(
    store: SQLiteStore,
    db_root: Path,
    run_id: str,
) -> str:
    """Reconstruct exact final Bad Patch diff from persisted PatchProposal or final pre-verifier checkpoint."""
    steps = store.list_steps(run_id)
    for st in reversed(steps):
        if st.handoff_out and isinstance(st.handoff_out, dict):
            pdiff = str(st.handoff_out.get("patch_diff", "") or "")
            if pdiff.strip():
                return pdiff

    # Fallback: restore final verifier checkpoint from bare vault and read exact `git diff HEAD`
    ckpts = store.list_checkpoints(run_id)
    ver_ckpts = [c for c in ckpts if c.role == "verifier"]
    target_ckpt = ver_ckpts[-1] if ver_ckpts else (ckpts[-1] if ckpts else None)
    if target_ckpt is None:
        return ""
    artifacts = ContentAddressedArtifactStore(db_root / "artifacts")
    cm = CheckpointManager(store, artifacts, db_root / "branches")
    restored = cm.restore_to_branch(target_ckpt.checkpoint_id)
    try:
        proc = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=str(restored.branch_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return proc.stdout if proc.returncode == 0 else ""
    finally:
        restored.cleanup()


def _discover_p1_runs(db_specs: list[tuple[str, Path]]) -> list[tuple[str, Path, str, str, str]]:
    """Find all historical P1_wrong_patch_public_pass B1 runs across v1 & v2 DBs."""
    found: list[tuple[str, Path, str, str, str]] = []
    seen_tasks: set[str] = set()
    for tag, db_path in db_specs:
        if not db_path.exists():
            continue
        st = SQLiteStore(db_path)
        for r in st.list_runs():
            if r.branch_id != "main" or r.resolved or r.task_id in seen_tasks:
                continue
            audits = st.list_mcp_audits(r.run_id)
            edits_ok = sum(1 for a in audits if a.tool_name == "apply_file_edit" and a.succeeded)
            pt_ok = sum(1 for a in audits if a.tool_name == "run_pytest" and a.succeeded)
            pt_fail = sum(1 for a in audits if a.tool_name == "run_pytest" and not a.succeeded)
            if edits_ok > 0 and pt_ok > 0 and pt_fail == 0:
                seen_tasks.add(r.task_id)
                found.append((tag, db_path, r.run_id, r.task_id, r.repo))
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CausalEvo v3 Phase 1A: Tripartite H3 Repro Audit on historical P1 tasks.")
    parser.add_argument("--v1-db", type=Path, default=Path(r"D:\causalevo_data\live_swebench_v2\causalevo_bench.db"))
    parser.add_argument("--v2-db", type=Path, default=Path(r"D:\causalevo_data\live_swebench_v2_fused\causalevo_v2.db"))
    parser.add_argument("--output-dir", type=Path, default=Path(r"D:\causalevo_data\v3_phase1a"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--max-cost-usd", type=float, default=0.20)
    parser.add_argument("--max-tasks", type=int, default=10)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_llm_config_from_env(env_path=args.env_file if args.env_file.exists() else None)
    client = OpenAICompatibleChatClient(cfg)
    ledger_store = SQLiteStore(args.output_dir / "phase1a_ledger.db")
    budget = BudgetLedger(ledger_store, limits=BudgetLimits(max_cost_usd=args.max_cost_usd, max_tokens=500_000))

    p1_runs = _discover_p1_runs([("v1", args.v1_db), ("v2", args.v2_db)])[: args.max_tasks]
    if not p1_runs:
        print("[PHASE 1A ERROR] No historical P1 runs found.", file=sys.stderr)
        return 1

    all_swe = {
        t.task_id: t
        for t in load_verified_swebench_tasks(
            manifest_path=DEFAULT_SWEBENCH_MANIFEST,
            mirror_root=DEFAULT_SWEBENCH_MIRRORS,
            env_root=DEFAULT_SWEBENCH_ENVS,
        )
    }

    print(
        f"[V3 PHASE 1A START] tasks={len(p1_runs)} model={cfg.model_name} hard_cap_usd=${args.max_cost_usd:.4f}",
        flush=True,
    )

    results: list[TripartiteAuditResult] = []
    cum_usd = 0.0
    repro_dir = args.output_dir / "repros"
    repro_dir.mkdir(parents=True, exist_ok=True)

    for idx, (tag, db_path, run_id, task_id, repo) in enumerate(p1_runs, start=1):
        if cum_usd >= args.max_cost_usd:
            print(f"[PHASE 1A STOP-LOSS] spent=${cum_usd:.5f} >= cap=${args.max_cost_usd:.4f}", flush=True)
            break
        swe_task = all_swe.get(task_id)
        if swe_task is None:
            print(f"[SKIP] {task_id} not in verified manifest", flush=True)
            continue

        mat = materialize_swebench_task(swe_task, args.output_dir, reuse_existing=True)
        hist_store = SQLiteStore(db_path)

        # Strictly read-only Explorer evidence on clean Base repo (ZERO Bad/Gold/test_patch leakage!)
        finding, neighbor_tests = reconstruct_explorer_evidence_from_store(
            hist_store, run_id, mat.repo_dir
        )
        bad_patch = _extract_bad_patch_from_run(hist_store, db_path.parent, run_id)
        if not bad_patch.strip():
            print(f"[WARN] {task_id}: could not extract non-empty bad patch diff", flush=True)
            continue

        repro = build_and_calibrate_repro(
            task_id=task_id,
            issue_prompt=swe_task.issue_prompt,
            finding=finding,
            base_repo_dir=mat.repo_dir,
            llm_client=client,
            budget_ledger=budget,
            neighbor_tests=neighbor_tests,
            python_executable=str(mat.python_executable) if mat.python_executable else None,
            pythonpath_sub=mat.pythonpath_sub,
            max_calibration_repairs=1,
        )
        if repro is None:
            res = TripartiteAuditResult(
                task_id=task_id,
                repo=repo,
                category="BASE_INVALID",
                base_valid=False,
                base_status="GENERATION_FAILED",
                bad_patch_status="SKIPPED",
                gold_patch_status="SKIPPED",
                calibration_rounds=0,
                cost_usd=0.0,
                tokens=0,
                script_sha256="",
            )
        else:
            cum_usd += repro.total_cost_usd
            (repro_dir / f"{task_id}.py").write_text(repro.script_code, encoding="utf-8")
            res = evaluate_repro_tripartite(
                repro=repro,
                repo=repo,
                base_repo_dir=mat.repo_dir,
                bad_patch_diff=bad_patch,
                gold_patch_diff=swe_task.gold_patch,
                python_executable=str(mat.python_executable) if mat.python_executable else None,
                pythonpath_sub=mat.pythonpath_sub,
            )

        results.append(res)
        print(
            f"[{idx:2d}/{len(p1_runs)}] {task_id:24s} cat={res.category:22s} "
            f"base={res.base_status:17s} bad={res.bad_patch_status:17s} gold={res.gold_patch_status:10s} "
            f"cal={res.calibration_rounds} usd=${res.cost_usd:.5f} cum=${cum_usd:.5f}",
            flush=True,
        )

    n = len(results)
    n_base_valid = sum(1 for r in results if r.base_valid)
    n_validated_catch = sum(1 for r in results if r.category == "VALIDATED_CATCH")
    n_gold_validated = sum(1 for r in results if r.category in {"VALIDATED_CATCH", "MISSED_BAD_PATCH"})
    n_overspec = sum(1 for r in results if r.category == "OVERSPEC_OR_WRONG_SPEC")

    base_valid_rate = (n_base_valid / float(n)) if n else 0.0
    validated_catch_rate = (n_validated_catch / float(n)) if n else 0.0
    cond_catch_rate = (n_validated_catch / float(n_gold_validated)) if n_gold_validated else None

    if n_base_valid >= 6 and n_validated_catch >= 4:
        verdict = "GO"
    elif n_base_valid >= 3 and n_validated_catch >= 2:
        verdict = "WARNING"
    else:
        verdict = "NO_GO"

    payload = {
        "n_tasks": n,
        "total_cost_usd": round(cum_usd, 6),
        "n_base_valid": n_base_valid,
        "n_gold_validated_repros": n_gold_validated,
        "n_validated_catch": n_validated_catch,
        "n_overspec_or_wrong_spec": n_overspec,
        "base_valid_rate": round(base_valid_rate, 4),
        "validated_catch_rate": round(validated_catch_rate, 4),
        "conditional_catch_rate": round(cond_catch_rate, 4) if cond_catch_rate is not None else None,
        "go_nogo_verdict": verdict,
        "results": [asdict(r) for r in results],
    }
    (args.output_dir / "phase1a_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# CausalEvo v3 Phase 1A — Historical P1 Tripartite Repro Audit (H3)",
        "",
        f"- **Tasks Evaluated**: `{n}` | **Total API Spend**: `${cum_usd:.5f}` (Hard Cap `${args.max_cost_usd:.2f}`)",
        f"- **BaseValidRate**: `{n_base_valid}/{n}` (`{base_valid_rate:.1%}`)",
        f"- **ValidatedCatchRate** (`Base FAIL ∧ Bad FAIL ∧ Gold PASS`): **`{n_validated_catch}/{n}` (`{validated_catch_rate:.1%}`)**",
        f"- **GoldValidatedRepros**: `{n_gold_validated}/{n}` | **Overspec/WrongSpec**: `{n_overspec}/{n}`",
        f"- **Phase 1A Go/No-Go Verdict**: **`{verdict}`** (Go: Base≥6/10 & Catch≥4/10)",
        "",
        "| Task | Repo | Category | Base | Bad Patch | Gold Patch | Cal Rounds | Cost |",
        "|---|---|---|---|---|---|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r.task_id}` | `{r.repo}` | **{r.category}** | `{r.base_status}` | "
            f"`{r.bad_patch_status}` | `{r.gold_patch_status}` | {r.calibration_rounds} | `${r.cost_usd:.5f}` |"
        )
    (args.output_dir / "phase1a_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"\n[PHASE 1A DONE] BaseValid={n_base_valid}/{n} ({base_valid_rate:.1%}) | "
        f"ValidatedCatch={n_validated_catch}/{n} ({validated_catch_rate:.1%}) | "
        f"Overspec={n_overspec}/{n} | Verdict={verdict} | Spend=${cum_usd:.5f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
