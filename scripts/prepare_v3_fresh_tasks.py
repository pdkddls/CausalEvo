from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causalevo.evaluation.swebench_suite import (
    DEFAULT_SWEBENCH_ENVS,
    DEFAULT_SWEBENCH_MANIFEST,
    DEFAULT_SWEBENCH_MIRRORS,
    SWEBenchTask,
    _REPO_ENV_SLUG,
    _build_swebench_pytest_cmd,
    _extract_commit_via_archive,
    _handle_remove_readonly,
    _init_single_commit_repo,
)

_DIFF_FILE_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$", re.MULTILINE)


def _extract_test_files(test_patch: str) -> list[str]:
    files: list[str] = []
    for m in _DIFF_FILE_RE.finditer(test_patch or ""):
        p = m.group(2).strip()
        if p and p not in files:
            files.append(p)
    return files


def _parse_json_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            pass
    return []


def _pythonpath_sub_for_repo(repo_dir: Path) -> str:
    return "src" if (repo_dir / "src").is_dir() else "."


def _verify_one_task(
    row: dict[str, Any],
    *,
    mirror_root: Path,
    env_root: Path,
    tmp_root: Path,
    timeout_seconds: float = 30.0,
) -> tuple[dict[str, Any] | None, str]:
    repo = str(row["repo"])
    iid = str(row["instance_id"])
    slug = _REPO_ENV_SLUG.get(repo)
    if not slug:
        return None, "unknown_repo"
    mirror_path = mirror_root / f"{repo.replace('/', '__')}.git"
    py_exe = env_root / slug / "Scripts" / "python.exe"
    if not mirror_path.exists() or not py_exe.exists():
        return None, "missing_mirror_or_env"

    f2p = _parse_json_list(row.get("FAIL_TO_PASS") or row.get("fail_to_pass"))
    p2p = _parse_json_list(row.get("PASS_TO_PASS") or row.get("pass_to_pass"))
    test_patch = str(row.get("test_patch") or "")
    gold_patch = str(row.get("patch") or "")
    test_files = _extract_test_files(test_patch)
    if not f2p or not test_patch.strip() or not gold_patch.strip():
        return None, "missing_fields"

    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"gv_{iid[:16]}_", dir=str(tmp_root)) as tmp:
        repo_dir = Path(tmp) / "repo"
        t_extract = time.perf_counter()
        try:
            _extract_commit_via_archive(mirror_path, str(row["base_commit"]), repo_dir)
            # Only `git init` is needed for `git apply`; skip 3k-file git commit during fast verification!
            subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
            subprocess.run(["git", "config", "core.autocrlf", "false"], cwd=str(repo_dir), check=True)
        except Exception as exc:
            return None, f"extract_err:{type(exc).__name__}"
        write_tree_ms = round((time.perf_counter() - t_extract) * 1000.0, 2)

        pp_sub = _pythonpath_sub_for_repo(repo_dir)
        task_obj = SWEBenchTask(
            task_id=iid,
            repo=repo,
            split="heldout",
            base_commit=str(row["base_commit"]),
            issue_prompt=str(row.get("problem_statement") or ""),
            test_patch=test_patch,
            fail_to_pass=tuple(f2p),
            test_files=tuple(test_files),
            pythonpath_sub=pp_sub,
            mirror_path=mirror_path,
            python_executable=py_exe,
            gold_patch=gold_patch,
        )
        cmd = _build_swebench_pytest_cmd(task_obj)

        env = os.environ.copy()
        pp = str((repo_dir / pp_sub).resolve())
        env["PYTHONPATH"] = pp + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONIOENCODING"] = "utf-8"

        # 1. Apply test_patch on clean Base -> MUST FAIL (rc != 0)
        ap_test = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            input=test_patch.encode("utf-8"),
            cwd=str(repo_dir),
            capture_output=True,
            check=False,
        )
        if ap_test.returncode != 0:
            return None, "test_patch_apply_fail"
        t0 = time.perf_counter()
        try:
            p_base = subprocess.run(cmd, cwd=str(repo_dir), env=env, capture_output=True, text=True, timeout=timeout_seconds, check=False)
        except subprocess.TimeoutExpired:
            return None, "base_timeout"
        pre_secs = round(time.perf_counter() - t0, 2)
        if p_base.returncode == 0:
            return None, "base_already_passed"

        # 2. Apply gold_patch on top -> MUST PASS (rc == 0)
        ap_gold = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            input=gold_patch.encode("utf-8"),
            cwd=str(repo_dir),
            capture_output=True,
            check=False,
        )
        if ap_gold.returncode != 0:
            return None, "gold_patch_apply_fail"
        t1 = time.perf_counter()
        try:
            p_gold = subprocess.run(cmd, cwd=str(repo_dir), env=env, capture_output=True, text=True, timeout=timeout_seconds, check=False)
        except subprocess.TimeoutExpired:
            return None, "gold_timeout"
        post_secs = round(time.perf_counter() - t1, 2)
        if p_gold.returncode != 0:
            tail = ((p_gold.stdout or "") + "\n" + (p_gold.stderr or "")).strip().splitlines()
            hint = tail[-1][:90] if tail else f"rc={p_gold.returncode}"
            return None, f"gold_fail:{hint}"

        return {
            "instance_id": iid,
            "repo": repo,
            "source_dataset": str(row.get("_source_dataset") or row.get("source_dataset") or ""),
            "created_at": str(row.get("created_at") or ""),
            "base_commit": str(row["base_commit"]),
            "problem_statement": str(row.get("problem_statement") or ""),
            "hints_text": str(row.get("hints_text") or ""),
            "patch": gold_patch,
            "test_patch": test_patch,
            "fail_to_pass": f2p,
            "pass_to_pass": p2p,
            "test_files": test_files,
            "pythonpath_sub": pp_sub,
            "pre_fail_seconds": pre_secs,
            "post_pass_seconds": post_secs,
            "write_tree_ms": write_tree_ms,
        }, "ok"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gold-verify untouched SWE-bench tasks locally ($0 API cost).")
    parser.add_argument("--raw-tasks", type=Path, default=Path(r"D:\causalevo_data\swebench_cache\pure_python_tasks.json"))
    parser.add_argument("--out-fresh", type=Path, default=Path(r"D:\causalevo_data\swebench_cache\verified_windows_tasks_v3_fresh.json"))
    parser.add_argument("--out-merged", type=Path, default=Path(r"D:\causalevo_data\swebench_cache\verified_windows_tasks_v3_all.json"))
    parser.add_argument("--max-per-repo", type=int, default=8)
    parser.add_argument("--append-repo", type=str, default="", help="Append additional verified tasks for a single repo onto existing --out-fresh.")
    args = parser.parse_args(argv)

    used: set[str] = set()
    for dbp in [
        Path(r"D:\causalevo_data\live_swebench_v2\causalevo_bench.db"),
        Path(r"D:\causalevo_data\live_swebench_v2_fused\causalevo_v2.db"),
    ]:
        if dbp.exists():
            used.update(r[0] for r in sqlite3.connect(dbp).execute("select distinct task_id from runs"))

    existing_verified = json.loads(DEFAULT_SWEBENCH_MANIFEST.read_text(encoding="utf-8"))
    used.update(r["instance_id"] for r in existing_verified)

    verified_fresh: list[dict[str, Any]] = []
    if args.append_repo and args.out_fresh.exists():
        verified_fresh = json.loads(args.out_fresh.read_text(encoding="utf-8"))
        used.update(r["instance_id"] for r in verified_fresh)

    raw = json.loads(args.raw_tasks.read_text(encoding="utf-8"))
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for r in raw:
        repo = str(r["repo"])
        if r["instance_id"] in used or "pytest" in repo:
            continue
        by_repo.setdefault(repo, []).append(r)

    # Prefer higher-repairability repos first (flask, pylint, requests, sphinx, sympy)
    repo_order = (
        [args.append_repo]
        if args.append_repo
        else ["pallets/flask", "pylint-dev/pylint", "psf/requests", "sphinx-doc/sphinx", "sympy/sympy"]
    )
    counts: Counter[str] = Counter()

    tmp_root = Path(r"D:\causalevo_data\_tmp_gv")
    for repo in repo_order:
        cands = by_repo.get(repo, [])
        print(f"\n[GOLD-VERIFY] {repo}: {len(cands)} untouched candidates (target <= {args.max_per_repo})", flush=True)
        for row in cands[: max(args.max_per_repo * 3, 12)]:
            if counts[repo] >= args.max_per_repo:
                break
            iid = row["instance_id"]
            res, reason = _verify_one_task(
                row,
                mirror_root=DEFAULT_SWEBENCH_MIRRORS,
                env_root=DEFAULT_SWEBENCH_ENVS,
                tmp_root=tmp_root,
            )
            if res is not None:
                verified_fresh.append(res)
                counts[repo] += 1
                print(
                    f"  [OK] {iid:28s} pre={res['pre_fail_seconds']:.1f}s post={res['post_pass_seconds']:.1f}s ({counts[repo]}/{args.max_per_repo})",
                    flush=True,
                )
            else:
                print(f"  [SKIP] {iid:28s} reason={reason}", flush=True)

    args.out_fresh.parent.mkdir(parents=True, exist_ok=True)
    args.out_fresh.write_text(json.dumps(verified_fresh, indent=2, ensure_ascii=False), encoding="utf-8")
    merged = existing_verified + verified_fresh
    args.out_merged.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] fresh_verified={len(verified_fresh)} counts={dict(counts)} merged_total={len(merged)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
