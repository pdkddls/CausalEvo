from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from causalevo.memory.store import SQLiteStore
from causalevo.runtime.checkpoint import CheckpointManager, compute_workspace_fingerprint
from causalevo.runtime.sandbox import LocalSubprocessSandbox
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


@dataclass
class ConformanceCheckResult:
    name: str
    passed: bool
    detail: str


@dataclass
class ConformanceReport:
    all_passed: bool
    checks: list[ConformanceCheckResult]
    iterations: int
    restore_ms_p50: float
    restore_ms_p95: float
    restore_ms_samples: list[float]
    non_recoverable_boundaries: list[str]


def _git(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True
    )
    return proc.stdout.rstrip("\r\n")


def _create_sample_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(["init"], repo_dir)
    _git(["config", "user.email", "conformance@causalevo.local"], repo_dir)
    _git(["config", "user.name", "CausalEvo Conformance"], repo_dir)

    (repo_dir / ".gitignore").write_text("*.ignored\n.local_cache/\n__pycache__/\n.pytest_cache/\n", encoding="utf-8")
    (repo_dir / "src").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "src" / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b  # intentional bug\n",
        encoding="utf-8",
    )
    (repo_dir / "src" / "helper.py").write_text("TAG = 'v1'\n", encoding="utf-8")
    (repo_dir / "src" / "obsolete.py").write_text("OLD = True\n", encoding="utf-8")
    (repo_dir / "tests" / "test_calc.py").write_text(
        "from src.calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    _git(["add", "."], repo_dir)
    _git(["commit", "-m", "initial buggy repo"], repo_dir)


def _percentile(samples: list[float], p: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, math.ceil((p / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def run_snapshot_conformance_suite(*, iterations: int = 5) -> ConformanceReport:
    """Zero-LLM Snapshot Conformance Test covering all 9 P0-2 state recovery invariants."""
    checks: list[ConformanceCheckResult] = []
    restore_latencies: list[float] = []

    with tempfile.TemporaryDirectory(prefix="causalevo_conf_") as root_str:
        root = Path(root_str)
        repo = root / "repo"
        _create_sample_repo(repo)

        store = SQLiteStore(root / "state.db")
        artifacts = ContentAddressedArtifactStore(root / "artifacts")
        mgr = CheckpointManager(store, artifacts, root / "branches", image_digest=f"local-py-{sys.version_info.major}.{sys.version_info.minor}")

        # Construct rich pre-action state S_{t-1}:
        # 1. Tracked staged modification (helper.py)
        (repo / "src" / "helper.py").write_text("TAG = 'v2_staged'\n", encoding="utf-8")
        _git(["add", "src/helper.py"], repo)

        # 2. Tracked unstaged modification (calc.py partially edited, still buggy)
        (repo / "src" / "calc.py").write_text(
            "def add(a: int, b: int) -> int:\n    return a + b + 1  # unstaged wrong attempt\n",
            encoding="utf-8",
        )

        # 3. Tracked deletion (obsolete.py deleted unstaged)
        (repo / "src" / "obsolete.py").unlink()

        # 4. Untracked new file (notes/repro.py)
        (repo / "notes").mkdir()
        (repo / "notes" / "repro.py").write_text("assert 1 + 1 == 2\n", encoding="utf-8")

        # 5. Ignored file (explicitly outside recoverable boundary)
        (repo / "secret.ignored").write_text("should_not_be_captured", encoding="utf-8")

        # 6. Large tool output offloaded to content-addressed artifact store
        big_log = "\n".join(f"trace line {i}: value={i*i}" for i in range(400))
        _, art_handle = artifacts.offload_if_large(big_log, max_chars=500)
        assert art_handle is not None

        # Record real git status & fingerprint BEFORE checkpoint capture
        pre_status = _git(["status", "--porcelain"], repo)
        pre_fp = compute_workspace_fingerprint(repo)
        pre_sb = LocalSubprocessSandbox(repo)
        pre_pytest = pre_sb.execute(f'"{sys.executable}" -m pytest -q')

        # Capture S_{t-1}
        ckpt = mgr.capture_pre_action(
            repo_dir=repo,
            run_id="run_conformance",
            step_idx=3,
            role="patcher",
            artifact_hashes=[art_handle.sha256],
            message_prefix=[{"role": "user", "content": "fix add()"}],
            remaining_budget={"remaining_tokens": 90000, "remaining_cost_usd": 0.85},
        )

        # Check 0: Capturing checkpoint must NOT mutate real .git/index
        post_capture_status = _git(["status", "--porcelain"], repo)
        checks.append(
            ConformanceCheckResult(
                name="real_git_index_unmutated",
                passed=(pre_status == post_capture_status),
                detail=f"pre={pre_status!r} vs post={post_capture_status!r}",
            )
        )

        # Simulate destructive action t on parent repo AFTER S_{t-1} was captured!
        (repo / "src" / "calc.py").write_text("BROKEN SYNTAX ((((\n", encoding="utf-8")
        (repo / "notes" / "repro.py").unlink()
        (repo / "pollution.txt").write_text("action_t_side_effect", encoding="utf-8")

        # Restore into Branch A & Branch B (and measure latency over `iterations`)
        branch_a = mgr.restore_to_branch(ckpt.checkpoint_id, branch_name="branch_a")
        restore_latencies.append(branch_a.restore_ms)
        branch_b = mgr.restore_to_branch(ckpt.checkpoint_id, branch_name="branch_b")
        restore_latencies.append(branch_b.restore_ms)

        for idx in range(max(0, iterations - 2)):
            extra = mgr.restore_to_branch(ckpt.checkpoint_id, branch_name=f"bench_{idx}")
            restore_latencies.append(extra.restore_ms)
            extra.cleanup()

        a_dir = branch_a.branch_dir
        b_dir = branch_b.branch_dir

        # Check 1: Unstaged tracked modification restored & full porcelain status matches S_{t-1}
        a_calc = (a_dir / "src" / "calc.py").read_text(encoding="utf-8")
        a_status = _git(["status", "--porcelain"], a_dir)
        checks.append(
            ConformanceCheckResult(
                name="tracked_unstaged_mod_restored",
                passed=("a + b + 1" in a_calc and " M src/calc.py" in a_status and a_status == pre_status),
                detail=f"exact_porcelain_match={a_status == pre_status}, status={a_status!r}",
            )
        )

        # Check 2: Staged tracked modification preserved in BOTH working tree & index
        a_helper = (a_dir / "src" / "helper.py").read_text(encoding="utf-8")
        checks.append(
            ConformanceCheckResult(
                name="tracked_staged_mod_preserved",
                passed=("v2_staged" in a_helper and "M  src/helper.py" in a_status),
                detail=f"status={a_status!r}",
            )
        )

        # Check 3: Untracked new file restored byte-for-byte
        a_repro = a_dir / "notes" / "repro.py"
        checks.append(
            ConformanceCheckResult(
                name="untracked_new_file_restored",
                passed=(a_repro.exists() and a_repro.read_text(encoding="utf-8") == "assert 1 + 1 == 2\n"),
                detail=f"exists={a_repro.exists()}",
            )
        )

        # Check 4: Deleted file stays deleted & post-checkpoint pollution absent
        checks.append(
            ConformanceCheckResult(
                name="deleted_file_and_pre_action_timing",
                passed=(
                    not (a_dir / "src" / "obsolete.py").exists()
                    and not (a_dir / "pollution.txt").exists()
                ),
                detail="obsolete.py absent & action_t pollution absent (true S_{t-1})",
            )
        )

        # Check 5: Ignored file explicitly NOT captured (boundary matches contract)
        checks.append(
            ConformanceCheckResult(
                name="ignored_file_boundary_respected",
                passed=(not (a_dir / "secret.ignored").exists()),
                detail="ignored file excluded per non_recoverable_boundaries",
            )
        )

        # Check 6: Full workspace SHA-256 fingerprint identical before vs restored
        a_fp = compute_workspace_fingerprint(a_dir)
        checks.append(
            ConformanceCheckResult(
                name="workspace_sha256_fingerprint_exact_match",
                passed=(pre_fp == a_fp),
                detail=f"files={len(a_fp)} matched={pre_fp == a_fp}",
            )
        )

        # Check 7: Content-addressed tool output artifact readable after fork
        re_read = artifacts.read_lines(art_handle.sha256, 1, 3)
        checks.append(
            ConformanceCheckResult(
                name="artifact_handle_readable_after_fork",
                passed=("trace line 0: value=0" in re_read and "trace line 2: value=4" in re_read),
                detail=f"sha256={art_handle.sha256[:12]}",
            )
        )

        # Check 8: Branch A vs Branch B complete isolation + deterministic test replay
        # Fix the bug ONLY in Branch A; leave Branch B untouched
        (a_dir / "src" / "calc.py").write_text(
            "def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8"
        )
        sb_a = LocalSubprocessSandbox(a_dir)
        sb_b = LocalSubprocessSandbox(b_dir)
        res_a = sb_a.execute(f'"{sys.executable}" -m pytest -q')
        res_b = sb_b.execute(f'"{sys.executable}" -m pytest -q')
        checks.append(
            ConformanceCheckResult(
                name="branch_isolation_and_test_consistency",
                passed=(
                    res_a.returncode == 0
                    and res_b.returncode == pre_pytest.returncode
                    and res_b.returncode != 0
                    and "a + b + 1" in (b_dir / "src" / "calc.py").read_text(encoding="utf-8")
                ),
                detail=f"pre_rc={pre_pytest.returncode}, branch_a_fixed_rc={res_a.returncode}, branch_b_isolated_rc={res_b.returncode}",
            )
        )

        # Check 9: Docker-mountable self-contained git objects (no host alternates) + nested fork
        alternates_file = a_dir / ".git" / "objects" / "info" / "alternates"
        nested_ckpt = mgr.capture_pre_action(
            repo_dir=a_dir,
            run_id="run_conformance_nested",
            step_idx=4,
            role="verifier",
            parent_checkpoint_id=ckpt.checkpoint_id,
        )
        branch_c = mgr.restore_to_branch(nested_ckpt.checkpoint_id, branch_name="branch_c_nested")
        c_fixed = "return a + b\n" in (branch_c.branch_dir / "src" / "calc.py").read_text(encoding="utf-8")
        c_no_alt = not (branch_c.branch_dir / ".git" / "objects" / "info" / "alternates").exists()
        checks.append(
            ConformanceCheckResult(
                name="docker_self_contained_and_nested_fork",
                passed=(not alternates_file.exists() and c_fixed and c_no_alt),
                detail=f"no_host_alternates={not alternates_file.exists()}, nested_fork_ok={c_fixed and c_no_alt}",
            )
        )

        branch_c.cleanup()
        branch_a.cleanup()
        branch_b.cleanup()

        return ConformanceReport(
            all_passed=all(c.passed for c in checks),
            checks=checks,
            iterations=len(restore_latencies),
            restore_ms_p50=round(statistics.median(restore_latencies), 2),
            restore_ms_p95=_percentile(restore_latencies, 95.0),
            restore_ms_samples=restore_latencies,
            non_recoverable_boundaries=ckpt.non_recoverable_boundaries,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="CausalEvo Zero-LLM Snapshot Conformance Test")
    parser.add_argument("--iterations", type=int, default=7, help="Number of branch restores for P50/P95 timing")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args()

    report = run_snapshot_conformance_suite(iterations=args.iterations)
    if args.json:
        print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
    else:
        status = "PASS" if report.all_passed else "FAIL"
        print(f"=== CausalEvo Snapshot Conformance Test: {status} ===")
        for c in report.checks:
            mark = "[PASS]" if c.passed else "[FAIL]"
            print(f"  {mark} {c.name}: {c.detail}")
        print(
            f"\nRestore latency ({report.iterations} runs): "
            f"P50={report.restore_ms_p50} ms, P95={report.restore_ms_p95} ms"
        )
        print("Non-recoverable boundaries:")
        for b in report.non_recoverable_boundaries:
            print(f"  - {b}")

    raise SystemExit(0 if report.all_passed else 1)


if __name__ == "__main__":
    main()
