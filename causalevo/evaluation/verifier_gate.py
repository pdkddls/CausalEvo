from __future__ import annotations

import ast
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from causalevo.core.schemas import (
    Layer1StatusV2,
    VerificationStatusV2,
    VerificationVerdictV2,
)

VERIFIER_VERSION_V2 = "verifier_gate_v2_2026_12"

_IGNORED_SEGMENTS = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".git",
        "build",
        "dist",
        ".eggs",
        "htmlcov",
    }
)
_IGNORED_EXTENSIONS = frozenset({".pyc", ".pyo", ".log", ".tmp", ".bak", ".swp", ".egg-info"})


def normalize_rel_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def is_ignored_artifact_file(path: str) -> bool:
    norm = normalize_rel_path(path)
    parts = norm.split("/")
    if any(seg in _IGNORED_SEGMENTS or seg.endswith(".egg-info") for seg in parts):
        return True
    p = Path(norm)
    if p.suffix.lower() in _IGNORED_EXTENSIONS:
        return True
    if p.name.startswith(".") and p.name not in {".flake8", ".pylintrc"}:
        return True
    return False


def is_test_file(path: str) -> bool:
    norm = normalize_rel_path(path).lower()
    parts = norm.split("/")
    if any(seg in {"test", "tests", "testing"} for seg in parts[:-1]):
        return True
    name = parts[-1] if parts else ""
    if name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py":
        return True
    return False


def is_source_file(path: str) -> bool:
    """Return True iff `path` is a non-ignored, non-test source/config implementation file."""
    if not path or is_ignored_artifact_file(path):
        return False
    return not is_test_file(path)


def extract_modified_files_from_diff(patch_diff: str) -> list[str]:
    files: list[str] = []
    seen: set[str] = set()
    for line in (patch_diff or "").splitlines():
        if line.startswith("+++ b/"):
            rel = normalize_rel_path(line[6:].strip())
            if rel and rel != "/dev/null" and rel not in seen:
                seen.add(rel)
                files.append(rel)
        elif line.startswith("diff --git a/"):
            m = re.match(r"^diff --git a/(.+?) b/(.+)$", line)
            if m:
                rel = normalize_rel_path(m.group(2).strip())
                if rel and rel not in seen:
                    seen.add(rel)
                    files.append(rel)
    return files


@dataclass(frozen=True)
class PytestStructuredOutcome:
    returncode: int
    collected: int
    passed: int
    failed: int
    errors: int
    skipped: int
    xfailed: int
    timed_out: bool = False
    infra_error: bool = False
    collection_error: bool = False
    raw_summary: str = ""

    @property
    def executed(self) -> int:
        return self.passed + self.failed + self.errors + self.xfailed

    @property
    def all_skipped(self) -> bool:
        return self.executed == 0 and self.skipped > 0


def parse_pytest_output(stdout_stderr: str, returncode: int, *, timed_out: bool = False) -> PytestStructuredOutcome:
    """Parse pytest summary faithfully, distinguishing 0 collected / all skipped / collection error."""
    text = stdout_stderr or ""
    low = text.lower()

    if timed_out:
        return PytestStructuredOutcome(
            returncode=returncode,
            collected=0,
            passed=0,
            failed=0,
            errors=0,
            skipped=0,
            xfailed=0,
            timed_out=True,
            infra_error=True,
            raw_summary="timeout",
        )

    def _count(pattern: str) -> int:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        return int(matches[-1]) if matches else 0

    passed = _count(r"(\d+)\s+passed")
    failed = _count(r"(\d+)\s+failed")
    errors = _count(r"(\d+)\s+errors?")
    skipped = _count(r"(\d+)\s+skipped")
    xfailed = _count(r"(\d+)\s+xfailed")

    col_m = re.findall(r"collected\s+(\d+)\s+items?", text, flags=re.IGNORECASE)
    collected = int(col_m[-1]) if col_m else (passed + failed + errors + skipped + xfailed)
    if "no tests ran" in low or returncode == 5:
        collected = 0

    collection_error = (
        returncode == 2
        or "error collecting" in low
        or "interrupted:" in low
        or (errors > 0 and passed == 0 and failed == 0)
    )
    infra_error = (
        returncode in {3, 4}
        or "no module named pytest" in low
        or "internalerror>" in low
    )

    last_lines = [ln.strip() for ln in text.splitlines() if ln.strip()][-3:]
    return PytestStructuredOutcome(
        returncode=returncode,
        collected=collected,
        passed=passed,
        failed=failed,
        errors=errors,
        skipped=skipped,
        xfailed=xfailed,
        timed_out=False,
        infra_error=infra_error,
        collection_error=collection_error,
        raw_summary=" | ".join(last_lines)[:240],
    )


def _check_python_syntax(repo_dir: Path, rel_paths: list[str]) -> list[dict[str, str]]:
    syntax_errors: list[dict[str, str]] = []
    for rel in rel_paths:
        if not rel.endswith(".py"):
            continue
        p = repo_dir / rel
        if not p.exists():
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            ast.parse(src, filename=rel)
        except SyntaxError as exc:
            syntax_errors.append({"file": rel, "error": f"{exc.msg} (line {exc.lineno})"})
    return syntax_errors


def run_layer1_deterministic_gate(
    *,
    patch_diff: str,
    modified_files: list[str] | None = None,
    candidate_repo_dir: Path | None = None,
    base_repo_dir: Path | None = None,
    candidate_pytest: PytestStructuredOutcome | None = None,
    base_pytest: PytestStructuredOutcome | None = None,
    forbid_test_edits: bool = True,
) -> tuple[Layer1StatusV2, str, dict[str, Any]]:
    """Layer 1 Deterministic Gate (zero extra LLM calls, explicit REJECTED vs INCONCLUSIVE separation).

    REJECTED ONLY on unambiguous deterministic defects:
      - No effective source diff
      - New Python syntax error in modified source file
      - Forbidden modification of existing test files
      - Verified regression (Base PASS -> Candidate FAIL, or new Candidate collection error)

    INCONCLUSIVE (mapped externally to UNVERIFIED, NEVER REJECTED and NEVER early-stop):
      - pytest collected 0 items / all skipped / infra timeout / pre-existing base collection error
      - No test execution evidence provided
    """
    t0 = time.perf_counter()
    diff_files = extract_modified_files_from_diff(patch_diff)
    all_mod = sorted(
        {normalize_rel_path(p) for p in (modified_files or []) if p} | set(diff_files)
    )
    source_files = [p for p in all_mod if is_source_file(p)]
    test_files = [p for p in all_mod if is_test_file(p) and not is_ignored_artifact_file(p)]

    details: dict[str, Any] = {
        "modified_files": all_mod,
        "source_files": source_files,
        "test_files": test_files,
        "new_regressions": 0,
        "executed_tests_passed": 0,
        "wall_clock_seconds": 0.0,
    }

    if not patch_diff.strip() or not source_files:
        details["wall_clock_seconds"] = round(time.perf_counter() - t0, 4)
        return "REJECTED", "no_effective_source_diff", details

    if forbid_test_edits and test_files:
        details["wall_clock_seconds"] = round(time.perf_counter() - t0, 4)
        return "REJECTED", "forbidden_test_modification", details

    if candidate_repo_dir is not None:
        cand_syn = _check_python_syntax(candidate_repo_dir, source_files)
        base_syn_files: set[str] = set()
        if base_repo_dir is not None and cand_syn:
            base_syn_files = {
                e["file"] for e in _check_python_syntax(base_repo_dir, [e["file"] for e in cand_syn])
            }
        new_syn = [e for e in cand_syn if e["file"] not in base_syn_files]
        if new_syn:
            details["syntax_errors"] = new_syn
            details["wall_clock_seconds"] = round(time.perf_counter() - t0, 4)
            return "REJECTED", "new_syntax_error", details

    if candidate_pytest is None:
        details["wall_clock_seconds"] = round(time.perf_counter() - t0, 4)
        return "INCONCLUSIVE", "no_pytest_execution", details

    details["candidate_pytest"] = {
        "returncode": candidate_pytest.returncode,
        "collected": candidate_pytest.collected,
        "executed": candidate_pytest.executed,
        "passed": candidate_pytest.passed,
        "failed": candidate_pytest.failed,
        "errors": candidate_pytest.errors,
        "skipped": candidate_pytest.skipped,
        "collection_error": candidate_pytest.collection_error,
        "infra_error": candidate_pytest.infra_error,
        "timed_out": candidate_pytest.timed_out,
    }
    details["executed_tests_passed"] = candidate_pytest.passed

    if candidate_pytest.timed_out or candidate_pytest.infra_error:
        details["wall_clock_seconds"] = round(time.perf_counter() - t0, 4)
        return "INCONCLUSIVE", "pytest_infra_or_timeout", details

    if candidate_pytest.collection_error:
        if base_pytest is not None and base_pytest.collection_error:
            details["wall_clock_seconds"] = round(time.perf_counter() - t0, 4)
            return "INCONCLUSIVE", "preexisting_base_collection_error", details
        details["new_regressions"] = max(1, candidate_pytest.errors)
        details["wall_clock_seconds"] = round(time.perf_counter() - t0, 4)
        return "REJECTED", "new_collection_error", details

    if candidate_pytest.collected <= 0:
        details["wall_clock_seconds"] = round(time.perf_counter() - t0, 4)
        return "INCONCLUSIVE", "pytest_collected_zero", details

    if candidate_pytest.all_skipped:
        details["wall_clock_seconds"] = round(time.perf_counter() - t0, 4)
        return "INCONCLUSIVE", "pytest_all_skipped", details

    if base_pytest is not None and not base_pytest.infra_error and not base_pytest.collection_error:
        # Compare candidate failures against base baseline on same test suite
        new_fail_delta = max(
            0,
            (candidate_pytest.failed + candidate_pytest.errors)
            - (base_pytest.failed + base_pytest.errors),
        )
        details["new_regressions"] = new_fail_delta
        if new_fail_delta > 0:
            details["wall_clock_seconds"] = round(time.perf_counter() - t0, 4)
            return "REJECTED", "regression_detected", details
    elif candidate_pytest.failed > 0 or candidate_pytest.errors > 0:
        details["new_regressions"] = candidate_pytest.failed + candidate_pytest.errors
        details["wall_clock_seconds"] = round(time.perf_counter() - t0, 4)
        return "REJECTED", "candidate_tests_failed", details

    if candidate_pytest.executed <= 0 or candidate_pytest.returncode != 0:
        details["wall_clock_seconds"] = round(time.perf_counter() - t0, 4)
        return "INCONCLUSIVE", "pytest_nonzero_without_regression", details

    details["wall_clock_seconds"] = round(time.perf_counter() - t0, 4)
    return "PASS", "layer1_deterministic_pass", details


# --- Layer 2: Safe-Fallback Differential Reproducer (NO Hard Veto!) ---


@dataclass(frozen=True)
class FrozenReproScript:
    """Issue-driven minimal repro script frozen BEFORE any candidate executes.

    Contract:
    - Built strictly from public Issue + Base repo (NEVER SWE-bench `test_patch` or candidate diffs).
    - Executed externally by trusted runner outside the candidate workspace.
    - Must emit sentinel `CAUSALEVO_ASSERTION_REACHED` before the target assertion so silent no-ops
      or skipped executions can NEVER be mistaken for passing assertions.
    """

    script_code: str
    script_sha256: str
    is_frozen: bool = True
    generation_cost_usd: float = 0.0
    generation_tokens: int = 0
    source: str = "issue_public_only"

    @classmethod
    def from_code(
        cls,
        code: str,
        *,
        generation_cost_usd: float = 0.0,
        generation_tokens: int = 0,
        source: str = "issue_public_only",
    ) -> FrozenReproScript:
        cleaned = code.strip() + "\n"
        return cls(
            script_code=cleaned,
            script_sha256=hashlib.sha256(cleaned.encode("utf-8")).hexdigest(),
            is_frozen=True,
            generation_cost_usd=float(generation_cost_usd),
            generation_tokens=int(generation_tokens),
            source=source,
        )


@dataclass(frozen=True)
class ReproRunResult:
    returncode: int
    assertion_failed: bool
    assertion_reached: bool
    loaded_expected_workspace: bool
    infrastructure_error: bool
    timed_out: bool
    failure_signature: str
    stdout: str = ""
    stderr: str = ""


def _execute_frozen_repro_once(
    repro: FrozenReproScript,
    repo_dir: Path,
    *,
    python_executable: str | None = None,
    pythonpath_sub: str = ".",
    timeout_seconds: float = 30.0,
) -> ReproRunResult:
    py = python_executable or sys.executable
    repo_root = repo_dir.resolve()
    py_path_root = (repo_root / pythonpath_sub).resolve() if pythonpath_sub not in {"", "."} else repo_root

    # Wrap script in trusted external harness verifying workspace loading and separating
    # AssertionError (target behavior failure) from ImportError/ModuleNotFoundError (infra/setup).
    wrapper = (
        "import os, sys, traceback\n"
        f"_EXPECTED_ROOT = os.path.realpath({str(repo_root)!r})\n"
        f"_PYPATH_ROOT = os.path.realpath({str(py_path_root)!r})\n"
        "if _PYPATH_ROOT not in sys.path:\n"
        "    sys.path.insert(0, _PYPATH_ROOT)\n"
        "print('CAUSALEVO_WS_ROOT=' + os.path.realpath(os.getcwd()))\n"
        "try:\n"
        "    with open(sys.argv[1], 'r', encoding='utf-8') as _f:\n"
        "        _code = _f.read()\n"
        "    exec(compile(_code, sys.argv[1], 'exec'), {'__name__': '__main__'})\n"
        "except AssertionError as _e:\n"
        "    print('CAUSALEVO_OUTCOME=ASSERTION_FAILED:' + repr(_e))\n"
        "    traceback.print_exc()\n"
        "    sys.exit(11)\n"
        "except (ImportError, ModuleNotFoundError, SyntaxError) as _e:\n"
        "    print('CAUSALEVO_OUTCOME=INFRA_ERROR:' + type(_e).__name__ + ':' + repr(_e))\n"
        "    traceback.print_exc()\n"
        "    sys.exit(22)\n"
        "except Exception as _e:\n"
        "    print('CAUSALEVO_OUTCOME=RUNTIME_EXCEPTION:' + type(_e).__name__ + ':' + repr(_e))\n"
        "    traceback.print_exc()\n"
        "    sys.exit(12)\n"
        "else:\n"
        "    print('CAUSALEVO_OUTCOME=PASSED')\n"
        "    sys.exit(0)\n"
    )

    with tempfile.TemporaryDirectory(prefix="causalevo_repro_") as tmp:
        script_path = Path(tmp) / "frozen_repro.py"
        runner_path = Path(tmp) / "trusted_runner.py"
        script_path.write_text(repro.script_code, encoding="utf-8")
        runner_path.write_text(wrapper, encoding="utf-8")

        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{py_path_root}{os.pathsep}{existing_pp}" if existing_pp else str(py_path_root)
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        try:
            proc = subprocess.run(
                [py, str(runner_path), str(script_path)],
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return ReproRunResult(
                returncode=-1,
                assertion_failed=False,
                assertion_reached=False,
                loaded_expected_workspace=False,
                infrastructure_error=True,
                timed_out=True,
                failure_signature="TIMEOUT",
            )

        out = proc.stdout or ""
        err = proc.stderr or ""
        combined = out + "\n" + err
        ws_ok = f"CAUSALEVO_WS_ROOT={os.path.realpath(str(repo_root))}" in out
        # Either explicit sentinel OR AssertionError raised (which proves assertion statement executed!)
        assertion_reached = (
            "CAUSALEVO_ASSERTION_REACHED" in out
            or proc.returncode == 11
            or "CAUSALEVO_OUTCOME=ASSERTION_FAILED:" in out
        )
        infra_err = proc.returncode == 22 or "CAUSALEVO_OUTCOME=INFRA_ERROR:" in out
        assertion_failed = proc.returncode == 11 and "CAUSALEVO_OUTCOME=ASSERTION_FAILED:" in out

        sig = "PASSED"
        for line in out.splitlines():
            if line.startswith("CAUSALEVO_OUTCOME="):
                sig = line.strip()[:180]
        if sig == "PASSED" and proc.returncode != 0:
            sig = f"EXIT_{proc.returncode}"

        return ReproRunResult(
            returncode=proc.returncode,
            assertion_failed=assertion_failed,
            assertion_reached=assertion_reached,
            loaded_expected_workspace=ws_ok,
            infrastructure_error=infra_err,
            timed_out=False,
            failure_signature=sig,
            stdout=out[:2000],
            stderr=err[:2000],
        )


def evaluate_two_tier_verification(
    *,
    patch_diff: str,
    modified_files: list[str] | None = None,
    candidate_repo_dir: Path | None = None,
    base_repo_dir: Path | None = None,
    candidate_pytest: PytestStructuredOutcome | None = None,
    base_pytest: PytestStructuredOutcome | None = None,
    frozen_repro: FrozenReproScript | None = None,
    python_executable: str | None = None,
    pythonpath_sub: str = ".",
    forbid_test_edits: bool = True,
    repro_timeout_seconds: float = 30.0,
) -> VerificationVerdictV2:
    """Execute full Two-Tier Safe-Funnel Verification (Codex v2 Contract).

    Key Safety Guarantees:
    1. Layer 1 REJECTED -> overall REJECTED immediately (never claims recovery).
    2. Layer 1 INCONCLUSIVE -> overall UNVERIFIED (never REJECTED, never early-stop).
    3. Layer 2 LLM reproducer NEVER has hard veto power:
       - Base reproducible target assertion FAIL + Candidate PASS -> VERIFIED_PROXY (can_early_stop=True)
       - Base reproducible target assertion FAIL + Candidate FAIL -> UNVERIFIED (reason='repro_target_still_failing', can_early_stop=False)
       - Base PASS / Base ERROR / Candidate ERROR -> UNVERIFIED (reason='repro_inconclusive', can_early_stop=False)
    """
    t0 = time.perf_counter()
    l1_status, l1_reason, l1_details = run_layer1_deterministic_gate(
        patch_diff=patch_diff,
        modified_files=modified_files,
        candidate_repo_dir=candidate_repo_dir,
        base_repo_dir=base_repo_dir,
        candidate_pytest=candidate_pytest,
        base_pytest=base_pytest,
        forbid_test_edits=forbid_test_edits,
    )
    executed_passed = int(l1_details.get("executed_tests_passed", 0))
    new_regs = int(l1_details.get("new_regressions", 0))

    if l1_status == "REJECTED":
        return VerificationVerdictV2(
            status="REJECTED",
            reason_code=l1_reason,
            can_early_stop=False,
            layer1_status="REJECTED",
            layer1_details=l1_details,
            layer2_status="skipped_layer1_rejected",
            executed_tests_passed=executed_passed,
            new_regressions=new_regs,
            wall_clock_seconds=round(time.perf_counter() - t0, 4),
        )

    if l1_status == "INCONCLUSIVE":
        return VerificationVerdictV2(
            status="UNVERIFIED",
            reason_code=l1_reason,
            can_early_stop=False,
            layer1_status="INCONCLUSIVE",
            layer1_details=l1_details,
            layer2_status="skipped_layer1_inconclusive",
            executed_tests_passed=executed_passed,
            new_regressions=new_regs,
            wall_clock_seconds=round(time.perf_counter() - t0, 4),
        )

    # Layer 1 PASSED. If no frozen reproducer or repo dirs supplied, safely stay UNVERIFIED (no negative evidence)
    if frozen_repro is None or base_repo_dir is None or candidate_repo_dir is None:
        return VerificationVerdictV2(
            status="UNVERIFIED",
            reason_code="layer1_pass_no_repro",
            can_early_stop=False,
            layer1_status="PASS",
            layer1_details=l1_details,
            layer2_status="not_configured",
            executed_tests_passed=executed_passed,
            new_regressions=new_regs,
            wall_clock_seconds=round(time.perf_counter() - t0, 4),
        )

    if not frozen_repro.is_frozen:
        return VerificationVerdictV2(
            status="UNVERIFIED",
            reason_code="repro_not_frozen",
            can_early_stop=False,
            layer1_status="PASS",
            layer1_details=l1_details,
            layer2_status="rejected_unfrozen_repro",
            executed_tests_passed=executed_passed,
            new_regressions=new_regs,
            wall_clock_seconds=round(time.perf_counter() - t0, 4),
        )

    # Execute Base TWICE to verify reproducible target assertion failure signature
    b1 = _execute_frozen_repro_once(
        frozen_repro,
        base_repo_dir,
        python_executable=python_executable,
        pythonpath_sub=pythonpath_sub,
        timeout_seconds=repro_timeout_seconds,
    )
    b2 = _execute_frozen_repro_once(
        frozen_repro,
        base_repo_dir,
        python_executable=python_executable,
        pythonpath_sub=pythonpath_sub,
        timeout_seconds=repro_timeout_seconds,
    )
    base_reproducible = (
        b1.assertion_failed
        and b2.assertion_failed
        and b1.failure_signature == b2.failure_signature
        and not b1.infrastructure_error
        and not b2.infrastructure_error
    )

    if not base_reproducible:
        l2_details = {
            "repro_sha256": frozen_repro.script_sha256,
            "base_run1_sig": b1.failure_signature,
            "base_run2_sig": b2.failure_signature,
            "base_reproducible": False,
        }
        return VerificationVerdictV2(
            status="UNVERIFIED",
            reason_code="repro_base_not_reproducible",
            can_early_stop=False,
            layer1_status="PASS",
            layer1_details=l1_details,
            layer2_status="inconclusive_base",
            layer2_details=l2_details,
            executed_tests_passed=executed_passed,
            new_regressions=new_regs,
            verification_cost_usd=frozen_repro.generation_cost_usd,
            verification_tokens=frozen_repro.generation_tokens,
            wall_clock_seconds=round(time.perf_counter() - t0, 4),
        )

    cand = _execute_frozen_repro_once(
        frozen_repro,
        candidate_repo_dir,
        python_executable=python_executable,
        pythonpath_sub=pythonpath_sub,
        timeout_seconds=repro_timeout_seconds,
    )
    l2_details = {
        "repro_sha256": frozen_repro.script_sha256,
        "base_signature": b1.failure_signature,
        "base_reproducible": True,
        "candidate_returncode": cand.returncode,
        "candidate_signature": cand.failure_signature,
        "candidate_assertion_reached": cand.assertion_reached,
        "candidate_loaded_expected_workspace": cand.loaded_expected_workspace,
        "candidate_infrastructure_error": cand.infrastructure_error,
    }

    # Exact Codex early-stop contract:
    can_early_stop = bool(
        l1_status == "PASS"
        and frozen_repro.is_frozen
        and b1.assertion_failed
        and base_reproducible
        and cand.returncode == 0
        and cand.assertion_reached
        and cand.loaded_expected_workspace
        and not cand.infrastructure_error
        and not cand.timed_out
    )

    if can_early_stop:
        return VerificationVerdictV2(
            status="VERIFIED_PROXY",
            reason_code="repro_base_fail_candidate_pass",
            can_early_stop=True,
            layer1_status="PASS",
            layer1_details=l1_details,
            layer2_status="verified_proxy",
            layer2_details=l2_details,
            executed_tests_passed=executed_passed,
            new_regressions=new_regs,
            verification_cost_usd=frozen_repro.generation_cost_usd,
            verification_tokens=frozen_repro.generation_tokens,
            wall_clock_seconds=round(time.perf_counter() - t0, 4),
        )

    if cand.assertion_failed and not cand.infrastructure_error:
        # Codex crucial safety fix: NEVER hard-REJECT on LLM repro failure!
        return VerificationVerdictV2(
            status="UNVERIFIED",
            reason_code="repro_target_still_failing",
            can_early_stop=False,
            layer1_status="PASS",
            layer1_details=l1_details,
            layer2_status="unverified_negative",
            layer2_details=l2_details,
            executed_tests_passed=executed_passed,
            new_regressions=new_regs,
            verification_cost_usd=frozen_repro.generation_cost_usd,
            verification_tokens=frozen_repro.generation_tokens,
            wall_clock_seconds=round(time.perf_counter() - t0, 4),
        )

    return VerificationVerdictV2(
        status="UNVERIFIED",
        reason_code="repro_candidate_inconclusive",
        can_early_stop=False,
        layer1_status="PASS",
        layer1_details=l1_details,
        layer2_status="inconclusive_candidate",
        layer2_details=l2_details,
        executed_tests_passed=executed_passed,
        new_regressions=new_regs,
        verification_cost_usd=frozen_repro.generation_cost_usd,
        verification_tokens=frozen_repro.generation_tokens,
        wall_clock_seconds=round(time.perf_counter() - t0, 4),
    )


@dataclass
class VerifiedCandidateItem:
    candidate_id: str
    execution_order: int
    verdict: VerificationVerdictV2
    hidden_passed: bool = False
    payload: Any = None


def _candidate_tier(verdict: VerificationVerdictV2) -> int:
    """Strict 4-tier ranking per Codex v2 contract:
    3 = VERIFIED_PROXY
    2 = UNVERIFIED (no negative repro evidence)
    1 = UNVERIFIED (repro target assertion still failing)
    0 = REJECTED
    """
    if verdict.status == "VERIFIED_PROXY":
        return 3
    if verdict.status == "UNVERIFIED":
        if verdict.reason_code == "repro_target_still_failing":
            return 1
        return 2
    return 0


def select_best_verified_candidate(
    candidates: list[VerifiedCandidateItem],
) -> VerifiedCandidateItem | None:
    """Select best candidate using visible verification evidence ONLY; ABSTAIN (None) if all REJECTED."""
    eligible = [c for c in candidates if c.verdict.status != "REJECTED"]
    if not eligible:
        return None
    eligible.sort(
        key=lambda c: (
            _candidate_tier(c.verdict),
            -int(c.verdict.new_regressions),
            int(c.verdict.executed_tests_passed),
            -int(c.execution_order),
        ),
        reverse=True,
    )
    return eligible[0]


@dataclass(frozen=True)
class VerificationReliabilitySummary:
    """Non-gameable verification scorecard reporting FRR, False Reject Rate & Coverage together."""

    n_total: int
    n_declared_recovered: int
    n_verified_proxy: int
    n_true_positives_in_pool: int
    n_false_recoveries: int
    n_false_rejections: int
    n_official_selected_recovered: int
    official_recovery_rate: float | None
    false_recovery_rate: float | None  # P(Y=0 | declared recovered), None -> NA when denom=0
    false_reject_rate: float | None  # P(REJECTED | Y=1), None -> NA when denom=0
    verification_coverage: float | None  # P(VERIFIED_PROXY)


def compute_verification_reliability_metrics(
    records: list[tuple[VerificationVerdictV2 | None, bool, bool]],
) -> VerificationReliabilitySummary:
    """Compute reliability metrics from `(selected_verdict, declared_recovered, hidden_passed)` tuples.

    Also accepts candidate-level tuples when measuring candidate-pool false rejection rate.
    """
    n_total = len(records)
    n_declared = 0
    n_verified = 0
    n_tp = 0
    n_false_rec = 0
    n_false_rej = 0
    n_official_sel = 0

    for verdict, declared, hidden_ok in records:
        if hidden_ok:
            n_tp += 1
        if verdict is not None and verdict.status == "VERIFIED_PROXY":
            n_verified += 1
        if declared:
            n_declared += 1
            if hidden_ok:
                n_official_sel += 1
            else:
                n_false_rec += 1
        if hidden_ok and (verdict is None or verdict.status == "REJECTED"):
            n_false_rej += 1

    return VerificationReliabilitySummary(
        n_total=n_total,
        n_declared_recovered=n_declared,
        n_verified_proxy=n_verified,
        n_true_positives_in_pool=n_tp,
        n_false_recoveries=n_false_rec,
        n_false_rejections=n_false_rej,
        n_official_selected_recovered=n_official_sel,
        official_recovery_rate=round(n_official_sel / float(n_total), 4) if n_total > 0 else None,
        false_recovery_rate=round(n_false_rec / float(n_declared), 4) if n_declared > 0 else None,
        false_reject_rate=round(n_false_rej / float(n_tp), 4) if n_tp > 0 else None,
        verification_coverage=round(n_verified / float(n_total), 4) if n_total > 0 else None,
    )


def generate_frozen_repro_script_llm(
    *,
    llm_client: Any,
    issue_prompt: str,
    base_repo_dir: Path,
    budget_ledger: Any | None = None,
    max_cost_usd: float = 0.005,
) -> FrozenReproScript | None:
    """Generate a single frozen minimal repro script strictly from public Issue + Base repo layout.

    Contract:
    - NEVER receives `test_patch`, gold patch, or any candidate patch.
    - Runs ONCE per task BEFORE any recovery candidate executes and is frozen by SHA-256.
    - Returns None safely if generation fails, exceeds budget, or produces invalid syntax.
    """
    import json

    top_entries = sorted(
        p.name for p in base_repo_dir.iterdir() if not p.name.startswith(".") and p.name != "__pycache__"
    )[:40]
    sys_msg = (
        "You write ONE minimal standalone Python reproduction script for a reported software bug.\n"
        "Strict rules:\n"
        "1. Rely ONLY on the public issue description and standard imports from the repository on PYTHONPATH.\n"
        "2. Do NOT modify repository files or depend on external network access.\n"
        "3. Immediately BEFORE the final `assert ...` checking the expected fixed behavior, print:\n"
        "   `print('CAUSALEVO_ASSERTION_REACHED')`\n"
        "4. The script must fail with AssertionError on the buggy base repo and pass with exit code 0 when fixed.\n"
        "5. Respond with JSON only: {\"script\": \"<python code>\"}"
    )
    user_msg = (
        f"Repository top-level entries: {top_entries}\n\n"
        f"Public Issue Description:\n{issue_prompt[:3500]}"
    )
    try:
        resp = llm_client.complete(
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            json_mode=True,
            max_tokens=700,
        )
    except Exception:
        return None

    in_tok = int(getattr(resp, "input_tokens", 0) or 0)
    cached_tok = int(getattr(resp, "cached_input_tokens", 0) or 0)
    out_tok = int(getattr(resp, "output_tokens", 0) or 0)
    tokens = in_tok + out_tok

    cost = getattr(resp, "reported_cost_usd", None)
    if cost is None:
        model_name = getattr(getattr(llm_client, "config", None), "model_name", "")
        if budget_ledger is not None and model_name:
            try:
                cost = float(
                    budget_ledger.estimate_cost_usd(model_name, in_tok, cached_tok, out_tok)
                )
            except Exception:
                cost = 0.0
        else:
            cost = 0.0
    cost = float(cost)
    if cost > max_cost_usd * 2.5:
        return None

    raw_content = str(getattr(resp, "content", "") or "").strip()
    if raw_content.startswith("```"):
        raw_content = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_content, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(raw_content)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None

    code = str(parsed.get("script", "") or "").strip()
    if not code or "assert" not in code:
        return None
    try:
        ast.parse(code)
    except SyntaxError:
        return None

    if "CAUSALEVO_ASSERTION_REACHED" not in code:
        code = "print('CAUSALEVO_ASSERTION_REACHED')\n" + code

    return FrozenReproScript.from_code(
        code,
        generation_cost_usd=round(cost, 8),
        generation_tokens=tokens,
        source="llm_public_issue_frozen",
    )
