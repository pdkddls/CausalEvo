from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from causalevo.core.schemas import FindingPacket
from causalevo.v3.evidence import render_evidence_anchors_markdown


ReproExecStatus = Literal[
    "VALID_TARGET_FAIL",
    "BASE_PASS",
    "IMPORT_ERROR",
    "ENV_ERROR",
    "UNRELATED_FAIL",
    "TIMEOUT",
    "FLAKY",
    "PASSED",
]

TripartiteCategory = Literal[
    "VALIDATED_CATCH",
    "MISSED_BAD_PATCH",
    "OVERSPEC_OR_WRONG_SPEC",
    "BASE_INVALID",
    "INFRA_ERROR",
]


@dataclass(frozen=True)
class ReproContract:
    issue_requirement: str
    expected_behavior: str
    allowed_failure_kinds: tuple[str, ...]
    strategy: str = "issue_example"


@dataclass(frozen=True)
class ReproExecOutcome:
    status: ReproExecStatus
    returncode: int
    reached_target: bool
    failure_kind: str
    failure_signature: str
    stdout: str = ""
    stderr: str = ""


@dataclass(frozen=True)
class CalibratedReproArtifact:
    task_id: str
    script_code: str
    script_sha256: str
    contract: ReproContract
    is_valid_base: bool
    is_frozen: bool
    calibration_rounds: int
    base_outcome_1: ReproExecOutcome
    base_outcome_2: ReproExecOutcome | None
    total_cost_usd: float
    total_tokens: int


@dataclass(frozen=True)
class TripartiteAuditResult:
    task_id: str
    repo: str
    category: TripartiteCategory
    base_valid: bool
    base_status: str
    bad_patch_status: str
    gold_patch_status: str
    calibration_rounds: int
    cost_usd: float
    tokens: int
    script_sha256: str
    base_signature: str = ""
    bad_signature: str = ""
    gold_signature: str = ""


def execute_repro_script(
    script_code: str,
    repo_dir: Path,
    *,
    allowed_failure_kinds: tuple[str, ...] = ("ASSERTION", "EXPECTED_EXCEPTION"),
    python_executable: str | None = None,
    pythonpath_sub: str = ".",
    timeout_seconds: float = 35.0,
) -> ReproExecOutcome:
    """Run a standalone repro script inside an isolated external harness against `repo_dir`.

    Distinguishes target assertion/expected-exception failures from ImportError, SyntaxError,
    missing dependencies, timeouts, and silent non-reaching exits.
    """
    py = python_executable or sys.executable
    repo_root = Path(repo_dir).resolve()
    py_path_root = (repo_root / pythonpath_sub).resolve() if pythonpath_sub not in {"", "."} else repo_root

    wrapper = (
        "import os, sys, traceback\n"
        f"_PYPATH_ROOT = os.path.realpath({str(py_path_root)!r})\n"
        "if _PYPATH_ROOT not in sys.path:\n"
        "    sys.path.insert(0, _PYPATH_ROOT)\n"
        "try:\n"
        "    with open(sys.argv[1], 'r', encoding='utf-8') as _f:\n"
        "        _code = _f.read()\n"
        "    exec(compile(_code, sys.argv[1], 'exec'), {'__name__': '__main__'})\n"
        "except AssertionError as _e:\n"
        "    print('CAUSALEVO_KIND=ASSERTION')\n"
        "    print('CAUSALEVO_SIG=AssertionError:' + repr(_e)[:160])\n"
        "    traceback.print_exc()\n"
        "    sys.exit(11)\n"
        "except SystemExit as _e:\n"
        "    _code = _e.code if isinstance(_e.code, int) else 1\n"
        "    if _code == 0:\n"
        "        print('CAUSALEVO_KIND=PASSED')\n"
        "        print('CAUSALEVO_SIG=PASSED')\n"
        "        sys.exit(0)\n"
        "    print('CAUSALEVO_KIND=SYSTEM_EXIT:' + str(_code))\n"
        "    print('CAUSALEVO_SIG=SystemExit:' + str(_code))\n"
        "    sys.exit(13)\n"
        "except (ImportError, ModuleNotFoundError, SyntaxError) as _e:\n"
        "    print('CAUSALEVO_KIND=IMPORT_ERROR')\n"
        "    print('CAUSALEVO_SIG=' + type(_e).__name__ + ':' + repr(_e)[:160])\n"
        "    traceback.print_exc()\n"
        "    sys.exit(22)\n"
        "except Exception as _e:\n"
        "    print('CAUSALEVO_KIND=EXCEPTION:' + type(_e).__name__)\n"
        "    print('CAUSALEVO_SIG=' + type(_e).__name__ + ':' + repr(_e)[:160])\n"
        "    traceback.print_exc()\n"
        "    sys.exit(12)\n"
        "else:\n"
        "    print('CAUSALEVO_KIND=PASSED')\n"
        "    print('CAUSALEVO_SIG=PASSED')\n"
        "    sys.exit(0)\n"
    )

    with tempfile.TemporaryDirectory(prefix="causalevo_v3_repro_") as tmp:
        sp = Path(tmp) / "repro.py"
        rp = Path(tmp) / "runner.py"
        sp.write_text(script_code, encoding="utf-8")
        rp.write_text(wrapper, encoding="utf-8")

        env = os.environ.copy()
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{py_path_root}{os.pathsep}{prev_pp}" if prev_pp else str(py_path_root)
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        try:
            proc = subprocess.run(
                [py, str(rp), str(sp)],
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return ReproExecOutcome(
                status="TIMEOUT",
                returncode=-1,
                reached_target=False,
                failure_kind="TIMEOUT",
                failure_signature="TIMEOUT",
            )

        out = proc.stdout or ""
        err = proc.stderr or ""
        kind = "NONE"
        sig = f"EXIT_{proc.returncode}"
        for ln in out.splitlines():
            if ln.startswith("CAUSALEVO_KIND="):
                kind = ln.split("=", 1)[1].strip()
            elif ln.startswith("CAUSALEVO_SIG="):
                sig = ln.split("=", 1)[1].strip()

        reached = (
            "CAUSALEVO_ASSERTION_REACHED" in out
            or proc.returncode == 11
            or (proc.returncode == 12 and "EXPECTED_EXCEPTION" in allowed_failure_kinds)
        )

        if proc.returncode == 0:
            return ReproExecOutcome(
                status="PASSED",
                returncode=0,
                reached_target=reached,
                failure_kind="NONE",
                failure_signature="PASSED",
                stdout=out[:2000],
                stderr=err[:2000],
            )
        if proc.returncode == 22 or kind == "IMPORT_ERROR":
            return ReproExecOutcome(
                status="IMPORT_ERROR",
                returncode=proc.returncode,
                reached_target=False,
                failure_kind="IMPORT_ERROR",
                failure_signature=sig,
                stdout=out[:2000],
                stderr=err[:2000],
            )
        if proc.returncode == 11:
            valid = "ASSERTION" in allowed_failure_kinds and reached
            return ReproExecOutcome(
                status="VALID_TARGET_FAIL" if valid else "UNRELATED_FAIL",
                returncode=11,
                reached_target=reached,
                failure_kind="ASSERTION",
                failure_signature=sig,
                stdout=out[:2000],
                stderr=err[:2000],
            )
        if proc.returncode == 12:
            # Target bug may manifest as an unhandled exception on Base (e.g. TypeError/ValueError/AttributeError)
            # that fixed code stops raising, provided CAUSALEVO_ASSERTION_REACHED or target call was reached!
            valid = "EXPECTED_EXCEPTION" in allowed_failure_kinds and ("CAUSALEVO_ASSERTION_REACHED" in out)
            return ReproExecOutcome(
                status="VALID_TARGET_FAIL" if valid else "UNRELATED_FAIL",
                returncode=12,
                reached_target="CAUSALEVO_ASSERTION_REACHED" in out,
                failure_kind="EXPECTED_EXCEPTION" if valid else "UNEXPECTED_EXCEPTION",
                failure_signature=sig,
                stdout=out[:2000],
                stderr=err[:2000],
            )
        return ReproExecOutcome(
            status="ENV_ERROR",
            returncode=proc.returncode,
            reached_target=False,
            failure_kind="ENV_ERROR",
            failure_signature=sig,
            stdout=out[:2000],
            stderr=err[:2000],
        )


def _call_llm_json(
    llm_client: Any,
    messages: list[dict[str, str]],
    *,
    budget_ledger: Any | None = None,
    max_tokens: int = 900,
) -> tuple[dict[str, Any] | None, float, int]:
    resp = llm_client.complete(messages, json_mode=True, max_tokens=max_tokens)
    in_tok = int(getattr(resp, "input_tokens", 0) or 0)
    cached_tok = int(getattr(resp, "cached_input_tokens", 0) or 0)
    out_tok = int(getattr(resp, "output_tokens", 0) or 0)
    total_tok = in_tok + out_tok
    cost = getattr(resp, "reported_cost_usd", None)
    if cost is None:
        model_name = getattr(getattr(llm_client, "config", None), "model_name", "")
        if budget_ledger is not None and model_name:
            try:
                cost = float(budget_ledger.estimate_cost_usd(model_name, in_tok, cached_tok, out_tok))
            except Exception:
                cost = 0.0
        else:
            cost = 0.0
    raw = str(getattr(resp, "content", "") or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(raw)
        return (parsed if isinstance(parsed, dict) else None), float(cost), total_tok
    except Exception:
        return None, float(cost), total_tok


def _clean_script(raw_script: str) -> str | None:
    code = (raw_script or "").strip()
    if code.startswith("```"):
        code = re.sub(r"^```(?:python)?\s*|\s*```$", "", code, flags=re.DOTALL).strip()
    if not code:
        return None
    try:
        ast.parse(code)
    except SyntaxError:
        return None
    if "CAUSALEVO_ASSERTION_REACHED" not in code:
        code = "print('CAUSALEVO_ASSERTION_REACHED')\n" + code
    return code + "\n"


def build_and_calibrate_repro(
    *,
    task_id: str,
    issue_prompt: str,
    finding: FindingPacket,
    base_repo_dir: Path,
    llm_client: Any,
    budget_ledger: Any | None = None,
    neighbor_tests: list[str] | None = None,
    strategy: str = "issue_example",
    python_executable: str | None = None,
    pythonpath_sub: str = ".",
    max_calibration_repairs: int = 1,
    timeout_seconds: float = 35.0,
) -> CalibratedReproArtifact | None:
    """Generate a minimal Base-calibrated repro script with AT MOST 1 Base-only self-calibration round.

    Strict Anti-Leakage Contract:
    - Sees ONLY public Issue + Explorer's read-only EvidencePacket + clean Base execution logs.
    - NEVER sees Bad Patch, Gold Patch, or SWE-bench `test_patch`.
    - Verifies 2x reproducible Base failure before freezing SHA-256.
    """
    anchors_md = render_evidence_anchors_markdown(finding.code_anchors)
    neighbors_txt = ", ".join((neighbor_tests or [])[:4]) or "none"

    strategy_hints = {
        "issue_example": (
            "Focus faithfully on the core scenario described in the issue."
        ),
        "boundary_case": (
            "Test BOTH the core issue scenario AND 2-3 closely related boundary/edge variations directly implied by "
            "the issue contract (e.g., negative/empty/duplicate/nested/order-sensitive/CLI-exit inputs), without "
            "inventing unrelated features."
        ),
        "exception_contract": (
            "Verify exact exception class, message/error handling, or clean non-crashing behavior specified by the issue."
        ),
        "existing_test_variant": (
            "Mirror the exact API calling style used by the repository's existing test suite (avoid guessing internal signatures)."
        ),
    }
    strat_guidance = strategy_hints.get(strategy, strategy_hints["issue_example"])

    sys_msg = (
        "You are an expert Python test engineer writing ONE minimal standalone reproduction script for a bug report.\n"
        "Strict rules:\n"
        "1. Rely ONLY on the public issue description and the verified base repository code anchors.\n"
        "2. Do NOT modify repository files or require network access. Use tempfile.TemporaryDirectory() if files/dirs are needed.\n"
        "3. If calling CLI entrypoints that call sys.exit(), catch SystemExit explicitly and assert on exit code / stderr.\n"
        "4. Print `print('CAUSALEVO_ASSERTION_REACHED')` IMMEDIATELY BEFORE exercising the buggy call / final assertion.\n"
        "5. On the buggy Base repo, the script MUST fail with AssertionError (or the exact unhandled bug exception if the issue reports a crash).\n"
        "6. On a correct fix, the script MUST exit cleanly with code 0.\n"
        "7. Keep assertions strictly faithful to the issue description — do NOT invent extra unrelated requirements!\n"
        f"8. Strategy guidance ({strategy}): {strat_guidance}\n"
        "9. Respond with JSON ONLY:\n"
        '{"issue_requirement": "...", "expected_behavior": "...", "bug_manifests_as": "assertion"|"exception", "script": "<valid python>"}'
    )
    user_msg = (
        f"Strategy: {strategy}\n"
        f"Suspected files: {finding.suspected_files}\n"
        f"Neighbor test files observed: {neighbors_txt}\n"
        f"Explorer hypothesis: {finding.root_cause_hypothesis}\n\n"
        f"## Public Issue\n{issue_prompt[:3200]}\n\n"
        f"{anchors_md[:5000]}"
    )

    total_cost = 0.0
    total_tok = 0
    parsed, c0, t0 = _call_llm_json(
        llm_client,
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        budget_ledger=budget_ledger,
    )
    total_cost += c0
    total_tok += t0
    if not parsed:
        return None

    code = _clean_script(str(parsed.get("script", "")))
    if not code:
        return None

    bug_mode = str(parsed.get("bug_manifests_as", "assertion")).lower()
    # Strict contract: only accept unhandled exception as VALID_TARGET_FAIL when the contract explicitly expects an exception!
    # Otherwise an accidental call-site TypeError/AttributeError triggers 1-round Base calibration instead of false VALID_TARGET_FAIL!
    allowed_kinds = ("ASSERTION", "EXPECTED_EXCEPTION") if "exc" in bug_mode else ("ASSERTION",)
    contract = ReproContract(
        issue_requirement=str(parsed.get("issue_requirement", ""))[:300],
        expected_behavior=str(parsed.get("expected_behavior", ""))[:300],
        allowed_failure_kinds=allowed_kinds,
        strategy=strategy,
    )

    out1 = execute_repro_script(
        code,
        base_repo_dir,
        allowed_failure_kinds=contract.allowed_failure_kinds,
        python_executable=python_executable,
        pythonpath_sub=pythonpath_sub,
        timeout_seconds=timeout_seconds,
    )
    rounds = 0

    # Bounded 1-round Base-only calibration repair if Base did not produce VALID_TARGET_FAIL!
    if out1.status != "VALID_TARGET_FAIL" and max_calibration_repairs >= 1:
        rounds = 1
        repair_msg = (
            f"Your reproduction script did NOT produce a valid target failure on the clean Base repository.\n"
            f"Observed Base status: {out1.status}\n"
            f"Failure signature: {out1.failure_signature}\n"
            f"Base stdout:\n{out1.stdout[:1200]}\n\n"
            f"Base stderr:\n{out1.stderr[:1200]}\n\n"
            "Fix the script ONCE using ONLY the public issue and Base repo error above (e.g., fix import paths, "
            "API arguments, minimal setup/app fixtures, or ensure the exact buggy case from the issue triggers AssertionError on Base "
            "after printing `CAUSALEVO_ASSERTION_REACHED`).\n"
            'Respond with JSON ONLY: {"script": "<fixed python>"}'
        )
        parsed_r, cr, tr = _call_llm_json(
            llm_client,
            [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": json.dumps({"script": code})},
                {"role": "user", "content": repair_msg},
            ],
            budget_ledger=budget_ledger,
        )
        total_cost += cr
        total_tok += tr
        if parsed_r:
            repaired_code = _clean_script(str(parsed_r.get("script", "")))
            if repaired_code:
                code = repaired_code
                out1 = execute_repro_script(
                    code,
                    base_repo_dir,
                    allowed_failure_kinds=contract.allowed_failure_kinds,
                    python_executable=python_executable,
                    pythonpath_sub=pythonpath_sub,
                    timeout_seconds=timeout_seconds,
                )

    out2: ReproExecOutcome | None = None
    is_valid_base = False
    if out1.status == "VALID_TARGET_FAIL":
        out2 = execute_repro_script(
            code,
            base_repo_dir,
            allowed_failure_kinds=contract.allowed_failure_kinds,
            python_executable=python_executable,
            pythonpath_sub=pythonpath_sub,
            timeout_seconds=timeout_seconds,
        )
        is_valid_base = (
            out2.status == "VALID_TARGET_FAIL"
            and out1.failure_signature == out2.failure_signature
        )

    sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
    return CalibratedReproArtifact(
        task_id=task_id,
        script_code=code,
        script_sha256=sha,
        contract=contract,
        is_valid_base=is_valid_base,
        is_frozen=True,
        calibration_rounds=rounds,
        base_outcome_1=out1,
        base_outcome_2=out2,
        total_cost_usd=round(total_cost, 8),
        total_tokens=total_tok,
    )


def _run_repro_on_patched_clone(
    repro: CalibratedReproArtifact,
    base_repo_dir: Path,
    patch_diff: str,
    *,
    python_executable: str | None = None,
    pythonpath_sub: str = ".",
    timeout_seconds: float = 35.0,
) -> ReproExecOutcome:
    with tempfile.TemporaryDirectory(prefix="causalevo_v3_tri_") as tmp:
        clone_dir = Path(tmp) / "repo"
        subprocess.run(
            ["git", "-c", "core.autocrlf=false", "clone", "-q", str(base_repo_dir), str(clone_dir)],
            check=True,
        )
        if patch_diff.strip():
            ap = subprocess.run(
                ["git", "apply", "--whitespace=nowarn", "-"],
                input=patch_diff.encode("utf-8"),
                cwd=str(clone_dir),
                capture_output=True,
                check=False,
            )
            if ap.returncode != 0:
                return ReproExecOutcome(
                    status="ENV_ERROR",
                    returncode=-2,
                    reached_target=False,
                    failure_kind="ENV_ERROR",
                    failure_signature="PATCH_APPLY_FAILED",
                    stderr=ap.stderr.decode("utf-8", errors="replace")[:500],
                )
        return execute_repro_script(
            repro.script_code,
            clone_dir,
            allowed_failure_kinds=repro.contract.allowed_failure_kinds,
            python_executable=python_executable,
            pythonpath_sub=pythonpath_sub,
            timeout_seconds=timeout_seconds,
        )


def evaluate_repro_tripartite(
    *,
    repro: CalibratedReproArtifact,
    repo: str,
    base_repo_dir: Path,
    bad_patch_diff: str,
    gold_patch_diff: str,
    python_executable: str | None = None,
    pythonpath_sub: str = ".",
    timeout_seconds: float = 35.0,
) -> TripartiteAuditResult:
    """Offline Phase 1A Tripartite Audit: Base vs Bad Patch vs Gold Patch (Gold NEVER shown to LLM!).

    Categories:
      - VALIDATED_CATCH:        Base FAIL ∧ Bad Patch FAIL ∧ Gold Patch PASS
      - MISSED_BAD_PATCH:       Base FAIL ∧ Bad Patch PASS ∧ Gold Patch PASS
      - OVERSPEC_OR_WRONG_SPEC: Base FAIL ∧ Gold Patch FAIL (repro spec does not match gold!)
      - BASE_INVALID:           Base did not reproducibly fail on target behavior
      - INFRA_ERROR:            Patch apply or runtime environment error
    """
    if not repro.is_valid_base:
        return TripartiteAuditResult(
            task_id=repro.task_id,
            repo=repo,
            category="BASE_INVALID",
            base_valid=False,
            base_status=repro.base_outcome_1.status,
            bad_patch_status="SKIPPED",
            gold_patch_status="SKIPPED",
            calibration_rounds=repro.calibration_rounds,
            cost_usd=repro.total_cost_usd,
            tokens=repro.total_tokens,
            script_sha256=repro.script_sha256,
            base_signature=repro.base_outcome_1.failure_signature,
        )

    bad_out = _run_repro_on_patched_clone(
        repro,
        base_repo_dir,
        bad_patch_diff,
        python_executable=python_executable,
        pythonpath_sub=pythonpath_sub,
        timeout_seconds=timeout_seconds,
    )
    gold_out = _run_repro_on_patched_clone(
        repro,
        base_repo_dir,
        gold_patch_diff,
        python_executable=python_executable,
        pythonpath_sub=pythonpath_sub,
        timeout_seconds=timeout_seconds,
    )

    if bad_out.status == "ENV_ERROR" or gold_out.status == "ENV_ERROR":
        cat: TripartiteCategory = "INFRA_ERROR"
    elif gold_out.status != "PASSED":
        cat = "OVERSPEC_OR_WRONG_SPEC"
    elif bad_out.status != "PASSED":
        cat = "VALIDATED_CATCH"
    else:
        cat = "MISSED_BAD_PATCH"

    return TripartiteAuditResult(
        task_id=repro.task_id,
        repo=repo,
        category=cat,
        base_valid=True,
        base_status=repro.base_outcome_1.status,
        bad_patch_status=bad_out.status,
        gold_patch_status=gold_out.status,
        calibration_rounds=repro.calibration_rounds,
        cost_usd=repro.total_cost_usd,
        tokens=repro.total_tokens,
        script_sha256=repro.script_sha256,
        base_signature=repro.base_outcome_1.failure_signature,
        bad_signature=bad_out.failure_signature,
        gold_signature=gold_out.failure_signature,
    )
