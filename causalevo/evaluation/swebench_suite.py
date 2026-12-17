from __future__ import annotations

import io
import json
import os
import shutil
import stat
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

DEFAULT_SWEBENCH_MANIFEST = Path(r"D:\causalevo_data\swebench_cache\verified_windows_tasks.json")
DEFAULT_SWEBENCH_MIRRORS = Path(r"D:\causalevo_data\swe_mirrors")
DEFAULT_SWEBENCH_ENVS = Path(r"D:\causalevo_data\envs")

# Strictly repository-disjoint 3-way split across 5 real open-source Python repositories
DEFAULT_SWEBENCH_REPO_SPLITS: dict[str, Literal["train", "dev", "heldout"]] = {
    "sympy/sympy": "train",
    "psf/requests": "train",
    "pylint-dev/pylint": "dev",
    "sphinx-doc/sphinx": "heldout",
    "pallets/flask": "heldout",
}

_REPO_ENV_SLUG: dict[str, str] = {
    "sympy/sympy": "repo_sympy",
    "psf/requests": "repo_requests",
    "pylint-dev/pylint": "repo_pylint",
    "sphinx-doc/sphinx": "repo_sphinx",
    "pallets/flask": "repo_flask",
    "pytest-dev/pytest": "repo_pytest",
}


def _handle_remove_readonly(func: Any, path: str, exc: BaseException) -> None:
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


@dataclass
class MaterializedTask:
    repo_dir: Path
    hidden_eval_fn: Callable[[Path], bool]
    python_executable: str | None = None
    pythonpath_sub: str = "."


@dataclass(frozen=True)
class SWEBenchTask:
    """Real SWE-bench Verified/Lite task backed by local bare Git mirror & isolated Python env."""

    task_id: str  # Official SWE-bench instance_id, e.g. "sympy__sympy-24661"
    repo: str  # e.g. "sympy/sympy"
    split: Literal["train", "dev", "heldout"]
    base_commit: str
    issue_prompt: str
    test_patch: str
    fail_to_pass: tuple[str, ...]
    test_files: tuple[str, ...]
    pythonpath_sub: str
    mirror_path: Path
    python_executable: Path
    source_dataset: str = ""
    gold_patch: str = ""  # Stored strictly for harness verification tests; NEVER exposed to agents!


def _extract_commit_via_archive(mirror_path: Path, commit: str, dst_dir: Path) -> None:
    """Extract an exact commit tree from local bare mirror without 50k-commit history bloat."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir, onexc=_handle_remove_readonly)
    dst_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["git", "-c", "core.autocrlf=false", f"--git-dir={mirror_path}", "archive", "--format=tar", commit],
        capture_output=True,
        check=True,
    )
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        try:
            tf.extractall(path=dst_dir, filter="data")
        except TypeError:
            tf.extractall(path=dst_dir)


def _init_single_commit_repo(repo_dir: Path, commit_msg: str) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "core.autocrlf", "false"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "core.safecrlf", "false"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "swebench@causalevo.local"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "CausalEvo SWEBench"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo_dir, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", commit_msg],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )


def _build_swebench_pytest_cmd(task: SWEBenchTask) -> list[str]:
    if task.repo == "sympy/sympy":
        expr = " or ".join(task.fail_to_pass)
        targets = [f for f in task.test_files if f.endswith(".py")]
        cmd = [str(task.python_executable), "-m", "pytest", "-q", "--no-header", "-o", "addopts="]
        if targets:
            cmd.extend(targets)
        if expr:
            cmd.extend(["-k", expr])
        return cmd
    return [
        str(task.python_executable),
        "-m",
        "pytest",
        "-q",
        "--no-header",
        "-o",
        "addopts=",
        *task.fail_to_pass,
    ]


def _format_issue_prompt(repo: str, instance_id: str, problem_statement: str) -> str:
    return (
        f"Repository: {repo}\n"
        f"Issue ID: {instance_id}\n\n"
        f"## Problem Statement\n{problem_statement.strip()}\n\n"
        "## Execution Guidance\n"
        "- Use search_text, list_files, get_symbol_outline, and read_file_lines to locate the exact buggy code.\n"
        "- Apply a minimal, clean fix to source files using apply_file_edit (do NOT modify test files).\n"
        "- When running run_pytest, pass a targeted relevant test file path (or path::test_name) so tests finish quickly; "
        "do NOT run the entire repository test suite on large codebases."
    )


def load_verified_swebench_tasks(
    *,
    manifest_path: str | Path = DEFAULT_SWEBENCH_MANIFEST,
    mirror_root: str | Path = DEFAULT_SWEBENCH_MIRRORS,
    env_root: str | Path = DEFAULT_SWEBENCH_ENVS,
    repo_splits: dict[str, Literal["train", "dev", "heldout"]] | None = None,
    max_per_split: dict[str, int] | None = None,
    instance_ids: set[str] | None = None,
    exclude_instance_ids: set[str] | None = None,
) -> list[SWEBenchTask]:
    """Load empirically verified local SWE-bench tasks with strict 3-way repository disjointness."""
    mpath = Path(manifest_path)
    if not mpath.exists():
        raise FileNotFoundError(f"SWE-bench verified manifest not found: {mpath}")
    raw_items: list[dict[str, Any]] = json.loads(mpath.read_text(encoding="utf-8"))
    splits = dict(repo_splits or DEFAULT_SWEBENCH_REPO_SPLITS)
    mroot = Path(mirror_root).resolve()
    eroot = Path(env_root).resolve()

    tasks_by_split: dict[str, list[SWEBenchTask]] = {"train": [], "dev": [], "heldout": []}
    for item in raw_items:
        iid = str(item["instance_id"])
        repo = str(item["repo"])
        if instance_ids is not None and iid not in instance_ids:
            continue
        if exclude_instance_ids is not None and iid in exclude_instance_ids:
            continue
        if repo not in splits:
            continue
        split = splits[repo]
        mirror = mroot / (repo.replace("/", "__") + ".git")
        env_slug = _REPO_ENV_SLUG.get(repo)
        if not env_slug:
            continue
        py_exe = eroot / env_slug / "Scripts" / "python.exe"
        if not mirror.exists() or not py_exe.exists():
            continue

        tasks_by_split[split].append(
            SWEBenchTask(
                task_id=iid,
                repo=repo,
                split=split,
                base_commit=str(item["base_commit"]),
                issue_prompt=_format_issue_prompt(
                    repo, iid, str(item.get("problem_statement", ""))
                ),
                test_patch=str(item["test_patch"]),
                fail_to_pass=tuple(str(x) for x in (item.get("fail_to_pass") or [])),
                test_files=tuple(str(x) for x in (item.get("test_files") or [])),
                pythonpath_sub=str(item.get("pythonpath_sub") or "."),
                mirror_path=mirror,
                python_executable=py_exe,
                source_dataset=str(item.get("source_dataset", "")),
                gold_patch=str(item.get("patch", "")),
            )
        )

    out: list[SWEBenchTask] = []
    for sp in ("train", "dev", "heldout"):
        sp_tasks = tasks_by_split[sp]
        if max_per_split and sp in max_per_split:
            cap = max_per_split[sp]
            # Round-robin across repos inside the split so multi-repo diversity is preserved
            by_r: dict[str, list[SWEBenchTask]] = {}
            for t in sp_tasks:
                by_r.setdefault(t.repo, []).append(t)
            selected: list[SWEBenchTask] = []
            repo_keys = sorted(by_r.keys())
            idx = 0
            while len(selected) < cap and any(by_r.values()):
                rk = repo_keys[idx % len(repo_keys)]
                if by_r[rk]:
                    selected.append(by_r[rk].pop(0))
                idx += 1
            sp_tasks = selected
        out.extend(sp_tasks)
    return out


def materialize_swebench_task(
    task: SWEBenchTask, work_root: Path, *, reuse_existing: bool = False
) -> MaterializedTask:
    """Materialize a single-commit working repo at `base_commit` (zero test_patch leakage)
    plus an isolated side-effect-free `hidden_eval_fn` running official FAIL_TO_PASS tests."""
    work_abs = Path(work_root).resolve()
    safe_id = task.task_id.replace("/", "__")
    repo_dir = (work_abs / "repos" / safe_id).resolve()
    eval_dir = (work_abs / "_hidden_eval" / safe_id).resolve()

    if not (reuse_existing and (repo_dir / ".git").exists() and (eval_dir / ".git").exists()):
        # 1. Agent workspace: exact base_commit tree in a fast single-commit git repo
        _extract_commit_via_archive(task.mirror_path, task.base_commit, repo_dir)
        _init_single_commit_repo(repo_dir, f"swebench base {task.task_id} ({task.base_commit[:10]})")

        # 2. Separate hidden evaluation workspace cloned locally from repo_dir (fast & isolated)
        if eval_dir.exists():
            shutil.rmtree(eval_dir, onexc=_handle_remove_readonly)
        eval_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "-c", "core.autocrlf=false", "clone", "-q", str(repo_dir), str(eval_dir)],
            check=True,
        )
        subprocess.run(["git", "config", "core.autocrlf", "false"], cwd=eval_dir, check=True)

    pytest_cmd = _build_swebench_pytest_cmd(task)

    def _hidden_eval(candidate_repo: Path) -> bool:
        cand_abs = Path(candidate_repo).resolve()
        # Capture ONLY candidate's tracked diff against HEAD (zero mutation of candidate_repo)
        diff_proc = subprocess.run(
            ["git", "diff", "--binary", "HEAD"],
            cwd=str(cand_abs),
            capture_output=True,
            check=False,
        )
        if diff_proc.returncode != 0:
            return False
        cand_diff = diff_proc.stdout

        # Reset isolated eval workspace cleanly to base_commit
        subprocess.run(["git", "reset", "--hard", "-q", "HEAD"], cwd=str(eval_dir), check=True)
        subprocess.run(["git", "clean", "-fdx", "-q"], cwd=str(eval_dir), check=True)

        try:
            if cand_diff.strip():
                ap_cand = subprocess.run(
                    ["git", "apply", "--whitespace=nowarn", "-"],
                    input=cand_diff,
                    cwd=str(eval_dir),
                    capture_output=True,
                    check=False,
                )
                if ap_cand.returncode != 0:
                    return False

            ap_test = subprocess.run(
                ["git", "apply", "--whitespace=nowarn", "-"],
                input=task.test_patch.encode("utf-8"),
                cwd=str(eval_dir),
                capture_output=True,
                check=False,
            )
            if ap_test.returncode != 0:
                return False

            env = os.environ.copy()
            pp = str((eval_dir / task.pythonpath_sub).resolve())
            env["PYTHONPATH"] = pp + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            env["PYTHONIOENCODING"] = "utf-8"
            proc = subprocess.run(
                pytest_cmd,
                cwd=str(eval_dir),
                env=env,
                capture_output=True,
                timeout=60,
                check=False,
            )
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            return False
        finally:
            subprocess.run(["git", "reset", "--hard", "-q", "HEAD"], cwd=str(eval_dir), check=False)
            subprocess.run(["git", "clean", "-fdx", "-q"], cwd=str(eval_dir), check=False)

    return MaterializedTask(
        repo_dir=repo_dir,
        hidden_eval_fn=_hidden_eval,
        python_executable=str(task.python_executable),
        pythonpath_sub=task.pythonpath_sub,
    )
