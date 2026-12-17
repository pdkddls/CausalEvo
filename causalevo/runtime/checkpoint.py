from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from causalevo.core.schemas import Checkpoint, UntrackedFileRecord
from causalevo.memory.store import SQLiteStore
from causalevo.tracing.artifacts import ContentAddressedArtifactStore

BRANCH_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")


class CheckpointError(RuntimeError):
    """Raised when workspace snapshot capture or restore fails."""


def _handle_remove_readonly(func: Any, path: str, exc: BaseException) -> None:
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


@dataclass
class RestoredBranch:
    branch_id: str
    branch_dir: Path
    checkpoint: Checkpoint
    restore_ms: float

    def cleanup(self) -> None:
        if self.branch_dir.exists():
            shutil.rmtree(self.branch_dir, onexc=_handle_remove_readonly)


def _run_git(
    args: list[str],
    cwd: Path,
    *,
    env_override: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    env = os.environ.copy()
    if env_override:
        env.update(env_override)
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        check=False,
    )
    if check and proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise CheckpointError(f"git {' '.join(args)} failed (rc={proc.returncode}): {err}")
    return proc


def compute_workspace_fingerprint(repo_dir: Path) -> dict[str, str]:
    """Compute SHA-256 of every tracked + non-ignored untracked regular file on disk.

    Uses lstat so symlinks are never silently followed outside the workspace.
    """
    proc = _run_git(
        ["ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=repo_dir,
    )
    raw_items = [x for x in proc.stdout.split(b"\x00") if x]
    rel_paths = sorted({p.decode("utf-8", errors="surrogateescape") for p in raw_items})
    fingerprint: dict[str, str] = {}
    for rel in rel_paths:
        full = repo_dir / rel
        try:
            st = os.lstat(full)
        except FileNotFoundError:
            continue
        if stat.S_ISREG(st.st_mode):
            fingerprint[rel] = hashlib.sha256(full.read_bytes()).hexdigest()
    return fingerprint


def compute_workspace_content_hash(repo_dir: Path) -> str:
    """Compute exact content hash matching `Checkpoint.workspace_content_hash` without mutating .git/index."""
    repo = Path(repo_dir).resolve()
    git_dir = Path(_run_git(["rev-parse", "--absolute-git-dir"], cwd=repo).stdout.decode().strip())
    real_index = git_dir / "index"
    with tempfile.TemporaryDirectory(prefix="causalevo_hash_idx_") as tmp_dir:
        tmp_index = Path(tmp_dir) / "index"
        if real_index.exists():
            shutil.copy2(real_index, tmp_index)
        iso_env = {"GIT_INDEX_FILE": str(tmp_index)}
        real_index_tree_oid = (
            _run_git(["write-tree"], cwd=repo, env_override=iso_env).stdout.decode().strip()
        )
        _run_git(["add", "-u"], cwd=repo, env_override=iso_env)
        workspace_tree_oid = (
            _run_git(["write-tree"], cwd=repo, env_override=iso_env).stdout.decode().strip()
        )

    untracked_proc = _run_git(["ls-files", "--others", "--exclude-standard", "-z"], cwd=repo)
    untracked_paths = sorted(
        p.decode("utf-8", errors="surrogateescape")
        for p in untracked_proc.stdout.split(b"\x00")
        if p
    )
    h = hashlib.sha256()
    h.update(workspace_tree_oid.encode())
    h.update(b"|")
    h.update(real_index_tree_oid.encode())
    for rel in untracked_paths:
        full = repo / rel
        try:
            st = os.lstat(full)
        except FileNotFoundError:
            continue
        if stat.S_ISREG(st.st_mode):
            sha = hashlib.sha256(full.read_bytes()).hexdigest()
            is_exec = int(bool(st.st_mode & stat.S_IXUSR))
            h.update(f"|{rel}:{sha}:{is_exec}".encode())
    return h.hexdigest()


class CheckpointManager:
    """Constrained Rebuildable Checkpoint engine backed by a persistent bare Git vault.

    Fixes applied from Codex P0/P1 code review:
    - P0-2: Persists all pinned checkpoint refs into a dedicated bare `vault.git` so nested
      forks succeed even AFTER the parent temporary branch directory is cleaned up, and
      restored branches NEVER depend on host `alternates` paths (Docker-safe).
    - P0-3: Strict branch_name regex validation, root containment check, and refuse overwrite
      if branch directory already exists.
    - P0-4: Uses `os.lstat` on untracked files to reject symlinks rather than following them.
    - P1: Copies `.git/index` to an isolated temp `GIT_INDEX_FILE` BEFORE computing EITHER
      `real_index_tree_oid` or `workspace_tree_oid`, so the agent's real `.git/index` is never
      even read-modified; includes executable mode bit in `workspace_content_hash`.
    """

    def __init__(
        self,
        store: SQLiteStore,
        artifacts: ContentAddressedArtifactStore,
        branches_root: str | Path,
        *,
        vault_dir: str | Path | None = None,
        image_digest: str = "local-python",
    ) -> None:
        self.store = store
        self.artifacts = artifacts
        self.branches_root = Path(branches_root).resolve()
        self.branches_root.mkdir(parents=True, exist_ok=True)
        self.vault_dir = (
            Path(vault_dir).resolve()
            if vault_dir is not None
            else (self.branches_root.parent / "checkpoint_vault.git").resolve()
        )
        self._ensure_bare_vault()
        self.image_digest = image_digest

    def _ensure_bare_vault(self) -> None:
        if not (self.vault_dir / "HEAD").exists():
            self.vault_dir.mkdir(parents=True, exist_ok=True)
            _run_git(["init", "--bare"], cwd=self.vault_dir)

    def _validate_branch_dir(self, branch_id: str) -> Path:
        if not BRANCH_NAME_RE.match(branch_id) or ".." in branch_id:
            raise CheckpointError(f"Invalid branch_id {branch_id!r}; must match {BRANCH_NAME_RE.pattern}")
        branch_dir = (self.branches_root / branch_id).resolve()
        try:
            branch_dir.relative_to(self.branches_root)
        except ValueError as exc:
            raise CheckpointError(f"Branch path escapes branches_root: {branch_id!r}") from exc
        if branch_dir.exists():
            raise CheckpointError(
                f"Branch directory already exists (refusing destructive overwrite): {branch_dir}"
            )
        return branch_dir

    def capture_pre_action(
        self,
        *,
        repo_dir: str | Path,
        run_id: str,
        step_idx: int,
        role: str,
        root_run_id: str | None = None,
        branch_id: str = "main",
        parent_checkpoint_id: str | None = None,
        artifact_hashes: list[str] | None = None,
        authorized_artifacts_by_role: dict[str, list[str]] | None = None,
        message_prefix: list[dict[str, Any]] | None = None,
        handoff_payload: dict[str, Any] | None = None,
        fsm_state: dict[str, Any] | None = None,
        remaining_budget: dict[str, Any] | None = None,
        model_config_snapshot: dict[str, Any] | None = None,
        tool_config_snapshot: dict[str, Any] | None = None,
    ) -> Checkpoint:
        repo = Path(repo_dir).resolve()
        if not (repo / ".git").exists():
            raise CheckpointError(f"Not a git repository: {repo}")

        ckpt_id = f"ckpt_{run_id}_s{step_idx}_{uuid.uuid4().hex[:8]}"
        base_commit = _run_git(["rev-parse", "HEAD"], cwd=repo).stdout.decode().strip()

        # Copy real .git/index FIRST into an isolated temp index so real .git/index is NEVER touched
        git_dir = Path(
            _run_git(["rev-parse", "--absolute-git-dir"], cwd=repo).stdout.decode().strip()
        )
        real_index = git_dir / "index"
        with tempfile.TemporaryDirectory(prefix="causalevo_idx_") as tmp_dir:
            tmp_index = Path(tmp_dir) / "index"
            if real_index.exists():
                shutil.copy2(real_index, tmp_index)
            iso_env = {"GIT_INDEX_FILE": str(tmp_index)}
            # 1. Exact staged index tree from copied temp index
            real_index_tree_oid = (
                _run_git(["write-tree"], cwd=repo, env_override=iso_env)
                .stdout.decode()
                .strip()
            )
            # 2. Working-tree tracked edits & deletions ONLY in temp index
            _run_git(["add", "-u"], cwd=repo, env_override=iso_env)
            workspace_tree_oid = (
                _run_git(["write-tree"], cwd=repo, env_override=iso_env)
                .stdout.decode()
                .strip()
            )

        # 3. Create pinned commit(s) and push into persistent bare vault.git (survives parent cleanup!)
        pinned_ref = f"refs/causalevo/ckpts/{ckpt_id}"
        git_ident_env = {
            "GIT_AUTHOR_NAME": "CausalEvo",
            "GIT_AUTHOR_EMAIL": "checkpoint@causalevo.local",
            "GIT_COMMITTER_NAME": "CausalEvo",
            "GIT_COMMITTER_EMAIL": "checkpoint@causalevo.local",
        }
        pin_commit = (
            _run_git(
                [
                    "commit-tree",
                    workspace_tree_oid,
                    "-p",
                    base_commit,
                    "-m",
                    f"causalevo checkpoint {ckpt_id} (index={real_index_tree_oid})",
                ],
                cwd=repo,
                env_override=git_ident_env,
            )
            .stdout.decode()
            .strip()
        )
        _run_git(["update-ref", pinned_ref, pin_commit], cwd=repo)

        push_specs = [f"{pinned_ref}:{pinned_ref}"]
        if real_index_tree_oid != workspace_tree_oid:
            idx_commit = (
                _run_git(
                    [
                        "commit-tree",
                        real_index_tree_oid,
                        "-p",
                        base_commit,
                        "-m",
                        f"causalevo real-index {ckpt_id}",
                    ],
                    cwd=repo,
                    env_override=git_ident_env,
                )
                .stdout.decode()
                .strip()
            )
            _run_git(["update-ref", f"{pinned_ref}_idx", idx_commit], cwd=repo)
            push_specs.append(f"{pinned_ref}_idx:{pinned_ref}_idx")

        # Push full object closure into persistent bare vault so future forks never depend on repo_dir!
        _run_git(["push", "--no-verify", str(self.vault_dir), *push_specs], cwd=repo)

        # 4. Capture all non-ignored untracked regular files (reject symlinks via lstat!)
        untracked_proc = _run_git(
            ["ls-files", "--others", "--exclude-standard", "-z"], cwd=repo
        )
        untracked_paths = sorted(
            p.decode("utf-8", errors="surrogateescape")
            for p in untracked_proc.stdout.split(b"\x00")
            if p
        )
        untracked_manifest: list[UntrackedFileRecord] = []
        for rel in untracked_paths:
            full = repo / rel
            try:
                st = os.lstat(full)
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(st.st_mode):
                raise CheckpointError(
                    f"Untracked symlink refused by checkpoint security boundary: {rel!r}"
                )
            if not stat.S_ISREG(st.st_mode):
                continue
            raw_bytes = full.read_bytes()
            handle = self.artifacts.put_bytes(
                raw_bytes,
                media_type="application/octet-stream",
                metadata={"kind": "untracked_snapshot", "rel_path": rel, "ckpt_id": ckpt_id},
            )
            untracked_manifest.append(
                UntrackedFileRecord(
                    rel_path=rel,
                    sha256=handle.sha256,
                    size_bytes=handle.size_bytes,
                    is_executable=bool(st.st_mode & stat.S_IXUSR),
                )
            )

        # 5. Deterministic content hash including mode bit
        h = hashlib.sha256()
        h.update(workspace_tree_oid.encode())
        h.update(b"|")
        h.update(real_index_tree_oid.encode())
        for u in untracked_manifest:
            h.update(f"|{u.rel_path}:{u.sha256}:{int(u.is_executable)}".encode())
        workspace_content_hash = h.hexdigest()

        ckpt = Checkpoint(
            checkpoint_id=ckpt_id,
            run_id=run_id,
            root_run_id=root_run_id or run_id,
            branch_id=branch_id,
            parent_checkpoint_id=parent_checkpoint_id,
            step_idx=step_idx,
            role=role,
            image_digest=self.image_digest,
            source_repo_path=str(repo),
            vault_repo_path=str(self.vault_dir),
            base_commit=base_commit,
            workspace_tree_oid=workspace_tree_oid,
            real_index_tree_oid=real_index_tree_oid,
            pinned_ref=pinned_ref,
            untracked_manifest=untracked_manifest,
            artifact_hashes=sorted(set(artifact_hashes or [])),
            authorized_artifacts_by_role={
                k: sorted(set(v)) for k, v in (authorized_artifacts_by_role or {}).items()
            },
            workspace_content_hash=workspace_content_hash,
            message_prefix=list(message_prefix or []),
            handoff_payload=handoff_payload,
            fsm_state=dict(fsm_state or {}),
            remaining_budget=dict(remaining_budget or {}),
            model_config_snapshot=dict(model_config_snapshot or {}),
            tool_config_snapshot=dict(tool_config_snapshot or {}),
        )
        self.store.save_checkpoint(ckpt)
        return ckpt

    def restore_to_branch(
        self,
        checkpoint_id: str,
        *,
        branch_name: str | None = None,
        verify_artifacts: bool = True,
    ) -> RestoredBranch:
        t0 = time.perf_counter()
        ckpt = self.store.get_checkpoint(checkpoint_id)
        if ckpt is None:
            raise CheckpointError(f"Checkpoint not found: {checkpoint_id}")

        if verify_artifacts:
            for digest in ckpt.artifact_hashes:
                if not self.artifacts.exists(digest):
                    raise CheckpointError(
                        f"Referenced artifact {digest} missing for checkpoint {checkpoint_id}"
                    )

        branch_id = branch_name or f"br_{checkpoint_id}_{uuid.uuid4().hex[:6]}"
        branch_dir = self._validate_branch_dir(branch_id)

        vault = Path(ckpt.vault_repo_path) if ckpt.vault_repo_path else self.vault_dir
        if not (vault / "HEAD").exists():
            raise CheckpointError(f"Persistent checkpoint vault missing: {vault}")

        # Create completely self-contained repo & fetch ONLY the checkpoint ref closure from bare vault.
        # Works even if source_repo_path was deleted (nested fork after cleanup) and creates ZERO alternates!
        branch_dir.mkdir(parents=True, exist_ok=False)
        try:
            _run_git(["init"], cwd=branch_dir)
            refspecs = [f"{ckpt.pinned_ref}:{ckpt.pinned_ref}"]
            if ckpt.real_index_tree_oid != ckpt.workspace_tree_oid:
                refspecs.append(f"{ckpt.pinned_ref}_idx:{ckpt.pinned_ref}_idx")
            _run_git(["fetch", "--no-tags", str(vault), *refspecs], cwd=branch_dir)

            # Verify object closure explicitly
            _run_git(["cat-file", "-e", f"{ckpt.workspace_tree_oid}^{{tree}}"], cwd=branch_dir)
            _run_git(["cat-file", "-e", f"{ckpt.real_index_tree_oid}^{{tree}}"], cwd=branch_dir)

            # Detach HEAD at base_commit, materialize working tree, then restore exact staging index
            _run_git(["checkout", "--detach", ckpt.base_commit], cwd=branch_dir)
            _run_git(["read-tree", "--reset", "-u", ckpt.workspace_tree_oid], cwd=branch_dir)
            _run_git(["read-tree", ckpt.real_index_tree_oid], cwd=branch_dir)

            # Materialize non-ignored untracked files
            for rec in ckpt.untracked_manifest:
                dst = (branch_dir / rec.rel_path).resolve()
                try:
                    dst.relative_to(branch_dir)
                except ValueError as exc:
                    raise CheckpointError(f"Untracked restore path escapes branch: {rec.rel_path!r}") from exc
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(self.artifacts.get_bytes(rec.sha256))
                if rec.is_executable and os.name != "nt":
                    dst.chmod(dst.stat().st_mode | stat.S_IXUSR)

            # Verify no host alternates leaked
            if (branch_dir / ".git" / "objects" / "info" / "alternates").exists():
                raise CheckpointError("Unexpected git alternates file found in restored branch")
        except Exception:
            shutil.rmtree(branch_dir, ignore_errors=True)
            raise

        restore_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return RestoredBranch(
            branch_id=branch_id,
            branch_dir=branch_dir,
            checkpoint=ckpt,
            restore_ms=restore_ms,
        )
