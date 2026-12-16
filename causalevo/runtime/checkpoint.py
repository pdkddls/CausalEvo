from __future__ import annotations

import hashlib
import os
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


class CheckpointError(RuntimeError):
    """Raised when workspace snapshot capture or restore fails."""


@dataclass
class RestoredBranch:
    branch_id: str
    branch_dir: Path
    checkpoint: Checkpoint
    restore_ms: float

    def cleanup(self) -> None:
        if self.branch_dir.exists():
            shutil.rmtree(self.branch_dir, ignore_errors=True)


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
    """Compute SHA-256 of every tracked + non-ignored untracked file currently on disk.

    Explicitly excludes .git/ and files matched by .gitignore (non-recoverable boundary).
    """
    proc = _run_git(
        ["ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=repo_dir,
    )
    raw_items = [x for x in proc.stdout.split(b"\x00") if x]
    # Deduplicate while preserving deterministic sorted order
    rel_paths = sorted({p.decode("utf-8", errors="surrogateescape") for p in raw_items})
    fingerprint: dict[str, str] = {}
    for rel in rel_paths:
        full = repo_dir / rel
        if full.is_file():
            fingerprint[rel] = hashlib.sha256(full.read_bytes()).hexdigest()
    return fingerprint


class CheckpointManager:
    """Constrained Rebuildable Checkpoint engine.

    Design invariants:
    1. Snapshots state BEFORE action step_idx executes (S_{t-1}).
    2. Uses an isolated temporary GIT_INDEX_FILE so the agent's real .git/index is NEVER mutated.
    3. Captures BOTH working-tree state (tracked unstaged/staged edits & deletions) AND the real
       staging index state, plus all non-ignored untracked files via ContentAddressedArtifactStore.
    4. Restores into a fresh isolated branch directory (Branch A edits never affect Branch B).
    """

    def __init__(
        self,
        store: SQLiteStore,
        artifacts: ContentAddressedArtifactStore,
        branches_root: str | Path,
        *,
        image_digest: str = "local-python",
    ) -> None:
        self.store = store
        self.artifacts = artifacts
        self.branches_root = Path(branches_root)
        self.branches_root.mkdir(parents=True, exist_ok=True)
        self.image_digest = image_digest

    def capture_pre_action(
        self,
        *,
        repo_dir: str | Path,
        run_id: str,
        step_idx: int,
        role: str,
        parent_checkpoint_id: str | None = None,
        artifact_hashes: list[str] | None = None,
        message_prefix: list[dict[str, Any]] | None = None,
        handoff_payload: dict[str, Any] | None = None,
        remaining_budget: dict[str, Any] | None = None,
        model_config_snapshot: dict[str, Any] | None = None,
        tool_config_snapshot: dict[str, Any] | None = None,
    ) -> Checkpoint:
        repo = Path(repo_dir).resolve()
        if not (repo / ".git").exists():
            raise CheckpointError(f"Not a git repository: {repo}")

        ckpt_id = f"ckpt_{run_id}_s{step_idx}_{uuid.uuid4().hex[:8]}"
        base_commit = _run_git(["rev-parse", "HEAD"], cwd=repo).stdout.decode().strip()

        # 1. Capture the agent's REAL staging index tree without modifying .git/index
        real_index_tree_oid = _run_git(["write-tree"], cwd=repo).stdout.decode().strip()

        # 2. Capture working-tree tracked edits & deletions via an ISOLATED temp GIT_INDEX_FILE
        git_dir = Path(
            _run_git(["rev-parse", "--absolute-git-dir"], cwd=repo).stdout.decode().strip()
        )
        real_index = git_dir / "index"
        with tempfile.TemporaryDirectory(prefix="causalevo_idx_") as tmp_dir:
            tmp_index = Path(tmp_dir) / "index"
            if real_index.exists():
                shutil.copy2(real_index, tmp_index)
            iso_env = {"GIT_INDEX_FILE": str(tmp_index)}
            # Update tracked modifications & deletions ONLY in the temp index
            _run_git(["add", "-u"], cwd=repo, env_override=iso_env)
            workspace_tree_oid = (
                _run_git(["write-tree"], cwd=repo, env_override=iso_env)
                .stdout.decode()
                .strip()
            )

        # 3. Pin workspace_tree_oid and real_index_tree_oid so git gc never drops them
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

        # Also pin real_index_tree_oid if it differs from workspace_tree_oid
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

        # 4. Capture all non-ignored untracked files into the content-addressed store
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
            if not full.is_file():
                continue
            raw_bytes = full.read_bytes()
            handle = self.artifacts.put_bytes(
                raw_bytes,
                media_type="application/octet-stream",
                metadata={"kind": "untracked_snapshot", "rel_path": rel, "ckpt_id": ckpt_id},
            )
            st = full.stat()
            untracked_manifest.append(
                UntrackedFileRecord(
                    rel_path=rel,
                    sha256=handle.sha256,
                    size_bytes=handle.size_bytes,
                    is_executable=bool(st.st_mode & stat.S_IXUSR),
                )
            )

        # 5. Deterministic content hash over workspace tree + real index + untracked files
        h = hashlib.sha256()
        h.update(workspace_tree_oid.encode())
        h.update(b"|")
        h.update(real_index_tree_oid.encode())
        for u in untracked_manifest:
            h.update(f"|{u.rel_path}:{u.sha256}".encode())
        workspace_content_hash = h.hexdigest()

        ckpt = Checkpoint(
            checkpoint_id=ckpt_id,
            run_id=run_id,
            parent_checkpoint_id=parent_checkpoint_id,
            step_idx=step_idx,
            role=role,
            image_digest=self.image_digest,
            source_repo_path=str(repo),
            base_commit=base_commit,
            workspace_tree_oid=workspace_tree_oid,
            real_index_tree_oid=real_index_tree_oid,
            pinned_ref=pinned_ref,
            untracked_manifest=untracked_manifest,
            artifact_hashes=sorted(set(artifact_hashes or [])),
            workspace_content_hash=workspace_content_hash,
            message_prefix=list(message_prefix or []),
            handoff_payload=handoff_payload,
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
        branch_dir = (self.branches_root / branch_id).resolve()
        if branch_dir.exists():
            shutil.rmtree(branch_dir)

        source_repo = Path(ckpt.source_repo_path)
        if not source_repo.exists():
            raise CheckpointError(f"Source repository missing: {source_repo}")

        # Self-contained clone (NO --shared alternates host path!) so branch_dir is 100%
        # mountable into Docker containers (/testbed) and safely supports nested forking.
        _run_git(
            ["clone", "--no-hardlinks", "--no-checkout", str(source_repo), str(branch_dir)],
            cwd=self.branches_root,
        )

        # Fetch the pinned checkpoint commit(s) explicitly so workspace_tree_oid & real_index_tree_oid
        # exist inside branch_dir's own self-contained .git/objects store.
        refspecs = [f"{ckpt.pinned_ref}:{ckpt.pinned_ref}"]
        if ckpt.real_index_tree_oid != ckpt.workspace_tree_oid:
            refspecs.append(f"{ckpt.pinned_ref}_idx:{ckpt.pinned_ref}_idx")
        _run_git(["fetch", str(source_repo), *refspecs], cwd=branch_dir)

        # Detach HEAD at base_commit
        _run_git(["checkout", "--detach", ckpt.base_commit], cwd=branch_dir)

        # Materialize the exact working tree (tracked staged/unstaged edits & deletions)
        _run_git(["read-tree", "--reset", "-u", ckpt.workspace_tree_oid], cwd=branch_dir)

        # Restore the exact real staging index WITHOUT touching the working tree
        _run_git(["read-tree", ckpt.real_index_tree_oid], cwd=branch_dir)

        # Materialize every non-ignored untracked file from the content-addressed store
        for rec in ckpt.untracked_manifest:
            dst = branch_dir / rec.rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(self.artifacts.get_bytes(rec.sha256))
            if rec.is_executable and os.name != "nt":
                dst.chmod(dst.stat().st_mode | stat.S_IXUSR)

        restore_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return RestoredBranch(
            branch_id=branch_id,
            branch_dir=branch_dir,
            checkpoint=ckpt,
            restore_ms=restore_ms,
        )
