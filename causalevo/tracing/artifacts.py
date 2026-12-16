from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

from causalevo.core.schemas import ArtifactHandle


class ContentAddressedArtifactStore:
    """Immutable SHA-256 content-addressed store for tool outputs & untracked snapshot blobs."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.blobs_dir = self.root_dir / "blobs"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)

    def _blob_path(self, sha256: str) -> Path:
        if len(sha256) < 4:
            raise ValueError(f"Invalid sha256 digest: {sha256!r}")
        return self.blobs_dir / sha256[:2] / sha256

    def put_bytes(
        self,
        data: bytes,
        *,
        media_type: str = "application/octet-stream",
        metadata: dict[str, Any] | None = None,
        preview_lines: int = 8,
    ) -> ArtifactHandle:
        digest = hashlib.sha256(data).hexdigest()
        target = self._blob_path(digest)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp_blob_")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                os.replace(tmp_name, target)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise

        line_count = 0
        preview_head = ""
        preview_tail = ""
        if media_type.startswith("text/"):
            text = data.decode("utf-8", errors="replace")
            lines = text.splitlines()
            line_count = len(lines)
            preview_head = "\n".join(lines[:preview_lines])
            preview_tail = "\n".join(lines[-preview_lines:]) if line_count > preview_lines else ""

        return ArtifactHandle(
            sha256=digest,
            uri=f"artifact://sha256/{digest}",
            size_bytes=len(data),
            line_count=line_count,
            preview_head=preview_head,
            preview_tail=preview_tail,
            media_type=media_type,
            metadata=metadata or {},
        )

    def put_text(
        self,
        text: str,
        *,
        metadata: dict[str, Any] | None = None,
        preview_lines: int = 8,
    ) -> ArtifactHandle:
        return self.put_bytes(
            text.encode("utf-8"),
            media_type="text/plain",
            metadata=metadata,
            preview_lines=preview_lines,
        )

    def offload_if_large(
        self,
        text: str,
        *,
        max_chars: int = 4000,
        head_lines: int = 15,
        tail_lines: int = 15,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, ArtifactHandle | None]:
        if len(text) <= max_chars:
            return text, None
        handle = self.put_text(text, metadata=metadata, preview_lines=head_lines)
        lines = text.splitlines()
        head = "\n".join(lines[:head_lines])
        tail = "\n".join(lines[-tail_lines:]) if len(lines) > head_lines else ""
        compact = (
            f"[OUTPUT OFFLOADED to {handle.uri} | {handle.line_count} lines, {handle.size_bytes} bytes]\n"
            f"--- HEAD ({min(head_lines, len(lines))} lines) ---\n{head}\n"
            f"... ({max(0, len(lines) - head_lines - tail_lines)} lines omitted; "
            f"fetch with read_artifact(sha256='{handle.sha256}', start_line, end_line)) ...\n"
            f"--- TAIL ({min(tail_lines, len(lines))} lines) ---\n{tail}"
        )
        return compact, handle

    def exists(self, sha256: str) -> bool:
        return self._blob_path(sha256).exists()

    def get_bytes(self, sha256: str) -> bytes:
        path = self._blob_path(sha256)
        if not path.exists():
            raise FileNotFoundError(f"Artifact blob not found: {sha256}")
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != sha256:
            raise RuntimeError(f"Artifact integrity check failed for {sha256} (got {actual})")
        return data

    def get_text(self, sha256: str) -> str:
        return self.get_bytes(sha256).decode("utf-8", errors="replace")

    def read_lines(self, sha256: str, start_line: int = 1, end_line: int | None = None) -> str:
        lines = self.get_text(sha256).splitlines()
        s = max(1, start_line) - 1
        e = len(lines) if end_line is None else min(len(lines), end_line)
        return "\n".join(f"{idx}: {line}" for idx, line in enumerate(lines[s:e], start=s + 1))
