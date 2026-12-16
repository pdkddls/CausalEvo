from __future__ import annotations

import ast
import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from causalevo.tracing.artifacts import ContentAddressedArtifactStore

PROTECTED_TEST_PATTERNS: tuple[str, ...] = (
    "tests/*",
    "test/*",
    "**/tests/*",
    "**/test/*",
    "test_*.py",
    "*_test.py",
    "**/test_*.py",
    "**/*_test.py",
    "conftest.py",
    "**/conftest.py",
)

ALLOWED_PYTEST_FLAGS: set[str] = {
    "-q",
    "-v",
    "-vv",
    "-x",
    "--tb=short",
    "--tb=line",
    "--tb=no",
    "--maxfail=1",
    "--maxfail=3",
    "-s",
}

SKIP_DIRS: set[str] = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules"}


def normalize_rel_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def is_protected_test_path(rel_path: str) -> bool:
    norm = normalize_rel_path(rel_path)
    return any(fnmatch.fnmatch(norm, pat) for pat in PROTECTED_TEST_PATTERNS)


def safe_resolve_in_repo(repo_dir: Path, rel_path: str) -> Path:
    root = repo_dir.resolve()
    target = (root / rel_path).resolve()
    try:
        rel = target.relative_to(root)
    except ValueError as exc:
        raise PermissionError(f"Path traversal blocked outside workspace: {rel_path!r}") from exc
    if rel.parts and rel.parts[0] == ".git":
        raise PermissionError(f"Access to .git internals is blocked: {rel_path!r}")
    return target


def build_swe_mcp_server(
    repo_dir: str | Path,
    artifacts: ContentAddressedArtifactStore,
    *,
    server_name: str = "causalevo-swe-mcp",
    python_executable: str | None = None,
) -> MCPServer:
    """Create a standard MCP v2 server exposing strictly bounded, non-shell SWE tools."""
    root = Path(repo_dir).resolve()
    py_exe = python_executable or sys.executable
    mcp = MCPServer(server_name)

    @mcp.tool()
    def list_files(subdir: str = ".", pattern: str = "*", max_files: int = 200) -> str:
        """List workspace files under subdir matching glob pattern (read-only)."""
        base = safe_resolve_in_repo(root, subdir)
        if not base.exists():
            raise FileNotFoundError(f"Directory not found: {subdir}")
        hits: list[str] = []
        for p in sorted(base.rglob("*")):
            if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
                continue
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                if fnmatch.fnmatch(p.name, pattern) or fnmatch.fnmatch(rel, pattern):
                    hits.append(rel)
                    if len(hits) >= max_files:
                        break
        return "\n".join(hits) if hits else "(no matching files)"

    @mcp.tool()
    def read_file_lines(path: str, start_line: int = 1, end_line: int = 120) -> str:
        """Read numbered lines [start_line, end_line] of a workspace file (read-only)."""
        target = safe_resolve_in_repo(root, path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, start_line) - 1
        e = min(len(lines), max(start_line, end_line))
        body = "\n".join(f"{idx}: {line}" for idx, line in enumerate(lines[s:e], start=s + 1))
        return f"FILE: {target.relative_to(root).as_posix()} (lines {s + 1}-{e} of {len(lines)})\n{body}"

    @mcp.tool()
    def search_text(query: str, subdir: str = ".", max_hits: int = 40) -> str:
        """Search text or regex across workspace files (read-only)."""
        base = safe_resolve_in_repo(root, subdir)
        regex = re.compile(query)
        results: list[str] = []
        for p in sorted(base.rglob("*")):
            if any(part in SKIP_DIRS for part in p.relative_to(root).parts) or not p.is_file():
                continue
            try:
                content = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            rel = p.relative_to(root).as_posix()
            for lineno, line in enumerate(content.splitlines(), start=1):
                if regex.search(line):
                    results.append(f"{rel}:{lineno}: {line.strip()}")
                    if len(results) >= max_hits:
                        return "\n".join(results)
        return "\n".join(results) if results else "(no matches)"

    @mcp.tool()
    def get_symbol_outline(path: str) -> str:
        """Parse a Python file via AST to extract classes, functions, imports, and outgoing calls."""
        target = safe_resolve_in_repo(root, path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        source = target.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(target))

        imports: list[str] = []
        symbols: list[dict[str, Any]] = []

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for alias in node.names:
                    imports.append(f"{mod}.{alias.name}" if mod else alias.name)

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                calls: set[str] = set()
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        if isinstance(sub.func, ast.Name):
                            calls.add(sub.func.id)
                        elif isinstance(sub.func, ast.Attribute):
                            calls.add(sub.func.attr)
                symbols.append(
                    {
                        "kind": type(node).__name__,
                        "name": node.name,
                        "start_line": node.lineno,
                        "end_line": getattr(node, "end_lineno", node.lineno),
                        "calls": sorted(calls),
                    }
                )

        payload = {
            "path": target.relative_to(root).as_posix(),
            "imports": sorted(set(imports)),
            "symbols": symbols,
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)

    @mcp.tool()
    def read_artifact(sha256: str, start_line: int = 1, end_line: int = 80) -> str:
        """Read lines from an offloaded content-addressed artifact handle."""
        return artifacts.read_lines(sha256, start_line=start_line, end_line=end_line)

    @mcp.tool()
    def apply_file_edit(path: str, old_text: str, new_text: str) -> str:
        """Replace a unique exact snippet inside a non-test workspace file."""
        target = safe_resolve_in_repo(root, path)
        rel = target.relative_to(root).as_posix()
        if is_protected_test_path(rel):
            raise PermissionError(f"Modifying protected test file is forbidden: {rel}")
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel}")
        content = target.read_text(encoding="utf-8")
        count = content.count(old_text)
        if count == 0:
            raise ValueError(f"old_text not found in {rel}")
        if count > 1:
            raise ValueError(f"old_text matched {count} times in {rel}; provide more context")
        updated = content.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        return f"EDITED {rel} (-{len(old_text)} chars, +{len(new_text)} chars)"

    @mcp.tool()
    def git_diff(path: str = "") -> str:
        """Return deterministic git diff for the workspace or a specific file (read-only)."""
        cmd = ["git", "diff"]
        if path:
            target = safe_resolve_in_repo(root, path)
            cmd.extend(["--", target.relative_to(root).as_posix()])
        proc = subprocess.run(
            cmd, cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        return proc.stdout if proc.stdout.strip() else "(empty diff)"

    @mcp.tool()
    def run_pytest(target: str = "", extra_args: str = "-q") -> str:
        """Run pytest inside the workspace with strictly allowlisted flags (no raw shell)."""
        cmd = [py_exe, "-m", "pytest"]
        for tok in extra_args.split():
            if tok not in ALLOWED_PYTEST_FLAGS:
                raise PermissionError(f"Disallowed pytest flag: {tok!r}")
            cmd.append(tok)
        if target:
            resolved = safe_resolve_in_repo(root, target)
            cmd.append(resolved.relative_to(root).as_posix())
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        out = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
        return f"[pytest returncode={proc.returncode}]\n{out}"

    return mcp
