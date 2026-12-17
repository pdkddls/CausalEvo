from __future__ import annotations

import ast
import fnmatch
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from causalevo.tracing.artifacts import ContentAddressedArtifactStore

# All patterns are matched case-insensitively on normalized POSIX relative paths
PROTECTED_TEST_PATTERNS: tuple[str, ...] = (
    "tests/*",
    "test/*",
    "*/tests/*",
    "*/test/*",
    "test_*.py",
    "*_test.py",
    "*/test_*.py",
    "*/*_test.py",
    "conftest.py",
    "*/conftest.py",
    "pytest.ini",
    "*/pytest.ini",
    "pyproject.toml",
    "*/pyproject.toml",
    "tox.ini",
    "*/tox.ini",
    "setup.cfg",
    "*/setup.cfg",
)

ALLOWED_PYTEST_FLAGS: set[str] = {
    "-q",
    "-v",
    "-vv",
    "-x",
    "--tb=short",
    "--tb=long",
    "--tb=line",
    "--tb=no",
    "--maxfail=1",
    "--maxfail=3",
    "-s",
}

SKIP_DIRS: set[str] = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules"}


def normalize_rel_path(path: str) -> str:
    norm = path.replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def is_protected_test_path(rel_path: str) -> bool:
    norm = normalize_rel_path(rel_path).lower()
    return any(fnmatch.fnmatch(norm, pat) for pat in PROTECTED_TEST_PATTERNS)


def _check_no_symlink_components(root: Path, raw_target: Path) -> None:
    """Reject any symlink component inside workspace to prevent symlink escape attacks."""
    cur = root
    try:
        rel_parts = raw_target.relative_to(root).parts
    except ValueError:
        return
    for part in rel_parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            break
        if stat.S_ISLNK(st.st_mode):
            raise PermissionError(f"Symlink access blocked by security policy: {cur.relative_to(root).as_posix()!r}")


def safe_resolve_in_repo(repo_dir: Path, rel_path: str) -> Path:
    if not rel_path or rel_path.startswith("~"):
        raise PermissionError(f"Invalid workspace path: {rel_path!r}")
    p_raw = Path(rel_path)
    if p_raw.is_absolute() or (len(rel_path) >= 2 and rel_path[1] == ":"):
        raise PermissionError(f"Absolute or drive-qualified path blocked: {rel_path!r}")

    root = repo_dir.resolve()
    unres = root / p_raw
    _check_no_symlink_components(root, unres)

    target = unres.resolve()
    try:
        rel = target.relative_to(root)
    except ValueError as exc:
        raise PermissionError(f"Path traversal blocked outside workspace: {rel_path!r}") from exc
    if rel.parts and rel.parts[0].lower() == ".git":
        raise PermissionError(f"Access to .git internals is blocked: {rel_path!r}")
    return target


def _is_regular_non_symlink(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode)


PYTEST_NODE_SUFFIX_RE = re.compile(r"^[A-Za-z0-9_.\[\], \-=/()]+$")


def validate_pytest_target(root: Path, target: str) -> str:
    """Validate a workspace pytest file/dir path OR node ID (`path/to/test.py::TestCls::test_fn`)."""
    t_clean = target.strip()
    if t_clean.startswith("-"):
        raise PermissionError(f"Pytest target must be a workspace path, not a flag: {t_clean!r}")
    parts = t_clean.split("::")
    file_part = parts[0].strip()
    resolved = safe_resolve_in_repo(root, file_part)
    if not resolved.exists():
        raise FileNotFoundError(f"Pytest target not found: {file_part!r}")
    rel_file = resolved.relative_to(root).as_posix()
    if len(parts) == 1:
        return rel_file
    for seg in parts[1:]:
        if not seg or seg.startswith("-") or not PYTEST_NODE_SUFFIX_RE.match(seg):
            raise PermissionError(f"Invalid pytest node selector segment: {seg!r}")
    return "::".join([rel_file, *parts[1:]])


def build_swe_mcp_server(
    repo_dir: str | Path,
    artifacts: ContentAddressedArtifactStore,
    *,
    server_name: str = "causalevo-swe-mcp",
    python_executable: str | None = None,
    pythonpath_sub: str = ".",
) -> MCPServer:
    """Create a standard MCP v2 server exposing strictly bounded, non-shell SWE tools."""
    root = Path(repo_dir).resolve()
    py_exe = python_executable or sys.executable
    mcp = MCPServer(server_name)

    @mcp.tool()
    def list_files(subdir: str = ".", pattern: str = "*", max_files: int = 200) -> str:
        """List workspace files under relative subdir matching glob pattern (default '.', '*', up to max_files)."""
        base = safe_resolve_in_repo(root, subdir)
        if not base.exists():
            raise FileNotFoundError(f"Directory not found: {subdir}")
        hits: list[str] = []
        for p in sorted(base.rglob("*")):
            if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
                continue
            if not _is_regular_non_symlink(p):
                continue
            rel = p.relative_to(root).as_posix()
            if fnmatch.fnmatch(p.name, pattern) or fnmatch.fnmatch(rel, pattern):
                hits.append(rel)
                if len(hits) >= max_files:
                    break
        return "\n".join(hits) if hits else "(no matching files)"

    @mcp.tool()
    def read_file_lines(path: str, start_line: int = 1, end_line: int = 120) -> str:
        """Read 1-based inclusive numbered lines [start_line, end_line] of a repo-relative file path."""
        target = safe_resolve_in_repo(root, path)
        if not _is_regular_non_symlink(target):
            raise FileNotFoundError(f"Regular file not found: {path}")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, start_line) - 1
        e = min(len(lines), max(start_line, end_line))
        body = "\n".join(f"{idx}: {line}" for idx, line in enumerate(lines[s:e], start=s + 1))
        return f"FILE: {target.relative_to(root).as_posix()} (lines {s + 1}-{e} of {len(lines)})\n{body}"

    @mcp.tool()
    def search_text(query: str, subdir: str = ".", max_hits: int = 40) -> str:
        """Search regex/text query across workspace files under relative subdir (default '.', up to max_hits)."""
        base = safe_resolve_in_repo(root, subdir)
        try:
            regex = re.compile(query)
        except re.error:
            regex = re.compile(re.escape(query))
        results: list[str] = []
        for p in sorted(base.rglob("*")):
            if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
                continue
            if not _is_regular_non_symlink(p):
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
        if not _is_regular_non_symlink(target):
            raise FileNotFoundError(f"Regular file not found: {path}")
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
        """Read 1-based inclusive lines [start_line, end_line] from an authorized offloaded artifact sha256."""
        return artifacts.read_lines(sha256, start_line=start_line, end_line=end_line)

    @mcp.tool()
    def apply_file_edit(path: str, old_text: str, new_text: str) -> str:
        """Replace one exact unique old_text snippet with new_text in a repo-relative non-test file path."""
        target = safe_resolve_in_repo(root, path)
        rel = target.relative_to(root).as_posix()
        if is_protected_test_path(rel):
            raise PermissionError(f"Modifying protected test/config file is forbidden: {rel}")
        if not _is_regular_non_symlink(target):
            raise FileNotFoundError(f"Regular file not found: {rel}")
        raw_bytes = target.read_bytes()
        newline_style = "\r\n" if b"\r\n" in raw_bytes else "\n"
        content = raw_bytes.decode("utf-8").replace("\r\n", "\n")
        old_norm = old_text.replace("\r\n", "\n")
        new_norm = new_text.replace("\r\n", "\n")
        count = content.count(old_norm)
        if count == 0:
            raise ValueError(f"old_text not found in {rel}")
        if count > 1:
            raise ValueError(f"old_text matched {count} times in {rel}; provide more context")
        updated = content.replace(old_norm, new_norm, 1)
        if newline_style == "\r\n":
            updated = updated.replace("\n", "\r\n")
        target.write_bytes(updated.encode("utf-8"))
        return f"EDITED {rel} (-{len(old_norm)} chars, +{len(new_norm)} chars)"

    @mcp.tool()
    def git_diff(path: str = "") -> str:
        """Return deterministic git diff against HEAD for workspace or a specific file."""
        cmd = ["git", "diff", "HEAD"]
        if path:
            target = safe_resolve_in_repo(root, path)
            cmd.extend(["--", target.relative_to(root).as_posix()])
        proc = subprocess.run(
            cmd, cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        return proc.stdout if proc.stdout.strip() else "(empty diff)"

    @mcp.tool()
    def run_pytest(target: str = "", extra_args: str = "-q") -> str:
        """Run pytest on repo-relative target path or node ID (e.g. 'tests/test_a.py::test_fn') with allowlisted extra_args (e.g. '-q', '-v', '-x', '--tb=short', '-k expr')."""
        cmd = [py_exe, "-m", "pytest"]
        tokens = extra_args.split()
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok == "-k":
                if i + 1 >= len(tokens):
                    raise PermissionError("Flag '-k' requires a keyword expression")
                expr_parts: list[str] = []
                i += 1
                while i < len(tokens) and not tokens[i].startswith("-"):
                    piece = tokens[i].strip("'\"")
                    if not piece or not re.match(r"^[A-Za-z0-9_()]+$", piece):
                        raise PermissionError(f"Disallowed pytest -k token: {tokens[i]!r}")
                    expr_parts.append(piece)
                    i += 1
                if not expr_parts:
                    raise PermissionError("Flag '-k' requires a keyword expression")
                cmd.extend(["-k", " ".join(expr_parts)])
                continue
            if tok not in ALLOWED_PYTEST_FLAGS:
                raise PermissionError(f"Disallowed pytest flag: {tok!r}")
            cmd.append(tok)
            i += 1
        if target:
            cmd.append(validate_pytest_target(root, target))
        env = os.environ.copy()
        pp = str((root / pythonpath_sub).resolve())
        env["PYTHONPATH"] = pp + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        out = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
        return f"[pytest returncode={proc.returncode}]\n{out}"

    return mcp
