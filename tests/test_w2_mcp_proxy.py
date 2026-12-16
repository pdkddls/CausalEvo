from __future__ import annotations

import subprocess
from pathlib import Path

from causalevo.mcp_proxy.role_proxy import RoleMCPProxy
from causalevo.memory.store import SQLiteStore
from causalevo.tracing.artifacts import ContentAddressedArtifactStore


def _make_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "math_ops.py").write_text(
        "def helper(x: int) -> int:\n    return x * 2\n\n"
        "def compute(a: int, b: int) -> int:\n    return helper(a) - b\n",
        encoding="utf-8",
    )
    (repo / "src" / "huge.txt").write_text(
        "\n".join(f"log_entry_{i}: secret_token_{i*7}" for i in range(400)),
        encoding="utf-8",
    )
    (repo / "tests" / "test_math_ops.py").write_text(
        "from src.math_ops import compute\n\ndef test_compute():\n    assert compute(3, 4) == 10\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


def test_role_mcp_proxy_rbac_no_shell_bypass_and_audit_edges(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_repo(repo)
    store = SQLiteStore(tmp_path / "state.db")
    arts = ContentAddressedArtifactStore(tmp_path / "arts")
    proxy = RoleMCPProxy(repo_dir=repo, store=store, artifacts=arts, max_output_chars=600)

    # 1. Verify role-scoped tool discovery over REAL MCP v2 protocol
    exp_tools = {t["name"] for t in proxy.list_allowed_tools("explorer")}
    pat_tools = {t["name"] for t in proxy.list_allowed_tools("patcher")}
    ver_tools = {t["name"] for t in proxy.list_allowed_tools("verifier")}

    assert "apply_file_edit" not in exp_tools
    assert "run_pytest" not in exp_tools
    assert "apply_file_edit" in pat_tools
    assert "apply_file_edit" not in ver_tools
    assert "run_pytest" in ver_tools
    # No raw shell escape exists anywhere
    for s in (exp_tools, pat_tools, ver_tools):
        assert "bash" not in s and "shell" not in s

    # 2. Explorer calls AST symbol parser & file read -> emits symbol_ast & file_access edges
    sym = proxy.call_tool(
        run_id="r_mcp",
        step_idx=0,
        role="explorer",
        tool_name="get_symbol_outline",
        arguments={"path": "src/math_ops.py"},
    )
    assert sym.allowed and sym.succeeded
    assert "compute" in sym.raw_output and "helper" in sym.raw_output

    # 3. Security denials: Explorer edit, Patcher test-file edit, Path traversal, Raw shell, Verifier edit
    d1 = proxy.call_tool(
        run_id="r_mcp", step_idx=1, role="explorer", tool_name="apply_file_edit",
        arguments={"path": "src/math_ops.py", "old_text": "-", "new_text": "+"},
    )
    d2 = proxy.call_tool(
        run_id="r_mcp", step_idx=2, role="patcher", tool_name="apply_file_edit",
        arguments={"path": "tests/test_math_ops.py", "old_text": "10", "new_text": "2"},
    )
    d3 = proxy.call_tool(
        run_id="r_mcp", step_idx=3, role="explorer", tool_name="read_file_lines",
        arguments={"path": "../state.db", "start_line": 1, "end_line": 5},
    )
    d4 = proxy.call_tool(
        run_id="r_mcp", step_idx=4, role="patcher", tool_name="bash",
        arguments={"command": "rm -rf tests/"},
    )
    d5 = proxy.call_tool(
        run_id="r_mcp", step_idx=5, role="verifier", tool_name="apply_file_edit",
        arguments={"path": "src/math_ops.py", "old_text": "-", "new_text": "+"},
    )
    for denied in (d1, d2, d3, d4, d5):
        assert not denied.allowed and not denied.succeeded

    # 4. Patcher reads then legally edits -> emits role-scoped write_after_read edge
    pat_read = proxy.call_tool(
        run_id="r_mcp",
        step_idx=6,
        role="patcher",
        tool_name="read_file_lines",
        arguments={"path": "src/math_ops.py", "start_line": 1, "end_line": 10},
    )
    assert pat_read.allowed and pat_read.succeeded

    edit = proxy.call_tool(
        run_id="r_mcp",
        step_idx=7,
        role="patcher",
        tool_name="apply_file_edit",
        arguments={"path": "src/math_ops.py", "old_text": "return helper(a) - b", "new_text": "return helper(a) + b"},
    )
    assert edit.allowed and edit.succeeded

    # 5. Verifier runs real pytest over MCP -> passes!
    tst = proxy.call_tool(
        run_id="r_mcp", step_idx=8, role="verifier", tool_name="run_pytest",
        arguments={"target": "tests/test_math_ops.py", "extra_args": "-q"},
    )
    assert tst.allowed and tst.succeeded and "returncode=0" in tst.raw_output

    # 6. Large output automatically offloads -> on-demand artifact recall works for owning role
    big = proxy.call_tool(
        run_id="r_mcp", step_idx=9, role="explorer", tool_name="read_file_lines",
        arguments={"path": "src/huge.txt", "start_line": 1, "end_line": 400},
    )
    assert big.allowed and big.succeeded and big.artifact_handle is not None
    assert len(big.compact_output) < len(big.raw_output)

    recalled = proxy.call_tool(
        run_id="r_mcp", step_idx=10, role="explorer", tool_name="read_artifact",
        arguments={"sha256": big.artifact_handle.sha256, "start_line": 200, "end_line": 202},
    )
    assert recalled.allowed and recalled.succeeded
    assert "log_entry_198" in recalled.raw_output or "log_entry_199" in recalled.raw_output

    # 7. Verify SQLite audit log & tiered ToolAccessEdges
    audits = store.list_mcp_audits("r_mcp")
    assert len(audits) == 11
    assert sum(1 for a in audits if not a.allowed) == 5

    edges = store.list_tool_edges("r_mcp")
    levels = {e.evidence_level for e in edges}
    assert {"symbol_ast", "security_denial", "write_after_read", "explicit_artifact"} <= levels
