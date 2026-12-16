from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import anyio
from mcp import Client
from mcp.server.mcpserver import MCPServer

from causalevo.core.schemas import MCPAuditRecord, ToolAccessEdge
from causalevo.mcp_proxy.server import (
    build_swe_mcp_server,
    is_protected_test_path,
    normalize_rel_path,
    safe_resolve_in_repo,
)
from causalevo.memory.store import SQLiteStore
from causalevo.runtime.role_runner import MCPToolCallResult
from causalevo.tracing.artifacts import ContentAddressedArtifactStore

DEFAULT_ROLE_TOOL_ALLOWLIST: dict[str, set[str]] = {
    "explorer": {
        "list_files",
        "read_file_lines",
        "search_text",
        "get_symbol_outline",
        "read_artifact",
        "git_diff",
    },
    "patcher": {
        "list_files",
        "read_file_lines",
        "search_text",
        "get_symbol_outline",
        "read_artifact",
        "apply_file_edit",
        "git_diff",
    },
    "verifier": {
        "list_files",
        "read_file_lines",
        "search_text",
        "get_symbol_outline",
        "read_artifact",
        "git_diff",
        "run_pytest",
    },
}


def _extract_mcp_text(result: Any) -> tuple[str, bool]:
    is_error = bool(getattr(result, "isError", False))
    content = getattr(result, "content", None) or []
    parts: list[str] = []
    for block in content:
        txt = getattr(block, "text", None)
        if txt is not None:
            parts.append(str(txt))
        else:
            parts.append(str(block))
    return "\n".join(parts), is_error


class RoleMCPProxy:
    """Governance & observability proxy sitting in front of a standard MCP v2 Server.

    Responsibilities:
    1. Strict per-role RBAC allowlist (no raw shell tool exists or is ever permitted).
    2. Pre-call workspace boundary & protected-test-file enforcement.
    3. Real standard MCP protocol invocation via `mcp.Client` with hard timeout.
    4. Large-output offloading to ContentAddressedArtifactStore.
    5. Persistent MCP audit trail + structured ToolAccessEdge emission (tiered evidence levels)
       to feed W3's ExecutionDependencyGraph.
    """

    def __init__(
        self,
        *,
        repo_dir: str | Path,
        store: SQLiteStore,
        artifacts: ContentAddressedArtifactStore,
        mcp_server: MCPServer | None = None,
        role_allowlist: dict[str, set[str]] | None = None,
        tool_timeout_seconds: float = 60.0,
        max_output_chars: int = 4000,
    ) -> None:
        self.repo_dir = Path(repo_dir).resolve()
        self.store = store
        self.artifacts = artifacts
        self.mcp_server = mcp_server or build_swe_mcp_server(self.repo_dir, self.artifacts)
        self.role_allowlist = {
            k: set(v) for k, v in (role_allowlist or DEFAULT_ROLE_TOOL_ALLOWLIST).items()
        }
        self.tool_timeout_seconds = tool_timeout_seconds
        self.max_output_chars = max_output_chars
        self._tool_catalog_cache: list[dict[str, Any]] | None = None
        # Track files previously read in each run so writes can be tagged `write_after_read`
        self._read_files_by_run: dict[str, set[str]] = {}

    async def _async_discover_tools(self) -> list[dict[str, Any]]:
        async with Client(self.mcp_server, read_timeout_seconds=self.tool_timeout_seconds) as client:
            res = await client.list_tools()
            catalog: list[dict[str, Any]] = []
            for t in res.tools:
                schema = getattr(t, "inputSchema", None) or {}
                props = list((schema.get("properties") or {}).keys())
                catalog.append(
                    {
                        "name": t.name,
                        "description": (t.description or "").strip(),
                        "params": props,
                        "input_schema": schema,
                    }
                )
            return catalog

    async def _async_call_mcp_tool(self, tool_name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        async with Client(self.mcp_server, read_timeout_seconds=self.tool_timeout_seconds) as client:
            with anyio.fail_after(self.tool_timeout_seconds):
                res = await client.call_tool(tool_name, arguments)
            return _extract_mcp_text(res)

    def list_allowed_tools(self, role: str) -> list[dict[str, Any]]:
        if self._tool_catalog_cache is None:
            self._tool_catalog_cache = anyio.run(self._async_discover_tools)
        allowed = self.role_allowlist.get(role, set())
        return [t for t in self._tool_catalog_cache if t["name"] in allowed]

    def _validate_policy(self, role: str, tool_name: str, arguments: dict[str, Any]) -> str | None:
        allowed = self.role_allowlist.get(role)
        if allowed is None:
            return f"Unknown role: {role!r}"
        if tool_name not in allowed:
            return f"Role {role!r} is NOT permitted to call tool {tool_name!r}"

        # Enforce workspace containment on any path/subdir/target argument
        for key in ("path", "subdir", "target"):
            val = arguments.get(key)
            if isinstance(val, str) and val.strip():
                try:
                    safe_resolve_in_repo(self.repo_dir, val)
                except PermissionError as exc:
                    return str(exc)

        if tool_name == "apply_file_edit":
            path_arg = str(arguments.get("path", ""))
            if is_protected_test_path(path_arg):
                return f"Protected test file edit blocked for role {role!r}: {path_arg}"

        return None

    def _emit_edges(
        self,
        *,
        run_id: str,
        step_idx: int,
        role: str,
        tool_name: str,
        arguments: dict[str, Any],
        raw_output: str,
        allowed: bool,
        succeeded: bool,
        duration_ms: float,
        artifact_sha256: str | None,
        error: str,
    ) -> None:
        read_set = self._read_files_by_run.setdefault(run_id, set())

        if not allowed:
            self.store.append_tool_edge(
                ToolAccessEdge(
                    edge_id=f"ed_{uuid.uuid4().hex[:10]}",
                    run_id=run_id,
                    step_idx=step_idx,
                    role=role,
                    tool_name=tool_name,
                    access_kind="denied",
                    target_path=str(arguments.get("path") or arguments.get("target") or "") or None,
                    evidence_level="security_denial",
                    allowed=False,
                    duration_ms=duration_ms,
                    error=error,
                )
            )
            return

        if tool_name == "read_artifact":
            self.store.append_tool_edge(
                ToolAccessEdge(
                    edge_id=f"ed_{uuid.uuid4().hex[:10]}",
                    run_id=run_id,
                    step_idx=step_idx,
                    role=role,
                    tool_name=tool_name,
                    access_kind="artifact_read",
                    artifact_sha256=str(arguments.get("sha256", "")) or None,
                    evidence_level="explicit_artifact",
                    allowed=True,
                    duration_ms=duration_ms,
                    error=error,
                )
            )
            return

        if tool_name == "get_symbol_outline":
            rel = normalize_rel_path(str(arguments.get("path", "")))
            if succeeded and rel:
                read_set.add(rel)
                try:
                    parsed = json.loads(raw_output)
                    sym_names = [s.get("name") for s in parsed.get("symbols", []) if s.get("name")]
                except Exception:
                    sym_names = []
                if sym_names:
                    for sym in sym_names:
                        self.store.append_tool_edge(
                            ToolAccessEdge(
                                edge_id=f"ed_{uuid.uuid4().hex[:10]}",
                                run_id=run_id,
                                step_idx=step_idx,
                                role=role,
                                tool_name=tool_name,
                                access_kind="symbol_parse",
                                target_path=rel,
                                symbol_name=str(sym),
                                artifact_sha256=artifact_sha256,
                                evidence_level="symbol_ast",
                                allowed=True,
                                duration_ms=duration_ms,
                            )
                        )
                    return

        if tool_name == "apply_file_edit":
            rel = normalize_rel_path(str(arguments.get("path", "")))
            ev_level = "write_after_read" if rel in read_set else "file_access"
            self.store.append_tool_edge(
                ToolAccessEdge(
                    edge_id=f"ed_{uuid.uuid4().hex[:10]}",
                    run_id=run_id,
                    step_idx=step_idx,
                    role=role,
                    tool_name=tool_name,
                    access_kind="write",
                    target_path=rel or None,
                    artifact_sha256=artifact_sha256,
                    evidence_level=ev_level,  # type: ignore[arg-type]
                    allowed=True,
                    duration_ms=duration_ms,
                    error=error,
                )
            )
            return

        if tool_name == "run_pytest":
            tgt = normalize_rel_path(str(arguments.get("target", ""))) or None
            self.store.append_tool_edge(
                ToolAccessEdge(
                    edge_id=f"ed_{uuid.uuid4().hex[:10]}",
                    run_id=run_id,
                    step_idx=step_idx,
                    role=role,
                    tool_name=tool_name,
                    access_kind="test",
                    target_path=tgt,
                    artifact_sha256=artifact_sha256,
                    evidence_level="file_access",
                    allowed=True,
                    duration_ms=duration_ms,
                    error=error,
                )
            )
            return

        # Default read-only file/search tools
        rel = normalize_rel_path(str(arguments.get("path") or arguments.get("subdir") or ""))
        if succeeded and tool_name == "read_file_lines" and rel:
            read_set.add(rel)
        self.store.append_tool_edge(
            ToolAccessEdge(
                edge_id=f"ed_{uuid.uuid4().hex[:10]}",
                run_id=run_id,
                step_idx=step_idx,
                role=role,
                tool_name=tool_name,
                access_kind="read",
                target_path=rel or None,
                artifact_sha256=artifact_sha256,
                evidence_level="file_access",
                allowed=True,
                duration_ms=duration_ms,
                error=error,
            )
        )

    def call_tool(
        self,
        *,
        run_id: str,
        step_idx: int,
        role: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> MCPToolCallResult:
        t0 = time.perf_counter()
        denial = self._validate_policy(role, tool_name, arguments)
        if denial is not None:
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            msg = f"[MCP ACCESS DENIED] {denial}"
            self.store.append_mcp_audit(
                MCPAuditRecord(
                    audit_id=f"aud_{uuid.uuid4().hex[:10]}",
                    run_id=run_id,
                    step_idx=step_idx,
                    role=role,
                    tool_name=tool_name,
                    arguments=arguments,
                    allowed=False,
                    denial_reason=denial,
                    succeeded=False,
                    duration_ms=dur_ms,
                    raw_output_chars=len(msg),
                    returned_chars=len(msg),
                    error=denial,
                )
            )
            self._emit_edges(
                run_id=run_id,
                step_idx=step_idx,
                role=role,
                tool_name=tool_name,
                arguments=arguments,
                raw_output=msg,
                allowed=False,
                succeeded=False,
                duration_ms=dur_ms,
                artifact_sha256=None,
                error=denial,
            )
            return MCPToolCallResult(
                tool_name=tool_name,
                allowed=False,
                succeeded=False,
                raw_output=msg,
                compact_output=msg,
                duration_seconds=dur_ms / 1000.0,
                error=denial,
            )

        raw_output = ""
        error_msg = ""
        succeeded = False
        try:
            raw_output, is_err = anyio.run(self._async_call_mcp_tool, tool_name, arguments)
            succeeded = not is_err
            if is_err:
                error_msg = raw_output[:300]
        except TimeoutError:
            error_msg = f"MCP tool {tool_name!r} timed out after {self.tool_timeout_seconds}s"
            raw_output = f"[MCP TIMEOUT] {error_msg}"
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            raw_output = f"[MCP ERROR] {error_msg}"

        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        compact_output, handle = self.artifacts.offload_if_large(
            raw_output,
            max_chars=self.max_output_chars,
            metadata={"run_id": run_id, "step_idx": step_idx, "role": role, "tool": tool_name},
        )
        art_sha = handle.sha256 if handle is not None else None

        self.store.append_mcp_audit(
            MCPAuditRecord(
                audit_id=f"aud_{uuid.uuid4().hex[:10]}",
                run_id=run_id,
                step_idx=step_idx,
                role=role,
                tool_name=tool_name,
                arguments=arguments,
                allowed=True,
                succeeded=succeeded,
                duration_ms=dur_ms,
                raw_output_chars=len(raw_output),
                returned_chars=len(compact_output),
                artifact_sha256=art_sha,
                error=error_msg,
            )
        )
        self._emit_edges(
            run_id=run_id,
            step_idx=step_idx,
            role=role,
            tool_name=tool_name,
            arguments=arguments,
            raw_output=raw_output,
            allowed=True,
            succeeded=succeeded,
            duration_ms=dur_ms,
            artifact_sha256=art_sha,
            error=error_msg,
        )
        return MCPToolCallResult(
            tool_name=tool_name,
            allowed=True,
            succeeded=succeeded,
            raw_output=raw_output,
            compact_output=compact_output,
            artifact_handle=handle,
            duration_seconds=dur_ms / 1000.0,
            error=error_msg,
        )
