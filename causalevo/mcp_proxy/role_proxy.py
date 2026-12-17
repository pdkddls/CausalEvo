from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import re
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

PYTEST_RC_RE = re.compile(r"^\[pytest returncode=(-?\d+)\]", re.MULTILINE)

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
    is_error = bool(getattr(result, "is_error", False) or getattr(result, "isError", False))
    content = getattr(result, "content", None) or []
    parts: list[str] = []
    for block in content:
        txt = getattr(block, "text", None)
        if txt is not None:
            parts.append(str(txt))
        else:
            parts.append(str(block))
    return "\n".join(parts), is_error


def _run_coro_sync(fn: Any, *args: Any) -> Any:
    """Run an async callable safely even if already inside an active event loop."""
    try:
        asyncio.get_running_loop()
        in_loop = True
    except RuntimeError:
        in_loop = False

    if not in_loop:
        return anyio.run(fn, *args)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(anyio.run, fn, *args).result()


class RoleMCPProxy:
    """Governance, authorization & evidence-edge proxy over a standard MCP v2 Server.

    Fixes applied from Codex P0/P1 code review:
    - P0-4: Case-insensitive protected test/config guards & symlink rejection.
    - P0-5: Validates run_pytest target is a workspace path (not a flag) & parses real exit code.
    - P0-8: Failed writes emit `access_kind="write_failed"` / `evidence_level="failed_attempt"`
      (never bogus `write` edges); read-set scoped by `(root_run_id, branch_id, role)`.
    - P0-9: Explicit per-(run, branch, role) Artifact Access Authorization — cross-role or
      cross-task artifact reads are denied unless explicitly granted via handoff.
    - P1: Safe sync wrapper when invoked inside an active event loop + async API `acall_tool`.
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
        python_executable: str | None = None,
        pythonpath_sub: str = ".",
    ) -> None:
        self.repo_dir = Path(repo_dir).resolve()
        self.store = store
        self.artifacts = artifacts
        self.python_executable = python_executable
        self.pythonpath_sub = pythonpath_sub
        self.mcp_server = mcp_server or build_swe_mcp_server(
            self.repo_dir,
            self.artifacts,
            python_executable=python_executable,
            pythonpath_sub=pythonpath_sub,
        )
        self.role_allowlist = {
            k: set(v) for k, v in (role_allowlist or DEFAULT_ROLE_TOOL_ALLOWLIST).items()
        }
        self.tool_timeout_seconds = tool_timeout_seconds
        self.max_output_chars = max_output_chars
        self._tool_catalog_cache: list[dict[str, Any]] | None = None
        # Scoped by (root_run_id, branch_id, role) to prevent cross-role/branch contamination!
        self._read_files_by_scope: dict[tuple[str, str, str], set[str]] = {}
        self._authorized_artifacts: dict[tuple[str, str, str], set[str]] = {}

    def authorize_artifact(self, *, root_run_id: str, branch_id: str, role: str, sha256: str) -> None:
        self._authorized_artifacts.setdefault((root_run_id, branch_id, role), set()).add(sha256)

    def get_authorized_artifacts_map(self, *, root_run_id: str, branch_id: str) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for (rr, br, role), digests in self._authorized_artifacts.items():
            if rr == root_run_id and br == branch_id:
                out[role] = sorted(digests)
        return out

    def load_authorized_artifacts_map(
        self, *, root_run_id: str, branch_id: str, mapping: dict[str, list[str]]
    ) -> None:
        for role, digests in mapping.items():
            self._authorized_artifacts.setdefault((root_run_id, branch_id, role), set()).update(digests)

    async def _async_discover_tools(self) -> list[dict[str, Any]]:
        async with Client(self.mcp_server, read_timeout_seconds=self.tool_timeout_seconds) as client:
            res = await client.list_tools()
            catalog: list[dict[str, Any]] = []
            for t in res.tools:
                schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {}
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
            self._tool_catalog_cache = _run_coro_sync(self._async_discover_tools)
        allowed = self.role_allowlist.get(role, set())
        return [t for t in self._tool_catalog_cache if t["name"] in allowed]

    def _get_tool_schema(self, tool_name: str) -> dict[str, Any] | None:
        if self._tool_catalog_cache is None:
            self._tool_catalog_cache = _run_coro_sync(self._async_discover_tools)
        for t in self._tool_catalog_cache:
            if t["name"] == tool_name:
                schema = t.get("input_schema")
                return schema if isinstance(schema, dict) else None
        return None

    @staticmethod
    def _matches_json_type(val: Any, expected: Any) -> bool:
        if expected is None:
            return True
        if isinstance(expected, list):
            return any(RoleMCPProxy._matches_json_type(val, t) for t in expected)
        if expected == "string":
            return isinstance(val, str)
        if expected == "integer":
            return type(val) is int
        if expected == "number":
            return type(val) in (int, float)
        if expected == "boolean":
            return type(val) is bool
        if expected == "array":
            return isinstance(val, list)
        if expected == "object":
            return isinstance(val, dict)
        if expected == "null":
            return val is None
        return True

    def _validate_arguments_against_schema(
        self, tool_name: str, arguments: Any
    ) -> str | None:
        """Validate tool_args against the live MCP server inputSchema (single source of truth).

        Returns a structured JSON error string on mismatch so LLMs can self-correct without
        mutating files or wasting tool execution, or None when valid.
        """
        if not isinstance(arguments, dict):
            return json.dumps(
                {
                    "error": "INVALID_TOOL_ARGUMENTS",
                    "tool_name": tool_name,
                    "detail": f"tool_args must be a JSON object, got {type(arguments).__name__}",
                },
                ensure_ascii=False,
            )
        schema = self._get_tool_schema(tool_name)
        if not schema:
            return None
        props = schema.get("properties") or {}
        required = list(schema.get("required") or [])
        missing = [k for k in required if k not in arguments]
        unexpected = [k for k in arguments.keys() if k not in props]
        type_errors: list[str] = []
        for k, v in arguments.items():
            if k not in props:
                continue
            pspec = props[k] if isinstance(props[k], dict) else {}
            if "type" in pspec and not self._matches_json_type(v, pspec["type"]):
                type_errors.append(
                    f"{k}: expected {pspec['type']}, got {type(v).__name__}"
                )
            elif "anyOf" in pspec and isinstance(pspec["anyOf"], list):
                any_types = [sub.get("type") for sub in pspec["anyOf"] if isinstance(sub, dict) and "type" in sub]
                if any_types and not self._matches_json_type(v, any_types):
                    type_errors.append(
                        f"{k}: expected one of {any_types}, got {type(v).__name__}"
                    )
        if missing or unexpected or type_errors:
            return json.dumps(
                {
                    "error": "INVALID_TOOL_ARGUMENTS",
                    "tool_name": tool_name,
                    "missing": missing,
                    "unexpected": unexpected,
                    "type_errors": type_errors,
                    "expected_properties": sorted(props.keys()),
                    "required": required,
                },
                ensure_ascii=False,
            )
        return None

    def _validate_policy(
        self,
        *,
        root_run_id: str,
        branch_id: str,
        role: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> str | None:
        allowed = self.role_allowlist.get(role)
        if allowed is None:
            return f"Unknown role: {role!r}"
        if tool_name not in allowed:
            return f"Role {role!r} is NOT permitted to call tool {tool_name!r}"

        if not isinstance(arguments, dict):
            return None

        if tool_name == "read_artifact":
            sha = str(arguments.get("sha256", "")).strip()
            permitted = self._authorized_artifacts.get((root_run_id, branch_id, role), set())
            if not sha or sha not in permitted:
                return f"Role {role!r} is NOT authorized to read artifact {sha!r} in branch {branch_id!r}"

        if tool_name == "run_pytest":
            tgt = str(arguments.get("target", "")).strip()
            if tgt.startswith("-"):
                return f"Pytest target cannot start with '-': {tgt!r}"

        for key in ("path", "subdir", "target"):
            val = arguments.get(key)
            if isinstance(val, str) and val.strip():
                check_val = val.split("::", 1)[0].strip() if (tool_name == "run_pytest" and key == "target") else val
                try:
                    safe_resolve_in_repo(self.repo_dir, check_val)
                except PermissionError as exc:
                    return str(exc)

        if tool_name == "apply_file_edit":
            path_arg = str(arguments.get("path", ""))
            if is_protected_test_path(path_arg):
                return f"Protected test/config file edit blocked for role {role!r}: {path_arg}"

        return None

    def _emit_edges(
        self,
        *,
        run_id: str,
        root_run_id: str,
        branch_id: str,
        step_idx: int,
        source_step_id: str,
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
        scope_key = (root_run_id, branch_id, role)
        read_set = self._read_files_by_scope.setdefault(scope_key, set())

        if not allowed:
            self.store.append_tool_edge(
                ToolAccessEdge(
                    edge_id=f"ed_{uuid.uuid4().hex[:10]}",
                    run_id=run_id,
                    root_run_id=root_run_id,
                    branch_id=branch_id,
                    step_idx=step_idx,
                    source_step_id=source_step_id,
                    role=role,
                    tool_name=tool_name,
                    access_kind="denied",
                    target_path=str(arguments.get("path") or arguments.get("target") or "") or None,
                    evidence_level="security_denial",
                    allowed=False,
                    succeeded=False,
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
                    root_run_id=root_run_id,
                    branch_id=branch_id,
                    step_idx=step_idx,
                    source_step_id=source_step_id,
                    role=role,
                    tool_name=tool_name,
                    access_kind="artifact_read",
                    artifact_sha256=str(arguments.get("sha256", "")) or None,
                    evidence_level="explicit_artifact" if succeeded else "failed_attempt",
                    allowed=True,
                    succeeded=succeeded,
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
                                root_run_id=root_run_id,
                                branch_id=branch_id,
                                step_idx=step_idx,
                                source_step_id=source_step_id,
                                role=role,
                                tool_name=tool_name,
                                access_kind="symbol_parse",
                                target_path=rel,
                                symbol_name=str(sym),
                                artifact_sha256=artifact_sha256,
                                evidence_level="symbol_ast",
                                allowed=True,
                                succeeded=True,
                                duration_ms=duration_ms,
                            )
                        )
                    return

        if tool_name == "apply_file_edit":
            rel = normalize_rel_path(str(arguments.get("path", "")))
            if not succeeded:
                # P0-8: Failed edits NEVER emit effective `write` or `write_after_read` edges!
                self.store.append_tool_edge(
                    ToolAccessEdge(
                        edge_id=f"ed_{uuid.uuid4().hex[:10]}",
                        run_id=run_id,
                        root_run_id=root_run_id,
                        branch_id=branch_id,
                        step_idx=step_idx,
                        source_step_id=source_step_id,
                        role=role,
                        tool_name=tool_name,
                        access_kind="write_failed",
                        target_path=rel or None,
                        artifact_sha256=artifact_sha256,
                        evidence_level="failed_attempt",
                        allowed=True,
                        succeeded=False,
                        duration_ms=duration_ms,
                        error=error,
                    )
                )
                return
            ev_level = "write_after_read" if rel in read_set else "file_access"
            self.store.append_tool_edge(
                ToolAccessEdge(
                    edge_id=f"ed_{uuid.uuid4().hex[:10]}",
                    run_id=run_id,
                    root_run_id=root_run_id,
                    branch_id=branch_id,
                    step_idx=step_idx,
                    source_step_id=source_step_id,
                    role=role,
                    tool_name=tool_name,
                    access_kind="write",
                    target_path=rel or None,
                    artifact_sha256=artifact_sha256,
                    evidence_level=ev_level,  # type: ignore[arg-type]
                    allowed=True,
                    succeeded=True,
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
                    root_run_id=root_run_id,
                    branch_id=branch_id,
                    step_idx=step_idx,
                    source_step_id=source_step_id,
                    role=role,
                    tool_name=tool_name,
                    access_kind="test",
                    target_path=tgt,
                    artifact_sha256=artifact_sha256,
                    evidence_level="file_access" if succeeded else "failed_attempt",
                    allowed=True,
                    succeeded=succeeded,
                    duration_ms=duration_ms,
                    error=error,
                )
            )
            return

        rel = normalize_rel_path(str(arguments.get("path") or arguments.get("subdir") or ""))
        if succeeded and tool_name == "read_file_lines" and rel:
            read_set.add(rel)
        self.store.append_tool_edge(
            ToolAccessEdge(
                edge_id=f"ed_{uuid.uuid4().hex[:10]}",
                run_id=run_id,
                root_run_id=root_run_id,
                branch_id=branch_id,
                step_idx=step_idx,
                source_step_id=source_step_id,
                role=role,
                tool_name=tool_name,
                access_kind="read",
                target_path=rel or None,
                artifact_sha256=artifact_sha256,
                evidence_level="file_access" if succeeded else "failed_attempt",
                allowed=True,
                succeeded=succeeded,
                duration_ms=duration_ms,
                error=error,
            )
        )

    def _finalize_call(
        self,
        *,
        run_id: str,
        root_run_id: str,
        branch_id: str,
        step_idx: int,
        role: str,
        tool_name: str,
        arguments: dict[str, Any],
        raw_output: str,
        allowed: bool,
        succeeded: bool,
        error_msg: str,
        dur_ms: float,
    ) -> MCPToolCallResult:
        source_step_id = f"st_{root_run_id}_{branch_id}_{step_idx}"
        if not allowed:
            self.store.append_mcp_audit(
                MCPAuditRecord(
                    audit_id=f"aud_{uuid.uuid4().hex[:10]}",
                    run_id=run_id,
                    root_run_id=root_run_id,
                    branch_id=branch_id,
                    step_idx=step_idx,
                    role=role,
                    tool_name=tool_name,
                    arguments=arguments,
                    allowed=False,
                    denial_reason=error_msg,
                    succeeded=False,
                    duration_ms=dur_ms,
                    raw_output_chars=len(raw_output),
                    returned_chars=len(raw_output),
                    error=error_msg,
                )
            )
            self._emit_edges(
                run_id=run_id,
                root_run_id=root_run_id,
                branch_id=branch_id,
                step_idx=step_idx,
                source_step_id=source_step_id,
                role=role,
                tool_name=tool_name,
                arguments=arguments,
                raw_output=raw_output,
                allowed=False,
                succeeded=False,
                duration_ms=dur_ms,
                artifact_sha256=None,
                error=error_msg,
            )
            return MCPToolCallResult(
                tool_name=tool_name,
                allowed=False,
                succeeded=False,
                raw_output=raw_output,
                compact_output=raw_output,
                duration_seconds=dur_ms / 1000.0,
                error=error_msg,
            )

        compact_output, handle = self.artifacts.offload_if_large(
            raw_output,
            max_chars=self.max_output_chars,
            metadata={
                "run_id": run_id,
                "root_run_id": root_run_id,
                "branch_id": branch_id,
                "step_idx": step_idx,
                "role": role,
                "tool": tool_name,
            },
        )
        art_sha = handle.sha256 if handle is not None else None
        if art_sha is not None:
            # Automatically authorize the producing role to read back its own offloaded artifact
            self.authorize_artifact(
                root_run_id=root_run_id, branch_id=branch_id, role=role, sha256=art_sha
            )

        pytest_rc: int | None = None
        if tool_name == "run_pytest" and succeeded:
            m = PYTEST_RC_RE.search(raw_output)
            if m:
                pytest_rc = int(m.group(1))

        self.store.append_mcp_audit(
            MCPAuditRecord(
                audit_id=f"aud_{uuid.uuid4().hex[:10]}",
                run_id=run_id,
                root_run_id=root_run_id,
                branch_id=branch_id,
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
            root_run_id=root_run_id,
            branch_id=branch_id,
            step_idx=step_idx,
            source_step_id=source_step_id,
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
            pytest_returncode=pytest_rc,
        )

    async def acall_tool(
        self,
        *,
        run_id: str,
        step_idx: int,
        role: str,
        tool_name: str,
        arguments: dict[str, Any],
        root_run_id: str | None = None,
        branch_id: str = "main",
    ) -> MCPToolCallResult:
        rr = root_run_id or run_id
        t0 = time.perf_counter()
        denial = self._validate_policy(
            root_run_id=rr, branch_id=branch_id, role=role, tool_name=tool_name, arguments=arguments
        )
        if denial is not None:
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return self._finalize_call(
                run_id=run_id,
                root_run_id=rr,
                branch_id=branch_id,
                step_idx=step_idx,
                role=role,
                tool_name=tool_name,
                arguments=arguments if isinstance(arguments, dict) else {},
                raw_output=f"[MCP ACCESS DENIED] {denial}",
                allowed=False,
                succeeded=False,
                error_msg=denial,
                dur_ms=dur_ms,
            )

        if self._tool_catalog_cache is None:
            self._tool_catalog_cache = await self._async_discover_tools()
        schema_err = self._validate_arguments_against_schema(tool_name, arguments)
        if schema_err is not None:
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return self._finalize_call(
                run_id=run_id,
                root_run_id=rr,
                branch_id=branch_id,
                step_idx=step_idx,
                role=role,
                tool_name=tool_name,
                arguments=arguments if isinstance(arguments, dict) else {},
                raw_output=schema_err,
                allowed=True,
                succeeded=False,
                error_msg=schema_err,
                dur_ms=dur_ms,
            )

        raw_output = ""
        error_msg = ""
        succeeded = False
        try:
            raw_output, is_err = await self._async_call_mcp_tool(tool_name, arguments)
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
        return self._finalize_call(
            run_id=run_id,
            root_run_id=rr,
            branch_id=branch_id,
            step_idx=step_idx,
            role=role,
            tool_name=tool_name,
            arguments=arguments,
            raw_output=raw_output,
            allowed=True,
            succeeded=succeeded,
            error_msg=error_msg,
            dur_ms=dur_ms,
        )

    def call_tool(
        self,
        *,
        run_id: str,
        step_idx: int,
        role: str,
        tool_name: str,
        arguments: dict[str, Any],
        root_run_id: str | None = None,
        branch_id: str = "main",
    ) -> MCPToolCallResult:
        async def _invoke() -> MCPToolCallResult:
            return await self.acall_tool(
                run_id=run_id,
                step_idx=step_idx,
                role=role,
                tool_name=tool_name,
                arguments=arguments,
                root_run_id=root_run_id,
                branch_id=branch_id,
            )

        return _run_coro_sync(_invoke)
