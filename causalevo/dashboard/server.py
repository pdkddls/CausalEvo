from __future__ import annotations

import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from causalevo.dashboard.data_loader import DashboardDataService

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_dashboard_server(
    *,
    db_path: str | Path,
    report_path: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a local-only zero-dependency HTTP server serving CausalEvo's interactive dashboard."""
    service = DashboardDataService(
        db_path=Path(db_path),
        report_path=Path(report_path) if report_path else None,
    )
    index_html = (STATIC_DIR / "index.html").read_bytes()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep console clean during tests & CLI usage

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, body: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            try:
                if path in {"/", "/index.html"}:
                    self._send_html(index_html)
                elif path == "/api/overview":
                    self._send_json(service.get_overview())
                elif path == "/api/runs":
                    main_only = qs.get("main_only", ["false"])[0].lower() in {"1", "true", "yes"}
                    self._send_json({"runs": service.list_runs(main_only=main_only)})
                elif path.startswith("/api/runs/") and path.endswith("/graph"):
                    run_id = urllib.parse.unquote(path[len("/api/runs/") : -len("/graph")])
                    self._send_json(service.get_run_graph(run_id))
                elif path == "/api/recovery_records":
                    self._send_json({"records": service.list_recovery_records()})
                elif path == "/api/policies":
                    self._send_json({"policies": service.list_policies()})
                elif path == "/api/benchmark":
                    rep = service.get_benchmark_report()
                    if rep is None:
                        self._send_json({"error": "No benchmark_report.json found"}, HTTPStatus.NOT_FOUND)
                    else:
                        self._send_json(rep)
                else:
                    self._send_json({"error": f"Unknown route: {path}"}, HTTPStatus.NOT_FOUND)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": repr(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/policies/rollback":
                self._send_json({"error": f"Unknown POST route: {parsed.path}"}, HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                body = json.loads(raw)
                version = str(body.get("policy_version", "")).strip()
                if not version:
                    self._send_json({"error": "Missing policy_version"}, HTTPStatus.BAD_REQUEST)
                    return
                res = service.rollback_policy(version)
                self._send_json(res, HTTPStatus.OK)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.CONFLICT)
            except Exception as exc:
                self._send_json({"error": repr(exc)}, HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, port), _Handler)
