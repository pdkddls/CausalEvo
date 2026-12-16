from __future__ import annotations

import argparse
from pathlib import Path

from causalevo.dashboard.server import create_dashboard_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch CausalEvo interactive observability & policy dashboard.")
    parser.add_argument("--data-dir", type=Path, default=Path(".causalevo_data/w5_demo"))
    parser.add_argument("--db", type=Path, default=None, help="Explicit path to SQLite DB (defaults to <data-dir>/causalevo_bench.db).")
    parser.add_argument("--report", type=Path, default=None, help="Explicit path to benchmark_report.json.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    db_path = args.db or (args.data_dir / "causalevo_bench.db")
    report_path = args.report or (args.data_dir / "benchmark_report.json")
    server = create_dashboard_server(
        db_path=db_path, report_path=report_path, host=args.host, port=args.port
    )
    print(f"CausalEvo Dashboard listening on http://{args.host}:{args.port} (db={db_path})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down CausalEvo Dashboard...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
