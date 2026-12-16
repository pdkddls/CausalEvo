# CausalEvo

Execution-Dependency-Driven Failure Recovery and Feedback-Based Policy Self-Evolution for Multi-Agent Software Engineering.

## W1 Scope (Current Milestone)
- Constrained Rebuildable Checkpoint engine (`causalevo/runtime/checkpoint.py`):
  - Captures state **before** decision $t$ ($S_{t-1}$)
  - Uses an isolated temporary `GIT_INDEX_FILE` so the agent's real `.git/index` is never mutated
  - Tracks unstaged modifications, staged modifications, deletions, untracked files (stored in content-addressed store), and explicitly declares non-recoverable boundaries (`.gitignore` files, OS packages, external `/tmp` state)
- Content-addressed immutable artifact store (`causalevo/tracing/artifacts.py`)
- SQLite single source of truth + JSONL exporter (`causalevo/memory/store.py`)
- Per-task unified budget ledger & hard budget caps (`causalevo/evaluation/budget.py`)
- Zero-LLM `Snapshot Conformance Test` (`causalevo/evaluation/conformance_test.py` & `tests/test_snapshot_conformance.py`)
- `mini-swe-agent` adapter (`causalevo/runtime/miniswe_adapter.py`)

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
.\.venv\Scripts\pytest
.\.venv\Scripts\python -m causalevo.evaluation.conformance_test --iterations 5
```

## Known Non-Recoverable State Boundaries (Explicitly Declared)
Our Constrained Rebuildable Checkpoint guarantees faithful workspace & artifact restoration **within the repository worktree and content-addressed artifact store**, under a fixed container image / Python environment. It does **NOT** snapshot or restore:
1. Files matched by `.gitignore` (e.g. `.pytest_cache`, `__pycache__`, ignored local secrets/build artifacts) unless explicitly promoted to artifacts;
2. System-level mutations outside the workspace (e.g. `pip install`, `apt-get`, edits under `/tmp` or `/etc`, background daemon state);
3. External network side effects (mitigated by disabling network access inside Docker evaluation sandboxes).
