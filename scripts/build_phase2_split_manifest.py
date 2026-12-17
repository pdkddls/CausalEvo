from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causalevo.evaluation.action_cache import canonical_json_sha256

SEED = 20261217
PHASE1B_ANCHORS = [
    "sphinx-doc__sphinx-10435",
    "sympy__sympy-24066",
    "sphinx-doc__sphinx-10466",
    "sphinx-doc__sphinx-11445",
    "sympy__sympy-22456",
]


def _classify_historical_41() -> dict[str, list[str]]:
    p1_report = json.loads(Path(r"D:\causalevo_data\v3_phase1a\phase1a_report.json").read_text(encoding="utf-8"))
    p1_ids = {r["task_id"] for r in p1_report["results"]}
    p2_ids = {"psf__requests-6028"}

    resolved_map: dict[str, bool] = {}
    for dbp in [
        Path(r"D:\causalevo_data\live_swebench_v2\causalevo_bench.db"),
        Path(r"D:\causalevo_data\live_swebench_v2_fused\causalevo_v2.db"),
    ]:
        conn = sqlite3.connect(dbp)
        for tid, res in conn.execute("SELECT task_id, resolved FROM runs WHERE branch_id='main'"):
            resolved_map[str(tid)] = bool(res)
        conn.close()

    buckets: dict[str, list[str]] = {"P1": [], "P2": [], "ZERO_EDIT": [], "SUCCESS": []}
    for tid, res in sorted(resolved_map.items()):
        if tid in p1_ids:
            buckets["P1"].append(tid)
        elif tid in p2_ids:
            buckets["P2"].append(tid)
        elif res:
            buckets["SUCCESS"].append(tid)
        else:
            buckets["ZERO_EDIT"].append(tid)
    return buckets


def main() -> int:
    rng = random.Random(SEED)
    hist = _classify_historical_41()
    total_hist = sum(len(v) for v in hist.values())
    assert total_hist == 41, f"Expected 41 unique historical tasks, got {total_hist}: { {k: len(v) for k, v in hist.items()} }"

    # Deterministically shuffle non-anchor pools
    p1_rem = [t for t in hist["P1"] if t not in PHASE1B_ANCHORS]
    z_rem = [t for t in hist["ZERO_EDIT"] if t not in PHASE1B_ANCHORS]
    s_rem = [t for t in hist["SUCCESS"] if t not in PHASE1B_ANCHORS]
    rng.shuffle(p1_rem)
    rng.shuffle(z_rem)
    rng.shuffle(s_rem)

    # Train (10): 5 Phase 1B anchors (3 P1 + 2 Zero-Edit) + 1 P1 + 2 Zero-Edit + 2 Success
    train_ids = list(PHASE1B_ANCHORS) + p1_rem[:1] + z_rem[:2] + s_rem[:2]
    assert len(train_ids) == 10

    # Dev (8): 2 P1 + 2 Zero-Edit + 1 P2 (psf__requests-6028) + 3 Success
    dev_ids = p1_rem[1:3] + z_rem[2:4] + list(hist["P2"]) + s_rem[2:5]
    assert len(dev_ids) == 8

    # Unseen (16): 1 pylint + 3 sphinx + 12 deterministic seed-shuffled fresh sympy (4 sympy held back untouched)
    fresh = json.loads(
        Path(r"D:\causalevo_data\swebench_cache\verified_windows_tasks_v3_fresh.json").read_text(encoding="utf-8")
    )
    fresh_pylint = sorted(r["instance_id"] for r in fresh if r["repo"] == "pylint-dev/pylint")
    fresh_sphinx = sorted(r["instance_id"] for r in fresh if r["repo"] == "sphinx-doc/sphinx")
    fresh_sympy = sorted(r["instance_id"] for r in fresh if r["repo"] == "sympy/sympy")
    rng.shuffle(fresh_sympy)

    unseen_ids = fresh_pylint[:1] + fresh_sphinx[:3] + fresh_sympy[:12]
    held_back_sympy = fresh_sympy[12:]
    assert len(unseen_ids) == 16

    # Strict pairwise disjointness assertion
    assert set(train_ids).isdisjoint(set(dev_ids))
    assert set(train_ids).isdisjoint(set(unseen_ids))
    assert set(dev_ids).isdisjoint(set(unseen_ids))

    manifest = {
        "version": "v3_phase2_r2_frozen",
        "split_seed": SEED,
        "unseen_manifest_frozen": True,
        "unseen_replacement_after_execution": False,
        "historical_audit_counts": {k: len(v) for k, v in hist.items()},
        "train_task_ids": train_ids,
        "dev_task_ids": dev_ids,
        "test_task_ids": unseen_ids,
        "held_back_untouched_sympy": held_back_sympy,
    }
    manifest["manifest_sha256"] = canonical_json_sha256(manifest)

    out_path = Path(r"D:\causalevo_data\v3_phase2\split_manifest_r2_frozen.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[FROZEN MANIFEST WRITTEN] {out_path}")
    print(f"  historical={manifest['historical_audit_counts']} (total={total_hist})")
    print(f"  train({len(train_ids)})={train_ids}")
    print(f"  dev({len(dev_ids)})={dev_ids}")
    print(f"  unseen({len(unseen_ids)})={unseen_ids}")
    print(f"  held_back_sympy({len(held_back_sympy)})={held_back_sympy}")
    print(f"  sha256={manifest['manifest_sha256'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
