from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from causalevo.attribution.ranker import JudgeCallOutput
from causalevo.core.schemas import EvidenceRef, FindingPacket, VerifyVerdict
from causalevo.runtime.context_manager import CompiledContext
from causalevo.runtime.role_runner import RolePolicy, RoleStepDecision


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    repo: str
    split: Literal["train", "dev", "heldout"]
    failure_mode: Literal["explorer_mislocalization", "patcher_wrong_edit"]
    issue_prompt: str
    files: dict[str, str]
    public_test_path: str
    public_test_code: str
    hidden_test_code: str
    # Ground-truth metadata ONLY for simulated multi-mode policy runner (NEVER visible to live LLM or ranker!)
    sim_decoy_file: str
    sim_decoy_old: str
    sim_decoy_new: str
    sim_real_file: str
    sim_real_symbol: str
    sim_bug_old: str
    sim_bad_patch_new: str
    sim_good_patch_new: str


def get_default_benchmark_tasks() -> list[BenchmarkTask]:
    """10 realistic Python multi-file bug-fixing tasks strictly split across 5 disjoint repos:
    - train   (4 tasks): org/billing_core, org/text_pipeline
    - dev     (2 tasks): org/sched_core
    - heldout (4 tasks): org/cache_kv, org/graph_ops
    """
    return [
        # ---------------- TRAIN REPOS ----------------
        BenchmarkTask(
            task_id="billing_discount",
            repo="org/billing_core",
            split="train",
            failure_mode="explorer_mislocalization",
            issue_prompt="Orders >= $100 should receive a 15% discount, but $100 exactly gets 0%.",
            files={
                "src/__init__.py": "",
                "src/formatter.py": "def fmt_usd(val: float) -> str:\n    return f'${val:.2f}'\n",
                "src/pricing.py": (
                    "def apply_discount(amount: float) -> float:\n"
                    "    if amount > 100.0:\n"
                    "        return round(amount * 0.85, 2)\n"
                    "    return round(amount, 2)\n"
                ),
            },
            public_test_path="tests/test_pricing.py",
            public_test_code=(
                "from src.pricing import apply_discount\n\n"
                "def test_threshold():\n"
                "    assert apply_discount(100.0) == 85.0\n"
            ),
            hidden_test_code=(
                "from src.pricing import apply_discount\n\n"
                "def test_hidden_edges():\n"
                "    assert apply_discount(100.0) == 85.0\n"
                "    assert apply_discount(99.99) == 99.99\n"
                "    assert apply_discount(200.0) == 170.0\n"
            ),
            sim_decoy_file="src/formatter.py",
            sim_decoy_old="return f'${val:.2f}'",
            sim_decoy_new="return f'${round(val, 2):.2f}'",
            sim_real_file="src/pricing.py",
            sim_real_symbol="apply_discount",
            sim_bug_old="if amount > 100.0:",
            sim_bad_patch_new="if amount > 99.0:",
            sim_good_patch_new="if amount >= 100.0:",
        ),
        BenchmarkTask(
            task_id="billing_tax",
            repo="org/billing_core",
            split="train",
            failure_mode="explorer_mislocalization",
            issue_prompt="Tax-exempt items must return subtotal unchanged instead of adding 10% tax.",
            files={
                "src/__init__.py": "",
                "src/invoice.py": "def invoice_tag(n: int) -> str:\n    return f'INV-{n}'\n",
                "src/tax_engine.py": (
                    "def compute_total(subtotal: float, exempt: bool = False) -> float:\n"
                    "    rate = 0.10\n"
                    "    return round(subtotal * (1.0 + rate), 2)\n"
                ),
            },
            public_test_path="tests/test_tax.py",
            public_test_code=(
                "from src.tax_engine import compute_total\n\n"
                "def test_exempt():\n"
                "    assert compute_total(50.0, exempt=True) == 50.0\n"
            ),
            hidden_test_code=(
                "from src.tax_engine import compute_total\n\n"
                "def test_hidden_tax():\n"
                "    assert compute_total(50.0, exempt=True) == 50.0\n"
                "    assert compute_total(50.0, exempt=False) == 55.0\n"
            ),
            sim_decoy_file="src/invoice.py",
            sim_decoy_old="return f'INV-{n}'",
            sim_decoy_new="return f'INV-{n:04d}'",
            sim_real_file="src/tax_engine.py",
            sim_real_symbol="compute_total",
            sim_bug_old="rate = 0.10",
            sim_bad_patch_new="rate = 0.0",
            sim_good_patch_new="rate = 0.0 if exempt else 0.10",
        ),
        BenchmarkTask(
            task_id="text_slug",
            repo="org/text_pipeline",
            split="train",
            failure_mode="explorer_mislocalization",
            issue_prompt="make_slug should collapse multiple spaces into a single hyphen and strip edges.",
            files={
                "src/__init__.py": "",
                "src/cleaner.py": "def to_lower(s: str) -> str:\n    return s.lower()\n",
                "src/slugger.py": (
                    "def make_slug(text: str) -> str:\n"
                    "    return text.lower().replace(' ', '-')\n"
                ),
            },
            public_test_path="tests/test_slug.py",
            public_test_code=(
                "from src.slugger import make_slug\n\n"
                "def test_collapse():\n"
                "    assert make_slug('  Hello   World  ') == 'hello-world'\n"
            ),
            hidden_test_code=(
                "from src.slugger import make_slug\n\n"
                "def test_hidden_slug():\n"
                "    assert make_slug('  Hello   World  ') == 'hello-world'\n"
                "    assert make_slug('a\\tb  c') == 'a-b-c'\n"
            ),
            sim_decoy_file="src/cleaner.py",
            sim_decoy_old="return s.lower()",
            sim_decoy_new="return s.strip().lower()",
            sim_real_file="src/slugger.py",
            sim_real_symbol="make_slug",
            sim_bug_old="return text.lower().replace(' ', '-')",
            sim_bad_patch_new="return text.strip().lower().replace(' ', '-')",
            sim_good_patch_new="return '-'.join(text.lower().split())",
        ),
        BenchmarkTask(
            task_id="text_tokenizer",
            repo="org/text_pipeline",
            split="train",
            failure_mode="patcher_wrong_edit",
            issue_prompt="split_csv_line must drop empty trailing token after a trailing comma.",
            files={
                "src/__init__.py": "",
                "src/lexer_utils.py": "def is_blank(s: str) -> bool:\n    return not s.strip()\n",
                "src/tokenizer.py": (
                    "def split_csv_line(line: str) -> list[str]:\n"
                    "    return [p.strip() for p in line.split(',')]\n"
                ),
            },
            public_test_path="tests/test_tok.py",
            public_test_code=(
                "from src.tokenizer import split_csv_line\n\n"
                "def test_trailing():\n"
                "    assert split_csv_line('a, b, ') == ['a', 'b']\n"
            ),
            hidden_test_code=(
                "from src.tokenizer import split_csv_line\n\n"
                "def test_hidden_tok():\n"
                "    assert split_csv_line('a, b, ') == ['a', 'b']\n"
                "    assert split_csv_line('a,,b') == ['a', '', 'b']\n"
            ),
            sim_decoy_file="src/lexer_utils.py",
            sim_decoy_old="return not s.strip()",
            sim_decoy_new="return len(s.strip()) == 0",
            sim_real_file="src/tokenizer.py",
            sim_real_symbol="split_csv_line",
            sim_bug_old="return [p.strip() for p in line.split(',')]",
            sim_bad_patch_new="return [p.strip() for p in line.split(',') if p.strip()]",
            sim_good_patch_new=(
                "parts = [p.strip() for p in line.split(',')]\n"
                "    return parts[:-1] if parts and parts[-1] == '' else parts"
            ),
        ),
        # ---------------- DEV REPO (DISJOINT FOR PARETO & GATE) ----------------
        BenchmarkTask(
            task_id="sched_window",
            repo="org/sched_core",
            split="dev",
            failure_mode="explorer_mislocalization",
            issue_prompt="merge_intervals must merge touching intervals like (1,3) and (3,5) -> (1,5).",
            files={
                "src/__init__.py": "",
                "src/calendar_fmt.py": "def fmt_span(a: int, b: int) -> str:\n    return f'{a}-{b}'\n",
                "src/intervals.py": (
                    "def merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
                    "    out: list[tuple[int, int]] = []\n"
                    "    for s, e in sorted(spans):\n"
                    "        if out and s < out[-1][1]:\n"
                    "            out[-1] = (out[-1][0], max(out[-1][1], e))\n"
                    "        else:\n"
                    "            out.append((s, e))\n"
                    "    return out\n"
                ),
            },
            public_test_path="tests/test_intervals.py",
            public_test_code=(
                "from src.intervals import merge_intervals\n\n"
                "def test_touching():\n"
                "    assert merge_intervals([(1, 3), (3, 5)]) == [(1, 5)]\n"
            ),
            hidden_test_code=(
                "from src.intervals import merge_intervals\n\n"
                "def test_hidden_intervals():\n"
                "    assert merge_intervals([(1, 3), (3, 5), (6, 8)]) == [(1, 5), (6, 8)]\n"
                "    assert merge_intervals([]) == []\n"
            ),
            sim_decoy_file="src/calendar_fmt.py",
            sim_decoy_old="return f'{a}-{b}'",
            sim_decoy_new="return f'[{a},{b}]'",
            sim_real_file="src/intervals.py",
            sim_real_symbol="merge_intervals",
            sim_bug_old="if out and s < out[-1][1]:",
            sim_bad_patch_new="if out and s <= out[-1][0]:",
            sim_good_patch_new="if out and s <= out[-1][1]:",
        ),
        BenchmarkTask(
            task_id="sched_backoff",
            repo="org/sched_core",
            split="dev",
            failure_mode="patcher_wrong_edit",
            issue_prompt="backoff_delay(attempt, base, cap) must never exceed cap.",
            files={
                "src/__init__.py": "",
                "src/jitter.py": "def no_jitter(x: float) -> float:\n    return x\n",
                "src/retry_policy.py": (
                    "def backoff_delay(attempt: int, base: float = 1.0, cap: float = 10.0) -> float:\n"
                    "    return base * (2 ** attempt)\n"
                ),
            },
            public_test_path="tests/test_backoff.py",
            public_test_code=(
                "from src.retry_policy import backoff_delay\n\n"
                "def test_cap():\n"
                "    assert backoff_delay(5, base=1.0, cap=10.0) == 10.0\n"
            ),
            hidden_test_code=(
                "from src.retry_policy import backoff_delay\n\n"
                "def test_hidden_backoff():\n"
                "    assert backoff_delay(0, base=1.0, cap=10.0) == 1.0\n"
                "    assert backoff_delay(5, base=1.0, cap=10.0) == 10.0\n"
            ),
            sim_decoy_file="src/jitter.py",
            sim_decoy_old="return x",
            sim_decoy_new="return float(x)",
            sim_real_file="src/retry_policy.py",
            sim_real_symbol="backoff_delay",
            sim_bug_old="return base * (2 ** attempt)",
            sim_bad_patch_new="return cap",
            sim_good_patch_new="return min(cap, base * (2 ** attempt))",
        ),
        # ---------------- HELD-OUT REPOS (UNSEEN FINAL EVALUATION) ----------------
        BenchmarkTask(
            task_id="cache_lru",
            repo="org/cache_kv",
            split="heldout",
            failure_mode="explorer_mislocalization",
            issue_prompt="LRUCache.get(key) must refresh key recency so it is not evicted before older keys.",
            files={
                "src/__init__.py": "",
                "src/stats.py": "def hit_rate(h: int, t: int) -> float:\n    return h / t if t else 0.0\n",
                "src/lru.py": (
                    "from collections import OrderedDict\n\n"
                    "class LRUCache:\n"
                    "    def __init__(self, cap: int) -> None:\n"
                    "        self.cap = cap\n"
                    "        self.data: OrderedDict[str, int] = OrderedDict()\n\n"
                    "    def get(self, key: str) -> int | None:\n"
                    "        return self.data.get(key)\n\n"
                    "    def put(self, key: str, val: int) -> None:\n"
                    "        if key in self.data:\n"
                    "            self.data.move_to_end(key)\n"
                    "        self.data[key] = val\n"
                    "        if len(self.data) > self.cap:\n"
                    "            self.data.popitem(last=False)\n"
                ),
            },
            public_test_path="tests/test_lru.py",
            public_test_code=(
                "from src.lru import LRUCache\n\n"
                "def test_recency():\n"
                "    c = LRUCache(2)\n"
                "    c.put('a', 1); c.put('b', 2); assert c.get('a') == 1\n"
                "    c.put('c', 3)\n"
                "    assert c.get('a') == 1 and c.get('b') is None\n"
            ),
            hidden_test_code=(
                "from src.lru import LRUCache\n\n"
                "def test_hidden_lru():\n"
                "    c = LRUCache(2)\n"
                "    c.put('a', 1); c.put('b', 2); c.get('a'); c.put('c', 3)\n"
                "    assert c.get('a') == 1 and c.get('b') is None and c.get('c') == 3\n"
            ),
            sim_decoy_file="src/stats.py",
            sim_decoy_old="return h / t if t else 0.0",
            sim_decoy_new="return round(h / t, 4) if t else 0.0",
            sim_real_file="src/lru.py",
            sim_real_symbol="LRUCache",
            sim_bug_old="return self.data.get(key)",
            sim_bad_patch_new="return self.data.get(key, -1)",
            sim_good_patch_new=(
                "if key not in self.data:\n"
                "            return None\n"
                "        self.data.move_to_end(key)\n"
                "        return self.data[key]"
            ),
        ),
        BenchmarkTask(
            task_id="cache_ttl",
            repo="org/cache_kv",
            split="heldout",
            failure_mode="explorer_mislocalization",
            issue_prompt="is_expired(now, expires_at) must treat now == expires_at as expired.",
            files={
                "src/__init__.py": "",
                "src/serializer.py": "def enc(v: str) -> bytes:\n    return v.encode('utf-8')\n",
                "src/ttl_store.py": (
                    "def is_expired(now: float, expires_at: float) -> bool:\n"
                    "    return now > expires_at\n"
                ),
            },
            public_test_path="tests/test_ttl.py",
            public_test_code=(
                "from src.ttl_store import is_expired\n\n"
                "def test_exact_boundary():\n"
                "    assert is_expired(10.0, 10.0) is True\n"
            ),
            hidden_test_code=(
                "from src.ttl_store import is_expired\n\n"
                "def test_hidden_ttl():\n"
                "    assert is_expired(10.0, 10.0) is True\n"
                "    assert is_expired(9.99, 10.0) is False\n"
            ),
            sim_decoy_file="src/serializer.py",
            sim_decoy_old="return v.encode('utf-8')",
            sim_decoy_new="return v.strip().encode('utf-8')",
            sim_real_file="src/ttl_store.py",
            sim_real_symbol="is_expired",
            sim_bug_old="return now > expires_at",
            sim_bad_patch_new="return now != expires_at",
            sim_good_patch_new="return now >= expires_at",
        ),
        BenchmarkTask(
            task_id="graph_topo",
            repo="org/graph_ops",
            split="heldout",
            failure_mode="explorer_mislocalization",
            issue_prompt="has_cycle(adj) must return True for a 2-node directed cycle.",
            files={
                "src/__init__.py": "",
                "src/adj_fmt.py": "def node_count(adj: dict[str, list[str]]) -> int:\n    return len(adj)\n",
                "src/topo.py": (
                    "def has_cycle(adj: dict[str, list[str]]) -> bool:\n"
                    "    indeg = {u: 0 for u in adj}\n"
                    "    for u, nbrs in adj.items():\n"
                    "        for v in nbrs:\n"
                    "            indeg[v] = indeg.get(v, 0) + 1\n"
                    "    q = [u for u, d in indeg.items() if d == 0]\n"
                    "    seen = 0\n"
                    "    while q:\n"
                    "        cur = q.pop()\n"
                    "        seen += 1\n"
                    "        for v in adj.get(cur, []):\n"
                    "            indeg[v] -= 1\n"
                    "            if indeg[v] == 0:\n"
                    "                q.append(v)\n"
                    "    return seen == len(indeg)\n"
                ),
            },
            public_test_path="tests/test_topo.py",
            public_test_code=(
                "from src.topo import has_cycle\n\n"
                "def test_cycle():\n"
                "    assert has_cycle({'a': ['b'], 'b': ['a']}) is True\n"
            ),
            hidden_test_code=(
                "from src.topo import has_cycle\n\n"
                "def test_hidden_topo():\n"
                "    assert has_cycle({'a': ['b'], 'b': ['a']}) is True\n"
                "    assert has_cycle({'a': ['b'], 'b': []}) is False\n"
            ),
            sim_decoy_file="src/adj_fmt.py",
            sim_decoy_old="return len(adj)",
            sim_decoy_new="return len(set(adj.keys()))",
            sim_real_file="src/topo.py",
            sim_real_symbol="has_cycle",
            sim_bug_old="return seen == len(indeg)",
            sim_bad_patch_new="return True",
            sim_good_patch_new="return seen < len(indeg)",
        ),
        BenchmarkTask(
            task_id="graph_shortest",
            repo="org/graph_ops",
            split="heldout",
            failure_mode="patcher_wrong_edit",
            issue_prompt="shortest_hops(adj, src, dst) must return -1 when dst is unreachable.",
            files={
                "src/__init__.py": "",
                "src/weights.py": "def unit_weight() -> int:\n    return 1\n",
                "src/dijkstra.py": (
                    "from collections import deque\n\n"
                    "def shortest_hops(adj: dict[str, list[str]], src: str, dst: str) -> int:\n"
                    "    q = deque([(src, 0)])\n"
                    "    seen = {src}\n"
                    "    while q:\n"
                    "        u, d = q.popleft()\n"
                    "        if u == dst:\n"
                    "            return d\n"
                    "        for v in adj.get(u, []):\n"
                    "            if v not in seen:\n"
                    "                seen.add(v)\n"
                    "                q.append((v, d + 1))\n"
                    "    return 0\n"
                ),
            },
            public_test_path="tests/test_shortest.py",
            public_test_code=(
                "from src.dijkstra import shortest_hops\n\n"
                "def test_unreachable():\n"
                "    assert shortest_hops({'a': ['b'], 'b': [], 'c': []}, 'a', 'c') == -1\n"
            ),
            hidden_test_code=(
                "from src.dijkstra import shortest_hops\n\n"
                "def test_hidden_shortest():\n"
                "    assert shortest_hops({'a': ['b'], 'b': [], 'c': []}, 'a', 'c') == -1\n"
                "    assert shortest_hops({'a': ['b'], 'b': []}, 'a', 'a') == 0\n"
                "    assert shortest_hops({'a': ['b'], 'b': ['c'], 'c': []}, 'a', 'c') == 2\n"
            ),
            sim_decoy_file="src/weights.py",
            sim_decoy_old="return 1",
            sim_decoy_new="return 1",
            sim_real_file="src/dijkstra.py",
            sim_real_symbol="shortest_hops",
            sim_bug_old="    return 0",
            sim_bad_patch_new="    return 999",
            sim_good_patch_new="    return -1",
        ),
    ]


def materialize_task_repo(task: BenchmarkTask, workspace_root: Path) -> tuple[Path, Callable[[Path], bool]]:
    """Create a real git repo for `task` + an isolated EXTERNAL hidden_eval_fn (unreadable by agents)."""
    ws_abs = Path(workspace_root).resolve()
    repo_dir = (ws_abs / "repos" / task.task_id).resolve()
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "bench@causalevo.local"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "CausalEvoBench"], cwd=repo_dir, check=True)

    for rel, content in task.files.items():
        fp = repo_dir / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    pub_p = repo_dir / task.public_test_path
    pub_p.parent.mkdir(parents=True, exist_ok=True)
    pub_p.write_text(task.public_test_code, encoding="utf-8")

    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-m", f"init {task.task_id}"], cwd=repo_dir, check=True, capture_output=True)

    # Hidden test file stored strictly OUTSIDE repo_dir (physically inaccessible to MCP tools!)
    hidden_dir = (ws_abs / "hidden_tests" / task.task_id).resolve()
    hidden_dir.mkdir(parents=True, exist_ok=True)
    hidden_file = (hidden_dir / "test_hidden.py").resolve()
    hidden_file.write_text(task.hidden_test_code, encoding="utf-8")

    def _hidden_eval(candidate_repo: Path) -> bool:
        cand_abs = Path(candidate_repo).resolve()
        env = dict(os.environ)
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(cand_abs) + (os.pathsep + prev_pp if prev_pp else "")
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(hidden_file)],
            cwd=str(cand_abs),
            env=env,
            capture_output=True,
            check=False,
        )
        return proc.returncode == 0

    return repo_dir, _hidden_eval


# --- Realistic multi-failure-mode simulated policies for zero-API deterministic benchmark execution ---


class _SimExplorer:
    def __init__(self, task: BenchmarkTask) -> None:
        self.task = task

    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        last_user = compiled.messages[-1]["content"] if compiled.messages else ""
        intervened = "[ORACLE-FREE INTERVENTION:" in last_user

        if self.task.failure_mode == "explorer_mislocalization" and not intervened:
            if local_turn == 0:
                return RoleStepDecision(
                    thought=f"inspect {self.task.sim_decoy_file}",
                    tool_name="get_symbol_outline",
                    tool_args={"path": self.task.sim_decoy_file},
                    input_tokens=160,
                    output_tokens=25,
                    model_name="deepseek/deepseek-chat",
                )
            return RoleStepDecision(
                thought=f"mislocalized to {self.task.sim_decoy_file}",
                done=True,
                finding=FindingPacket(
                    suspected_files=[self.task.sim_decoy_file],
                    root_cause_hypothesis=f"Suspected formatting bug in {self.task.sim_decoy_file}",
                    evidence=[EvidenceRef(path=self.task.sim_decoy_file, start_line=1, end_line=2)],
                    confidence=0.75,
                ),
                input_tokens=180,
                output_tokens=40,
                model_name="deepseek/deepseek-chat",
            )

        # Either failure_mode == patcher_wrong_edit OR Explorer was intervened upon -> locate real file!
        if local_turn == 0 and not intervened:
            return RoleStepDecision(
                thought=f"inspect {self.task.sim_real_file}",
                tool_name="get_symbol_outline",
                tool_args={"path": self.task.sim_real_file},
                input_tokens=160,
                output_tokens=25,
                model_name="deepseek/deepseek-chat",
            )
        return RoleStepDecision(
            thought=f"located {self.task.sim_real_file}",
            done=True,
            finding=FindingPacket(
                suspected_files=[self.task.sim_real_file],
                root_cause_hypothesis=f"Bug in {self.task.sim_real_file}:{self.task.sim_real_symbol}",
                evidence=[
                    EvidenceRef(
                        path=self.task.sim_real_file,
                        start_line=1,
                        end_line=5,
                        symbol=self.task.sim_real_symbol,
                    )
                ],
                confidence=0.92,
            ),
            input_tokens=190,
            output_tokens=45,
            model_name="deepseek/deepseek-chat",
        )


class _SimPatcher:
    def __init__(self, task: BenchmarkTask) -> None:
        self.task = task
        self._did_edit = False

    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        ctx_blob = "\n".join(m["content"] for m in compiled.messages)
        last_user = compiled.messages[-1]["content"] if compiled.messages else ""
        intervened = "[ORACLE-FREE INTERVENTION:" in last_user

        if not self._did_edit:
            self._did_edit = True
            # If Explorer pointed to decoy, Patcher edits decoy (even if Patcher itself is intervened!)
            if self.task.sim_real_file not in ctx_blob:
                return RoleStepDecision(
                    thought=f"patching decoy {self.task.sim_decoy_file}",
                    tool_name="apply_file_edit",
                    tool_args={
                        "path": self.task.sim_decoy_file,
                        "old_text": self.task.sim_decoy_old,
                        "new_text": self.task.sim_decoy_new,
                    },
                    input_tokens=210,
                    output_tokens=35,
                    model_name="deepseek/deepseek-chat",
                )

            # Explorer pointed to real file:
            # - On `patcher_wrong_edit`, apply bad patch unless Patcher itself received intervention!
            # - On `explorer_mislocalization`, once Explorer finds real file, Patcher applies good patch!
            use_good = (self.task.failure_mode == "explorer_mislocalization") or intervened
            return RoleStepDecision(
                thought="apply good fix" if use_good else "apply flawed patch",
                tool_name="apply_file_edit",
                tool_args={
                    "path": self.task.sim_real_file,
                    "old_text": self.task.sim_bug_old,
                    "new_text": self.task.sim_good_patch_new if use_good else self.task.sim_bad_patch_new,
                },
                input_tokens=220,
                output_tokens=40,
                model_name="deepseek/deepseek-chat",
            )

        return RoleStepDecision(
            thought="patch done",
            done=True,
            patch_summary="Applied minimal localized edit",
            input_tokens=100,
            output_tokens=15,
            model_name="deepseek/deepseek-chat",
        )


class _SimVerifier:
    def __init__(self, task: BenchmarkTask) -> None:
        self.task = task

    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        if local_turn == 0:
            return RoleStepDecision(
                thought="run public pytest",
                tool_name="run_pytest",
                tool_args={"target": self.task.public_test_path, "extra_args": "-q"},
                input_tokens=170,
                output_tokens=25,
                model_name="deepseek/deepseek-chat",
            )
        ok = "returncode=0" in compiled.messages[-1]["content"]
        return RoleStepDecision(
            thought="emit verdict",
            done=True,
            verdict=VerifyVerdict(
                decision="pass" if ok else "stop",
                tests_passed=ok,
                failure_diagnosis="" if ok else "Public pytest failed",
                symptom_tags=[] if ok else ["TEST_FAILURE"],
            ),
            input_tokens=140,
            output_tokens=30,
            model_name="deepseek/deepseek-chat",
        )


def make_simulated_policy_factories(
    task: BenchmarkTask,
) -> tuple[Callable[[], RolePolicy], Callable[[], RolePolicy], Callable[[], RolePolicy]]:
    return (
        lambda: _SimExplorer(task),
        lambda: _SimPatcher(task),
        lambda: _SimVerifier(task),
    )


def make_simulated_llm_judge() -> Callable[[str, list[str]], JudgeCallOutput]:
    """Realistic flat-log R3 judge (bills realistic judge tokens & biases toward Patcher tool steps)."""

    def _judge(flat_trace: str, candidate_ids: list[str]) -> JudgeCallOutput:
        patcher_ids: list[str] = []
        explorer_ids: list[str] = []
        other_ids: list[str] = []
        for line in flat_trace.splitlines():
            for cid in candidate_ids:
                if line.startswith(f"[{cid}]"):
                    if "role=patcher" in line:
                        patcher_ids.append(cid)
                    elif "role=explorer" in line:
                        explorer_ids.append(cid)
                    else:
                        other_ids.append(cid)
                    break
        # Flat-log LLM judges typically blame the code edit first, then explorer, then verifier
        ranked = list(dict.fromkeys([*patcher_ids, *explorer_ids, *other_ids, *candidate_ids]))
        return JudgeCallOutput(
            ranked_step_ids=ranked,
            input_tokens=900,
            output_tokens=120,
            model_name="deepseek/deepseek-chat",
            rationale="Flat-log judge prioritizes patcher edits over upstream exploration",
        )

    return _judge
