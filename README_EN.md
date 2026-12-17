<div align="center">

# 🧬 CausalEvo

**Multi-Agent Software Engineering with Executable Skill Self-Evolution & Safe Promotion Gates**

![Python](https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square&logo=python&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)
![Tests](https://img.shields.io/badge/tests-63%20passed-brightgreen?style=flat-square)
![Status](https://img.shields.io/badge/status-research%20demo-orange?style=flat-square)

<p>
  <a href="README.md">中文</a> | <b>English</b> | <a href="docs/TECHNICAL_REPORT.md">Technical Report (CN)</a>
</p>

</div>

---

In most multi-agent coding systems, coordination rules (when to hand off, how much context to pass, where to retry after failure) are hand-coded. Letting an LLM self-evolve those rules sounds appealing, yet in practice it frequently hits two traps: **illusory progress** (cancelling out overhead introduced by an earlier bad rule) or **metric gaming** (dropping hard tasks early to lower average cost).

We ask a simple engineering question:

> **Can a multi-agent engineering team evolve its own collaboration skills while guaranteeing it never evolves backward?**

CausalEvo is a working research prototype built around that question:

- 🤝 **Role-Isolated Multi-Agent Team**: `Explorer` locates, `ReproBuilder` reproduces, `Patcher` edits, and `Verifier` checks — each with isolated context and MCP-enforced tool permissions
- 📦 **Structured Evidence Handoffs**: Agents exchange structured code anchors (file, symbol, editable span, snippet) instead of raw chat dumps
- 🧩 **Executable Symbolic Skills**: Coordination policies are strict Pydantic `Event -> Condition -> Action` rules rather than free-text prompt rewrites
- 🔁 **Trajectory-Driven Evolution**: Contrasts successful and failed trajectories so an LLM Proposer can diagnose bottlenecks and synthesize mutated skills
- 🛡️ **Anti-Cheat Promotion Gates**: Candidate skills are evaluated simultaneously against both the skill-free baseline and their parent skill, blocking unsafe or zero-gain regressions automatically
- ⏪ **Git Checkpoints & Replay**: Bare-Git workspace snapshots allow forking and replaying from any inter-agent handoff point

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph A["🤝 Multi-Agent Execution"]
        direction TB
        E["Explorer<br/>Localize"] --> R["ReproBuilder<br/>Reproduce"]
        R --> P["Patcher<br/>Edit"]
        P --> V["Verifier<br/>Verify"]
        V -. Retry on Fail .-> P
    end

    subgraph B["🧬 Skill Self-Evolution"]
        direction TB
        T["Execution Traces"] --> C["Contrastive Trace Cards"]
        C --> L["LLM Proposer<br/>Diagnose & Mutate"]
    end

    subgraph G["🛡️ Promotion Gates"]
        direction TB
        X["3-Arm Replay<br/>Static / Parent / Evolved"] --> D{"Verified Net Gain?"}
    end

    A -- Log --> T
    L --> X
    D -- Yes --> S["Promote Skill"]
    D -- No --> N["Auto-Reject"]
    S -. Runtime Control .-> A
```

---

## 🚀 Quickstart

### Installation

```bash
git clone https://github.com/pdkddls/CausalEvo.git
cd CausalEvo
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,mcp]"
```

### Run Automated Tests (Zero API Cost)

```bash
pytest -q
```

### Minimal Example: Define & Validate an Executable Skill

The rule below was **autonomously synthesized by the LLM Proposer** during a real SWE-bench run: upon handoff from `Explorer` to `Patcher`, cap anchor reads at 2 with a one-shot fallback release.

```python
from causalevo.v3.skill_dsl import validate_skill_g0, matches_skill, Observation

skill = {
    "trigger": "HANDOFF_READY",
    "conditions": [{"field": "anchor_count", "op": "ge", "value": 1}],
    "actions": [
        {"op": "constrain_reads", "max_reads": 2, "scope": "anchors", "allow_single_fallback": True},
        {"op": "select_evidence", "mode": "issue_match", "top_k": 4},
    ],
}

result = validate_skill_g0(skill)        # Static schema & safety check
print(result.valid, result.program_hash[:8])
# True df283e09

obs = Observation(event="HANDOFF_READY", anchor_count=3)
print(matches_skill(result.program, obs))
# True  -> fires at runtime
```

Unsafe or out-of-scope rules are rejected statically before execution:

```python
bad = {
    "trigger": "HANDOFF_READY",
    "conditions": [{"field": "anchor_count", "op": "ge", "value": 1}],
    "actions": [{"op": "set_repair_origin", "origin": "base"}],
}
print(validate_skill_g0(bad).errors)
# ("action[0]: op 'set_repair_origin' forbidden for trigger 'HANDOFF_READY'",)
```

### Live Model Execution (Optional)

```bash
cp .env.example .env      # Set DEEPSEEK_API_KEY / OPENAI_API_KEY, etc.
python scripts/run_benchmark.py --live-preflight --env-file .env
```

---

## 🧬 How Self-Evolution Works

```mermaid
flowchart LR
    S1["1. Run<br/>Multi-agent execution<br/>with full tracing"] --> S2["2. Contrast<br/>Extract behavioral diffs<br/>across outcomes"]
    S2 --> S3["3. Mutate<br/>LLM diagnoses &<br/>emits new ECA skill"]
    S3 --> S4["4. Gate<br/>Static check -> Replay<br/>-> 3-Arm safety gate"]
    S4 -- Pass --> S5["Promote"]
    S4 -- Reject --> S1
```

**Anatomy of a Skill**:

| Component | Meaning | Example |
|---|---|---|
| **Trigger** | Coordination lifecycle event | `HANDOFF_READY`, `REPAIR_READY` |
| **Conditions** | Runtime observation predicates | `anchor_count >= 1`, `turns_left >= 6` |
| **Actions** | Typed runtime control primitives | Constrain reads, reset repair origin, re-handoff to Explorer |

The DSL supports 6 lifecycle events, 20 observation fields, and 8 executable primitives spanning localization handoff through failure repair.

**Why Promotion Gates Matter**:
- **Exposing Illusory Gains**: Comparing `Static / Parent / Evolved` together reveals when a mutated skill only cancels overhead created by its parent.
- **Preventing Cheap-Failure Gaming**: Conservative `Guarded Cost` denies cost-saving credit on unsolved tasks, ensuring abandoning hard bugs never passes as optimization.

---

## 📂 Project Layout

```text
causalevo/
├── v3/            # Core: EvidencePacket, ReproBuilder, ECA Skill DSL, Proposer & Gates
├── runtime/       # Multi-agent FSM, role runner, context isolation & bare-Git checkpoints
├── mcp_proxy/     # MCP v2.3 role-based access control proxy
├── evaluation/    # Zero-Docker local SWE-bench harness & metrics
├── attribution/   # Earlier dependency-graph & IPS policy learning modules
└── dashboard/     # Local observability dashboard
scripts/           # Benchmark & evolution entry scripts
tests/             # 63 automated unit, conformance & regression gate tests
docs/              # Technical report
```

---

<details>
<summary><b>📊 Demo Validation Notes</b></summary>

<br/>

CausalEvo was validated end-to-end on a zero-Docker local SWE-bench setup across 5 open-source Python repositories (`sympy`, `sphinx`, `pylint`, `flask`, `requests`, 61 locally Gold-verified tasks) using `deepseek-chat`:

- Multi-agent coordination, Base-calibrated reproduction, and bare-Git checkpoint branching run end-to-end;
- With zero hand-written hints, the LLM Proposer diagnosed context starvation in a manual seed rule and synthesized a valid executable mutation;
- When a boundary zero-edit regression appeared on Dev, the safety gate automatically blocked promotion (`REJECT_SAFETY`) and kept held-out Unseen tasks untouched.

Given the small demo sample size, these runs verify **end-to-end engineering and governance mechanics** rather than large-scale statistical claims. See [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) for details.

</details>

---

## 🗺️ Roadmap

- [x] Role-isolated multi-agent execution plane
- [x] Typed executable ECA Skill DSL & static safety validator
- [x] Trajectory-driven autonomous LLM mutation loop
- [x] 3-arm anti-cheat promotion gates
- [ ] Mid-execution stagnation triggers (`PATCH_PROGRESS`) that leave healthy runs untouched
- [ ] Larger-scale multi-repository evaluation
- [ ] Skill lineage view in the local dashboard

---

## 🙏 Acknowledgements

Evaluation builds on [SWE-bench](https://github.com/swe-bench/SWE-bench), runtime adaptation draws inspiration from [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent), and tool mediation uses the [Model Context Protocol](https://github.com/modelcontextprotocol/python-sdk).

## 🪪 License

Licensed under the [MIT License](LICENSE).
