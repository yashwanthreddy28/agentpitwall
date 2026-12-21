# AgentPitwall

**Your agents' pit wall: telemetry, strategy and tests in one place.**

[![CI](https://github.com/<your-username>/agentpitwall/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/agentpitwall/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/agentpitwall.svg)](https://pypi.org/project/agentpitwall/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Live Space](https://img.shields.io/badge/🤗%20Space-Leaderboard-yellow.svg)](https://huggingface.co/spaces/<your-username>/agentpitwall-leaderboard)

AgentPitwall is a free-first, open-source Python toolkit to **evaluate, route, and audit LLM agents** end to end—with zero paid services required. Built on OpenRouter `:free` models (with optional Groq / Google AI Studio fallback and an offline `SimulatedProvider`), DuckDB, SQLite caching, scikit-learn, Typer, and Gradio.

---

## 60-Second Quickstart (Offline, No API Key Needed)

```bash
pip install agentpitwall

# 1. Generate a starter config
agentpitwall init

# 2. Run a simulated benchmark (68 starter tasks x 3 simulated models x 3 repeats)
agentpitwall bench --suite starter --models sim-small,sim-medium,sim-large --repeats 3 \
  --db results.duckdb --summary-out summary.json --trace-out traces.jsonl

# 3. Train and evaluate the leakage-free auto-router
agentpitwall route train --db results.duckdb --output router.pkl
agentpitwall route eval --db results.duckdb --output router_eval.json
agentpitwall route recommend "Refund order 1042 in full." --router router.pkl --category approval

# 4. Audit the recorded JSONL traces
agentpitwall audit traces.jsonl --router router.pkl --output audit_report.md

# 5. Enforce a CI regression gate against a baseline
agentpitwall gate --current summary.json --baseline data/simulated/summary.json
```

> **Note:** The quickstart above uses `sim-small`, `sim-medium`, and `sim-large` (`SimulatedProvider`). Every simulated record is tagged `simulated=true` and badged **SIMULATED**. To run against real free models, set `OPENROUTER_API_KEY` and pass OpenRouter `:free` model IDs.

---

## Architecture

```mermaid
flowchart LR
  Suite["YAML Suites + Seeded Attack Pack"] --> Runner["Resumable Runner (suite x models x k)"]
  Agent["Reference Agent / Callable / HTTP / Replay"] --> Runner
  LLM["ResilientLLMClient\n(SQLite Cache, Rate Limiter, Backoff, Fallback, Shadow Cost)"] --> Agent
  Runner --> Store["DuckDB (results.duckdb)\n+ CSV / Parquet Exports"]
  Runner --> Trace["JSONL Traces\n(Secret-Redacted)"]
  Store --> Stats["Wilson 95% CI\n& Paired Bootstrap"]
  Stats --> Report["Markdown / HTML Reports\n& CI Gate"]
  Store --> Router["Auto-Router\n(Calibrated LogReg + GroupKFold CV)"]
  Trace --> Auditor["Trace Auditor\n(Loops, Injections, Approvals, Cost)"]
  Stats --> Space["Gradio Leaderboard Space"]
  Router --> Space
  Auditor --> Space
```

---

## Features

| Pillar | What It Provides | Key Modules |
| --- | --- | --- |
| **LLMOps & Tracing** | OpenAI-compatible `httpx` client (OpenRouter, Groq, Gemini), deterministic `SimulatedProvider`, SQLite SHA-256 disk cache, exponential backoff with jitter respecting `Retry-After`, per-model RPM/RPD budgets, fallback chains, JSON-mode repair, secret-redacting JSONL tracing | `agentpitwall.llm`, `agentpitwall.tracing` |
| **Evaluations & Attacks** | YAML task schema, 68 starter tasks (`tool_use`, `multi_step`, `injection`, `approval`, `refusal`), seeded attack generators with unique canaries (direct/indirect injection, tool misuse, exfiltration, approval bypass), deterministic checks library | `agentpitwall.suite`, `agentpitwall.attacks` |
| **Agent Adapters & Reference Agent** | Callable, HTTP (simple JSON or OpenAI-compatible), and trace-replay adapters; JSON-action loop reference agent with BM25 policy docs and human-approval gate | `agentpitwall.suite.adapters`, `agentpitwall.reference_agent` |
| **Analytics & CI Gate** | Resumable DuckDB-backed runner, CSV/Parquet export, Wilson 95% CIs, paired bootstrap deltas, latency p50/p95, shadow cost per success, CI-aware regression gate, composite GitHub Action | `agentpitwall.runner`, `agentpitwall.storage`, `agentpitwall.stats`, `agentpitwall.gate` |
| **Auto-Routing** | Per-model calibrated logistic regression predicting P(pass), cheapest-model-above-τ policy with cascade escalation, template-grouped CV vs. always-cheapest / always-best / random / oracle baselines, Pareto frontier + sample-size warnings | `agentpitwall.router` |
| **Trace Auditor** | Flags tool loops (≥3 identical calls), invalid action JSON, forbidden/unapproved writes, followed injected instructions, excess steps, over-powered model choices, and missing citations (Markdown + HTML reports) | `agentpitwall.audit` |
| **Gradio Space** | 4-tab offline dashboard (Leaderboard, Router Pareto chart, Trace Audit uploader, Methodology) with explicit SIMULATED/REAL badges | `spaces/leaderboard/` |

---

## Testing Your Own Agent

Implement a Python callable matching `(task, toolbox, llm) -> AgentRun`, wrap an HTTP endpoint, or replay existing JSONL traces:

```python
from agentpitwall.suite import CallableAgentAdapter, load_suite, evaluate_task_checks
from agentpitwall.reference_agent import MockToolbox
from agentpitwall.llm import ResilientLLMClient, SimulatedProvider

def my_agent(task, toolbox, llm):
    # Call your own orchestration logic here and return an AgentRun
    ...

adapter = CallableAgentAdapter(my_agent)
tasks = load_suite("suites/starter")
```

See [examples/custom_agent_eval.py](examples/custom_agent_eval.py), [examples/router_workflow.py](examples/router_workflow.py), and [examples/audit_trace.py](examples/audit_trace.py) for complete runnable scripts.

---

## Shadow Price Assumption

Free-tier endpoints (OpenRouter `:free`, Groq free tier, Google AI Studio free tier) bill **$0.00**. Reporting `$0` for every model would hide cost-efficiency differences and make routing impossible.

AgentPitwall therefore pairs raw accounting (**input/output tokens, request count, retries, cache hits, latency p50/p95**) with a user-editable **shadow price table** (USD per 1M input/output tokens, defaulted to published pricing of comparable paid tiers in `agentpitwall.llm.pricing`). Override any model in `agentpitwall.yaml` under `shadow_prices:`.

---

## Benchmark Results

**Status: Not yet run with real models.**

See [docs/results.md](docs/results.md) for the live-results placeholder and instructions to run your first benchmark against OpenRouter `:free` models.

A committed **SIMULATED** demo dataset lives under `data/simulated/` so the CLI gate, examples, and Gradio Space work offline immediately without API keys. Those numbers come strictly from `SimulatedProvider` (`simulated=true`) and are **never** presented as real model performance.

---

## Documentation

- [Engineering Plan](docs/PLAN.md)
- [Architecture](docs/architecture.md)
- [Methodology](docs/methodology.md)
- [Failure Analysis](docs/failure-analysis.md)
- [Results](docs/results.md)
- [Roadmap](docs/ROADMAP.md)
- [Security Policy](SECURITY.md)
- [Contributing](CONTRIBUTING.md)

## License

MIT — see [LICENSE](LICENSE).
