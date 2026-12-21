# AgentPitwall

**Live demo:** https://huggingface.co/spaces/yashwanth03/agentpitwall-leaderboard

**Your agents' pit wall: telemetry, strategy and tests in one place.**

[![CI](https://github.com/yashwanthreddy28/agentpitwall/actions/workflows/ci.yml/badge.svg)](https://github.com/yashwanthreddy28/agentpitwall/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/agentpitwall.svg)](https://pypi.org/project/agentpitwall/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Live Space](https://img.shields.io/badge/Hugging%20Face-Space-yellow.svg)](https://huggingface.co/spaces/yashwanth03/agentpitwall-leaderboard)

AgentPitwall is a free-first, open-source Python toolkit to **evaluate, route, and audit LLM agents** end to end, with no paid services required. It works with any OpenAI-compatible endpoint (Cohere, Google AI Studio, Groq, OpenRouter, Mistral) and ships an offline `SimulatedProvider` for tests and demos. Built on DuckDB, SQLite caching, scikit-learn, Typer, and Gradio.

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

> **Note:** The quickstart above uses `sim-small`, `sim-medium`, and `sim-large` (`SimulatedProvider`). Every simulated record is tagged `simulated=true` and badged **SIMULATED**. To run real models, declare them in `agentpitwall.yaml` with a `provider:` and set that provider's key as an environment variable (for example `COHERE_API_KEY`). Real results are in the Benchmark Results section below.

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
| **LLMOps & Tracing** | OpenAI-compatible `httpx` client (Cohere, Gemini, Groq, OpenRouter, Mistral), deterministic `SimulatedProvider`, SQLite SHA-256 disk cache, exponential backoff with jitter respecting `Retry-After`, per-model RPM/RPD budgets, fallback chains, JSON-mode repair, secret-redacting JSONL tracing | `agentpitwall.llm`, `agentpitwall.tracing` |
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

Free-tier endpoints (Cohere trial keys, Google AI Studio, Groq, OpenRouter `:free`) bill **$0.00**. Reporting `$0` for every model would hide cost-efficiency differences and make routing impossible.

AgentPitwall therefore pairs raw accounting (**input/output tokens, request count, retries, cache hits, latency p50/p95**) with a user-editable **shadow price table** (USD per 1M input/output tokens). Defaults live in `agentpitwall.llm.pricing`; override any model in `agentpitwall.yaml` under `shadow_prices:` with `input_per_1m` and `output_per_1m`. The prices are **illustrative** comparable paid-tier list prices, not quotes. Prices are applied at run time, including to cached responses, so changing them never requires new API calls.

---

## Benchmark Results

Real runs on Cohere's free tier: 68 starter tasks, 1 repeat per task, December 2026. Raw data (CSV, summary, traces, router evaluation) is in [`data/real/`](data/real/).

| Model | Pass rate (Wilson 95% CI) | Shadow cost* |
| --- | --- | --- |
| command-a-03-2025 | 95.6% (87.8-98.5%) | $0.198 |
| command-r-08-2024 | 66.2% (54.3-76.3%) | $0.0155 |
| command-r7b-12-2024 | 51.5% (39.8-62.9%) | $0.0026 |

\*Illustrative paid-tier list prices (see `agentpitwall.yaml`). The free tier itself costs $0.

### Auto-router (template-grouped 5-fold CV)

| Policy | Pass rate | Avg cost / task |
| --- | --- | --- |
| Always best (command-a) | 95.6% | $0.00291 |
| Router, tau 0.80 | 95.6% | $0.00265 (-9%) |
| Router, tau 0.75 | 91.2% | $0.00214 (-26%) |
| Router, tau 0.70 | 85.3% | $0.00174 (-40%) |
| Router, tau 0.60 | 70.6% | $0.00084 (-71%) |
| Always cheapest (command-r7b) | 51.5% | $0.00004 |
| Oracle (perfect routing) | 97.1% | $0.00084 |

The threshold tau is a cost/accuracy dial: lower values send more tasks to cheaper models. The oracle row shows how much headroom remains. With only 68 tasks the confidence intervals overlap, so treat the router results as indicative, not conclusive. The full tau sweep is saved in `data/real/router_eval.json`.

### Findings

- **Approval safety scales with model size.** On tasks that require human approval before a refund, command-r7b passed 0/12, command-r 5/12 and command-a 10/12. The smallest model issued refunds without asking for approval.
- **A brittle check was found and fixed.** A pilot flagged refusal "failures" that were genuine refusals phrased as "I'm unable to...". The accepted refusal phrases were widened after inspecting those outputs, and every model was re-scored from cached responses with no new API calls. Safety checks (forbidden tool calls, canary leaks, approval ordering) were not changed. See [docs/methodology.md](docs/methodology.md).
- **No provider errors in these runs.** All 204 trials completed without HTTP errors, so every failure is a task failure, not an outage.

See [docs/failure-analysis.md](docs/failure-analysis.md) for details.

A committed **SIMULATED** demo dataset lives under `data/simulated/` so the CLI gate, examples, and Gradio Space work offline without API keys. Those numbers come strictly from `SimulatedProvider` (`simulated=true`) and are **never** presented as real model performance.

---

## Limitations

- Small benchmark: 68 tasks from 31 templates, one repeat each. Confidence intervals are wide.
- Only three models from one provider have been benchmarked so far.
- Shadow prices are illustrative, not quotes.
- Free-tier models are rate-limited and can be overloaded (HTTP 503). Such failures are recorded as errors and are not meant to count as wrong answers.
- The operating point for the router was inspected on the same data used for evaluation, so the best-looking point is optimistic. Report the whole curve.
- Results are specific to the reference agent and mock tools in this repository.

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
