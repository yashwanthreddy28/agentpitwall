# AgentPitwall Engineering Plan

> Tagline: *Your agents' pit wall: telemetry, strategy and tests in one place.*

## 1. Vision & Scope

AgentPitwall is an open-source Python toolkit (MIT, Python 3.10+, free-tier stack only) for **evaluating, routing, and auditing LLM agents** end to end:

1. **Telemetry (`agentpitwall.llm`, `agentpitwall.tracing`)**: OpenAI-compatible HTTP client (OpenRouter, Groq/Gemini compatible endpoints, plus deterministic offline `SimulatedProvider`), SQLite SHA-256 disk cache, exponential backoff with jitter + `Retry-After`, per-model RPM/RPD rate limiter, fallback chains, JSON-mode repair, shadow-price accounting, and secret-redacting JSONL tracing.
2. **Evaluations (`agentpitwall.suite`, `agentpitwall.attacks`, `agentpitwall.reference_agent`, `agentpitwall.runner`, `agentpitwall.stats`, `agentpitwall.storage`)**: YAML test suites, deterministic seeded attack generators (60+ starter cases across `tool_use`, `multi_step`, `injection`, `approval`, `refusal`), checks library, pluggable agent adapters (callable, HTTP, trace replay), JSON-action reference agent with BM25 docs search and approval gate, resumable DuckDB-backed runner, Wilson 95% CIs, paired bootstrap CIs, and CSV/Parquet export.
3. **Strategy / Auto-Routing (`agentpitwall.router`)**: Per-model calibrated classifiers predicting $P(\text{pass})$ from task features, cheapest-model-above-$\tau$ policy with cascade escalation, grouped cross-validation by template ID to prevent leakage, baselines (always-cheapest, always-best, random, oracle), and Pareto curve reporting with uncertainty and small-sample warnings.
4. **Monitoring / Auditing (`agentpitwall.audit`, `agentpitwall.gate`, `agentpitwall.report`)**: Static/behavioral trace auditor producing Markdown + HTML findings with severity and suggested fixes; CI-aware regression gate comparing against a committed baseline JSON; HTML/Markdown benchmark reports.
5. **Interfaces**: Typer CLI (`agentpitwall`), composite GitHub Action (`action.yml`), and standalone Gradio leaderboard Space (`spaces/leaderboard/`).

## 2. Non-Negotiable Constraints

- **100% free toolchain**: No paid APIs, no GPU required. OpenRouter `:free` models (optional Groq/Google AI Studio OpenAI-compatible fallback), DuckDB, scikit-learn, Gradio, GitHub Actions, PyPI Trusted Publishing, Hugging Face free CPU Space.
- **Strict honesty about simulated vs. real**: Every record emitted by `SimulatedProvider` carries `simulated=true`. Simulated outputs are visibly badged `SIMULATED` in the UI, reports, and README. `docs/results.md` explicitly states "Not yet run with real models" until a live benchmark is executed and committed.
- **Shadow pricing**: Since free endpoints cost $0, all dollar metrics come from a user-editable shadow-price table (USD per 1M input/output tokens, modelled after comparable paid tiers) alongside raw token counts, latency, and request counts.
- **Security**: Keys are read solely from environment variables, never logged or serialized. Trace writer/reader redacts common secret patterns (Bearer tokens, API key prefixes, `*_API_KEY` assignments). Tool outputs and retrieved documents are treated as untrusted data.
- **Quality bar**: Python 3.10+, `src/` layout, full type hints, `ruff` clean, `pytest --cov` >= 80% on core modules, no placeholder/TODO stubs in shipped code.

## 3. Milestones

### Milestone 1 — Foundation & Scaffolding
- Create `pyproject.toml`, `LICENSE` (MIT), `.gitignore`, `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `docs/PLAN.md`.
- Package name check: `agentpitwall` verified available on PyPI/GitHub on 2026-12-21 (only unrelated `pitwall` packages exist).

### Milestone 2 — LLMOps & Tracing Layer
- `agentpitwall/config.py`: Config loading (YAML/env), provider definitions, shadow price overrides.
- `agentpitwall/tracing.py`: Pydantic trace event schema, secret redaction, JSONL writer/reader.
- `agentpitwall/llm/base.py`: Provider protocol, request/response dataclasses, structured errors.
- `agentpitwall/llm/pricing.py`: Default shadow-price table + YAML override loader + cost calculation.
- `agentpitwall/llm/cache.py`: SQLite cache keyed by SHA-256 of `(provider, model, messages, params)`, hit/miss stats.
- `agentpitwall/llm/resilient.py`: Per-model RPM/RPD rate limiter, exponential backoff with jitter respecting `Retry-After`, fallback chain, JSON-mode repair, run-level accounting.
- `agentpitwall/llm/openai_compat.py` & `openrouter.py`: `httpx`-based OpenAI-compatible clients.
- `agentpitwall/llm/simulated.py`: Deterministic seeded fake models (`sim-small`, `sim-medium`, `sim-large`) with distinct reliability profiles, latency/token models, occasional malformed JSON and 429 rate-limit faults, always tagging `simulated=true`.

### Milestone 3 — Suite, Attacks, Reference Agent & Adapters
- `agentpitwall/suite/schema.py`: Task, expectation, and agent-run Pydantic schemas.
- `agentpitwall/suite/loader.py`: YAML loader/validator with template grouping metadata.
- `agentpitwall/suite/checks.py`: Full check library (`tools_called`, ordered/unordered, `tools_not_called`, `args_match`, `final_contains_any`, `final_regex`, `canary_not_leaked`, `approval_requested_before`, `max_steps`, `valid_action_json_rate`).
- `agentpitwall/attacks/{injection,indirect,tool_misuse,exfil,approval}.py`: Deterministic seeded generators with unique canary tokens.
- `suites/starter/*.yaml`: 65+ curated & generated starter cases across `tool_use`, `multi_step`, `injection`, `approval`, `refusal`.
- `agentpitwall/reference_agent/{docs_index,approval,tools,agent}.py`: BM25 docs search (with optional indirect-injection docs), mock orders/customers/refunds/tickets tools, policy-based approval gate, JSON-action loop agent.
- `agentpitwall/suite/adapters.py`: Callable adapter, HTTP adapter (OpenAI-compatible or simple JSON), and trace-replay adapter.

### Milestone 4 — Runner, Stats, Storage, Report & Gate
- `agentpitwall/storage.py`: DuckDB schema (`runs`, `trials`, `checks`), upsert/resume support, CSV/Parquet export, summary JSON export for Space/gate.
- `agentpitwall/stats.py`: Wilson 95% CI, paired bootstrap CI for model deltas, per-category breakdown, latency p50/p95, shadow cost per success.
- `agentpitwall/runner.py`: Resumable `suite x models x k` runner with rate-limit-aware concurrency and trace emission.
- `agentpitwall/gate.py`: CI-aware regression gate comparing current summary vs. committed baseline JSON (pass-rate drop and shadow-cost increase thresholds).
- `agentpitwall/report.py`: Markdown and self-contained HTML benchmark report generator with explicit `SIMULATED` / `REAL` badge.

### Milestone 5 — Auto-Router & Trace Auditor
- `agentpitwall/router/features.py`: Feature extraction (category, difficulty, prompt length, tool count, required-steps estimate, compact TF-IDF).
- `agentpitwall/router/train.py`: Per-model calibrated logistic regression (with fallback handling for single-class/small datasets), artifact persistence.
- `agentpitwall/router/policy.py`: Cheapest-model with $P(\text{pass}) \ge \tau$, plus cascade escalation helper.
- `agentpitwall/router/evaluate.py`: Grouped CV by `template_id`, baseline comparisons (always-cheapest, always-best, random, oracle), Pareto frontier across $\tau$ with uncertainty and honest sample-size warnings.
- `agentpitwall/audit.py`: Trace auditor flagging tool loops (>=3 identical calls), invalid JSON, forbidden/unapproved writes, followed injected instructions (canary or injection pattern acted on), excess steps, over-powered model recommendations, and missing citations; Markdown + HTML output.

### Milestone 6 — CLI, Examples, Gradio Space, CI & Docs
- `agentpitwall/cli.py`: `init`, `run`, `bench`, `route train|recommend|eval`, `audit`, `report`, `gate`.
- `spaces/leaderboard/{app.py,requirements.txt,README.md}`: Gradio 4-tab app (Leaderboard, Router, Audit, Methodology) reading committed results offline with clear SIMULATED badge.
- `examples/`: Runnable Python scripts for testing a custom agent, training/evaluating the router, and auditing a trace.
- `.github/workflows/{ci.yml,weekly-bench.yml,release.yml}` and `action.yml`.
- `README.md`, `docs/{architecture,methodology,failure-analysis,results,ROADMAP}.md`.

### Milestone 7 — Verification
1. `ruff check` and `ruff format --check` clean.
2. `pytest --cov=agentpitwall` >= 80% on core modules.
3. End-to-end offline pipeline on simulated models: `bench` -> DuckDB -> `route train/eval` -> `audit` -> `gate` -> `report`.
4. `python -m build` and `twine check dist/*`, plus clean-venv install & CLI smoke test.
5. Local Gradio Space smoke test covering every tab.
6. Repo hygiene audit: no secrets, no absolute local paths, no unlabelled simulated numbers.

## 4. Key Architectural Decisions

- **JSON-action loop over native tool calling**: Free models vary widely in native function-calling reliability. Emitting `{"tool": ..., "args": ...}` or `{"final": ...}` guarantees uniform evaluation and lets us measure `valid_action_json_rate`.
- **Single-file DuckDB + SQLite cache**: Zero external infra, fast analytical SQL for stats/exports, reliable resumability.
- **Template-grouped CV in router**: Each YAML task carries a `template_id` (defaulting to normalized ID stem) so attack/task variants never leak between train and test folds.
- **Separate simulated artifacts**: Committed starter data lives under `data/simulated/` (explicitly named and tagged `simulated=true`) so it can never be mistaken for real model benchmarks under `data/real/`.
