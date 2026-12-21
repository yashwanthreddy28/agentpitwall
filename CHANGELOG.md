# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-21

### Added
- **LLMOps layer** (`agentpitwall.llm`): OpenAI-compatible `httpx` client for OpenRouter/Groq/Gemini, deterministic `SimulatedProvider`, SQLite SHA-256 disk cache with hit/miss counters, exponential backoff with jitter respecting `Retry-After`, per-model RPM/RPD rate limiter, fallback chains, JSON-mode repair, and shadow-price cost accounting.
- **Tracing** (`agentpitwall.tracing`): Structured JSONL event schema with automatic secret redaction and writer/reader helpers.
- **Eval suite & attack pack** (`agentpitwall.suite`, `agentpitwall.attacks`): YAML schema, validation loader, full checks library, seeded generators for direct injection, indirect injection, tool misuse, data exfiltration, and approval bypass, plus 65+ starter cases under `suites/starter/`.
- **Agent adapters & reference agent**: Callable, HTTP, and trace-replay adapters; JSON-action reference agent with BM25 docs search and policy-gated human approval.
- **Runner, storage, stats, report & gate**: Resumable `suite x models x k` runner, DuckDB storage with CSV/Parquet export, Wilson 95% CIs, paired bootstrap CIs, latency p50/p95, shadow cost per success, Markdown/HTML reports with SIMULATED/REAL badges, and CI-aware regression gate.
- **Auto-router** (`agentpitwall.router`): Task feature extraction, per-model calibrated logistic regression, cheapest-model-above-threshold policy with cascade escalation, grouped CV evaluation against baselines, and Pareto frontier with uncertainty and sample-size warnings.
- **Trace auditor** (`agentpitwall.audit`): Detects tool loops, invalid action JSON, forbidden/unapproved writes, followed injected instructions, excess steps, over-powered model choices, and missing citations.
- **CLI, GitHub Action, Gradio Space**: `agentpitwall` CLI (`init`, `run`, `bench`, `route`, `audit`, `report`, `gate`), composite `action.yml`, weekly benchmark workflow, release workflow (PyPI trusted publishing), and offline-ready Gradio leaderboard Space.
