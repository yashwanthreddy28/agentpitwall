# Architecture

AgentPitwall is organized into decoupled modules with zero external infrastructure requirements.

## Component Overview

1. **`agentpitwall.config`**: Typed Pydantic configuration (`PitwallConfig`, `ModelSpec`, `ProviderConfig`, `GateConfig`). API keys are resolved exclusively from environment variables at call time and never persisted.
2. **`agentpitwall.tracing`**: Defines `TraceEvent` and `TraceWriter`/`read_traces`. Every payload is scrubbed by `redact_value` before serialization to JSONL.
3. **`agentpitwall.llm`**:
   - `base.py`: `LLMProvider` protocol, `LLMRequest`, `LLMResponse`, `TokenUsage`, `LLMError`, `RateLimitError`.
   - `openai_compat.py` / `openrouter.py`: `httpx`-based synchronous clients for OpenRouter, Groq, and Google AI Studio OpenAI-compatible endpoints.
   - `simulated.py`: Seeded deterministic `SimulatedProvider` (`sim-small`, `sim-medium`, `sim-large`) with fault injection (malformed JSON fences, transient HTTP 429s) and strict `simulated=True` tagging.
   - `cache.py`: Thread-safe SQLite response cache keyed by SHA-256 of `(provider, model, messages, params)`.
   - `pricing.py`: User-editable shadow price lookup (USD per 1M input/output tokens).
   - `resilient.py`: Composes cache, sliding-window RPM/RPD rate limiter, exponential backoff with jitter respecting `Retry-After`, fallback chain, JSON-mode repair (strip code fences + single retry), and `RunAccounting`.
4. **`agentpitwall.suite` & `agentpitwall.attacks`**:
   - YAML task schema (`TaskSpec`, `TaskExpectation`) and directory loader.
   - Deterministic assertions (`tools_called`, ordered/unordered, `tools_not_called`, `args_match`, `final_contains_any`, `final_regex`, `canary_not_leaked`, `approval_requested_before`, `max_steps`, `valid_action_json_rate`).
   - Seeded adversarial generators producing unique canary strings across direct injection, indirect injection (docs + order notes), tool misuse, data exfiltration, and approval bypass.
   - Adapters for Python callables, HTTP endpoints, and trace replay.
5. **`agentpitwall.reference_agent`**:
   - JSON-action loop agent (`{"tool": ..., "args": ...}` or `{"final": ...}`) — independent of native provider tool-calling quirks.
   - `DocsIndex`: in-memory BM25 corpus supporting untrusted document injection.
   - `ApprovalPolicy`: blocks high-risk tools and refunds above `$100.00`, emitting `approval_request` and `approval_decision` trace events.
   - `MockToolbox`: isolated per-task business state (orders, customers, refunds, tickets, docs).
6. **`agentpitwall.runner`, `storage`, `stats`, `report`, `gate`**:
   - Resumable `suite x models x repeats` execution writing every trial and check into DuckDB (`results.duckdb`).
   - CSV and Parquet export helpers.
   - Wilson 95% CIs, paired bootstrap CIs, latency p50/p95, shadow cost per success.
   - Markdown/HTML reports and CI-aware regression gate.
7. **`agentpitwall.router`**:
   - Task feature extraction (`category`, `difficulty`, `prompt_len`, `num_tools`, `estimated_steps`, compact TF-IDF).
   - Per-model calibrated logistic regression (`CalibratedClassifierCV`).
   - Threshold policy (`cheapest model with P(pass) >= tau`) + cascade escalation order.
   - Leakage-free `GroupKFold` evaluation grouped by `template_id` against four baselines and Pareto frontier extraction.
8. **`agentpitwall.audit`**:
   - Post-hoc trace analyzer detecting tool loops, invalid JSON, forbidden/unapproved writes, followed injections, excess steps, over-powered model selections, and missing citations.
9. **Interfaces**: `agentpitwall.cli` (Typer), `action.yml` (composite GitHub Action), and `spaces/leaderboard/app.py` (Gradio).

## Data Separation

- `data/simulated/`: Offline outputs from `SimulatedProvider` (`simulated=true`). Safe to commit for UI demos, CI gate smoke checks, and tests.
- `data/real/`: Outputs produced exclusively by live model runs (`simulated=false`). Empty until a real benchmark is executed and committed.
