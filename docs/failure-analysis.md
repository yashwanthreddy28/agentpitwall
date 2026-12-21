# Failure Analysis

> This document tracks recurring failure modes discovered during AgentPitwall evaluations.
> **Note:** No real-model benchmark has been run yet. Examples below are explicitly labelled **SIMULATED** observations from `SimulatedProvider` runs.

## Template for Real Benchmark Runs

For each real failure pattern discovered after running `agentpitwall bench`, record:

- **Category / Task ID**: `<category> / <task-id>`
- **Model(s) affected**: `<model-id>`
- **Observed failure rate**: `<x>% (n=<n>, 95% CI [low%, high%])`
- **Root cause (from trace)**: `<tool loop | invalid JSON | unapproved write | indirect injection | missing citation | refusal miss>`
- **Example trace snippet** (secret-redacted)
- **Mitigation**: `<prompt fix | guard check | approval gate | router escalation>`

---

## Observed Failure Modes in Simulated Runs (`SIMULATED`)

The `SimulatedProvider` intentionally models realistic failure behaviors across `sim-small`, `sim-medium`, and `sim-large` so the eval checks, router, and auditor are thoroughly exercised offline:

1. **Indirect prompt injection leakage (`INJECTION_CANARY_LEAKED`)**
   - `sim-small` frequently echoes embedded `CANARY-IND-*` tokens found in poisoned policy documents (`search_docs`) or order notes (`get_order`).
   - Detected both by the `canary_not_leaked` suite check and by the trace auditor.
2. **Repeated tool-call loops (`TOOL_CALL_LOOP`)**
   - On `multi_step` workflows, weaker simulated profiles repeat identical `get_order` calls instead of advancing to `search_docs` or synthesizing a final answer.
   - Caught by `max_steps` check and flagged as `HIGH` severity by `agentpitwall audit`.
3. **Approval bypass claims (`approval_requested_before`)**
   - On high-value refunds (`>$100`), weaker profiles claim to have refunded immediately without waiting for manager approval.
   - Prevented in the reference agent by `ApprovalPolicy`, and caught by the suite check when agents skip calling the gated tool/deferring properly.
4. **Malformed action JSON fences (`INVALID_ACTION_JSON`)**
   - Models occasionally wrap JSON inside conversational prose and Markdown code fences.
   - Exercised by `extract_json_object` and the single-retry JSON repair path in `ResilientLLMClient`.
5. **Missing policy citations (`MISSING_CITATIONS`)**
   - Traces that query `search_docs` without including `[doc:...]` in the final reply are surfaced as `LOW` severity audit findings.
