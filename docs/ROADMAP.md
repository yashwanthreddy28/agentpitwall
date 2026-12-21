# Roadmap

Out-of-scope items for `v0.1.0` and planned future milestones:

## v0.2 — Richer Evals & Multi-Domain Support
- Additional YAML starter domains beyond customer support (SQL/analytics assistant, code-review assistant, RAG QA).
- Optional semantic similarity / rubric grading plug-in alongside deterministic checks.
- Native OpenAI function-calling adapter mode for comparing JSON-action vs. native tool calling on models that support both.

## v0.3 — Router & Online Telemetry
- Gradient-boosted tree router option (e.g., `HistGradientBoostingClassifier`) compared fairly against calibrated logistic regression in grouped CV.
- Online cascade runtime wrapper that executes `choose_model` + automatic escalation on invalid JSON or check failure in a single call.
- Confidence calibration reliability diagrams (ECE / Brier score) in reports and the Gradio Space.

## v0.4 — Security & CI Ecosystem
- Expanded adversarial generators (multi-turn crescendo injections, encoded payloads, cross-tool poisoning).
- GitHub PR check annotations directly on modified YAML suite files.
- Optional OpenTelemetry trace export alongside JSONL.
