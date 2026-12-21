# Security Policy

## Reporting a Vulnerability

If you discover a security issue in AgentPitwall (for example, a secret-redaction bypass, unsafe code execution, or command injection), please do **not** open a public issue. Instead, report it privately via GitHub Security Advisories on the repository.

Please include:
- A concise description of the issue and affected module
- Minimal steps to reproduce (using simulated models wherever possible)
- Suggested fix, if you have one

## Security Design Principles

1. **No stored credentials**: API keys (`OPENROUTER_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY`, `AGENTPITWALL_API_KEY`) are read only from environment variables and never written to disk, DuckDB, SQLite cache, or logs.
2. **Trace redaction**: `agentpitwall.tracing` automatically redacts common secret patterns (`sk-...`, `Bearer ...`, `gsk_...`, `AIza...`, key-value API keys, etc.) before writing JSONL traces.
3. **Untrusted data handling**: Tool outputs, retrieved documents, and prompt-injection payloads in `suites/` and `attacks/` are treated as untrusted text data. No dynamic `eval`/`exec` is used on model outputs or tool payloads.
4. **Safe YAML loading**: All config and suite files use `yaml.safe_load`.
5. **Simulated data separation**: Simulated runs never masquerade as live benchmark results.

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes |
