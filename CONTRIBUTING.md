# Contributing to AgentPitwall

Thank you for your interest in contributing! AgentPitwall prioritizes engineering clarity, statistical honesty, and zero-cost reproducibility.

## Development Setup

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -e ".[dev,ui]"
```

## Quality Checks

Run these before opening a PR:

```bash
ruff check src tests examples spaces
ruff format --check src tests examples spaces
pytest --cov=agentpitwall
```

## Guidelines

1. **Never commit secrets or real API keys.** Read credentials from environment variables only.
2. **Never fabricate benchmark results.** Label all simulated outputs with `simulated=true` and `SIMULATED` badges. Real results belong in `data/real/` only when produced by an actual run.
3. **Keep tests offline by default.** Use `SimulatedProvider` or mocked `httpx.MockTransport` for unit/integration tests. Mark any live-API tests with `@pytest.mark.network`.
4. **Report uncertainty.** Any pass-rate metric should include sample size `n` and a confidence interval (Wilson 95% CI or bootstrap CI).
5. **Adding a test case**: Add YAML tasks under `suites/starter/` with a clear `template_id`, `category`, `difficulty`, and deterministic `expect` checks.

## Pull Request Process

- Keep PRs focused on a single feature, fix, or documentation improvement.
- Add or update unit tests so core coverage remains at or above 80%.
- Update `CHANGELOG.md` under `[Unreleased]` for user-visible changes.
