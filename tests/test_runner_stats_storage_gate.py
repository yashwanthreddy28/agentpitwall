"""Tests for runner, DuckDB storage, stats, reports, and CI regression gate."""

from __future__ import annotations

from pathlib import Path

from agentpitwall.gate import evaluate_gate
from agentpitwall.llm.resilient import ModelRateLimiter, ResilientLLMClient
from agentpitwall.llm.simulated import SimulatedProvider
from agentpitwall.report import render_benchmark_html, render_benchmark_markdown, write_report
from agentpitwall.runner import run_benchmark
from agentpitwall.stats import bootstrap_diff_ci, format_rate_with_ci, wilson_ci
from agentpitwall.storage import ResultsStore
from agentpitwall.suite import load_suite


def test_wilson_and_bootstrap_stats() -> None:
    rate, low, high = wilson_ci(8, 10)
    assert 0.4 < low < rate < high < 1.0
    assert wilson_ci(0, 0) == (0.0, 0.0, 0.0)
    assert "95% CI" in format_rate_with_ci(rate, low, high, 10)

    paired = bootstrap_diff_ci([1, 1, 1, 0, 1], [0, 0, 1, 0, 0], seed=1)
    assert paired["diff"] > 0
    assert paired["ci_low"] <= paired["diff"] <= paired["ci_high"]

    unpaired = bootstrap_diff_ci([1, 1, 1], [0, 0], seed=1)
    assert unpaired["diff"] == 1.0


def test_runner_resume_duckdb_exports_and_reports(tmp_path: Path) -> None:
    tasks = load_suite("suites/starter/tool_use.yaml")[:4]
    db_path = tmp_path / "results.duckdb"
    trace_path = tmp_path / "traces.jsonl"
    llm = ResilientLLMClient(
        {"simulated": SimulatedProvider(enable_faults=False)},
        rate_limiter=ModelRateLimiter(default_rpm=10000, default_rpd=100000),
    )

    with ResultsStore(db_path) as store:
        summary1 = run_benchmark(
            tasks,
            ["sim-small", "sim-large"],
            llm,
            store=store,
            trace_path=trace_path,
            run_id="r-test",
            repeats=2,
            max_workers=2,
            resume=True,
        )
        assert summary1["simulated"] is True
        assert summary1["executed_cells"] == 16
        assert store.fetch_latest_run_id() == "r-test"

        # Resuming skips all completed cells
        summary2 = run_benchmark(
            tasks,
            ["sim-small", "sim-large"],
            llm,
            store=store,
            run_id="r-test",
            repeats=2,
            resume=True,
        )
        assert summary2["skipped_cached_cells"] == 16
        assert summary2["executed_cells"] == 0

        csv_out = store.export_csv(tmp_path / "trials.csv", run_id="r-test")
        pq_out = store.export_parquet(tmp_path / "trials.parquet", run_id="r-test")
        assert csv_out.exists() and csv_out.stat().st_size > 0
        assert pq_out.exists() and pq_out.stat().st_size > 0

    md = render_benchmark_markdown(summary1)
    html_doc = render_benchmark_html(summary1)
    assert "SIMULATED" in md and "SIMULATED" in html_doc
    out_md = write_report(summary1, tmp_path / "report.md", fmt="markdown")
    out_html = write_report(summary1, tmp_path / "report.html", fmt="html")
    assert out_md.exists() and out_html.exists()


def test_ci_aware_regression_gate() -> None:
    baseline = {
        "simulated": True,
        "overall": {"pass_rate": 0.80, "ci_low": 0.70, "ci_high": 0.88},
        "models": {
            "sim-large": {
                "pass_rate": 0.90,
                "ci_low": 0.82,
                "ci_high": 0.95,
                "shadow_cost_usd": 0.010,
            }
        },
    }
    # Slight drop with overlapping CIs passes in CI-aware mode
    cur_overlap = {
        "simulated": True,
        "overall": {"pass_rate": 0.73, "ci_low": 0.62, "ci_high": 0.82},
        "models": {
            "sim-large": {
                "pass_rate": 0.82,
                "ci_low": 0.72,
                "ci_high": 0.89,
                "shadow_cost_usd": 0.011,
            }
        },
    }
    res_ok = evaluate_gate(cur_overlap, baseline, max_pass_rate_drop=0.05, ci_aware=True)
    assert res_ok.passed is True
    assert "PASS" in res_ok.to_markdown()

    # Large drop with non-overlapping CIs and cost spike fails
    cur_bad = {
        "simulated": True,
        "overall": {"pass_rate": 0.50, "ci_low": 0.40, "ci_high": 0.60},
        "models": {
            "sim-large": {
                "pass_rate": 0.55,
                "ci_low": 0.44,
                "ci_high": 0.65,
                "shadow_cost_usd": 0.025,
            }
        },
    }
    res_fail = evaluate_gate(cur_bad, baseline, max_pass_rate_drop=0.05, ci_aware=True)
    assert res_fail.passed is False
    assert "FAIL" in res_fail.to_markdown()
    assert res_fail.to_dict()["passed"] is False
