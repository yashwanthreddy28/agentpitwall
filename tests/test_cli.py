"""End-to-end CLI smoke tests via Typer CliRunner (offline simulated mode)."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from agentpitwall.cli import app

runner = CliRunner()


def test_cli_end_to_end_pipeline(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]
    suite_dir = str(repo_root / "suites" / "starter" / "tool_use.yaml")

    assert runner.invoke(app, ["--version"]).exit_code == 0
    assert runner.invoke(app, ["init", "--output", "agentpitwall.yaml"]).exit_code == 0
    assert runner.invoke(app, ["init", "--output", "agentpitwall.yaml"]).exit_code == 1

    res_run = runner.invoke(
        app,
        ["run", "--suite", suite_dir, "--model", "sim-medium", "--task", "tool-order-status-01"],
    )
    assert res_run.exit_code == 0

    res_bench = runner.invoke(
        app,
        [
            "bench",
            "--suite",
            suite_dir,
            "--models",
            "sim-small,sim-large",
            "--repeats",
            "1",
            "--db",
            "results.duckdb",
            "--summary-out",
            "summary.json",
            "--trace-out",
            "traces.jsonl",
            "--export-csv",
            "trials.csv",
        ],
    )
    assert res_bench.exit_code == 0

    assert (
        runner.invoke(
            app, ["route", "train", "--db", "results.duckdb", "--output", "router.pkl"]
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app, ["route", "recommend", "Check order 1042", "--router", "router.pkl"]
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            [
                "route",
                "eval",
                "--db",
                "results.duckdb",
                "--output",
                "router_eval.json",
                "--splits",
                "2",
            ],
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app, ["audit", "traces.jsonl", "--router", "router.pkl", "--output", "audit.md"]
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            ["report", "--summary", "summary.json", "--output", "report.html", "--format", "html"],
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app, ["gate", "--current", "summary.json", "--baseline", "summary.json"]
        ).exit_code
        == 0
    )
