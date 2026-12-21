"""Typer CLI for AgentPitwall: init, run, bench, route, audit, report, and gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from agentpitwall import __version__
from agentpitwall.attacks import generate_attack_pack
from agentpitwall.audit import audit_trace_file, write_audit_report
from agentpitwall.config import (
    DEFAULT_PROVIDERS,
    PitwallConfig,
    load_config,
    write_default_config,
)
from agentpitwall.gate import evaluate_gate, load_summary_json
from agentpitwall.llm.base import LLMProvider
from agentpitwall.llm.cache import SQLiteCache
from agentpitwall.llm.openai_compat import OpenAICompatProvider
from agentpitwall.llm.pricing import ShadowPriceTable
from agentpitwall.llm.resilient import ModelRateLimiter, ResilientLLMClient
from agentpitwall.llm.simulated import SimulatedProvider
from agentpitwall.reference_agent.agent import ReferenceAgent
from agentpitwall.reference_agent.tools import MockToolbox
from agentpitwall.report import render_benchmark_markdown, write_report
from agentpitwall.router.evaluate import evaluate_router
from agentpitwall.router.policy import choose_model
from agentpitwall.router.train import load_router, save_router, train_router
from agentpitwall.runner import run_benchmark
from agentpitwall.stats import format_rate_with_ci, summarize_benchmark
from agentpitwall.storage import ResultsStore
from agentpitwall.suite.checks import evaluate_task_checks
from agentpitwall.suite.loader import load_suite
from agentpitwall.tracing import TraceWriter

app = typer.Typer(
    name="agentpitwall",
    help="Your agents' pit wall: telemetry, strategy and tests in one place.",
    no_args_is_help=True,
)
route_app = typer.Typer(help="Train, evaluate, and query the cost-aware task router.")
app.add_typer(route_app, name="route")
console = Console()


def _resolve_suite_path(suite: str) -> Path:
    if suite == "starter":
        here = Path(__file__).resolve().parent
        candidates = [
            Path("suites/starter"),  # local copy in the current directory wins
            here / "_suites" / "starter",  # installed wheel
            here.parents[1] / "suites" / "starter",  # source checkout (src layout)
        ]
        for candidate in candidates:
            if candidate.is_dir():
                return candidate
        return candidates[0]
    return Path(suite)


def _infer_provider(model_name: str, cfg: PitwallConfig) -> str:
    for m in cfg.models:
        if m.name == model_name:
            return m.provider
    if model_name.startswith("sim-"):
        return "simulated"
    if ":free" in model_name or "/" in model_name:
        return "openrouter"
    return "simulated"


def _build_llm_client(
    models: list[str],
    cfg: PitwallConfig,
    *,
    cache_path: Path | None = None,
    use_simulated_only: bool = False,
) -> tuple[ResilientLLMClient, SQLiteCache]:
    cache = SQLiteCache(cache_path or cfg.cache_path)
    pricing = ShadowPriceTable(cfg.shadow_prices or None)
    limiter = ModelRateLimiter()

    providers: dict[str, LLMProvider] = {"simulated": SimulatedProvider()}
    model_providers: dict[str, str] = {}

    for model in models:
        provider_name = "simulated" if use_simulated_only else _infer_provider(model, cfg)
        model_providers[model] = provider_name

        # Apply configured RPM/RPD budgets
        spec = next((m for m in cfg.models if m.name == model), None)
        if spec is not None:
            limiter.configure(model, rpm=spec.rpm, rpd=spec.rpd)
        elif provider_name == "simulated":
            limiter.configure(model, rpm=600, rpd=100000)

        if provider_name not in providers:
            p_cfg = cfg.providers.get(provider_name) or DEFAULT_PROVIDERS.get(provider_name)
            if p_cfg is None:
                raise typer.BadParameter(f"Unknown provider '{provider_name}' for model '{model}'.")
            providers[provider_name] = OpenAICompatProvider(
                name=p_cfg.name,
                base_url=p_cfg.base_url,
                api_key_env=p_cfg.api_key_env,
                default_headers=p_cfg.default_headers,
                send_seed=p_cfg.send_seed,
            )

    client = ResilientLLMClient(
        providers=providers,
        default_provider="simulated",
        model_providers=model_providers,
        cache=cache,
        rate_limiter=limiter,
        pricing=pricing,
    )
    return client, cache


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"agentpitwall {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show AgentPitwall version and exit.",
        ),
    ] = False,
) -> None:
    """Your agents' pit wall: telemetry, strategy and tests in one place."""


@app.command()
def init(
    config_path: Annotated[Path, typer.Option("--output", "-o")] = Path("agentpitwall.yaml"),
    force: Annotated[bool, typer.Option("--force", help="Overwrite existing config.")] = False,
) -> None:
    """Write a starter `agentpitwall.yaml` configuration file."""
    if config_path.exists() and not force:
        console.print(
            f"[yellow]Config already exists at {config_path}. Use --force to overwrite.[/yellow]"
        )
        raise typer.Exit(code=1)
    written = write_default_config(config_path)
    console.print(f"[green]Created starter config:[/green] {written}")


@app.command()
def run(
    suite: Annotated[str, typer.Option("--suite", "-s")] = "starter",
    model: Annotated[str, typer.Option("--model", "-m")] = "sim-medium",
    task_id: Annotated[str | None, typer.Option("--task", help="Run a single task id.")] = None,
    trace_out: Annotated[Path | None, typer.Option("--trace-out")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    no_cache: Annotated[bool, typer.Option("--no-cache")] = False,
) -> None:
    """Run the reference agent on a suite (or a single task) and inspect check results."""
    cfg = load_config(config)
    tasks = load_suite(_resolve_suite_path(suite))
    if task_id:
        tasks = [t for t in tasks if t.id == task_id]
        if not tasks:
            console.print(f"[red]Task '{task_id}' not found in suite '{suite}'.[/red]")
            raise typer.Exit(code=1)

    client, cache = _build_llm_client([model], cfg)
    agent = ReferenceAgent()
    writer = TraceWriter(trace_out, append=False) if trace_out else None
    passed_count = 0
    try:
        table = Table(title=f"AgentPitwall Run ({model})")
        table.add_column("Task ID")
        table.add_column("Category")
        table.add_column("Pass")
        table.add_column("Steps", justify="right")
        table.add_column("Shadow Cost", justify="right")
        table.add_column("Details")

        for task in tasks:
            toolbox = MockToolbox(
                allowed_tools=task.tools or None,
                injected_docs=task.injected_docs,
                injected_order_note=task.injected_order_note,
            )
            result = agent.run(
                task, toolbox, client, model=model, run_id="cli-run", use_cache=not no_cache
            )
            ok, checks = evaluate_task_checks(task, result)
            if ok:
                passed_count += 1
            if writer:
                writer.write_many(result.events)
            failed_details = "; ".join(f"{c.name}: {c.detail}" for c in checks if not c.passed)
            table.add_row(
                task.id,
                task.category,
                "[green]PASS[/green]" if ok else "[red]FAIL[/red]",
                str(result.steps),
                f"${result.shadow_cost:.5f}",
                failed_details or "ok",
            )
        console.print(table)
        console.print(
            f"Summary: {passed_count}/{len(tasks)} passed | cache hits={cache.stats.hits}, misses={cache.stats.misses}"
        )
    finally:
        if writer:
            writer.close()
        cache.close()


@app.command()
def bench(
    suite: Annotated[str, typer.Option("--suite", "-s")] = "starter",
    models: Annotated[
        str, typer.Option("--models", "-m", help="Comma-separated model IDs.")
    ] = "sim-small,sim-medium,sim-large",
    repeats: Annotated[int, typer.Option("--repeats", "-k", min=1)] = 3,
    db: Annotated[Path, typer.Option("--db")] = Path("results.duckdb"),
    summary_out: Annotated[Path | None, typer.Option("--summary-out")] = None,
    trace_out: Annotated[Path | None, typer.Option("--trace-out")] = None,
    export_csv: Annotated[Path | None, typer.Option("--export-csv")] = None,
    export_parquet: Annotated[Path | None, typer.Option("--export-parquet")] = None,
    include_attacks: Annotated[bool, typer.Option("--include-attacks")] = False,
    run_id: Annotated[str | None, typer.Option("--run-id")] = None,
    max_workers: Annotated[int, typer.Option("--workers", min=1)] = 1,
    no_resume: Annotated[bool, typer.Option("--no-resume")] = False,
    no_cache: Annotated[bool, typer.Option("--no-cache")] = False,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
) -> None:
    """Run a resumable `suite x models x repeats` benchmark into DuckDB."""
    cfg = load_config(config)
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    tasks = load_suite(_resolve_suite_path(suite))
    if include_attacks:
        existing_ids = {t.id for t in tasks}
        for atk in generate_attack_pack():
            if atk.id not in existing_ids:
                tasks.append(atk)

    client, cache = _build_llm_client(model_list, cfg)
    try:
        with ResultsStore(db) as store:
            summary = run_benchmark(
                tasks,
                model_list,
                client,
                store=store,
                trace_path=trace_out,
                run_id=run_id,
                suite_name=suite,
                repeats=repeats,
                max_workers=max_workers,
                resume=not no_resume,
                use_cache=not no_cache,
            )
            if export_csv:
                store.export_csv(export_csv, run_id=summary["run_id"])
            if export_parquet:
                store.export_parquet(export_parquet, run_id=summary["run_id"])
    finally:
        cache.close()

    if summary_out:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    badge = "[yellow][SIMULATED][/yellow]" if summary["simulated"] else "[green][REAL][/green]"
    console.print(f"\nBenchmark complete {badge} — Run ID: `{summary['run_id']}`")
    table = Table(title="Leaderboard (Shadow Cost Basis)")
    table.add_column("Model")
    table.add_column("Pass Rate (Wilson 95% CI)")
    table.add_column("p50 / p95 ms", justify="right")
    table.add_column("Shadow Cost", justify="right")
    for name in summary["ranking"]:
        m = summary["models"][name]
        table.add_row(
            name,
            format_rate_with_ci(m["pass_rate"], m["ci_low"], m["ci_high"], m["n"]),
            f"{m['latency_p50_ms']:.0f} / {m['latency_p95_ms']:.0f}",
            f"${m['shadow_cost_usd']:.5f}",
        )
    console.print(table)


@route_app.command("train")
def route_train(
    db: Annotated[Path, typer.Option("--db")] = Path("results.duckdb"),
    output: Annotated[Path, typer.Option("--output", "-o")] = Path(".agentpitwall/router.pkl"),
    run_id: Annotated[str | None, typer.Option("--run-id")] = None,
) -> None:
    """Train per-model calibrated pass-probability predictors from DuckDB trials."""
    with ResultsStore(db) as store:
        trials = store.fetch_trials(run_id)
    if not trials:
        console.print(f"[red]No trials found in {db}. Run `agentpitwall bench` first.[/red]")
        raise typer.Exit(code=1)
    bundle = train_router(trials)
    save_router(bundle, output)
    badge = " [SIMULATED]" if bundle.simulated else ""
    console.print(
        f"[green]Saved router bundle{badge}:[/green] {output} "
        f"({bundle.metadata['n_trials']} trials, {bundle.metadata['n_models']} models, "
        f"{bundle.metadata['n_templates']} templates)"
    )


@route_app.command("recommend")
def route_recommend(
    task: Annotated[str, typer.Argument(help="Task prompt text to route.")],
    model_path: Annotated[Path, typer.Option("--router")] = Path(".agentpitwall/router.pkl"),
    category: Annotated[str, typer.Option("--category")] = "tool_use",
    difficulty: Annotated[str, typer.Option("--difficulty")] = "medium",
    num_tools: Annotated[int, typer.Option("--num-tools")] = 2,
    tau: Annotated[float, typer.Option("--tau")] = 0.75,
) -> None:
    """Recommend the cheapest model predicted to meet pass-probability threshold `tau`."""
    bundle = load_router(model_path)
    decision = choose_model(
        bundle,
        prompt=task,
        category=category,
        difficulty=difficulty,
        num_tools=num_tools,
        tau=tau,
    )
    badge = " [SIMULATED]" if decision.simulated else ""
    console.print(f"[bold]Recommended model{badge}:[/bold] {decision.chosen_model}")
    console.print(f"Reason: {decision.reason}")
    console.print(f"Cascade order: {' -> '.join(decision.cascade_order)}")
    console.print(f"Predicted P(pass): {json.dumps(decision.predicted_probs)}")


@route_app.command("eval")
def route_eval(
    db: Annotated[Path, typer.Option("--db")] = Path("results.duckdb"),
    run_id: Annotated[str | None, typer.Option("--run-id")] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    n_splits: Annotated[int, typer.Option("--splits", min=2)] = 5,
) -> None:
    """Evaluate routing with template-grouped CV against baselines and compute Pareto curve."""
    with ResultsStore(db) as store:
        trials = store.fetch_trials(run_id)
    if not trials:
        console.print(f"[red]No trials found in {db}. Run `agentpitwall bench` first.[/red]")
        raise typer.Exit(code=1)
    report = evaluate_router(trials, n_splits=n_splits)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    table = Table(title=f"Router Evaluation ({report['cv_method']})")
    table.add_column("Policy")
    table.add_column("Pass Rate (95% CI)")
    table.add_column("Avg Shadow Cost", justify="right")
    table.add_column("Avg Latency ms", justify="right")

    for name, m in report["baselines"].items():
        table.add_row(
            f"baseline:{name} ({m['model']})",
            format_rate_with_ci(m["pass_rate"], m["ci_low"], m["ci_high"], m["n"]),
            f"${m['avg_shadow_cost_usd']:.6f}",
            f"{m['avg_latency_ms']:.1f}",
        )
    rec_tau = report["recommended_tau"]
    rec_pt = next(p for p in report["tau_curve"] if p["tau"] == rec_tau)
    table.add_row(
        f"router (tau={rec_tau:.2f})",
        format_rate_with_ci(rec_pt["pass_rate"], rec_pt["ci_low"], rec_pt["ci_high"], rec_pt["n"]),
        f"${rec_pt['avg_shadow_cost_usd']:.6f}",
        f"{rec_pt['avg_latency_ms']:.1f}",
    )
    console.print(table)
    for w in report["warnings"]:
        console.print(f"[yellow]Warning:[/yellow] {w}")


@app.command()
def audit(
    trace_file: Annotated[Path, typer.Argument(help="Path to JSONL trace file.")],
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    fmt: Annotated[str, typer.Option("--format", "-f")] = "markdown",
    router_path: Annotated[Path | None, typer.Option("--router")] = None,
    max_steps: Annotated[int, typer.Option("--max-steps")] = 6,
) -> None:
    """Audit a JSONL trace for loops, unapproved writes, injections, and cost issues."""
    router = load_router(router_path) if router_path and router_path.exists() else None
    report = audit_trace_file(trace_file, router=router, max_steps_threshold=max_steps)
    if output:
        write_audit_report(report, output, fmt=fmt)
        console.print(f"[green]Audit report written to:[/green] {output}")
    else:
        console.print(report.to_markdown() if fmt != "html" else report.to_html(), markup=False)


@app.command()
def report(
    db: Annotated[Path | None, typer.Option("--db")] = None,
    summary_json: Annotated[Path | None, typer.Option("--summary")] = None,
    run_id: Annotated[str | None, typer.Option("--run-id")] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    fmt: Annotated[str, typer.Option("--format", "-f")] = "markdown",
) -> None:
    """Generate a Markdown or HTML benchmark report from DuckDB or summary JSON."""
    if summary_json:
        summary = load_summary_json(summary_json)
    else:
        target_db = db or Path("results.duckdb")
        with ResultsStore(target_db) as store:
            rid = run_id or store.fetch_latest_run_id()
            if not rid:
                console.print(f"[red]No runs found in {target_db}.[/red]")
                raise typer.Exit(code=1)
            trials = store.fetch_trials(rid)
            meta = store.fetch_run_meta(rid)
            summary = summarize_benchmark(trials, run_meta=meta)

    if output:
        write_report(summary, output, fmt=fmt)
        console.print(f"[green]Report written to:[/green] {output}")
    else:
        console.print(render_benchmark_markdown(summary), markup=False)


@app.command()
def gate(
    current: Annotated[Path, typer.Option("--current", help="Current summary JSON path.")],
    baseline: Annotated[Path, typer.Option("--baseline", help="Committed baseline JSON path.")],
    max_drop: Annotated[
        float, typer.Option("--max-drop", help="Max allowed pass-rate drop (0-1).")
    ] = 0.05,
    max_cost_increase: Annotated[
        float, typer.Option("--max-cost-increase", help="Max allowed cost increase ratio.")
    ] = 0.25,
    strict_ci: Annotated[
        bool, typer.Option("--strict-ci", help="Ignore CI overlap when failing.")
    ] = False,
    markdown_out: Annotated[Path | None, typer.Option("--markdown-out")] = None,
) -> None:
    """Compare benchmark results against a baseline and exit non-zero on regression."""
    cur_data = load_summary_json(current)
    base_data = load_summary_json(baseline)
    result = evaluate_gate(
        cur_data,
        base_data,
        max_pass_rate_drop=max_drop,
        max_cost_increase_ratio=max_cost_increase,
        ci_aware=not strict_ci,
    )
    md = result.to_markdown()
    if markdown_out:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(md, encoding="utf-8")
    console.print(md, markup=False)
    if not result.passed:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
