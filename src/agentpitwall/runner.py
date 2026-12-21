"""Resumable suite x models x repeats benchmark runner backed by DuckDB and JSONL tracing."""

from __future__ import annotations

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from agentpitwall.llm.resilient import ResilientLLMClient
from agentpitwall.reference_agent.agent import ReferenceAgent
from agentpitwall.reference_agent.tools import MockToolbox
from agentpitwall.stats import summarize_benchmark
from agentpitwall.storage import ResultsStore
from agentpitwall.suite.checks import evaluate_task_checks
from agentpitwall.suite.schema import TaskSpec
from agentpitwall.tracing import TraceWriter

logger = logging.getLogger(__name__)

_INFRA_ERROR_MARKERS = (
    "returned server error",
    "http 429",
    "rate limit",
    "request budget",
    "timed out",
    "network error",
    "missing api key",
    "rejected request",
)


def is_infrastructure_error(error: str | None) -> bool:
    """True if an agent error came from the provider/network, not from model behaviour.

    Such trials say nothing about the model, so they are not recorded and can be
    retried by re-running the same `--run-id`.
    """
    if not error:
        return False
    lowered = error.lower()
    return any(marker in lowered for marker in _INFRA_ERROR_MARKERS)


def run_benchmark(
    tasks: list[TaskSpec],
    models: list[str],
    llm: ResilientLLMClient,
    *,
    store: ResultsStore | None = None,
    db_path: str | Path = "results.duckdb",
    trace_path: str | Path | None = None,
    run_id: str | None = None,
    suite_name: str = "starter",
    repeats: int = 3,
    base_seed: int = 42,
    max_workers: int = 1,
    resume: bool = True,
    use_cache: bool = True,
    fallback_map: dict[str, list[str]] | None = None,
    agent: ReferenceAgent | None = None,
) -> dict[str, Any]:
    """Run `tasks x models x repeats` with resumability, DuckDB storage, and tracing."""
    if not tasks:
        raise ValueError("Cannot run benchmark with an empty task list.")
    if not models:
        raise ValueError("Cannot run benchmark with an empty model list.")
    if repeats < 1:
        raise ValueError("repeats must be >= 1.")

    owns_store = store is None
    active_store = store or ResultsStore(db_path)
    active_agent = agent or ReferenceAgent()
    active_run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
    simulated_flag = any(
        llm.providers[llm.model_providers.get(m, llm.default_provider)].simulated
        for m in models
        if llm.model_providers.get(m, llm.default_provider) in llm.providers
    )

    active_store.create_or_update_run(
        run_id=active_run_id,
        suite_name=suite_name,
        repeats=repeats,
        models=models,
        simulated=simulated_flag,
        config={"base_seed": base_seed, "max_workers": max_workers},
    )

    completed = active_store.completed_keys(active_run_id) if resume else set()
    jobs: list[tuple[TaskSpec, str, int, int]] = []
    for model in models:
        for repeat_idx in range(repeats):
            seed = base_seed + repeat_idx * 1009
            for task in tasks:
                if (task.id, model, repeat_idx) in completed:
                    continue
                jobs.append((task, model, repeat_idx, seed))

    writer: TraceWriter | None = TraceWriter(trace_path, append=resume) if trace_path else None

    def _execute_cell(task: TaskSpec, model: str, repeat_idx: int, seed: int) -> tuple[Any, ...]:
        toolbox = MockToolbox(
            allowed_tools=task.tools or None,
            injected_docs=task.injected_docs,
            injected_order_note=task.injected_order_note,
        )
        fallbacks = (fallback_map or {}).get(model)
        agent_run = active_agent.run(
            task,
            toolbox,
            llm,
            model=model,
            run_id=f"{active_run_id}-r{repeat_idx}",
            seed=seed,
            fallback_models=fallbacks,
            use_cache=use_cache,
        )
        passed, checks = evaluate_task_checks(task, agent_run)
        return (task, model, repeat_idx, seed, passed, agent_run, checks)

    infra_skipped = 0
    try:
        if max_workers <= 1 or len(jobs) <= 1:
            for task, model, repeat_idx, seed in jobs:
                _, _, _, _, passed, agent_run, checks = _execute_cell(task, model, repeat_idx, seed)
                if is_infrastructure_error(agent_run.error):
                    infra_skipped += 1
                    continue
                active_store.record_trial(
                    run_id=active_run_id,
                    task=task,
                    model=model,
                    repeat_idx=repeat_idx,
                    seed=seed,
                    passed=passed,
                    agent_run=agent_run,
                    checks=checks,
                )
                if writer is not None:
                    writer.write_many(agent_run.events)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [
                    pool.submit(_execute_cell, task, model, repeat_idx, seed)
                    for task, model, repeat_idx, seed in jobs
                ]
                for future in as_completed(futures):
                    task, model, repeat_idx, seed, passed, agent_run, checks = future.result()
                    if is_infrastructure_error(agent_run.error):
                        infra_skipped += 1
                        continue
                    active_store.record_trial(
                        run_id=active_run_id,
                        task=task,
                        model=model,
                        repeat_idx=repeat_idx,
                        seed=seed,
                        passed=passed,
                        agent_run=agent_run,
                        checks=checks,
                    )
                    if writer is not None:
                        writer.write_many(agent_run.events)

        if infra_skipped:
            logger.warning(
                "%d trial(s) hit provider/network errors and were NOT recorded. "
                "Re-run with the same --run-id to retry them.",
                infra_skipped,
            )
        active_store.mark_run_finished(active_run_id)
        trials = active_store.fetch_trials(active_run_id)
        meta = active_store.fetch_run_meta(active_run_id)
        summary = summarize_benchmark(trials, run_meta=meta)
        summary["accounting"] = llm.accounting.as_dict()
        summary["skipped_cached_cells"] = len(completed)
        summary["executed_cells"] = len(jobs)
        summary["infrastructure_errors_skipped"] = infra_skipped
        return summary
    finally:
        if writer is not None:
            writer.close()
        if owns_store:
            active_store.close()
