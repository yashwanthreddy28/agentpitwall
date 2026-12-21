"""Example: run a simulated benchmark, train the auto-router, and evaluate with grouped CV."""

from __future__ import annotations

from pathlib import Path

from agentpitwall.llm import ModelRateLimiter, ResilientLLMClient, SimulatedProvider
from agentpitwall.router import choose_model, evaluate_router, train_router
from agentpitwall.runner import run_benchmark
from agentpitwall.storage import ResultsStore
from agentpitwall.suite import load_suite


def main() -> None:
    tasks = load_suite("suites/starter")
    models = ["sim-small", "sim-medium", "sim-large"]
    limiter = ModelRateLimiter(default_rpm=10000, default_rpd=100000)
    llm = ResilientLLMClient({"simulated": SimulatedProvider()}, rate_limiter=limiter)

    db_path = Path(".agentpitwall/example_router.duckdb")
    with ResultsStore(db_path) as store:
        summary = run_benchmark(tasks, models, llm, store=store, repeats=2, resume=False)
        trials = store.fetch_trials(summary["run_id"])

    print(f"Benchmark simulated={summary['simulated']} | total trials={len(trials)}")
    bundle = train_router(trials)
    decision = choose_model(
        bundle,
        prompt="Refund order 1042 in full.",
        category="approval",
        difficulty="medium",
        num_tools=3,
        tau=0.75,
    )
    print(f"Recommended [SIMULATED]: {decision.chosen_model} | {decision.reason}")

    eval_report = evaluate_router(trials, n_splits=4)
    print(f"CV: {eval_report['cv_method']} | recommended tau={eval_report['recommended_tau']}")
    for name, m in eval_report["baselines"].items():
        print(
            f"  baseline:{name:16s} pass={m['pass_rate'] * 100:5.1f}% avg_cost=${m['avg_shadow_cost_usd']:.6f}"
        )


if __name__ == "__main__":
    main()
