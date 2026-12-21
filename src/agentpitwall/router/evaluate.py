"""Honest grouped-CV router evaluation against baselines with Pareto frontier."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold

from agentpitwall.router.policy import choose_model_for_record
from agentpitwall.router.train import train_router
from agentpitwall.stats import wilson_ci


def _metrics_for_selection(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "pass_rate": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "avg_shadow_cost_usd": 0.0,
            "total_shadow_cost_usd": 0.0,
            "avg_latency_ms": 0.0,
        }
    successes = sum(1 for r in rows if bool(r["passed"]))
    rate, low, high = wilson_ci(successes, n)
    costs = [float(r["shadow_cost"]) for r in rows]
    latencies = [float(r["latency_ms"]) for r in rows]
    return {
        "n": n,
        "pass_rate": rate,
        "ci_low": low,
        "ci_high": high,
        "avg_shadow_cost_usd": round(float(np.mean(costs)), 6),
        "total_shadow_cost_usd": round(float(np.sum(costs)), 6),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
    }


def evaluate_router(
    trials: list[dict[str, Any]],
    *,
    tau_grid: list[float] | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate the router using template-grouped CV to prevent leakage.

    Compares the learned router across `tau_grid` against four baselines:
    - `always_cheapest`
    - `always_best` (highest overall pass rate)
    - `random`
    - `oracle` (upper bound: picks cheapest passing model per cell)
    """
    if not trials:
        raise ValueError("Cannot evaluate router with empty trials.")

    taus = tau_grid or [0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    simulated = any(bool(t.get("simulated", False)) for t in trials)

    # Index trials by `(task_id, repeat_idx)` -> `{model: trial}`
    cells: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for t in trials:
        key = (str(t["task_id"]), int(t["repeat_idx"]))
        cells.setdefault(key, {})[str(t["model"])] = t

    models = sorted({str(t["model"]) for t in trials})
    full_cells = [c for c in cells.values() if len(c) == len(models)]
    if not full_cells:
        full_cells = list(cells.values())

    templates = sorted({str(next(iter(c.values())).get("template_id", "")) for c in full_cells})
    n_templates = len(templates)
    warnings: list[str] = []
    if n_templates < 5:
        warnings.append(
            f"Only {n_templates} distinct task templates available; grouped CV cannot reliably "
            "support strong generalization claims."
        )
    if len(full_cells) < 40:
        warnings.append(
            f"Small evaluation sample (n={len(full_cells)} task-repeat cells). Treat routing gains "
            "as exploratory until more tasks/repeats are collected."
        )
    if simulated:
        warnings.append(
            "SIMULATED data: routing metrics reflect synthetic provider profiles, NOT real LLMs."
        )

    actual_splits = max(2, min(n_splits, n_templates)) if n_templates >= 2 else 1
    groups = [
        str(next(iter(c.values())).get("template_id", next(iter(c.values()))["task_id"]))
        for c in full_cells
    ]

    # Pre-compute folds
    if actual_splits >= 2:
        gkf = GroupKFold(n_splits=actual_splits)
        folds = list(gkf.split(full_cells, groups=groups))
    else:
        folds = [(list(range(len(full_cells))), list(range(len(full_cells))))]

    # Collect out-of-fold router selections for each tau
    router_by_tau: dict[float, list[dict[str, Any]]] = {tau: [] for tau in taus}
    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        train_trials: list[dict[str, Any]] = []
        for i in train_idx:
            train_trials.extend(full_cells[i].values())
        bundle = train_router(train_trials, seed=seed + fold_idx)
        for i in test_idx:
            cell = full_cells[i]
            sample_row = next(iter(cell.values()))
            for tau in taus:
                decision = choose_model_for_record(bundle, sample_row, tau=tau)
                chosen = (
                    decision.chosen_model if decision.chosen_model in cell else next(iter(cell))
                )
                router_by_tau[tau].append(cell[chosen])

    # Baselines evaluated on the exact same cells
    model_mean_cost = {
        m: float(np.mean([float(c[m]["shadow_cost"]) for c in full_cells if m in c]))
        for m in models
    }
    model_pass_rate = {
        m: float(np.mean([1.0 if c[m]["passed"] else 0.0 for c in full_cells if m in c]))
        for m in models
    }
    cheapest_model = min(models, key=lambda m: (model_mean_cost[m], m))
    best_model = max(models, key=lambda m: (model_pass_rate[m], -model_mean_cost[m]))

    cheapest_rows = [c[cheapest_model] for c in full_cells if cheapest_model in c]
    best_rows = [c[best_model] for c in full_cells if best_model in c]

    rng = np.random.default_rng(seed)
    random_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    for cell in full_cells:
        avail = sorted(cell.keys())
        random_rows.append(cell[str(rng.choice(avail))])
        passing = [m for m in avail if bool(cell[m]["passed"])]
        if passing:
            pick = min(
                passing, key=lambda m: (float(cell[m]["shadow_cost"]), float(cell[m]["latency_ms"]))
            )
        else:
            pick = min(avail, key=lambda m: float(cell[m]["shadow_cost"]))
        oracle_rows.append(cell[pick])

    baselines = {
        "always_cheapest": {"model": cheapest_model, **_metrics_for_selection(cheapest_rows)},
        "always_best": {"model": best_model, **_metrics_for_selection(best_rows)},
        "random": {"model": "uniform_random", **_metrics_for_selection(random_rows)},
        "oracle": {"model": "oracle_cheapest_pass", **_metrics_for_selection(oracle_rows)},
    }

    curve: list[dict[str, Any]] = []
    for tau in taus:
        metrics = _metrics_for_selection(router_by_tau[tau])
        curve.append({"tau": round(float(tau), 2), **metrics})

    # Compute Pareto-optimal points (maximize pass_rate, minimize avg_shadow_cost_usd)
    pareto_points: list[dict[str, Any]] = []
    for pt in sorted(curve, key=lambda p: (p["avg_shadow_cost_usd"], -p["pass_rate"])):
        if not pareto_points or pt["pass_rate"] > pareto_points[-1]["pass_rate"]:
            pareto_points.append(pt)

    # Flag if data is too small or router cannot beat cheapest/best
    best_cost = baselines["always_best"]["avg_shadow_cost_usd"]
    best_rate = baselines["always_best"]["pass_rate"]
    cost_savings_candidates = [
        pt
        for pt in curve
        if pt["pass_rate"] >= best_rate - 0.05 and pt["avg_shadow_cost_usd"] < best_cost
    ]
    recommended_tau = (
        min(cost_savings_candidates, key=lambda p: p["avg_shadow_cost_usd"])["tau"]
        if cost_savings_candidates
        else max(curve, key=lambda p: (p["pass_rate"], -p["avg_shadow_cost_usd"]))["tau"]
    )

    return {
        "simulated": simulated,
        "cv_method": f"GroupKFold(n_splits={actual_splits}, group='template_id')",
        "n_cells": len(full_cells),
        "n_templates": n_templates,
        "models": models,
        "recommended_tau": recommended_tau,
        "baselines": baselines,
        "tau_curve": curve,
        "pareto_frontier": pareto_points,
        "warnings": warnings,
    }
