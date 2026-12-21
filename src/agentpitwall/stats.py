"""Statistical analysis helpers: Wilson 95% CIs, paired bootstrap CIs, and summaries."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def wilson_ci(
    successes: int, total: int, z: float = 1.959963984540054
) -> tuple[float, float, float]:
    """Return `(rate, ci_low, ci_high)` using the Wilson score interval."""
    if total <= 0:
        return (0.0, 0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z**2) / total
    center = (p + (z**2) / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + (z**2) / (4.0 * total)) / total)) / denom
    low = max(0.0, center - half_width)
    high = min(1.0, center + half_width)
    return (round(p, 4), round(low, 4), round(high, 4))


def bootstrap_diff_ci(
    outcomes_a: list[float],
    outcomes_b: list[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap CI for `mean(A) - mean(B)` (uses paired resampling if lengths match)."""
    if not outcomes_a or not outcomes_b:
        return {
            "diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "n_a": len(outcomes_a),
            "n_b": len(outcomes_b),
        }
    arr_a = np.asarray(outcomes_a, dtype=float)
    arr_b = np.asarray(outcomes_b, dtype=float)
    rng = np.random.default_rng(seed)

    if len(arr_a) == len(arr_b):
        diffs = arr_a - arr_b
        indices = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
        boot = diffs[indices].mean(axis=1)
        observed = float(diffs.mean())
    else:
        idx_a = rng.integers(0, len(arr_a), size=(n_resamples, len(arr_a)))
        idx_b = rng.integers(0, len(arr_b), size=(n_resamples, len(arr_b)))
        boot = arr_a[idx_a].mean(axis=1) - arr_b[idx_b].mean(axis=1)
        observed = float(arr_a.mean() - arr_b.mean())

    low = float(np.quantile(boot, alpha / 2.0))
    high = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return {
        "diff": round(observed, 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
        "n_a": int(len(arr_a)),
        "n_b": int(len(arr_b)),
    }


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return round(float(np.percentile(np.asarray(values, dtype=float), q)), 2)


def summarize_model_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall and per-category statistics for a single model's trials."""
    n = len(trials)
    successes = sum(1 for t in trials if bool(t["passed"]))
    rate, ci_low, ci_high = wilson_ci(successes, n)
    latencies = [float(t["latency_ms"]) for t in trials]
    total_cost = sum(float(t["shadow_cost"]) for t in trials)
    total_tokens = sum(int(t["total_tokens"]) for t in trials)
    cost_per_success = (total_cost / successes) if successes > 0 else None
    avg_steps = float(np.mean([float(t["steps"]) for t in trials])) if n else 0.0
    avg_valid_json = float(np.mean([float(t["valid_json_rate"]) for t in trials])) if n else 0.0
    simulated = any(bool(t["simulated"]) for t in trials)

    by_category: dict[str, dict[str, Any]] = {}
    categories = sorted({str(t["category"]) for t in trials})
    for cat in categories:
        cat_trials = [t for t in trials if str(t["category"]) == cat]
        cn = len(cat_trials)
        cs = sum(1 for t in cat_trials if bool(t["passed"]))
        cr, cl, ch = wilson_ci(cs, cn)
        by_category[cat] = {
            "n": cn,
            "passed": cs,
            "pass_rate": cr,
            "ci_low": cl,
            "ci_high": ch,
            "latency_p50_ms": _percentile([float(t["latency_ms"]) for t in cat_trials], 50),
            "shadow_cost_usd": round(sum(float(t["shadow_cost"]) for t in cat_trials), 6),
        }

    return {
        "n": n,
        "passed": successes,
        "pass_rate": rate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "total_tokens": total_tokens,
        "avg_steps": round(avg_steps, 2),
        "valid_json_rate": round(avg_valid_json, 4),
        "shadow_cost_usd": round(total_cost, 6),
        "shadow_cost_per_success_usd": round(cost_per_success, 6)
        if cost_per_success is not None
        else None,
        "simulated": simulated,
        "by_category": by_category,
    }


def summarize_benchmark(
    trials: list[dict[str, Any]],
    *,
    run_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce a complete benchmark summary JSON structure with pairwise bootstrap deltas."""
    models = sorted({str(t["model"]) for t in trials})
    per_model: dict[str, dict[str, Any]] = {}
    for model in models:
        model_trials = [t for t in trials if str(t["model"]) == model]
        per_model[model] = summarize_model_trials(model_trials)

    # Sort leaderboard by pass_rate descending, then cost ascending
    ranking = sorted(
        models,
        key=lambda m: (
            -per_model[m]["pass_rate"],
            per_model[m]["shadow_cost_usd"],
            per_model[m]["latency_p50_ms"],
        ),
    )

    pairwise: list[dict[str, Any]] = []
    for i, m_a in enumerate(ranking):
        for m_b in ranking[i + 1 :]:
            map_a = {
                (str(t["task_id"]), int(t["repeat_idx"])): 1.0 if t["passed"] else 0.0
                for t in trials
                if str(t["model"]) == m_a
            }
            map_b = {
                (str(t["task_id"]), int(t["repeat_idx"])): 1.0 if t["passed"] else 0.0
                for t in trials
                if str(t["model"]) == m_b
            }
            common = sorted(set(map_a).intersection(map_b))
            if common:
                vals_a = [map_a[k] for k in common]
                vals_b = [map_b[k] for k in common]
            else:
                vals_a = list(map_a.values())
                vals_b = list(map_b.values())
            delta = bootstrap_diff_ci(vals_a, vals_b)
            pairwise.append({"model_a": m_a, "model_b": m_b, **delta})

    simulated = any(bool(t["simulated"]) for t in trials)
    if run_meta and run_meta.get("simulated"):
        simulated = True

    overall_n = len(trials)
    overall_pass = sum(1 for t in trials if bool(t["passed"]))
    overall_rate, overall_low, overall_high = wilson_ci(overall_pass, overall_n)

    return {
        "run_id": run_meta.get("run_id") if run_meta else None,
        "suite_name": run_meta.get("suite_name") if run_meta else None,
        "started_at": run_meta.get("started_at") if run_meta else None,
        "finished_at": run_meta.get("finished_at") if run_meta else None,
        "repeats": run_meta.get("repeats") if run_meta else None,
        "simulated": simulated,
        "cost_basis": "shadow_price_usd (free-tier endpoints cost $0 actual; see methodology)",
        "overall": {
            "n": overall_n,
            "passed": overall_pass,
            "pass_rate": overall_rate,
            "ci_low": overall_low,
            "ci_high": overall_high,
            "shadow_cost_usd": round(sum(float(t["shadow_cost"]) for t in trials), 6),
        },
        "ranking": ranking,
        "models": per_model,
        "pairwise_diffs": pairwise,
    }


def format_rate_with_ci(rate: float, ci_low: float, ci_high: float, n: int) -> str:
    """Format pass rate consistently with sample size and 95% CI."""
    return f"{rate * 100:.1f}% (n={n}, 95% CI [{ci_low * 100:.1f}%, {ci_high * 100:.1f}%])"
