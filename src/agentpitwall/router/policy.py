"""Routing policy: cheapest model whose predicted P(pass) >= tau, plus cascade fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agentpitwall.router.features import build_task_record
from agentpitwall.router.train import RouterBundle


@dataclass(frozen=True)
class RoutingDecision:
    """Decision emitted by the router for a single task."""

    chosen_model: str
    cascade_order: list[str]
    threshold_tau: float
    predicted_probs: dict[str, float]
    estimated_cost_usd: float
    reason: str
    simulated: bool


def choose_model(
    bundle: RouterBundle,
    *,
    prompt: str,
    category: str = "tool_use",
    difficulty: str = "medium",
    num_tools: int = 1,
    estimated_steps: int | None = None,
    tau: float = 0.75,
) -> RoutingDecision:
    """Pick the cheapest model whose predicted P(pass) >= tau, else highest P(pass)."""
    record = build_task_record(
        prompt=prompt,
        category=category,
        difficulty=difficulty,
        num_tools=num_tools,
        estimated_steps=estimated_steps,
    )
    return choose_model_for_record(bundle, record, tau=tau)


def choose_model_for_record(
    bundle: RouterBundle,
    record: dict[str, Any],
    *,
    tau: float = 0.75,
) -> RoutingDecision:
    prob_map = {
        name: round(float(arr[0]), 4)
        for name, arr in bundle.predict_all([record]).items()
    }
    ordered_by_cost = sorted(
        bundle.predictors.keys(),
        key=lambda m: (bundle.model_costs.get(m, 0.0), bundle.model_latencies.get(m, 0.0), m),
    )
    qualifying = [m for m in ordered_by_cost if prob_map[m] >= tau]
    if qualifying:
        chosen = qualifying[0]
        reason = (
            f"Cheapest model with predicted P(pass) >= {tau:.2f} "
            f"(P={prob_map[chosen]:.2f}, est shadow cost=${bundle.model_costs.get(chosen, 0.0):.5f})."
        )
    else:
        chosen = max(
            ordered_by_cost,
            key=lambda m: (prob_map[m], -bundle.model_costs.get(m, 0.0)),
        )
        reason = (
            f"No model met P(pass) >= {tau:.2f}; fell back to highest predicted P(pass) "
            f"({chosen}, P={prob_map[chosen]:.2f})."
        )

    # Cascade escalation: start at chosen, escalate to stronger/pricier alternatives
    stronger = [
        m for m in ordered_by_cost
        if m != chosen and bundle.model_costs.get(m, 0.0) >= bundle.model_costs.get(chosen, 0.0)
    ]
    stronger.sort(key=lambda m: (-prob_map[m], bundle.model_costs.get(m, 0.0)))
    cascade = [chosen] + stronger

    return RoutingDecision(
        chosen_model=chosen,
        cascade_order=cascade,
        threshold_tau=tau,
        predicted_probs=prob_map,
        estimated_cost_usd=round(bundle.model_costs.get(chosen, 0.0), 6),
        reason=reason,
        simulated=bundle.simulated,
    )


def select_with_cascade(
    bundle: RouterBundle,
    record: dict[str, Any],
    *,
    tau: float = 0.75,
    failed_models: set[str] | None = None,
) -> str | None:
    """Return the next model to try in a runtime escalation cascade."""
    decision = choose_model_for_record(bundle, record, tau=tau)
    tried = failed_models or set()
    for candidate in decision.cascade_order:
        if candidate not in tried:
            return candidate
    return None
