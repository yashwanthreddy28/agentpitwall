"""Shadow price table for meaningful cost accounting on free-tier endpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from agentpitwall.llm.base import TokenUsage


@dataclass(frozen=True)
class ShadowPrice:
    """USD per 1M tokens for an equivalent paid model tier."""

    input_per_1m: float
    output_per_1m: float
    reference_tier: str = "comparable paid tier"


# Default shadow prices (USD per 1M input / output tokens).
# Free-tier endpoints cost $0 at the API bill; these shadow prices let you compare
# quality-vs-cost trade-offs as if running on comparable paid tiers.
DEFAULT_SHADOW_PRICES: dict[str, ShadowPrice] = {
    # Simulated models used in offline tests and demos
    "sim-small": ShadowPrice(0.10, 0.30, "comparable 8B tier"),
    "sim-medium": ShadowPrice(0.40, 1.20, "comparable 32B-70B tier"),
    "sim-large": ShadowPrice(2.50, 10.00, "comparable frontier tier"),
    # Common OpenRouter :free models mapped to comparable paid tiers
    "meta-llama/llama-3.2-3b-instruct:free": ShadowPrice(0.06, 0.06, "Llama 3.2 3B paid"),
    "meta-llama/llama-3.1-8b-instruct:free": ShadowPrice(0.08, 0.10, "Llama 3.1 8B paid"),
    "meta-llama/llama-3.3-70b-instruct:free": ShadowPrice(0.35, 0.70, "Llama 3.3 70B paid"),
    "qwen/qwen-2.5-7b-instruct:free": ShadowPrice(0.08, 0.16, "Qwen 2.5 7B paid"),
    "qwen/qwen-2.5-72b-instruct:free": ShadowPrice(0.35, 0.80, "Qwen 2.5 72B paid"),
    "mistralai/mistral-7b-instruct:free": ShadowPrice(0.07, 0.10, "Mistral 7B paid"),
    "mistralai/mistral-small-3.1-24b-instruct:free": ShadowPrice(0.15, 0.35, "Mistral Small paid"),
    "google/gemma-2-9b-it:free": ShadowPrice(0.08, 0.12, "Gemma 2 9B paid"),
    "google/gemma-3-27b-it:free": ShadowPrice(0.20, 0.40, "Gemma 3 27B paid"),
    "google/gemini-2.0-flash-exp:free": ShadowPrice(0.10, 0.40, "Gemini Flash paid"),
    "deepseek/deepseek-r1:free": ShadowPrice(0.55, 2.19, "DeepSeek R1 paid"),
    "deepseek/deepseek-chat-v3-0324:free": ShadowPrice(0.27, 1.10, "DeepSeek V3 paid"),
}

FALLBACK_SHADOW_PRICE = ShadowPrice(0.30, 0.90, "default fallback tier")


class ShadowPriceTable:
    """User-editable lookup table mapping model IDs to shadow USD prices."""

    def __init__(self, overrides: dict[str, ShadowPrice | dict[str, float]] | None = None) -> None:
        self._table: dict[str, ShadowPrice] = dict(DEFAULT_SHADOW_PRICES)
        if overrides:
            for model, spec in overrides.items():
                if isinstance(spec, ShadowPrice):
                    self._table[model] = spec
                else:
                    self._table[model] = ShadowPrice(
                        input_per_1m=float(spec["input_per_1m"]),
                        output_per_1m=float(spec["output_per_1m"]),
                        reference_tier=str(spec.get("reference_tier", "custom override")),
                    )

    @classmethod
    def from_yaml(cls, path: str | Path) -> ShadowPriceTable:
        raw: Any = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Shadow price YAML {path} must be a mapping.")
        return cls(overrides=raw)

    def get(self, model: str) -> ShadowPrice:
        if model in self._table:
            return self._table[model]
        # Match by stripping `:free` suffix or prefix substring
        stripped = model.removesuffix(":free")
        for key, price in self._table.items():
            if key.removesuffix(":free") == stripped:
                return price
        lowered = model.lower()
        if any(tok in lowered for tok in ("3b", "4b", "7b", "8b", "mini", "small")):
            return ShadowPrice(0.10, 0.25, "heuristic small tier")
        if any(tok in lowered for tok in ("70b", "72b", "27b", "32b", "medium")):
            return ShadowPrice(0.40, 1.00, "heuristic medium tier")
        if any(tok in lowered for tok in ("405b", "r1", "opus", "large", "pro")):
            return ShadowPrice(2.00, 8.00, "heuristic large tier")
        return FALLBACK_SHADOW_PRICE

    def estimate_cost(self, model: str, usage: TokenUsage) -> float:
        """Compute shadow USD cost for a single call."""
        price = self.get(model)
        input_cost = (usage.prompt_tokens / 1_000_000.0) * price.input_per_1m
        output_cost = (usage.completion_tokens / 1_000_000.0) * price.output_per_1m
        return round(input_cost + output_cost, 8)

    def as_dict(self) -> dict[str, dict[str, float | str]]:
        return {
            model: {
                "input_per_1m": p.input_per_1m,
                "output_per_1m": p.output_per_1m,
                "reference_tier": p.reference_tier,
            }
            for model, p in sorted(self._table.items())
        }
