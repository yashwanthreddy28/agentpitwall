"""Resilient LLM client with caching, rate limiting, retries, fallbacks, and JSON repair."""

from __future__ import annotations

import json
import random
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agentpitwall.llm.base import LLMError, LLMProvider, LLMRequest, LLMResponse, RateLimitError
from agentpitwall.llm.cache import SQLiteCache, build_cache_key
from agentpitwall.llm.pricing import ShadowPriceTable

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> dict[str, Any]:
    """Strip optional markdown code fences and parse a JSON object."""
    cleaned = text.strip()
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        snippet = cleaned[start : end + 1]
        parsed = json.loads(snippet)
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("Response does not contain a valid JSON object.")


@dataclass
class _ModelBudget:
    rpm: int
    rpd: int
    minute_hits: deque[float] = field(default_factory=deque)
    day_hits: deque[float] = field(default_factory=deque)


class ModelRateLimiter:
    """Thread-safe sliding-window RPM and RPD rate limiter per model."""

    def __init__(
        self,
        *,
        default_rpm: int = 20,
        default_rpd: int = 200,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.default_rpm = default_rpm
        self.default_rpd = default_rpd
        self._clock = clock
        self._sleep = sleeper
        self._lock = threading.Lock()
        self._budgets: dict[str, _ModelBudget] = {}

    def configure(self, model: str, *, rpm: int, rpd: int) -> None:
        with self._lock:
            self._budgets[model] = _ModelBudget(rpm=max(1, rpm), rpd=max(1, rpd))

    def acquire(self, model: str, *, max_wait_s: float = 30.0) -> None:
        deadline = self._clock() + max_wait_s
        while True:
            wait_s = 0.0
            with self._lock:
                budget = self._budgets.setdefault(
                    model, _ModelBudget(rpm=self.default_rpm, rpd=self.default_rpd)
                )
                now = self._clock()
                while budget.minute_hits and now - budget.minute_hits[0] >= 60.0:
                    budget.minute_hits.popleft()
                while budget.day_hits and now - budget.day_hits[0] >= 86400.0:
                    budget.day_hits.popleft()

                if len(budget.day_hits) >= budget.rpd:
                    raise RateLimitError(
                        f"Daily request budget ({budget.rpd} RPD) exhausted for model '{model}'."
                    )

                if len(budget.minute_hits) < budget.rpm:
                    budget.minute_hits.append(now)
                    budget.day_hits.append(now)
                    return

                wait_s = max(0.05, 60.0 - (now - budget.minute_hits[0]))

            remaining = deadline - self._clock()
            if wait_s > remaining:
                raise RateLimitError(
                    f"Per-minute rate limit ({budget.rpm} RPM) exceeded for model '{model}'.",
                    retry_after_s=wait_s,
                )
            self._sleep(min(wait_s, 2.0))


@dataclass
class RunAccounting:
    """Aggregate accounting across calls made through a ResilientLLMClient."""

    calls: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    retries: int = 0
    fallbacks: int = 0
    json_repairs: int = 0
    errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_latency_ms: float = 0.0
    shadow_cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def record(self, response: LLMResponse) -> None:
        self.calls += 1
        if response.cache_hit:
            self.cache_hits += 1
        else:
            self.cache_misses += 1
        self.retries += response.retries
        if response.fallback_used:
            self.fallbacks += 1
        self.prompt_tokens += response.usage.prompt_tokens
        self.completion_tokens += response.usage.completion_tokens
        self.total_latency_ms += response.latency_ms
        self.shadow_cost_usd = round(self.shadow_cost_usd + response.shadow_cost, 8)

    def as_dict(self) -> dict[str, int | float]:
        return {
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "retries": self.retries,
            "fallbacks": self.fallbacks,
            "json_repairs": self.json_repairs,
            "errors": self.errors,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "shadow_cost_usd": round(self.shadow_cost_usd, 8),
        }


class ResilientLLMClient:
    """Wraps one or more providers with cache, limiter, backoff, fallback, and JSON repair."""

    def __init__(
        self,
        providers: dict[str, LLMProvider],
        *,
        default_provider: str | None = None,
        model_providers: dict[str, str] | None = None,
        cache: SQLiteCache | None = None,
        rate_limiter: ModelRateLimiter | None = None,
        pricing: ShadowPriceTable | None = None,
        max_retries: int = 3,
        base_backoff_s: float = 0.25,
        max_backoff_s: float = 8.0,
        jitter_ratio: float = 0.2,
        sleeper: Callable[[float], None] = time.sleep,
        rng_seed: int = 0,
    ) -> None:
        if not providers:
            raise ValueError("At least one provider must be configured.")
        self.providers = providers
        self.default_provider = default_provider or next(iter(providers))
        self.model_providers = dict(model_providers or {})
        self.cache = cache
        self.rate_limiter = rate_limiter or ModelRateLimiter()
        self.pricing = pricing or ShadowPriceTable()
        self.max_retries = max(0, max_retries)
        self.base_backoff_s = max(0.0, base_backoff_s)
        self.max_backoff_s = max(self.base_backoff_s, max_backoff_s)
        self.jitter_ratio = max(0.0, jitter_ratio)
        self._sleep = sleeper
        self._rng = random.Random(rng_seed)
        self._lock = threading.Lock()
        self.accounting = RunAccounting()

    def _resolve_provider(self, model: str, provider_name: str | None = None) -> LLMProvider:
        name = provider_name or self.model_providers.get(model, self.default_provider)
        if name not in self.providers:
            raise LLMError(f"Unknown provider '{name}' for model '{model}'.")
        return self.providers[name]

    def _backoff_delay(self, attempt: int, retry_after_s: float | None = None) -> float:
        if retry_after_s is not None:
            return min(retry_after_s, self.max_backoff_s)
        raw = min(self.max_backoff_s, self.base_backoff_s * (2**attempt))
        jitter = raw * self.jitter_ratio * self._rng.uniform(-1.0, 1.0)
        return max(0.0, raw + jitter)

    def complete(
        self,
        request: LLMRequest,
        *,
        provider_name: str | None = None,
        fallback_models: list[str] | None = None,
        use_cache: bool = True,
    ) -> LLMResponse:
        candidates = [request.model] + list(fallback_models or [])
        last_error: Exception | None = None

        for idx, model in enumerate(candidates):
            cand_request = request.model_copy(update={"model": model})
            is_fallback = idx > 0
            try:
                response = self._complete_single(
                    cand_request,
                    provider_name=provider_name if idx == 0 else None,
                    use_cache=use_cache,
                )
            except Exception as exc:
                last_error = exc
                if not isinstance(exc, LLMError):
                    raise
                if not is_fallback and idx < len(candidates) - 1:
                    continue
                if idx < len(candidates) - 1:
                    continue
                with self._lock:
                    self.accounting.errors += 1
                raise

            if is_fallback:
                response = response.model_copy(
                    update={"fallback_used": True, "raw_model": request.model}
                )
            with self._lock:
                self.accounting.record(response)
            return response

        raise LLMError(f"All candidate models failed: {last_error}")

    def _complete_single(
        self,
        request: LLMRequest,
        *,
        provider_name: str | None,
        use_cache: bool,
    ) -> LLMResponse:
        provider = self._resolve_provider(request.model, provider_name)
        cache_key = build_cache_key(provider.name, request)

        if use_cache and self.cache is not None:
            cached = self.cache.get(cache_key)
            if cached is not None:
                # Always recompute: prices are config, not cached data.
                cost = self.pricing.estimate_cost(request.model, cached.usage)
                cached = cached.model_copy(update={"shadow_cost": cost})
                return cached

        retries = 0
        for attempt in range(self.max_retries + 1):
            try:
                self.rate_limiter.acquire(request.model)
                response = provider.complete(request)
                cost = self.pricing.estimate_cost(request.model, response.usage)
                enriched = response.model_copy(
                    update={
                        "shadow_cost": cost,
                        "retries": retries,
                        "simulated": provider.simulated or response.simulated,
                    }
                )
                if request.json_mode:
                    enriched = self._ensure_valid_json(
                        enriched, request, provider, use_cache=use_cache
                    )
                if use_cache and self.cache is not None:
                    self.cache.set(cache_key, enriched)
                return enriched
            except LLMError as exc:
                if not exc.retryable or attempt >= self.max_retries:
                    raise
                retries += 1
                delay = self._backoff_delay(attempt, exc.retry_after_s)
                if delay > 0:
                    self._sleep(delay)

        raise LLMError(f"Exhausted retries for model '{request.model}'.")

    def _ensure_valid_json(
        self,
        response: LLMResponse,
        request: LLMRequest,
        provider: LLMProvider,
        *,
        use_cache: bool,
    ) -> LLMResponse:
        try:
            parsed = extract_json_object(response.content)
            normalized = json.dumps(parsed, ensure_ascii=False)
            if normalized != response.content.strip():
                with self._lock:
                    self.accounting.json_repairs += 1
            return response.model_copy(update={"content": normalized})
        except ValueError:
            pass

        # Retry once with an explicit JSON repair prompt
        repair_messages = list(request.messages) + [
            {"role": "assistant", "content": response.content},
            {
                "role": "user",
                "content": (
                    "Your previous message was not valid JSON. "
                    "Reply with ONLY a single valid JSON object and no extra text."
                ),
            },
        ]
        repair_request = request.model_copy(update={"messages": repair_messages})
        repaired_key = build_cache_key(provider.name, repair_request)
        if use_cache and self.cache is not None:
            cached_repair = self.cache.get(repaired_key)
            if cached_repair is not None:
                with self._lock:
                    self.accounting.json_repairs += 1
                return cached_repair.model_copy(update={"retries": response.retries + 1})

        self.rate_limiter.acquire(request.model)
        repaired = provider.complete(repair_request)
        cost = self.pricing.estimate_cost(repaired.model, repaired.usage)
        try:
            parsed = extract_json_object(repaired.content)
            content = json.dumps(parsed, ensure_ascii=False)
        except ValueError:
            content = repaired.content

        with self._lock:
            self.accounting.json_repairs += 1

        combined = repaired.model_copy(
            update={
                "content": content,
                "shadow_cost": round(response.shadow_cost + cost, 8),
                "retries": response.retries + 1,
                "simulated": provider.simulated or repaired.simulated,
            }
        )
        if use_cache and self.cache is not None:
            self.cache.set(repaired_key, combined)
        return combined
