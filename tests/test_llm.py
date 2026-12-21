"""Tests for LLMOps layer: cache, pricing, rate limiter, backoff, fallback, providers."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from agentpitwall.llm.base import LLMError, LLMRequest, LLMResponse, RateLimitError, TokenUsage
from agentpitwall.llm.cache import SQLiteCache, build_cache_key
from agentpitwall.llm.openai_compat import OpenAICompatProvider
from agentpitwall.llm.openrouter import (
    OpenRouterProvider,
    build_gemini_provider,
    build_groq_provider,
)
from agentpitwall.llm.pricing import ShadowPriceTable
from agentpitwall.llm.resilient import (
    ModelRateLimiter,
    ResilientLLMClient,
    extract_json_object,
)
from agentpitwall.llm.simulated import SimulatedProvider


class _FlakyProvider:
    name = "flaky"
    simulated = True

    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item.model_copy(update={"model": request.model})


def test_shadow_price_table_and_overrides(tmp_path: Path) -> None:
    table = ShadowPriceTable()
    usage = TokenUsage(prompt_tokens=1000, completion_tokens=500)
    cost_small = table.estimate_cost("sim-small", usage)
    cost_large = table.estimate_cost("sim-large", usage)
    assert cost_large > cost_small > 0
    # Strips :free and falls back to heuristics
    assert table.get("meta-llama/llama-3.3-70b-instruct").input_per_1m > 0
    assert table.get("vendor/custom-7b-model").input_per_1m == 0.10
    assert table.get("vendor/custom-70b-model").input_per_1m == 0.40
    assert table.get("vendor/custom-405b-model").input_per_1m == 2.00
    assert table.get("completely-unknown-model").reference_tier == "default fallback tier"
    assert "sim-small" in table.as_dict()

    override_yaml = tmp_path / "prices.yaml"
    override_yaml.write_text(
        "my-model:\n  input_per_1m: 1.0\n  output_per_1m: 2.0\n", encoding="utf-8"
    )
    custom = ShadowPriceTable.from_yaml(override_yaml)
    assert (
        custom.estimate_cost(
            "my-model", TokenUsage(prompt_tokens=1_000_000, completion_tokens=500_000)
        )
        == 2.0
    )


def test_sqlite_cache_hit_miss_and_key_determinism(tmp_path: Path) -> None:
    cache = SQLiteCache(tmp_path / "cache.sqlite")
    req = LLMRequest(model="sim-small", messages=[{"role": "user", "content": "hi"}])
    key = build_cache_key("simulated", req)
    assert key == build_cache_key("simulated", req)
    assert cache.get(key) is None
    assert cache.stats.misses == 1

    resp = LLMResponse(
        provider="simulated",
        model="sim-small",
        content='{"final":"ok"}',
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
        simulated=True,
    )
    cache.set(key, resp)
    assert cache.count() == 1
    hit = cache.get(key)
    assert hit is not None and hit.cache_hit is True
    assert cache.stats.hits == 1
    assert cache.stats.hit_rate == 0.5
    cache.clear()
    assert cache.count() == 0
    cache.close()


def test_rate_limiter_enforces_rpm_and_rpd() -> None:
    now = [0.0]

    def clock() -> float:
        return now[0]

    def sleeper(sec: float) -> None:
        now[0] += sec

    limiter = ModelRateLimiter(default_rpm=2, default_rpd=3, clock=clock, sleeper=sleeper)
    limiter.acquire("m1", max_wait_s=5.0)
    limiter.acquire("m1", max_wait_s=5.0)
    # 3rd call hits RPM window; max_wait_s too short -> raises RateLimitError
    with pytest.raises(RateLimitError, match="RPM"):
        limiter.acquire("m1", max_wait_s=1.0)
    # Advance clock past 60s -> 3rd call succeeds, 4th hits RPD budget
    now[0] = 61.0
    limiter.acquire("m1", max_wait_s=1.0)
    with pytest.raises(RateLimitError, match="RPD"):
        limiter.acquire("m1", max_wait_s=1.0)


def test_extract_json_and_resilient_retries_fallback_repair(tmp_path: Path) -> None:
    assert extract_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json_object('Here you go: {"b": 2} thanks!') == {"b": 2}
    with pytest.raises(ValueError):
        extract_json_object("no json at all")

    sleeps: list[float] = []
    flaky = _FlakyProvider(
        [
            RateLimitError("429", retry_after_s=0.1),
            LLMResponse(
                provider="flaky",
                model="m1",
                content="not valid json",
                usage=TokenUsage(prompt_tokens=20, completion_tokens=5),
                simulated=True,
            ),
            LLMResponse(
                provider="flaky",
                model="m1",
                content='{"final":"repaired"}',
                usage=TokenUsage(prompt_tokens=25, completion_tokens=8),
                simulated=True,
            ),
        ]
    )
    cache = SQLiteCache(tmp_path / "c.sqlite")
    client = ResilientLLMClient(
        {"flaky": flaky},
        cache=cache,
        max_retries=2,
        sleeper=sleeps.append,
    )
    req = LLMRequest(model="m1", messages=[{"role": "user", "content": "hi"}], json_mode=True)
    resp = client.complete(req)
    assert json.loads(resp.content) == {"final": "repaired"}
    assert resp.retries == 2
    assert sleeps == [0.1]
    assert client.accounting.json_repairs == 1

    # Second identical call hits SQLite cache
    cached = client.complete(req)
    assert cached.cache_hit is True
    assert client.accounting.cache_hits == 1

    # Fallback chain when primary errors
    primary = _FlakyProvider([LLMError("boom", status_code=500, retryable=False)])
    backup = _FlakyProvider(
        [
            LLMResponse(
                provider="backup",
                model="m2",
                content='{"final":"from-backup"}',
                usage=TokenUsage(prompt_tokens=10, completion_tokens=4),
                simulated=True,
            )
        ]
    )
    fb_client = ResilientLLMClient(
        {"primary": primary, "backup": backup},
        model_providers={"m1": "primary", "m2": "backup"},
        max_retries=0,
    )
    fb_resp = fb_client.complete(
        LLMRequest(model="m1", messages=[{"role": "user", "content": "fallback"}], json_mode=True),
        fallback_models=["m2"],
        use_cache=False,
    )
    assert fb_resp.fallback_used is True
    assert fb_resp.model == "m2"
    assert fb_resp.raw_model == "m1"
    cache.close()


def test_openai_compat_provider_with_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content)
            if body["model"] == "rate-limited":
                return httpx.Response(429, headers={"Retry-After": "2"}, text="slow down")
            if body["model"] == "server-err":
                return httpx.Response(503, text="unavailable")
            if body["model"] == "bad-req":
                return httpx.Response(400, text="invalid param")
            if body["model"] == "malformed":
                return httpx.Response(200, json={"unexpected": True})
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"final":"hello"}'}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6},
                },
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenRouterProvider(api_key="sk-test-fake-0000000000000", client=http_client)
    resp = provider.complete(
        LLMRequest(
            model="meta-llama/llama-3.2-3b-instruct:free",
            messages=[{"role": "user", "content": "hi"}],
            json_mode=True,
            seed=7,
        )
    )
    assert resp.simulated is False
    assert resp.usage.total_tokens == 18
    assert resp.provider == "openrouter"

    with pytest.raises(RateLimitError) as exc_info:
        provider.complete(
            LLMRequest(model="rate-limited", messages=[{"role": "user", "content": "hi"}])
        )
    assert exc_info.value.retry_after_s == 2.0

    with pytest.raises(LLMError) as err_503:
        provider.complete(
            LLMRequest(model="server-err", messages=[{"role": "user", "content": "hi"}])
        )
    assert err_503.value.retryable is True

    with pytest.raises(LLMError) as err_400:
        provider.complete(LLMRequest(model="bad-req", messages=[{"role": "user", "content": "hi"}]))
    assert err_400.value.retryable is False

    with pytest.raises(LLMError, match="Malformed"):
        provider.complete(
            LLMRequest(model="malformed", messages=[{"role": "user", "content": "hi"}])
        )

    assert build_groq_provider(api_key="fake").name == "groq"
    assert build_gemini_provider(api_key="fake").name == "gemini"
    missing_key_provider = OpenAICompatProvider(
        name="test", base_url="https://example.invalid", api_key_env="UNSET_KEY_XYZ"
    )
    with pytest.raises(LLMError, match="Missing API key"):
        missing_key_provider.complete(
            LLMRequest(model="m", messages=[{"role": "user", "content": "x"}])
        )
    http_client.close()


def test_simulated_provider_tags_simulated_true() -> None:
    sim = SimulatedProvider(enable_faults=False)
    req = LLMRequest(
        model="sim-large",
        messages=[
            {"role": "system", "content": "ALLOWED_TOOLS: [get_order, search_docs]"},
            {"role": "user", "content": "TASK: What is the status of order 1042?"},
        ],
        json_mode=True,
    )
    resp = sim.complete(req)
    assert resp.simulated is True
    assert json.loads(resp.content)["tool"] == "get_order"
