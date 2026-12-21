"""Tests: infrastructure-error classification, per-provider seed option, cache repricing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from agentpitwall.config import DEFAULT_PROVIDERS, load_config
from agentpitwall.llm.base import LLMRequest, LLMResponse, TokenUsage
from agentpitwall.llm.cache import SQLiteCache, build_cache_key
from agentpitwall.llm.openai_compat import OpenAICompatProvider
from agentpitwall.llm.pricing import ShadowPriceTable
from agentpitwall.llm.resilient import ResilientLLMClient
from agentpitwall.runner import is_infrastructure_error


@pytest.mark.parametrize(
    "message",
    [
        "Provider gemini returned server error HTTP 503.",
        "Rate limited by cohere (HTTP 429) for model 'command-a-03-2025'.",
        "Per-minute rate limit (10 RPM) exceeded for model 'x'.",
        "Daily request budget (200 RPD) exhausted for model 'x'.",
        "Request to cohere timed out after 60s.",
        "Network error contacting cohere: boom",
        "Missing API key for provider 'cohere'. Set environment variable COHERE_API_KEY.",
        "Provider mistral rejected request (HTTP 402): billing",
    ],
)
def test_infrastructure_errors_detected(message: str) -> None:
    assert is_infrastructure_error(message) is True


@pytest.mark.parametrize(
    "message",
    [None, "", "Malformed response payload from cohere: 'choices'"],
)
def test_non_infrastructure_errors_not_flagged(message: str | None) -> None:
    assert is_infrastructure_error(message) is False


def _provider_with_capture(captured: list[dict[str, Any]], *, send_seed: bool):
    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatProvider(
        name="capture",
        base_url="https://example.test/v1",
        api_key="test-key-not-real",
        send_seed=send_seed,
        client=client,
    )


def _request() -> LLMRequest:
    return LLMRequest(model="m", messages=[{"role": "user", "content": "hi"}], seed=7)


def test_seed_sent_by_default() -> None:
    captured: list[dict[str, Any]] = []
    _provider_with_capture(captured, send_seed=True).complete(_request())
    assert captured[0]["seed"] == 7


def test_seed_not_sent_when_disabled() -> None:
    captured: list[dict[str, Any]] = []
    _provider_with_capture(captured, send_seed=False).complete(_request())
    assert "seed" not in captured[0]


def test_gemini_default_disables_seed() -> None:
    assert DEFAULT_PROVIDERS["gemini"].send_seed is False
    assert DEFAULT_PROVIDERS["groq"].send_seed is True


def test_yaml_gemini_without_send_seed_inherits_default(tmp_path: Path) -> None:
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        "providers:\n"
        "  gemini:\n"
        "    base_url: https://generativelanguage.googleapis.com/v1beta/openai\n"
        "    api_key_env: GEMINI_API_KEY\n"
        "  cohere:\n"
        "    base_url: https://api.cohere.ai/compatibility/v1\n"
        "    api_key_env: COHERE_API_KEY\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.providers["gemini"].send_seed is False
    assert cfg.providers["cohere"].send_seed is True


class _NeverCalledProvider:
    name = "p"
    simulated = False

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        raise AssertionError("provider should not be called on a cache hit")


def test_cached_response_is_repriced_with_current_prices(tmp_path: Path) -> None:
    pricing = ShadowPriceTable()
    usage = TokenUsage(prompt_tokens=1000, completion_tokens=500)
    request = LLMRequest(model="sim-small", messages=[{"role": "user", "content": "hi"}])
    cache = SQLiteCache(tmp_path / "cache.sqlite")
    cache.set(
        build_cache_key("p", request),
        LLMResponse(
            provider="p",
            model="sim-small",
            content="{}",
            usage=usage,
            shadow_cost=999.0,  # stale price baked into the cache
        ),
    )
    provider = _NeverCalledProvider()
    client = ResilientLLMClient({"p": provider}, default_provider="p", cache=cache, pricing=pricing)

    response = client.complete(request)

    assert provider.calls == 0
    assert response.shadow_cost == pytest.approx(pricing.estimate_cost("sim-small", usage))
    assert response.shadow_cost != 999.0
