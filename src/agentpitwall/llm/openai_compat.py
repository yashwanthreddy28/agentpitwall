"""OpenAI-compatible chat completions provider built on httpx."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from agentpitwall.llm.base import LLMError, LLMRequest, LLMResponse, RateLimitError, TokenUsage


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    stripped = header_value.strip()
    try:
        return max(0.0, float(stripped))
    except ValueError:
        return None


class OpenAICompatProvider:
    """Generic synchronous client for OpenAI-compatible `/chat/completions` APIs."""

    simulated: bool = False

    def __init__(
        self,
        *,
        name: str = "openai_compat",
        base_url: str,
        api_key_env: str | None = None,
        api_key: str | None = None,
        default_headers: dict[str, str] | None = None,
        send_seed: bool = True,
        client: httpx.Client | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self._explicit_api_key = api_key
        self.default_headers = dict(default_headers or {})
        self.send_seed = send_seed
        self._client = client

    def _get_api_key(self) -> str:
        if self._explicit_api_key:
            return self._explicit_api_key
        if self.api_key_env:
            value = os.environ.get(self.api_key_env, "").strip()
            if value:
                return value
        env_hint = self.api_key_env or "API_KEY"
        raise LLMError(
            f"Missing API key for provider '{self.name}'. Set environment variable {env_hint}.",
            retryable=False,
        )

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._get_api_key()}",
            "Content-Type": "application/json",
        }
        headers.update(self.default_headers)
        return headers

    def complete(self, request: LLMRequest) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        body: dict[str, Any] = {
            "model": request.model,
            "messages": request.messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.json_mode:
            body["response_format"] = {"type": "json_object"}
        # Some endpoints (e.g. Gemini's OpenAI-compatible API) reject `seed` (HTTP 400).
        # Controlled per provider via `send_seed` in the config.
        if request.seed is not None and self.send_seed:
            body["seed"] = request.seed

        started = time.perf_counter()
        try:
            if self._client is not None:
                resp = self._client.post(
                    url,
                    headers=self._headers(),
                    json=body,
                    timeout=request.timeout_s,
                )
            else:
                with httpx.Client(timeout=request.timeout_s) as client:
                    resp = client.post(url, headers=self._headers(), json=body)
        except httpx.TimeoutException as exc:
            raise LLMError(
                f"Request to {self.name} timed out after {request.timeout_s}s.",
                retryable=True,
            ) from exc
        except httpx.RequestError as exc:
            raise LLMError(
                f"Network error contacting {self.name}: {exc}",
                retryable=True,
            ) from exc

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        if resp.status_code == 429:
            retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
            raise RateLimitError(
                f"Rate limited by {self.name} (HTTP 429) for model '{request.model}'.",
                retry_after_s=retry_after,
            )
        if resp.status_code >= 500:
            raise LLMError(
                f"Provider {self.name} returned server error HTTP {resp.status_code}.",
                status_code=resp.status_code,
                retryable=True,
            )
        if resp.status_code >= 400:
            detail = resp.text[:300]
            raise LLMError(
                f"Provider {self.name} rejected request (HTTP {resp.status_code}): {detail}",
                status_code=resp.status_code,
                retryable=False,
            )

        try:
            payload = resp.json()
            choice = payload["choices"][0]
            content = choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(
                f"Malformed response payload from {self.name}: {exc}",
                status_code=resp.status_code,
                retryable=False,
            ) from exc

        usage_raw = payload.get("usage") or {}
        usage = TokenUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
            completion_tokens=int(usage_raw.get("completion_tokens") or 0),
        )
        return LLMResponse(
            provider=self.name,
            model=request.model,
            content=content if isinstance(content, str) else str(content),
            usage=usage,
            latency_ms=latency_ms,
            simulated=False,
        )
