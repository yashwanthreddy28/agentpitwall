"""Base interfaces, request/response models, and error hierarchy for LLM providers."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class TokenUsage(BaseModel):
    """Token counts for a single LLM request."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMRequest(BaseModel):
    """Provider-agnostic chat completion request."""

    model: str
    messages: list[dict[str, str]]
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1)
    json_mode: bool = False
    seed: int | None = None
    timeout_s: float = Field(default=60.0, gt=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    """Normalized chat completion response with accounting metadata."""

    provider: str
    model: str
    content: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(default=0.0, ge=0.0)
    shadow_cost: float = Field(default=0.0, ge=0.0)
    cache_hit: bool = False
    retries: int = Field(default=0, ge=0)
    simulated: bool = False
    fallback_used: bool = False
    raw_model: str | None = None


class LLMError(RuntimeError):
    """Base error raised by LLM providers."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after_s = retry_after_s


class RateLimitError(LLMError):
    """Raised when a provider returns HTTP 429 or local budget is exhausted."""

    def __init__(self, message: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(
            message,
            status_code=429,
            retryable=True,
            retry_after_s=retry_after_s,
        )


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol implemented by all chat completion providers."""

    name: str
    simulated: bool

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Execute a chat completion request synchronously."""
        ...
