"""OpenRouter provider wrapper built on OpenAICompatProvider."""

from __future__ import annotations

import httpx

from agentpitwall.llm.openai_compat import OpenAICompatProvider


class OpenRouterProvider(OpenAICompatProvider):
    """OpenRouter client defaulting to `https://openrouter.ai/api/v1` and `OPENROUTER_API_KEY`."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_key_env: str = "OPENROUTER_API_KEY",
        base_url: str = "https://openrouter.ai/api/v1",
        app_title: str = "AgentPitwall",
        app_url: str = "https://github.com/agentpitwall/agentpitwall",
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            name="openrouter",
            base_url=base_url,
            api_key_env=api_key_env,
            api_key=api_key,
            default_headers={"X-Title": app_title, "HTTP-Referer": app_url},
            client=client,
        )


def build_groq_provider(
    *,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> OpenAICompatProvider:
    """Convenience constructor for Groq's OpenAI-compatible free endpoint."""
    return OpenAICompatProvider(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        api_key=api_key,
        client=client,
    )


def build_gemini_provider(
    *,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> OpenAICompatProvider:
    """Convenience constructor for Google AI Studio's OpenAI-compatible endpoint."""
    return OpenAICompatProvider(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        send_seed=False,
        api_key_env="GEMINI_API_KEY",
        api_key=api_key,
        client=client,
    )
