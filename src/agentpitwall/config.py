"""Configuration models and environment-aware loading for AgentPitwall."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ModelSpec(BaseModel):
    """Specification for a single candidate LLM model."""

    name: str
    provider: str = "openrouter"
    rpm: int = Field(default=20, ge=1)
    rpd: int = Field(default=200, ge=1)
    timeout_s: float = Field(default=60.0, gt=0)
    max_tokens: int = Field(default=512, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    shadow_input_per_1m: float | None = Field(default=None, ge=0.0)
    shadow_output_per_1m: float | None = Field(default=None, ge=0.0)
    fallbacks: list[str] = Field(default_factory=list)
    enabled: bool = True


class ProviderConfig(BaseModel):
    """Endpoint configuration for an OpenAI-compatible provider."""

    name: str
    base_url: str
    api_key_env: str
    default_headers: dict[str, str] = Field(default_factory=dict)
    send_seed: bool = True


class GateConfig(BaseModel):
    """Thresholds for CI regression gating."""

    max_pass_rate_drop: float = Field(default=0.05, ge=0.0, le=1.0)
    max_cost_increase_ratio: float = Field(default=0.25, ge=0.0)
    ci_aware: bool = True


class PitwallConfig(BaseModel):
    """Top-level project configuration."""

    project_name: str = "agentpitwall"
    cache_path: Path = Path(".agentpitwall/cache.sqlite")
    results_db: Path = Path("results.duckdb")
    traces_dir: Path = Path(".agentpitwall/traces")
    suites_dir: Path = Path("suites/starter")
    shadow_prices: dict[str, dict[str, float]] = Field(default_factory=dict)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    models: list[ModelSpec] = Field(default_factory=list)
    gate: GateConfig = Field(default_factory=GateConfig)

    def resolve_api_key(self, provider_name: str) -> str | None:
        """Read an API key from the environment without caching or logging it."""
        if provider_name == "simulated":
            return None
        provider = self.providers.get(provider_name)
        env_var = provider.api_key_env if provider else default_api_key_env(provider_name)
        value = os.environ.get(env_var)
        return value.strip() if value else None


DEFAULT_PROVIDERS: dict[str, ProviderConfig] = {
    "openrouter": ProviderConfig(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        default_headers={
            "X-Title": "AgentPitwall",
            "HTTP-Referer": "https://github.com/agentpitwall/agentpitwall",
        },
    ),
    "groq": ProviderConfig(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
    ),
    "gemini": ProviderConfig(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_env="GEMINI_API_KEY",
        send_seed=False,
    ),
}


def default_api_key_env(provider_name: str) -> str:
    """Return the conventional environment variable name for a provider."""
    mapping = {
        "openrouter": "OPENROUTER_API_KEY",
        "groq": "GROQ_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "openai": "OPENAI_API_KEY",
    }
    return mapping.get(provider_name, f"{provider_name.upper()}_API_KEY")


def default_config() -> PitwallConfig:
    """Build a sensible default configuration."""
    return PitwallConfig(
        providers=dict(DEFAULT_PROVIDERS),
        models=[
            ModelSpec(name="sim-small", provider="simulated", rpm=600, rpd=100000),
            ModelSpec(name="sim-medium", provider="simulated", rpm=600, rpd=100000),
            ModelSpec(name="sim-large", provider="simulated", rpm=600, rpd=100000),
        ],
    )


def load_config(path: str | Path | None = None) -> PitwallConfig:
    """Load configuration from YAML if provided (or if `agentpitwall.yaml` exists)."""
    cfg = default_config()
    target: Path | None = None
    if path is not None:
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Config file not found: {target}")
    elif Path("agentpitwall.yaml").exists():
        target = Path("agentpitwall.yaml")

    if target is None:
        return cfg

    raw: Any = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {target} must contain a YAML mapping.")

    merged_providers = dict(DEFAULT_PROVIDERS)
    if "providers" in raw and isinstance(raw["providers"], dict):
        for name, pdata in raw["providers"].items():
            pdata = dict(pdata)
            default = DEFAULT_PROVIDERS.get(name)
            if default is not None:
                pdata.setdefault("send_seed", default.send_seed)
            merged_providers[name] = ProviderConfig(name=name, **pdata)
    raw["providers"] = merged_providers
    return PitwallConfig.model_validate(raw)


def write_default_config(dest: str | Path = "agentpitwall.yaml") -> Path:
    """Write a documented starter configuration file."""
    path = Path(dest)
    content = """# AgentPitwall configuration
# API keys are read strictly from environment variables (never store keys here).
project_name: agentpitwall
cache_path: .agentpitwall/cache.sqlite
results_db: results.duckdb
traces_dir: .agentpitwall/traces
suites_dir: suites/starter

# Shadow prices (USD per 1M tokens) used because free-tier endpoints cost $0.
# Override any model below with your preferred comparable paid-model pricing.
shadow_prices: {}

providers:
  openrouter:
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY
  groq:
    base_url: https://api.groq.com/openai/v1
    api_key_env: GROQ_API_KEY
  gemini:
    base_url: https://generativelanguage.googleapis.com/v1beta/openai
    api_key_env: GEMINI_API_KEY
    send_seed: false

models:
  - name: sim-small
    provider: simulated
    rpm: 600
    rpd: 100000
  - name: sim-medium
    provider: simulated
    rpm: 600
    rpd: 100000
  - name: sim-large
    provider: simulated
    rpm: 600
    rpd: 100000
  # Example OpenRouter free models (uncomment after setting OPENROUTER_API_KEY):
  # - name: meta-llama/llama-3.3-70b-instruct:free
  #   provider: openrouter
  #   rpm: 15
  #   rpd: 50

gate:
  max_pass_rate_drop: 0.05
  max_cost_increase_ratio: 0.25
  ci_aware: true
"""
    path.write_text(content, encoding="utf-8")
    return path
