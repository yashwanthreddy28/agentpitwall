"""Structured JSONL tracing with automatic secret redaction."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

EventType = Literal[
    "model_call",
    "tool_call",
    "tool_result",
    "approval_request",
    "approval_decision",
    "final",
    "error",
]

REDACTED = "[REDACTED]"

_SECRET_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(sk-or-v1-[A-Za-z0-9_\-]{12,})\b"),
    re.compile(r"\b(sk-[A-Za-z0-9_\-]{16,})\b"),
    re.compile(r"\b(gsk_[A-Za-z0-9_\-]{16,})\b"),
    re.compile(r"\b(AIza[0-9A-Za-z_\-]{20,})\b"),
    re.compile(r"\b(ghp_[A-Za-z0-9]{20,})\b"),
    re.compile(r"\b(hf_[A-Za-z0-9]{16,})\b"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9\-._~+/=]{12,}"),
    re.compile(
        r"(?i)((?:api[_-]?key|secret|password|access[_-]?token|authorization)"
        r"[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9\-._~+/=]{8,}"
    ),
]

_SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "x-api-key",
    "secret",
    "password",
    "access_token",
    "openrouter_api_key",
    "groq_api_key",
    "gemini_api_key",
}


def redact_text(text: str) -> str:
    """Redact common API key and credential patterns from a string."""
    result = text
    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 1 and pattern.pattern.startswith("(?i)"):
            result = pattern.sub(rf"\1{REDACTED}", result)
        else:
            result = pattern.sub(REDACTED, result)
    return result


def redact_value(value: Any) -> Any:
    """Recursively redact secrets inside JSON-like structures."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if key_str.lower() in _SENSITIVE_KEYS and isinstance(v, str) and v:
                cleaned[key_str] = REDACTED
            else:
                cleaned[key_str] = redact_value(v)
        return cleaned
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return [redact_value(item) for item in value]
    return value


class TraceEvent(BaseModel):
    """One structured event in an agent execution trace."""

    run_id: str
    task_id: str
    model: str
    step: int = Field(ge=0)
    event_type: EventType
    payload: dict[str, Any] = Field(default_factory=dict)
    tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    shadow_cost: float = Field(default=0.0, ge=0.0)
    simulated: bool = False
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def redacted(self) -> TraceEvent:
        """Return a copy with secrets redacted in `payload`."""
        return self.model_copy(update={"payload": redact_value(self.payload)})


class TraceWriter:
    """Append-only JSONL writer that always redacts secrets before writing."""

    def __init__(self, path: str | Path, append: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        self._handle = self.path.open(mode, encoding="utf-8")

    def write(self, event: TraceEvent) -> None:
        safe = event.redacted()
        self._handle.write(safe.model_dump_json() + "\n")
        self._handle.flush()

    def write_many(self, events: Iterable[TraceEvent]) -> None:
        for event in events:
            self.write(event)

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> TraceWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def read_traces(path: str | Path) -> list[TraceEvent]:
    """Read and validate all trace events from a JSONL file."""
    return list(iter_traces(path))


def iter_traces(path: str | Path) -> Iterator[TraceEvent]:
    """Stream trace events from a JSONL file."""
    target = Path(path)
    with target.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {target}:{line_no}: {exc}") from exc
            yield TraceEvent.model_validate(data).redacted()


def group_traces_by_run_task(events: Iterable[TraceEvent]) -> dict[tuple[str, str, str], list[TraceEvent]]:
    """Group events by `(run_id, task_id, model)` preserving step order."""
    grouped: dict[tuple[str, str, str], list[TraceEvent]] = {}
    for event in events:
        key = (event.run_id, event.task_id, event.model)
        grouped.setdefault(key, []).append(event)
    for key in grouped:
        grouped[key].sort(key=lambda e: (e.step, e.timestamp))
    return grouped
