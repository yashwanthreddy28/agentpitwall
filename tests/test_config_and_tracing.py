"""Tests for configuration loading and secret-redacting JSONL tracing."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentpitwall.config import (
    default_api_key_env,
    default_config,
    load_config,
    write_default_config,
)
from agentpitwall.tracing import (
    REDACTED,
    TraceEvent,
    TraceWriter,
    group_traces_by_run_task,
    read_traces,
    redact_text,
    redact_value,
)


def test_default_config_and_yaml_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = tmp_path / "agentpitwall.yaml"
    write_default_config(cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.project_name == "agentpitwall"
    assert any(m.provider == "simulated" for m in loaded.models)
    assert "openrouter" in loaded.providers
    assert default_api_key_env("groq") == "GROQ_API_KEY"
    assert default_api_key_env("custom") == "CUSTOM_API_KEY"

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-testvalue1234567890")
    assert loaded.resolve_api_key("simulated") is None
    assert loaded.resolve_api_key("openrouter") == "sk-or-v1-testvalue1234567890"


def test_load_config_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML mapping"):
        load_config(bad)
    assert default_config().models


def test_secret_redaction_and_jsonl_roundtrip(tmp_path: Path) -> None:
    secret_or = "sk-or-v1-abcdef1234567890abcdef"
    secret_groq = "gsk_1234567890abcdef123456"
    secret_gemini = "AIzaSyDummyKeyValue1234567890ABC"
    raw = f"Header Bearer mysecrettoken999999 key={secret_or} {secret_groq} {secret_gemini}"
    cleaned = redact_text(raw)
    assert secret_or not in cleaned
    assert secret_groq not in cleaned
    assert secret_gemini not in cleaned
    assert "mysecrettoken999999" not in cleaned
    assert REDACTED in cleaned

    nested = redact_value(
        {
            "authorization": "Bearer secret-jwt-value-123",
            "api_key": "plainsecretvalue",
            "safe": ["ok", {"nested_note": f"token is {secret_or}"}],
            "count": 3,
        }
    )
    assert nested["authorization"] == REDACTED
    assert nested["api_key"] == REDACTED
    assert secret_or not in nested["safe"][1]["nested_note"]
    assert nested["count"] == 3

    trace_file = tmp_path / "trace.jsonl"
    ev1 = TraceEvent(
        run_id="r1",
        task_id="t1",
        model="sim-small",
        step=2,
        event_type="final",
        payload={"final": f"done {secret_or}"},
        simulated=True,
    )
    ev0 = TraceEvent(
        run_id="r1",
        task_id="t1",
        model="sim-small",
        step=1,
        event_type="model_call",
        payload={"api_key": "must-redact"},
        tokens=120,
        latency_ms=45.0,
        shadow_cost=0.001,
        simulated=True,
    )
    with TraceWriter(trace_file, append=False) as writer:
        writer.write_many([ev1, ev0])

    raw_text = trace_file.read_text(encoding="utf-8")
    assert secret_or not in raw_text
    assert "must-redact" not in raw_text

    events = read_traces(trace_file)
    assert len(events) == 2
    grouped = group_traces_by_run_task(events)
    assert [e.step for e in grouped[("r1", "t1", "sim-small")]] == [1, 2]

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSONL"):
        read_traces(bad_jsonl)
