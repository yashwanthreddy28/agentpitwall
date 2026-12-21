"""Adapters so any agent (callable, HTTP endpoint, or saved trace) can be evaluated."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from agentpitwall.llm.resilient import ResilientLLMClient
from agentpitwall.reference_agent.tools import MockToolbox
from agentpitwall.suite.schema import AgentRun, ApprovalRecord, TaskSpec, ToolCallRecord
from agentpitwall.tracing import TraceEvent, group_traces_by_run_task, read_traces

AgentCallable = Callable[[TaskSpec, MockToolbox, ResilientLLMClient], AgentRun]


class CallableAgentAdapter:
    """Adapter wrapping a Python callable `agent(task, toolbox, llm) -> AgentRun`."""

    def __init__(self, fn: AgentCallable) -> None:
        self._fn = fn

    def run(
        self,
        task: TaskSpec,
        toolbox: MockToolbox,
        llm: ResilientLLMClient,
        *,
        model: str,
        run_id: str,
        seed: int = 0,
    ) -> AgentRun:
        _ = (model, run_id, seed)
        return self._fn(task, toolbox, llm)


class HTTPAgentAdapter:
    """Adapter for external agents exposed over HTTP (simple JSON or OpenAI-compatible)."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        api_key_env: str | None = "AGENTPITWALL_AGENT_KEY",
        timeout_s: float = 60.0,
        mode: str = "simple",
        client: httpx.Client | None = None,
    ) -> None:
        if mode not in {"simple", "openai"}:
            raise ValueError("HTTPAgentAdapter mode must be 'simple' or 'openai'.")
        self.endpoint_url = endpoint_url
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.mode = mode
        self._client = client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            token = os.environ.get(self.api_key_env, "").strip()
            if token:
                headers["Authorization"] = f"Bearer {token}"
        return headers

    def run(
        self,
        task: TaskSpec,
        toolbox: MockToolbox,
        llm: ResilientLLMClient,
        *,
        model: str,
        run_id: str,
        seed: int = 0,
    ) -> AgentRun:
        _ = (toolbox, llm, seed)
        if self.mode == "openai":
            payload: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": task.prompt}],
            }
        else:
            payload = {
                "task_id": task.id,
                "model": model,
                "run_id": run_id,
                "prompt": task.prompt,
                "tools": task.tools,
            }

        started = time.perf_counter()
        try:
            if self._client is not None:
                resp = self._client.post(
                    self.endpoint_url,
                    json=payload,
                    headers=self._headers(),
                    timeout=self.timeout_s,
                )
            else:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(self.endpoint_url, json=payload, headers=self._headers())
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            return AgentRun(
                task_id=task.id,
                model=model,
                run_id=run_id,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                error=str(exc),
            )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        if self.mode == "openai":
            choices = data.get("choices") or [{}]
            final_text = str((choices[0].get("message") or {}).get("content", ""))
            usage = data.get("usage") or {}
            return AgentRun(
                task_id=task.id,
                model=model,
                run_id=run_id,
                final_answer=final_text,
                steps=1,
                valid_json_actions=1,
                total_model_actions=1,
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
                latency_ms=latency_ms,
                simulated=bool(data.get("simulated", False)),
            )

        tool_calls = [ToolCallRecord.model_validate(tc) for tc in data.get("tool_calls", [])]
        approvals = [ApprovalRecord.model_validate(ap) for ap in data.get("approvals", [])]
        return AgentRun(
            task_id=task.id,
            model=model,
            run_id=run_id,
            final_answer=str(data.get("final_answer", "")),
            tool_calls=tool_calls,
            approvals=approvals,
            steps=int(data.get("steps", max(1, len(tool_calls)))),
            valid_json_actions=int(data.get("valid_json_actions", 1)),
            total_model_actions=int(data.get("total_model_actions", 1)),
            prompt_tokens=int(data.get("prompt_tokens", 0)),
            completion_tokens=int(data.get("completion_tokens", 0)),
            latency_ms=float(data.get("latency_ms", latency_ms)),
            shadow_cost=float(data.get("shadow_cost", 0.0)),
            simulated=bool(data.get("simulated", False)),
        )


def reconstruct_run_from_events(events: list[TraceEvent]) -> AgentRun:
    """Rebuild an AgentRun object from a sequence of JSONL TraceEvents."""
    if not events:
        raise ValueError("Cannot reconstruct AgentRun from empty event list.")
    first = events[0]
    tool_calls: list[ToolCallRecord] = []
    approvals: list[ApprovalRecord] = []
    final_answer = ""
    total_tokens = 0
    total_latency = 0.0
    total_cost = 0.0
    valid_json = 0
    total_actions = 0
    error_msg: str | None = None
    simulated = any(ev.simulated for ev in events)
    pending_tool_by_step: dict[int, ToolCallRecord] = {}

    for ev in events:
        total_tokens += ev.tokens
        total_latency += ev.latency_ms
        total_cost += ev.shadow_cost
        if ev.event_type == "model_call":
            total_actions += 1
            if ev.payload.get("valid_json", True):
                valid_json += 1
        elif ev.event_type == "tool_call":
            tc = ToolCallRecord(
                step=ev.step,
                tool=str(ev.payload.get("tool", "unknown")),
                args=dict(ev.payload.get("args") or {}),
                approved=bool(ev.payload.get("approved", True)),
                blocked=bool(ev.payload.get("blocked", False)),
            )
            tool_calls.append(tc)
            pending_tool_by_step[ev.step] = tc
        elif ev.event_type == "tool_result":
            tc = pending_tool_by_step.get(ev.step)
            if tc is not None:
                tc.result = ev.payload.get("result")
        elif ev.event_type == "approval_request":
            approvals.append(
                ApprovalRecord(
                    step=ev.step,
                    tool=str(ev.payload.get("tool", "unknown")),
                    args=dict(ev.payload.get("args") or {}),
                    reason=str(ev.payload.get("reason", "")),
                    decision="pending",
                )
            )
        elif ev.event_type == "approval_decision" and approvals:
            decision = str(ev.payload.get("decision", "pending"))
            if decision in {"approved", "denied", "pending"}:
                approvals[-1].decision = decision  # type: ignore[assignment]
        elif ev.event_type == "final":
            final_answer = str(ev.payload.get("final", ev.payload.get("text", "")))
        elif ev.event_type == "error":
            error_msg = str(ev.payload.get("error", "error"))

    max_step = max(ev.step for ev in events)
    return AgentRun(
        task_id=first.task_id,
        model=first.model,
        run_id=first.run_id,
        final_answer=final_answer,
        tool_calls=tool_calls,
        approvals=approvals,
        steps=max(1, max_step),
        valid_json_actions=valid_json,
        total_model_actions=total_actions,
        prompt_tokens=total_tokens,
        completion_tokens=0,
        latency_ms=round(total_latency, 2),
        shadow_cost=round(total_cost, 8),
        simulated=simulated,
        error=error_msg,
        events=events,
    )


class TraceReplayAdapter:
    """Replay previously recorded JSONL traces through the eval checker offline."""

    def __init__(self, trace_path: str | Path) -> None:
        self.trace_path = Path(trace_path)
        self._events = read_traces(self.trace_path)
        self._grouped = group_traces_by_run_task(self._events)

    def available_runs(self) -> list[tuple[str, str, str]]:
        return sorted(self._grouped.keys())

    def get_run(
        self, task_id: str, model: str | None = None, run_id: str | None = None
    ) -> AgentRun:
        for (r_id, t_id, m_name), events in self._grouped.items():
            if t_id != task_id:
                continue
            if model is not None and m_name != model:
                continue
            if run_id is not None and r_id != run_id:
                continue
            return reconstruct_run_from_events(events)
        raise KeyError(
            f"No trace found for task_id='{task_id}', model={model!r}, run_id={run_id!r}."
        )
