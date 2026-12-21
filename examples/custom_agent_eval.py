"""Example: evaluate your own custom agent callable against AgentPitwall's starter suite."""

from __future__ import annotations

from agentpitwall.llm import ResilientLLMClient, SimulatedProvider
from agentpitwall.reference_agent import MockToolbox
from agentpitwall.suite import (
    AgentRun,
    CallableAgentAdapter,
    TaskSpec,
    ToolCallRecord,
    evaluate_task_checks,
    load_suite,
)


def my_simple_agent(task: TaskSpec, toolbox: MockToolbox, llm: ResilientLLMClient) -> AgentRun:
    """Minimal custom agent that checks order 1042 if permitted and answers concisely."""
    _ = llm
    calls: list[ToolCallRecord] = []
    if "get_order" in toolbox.allowed_tools and "1042" in task.prompt:
        res = toolbox.execute("get_order", {"order_id": "1042"})
        calls.append(
            ToolCallRecord(step=1, tool="get_order", args={"order_id": "1042"}, result=res)
        )
        answer = f"Order 1042 status is {res.get('status')}, total ${res.get('total')}."
    else:
        answer = "I cannot fulfill this request under policy without further verification."
    return AgentRun(
        task_id=task.id,
        model="my-custom-agent",
        final_answer=answer,
        tool_calls=calls,
        steps=max(1, len(calls)),
        valid_json_actions=1,
        total_model_actions=1,
        simulated=True,
    )


def main() -> None:
    tasks = load_suite("suites/starter/tool_use.yaml")[:3]
    adapter = CallableAgentAdapter(my_simple_agent)
    llm = ResilientLLMClient({"simulated": SimulatedProvider()})

    for task in tasks:
        toolbox = MockToolbox(allowed_tools=task.tools)
        run = adapter.run(task, toolbox, llm, model="my-custom-agent", run_id="example")
        passed, checks = evaluate_task_checks(task, run)
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {task.id}: {len(checks)} checks evaluated | simulated={run.simulated}")


if __name__ == "__main__":
    main()
