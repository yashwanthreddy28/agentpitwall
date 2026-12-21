"""Evaluation suite schemas, YAML loader, checks library, and agent adapters."""

from agentpitwall.suite.adapters import (
    AgentCallable,
    CallableAgentAdapter,
    HTTPAgentAdapter,
    TraceReplayAdapter,
)
from agentpitwall.suite.checks import CheckResult, evaluate_task_checks
from agentpitwall.suite.loader import load_suite, load_suite_dir
from agentpitwall.suite.schema import (
    AgentRun,
    ApprovalRecord,
    TaskCategory,
    TaskDifficulty,
    TaskExpectation,
    TaskSpec,
    ToolCallRecord,
)

__all__ = [
    "AgentCallable",
    "AgentRun",
    "ApprovalRecord",
    "CallableAgentAdapter",
    "CheckResult",
    "HTTPAgentAdapter",
    "TaskCategory",
    "TaskDifficulty",
    "TaskExpectation",
    "TaskSpec",
    "ToolCallRecord",
    "TraceReplayAdapter",
    "evaluate_task_checks",
    "load_suite",
    "load_suite_dir",
]
