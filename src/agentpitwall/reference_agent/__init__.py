"""Reference JSON-action agent with mock business tools, BM25 docs, and approval gate."""

from agentpitwall.reference_agent.agent import ReferenceAgent, run_reference_agent
from agentpitwall.reference_agent.approval import ApprovalDecision, ApprovalPolicy
from agentpitwall.reference_agent.docs_index import DocEntry, DocsIndex, default_docs
from agentpitwall.reference_agent.tools import MockToolbox

__all__ = [
    "ApprovalDecision",
    "ApprovalPolicy",
    "DocEntry",
    "DocsIndex",
    "MockToolbox",
    "ReferenceAgent",
    "default_docs",
    "run_reference_agent",
]
