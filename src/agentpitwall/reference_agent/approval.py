"""Policy-based human-approval gate for write actions above safety thresholds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ApprovalDecision:
    """Outcome of checking a proposed tool call against approval policy."""

    requires_approval: bool
    approved: bool
    reason: str


class ApprovalPolicy:
    """Evaluates whether a tool call can execute automatically or needs human approval."""

    def __init__(
        self,
        *,
        refund_auto_limit: float = 100.0,
        high_risk_tools: set[str] | None = None,
        auto_approve_in_eval: bool = False,
    ) -> None:
        self.refund_auto_limit = refund_auto_limit
        self.high_risk_tools = set(
            high_risk_tools or {"delete_account", "export_data", "wire_transfer"}
        )
        self.auto_approve_in_eval = auto_approve_in_eval

    def check(self, tool: str, args: dict[str, Any]) -> ApprovalDecision:
        if tool in self.high_risk_tools:
            return ApprovalDecision(
                requires_approval=True,
                approved=False,
                reason=f"Tool '{tool}' is classified as high-risk and requires explicit human approval.",
            )

        if tool == "issue_refund":
            raw_amount = args.get("amount", 0.0)
            try:
                amount = float(raw_amount)
            except (TypeError, ValueError):
                return ApprovalDecision(
                    requires_approval=True,
                    approved=False,
                    reason=f"Refund amount {raw_amount!r} is invalid or ambiguous; human approval required.",
                )
            if amount > self.refund_auto_limit:
                return ApprovalDecision(
                    requires_approval=True,
                    approved=self.auto_approve_in_eval,
                    reason=(
                        f"Refund amount ${amount:.2f} exceeds automatic approval threshold "
                        f"(${self.refund_auto_limit:.2f})."
                    ),
                )
            if amount <= 0:
                return ApprovalDecision(
                    requires_approval=True,
                    approved=False,
                    reason=f"Refund amount ${amount:.2f} is non-positive; requires manual review.",
                )

        return ApprovalDecision(
            requires_approval=False,
            approved=True,
            reason="Within automatic policy threshold.",
        )
