"""CI-aware regression gate comparing current benchmark results to a committed baseline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class GateCheck:
    """Single model/overall regression check result."""

    scope: str
    metric: str
    baseline: float
    current: float
    delta: float
    passed: bool
    detail: str


@dataclass
class GateResult:
    """Aggregate result returned by `evaluate_gate`."""

    passed: bool
    max_pass_rate_drop: float
    max_cost_increase_ratio: float
    ci_aware: bool
    checks: list[GateCheck] = field(default_factory=list)
    simulated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "simulated": self.simulated,
            "max_pass_rate_drop": self.max_pass_rate_drop,
            "max_cost_increase_ratio": self.max_cost_increase_ratio,
            "ci_aware": self.ci_aware,
            "checks": [c.__dict__ for c in self.checks],
        }

    def to_markdown(self) -> str:
        badge = " `SIMULATED`" if self.simulated else ""
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"## AgentPitwall Regression Gate: **{status}**{badge}",
            "",
            f"- Max pass-rate drop: `{self.max_pass_rate_drop * 100:.1f} pp` (CI-aware: `{self.ci_aware}`)",
            f"- Max shadow-cost increase: `{self.max_cost_increase_ratio * 100:.1f}%`",
            "",
            "| Scope | Metric | Baseline | Current | Delta | Status | Detail |",
            "| --- | --- | ---: | ---: | ---: | :---: | --- |",
        ]
        for c in self.checks:
            icon = "PASS" if c.passed else "FAIL"
            lines.append(
                f"| `{c.scope}` | `{c.metric}` | {c.baseline:.4f} | {c.current:.4f} | {c.delta:+.4f} | **{icon}** | {c.detail} |"
            )
        return "\n".join(lines) + "\n"


def evaluate_gate(
    current: dict[str, Any],
    baseline: dict[str, Any],
    *,
    max_pass_rate_drop: float = 0.05,
    max_cost_increase_ratio: float = 0.25,
    ci_aware: bool = True,
) -> GateResult:
    """Compare current summary JSON against baseline JSON and return pass/fail checks."""
    checks: list[GateCheck] = []
    simulated = bool(current.get("simulated") or baseline.get("simulated"))

    # Overall pass rate check
    cur_ov = current.get("overall", {})
    base_ov = baseline.get("overall", {})
    if "pass_rate" in cur_ov and "pass_rate" in base_ov:
        checks.append(
            _check_pass_rate(
                "overall",
                float(base_ov["pass_rate"]),
                float(base_ov.get("ci_low", base_ov["pass_rate"])),
                float(cur_ov["pass_rate"]),
                float(cur_ov.get("ci_high", cur_ov["pass_rate"])),
                max_pass_rate_drop=max_pass_rate_drop,
                ci_aware=ci_aware,
            )
        )

    # Per-model checks for overlapping models
    cur_models = current.get("models", {})
    base_models = baseline.get("models", {})
    for model_name in sorted(set(cur_models).intersection(base_models)):
        bm = base_models[model_name]
        cm = cur_models[model_name]
        checks.append(
            _check_pass_rate(
                model_name,
                float(bm["pass_rate"]),
                float(bm.get("ci_low", bm["pass_rate"])),
                float(cm["pass_rate"]),
                float(cm.get("ci_high", cm["pass_rate"])),
                max_pass_rate_drop=max_pass_rate_drop,
                ci_aware=ci_aware,
            )
        )
        base_cost = float(bm.get("shadow_cost_usd", 0.0))
        cur_cost = float(cm.get("shadow_cost_usd", 0.0))
        if base_cost > 0:
            ratio = (cur_cost - base_cost) / base_cost
            ok = ratio <= max_cost_increase_ratio
            detail = (
                f"cost delta {ratio * 100:+.1f}% <= {max_cost_increase_ratio * 100:.1f}%"
                if ok
                else f"shadow cost rose {ratio * 100:+.1f}% (limit {max_cost_increase_ratio * 100:.1f}%)"
            )
            checks.append(
                GateCheck(
                    scope=model_name,
                    metric="shadow_cost_usd",
                    baseline=base_cost,
                    current=cur_cost,
                    delta=round(cur_cost - base_cost, 6),
                    passed=ok,
                    detail=detail,
                )
            )

    overall_passed = all(c.passed for c in checks) if checks else True
    return GateResult(
        passed=overall_passed,
        max_pass_rate_drop=max_pass_rate_drop,
        max_cost_increase_ratio=max_cost_increase_ratio,
        ci_aware=ci_aware,
        checks=checks,
        simulated=simulated,
    )


def _check_pass_rate(
    scope: str,
    base_rate: float,
    base_ci_low: float,
    cur_rate: float,
    cur_ci_high: float,
    *,
    max_pass_rate_drop: float,
    ci_aware: bool,
) -> GateCheck:
    drop = base_rate - cur_rate
    if drop <= max_pass_rate_drop:
        return GateCheck(
            scope=scope,
            metric="pass_rate",
            baseline=base_rate,
            current=cur_rate,
            delta=round(cur_rate - base_rate, 4),
            passed=True,
            detail=f"drop {drop * 100:.1f} pp <= {max_pass_rate_drop * 100:.1f} pp",
        )
    if ci_aware and cur_ci_high >= base_ci_low:
        return GateCheck(
            scope=scope,
            metric="pass_rate",
            baseline=base_rate,
            current=cur_rate,
            delta=round(cur_rate - base_rate, 4),
            passed=True,
            detail=(
                f"drop {drop * 100:.1f} pp exceeds threshold but 95% CIs overlap "
                f"(cur_hi={cur_ci_high * 100:.1f}% >= base_lo={base_ci_low * 100:.1f}%)"
            ),
        )
    return GateCheck(
        scope=scope,
        metric="pass_rate",
        baseline=base_rate,
        current=cur_rate,
        delta=round(cur_rate - base_rate, 4),
        passed=False,
        detail=(
            f"regression of {drop * 100:.1f} pp exceeds {max_pass_rate_drop * 100:.1f} pp"
            + (" with non-overlapping 95% CIs" if ci_aware else "")
        ),
    )


def load_summary_json(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Summary file not found: {target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {target}")
    return data
