"""Markdown and self-contained HTML benchmark report generators."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from agentpitwall.stats import format_rate_with_ci


def render_benchmark_markdown(summary: dict[str, Any]) -> str:
    """Render a benchmark summary JSON as a clean GitHub-flavored Markdown report."""
    simulated = bool(summary.get("simulated", False))
    badge = (
        "**[SIMULATED]** — Generated offline with `SimulatedProvider`; NOT real model results."
        if simulated
        else "**[REAL]** — Executed against live model endpoints."
    )

    lines = [
        "# AgentPitwall Benchmark Report",
        "",
        f"> {badge}",
        "",
        f"- **Run ID**: `{summary.get('run_id') or 'n/a'}`",
        f"- **Suite**: `{summary.get('suite_name') or 'n/a'}`",
        f"- **Repeats (k)**: `{summary.get('repeats') or 'n/a'}`",
        f"- **Cost basis**: {summary.get('cost_basis', 'shadow_price_usd (free-tier endpoints cost $0 actual)')}",
        "",
        "## Leaderboard",
        "",
        "| Model | Pass Rate (Wilson 95% CI) | p50 Latency | p95 Latency | Valid JSON | Shadow Cost | Cost / Success |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    models: dict[str, Any] = summary.get("models", {})
    ranking: list[str] = summary.get("ranking", sorted(models.keys()))
    for model_name in ranking:
        m = models[model_name]
        rate_str = format_rate_with_ci(m["pass_rate"], m["ci_low"], m["ci_high"], m["n"])
        cps = m.get("shadow_cost_per_success_usd")
        cps_str = f"${cps:.5f}" if cps is not None else "n/a"
        lines.append(
            f"| `{model_name}` | {rate_str} | {m['latency_p50_ms']:.1f} ms | {m['latency_p95_ms']:.1f} ms | "
            f"{m['valid_json_rate'] * 100:.1f}% | ${m['shadow_cost_usd']:.5f} | {cps_str} |"
        )

    lines.extend(["", "## Per-Category Breakdown", ""])
    all_cats = sorted({cat for m in models.values() for cat in m.get("by_category", {})})
    if all_cats:
        header = "| Category | " + " | ".join(f"`{name}`" for name in ranking) + " |"
        sep = "| --- | " + " | ".join("---" for _ in ranking) + " |"
        lines.extend([header, sep])
        for cat in all_cats:
            cells = []
            for name in ranking:
                c = models[name].get("by_category", {}).get(cat)
                if c:
                    cells.append(
                        f"{c['pass_rate'] * 100:.1f}% [{c['ci_low'] * 100:.1f}-{c['ci_high'] * 100:.1f}%] (n={c['n']})"
                    )
                else:
                    cells.append("—")
            lines.append(f"| `{cat}` | " + " | ".join(cells) + " |")

    diffs = summary.get("pairwise_diffs", [])
    if diffs:
        lines.extend(
            [
                "",
                "## Pairwise Differences (Paired Bootstrap 95% CI)",
                "",
                "| Model A | Model B | Δ Pass Rate (A − B) | 95% CI |",
                "| --- | --- | ---: | --- |",
            ]
        )
        for d in diffs:
            lines.append(
                f"| `{d['model_a']}` | `{d['model_b']}` | {d['diff'] * 100:+.1f} pp | "
                f"[{d['ci_low'] * 100:+.1f}, {d['ci_high'] * 100:+.1f}] pp |"
            )

    lines.append("")
    return "\n".join(lines)


def render_benchmark_html(summary: dict[str, Any]) -> str:
    """Render a self-contained HTML report with a clear SIMULATED or REAL badge."""
    simulated = bool(summary.get("simulated", False))
    badge_text = "SIMULATED" if simulated else "REAL MODELS"
    badge_bg = "#b45309" if simulated else "#15803d"
    models: dict[str, Any] = summary.get("models", {})
    ranking: list[str] = summary.get("ranking", sorted(models.keys()))

    rows_html = []
    for name in ranking:
        m = models[name]
        cps = m.get("shadow_cost_per_success_usd")
        cps_str = f"${cps:.5f}" if cps is not None else "n/a"
        rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(name)}</code></td>"
            f"<td>{m['pass_rate'] * 100:.1f}% (n={m['n']}, 95% CI [{m['ci_low'] * 100:.1f}%, {m['ci_high'] * 100:.1f}%])</td>"
            f"<td>{m['latency_p50_ms']:.1f} ms</td>"
            f"<td>{m['latency_p95_ms']:.1f} ms</td>"
            f"<td>{m['valid_json_rate'] * 100:.1f}%</td>"
            f"<td>${m['shadow_cost_usd']:.5f}</td>"
            f"<td>{cps_str}</td>"
            "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AgentPitwall Benchmark Report ({badge_text})</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 1000px; margin: 2rem auto; padding: 0 1rem; color: #1f2937; }}
  .badge {{ display: inline-block; background: {badge_bg}; color: #fff; font-weight: 700; padding: 0.2rem 0.65rem; border-radius: 999px; font-size: 0.85rem; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 1rem; }}
  th, td {{ border: 1px solid #d1d5db; padding: 0.55rem 0.7rem; text-align: left; font-size: 0.92rem; }}
  th {{ background: #f3f4f6; }}
  .note {{ background: #f9fafb; border-left: 4px solid {badge_bg}; padding: 0.75rem 1rem; margin: 1rem 0; }}
</style>
</head>
<body>
  <h1>AgentPitwall Benchmark Report <span class="badge">{badge_text}</span></h1>
  <div class="note">
    <strong>Run ID:</strong> {html.escape(str(summary.get("run_id") or "n/a"))} |
    <strong>Suite:</strong> {html.escape(str(summary.get("suite_name") or "n/a"))} |
    <strong>Repeats:</strong> {html.escape(str(summary.get("repeats") or "n/a"))}<br>
    <strong>Cost basis:</strong> {html.escape(str(summary.get("cost_basis", "shadow_price_usd")))}
  </div>
  <h2>Leaderboard</h2>
  <table>
    <thead>
      <tr>
        <th>Model</th><th>Pass Rate (Wilson 95% CI)</th><th>p50 Latency</th><th>p95 Latency</th>
        <th>Valid JSON</th><th>Shadow Cost</th><th>Cost / Success</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
</body>
</html>
"""


def write_report(summary: dict[str, Any], output_path: str | Path, fmt: str = "markdown") -> Path:
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "html":
        dest.write_text(render_benchmark_html(summary), encoding="utf-8")
    else:
        dest.write_text(render_benchmark_markdown(summary), encoding="utf-8")
    return dest
