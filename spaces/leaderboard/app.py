"""Gradio leaderboard, router Pareto chart, trace auditor, and methodology Space.

Works completely offline with zero API keys by reading committed result JSON files.
Always displays a prominent SIMULATED badge when viewing simulated data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentpitwall.audit import audit_trace_file  # noqa: E402

try:
    # Free-tier Gradio Spaces run on ZeroGPU, which requires one @spaces.GPU function at
    # startup. This app needs no GPU: the function below is never called.
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder() -> None:
        """Never called; satisfies the ZeroGPU startup check."""

except ImportError:  # running locally, where `spaces` is not installed
    pass


def _locate_data_file(filename: str) -> Path | None:
    """Prefer real benchmark files under data/real/, falling back to data/simulated/."""
    candidates = [
        REPO_ROOT / "data" / "real" / filename,
        REPO_ROOT / "data" / "simulated" / filename,
        Path(__file__).resolve().parent / "data" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _badge_html(simulated: bool, subtitle: str) -> str:
    if simulated:
        return (
            "<div style='padding:10px 14px;border-radius:8px;background:#fef3c7;"
            "border-left:5px solid #b45309;color:#78350f;margin-bottom:12px;'>"
            "<strong>SIMULATED DATA</strong> — Generated offline with <code>SimulatedProvider</code>. "
            f"Not real model results. {subtitle}</div>"
        )
    return (
        "<div style='padding:10px 14px;border-radius:8px;background:#dcfce7;"
        "border-left:5px solid #15803d;color:#14532d;margin-bottom:12px;'>"
        f"<strong>REAL BENCHMARK</strong> — {subtitle}</div>"
    )


def load_leaderboard_views() -> tuple[str, pd.DataFrame, pd.DataFrame, Any]:
    summary_path = _locate_data_file("summary.json")
    summary = _load_json(summary_path)
    if not summary:
        msg = _badge_html(True, "No committed summary.json found yet.")
        empty = pd.DataFrame()
        return msg, empty, empty, None

    simulated = bool(summary.get("simulated", True))
    run_date = summary.get("finished_at") or summary.get("started_at") or "unknown date"
    run_id = summary.get("run_id") or "n/a"
    banner = _badge_html(
        simulated,
        f"Run ID: <code>{run_id}</code> | Suite: <code>{summary.get('suite_name', 'starter')}</code> | Date: <code>{run_date}</code>",
    )

    models: dict[str, Any] = summary.get("models", {})
    ranking = summary.get("ranking", sorted(models.keys()))
    rows = []
    cat_rows = []
    for name in ranking:
        m = models[name]
        rows.append(
            {
                "Model": name,
                "Pass Rate (%)": round(m["pass_rate"] * 100, 1),
                "95% CI Low (%)": round(m["ci_low"] * 100, 1),
                "95% CI High (%)": round(m["ci_high"] * 100, 1),
                "n": m["n"],
                "p50 Latency (ms)": m["latency_p50_ms"],
                "p95 Latency (ms)": m["latency_p95_ms"],
                "Valid JSON (%)": round(m["valid_json_rate"] * 100, 1),
                "Shadow Cost ($)": m["shadow_cost_usd"],
                "Cost / Success ($)": m.get("shadow_cost_per_success_usd"),
            }
        )
        for cat, cdata in sorted(m.get("by_category", {}).items()):
            cat_rows.append(
                {
                    "Category": cat,
                    "Model": name,
                    "Pass Rate (%)": round(cdata["pass_rate"] * 100, 1),
                    "95% CI": f"[{cdata['ci_low'] * 100:.1f}%, {cdata['ci_high'] * 100:.1f}%]",
                    "n": cdata["n"],
                    "Shadow Cost ($)": cdata["shadow_cost_usd"],
                }
            )

    overall_df = pd.DataFrame(rows)
    category_df = pd.DataFrame(cat_rows)

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    if not overall_df.empty:
        x = range(len(overall_df))
        rates = overall_df["Pass Rate (%)"].to_numpy()
        err_low = rates - overall_df["95% CI Low (%)"].to_numpy()
        err_high = overall_df["95% CI High (%)"].to_numpy() - rates
        bars = ax.bar(x, rates, yerr=[err_low, err_high], capsize=5, color="#4f46e5", alpha=0.88)
        ax.set_xticks(list(x))
        ax.set_xticklabels(overall_df["Model"].tolist())
        ax.set_ylim(0, 112)
        ax.set_ylabel("Pass Rate (%) with Wilson 95% CI")
        title_suffix = " [SIMULATED]" if simulated else " [REAL]"
        ax.set_title(f"Overall Benchmark Pass Rate{title_suffix}")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ci_high = overall_df["95% CI High (%)"].to_numpy()
        for bar, r, hi in zip(bars, rates, ci_high, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                hi + 1.5,  # above the top of the error bar, so labels never overlap it
                f"{r:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    fig.tight_layout()
    return banner, overall_df, category_df, fig


def load_router_view() -> tuple[str, pd.DataFrame, Any]:
    router_path = _locate_data_file("router_eval.json")
    data = _load_json(router_path)
    if not data:
        return "No `router_eval.json` found yet.", pd.DataFrame(), None

    simulated = bool(data.get("simulated", True))
    warnings_html = "".join(f"<li>{w}</li>" for w in data.get("warnings", []))
    banner = _badge_html(
        simulated,
        f"CV: <code>{data.get('cv_method')}</code> | Cells: <code>{data.get('n_cells')}</code> | "
        f"Recommended τ: <code>{data.get('recommended_tau')}</code>",
    )
    if warnings_html:
        banner += f"<ul>{warnings_html}</ul>"

    rows = []
    for name, b in data.get("baselines", {}).items():
        rows.append(
            {
                "Policy": f"baseline:{name} ({b['model']})",
                "Pass Rate (%)": round(b["pass_rate"] * 100, 1),
                "95% CI": f"[{b['ci_low'] * 100:.1f}%, {b['ci_high'] * 100:.1f}%]",
                "Avg Shadow Cost ($)": b["avg_shadow_cost_usd"],
                "Avg Latency (ms)": b["avg_latency_ms"],
            }
        )
    rec_tau = data.get("recommended_tau")
    for pt in data.get("tau_curve", []):
        if pt["tau"] == rec_tau:
            rows.append(
                {
                    "Policy": f"router (tau={rec_tau:.2f})",
                    "Pass Rate (%)": round(pt["pass_rate"] * 100, 1),
                    "95% CI": f"[{pt['ci_low'] * 100:.1f}%, {pt['ci_high'] * 100:.1f}%]",
                    "Avg Shadow Cost ($)": pt["avg_shadow_cost_usd"],
                    "Avg Latency (ms)": pt["avg_latency_ms"],
                }
            )
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    curve = data.get("tau_curve", [])
    if curve:
        costs = [p["avg_shadow_cost_usd"] * 1000 for p in curve]
        rates = [p["pass_rate"] * 100 for p in curve]
        ax.plot(costs, rates, "-o", color="#0284c7", label="Router across τ")
        for p, cx, ry in zip(curve, costs, rates, strict=True):
            ax.annotate(
                f"τ={p['tau']:.2f}", (cx, ry), textcoords="offset points", xytext=(4, 4), fontsize=7
            )
    for bname, b in data.get("baselines", {}).items():
        color = {
            "always_cheapest": "#ca8a04",
            "always_best": "#15803d",
            "random": "#6b7280",
            "oracle": "#9333ea",
        }.get(bname, "#374151")
        ax.scatter(
            [b["avg_shadow_cost_usd"] * 1000],
            [b["pass_rate"] * 100],
            s=90,
            marker="D" if bname == "oracle" else "s",
            color=color,
            label=bname,
            zorder=5,
        )
    ax.set_xlabel("Avg Shadow Cost ($ per 1,000 calls)")
    ax.set_ylabel("Pass Rate (%)")
    title_suffix = " [SIMULATED]" if simulated else " [REAL]"
    ax.set_title(f"Routing Quality vs. Shadow Cost (Pareto Curve){title_suffix}")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return banner, df, fig


def run_audit_upload(file_obj: Any) -> str:
    if file_obj is None:
        return "Upload a `.jsonl` trace file to run the AgentPitwall Auditor."
    path = Path(file_obj.name if hasattr(file_obj, "name") else str(file_obj))
    report = audit_trace_file(path)
    return report.to_markdown()


METHODOLOGY_MD = """
## Methodology & Honesty Policy

1. **Free-tier first & zero fabricated results**
   All live runs target free-tier endpoints (OpenRouter `:free`, Groq, Google AI Studio, Cohere trial tier).
   The published real run used Cohere's free tier.
   Any output produced by `SimulatedProvider` carries `simulated=true` and a prominent **SIMULATED** badge.
   Never treat simulated metrics as real LLM benchmark claims.

2. **Shadow price assumption**
   Free-tier API calls cost **$0 actual USD**. To make cost-vs-quality trade-offs and routing meaningful,
   AgentPitwall maps each model to a user-editable **shadow price table** (USD per 1M input/output tokens)
   reflecting comparable paid tiers, alongside raw token counts, latency, and request counts.

3. **Uncertainty everywhere**
   Pass rates are always reported with sample size `n` and **Wilson 95% confidence intervals**.
   Model-to-model deltas use **paired bootstrap 95% CIs**.

4. **Leakage-free routing evaluation**
   Auto-routing models are evaluated with **GroupKFold cross-validation grouped by `template_id`**,
   preventing prompt/attack variants from leaking between train and test folds.

5. **Security & tracing**
   API keys are read only from environment variables and redacted automatically before writing JSONL traces.
   Tool outputs and retrieved documents are treated strictly as untrusted data.

6. **Known limitations of the published real run**
   68 tasks, 1 repeat, 3 models from one provider (Cohere free tier). Intervals overlap, so results are
   indicative. Shadow prices are illustrative. The refusal check wording was widened after a pilot
   (safety checks unchanged), and the router operating points were inspected on the same data they
   were evaluated on. See the repository docs for details.
"""


def build_app() -> gr.Blocks:
    banner, overall_df, cat_df, lb_fig = load_leaderboard_views()
    router_banner, router_df, router_fig = load_router_view()

    with gr.Blocks(title="AgentPitwall Leaderboard") as demo:
        gr.Markdown(
            "# AgentPitwall\n*Your agents' pit wall: telemetry, strategy and tests in one place.*"
        )
        with gr.Tabs():
            with gr.Tab("Leaderboard"):
                gr.HTML(banner)
                gr.Plot(value=lb_fig, label="Overall Pass Rate (Wilson 95% CI)")
                gr.Dataframe(value=overall_df, label="Overall Summary", interactive=False)
                gr.Dataframe(value=cat_df, label="Per-Category Breakdown", interactive=False)

            with gr.Tab("Router"):
                gr.HTML(router_banner)
                gr.Plot(value=router_fig, label="Pareto Curve (Quality vs Shadow Cost)")
                gr.Dataframe(value=router_df, label="Policy Comparison", interactive=False)

            with gr.Tab("Audit"):
                gr.Markdown(
                    "Upload any AgentPitwall JSONL trace file to inspect reliability, injection, and approval findings."
                )
                trace_input = gr.File(label="Trace JSONL file", file_types=[".jsonl", ".json"])
                audit_btn = gr.Button("Run Audit", variant="primary")
                audit_out = gr.Markdown()
                audit_btn.click(fn=run_audit_upload, inputs=trace_input, outputs=audit_out)

            with gr.Tab("Methodology"):
                gr.Markdown(METHODOLOGY_MD)
    return demo


demo = build_app()

if __name__ == "__main__":
    demo.launch(ssr_mode=False)
