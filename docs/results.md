# Benchmark Results

**Not yet run with real models.**

This repository currently contains **no live LLM benchmark results**. All committed sample artifacts under `data/simulated/` were generated offline using `SimulatedProvider` (`simulated=true`) solely to verify the pipeline, CI gate, examples, and Gradio dashboard.

## How to Populate This File with Real Results

1. Export your free OpenRouter API key:
   ```bash
   export OPENROUTER_API_KEY="sk-or-v1-..."
   ```
   (Optional fallback providers: `GROQ_API_KEY`, `GEMINI_API_KEY`.)

2. Run the starter benchmark across free models (resumable via SQLite cache + DuckDB):
   ```bash
   agentpitwall bench \
     --suite starter \
     --models meta-llama/llama-3.2-3b-instruct:free,meta-llama/llama-3.3-70b-instruct:free \
     --repeats 3 \
     --db data/real/results.duckdb \
     --summary-out data/real/summary.json \
     --trace-out data/real/traces.jsonl \
     --export-csv data/real/trials.csv \
     --export-parquet data/real/trials.parquet
   ```

3. Generate the Markdown report and router evaluation:
   ```bash
   agentpitwall report --summary data/real/summary.json --output docs/results.md
   agentpitwall route eval --db data/real/results.duckdb --output data/real/router_eval.json
   ```

4. Review the output for any unintended sensitive content and commit `data/real/` and `docs/results.md`.

## Real run: Cohere free tier (December 2026)

68 tasks, 31 templates, 1 repeat, 3 models, 204 trials, 0 provider errors. Pass rates show Wilson 95%
intervals. Shadow cost is illustrative (see `methodology.md`).

| Model | Pass rate (95% CI) | Shadow cost, 68 tasks |
|---|---|---|
| command-a-03-2025 | 95.6% (87.8-98.5%) | $0.198 |
| command-r-08-2024 | 66.2% (54.3-76.3%) | $0.0155 |
| command-r7b-12-2024 | 51.5% (39.8-62.9%) | $0.0026 |

### Router (run `real-cohere-5`, template-grouped 5-fold CV)

| Policy | Pass rate | Cost per task | Cost vs always-best |
|---|---|---|---|
| always-best | 95.6% | $0.00291 | baseline |
| router, tau 0.80 | 95.6% | $0.00265 | -9% |
| router, tau 0.75 | 91.2% | $0.00214 | -26% |
| router, tau 0.70 | 85.3% | $0.00174 | -40% |
| router, tau 0.60 | 70.6% | $0.00084 | -71% |
| always-cheapest | 51.5% | $0.00004 | n/a |
| oracle | 97.1% | $0.00084 | n/a |
| random | 73.5% | $0.00091 | n/a |

The tau dial trades accuracy for cost: at tau 0.80 the router matched always-best accuracy at 9% lower
shadow cost, and at tau 0.60 it cut cost by 71% at 70.6% accuracy. Full sweep: `data/real/router_eval.json`.

### Limitations

- n = 68 tasks: intervals overlap, so differences between neighbouring operating points are not
  statistically established.
- 31 templates, 1 repeat, 3 models from one provider.
- Shadow prices are illustrative, not billed.
- The router operating points were inspected on the same data used to evaluate them.
- Free tiers are rate-limited and can return 503; skipped outages are not counted as failures.
- Refusal check wording was widened after a pilot (see `methodology.md`).

