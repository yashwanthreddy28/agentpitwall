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
