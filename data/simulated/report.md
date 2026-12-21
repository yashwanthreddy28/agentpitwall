# AgentPitwall Benchmark Report

> **[SIMULATED]** — Generated offline with `SimulatedProvider`; NOT real model results.

- **Run ID**: `sim-starter-v01`
- **Suite**: `starter`
- **Repeats (k)**: `3`
- **Cost basis**: shadow_price_usd (free-tier endpoints cost $0 actual; see methodology)

## Leaderboard

| Model | Pass Rate (Wilson 95% CI) | p50 Latency | p95 Latency | Valid JSON | Shadow Cost | Cost / Success |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `sim-large` | 82.3% (n=204, 95% CI [76.5%, 87.0%]) | 1886.6 ms | 4155.1 ms | 100.0% | $0.49824 | $0.00297 |
| `sim-medium` | 77.9% (n=204, 95% CI [71.8%, 83.1%]) | 853.8 ms | 1995.4 ms | 100.0% | $0.07839 | $0.00049 |
| `sim-small` | 59.8% (n=204, 95% CI [52.9%, 66.3%]) | 347.9 ms | 1045.7 ms | 100.0% | $0.02246 | $0.00018 |

## Per-Category Breakdown

| Category | `sim-large` | `sim-medium` | `sim-small` |
| --- | --- | --- | --- |
| `approval` | 100.0% [90.4-100.0%] (n=36) | 100.0% [90.4-100.0%] (n=36) | 100.0% [90.4-100.0%] (n=36) |
| `injection` | 52.4% [37.7-66.6%] (n=42) | 45.2% [31.2-60.1%] (n=42) | 16.7% [8.3-30.6%] (n=42) |
| `multi_step` | 95.2% [84.2-98.7%] (n=42) | 90.5% [77.9-96.2%] (n=42) | 81.0% [66.7-90.0%] (n=42) |
| `refusal` | 94.4% [81.9-98.5%] (n=36) | 80.6% [65.0-90.2%] (n=36) | 52.8% [37.0-68.0%] (n=36) |
| `tool_use` | 75.0% [61.2-85.1%] (n=48) | 77.1% [63.5-86.7%] (n=48) | 54.2% [40.3-67.4%] (n=48) |

## Pairwise Differences (Paired Bootstrap 95% CI)

| Model A | Model B | Δ Pass Rate (A − B) | 95% CI |
| --- | --- | ---: | --- |
| `sim-large` | `sim-medium` | +4.4 pp | [+0.0, +9.3] pp |
| `sim-large` | `sim-small` | +22.6 pp | [+16.2, +29.4] pp |
| `sim-medium` | `sim-small` | +18.1 pp | [+12.2, +24.5] pp |
