# `deepracer_genesis.analysis`

Post-training analysis over the records and telemetry a run already wrote.
Nothing here imports Genesis or drives the simulator: these are pure
functions and plotters over `eval_record.json` + per-step parquet.

| Module | What it is |
|--------|------------|
| [stats](stats.md) | rliable-style aggregates: IQM, stratified bootstrap CIs, performance profiles, probability of improvement, and two-anchor normalization. |
| [anchors](anchors.md) | The versioned on-disk anchor file those normalized scores are measured against. |
| [tbdash](tbdash.md) | Renders per-track maps, leaderboards and aggregate figures into a TensorBoard logdir. |
| [`overlay`](../../guides/camera-overlay.md) | Draws what a perception CNN believes on the real camera frame it saw. |
| [`dash`](../dash.md) | The interactive Gradio dashboard over the same runs (MODELS / CONDITIONS / TRACKS / Analysis / RUNS). |

`analysis.telemetry` (per-step SIM_TRACE-style recording) and
`analysis.trackplots` (trajectory/heatmap views) are the older plotting
primitives; both are imported by the modules above and by the evaluator.

## The measurement rule

Every comparison is reported with uncertainty, not as a bare point mean:
tasks (tracks) and seeds are resampled separately, scores are normalized
against pre-registered anchors rather than the cohort's min/max, and the
run count behind each table is printed. See [stats](stats.md) for why the
two-level bootstrap and fixed anchors change which arm looks best.

## Install

The analysis stack is the `analysis` extra:

```bash
uv sync --extra analysis        # pandas, matplotlib, gradio, plotly, kaleido
```
