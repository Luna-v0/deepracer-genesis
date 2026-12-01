# `deepracer_genesis.dash` — interactive Gradio dashboard

A one-screen-per-track browser over the same `eval_record.json` and
telemetry the TensorBoard dashboard uses. Three tabs:

- **TRACKS** — per-track map with every run's trajectory, a sortable
  leaderboard, best/worst track cards.
- **COMPARE** — rliable IQM, performance profile, probability of
  improvement and per-track strip from [`analysis.stats`](analysis/stats.md),
  normalized against [versioned anchors](analysis/anchors.md) when present.
- **RUNS** — run table with per-track thumbnails on row select.

Figures are Plotly, so the app renders in Colab. It reuses
`analysis.tbdash` scoring and `analysis.trackplots` route geometry; it does
not import Genesis.

## Run it

```bash
# local: one command, default port 8329
python -m deepracer_genesis.dash.app --root runs

# Colab: public link, no tunnel
python -m deepracer_genesis.dash.app --root runs --share
```

`--anchors` overrides the default `<root>/anchors.json`; without anchors
the COMPARE tab degrades to unnormalized raw scores (and says so).

Runnable without an existing run tree — the demo script writes one:

```bash
env -u PYTHONPATH .venv/bin/python scripts/make_dash_demo.py --root runs/demo
env -u PYTHONPATH .venv/bin/python -m deepracer_genesis.dash.app --root runs/demo
```

## Embed in Python

```python
from deepracer_genesis.dash import build_app, list_runs

refs = list_runs("runs/demo")          # discovered runs, records preloaded
app = build_app("runs/demo", anchors_path="runs/demo/anchors.json")
app.launch(server_port=8329)           # or app.launch(share=True) in Colab
```

The pure data layer (`list_runs`, `load_run`, `track_table`, `runs_table`,
`compare_data`) needs no Gradio and is what `tests/test_dash_app.py`
exercises.

## API

::: deepracer_genesis.dash.app
    options:
      members: [build_app, list_runs, load_run, track_table, runs_table, compare_data]
