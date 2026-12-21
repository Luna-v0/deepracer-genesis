# `deepracer_genesis.dash` — interactive Gradio dashboard

A browser over the same `eval_record.json` and telemetry the TensorBoard
dashboard uses, opening on the question the dashboard exists to answer:
**is the model actually learning the tracks, and what are the problems?**

Five tabs:

- **MODELS** — the opening view, always over an explicit scope. Four controls
  drive it:
  - **Study** — a single-select list of the studies found under the runs root
    (the pipeline level for a `<pipeline>/<condition>/seed_<n>` tree, else the
    run's first directory), each with its run count. **Nothing is selected at
    start**: the tab lists the studies and waits, so no screen ever merges
    runs from different campaigns by accident.
  - **Subset rule** — `best N` / `worst N` / `last N evals` / `hand-picked`,
    with an `N` slider and a multi-select for the hand-picked rule.
  - **Track filter** — all tracks, or one track, for "how is it on this
    track" questions; the objective then becomes that track's clean
    completion instead of the mean.
  - **Window** — keep only the last N periodic evals of the learning curve,
    so the tail of training can be inspected without the whole history.

  On screen: the best (or worst, per the rule) model's card — objective,
  final training reward, steps, early-stop state, timestamp and a **Status**
  button that reveals the run dir, config summary, per-track table and
  whether the files look complete; the selected models' comparison table
  (click a row for its Status). A single condition with complete scores
  gets a selection IQM with a whole-seed interval. The view also shows the
  learning curves and a halt map for the track with the most off-track
  exits (or the filtered track), with a
  seeded sampling slider. Every empty combination names the control that is
  the reason.
- **CONDITIONS** — the campaign view: runs grouped by the DR condition their
  path encodes, a best-k-per-condition table (default 5), a per-condition
  summary (runs, mean/best/worst score, mean steps) and an explicit run
  selection that every table and plot on the tab obeys. Built for ~1,890
  runs: one cached scan, no parquet reads, selection kept across refresh.
- **TRACKS** — per-track map with every run's trajectory, a sortable
  leaderboard, best/worst track cards.
- **Analysis** — rliable IQM, performance profile, probability of improvement
  and per-track strip from [`analysis.stats`](analysis/stats.md), normalized
  against [versioned anchors](analysis/anchors.md) when present. It computes
  only after a **baseline** is picked; the normalisation state is stated once,
  quietly, at the top of the tab, and above 200 runs it waits for an explicit
  press.
- **RUNS** — run table with per-track thumbnails on row select.

All tabs are scoped to the selected study. Figures are Plotly, so the app
renders in Colab. It reuses `analysis.tbdash` scoring,
`analysis.telemetry` loading and `analysis.trackplots` route geometry; it
does not import Genesis.

The default intervals use the training seed stored in each evaluation
record. Supply one round per comparison. A mixed-condition selection,
duplicate seed or missing score gets an explanation in place of an
interval. The selection interval is descriptive and conditional on the
models chosen. It does not correct for choosing the best models.
Analysis skips unpaired baseline comparisons with a message. For all
rounds together, use [the statistics API](analysis/stats.md).

## Run it

```bash
# local: one command, default port 8329
python -m deepracer_genesis.dash.app --root runs

# Colab: public link, no tunnel
python -m deepracer_genesis.dash.app --root runs --share
```

`--root` is the only path the dashboard reads; `--anchors` overrides the
default `<root>/anchors.json`. The run tree is scanned once and cached;
switching studies filters that index and re-reads telemetry only for the halt
and per-track learning-curve views, then caches the result.

Runnable without an existing run tree — the demo script writes one:

```bash
env -u PYTHONPATH .venv/bin/python scripts/make_dash_demo.py --root runs/demo
env -u PYTHONPATH .venv/bin/python -m deepracer_genesis.dash.app --root runs/demo
```

## Embed in Python

```python
from deepracer_genesis.dash import build_app, list_runs, run_index, study_rows

refs = list_runs("runs/demo")          # discovered runs, records preloaded
rows = run_index(refs)                 # one cached row per run, no parquet reads
studies = study_rows(rows)             # what the Study selector offers
app = build_app("runs/demo", anchors_path="runs/demo/anchors.json")
app.launch(server_port=8329)           # or app.launch(share=True) in Colab
```

The pure data layer (`list_runs`, `load_run`, `track_table`, `runs_table`,
`compare_data`) needs no Gradio and is what `tests/test_dash_app.py`
exercises. The scope layer is pure too: `run_study` names the study a run
belongs to, `subset_rows` applies the subset rule, `selection_iqm` computes
the selection IQM, `status_payload` reads one run's files, and
`halt_track_view` / `sample_halts` build the halt map — all without touching
a Blocks.

## API

::: deepracer_genesis.dash.app
    options:
      members: [build_app, list_runs, load_run, track_table, runs_table, compare_data, run_index, run_axes, run_study, select_rows, subset_rows, best_k_rows, condition_summary, run_choices, study_rows, status_payload, halt_track_view, sample_halts, learning_curve_series, condition_scores_figure]
