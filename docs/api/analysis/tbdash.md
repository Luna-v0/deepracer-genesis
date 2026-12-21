# `analysis.tbdash` — per-track dashboard inside TensorBoard

Renders the whiteboard views into a stock TensorBoard logdir — no custom
plugin, no JS frontend to keep in sync with a TensorBoard release:

- a **per-track view** (`track/<track>/map`, `track/<track>/detail` PNG
  snapshots at each eval step, a per-track scalar group, `run/<metric>`
  line charts);
- a **tracks leaderboard** (ranked markdown tables plus best/worst
  mini-map cards);
- **rliable aggregates** (`aggregate/iqm`, `aggregate/profile`,
  `aggregate/prob_improvement`, `aggregate/normalized_distribution`,
  `aggregate/learning_curves`) when fixed, versioned
  [anchors](anchors.md) are supplied;
- interactive per-track Plotly pages under `<logdir>/plots/track/`
  (entry page `plots/index.html`), linked from the `links/plots` text card.

`log_track_eval` is the incremental entry point (call it after each
completed per-track eval); `log_run` writes one run; `write_dashboard`
renders a whole set of runs.

For [aggregate intervals](stats.md), supply one round at a time. Each
method (variant, then group, then run name) needs one record per training
seed on the same tracks. Missing and duplicate IDs raise an error. The
baseline comparison also requires matching seeds across methods. If the
arms cannot be paired, the writer prints the reason and skips that pair.

PNG cards and aggregate figures need `kaleido` (the `analysis` extra).
Without it the dashboard still writes every scalar, leaderboard and
interactive page and prints one line per skipped figure.

## Runnable example

Build a synthetic run tree (two conditions x two seeds, real track
telemetry, a versioned anchor file), then render it:

```bash
env -u PYTHONPATH .venv/bin/python scripts/make_dash_demo.py --root runs/demo
```

```python
import glob
import os

from deepracer_genesis.analysis.tbdash import write_dashboard
from deepracer_genesis.experiment.evaluator import EvalRecord

root = "runs/demo"
records = {os.path.relpath(os.path.dirname(p), root): EvalRecord.load(p)
           for p in glob.glob(f"{root}/**/eval_record.json", recursive=True)}
write_dashboard(records, f"{root}/dashboard", anchors=f"{root}/anchors.json")
```

```bash
tensorboard --logdir runs/demo/dashboard
```

Then open the **Images** tab for per-track maps, **Text** for the
leaderboards, and `<root>/dashboard/plots/index.html` for the interactive
track pages. Omit `anchors=` and the aggregate figures are skipped (with a
printed reason) — they are never normalized against the plotted cohort.

## API

::: deepracer_genesis.analysis.tbdash
    options:
      members: [log_track_eval, log_run, write_dashboard]
