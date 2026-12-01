# `analysis.stats` — rliable aggregates and two-anchor normalization

A local, pure-numpy implementation of the methodology in Agarwal et al.
(2021), *Deep Reinforcement Learning at the Edge of the Statistical
Precipice* — no `rliable` dependency. Scores are normalized per task, then
summarized with interval estimates instead of bare means.

## Two anchors, never the cohort

`normalized_scores(raw, floor, ceiling)` computes

```
(raw - floor) / (ceiling - floor)
```

where `floor` is the random-legal policy's score on that track and
`ceiling` a frozen reference policy's score. Both are **pre-registered**
(see [anchors](anchors.md)): deriving min/max from the arms being plotted
would make every score a function of which arms are present, pin the best
arm to 1.0 and the worst to 0.0 by construction, and retroactively move
every other curve when an arm is added. A task whose anchor span is below
`delta` (default 0.05) or whose anchors are missing is masked out and
counted, never normalized.

## What it computes

| Function | Answer |
|----------|--------|
| `iqm` | Mean of the middle 50% of the pooled scores. |
| `mean_median_iqm` | The three point summaries side by side. |
| `stratified_bootstrap_ci` | Two-level bootstrap CI: resample tasks, then runs within each task. |
| `performance_profile` | Fraction of runs at or above each threshold τ. |
| `prob_improvement` | P(A beats B), paired per task, with a CI; identical arms score 0.5. |
| `aggregate_table` | Per-method IQM/mean/median + IQM CI in one dict. |

Two bootstrap levels because the two noise sources differ: tasks are the
tracks an ablation generalizes over, while runs are training seeds of the
same algorithm. Pooling every run as exchangeable would understate the
between-track variance.

## Runnable example

```python
import numpy as np

from deepracer_genesis.analysis.stats import (
    aggregate_table, normalized_scores, prob_improvement)

# task -> per-seed completion rate (4 seeds per track)
dr = {"reinvent_base": np.array([0.92, 0.88, 0.95, 0.90]),
      "reInvent2019_track": np.array([0.61, 0.55, 0.66, 0.58])}
no_dr = {"reinvent_base": np.array([0.70, 0.66, 0.74, 0.69]),
         "reInvent2019_track": np.array([0.40, 0.35, 0.44, 0.38])}

# pre-registered anchors, one floor/ceiling value per task
floor = {"reinvent_base": 0.05, "reInvent2019_track": 0.04}
ceiling = {"reinvent_base": 0.95, "reInvent2019_track": 0.72}

table = aggregate_table({"dr": dr, "no_dr": no_dr}, floor, ceiling,
                        n_boot=2000, seed=0)
for method, row in table.items():
    lo, hi = row["ci"]
    print(f"{method:6s} IQM {row['iqm']:.3f}  95% CI [{lo:.3f}, {hi:.3f}]"
          f"  ({row['n_tasks']} tasks, {row['n_runs']} runs)")

normalized = normalized_scores(dr, floor, ceiling)
print("kept tasks:", normalized.mask.tolist(),
      "masked:", normalized.excluded)
print("P(dr > no_dr):", prob_improvement(dr, no_dr, n_boot=2000, seed=0))
```

Output (deterministic for `seed=0`):

```
dr     IQM 0.904  95% CI [0.775, 0.983]  (2 tasks, 8 runs)
no_dr  IQM 0.627  95% CI [0.478, 0.744]  (2 tasks, 8 runs)
kept tasks: [True, True] masked: ()
P(dr > no_dr): {'prob': 1.0, 'ci': (1.0, 1.0), 'n_tasks': 2}
```

## Api

::: deepracer_genesis.analysis.stats
