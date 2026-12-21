# `analysis.stats` — training-seed intervals and two-anchor normalization

The summaries follow Agarwal et al. (2021), *Deep Reinforcement Learning
at the Edge of the Statistical Precipice*. The bootstrap keeps each
trained policy's scores together, as proposed in
[ADR 0008](../../decisions/0008-bootstrap-resampling-unit.md).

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
| `iqm` | Mean inside the inclusive 25th–75th percentile band. Ties can enlarge it. |
| `mean_median_iqm` | The three point summaries side by side. |
| `stratified_bootstrap_ci` | Percentile interval for a pooled statistic over fixed tracks. |
| `performance_profile` | Fraction of runs at or above each threshold τ. |
| `prob_improvement` | Mean all-pairs win probability across tracks, with a paired seed interval. |
| `aggregate_table` | Per-method IQM/mean/median + IQM CI in one dict. |

## What to resample

The default `resampling="seeds"` takes `{track: {training_seed: score}}`.
Each training seed is an integer ID from the record. Every included track
in a round must have exactly the same IDs and one finite score per ID.
Row order is irrelevant. Check for duplicate records before building a
dict, since a repeated key would overwrite the earlier score. An entire
seed absent from all tracks is detectable only against the campaign plan.

For the five-round campaign, key the outer mapping by **(round, track)**.
Use the same keys for any anchors. The following miniature example has two
rounds. Seed 7 in round 0 is sampled independently of seed 7 in round 1.

```python
from deepracer_genesis.analysis.stats import stratified_bootstrap_ci

scores = {
    (0, "north"): {7: 0.9, 8: 0.7},
    (0, "south"): {8: 0.6, 7: 0.8},
    (1, "east"): {7: 0.5, 8: 0.6},
    (1, "west"): {7: 0.4, 8: 0.7},
}
lo, hi, point = stratified_bootstrap_ci(scores)
```

Each replicate pools the resampled scores from every round before computing
one IQM. Each score has equal weight. With five seeds per round, that gives
each track equal weight. `aggregate_table` counts seed–track scores in
`n_runs`. Its `seed` argument controls the random draws.

For **paired** comparisons, use matching rounds, tracks and training seeds.
`prob_improvement` keeps the original point statistic, comparing every
A score with every B score on the same track and awarding half a win for a
tie. The interval draws the same seed IDs for both arms. For a paired
mean difference, first subtract matched scores by ID on each track, then
call `stratified_bootstrap_ci(differences, stat=np.mean)`. Matching IDs
must represent a paired design. Independent trainings across arms would
need independent whole-seed draws per arm.

Two explicit modes also accept anonymous arrays. Both ignore seed IDs.

- `runs_within_tracks` draws runs independently per fixed track, appropriate
  when each track has its own independent trainings.
- `tracks_and_runs` also resamples tracks, reproducing the historical
  interval for independently trained runs on sampled tracks.

With very few seeds the percentile interval can miss often. One seed
produces a point interval and gives no estimate of training variability.

## Runnable example

```python
from deepracer_genesis.analysis.stats import aggregate_table
from deepracer_genesis.analysis.stats import normalized_scores
from deepracer_genesis.analysis.stats import prob_improvement

dr = {
    "reinvent_base": {11: 0.92, 22: 0.88, 33: 0.95, 44: 0.90},
    "reInvent2019_track": {11: 0.61, 22: 0.55, 33: 0.66, 44: 0.58},
}
no_dr = {
    "reinvent_base": {11: 0.70, 22: 0.66, 33: 0.74, 44: 0.69},
    "reInvent2019_track": {11: 0.40, 22: 0.35, 33: 0.44, 44: 0.38},
}

# pre-registered anchors, one floor/ceiling value per task
floor = {"reinvent_base": 0.05, "reInvent2019_track": 0.04}
ceiling = {"reinvent_base": 0.95, "reInvent2019_track": 0.72}

table = aggregate_table({"dr": dr, "no_dr": no_dr}, floor, ceiling,
                        n_boot=2000, seed=0)
for method, row in table.items():
    lo, hi = row["ci"]
    print(f"{method:6s} IQM {row['iqm']:.3f}  95% CI [{lo:.3f}, {hi:.3f}]"
          f"  ({row['n_tasks']} tasks, {row['n_runs']} scores)")

normalized = normalized_scores(dr, floor, ceiling)
print("kept tasks:", normalized.mask.tolist(),
      "masked:", normalized.excluded)
print("P(dr > no_dr):", prob_improvement(dr, no_dr, n_boot=2000, seed=0))
```

Output (deterministic for `seed=0`):

```
dr     IQM 0.904  95% CI [0.836, 0.954]  (2 tasks, 8 scores)
no_dr  IQM 0.627  95% CI [0.561, 0.682]  (2 tasks, 8 scores)
kept tasks: [True, True] masked: ()
P(dr > no_dr): {'prob': 1.0, 'ci': (1.0, 1.0), 'n_tasks': 2}
```

## API

::: deepracer_genesis.analysis.stats
