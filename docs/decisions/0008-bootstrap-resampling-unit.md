# 0008 — Resample whole training seeds within each round

- Status: **proposed**
- Date: 2026-12-21

## Context

The proposal (§ evaluation protocol, `proposal.typ` line 1905) makes the
training seed the unit of replication. In rliable's usual fixed-task
bootstrap, each task has its own independently trained runs. Here one
policy scores every track of its test fold. Drawing runs separately
on each track discards the covariance between that policy's scores.

## Decision

Default to `resampling="seeds"`. Keep tracks fixed and draw training seeds
with replacement. Each draw carries all of the policy's scores. In the
five-round campaign, draw five seeds independently **within each round**,
then pool the five fixed folds and recompute the statistic once. Matched
arms share the draw. Require explicit, complete [seed IDs](../api/analysis/stats.md).

Keep `runs_within_tracks` for separate trainings per track and
`tracks_and_runs` to reproduce the historical two-level bootstrap.

## Consequences

The interval is conditional on the split, fitted search winners and
evaluation bank. Its width can change in either direction. Five seeds
still give unreliable percentile coverage. In one symmetric Gaussian
simulation with 12 fixed tracks, nominal 95% IQM coverage rose from
69% to 85%. The choice of interval for the thesis remains open.
