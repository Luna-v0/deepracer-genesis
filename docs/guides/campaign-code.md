# How the campaign code is organised

The campaign package (`deepracer_genesis/campaign/`) runs one hyperparameter search
across many machines. It is **optional**: it needs the `hpo` extra (Optuna, psycopg), and
nothing else in `deepracer_genesis` imports it. A test (`tests/test_campaign_boundary.py`)
fails if that changes, or if the package imports a private name of the rest of the code.
Dependencies point one way: campaign → core.

The decision and its reasons: [ADR 0009](../decisions/0009-distributed-hpo.md). How to
use it: [Distributed HPO](distributed-hpo.md).

## Module map

The pure core imports neither Optuna nor a database driver (also checked by a test), so
it can be read and tested on its own.

| Module | Kind | What it holds |
|---|---|---|
| `plan.py` | pure | `FoldPlan` (K folds of the track pool, reserved tracks refused), `Cell` (one training plus its evaluation; holds only training and scoring tracks), `search_cells` |
| `definition.py` | pure | `Pipeline` (search space, baseline, `run_cell`) and `Campaign` (tracks, budgets, heartbeat) |
| `naming.py` | pure | Study names, `<campaign>.search.<pipeline>.r<round>` |
| `scoring.py` | pure | The HPO score: mean over scoring tracks of `speed / (1 + 10 · halt rate)`; refuses records that count restarts |
| `selection.py` | pure | Which study a worker serves next (fewest trials), and whether a new trial fits the cap |
| `version.py` | pure | `CodeVersion` and the reasons a worker's code may not join a campaign |
| `files.py` | shell | Import a campaign file; capture the two commits and the file hash |
| `storage.py` | shell | Open Postgres (TLS for remote hosts), heartbeats that survive a failed beat |
| `studies.py` | shell | Create, check, pause, reap and summarise the campaign's studies |
| `child.py` | shell | Run one cell in a child process with a time limit; also the child's entry point |
| `trial.py` | shell | The objective given to `study.optimize`: cells in order, report, prune |
| `worker.py` | shell | The loop: choose a study, run one trial, repeat |
| `cli.py` | shell | `dr-hpo create / work / status / pause / resume` |

## What Optuna does, and what we wrote

| Need | Provided by |
|---|---|
| Shared state, one row per trial | Optuna `RDBStorage` on Postgres |
| A dead worker's trial is failed and queued again, once | `RDBStorage(heartbeat_interval, grace_period, heartbeat_stale_trial_callback=RetryHeartbeatStaleTrialCallback(max_retry=1))` |
| Parallel workers do not propose the same point | `TPESampler(constant_liar=True)` |
| Stop a bad trial after its first fold | `MedianPruner` with `trial.report` / `should_prune` |
| The baseline runs first | `study.enqueue_trial` |
| One trial at a time, failures recorded | `study.optimize(..., n_trials=1, catch=...)` |
| Fold plan, study names, HPO score | **ours** (`plan`, `naming`, `scoring`) |
| Refuse a dirty tree or other code | **ours** (`version`, `files`) |
| One child per cell, time limit, crash isolation | **ours** (`child`) |
| Serve the study with the fewest trials; exact trial cap under races | **ours** (`selection`) |
| Keep beating after one failed heartbeat | **ours**, 10 lines (`storage.CampaignStorage`) |
| Reap dead trials of studies nobody asks | **ours**, one call per study (`studies.loads`) |

`MaxTrialsCallback` was considered for the cap and not used: it only stops the calling
loop after a trial ends, so two workers asking at once can still exceed the cap. Each
worker instead checks, right after Optuna gives it a trial, that its trial is among the
first *cap* live ones; a later one gives way (state `FAIL`, user attribute `withdrawn`).

## One trial, step by step

```text
worker (parent, no GPU)                 Postgres                child (one per cell)
 │ loads(): fail_stale_trials on every    │
 │ study, count live trials  ────────────►│
 │ decide(): fewest live trials, not      │
 │ paused, below the cap                  │
 │ study.optimize(n_trials=1)             │
 │   ask ─────────────────────────────────►│ (a queued retry first)
 │   heartbeat thread starts ─ every N s ─►│
 │   within_cap? else give way ──────────►│
 │   suggest hyperparameters ────────────►│
 │   for each cell (inner folds, seeds):  │
 │     write cell.json, start child ──────┼──────────────────────► load campaign file
 │                                        │                         run_cell(cell)
 │     wait (time limit) ◄────────────────┼────────────────────── result/eval_record.json
 │     hpo_score(record, score tracks)    │
 │     report running mean; prune? ──────►│
 │   tell value, cells, worker ──────────►│
 │   heartbeat thread stops               │
 └ repeat until every study is full and nothing runs
```

If the worker dies, its heartbeats stop. The next worker that calls `loads()` after the
grace period marks the trial failed and Optuna queues its parameters once more. The child
of a dead worker notices that its parent is gone and exits within a second.

## Not built yet

These are listed so nobody half-builds them; each is a separate package of work.

- `dr-hpo select`: write the winners (first *T* finished trials of each study) to
  `selected.json`.
- `dr-hpo create … final` and the final-run queue (`enqueue_trial` in a `final` study).
- `dr-hpo collect`: check completeness, write one results table.
- GPU-hour cap, `min_vram_gib` refusal, `--stop-after` for Colab.
- Copying run folders home (`rsync`); today they stay on the worker's machine and the
  database stores their path, host and worker.
- Surviving a database outage inside a trial: a failed `report` or `tell` ends the worker;
  its trial is then retried elsewhere.
