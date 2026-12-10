# K-fold cross-validation + HPO (`experiment/cv.py`)

Generic K-fold CV and Optuna HPO for any frozen-spec experiment grid. It is the
library form of the DR-ablation K-fold loop: folds split **units** (tracks
today, levels/tasks tomorrow), seeds split **training runs**, and a fixed
**holdout** is read exactly once, after the config is frozen. Nothing in `cv.py`
imports from any study repo or names any concrete unit set — units, the spec
builder, the runner and the objective are all injected.

## The two pieces (keep them split)

| Class | Owns | Never does |
|---|---|---|
| `KFoldExperiment[U]` | folds, cells (conditions x folds x seeds), plan/run/refit, leak guards, the JSONL ledger (`<root>/cv_ledger.jsonl`) | tuning — it has no Optuna state at all |
| `HPOSearch[U]` | ONE Optuna study (TPE + Hyperband) over one single-condition experiment | the final numbers — the study only *selects*; the winner is refit through the experiment |

`run_ablation(conditions, build, hyperspace=None, ...)` is the small driver: it
calls `build(condition, **kwargs)` per arm (the individual condition, never the
list), runs the frozen grid, and optionally searches + refits per arm.

## What is generic vs. injected

Generic (in the library): fold construction (`build_folds` — a thin wrapper
over `sklearn.model_selection.KFold(shuffle=True, random_state=seed)`),
cell planning, resume-by-run-dir, ledgering, the baseline-enqueue and pruning
protocol, budget-key rejection, the search-axis whitelist and the objective
guard.

Injected by the caller:

- `pool`, `holdout_units`, `reserved_units` — the unit sets (`U` is a type
  parameter; any hashable works).
- `builder(condition, seed, hp, train_units, val_units, steps, eval_every)` →
  a spec with `id()` and `run_dir(root)` (the `SpecLike` protocol; genesis
  `ExperimentSpec` satisfies it). Unlike the DR-round version, the builder
  receives the validation units directly — the library does no surgery on the
  spec, so any spec shape works.
- `run_fn(spec, root)` → a record; `objective(record, val_units)` → float|None.
- `finished_record(run_dir)` → record|None — the resume probe; the default
  reads the genesis layout (`model.pt` + `eval_record.json`).
- `train_units_of(spec)` — optional leak-guard extractor (e.g. `spec.env.tracks`);
  when set, every built spec must train only on pool units, never reserved or
  holdout ones.
- Budget: `steps` (required), `eval_every` (defaults to `steps // 6`). Budget
  keys are rejected from any hyperspace: comparisons are always at equal budget.

A hyperspace entry is a `randomization.spaces` object (`suggest(trial, name)`),
a `{"type": "float"|"int", "low", "high", "log"?}` dict, or a non-empty
sequence of categorical choices. A sampled name must be an axis the experiment
consumes: one of its `base_hp` keys, a default PPO axis, an MLP key, or a
`reward_scale.<term>` weight of the built-in reward (`split_hp` lifts those out
of the trainer kwargs). Objective and metric names (`clean_completion_rate`,
`completion_rate`, the pinned `OBJECTIVE_VERSION`, ...) are refused outright:
the objective is scored, never sampled.

## Decision rules

- **Trains once per cell.** Run dirs come from `spec.run_dir(root)`
  (content-hashed id), so identical configs collide by construction; `run()`
  probes `finished_record(run_dir)` first and marks the cell `skipped`,
  scoring the objective from the on-disk record. Interrupted sweeps resume.
- **The holdout is read only in `refit`.** Folds never contain holdout or
  reserved units (`build_folds` + `_validate_folds` + the pool guards), CV
  cells validate on their fold only, and `refit` trains on the full pool and
  evaluates *only* on `holdout_units` — after the config is frozen. The HPO
  search never touches the holdout.
- **A blocked cell is reported, never fatal.** A builder failure (leak, bad
  spec, user error) marks the row `status="blocked"` with a truncated reason,
  lands in the ledger, and the plan continues. A `run_fn` failure records the
  exception name as the status and keeps going; inside `tune()` a
  `RuntimeError` fails that trial (`catch=(RuntimeError,)`) and the search
  moves on, while `ValueError`s (leak guards) still surface.
- **Trial 0 is the baseline.** A fresh study enqueues `base_hp` restricted to
  the search keys — and only where each entry's range/choices admits the value
  (Optuna aborts a study over an out-of-range enqueue). An existing study is
  resumed as-is (`load_if_exists`), never re-enqueued.
- **Search budget ≠ final budget.** Each trial evaluates every fold with
  `trial_seeds` (one seed per fold by default) and reports the running fold
  mean after each fold so Hyperband can prune; the winner is refit with the
  experiment's full `seeds`.
- **Dry-run is the default and writes nothing.** `run(dry_run=True)` and
  `refit(dry_run=True)` return plan rows only: no training, no ledger, no
  study.

## Invariants carried over from the DR-round `kfold.py`

1. No reserved/holdout unit inside the pool or any fold (guards at
   construction *and* per built spec when `train_units_of` is given).
2. Folds are disjoint and cover the pool exactly — every unit validated once.
3. Unique, content-hashed run dirs; equal configs share a dir (resume-safe).
4. One ledger row per executed cell, in execution order, blocked and failed
   cells included; dry runs write no ledger.
5. `refit` trains on the full pool and evaluates only on the holdout.
6. `steps`/`eval_every` are budget, never hyper-parameters.
7. `KFoldExperiment.run()` never tunes; `HPOSearch` never reports final
   numbers — selection and measurement stay separate.

## Thin-caller sketch (notebook side)

```python
from deepracer_genesis.experiment import (
    DEFAULT_MLP_KEYS,
    HPOSearch,
    KFoldExperiment,
    default_hyperspace,
    hp_to_kwargs,
    run,
)

exp = KFoldExperiment(
    pool=usable_tracks,                      # reserved tracks already excluded
    conditions=(front,),                     # one arm per search
    builder=build_spec,                      # uses hp_to_kwargs(hp, DEFAULT_MLP_KEYS)
    run_fn=lambda spec, root: run(spec, root=root, early_stop=early_stop),
    objective=mean_clean_completion,         # (record, val_units) -> float|None
    root="runs/ablation_l1", steps=9_000_000,
    holdout_units=FIXED_EVAL_TRACKS,
    train_units_of=lambda spec: spec.env.tracks,
)
study = HPOSearch(exp, hyperspace=default_hyperspace("feature"),
                  n_trials=20).tune()
exp.refit({**exp.base_hp, **study.best_params})
```

## Left out on purpose

- **Track names, DR groups, printed/real-world sets, completion metrics.** All
  caller-side: the library only knows `pool` / `reserved_units` /
  `holdout_units`. A DR front supplies `PRINTED_TRACKS | HOLDOUT_TRACKS` as the
  reserved/holdout sets and a completion-rate objective.
- **Spec surgery** (the old `replace(spec.eval, real_tracks=...)` pinning).
  Making the builder take `val_units` keeps `cv.py` spec-shape-agnostic; the
  leak guard via `train_units_of` covers the training side.
