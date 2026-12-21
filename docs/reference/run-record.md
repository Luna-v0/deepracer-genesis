# Run record

Every run writes one file, `eval_record.json`, in its run directory. The dashboards
and the report read only this file (plus optional `telemetry/*.parquet` beside it).

`run()` writes it for you. Any other script or notebook writes the same file with two
calls:

```python
from deepracer_genesis.experiment import capture_provenance, write_run_record

provenance = capture_provenance()      # first line of the run, before any work
model = train_cnn(seed=3)              # your code

write_run_record(
    "runs/cnn/small/seed_3",
    kind="train_cnn", group="cnn", variant="small", seed=3,
    metrics={"val_mse": 0.012}, holdout={"Oval_track": {"val_mse": 0.019}},
    provenance=provenance, extra={"lr": 1e-3},
)
```

Capture first, write last. Files can change during a long run, so provenance taken
at the end could name code that never ran.

## The file

```json
{
  "kind": "train_cnn",
  "group": "cnn",
  "variant": "small",
  "seed": 3,
  "metrics": {"val_mse": 0.012},
  "holdout": {"Oval_track": {"val_mse": 0.019}},
  "extra": {"lr": 0.001},
  "created_at": "2026-12-21T14:02:11",
  "provenance": {
    "started_at": "2026-12-21T11:40:03+00:00",
    "command": ".venv/bin/python experiments/train_cnn.py --lr 1e-3",
    "host": "lab-pc",
    "gpu": {"name": "NVIDIA GeForce RTX 4060 Ti", "reason": null},
    "versions": {"python": "3.12.12", "torch": "2.12.1",
                 "genesis-world": "1.3.2", "deepracer-genesis": "0.1.1"},
    "code": {
      "deepracer_genesis": {"name": "deepracer-genesis", "sha": "a77ca5a...",
                            "dirty": false, "reason": null},
      "driver": {"name": "deepracer-studies", "sha": "df46c5d...",
                 "dirty": true, "reason": null}
    }
  }
}
```

| Key | Meaning |
|---|---|
| `kind` | The code that wrote the record: `run_rsl`, `run_categorical`, `run_distill`, or the name your script gives. |
| `group`, `variant`, `seed` | The study, the arm, and the repeat. |
| `metrics` | Final scalar metrics. |
| `holdout` | The same metrics per held-out track. |
| `extra` | Anything else. |
| `provenance` | See below. |

Runs made with `run()` also fill `spec`, `spec_id`, `train`, `eval_history` and the
blocks listed under [`EvalRecord`](../api/experiment/records.md). In a record without
a spec they are present but empty. `created_at` is local time, `started_at` is UTC.

## Provenance

`code` always has the same two entries:

- `deepracer_genesis`: the package that was imported.
- `driver`: the repo of the script that was started, or of the working directory in a
  notebook. It is genesis itself when the script lives there.

| Value | Meaning |
|---|---|
| `sha` | The commit. For a package installed from git, the commit the installer recorded. |
| `dirty: false` | The commit is exactly the code that ran. |
| `dirty: true` | Something was modified or untracked, so the commit alone does not reproduce the run. Output under `runs/` and `logs/` does not count. |
| `null` | Unknown, and `reason` says why: a wheel install, a Colab cell outside any repo, no git. A null version means the package is not installed. |

A result needs a `sha` and `dirty: false` in both entries. Anything else is exploratory.

`capture_provenance()` never raises. The file does not hold environment variables or the
home path (it becomes `~`), and passwords inside URLs are masked. Everything else on the
command line is stored as typed, and records are committed, so do not pass a secret as an
argument.

For a dirty tree, rsl-rl also saves the diff of tracked files in `<run_dir>/git/*.diff`.
It covers only the repo that holds the virtual environment.

## Episode counting

The evaluator writes `episode_rule = "first_per_env"` in `metrics`, each
`eval_history` entry and each track in `holdout`. Older evaluator records
without the key count all finished episodes. Compare runs within one rule.

Each environment contributes one attempt from reset through the first terminal
step. A short rollout can cut an attempt short. It counts toward `episodes` and
`unfinished`, contributes its observed totals and earns no completion. It adds
no halt or simulator timeout. Raw telemetry keeps later attempts for diagnostics.
Filter to `episode == 0` to inspect scored attempts. Periodic telemetry may cover
only a subset of environments.

## Reading

`EvalRecord.load(path)` reads every record, old or foreign. A missing or null key gets
its default, and a key it does not know is kept in `extra`. An empty `provenance` means
the record predates the field, so its code is unknown.

Records are written to a temporary file and renamed, so a killed run never leaves half
a record.
