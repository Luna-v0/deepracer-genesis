# Distributed HPO across machines

A campaign is a Python file in the studies repo. Each worker runs the same file and
takes trials from shared Postgres. Install the Genesis `hpo` extra in the studies
environment. See the [module guide](campaign-code.md) and
[ADR 0009](../decisions/0009-distributed-hpo.md).

## 1. Configure the database

Create a hosted Postgres database and a user for the campaign. On each worker and any
machine used to inspect it, set the same connection settings.

```bash
read -rs PGPASSWORD && export PGPASSWORD
export HPO_STORAGE_URL='postgresql+psycopg://hpo@<host>:5432/hpo?sslmode=require'
```

Keep the password out of the campaign file. Workers require Postgres with psycopg and
TLS for remote connections. The [two-machine rehearsal](campaign-rehearsal.md) shows
how to try the workflow on a small database.

## 2. Write the campaign

Define `CAMPAIGN = Campaign(...)` in a Python file such as
`campaigns/state_search.py`. Give it a mapping of method names to `Method` objects.
Each `Method` takes a search space, an optional baseline and a top-level
`run_cell(cell)` function. The function trains on `cell.train_tracks` and returns
an `EvalRecord` scored on `cell.score_tracks`.

Import `Path` from `pathlib` and `run_worker` from
`deepracer_genesis.campaign.worker`. End the file with this guard so a spawned cell
can import the function without starting another worker.

```python
if __name__ == "__main__":
    run_worker(CAMPAIGN, config_file=Path(__file__))
```

Set `runs_root=Path("runs/campaigns")` to use the default output root, or supply a
different path. Relative paths are resolved from the worker's working directory.
`allow_dirty` defaults to `False`. Set it to `True` for an uncommitted rehearsal.

## 3. Start workers

Pin Genesis to a commit and check out the same Genesis and studies commits on every
machine. From the studies checkout, run the campaign file on each machine.

```bash
uv run campaigns/state_search.py
```

The worker creates missing search studies and checks the two commits, the config file
hash, and working tree state before taking a trial. Version refusals exit with code 2.
Use a new campaign name when the code changes.

A worker is identified by its hostname and PID. Its cells write to
`runs/campaigns/<campaign_name>/<host>-<pid>/` by default. Each cell has a `child.log`.
On a cluster, run the same script from the job launcher and export the database settings
into the job. The compute node must reach the database host and port.

## 4. Watch, pause and resume

Import the configuration into a notebook or a small Python file.

```python
from campaigns.state_search import CAMPAIGN
from deepracer_genesis.campaign.report import show_status

show_status(CAMPAIGN)
```

The report shows trial counts by state, best scores, cell hours per study and totals
per GPU type. A `withdrawn` trial gave way when another worker took the last slot.

Import `pause` and `resume` from `deepracer_genesis.campaign.studies`. Calling
`pause(CAMPAIGN)` stops workers from taking new trials as their current trials finish.
Call `resume(CAMPAIGN)` and start workers again to continue.

To stop one worker, send SIGTERM to its PID or press Ctrl-C once. The worker finishes
its current trial before exiting. A second signal of the same type stops it immediately.

## 5. Diagnose a stopped trial

| Symptom | What to check |
|---|---|
| A worker disappeared and its trial still shows as running | Wait for the heartbeat grace period. A live worker then marks it failed and queues one retry. |
| The worker refuses a dirty tree or different code | Check both revisions and the campaign file on that machine. |
| The worker stops after consecutive cell failures | Read `child.log`. The worker exits with code 3 at the configured limit. |
| The score refuses `episode_rule` | Use the current evaluator, which records one episode per car as `first_per_env`. |
| A heartbeat fails once | The worker attempts the next heartbeat on its regular schedule. |
| The worker exits with a database error | Restore database access and start the worker again. |

The current package runs the search. Winner selection, final runs and collection of
the results table are tracked in [ADR 0009](../decisions/0009-distributed-hpo.md).
