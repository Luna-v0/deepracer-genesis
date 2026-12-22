# Distributed HPO across machines

!!! warning "First version: part of this page is built"
    Built (2026-12-21): `dr-hpo create`, `work`, `status`, `pause`, `resume`, and
    everything they rely on ([how the code is organised](campaign-code.md)). Not built
    yet: `select`, `create … final`, `collect`, the GPU-hour cap, `--stop-after`,
    copying run folders home. Those commands are shown below marked *(not built)*, so
    the whole workflow can be judged. Design: [ADR 0009](../decisions/0009-distributed-hpo.md).

A **campaign** is a Python file in the studies repo. A **worker** is one command that takes
the next trial from a shared Postgres database, runs it, stores the result, and repeats.
Start as many workers as you have GPUs, wherever they are. To stop, stop the workers.
Nothing else needs to be told.

All commands run from the `deepracer-studies` checkout. `dr-hpo` comes with genesis's
`hpo` extra (Optuna and psycopg).

| Command | What it does |
|---|---|
| `uv run dr-hpo create <campaign>` | Register the search studies (once; again is a no-op) |
| `uv run dr-hpo work <campaign>` | Run trials until none are left |
| `uv run dr-hpo status <campaign>` | Trials per state, best value, hours per study and per GPU type |
| `uv run dr-hpo pause <campaign>` / `resume` | Stop or restart handing out trials |
| `uv run dr-hpo select <campaign>` *(not built)* | Write the winners to `selected.json` |
| `uv run dr-hpo create <campaign> final` *(not built)* | Queue the final runs |
| `uv run dr-hpo collect <campaign>` *(not built)* | Check completeness, write one results table |

## 1. The database (once)

The database is a **hosted Postgres** (for example Azure Database for PostgreSQL, paid
with cloud credits), not a home machine: it is always on, and every machine reaches it
the same way, with no tunnel. Every worker uses the same two variables:

```bash
read -rs PGPASSWORD && export PGPASSWORD      # typed or from a secret store, never a file
export HPO_STORAGE_URL='postgresql+psycopg://hpo@<host>:5432/hpo?sslmode=require'
```

`dr-hpo` refuses any URL that is not `postgresql+psycopg://`, and any remote host without
TLS (`sslmode=require` or stricter, in the URL or in `PGSSLMODE`). A password inside the
URL works but is discouraged; it is masked in logs. SQLite is refused: it cannot be shared.

Create one database and one user for the campaign, and allow only the machines you use.
For the first two-machine test, a Postgres on this PC or a free instance is enough:
[two-machine rehearsal](campaign-rehearsal.md).

## 2. Create the campaign (once)

Pin genesis to a commit in `pyproject.toml`, commit both repos, and then:

```bash
uv run dr-hpo create campaigns/pipelines.py
```

This stores the two commit SHAs and a hash of the campaign file in every study. A worker
running other code, or uncommitted code, refuses to start and prints why. **Changed the
code? Give the campaign a new name.** Results from two versions are never mixed.

`--allow-dirty` accepts uncommitted code, for rehearsals only. It is stored in the
studies, so nobody can mistake such a campaign for a reportable one.

## 3. Start workers

=== "This machine"

    ```bash
    CUDA_VISIBLE_DEVICES=0 uv run dr-hpo work campaigns/pipelines.py --worker pc-gpu0
    ```

    Start one per GPU (state pipelines fit two per 16 GB card). Each worker writes under
    `runs/campaigns/<campaign>/<worker>/`; the cell's own log is `child.log` in its folder.

=== "Colab"

    Store `PGPASSWORD` and `HPO_STORAGE_URL` as Colab **secrets** and export them.

    ```bash
    git clone https://github.com/Luna-v0/deepracer-studies && cd deepracer-studies
    git checkout <the campaign's commit> && uv sync
    uv run dr-hpo work campaigns/pipelines.py --worker colab-$(date +%s)
    ```

    Losing the session costs at most the running trial; it is retried elsewhere.

=== "Cluster"

    Compute nodes need outbound access to the database host and port. Check out the
    campaign's commit, run `uv sync` on a node with internet, and start the same
    `dr-hpo work` from the job script (one job per GPU), with the two variables
    exported into the job.

=== "Cluster without any route to the database (fallback)"

    Only if the cluster's nodes cannot reach the hosted database. Give the cluster whole
    studies of its own, so nobody else works on them: run a Postgres on the cluster,
    create only some rounds there, and the others on the hosted database. Afterwards,
    bring the cluster's database dump and run folders home and merge the studies with
    `optuna.copy_study`. Nothing is lost, because studies are independent by design.
    *(Round selection on `create` and a merge script are not built.)*

Before its first trial, a worker checks the database, both commits, the campaign file's
hash and a clean tree. If something is wrong, it says what and exits with code 2 without
using the GPU.

## 4. Watch it

```bash
uv run dr-hpo status campaigns/pipelines.py
```

```text
study                                     complete    pruned   running   waiting      fail withdrawn     best   cell h
c1.search.state.r0                              14         5         1         0         0         0    1.284    10.20
c1.search.state.r1                              13         6         1         0         1         0    1.197     9.85

gpu                                          cells     hours    h/cell
NVIDIA GeForce RTX 4060 Ti                      61    18.300     0.300
```

(Invented numbers.) `withdrawn` counts trials that gave way because another worker took
the study's last slot at the same moment; they ran nothing. For plots:

```bash
uvx --with "psycopg[binary]" optuna-dashboard "$HPO_STORAGE_URL"
```

## 5. Stop it

| You want to | Do |
|---|---|
| Stop everywhere after the current trials | `uv run dr-hpo pause <campaign>`; undo with `resume` |
| Stop one worker after its current trial | `kill <pid>` once (SIGTERM or Ctrl-C) |
| Stop one worker now | `kill <pid>` twice; its trial is retried by someone else |

Closing the laptop or losing a Colab session is also safe. It costs at most one trial per worker.

## 6. When something goes wrong

Start with `dr-hpo status`, then the worker's output, then the cell's `child.log`.

| You see | It means | Do |
|---|---|---|
| A trial stays `running`, its machine is gone | Not yet declared dead | Nothing. After the grace period the next worker to choose a study fails it and queues it again, once. |
| `refused: … tree is dirty` or `… commit differs` | This checkout is not the campaign's | `git checkout` the commit it prints |
| `refused: host … is remote: add ?sslmode=require` | The URL has no TLS | Fix `HPO_STORAGE_URL` |
| `stopped: 3 failed trials in a row` | Probably a bug, not bad luck | Read `child.log`. If the code must change, start a new campaign. |
| A trial failed with `episode_rule is 'all_finished'` | The record counts restarted episodes | The cell must use the current evaluator (one episode per car) |
| `heartbeat of trial … failed, will retry` | The database did not answer once | Nothing, unless it repeats for longer than the grace period |
| The worker exits with a database error | The database was unreachable during a report | Start the worker again; its trial is retried |

## 7. Choose the winners and run the finals *(not built)*

When `status` shows every study complete:

```bash
uv run dr-hpo select campaigns/pipelines.py         # writes campaigns/pipelines.selected.json
git add campaigns/pipelines.selected.json && git commit
uv run dr-hpo create campaigns/pipelines.py final   # 5 rounds × 5 seeds per pipeline
```

Now start workers as in step 3, after checking out the new commit. Final runs only start on
the GPU type named in the campaign.

This is the first time any fold is used as a test fold. If you change the search after
looking at these results, it is a new campaign and the old finals are exploratory.

## 8. Collect the results *(not built)*

```bash
uv run dr-hpo collect campaigns/pipelines.py
```

It fails if a run is missing, a record has no provenance, or a scored track was used in
training. Otherwise it writes `runs/<campaign>/results.parquet`: one row per pipeline,
round, seed and track. That table is the input of the statistics (ADR 0008).

## Add a pipeline

Write one function that trains on `cell.train_tracks`, evaluates on `cell.score_tracks`
and returns the `EvalRecord`. Add it to the campaign as a `Pipeline` with its search
space and baseline. Workers, retries and records need no change. The `Cell` it receives
holds no test-fold names, so it cannot leak them.
