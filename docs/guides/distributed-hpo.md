# Distributed HPO across machines

!!! warning "Proposal: these commands do not exist yet"
    This page describes the workflow of [ADR 0009](../decisions/0009-distributed-hpo.md)
    as it will read once built. It is here so the design can be judged by how it is used.

A **campaign** is a Python file in the studies repo. A **worker** is one command that takes
the next trial from a shared Postgres database, runs it, stores the result, and repeats.
Start as many workers as you have GPUs, wherever they are. To stop, stop the workers.
Nothing else needs to be told.

All commands run from the `deepracer-studies` checkout:

| Command | What it does |
|---|---|
| `uv run dr-hpo create <campaign> search` | Register the studies (once) |
| `uv run dr-hpo work <campaign>` | Run trials until none are left |
| `uv run dr-hpo status <campaign>` | Progress, failures, GPU-hours |
| `uv run dr-hpo pause <campaign>` / `resume` | Stop or restart handing out trials |
| `uv run dr-hpo select <campaign>` | Write the winners to `selected.json` |
| `uv run dr-hpo create <campaign> final` | Queue the final runs |
| `uv run dr-hpo collect <campaign>` | Check completeness, write one results table |

## 1. Start the database (once, on the home machine)

Choose a password, keep it in your password manager, and never write it to a file in a repo.

```bash
read -rs PGPASSWORD && export PGPASSWORD
export HPO_STORAGE_URL="postgresql+psycopg://hpo@localhost:54329/hpo"

campaigns/ops/start_db.sh       # Postgres in Docker, on localhost only, with an hourly dump
```

Every machine uses these same two variables with the same values. If the machine is not
the home machine, a tunnel makes `localhost:54329` lead there.

## 2. Create the campaign (once)

Pin genesis to a commit in `pyproject.toml`, commit both repos, and then:

```bash
uv run dr-hpo create campaigns/pipelines.py search
```

This stores the two commit SHAs. A worker running other code, or uncommitted code, will refuse
to start. **Changed the code? Give the campaign a new name.** Results from two versions are
never mixed.

## 3. Start workers

=== "This machine"

    ```bash
    campaigns/launch.sh campaigns/pipelines.py        # one worker per GPU
    campaigns/launch.sh campaigns/pipelines.py 2      # two per GPU (state pipelines)
    ```

    Workers run in the background. Logs are in `runs/<campaign>/<worker>/worker.log`.

=== "Colab"

    Store `PGPASSWORD`, `TS_AUTHKEY` (Tailscale) and `HPO_SSH_KEY` as Colab **secrets**.

    ```bash
    git clone https://github.com/Luna-v0/deepracer-studies && cd deepracer-studies
    git checkout <the campaign's commit> && uv sync
    campaigns/ops/tunnel_colab.sh          # localhost:54329 now leads home
    uv run dr-hpo work campaigns/pipelines.py --stop-after 10h
    ```

    `--stop-after` stops *starting* trials early enough for the last one to finish.

=== "Cluster"

    On the **home machine**, keep a connection open to the cluster's login node:

    ```bash
    campaigns/ops/tunnel_cluster.sh <user>@<login-node>
    ```

    On the **cluster**, check out the campaign's commit, run `uv sync` on a node with
    internet, and submit one job per GPU:

    ```bash
    sbatch --array=1-8 campaigns/worker.sbatch campaigns/pipelines.py
    ```

    The job connects to the login node and starts the same `dr-hpo work`. Compute nodes
    need no internet. Without Slurm, run `launch.sh` on each machine instead.

=== "Cluster without any route home"

    Give the cluster whole studies of its own, so nobody else works on them:

    ```bash
    campaigns/ops/start_db.sh                                       # on the cluster
    uv run dr-hpo create campaigns/pipelines.py search --rounds 3,4
    sbatch --array=1-8 campaigns/worker.sbatch campaigns/pipelines.py
    ```

    At home, create only `--rounds 0,1,2`. When the cluster is done, bring its database
    dump and run folders home and run `campaigns/ops/merge_db.sh <dump>`. It copies the
    studies with `optuna.copy_study`.

Before its first trial, a worker checks the database, both commits, a clean tree and the
GPU's memory. If something is wrong, it says what and exits without using the GPU.

## 4. Watch it

```bash
uv run dr-hpo status campaigns/pipelines.py
```

```text
search   pipeline     round   done  pruned  running  failed    best
         end_to_end   0         14       5        1       0   1.284
         end_to_end   1         13       6        1       1   1.197
         ...
GPU-hours 212 of 950     workers 6     oldest heartbeat 41 s
```

(Invented numbers.) For plots, open Optuna's dashboard on the home machine:

```bash
uvx --with "psycopg[binary]" optuna-dashboard "$HPO_STORAGE_URL"
```

## 5. Stop it

| You want to | Do |
|---|---|
| Stop everywhere after the current trials | `uv run dr-hpo pause <campaign>`; undo with `resume` |
| Stop one worker after its current trial | `kill <pid>` once, or `scancel --signal=TERM <job>` |
| Stop one worker now | `kill <pid>` twice; its trial is retried by someone else |

Closing the laptop or losing a Colab session is also safe. It costs at most one trial per worker.

## 6. When something goes wrong

Start with `dr-hpo status`, then the worker's log.

| You see | It means | Do |
|---|---|---|
| A trial stays `running`, its machine is gone | Not yet declared dead | Nothing. After 15 minutes the next worker queues it again. |
| `refused: tree is dirty` or `commit differs` | This checkout is not the campaign's | `git checkout` the commit it prints |
| `refused: GPU has 15.6 GiB, campaign needs 20` | The card cannot run every configuration | Use another machine. Do not lower the limit: the search would then depend on the machine. |
| `stopped: 3 failures in a row` | Probably a bug, not bad luck | Read the log. If the code must change, start a new campaign. |
| `database unreachable, retrying` | Tunnel or home machine down | Restart the tunnel. The worker continues by itself. |
| The database is lost | | `campaigns/ops/restore_db.sh <dump>`, then start the workers again. At most one hour of results is missing; their run folders are still on disk. |

## 7. Choose the winners and run the finals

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

## 8. Collect the results

```bash
uv run dr-hpo collect campaigns/pipelines.py
```

It fails if a run is missing, a record has no provenance, or a scored track was used in
training. Otherwise it writes `runs/<campaign>/results.parquet`: one row per pipeline,
round, seed and track. That table is the input of the statistics (ADR 0008).

## Add a pipeline

Write one function in `campaigns/cells.py` that trains on `cell.train_tracks`, evaluates on
`cell.score_tracks` and returns the `EvalRecord`. Add it to the campaign with its search
space and baseline. Workers, retries and records need no change.
