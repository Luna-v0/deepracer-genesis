# Two-machine rehearsal (runbook)

!!! note "Not run yet"
    This is the acceptance test of the first campaign version. The local rehearsal
    (`tests/test_campaign_postgres.py`: three workers, one killed, real Postgres in
    Docker, fake cells) passes. This page is the next step: real cells on two machines.

One worker on this PC and one on the lab's LCC machine, both pointing at one Postgres,
run a **small real campaign**: a few short state-policy trials. We watch it with
`show_status(CAMPAIGN)` and optuna-dashboard, kill one worker on purpose, and read off the
GPU-hours per cell on each machine to size the real campaign.

Code layout: [How the campaign code is organised](campaign-code.md). Worker guide:
[Distributed HPO](distributed-hpo.md).

## 0. What must exist before the day

1. **The campaign commit.** Both repos committed and pushed: genesis with the campaign
   package, and studies with `campaigns/rehearsal_state.py` (below) pinned to that genesis
   commit. Write the two SHAs down; both machines must check out exactly these.
2. **A real state `run_cell`.** The campaign file needs a function that trains a state
   policy on `cell.train_tracks` and evaluates on `cell.score_tracks`. A sketch, to be
   finished in studies (work package W7 of the [plan](../decisions/0009-implementation-plan.md)):

    ```python
    # deepracer-studies/campaigns/rehearsal_state.py
    from pathlib import Path

    from deepracer_genesis.campaign.definition import Campaign
    from deepracer_genesis.campaign.definition import Method
    from deepracer_genesis.campaign.worker import run_worker
    from deepracer_genesis.experiment import run
    from deepracer_genesis.experiment.stages import (
        PPO, Evaluation, FeatureEnvironment, VectorPolicy)

    def run_state_cell(cell):
        pipe = (FeatureEnvironment(num_envs=1024, tracks=cell.train_tracks)
                >> VectorPolicy(keys=("state",))
                >> PPO(lr=cell.hp["lr"], entropy_coef=cell.hp["entropy_coef"])
                >> Evaluation(real_tracks=cell.score_tracks))
        spec = pipe.build(seed=cell.seed, total_env_steps=cell.steps,
                          eval_every_steps=cell.steps // 2, group="rehearsal")
        return run(spec, root=str(cell.root))

    CAMPAIGN = Campaign(
        name="rehearsal-2026-12",
        methods={"state": Method(
            run_cell=run_state_cell,
            space={"lr": {"type": "float", "low": 5e-5, "high": 1e-3, "log": True},
                   "entropy_coef": {"type": "float", "low": 1e-3, "high": 1e-2,
                                    "log": True}},
            baseline={"lr": 3e-4, "entropy_coef": 5e-3})},
        tracks=("Albert", "Aragon", "Austin", "Belille", "Bowtie_track",
                "Canada_Training", "China_track", "H_track", "Monaco", "Singapore"),
        rounds=(0, 1),              # two studies, so both machines have work
        inner_folds=2,
        trials_per_study=4,         # 8 trials, 16 cells in all
        search_steps=1_000_000,
        trial_timeout_s=2 * 3600,
        pruner_startup_trials=2,
        heartbeat_interval_s=30,
        grace_period_s=180,         # a killed worker's trial is retried after ~3 min
    )
    ```

    `rehearsal_state.py` ends with the main guard below.

    ```python
    if __name__ == "__main__":
        run_worker(CAMPAIGN, config_file=Path(__file__))
    ```

    The record must come from the current evaluator (`episode_rule: first_per_env`):
    the score refuses records that count restarts.
3. **A Postgres both machines can reach** (next section), and its password in your
   password manager, never in a file in a repo.

## 1. Where the Postgres lives for this test

Every worker uses the same `HPO_STORAGE_URL`. A remote host must use TLS
(`sslmode=require` in the URL, or a stricter mode).

**Check reachability from the LCC first.** On the LCC:

```bash
timeout 5 bash -c '</dev/tcp/<host>/<port>' && echo reachable || echo blocked
```

=== "A: this PC, over the lab network or VPN"

    Works if the LCC can open a TCP connection to this PC (same lab network or VPN).
    Postgres in Docker, TLS with a throwaway self-signed certificate:

    ```bash
    mkdir -p ~/hpo-rehearsal-db && cd ~/hpo-rehearsal-db
    openssl req -new -x509 -days 30 -nodes -subj "/CN=hpo-rehearsal" \
        -keyout server.key -out server.crt
    sudo chown 999:999 server.key server.crt && sudo chmod 600 server.key  # postgres uid
    read -rs PGPASSWORD && export PGPASSWORD
    docker run -d --name hpo-rehearsal \
        -e POSTGRES_USER=hpo -e POSTGRES_DB=hpo -e POSTGRES_PASSWORD="$PGPASSWORD" \
        -p <this PC's lab/VPN IP>:5432:5432 \
        -v "$PWD/server.crt:/etc/ssl/hpo/server.crt:ro" \
        -v "$PWD/server.key:/etc/ssl/hpo/server.key:ro" \
        postgres:16 -c ssl=on \
        -c ssl_cert_file=/etc/ssl/hpo/server.crt -c ssl_key_file=/etc/ssl/hpo/server.key
    ```

    Bind to the lab/VPN address only, not `0.0.0.0`. Open port 5432 in this PC's
    firewall for the LCC's address only. `sslmode=require` encrypts but does not check
    the certificate; acceptable for a 30-day rehearsal database, not for the campaign.

=== "B: a free or managed instance"

    Use this if the LCC cannot reach this PC, or to rehearse the hosted setup the
    campaign will use (owner's decision of 2026-12-21: hosted Postgres, e.g. Azure
    Database for PostgreSQL with cloud credits). Free tiers (Neon, Supabase, Aiven) are
    enough for a rehearsal: the database holds a few hundred rows. TLS is on by default.
    Check that the lab firewall lets the LCC out to port 5432; some block it.

    Create a database `hpo` and a user `hpo`; give the user only that database.

Then, on **both** machines:

```bash
read -rs PGPASSWORD && export PGPASSWORD      # typed, never stored in a file
export HPO_STORAGE_URL='postgresql+psycopg://hpo@<host>:5432/hpo?sslmode=require'
```

## 2. Prepare each machine

=== "This PC"

    ```bash
    cd ~/.SecretProjects/deepracer-studies
    git fetch && git checkout <studies SHA>      # pins genesis to <genesis SHA>
    uv sync                                      # studies depends on genesis[hpo];
                                                 # in a genesis checkout: uv sync --extra hpo
    uv run python -c "import optuna, psycopg"    # the hpo extra is installed
    git status --short                           # must print nothing
    nvidia-smi --query-gpu=name,memory.used --format=csv   # the GPU is free
    ```

=== "LCC"

    ```bash
    git clone git@github.com:Luna-v0/deepracer-studies && cd deepracer-studies
    git checkout <studies SHA>
    uv sync                                      # as on this PC
    uv run python -c "import optuna, psycopg"
    git status --short                           # must print nothing
    nvidia-smi --query-gpu=name,memory.used --format=csv
    ```

    If jobs go through Slurm, wrap step 3's campaign script in the job script; the
    environment variables must be exported into the job.

## 3. Run

Start one worker on each machine from the studies checkout. The workers register
both studies and their baselines automatically.

```bash
# this PC
CUDA_VISIBLE_DEVICES=0 uv run campaigns/rehearsal_state.py 2>&1 | tee pc-gpu0.log
# LCC
CUDA_VISIBLE_DEVICES=0 uv run campaigns/rehearsal_state.py 2>&1 | tee lcc-gpu0.log
```

Run folders go to `runs/campaigns/rehearsal-2026-12/<host>-<pid>/` on each machine.

### The kill drill

When the PC worker is in the middle of a cell (its log shows a trial started and
`show_status(CAMPAIGN)` shows 1 running), kill it hard:

```bash
kill -KILL <worker-pid>
```

The cell process exits when its worker dies. Check `nvidia-smi` for the
released GPU. After the grace period (180 s), the LCC worker marks the trial failed and
retries the same parameters. Restarting the PC worker gives it a new PID.

## 4. What to watch

From a notebook in the studies checkout, run this cell as needed.

```python
from campaigns.rehearsal_state import CAMPAIGN
from deepracer_genesis.campaign.report import show_status

show_status(CAMPAIGN)
```

The second table is the measurement: cells, wall-clock hours and hours per cell for each
GPU name. One worker per GPU, so wall-clock hours are GPU-hours.

For plots and per-trial attributes (cells, worker, GPU), on this PC:

```bash
uvx --with "psycopg[binary]" optuna-dashboard "$HPO_STORAGE_URL"   # http://127.0.0.1:8080
```

## 5. Pass or fail

Pass when all of these hold. The script below checks the first four.

| # | Criterion |
|---|---|
| 1 | Every study has exactly `trials_per_study` (4) complete or pruned trials; none running or waiting at the end. |
| 2 | No duplicate trials: the finished trials of a study have distinct parameters, and no cell folder appears twice. |
| 3 | The killed trial is `FAIL`, and exactly one later trial carries `failed_trial = <its number>`, with the same parameters, finished. |
| 4 | Both machines finished cells: the cell summaries name both GPUs (from each record's provenance) with their seconds. |
| 5 | Both workers exited with code 0 (`nothing left to do`); no worker stopped on `3 failed trials in a row`. |
| 6 | No GPU process is left on either machine. |

```bash
uv run python - <<'EOF'
import os, optuna
from optuna.trial import TrialState as S
storage = os.environ["HPO_STORAGE_URL"]
names = [n for n in optuna.get_all_study_names(storage) if n.startswith("rehearsal-2026-12.")]
gpus, dirs = {}, []
for name in names:
    trials = optuna.load_study(study_name=name, storage=storage).trials
    done = [t for t in trials if t.state in (S.COMPLETE, S.PRUNED)]
    assert len(done) == 4, (name, len(done))
    assert not [t for t in trials if t.state in (S.RUNNING, S.WAITING)], name
    params = [tuple(sorted(t.params.items())) for t in done]
    assert len(set(params)) == len(params), name
    for t in trials:
        if t.state == S.FAIL and not t.user_attrs.get("withdrawn"):
            retry = [r for r in trials if r.system_attrs.get("failed_trial") == t.number]
            print(f"{name}: trial {t.number} failed ({t.user_attrs.get('error', 'no heartbeat')});"
                  f" retried as {[r.number for r in retry]}")
    for t in done:
        for cell in t.user_attrs["cells"]:
            dirs.append((cell["worker"], cell["run_dir"]))
            g = gpus.setdefault(cell["gpu"], [0, 0.0]); g[0] += 1; g[1] += cell["seconds"] / 3600
assert len(set(dirs)) == len(dirs)
for gpu, (n, h) in gpus.items():
    print(f"{gpu}: {n} cells, {h:.2f} h, {h / n:.3f} h per cell")
EOF
```

Fail, and keep the logs, when any criterion fails. Most likely causes: a different commit
on one machine (the worker refuses and prints both SHAs), the LCC cannot reach the
database, or a cell record without `first_per_env` (the trial fails with that message).

## 6. Clean up

If trials are still running, pause the campaign in the notebook.

```python
from deepracer_genesis.campaign.studies import pause

pause(CAMPAIGN)
```

- **Database, option A:** `docker rm -f hpo-rehearsal && sudo rm -rf ~/hpo-rehearsal-db`,
  close port 5432 in the firewall again.
- **Database, option B:** delete the instance (or at least the `hpo` database) in the
  provider's console, and the user.
- **Both machines:** `unset PGPASSWORD HPO_STORAGE_URL`; keep the logs and the status
  output with the measurement; delete `runs/campaigns/rehearsal-2026-12/` when the
  hours are copied (its numbers are never reported).
