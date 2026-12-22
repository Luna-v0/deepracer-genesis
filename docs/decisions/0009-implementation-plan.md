# 0009 — Implementation plan: rehearsal and work packages

- Status: **proposed**, companion of [ADR 0009](0009-distributed-hpo.md)
- Delete this page once the last package is merged.
- **2026-12-21:** W1–W5 are built in a simplified form, as `deepracer_genesis/campaign/`
  rather than `hpo/`, against a hosted Postgres instead of a tunnel (see the
  [ADR's revision](0009-distributed-hpo.md#revision-of-2026-12-21-the-owners-decisions-and-the-first-version)).
  W0 was already done on `dev`. The interfaces below are the original proposal; the
  built ones are in the [API page](../api/campaign.md). Steps 8 and 14 (tunnel) are
  replaced by the [two-machine rehearsal](../guides/campaign-rehearsal.md).

## C0: the dress rehearsal

C0 runs the whole path on the local 4060 Ti with tiny budgets. It uses the real five-fold
code, the real database and the real worker. Its numbers are never reported.

### Configuration

| | `c0_state` | `c0_camera` |
|---|---|---|
| Pool | 10 short tracks, five folds of 2 | same |
| Rounds run | 0 and 1 | 0 |
| Trials per study | 6 | 2 |
| Inner folds × search seeds | 2 × 1 | 2 × 1 |
| Pruner start-up trials | 2 | off |
| Environments | 1024 | 128, one frame |
| Steps per cell, evaluation every | 1M, 500k | 300k, 150k |
| Final runs | 2 rounds × 2 seeds | none |
| Workers | 2 on the one GPU | 1 |
| Heartbeat, grace period | 10 s, 60 s | 10 s, 60 s |
| Trial time limit | 15 min | 20 min |
| `min_vram_gib` | 2 | 6 |

### Time

Measured inputs: 23.7k steps/s (state, charts on), 3.1k steps/s (camera), 23 s final
evaluation, 15 s (state) and 36 s (camera) per scored track, about 2× throughput with two
state workers. Assumed: 60 s to build the simulator.

| Part | Cells | Seconds each | Wall time |
|---|---:|---:|---:|
| State search | 24 at most | 42 + 60 + 23 + 30 = 155 | 31 min, two workers |
| State final runs | 4 | 155 | 5 min, two workers |
| Camera search | 4 | 97 + 60 + 23 + 72 = 252 | 17 min |
| Drills below, mostly waiting | | | about 45 min (estimate) |

Total: **about 1 h 40 min**, of which 53 min is GPU work.

### Steps, pass criteria, and what each would catch

| # | Do | Pass when | Catches |
|---|---|---|---|
| 1 | `create`, then `work` with an uncommitted edit | The worker refuses and names the file | Unreproducible results |
| 2 | `work` from another commit | It refuses and prints both SHAs | Mixed code versions |
| 3 | `work` with `min_vram_gib` set to 24 | It refuses before using the GPU | Machine-dependent search |
| 4 | Run `c0_state` with two workers | At least 6 finished trials in each study; no two trials share parameters; a deliberately bad configuration, queued third, is pruned after its first fold | Duplicate sampling, broken pruning |
| 5 | Read every search record | No test-fold or reserved track in training or scoring | Leakage |
| 6 | Compare the trial value with one recomputed from `eval_record.json` | Equal to 1e-9 | Wrong objective, wrong folds |
| 7 | `kill -9` one worker **and its child** mid-cell | Within two minutes of the next ask the trial is failed and queued again with the same parameters | Broken heartbeat or retry |
| 8 | Stop Postgres for 30 s, then for 3 min | 30 s: no healthy trial is declared dead. 3 min: at most one trial per worker is retried and none counts twice | Heartbeat thread dying, duplicates |
| 9 | Send SIGTERM during a cell | The trial finishes, then the worker exits with code 0 | Lost work at a Slurm limit |
| 10 | Set the trial time limit to 60 s | The child is killed and the next trial starts | Hangs |
| 11 | Raise an error in three trials | The worker stops with a clear message | Burning GPU time on a bug |
| 12 | `select`, commit, `create final`, `work` | Exactly 4 final runs, each scored only on its test fold | Final-queue errors |
| 13 | Run `c0_camera` | Complete records; measured peak memory within the model ± 13 % | Rendering, memory limits |
| 14 | Repeat one trial through the SSH tunnel from a second checkout | Record in the database, folder copied home | Tunnel, copy step |
| 15 | Delete the database, restore the last dump | `status` shows the same counts | Useless backups |

Then **C0b**: one trial from Colab and one from the cluster, before the real campaign.

## Tests that settle open choices

| | Question | Test | Cost | What we know (exploratory) |
|---|---|---|---:|---|
| T1 | Are two inner folds and one seed enough? | 10 camera configurations × 2 folds × 2 seeds. Pick with each smaller design and measure the clean completion lost on the other cells. Keep the smallest design that loses under 0.05. | 40 GPU-h | State, 14 configurations × 3 seeds on one fold: ranking by one seed agrees with the other two at 0.85, 0.84 and 0.63. One seed looks enough for state. |
| T2 | Score the last checkpoint or the best one? | Re-score `model.pt` and `model_best.pt` of 20 stored state runs on their scored tracks | 2 GPU-h | On training tracks the best evaluation beats the last by 0.10 (median, 211 state runs) and 0.005 (44 camera runs). Part of that is noise: the best of several is biased upwards. |
| T3 | Does the GPU type shift results? | One state and one camera configuration, 5 seeds each, on two GPU types | 11 GPU-h | Same-seed reruns diverge between machines; whether the average moves is unknown. |
| T4 | Is the tunnel stable enough? | 24 h of dummy trials from Colab and the cluster. Pass: no healthy trial is declared dead. If it fails, use managed Postgres. | none | – |
| T5 | How many camera workers fit on one card? | 1, 2 and 3 workers for 10 min each | 0.5 GPU-h | The memory model allows 3 at 3.7 GiB; throughput is unmeasured. |

## Work packages

### Interfaces to lock first

Agree on these before any package starts. Everything else is private to its package.

```python
# deepracer_genesis/hpo/campaign.py
@dataclass(frozen=True)
class Cell:                       # one training + its evaluation
    pipeline: str
    round: int
    seed: int
    hp: Mapping[str, Any]
    train_tracks: tuple[str, ...]
    score_tracks: tuple[str, ...]
    steps: int
    early_stop: Mapping[str, Any] | None
    root: Path                    # this worker's output folder

@dataclass(frozen=True)
class Pipeline:
    space: Mapping[str, Any]      # accepted by cv.suggest_value
    baseline: Mapping[str, Any]   # queued as trial 0
    run_cell: Callable[[Cell], EvalRecord]

@dataclass(frozen=True)
class Campaign:
    name: str
    pipelines: Mapping[str, Pipeline]
    tracks: tuple[str, ...]
    reserved_tracks: tuple[str, ...]
    rounds: tuple[int, ...]       # (0, 1, 2, 3, 4)
    inner_folds: int
    search_seeds: tuple[int, ...]
    final_seeds: tuple[int, ...]
    trials_per_study: int
    search_steps: int
    final_steps: int
    early_stop: Mapping[str, Any] | None    # search only
    trial_timeout_h: float
    max_gpu_hours: float
    min_vram_gib: float
    final_gpu: str

def search_cells(campaign, pipeline, round, hp, root) -> tuple[Cell, ...]
def final_cell(campaign, pipeline, round, seed, hp, root) -> Cell

# deepracer_genesis/hpo/scoring.py
def hpo_score(holdout: Mapping[str, Mapping], tracks: Sequence[str]) -> float

# deepracer_genesis/hpo/storage.py
def open_storage() -> RDBStorage                # reads HPO_STORAGE_URL
def study_name(campaign: str, stage: str, pipeline: str, round: int | None) -> str

# deepracer_genesis/hpo/trial.py
def run_trial(trial: optuna.Trial, campaign: Campaign, pipeline: str,
              round: int, root: Path) -> float
```

Each trial stores `cells` (list of `{run_dir, spec_id, score, metrics_per_track,
gpu_seconds}`), `worker`, `gpu` and `provenance` as user attributes. Optuna copies them to
a retried trial, so `run_trial` **overwrites** them at the start and never appends.

### Packages

W1–W5 can run in parallel once the interfaces are agreed. Sizes are lines of code without tests.

| | Package | Files | Tests | Size | Needs |
|---|---|---|---|---:|---|
| W0 | Evaluator counts one episode per environment | genesis `experiment/evaluator.py` | Hand-made stream where one environment fails five times; old behaviour stays available for old records | 40 | run-record branch merged |
| W1 | Campaign and fold plan (pure) | genesis `hpo/campaign.py` | Every track is a test track in exactly one round; no search cell contains a test or reserved track; the plan is identical across processes | 180 | – |
| W2 | Score and completeness check | genesis `hpo/scoring.py`; `cv.default_finished_record` | The proposal's three worked examples (1.0, 0.67, 0.18); an empty `holdout` is not finished | 60 | – |
| W3 | Database access | genesis `hpo/storage.py`; `psycopg[binary]` added to the `hpo` extra with `uv add` | SQLite URL refused; a failed heartbeat is logged and the next one is sent; one Postgres test, skipped without a server | 90 | – |
| W4 | One trial | genesis `hpo/trial.py` | Fake `run_cell`: cell order, reported steps 1..n, pruning, attributes overwritten on retry | 120 | W1–W3 interfaces |
| W5 | Worker and commands `create`, `work`, `status`, `pause`, `resume` | genesis `hpo/worker.py`, `hpo/cli.py`; `[project.scripts] dr-hpo` | Each refusal; study choice; stop on SIGTERM, timeout, three failures and hour cap; a stale trial in an otherwise full study is still retried | 300 | W1–W3 interfaces |
| W6 | `select`, `create final`, `collect` | genesis `hpo/final.py`, `hpo/cli.py` | Refuses unfinished studies; first *T* finished trials only; creating the queue twice adds nothing; a failed final run is queued again | 150 | W4, W5 |
| W7 | Campaign files and launch | studies `campaigns/c0.py`, `campaigns/cells.py` (state, end-to-end), `launch.sh`, `worker.sbatch` | `search_cells` builds valid specs without a GPU | 250 | W1 |
| W8 | Database, tunnel, backup and Colab scripts | studies `campaigns/ops/` | `shellcheck`; C0 steps 8, 14 and 15 | 120 | – |
| **C0** | Rehearsal | | the table above | – | W0–W8 |
| W9 | Distilled and decoupled `run_cell` | studies `campaigns/cells.py` | The teacher and the CNN corpus contain only the cell's training tracks | 400 | C0; the P8 corpus collector |
| W10 | Checkpoint rule from T2 | genesis `experiment/rsl_backend.py` | Record names the scored checkpoint | 40 | T2 |
| W11 | Clean-up | Delete `HPOSearch`, studies `kfold.py`, `runpod_optuna/`; move notebooks to the new command; update `kfold-cv.md` and `hpo.md` | Full suites of both repos | −4,500 | C0; user's approval |

W5 and W6 both edit `cli.py`, so W6 starts after W5. Genesis packages merge before the
studies packages that use them. The final statistics (bootstrap over seeds) belong to
ADR 0008, not here.
