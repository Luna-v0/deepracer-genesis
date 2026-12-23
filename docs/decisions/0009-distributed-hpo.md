# 0009 — Distributed HPO: one Optuna database, one worker command

- Status: **accepted in part**. A first version is built (see the revision below);
  the rest is still proposed.
- Date: 2026-12-21 (proposal), revised 2026-12-21 (owner's decisions, first version)
- How it will be used: [Distributed HPO guide](../guides/distributed-hpo.md)
- Rehearsal and work packages: [implementation plan](0009-implementation-plan.md)

## Revision of 2026-12-21: the owner's decisions and the first version

The owner reviewed the proposal and changed four things. Where the sections below
disagree with this one, this one wins; the sections are kept for their reasoning.

**1. Hosted Postgres, not the home machine.** Every worker uses the same
`HPO_STORAGE_URL`, read from the environment; the password comes from `PGPASSWORD` (or
the URL from the environment), never from a file. A remote host must use TLS
(`sslmode=require` or stricter); `dr-hpo` refuses otherwise. No SSH tunnels, no
Tailscale: section 5 is replaced. The "cluster without a route" fallback (its own
Postgres for whole studies, merged with `optuna.copy_study`) stays as a documented
option only.

**2. An optional subpackage, `deepracer_genesis/campaign/`.** Not a new repo. Its
third-party dependencies (`optuna>=4.9`, `psycopg[binary]`) are only in the `hpo` extra.
Nothing else in `deepracer_genesis` imports it, and it imports only public names of the
rest; `tests/test_campaign_boundary.py` fails otherwise. Dependencies point one way:
campaign → core.

Named `campaign`, not `hpo`, because:

- the unit it manages is the campaign of this ADR (search now, final runs next), not
  one hyperparameter search;
- `hpo` already names `HPOSearch`, the `hpo` extra and `guides/hpo.md`, which are the
  old single-machine search; a second `hpo` would make "which HPO?" a daily question.

The command keeps the short name `dr-hpo`.

**3. Start simple: Optuna's machinery wherever it exists.** The first version uses
`RDBStorage(heartbeat_interval, grace_period, heartbeat_stale_trial_callback=RetryHeartbeatStaleTrialCallback(max_retry=1))`
(`RetryFailedTrialCallback` and `failed_trial_callback` are the names deprecated in
Optuna 4.9), `TPESampler(constant_liar=True)`, `MedianPruner`, `load_if_exists`,
`enqueue_trial` for the baseline and `study.optimize(..., n_trials=1, catch=...)`.
Our own code is only where Optuna has nothing:

| Ours | Why Optuna does not cover it |
|---|---|
| Fold plan: round r hides fold r, inner folds r+1, r+2 | Protocol, not a library concern |
| Study names; the code-version check (two SHAs and the campaign file hash stored as study user attributes; dirty tree or mismatch refused) | Provenance of our runs |
| One child process **per cell**, killed at the trial's time limit | CUDA OOM aborts the process; a hung training keeps beating from its thread |
| Pick the open study with the fewest trials, and an exact cap | `MaxTrialsCallback` stops the calling loop only after a trial ends, so concurrent workers can still exceed the cap; each worker checks, right after `ask`, that its trial is among the first *cap* live ones, and a later one gives way |
| Heartbeat that survives one failed beat; reaping every study | The two Optuna behaviours below |

*One child per cell rather than per trial:* the parent then owns every database call
(ask, report, prune, tell) and the child needs no database at all. Crash isolation is the
same, and the trial's time limit is enforced across its cells.

The two Optuna findings of section 6 were checked again against the installed Optuna
4.9.0, on a throwaway SQLite study, before writing any workaround. Both still hold:
a single exception in `record_heartbeat` ends `HeartbeatThread` (`storages/_heartbeat.py`,
`_record_heartbeat` has no `try`), and `fail_stale_trials` runs only for the study being
asked (`study/_optimize.py`, `_run_trial`). So `CampaignStorage.record_heartbeat` logs a
failed beat and carries on, and the worker reaps every study before choosing one.

**4. What was cut from the first version** (listed as not built in the guide): `select`,
`create … final`, `collect`, the GPU-hour cap, `min_vram_gib`, `--stop-after`, `rsync`
of run folders, surviving a database outage inside a trial (the worker exits and its
trial is retried), and the launch and Slurm scripts in studies. `HPOSearch` and
`runpod_optuna/` are not deleted yet: that waits for the two-machine rehearsal
([runbook](../guides/campaign-rehearsal.md)) and the owner's OK.

**Evaluator:** the blocking item of [Consequences](#consequences) is resolved on `dev`
(commit `2f0de37`): the evaluator scores one episode per environment and records
`episode_rule: first_per_env`. The campaign's score refuses any record without it.

## Context

The results reported in the dissertation will come from one campaign: search the
hyperparameters of each pipeline with cross-validation over tracks, then train the
winners with several seeds. It must run on machines that come and go: the local
RTX 4060 Ti, a university cluster we have not seen yet, and Colab.

The proposal (`proposal.typ`, 2026-12-07 text) fixes the protocol:

| Commitment | Line |
|---|---|
| Five folds. In each of five rounds one fold is set aside; the policies are trained **and their hyperparameters chosen** on the other four. The fold set aside scores the result. | 1896 |
| Neither a training run **nor its hyperparameter search** has used the fold it is reported on. | 174 |
| There is no held-out set in simulation. The two printed tracks are for the car only. | 1896 |
| The search ranks by the HPO score: mean over validation tracks of `speed / (1 + 10 · halt rate)`. | 531–554 |
| The comparison itself uses clean lap completion, not the HPO score. | 174 |
| Five independent seeds per final condition; 64 episodes per track, **one per environment**. | 1905, 554 |
| 35M environment steps per training, and the same number of trials for every pipeline. | 151, 156 |

The text never gives the number of trials. The code does not implement this protocol yet:

- `HPOSearch` (`experiment/cv.py`) gives every trial all five folds. Its winner has
  therefore seen every track, and no simulated track is left to report on.
- It maximises clean lap completion, not the HPO score.
- The evaluator counts restarted episodes, so environments that fail early are
  counted several times (see [Consequences](#consequences)).
- Every live study uses SQLite, which cannot be shared between machines.

## Decision

### 1. Vocabulary

| Word | Meaning |
|---|---|
| **campaign** | One Python file that says what is compared: pipelines, search spaces, tracks, budgets. |
| **round** | One of the five outer turns. Round `r` sets fold `r` aside as its **test fold**. |
| **cell** | One training plus its evaluation. The unit of GPU work. |
| **trial** | One hyperparameter configuration tried in one round: `inner folds × search seeds` cells. |
| **study** | One Optuna study = one pipeline in one round. Five per pipeline, all in one database. |
| **final run** | One cell with the round's winner, trained on all four other folds and scored on the test fold. |

There is only one track split to understand. The inner folds of round `r` are simply
the other four folds, taken in the order `r+1, r+2, …`:

```text
round 0:   F0 = test    (the search never receives these names)
  trial, cell 1:   train F2 F3 F4     score F1
  trial, cell 2:   train F1 F3 F4     score F2
  final run:       train F1 F2 F3 F4  score F0      × 5 seeds
```

### 2. One trial, from ask to stored record

```text
 any machine: dr-hpo work                                    home machine
┌───────────────────────────────────────────────┐       ┌───────────────────┐
│ WORKER (parent, no GPU memory)                │       │ Postgres          │
│ 1 check: clean tree, pinned SHAs, GPU memory  │◄─────►│  studies          │
│ 2 pick the unfinished study with fewest trials│       │  trials + values  │
│ 3 start one child process ──────────┐         │       │  heartbeats       │
│                                     ▼         │       │                   │
│   CHILD (owns the GPU, one trial, then exits) │       │                   │
│   4 ask: Optuna proposes the parameters       │◄─────►│                   │
│   5 for each inner fold:                      │       │                   │
│       train → evaluate → eval_record.json     │       │                   │
│       report the running mean; maybe prune    │──────►│                   │
│   6 tell: value, cell summaries, provenance   │──────►│                   │
│ 7 copy the run folders home                   │──────►│ artefact folder   │
│ 8 back to 1, until nothing is left            │       │                   │
└───────────────────────────────────────────────┘       └───────────────────┘
```

Workers never talk to each other. Postgres is the only shared state.

- **Objective:** mean HPO score over the inner folds.
- **Pruning:** after the first inner fold, a trial below the median of the completed
  trials *at that same fold* stops (`MedianPruner`, 10 start-up trials). Folds differ in
  difficulty, so every trial of a study visits them in the same order.
- **One child per trial**, because a CUDA out-of-memory aborts the whole process
  (`rsl_backend.py:826-830`). The parent survives, and it also kills a trial that
  exceeds the campaign's time limit. That matters because a hung training keeps sending
  heartbeats: they come from a separate thread.
- **Final runs use the same machinery.** The 25 (round, seed) pairs are queued with
  Optuna's `enqueue_trial` in a study called `final`. Workers take them like any other
  trial, with the same heartbeats, retries and records.

### 3. Where the code lives

ADR 0001's rule applies: library in genesis, drivers in studies.

| Place | Contents |
|---|---|
| genesis `deepracer_genesis/campaign/` (optional, `hpo` extra) | Pure core: `plan.py`, `definition.py`, `naming.py`, `scoring.py`, `selection.py`, `version.py`. Shell: `files.py`, `storage.py`, `studies.py`, `child.py`, `trial.py`, `worker.py`, `cli.py`. Map: [how the campaign code is organised](../guides/campaign-code.md) |
| studies `campaigns/<name>.py` | The campaign: pipelines, search spaces, budgets. No loops. |
| studies `campaigns/launch.sh` | Starts one `dr-hpo work` per GPU slot on this machine. A Slurm job calls the same command. |

What happens to the existing code, judged on clarity:

| Code | Verdict | Why |
|---|---|---|
| `cv.py`: `build_folds`, track guards, `suggest_value`, axis whitelist | **Reuse** | Small, pure, tested. |
| `cv.py`: `KFoldExperiment` | **Keep** for fixed-configuration grids | Good at that. It is not nested, so it does not host the campaign. |
| `cv.py`: `HPOSearch`, the search branch of `run_ablation` | **Delete** after the rehearsal | Two ways to run a search is one too many, and this one has the defects listed below. |
| studies `dr_optimization/kfold.py` | **Delete**, import genesis | A diverged 660-line copy of `cv.py`. |
| `hpo_prelim.py`, `fulldr_hpo.py` | **Freeze** with a header | They document the preliminary results. We take three ideas: a child per trial, stop after three failures in a row, a kernel cache per slot. `score()` moves to genesis. |
| `runpod_optuna/` (about 3,400 lines) | **Delete** after the rehearsal | It only ever ran a mock, and most of it rents RunPod machines. We take two ideas: refuse SQLite, finish the current trial on SIGTERM. |

Defects in `HPOSearch.tune`, so nobody copies them:

- A run that dies during its evaluation leaves a record with an empty `holdout`, which
  the resume check accepts as finished (`cv.py:436-453`). Three stored runs are
  in this state. The scoring then raises `ValueError`, which
  is not caught, and the worker stops.
- The sampler seed is fixed (`cv.py:1067`), so parallel workers draw the same start-up
  configurations.
- Folds are reported from step 0 (`cv.py:1103`), so Hyperband cannot prune after the
  first fold.

### 4. Storage

Optuna's `RDBStorage` on Postgres, with the `psycopg` driver. The URL comes only from
`HPO_STORAGE_URL` and contains no password. The password comes from `PGPASSWORD`, which
the driver reads by itself, so a URL in a log is harmless. A SQLite URL is refused.

The sampler is `TPESampler(constant_liar=True)` without a seed. `constant_liar` makes TPE
count running trials, so parallel workers do not propose the same point
(`_tpe/sampler.py:596-605`). Many workers still weaken TPE, because each proposal knows
fewer results. Step 2 of the diagram limits this: eight workers on five studies means one
or two per study.

A search with asynchronous workers cannot be replayed. What is reproducible is each
**cell**, from its record.

### 5. Reaching the database

*Superseded by the revision above: a hosted Postgres reached directly over TLS. The
original reasoning follows.*

Postgres listens on `localhost` of the home machine and nowhere else. Every other machine
opens an SSH tunnel, so **the database is at `localhost:54329` everywhere** and
`HPO_STORAGE_URL` is the same string on every machine.

| Option | For | Against | Verdict |
|---|---|---|---|
| **SSH tunnel** | Standard; no new service; also carries `rsync` | The home machine must be reachable, or must dial out | **Chosen** |
| **Tailscale, userspace mode** | Reaches a machine behind NAT without root or a public address | Postgres clients cannot use its proxy directly | **Only as the path under SSH**, for Colab |
| **Managed Postgres** | No tunnel, always on | Another account; needs internet on every node; does not carry artefacts | **Fallback** if the tunnel test fails |

For the cluster, the home machine dials out to the login node (`ssh -R`) and each job
connects to the login node (`ssh -L`). Compute nodes then need no internet. If the
cluster allows neither, it runs its own Postgres on whole studies nobody else works on,
and `optuna.copy_study` merges them afterwards. Nothing is lost, because studies are
independent by design.

Optuna's gRPC proxy and journal-file storage were rejected: neither implements
heartbeats (`_grpc/client.py:46`, `journal/_storage.py:53`), so a killed trial would
stay "running" for ever.

### 6. Crashes

| Event | What happens | Work lost |
|---|---|---|
| Worker or machine dies | Its heartbeat stops. After 15 minutes the next worker to visit that study marks the trial failed and queues the same parameters again, once. | At most one trial |
| Training raises an exception | Trial marked failed, **not** retried; a new configuration takes its place. Three in a row stop the worker. | One trial |
| Trial hangs | The parent kills the child at the time limit; then as the first row. | One trial |
| Database unreachable under 15 minutes | Training continues, unless a report falls in the gap; then as the first row. | Usually none |
| Database unreachable for longer | The trial is retried elsewhere. The original stops at its next report, because Optuna refuses updates to a finished trial. No result counts twice. | At most one trial |

Two facts from Optuna's source shape this. Both were reproduced on a throwaway SQLite study.

- A **single** failed heartbeat ends the heartbeat thread (`_heartbeat.py:135-144`), and
  the healthy trial is later declared dead. Tunnels do drop, so `storage.py` overrides one
  method, `record_heartbeat`, to log a failed beat and carry on.
- Stale trials are found only when a worker asks **that** study for work
  (`_optimize.py:195`). The worker therefore calls `fail_stale_trials` on every study
  before deciding that nothing is left.

Finished cells are not shared between machines. A retried trial may repeat up to two
cells, and that costs less than a shared cache would cost in complexity.

### 7. Artefacts

The database alone is enough to choose winners: each trial stores its parameters, every
cell's per-track metrics, and the provenance. Run folders (median 148 MB in December's
runs) are copied home with `rsync` after each trial. A failed copy never fails the trial;
the next pass repeats it. Each worker writes under its own folder,
`runs/<campaign>/<host>-gpu<i>-slot<j>/`, so two processes never share one.

### 8. GPUs and memory

One worker owns one slot of one GPU, chosen with `CUDA_VISIBLE_DEVICES`.

**The search space must not depend on the machine.** Pruning a configuration because it
does not fit *this* card would make the result depend on which worker drew it. So the
number of environments is fixed per pipeline, the campaign states `min_vram_gib` for its
largest configuration, and a smaller card refuses to start.

| Pipeline type | Memory per worker | Workers on 16 GB |
|---|---|---|
| State | about 0.5 GB (measured) | 2; about 2× throughput (measured) |
| Camera, 128 envs, 1 frame | 3.7 GiB (memory model, ±13 %) | 1 until packing is measured |
| Camera, 128 envs, 4 frames | 8.3 GiB (memory model) | 1 |

Limits for other GPUs come from running `memory_probe.py` on them, not from a guess.

### 9. Provenance and leakage

- `dr-hpo create` stores the two git SHAs and a hash of the campaign file in each study.
  A worker whose tree is dirty, or whose SHAs or hash differ, refuses to start. The
  values come from the provenance block now being added to `eval_record.json`
  (`capture_provenance()`). Changing code mid-campaign means a new campaign name.
- A search cell is built from its training tracks and its scoring tracks. The test fold's
  names are **not in the object**, so a pipeline cannot leak them by accident.
- The same holds for everything trained inside a cell: a distillation teacher or a
  perception CNN may only see that cell's training tracks. The existing CNN corpus covers
  56 tracks and must be filtered per cell.
- The three reserved tracks (`reinvent_base`, `Oval_track`, `di_track`) are refused anywhere.
- Which checkpoint is scored is decided by evaluation on the *training* tracks, never on
  the tracks being scored.
- `dr-hpo select` writes the winners to `selected.json`. That file is committed before
  any final run exists.

### 10. Seeds and GPU types

The same seed does not give the same run on two machines: all 14 paired reruns diverged
(`proposal.typ:1347`). A seed is a label for a repetition, not a promise of equality.

- Search trials may run on any GPU. The GPU name is stored with each cell.
- Final runs that are compared with each other run on **one GPU type**, named in the
  campaign. Otherwise a hardware effect could pass for a pipeline effect.
- What is paired between pipelines is the evaluation: the same scenario bank per seed.

### 11. Budget stop

A campaign has a fixed number of trials per study and a cap in GPU-hours. Hours are
summed from the start and end times Optuna already stores, so there is no second ledger.
At the cap, workers finish their trial and stop. Because workers serve studies evenly,
every pipeline stops at nearly the same count, and `select` uses the first *T* finished
trials of every study, with one *T* for all.

## Alternatives

- **Flat cross-validation** (one study per pipeline, every trial on all five folds).
  Simpler, but the winner was chosen on the folds it is reported on. It contradicts
  lines 174 and 1896.
- **Full inner cross-validation** (four inner folds). Same protocol at twice the cost of two.
- **Hyperband over folds.** With so few steps it has one or two brackets, assigned by a
  hash of the trial number. The median rule can be explained in one sentence.
- **A scheduler** (Ray Tune, a custom queue). Optuna already hands out trials safely.

## Consequences

- A new pipeline is one function, `run_cell(cell) -> EvalRecord`. A new machine is one command.
- The database becomes a single point of failure (hosted, per the revision, rather than the
  home machine). The provider's backups, or an hourly `pg_dump`, limit the damage.
- **The evaluator must be fixed first.** It counts every episode that ends in the window,
  including restarts: a median of 1.17 per environment, and up to 75. The protocol counts
  one per environment. On 80 stored state evaluations, mean clean completion is 0.524 as
  recorded and 0.575 with first episodes only. That 0.05 gap is as large as the
  proposal's minimum practical effect.
- `early_stop` is not part of a run's identity, so an early-stopped run and a full one can
  share a folder. Search and final runs therefore use separate roots.

## Decisions for the user

Costs are for the 4060 Ti, from the measured hours per run in the 2026-12-20 budget
report: 0.10 h (state) and 1.01 h (camera) with early stopping, 0.28 h and 3.2 h at 35M.
Median pruning at two folds keeps about 78 % of the cells (simulated, not measured).
Decoupled and distilled cells have never been timed; the camera figure stands in for them.

| Per pipeline condition | State | Camera | Camera days on 4 GPUs |
|---|---:|---:|---:|
| 30 trials × 1 inner fold + 25 final runs | 22 h | 232 h | 2.4 |
| **30 trials × 2 inner folds + 25 final runs** | **30 h** | **316 h** | **3.3** |
| 60 trials × 2 inner folds + 25 final runs | 54 h | 553 h | 5.8 |

1. **Nested search, as the proposal says?** Recommended: yes. The earlier budget tables
   assumed flat cross-validation, so they do not apply. Flat would need lines 174 and
   1896 rewritten.
2. **How much to run by 10–25 January?** Three pipelines at one network size cost about
   950 GPU-h, or 10 days on four GPUs. Both sizes plus the fixed-encoder control make nine
   conditions: about 2,850 GPU-h, or 30 days. Recommended: 30 trials, one size first, the
   rest only if the cluster is large enough.
3. **Fixed 35M or early stopping (Q6)?** Recommended: early stopping in the search, fixed
   35M for final runs. This table assumes it.
4. **Five seeds per round (25 runs per condition) or five in total?** The text allows both
   readings. Recommended: 25. With five, seed and test fold are confounded. It would save
   about 64 of the 80 camera GPU-hours.
5. **HPO score or clean completion as the search objective?** Recommended: the HPO score,
   as written. On 14 state configurations both chose the same winner (rank correlation
   0.93), so little depends on it.
6. **59 or 55 tracks in the pool?** The code has 59; line 1896 says 55. The difference
   matches the four former evaluation tracks. Recommended: 59, and correct the text.
7. **Where does Postgres live, and which cluster access exists (Q4)?** *Decided
   2026-12-21: hosted Postgres with TLS.* Originally recommended: the home machine. Needed from the professor: GPU models, Slurm or plain SSH, whether the
   login node allows a forwarded port, and whether jobs may SSH to it.
8. **Delete `runpod_optuna/` and `HPOSearch` after the rehearsal?** Recommended: yes. Git
   keeps them.

Questions a test can answer (inner folds and seeds for camera runs, which checkpoint to
score, GPU-type effect, tunnel reliability) are tests T1–T5 in the
[implementation plan](0009-implementation-plan.md).

## 2026-12-22 amendment

A campaign is defined and started from one Python file. Its main guard calls
`run_worker(CAMPAIGN, config_file=Path(__file__))`, which creates missing studies
and verifies their code version before taking trials. Status, pause and resume
are Python functions.

The campaign package calls each compared way to build a driver a **method**.
Optuna study names retain their existing format and values.
