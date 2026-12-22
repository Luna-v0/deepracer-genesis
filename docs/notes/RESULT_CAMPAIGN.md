# RESULT — campaign package (distributed Optuna HPO), first version

Worktree `wt/campaign-pkg`, branch `feat/campaign-pkg`. Not committed, not pushed. No GPU
used (child tests and the Docker rehearsal run with fake cells; `CUDA_VISIBLE_DEVICES=""`).

## What was built

`deepracer_genesis/campaign/` (about 1,050 lines without blank lines and docstrings; 1,375
with), optional, behind the `hpo` extra. Named `campaign`, not `hpo`. The reasons are in
the ADR revision: it manages a campaign, not one search, and `hpo` already names
`HPOSearch`, the extra and `guides/hpo.md`. The command is still `dr-hpo`.

| Module | Kind | Contents |
|---|---|---|
| `plan.py` | pure | `FoldPlan` (reuses `cv.build_folds` and `cv.assert_no_reserved_units`), `Cell` (pipeline, hp, seed, steps, train_tracks, score_tracks, root: **no test-fold field**), `search_cells` |
| `definition.py` | pure | `Pipeline(run_cell, space, baseline)`, `Campaign` (validated; builds the plan) |
| `naming.py` | pure | `<campaign>.search.<pipeline>.r<round>`, parse, name check |
| `scoring.py` | pure | HPO score `speed / (1 + 10·halt_rate)`, refuses records not `first_per_env` |
| `selection.py` | pure | `decide()` (fewest live trials; wait while trials run; done), `within_cap()` |
| `version.py` | pure | `CodeVersion`, `refusals()` (dirty / unknown / SHA or hash mismatch) |
| `files.py` | shell | `load_campaign(path)`, `capture_code_version(path)` |
| `storage.py` | shell | URL rules (postgresql+psycopg only; remote ⇒ `sslmode` require+), `CampaignStorage`, `open_storage` |
| `studies.py` | shell | create (idempotent, stores code, enqueues baseline), check_worker, pause/resume, `loads()` (reaps every study), status |
| `child.py` | shell | `run_in_child` (own process group, time limit, exit code ⇒ `CellFailed`); child entry point; child exits when its parent dies |
| `trial.py` | shell | `TrialRunner`: the objective for `study.optimize` |
| `worker.py` | shell | the loop, SIGTERM = finish trial then exit, stop after 3 failures in a row |
| `cli.py` | shell | `dr-hpo create / work / status / pause / resume` (`[project.scripts]`) |

Other changes:

- `experiment/provenance.py`: new public `capture_code(driver)`, the `code` block of
  `capture_provenance` without asking for the GPU, so the worker parent never touches
  CUDA. `capture_provenance` behaves as before.
- `pyproject.toml`: `hpo = ["optuna>=4.9", "psycopg[binary]>=3.2"]`; psycopg also in the
  `dev` group (mirrors the extra, like optuna already was) so the default env runs the
  tests; `dr-hpo` script; `docker` pytest marker. `uv.lock` updated (`uv add`, psycopg
  3.3.10).
- Docs: ADR 0009 revised (status *accepted in part*; new section "Revision of
  2026-12-21": hosted DB with TLS, package placement and why, simplified v1, the Optuna
  checks, what was cut; §3/§5/decision 7/consequences annotated). The implementation plan
  has a note at the top. `guides/distributed-hpo.md` was rewritten for the hosted DB, built
  vs *(not built)*, no tunnels, with the no-route fallback kept as an option. New:
  `guides/campaign-code.md` (module map, what Optuna gives vs ours, a text sequence
  diagram; the repo has no mermaid set up, so plain text is used as in the ADR),
  `guides/campaign-rehearsal.md` (the two-machine runbook, not run), `api/campaign.md`
  (mkdocstrings), and the nav entries.
- Nothing was deleted (`HPOSearch` and `runpod_optuna/` wait for the rehearsal and your OK).

## Optuna for free vs what we wrote

Optuna gives: `RDBStorage` on Postgres, heartbeats + `grace_period`, and
`RetryHeartbeatStaleTrialCallback(max_retry=1)`. That is the 4.9 name: `RetryFailedTrialCallback`
and `failed_trial_callback` are deprecated in 4.9. It also gives `TPESampler(constant_liar=True)`
without a seed, `MedianPruner`, `create_study(load_if_exists=True)`, `enqueue_trial` for
the baseline, `study.optimize(n_trials=1, catch=…)` (ask/tell, heartbeat thread, reaping
the asked study, FAIL on exception), and trial user attributes.

We wrote: the fold plan, study naming, the code-version check, one child per **cell**,
fewest-trials selection, the exact cap, and two workarounds.

- **One child per cell, not per trial.** The parent owns every DB call and the child
  needs no DB at all. Crash isolation is the same, and the trial time limit spans its cells.
- **The exact cap.** `MaxTrialsCallback` was *not* used: it only stops the calling loop
  after a trial ends, so it cannot stop two workers that ask at the same moment. After
  `ask`, each trial checks that it is among the first *cap* live ones. Otherwise it gives
  way (FAIL plus user attribute `withdrawn`, shown separately in `status`).
- **Two workarounds.** I checked both ADR findings against the installed **optuna 4.9.0**
  on throwaway SQLite before writing any code, and both still hold:
  - One exception in `record_heartbeat` ends the heartbeat thread (reproduced: `thread
    alive: False` after one failed beat). Fix: `CampaignStorage.record_heartbeat` logs the
    failure and carries on.
  - `optimize` on study B does not reap a stale trial in study A (reproduced: it stayed
    `RUNNING`). Fix: `studies.loads()` calls `fail_stale_trials` on every study before
    choosing one. Also, a worker *waits* while trials still run, so a dead worker's trial
    is retried by a live one.

## Scoring: one episode per car

Already done on `dev` (commit `2f0de37`, `evaluate_policy` returns
`episode_rule: "first_per_env"`). The evaluator was not touched. The campaign score
refuses any track metrics without that rule (older records default to `all_finished`), so
the trial fails with a clear message instead of scoring restarts. **Not a blocker.**

## Library survey (verdict: Optuna alone; nothing added beyond psycopg)

No network used for the survey: it is based on the installed packages (only optuna 4.9.0
and SQLAlchemy; none of the others is installed) and known designs.

- **Optuna built-ins.** These are used, as listed above. `JournalStorage` and the gRPC
  proxy were checked in 4.9 source: neither implements `BaseHeartbeat`, so a killed trial
  would stay RUNNING forever. Rejected.
- **optuna-integration.** It covers framework callbacks (Lightning, Keras…), samplers, and
  Dask storage. Nothing for nested CV, process isolation or code-version checks. Not added.
- **optuna-dashboard.** Worth using as a *viewer*, run ad hoc with
  `uvx --with "psycopg[binary]" optuna-dashboard "$HPO_STORAGE_URL"`. Not a dependency.
- **submitit.** Launches Python functions as Slurm jobs. Useful only once the cluster is
  known to be Slurm. A job script that runs `dr-hpo work` is simpler and does the same.
  Revisit when cluster access is known.
- **Ray Tune.** It needs a Ray cluster with a reachable head node and is a heavy
  dependency. It does not fit machines that come and go behind NAT. Optuna on a shared DB
  already gives safe trial hand-out.
- **Hydra Optuna sweeper.** It drives Optuna from Hydra configs and brings Hydra's config
  system, with no better coordination than Optuna's storage. Not added.

## Tests

`uv run pytest -q tests/test_campaign_*.py tests/test_cv*.py tests/test_provenance.py`:
**119 passed** in 63 s. That includes the Docker rehearsal, which pulled `postgres:16`.

- `test_campaign_core.py` (28). Fold plan: every track in exactly one fold; for every
  round no search cell trains or scores on the test fold; `Cell` has no field that could
  carry it; inner folds r+1, r+2; the plan is identical across constructions; the 3
  reserved tracks are refused. Also: naming, the proposal's 1.0 / 0.67 / 0.18 score
  examples, refusal of restart-counting records, fewest-trials choice / wait / done,
  `within_cap`, and the code version (dirty, unknown, each mismatch names both values).
- `test_campaign_child.py` (4): record returned; `os.abort()` (OOM-style) gives
  `CellFailed` "code -6" and the parent survives; an exception is logged to `child.log`;
  a hanging child is killed at the time limit.
- `test_campaign_boundary.py` (3): nothing outside `campaign/` imports it (absolute or
  relative); the package uses only absolute imports of public modules and names; the pure
  core loads no optuna, sqlalchemy or psycopg. I checked that the first two fail when a
  violation is planted.
- `test_campaign_studies.py` (17, SQLite only). URL rules and password masking; a failed
  heartbeat is logged and the next one goes through; create is idempotent with one
  baseline; dirty or other code is refused; `check_worker` lists every reason;
  `--allow-dirty` is recorded; pause/resume; a dead trial in a full study is reaped and
  queued exactly once. Trial: cells in fold order, attributes and GPU stored, bad trial
  pruned after its first cell, a restart-counting record fails the trial, a trial over the
  cap gives way, a retry overwrites inherited cells. Worker: fills to cap and stops; stops
  after 3 failures in a row; honours stop and pause.
- `test_campaign_postgres.py` (1, marker `docker`, skipped cleanly without a Docker
  daemon). Real `postgres:16` on a random 127.0.0.1 port with a random password (passed
  via `PGPASSWORD`); the container is removed in `finally`. It runs `dr-hpo create
  --allow-dirty` (the worktree is uncommitted), then three `dr-hpo work` processes on
  fake cells, and **SIGKILLs one mid-trial**. It checks:
  - each study has exactly 4 finished trials, none running or waiting;
  - finished trials have distinct parameters, and no cell folder is used twice;
  - all finished work was done by the surviving workers;
  - every complete trial has 2 scored cells;
  - the killed trial is FAIL and exactly one retry, with the same parameters, finished;
  - `dr-hpo status` shows the per-GPU table.

  It passed all three runs (about 40 s each). No container is left; the `postgres:16`
  image stays cached locally for re-runs.
- `test_provenance.py`: +1 test (`capture_code` never asks for the GPU).

Regression check of the provenance change: the whole non-smoke suite
(`CUDA_VISIBLE_DEVICES=""`, `-m "not smoke"`) gave 1839 passed, 9 failed, 14 errors. Every
failure or error is in `test_dash_app`, `test_records`, `test_export_onnx` or
`test_tbdash`, and comes from packages the default env lacks: gradio, onnxruntime,
plotly and kaleido. With those added temporarily (`uv run --with …`), these files pass:
136 passed, 1 skipped. So no regression; the missing packages are an environment fact on
`dev` too. The suite was also re-run after the last edits: 119 passed, Docker included.

Lint: `ruff format` on the new files. `ruff check --ignore I001` is clean. I001 is
ignored on purpose: ruff's default isort *merges* `from x import a, b`, which contradicts
CONVENTIONS ("one import per line"). The repo has no ruff lint config, and the existing
code has 52 findings, so nothing repo-wide was changed.

mkdocs: `uv run --extra docs mkdocs build --strict` passes, before and after (no
pre-existing failures).

## Open items

1. **Two-machine rehearsal** (`docs/guides/campaign-rehearsal.md`). It needs a real state
   `run_cell` and campaign file in studies (W7; there is a sketch in the runbook), the
   campaign commit pushed, and a Postgres the LCC can reach: this PC over the lab
   network/VPN with self-signed TLS, or a free/managed instance. First check that the
   LCC can reach port 5432.
2. **Not built** (listed in the guide and ADR, not half-built): `select`,
   `create … final`, `collect`, the GPU-hour cap, `min_vram_gib`, `--stop-after`, rsync
   of run folders, launch/Slurm scripts, round selection on `create` for the no-route
   fallback, and surviving a DB outage *inside* a trial (today the worker exits and its
   trial is retried after the grace period).
3. **GPU accounting.** Per-cell hours are the child's wall time, and the GPU name comes
   from the record's `provenance.gpu.name`. A real `run_cell` must write its record with
   `write_run_record`/`capture_provenance`. The seconds of failed cells are not counted.
4. **Ties in study choice** go to the first name, so concurrent workers start on the same
   study. `constant_liar` covers it, and the cap check makes it safe.
5. **Deletion of `HPOSearch` / `runpod_optuna/`** waits for the rehearsal and the owner's OK.
6. A reviewer should check the `dev`-group duplication of psycopg (done the same way
   optuna already was).
