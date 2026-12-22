# Task: build the campaign package (distributed Optuna HPO) inside deepracer-genesis — owner's green light 2026-12-21

You are the implementer. The owner will review the code line by line afterwards, so clarity beats cleverness.
Worktree: this folder (branch feat/campaign-pkg = dev + ADR 0009 docs). Python/uv: `uv run` here (repo venv rules in ../../CLAUDE.md and
../../CONVENTIONS.md — binding style). Do not commit, do not push, do not touch other worktrees, do not use the GPU (a training queue owns it).

## Read first
- docs/decisions/0009-distributed-hpo.md, 0009-implementation-plan.md, docs/guides/distributed-hpo.md (the proposal).
- The owner's decisions TODAY that change it:
  1. **Hosted Postgres** (e.g. Azure, maybe paid with cloud credits), NOT the home machine. Every worker uses the same `HPO_STORAGE_URL`
     (password via `PGPASSWORD` or the URL from the environment, never in a file), TLS required (`sslmode=require`). No SSH tunnels, no
     Tailscale. Keep the "cluster without a route gets whole rounds + copy_study merge" fallback only as a documented option.
  2. **Package placement:** an OPTIONAL subpackage in this repo (owner rejects a new repo per idea). Proposed name `deepracer_genesis/campaign/`
     (or keep `hpo/` if you argue it is clearer — write the reason). Its third-party deps (optuna, psycopg) only under the existing `hpo` extra.
     **Hard rule:** nothing else in `deepracer_genesis` imports it; add an import-boundary test that fails if core imports the campaign
     package or if the campaign package imports anything private. Dependencies point one way: campaign → core.
  3. **Start simple** (owner was confused by the design's size): first version = Optuna's own machinery wherever it exists:
     `RDBStorage(heartbeat_interval, grace_period, failed_trial_callback=RetryFailedTrialCallback(max_retry=1))`, `TPESampler(constant_liar=True)`,
     `MedianPruner`, `load_if_exists`, `study.optimize(..., n_trials=...)` / `MaxTrialsCallback` for a global trial cap.
     Our own code only where Optuna has nothing: the fold plan (nested 5-fold, round r hides fold r; inner folds r+1, r+2), study naming,
     the code-version check (git SHA + campaign-file hash stored as study user attrs; refuse dirty tree/mismatch), one child process per
     trial (CUDA OOM isolation + wall-clock time limit), and picking the unfinished study with the fewest trials. Note ADR 0009's two
     Optuna findings (a single failed heartbeat kills the heartbeat thread; stale trials are only reaped when a worker visits that study) —
     verify them against the installed optuna version before writing workarounds; write the workaround only if still true.
- Library survey (short, in the result file): is there something that does this better? Check at least optuna's built-ins (incl.
  `optuna.integration`/`optuna-integration`), optuna-dashboard, submitit (Slurm launching), Ray Tune, Hydra's Optuna sweeper. Use only
  what is already installed or clearly worth adding; never add a dependency without writing why. Do not fetch from the network unless
  `uv` needs to resolve an already-chosen package; if you need a new package, stop and write the proposal instead.

## Build
- `deepracer_genesis/campaign/`: small modules, pure core (fold plan, campaign dataclass, naming) separate from the impure shell
  (storage, worker loop, child runner, CLI). A campaign is one Python file (in studies, later) with dataclasses: pipelines, search
  spaces, budgets, `run_cell(cell) -> EvalRecord`. A `cell` object holds ONLY train and score track names (test fold names are not in it).
- CLI `dr-hpo` (create / work / status / pause / resume / select / create final / collect) — only what the first version needs; the
  rest listed as TODO in docs, not half-built.
- Scoring must count ONE episode per car (first episode); check whether dev's evaluator already does (`first_laps`/first-episode code in
  experiments/ and the ADR's "evaluator must be fixed first"); if not, do not fix the evaluator here — list it as the blocking item.
- Tests (CPU, deterministic, fast): fold plan (no leak: the test fold never appears in a search cell, every track in exactly one fold,
  reserved tracks refused), naming, code-version check, fewest-trials selection, child-process timeout and OOM-style crash, import boundary,
  and an end-to-end rehearsal: 2 worker processes against a REAL Postgres in Docker on localhost (`docker run postgres:16` with a random
  password, removed afterwards; skip the test cleanly if Docker is absent) running a fake `run_cell` (no simulator), proving: no duplicate
  trials, global cap respected, a killed worker's trial is retried once, results complete. SQLite only allowed inside unit tests.
- Docs: update ADR 0009 (hosted DB, package placement with the reasoning, simplified v1, what was cut) and the guide; one new page
  "How the campaign code is organised" with a module map and a sequence diagram (mermaid is fine for mkdocs if the repo already uses it;
  check), mkdocstrings API page, mkdocs nav. `uv run mkdocs build --strict` must pass (or report the pre-existing failures separately).
- Delete nothing yet (`HPOSearch`, `runpod_optuna/` deletion waits for the rehearsal + the owner's OK).

## Done when
`uv run pytest` for your new tests + tests/test_cv*.py green; the import-boundary test green; mkdocs strict build result reported; the
Docker rehearsal ran (or is skipped with the reason). Write RESULT_CAMPAIGN.md: what you built (module map), the library survey verdict,
what Optuna gave for free vs what we wrote, test lines, open items. Report back in under 15 lines.

## Added by the owner: the real two-machine test (write the runbook; do not run it)
After the local Docker rehearsal, the acceptance test is: one worker on this PC + one worker on the lab's LCC machine, both pointing at one
Postgres that both can reach, running a SMALL real campaign (a few short state-policy trials, not the fake cell), while we watch
`dr-hpo status` / optuna-dashboard. It also measures GPU-hours per cell on each machine, to size the real campaign.
Write `docs/guides/campaign-rehearsal.md`: prerequisites per machine (checkout of the campaign commit, `uv sync --extra hpo`, env vars),
where the Postgres can live for this test (this PC reachable over the lab network/VPN, or a free/managed instance), the exact commands,
what to watch, pass/fail criteria (no duplicate trials, cap respected, a worker killed mid-trial is retried, both machines' cells recorded
with their GPU name and hours), and how to clean up. The owner runs the LCC side himself.
