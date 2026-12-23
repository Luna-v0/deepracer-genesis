# How the campaign code is organised

The campaign package runs a hyperparameter search across machines using the optional
`hpo` extra. The rest of Genesis does not import it.
See the [design decision](../decisions/0009-distributed-hpo.md) and the
[worker guide](distributed-hpo.md).

| Module | Responsibility |
|---|---|
| `definition.py` | `Campaign` holds methods, tracks and budgets. A `Method` supplies the search space, baseline and cell function. |
| `plan.py` | `FoldPlan` assigns tracks to folds and refuses reserved tracks. A `Cell` holds training and scoring tracks. |
| `naming.py` | `SearchStudy` maps a campaign name, method name and round index to an Optuna name such as `thesis_jan.search.state.r0`. |
| `scoring.py` | Averages `speed / (1 + 10 × halt rate)` across scoring tracks. Refuses records that count episode restarts. |
| `selection.py` | Chooses the least-loaded study and checks whether a trial fits the cap. |
| `version.py`, `files.py` | Capture and compare the two commits, tree state and config file hash. |
| `storage.py` | Opens Postgres, serializes startup, and keeps the heartbeat thread running through a failed beat. |
| `studies.py` | Creates and checks studies, reclaims stale trials, pauses and resumes. |
| `report.py` | Prints trial counts, best values and cell hours by study and by GPU. |
| `child.py` | Spawns and supervises one process per cell, with a timeout and a cell log. |
| `trial.py` | Draws parameters, runs cells in fold and seed order, reports the running mean, and prunes. |
| `worker.py` | Initializes the studies, then chooses and runs trials until done, paused, or stopped. |

The fold plan, settings, naming, scoring, selection and version comparison can be
imported without Optuna or a database driver.

## Worker startup and trials

Run the Python file that defines `CAMPAIGN`. A Postgres advisory lock serializes
schema and study initialization when several workers start at once. The worker creates
missing studies, queues each baseline once, and checks the stored code version
before taking trials.

The worker asks Optuna to run one trial at a time. It checks whether the new trial is
among the first *cap* live trials, counting complete, pruned and running trials. A trial
over the cap gives way and is stored as `FAIL` with the `withdrawn` attribute.
`TPESampler(constant_liar=True)` steers parallel workers away from parameters already
being tried.

For each cell, the worker sends the method's cell function and its `Cell` to a Python
process started with multiprocessing's spawn context. The process writes stdout and
stderr to `child.log` and saves its evaluation record under `result/`. The worker scores
the record, stores a summary in Optuna and lets the median pruner decide whether to
continue. The cell process watches its worker's process handle and exits when the
worker dies.

Optuna records heartbeats while the trial runs. After the grace period other workers fail
the stale trial and queue its parameters once more. The worker checks every search study
for stale trials, including studies that have reached their cap.

Winner selection, final runs and result collection are future work.
