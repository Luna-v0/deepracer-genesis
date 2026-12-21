"""Gradio dashboard over eval runs: are the models learning, and what breaks?

The opening MODELS tab answers one question — *is the model actually learning
the tracks, and what are the problems?* — over an explicit scope. A study is
picked by name (the level the runs are organised by, discovered under the
root; nothing is selected at start), then a subset rule (best N / worst N /
last N evals / hand-picked), a track filter and a training-curve window. Only
those models' best-model card, comparison table, IQM-with-CI, learning curves,
halt map, per-eval trajectory panel and per-track holdout panel are computed.
Runs are never merged across studies implicitly.

The remaining tabs keep the campaign tooling: CONDITIONS (runs grouped by the
DR condition their path encodes, best-k per condition, per-condition summary),
TRACKS (per-track map, leaderboard, best/worst cards), Analysis (rliable IQM /
performance profile / probability of improvement / per-track strip, computed
only after a baseline is picked, with the normalisation state stated once and
quietly), TRAIN vs EVAL (one run's in-loop curve through training against its
holdout at the final checkpoint, the per-track gap, and the two per-track
distributions) and RUNS (run table with per-track thumbnails on row select).
Reuses the scoring/telemetry primitives of ``analysis.tbdash`` and the route
geometry of ``analysis.trackplots``; figures are plotly so they render in
Colab.

Everything is scoped to the selected study and the cached index built at scan
time, so a campaign of thousands of runs stays interactive: one scan, no
parquet reads until the halt/curve views ask for them, and those ask for a
projected read. Run directories are read, never written.

Launch locally (default port 8329; 8320-8328 are taken by other apps):
    python -m deepracer_genesis.dash.app --root runs --port 8329
Launch in Colab with a free public link (no tunnel needed):
    python -m deepracer_genesis.dash.app --root runs --share
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

from ..analysis import stats, tbdash, telemetry, trackplots
from ..analysis.anchors import load_anchors
from ..experiment.evaluator import EvalRecord

if TYPE_CHECKING:
    from collections.abc import Sequence


#: default serve port (8320-8328 belong to the owner's other apps)
DEFAULT_PORT = 8329

#: default best-k runs per condition on the CONDITIONS tab
DEFAULT_BEST_K = 5

#: default number of models the MODELS subset rule keeps
DEFAULT_TOP_K = 10

#: default halt points drawn on the MODELS halt map
DEFAULT_HALT_SAMPLE = 50

#: runs drawn on the combined per-track map; each one reads a telemetry parquet
MAP_RUN_LIMIT = 24

#: runs drawn when every checkpoint is overlaid (one parquet read per checkpoint)
STEP_RUN_LIMIT = 8

#: sequential colour scale encoding eval step, oldest (low) to newest (high)
STEP_COLORSCALE = "Viridis"

#: trajectory-checkpoint sentinel meaning "every checkpoint, coloured by step"
TRAJ_ALL = "all"

#: trajectory-checkpoint sentinel meaning "the run's latest checkpoint"
TRAJ_LATEST = "latest"

#: episodes drawn per panel of the best/worst-checkpoint comparison
CHECKPOINT_DRAW_EPISODES = 8

#: ended episodes a checkpoint needs before it can be called best or worst
MIN_EVAL_EPISODES = 5

#: runs compared in the run-level final-holdout contrast (one holdout read each)
FINAL_CONTRAST_RUN_LIMIT = 24

#: colour of a checkpoint kept as context because it is below the episode guard
THIN_CHECKPOINT_COLOR = "#9e9e9e"

#: the columns the outcome counts need, so a run-level read stays cheap
_COUNT_COLUMNS = (
    "track",
    "env",
    "episode",
    "progress_delta",
    "track_len",
    "dt",
    "done",
    "off_track",
    "term_reason",
)

#: models drawn on the MODELS learning curve (each may read its eval parquets)
CURVE_RUN_LIMIT = 25


#: run count above which the Analysis bootstrap waits for an explicit press
COMPARE_EAGER_LIMIT = 200

#: distinct seeds above which the seed picker becomes a compact dropdown
SEED_CHIP_LIMIT = 12

#: columns of the per-condition summary table, in display order
SUMMARY_COLUMNS = (
    "condition",
    "runs",
    "mean score",
    "best score",
    "worst score",
    "mean steps",
)

#: columns of the best-k table, in display order
BEST_K_COLUMNS = ("condition", "seed", "score", "steps", "run")

#: columns of the MODELS comparison table, in display order
TOP_COLUMNS = (
    "rank",
    "run",
    "condition",
    "seed",
    "objective",
    "final reward",
    "steps",
    "status",
)

#: columns of the Status panel's per-track table, in display order
STATUS_TRACK_COLUMNS = ("track", "episodes", "completion", "clean", "halts", "mean speed")

#: the subset rules the MODELS tab offers, in display order
SUBSET_RULES = ("best", "worst", "recent", "picked")

#: labels shown for :data:`SUBSET_RULES`
SUBSET_LABELS = {
    "best": "best N",
    "worst": "worst N",
    "recent": "last N evals",
    "picked": "hand-picked",
}

#: the track-filter sentinel meaning "do not filter by track"
ALL_TRACKS = "all tracks"

#: telemetry columns the halt view reads (a projected read, never whole files)
_HALT_COLUMNS = (
    "track",
    "env",
    "episode",
    "step",
    "x",
    "y",
    "done",
    "off_track",
    "term_reason",
)

#: telemetry columns the trajectory panel reads (a projected read)
_TRAJ_COLUMNS = (
    "track",
    "env",
    "episode",
    "step",
    "x",
    "y",
    "speed",
    "done",
    "off_track",
    "term_reason",
)

#: telemetry columns the holdout panel reads (a projected read)
_HOLDOUT_COLUMNS = (
    "track",
    "env",
    "episode",
    "step",
    "x",
    "y",
    "speed",
    "progress_delta",
    "track_len",
    "dt",
    "done",
    "off_track",
    "term_reason",
)

#: telemetry columns one checkpoint read needs: drawable poses plus outcome counts
_CHECKPOINT_COLUMNS = (
    "track",
    "env",
    "episode",
    "step",
    "x",
    "y",
    "speed",
    "progress_delta",
    "track_len",
    "dt",
    "done",
    "off_track",
    "term_reason",
)

#: default episodes drawn on the trajectory panel
DEFAULT_TRAJ_SAMPLE = 25

#: trajectory slider maximum (0 keeps its "draw every episode" meaning)
TRAJ_SAMPLE_MAX = 200

#: episodes drawn per holdout track (outcome counts still cover every episode)
HOLDOUT_DRAW_EPISODES = 12

#: final checkpoint names that mean "this run produced a usable model"
_MODEL_FILES = ("model.pt", "model_best.pt", "model_last.pt")

#: a per-seed run directory: ``seed_3`` or ``seed-3``
_SEED_DIR_RE = re.compile(r"^seed[_-]?(\d+)$", re.IGNORECASE)


#: a K-fold level that may sit between the condition and the seed directory
_FOLD_DIR_RE = re.compile(r"^fold[_-]?\d+$", re.IGNORECASE)

#: plotly hex equivalents of tbdash.RUN_COLORS, same order
_COLOR_HEX = {
    "tab:blue": "#1f77b4",
    "deeppink": "#ff1493",
    "tab:green": "#2ca02c",
    "tab:orange": "#ff7f0e",
    "tab:purple": "#9467bd",
    "tab:brown": "#8c564b",
}

#: columns of the per-track leaderboard, in display order
TRACK_COLUMNS = ("run", "episodes", "completion", "clean", "halts", "mean speed")

#: columns of the RUNS table, in display order
RUN_COLUMNS = ("name", "steps", "score", "worst track", "episodes")

#: threshold grid for the performance profile
_TAUS = np.linspace(0.0, 1.0, 21)


@dataclass(frozen=True)
class RunRef:
    """One discovered run: its label, directory, record and telemetry dir.

    Attributes:
        name: Unique label — the run directory relative to the scan root
            (the bare directory name when the root itself is the run).
        dir: Absolute path of the run directory.
        record: The loaded ``EvalRecord`` (eval_record.json); an empty
            placeholder when the directory stopped before writing one.
        frames_dir: ``<dir>/telemetry`` when it exists, else None; the
            directory ``tbdash._load_frames`` reads holdout parquets from.
        has_record: Whether ``eval_record.json`` existed at scan time. False
            marks a run that trained (checkpoints on disk) but died before
            recording its numbers, so the dashboard can show the failure
            instead of hiding it.
    """

    name: str
    dir: str
    record: EvalRecord
    frames_dir: str | None
    has_record: bool = True


def _frames_dir(run_dir: str) -> str | None:
    """The run's telemetry directory when present, else None."""
    d = os.path.join(run_dir, "telemetry")
    return d if os.path.isdir(d) else None


def _run_name(run_dir: str, root: str) -> str:
    """A run directory's label: its path relative to the scan root."""
    rel = os.path.relpath(run_dir, root)
    return os.path.basename(run_dir) if rel == "." else rel.replace(os.sep, "/")


def _nested_under(run_dir: str, known: set[str], root: str) -> bool:
    """Whether ``run_dir`` sits inside a directory already known to hold a run."""
    parent = os.path.dirname(run_dir)
    prefix = root.rstrip(os.sep) + os.sep
    while parent.startswith(prefix) and parent != root:
        if parent in known:
            return True
        parent = os.path.dirname(parent)
    return False


def _empty_record(run_dir: str) -> EvalRecord:
    """A placeholder record for a run that never wrote eval_record.json.

    The seed is read back from a ``seed_<n>`` directory name when one exists,
    so the run still groups like its siblings; every metric is absent, which
    the index renders as an unscorable row rather than an exception.
    """
    match = _SEED_DIR_RE.match(os.path.basename(run_dir))
    return EvalRecord(
        spec_id="",
        spec={},
        seed=int(match.group(1)) if match else 0,
        group=None,
        variant=None,
    )


def list_runs(root: str) -> list[RunRef]:
    """Scan ``root`` recursively for run directories, one run each.

    A directory counts as a run when it holds an ``eval_record.json``; a
    directory that only holds checkpoints (``model*.pt``) and no record is
    also returned, with ``has_record=False`` and an empty placeholder record,
    because a run that died before recording is the failure the MODELS tab
    exists to surface. Directories nested inside another run are skipped.

    Args:
        root: Runs directory to scan (any depth; missing root yields []).

    Returns:
        RunRefs in name order; unreadable records are reported on stdout and
        skipped, never raised.
    """
    root = os.path.abspath(root)
    refs: list[RunRef] = []
    seen: set[str] = set()
    pattern = os.path.join(root, "**", "eval_record.json")
    for path in sorted(glob.glob(pattern, recursive=True)):
        run_dir = os.path.dirname(path)
        try:
            record = EvalRecord.load(path)
        except Exception as e:  # noqa: BLE001
            print(f"[dash] skipping {path} ({type(e).__name__}: {e})")
            continue
        seen.add(run_dir)
        refs.append(
            RunRef(
                name=_run_name(run_dir, root),
                dir=run_dir,
                record=record,
                frames_dir=_frames_dir(run_dir),
                has_record=True,
            )
        )
    for path in sorted(glob.glob(os.path.join(root, "**", "model*.pt"), recursive=True)):
        run_dir = os.path.dirname(path)
        if run_dir in seen or _nested_under(run_dir, seen, root):
            continue
        seen.add(run_dir)
        refs.append(
            RunRef(
                name=_run_name(run_dir, root),
                dir=run_dir,
                record=_empty_record(run_dir),
                frames_dir=_frames_dir(run_dir),
                has_record=False,
            )
        )
    refs.sort(key=lambda r: r.name)
    return refs


def load_run(run_dir: str) -> RunRef:
    """Load one run directory as a RunRef.

    Args:
        run_dir: Directory holding an ``eval_record.json``.

    Returns:
        The RunRef (name = directory basename).

    Raises:
        FileNotFoundError: If the directory has no eval_record.json.
    """
    run_dir = os.path.abspath(run_dir)
    path = os.path.join(run_dir, "eval_record.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no eval_record.json under {run_dir}")
    return RunRef(
        name=os.path.basename(run_dir),
        dir=run_dir,
        record=EvalRecord.load(path),
        frames_dir=_frames_dir(run_dir),
        has_record=True,
    )



def condition_name(ref: RunRef) -> str:
    """The comparison condition of a run: the level between pipeline and seed.

    Falls back to the record's group/variant when the path has no seed level,
    which is the axis older ``<group>/<variant>-<seed>-<hash>`` trees carried.
    """
    return run_axes(ref.name, ref.record)[1]


@dataclass(frozen=True)
class RunRow:
    """One run's cached comparison identity and headline metrics.

    Attributes:
        name: Unique run label, the run directory relative to the scan root.
        study: The study the run belongs to — the pipeline level the tree
            encodes, else its first directory under the root.
        condition: Condition label within the study (the directory level
            between the pipeline and the seed, or the record's variant when a
            flat tree names its condition after the run folder).
        pipeline: Path above the condition directory ("" when the tree has
            none).
        seed: Training seed: the ``seed_<n>`` directory when present, else the
            record's own seed.
        score: Mean track score over the holdout (``tbdash._run_score``).
        steps: Final eval step (``tbdash._eval_step``).
        episodes: Total holdout episodes (``tbdash._run_episodes``).
        worst_track: Lowest-scoring holdout track, or None.
        reward: Final training reward — the last periodic eval's mean episode
            return; None when the record carries none.
        early_stopped: The backend's plateau-stop flag; None when the record
            predates it (unknown, not "no").
        created_at: The record's timestamp string.
        has_record: False for a directory that never wrote eval_record.json.
    """

    name: str
    study: str
    condition: str
    pipeline: str
    seed: int
    score: float
    steps: int
    episodes: int
    worst_track: str | None
    reward: float | None = None
    early_stopped: bool | None = None
    created_at: str = ""
    has_record: bool = True


def _rank_key(score: float) -> float:
    """Ascending rank key for a score; unusable (NaN) scores sort last."""
    return -score if math.isfinite(score) else math.inf


def run_axes(name: str, record: EvalRecord | dict) -> tuple[str, str, int]:
    """Path-derived ``(pipeline, condition, seed)`` of one run.

    Args:
        name: Run label relative to the scan root; its last two levels name the
            seed and the condition, and everything above them is the pipeline
            (``dr_ablation_l1/reactive/wide_dr/seed_3`` gives pipeline
            ``dr_ablation_l1/reactive``, condition ``wide_dr``, seed 3). A
            label without a ``seed_<n>`` leaf falls back to the record's
            group/variant, then to the parent directory, so older
            ``<group>/<variant>-<seed>-<hash>`` trees keep their grouping.
        record: The run's EvalRecord (or its dict dump).

    Returns:
        ``(pipeline, condition, seed)``; pipeline is "" when the label has no
        level above the condition.
    """
    parts = [p for p in name.replace("\\", "/").split("/") if p]
    data = tbdash._as_dict(record)
    seed = int(data["seed"] or 0)
    if len(parts) >= 2:
        match = _SEED_DIR_RE.match(parts[-1])
        if match:
            at = len(parts) - 2
            if at >= 1 and _FOLD_DIR_RE.match(parts[at]):
                at -= 1  # a K-fold level sits between the condition and the seed
            return "/".join(parts[:at]), parts[at], int(match.group(1))
    grouped = data["group"] or data["variant"]
    if grouped:
        return "", str(grouped), seed
    if len(parts) >= 2:
        return "/".join(parts[:-2]), parts[-2], seed
    return "", (parts[-1] if parts else "?"), seed


def run_study(name: str, record: EvalRecord | dict) -> str:
    """The study a run belongs to: its pipeline level, else its top directory.

    A study is the level the owner organised a campaign under, and nothing is
    invented: it is the index's own ``pipeline`` for a
    ``<pipeline>/<condition>/seed_<n>`` tree (``dr_ablation_l1/feature``), and
    otherwise the run's first directory under the roots
    (``pid_population``, ``best_camera_completion``).

    Args:
        name: Run label relative to the scan root.
        record: The run's EvalRecord (or its dict dump).

    Returns:
        The study label; a run directly at the root is its own study.
    """
    pipeline, condition, _ = run_axes(name, record)
    if pipeline:
        return pipeline
    parts = [p for p in name.replace("\\", "/").split("/") if p]
    if len(parts) > 1:
        return parts[0]
    return condition or (parts[0] if parts else "?")


def study_condition(name: str, record: EvalRecord | dict) -> str:
    """The condition label of a run within its study.

    The index's condition is used as-is; when it merely repeats the study (a
    flat tree whose record names its group after the run folder), the record's
    variant, then the run's parent directory, names the arm instead, so the
    condition filter inside a study stays informative.

    Args:
        name: Run label relative to the scan root.
        record: The run's EvalRecord (or its dict dump).

    Returns:
        The condition label.
    """
    study = run_study(name, record)
    _, condition, _ = run_axes(name, record)
    if condition != study:
        return condition
    data = tbdash._as_dict(record)
    if data["variant"]:
        return str(data["variant"])
    parts = [p for p in name.replace("\\", "/").split("/") if p]
    if len(parts) >= 2 and parts[-2] != study:
        return parts[-2]
    return condition


def final_training_reward(record: EvalRecord | dict) -> float | None:
    """Mean episode return over a run's last eval window.

    The training reward answers "is it learning", separately from the holdout
    objective that answers "is it good": it comes from the last periodic eval
    the record wrote, never from the holdout.

    Args:
        record: The run's EvalRecord (or its dict dump).

    Returns:
        The last ``eval_history`` entry's ``mean_return``, else the final
        eval's own ``mean_return``, else None.
    """
    data = tbdash._as_dict(record)
    for entry in reversed(data["eval_history"]):
        value = tbdash._finite_float(entry.get("mean_return"))
        if value is not None:
            return value
    return tbdash._finite_float(data["metrics"].get("mean_return"))


def run_status(row: RunRow) -> str:
    """Training status of one index row, as shown in the comparison table.

    Args:
        row: The cached index row.

    Returns:
        ``"no record"`` when the directory never wrote eval_record.json,
        ``"early-stopped"`` / ``"finished"`` from the record's own flag, else
        ``"unknown"`` (records predating the flag — not the same as "not
        stopped").
    """
    if not row.has_record:
        return "no record"
    if row.early_stopped is True:
        return "early-stopped"
    if row.early_stopped is False:
        return "finished"
    return "unknown"


def run_index(runs: Sequence[RunRef]) -> list[RunRow]:
    """Build the cached comparison index: one row per run, no parquet reads.

    Args:
        runs: Discovered runs from :func:`list_runs` (one scan, held in app
            state; every tab then works on these rows).

    Returns:
        RunRows in run-name order. Scores come from ``tbdash._run_score`` so
        the index ranks by the same headline the RUNS table shows; a run with
        no usable per-track data keeps NaN score and 0 episodes.
    """
    rows = []
    for ref in runs:
        data = tbdash._as_dict(ref.record)
        pipeline, _, seed = run_axes(ref.name, ref.record)
        rows.append(
            RunRow(
                name=ref.name,
                study=run_study(ref.name, ref.record),
                condition=study_condition(ref.name, ref.record),
                pipeline=pipeline,
                seed=seed,
                score=tbdash._run_score(data),
                steps=tbdash._eval_step(data),
                episodes=tbdash._run_episodes(data),
                worst_track=tbdash._worst_track(data),
                reward=final_training_reward(ref.record),
                early_stopped=(
                    getattr(ref.record, "train", {}).get("early_stopped")
                    if ref.has_record
                    else None
                ),
                created_at=str(getattr(ref.record, "created_at", "") or ""),
                has_record=ref.has_record,
            )
        )
    rows.sort(key=lambda r: r.name)
    return rows



def select_rows(
    rows: Sequence[RunRow],
    conditions: Sequence[str] | None = None,
    seeds: Sequence[Any] | None = None,
    runs: Sequence[str] | None = None,
) -> list[RunRow]:
    """The index rows in scope: every filter that is set must match (AND).

    Args:
        rows: The full index from :func:`run_index`.
        conditions: Condition labels to keep; empty or None keeps all.
        seeds: Seed values to keep; empty or None keeps all.
        runs: Explicit run names to keep; empty or None keeps all. The filter
            matches names, so a run written to disk later can never join an
            existing selection.

    Returns:
        The matching rows, in index order.
    """
    wanted_conditions = {str(c) for c in (conditions or [])}
    wanted_seeds = set()
    for seed in seeds or []:
        try:
            wanted_seeds.add(int(seed))
        except (TypeError, ValueError):
            continue
    wanted_runs = {str(n) for n in (runs or [])}
    return [
        row
        for row in rows
        if (not wanted_conditions or row.condition in wanted_conditions)
        and (not wanted_seeds or row.seed in wanted_seeds)
        and (not wanted_runs or row.name in wanted_runs)
    ]


def condition_summary(rows: Sequence[RunRow]) -> list[dict]:
    """Per-condition summary: run count, mean/best/worst score, mean steps.

    Args:
        rows: Index rows in scope (selection and filters already applied).

    Returns:
        One dict per condition, best mean score first: ``condition``,
        ``runs``, ``mean score``, ``best score``, ``worst score`` and
        ``mean steps``. Score statistics skip runs without a usable score;
        ``mean steps`` averages every run, so a truncated run still moves it.
        Conditions with no scorable run sort last.
    """
    acc: dict[str, dict] = {}
    for row in rows:
        bucket = acc.setdefault(
            row.condition, {"condition": row.condition, "scores": [], "steps": []}
        )
        if math.isfinite(row.score):
            bucket["scores"].append(row.score)
        bucket["steps"].append(row.steps)
    out = []
    for bucket in acc.values():
        scores = np.asarray(bucket["scores"], dtype=float)
        out.append(
            {
                "condition": bucket["condition"],
                "runs": len(bucket["steps"]),
                "mean score": float(scores.mean()) if scores.size else float("nan"),
                "best score": float(scores.max()) if scores.size else float("nan"),
                "worst score": float(scores.min()) if scores.size else float("nan"),
                "mean steps": float(np.mean(bucket["steps"])),
            }
        )
    out.sort(key=lambda r: (_rank_key(r["mean score"]), r["condition"]))
    return out


def best_k_rows(rows: Sequence[RunRow], k: int = DEFAULT_BEST_K) -> list[dict]:
    """Top-k runs of every condition by primary score, grouped by condition.

    Args:
        rows: Index rows in scope (selection and filters already applied).
        k: Runs kept per condition; 0 or negative keeps every run.

    Returns:
        One dict per kept run — ``condition``, ``seed``, ``score``, ``steps``
        and ``run`` — conditions ordered by their best score, runs best first
        within a condition (ties by seed, then name). Runs without a usable
        score sort last in their condition.
    """
    by_condition: dict[str, list[RunRow]] = {}
    for row in rows:
        by_condition.setdefault(row.condition, []).append(row)
    order = sorted(
        by_condition.items(),
        key=lambda kv: (min(_rank_key(r.score) for r in kv[1]), kv[0]),
    )
    out = []
    for condition, group in order:
        ranked = sorted(group, key=lambda r: (_rank_key(r.score), r.seed, r.name))
        keep = ranked if k <= 0 else ranked[:k]
        out.extend(
            {
                "condition": condition,
                "seed": row.seed,
                "score": row.score,
                "steps": row.steps,
                "run": row.name,
            }
            for row in keep
        )
    return out


def run_choices(rows: Sequence[RunRow]) -> list[tuple[str, str]]:
    """Dropdown choices for the explicit selection: ``(label, run name)``.

    Args:
        rows: The full index from :func:`run_index`.

    Returns:
        ``(label, value)`` pairs of the form ``"<condition> · seed <n>"``; the
        run name is appended when two rows share that label (several folds of
        one seed), so every value stays uniquely identifiable.
    """
    seen: set[str] = set()
    out = []
    for row in rows:
        label = f"{row.condition} · seed {row.seed}"
        if label in seen:
            label = f"{label} · {row.name}"
        seen.add(label)
        out.append((label, row.name))
    return out


def study_rows(index: Sequence[RunRow]) -> list[dict]:
    """One row per study in the index, for the study selector and empty state.

    Args:
        index: Cached rows (the whole scan, not one study).

    Returns:
        One dict per study — ``name``, ``runs``, ``scorable`` (rows with a
        finite objective), ``conditions`` (distinct condition labels) and
        ``best`` (the best objective) — sorted by name, so the list does not
        reshuffle as scores change.
    """
    acc: dict[str, dict] = {}
    for row in index:
        bucket = acc.setdefault(
            row.study,
            {"name": row.study, "runs": 0, "scorable": 0, "conditions": set(),
             "best": float("nan")},
        )
        bucket["runs"] += 1
        bucket["conditions"].add(row.condition)
        if math.isfinite(row.score):
            bucket["scorable"] += 1
            best = bucket["best"]
            bucket["best"] = row.score if not math.isfinite(best) else max(best, row.score)
    out = []
    for bucket in acc.values():
        bucket["conditions"] = len(bucket["conditions"])
        out.append(bucket)
    out.sort(key=lambda r: r["name"])
    return out


def row_objective(row: RunRow, ref: RunRef | None, track: str | None = None) -> float:
    """The objective of one row: the chosen track's clean completion, or the mean.

    Args:
        row: The cached index row.
        ref: The run's ref (None falls back to the row's own mean score).
        track: Track to score on, or None for the mean over every holdout
            track (the index's ``score``).

    Returns:
        A finite rate, or NaN when the run has no usable score there.
    """
    if not track or ref is None:
        return row.score
    metrics = tbdash._as_dict(ref.record)["holdout"].get(track)
    return tbdash._track_score(metrics) if metrics is not None else float("nan")


def subset_rows(
    rows: Sequence[RunRow],
    records: dict[str, RunRef],
    rule: str = "best",
    k: int = DEFAULT_TOP_K,
    picked: Sequence[str] | None = None,
    track: str | None = None,
) -> list[RunRow]:
    """The models a subset rule selects, ordered as the comparison shows them.

    Args:
        rows: Index rows of the selected study.
        records: Run name -> ref, for the per-track objective.
        rule: ``"best"``, ``"worst"``, ``"recent"`` or ``"picked"``; an
            unknown rule behaves as ``"best"``.
        k: Models kept by best/worst/recent; 0 or negative keeps every run.
        picked: Explicit run names for the ``"picked"`` rule (unknown names
            are ignored, never invented).
        track: Track to rank on, or None for the mean over every track.

    Returns:
        The selected rows: best-first for ``"best"``, worst-first for
        ``"worst"``, newest record first for ``"recent"`` and best-first
        among the picks for ``"picked"``. Runs without a usable objective are
        left out of the ranked rules; ``"picked"`` keeps every known pick so
        the table can show an unusable one instead of hiding it.
    """
    by_name = {row.name: row for row in rows}
    objective = {row.name: row_objective(row, records.get(row.name), track) for row in rows}
    if rule == "picked":
        chosen = [by_name[n] for n in dict.fromkeys(picked or []) if n in by_name]
        return sorted(
            chosen,
            key=lambda r: (_rank_key(objective[r.name]), r.name),
        )
    scored = [row for row in rows if math.isfinite(objective[row.name])]
    if rule == "recent":
        ordered = sorted(scored, key=lambda r: (r.created_at, r.name), reverse=True)
    elif rule == "worst":
        ordered = sorted(scored, key=lambda r: (objective[r.name], r.name))
    else:
        ordered = sorted(scored, key=lambda r: (-objective[r.name], r.name))
    return ordered if k <= 0 else ordered[:k]


def comparison_table(
    rows: Sequence[RunRow],
    records: dict[str, RunRef],
    track: str | None = None,
) -> list[dict]:
    """The comparison rows: rank | run | condition | seed | objective | ...

    Args:
        rows: The selected rows, already in display order.
        records: Run name -> ref, for the per-track objective.
        track: Track the objective is scored on, or None for the mean.

    Returns:
        One dict per row with ``rank``, ``run``, ``condition``, ``seed``,
        ``objective``, ``final reward``, ``steps`` and ``status``.
    """
    return [
        {
            "rank": rank,
            "run": row.name,
            "condition": row.condition,
            "seed": row.seed,
            "objective": row_objective(row, records.get(row.name), track),
            "final reward": row.reward,
            "steps": row.steps,
            "status": run_status(row),
        }
        for rank, row in enumerate(rows, 1)
    ]


def selection_scores(
    rows: Sequence[RunRow],
    records: dict[str, RunRef],
    track: str | None = None,
) -> dict[str, list[float]]:
    """Pool the selected models' scores per task, for the selection IQM.

    Args:
        rows: The selected rows.
        records: Run name -> ref.
        track: Restrict to one track, or None for every holdout track.

    Returns:
        Task -> finite scores of the selected runs that evaluated it. A run
        with no per-track holdout contributes its own run-level score under
        the ``"(run-level)"`` task, so it is neither dropped silently nor
        mixed into a track's numbers.
    """
    by_task: dict[str, list[float]] = {}
    for row in rows:
        ref = records.get(row.name)
        if ref is None:
            continue
        data = tbdash._as_dict(ref.record)
        holdout = data["holdout"]
        if track:
            metrics = holdout.get(track)
            score = tbdash._track_score(metrics) if metrics is not None else float("nan")
            if math.isfinite(score):
                by_task.setdefault(track, []).append(score)
            continue
        for name, metrics in holdout.items():
            score = tbdash._track_score(metrics)
            if math.isfinite(score):
                by_task.setdefault(name, []).append(score)
        if not holdout and math.isfinite(row.score):
            by_task.setdefault("(run-level)", []).append(row.score)
    return by_task


def selection_iqm(
    by_task: dict[str, list[float]],
    n_runs: int,
    n_boot: int = 1000,
) -> dict:
    """IQM of the selected models' pooled scores, with a stratified CI.

    Args:
        by_task: Task -> scores of the selected runs
            (:func:`selection_scores`).
        n_runs: How many models the selection covers (for the label).
        n_boot: Bootstrap replicates for the CI.

    Returns:
        Dict with ``iqm``, ``ci`` ``(lo, hi)``, ``n_tasks``, ``n_scores``,
        ``n_runs`` and ``tasks``; NaN-bounded when nothing is scorable.
    """
    pooled = (
        np.concatenate([np.asarray(v, dtype=float) for v in by_task.values()])
        if by_task
        else np.zeros(0)
    )
    pooled = pooled[np.isfinite(pooled)]
    row = {
        "iqm": float("nan"),
        "ci": (float("nan"), float("nan")),
        "n_tasks": len(by_task),
        "n_scores": int(pooled.size),
        "n_runs": int(n_runs),
        "tasks": sorted(by_task),
    }
    if not pooled.size:
        return row
    row["iqm"] = stats.iqm(pooled)
    try:
        lo, hi, _ = stats.stratified_bootstrap_ci(by_task, n_boot=n_boot, seed=0)
        row["ci"] = (lo, hi)
    except ValueError:
        pass
    return row


def selection_iqm_figure(result: dict) -> go.Figure:
    """One IQM bar with its CI, labelled with the models it covers."""
    if not result["n_scores"]:
        return _empty_fig("no scorable model in this selection")
    point = result["iqm"]
    lo, hi = result["ci"]
    text = (
        f"IQM {point:.3f}"
        + (f" [{lo:.3f}, {hi:.3f}]" if math.isfinite(lo) and math.isfinite(hi) else "")
    )
    fig = go.Figure(
        go.Bar(
            x=["IQM"],
            y=[point],
            text=[text],
            textposition="outside",
            marker_color=_color(0),
            error_y={
                "type": "data",
                "symmetric": False,
                "array": [max(hi - point, 0.0) if math.isfinite(hi) else 0.0],
                "arrayminus": [max(point - lo, 0.0) if math.isfinite(lo) else 0.0],
                "thickness": 1.5,
                "width": 8,
            },
        )
    )
    fig.update_layout(
        title=(
            f"IQM over {result['n_runs']} run{'s' if result['n_runs'] != 1 else ''} · "
            f"{result['n_tasks']} track{'s' if result['n_tasks'] != 1 else ''} · "
            f"{result['n_scores']} scores"
        ),
        yaxis_title="clean completion",
        yaxis_range=[0, max(1.0, point + 0.1)],
        height=320,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        showlegend=False,
    )
    return fig


def study_choices(studies: Sequence[dict]) -> list[tuple[str, str]]:
    """Selector choices: ``(label with its run count, study name)``."""
    return [
        (f"{s['name']} · {s['runs']:,} run{'s' if s['runs'] != 1 else ''}", s["name"])
        for s in studies
    ]


def empty_scope_markdown(studies: Sequence[dict], root: str) -> str:
    """The MODELS empty state: nothing selected, and which studies exist.

    Args:
        studies: Rows from :func:`study_rows` (one per study found).
        root: The scanned runs root, shown so the path in use is explicit.

    Returns:
        Markdown naming the available studies and their run counts.
    """
    if not studies:
        return (
            f"**No runs found under `{root}`.** Point `--root` at a directory "
            "of runs (each run holds an `eval_record.json`)."
        )
    noun = "study was" if len(studies) == 1 else "studies were"
    lines = [
        (
            f"**No study selected.** {len(studies)} {noun} found under "
            f"`{root}` — pick one in **Study** to see its models:"
        ),
        "",
    ]
    for study in studies[:25]:
        lines.append(f"- `{study['name']}` — {study['runs']:,} runs")
    if len(studies) > 25:
        lines.append(f"- … {len(studies) - 25:,} more")
    return "\n".join(lines)


def best_model_markdown(
    row: RunRow | None,
    ref: RunRef | None,
    study: str | None,
    rule: str,
    track: str | None,
    n_selected: int,
    n_study: int,
) -> str:
    """The one prominent card: the best (or worst, per the rule) model.

    Args:
        row: The model the rule puts first, or None when nothing is scorable.
        ref: That run's ref, for the record timestamp.
        study: The selected study label, or None.
        rule: The subset rule in force (``best``/``worst``/``recent``/
            ``picked``), which names what the card is showing.
        track: The track the objective is scored on, or None for the mean.
        n_selected: Models in the current selection.
        n_study: Runs in the study.

    Returns:
        Markdown for the card: run name, objective, final training reward,
        steps, early-stop state and timestamp.
    """
    if study is None:
        return "### Best model\nSelect a study above to see its models."
    if row is None:
        return (
            f"### Best model\nNo model in `{study}` has a usable objective"
            + (f" on `{track}`" if track else "")
            + "."
        )
    heading = {
        "best": "Best model",
        "worst": "Worst model",
        "recent": "Most recent model",
        "picked": "Best of the hand-picked",
    }.get(rule, "Best model")
    objective = row_objective(row, ref, track)
    where = f" on `{track}`" if track else " (mean over tracks)"
    reward = "—" if row.reward is None else f"{row.reward:,.1f}"
    stamp = row.created_at or (ref.record.created_at if ref else "") or "—"
    stopped = run_status(row)
    lines = [
        f"### {heading} — `{row.name}`",
        "",
        f"**Objective · clean completion{where}: {_fmt_cell(objective)}**",
        "",
        (
            f"- **Final training reward** {reward} — mean episode return over "
            "the last eval window"
        ),
        (
            f"- **Steps trained** {row.steps:,} · **Status** {stopped} · "
            f"**Finished** {stamp}"
        ),
        (
            f"- Condition `{row.condition}` · seed {row.seed} · "
            f"{n_selected:,} of {n_study:,} runs selected"
        ),
    ]
    return "\n".join(lines)


def _config_lines(spec: dict) -> list[str]:
    """A compact, tolerant summary of a run's ExperimentSpec.

    Args:
        spec: The record's one-way spec dump (may be empty or partial).

    Returns:
        Short lines for algorithm, policy, env and training budget; entries
        the spec lacks are simply omitted.
    """
    algo = spec.get("algorithm") or {}
    ppo = algo.get("ppo") or {}
    lines = []
    if not spec:
        return lines
    if ppo:
        bits = []
        for key in ("lr", "epochs", "gamma"):
            if ppo.get(key) is not None:
                bits.append(f"{key} {ppo[key]:g}" if key != "lr" else f"{key} {ppo[key]:.1e}")
        lines.append("algorithm: ppo" + (" · " + " · ".join(bits) if bits else ""))
    elif algo.get("cls"):
        lines.append(f"algorithm: {algo['cls']}")
    policy = spec.get("policy") or {}
    if policy:
        bits = []
        if policy.get("actor_keys"):
            bits.append(f"actor {policy['actor_keys']}")
        cnn = policy.get("cnn") or {}
        if cnn.get("channels"):
            bits.append("cnn " + "/".join(str(c) for c in cnn["channels"]))
        mlp = policy.get("mlp") or {}
        if mlp.get("hidden"):
            bits.append("mlp " + "/".join(str(c) for c in mlp["hidden"]))
        if bits:
            lines.append("policy: " + " · ".join(bits))
    env = spec.get("env") or {}
    if env:
        bits = []
        for key in ("modality", "num_envs", "resolution"):
            if env.get(key):
                bits.append(f"{key} {env[key]}")
        if env.get("tracks"):
            count = len(env["tracks"])
            bits.append(f"{count} track{'' if count == 1 else 's'}")
        lines.append("env: " + " · ".join(bits))
    dr = []
    for key, label in (("obs_dr", "obs"), ("action_dr", "action")):
        block = spec.get(key) or {}
        dr.append(f"{label} {'on' if block else 'off'}")
    if spec.get("crn"):
        dr.append("crn on")
    lines.append("randomisation: " + " · ".join(dr))
    train = []
    if spec.get("total_env_steps"):
        train.append(f"{int(spec['total_env_steps']):,} steps")
    if spec.get("eval_every_steps"):
        train.append(f"eval every {int(spec['eval_every_steps']):,}")
    if train:
        lines.append("training: " + " · ".join(train))
    return lines


def status_payload(ref: RunRef) -> dict:
    """The Status panel's facts about one run, read from disk at click time.

    Args:
        ref: The run to inspect. Its record may be a placeholder when the run
            never wrote one; the files on disk are the source of truth.

    Returns:
        Dict with ``name``, ``dir``, ``eval_record`` (file present now),
        ``models`` (present final checkpoint names), ``model_present``,
        ``checkpoints`` (count of ``model_<n>.pt`` files), ``telemetry_dir``,
        ``telemetry_files``, ``per_track`` (leaderboard-shaped rows),
        ``config`` (summary lines), ``complete`` and ``problems``.
    """
    run_dir = ref.dir
    eval_record = os.path.isfile(os.path.join(run_dir, "eval_record.json"))
    models = [n for n in _MODEL_FILES if os.path.isfile(os.path.join(run_dir, n))]
    checkpoints = len(glob.glob(os.path.join(run_dir, "model_[0-9]*.pt")))
    telemetry_dir = _frames_dir(run_dir)
    telemetry_files = (
        len(glob.glob(os.path.join(telemetry_dir, "*.parquet"))) if telemetry_dir else 0
    )
    data = tbdash._as_dict(ref.record)
    per_track = [
        {
            "track": track,
            "episodes": int(metrics.get("episodes", 0) or 0),
            "completion": tbdash._finite_float(metrics.get("completion_rate")),
            "clean": tbdash._finite_float(metrics.get("clean_completion_rate")),
            "halts": tbdash._track_halts(metrics),
            "mean speed": tbdash._finite_float(metrics.get("mean_speed_mps")),
        }
        for track, metrics in sorted(data["holdout"].items())
    ]
    problems = []
    if not eval_record:
        problems.append("eval record missing — eval_record.json is not on disk")
    if not models and not checkpoints:
        problems.append("no model file (no model.pt / model_best.pt / model_*.pt)")
    elif not models:
        problems.append(
            "no final model — only training checkpoints, the run likely stopped early"
        )
    if not telemetry_files:
        problems.append("no telemetry parquet — trajectories and halts cannot be drawn")
    return {
        "name": ref.name,
        "dir": run_dir,
        "eval_record": eval_record,
        "models": models,
        "model_present": bool(models or checkpoints),
        "checkpoints": checkpoints,
        "telemetry_dir": telemetry_dir,
        "telemetry_files": telemetry_files,
        "per_track": per_track,
        "config": _config_lines(data["spec"]),
        "complete": eval_record and bool(models),
        "problems": problems,
    }


def status_markdown(payload: dict) -> str:
    """Render a :func:`status_payload` as the Status panel's markdown."""
    files = []
    files.append("eval record ✓" if payload["eval_record"] else "eval record **missing**")
    if payload["models"]:
        files.append("model " + ", ".join(f"`{m}`" for m in payload["models"]))
    elif payload["checkpoints"]:
        count = payload["checkpoints"]
        files.append(
            f"**no final model** — {count} checkpoint{'' if count == 1 else 's'}"
        )
    else:
        files.append("model **missing**")
    files.append(
        f"telemetry {payload['telemetry_files']} parquet"
        if payload["telemetry_files"]
        else "telemetry **missing**"
    )
    lines = [
        f"**`{payload['name']}`**",
        "",
        f"- **Run dir** `{payload['dir']}`",
        f"- **Files** {' · '.join(files)}",
        f"- **Looks complete** {'yes' if payload['complete'] else 'no'}",
    ]
    if payload["config"]:
        lines.append("- **Config** " + payload["config"][0])
        lines += [f"  - {line}" for line in payload["config"][1:]]
    if payload["problems"]:
        lines.append("- **Problems**")
        lines += [f"  - {p}" for p in payload["problems"]]
    return "\n".join(lines)


def _eval_frames(ref: RunRef, path: str, columns: Sequence[str]) -> pd.DataFrame:
    """Select the attempts scored by this run, preserving legacy telemetry."""
    df = telemetry.load_telemetry(path, columns=columns)
    metrics = ref.record.metrics
    if metrics.get("episode_rule") == "first_per_env":
        df = df[df["episode"] == 0]
        if "term_reason" in df and "off_track" in df:
            # Legacy off_track already includes flips. Include physics failures
            # in the dashboard halt mask without changing the stored parquet.
            df = df.assign(halt=df["off_track"] | df["term_reason"].eq("nan"))
        df.attrs["first_per_env"] = True
        df.attrs["laps_target"] = metrics.get("laps_target")
    return df


def _track_curve_rate(ref: RunRef, path: str, track: str) -> float | None:
    """Recompute a per-track point from the recorded subset of environments."""
    try:
        df = _eval_frames(ref, path, _COUNT_COLUMNS)
    except Exception as e:  # noqa: BLE001
        print(f"[dash] no per-track curve for {path} ({type(e).__name__}: {e})")
        return None
    if not {"track", "env", "episode", "progress_delta", "track_len", "done"} <= set(
        df.columns
    ):
        return None
    d = df[df["track"] == track]
    if d.empty:
        return None
    if d.attrs.get("first_per_env"):
        if not {"off_track", "dt"} <= set(d.columns):
            return None
        return _holdout_counts(d)["clean"]
    grouped = d.groupby(["env", "episode"], observed=True)
    laps = grouped["progress_delta"].sum() / max(float(d["track_len"].iloc[0]), 1e-9)
    done = grouped["done"].any()
    completed = (laps >= 1.0) & done
    if not bool(done.any()):
        return None
    if "off_track" in d.columns:
        halted = grouped["off_track"].any()
        completed = completed & ~halted
    return float(completed[done].mean())


def learning_curve_series(
    ref: RunRef, track: str | None = None, window: int = 0
) -> dict:
    """One run's clean-completion training curve, per-track when asked.

    Args:
        ref: The run.
        track: Track to restrict to; None reads the record's own periodic
            eval history (run-level rates, exactly as recorded).
        window: Keep only the last N points (0 or negative keeps all), so the
            view can show the tail of training.

    Returns:
        Dict with ``run``, ``x`` (steps), ``y`` (clean-completion rates),
        ``source`` (``"history"`` or ``"telemetry"``) and ``missing`` (eval
        steps skipped because that eval left no per-track telemetry).
    """
    data = tbdash._as_dict(ref.record)
    history = data["eval_history"]
    xs: list[int] = []
    ys: list[float] = []
    missing: list[int] = []
    for i, entry in enumerate(history):
        frames = entry.get("frames")
        if frames is None:
            continue
        if not track:
            value = tbdash._finite_float(entry.get("clean_completion_rate"))
            if value is None:
                value = tbdash._finite_float(entry.get("completion_rate"))
            if value is not None:
                xs.append(int(frames))
                ys.append(value)
            continue
        directory = ref.frames_dir or ""
        path = os.path.join(directory, f"eval_{int(frames):010d}.parquet")
        if not os.path.isfile(path):
            final = os.path.join(directory, "final.parquet")
            path = final if os.path.isfile(final) else path
        if not os.path.isfile(path) and i == len(history) - 1:
            # a holdout eval is only ever the final per-track point
            hold = os.path.join(directory, f"holdout_{track}.parquet")
            path = hold if os.path.isfile(hold) else path
        value = _track_curve_rate(ref, path, track) if os.path.isfile(path) else None
        if value is None:
            missing.append(int(frames))
            continue
        xs.append(int(frames))
        ys.append(value)
    if window and window > 0:
        xs, ys = xs[-window:], ys[-window:]
    return {
        "run": ref.name,
        "x": xs,
        "y": ys,
        "source": "history" if not track else "telemetry",
        "missing": missing if track else [],
    }


def learning_curve_figure(series: Sequence[dict], track: str | None, window: int) -> go.Figure:
    """Overlay the selected models' training curves.

    Args:
        series: :func:`learning_curve_series` results, one per model.
        track: The track filter in force, or None for run-level history.
        window: The window in force (0 = the whole history).

    Returns:
        The plotly figure; a placeholder naming the reason when no selected
        model has anything drawable.
    """
    drawn = [s for s in series if s["x"]]
    if not drawn:
        if track:
            return _empty_fig(
                f"no per-track eval telemetry for {track!r} in the selected models"
            )
        return _empty_fig("the selected models recorded no periodic eval history")
    fig = go.Figure()
    for i, s in enumerate(drawn):
        fig.add_trace(
            go.Scatter(
                x=s["x"],
                y=s["y"],
                mode="lines+markers",
                name=s["run"],
                line={"color": _color(i), "width": 2},
                marker={"size": 4},
            )
        )
    where = f"track {track}" if track else "run-level periodic evals"
    tail = f" · last {window} evals" if window else ""
    count = f"{len(drawn)} model{'' if len(drawn) == 1 else 's'}"
    skipped = sum(len(s.get("missing") or []) for s in drawn)
    note = (
        f"<br><sup>{skipped:,} eval(s) skipped: no per-track telemetry</sup>"
        if skipped
        else ""
    )
    fig.update_layout(
        title=f"Clean completion through training — {count} · {where}{tail}{note}",
        xaxis_title="env steps",
        yaxis_title="clean completion",
        yaxis_range=[-0.02, 1.02],
        height=380,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


#: metric label -> (record key, per-track key the holdout readers produce)
TRAIN_EVAL_METRICS: dict[str, tuple[str, str]] = {
    "clean": ("clean_completion_rate", "clean"),
    "completion": ("completion_rate", "completion"),
}

#: columns of the TRAIN vs EVAL per-track table, in display order
TRAIN_EVAL_COLUMNS = ("track", "episodes", "holdout", "in-loop", "gap")

#: colours of the two populations on every TRAIN vs EVAL figure
TRAIN_COLOR = "#1f77b4"
EVAL_COLOR = "#d17b2a"


def train_vs_eval_payload(ref: RunRef, metric: str = "clean") -> dict:
    """One run's in-loop and holdout scores, per checkpoint and per track.

    The in-loop side is read from the record's own eval history (run-level,
    every periodic eval plus the final one); the holdout side only exists at
    the final checkpoint, because that is when the evaluator runs it.

    Args:
        ref: The run to read.
        metric: ``"clean"`` (clean-lap completion) or ``"completion"``.

    Returns:
        Dict with ``run``, ``metric``, ``steps``/``inloop`` (per checkpoint),
        ``final_step``, ``inloop_final`` (same checkpoint as the holdout),
        ``holdout`` rows (``track``, ``episodes``, ``value``, ``clean``,
        ``completion``), ``holdout_mean``, ``train_tracks`` (in-loop per
        training track at its last checkpoint) and ``gap``.
    """
    record_key, track_key = TRAIN_EVAL_METRICS.get(metric, TRAIN_EVAL_METRICS["clean"])
    data = tbdash._as_dict(ref.record)
    steps: list[int] = []
    inloop: list[float] = []
    for entry in data["eval_history"]:
        frames = entry.get("frames")
        value = tbdash._finite_float(entry.get(record_key))
        if frames is None or value is None:
            continue
        steps.append(int(frames))
        inloop.append(value)
    final_step = _record_step(ref)
    final_value = tbdash._finite_float(data["metrics"].get(record_key))
    if final_value is None and inloop:
        # a record whose last eval only lives in the history is still comparable
        final_value, final_step = inloop[-1], steps[-1]
    if final_value is not None and steps and final_step == steps[-1]:
        # the final eval re-measures the same checkpoint; it is the headline number
        inloop[-1] = final_value
    elif final_value is not None and (not steps or final_step > steps[-1]):
        steps.append(final_step)
        inloop.append(final_value)
    holdout: list[dict] = []
    for row in holdout_outcomes(ref):
        holdout.append(
            {
                "track": row["track"],
                "episodes": int(row["episodes"]),
                "value": tbdash._finite_float(row[track_key]),
                "clean": row["clean"],
                "completion": row["completion"],
            }
        )
    if not holdout:
        for track, entry in sorted(data["holdout"].items()):
            holdout.append(
                {
                    "track": track,
                    "episodes": int(entry.get("episodes", 0) or 0),
                    "value": tbdash._finite_float(entry.get(record_key)),
                    "clean": tbdash._finite_float(entry.get("clean_completion_rate")),
                    "completion": tbdash._finite_float(entry.get("completion_rate")),
                }
            )
    holdout_tracks = {row["track"] for row in holdout}
    train_tracks: list[dict] = []
    for track, rows in track_checkpoint_rows(ref).items():
        if track in holdout_tracks or not rows:
            continue
        last = rows[-1]
        value = tbdash._finite_float(last.get(track_key))
        if value is None:
            continue
        train_tracks.append(
            {
                "track": track,
                "episodes": int(last.get("episodes", 0) or 0),
                "step": int(last.get("step", 0) or 0),
                "value": value,
                "clean": last.get("clean"),
                "completion": last.get("completion"),
            }
        )
    train_tracks.sort(key=lambda row: row["value"], reverse=True)
    values = [row["value"] for row in holdout if row["value"] is not None]
    holdout_mean = float(np.mean(values)) if values else float("nan")
    gap = (
        float(final_value - holdout_mean)
        if final_value is not None and values
        else float("nan")
    )
    return {
        "run": ref.name,
        "short": ref.name.rsplit("/", 1)[-1],
        "metric": record_key,
        "steps": steps,
        "inloop": inloop,
        "final_step": final_step,
        "inloop_final": final_value,
        "holdout": holdout,
        "holdout_mean": holdout_mean,
        "train_tracks": train_tracks,
        "gap": gap,
        "has_record": ref.has_record,
    }


def train_vs_eval_figure(payload: dict) -> go.Figure:
    """In-loop clean completion through training, against the holdout level.

    Args:
        payload: A :func:`train_vs_eval_payload` result.

    Returns:
        The plotly figure; a message figure when the run recorded nothing.
    """
    if not payload["steps"]:
        return _empty_fig(f"{payload['run']} recorded no periodic eval history")
    clean = payload["metric"] == "clean_completion_rate"
    label = "clean completion" if clean else "completion"
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=payload["steps"],
            y=payload["inloop"],
            mode="lines+markers",
            name="in-loop (training tracks)",
            line={"color": TRAIN_COLOR, "width": 2},
            marker={"size": 5},
        )
    )
    mean = payload["holdout_mean"]
    if math.isfinite(mean):
        fig.add_trace(
            go.Scatter(
                x=[payload["steps"][0], payload["steps"][-1]],
                y=[mean, mean],
                mode="lines",
                name="holdout mean (12 unseen tracks)",
                line={"color": EVAL_COLOR, "width": 2, "dash": "dash"},
                hovertemplate="holdout %{y:.3f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[payload["final_step"]],
                y=[mean],
                mode="markers",
                name="holdout at the final checkpoint",
                marker={"size": 12, "symbol": "diamond", "color": EVAL_COLOR},
            )
        )
    fig.add_vline(
        x=payload["final_step"], line_dash="dot", line_color="#999999", line_width=1
    )
    gap = payload["gap"]
    note = (
        f" · gap {gap:+.3f} (in-loop minus holdout)" if math.isfinite(gap) else ""
    )
    fig.update_layout(
        title=(
            f"{payload.get('short') or payload['run']} — in-loop vs holdout {label}"
            f"<br><sup>the holdout is evaluated once, at the final checkpoint"
            f"{note}</sup>"
        ),
        xaxis_title="env steps",
        yaxis_title=label,
        yaxis_range=[-0.02, 1.02],
        height=380,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 70, "b": 20},
    )
    return fig


def train_eval_gap_figure(payload: dict) -> go.Figure:
    """Per-track gap: the in-loop score minus each holdout track's score.

    Args:
        payload: A :func:`train_vs_eval_payload` result.

    Returns:
        Horizontal bars, worst-served track at the bottom; a message figure
        when the run has no holdout or no in-loop number.
    """
    inloop = payload["inloop_final"]
    hold = [row for row in payload["holdout"] if row["value"] is not None]
    if inloop is None or not hold:
        return _empty_fig(
            f"{payload['run']} has no in-loop/holdout pair to difference"
        )
    rows = sorted(hold, key=lambda row: inloop - row["value"], reverse=True)
    gaps = [inloop - row["value"] for row in rows]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=gaps,
            y=[row["track"] for row in rows],
            orientation="h",
            marker={"color": ["#b2182b" if g >= 0 else "#2166ac" for g in gaps]},
            text=[f"{g:+.3f}" for g in gaps],
            textposition="outside",
            cliponaxis=False,
            customdata=[[row["value"], row["episodes"]] for row in rows],
            hovertemplate=(
                "%{y}<br>gap %{x:+.3f} · holdout %{customdata[0]:.3f} · "
                "%{customdata[1]} eps<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig.add_vline(x=0, line_color="#666666", line_width=1)
    span = max(abs(min(gaps)), abs(max(gaps)), 0.05)
    fig.update_xaxes(
        title_text="in-loop minus holdout clean completion",
        range=[min(min(gaps) - 0.18 * span, -0.02), max(max(gaps) + 0.18 * span, 0.02)],
    )
    fig.update_yaxes(automargin=True)
    fig.update_layout(
        title=(
            f"{payload.get('short') or payload['run']} — per-track gap"
            f"<br><sup>in-loop {inloop:.3f} minus each unseen track's score: red "
            "= the run looks better in training than there</sup>"
        ),
        height=max(360, 26 * len(rows) + 150),
        plot_bgcolor="white",
        margin={"l": 20, "r": 40, "t": 70, "b": 40},
    )
    return fig


def train_eval_distribution_figure(payload: dict) -> go.Figure:
    """ECDF of clean completion: training tracks against holdout tracks.

    Args:
        payload: A :func:`train_vs_eval_payload` result.

    Returns:
        Two step traces; a message figure when nothing was scored.
    """
    train = sorted(
        row["value"] for row in payload["train_tracks"] if row["value"] is not None
    )
    hold = sorted(
        row["value"] for row in payload["holdout"] if row["value"] is not None
    )
    if not train and not hold:
        return _empty_fig(f"{payload['run']} has no per-track outcome to draw")
    fig = go.Figure()
    for values, colour, name in (
        (train, TRAIN_COLOR, f"training tracks, in-loop (n={len(train)})"),
        (hold, EVAL_COLOR, f"holdout tracks (n={len(hold)})"),
    ):
        if not values:
            continue
        xs = [0.0, *values, 1.0]
        ys = [0.0, *[(i + 1) / len(values) for i in range(len(values))], 1.0]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line={"color": colour, "width": 2, "shape": "hv"},
                name=name,
                hovertemplate="clean %{x:.3f} · %{y:.0%} of tracks<extra></extra>",
            )
        )
    fig.update_xaxes(title_text="clean completion", range=[-0.02, 1.02])
    fig.update_yaxes(title_text="share of tracks at or below", range=[-0.02, 1.02])
    fig.update_layout(
        title=(
            f"{payload.get('short') or payload['run']} — where the mass sits"
            "<br><sup>a holdout curve to the left of the training one is the "
            "generalisation gap</sup>"
        ),
        height=380,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 70, "b": 70},
        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "x": 0},
    )
    return fig


def train_eval_rows(payload: dict) -> list[list]:
    """The per-track holdout table: episodes, holdout value, in-loop, gap.

    Args:
        payload: A :func:`train_vs_eval_payload` result.

    Returns:
        One row per holdout track, worst holdout first.
    """
    inloop = payload["inloop_final"]
    rows = []
    for row in sorted(
        payload["holdout"], key=lambda r: (r["value"] is None, r["value"] or 0.0)
    ):
        gap = (
            inloop - row["value"]
            if inloop is not None and row["value"] is not None
            else None
        )
        rows.append(
            [
                row["track"],
                row["episodes"],
                _round(row["value"]),
                _round(inloop),
                _round(gap),
            ]
        )
    return rows


def _round(value: float | None, digits: int = 3) -> float | None:
    """Round a rate for display, keeping None distinguishable from zero."""
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def train_eval_markdown(payload: dict) -> str:
    """One sentence per number the TRAIN vs EVAL tab shows.

    Args:
        payload: A :func:`train_vs_eval_payload` result.

    Returns:
        Markdown block naming the run, the two means, the gap and the track
        that loses the most in evaluation.
    """
    if not payload["has_record"]:
        return f"**`{payload['run']}`** trained but wrote no eval record."
    inloop = payload["inloop_final"]
    mean = payload["holdout_mean"]
    parts = [f"**`{payload['run']}`**"]
    if inloop is not None:
        parts.append(f"in-loop **{inloop:.3f}**")
    if math.isfinite(mean):
        parts.append(f"holdout mean **{mean:.3f}**")
    else:
        parts.append("holdout mean **n/a**")
    if math.isfinite(payload["gap"]):
        parts.append(f"gap **{payload['gap']:+.3f}**")
    worst = [
        row
        for row in payload["holdout"]
        if row["value"] is not None and inloop is not None
    ]
    if worst:
        low = min(worst, key=lambda row: row["value"])
        parts.append(
            f"worst holdout track **{low['track']}** ({low['value']:.3f}, "
            f"gap {inloop - low['value']:+.3f})"
        )
    parts.append(
        f"{len(payload['train_tracks'])} training tracks read at their last checkpoint"
    )
    return " · ".join(parts)


def _halt_sources(ref: RunRef, track: str | None = None) -> list[str]:
    """The telemetry parquet(s) a halt view reads for one run.

    With a track filter, that track's ``holdout_<track>.parquet`` is read when
    the run has one: the holdout is the only per-track recording, and training
    telemetry covers different tracks. Otherwise the final eval
    (``final.parquet``, the state the run ended in) wins, then the last
    periodic ``eval_*.parquet``; a run that only kept holdout telemetry
    contributes every ``holdout_*.parquet`` it has, since each name there is
    one track rather than one point in time.
    """
    directory = ref.frames_dir
    if not directory:
        return []
    if track:
        holdout = os.path.join(directory, f"holdout_{track}.parquet")
        if os.path.isfile(holdout):
            return [holdout]
    final = os.path.join(directory, "final.parquet")
    if os.path.isfile(final):
        return [final]
    evals = sorted(glob.glob(os.path.join(directory, "eval_*.parquet")))
    if evals:
        return [evals[-1]]
    return sorted(glob.glob(os.path.join(directory, "holdout_*.parquet")))


def halt_points(ref: RunRef, track: str | None = None) -> tuple[list[dict], dict[str, dict]]:
    """Off-track exit points and per-track episode totals of one run.

    A halt is an episode that ENDED by leaving the track: on a schema-3 frame
    the terminal row's ``term_reason`` says so and already carries the exit
    pose; on an older frame the ``done`` row carries the respawn pose, so the
    same episode's previous row is used.

    Args:
        ref: The run, read through :func:`_halt_sources`.
        track: Prefer that track's holdout recording when the run kept one.

    Returns:
        ``(points, totals)``: one dict per halt episode (``run``, ``seed``,
        ``track``, ``env``, ``episode``, ``x``, ``y``) and
        ``track -> {"halts", "episodes"}`` counted over the same frames.
        Empty when the run has no usable telemetry.
    """
    frames = []
    for path in _halt_sources(ref, track):
        try:
            frames.append(_eval_frames(ref, path, _HALT_COLUMNS))
        except Exception as e:  # noqa: BLE001
            print(f"[dash] no halts for {ref.name} ({type(e).__name__}: {e})")
    if not frames:
        return [], {}
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    if not {"track", "done", "x", "y"} <= set(df.columns):
        return [], {}
    done = df["done"].astype(bool)
    codes, labels = pd.factorize(df["track"], sort=True)
    labels = list(labels)
    if (codes < 0).any():  # a missing track label must not fold into label 0
        codes = codes.copy()
        labels.append("(unknown)")
        codes[codes < 0] = len(labels) - 1
    done_values = done.to_numpy(dtype=bool)
    scored = (df["step"].to_numpy() == 0 if df.attrs.get("first_per_env")
              else done_values)
    episodes = np.bincount(codes, weights=scored.astype(float))
    totals = {
        str(label): {"halts": 0, "episodes": int(episodes[i])}
        for i, label in enumerate(labels)
    }
    if df.attrs.get("first_per_env"):
        halt = done_values & df.get("halt", df["off_track"]).to_numpy(dtype=bool)
        exits = df.loc[halt, ["x", "y"]].astype(float)
    elif "term_reason" in df.columns:
        halt = done_values & (df["term_reason"].to_numpy() == "off_track")
        exits = df.loc[halt, ["x", "y"]].astype(float)
    elif "off_track" in df.columns:
        halt = done_values & df["off_track"].to_numpy(dtype=bool)
        exits = df.loc[halt, ["x", "y"]].astype(float)
        previous = df.groupby(["env", "episode"], observed=True)[["x", "y"]].shift(1)
        exits = previous.loc[exits.index].fillna(exits).astype(float)
    else:
        return [], totals
    halts = np.bincount(codes, weights=halt.astype(float))
    for i, label in enumerate(labels):
        totals[str(label)]["halts"] = int(halts[i])
    seed = int(getattr(ref.record, "seed", 0) or 0)
    points = []
    for idx, (_, row) in enumerate(df.loc[halt].iterrows()):
        track = str(row["track"])
        if track not in totals:
            continue
        points.append(
            {
                "run": ref.name,
                "seed": seed,
                "track": track,
                "env": int(row.get("env", -1)),
                "episode": int(row.get("episode", -1)),
                "x": float(exits["x"].iloc[idx]),
                "y": float(exits["y"].iloc[idx]),
            }
        )
    return points, totals


def halt_track_view(runs: Sequence[RunRef], track: str | None = None) -> dict:
    """Per-track halt counts over a selection, and the chosen track's points.

    One projected telemetry read per run (the halt columns only); this is the
    expensive part of the MODELS tab, so callers cache it per study and
    narrow it to a track with :func:`halt_view_for` instead of re-reading.

    Args:
        runs: Runs in the current scope.
        track: Report this track instead of the one with the most halts. A
            filtered track no run recorded keeps its name and zero counts, so
            the view can say which control had nothing to draw rather than
            silently drawing another track.

    Returns:
        Dict with ``track`` (the requested track, else the one with the most
        halts, None when no run has telemetry), ``halts`` / ``episodes`` /
        ``runs`` for that track, ``points`` (that track's halt points),
        ``all_points`` (every track's, for a filter change without a re-read),
        ``counts`` (track -> halts/episodes/runs) and ``missing`` (runs with
        no usable telemetry, which are honestly excluded from the counts).
    """
    counts: dict[str, dict] = {}
    points: list[dict] = []
    missing: list[str] = []
    for ref in runs:
        run_points, totals = halt_points(ref, track)
        if not totals:
            missing.append(ref.name)
            continue
        for name, total in totals.items():
            bucket = counts.setdefault(name, {"halts": 0, "episodes": 0, "runs": 0})
            bucket["halts"] += total["halts"]
            bucket["episodes"] += total["episodes"]
            bucket["runs"] += 1
        points.extend(run_points)
    worst = min(counts, key=lambda t: (-counts[t]["halts"], t)) if counts else None
    base = {
        "track": track if track else worst,
        "counts": counts,
        "missing": missing,
        "all_points": points,
    }
    return halt_view_for(base, base["track"])


def halt_view_for(view: dict, track: str | None) -> dict:
    """The same halt counts narrowed to one track, with no telemetry re-read.

    Args:
        view: A :func:`halt_track_view` result (its ``all_points`` carry every
            track, so switching the filter never re-reads a parquet).
        track: Track to narrow to, or None for the view's own worst track.

    Returns:
        A copy of ``view`` with ``track``/``halts``/``episodes``/``runs`` and
        ``points`` describing that track.
    """
    chosen = track if track else view.get("track")
    points = view.get("all_points") or view.get("points") or []
    counts = view.get("counts") or {}
    empty = {"halts": 0, "episodes": 0, "runs": 0}
    bucket = counts[chosen] if chosen is not None and chosen in counts else empty
    return {
        "track": chosen,
        "halts": bucket["halts"],
        "episodes": bucket["episodes"],
        "runs": bucket["runs"],
        "points": [p for p in points if p["track"] == chosen] if chosen else [],
        "all_points": points,
        "counts": counts,
        "missing": view.get("missing") or [],
    }


def sample_halts(points: Sequence[dict], k: int, seed: int = 0) -> list[dict]:
    """A seeded sample of at most ``k`` halt points, spread across runs.

    Each run's points are shuffled with ``seed``, then taken round-robin run
    by run, so one run with many halts cannot crowd the others out of the
    picture. Deterministic for a given seed and input order.

    Args:
        points: Halt-point dicts from :func:`halt_points`.
        k: Maximum points returned; k <= 0 returns none.
        seed: RNG seed for the in-run shuffles.

    Returns:
        The sampled points, run by run in name order.
    """
    if k <= 0 or not points:
        return []
    groups: dict[str, list[dict]] = {}
    for point in points:
        groups.setdefault(str(point.get("run", "?")), []).append(dict(point))
    rng = np.random.default_rng(seed)
    for name in sorted(groups):
        order = rng.permutation(len(groups[name]))
        groups[name] = [groups[name][i] for i in order]
    names = sorted(groups)
    cursor = {name: 0 for name in names}
    limit = min(int(k), len(points))
    out: list[dict] = []
    while len(out) < limit:
        added = False
        for name in names:
            if len(out) >= limit:
                break
            if cursor[name] < len(groups[name]):
                out.append(groups[name][cursor[name]])
                cursor[name] += 1
                added = True
        if not added:
            break
    return out


def halt_map_figure(
    view: dict, k: int = DEFAULT_HALT_SAMPLE, seed: int = 0
) -> go.Figure:
    """Where the study's cars leave the worst track: outline + exit markers.

    Args:
        view: :func:`halt_track_view` output.
        k: Halt points to draw (sampled); 0 draws none.
        seed: Sampling seed, so a redraw keeps the same picture.

    Returns:
        The plotly figure; the title states the halt/episode/run counts it is
        drawing over, and a subtitle says how many were sampled and how many
        runs had no telemetry.
    """
    track = view.get("track")
    if not track:
        return _empty_fig("no telemetry with halt rows in this selection")
    if not view.get("runs"):
        return _empty_fig(f"no halt telemetry for {track!r} in this study")
    route = _route_or_none(track)
    if route is None:
        return _empty_fig(f"no route in the catalog for {track!r}")
    fig = go.Figure()
    for trace in _outline_traces(route):
        fig.add_trace(trace)
    fig.add_trace(_start_trace(route))
    sample = sample_halts(view["points"], k, seed)
    if sample:
        fig.add_trace(
            go.Scatter(
                x=[p["x"] for p in sample],
                y=[p["y"] for p in sample],
                mode="markers",
                name="halt",
                marker={
                    "symbol": "x",
                    "size": 8,
                    "color": "#d62728",
                    "line": {"width": 1.2, "color": "#7f0000"},
                },
                customdata=[[p["run"], p["seed"], p["episode"]] for p in sample],
                hovertemplate=(
                    "%{customdata[0]} · seed %{customdata[1]} · "
                    "episode %{customdata[2]}<br>halt at (%{x:.2f}, %{y:.2f})"
                    "<extra></extra>"
                ),
            )
        )
    runs = view["runs"]
    title = (
        f"{track} — {view['halts']:,} halts of {view['episodes']:,} episodes "
        f"across {runs:,} run{'' if runs == 1 else 's'}"
    )
    note = f"showing {len(sample):,} of {view['halts']:,} halt points (seeded sample)"
    if view["missing"]:
        note += f" · {len(view['missing'])} run(s) have no telemetry and are not counted"
    return _map_layout(fig, f"{title}<br><sup>{note}</sup>")


def halt_caption(view: dict, k: int, scope: str | None = None) -> str:
    """The one-line caption under the halt map (counts it is counting over).

    Args:
        view: :func:`halt_track_view` output.
        k: Points requested for the drawing.
        scope: Study label, so the run count is visibly the study's and not
            just the selected subset's.
    """
    if not view.get("track"):
        return (
            "**No halts to draw.** No run in this selection kept telemetry, or "
            "no track recorded an off-track exit."
        )
    if not view.get("runs"):
        return (
            f"**No halt telemetry for `{view['track']}` in this study** — no "
            "run recorded that track, so there is nothing to draw rather than "
            "zero halts."
        )
    shown = min(max(int(k), 0), len(view["points"]))
    where = f" in `{scope}`" if scope else ""
    runs = view["runs"]
    lines = [
        (
            f"**{view['track']} — {view['halts']:,} halts of "
            f"{view['episodes']:,} episodes across {runs:,} "
            f"run{'' if runs == 1 else 's'}{where}.** Showing {shown:,} of "
            f"{view['halts']:,} sampled halt points."
        )
    ]
    if view["missing"]:
        lines.append(
            f"{len(view['missing'])} run(s) have no telemetry and are excluded "
            "from these counts: " + ", ".join(f"`{n}`" for n in view["missing"][:5])
            + (" …" if len(view["missing"]) > 5 else "")
        )
    return "  \n".join(lines)



def track_table(runs: Sequence[RunRef], track: str) -> list[dict]:
    """Per-run leaderboard rows for one track, best clean-lap score first.

    Args:
        runs: Discovered runs (any subset).
        track: Evaluation track name.

    Returns:
        One dict per run that evaluated the track, with ``run``,
        ``episodes``, ``completion``, ``clean``, ``halts`` and
        ``mean speed`` keys; rates are None when absent/non-finite.
    """
    rows = []
    for ref in runs:
        metrics = tbdash._as_dict(ref.record)["holdout"].get(track)
        if metrics is None:
            continue
        rows.append(
            {
                "run": ref.name,
                "episodes": int(metrics.get("episodes", 0) or 0),
                "completion": tbdash._finite_float(metrics.get("completion_rate")),
                "clean": tbdash._finite_float(metrics.get("clean_completion_rate")),
                "halts": tbdash._track_halts(metrics),
                "mean speed": tbdash._finite_float(metrics.get("mean_speed_mps")),
                "_score": tbdash._track_score(metrics),
            }
        )
    rows.sort(
        key=lambda r: (
            -r["_score"] if math.isfinite(r["_score"]) else math.inf,
            r["run"],
        )
    )
    for r in rows:
        r.pop("_score")
    return rows


def runs_table(runs: Sequence[RunRef]) -> list[dict]:
    """Run-level table rows: name | steps | score | worst track | episodes.

    Args:
        runs: Discovered runs.

    Returns:
        One dict per run, best mean track score first; ``steps`` is the
        final eval step (tbdash._eval_step), ``score`` the mean track score
        (tbdash._run_score), NaN when the run carries no usable rate.
    """
    rows = []
    for ref in runs:
        data = tbdash._as_dict(ref.record)
        rows.append(
            {
                "name": ref.name,
                "steps": tbdash._eval_step(data),
                "score": tbdash._run_score(data),
                "worst track": tbdash._worst_track(data) or "—",
                "episodes": tbdash._run_episodes(data),
            }
        )
    rows.sort(
        key=lambda r: (
            -r["score"] if math.isfinite(r["score"]) else math.inf,
            r["name"],
        )
    )
    return rows


def compare_data(
    runs: Sequence[RunRef],
    methods: Sequence[str],
    baseline: str | None,
    anchors_path: str | None = None,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Assemble the four rliable comparison views for the selected methods.

    Scores are per-track clean-lap rates (tbdash._track_score). With a
    readable anchors file they are normalized via stats.normalized_scores
    (degenerate-span tracks masked and counted); without one the raw rates
    are used and ``banner`` says normalisation is off and why.

    Args:
        runs: Discovered runs; each joins the method named by its
            group/variant (condition_name).
        methods: Condition names to compare (selection order kept).
        baseline: Condition the probability-of-improvement view pairs
            against; None or absent skips that view.
        anchors_path: Versioned anchors JSON; None or unreadable falls back
            to raw scores with a visible banner.
        n_boot: Bootstrap replicates for the CIs.

    Returns:
        Dict with ``methods`` (kept, with data), ``baseline``,
        ``normalized``, ``anchors_version``, ``banner``, ``by_method``
        (method -> track -> score array), ``iqm`` (stats.aggregate_table
        rows), ``taus``, ``profile`` (method -> fraction array),
        ``improvement`` (method -> stats.prob_improvement dict),
        ``excluded`` (masked track names) and ``tracks``.
    """
    wanted = list(dict.fromkeys(methods))
    raw: dict[str, dict[str, list[float]]] = {}
    for ref in runs:
        method = condition_name(ref)
        if method not in wanted:
            continue
        for track, metrics in tbdash._as_dict(ref.record)["holdout"].items():
            score = tbdash._track_score(metrics)
            if math.isfinite(score):
                raw.setdefault(method, {}).setdefault(track, []).append(score)
    kept_methods = [m for m in wanted if m in raw]
    tracks = sorted({t for by in raw.values() for t in by})

    anchors = None
    reason = "no anchors file found"
    if anchors_path:
        if os.path.isfile(anchors_path):
            try:
                anchors = load_anchors(anchors_path, tracks)
            except (ValueError, OSError) as e:
                reason = f"anchors file unreadable ({e})"
        else:
            reason = f"no anchors file at {anchors_path}"

    by_method: dict[str, dict[str, np.ndarray]] = {}
    excluded: list[str] = []
    if anchors is not None:
        for method in kept_methods:
            norm = stats.normalized_scores(raw[method], anchors.floor, anchors.ceiling)
            names = list(norm.scores)
            by_method[method] = {
                t: norm.scores[t] for i, t in enumerate(names) if norm.mask[i]
            }
            excluded.extend(norm.excluded)
        banner = (
            f"Normalized against anchors **{anchors.version}**."
            if not excluded
            else f"Normalized against anchors **{anchors.version}**; "
            f"{len(set(excluded))} degenerate track(s) masked: "
            f"{', '.join(sorted(set(excluded)))}."
        )
    else:
        by_method = {
            m: {t: np.asarray(v, dtype=float) for t, v in raw[m].items()}
            for m in kept_methods
        }
        banner = (
            f"⚠️ **Normalisation OFF** — {reason}. Showing raw "
            "clean-lap/completion rates; scores are not comparable "
            "across anchor versions. Add an anchors.json (see "
            "analysis/anchors.py) to enable normalized views."
        )

    iqm: dict[str, dict] = {}
    profile: dict[str, np.ndarray] = {}
    if by_method:
        iqm = stats.aggregate_table(by_method, n_boot=n_boot, seed=0)
        profile = stats.performance_profile(
            {m: np.concatenate(list(by.values())) for m, by in by_method.items()}, _TAUS
        )

    improvement: dict[str, dict] = {}
    if baseline and baseline in by_method:
        for method in kept_methods:
            if method == baseline:
                continue
            try:
                improvement[method] = stats.prob_improvement(
                    by_method[method], by_method[baseline], n_boot=n_boot, seed=0
                )
            except ValueError:
                continue
    if not kept_methods:
        banner = "Select at least one condition with per-track results."
    return {
        "methods": kept_methods,
        "baseline": baseline,
        "normalized": anchors is not None,
        "anchors_version": anchors.version if anchors else None,
        "banner": banner,
        "by_method": by_method,
        "iqm": iqm,
        "taus": _TAUS,
        "profile": profile,
        "improvement": improvement,
        "excluded": tuple(sorted(set(excluded))),
        "tracks": tracks,
    }


def _color(i: int) -> str:
    """Plotly hex for run index i, cycling tbdash.RUN_COLORS order."""
    c = tbdash.RUN_COLORS[i % len(tbdash.RUN_COLORS)]
    return _COLOR_HEX.get(c, c)


def _route_or_none(track: str) -> np.ndarray | None:
    """The track's route array, or None when the catalog lacks it."""
    try:
        return trackplots._route(track)
    except (KeyError, OSError):
        return None


def _outline_traces(route: np.ndarray) -> list[go.Scatter]:
    """The two border loops as gray plotly lines (trackplots geometry)."""
    traces = []
    for cols in (slice(2, 4), slice(4, 6)):
        border = np.vstack([route[:, cols], route[:1, cols]])
        traces.append(
            go.Scatter(
                x=border[:, 0],
                y=border[:, 1],
                mode="lines",
                line={"color": "#8c8c8c", "width": 1.0},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    return traces


def _start_trace(route: np.ndarray) -> go.Scatter:
    """The start/finish waypoint X marker."""
    return go.Scatter(
        x=[route[0, 0]],
        y=[route[0, 1]],
        mode="markers",
        marker={"symbol": "x", "size": 12, "color": "black", "line": {"width": 2}},
        name="start/finish",
        hoverinfo="name",
    )


def _run_frames(ref: RunRef, track: str) -> pd.DataFrame | None:
    """One run's telemetry for a track, filtered to that track's rows."""
    df = tbdash._load_frames(ref.frames_dir, track)
    if df is None:
        return None
    return df[df["track"] == track] if "track" in df.columns else df


def _trajectory_trace(
    d: pd.DataFrame,
    color: str,
    name: str,
    *,
    hovertemplate: str | None = None,
    dash: str = "solid",
    width: float = 1.3,
) -> go.Scatter | None:
    """One run's episode polylines as a single plotly line trace.

    Args:
        d: Telemetry rows of one run on one track.
        color: Line colour.
        name: Trace name (the legend entry, and the hover text when no
            ``hovertemplate`` is given).
        hovertemplate: Optional hover template naming the eval step.
        dash: Line dash pattern (a per-run key when colour encodes time).
        width: Line width.

    Returns:
        The line trace, or None when the table has no drawable episode.
    """
    try:
        segments = [
            s for s, _ in trackplots._episode_segments(d, "speed", tbdash._MAX_EPISODES)
        ]
    except (KeyError, ValueError):
        return None
    if not segments:
        return None
    xs: list[float | None] = []
    ys: list[float | None] = []
    for seg in segments:
        pts = seg.reshape(-1, 2)
        xs.extend(pts[:, 0].tolist() + [None])
        ys.extend(pts[:, 1].tolist() + [None])
    trace = go.Scatter(
        x=xs,
        y=ys,
        mode="lines",
        line={"color": color, "width": width, "dash": dash},
        name=name,
        legendgroup=name,
    )
    if hovertemplate is None:
        trace.hoverinfo = "name"
    else:
        trace.hovertemplate = hovertemplate
    return trace


def _halt_trace(
    d: pd.DataFrame, color: str, name: str, *, hovertemplate: str | None = None
) -> go.Scatter | None:
    """Off-track exit points (trackplots._crash_positions) as X markers.

    Args:
        d: Telemetry rows of one run on one track.
        color: Marker colour.
        name: Trace name; also the hover text when no ``hovertemplate`` is given.
        hovertemplate: Optional hover template naming the eval step.

    Returns:
        The marker trace, or None when the table recorded no off-track exit.
    """
    try:
        pts = trackplots._crash_positions(d)
    except KeyError:
        return None
    if not len(pts):
        return None
    trace = go.Scatter(
        x=pts[:, 0],
        y=pts[:, 1],
        mode="markers",
        marker={"symbol": "x", "size": 7, "color": color, "line": {"width": 1.5}},
        name=f"{name} halts",
        showlegend=False,
    )
    if hovertemplate is None:
        trace.hoverinfo = "name"
    else:
        trace.hovertemplate = hovertemplate
    return trace


def _empty_fig(message: str) -> go.Figure:
    """A blank figure carrying one centered annotation."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        showarrow=False,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        font={"size": 14},
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=320, margin={"l": 20, "r": 20, "t": 30, "b": 20})
    return fig


def _map_layout(fig: go.Figure, title: str, height: int = 560) -> go.Figure:
    """Equal-aspect map layout shared by the track maps and thumbnails."""
    fig.update_layout(
        title=title,
        height=height,
        showlegend=True,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        legend={"font": {"size": 10}},
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1)
    return fig


def step_colors(steps: Sequence[int]) -> tuple[list[str], int, int]:
    """Sequential colours for eval steps, plus the step range they span.

    Args:
        steps: Eval steps to colour, one per value in draw order.

    Returns:
        ``(colors, lo, hi)`` — one plotly colour per step, sampled from
        :data:`STEP_COLORSCALE` at that step's position between ``lo`` and
        ``hi`` (a single distinct step sits at the low end).
    """
    values = [int(step) for step in steps]
    if not values:
        return [], 0, 0
    lo, hi = min(values), max(values)
    span = hi - lo
    positions = [0.0 if span == 0 else (value - lo) / span for value in values]
    return list(sample_colorscale(STEP_COLORSCALE, positions)), lo, hi


def _step_colorbar(lo: int, hi: int) -> go.Scatter:
    """An invisible trace whose only job is drawing the eval-step colourbar."""
    return go.Scatter(
        x=[None],
        y=[None],
        mode="markers",
        marker={
            "color": [lo, hi],
            "colorscale": STEP_COLORSCALE,
            "cmin": lo,
            "cmax": hi,
            "showscale": True,
            "colorbar": {
                "title": {"text": "eval step"},
                "thickness": 12,
                "len": 0.6,
                "tickformat": ",d",
            },
        },
        name="eval step",
        showlegend=False,
        hoverinfo="skip",
        meta={"kind": "colorbar"},
    )


def _checkpoint_mode(value: str | int | None) -> tuple[str, int | None]:
    """Normalise a checkpoint-control value to ``("latest"|"all"|"step", step)``.

    Args:
        value: A control value: ``"latest"``, ``"all"``, an eval step as a
            string or int, or None for the default.

    Returns:
        The mode and, for ``"step"``, the eval step it names.
    """
    text = str(value).strip().lower() if value is not None else TRAJ_LATEST
    if text == TRAJ_ALL:
        return TRAJ_ALL, None
    if text in ("", "none", TRAJ_LATEST):
        return TRAJ_LATEST, None
    try:
        return "step", int(text)
    except ValueError:
        return TRAJ_LATEST, None


def _best_on_track(runs: Sequence[RunRef], track: str, limit: int) -> list[RunRef]:
    """The ``limit`` runs scoring best on ``track`` (unscored runs last)."""

    def key(ref: RunRef) -> tuple[float, str]:
        metrics = tbdash._as_dict(ref.record)["holdout"].get(track) or {}
        return (_rank_key(tbdash._track_score(metrics)), ref.name)

    return sorted(runs, key=key)[:limit]


def track_map_figure(
    runs: Sequence[RunRef],
    track: str,
    limit: int | None = None,
    checkpoints: str | int = TRAJ_LATEST,
) -> go.Figure:
    """Combined per-track map with eval time carried by colour.

    One path per run at its latest checkpoint by default; ``checkpoints="all"``
    draws every checkpoint and colours the paths by eval step (oldest to
    newest, with a colourbar, dashes keying the run); an int draws that eval
    step for every run that recorded it.

    Args:
        runs: Runs to overlay (sorted by name for stable colours).
        track: Evaluation track name.
        limit: Draw at most this many runs, best on ``track`` first; None
            draws every run. ``"all"`` uses :data:`STEP_RUN_LIMIT`, since each
            drawn checkpoint reads one telemetry parquet.
        checkpoints: ``"latest"`` (default), ``"all"``, or an eval step to
            draw for every run.

    Returns:
        The plotly figure; annotations explain a missing route or missing
        telemetry instead of raising.
    """
    fig = go.Figure()
    route = _route_or_none(track)
    if route is None:
        return _empty_fig(f"no route in the catalog for {track!r}")
    for trace in _outline_traces(route):
        fig.add_trace(trace)
    fig.add_trace(_start_trace(route))
    mode, wanted = _checkpoint_mode(checkpoints)
    refs = list(runs)
    note = ""
    cap = STEP_RUN_LIMIT if mode == TRAJ_ALL else limit
    if cap is not None and len(refs) > cap:
        refs = _best_on_track(refs, track, cap)
        scored = any(
            math.isfinite(
                tbdash._track_score(tbdash._as_dict(ref.record)["holdout"].get(track) or {})
            )
            for ref in runs
        )
        note = f" — {'best' if scored else 'first'} {cap} of {len(runs):,}"
    refs = sorted(refs, key=lambda r: r.name)
    drawn: list[tuple[RunRef, dict]] = []
    for ref in refs:
        entries = track_step_frames(ref, track)
        if mode == "step":
            entries = [entry for entry in entries if entry["step"] == wanted]
        elif mode == TRAJ_LATEST:
            entries = entries[-1:]
        drawn.extend((ref, entry) for entry in entries)
    dashes = ("solid", "dash", "dot", "dashdot", "longdash", "longdashdot")
    run_index = {name: i for i, name in enumerate(sorted({r.name for r, _ in drawn}))}
    ref_index = {ref.name: i for i, ref in enumerate(refs)}
    colors: list[str] = []
    lo = hi = 0
    if mode == TRAJ_ALL:
        drawn.sort(key=lambda pair: (pair[1]["step"], pair[0].name))
        colors, lo, hi = step_colors([entry["step"] for _, entry in drawn])
    else:
        colors = [_color(ref_index[ref.name]) for ref, _ in drawn]
    for (ref, entry), color in zip(drawn, colors):
        label = f"{ref.name} · {entry['label']}"
        hover = f"{label}<extra></extra>"
        line = _trajectory_trace(
            entry["frames"],
            color,
            label,
            hovertemplate=hover,
            dash=(
                dashes[run_index[ref.name] % len(dashes)]
                if mode == TRAJ_ALL
                else "solid"
            ),
            width=1.2,
        )
        if line is not None:
            line.meta = {"kind": "path", "run": ref.name, "step": entry["step"]}
            fig.add_trace(line)
        halts = _halt_trace(entry["frames"], color, label, hovertemplate=hover)
        if halts is not None:
            halts.meta = {"kind": "halts", "run": ref.name, "step": entry["step"]}
            fig.add_trace(halts)
    if mode == TRAJ_ALL and len({entry["step"] for _, entry in drawn}) > 1:
        fig.add_trace(_step_colorbar(lo, hi))
    if not drawn:
        fig.add_annotation(
            text="no telemetry for this track at the chosen checkpoint",
            showarrow=False,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.05,
            font={"size": 12, "color": "gray"},
        )
    if mode == TRAJ_ALL:
        head = (
            f"{track} — trajectories · every checkpoint{note}"
            f"<br><sup>colour = eval step {lo:,}→{hi:,} · dash = run · "
            "X = start/finish, × = off-track exit</sup>"
        )
    elif mode == "step":
        head = (
            f"{track} — trajectories · eval @ {wanted:,}{note}"
            f"<br><sup>X = start/finish, × = off-track exit</sup>"
        )
    else:
        head = (
            f"{track} — trajectories · latest checkpoint per run{note}"
            f"<br><sup>X = start/finish, × = off-track exit</sup>"
        )
    fig = _map_layout(fig, head)
    if mode == TRAJ_ALL:
        fig.update_layout(showlegend=False)
    return fig


def track_checkpoint_rows(ref: RunRef) -> dict[str, list[dict]]:
    """Every drawable checkpoint of a run, grouped by track, oldest step first.

    Args:
        ref: The run whose ``eval_*.parquet`` / ``final.parquet`` checkpoints
            and ``holdout_<track>.parquet`` recordings are read.

    Returns:
        Track name -> one row per distinct eval step: ``track``, ``step``,
        ``label``, ``kind``, the outcome counts of
        :func:`_holdout_counts` and ``frames`` (that step's rows on the
        track). Empty when the run kept no eval telemetry.
    """
    out: dict[str, list[dict]] = {}
    for checkpoint in trajectory_checkpoints(ref):
        try:
            df = _eval_frames(ref, checkpoint["path"], _CHECKPOINT_COLUMNS)
        except Exception as e:  # noqa: BLE001 - one bad file never hides the rest
            print(
                f"[dash] checkpoint {checkpoint['path']} unreadable "
                f"({type(e).__name__}: {e})"
            )
            continue
        if "track" not in df.columns:
            continue
        for track, d in df.groupby("track", observed=True):
            out.setdefault(str(track), []).append(
                {
                    "track": str(track),
                    "step": int(checkpoint["step"]),
                    "label": checkpoint["label"],
                    "kind": checkpoint["kind"],
                    **_holdout_counts(d),
                    "frames": d,
                }
            )
    step = _record_step(ref)
    for path in sorted(glob.glob(os.path.join(ref.frames_dir or "", "holdout_*.parquet"))):
        try:
            d = _eval_frames(ref, path, _CHECKPOINT_COLUMNS)
        except Exception as e:  # noqa: BLE001 - one bad file never hides the rest
            print(
                f"[dash] holdout {_track_from_path(path)!r} unreadable "
                f"({type(e).__name__}: {e})"
            )
            continue
        for track in _telemetry_tracks(path, d):
            if track in out:
                continue
            frames = d[d["track"] == track] if "track" in d.columns else d
            if not len(frames):
                continue
            out[track] = [
                {
                    "track": track,
                    "step": step,
                    "label": f"final @ {step:,}" if step else "final",
                    "kind": "final",
                    **_holdout_counts(frames),
                    "frames": frames,
                }
            ]
    for track, rows in out.items():
        by_step: dict[int, dict] = {}
        for row in rows:
            prev = by_step.get(row["step"])
            if prev is None or (row["kind"] == "final" and prev["kind"] != "final"):
                by_step[row["step"]] = row
        out[track] = [by_step[step] for step in sorted(by_step)]
    return out


def checkpoint_eligible(
    row: dict, min_episodes: int = MIN_EVAL_EPISODES
) -> bool:
    """True when a checkpoint's track cell is a usable outcome estimate.

    A checkpoint with fewer than ``min_episodes`` ended episodes is context
    only: its clean-lap rate moves by a whole episode per result and cannot be
    called best or worst.

    Args:
        row: One checkpoint row from :func:`track_checkpoint_rows`.
        min_episodes: Ended episodes a checkpoint needs to be eligible.

    Returns:
        True when the row has a finite clean-lap rate over at least
        ``min_episodes`` ended episodes.
    """
    clean = row.get("clean")
    if clean is None:
        return False
    try:
        value = float(clean)
        episodes = int(row.get("episodes") or 0)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and episodes >= min_episodes


def eligible_checkpoints(
    rows: Sequence[dict], min_episodes: int = MIN_EVAL_EPISODES
) -> list[dict]:
    """The checkpoints of one track that clear the episode guard, oldest first.

    Args:
        rows: One track's checkpoint rows from :func:`track_checkpoint_rows`.
        min_episodes: Ended episodes a checkpoint needs to be eligible.

    Returns:
        The eligible rows in eval-step order; empty when none qualifies.
    """
    return sorted(
        (row for row in rows if checkpoint_eligible(row, min_episodes)),
        key=lambda row: row["step"],
    )


def track_checkpoint_rank(
    rows_by_track: dict[str, list[dict]],
    min_episodes: int = MIN_EVAL_EPISODES,
) -> list[tuple[str, float, int]]:
    """Tracks ranked by mean clean-lap rate over their eligible checkpoints.

    Checkpoints below the episode guard are ignored: a one-episode eval would
    otherwise decide which track is called worst.

    Args:
        rows_by_track: :func:`track_checkpoint_rows` output.
        min_episodes: Ended episodes a checkpoint needs to be eligible.

    Returns:
        ``(track, mean_clean, n_eligible)`` tuples, worst first; tracks with
        no eligible checkpoint are dropped because nothing can rank them.
    """
    ranked: list[tuple[str, float, int]] = []
    for track, rows in rows_by_track.items():
        values = [row["clean"] for row in eligible_checkpoints(rows, min_episodes)]
        if values:
            ranked.append((track, float(np.mean(values)), len(values)))
    return sorted(ranked, key=lambda row: (row[1], row[0]))


def checkpoint_extremes(
    rows: Sequence[dict], min_episodes: int = MIN_EVAL_EPISODES
) -> tuple[dict | None, dict | None]:
    """The best and worst eligible checkpoint of one track.

    Ties break towards the ends of training — the latest step for the best, the
    earliest for the worst — so the pair stays a training-time contrast instead
    of collapsing onto the same checkpoint. Checkpoints below the episode guard
    never become best or worst.

    Args:
        rows: One track's checkpoint rows from :func:`track_checkpoint_rows`.
        min_episodes: Ended episodes a checkpoint needs to be eligible.

    Returns:
        ``(best, worst)`` among eligible checkpoints; ``(None, None)`` when
        fewer than two qualify, since a single checkpoint is not a contrast.
    """
    scored = eligible_checkpoints(rows, min_episodes)
    if len(scored) < 2:
        return None, None
    best = max(scored, key=lambda row: (row["clean"], row["step"]))
    worst = min(scored, key=lambda row: (row["clean"], row["step"]))
    return best, worst


def _final_episodes(rows: Sequence[dict]) -> int:
    """Ended episodes at the newest checkpoint of one track (0 when none)."""
    if not rows:
        return 0
    newest = max(rows, key=lambda row: row["step"])
    try:
        return int(newest.get("episodes") or 0)
    except (TypeError, ValueError):
        return 0


def _contrast_caption(
    rows: Sequence[dict], min_episodes: int
) -> str:
    """The plain-text verdict of the episode guard for one comparison.

    Args:
        rows: The view's per-track rows (each with ``eligible`` and
            ``final_episodes``); empty when no track could be ranked.
        min_episodes: Ended episodes a checkpoint needs to be eligible.

    Returns:
        A sentence naming the threshold, and the shortfall when the contrast
        is not available.
    """
    if not rows or any(int(row.get("eligible") or 0) < 2 for row in rows):
        have = max((_final_episodes_count(row) for row in rows), default=0)
        return (
            "insufficient episodes per checkpoint for a best/worst contrast "
            f"(need ≥{min_episodes} per checkpoint; final has {have})"
        )
    return (
        f"best/worst contrast available (two or more checkpoints with "
        f"≥{min_episodes} ended episodes on both tracks)"
    )


def _final_episodes_count(row: dict) -> int:
    """``final_episodes`` of a comparison row as an int (0 when absent)."""
    try:
        return int(row.get("final_episodes") or 0)
    except (TypeError, ValueError):
        return 0


def checkpoint_compare(
    ref: RunRef, min_episodes: int = MIN_EVAL_EPISODES
) -> dict:
    """The run's worst and best track, each at its best and worst checkpoint.

    Tracks are ranked by mean clean-lap rate over their eligible checkpoints,
    so a track is never called worst because of one thin eval, and a contrast is
    only offered when both tracks have two or more eligible checkpoints.

    Args:
        ref: The run whose eval telemetry is read.
        min_episodes: Ended episodes a checkpoint needs to be eligible.

    Returns:
        Dict with ``run``, ``rows`` (``label`` "worst track" / "best track",
        ``track``, ``best`` / ``worst`` checkpoint rows, ``eligible`` count and
        ``final_episodes``), ``sufficient`` (both rows carry a real contrast),
        ``caption`` (the plain-text guard verdict), ``min_episodes`` and
        ``error`` (a reason when nothing could be ranked, else None).
    """
    by_track = track_checkpoint_rows(ref)
    ranked = track_checkpoint_rank(by_track, min_episodes)
    if not ranked:
        view = {
            "run": ref.name,
            "rows": [],
            "sufficient": False,
            "min_episodes": min_episodes,
            "caption": "",
            "error": (
                f"no eval checkpoint has ≥{min_episodes} ended episodes "
                "on any track"
            ),
        }
        view["caption"] = _contrast_caption([], min_episodes)
        return view
    rows = []
    for label, track in (("worst track", ranked[0][0]), ("best track", ranked[-1][0])):
        entries = by_track[track]
        best, worst = checkpoint_extremes(entries, min_episodes)
        rows.append(
            {
                "label": label,
                "track": track,
                "best": best,
                "worst": worst,
                "eligible": len(eligible_checkpoints(entries, min_episodes)),
                "final_episodes": _final_episodes(entries),
            }
        )
    sufficient = all(row["eligible"] >= 2 for row in rows)
    return {
        "run": ref.name,
        "rows": rows,
        "sufficient": sufficient,
        "min_episodes": min_episodes,
        "caption": _contrast_caption(rows, min_episodes),
        "error": None,
    }


def checkpoint_caption(view: dict) -> str:
    """The on-screen guard line under the checkpoint comparison.

    Args:
        view: A :func:`checkpoint_compare` result.

    Returns:
        Markdown naming the threshold, and — when the contrast is not
        available — why, how thin the evals are, and which panel carries the
        contrast the data does support.
    """
    need = view["min_episodes"]
    if view["error"]:
        return (
            f"**Checkpoint contrast — not available.** {view['error']}. "
            f"The guard needs ≥{need} ended episodes per checkpoint."
        )
    if view["sufficient"]:
        return f"**Checkpoint contrast.** {view['caption']}."
    have = max((_final_episodes_count(row) for row in view["rows"]), default=0)
    return (
        "**Checkpoint contrast — not available (data limit, not a bug).** "
        f"{view['caption']}. The periodic evals record only 1–2 episodes per "
        "track, so every track has a single eligible checkpoint and there is no "
        "best-vs-worst pair to draw. The panel below compares runs at their "
        f"final holdout instead, where each point carries {have} episodes."
    )



def _compare_titles(row: dict) -> list[str]:
    """Subplot titles of one track row: best checkpoint, then worst checkpoint."""
    titles = []
    for label, entry in (("best checkpoint", row["best"]), ("worst checkpoint", row["worst"])):
        if entry is None:
            titles.append(f"{row['label']} · {row['track']}<br><sup>{label}: none</sup>")
            continue
        titles.append(
            f"{row['label']} · {row['track']}<br><sup>{label} {entry['label']} · "
            f"{_pct(entry['clean'])} clean · {entry['episodes']:,} eps</sup>"
        )
    return titles


def _insufficient_contrast_figure(ref: RunRef, view: dict) -> go.Figure:
    """The honest placeholder when no track has two eligible checkpoints.

    Args:
        ref: The run the panel describes.
        view: A :func:`checkpoint_compare` result whose ``sufficient`` is False.

    Returns:
        A figure stating the guard, the sample size and what each track has,
        so the panel reads as a data limit rather than a failure.
    """
    fig = go.Figure()
    detail = "<br>".join(
        f"{row['label']}: {row['track']} — {row['eligible']} eligible "
        f"checkpoint{'s' if row['eligible'] != 1 else ''}, "
        f"final has {row['final_episodes']:,} eps"
        for row in view["rows"]
    )
    text = view["caption"]
    if detail:
        text = f"{text}<br><br>{detail}"
    fig.add_annotation(
        text=text,
        showarrow=False,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        align="left",
        font={"size": 13, "color": "#444444"},
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(
        title=f"{ref.name}<br>worst track vs best track, at their best and worst eval"
        f"<br><sup>episode guard: ≥{view['min_episodes']} ended episodes per checkpoint</sup>",
        height=360,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 100, "b": 20},
    )
    return fig


def checkpoint_compare_figure(ref: RunRef, view: dict | None = None) -> go.Figure:
    """2x2: the run's worst and best track, each at its best and worst eval.

    Row 1 is the worst track and row 2 the best; the left column is each
    track's best eval and the right its worst, so a track that is bad only
    early separates from one that is bad at every checkpoint.

    Args:
        ref: The run to draw.
        view: Optional cached :func:`checkpoint_compare` result.

    Returns:
        The plotly figure, or the message figure when nothing is comparable or
        no track clears the episode guard twice.
    """
    view = checkpoint_compare(ref) if view is None else view
    if view["error"]:
        return _empty_fig(f"{ref.name} — {view['error']}")
    if not view["sufficient"]:
        return _insufficient_contrast_figure(ref, view)
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[title for row in view["rows"] for title in _compare_titles(row)],
        horizontal_spacing=0.06,
        vertical_spacing=0.12,
    )
    for i, row in enumerate(view["rows"]):
        route = _route_or_none(row["track"])
        for j, (key, accent) in enumerate((("best", "#2ca02c"), ("worst", "#d62728"))):
            entry = row[key]
            if entry is None:
                continue
            if route is not None:
                for trace in _outline_traces(route):
                    fig.add_trace(trace, row=i + 1, col=j + 1)
                fig.add_trace(_start_trace(route), row=i + 1, col=j + 1)
            d = entry["frames"]
            try:
                sample = _episode_subset(
                    d,
                    sample_episodes(_episode_keys(d), CHECKPOINT_DRAW_EPISODES, 0),
                )
                polylines = _polylines(sample)
                exits = trackplots._crash_positions(sample)
            except (KeyError, ValueError):
                polylines, exits = [], np.zeros((0, 2))
            if polylines:
                xs, ys = _polyline_xy(polylines)
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines",
                        line={"color": accent, "width": 1.0},
                        showlegend=False,
                        hovertemplate=f"{ref.name} · {entry['label']}<extra></extra>",
                        meta={
                            "kind": "path",
                            "track": row["track"],
                            "step": entry["step"],
                            "which": key,
                        },
                    ),
                    row=i + 1,
                    col=j + 1,
                )
            if len(exits):
                fig.add_trace(
                    go.Scatter(
                        x=exits[:, 0],
                        y=exits[:, 1],
                        mode="markers",
                        marker={"symbol": "x", "size": 6, "color": "#111111"},
                        showlegend=False,
                        hovertemplate=f"{ref.name} · {entry['label']} exit<extra></extra>",
                        meta={"kind": "halts", "track": row["track"], "step": entry["step"]},
                    ),
                    row=i + 1,
                    col=j + 1,
                )
            axis = i * 2 + j + 1
            anchor = "x" if axis == 1 else f"x{axis}"
            fig.update_yaxes(scaleanchor=anchor, scaleratio=1, row=i + 1, col=j + 1)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(
        title=f"{ref.name}<br>worst track vs best track, at their best and worst eval"
        "<br><sup>rows ranked by mean clean-lap over the run's eval checkpoints · "
        "rates recomputed from the checkpoint telemetry "
        "(holdout_&lt;track&gt;.parquet for the final holdout)</sup>",
        height=720,
        showlegend=False,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 100, "b": 20},
    )
    return fig


def run_thumbnails_figure(ref: RunRef) -> go.Figure:
    """One mini-map per holdout track of a single run, as a subplot grid.

    Args:
        ref: The selected run.

    Returns:
        The plotly figure (3 columns); a placeholder when the run has no
        per-track holdout.
    """
    tracks = sorted(tbdash._as_dict(ref.record)["holdout"])
    if not tracks:
        return _empty_fig(f"{ref.name} has no per-track holdout")
    cols = min(3, len(tracks))
    rows = math.ceil(len(tracks) / cols)
    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=tracks,
        horizontal_spacing=0.06,
        vertical_spacing=0.12,
    )
    for i, track in enumerate(tracks):
        r, c = divmod(i, cols)
        route = _route_or_none(track)
        if route is not None:
            for trace in _outline_traces(route):
                fig.add_trace(trace, row=r + 1, col=c + 1)
            fig.add_trace(_start_trace(route), row=r + 1, col=c + 1)
        d = _run_frames(ref, track)
        if d is not None:
            line = _trajectory_trace(d, _color(i), ref.name)
            if line is not None:
                line.update(showlegend=False)
                fig.add_trace(line, row=r + 1, col=c + 1)
            halts = _halt_trace(d, _color(i), ref.name)
            if halts is not None:
                fig.add_trace(halts, row=r + 1, col=c + 1)
        axis = i + 1
        anchor = "x" if axis == 1 else f"x{axis}"
        fig.update_yaxes(scaleanchor=anchor, scaleratio=1, row=r + 1, col=c + 1)
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    fig.update_layout(
        height=300 * rows,
        showlegend=False,
        title=f"{ref.name} — per-track maps",
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def _record_step(ref: RunRef) -> int:
    """The env-step a run's final recording belongs to (0 when unknown).

    Args:
        ref: The run whose record is read.

    Returns:
        ``train["total_env_steps"]``, else the spec's, else the last periodic
        eval's frame count, else 0.
    """
    data = tbdash._as_dict(ref.record)
    return int(
        (ref.record.train or {}).get("total_env_steps")
        or (data["spec"] or {}).get("total_env_steps")
        or tbdash._eval_step(data)
    )


def trajectory_checkpoints(ref: RunRef) -> list[dict]:
    """The run's eval checkpoints that have telemetry on disk, in step order.

    Args:
        ref: The run whose ``telemetry/`` directory is scanned.

    Returns:
        One dict per ``eval_<frames>.parquet`` and the final ``final.parquet``
        checkpoint: ``label`` (display name), ``path`` (absolute parquet),
        ``step`` (eval frame count) and ``kind`` (``"eval"``/``"final"``).
        Empty when the run kept no eval telemetry.
    """
    directory = ref.frames_dir
    if not directory:
        return []
    out: list[dict] = []
    for path in sorted(glob.glob(os.path.join(directory, "eval_*.parquet"))):
        match = re.fullmatch(r"eval_(\d+)\.parquet", os.path.basename(path))
        if match is None:
            continue
        step = int(match.group(1))
        out.append(
            {
                "label": f"eval @ {step:,}",
                "path": path,
                "step": step,
                "kind": "eval",
            }
        )
    final = os.path.join(directory, "final.parquet")
    if os.path.isfile(final):
        step = _record_step(ref)
        out.append(
            {
                "label": f"final @ {step:,}" if step else "final",
                "path": final,
                "step": step,
                "kind": "final",
            }
        )
    out.sort(key=lambda c: (c["step"], c["kind"] != "eval"))
    return out


def _checkpoint_frames(
    ref: RunRef, track: str, checkpoint: dict
) -> pd.DataFrame | None:
    """One checkpoint's telemetry rows on one track, else None.

    The final checkpoint prefers the run's ``holdout_<track>.parquet``: that
    per-track recording is the same eval written for one track, and it is the
    only place the holdout-only tracks appear at all.

    Args:
        ref: The run the checkpoint belongs to.
        track: Track whose rows are kept.
        checkpoint: A :func:`trajectory_checkpoints` entry.

    Returns:
        The track's rows, or None when the checkpoint recorded none there.
    """
    paths = []
    if checkpoint.get("kind") == "final" and ref.frames_dir:
        paths.append(os.path.join(ref.frames_dir, f"holdout_{track}.parquet"))
    paths.append(checkpoint["path"])
    for path in paths:
        if not path or not os.path.isfile(path):
            continue
        try:
            df = _eval_frames(ref, path, _CHECKPOINT_COLUMNS)
        except Exception as e:  # noqa: BLE001 - an unreadable file is a view state
            print(f"[dash] checkpoint {path} unreadable ({type(e).__name__}: {e})")
            continue
        d = df[df["track"] == track] if "track" in df.columns else df
        if len(d):
            return d
    return None


def track_step_frames(ref: RunRef, track: str) -> list[dict]:
    """One run's drawable checkpoints on one track, oldest eval step first.

    Args:
        ref: The run to read.
        track: Track whose rows are kept.

    Returns:
        One dict per distinct eval step: the :func:`trajectory_checkpoints`
        entry plus ``frames`` (that step's telemetry on ``track``). A run that
        only kept ``holdout_<track>.parquet`` contributes one
        ``kind="holdout"`` entry. Empty when nothing was recorded on the track.
    """
    entries: list[dict] = []
    for checkpoint in trajectory_checkpoints(ref):
        frames = _checkpoint_frames(ref, track, checkpoint)
        if frames is not None:
            entries.append({**checkpoint, "frames": frames})
    if not entries:
        frames = _run_frames(ref, track)
        if frames is not None:
            step = _record_step(ref)
            entries.append(
                {
                    "label": f"holdout @ {step:,}" if step else "holdout",
                    "path": os.path.join(
                        ref.frames_dir or "", f"holdout_{track}.parquet"
                    ),
                    "step": step,
                    "kind": "holdout",
                    "frames": frames,
                }
            )
    by_step: dict[int, dict] = {}
    for entry in entries:
        prev = by_step.get(entry["step"])
        if prev is None or (entry["kind"] == "final" and prev["kind"] != "final"):
            by_step[entry["step"]] = entry
    return [by_step[step] for step in sorted(by_step)]


def checkpoint_tracks(path: str) -> list[str]:
    """The track names one eval telemetry parquet recorded, sorted.

    Args:
        path: A telemetry ``.parquet`` file.

    Returns:
        The unique track names in the file; empty when it is unreadable or
        carries no ``track`` column.
    """
    try:
        df = telemetry.load_telemetry(path, columns=("track",))
    except Exception as e:  # noqa: BLE001 - an unreadable file is a view state
        print(f"[dash] checkpoint tracks unreadable {path} ({type(e).__name__}: {e})")
        return []
    if "track" not in df.columns:
        return []
    return sorted({str(t) for t in df["track"].dropna().unique()})


def sample_episodes(
    keys: Sequence[tuple[int, int]], k: int, seed: int = 0
) -> list[tuple[int, int]]:
    """A seeded, order-stable sample of ``(env, episode)`` keys.

    Args:
        keys: Episode keys in any order; duplicates are dropped.
        k: Maximum keys returned; ``k <= 0`` or ``k >= len(keys)`` keeps all.
        seed: RNG seed, so a redraw with the same seed draws the same paths.

    Returns:
        The sampled keys in ascending ``(env, episode)`` order.
    """
    unique = sorted({(int(env), int(ep)) for env, ep in keys})
    if k <= 0 or int(k) >= len(unique):
        return unique
    rng = np.random.default_rng(seed)
    picked = np.sort(rng.choice(len(unique), size=int(k), replace=False))
    return [unique[int(i)] for i in picked]


def _episode_keys(d: pd.DataFrame) -> list[tuple[int, int]]:
    """Episode keys of one track with at least two non-terminal poses.

    Args:
        d: Telemetry rows filtered to one track.

    Returns:
        ``(env, episode)`` tuples in ascending order.
    """
    if not {"env", "episode", "done"} <= set(d.columns):
        return []
    live = d[~d["done"].astype(bool)]
    sizes = live.groupby(["env", "episode"], observed=True).size()
    return [(int(env), int(ep)) for env, ep in sizes.index[sizes >= 2]]


def _episode_subset(d: pd.DataFrame, keys: Sequence[tuple[int, int]]) -> pd.DataFrame:
    """Rows of the chosen ``(env, episode)`` keys, original order kept.

    Args:
        d: Telemetry rows filtered to one track.
        keys: Episode keys to keep.

    Returns:
        The filtered DataFrame.
    """
    index = pd.MultiIndex.from_arrays(
        [d["env"].astype(np.int64), d["episode"].astype(np.int64)]
    )
    return d[index.isin(list(keys))]


def _polylines(d: pd.DataFrame) -> list[np.ndarray]:
    """Per-episode pose polylines using trackplots' segment rules.

    Args:
        d: Telemetry rows of the episodes to draw.

    Returns:
        One ``(N, 2)`` pose array per drawable episode.
    """
    out = []
    for segments, _ in trackplots._episode_segments(d, "speed", None):
        out.append(np.concatenate([segments[:, 0, :], segments[-1:, 1, :]], axis=0))
    return out


def trajectory_payload(
    ref: RunRef, path: str, track: str, k: int = 0, seed: int = 0
) -> dict:
    """Drawable trajectories of one eval checkpoint on one track.

    Args:
        ref: The run the checkpoint belongs to.
        path: ``eval_*.parquet`` or ``final.parquet`` checkpoint.
        track: Track to draw.
        k: Episodes to sample (``0`` keeps every episode).
        seed: Sampling seed.

    Returns:
        Dict with ``episodes_total``, ``episodes_drawn``, ``polylines``
        (``(N, 2)`` pose arrays), ``exits`` (``(M, 2)`` off-track poses) and
        ``error`` (a human-readable reason when nothing is drawable, else
        None).
    """
    empty = {
        "episodes_total": 0,
        "episodes_drawn": 0,
        "polylines": [],
        "exits": np.zeros((0, 2)),
        "error": None,
    }
    try:
        df = _eval_frames(ref, path, _TRAJ_COLUMNS)
    except Exception as e:  # noqa: BLE001 - the panel states the failure
        return {**empty, "error": f"telemetry unreadable ({type(e).__name__}: {e})"}
    d = df[df["track"] == track] if "track" in df.columns else df
    if d.empty:
        return {**empty, "error": f"the checkpoint has no rows for {track!r}"}
    keys = _episode_keys(d)
    if not keys:
        return {**empty, "error": f"the checkpoint has no drawable episodes for {track!r}"}
    drawn = _episode_subset(d, sample_episodes(keys, k, seed))
    try:
        polylines = _polylines(drawn)
        exits = trackplots._crash_positions(drawn)
    except (KeyError, ValueError) as e:
        return {**empty, "error": f"telemetry not drawable ({type(e).__name__}: {e})"}
    return {
        "episodes_total": len(keys),
        "episodes_drawn": len(polylines),
        "polylines": polylines,
        "exits": exits,
        "error": None,
    }


def _polyline_xy(polylines: Sequence[np.ndarray]) -> tuple[list, list]:
    """Stitch pose arrays into x/y lists with ``None`` gaps between episodes.

    Args:
        polylines: ``(N, 2)`` pose arrays, one per episode.

    Returns:
        ``(xs, ys)`` lists for one plotly line trace.
    """
    xs: list = []
    ys: list = []
    for pts in polylines:
        xs.extend(pts[:, 0].tolist() + [None])
        ys.extend(pts[:, 1].tolist() + [None])
    return xs, ys


def _trajectory_figure(
    ref: RunRef, payload: dict, track: str, label: str
) -> go.Figure:
    """Draw a sampled trajectory payload over the track outline.

    Args:
        ref: The run being drawn (named in the title).
        payload: A :func:`trajectory_payload` result.
        track: Track whose route draws the outline.
        label: Checkpoint label shown in the title.

    Returns:
        The plotly figure, or the message figure when the payload is empty.
    """
    if payload.get("error"):
        return _empty_fig(f"{ref.name} — {payload['error']}")
    route = _route_or_none(track)
    if route is None:
        return _empty_fig(f"no route in the catalog for {track!r}")
    fig = go.Figure()
    for trace in _outline_traces(route):
        fig.add_trace(trace)
    fig.add_trace(_start_trace(route))
    if payload["polylines"]:
        xs, ys = _polyline_xy(payload["polylines"])
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line={"color": "#1f77b4", "width": 1.2},
                name="trajectories",
                hoverinfo="skip",
            )
        )
    exits = payload["exits"]
    if len(exits):
        fig.add_trace(
            go.Scatter(
                x=exits[:, 0],
                y=exits[:, 1],
                mode="markers",
                marker={
                    "symbol": "x",
                    "size": 8,
                    "color": "#d62728",
                    "line": {"width": 1.2, "color": "#7f0000"},
                },
                name="off-track exit",
                hovertemplate="exit at (%{x:.2f}, %{y:.2f})<extra></extra>",
            )
        )
    note = (
        f"showing {payload['episodes_drawn']:,} of {payload['episodes_total']:,} "
        f"episodes (seeded sample) · {len(exits):,} off-track exits"
    )
    fig = _map_layout(
        fig, f"{track} — {ref.name} · {label}<br><sup>{note}</sup>"
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def trajectory_figure(
    ref: RunRef,
    checkpoint: dict | str,
    track: str,
    *,
    label: str | None = None,
    k: int = 0,
    seed: int = 0,
) -> go.Figure:
    """The per-eval trajectory panel for one checkpoint and one track.

    Args:
        ref: The run to draw.
        checkpoint: A :func:`trajectory_checkpoints` entry, or its parquet path.
        track: Track to draw.
        label: Title label; defaults to the matching checkpoint entry's label.
        k: Episodes to sample (``0`` keeps every episode).
        seed: Sampling seed.

    Returns:
        The plotly figure (message figure when nothing is drawable).
    """
    if isinstance(checkpoint, str):
        path = checkpoint
        known = next(
            (c for c in trajectory_checkpoints(ref) if c["path"] == path), None
        )
        label = label or (known["label"] if known else os.path.basename(path))
    else:
        path = checkpoint["path"]
        label = label or checkpoint["label"]
    payload = trajectory_payload(ref, path, track, k, seed)
    return _trajectory_figure(ref, payload, track, label)


def trajectory_steps(ref: RunRef, track: str, k: int = 0, seed: int = 0) -> dict:
    """Every checkpoint's sampled trajectories on one track, oldest step first.

    Args:
        ref: The run to read.
        track: Track to draw.
        k: Episodes sampled per checkpoint (``0`` keeps every episode).
        seed: Sampling seed.

    Returns:
        Dict with ``steps`` (one entry per checkpoint: ``label``, ``step``,
        ``episodes_total``, ``episodes`` (ended), ``clean``, ``eligible``,
        ``episodes_drawn``, ``polylines``, ``exits``), ``colors`` (one colour
        per checkpoint, oldest first), ``lo``/``hi`` (the step range) and
        ``error`` (a reason when nothing is drawable).
    """
    entries = track_step_frames(ref, track)
    if not entries:
        return {
            "steps": [],
            "colors": [],
            "lo": 0,
            "hi": 0,
            "error": f"no eval checkpoint recorded {track!r}",
        }
    steps = []
    for entry in entries:
        d = entry["frames"]
        keys = _episode_keys(d)
        drawn = _episode_subset(d, sample_episodes(keys, k, seed))
        try:
            counts = _holdout_counts(d)
        except (KeyError, ValueError):
            counts = {"episodes": 0, "clean": float("nan")}
        try:
            polylines = _polylines(drawn)
            exits = trackplots._crash_positions(drawn)
        except (KeyError, ValueError):
            polylines, exits = [], np.zeros((0, 2))
        row = {"clean": counts["clean"], "episodes": counts["episodes"]}
        steps.append(
            {
                "label": entry["label"],
                "step": entry["step"],
                "episodes_total": len(keys),
                "episodes": counts["episodes"],
                "clean": counts["clean"],
                "eligible": checkpoint_eligible(row),
                "episodes_drawn": len(polylines),
                "polylines": polylines,
                "exits": exits,
            }
        )
    colors, lo, hi = step_colors([entry["step"] for entry in steps])
    error = None if any(entry["polylines"] for entry in steps) else (
        f"no drawable episode at any checkpoint on {track!r}"
    )
    return {"steps": steps, "colors": colors, "lo": lo, "hi": hi, "error": error}


def trajectory_steps_figure(
    ref: RunRef, track: str, k: int = 0, seed: int = 0
) -> go.Figure:
    """One trace per eval checkpoint on a track, coloured by eval step.

    Args:
        ref: The run to draw.
        track: Track to draw.
        k: Episodes sampled per checkpoint (``0`` keeps every episode).
        seed: Sampling seed.

    Returns:
        The plotly figure, or the message figure when nothing is drawable.
    """
    payload = trajectory_steps(ref, track, k, seed)
    if payload["error"]:
        return _empty_fig(f"{ref.name} — {payload['error']}")
    route = _route_or_none(track)
    if route is None:
        return _empty_fig(f"no route in the catalog for {track!r}")
    fig = go.Figure()
    for trace in _outline_traces(route):
        fig.add_trace(trace)
    fig.add_trace(_start_trace(route))
    total = 0
    drawn = 0
    thin = 0
    for entry, color in zip(payload["steps"], payload["colors"]):
        total += entry["episodes_total"]
        drawn += entry["episodes_drawn"]
        if not entry["eligible"]:
            thin += 1
            color = THIN_CHECKPOINT_COLOR
        hover = (
            f"{ref.name} · {entry['label']} · {entry['episodes']:,} eps"
            f"{'' if entry['eligible'] else ' (context: below the episode guard)'}"
            "<extra></extra>"
        )
        if entry["polylines"]:
            xs, ys = _polyline_xy(entry["polylines"])
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line={
                        "color": color,
                        "width": 1.2,
                        "dash": "solid" if entry["eligible"] else "dot",
                    },
                    name=entry["label"],
                    hovertemplate=hover,
                    meta={
                        "kind": "path",
                        "run": ref.name,
                        "step": entry["step"],
                        "episodes": entry["episodes"],
                        "eligible": entry["eligible"],
                    },
                )
            )
        exits = entry["exits"]
        if len(exits):
            fig.add_trace(
                go.Scatter(
                    x=exits[:, 0],
                    y=exits[:, 1],
                    mode="markers",
                    marker={"symbol": "x", "size": 7, "color": color},
                    name=f"{entry['label']} exits",
                    showlegend=False,
                    hovertemplate=hover,
                    meta={"kind": "halts", "run": ref.name, "step": entry["step"]},
                )
            )
    if len({entry["step"] for entry in payload["steps"]}) > 1:
        fig.add_trace(_step_colorbar(payload["lo"], payload["hi"]))
    guard = (
        f" · {thin} below ≥{MIN_EVAL_EPISODES} eps: grey, dashed context"
        if thin
        else ""
    )
    fig = _map_layout(
        fig,
        f"{track} — {ref.name}<br>{len(payload['steps'])} checkpoints · colour = eval step "
        f"{payload['lo']:,}→{payload['hi']:,}<br><sup>showing {drawn:,} of {total:,} "
        f"episodes per checkpoint (seeded sample){guard}</sup>",
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def _track_from_path(path: str) -> str:
    """The track name a telemetry file is named for, with no extension guessing.

    ``holdout_2022_may_pro.parquet`` -> ``2022_may_pro``; only the exact
    ``.parquet`` suffix and the ``holdout_`` prefix are removed, so a file with
    any other suffix cannot grow a phantom character into the track name.

    Args:
        path: A telemetry ``.parquet`` path.

    Returns:
        The file stem with the ``holdout_`` prefix removed.
    """
    stem = os.path.splitext(os.path.basename(path))[0]
    if stem.startswith("holdout_"):
        stem = stem[len("holdout_"):]
    return stem


def _frame_track_names(df: pd.DataFrame) -> list[str]:
    """The distinct ``track`` values a telemetry table carries, first-seen order.

    Args:
        df: A telemetry table.

    Returns:
        The data's own track names (empty when the table has no ``track``
        column), so a mis-named file can never rename a track on screen.
    """
    if "track" not in df.columns:
        return []
    values = pd.unique(df["track"].dropna().astype(str))
    return [str(value) for value in values]


def _telemetry_tracks(path: str, df: pd.DataFrame) -> list[str]:
    """The track names one telemetry file stands for: its data, else its name.

    Args:
        path: The telemetry ``.parquet`` path.
        df: The table read from it.

    Returns:
        The table's own ``track`` values when it has any; otherwise the exact
        track the file is named for.
    """
    return _frame_track_names(df) or [_track_from_path(path)]


def _holdout_counts(df: pd.DataFrame) -> dict:
    """Evaluator-shaped outcome counts from one holdout telemetry table.

    Legacy files count finished episodes. First-attempt files retain every
    recorded environment, including any cut short by the rollout window.

    Args:
        df: A ``holdout_<track>.parquet`` telemetry table.

    Returns:
        Dict with ``episodes``, ``completion``, ``clean``, ``halts`` and
        ``mean_speed`` (NaN rates when nothing ended).

    Raises:
        ValueError: If the table lacks the columns the counts need.
    """
    needed = {"env", "episode", "progress_delta", "track_len", "dt", "done", "off_track"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"missing columns {sorted(missing)}")
    done = df["done"].astype(bool)
    first = df.attrs.get("first_per_env", False)
    if not first and not done.any():
        return {
            "episodes": 0,
            "completion": float("nan"),
            "clean": float("nan"),
            "halts": 0,
            "mean_speed": float("nan"),
        }
    keys = ["env", "episode"]
    grouped = df.groupby(keys, observed=True)
    ended = grouped["done"].any()
    if first:
        # Match the evaluator's float32 addition order at lap boundaries.
        progress = grouped["progress_delta"].agg(
            lambda x: x.to_numpy(dtype=np.float32).cumsum()[-1]
        )
    else:
        progress = grouped["progress_delta"].sum()
    track_len = grouped["track_len"].first()
    steps = grouped.size()
    dt = grouped["dt"].first()
    flag = "halt" if "halt" in df else "off_track"
    terminal = df[done].groupby(keys, observed=True)[flag].max()
    halt = terminal.reindex(ended.index, fill_value=False).astype(bool)
    completed = (progress >= track_len) & ended
    target = df.attrs.get("laps_target")
    reached = completed if target is None else (
        (progress / track_len >= target - 1e-6) & ended
    )
    episodes = len(ended) if first else int(ended.sum())
    speed = progress / (steps * dt)
    return {
        "episodes": episodes,
        "completion": float(completed.sum() / episodes),
        "clean": float((reached & ~halt).sum() / episodes),
        "halts": int(halt.sum()),
        "mean_speed": float(speed.mean() if first else speed[ended].mean()),
    }


def holdout_payload(ref: RunRef) -> dict:
    """Per-track holdout outcomes and drawable paths from one run.

    Args:
        ref: The run whose ``telemetry/holdout_*.parquet`` files are read.

    Returns:
        Dict with ``rows`` (one per read track: outcome counts plus sampled
        ``polylines``/``exits``), ``files`` (track names found, taken from each
        table's own ``track`` column), ``unreadable`` (tracks whose file
        failed), ``record_only`` (record holdout tracks with no parquet) and
        ``missing`` (True when no holdout file exists).
    """
    data = tbdash._as_dict(ref.record)
    record_tracks = sorted(data["holdout"])
    directory = ref.frames_dir
    files = (
        sorted(glob.glob(os.path.join(directory, "holdout_*.parquet")))
        if directory
        else []
    )
    rows: list[dict] = []
    unreadable: list[str] = []
    found: list[str] = []
    for path in files:
        try:
            df = _eval_frames(ref, path, _HOLDOUT_COLUMNS)
        except Exception as e:  # noqa: BLE001 - one bad track never hides the rest
            print(
                f"[dash] holdout telemetry {_track_from_path(path)!r} unreadable "
                f"({type(e).__name__}: {e})"
            )
            unreadable.append(_track_from_path(path))
            continue
        for track in _telemetry_tracks(path, df):
            found.append(track)
            d = df[df["track"] == track] if "track" in df.columns else df
            if not len(d):
                continue
            try:
                counts = _holdout_counts(d)
            except Exception as e:  # noqa: BLE001 - one bad track never hides the rest
                print(
                    f"[dash] holdout telemetry {track!r} unreadable "
                    f"({type(e).__name__}: {e})"
                )
                unreadable.append(track)
                continue
            try:
                sample = _episode_subset(
                    d, sample_episodes(_episode_keys(d), HOLDOUT_DRAW_EPISODES, 0)
                )
                polylines = _polylines(sample)
                exits = trackplots._crash_positions(sample)
            except (KeyError, ValueError) as e:
                print(f"[dash] holdout paths {track!r} skipped ({type(e).__name__}: {e})")
                polylines, exits = [], np.zeros((0, 2))
            rows.append(
                {
                    "track": track,
                    **counts,
                    "polylines": polylines,
                    "exits": exits,
                    "episodes_drawn": len(polylines),
                }
            )
    return {
        "rows": rows,
        "files": found,
        "unreadable": unreadable,
        "record_only": [t for t in record_tracks if t not in found],
        "missing": not files,
    }


def holdout_outcomes(ref: RunRef) -> list[dict]:
    """Per-track outcome counts recomputed from ``telemetry/holdout_*.parquet``.

    Args:
        ref: The run to read.

    Returns:
        One dict per read track with ``track``, ``episodes``, ``completion``,
        ``clean``, ``halts`` and ``mean_speed``; empty when the run kept no
        holdout telemetry.
    """
    keys = ("track", "episodes", "completion", "clean", "halts", "mean_speed")
    return [{k: row[k] for k in keys} for row in holdout_payload(ref)["rows"]]


def final_outcomes(ref: RunRef) -> list[dict]:
    """Per-track outcome counts at one run's final checkpoint.

    The final checkpoint is ``final.parquet`` (the periodic track set) plus
    each ``holdout_<track>.parquet`` recording, which ``final.parquet`` does
    not carry; a holdout recording wins when a track appears in both.

    Args:
        ref: The run whose final telemetry is read.

    Returns:
        One dict per track with ``track``, ``episodes``, ``completion``,
        ``clean``, ``halts``, ``mean_speed`` and ``source`` (``"final"`` or
        ``"holdout"``), sorted by track; empty when the run kept neither.
    """
    rows: dict[str, dict] = {}
    directory = ref.frames_dir
    if not directory:
        return []
    final = os.path.join(directory, "final.parquet")
    if os.path.isfile(final):
        try:
            df = _eval_frames(ref, final, _COUNT_COLUMNS)
        except Exception as e:  # noqa: BLE001 - an unreadable file is a view state
            print(f"[dash] final checkpoint unreadable ({type(e).__name__}: {e})")
            df = None
        if df is not None and "track" in df.columns:
            for track, d in df.groupby("track", observed=True):
                try:
                    counts = _holdout_counts(d)
                except ValueError:
                    continue
                rows[str(track)] = {
                    "track": str(track),
                    **counts,
                    "source": "final",
                }
    for path in sorted(glob.glob(os.path.join(directory, "holdout_*.parquet"))):
        try:
            d = _eval_frames(ref, path, _COUNT_COLUMNS)
        except Exception as e:  # noqa: BLE001 - one bad file never hides the rest
            print(
                f"[dash] holdout {_track_from_path(path)!r} unreadable "
                f"({type(e).__name__}: {e})"
            )
            continue
        for track in _telemetry_tracks(path, d):
            frames = d[d["track"] == track] if "track" in d.columns else d
            if not len(frames):
                continue
            try:
                counts = _holdout_counts(frames)
            except ValueError:
                continue
            rows[track] = {
                "track": track,
                **counts,
                "source": "holdout",
            }
    return [rows[track] for track in sorted(rows)]


def _score_key(ref: RunRef) -> tuple[float, str]:
    """Ascending sort key by a run's headline score; unscored runs last."""
    return (_rank_key(tbdash._run_score(tbdash._as_dict(ref.record))), ref.name)


def final_holdout_contrast(
    runs: Sequence[RunRef],
    limit: int = FINAL_CONTRAST_RUN_LIMIT,
    min_episodes: int = MIN_EVAL_EPISODES,
) -> dict:
    """Every run's final-holdout clean rate on the study's worst and best track.

    The run-level counterpart of :func:`checkpoint_compare`: periodic evals are
    too thin for a per-checkpoint contrast, but each run's final recording has
    22+ ended episodes per track, so runs can be compared on the track they all
    struggle with and the one they all solve.

    Args:
        runs: Runs of the study; the best ``limit`` by headline score are used.
        limit: Draw at most this many runs (``<= 0`` draws every run).
        min_episodes: Ended episodes a track needs in a run to count as a point.

    Returns:
        Dict with ``worst`` / ``best`` (track names), ``rows`` (one per drawn
        run: ``run``, ``short``, ``worst`` / ``best`` track cells or None and
        ``gap``), ``drawn`` / ``total``, ``missing`` (runs with no final
        telemetry), ``min_episodes`` and ``error`` (a reason when no run-level
        contrast exists, else None).
    """
    refs = list(runs)
    total = len(refs)
    base = {
        "worst": None,
        "best": None,
        "rows": [],
        "drawn": 0,
        "total": total,
        "missing": [],
        "min_episodes": min_episodes,
        "error": None,
    }
    if not refs:
        return {**base, "error": "no run in the study to compare"}
    ordered = sorted(refs, key=_score_key)
    drawn = ordered if limit <= 0 else ordered[:limit]
    points: dict[str, list[float]] = {}
    per_run: list[dict] = []
    missing: list[str] = []
    for ref in drawn:
        outcomes = final_outcomes(ref)
        if not outcomes:
            missing.append(ref.name)
        cells: dict[str, dict] = {}
        for row in outcomes:
            if not checkpoint_eligible(row, min_episodes):
                continue
            cells[row["track"]] = row
            points.setdefault(row["track"], []).append(row["clean"])
        per_run.append(
            {
                "run": ref.name,
                "short": ref.name.rsplit("/", 1)[-1],
                "cells": cells,
            }
        )
    ranked = sorted(
        (float(np.mean(values)), track)
        for track, values in points.items()
        if len(values) >= 2
    )
    if len(ranked) < 2:
        return {
            **base,
            "drawn": len(drawn),
            "missing": missing,
            "error": (
                "a worst and a best track need two tracks with "
                f"≥{min_episodes} ended episodes in two or more runs"
            ),
        }
    worst_track, best_track = ranked[0][1], ranked[-1][1]
    rows = []
    for entry in per_run:
        worst = entry["cells"].get(worst_track)
        best = entry["cells"].get(best_track)
        rows.append(
            {
                "run": entry["run"],
                "short": entry["short"],
                "worst": worst,
                "best": best,
                "gap": (best["clean"] - worst["clean"]) if worst and best else None,
            }
        )
    rows.sort(
        key=lambda row: (
            row["worst"]["clean"] if row["worst"] else float("inf"),
            row["short"],
        )
    )
    return {
        **base,
        "worst": worst_track,
        "best": best_track,
        "rows": rows,
        "drawn": len(drawn),
        "missing": missing,
    }


def final_contrast_figure(
    runs: Sequence[RunRef],
    title: str = "",
    limit: int = FINAL_CONTRAST_RUN_LIMIT,
    payload: dict | None = None,
) -> go.Figure:
    """Dumbbell of every run's final clean rate on its worst and best track.

    Args:
        runs: Runs of the study; the best ``limit`` by headline score are drawn.
        title: Study name for the figure title.
        limit: Draw at most this many runs (``<= 0`` draws every run).
        payload: Optional cached :func:`final_holdout_contrast` result, so the
            telemetry is not read twice for one panel.

    Returns:
        The plotly figure, or the message figure when no run-level contrast
        exists.
    """
    payload = final_holdout_contrast(runs, limit=limit) if payload is None else payload
    if payload["error"]:
        return _empty_fig(f"run-level contrast unavailable — {payload['error']}")
    drawn = payload["drawn"]
    capped = f" · best {drawn} of {payload['total']:,} runs" if drawn < payload["total"] else ""
    fig = go.Figure()
    for name, color in (
        (f"worst track · {payload['worst']}", "#d62728"),
        (f"best track · {payload['best']}", "#2ca02c"),
    ):
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"size": 9, "color": color},
                name=name,
                hoverinfo="skip",
            )
        )
    for row in payload["rows"]:
        for key, color in (("worst", "#d62728"), ("best", "#2ca02c")):
            cell = row[key]
            if cell is None:
                continue
            fig.add_trace(
                go.Scatter(
                    x=[cell["clean"]],
                    y=[row["short"]],
                    mode="markers",
                    marker={"size": 9, "color": color},
                    showlegend=False,
                    hovertemplate=(
                        f"{row['run']} · {cell['track']} · "
                        f"{_pct(cell['clean'])} clean · {cell['episodes']:,} eps"
                        "<extra></extra>"
                    ),
                    meta={
                        "kind": "final",
                        "run": row["run"],
                        "track": cell["track"],
                        "episodes": cell["episodes"],
                    },
                )
            )
        if row["worst"] is not None and row["best"] is not None:
            fig.add_trace(
                go.Scatter(
                    x=[row["worst"]["clean"], row["best"]["clean"]],
                    y=[row["short"], row["short"]],
                    mode="lines",
                    line={"color": "#c8c8c8", "width": 1},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
    fig.update_xaxes(
        title={"text": "clean-lap rate at the final checkpoint"},
        tickformat=".0%",
        range=[-0.02, 1.02],
        showgrid=True,
        gridcolor="#eeeeee",
    )
    fig.update_layout(
        title=(
            f"{title or 'the study'}<br>every run at its final holdout — "
            f"worst track vs best track{capped}"
            f"<br><sup>worst {payload['worst']} · best {payload['best']} · "
            f"clean-lap rate · ≥{payload['min_episodes']} ended episodes per "
            "point (n in hover) · tracks ranked by their mean rate across the "
            "runs</sup>"
        ),
        height=max(360, 26 * max(len(payload["rows"]), 1) + 180),
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 110, "b": 40},
        legend={"orientation": "h", "y": 1.02, "x": 0},
    )
    return fig


def final_contrast_caption(payload: dict) -> str:
    """The guard line under the run-level final-holdout contrast.

    Args:
        payload: A :func:`final_holdout_contrast` result.

    Returns:
        Markdown naming the tracks, the threshold and the runs drawn.
    """
    if payload["error"]:
        return (
            f"**Run-level contrast — not available.** {payload['error']}. "
            f"The guard needs ≥{payload['min_episodes']} ended episodes per "
            "track, per run."
        )
    capped = (
        f"best {payload['drawn']:,} of {payload['total']:,} runs by objective"
        if payload["drawn"] < payload["total"]
        else f"all {payload['drawn']:,} runs"
    )
    note = ""
    if payload["missing"]:
        note = (
            f" {len(payload['missing']):,} run(s) kept no final telemetry: "
            + ", ".join(f"`{name}`" for name in payload["missing"][:3])
            + (" …" if len(payload["missing"]) > 3 else "")
            + "."
        )
    return (
        f"**Run-level contrast — worst track `{payload['worst']}` vs best track "
        f"`{payload['best']}` at the final checkpoint.** {capped.capitalize()}; "
        f"every point needs ≥{payload['min_episodes']} ended episodes and "
        "carries its n on hover. Tracks are ranked by their mean clean-lap rate "
        "across the drawn runs, so this is the best/worst contrast the final "
        "recordings support." + note
    )



def _pct(value: float) -> str:
    """Format a rate as a percentage, or ``n/a`` when non-finite."""
    return "n/a" if not math.isfinite(value) else f"{value:.0%}"


def _mps(value: float) -> str:
    """Format a speed in m/s, or ``n/a`` when non-finite."""
    return "n/a" if not math.isfinite(value) else f"{value:.2f} m/s"


def _holdout_panel_title(row: dict) -> str:
    """Subplot title carrying one holdout track's counts (trainer vocabulary)."""
    return (
        f"{row['track']}<br><sup>{row['episodes']:,} eps · "
        f"{_pct(row['completion'])} completion · {_pct(row['clean'])} clean · "
        f"{row['halts']:,} halts · {_mps(row['mean_speed'])}</sup>"
    )


def holdout_figure(ref: RunRef, payload: dict | None = None) -> go.Figure:
    """One panel per holdout track: outline, driven paths, outcome counts.

    Args:
        ref: The run to draw.
        payload: Optional cached :func:`holdout_payload` result; None reads
            the run's holdout telemetry.

    Returns:
        The plotly figure, or a message figure naming the missing telemetry.
    """
    payload = holdout_payload(ref) if payload is None else payload
    rows = payload["rows"]
    if not rows:
        detail = (
            "no `telemetry/holdout_*.parquet` file"
            if payload["missing"]
            else "every holdout file was unreadable"
        )
        return _empty_fig(
            f"{ref.name} has no holdout telemetry ({detail}) — "
            "per-track outcomes cannot be drawn"
        )
    cols = min(3, len(rows))
    nrows = math.ceil(len(rows) / cols)
    fig = make_subplots(
        rows=nrows,
        cols=cols,
        subplot_titles=[_holdout_panel_title(r) for r in rows],
        horizontal_spacing=0.06,
        vertical_spacing=0.10,
    )
    for i, row in enumerate(rows):
        r, c = divmod(i, cols)
        route = _route_or_none(row["track"])
        if route is not None:
            for trace in _outline_traces(route):
                fig.add_trace(trace, row=r + 1, col=c + 1)
            fig.add_trace(_start_trace(route), row=r + 1, col=c + 1)
        if row["polylines"]:
            xs, ys = _polyline_xy(row["polylines"])
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line={"color": "#1f77b4", "width": 1.0},
                    name="trajectories",
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=r + 1,
                col=c + 1,
            )
        if len(row["exits"]):
            fig.add_trace(
                go.Scatter(
                    x=row["exits"][:, 0],
                    y=row["exits"][:, 1],
                    mode="markers",
                    marker={
                        "symbol": "x",
                        "size": 6,
                        "color": "#d62728",
                        "line": {"width": 1.0, "color": "#7f0000"},
                    },
                    name="off-track exit",
                    showlegend=False,
                    hovertemplate="exit at (%{x:.2f}, %{y:.2f})<extra></extra>",
                ),
                row=r + 1,
                col=c + 1,
            )
        axis = i + 1
        anchor = "x" if axis == 1 else f"x{axis}"
        fig.update_yaxes(scaleanchor=anchor, scaleratio=1, row=r + 1, col=c + 1)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(
        title=f"{ref.name} — per-track holdout outcomes "
        f"({len(rows)} track{'' if len(rows) == 1 else 's'})",
        height=340 * nrows,
        showlegend=False,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 70, "b": 20},
    )
    return fig


def iqm_figure(cmp: dict[str, Any]) -> go.Figure:
    """IQM bars with the stratified-bootstrap 95% CI per method."""
    methods = cmp["methods"]
    if not methods or not cmp["iqm"]:
        return _empty_fig("no scorable data for the selection")
    points, err_hi, err_lo, texts = [], [], [], []
    for m in methods:
        row = cmp["iqm"].get(m, {})
        point = row.get("iqm", float("nan"))
        lo, hi = row.get("ci", (float("nan"), float("nan")))
        points.append(point)
        err_hi.append(max(hi - point, 0.0) if math.isfinite(hi) else 0.0)
        err_lo.append(max(point - lo, 0.0) if math.isfinite(lo) else 0.0)
        texts.append(
            f"mean {row.get('mean', float('nan')):.3f} · "
            f"median {row.get('median', float('nan')):.3f} · "
            f"{row.get('n_tasks', 0)} tracks"
        )
    scale = "normalized" if cmp["normalized"] else "raw"
    fig = go.Figure(
        go.Bar(
            x=methods,
            y=points,
            text=texts,
            textposition="outside",
            marker_color=[_color(i) for i in range(len(methods))],
            error_y={
                "type": "data",
                "symmetric": False,
                "array": err_hi,
                "arrayminus": err_lo,
                "thickness": 1.5,
                "width": 6,
            },
        )
    )
    fig.update_layout(
        title=f"IQM ({scale} scores) with 95% stratified bootstrap CI",
        yaxis_title=f"{scale} score",
        height=420,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def profile_figure(cmp: dict[str, Any]) -> go.Figure:
    """Performance profiles: fraction of runs at or above each threshold."""
    if not cmp["profile"]:
        return _empty_fig("no scorable data for the selection")
    fig = go.Figure()
    for i, (method, fractions) in enumerate(cmp["profile"].items()):
        fig.add_trace(
            go.Scatter(
                x=cmp["taus"],
                y=fractions,
                mode="lines",
                line={"color": _color(i), "width": 2},
                name=method,
            )
        )
    scale = "normalized" if cmp["normalized"] else "raw"
    fig.update_layout(
        title=f"Performance profile ({scale} scores)",
        xaxis_title=f"threshold τ ({scale} score)",
        yaxis_title="fraction of runs ≥ τ",
        yaxis_range=[-0.02, 1.02],
        height=420,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def improvement_figure(cmp: dict[str, Any]) -> go.Figure:
    """P(method beats baseline) bars with CI, paired task by task."""
    baseline = cmp["baseline"]
    if not cmp["improvement"]:
        return _empty_fig("pick a baseline with shared tracks to pair against")
    methods = list(cmp["improvement"])
    probs = [cmp["improvement"][m]["prob"] for m in methods]
    err_hi = [
        max(cmp["improvement"][m]["ci"][1] - p, 0.0) for m, p in zip(methods, probs)
    ]
    err_lo = [
        max(p - cmp["improvement"][m]["ci"][0], 0.0) for m, p in zip(methods, probs)
    ]
    fig = go.Figure(
        go.Bar(
            x=methods,
            y=probs,
            marker_color=[_color(i + 1) for i in range(len(methods))],
            error_y={
                "type": "data",
                "symmetric": False,
                "array": err_hi,
                "arrayminus": err_lo,
                "thickness": 1.5,
                "width": 6,
            },
        )
    )
    fig.add_hline(y=0.5, line_dash="dash", line_color="gray", annotation_text="parity")
    fig.update_layout(
        title=f"Probability of improvement over {baseline} (95% CI, paired per track)",
        yaxis_title="P(method > baseline)",
        yaxis_range=[0, 1.05],
        height=420,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def strip_figure(cmp: dict[str, Any]) -> go.Figure:
    """Per-track score strip: every run score as a point, colored by method."""
    if not cmp["by_method"]:
        return _empty_fig("no scorable data for the selection")
    tracks = cmp["tracks"]
    fig = go.Figure()
    methods = cmp["methods"]
    for i, method in enumerate(methods):
        offset = (i - (len(methods) - 1) / 2.0) * 0.18
        xs, ys = [], []
        for j, track in enumerate(tracks):
            values = cmp["by_method"][method].get(track)
            if values is None:
                continue
            for v in np.asarray(values, dtype=float):
                if math.isfinite(float(v)):
                    xs.append(j + offset)
                    ys.append(float(v))
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers",
                name=method,
                marker={
                    "color": _color(i),
                    "size": 8,
                    "line": {"width": 0.5, "color": "white"},
                },
            )
        )
    scale = "normalized" if cmp["normalized"] else "raw"
    fig.update_layout(
        title=f"Per-track {scale} scores (one point per run)",
        xaxis={
            "tickvals": list(range(len(tracks))),
            "ticktext": tracks,
            "tickangle": -30,
        },
        yaxis_title=f"{scale} score",
        height=420,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 60, "b": 80},
    )
    return fig


def condition_scores_figure(
    rows: Sequence[RunRow],
    shown: Sequence[dict] | None = None,
    k: int = DEFAULT_BEST_K,
) -> go.Figure:
    """Score distribution per condition, with the best-k rows highlighted.

    Args:
        rows: Index rows in scope; every scorable run draws one box point, so
            the box is the honest spread over all seeds rather than the top-k.
        shown: Rows listed in the best-k table (:func:`best_k_rows` output),
            drawn as darker diamonds so the table and plot agree.
        k: The best-k value used to label the highlight trace (0 = no cap).

    Returns:
        The plotly figure; a placeholder when the scope holds no scorable run.
    """
    scored = [r for r in rows if math.isfinite(r.score)]
    if not scored:
        return _empty_fig("no scorable runs in this selection")
    order = [r["condition"] for r in condition_summary(rows)]
    fig = go.Figure()
    for i, condition in enumerate(order):
        values = [r.score for r in scored if r.condition == condition]
        if not values:
            continue
        fig.add_trace(
            go.Box(
                x=[condition] * len(values),
                y=values,
                name=condition,
                showlegend=False,
                boxpoints="all",
                jitter=0.45,
                pointpos=0.0,
                whiskerwidth=0.4,
                marker={"size": 4, "opacity": 0.45, "color": _color(i)},
                line={"width": 1.2, "color": _color(i)},
                fillcolor="rgba(0,0,0,0)",
            )
        )
    marks = [r for r in (shown or []) if math.isfinite(float(r["score"]))]
    if marks:
        label = "rows in the table (best k)" if k > 0 else "rows in the table (all)"
        fig.add_trace(
            go.Scatter(
                x=[r["condition"] for r in marks],
                y=[r["score"] for r in marks],
                mode="markers",
                name=label,
                marker={
                    "symbol": "diamond",
                    "size": 9,
                    "color": "#222222",
                    "line": {"width": 1, "color": "white"},
                },
                customdata=[[r["seed"], r["run"]] for r in marks],
                hovertemplate=(
                    "%{x} · seed %{customdata[0]} · %{customdata[1]}"
                    "<br>score %{y:.3f}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        title=f"Scores per condition ({len(scored):,} runs in scope)",
        yaxis_title="score (mean clean-lap rate)",
        height=460,
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 60, "b": 120},
        xaxis={"tickangle": -35},
    )
    return fig


def _fmt_cell(value: float | None, nd: int = 3) -> str:
    """Fixed-decimal table cell, em dash when the value is unusable."""
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{float(value):.{nd}f}"


def _fmt_count(value: float | None) -> str:
    """Integer table cell with thousands separators, em dash when unusable."""
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{float(value):,.0f}"


def _track_df(rows: list[dict]) -> pd.DataFrame:
    """Leaderboard rows as a display DataFrame (rates formatted)."""
    return pd.DataFrame(
        [
            [
                r["run"],
                r["episodes"],
                _fmt_cell(r["completion"]),
                _fmt_cell(r["clean"]),
                r["halts"],
                _fmt_cell(r["mean speed"], 2),
            ]
            for r in rows
        ],
        columns=list(TRACK_COLUMNS),
    )


def _runs_df(rows: list[dict]) -> pd.DataFrame:
    """Run-table rows as a display DataFrame (score formatted)."""
    return pd.DataFrame(
        [
            [
                r["name"],
                r["steps"],
                _fmt_cell(r["score"]),
                r["worst track"],
                r["episodes"],
            ]
            for r in rows
        ],
        columns=list(RUN_COLUMNS),
    )


def _summary_df(rows: list[dict]) -> pd.DataFrame:
    """Per-condition summary rows as a display DataFrame (scores formatted)."""
    return pd.DataFrame(
        [
            [
                r["condition"],
                r["runs"],
                _fmt_cell(r["mean score"]),
                _fmt_cell(r["best score"]),
                _fmt_cell(r["worst score"]),
                _fmt_count(r["mean steps"]),
            ]
            for r in rows
        ],
        columns=list(SUMMARY_COLUMNS),
    )


def _best_k_df(rows: list[dict]) -> pd.DataFrame:
    """Best-k rows as a display DataFrame (score formatted, seed kept numeric)."""
    return pd.DataFrame(
        [
            [r["condition"], r["seed"], _fmt_cell(r["score"]), r["steps"], r["run"]]
            for r in rows
        ],
        columns=list(BEST_K_COLUMNS),
    )


def _top_df(rows: list[dict]) -> pd.DataFrame:
    """The MODELS comparison table as a display DataFrame (rates formatted)."""
    return pd.DataFrame(
        [
            [
                r["rank"],
                r["run"],
                r["condition"],
                r["seed"],
                _fmt_cell(r["objective"]),
                _fmt_cell(r["final reward"], 1),
                r["steps"],
                r["status"],
            ]
            for r in rows
        ],
        columns=list(TOP_COLUMNS),
    )


def _status_df(rows: list[dict]) -> pd.DataFrame:
    """The Status panel's per-track table as a display DataFrame."""
    return pd.DataFrame(
        [
            [
                r["track"],
                r["episodes"],
                _fmt_cell(r["completion"]),
                _fmt_cell(r["clean"]),
                r["halts"],
                _fmt_cell(r["mean speed"], 2),
            ]
            for r in rows
        ],
        columns=list(STATUS_TRACK_COLUMNS),
    )


def _discover_anchors(root: str, anchors_path: str | None) -> str | None:
    """Explicit anchors path, else <root>/anchors.json when it exists."""
    if anchors_path:
        return os.path.abspath(anchors_path)
    default = os.path.join(root, "anchors.json")
    return default if os.path.isfile(default) else None


def build_app(root: str, anchors_path: str | None = None) -> gr.Blocks:
    """Build the Gradio Blocks dashboard, opening on the MODELS tab.

    Args:
        root: Runs directory scanned recursively for runs; scanned once here
            and again only on ↻ Refresh, so the cached index and every
            control stay read-only over the run tree. Nothing is selected
            until a study is picked, so the opening view is never a merged
            view of every run.
        anchors_path: Optional anchors JSON override; defaults to
            ``<root>/anchors.json`` when present.

    Returns:
        A ``gradio.Blocks`` with tabs MODELS / CONDITIONS / TRACKS / Analysis
        / RUNS. MODELS owns the explicit scope (study, subset rule, track
        filter, window) and answers "is the model learning, and what breaks";
        the other tabs keep the campaign tooling scoped to the same study.
        Launch it with ``.launch(server_port=8329)`` locally or
        ``.launch(share=True)`` in Colab.
    """
    root = os.path.abspath(root)
    state: dict[str, Any] = {
        "scan": [],
        "scan_index": [],
        "studies": {},
        "study": None,
        "runs": [],
        "index": [],
        "by_name": {},
        "run_rows": [],
        "map_cache": {},
        "halt_cache": {},
        "curve_cache": {},
        "traj_cache": {},
        "holdout_cache": {},
        "ckpt_tracks_cache": {},
        "contrast_cache": {},
        "best_name": None,
        "top_names": [],
        "anchors_path": _discover_anchors(root, anchors_path),
    }

    def _rescan() -> None:
        """Re-read the run tree and rebuild every cache derived from it."""
        state["scan"] = list_runs(root)
        state["scan_index"] = run_index(state["scan"])
        studies: dict[str, list[RunRef]] = {}
        by_study = {row.name: row.study for row in state["scan_index"]}
        for ref in state["scan"]:
            studies.setdefault(by_study.get(ref.name, ref.name), []).append(ref)
        state["studies"] = studies
        state["anchors_path"] = _discover_anchors(root, anchors_path)
        state["map_cache"] = {}
        state["halt_cache"] = {}
        state["curve_cache"] = {}
        state["traj_cache"] = {}
        state["holdout_cache"] = {}
        state["ckpt_tracks_cache"] = {}
        state["contrast_cache"] = {}

    def _apply_scope(study: str | None) -> None:
        """Point every tab at one study; an unknown/None study clears them."""
        chosen = study if study in state["studies"] else None
        state["study"] = chosen
        if chosen is None:
            state["runs"], state["index"], state["by_name"] = [], [], {}
            return
        state["runs"] = list(state["studies"][chosen])
        state["index"] = [row for row in state["scan_index"] if row.study == chosen]
        state["by_name"] = {ref.name: ref for ref in state["runs"]}

    def _header() -> str:
        """Header line: the study in scope, the counts, and the root path."""
        total = len(state["scan"])
        if state["study"]:
            warning = tbdash.episode_rule_warning(ref.record for ref in state["runs"])
            return (
                f"**`{state['study']}`** · {len(state['runs']):,} of {total:,} runs"
                f" · root `{root}`"
                + (f"\n\n{warning}" if warning else "")
            )
        return (
            f"**No study selected** · {total:,} runs in "
            f"{len(state['studies']):,} studies · root `{root}`"
        )

    def _anchors_version() -> str:
        """The loaded anchors version string, or 'none'."""
        path = state["anchors_path"]
        if path and os.path.isfile(path):
            try:
                return load_anchors(path).version
            except (ValueError, OSError):
                return "none (unreadable)"
        return "none"

    def _analysis_note() -> str:
        """The one quiet normalisation sentence shown inside Analysis."""
        path = state["anchors_path"]
        if path and os.path.isfile(path):
            version = _anchors_version()
            if version.startswith("none"):
                return "Normalisation unavailable (anchors file unreadable) — scores are raw clean-lap rates."
            return f"Scores normalised against anchors **{version}**."
        return "Normalisation off — no anchors file; scores are raw clean-lap rates."

    def _tracks() -> list[str]:
        """Sorted union of holdout track names across the study's runs."""
        return sorted(
            {t for ref in state["runs"] for t in tbdash._as_dict(ref.record)["holdout"]}
        )

    def _conditions() -> list[str]:
        """Sorted condition names present in the study."""
        return sorted({condition_name(ref) for ref in state["runs"]})

    def _condition_labels() -> list[str]:
        """Condition labels in the cached index, best mean score first."""
        return [row["condition"] for row in condition_summary(state["index"])]

    def _seed_values() -> list[int]:
        """Distinct seeds in the cached index, ascending."""
        return sorted({row.seed for row in state["index"]})

    def _halt_view(track: str | None = None) -> dict:
        """Halt counts for the study, cached per study (and per filtered track).

        The common path is one scan per study; a track filter that the study's
        training telemetry never recorded (a holdout-only track) triggers one
        extra scan of the per-track holdout files, cached on its own key.
        """
        study = state["study"]
        cache = state["halt_cache"]
        base_key = (study, "")
        if base_key not in cache:
            cache[base_key] = halt_track_view(state["runs"])
        base = cache[base_key]
        if not track or track in base["counts"]:
            return halt_view_for(base, track)
        key = (study, track)
        if key not in cache:
            cache[key] = halt_track_view(state["runs"], track)
        return cache[key]

    def _curve(ref: RunRef, track: str | None) -> dict:
        """One run's learning curve (full history), cached per track."""
        key = (ref.name, track or "")
        cache = state["curve_cache"]
        if key not in cache:
            cache[key] = learning_curve_series(ref, track, 0)
        return cache[key]

    def _map_tracks() -> list[str]:
        """Tracks the track map can draw: record holdout first, then eval tracks.

        The per-track holdout is evaluated once, so a holdout track has a
        single checkpoint per run; the tracks the periodic evals recorded carry
        the whole training history, which is what the colour-by-eval-step view
        needs. One telemetry read per run discovers them.
        """
        record = _tracks()
        extra: set[str] = set()
        for ref in state["runs"]:
            checkpoints = trajectory_checkpoints(ref)
            if not checkpoints:
                continue
            source = next(
                (c for c in checkpoints if c["kind"] == "eval"), checkpoints[-1]
            )
            extra.update(_cached_tracks(source["path"]))
        return record + sorted(extra - set(record))

    def _render_map(track: str | None, checkpoint: str | None = TRAJ_LATEST) -> go.Figure:
        """Map for one track and checkpoint mode, cached so a control change is cheap."""
        tracks = _map_tracks()
        track = track if track in tracks else (tracks[0] if tracks else None)
        if track is None:
            return _empty_fig("select a study with per-track holdout results")
        mode, step = _checkpoint_mode(checkpoint)
        wanted = str(step) if mode == "step" else mode
        key = (track, wanted, tuple(ref.name for ref in state["runs"]))
        cache = state["map_cache"]
        if key not in cache:
            cache.clear()
            cache[key] = track_map_figure(
                state["runs"], track, limit=MAP_RUN_LIMIT, checkpoints=wanted
            )
        return cache[key]

    def _map_ckpt_choices() -> list[tuple[str, str]]:
        """Track-map checkpoint choices: latest (default), all, then each step."""
        steps = sorted(
            {
                c["step"]
                for ref in state["runs"]
                for c in trajectory_checkpoints(ref)
                if c["step"]
            }
        )
        choices: list[tuple[str, str]] = [
            ("latest — one path per run", TRAJ_LATEST),
            ("all — colour = eval step", TRAJ_ALL),
        ]
        choices += [(f"eval @ {step:,}", str(step)) for step in steps]
        return choices

    def _checkpoint_subject() -> RunRef | None:
        """The run the checkpoint comparison describes: the card's, else the first with telemetry."""
        card = state["by_name"].get(state["best_name"] or "")
        if card is not None and trajectory_checkpoints(card):
            return card
        for name in state["top_names"]:
            ref = state["by_name"].get(name)
            if ref is not None and trajectory_checkpoints(ref):
                return ref
        return card

    def _final_contrast_panel() -> tuple[go.Figure, str, str]:
        """The run-level final-holdout contrast for the study in scope, cached.

        Returns:
            The figure, the guard caption and the study name, so a study change
            reads the final telemetry once and every later render is free.
        """
        key = (state["study"], tuple(ref.name for ref in state["runs"]))
        cache = state["contrast_cache"]
        if key not in cache:
            payload = final_holdout_contrast(state["runs"])
            if payload["error"]:
                figure = _empty_fig(
                    f"{state['study'] or 'no study'} — run-level contrast "
                    f"unavailable: {payload['error']}"
                )
            else:
                figure = final_contrast_figure(
                    state["runs"], title=state["study"] or "", payload=payload
                )
            cache.clear()
            cache[key] = (figure, final_contrast_caption(payload), state["study"] or "")
        return cache[key]

    def _checkpoint_panel() -> tuple[go.Figure, str]:
        """The checkpoint-level contrast (figure, guard caption) for the subject run."""
        subject = _checkpoint_subject()
        if subject is None:
            message = "no model in the selection to compare checkpoints for"
            return _empty_fig(message), f"**Checkpoint contrast** — {message}."
        view = checkpoint_compare(subject)
        return checkpoint_compare_figure(subject, view), checkpoint_caption(view)

    def _render_track_table(
        track: str | None, sort_by: str, sort_dir: str
    ) -> pd.DataFrame:
        """Leaderboard for the selected track and sort order (no parquet reads)."""
        tracks = _map_tracks()
        track = track if track in tracks else (tracks[0] if tracks else None)
        if track is None or track not in _tracks():
            # an eval-only track has no record-level holdout metrics to rank
            return _track_df([])
        rows = track_table(state["runs"], track)
        if sort_by in TRACK_COLUMNS:
            reverse = sort_dir == "desc"

            def key(r: dict) -> Any:
                v = r[sort_by]
                if isinstance(v, str):
                    return v
                return v if v is not None and math.isfinite(float(v)) else -math.inf

            rows = sorted(rows, key=key, reverse=reverse)
        return _track_df(rows)

    def _render_compare(methods: list[str] | None, baseline: str | None, force: bool = False):
        """The Analysis figures — computed only once a baseline is chosen.

        Args:
            methods: Conditions to compare (kept to those present).
            baseline: Reference condition; None shows the "choose a baseline"
                state instead of computing anything.
            force: Compute even above :data:`COMPARE_EAGER_LIMIT` (the explicit
                Update comparison press).

        Returns:
            ``(note, iqm, profile, improvement, strip)``.
        """
        empty = [_empty_fig("choose a baseline to compute the comparison") for _ in range(4)]
        labels = _condition_labels()
        methods = [m for m in (methods or []) if m in labels] or labels
        if not state["runs"]:
            return (
                "Pick a study on **MODELS** first — Analysis works inside it.",
                *empty,
            )
        if not baseline or baseline not in labels:
            return (
                _analysis_note()
                + "\n\nChoose a **baseline** condition to compute the comparison.",
                *empty,
            )
        if len(state["runs"]) > COMPARE_EAGER_LIMIT and not force:
            return (
                _analysis_note()
                + f"\n\n**{len(state['runs']):,} runs** — the bootstrap is computed "
                "on demand at this size. Press **Update comparison**.",
                *empty,
            )
        cmp = compare_data(
            state["runs"], methods, baseline, anchors_path=state["anchors_path"]
        )
        note = (
            _analysis_note()
            + f"\n\nComparing {len(cmp['methods'])} condition(s) against `{baseline}`"
            + (f" · {cmp['banner']}" if cmp["normalized"] and cmp["excluded"] else "")
            + "."
        )
        return (
            note,
            iqm_figure(cmp),
            profile_figure(cmp),
            improvement_figure(cmp),
            strip_figure(cmp),
        )

    def _force_compare(methods: list[str] | None, baseline: str | None):
        """Update comparison: compute even above the eager-size limit."""
        return _render_compare(methods, baseline, force=True)

    def _deferred_compare() -> str:
        """Note under Analysis when too many runs are in scope for eager compute."""
        return (
            _analysis_note()
            + f"\n\n**{len(state['runs']):,} runs** — the bootstrap is computed on "
            "demand. Pick a baseline and press **Update comparison**."
        )

    def _scope_text(rows: Sequence[RunRow], shown: Sequence[dict], k: int) -> str:
        """One-line scope caption above the CONDITIONS controls."""
        total = len(state["index"])
        if not rows:
            return (
                "**0 runs in scope** — clear the explicit selection or widen "
                "the filters (nothing is written to disk)."
            )
        n_cond = len({r.condition for r in rows})
        n_seed = len({r.seed for r in rows})
        cap = "every run" if k <= 0 else f"the best {k}"
        return (
            f"**{len(rows):,} of {total:,} runs in scope** · "
            f"{n_cond} condition{'' if n_cond == 1 else 's'} · "
            f"{n_seed} seed{'' if n_seed == 1 else 's'} · showing {cap} per "
            f"condition → **{len(shown):,} rows**"
        )

    def _render_conditions(conditions, seeds, names, k):
        """Summary, score plot and best-k rows for the current scope."""
        k = int(k) if k is not None else DEFAULT_BEST_K
        rows = select_rows(state["index"], conditions, seeds, names)
        shown = best_k_rows(rows, k)
        return (
            _scope_text(rows, shown, k),
            _summary_df(condition_summary(rows)),
            condition_scores_figure(rows, shown, k=k),
            _best_k_df(shown),
        )

    def _clear_selection():
        """Reset the CONDITIONS scope controls to 'everything'."""
        return gr.update(value=[]), gr.update(value=[]), gr.update(value=[])

    def _render_runs() -> pd.DataFrame:
        """Run table; remembers row order for the select handler."""
        rows = runs_table(state["runs"])
        state["run_rows"] = rows
        return _runs_df(rows)

    def _run_summary(ref: RunRef) -> str:
        """One-run summary line shown above its thumbnails."""
        data = tbdash._as_dict(ref.record)
        score = tbdash._run_score(data)
        return (
            f"**{ref.name}** · steps {tbdash._eval_step(data):,} · "
            f"score {_fmt_cell(score)} · worst track "
            f"{tbdash._worst_track(data) or '—'} · "
            f"{tbdash._run_episodes(data):,} episodes · seed "
            f"{ref.record.seed}"
        )

    def _on_run_select(evt: gr.SelectData):
        """Thumbnails + summary for the clicked RUNS row."""
        rows = state["run_rows"]
        idx = evt.index[0] if evt.index else 0
        if not rows or not (0 <= idx < len(rows)):
            return _empty_fig("select a run row"), "Select a run row."
        ref = state["by_name"].get(rows[idx]["name"])
        if ref is None:
            return _empty_fig("run no longer on disk — refresh"), ""
        return run_thumbnails_figure(ref), _run_summary(ref)

    def _top_max(rows: Sequence[RunRow]) -> int:
        """Upper bound for the subset-size slider."""
        return max(DEFAULT_TOP_K, len(rows))

    def _halt_bounds(view: dict, halt_k: int | None) -> tuple[int, int, bool]:
        """The halt slider's (maximum, value, interactive) for one view."""
        maximum = max(1, int(view["halts"]))
        if not view["points"]:
            return maximum, 0, False
        value = min(int(halt_k) if halt_k else DEFAULT_HALT_SAMPLE, maximum)
        return maximum, max(value, 1), True

    def _cached_trajectory(ref: RunRef, path: str, track: str, k: int) -> dict:
        """One checkpoint's trajectory payload, cached per run/track/sample."""
        key = (ref.name, path, track, int(k), 0)
        cache = state["traj_cache"]
        if key not in cache:
            cache[key] = trajectory_payload(ref, path, track, k, 0)
        return cache[key]

    def _cached_holdout(ref: RunRef) -> dict:
        """One run's holdout payload, cached per run."""
        cache = state["holdout_cache"]
        if ref.name not in cache:
            cache[ref.name] = holdout_payload(ref)
        return cache[ref.name]

    def _cached_tracks(path: str) -> list[str]:
        """One checkpoint's track list, cached per parquet path."""
        cache = state["ckpt_tracks_cache"]
        if path not in cache:
            cache[path] = checkpoint_tracks(path)
        return cache[path]

    def _panel_tracks(ref: RunRef, checkpoint: dict) -> list[str]:
        """Tracks the panel can draw: the checkpoint's own, plus holdout files.

        The final checkpoint reads each holdout track from its own
        ``holdout_<track>.parquet``, so those tracks count as drawable even
        though ``final.parquet`` never carries them. Names come from each
        file's own ``track`` column (the file name is only a fallback), so a
        mis-named file cannot put a track on screen that the data lacks.
        """
        tracks = set(_cached_tracks(checkpoint["path"]))
        if checkpoint["kind"] == "final" and ref.frames_dir:
            for path in glob.glob(os.path.join(ref.frames_dir, "holdout_*.parquet")):
                names = _cached_tracks(path) or [_track_from_path(path)]
                tracks.update(name for name in names if name)
        return sorted(tracks)

    def _traj_ckpt_choices(checkpoints: Sequence[dict]) -> list[tuple[str, str]]:
        """Trajectory-checkpoint choices: latest (default), all, then each step."""
        choices: list[tuple[str, str]] = [
            ("latest — the newest checkpoint", TRAJ_LATEST),
            ("all checkpoints — colour = eval step", TRAJ_ALL),
        ]
        choices += [(c["label"], c["path"]) for c in checkpoints]
        return choices

    def _panel_caption(
        ref: RunRef,
        checkpoint: dict | None,
        track: str | None,
        trajectory: dict,
        holdout: dict,
    ) -> str:
        """The two-line caption under the trajectory and holdout panels."""
        if checkpoint is None or track is None:
            shown = (
                f"**No eval telemetry for `{ref.name}`** — no `eval_*.parquet` "
                "or `final.parquet` checkpoint, so no trajectory can be drawn. "
                "The holdout panel still reads `telemetry/holdout_*.parquet`."
            )
        elif trajectory.get("error"):
            where = (
                "every checkpoint"
                if trajectory.get("checkpoints")
                else f"the checkpoint {checkpoint['label']}"
            )
            shown = (
                f"**Trajectory — {track} at {where}:** "
                f"{trajectory['error']}."
            )
        elif trajectory.get("checkpoints"):
            shown = (
                f"**Trajectory — `{ref.name}` · {trajectory['checkpoints']} checkpoints "
                f"· `{track}`:** colour = eval step, showing "
                f"{trajectory['episodes_drawn']:,} of {trajectory['episodes_total']:,} "
                f"episodes across the checkpoints (seeded sample) · "
                f"{len(trajectory['exits']):,} off-track exits."
            )
        else:
            shown = (
                f"**Trajectory — `{ref.name}` · {checkpoint['label']} · "
                f"`{track}`:** showing {trajectory['episodes_drawn']:,} of "
                f"{trajectory['episodes_total']:,} episodes (seeded sample) · "
                f"{len(trajectory['exits']):,} off-track exits."
            )
        if holdout["rows"]:
            n = len(holdout["rows"])
            noted = (
                f"**Holdout — `{ref.name}`:** {n} track{'' if n == 1 else 's'} "
                "read from `telemetry/holdout_*.parquet`; counts cover every "
                f"recorded episode, paths sample up to {HOLDOUT_DRAW_EPISODES} "
                "per track (seeded)."
            )
            if holdout["record_only"]:
                noted += (
                    " No telemetry for record track(s): "
                    + ", ".join(f"`{t}`" for t in holdout["record_only"])
                    + "."
                )
            if holdout["unreadable"]:
                noted += (
                    " Unreadable: "
                    + ", ".join(f"`{t}`" for t in holdout["unreadable"])
                    + "."
                )
        else:
            noted = (
                f"**Holdout — no holdout telemetry for `{ref.name}`** "
                "(no `telemetry/holdout_*.parquet`): per-track outcomes "
                "cannot be drawn."
            )
        return f"{shown}  \n{noted}"

    def _panel_values(
        names: Sequence[str],
        panel_run: str | None,
        traj_track: str | None,
        traj_ckpt: str | None,
        traj_k: int | None,
    ) -> dict:
        """The run/track/checkpoint panel state and both figures for a scope.

        Args:
            names: Selected model names (the panel run choices).
            panel_run: Chosen run, or None for the first selected model.
            traj_track: Chosen trajectory track, or None for the first one.
            traj_ckpt: Chosen checkpoint path, or None for the latest one.
            traj_k: Episodes to draw (0 keeps every episode).

        Returns:
            Dict of Gradio updates and figures: ``run``, ``track``, ``ckpt``,
            ``trajectory``, ``holdout`` and ``caption``.
        """
        choices = [n for n in dict.fromkeys(names or []) if n in state["by_name"]]
        chosen = panel_run if panel_run in choices else (choices[0] if choices else None)
        k = int(traj_k) if traj_k is not None else DEFAULT_TRAJ_SAMPLE
        if chosen is None:
            message = (
                "Select a study and a subset with at least one recorded model "
                "to draw its eval trajectories and per-track holdout."
            )
            return {
                "run": gr.update(choices=[], value=None),
                "track": gr.update(choices=[], value=None),
                "ckpt": gr.update(choices=[], value=None),
                "trajectory": _empty_fig(message),
                "holdout": _empty_fig(message),
                "caption": f"**Trajectory and holdout panels** — {message}",
            }
        ref = state["by_name"][chosen]
        checkpoints = trajectory_checkpoints(ref)
        checkpoint: dict | None = None
        path: str | None = None
        paths: list[str] = []
        tracks: list[str] = []
        track: str | None = None
        all_steps = traj_ckpt == TRAJ_ALL
        if checkpoints:
            paths = [c["path"] for c in checkpoints]
            path = traj_ckpt if traj_ckpt in paths else paths[-1]
            assert isinstance(path, str)
            checkpoint = next(c for c in checkpoints if c["path"] == path)
            tracks = _panel_tracks(ref, checkpoint)
            track = traj_track if traj_track in tracks else (tracks[0] if tracks else None)
        if all_steps:
            trajectory = (
                trajectory_steps(ref, track, k, 0)
                if track
                else {
                    "steps": [],
                    "colors": [],
                    "lo": 0,
                    "hi": 0,
                    "error": "the run recorded no track to colour by eval step",
                }
            )
            summary = {
                "episodes_total": sum(s["episodes_total"] for s in trajectory["steps"]),
                "episodes_drawn": sum(s["episodes_drawn"] for s in trajectory["steps"]),
                "exits": (
                    np.vstack([s["exits"] for s in trajectory["steps"] if len(s["exits"])])
                    if any(len(s["exits"]) for s in trajectory["steps"])
                    else np.zeros((0, 2))
                ),
                "error": trajectory["error"],
                "checkpoints": len(trajectory["steps"]),
            }
            traj_fig = (
                trajectory_steps_figure(ref, track, k, 0)
                if track
                else _empty_fig(f"{ref.name} — {summary['error']}")
            )
        elif checkpoint is None or track is None or path is None:
            trajectory = {
                "episodes_total": 0,
                "episodes_drawn": 0,
                "polylines": [],
                "exits": np.zeros((0, 2)),
                "error": (
                    "no eval telemetry checkpoint (eval_*.parquet / final.parquet)"
                    if checkpoint is None
                    else f"checkpoint {checkpoint['label']} has no tracks"
                ),
            }
            summary = trajectory
            traj_fig = _empty_fig(
                f"{ref.name} — {trajectory['error']} — no trajectory to draw"
            )
        else:
            trajectory = _cached_trajectory(ref, path, track, k)
            summary = trajectory
            traj_fig = _trajectory_figure(ref, trajectory, track, checkpoint["label"])
        holdout = _cached_holdout(ref)
        if traj_ckpt in (TRAJ_ALL, TRAJ_LATEST, None):
            shown = traj_ckpt or TRAJ_LATEST
        elif traj_ckpt in paths:
            shown = traj_ckpt
        else:
            shown = checkpoint["path"] if checkpoint else None
        return {
            "run": gr.update(choices=choices, value=chosen),
            "track": gr.update(
                choices=tracks, value=track, interactive=bool(tracks)
            ),
            "ckpt": gr.update(
                choices=_traj_ckpt_choices(checkpoints),
                value=shown,
                interactive=bool(checkpoints),
            ),
            "trajectory": traj_fig,
            "holdout": holdout_figure(ref, holdout),
            "caption": _panel_caption(ref, checkpoint, track, summary, holdout),
        }

    def _render_panels(panel_run, traj_track, traj_ckpt, traj_k):
        """Run/track/checkpoint change: redraw both panels from cached reads."""
        p = _panel_values(
            state["top_names"], panel_run, traj_track, traj_ckpt, traj_k
        )
        return (
            p["run"],
            p["track"],
            p["ckpt"],
            p["trajectory"],
            p["holdout"],
            p["caption"],
        )

    def _models_values(k, subset, picked, model_track, halt_k, window):
        """Every MODELS output, from the cached index and cached telemetry."""
        rows = state["index"]
        rule = subset if subset in SUBSET_RULES else "best"
        k = int(k) if k is not None else DEFAULT_TOP_K
        window = int(window) if window is not None else 0
        track = model_track if model_track in _tracks() else None
        selected = subset_rows(rows, state["by_name"], rule, k, picked, track)
        state["top_names"] = [row.name for row in selected]
        card_row = selected[0] if selected else None
        state["best_name"] = card_row.name if card_row else None
        if state["study"] is None:
            scope = empty_scope_markdown(
                study_rows(state["scan_index"]), root
            )
        else:
            scope = _models_notes(
                rows, selected, rule, track, len(picked or []), k
            )
        if card_row is None and rule == "picked" and not picked:
            card = (
                "### Best of the hand-picked\nNo model is hand-picked yet — "
                "choose models in the multiselect above."
            )
        else:
            card = best_model_markdown(
                card_row,
                state["by_name"].get(card_row.name) if card_row else None,
                state["study"],
                rule,
                track,
                len(selected),
                len(rows),
            )
        table = _top_df(comparison_table(selected, state["by_name"], track))
        scores = selection_scores(selected, state["by_name"], track)
        n_scored = sum(
            1
            for row in selected
            if math.isfinite(row_objective(row, state["by_name"].get(row.name), track))
        )
        iqm = selection_iqm_figure(selection_iqm(scores, n_scored))
        series = []
        for row in selected[:CURVE_RUN_LIMIT]:
            ref = state["by_name"].get(row.name)
            if ref is None:
                continue
            one = _curve(ref, track)
            if window > 0:
                one = {**one, "x": one["x"][-window:], "y": one["y"][-window:]}
            series.append(one)
        curve = learning_curve_figure(series, track, window)
        view = _halt_view(track)
        maximum, value, interactive = _halt_bounds(view, halt_k)
        halt = halt_map_figure(view, value)
        return {
            "scope": scope,
            "card": card,
            "top": table,
            "iqm": iqm,
            "curve": curve,
            "halt": halt,
            "halt_md": halt_caption(view, value, state["study"]),
            "halt_max": maximum,
            "halt_value": value,
            "halt_interactive": interactive,
        }

    def _models_notes(rows, selected, rule, track, n_picked, k) -> str:
        """The MODELS scope line, naming the control that explains an empty view."""
        head = (
            f"**`{state['study']}`** · {len(selected):,} of {len(rows):,} runs"
            f" selected · rule **{SUBSET_LABELS[rule]}**"
            + (f" · track **{track}**" if track else "")
        )
        notes = [head]
        if rule == "picked":
            if not n_picked:
                notes.append(
                    "**Hand-picked is empty** — pick models in the multiselect, "
                    "or choose another subset rule."
                )
            elif not selected:
                notes.append("**None of the hand-picked models is in this study.**")
            bad = [
                row
                for row in selected
                if not math.isfinite(
                    row_objective(row, state["by_name"].get(row.name), track)
                )
            ]
            if bad:
                verb = "has" if len(bad) == 1 else "have"
                notes.append(
                    f"{len(bad)} hand-picked model{'' if len(bad) == 1 else 's'} "
                    f"{verb} no objective"
                    + (f" on `{track}`" if track else "")
                    + " — shown unranked."
                )
            return "\n\n".join(notes)
        missing = len(rows) - len(selected)
        if not selected:
            notes.append(
                f"**No run in `{state['study']}` has a usable objective"
                + (f" on `{track}`" if track else "")
                + ".** Pick another track or subset rule."
            )
        elif missing and len(selected) < k:
            one = missing == 1
            notes.append(
                f"{missing:,} run{'' if one else 's'} "
                f"{'has' if one else 'have'} no objective"
                + (f" on `{track}`" if track else "")
                + (" and is not ranked." if one else " and are not ranked.")
            )
        return "\n\n".join(notes)

    def _render_models(k, subset, picked, model_track, halt_k, window,
                       panel_run=None, traj_track=None, traj_ckpt=None, traj_k=None):
        """MODELS outputs only (subset/track/window changes, no rescan)."""
        v = _models_values(k, subset, picked, model_track, halt_k, window)
        p = _panel_values(
            state["top_names"], panel_run, traj_track, traj_ckpt, traj_k
        )
        return (
            v["scope"],
            v["card"],
            v["top"],
            v["iqm"],
            v["curve"],
            v["halt"],
            v["halt_md"],
            gr.update(
                maximum=v["halt_max"],
                value=v["halt_value"],
                interactive=v["halt_interactive"],
            ),
            gr.update(visible=False),
            p["run"],
            p["track"],
            p["ckpt"],
            p["trajectory"],
            p["holdout"],
            p["caption"],
        )

    def _on_halt_k(halt_k, subset, picked, model_track, window, top_k,
                   panel_run, traj_track, traj_ckpt, traj_k):
        """Resample the halt map when its sample size changes (no reload)."""
        return _render_models(top_k, subset, picked, model_track, halt_k, window,
                              panel_run, traj_track, traj_ckpt, traj_k)

    def _clear_study(study, track, sort_by, sort_dir, methods, baseline,
                     conditions, seeds, names, best_k, subset, top_k, picked,
                     model_track, halt_k, window, panel_run=None,
                     traj_track=None, traj_ckpt=None, traj_k=None):
        """Drop the study selection and re-render every tab from the scan."""
        return _scope_outputs(
            None, track, sort_by, sort_dir, methods, baseline, conditions, seeds,
            names, best_k, subset, top_k, picked, model_track, halt_k, window,
            panel_run, traj_track, traj_ckpt, traj_k,
        )

    def _models_picked_choices() -> list[tuple[str, str]]:
        """Hand-pick choices: ``(condition · seed · run, run)`` per study row."""
        return [
            (f"{row.condition} · seed {row.seed} · {row.name}", row.name)
            for row in state["index"]
        ]

    def _scope_outputs(
        study, track, sort_by, sort_dir, methods, baseline, conditions, seeds, names,
        best_k, subset, top_k, picked, model_track, halt_k, window,
        panel_run=None, traj_track=None, traj_ckpt=None, traj_k=None,
    ):
        """Every tab, after the scope (study) changed or the disk was rescanned."""
        _apply_scope(study)
        best_k = int(best_k) if best_k is not None else DEFAULT_BEST_K
        top_k = int(top_k) if top_k is not None else DEFAULT_TOP_K
        window = int(window) if window is not None else 0
        model_track = model_track if model_track in _tracks() else None
        tracks = _tracks()
        map_tracks = _map_tracks()
        track = track if track in map_tracks else (map_tracks[0] if map_tracks else None)
        cond_labels, seed_values = _condition_labels(), _seed_values()
        kept_conditions = [c for c in (conditions or []) if c in cond_labels]
        kept_seeds = [s for s in (seeds or []) if s in set(seed_values)]
        kept_names = [n for n in (names or []) if n in state["by_name"]]
        kept_picked = [n for n in (picked or []) if n in state["by_name"]]
        methods = [m for m in (methods or []) if m in cond_labels] or cond_labels
        baseline = baseline if baseline in cond_labels else None
        largest = max(
            (row["runs"] for row in condition_summary(state["index"])), default=0
        )
        models = _models_values(top_k, subset, kept_picked, model_track, halt_k, window)
        compare_fig, checkpoint_md = _checkpoint_panel()
        final_fig, final_md, _ = _final_contrast_panel()
        panels = _panel_values(
            state["top_names"], panel_run, traj_track, traj_ckpt, traj_k
        )
        scope, summary, scores_fig, bestk = _render_conditions(
            kept_conditions, kept_seeds, kept_names, best_k
        )
        if not state["runs"]:
            note = "Pick a study on **MODELS** first — Analysis works inside it."
            iqm, profile, improve, strip = [
                _empty_fig("select a study") for _ in range(4)
            ]
        elif len(state["runs"]) > COMPARE_EAGER_LIMIT:
            note = _deferred_compare()
            iqm, profile, improve, strip = [
                _empty_fig("press Update comparison") for _ in range(4)
            ]
        else:
            note, iqm, profile, improve, strip = _render_compare(methods, baseline)
        return (
            _header(),
            gr.update(
                choices=study_choices(study_rows(state["scan_index"])),
                value=state["study"],
            ),
            models["scope"],
            models["card"],
            gr.update(visible=False),
            "Press **Status** to inspect the model in the card.",
            _status_df([]),
            models["top"],
            models["iqm"],
            models["curve"],
            models["halt"],
            models["halt_md"],
            gr.update(
                maximum=models["halt_max"],
                value=models["halt_value"],
                interactive=models["halt_interactive"],
            ),
            gr.update(choices=_models_picked_choices(), value=kept_picked),
            gr.update(choices=[ALL_TRACKS, *tracks], value=model_track or ALL_TRACKS),
            gr.update(maximum=max(DEFAULT_TOP_K, len(state["index"])), value=top_k),
            gr.update(choices=map_tracks, value=track),
            gr.update(choices=_map_ckpt_choices(), value=TRAJ_LATEST),
            _render_map(track, TRAJ_LATEST),
            _render_track_table(track, sort_by, sort_dir),
            compare_fig,
            gr.update(choices=cond_labels, value=methods),
            gr.update(choices=cond_labels, value=baseline),
            note,
            iqm,
            profile,
            improve,
            strip,
            _render_runs(),
            "Select a run row to see its per-track maps.",
            _empty_fig("select a run row"),
            gr.update(choices=cond_labels, value=kept_conditions),
            gr.update(choices=seed_values, value=kept_seeds),
            gr.update(choices=run_choices(state["index"]), value=kept_names),
            gr.update(maximum=max(50, int(largest)), value=best_k),
            scope,
            summary,
            scores_fig,
            bestk,
            panels["run"],
            panels["track"],
            panels["ckpt"],
            panels["trajectory"],
            panels["holdout"],
            panels["caption"],
            gr.update(choices=run_choices(state["index"]), value=None),
            final_fig,
            final_md,
            checkpoint_md,
        )

    def _refresh(
        study, track, sort_by, sort_dir, methods, baseline, conditions, seeds, names,
        best_k, subset, top_k, picked, model_track, halt_k, window,
        panel_run=None, traj_track=None, traj_ckpt=None, traj_k=None,
    ):
        """Re-scan the disk, keep the study in scope when it still exists."""
        _rescan()
        return _scope_outputs(
            study, track, sort_by, sort_dir, methods, baseline, conditions, seeds,
            names, best_k, subset, top_k, picked, model_track, halt_k, window,
            panel_run, traj_track, traj_ckpt, traj_k,
        )

    def _render_train_eval(name, metric):
        """TRAIN vs EVAL: one run's in-loop curve against its holdout.

        Args:
            name: Run name in the current study (the dropdown's value).
            metric: ``"clean"`` or ``"completion"``.

        Returns:
            The curve figure, the per-track figure, the per-track table rows
            and the caption, in that order.
        """
        ref = state["by_name"].get(name or "")
        if ref is None:
            empty = _empty_fig("pick a run")
            return (
                empty,
                empty,
                empty,
                [],
                "**Pick a run.** The list fills once a study is picked on MODELS.",
            )
        payload = train_vs_eval_payload(ref, metric or "clean")
        return (
            train_vs_eval_figure(payload),
            train_eval_gap_figure(payload),
            train_eval_distribution_figure(payload),
            train_eval_rows(payload),
            train_eval_markdown(payload),
        )

    def _status_outputs(name: str | None):
        """Reveal the Status panel for one run (by name)."""
        ref = state["by_name"].get(name or "")
        if ref is None:
            return (
                gr.update(visible=True),
                "**No model selected.** Pick a study with at least one recorded run.",
                _status_df([]),
            )
        payload = status_payload(ref)
        return gr.update(visible=True), status_markdown(payload), _status_df(payload["per_track"])

    def _show_best_status():
        """Status button: inspect the model named by the card."""
        return _status_outputs(state["best_name"])

    def _on_top_select(evt: gr.SelectData):
        """Status panel for the clicked comparison-table row."""
        idx = evt.index[0] if evt.index else 0
        names = state["top_names"]
        return _status_outputs(names[idx] if 0 <= idx < len(names) else None)

    _rescan()
    _apply_scope(None)
    studies = study_rows(state["scan_index"])
    initial = _scope_outputs(
        None, None, "clean", "desc", [], None, [], [], [],
        DEFAULT_BEST_K, "best", DEFAULT_TOP_K, [], ALL_TRACKS,
        DEFAULT_HALT_SAMPLE, 0,
    )

    with gr.Blocks(title="DeepRacer eval dashboard") as demo:
        with gr.Row():
            header = gr.Markdown(initial[0])
            refresh_btn = gr.Button("↻ Refresh", scale=0)
        with gr.Tabs():
            with gr.Tab("MODELS"):
                with gr.Row():
                    study_dd = gr.Dropdown(
                        choices=study_choices(studies),
                        value=None,
                        label="Study (nothing selected until you pick one)",
                        scale=3,
                    )
                    clear_study = gr.Button("Clear", scale=0)
                with gr.Row():
                    subset_rd = gr.Radio(
                        choices=[(SUBSET_LABELS[r], r) for r in SUBSET_RULES],
                        value="best",
                        label="Subset rule",
                        scale=2,
                    )
                    top_k_sl = gr.Slider(
                        minimum=1,
                        maximum=max(DEFAULT_TOP_K, len(state["index"])),
                        value=DEFAULT_TOP_K,
                        step=1,
                        label="N",
                        scale=1,
                    )
                    model_track_dd = gr.Dropdown(
                        choices=[ALL_TRACKS],
                        value=ALL_TRACKS,
                        label="Track filter",
                        scale=2,
                    )
                    window_sl = gr.Slider(
                        minimum=0,
                        maximum=50,
                        value=0,
                        step=1,
                        label="Window (last N evals, 0 = all)",
                        scale=1,
                    )
                with gr.Row():
                    picked_dd = gr.Dropdown(
                        choices=[],
                        value=[],
                        multiselect=True,
                        label="Hand-picked models (used by the hand-picked rule)",
                        scale=4,
                    )
                models_scope = gr.Markdown(initial[2])
                with gr.Row():
                    model_card = gr.Markdown(initial[3], scale=4)
                    status_btn = gr.Button("Status", scale=0, variant="secondary")
                with gr.Group(visible=False) as status_group:
                    status_md = gr.Markdown(initial[5])
                    status_table = gr.Dataframe(
                        value=_status_df([]),
                        headers=list(STATUS_TRACK_COLUMNS),
                        interactive=False,
                        label="Per-track results",
                    )
                with gr.Row():
                    top_df = gr.Dataframe(
                        value=initial[7],
                        headers=list(TOP_COLUMNS),
                        interactive=False,
                        label="Selected models (click a row for its Status)",
                        scale=3,
                    )
                    iqm_plot = gr.Plot(value=initial[8], scale=2)
                curve_plot = gr.Plot(value=initial[9])
                halt_plot = gr.Plot(value=initial[10])
                with gr.Row():
                    halt_k_sl = gr.Slider(
                        minimum=0,
                        maximum=1,
                        value=0,
                        step=1,
                        label="Halt points to draw",
                        scale=2,
                    )
                    halt_md = gr.Markdown(initial[11], scale=3)
                gr.Markdown(
                    "#### Eval trajectories and per-track holdout\n"
                    "Both panels read only the run's own records and telemetry, "
                    "on demand — the figures the trainer no longer writes."
                )
                with gr.Row():
                    panel_run_dd = gr.Dropdown(
                        choices=[],
                        value=None,
                        label="Panel run (from the selected models)",
                        scale=3,
                    )
                    traj_track_dd = gr.Dropdown(
                        choices=[],
                        value=None,
                        label="Trajectory track",
                        scale=2,
                    )
                    traj_ckpt_dd = gr.Dropdown(
                        choices=[],
                        value=None,
                        label="Trajectory checkpoint (eval step)",
                        scale=2,
                    )
                    traj_k_sl = gr.Slider(
                        minimum=0,
                        maximum=TRAJ_SAMPLE_MAX,
                        value=DEFAULT_TRAJ_SAMPLE,
                        step=1,
                        label="Trajectories to draw (0 = all)",
                        scale=1,
                    )
                traj_plot = gr.Plot(value=initial[42])
                holdout_plot = gr.Plot(value=initial[43])
                panels_md = gr.Markdown(initial[44])
            with gr.Tab("CONDITIONS"):
                scope_md = gr.Markdown(initial[35])
                with gr.Row():
                    conds_cbg = gr.CheckboxGroup(
                        choices=[],
                        value=[],
                        label="Conditions in scope (none = all)",
                        show_select_all=True,
                        scale=3,
                    )
                    seeds_cbg = gr.CheckboxGroup(
                        choices=[],
                        value=[],
                        label="Seeds in scope (none = all)",
                        scale=1,
                    )
                    best_k_sl = gr.Slider(
                        minimum=0,
                        maximum=50,
                        value=DEFAULT_BEST_K,
                        step=1,
                        label="Best k per condition",
                        info="0 = no cap",
                        scale=1,
                    )
                with gr.Row():
                    run_dd = gr.Dropdown(
                        choices=[],
                        value=[],
                        multiselect=True,
                        label="Explicit run selection (none = every run in scope)",
                        info="Kept across ↻ Refresh; new runs never join it.",
                        scale=4,
                    )
                    clear_btn = gr.Button("Clear selection", scale=0)
                summary_df_ui = gr.Dataframe(
                    value=initial[36],
                    headers=list(SUMMARY_COLUMNS),
                    interactive=False,
                    label="Per-condition summary (every run in scope, best k not applied)",
                )
                scores_plot = gr.Plot(value=initial[37])
                bestk_df_ui = gr.Dataframe(
                    value=initial[38],
                    headers=list(BEST_K_COLUMNS),
                    interactive=False,
                    label="Best k runs per condition (seed shown)",
                )
            with gr.Tab("TRACKS"):
                with gr.Row():
                    track_dd = gr.Dropdown(choices=[], value=None, label="Track", scale=3)
                    map_ckpt_dd = gr.Dropdown(
                        choices=[(c[0], c[1]) for c in _map_ckpt_choices()],
                        value=TRAJ_LATEST,
                        label="Track map checkpoint",
                        info="latest per run by default; all colours the paths by eval step",
                        scale=3,
                    )
                track_map = gr.Plot(value=initial[18])
                with gr.Row():
                    sort_by = gr.Dropdown(
                        choices=list(TRACK_COLUMNS),
                        value="clean",
                        label="Sort by",
                        scale=2,
                    )
                    sort_dir = gr.Radio(
                        ["desc", "asc"], value="desc", label="Order", scale=1
                    )
                track_df_ui = gr.Dataframe(
                    value=initial[19],
                    headers=list(TRACK_COLUMNS),
                    interactive=False,
                    label="Per-track leaderboard",
                )
                gr.Markdown(
                    "#### Worst track vs best track, at their best and worst eval\n"
                    "For the best model of the MODELS selection: row 1 is its worst "
                    "track and row 2 its best; the left column is each track's best "
                    "clean-lap checkpoint and the right its worst — a track that is "
                    "only bad early separates from one that is bad at every eval. "
                    "A checkpoint needs ≥5 ended episodes to count as best or worst; "
                    "thinner ones are context only."
                )
                checkpoint_plot = gr.Plot(value=initial[20])
                checkpoint_md = gr.Markdown(initial[48])
                gr.Markdown(
                    "#### Every run at its final holdout — worst track vs best track\n"
                    "The contrast the final recordings do support: one row per run, "
                    "its clean-lap rate on the track the study struggles with and on "
                    "the one it solves. Points need ≥5 ended episodes; the count is "
                    "in hover."
                )
                final_plot = gr.Plot(value=initial[46])
                final_md = gr.Markdown(initial[47])
            with gr.Tab("Analysis"):
                analysis_md = gr.Markdown(initial[23])
                with gr.Row():
                    cond_cb = gr.CheckboxGroup(
                        choices=[], value=[], label="Conditions"
                    )
                    base_dd = gr.Dropdown(
                        choices=[], value=None, label="Baseline (required)"
                    )
                compare_btn = gr.Button("Update comparison")
                with gr.Row():
                    iqm_fig = gr.Plot(value=initial[24])
                    profile_fig = gr.Plot(value=initial[25])
                with gr.Row():
                    improve_fig = gr.Plot(value=initial[26])
                    strip_fig = gr.Plot(value=initial[27])
            with gr.Tab("TRAIN vs EVAL"):
                with gr.Row():
                    tv_run_dd = gr.Dropdown(
                        choices=[],
                        value=None,
                        label="Run (in the study picked on MODELS)",
                        info="the tab reads this run's eval history and holdout telemetry",
                        scale=4,
                    )
                    tv_metric_rd = gr.Radio(
                        choices=[("clean completion", "clean"),
                                 ("completion (halts allowed)", "completion")],
                        value="clean",
                        label="Metric",
                        scale=2,
                    )
                gr.Markdown(
                    "#### In-loop through training, holdout at the end\n"
                    "The two series answer one question: does the score the run "
                    "was tracked on in training survive on the twelve unseen "
                    "tracks? The holdout is evaluated once, at the final "
                    "checkpoint — that is when the trainer runs it, so a "
                    "per-checkpoint holdout curve does not exist."
                )
                tv_curve_plot = gr.Plot(value=_empty_fig("pick a run"))
                tv_gap_plot = gr.Plot(value=_empty_fig("pick a run"))
                tv_dist_plot = gr.Plot(value=_empty_fig("pick a run"))
                tv_md = gr.Markdown(
                    "**Nothing selected.** Pick a study on MODELS, then a run here."
                )
                tv_table = gr.Dataframe(
                    headers=list(TRAIN_EVAL_COLUMNS),
                    interactive=False,
                    label="Per holdout track: episodes, holdout score, in-loop, gap",
                )
            with gr.Tab("RUNS"):
                runs_df_ui = gr.Dataframe(
                    value=initial[28],
                    headers=list(RUN_COLUMNS),
                    interactive=False,
                    label="Runs in the study (click a row)",
                )
                run_summary = gr.Markdown(initial[29])
                thumbs = gr.Plot(value=initial[30])

        scope_inputs = [
            study_dd, track_dd, sort_by, sort_dir, cond_cb, base_dd, conds_cbg,
            seeds_cbg, run_dd, best_k_sl, subset_rd, top_k_sl, picked_dd,
            model_track_dd, halt_k_sl, window_sl, panel_run_dd, traj_track_dd,
            traj_ckpt_dd, traj_k_sl,
        ]
        scope_outputs = [
            header, study_dd, models_scope, model_card, status_group, status_md,
            status_table, top_df, iqm_plot, curve_plot, halt_plot, halt_md,
            halt_k_sl, picked_dd, model_track_dd, top_k_sl,
            track_dd, map_ckpt_dd, track_map, track_df_ui, checkpoint_plot,
            cond_cb, base_dd, analysis_md, iqm_fig, profile_fig, improve_fig,
            strip_fig, runs_df_ui, run_summary, thumbs, conds_cbg, seeds_cbg,
            run_dd, best_k_sl, scope_md, summary_df_ui, scores_plot, bestk_df_ui,
            panel_run_dd, traj_track_dd, traj_ckpt_dd, traj_plot, holdout_plot,
            panels_md, tv_run_dd, final_plot, final_md, checkpoint_md,
        ]
        panel_outputs = [panel_run_dd, traj_track_dd, traj_ckpt_dd, traj_plot,
                         holdout_plot, panels_md]
        study_dd.change(_scope_outputs, scope_inputs, scope_outputs)
        clear_study.click(_clear_study, scope_inputs, scope_outputs)
        models_inputs = [top_k_sl, subset_rd, picked_dd, model_track_dd, halt_k_sl,
                         window_sl, panel_run_dd, traj_track_dd, traj_ckpt_dd,
                         traj_k_sl]
        models_outputs = [models_scope, model_card, top_df, iqm_plot, curve_plot,
                          halt_plot, halt_md, halt_k_sl, status_group,
                          *panel_outputs]
        for control in (subset_rd, top_k_sl, picked_dd, model_track_dd, window_sl):
            control.change(_render_models, models_inputs, models_outputs)
        halt_k_sl.change(
            _on_halt_k,
            [halt_k_sl, subset_rd, picked_dd, model_track_dd, window_sl, top_k_sl,
             panel_run_dd, traj_track_dd, traj_ckpt_dd, traj_k_sl],
            models_outputs,
        )
        panel_inputs = [panel_run_dd, traj_track_dd, traj_ckpt_dd, traj_k_sl]
        for control in panel_inputs:
            control.change(_render_panels, panel_inputs, panel_outputs)
        status_btn.click(_show_best_status, None, [status_group, status_md, status_table])
        top_df.select(_on_top_select, None, [status_group, status_md, status_table])
        cond_inputs = [conds_cbg, seeds_cbg, run_dd, best_k_sl]
        cond_outputs = [scope_md, summary_df_ui, scores_plot, bestk_df_ui]
        for control in cond_inputs:
            control.change(_render_conditions, cond_inputs, cond_outputs)
        clear_btn.click(_clear_selection, None, [conds_cbg, seeds_cbg, run_dd])
        track_dd.change(_render_map, [track_dd, map_ckpt_dd], [track_map])
        map_ckpt_dd.change(_render_map, [track_dd, map_ckpt_dd], [track_map])
        track_inputs = [track_dd, sort_by, sort_dir]
        track_dd.change(_render_track_table, track_inputs, [track_df_ui])
        sort_by.change(_render_track_table, track_inputs, [track_df_ui])
        sort_dir.change(_render_track_table, track_inputs, [track_df_ui])
        cmp_inputs = [cond_cb, base_dd]
        cmp_outputs = [analysis_md, iqm_fig, profile_fig, improve_fig, strip_fig]
        compare_btn.click(_force_compare, cmp_inputs, cmp_outputs)
        cond_cb.change(_render_compare, cmp_inputs, cmp_outputs)
        base_dd.change(_render_compare, cmp_inputs, cmp_outputs)
        runs_df_ui.select(_on_run_select, None, [thumbs, run_summary])
        tv_inputs = [tv_run_dd, tv_metric_rd]
        tv_outputs = [tv_curve_plot, tv_gap_plot, tv_dist_plot, tv_table, tv_md]
        for control in tv_inputs:
            control.change(_render_train_eval, tv_inputs, tv_outputs)
        refresh_btn.click(_refresh, scope_inputs, scope_outputs)
    return demo


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry: serve the dashboard (see module docstring for Colab use).

    Args:
        argv: Command-line arguments; None reads sys.argv.
    """
    parser = argparse.ArgumentParser(
        description="Gradio dashboard over DeepRacer eval runs."
    )
    parser.add_argument(
        "--root",
        default="runs",
        help="runs root scanned for studies (nothing is shown until a study is picked)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"serve port (default {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--anchors",
        default=None,
        help="anchors JSON override (default <root>/anchors.json when present)",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="create a public link (Colab: launch(share=True), no tunnel needed)",
    )
    args = parser.parse_args(argv)
    demo = build_app(args.root, anchors_path=args.anchors)
    demo.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
