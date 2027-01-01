"""Read and display study progress and wall-clock hours per GPU type."""

from __future__ import annotations

from collections import Counter
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from optuna.storages import BaseStorage
from optuna.study import Study
from optuna.trial import FrozenTrial
from optuna.trial import TrialState

from deepracer_genesis.campaign.definition import Campaign
from deepracer_genesis.campaign.naming import SearchStudy
from deepracer_genesis.campaign.storage import startup_storage
from deepracer_genesis.campaign.studies import WITHDRAWN
from deepracer_genesis.campaign.studies import campaign_studies

_STATES = ("complete", "pruned", "running", "waiting", "fail", WITHDRAWN)


@dataclass(frozen=True)
class StudyStatus:
    """One study's row in the status table.

    Attributes:
        study_name: Optuna name, for example "thesis_jan.search.state.r0".
        paused: Whether the study hands out no new trials.
        counts: Number of trials per state, for example {"complete": 12}.
        best: Best score of a completed trial, or None before the first one.
        score_name: Name of the method's score function; only numbers with the same
            name can be compared.
        cell_hours: Wall-clock hours of all its cells.
    """

    study_name: str
    paused: bool
    counts: Counter[str]
    best: float | None
    score_name: str
    cell_hours: float


@dataclass(frozen=True)
class GpuUse:
    """One GPU model's row in the status table.

    Attributes:
        gpu: GPU model, or "none found".
        cells: Number of cells it ran.
        hours: Wall-clock hours of those cells.
    """

    gpu: str
    cells: int
    hours: float


@dataclass(frozen=True)
class CampaignStatus:
    """Everything the status table shows.

    Attributes:
        studies: One row per search study.
        gpus: One row per GPU model.
    """

    studies: tuple[StudyStatus, ...]
    gpus: tuple[GpuUse, ...]


@dataclass(frozen=True)
class _CellUse:
    """The time that one cell took on a GPU.

    Attributes:
        gpu: GPU model, or "none found".
        hours: Wall-clock hours of the cell.
    """

    gpu: str
    hours: float


def read_status(campaign: Campaign, storage: BaseStorage) -> CampaignStatus:
    """Count trials and summarize the recorded cell hours.

    Args:
        campaign: Configuration identifying the studies to inspect.
        storage: Shared Optuna study storage.

    Returns:
        Study rows and totals grouped by GPU type.
    """
    rows = []
    per_gpu: defaultdict[str, list[float]] = defaultdict(list)
    for study in campaign_studies(campaign, storage):
        trials = study.get_trials(deepcopy=False)
        cells = tuple(_cell_uses(trials))
        rows.append(_study_status(study, trials, cells, _score_name(campaign, study)))
        for cell in cells:
            per_gpu[cell.gpu].append(cell.hours)
    gpus = tuple(
        GpuUse(gpu, len(hours), sum(hours)) for gpu, hours in sorted(per_gpu.items())
    )
    return CampaignStatus(tuple(rows), gpus)


def _cell_uses(trials: Sequence[FrozenTrial]) -> Iterator[_CellUse]:
    """Read GPU time from attempts that ran cells, excluding queued copies.

    Args:
        trials: Trials of one study, in any state.

    Yields:
        One entry per recorded cell, trial by trial.
    """
    for trial in trials:
        # A queued retry carries a copy of the previous attempt's summaries.
        if trial.state != TrialState.WAITING:
            for cell in trial.user_attrs.get("cells", []):
                yield _CellUse(cell.get("gpu") or "none found", cell["seconds"] / 3600)


def _score_name(campaign: Campaign, study: Study) -> str:
    """Name the function that scored a study's trials.

    Args:
        campaign: Configuration with the methods.
        study: One of its studies.

    Returns:
        The function's name, or "unknown" if the campaign lost the method.
    """
    search = SearchStudy.from_database_name(study.study_name)
    if search is None or search.method_name not in campaign.methods:
        return "unknown"
    return campaign.methods[search.method_name].score.__name__


def _study_status(
    study: Study,
    trials: Sequence[FrozenTrial],
    cells: Sequence[_CellUse],
    score_name: str,
) -> StudyStatus:
    """Summarize one study's trial states, best score, and recorded cell time.

    Args:
        study: The Optuna study, for its name and pause flag.
        trials: All of its trials.
        cells: The time of each of its cells, from `_cell_uses`.
        score_name: Name of the function that scored them.

    Returns:
        The study's row in the status table.
    """
    counts = Counter(
        WITHDRAWN if trial.user_attrs.get(WITHDRAWN) else trial.state.name.lower()
        for trial in trials
    )
    best = max(
        (
            trial.value
            for trial in trials
            if trial.state == TrialState.COMPLETE and trial.value is not None
        ),
        default=None,
    )
    return StudyStatus(
        study.study_name,
        bool(study.user_attrs.get("paused")),
        counts,
        best,
        score_name,
        sum(cell.hours for cell in cells),
    )


def show_status(campaign: Campaign) -> None:
    """Print trial counts, best scores and cell hours for a campaign.

    Args:
        campaign: Configuration imported from the campaign script.

    Raises:
        StorageConfigError: If the address of the database is not allowed.
    """
    with startup_storage(campaign) as storage:
        status = read_status(campaign, storage)
    _print_studies(status.studies)
    print()
    _print_gpus(status.gpus)


def _print_studies(rows: Sequence[StudyStatus]) -> None:
    """Print one line per study: trials by state, best score and hours.

    Args:
        rows: The rows in the order to print.
    """
    header = f"{'study':<40}" + "".join(f"{state:>10}" for state in _STATES)
    print(header + f"{'cell h':>9}{'best':>9}  score")
    for row in rows:
        study_name = row.study_name + (" (paused)" if row.paused else "")
        best = "-" if row.best is None else f"{row.best:.3f}"
        counts = "".join(f"{row.counts[state]:>10}" for state in _STATES)
        print(
            f"{study_name:<40}{counts}{row.cell_hours:>9.2f}{best:>9}  {row.score_name}"
        )


def _print_gpus(rows: Sequence[GpuUse]) -> None:
    """Print one line per GPU model: cells, hours and hours per cell.

    Args:
        rows: The rows in the order to print; each has at least one cell.
    """
    print(f"{'gpu':<40}{'cells':>10}{'hours':>10}{'h/cell':>10}")
    for use in rows:
        print(
            f"{use.gpu:<40}{use.cells:>10}{use.hours:>10.3f}"
            f"{use.hours / use.cells:>10.3f}"
        )
