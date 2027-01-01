"""The best tries of the search, and which one wins (PLAN.md, section 5)."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from json import dumps
from json import loads
from pathlib import Path
from statistics import fmean
from statistics import median

from optuna import load_study
from optuna.trial import TrialState

from deepracer_genesis.campaign.naming import SearchStudy
from deepracer_genesis.campaign.scoring import track_score
from deepracer_genesis.campaign.storage import startup_storage
from experiments.campaign_ways.question_1 import CAMPAIGN
from experiments.campaign_ways.scoring import DRIVES_FILE
from experiments.campaign_ways.scoring import holdout_of

DRIVING_WAYS = ("end_to_end", "copying", "driver_with_reader")
READER = "road_reader"
END = CAMPAIGN.runs_root / CAMPAIGN.name / "end"  # everything after the search
FAILED_BELOW = 0.5  # share of clean laps; only for the choice of the winner
ALLOWED_FAILURES = 1  # of the 4 trainings of a try


@dataclass(frozen=True)
class Try:
    """A finished try of the search.

    Attributes:
        number: Its number in the database.
        settings: The searched settings by name.
        folders: The output of its trainings, one per group of scoring tracks.
        scores: The score of each training.
    """

    number: int
    settings: Mapping[str, bool | int | float | str]
    folders: tuple[Path, ...]
    scores: tuple[float, ...]


@dataclass(frozen=True)
class Result:
    """How one training drove on its scoring tracks.

    Attributes:
        clean: Share of clean laps, from 0 to 1.
        score: The campaign's score in m/s.
    """

    clean: float
    score: float


def finished_tries(way: str) -> list[Try]:
    """Read the tries of a way from the database.

    Args:
        way: A key of ``METHODS``.

    Returns:
        The tries with all their trainings; the ones that Optuna ended early are left out.

    Raises:
        ValueError: If the search still runs. More tries could change who is among the best.
    """
    name = SearchStudy(CAMPAIGN.name, way, CAMPAIGN.rounds[0]).database_name
    with startup_storage(CAMPAIGN) as storage:
        study = load_study(study_name=name, storage=storage)
        ended = study.get_trials(states=(TrialState.COMPLETE, TrialState.PRUNED))
    if len(ended) < CAMPAIGN.tries_of(way):
        raise ValueError(f"{way}: {len(ended)} of {CAMPAIGN.tries_of(way)} tries are finished")
    return [
        Try(
            trial.number,
            trial.params,
            tuple(Path(cell["run_dir"]) for cell in trial.user_attrs["cells"]),
            tuple(cell["score"] for cell in trial.user_attrs["cells"]),
        )
        for trial in ended
        if trial.state == TrialState.COMPLETE
    ]


def best_tries(tries: Sequence[Try], number: int) -> list[Try]:
    """Find the tries with the best mean score over all groups.

    Args:
        tries: From ``finished_tries``.
        number: How many are wanted.

    Returns:
        The best tries, the very best first.
    """
    return sorted(tries, key=lambda own: -fmean(own.scores))[:number]


def result_of(folder: Path) -> Result:
    """Read how a training drove on its scoring tracks.

    Args:
        folder: The folder of its cell; one from the laptop must be copied to the same place.

    Returns:
        Its clean laps and its score.
    """
    tracks = holdout_of(folder / DRIVES_FILE).values()
    return Result(
        fmean(own["clean_completion_rate"] for own in tracks),
        fmean(track_score(own) for own in tracks),
    )


def failures(results: Sequence[Result]) -> int:
    """Count the failed trainings of a try.

    Args:
        results: Its trainings.

    Returns:
        The number with too few clean laps.
    """
    return sum(own.clean < FAILED_BELOW for own in results)


def advantage(results: Sequence[Result], usual: Sequence[float]) -> float:
    """Compare a try with the others on the groups where it did not fail.

    Args:
        results: Its trainings, one per group of scoring tracks.
        usual: The middle score of all tries on each group. Some groups are harder than others,
            so a failure on a hard group must not help the mean.

    Returns:
        How much better than usual its working trainings are, in m/s; the worst value if none.
    """
    gaps = [
        own.score - middle
        for own, middle in zip(results, usual, strict=True)
        if own.clean >= FAILED_BELOW
    ]
    return fmean(gaps) if gaps else float("-inf")


def winner(results: Mapping[int, Sequence[Result]]) -> int:
    """Choose the best try: a single failure is taken as bad luck, two are not.

    Args:
        results: Number of the try -> its four trainings, one per group of scoring tracks.

    Returns:
        The number of the winner. Among tries without a failure it has the best mean score.
    """
    usual = [median(own.score for own in group) for group in zip(*results.values(), strict=True)]
    left = [number for number, own in results.items() if failures(own) <= ALLOWED_FAILURES]
    return max(left or results, key=lambda number: advantage(results[number], usual))


def save_winner(way: str, own: Try) -> None:
    """Write the winner's settings down for the finals.

    Args:
        way: One of ``DRIVING_WAYS``.
        own: The winner.
    """
    text = dumps({"try": own.number, "settings": dict(own.settings)}, indent=1)
    (END / way).mkdir(parents=True, exist_ok=True)
    (END / way / "winner.json").write_text(text)


def winners_settings(way: str) -> dict[str, bool | int | float | str]:
    """Read the settings of a way's winner.

    Args:
        way: One of ``DRIVING_WAYS``.

    Returns:
        The settings by name.
    """
    return loads((END / way / "winner.json").read_text())["settings"]
