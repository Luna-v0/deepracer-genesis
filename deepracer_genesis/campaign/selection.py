"""Choose which study to serve and enforce the trial cap."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class StudyLoad:
    """How full one study is.

    Attributes:
        study_name: Optuna name, for example "thesis_jan.search.state.r0".
        live: Trials that count against the cap: complete, pruned or running.
        running: Trials running now, a subset of live.
        cap: Target number of finished trials for the study.
        paused: Whether the owner has paused the study.
    """

    study_name: str
    live: int
    running: int
    cap: int
    paused: bool = False

    @property
    def has_room(self) -> bool:
        """Whether a worker can take a new trial from this study."""
        return not self.paused and self.live < self.cap


@dataclass(frozen=True)
class Decision:
    """Worker's next action: serve a study, wait for running trials, or stop.

    Attributes:
        study_name: Study to serve, or None to wait or stop.
        done: True when nothing is left to run.
    """

    study_name: str | None = None
    done: bool = False


def decide(study_loads: Iterable[StudyLoad]) -> Decision:
    """Choose the study with fewest live trials, breaking ties by name.

    Args:
        study_loads: Trial counts, caps and pause flags for the candidate studies.

    Returns:
        A study to serve, a request to wait, or a decision to stop.
    """
    candidates = sorted(study_loads, key=lambda load: load.study_name)
    available = [load for load in candidates if load.has_room]
    if available:
        return Decision(
            study_name=min(available, key=lambda load: load.live).study_name
        )
    if any(load.running for load in candidates if not load.paused):
        return Decision()
    return Decision(done=True)


def within_cap(live_numbers: Sequence[int], trial_number: int, cap: int) -> bool:
    """Give slots to the earliest live trials when workers race.

    Args:
        live_numbers: Trial numbers in the study that currently count toward the cap.
        trial_number: Number of the new trial requesting a slot.
        cap: Target number of finished trials for this study.

    Returns:
        True if the requested trial number is among the first cap live trials.
    """
    return trial_number in sorted(live_numbers)[:cap]
