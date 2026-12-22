"""Which study a worker serves next, and whether a new trial fits the cap (pure)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class StudyLoad:
    """How full one study is.

    Attributes:
        name: Study name.
        live: Trials that count against the cap: complete, pruned or running.
        running: Trials running now (a subset of `live`).
        cap: Trials the study needs.
        paused: Whether the campaign's owner paused it.
    """

    name: str
    live: int
    running: int
    cap: int
    paused: bool = False

    @property
    def has_room(self) -> bool:
        return not self.paused and self.live < self.cap


@dataclass(frozen=True)
class Decision:
    """What a worker does next: serve `study`, or wait, or stop when `done`."""

    study: str | None = None
    done: bool = False


def decide(loads: Iterable[StudyLoad]) -> Decision:
    """Serve the open study with the fewest live trials (ties: first name), else wait.

    Waiting while trials run lets a dead worker's trial be retried by a live one.
    """
    loads = sorted(loads, key=lambda load: load.name)
    open_ = [load for load in loads if load.has_room]
    if open_:
        return Decision(study=min(open_, key=lambda load: load.live).name)
    if any(load.running for load in loads if not load.paused):
        return Decision()
    return Decision(done=True)


def within_cap(live_numbers: Sequence[int], mine: int, cap: int) -> bool:
    """Whether trial `mine` is among the first `cap` live trials of its study.

    Two workers can ask for the last slot at once; the later trial gives way.
    """
    return mine in sorted(live_numbers)[:cap]
