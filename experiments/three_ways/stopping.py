"""When a training ends, and which of its networks are reported: the same rule for all methods."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class StopRule:
    """Ends a training that no longer gets better in the short checks.

    Attributes:
        least: Never ends before this many checks.
        patience: Ends when the last so many checks brought no new best.
        new_best: How much better, as a share of the laps, a new best must be.
    """

    least: int
    patience: int
    new_best: float

    def stops_after(self, checks: Sequence[float]) -> int | None:
        """Finds the check that ended the training.

        Args:
            checks: Share of clean laps in every check so far, from 0 to 1.

        Returns:
            How many checks belong to the training, or None while it goes on.
        """
        for done in range(max(self.least, self.patience + 1), len(checks) + 1):
            before = max(checks[: done - self.patience])
            if max(checks[done - self.patience : done]) < before + self.new_best:
                return done
        return None


@dataclass(frozen=True)
class Reported:
    """The two networks of a training that are tested, as numbers of checks, from 1.

    Attributes:
        last: The network at the end.
        best: The first one with the best check.
        stopped: Whether the rule ended the training; False if the largest length did.
    """

    last: int
    best: int
    stopped: bool


def reported(checks: Sequence[float], rule: StopRule) -> Reported:
    """Chooses the networks; checks after the end of the training do not count.

    Args:
        checks: Share of clean laps in every check.
        rule: When the training ended.
    """
    end = rule.stops_after(checks)
    own = checks[:end]
    return Reported(len(own), own.index(max(own)) + 1, end is not None)


def part_file(part: int) -> str:
    """Names the network after a part of the training, for example "part_03.pt".

    Args:
        part: How many parts were done.
    """
    return f"part_{part:02d}.pt"
