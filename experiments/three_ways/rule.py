"""Says which way is better: clean laps first, then the lap time. Written before any run."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from math import sqrt

import numpy as np
from scipy.stats import t as student

PAIRS = 3  # by reward - two parts, copy - two parts, by reward - copy
CONFIDENCE = 1 - 0.05 / PAIRS  # so that all three intervals hold together with 95 %
LAPS_MARGIN = 2.0  # points of clean laps that matter, as in the test of 28 Dec
TIME_MARGIN = 2.0  # percent of the lap time, 0.6 s of a lap of 30 s


@dataclass(frozen=True)
class Gap:
    """Difference between the means of two ways.

    Attributes:
        mean: First way minus second way.
        low: Lower end of the interval.
        high: Upper end.
    """

    mean: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.mean:+.1f} [{self.low:+.1f}, {self.high:+.1f}]"


class Answer(Enum):
    """What the rule says about one pair of ways."""

    MORE_CLEAN = "drives more clean laps"
    FEWER_CLEAN = "drives fewer clean laps"
    SLOWER = "equally clean, and slower"
    FASTER = "equally clean, and faster"
    EQUAL = "equal: clean laps and lap time"
    SAME_LAPS = "equally clean; lap time not decided"
    OPEN = "not decided"


def gap(first: Sequence[float], second: Sequence[float], confidence: float = CONFIDENCE) -> Gap:
    """Compares two ways whose trainings have nothing in common (Welch).

    Args:
        first: One number per training.
        second: The same for the other way.
        confidence: Chance that the interval holds the true difference.
    """
    shares = [np.var(values, ddof=1) / len(values) for values in (first, second)]
    mean = float(np.mean(first) - np.mean(second))
    error = sqrt(sum(shares))
    if error == 0:
        return Gap(mean, mean, mean)
    parts = zip(shares, (first, second), strict=True)
    freedom = error**4 / sum(share**2 / (len(values) - 1) for share, values in parts)
    half = float(student.ppf((1 + confidence) / 2, freedom)) * error
    return Gap(mean, mean - half, mean + half)


def time_gap(first: Sequence[float], second: Sequence[float]) -> Gap:
    """Compares the lap times of two ways, in percent of their common mean.

    Args:
        first: Mean time of a clean lap in seconds, one number per training.
        second: The same for the other way.
    """
    unit = (np.mean(first) + np.mean(second)) / 200
    return gap(np.asarray(first) / unit, np.asarray(second) / unit)


def side(found: Gap, margin: float) -> int | None:
    """Judges one difference.

    Args:
        found: The difference.
        margin: Smaller true differences do not matter.

    Returns:
        1 or -1 when the first way has more or less, 0 when they are equal in practice, None
        when it stays open.
    """
    if -margin < found.low and found.high < margin:
        return 0
    if found.low > 0 and found.mean >= margin:
        return 1
    if found.high < 0 and found.mean <= -margin:
        return -1
    return None


def answer(laps: Gap, time: Gap) -> Answer:
    """Applies the rule to one pair of ways.

    Args:
        laps: Difference of the clean laps on the 47 training tracks, in points.
        time: Difference of the lap times, in percent; above 0 the first way is slower.
    """
    cleaner = side(laps, LAPS_MARGIN)
    if cleaner is None:
        return Answer.OPEN
    if cleaner != 0:
        return Answer.MORE_CLEAN if cleaner > 0 else Answer.FEWER_CLEAN
    slower = side(time, TIME_MARGIN)
    if slower is None:
        return Answer.SAME_LAPS
    return {1: Answer.SLOWER, -1: Answer.FASTER, 0: Answer.EQUAL}[slower]
