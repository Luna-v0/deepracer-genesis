"""Applies the rule of DESIGN.md and makes the tables."""

from __future__ import annotations

from dataclasses import dataclass
from json import loads

import numpy as np
from scipy.stats import t as student_t

from experiments.oracle_training import DIARY_FILE
from experiments.policy_memory.drives import MAIN_TESTS
from experiments.policy_memory.inputs import EXACT
from experiments.policy_memory.inputs import TEST
from experiments.policy_memory.settings import CONFIDENCE
from experiments.policy_memory.settings import GROUP
from experiments.policy_memory.settings import LEAST_GAIN
from experiments.policy_memory.settings import MOST_PRICE
from experiments.policy_memory.settings import SEEDS
from experiments.policy_memory.study import CHOICE_FILE
from experiments.policy_memory.study import LAPS
from experiments.policy_memory.study import MAIN
from experiments.policy_memory.training import ARMS
from experiments.policy_memory.training import COMMANDS
from experiments.policy_memory.training import HISTORY
from experiments.policy_memory.training import NOW
from experiments.policy_memory.training import STATE
from experiments.policy_memory.training import runs_of

LATE, BEFORE = slice(980, 1080), slice(880, 980)  # updates
STILL_LEARNING = 0.9  # crashes late / before; below this the training was not finished


@dataclass(frozen=True)
class Laps:
    """The laps of one arm with one kind of errors, only those that count.

    Attributes:
        clean: ``(seeds, cars)`` True for a clean first lap.
        steps: ``(seeds, cars)`` decisions in the lap.
        full_lock: ``(seeds, cars)`` answers with full steering.
        steering_change: ``(seeds, cars)`` sum of the changes between answers; steering goes
            from -1 to 1.
        track: ``(cars,)`` number of the track.
        dt_s: Seconds between two decisions.
    """

    clean: np.ndarray
    steps: np.ndarray
    full_lock: np.ndarray
    steering_change: np.ndarray
    track: np.ndarray
    dt_s: float


def read(memory: str, errors: str) -> Laps:
    """Reads the laps of all seeds of one arm.

    Args:
        memory: Key of ``ARMS``.
        errors: From ``MAIN_TESTS``.
    """
    files = [LAPS / f"{memory}_{first}_{errors}.json" for first in range(0, len(SEEDS), GROUP)]
    parts = [loads(file.read_text()) for file in files]
    policies = [laps for part in parts for laps in part["policies"].values()]
    counted = np.array(policies[0]["counted"])

    def column(name: str) -> np.ndarray:
        return np.array([laps[name] for laps in policies])[:, counted]

    return Laps(
        column("terminal") == 0,
        column("active_steps"),
        column("full_lock"),
        column("steering_change"),
        column("track_index")[0],
        parts[0]["control_dt_s"],
    )


def interval(gain: np.ndarray, track: np.ndarray, confidence: float) -> tuple[float, float]:
    """Calculates a mean difference and its interval from the spread of seeds and of tracks.

    Args:
        gain: ``(seeds, cars)`` differences on the same seed and car, in points.
        track: ``(cars,)`` number of the track.
        confidence: For example 0.975.

    Returns:
        The mean, and half of the interval's width.
    """
    seeds = gain.mean(axis=1)
    tracks = np.array([gain[:, track == one].mean() for one in np.unique(track)])
    parts = np.array([rows.var(ddof=1) / len(rows) for rows in (seeds, tracks)])
    free = np.array([len(seeds) - 1, len(tracks) - 1])
    degrees = parts.sum() ** 2 / (parts**2 / free).sum()
    half = student_t.ppf((1 + confidence) / 2, degrees) * np.sqrt(parts.sum())
    return float(gain.mean()), float(half)


def gain_line(memory: str, errors: str, confidence: float = CONFIDENCE) -> tuple[str, bool]:
    """Compares one arm with today's.

    Args:
        memory: Key of ``ARMS``.
        errors: From ``MAIN_TESTS``.
        confidence: See ``interval``.

    Returns:
        A line of text, and whether the arm helps by rule 1.
    """
    new, today = read(memory, errors), read(COMMANDS, errors)
    gain = 100 * (new.clean.astype(float) - today.clean)
    mean, half = interval(gain, new.track, confidence)
    line = f"{memory} - {COMMANDS}, {errors}: {mean:+.1f} [{mean - half:+.1f}, {mean + half:+.1f}]"
    return line, mean >= LEAST_GAIN and mean - half > 0


def arm_line(memory: str, errors: str) -> str:
    """Describes how one arm drives: clean laps, lap time and steering."""
    laps = read(memory, errors)
    seeds = 100 * laps.clean.mean(axis=1)
    steps = laps.steps.sum()
    return (
        f"{memory:9s} {errors:26s} clean {seeds.mean():5.1f} (worst seed {seeds.min():.1f}) "
        f"lap {laps.dt_s * laps.steps[laps.clean].mean():.1f} s "
        f"full lock {100 * laps.full_lock.sum() / steps:.1f} % "
        f"mean steering change {laps.steering_change.sum() / steps:.3f}"
    )


def learning_line(memory: str, change: float) -> str:
    """Says whether the crashes still fell at the end of the training.

    Args:
        memory: Key of ``ARMS``.
        change: The arm's wanted change per update.
    """
    runs = runs_of(memory, change, SEEDS, MAIN)
    diaries = [loads((run.out / run.name / DIARY_FILE).read_text()) for run in runs]
    crashes = np.array([diary["crashes"] for diary in diaries])
    share = crashes[:, LATE].mean() / crashes[:, BEFORE].mean()
    word = "NOT finished learning" if share < STILL_LEARNING else "no more large change"
    return f"{memory}: crashes late / before {share:.2f}, {word}"


def report() -> list[str]:
    """Makes all lines; the rule comes first."""
    lines = [f"wanted change per update: {CHOICE_FILE.read_text()}"]
    for memory in (HISTORY, STATE):
        line, helps = gain_line(memory, TEST)
        price = 100 * (read(memory, EXACT).clean.mean() - read(COMMANDS, EXACT).clean.mean())
        fine = price >= -MOST_PRICE
        lines.append(f"RULE {line}: {'helps' if helps else 'not shown'}; with exact values "
                     f"{price:+.1f}: {'fine' if fine else 'too high a price'}")
    lines.append(gain_line(NOW, TEST)[0])
    lines += [gain_line(memory, errors)[0] for errors in MAIN_TESTS if errors != TEST
              for memory in ARMS if memory != COMMANDS]
    lines += [arm_line(memory, errors) for errors in MAIN_TESTS for memory in ARMS]
    choice = loads(CHOICE_FILE.read_text())
    return lines + [learning_line(memory, choice[memory]) for memory in ARMS]
