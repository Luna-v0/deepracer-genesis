"""Writes the table of the finals: the last program. The unseen tracks with DYNAMICS-SMALL decide.

The rule is the pilot's (``experiments/three_ways/rule.py``); the rank test is the second test.
"""

from __future__ import annotations

from collections.abc import Sequence
from json import loads
from statistics import fmean
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import binomtest
from scipy.stats import mannwhitneyu

from experiments.campaign_ways.final_drives import TESTS
from experiments.campaign_ways.final_drives import FinalTest
from experiments.campaign_ways.finalists import DRIVING_WAYS
from experiments.campaign_ways.finalists import END
from experiments.campaign_ways.finalists import winners_settings
from experiments.campaign_ways.finals import HOURS_FILE
from experiments.campaign_ways.finals import final_cells
from experiments.campaign_ways.pictures import CHECKS_FILE
from experiments.campaign_ways.question_1 import CAR
from experiments.campaign_ways.question_1 import FINAL_SEEDS
from experiments.campaign_ways.question_1 import SPEED_LIMIT
from experiments.mindr_train import CLEAN
from experiments.three_ways.rule import CONFIDENCE
from experiments.three_ways.rule import answer
from experiments.three_ways.rule import gap
from experiments.three_ways.rule import time_gap

if TYPE_CHECKING:
    from deepracer_genesis.campaign.plan import Cell

TABLE_FILE = END / "table.txt"
PAIRS = (
    ("end_to_end", "driver_with_reader"), ("copying", "driver_with_reader"),
    ("end_to_end", "copying"),
)
FIRST_LINE = (
    f"Simulation, from pictures, reward S, {SPEED_LIMIT} m/s, plain look, our camera, "
    f"{len(FINAL_SEEDS)} trainings per way on the 47 training tracks, first laps"
)
WORKS = 90.0  # percent of clean laps on the training tracks, for the share that works
WITH_RELATIVES = (
    "2022_august_open", "2022_july_open", "arctic_open", "hamption_open", "caecer_loop"
)
Numbers = dict[str, np.ndarray]  # way -> (seeds, 2): clean laps in percent, lap time in seconds


def measures(laps: dict[str, dict[str, list]], tracks: Sequence[str]) -> tuple[float, float]:
    """Calculate what is compared for one driver.

    Args:
        laps: Track -> its laps, from the drives.
        tracks: The tracks that count.

    Returns:
        Clean laps in percent and the mean time of a clean lap in seconds; not a number if the
        driver has no clean lap.
    """
    ends = np.concatenate([laps[track]["end"] for track in tracks])
    seconds = np.concatenate([laps[track]["seconds"] for track in tracks])
    clean = ends == CLEAN
    return 100 * clean.mean(), seconds[clean].mean() if clean.any() else np.nan


def numbers_of(test: FinalTest, tracks: Sequence[str]) -> Numbers:
    """Read one test of all ways.

    Args:
        test: The test; it was driven.
        tracks: The tracks of it that count.

    Returns:
        The measures of every final driver.
    """
    return {
        way: np.array(
            [
                measures(loads((cell.root / test.file).read_text()), tracks)
                for cell in final_cells(way)
            ]
        )
        for way in DRIVING_WAYS
    }


def way_lines(numbers: Numbers, works: dict[str, np.ndarray]) -> list[str]:
    """Write one line per way: all trainings, then only those that work.

    Args:
        numbers: From ``numbers_of``.
        works: Way -> for every seed whether its training works.

    Returns:
        The lines.
    """
    lines = []
    for way, own in numbers.items():
        every = " / ".join(f"{clean:.1f}" for clean in own[:, 0])
        good = own[works[way], 0].mean() if works[way].any() else np.nan
        lines.append(
            f"  {way:18} clean laps {own[:, 0].mean():5.1f} % (working trainings only "
            f"{good:.1f}), clean lap {lap_times(own).mean():.2f} s | {every}"
        )
    return lines


def lap_times(own: np.ndarray) -> np.ndarray:
    """Pick the lap times of the drivers that have one.

    Args:
        own: ``(seeds, 2)`` measures of one way.

    Returns:
        Seconds; one not-a-number if no driver finished a lap.
    """
    times = own[~np.isnan(own[:, 1]), 1]
    return times if len(times) else np.array([np.nan])


def rule_lines(numbers: Numbers) -> list[str]:
    """Apply the rule and the rank test to every pair of ways; failures count.

    Args:
        numbers: From ``numbers_of``.

    Returns:
        One line per pair.
    """
    lines = []
    for first, second in PAIRS:
        one, other = numbers[first], numbers[second]
        laps = gap(one[:, 0], other[:, 0])
        times = lap_times(one), lap_times(other)
        enough = min(len(own) for own in times) > 1  # an interval needs two drivers
        time = time_gap(*times) if enough else gap([np.nan] * 2, [np.nan] * 2)
        chance = mannwhitneyu(one[:, 0], other[:, 0]).pvalue
        order = "decided" if chance < 1 - CONFIDENCE else "not decided"
        lines.append(
            f"  {first} against {second}: {answer(laps, time).value} | clean {laps} points, "
            f"lap time {time} % | rank test p = {chance:.4f}, {order}"
        )
    return lines


def share_lines(works: dict[str, np.ndarray]) -> list[str]:
    """Write how many trainings of each way work, and how long they were.

    Args:
        works: Way -> for every seed whether its training works.

    Returns:
        One line per way.
    """
    lines = []
    for way, own in works.items():
        cells = final_cells(way)
        interval = binomtest(int(own.sum()), len(own)).proportion_ci(0.95)
        steps = fmean(loads((cell.root / CHECKS_FILE).read_text())["steps"] for cell in cells)
        lines.append(
            f"  {way:18} {own.sum()} of {len(own)} work, 95 % interval {interval.low:.0%} to "
            f"{interval.high:.0%}; mean length {steps / 1e6:.2f} M steps, "
            f"{fmean(map(own_hours, cells)):.2f} h; "
            f"{winners_settings(way)}"
        )
    return lines


def own_hours(cell: Cell) -> float:
    """Read how long a final training took.

    Args:
        cell: The training.

    Returns:
        Its hours; trainings that ran together share their time.
    """
    facts = loads((cell.root / HOURS_FILE).read_text())
    return facts["hours"] / facts["trained_together"]


def is_driven(test: FinalTest) -> bool:
    """Look for the results of a test.

    Args:
        test: The test.

    Returns:
        Whether every final driver has driven it.
    """
    cells = [cell for way in DRIVING_WAYS for cell in final_cells(way)]
    return all((cell.root / test.file).exists() for cell in cells)


def section(test: FinalTest, works: dict[str, np.ndarray]) -> list[str]:
    """Write the results of one test.

    Args:
        test: The test.
        works: Way -> for every seed whether its training works.

    Returns:
        Its lines; the unseen tracks also without the five that have a relative in training.
    """
    kind = "unseen" if test.unseen else "training"
    title = f"{test.cars}, {len(test.tracks)} {kind} tracks"
    if not is_driven(test):
        return [f"{title}: not driven yet"]
    if test.unseen and test.actions == CAR:
        title += ": THIS DECIDES"
    numbers = numbers_of(test, test.tracks)
    lines = [title, *way_lines(numbers, works), *rule_lines(numbers)]
    if test.unseen:
        alone = [track for track in test.tracks if track not in WITH_RELATIVES]
        lines += [f" only the {len(alone)} tracks without a relative in training"]
        lines += way_lines(numbers_of(test, alone), works)
    return lines


def main() -> None:
    """Write and print the table; a test that was not driven yet is named."""
    training = next(test for test in TESTS if test.actions == CAR and not test.unseen)
    numbers = numbers_of(training, training.tracks)
    works = {way: own[:, 0] >= WORKS for way, own in numbers.items()}
    lines = [
        FIRST_LINE,
        f"A training works with {WORKS:.0f} % clean laps on the {training.cars} training tracks",
        *share_lines(works),
    ]
    for test in TESTS:
        lines += ["", *section(test, works)]
    TABLE_FILE.write_text("\n".join(lines) + "\n")
    print(TABLE_FILE.read_text(), flush=True)


if __name__ == "__main__":
    main()
