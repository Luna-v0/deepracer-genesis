"""Compares the sets of road values from saved first laps: shares of clean laps and lap times."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from json import loads
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from deepracer_genesis import ASSETS_DIR
from deepracer_genesis.envs.track import TRACKS
from deepracer_genesis.envs.track import load_route
from deepracer_genesis.envs.track import route_half_width_local
from experiments.mindr_train import CLEAN

TURNABLE_M = 1.0  # a car that cannot turn this tightly cannot follow every track
NARROW_M = 0.40  # largest half width of a narrow road; the real mat has 0.35 m
GOOD_ENOUGH = -1.0  # points that a smaller set may lose at most, with 95 % confidence
CLEARLY_WORSE = -2.0  # points below the best set at which a set is left out


@dataclass(frozen=True)
class Laps:
    """The first laps of one driver.

    Attributes:
        clean: Whether each car finished its lap on the road.
        can_turn: Whether each car can turn tightly enough for every track.
        narrow: Whether each car's road is narrow.
        seconds: How long each car drove.
    """

    clean: np.ndarray
    can_turn: np.ndarray
    narrow: np.ndarray
    seconds: np.ndarray


@cache
def is_narrow(track: str) -> bool:
    """Says whether half of the track's middle road width is at most ``NARROW_M``."""
    route = load_route(str(Path(ASSETS_DIR) / TRACKS[track][1]))
    return float(np.median(route_half_width_local(route))) <= NARROW_M


def read_laps(saved: Sequence[dict]) -> Laps:
    """Joins saved results of one driver, for example one per track.

    Args:
        saved: Results of ``drive_copies`` or of ``camera_chain.drive``.
    """
    tracks = [part["tracks"][place] for part in saved for place in part["track_index"]]
    return Laps(
        clean=np.array([end == CLEAN for part in saved for end in part["terminal"]]),
        can_turn=np.array(
            [radius <= TURNABLE_M for part in saved for radius in part["turning_radius_m"]]
        ),
        narrow=np.array([is_narrow(track) for track in tracks]),
        seconds=np.array(
            [steps * part["control_dt_s"] for part in saved for steps in part["active_steps"]]
        ),
    )


def share(laps: Laps, cars: np.ndarray) -> float:
    """Calculates the clean first laps in percent; not a number if there are no such cars.

    Args:
        laps: The laps of one driver.
        cars: Which cars count, True or False per car.
    """
    return 100 * float(laps.clean[cars].mean()) if cars.any() else float("nan")


def facts(laps: Laps) -> dict[str, float]:
    """Calculates the numbers that are reported for one driver.

    Returns:
        Clean laps in percent for groups of cars, and the mean time of a clean lap in seconds.
    """
    everyone = np.ones_like(laps.clean)
    return {
        "clean_all": share(laps, everyone),
        "clean_can_turn": share(laps, laps.can_turn),
        "clean_narrow": share(laps, laps.narrow),
        "clean_not_narrow": share(laps, ~laps.narrow),
        "lap_s": float(laps.seconds[laps.clean].mean()) if laps.clean.any() else float("nan"),
    }


def mean_and_margin(values: Sequence[float]) -> tuple[float, float]:
    """Calculates the mean and half of its 95 % interval over the seeds.

    Args:
        values: One number per seed; with a single one the margin is not a number.
    """
    count = len(values)
    if count < 2:
        return float(np.mean(values)), float("nan")
    margin = student_t.ppf(0.975, count - 1) * np.std(values, ddof=1) / sqrt(count)
    return float(np.mean(values)), float(margin)


def difference(
    one: Mapping[int, float], other: Mapping[int, float]
) -> tuple[float, float, float]:
    """Compares two sets seed by seed; both drove the same cars.

    Args:
        one: Clean laps in percent of every seed.
        other: The same for the set to compare with.

    Returns:
        Mean of one minus other, and the lower and upper end of its 95 % interval.
    """
    seeds = sorted(set(one) & set(other))
    mean, margin = mean_and_margin([one[seed] - other[seed] for seed in seeds])
    return mean, mean - margin, mean + margin


def best_set(clean: Mapping[str, Mapping[int, float]]) -> str:
    """Finds the set with the most clean laps.

    Args:
        clean: For every set the clean laps in percent of every seed.
    """
    return max(clean, key=lambda name: np.mean(list(clean[name].values())))


def smallest_good_enough(
    clean: Mapping[str, Mapping[int, float]], sizes: Mapping[str, int]
) -> str:
    """Finds the smallest set that surely loses less than one point against the best.

    Args:
        clean: For every set the clean laps in percent of every seed.
        sizes: How many values every set has.
    """
    best = best_set(clean)
    for name in sorted(clean, key=sizes.__getitem__):
        if name == best or difference(clean[name], clean[best])[1] > GOOD_ENOUGH:
            return name
    return best


def clearly_worse(clean: Mapping[str, Mapping[int, float]]) -> set[str]:
    """Lists the sets that lose more than two points, with an interval below zero.

    Args:
        clean: For every set the clean laps in percent of every seed.
    """
    best = clean[best_set(clean)]
    found = set()
    for name, seeds in clean.items():
        mean, _, upper = difference(seeds, best)
        if mean < CLEARLY_WORSE and upper < 0:
            found.add(name)
    return found


def read_file(file: Path) -> dict:
    """Reads one saved ``.json`` file."""
    return loads(file.read_text())
