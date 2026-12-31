"""Chooses the eight validation tracks from the 47 training tracks, by road shape only.

The rule was written on 26 Dec 2026, before any run of this test.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from deepracer_genesis.datasets.splits import base_circuit
from deepracer_genesis.envs.track import MultiTrack
from experiments.feature_match.results import is_narrow
from experiments.reward_test.bends import STEP_M
from experiments.reward_test.bends import in_tight_bend

# The rule:
# 1. Only tracks without a sister among the 59 training and unseen tracks, for example
#    "_open" and "_pro" of one race. So no version of a validation track is trained on.
# 2. Narrow roads (half width up to 0.40 m) and wide roads are chosen separately: 2 and 6.
# 3. Each kind is sorted by its number of tight bends per lap, then by name, and cut into
#    2 or 6 equal parts. The middle track of every part is taken: from easy to hard.
NARROW_TRACKS = 2
WIDE_TRACKS = 6
VERSIONS = ("_open", "_pro", "_mini")
# What ``choose`` finds; the tests check it.
VALIDATION_TRACKS = (
    "AWS_track",
    "Mexico_track",
    "AmericasGeneratedInclStart",
    "reInvent2019_track",
    "caecer_gp",
    "Belille",
    "Spain_track",
    "Vegas_track",
)


def choose(training: Sequence[str], unseen: Sequence[str]) -> tuple[str, ...]:
    """Applies the rule above.

    Args:
        training: Names of the 47 training tracks.
        unseen: Names of the 12 unseen tracks.
    """
    everyone = (*training, *unseen)
    alone = [name for name in training if not has_sister(name, everyone)]
    ordered = sorted(alone, key=lambda name: (tight_bends(name), name))
    narrow = [name for name in ordered if is_narrow(name)]
    wide = [name for name in ordered if not is_narrow(name)]
    return (*middles(narrow, NARROW_TRACKS), *middles(wide, WIDE_TRACKS))


def has_sister(name: str, others: Sequence[str]) -> bool:
    """Says whether another track is a version of the same circuit.

    Args:
        name: The track, for example "morgan_pro".
        others: Tracks to compare with; the track itself may be one of them.
    """
    return sum(circuit(other) == circuit(name) for other in others) > 1


def circuit(name: str) -> str:
    """Removes the version from a track's name: "morgan_pro" becomes "morgan"."""
    base = base_circuit(name)
    for version in VERSIONS:
        base = base.removesuffix(version)
    return base


def middles(ordered: Sequence[str], parts: int) -> list[str]:
    """Cuts a list into equal parts and takes the middle of each.

    Args:
        ordered: Names, from easy to hard.
        parts: How many parts.
    """
    size = len(ordered) / parts
    return [ordered[int((part + 0.5) * size)] for part in range(parts)]


def tight_bends(name: str) -> int:
    """Counts the tight bends of one lap.

    Args:
        name: Name of the track.
    """
    lap_m = MultiTrack((name,), 1, "cpu").total_len.item()
    station = torch.arange(0, lap_m, STEP_M)
    track = MultiTrack((name,), len(station), "cpu")
    inside = in_tight_bend(track, station, torch.ones(len(station)), 0.0)
    return int((inside & ~inside.roll(1)).sum())
