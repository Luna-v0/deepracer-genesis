"""Recorded errors that come where the road bends as it did in the recording."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.feature_match.road_values import NAMES
from experiments.input_errors.placed import RANGES
from experiments.input_errors.placed import PlacedErrors
from experiments.input_errors.placed import turn_range

CPU = torch.device("cpu")


def road(turn: float, heading: float = 0.0) -> torch.Tensor:
    """Makes the road values of a car whose road turns by this many degrees over 2 m."""
    values = torch.zeros(1, len(NAMES))
    direction = np.radians(turn) - heading
    values[0, NAMES.index("heading")] = heading
    values[0, NAMES.index("forward_1.5m")] = 1.3
    values[0, NAMES.index("forward_2.0m")] = 1.3 + 0.5 * np.cos(direction)
    values[0, NAMES.index("left_2.0m")] = 0.5 * np.sin(direction)
    return values


@pytest.mark.parametrize(
    ("turn", "number"), [(5, 4), (-5, 4), (20, 5), (-20, 3), (45, 6), (75, 7), (-120, 0)]
)
def test_the_range_of_a_bend(turn: float, number: int) -> None:
    assert turn_range(road(turn)).item() == number
    assert turn_range(road(turn, heading=0.3)).item() == number


@pytest.fixture(name="file")
def recorded(tmp_path: Path) -> Path:
    """Each range has 10 moments; moments 42 to 45 are a gross run that begins in range 4."""
    count = 10 * RANGES
    gross = np.zeros(count, dtype=bool)
    gross[42:46] = True
    starts = ~gross
    starts[42] = True
    errors = np.repeat(np.arange(count, dtype=np.float32)[:, None], len(NAMES), axis=1)
    file = tmp_path / "errors.npz"
    np.savez(file, errors=errors, ends=np.arange(count) == count - 1, gross=gross, starts=starts,
             ranges=np.repeat(np.arange(RANGES), 10))
    return file


def test_errors_come_from_the_same_range_and_go_on_in_order(file: Path) -> None:
    random = torch.Generator().manual_seed(1)
    errors = PlacedErrors(500, CPU, file=file)
    ranges = torch.arange(500) % RANGES
    errors.follow(ranges, random)
    first = errors.now[:, 0].clone()
    assert torch.equal((first // 10).long(), ranges)
    assert not set(first.tolist()) & {43.0, 44.0, 45.0}
    errors.advance(torch.arange(500), random)
    errors.follow(ranges, random)
    stays = first % 10 < 9
    assert torch.equal(errors.now[stays, 0], first[stays] + 1)
    assert torch.equal((errors.now[:, 0] // 10).long(), ranges)


def test_a_gross_run_is_played_to_its_end(file: Path) -> None:
    random = torch.Generator().manual_seed(1)
    errors = PlacedErrors(1, CPU, file=file)
    errors.place[:], errors.lost[:] = 42, False
    elsewhere, seen = torch.tensor([8]), []
    for _ in range(5):
        errors.follow(elsewhere, random)
        seen.append(errors.now[0, 0].item())
        errors.advance(torch.tensor([0]), random)
    assert seen[:4] == [42, 43, 44, 45]
    assert seen[4] >= 80
