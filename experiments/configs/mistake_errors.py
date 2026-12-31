"""Policies with gross mistakes, step 1, on the PC: writes the errors and checks their places.

A made-up drive follows the road of the left-out group's recorded laps. The replay must give
about as many gross moments in every range of the road's turn as the recordings that it uses.
"""

from __future__ import annotations

import numpy as np
import torch

from experiments.input_errors.mistakes import recordings
from experiments.input_errors.mistakes import write_errors
from experiments.input_errors.placed import RANGES
from experiments.input_errors.placed import STRAIGHT
from experiments.input_errors.placed import PlacedErrors
from experiments.input_errors.placed import mistake_file
from experiments.input_errors.settings import GROUPS

COPIES = 200  # cars that follow the road one after the other, each from another place


def replayed(group: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Lets cars meet the road of the left-out group.

    Args:
        group: The left-out group.

    Returns:
        The road's range and whether the errors are in a gross zone, for every car and moment;
        and how often a car went to another moment, per decision.
    """
    road = torch.tensor(recordings([group])["ranges"])
    random = torch.Generator().manual_seed(group)
    errors = PlacedErrors(COPIES, torch.device("cpu"), file=mistake_file(group))
    cars, starts = torch.arange(COPIES), torch.arange(COPIES) * (len(road) // COPIES)
    met, gross, jumps = [], [], 0
    for step in range(len(road) // COPIES):
        if step:
            errors.advance(cars, random)
        before = errors.place.clone()
        met.append(road[starts + step])
        errors.follow(met[-1], random)
        jumps += (errors.place != before).sum().item()
        gross.append(errors.gross[errors.place])
    return torch.cat(met).numpy(), torch.cat(gross).numpy(), jumps / (len(met) * COPIES)


def main() -> None:
    """Writes the files and prints one table for each group."""
    write_errors()
    for group in GROUPS:
        source = recordings([one for one in GROUPS if one != group])
        met, gross, jumps = replayed(group)
        print(f"without group {group}: {len(source['ends'])} moments, "
              f"{source['ends'].sum()} drives; a car jumps every {1 / jumps:.1f} decisions; "
              f"moments per range {np.bincount(source['ranges'], minlength=RANGES).tolist()}")
        print(f"  all: in a gross zone, recorded {100 * source['gross'].mean():.1f} %, replayed "
              f"{100 * gross.mean():.1f} %")
        for size in range(STRAIGHT + 1):
            there = np.abs(source["ranges"] - STRAIGHT) == size
            here = np.abs(met - STRAIGHT) == size
            print(f"  turn range {size}: in a gross zone, recorded "
                  f"{100 * source['gross'][there].mean():.1f} %, replayed "
                  f"{100 * gross[here].mean():.1f} %")


if __name__ == "__main__":
    main()
