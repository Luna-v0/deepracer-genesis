"""Writes the errors for ``placed`` and trains one group of policies for each group of tracks."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import torch

from experiments.feature_match.road_values import NAMES
from experiments.input_errors.gross import COLUMNS
from experiments.input_errors.gross import drive_numbers
from experiments.input_errors.gross import spread_of_size_2
from experiments.input_errors.gross import widened
from experiments.input_errors.ladder import EXACT
from experiments.input_errors.ladder import FULL_PICTURES
from experiments.input_errors.ladder import Rung
from experiments.input_errors.ladder import climb
from experiments.input_errors.placed import mistake_file
from experiments.input_errors.placed import mistake_kind
from experiments.input_errors.placed import turn_range
from experiments.input_errors.settings import CHAIN_ERRORS
from experiments.input_errors.settings import EVERY_DECISION
from experiments.input_errors.settings import GROSS_MARGIN
from experiments.input_errors.settings import GROSS_SPREADS
from experiments.input_errors.settings import GROUPS
from experiments.input_errors.settings import MISTAKES
from experiments.input_errors.settings import SEEDS
from experiments.input_errors.settings import WHOLE_LAP
from experiments.input_errors.trainings import trainings
from experiments.named_sets.settings import DYNAMICS
from experiments.named_sets.training import in_new_process
from experiments.named_sets.training import train_or_report_memory
from experiments.reward_test.training import trained
from experiments.shared_training import train_safely
from experiments.speed_step.settings import TRAINING_TRACKS
from experiments.speed_step.settings import fold_of

if TYPE_CHECKING:
    from experiments.named_sets.runs import NamedRun

POLICIES, LAPS, CONTROLS = MISTAKES / "policies", MISTAKES / "laps", MISTAKES / "controls"
CONTROL = "gauss-2"
RUNGS = (FULL_PICTURES, EXACT, Rung(2.0, EVERY_DECISION), Rung(2.0, WHOLE_LAP))


def recordings(groups: Sequence[int]) -> dict[str, np.ndarray]:
    """Reads what the 45,000-step networks misread on the tracks of some groups.

    Args:
        groups: Numbers of the groups; the network of a group never saw its tracks.

    Returns:
        For every moment: "errors", "ends" of the drives, "ranges" of the road's turn, "gross"
        zones, and "starts", where a car may go on: good moments and first ones of a zone.
    """
    errors, truth, ends = [], [], []
    for track in (one for one in TRAINING_TRACKS if fold_of(one) in groups):
        with np.load(CHAIN_ERRORS / f"{track}_shape.npz") as saved:
            if tuple(saved["names"]) != NAMES:
                raise ValueError(f"{track} holds other values")
            errors.append(saved["errors"])
            truth.append(saved["truth"])
            ends.append(saved["ends"])
    joined, last = np.concatenate(errors), np.concatenate(ends)
    drives = drive_numbers(last)
    beyond = np.abs(joined[:, COLUMNS]) > GROSS_SPREADS * spread_of_size_2()
    gross = widened(beyond.any(axis=1), drives, GROSS_MARGIN)
    ranges = turn_range(torch.tensor(np.concatenate(truth))).numpy()
    goes_on = np.concatenate(([False], gross[:-1] & (drives[1:] == drives[:-1])))
    return {
        "errors": joined,
        "ends": last,
        "ranges": ranges,
        "gross": gross,
        "starts": ~(gross & goes_on),
    }


def write_errors() -> None:
    """Writes one file for each group of tracks, without everything from this group."""
    for group in GROUPS:
        file = mistake_file(group)
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(file, **recordings([one for one in GROUPS if one != group]))


# It lives here so that a new process imports this module, and with it the inputs.
def train_group(runs: Sequence[NamedRun]) -> bool:
    """Trains runs that differ only in their seed; says whether the memory was enough."""
    return train_or_report_memory(runs)


def train_and_drive(group: int, seeds: Sequence[int] = SEEDS) -> None:
    """Trains the policies for one group of tracks and drives them beside the control.

    The laps are with replayed and Gaussian errors and with exact values, on all training tracks.

    Args:
        group: The group whose tracks and network gave no errors.
        seeds: Seeds of the trainings.
    """
    kind = mistake_kind(group)
    runs = trainings(DYNAMICS, kind, POLICIES)[: len(seeds)]
    if not trained(runs):
        train_safely(runs, train_group)
    models = {f"{kind}_s{run.seed_index}": run.out / run.name / "model.pt" for run in runs}
    models |= {f"{CONTROL}_s{seed}": CONTROLS / f"{CONTROL}_s{seed}.pt" for seed in seeds}
    for rung in RUNGS:  # one at a time: two would be 15,792 cars, too many for a small card
        in_new_process(partial(climb, runs[0], models, "training", LAPS / kind / rung.name, (rung,)))
