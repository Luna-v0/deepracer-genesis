"""The policies of the study: the saved ones and the new trainings."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from experiments.input_errors.settings import LIMIT
from experiments.input_errors.settings import SEEDS
from experiments.input_errors.settings import VALUES
from experiments.input_errors.smoothness import Smoothness
from experiments.named_sets.runs import Cell
from experiments.named_sets.settings import LEAST_SPREAD
from experiments.named_sets.settings import LONG_UPDATES
from experiments.named_sets.training import train_or_report_memory
from experiments.reward_test.training import trained
from experiments.shared_training import train_safely

if TYPE_CHECKING:
    from experiments.named_sets.runs import NamedRun
    from experiments.named_sets.settings import RandomSet

DEVICES = {"gpu": "cuda", "cpu": "cpu"}  # the simulator's name -> PyTorch's


def trainings(
    random_set: RandomSet, kind: str, out: Path, smoothness: float = 0.0
) -> list[NamedRun]:
    """Lists the trainings on one kind of cars with one kind of errors, one per seed.

    Args:
        random_set: Which cars.
        kind: Errors of the road values: "gauss-1", ``RECORDED``, ...
        out: Folder that receives one folder per training.
        smoothness: Weight of the smoothness term; 0 is without it.
    """
    cell = Cell(random_set, VALUES, kind, LIMIT, updates=LONG_UPDATES, least_spread=LEAST_SPREAD)
    return [replace(run, smoothness=smoothness) for run in cell.runs(SEEDS, out)]


# It lives here so that a new process imports this module, and with it the inputs.
def train_group(runs: Sequence[NamedRun]) -> bool:
    """Trains runs that differ only in their seed; says whether the memory was enough."""
    smooth = None
    if runs[0].smoothness > 0:
        smooth = Smoothness([run.smoothness for run in runs], DEVICES[runs[0].backend])
    return train_or_report_memory(runs, smooth)


def train(runs: Sequence[NamedRun]) -> None:
    """Trains one group of policies, unless it is finished."""
    if not trained(runs):
        train_safely(runs, train_group)
