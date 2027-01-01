"""Two new kinds of policy inputs; importing this module makes them valid.

"shape-recorded-mount" and "shape+speed-recorded-mount" replay the errors of the networks that
learned just this set, with the right camera. ``EVERYTHING`` serves the drives from pictures.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from experiments.camera_chain import CHAIN_FEATURES
from experiments.camera_motion_features import MOTION_ARMS
from experiments.feature_match.errors import NoErrors
from experiments.feature_match.errors import RecordedErrors
from experiments.feature_match.policy_inputs import INPUTS
from experiments.feature_match.policy_inputs import Inputs
from experiments.feature_match.policy_inputs import RoadSetFeatures
from experiments.feature_match.road_values import NAMES
from experiments.feature_match.road_values import SETS
from experiments.named_sets.runs import Cell
from experiments.named_sets.settings import LEAST_SPREAD
from experiments.named_sets.settings import LONG_UPDATES
from experiments.speed_step.readers import ManyReaders
from experiments.speed_step.settings import ERRORS
from experiments.speed_step.settings import LIMIT
from experiments.speed_step.settings import POLICIES
from experiments.speed_step.settings import TEST_C
from experiments.speed_step.settings import VALUES

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from experiments.named_sets.runs import NamedRun
    from experiments.named_sets.settings import RandomSet

EVERYTHING = "everything-exact"  # all twelve values, then the last four commands
NEW_ERRORS = "recorded-mount"
OLD_ERRORS = "recorded"  # what the policies of test C replayed: networks with the low camera

INPUTS[EVERYTHING] = Inputs(NAMES, NoErrors)
CHAIN_FEATURES[EVERYTHING] = ManyReaders
MOTION_ARMS[EVERYTHING] = RoadSetFeatures
for _values in VALUES:
    INPUTS[f"{_values}-{NEW_ERRORS}"] = Inputs(
        SETS[_values],
        partial(RecordedErrors, file=ERRORS / f"{_values}.npz", needed=SETS[_values]),
    )
    MOTION_ARMS[f"{_values}-{NEW_ERRORS}"] = RoadSetFeatures


def policy_runs(
    random_set: RandomSet, values: str, seeds: Sequence[int], *, of_test_c: bool = False
) -> list[NamedRun]:
    """Lists trainings with the recipe of all new policies: only the replayed errors are new.

    Args:
        random_set: Which cars.
        values: One of ``VALUES``.
        seeds: Numbers of the training seeds.
        of_test_c: Gives the finished policies of test C instead.
    """
    errors, folder = (OLD_ERRORS, TEST_C) if of_test_c else (NEW_ERRORS, POLICIES)
    cell = Cell(
        random_set, values, errors, LIMIT, updates=LONG_UPDATES, least_spread=LEAST_SPREAD
    )
    return cell.runs(seeds, folder)


def policy_file(run: NamedRun) -> Path:
    """Names the file of a trained policy."""
    return run.out / run.name / "model.pt"
