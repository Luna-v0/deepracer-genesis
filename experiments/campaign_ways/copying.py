"""Copying: one network from pictures to commands copies a teacher that sees the exact road.

The student drives and the teacher says what it would have done; see ``own_teacher``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from experiments.camera_drivers import CameraDriverRun
from experiments.camera_drivers import CameraPolicy
from experiments.camera_drivers import Teacher
from experiments.camera_drivers import copy_settings
from experiments.campaign_ways import pictures
from experiments.campaign_ways.chain import COPYING
from experiments.campaign_ways.chain import PICTURES_AND_COMMANDS
from experiments.campaign_ways.chain import check_inputs
from experiments.campaign_ways.chain import check_stages
from experiments.campaign_ways.chain import description
from experiments.campaign_ways.chain import stage
from experiments.campaign_ways.new_process import in_new_process
from experiments.campaign_ways.prepared import existing
from experiments.campaign_ways.prepared import find_folder
from experiments.campaign_ways.prepared import teacher_file
from experiments.campaign_ways.scoring import Driver
from experiments.campaign_ways.scoring import record
from experiments.campaign_ways.scoring import score
from experiments.campaign_ways.stages import CopyTeacher
from experiments.campaign_ways.stages import DriverPolicy
from experiments.teacher_copying import BLIND
from experiments.three_ways.inputs import prepare

if TYPE_CHECKING:
    from deepracer_genesis.campaign.plan import Cell
    from pathlib import Path

    from deepracer_genesis.experiment import EvalRecord
    from deepracer_genesis.experiment import ExperimentSpec


def train(cells: Sequence[Cell]) -> list[EvalRecord]:
    """Train the cells together in one simulator, then score them together.

    Args:
        cells: Trainings with the same car, camera, stop rule, tracks and length. Their
            networks and their learning may differ. Three fit into 7 GB with 64 cars each.

    Returns:
        One record per cell, in the same order.
    """
    learn(cells)
    score([Driver(cell) for cell in cells])
    return [record(cell) for cell in cells]


def learn(cells: Sequence[Cell]) -> None:
    """Train the cells together without the scoring.

    Args:
        cells: See ``train``.
    """
    for cell in cells:
        check_stages(cell.pipeline, COPYING)
        own_teacher(cell)  # an error now costs less than one after the simulator is built
    in_new_process(train_together, tuple(cells))


def train_together(cells: Sequence[Cell]) -> None:
    """Train the cells in this program.

    Args:
        cells: See ``train``.
    """
    prepare()
    pictures.train(cells, run_of(cells))


def run_of(cells: Sequence[Cell]) -> CameraDriverRun:
    """Translate cells into the pilot's training that copies.

    Args:
        cells: See ``train``.

    Returns:
        The pilot's run, with the simulator of the chains and one policy per cell.
    """
    spec = shared_description(cells)
    policies = [
        CameraPolicy(
            f"driver_{place}", cell.seed, teacher_file=own_teacher(cell), settings=learning(cell)
        )
        for place, cell in enumerate(cells)
    ]
    least = min(stage(cell.pipeline, CopyTeacher).least_clean for cell in cells)
    teacher = Teacher(policies[0].teacher_file, arm=BLIND, least_clean=least)
    return replace(pictures.shared_run(cells, spec, policies), teacher=teacher)


def own_teacher(cell: Cell) -> Path:
    """Find the teacher of a cell; ``prepare.py`` trained it before the campaign.

    It knows only the cell's training tracks. The pilot's teachers knew all 47, also these.

    Args:
        cell: The training.

    Returns:
        Its saved network; the repeat with seed 1 copies the teacher with seed 1.
    """
    prepared = stage(cell.pipeline, CopyTeacher).prepared
    return existing(teacher_file(find_folder(prepared, cell.train_tracks), cell.seed))


def shared_description(cells: Sequence[Cell]) -> ExperimentSpec:
    """Check that the cells can share a simulator, and describe it.

    Args:
        cells: See ``train``.

    Returns:
        The description; its network is that of the first cell and only a placeholder.

    Raises:
        ValueError: If the cells differ in more than their network and learning.
    """
    lengths = {(cell.steps, cell.checks, cell.stop) for cell in cells}
    specs = [description(cell.pipeline, cell.train_tracks) for cell in cells]
    same = [replace(spec, policy=specs[0].policy) for spec in specs]
    if any(spec != specs[0] for spec in same) or len(lengths) > 1:
        raise ValueError("Cells that train together need the same world, tracks and length")
    return specs[0]


def learning(cell: Cell) -> dict:
    """Build rsl-rl's settings: the pilot's, with every value that the chain names.

    Args:
        cell: The training.

    Returns:
        What ``DistillationRunner`` takes.
    """
    chain = cell.pipeline
    copy = stage(chain, CopyTeacher)
    check_inputs(stage(chain, DriverPolicy), PICTURES_AND_COMMANDS, None)
    settings = copy_settings(description(chain, cell.train_tracks))
    settings["algorithm"].update(
        learning_rate=copy.lr,
        num_learning_epochs=copy.passes,
        gradient_length=copy.steps_per_learning_step,
    )
    settings["student"]["distribution_cfg"]["init_std"] = copy.spread
    layers = stage(copy.teacher, DriverPolicy).mlp
    settings["teacher"].update(
        hidden_dims=list(layers["hidden"]), activation=layers["activation"]
    )
    return settings
