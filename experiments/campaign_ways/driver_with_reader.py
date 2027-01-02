"""Decoupled, second part: a policy learns to drive from road values, then a reader gives them.

It learns from true values plus recorded errors; checks and scoring are driven from pictures.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

import torch

from deepracer_genesis.seeding import seed_everything
from experiments.camera_driver_tests import check
from experiments.camera_driver_tests import clean_share
from experiments.camera_drivers import camera_sim
from experiments.campaign import jobs
from experiments.campaign_ways.chain import LAYOUT
from experiments.campaign_ways.chain import POLICY
from experiments.campaign_ways.chain import ROAD_AND_COMMANDS
from experiments.campaign_ways.chain import ROAD_COMMANDS_AND_TRUTH
from experiments.campaign_ways.chain import check_inputs
from experiments.campaign_ways.chain import check_stages
from experiments.campaign_ways.chain import description
from experiments.campaign_ways.chain import stage
from experiments.campaign_ways.chain import without_camera
from experiments.campaign_ways.new_process import in_new_process
from experiments.campaign_ways.pictures import delete_networks
from experiments.campaign_ways.pictures import keep_best
from experiments.campaign_ways.pictures import steps_between_checks
from experiments.campaign_ways.pictures import stop_rule
from experiments.campaign_ways.prepared import errors_file
from experiments.campaign_ways.prepared import existing
from experiments.campaign_ways.prepared import find_folder
from experiments.campaign_ways.prepared import reader_file
from experiments.campaign_ways.road_policies import RoadPolicy
from experiments.campaign_ways.road_policies import train_group
from experiments.campaign_ways.scoring import Driver
from experiments.campaign_ways.scoring import record
from experiments.campaign_ways.scoring import score
from experiments.campaign_ways.stages import DriverPolicy
from experiments.campaign_ways.stages import ReadRoad
from experiments.campaign_ways.stages import RoadReader
from experiments.campaign_ways.stages import SlowerActor
from experiments.feature_match.errors import RecordedErrors
from experiments.feature_match.policy_inputs import INPUTS
from experiments.feature_match.policy_inputs import Inputs
from experiments.feature_match.policy_inputs import RoadSetFeatures
from experiments.feature_match.road_values import SETS
from experiments.three_ways.inputs import prepare
from experiments.three_ways.settings import CHECK_SEEDS
from experiments.three_ways.stopping import part_file
from experiments.waypoint_policy_features import FEATURE_ARMS

if TYPE_CHECKING:
    from deepracer_genesis.campaign.plan import Cell
    from pathlib import Path

    from deepracer_genesis.experiment import EvalRecord
    from deepracer_genesis.experiment import ExperimentSpec

REPLAYED = "road-values-with-replayed-errors"  # name of these inputs in the simulator
TRAINING_FOLDER = "training"


class StrongerErrors(RecordedErrors):
    """Replays recorded reading errors, each policy with its own factor.

    Attributes:
        strength: ``(cars, 1)`` factor on the errors of each car.
    """

    def __init__(
        self,
        cars: int,
        device: torch.device,
        *,
        file: Path,
        needed: Sequence[str],
        strengths: Sequence[float],
    ) -> None:
        """Load the errors.

        Args:
            cars: Number of cars; car n belongs to policy n % policies.
            device: Where to calculate.
            file: The recorded errors.
            needed: The values that the policies read.
            strengths: One factor per policy.
        """
        super().__init__(cars, device, file, needed)
        policy = torch.arange(cars, device=device) % len(strengths)
        self.strength = torch.tensor(strengths, device=device)[policy, None]

    def restart(self, cars: torch.Tensor, random: torch.Generator) -> None:
        """Draw new errors for cars that start a lap.

        Args:
            cars: Numbers of these cars.
            random: The simulator's source of random numbers.
        """
        super().restart(cars, random)
        self.now[cars] *= self.strength[cars]

    def advance(self, cars: torch.Tensor, random: torch.Generator) -> None:
        """Move the errors of some cars on by one decision.

        Args:
            cars: Numbers of these cars.
            random: The simulator's source of random numbers.
        """
        super().advance(cars, random)
        self.now[cars] *= self.strength[cars]


def train(cells: Sequence[Cell]) -> list[EvalRecord]:
    """Train the policies of the cells together, check them from pictures, and score them.

    Args:
        cells: Trainings that differ only in their learning, their error strength and seed.

    Returns:
        One record per cell, in the same order.
    """
    learn(cells)
    score([Driver(cell, own_reader(cell)) for cell in cells])
    return [record(cell) for cell in cells]


def learn(cells: Sequence[Cell]) -> None:
    """Train the policies together and check them from pictures, without the scoring.

    Args:
        cells: See ``train``.
    """
    for cell in cells:
        check_stages(cell.pipeline, POLICY)
        check_inputs(
            stage(cell.pipeline, DriverPolicy), ROAD_AND_COMMANDS, ROAD_COMMANDS_AND_TRUTH
        )
        own_reader(cell)
        own_errors(cell)
    in_new_process(train_together, tuple(cells))
    in_new_process(check_from_pictures, tuple(cells))


def own_reader(cell: Cell) -> Path:
    """Find the reader that learned only on the training tracks of a cell.

    Args:
        cell: The training.

    Returns:
        Its saved network; the repeat with seed 1 drives with the reader with seed 1.
    """
    prepared = stage(cell.pipeline, ReadRoad).prepared
    return existing(reader_file(find_folder(prepared, cell.train_tracks), cell.seed))


def own_errors(cell: Cell) -> Path:
    """Find the reading errors that were recorded on the training tracks of a cell.

    Args:
        cell: The training.

    Returns:
        The recorded errors.
    """
    prepared = stage(cell.pipeline, ReadRoad).prepared
    return existing(errors_file(find_folder(prepared, cell.train_tracks)))


def train_together(cells: Sequence[Cell]) -> None:
    """Train the policies in this program, without pictures.

    Args:
        cells: See ``train``.
    """
    prepare()
    replay_errors(cells)
    train_group(
        [road_policy(cell) for cell in cells],
        shared_description(cells),
        cells[0].steps,
        cells[0].checks,
    )


def replay_errors(cells: Sequence[Cell]) -> None:
    """Make the inputs of the policies known to this program.

    Args:
        cells: See ``train``; they share one file of errors.
    """
    roads = [stage(cell.pipeline, ReadRoad) for cell in cells]
    names = SETS[stage(roads[0].reader, RoadReader).values]
    errors = partial(
        StrongerErrors,
        file=own_errors(cells[0]),
        needed=names,
        strengths=[road.error_strength for road in roads],
    )
    INPUTS[REPLAYED] = Inputs(names, errors)
    FEATURE_ARMS[REPLAYED] = RoadSetFeatures
    jobs.ARMS = tuple(dict.fromkeys((*jobs.ARMS, REPLAYED)))


def road_policy(cell: Cell) -> RoadPolicy:
    """Describe the policy of a cell.

    Args:
        cell: The training.

    Returns:
        Its place in the group.
    """
    share = stage(cell.pipeline, SlowerActor).share
    return RoadPolicy(cell.pipeline, cell.seed, cell.root / TRAINING_FOLDER, share)


def shared_description(cells: Sequence[Cell]) -> ExperimentSpec:
    """Check that the cells can share a simulator, and describe it without pictures.

    Args:
        cells: See ``train``.

    Returns:
        The description; its learning is that of the first cell and only a placeholder.

    Raises:
        ValueError: If the cells differ in more than their learning.
    """
    specs = [description(cell.pipeline, cell.train_tracks) for cell in cells]
    same = {(cell.steps, cell.checks, cell.stop) for cell in cells}
    if len(same) > 1 or any(
        replace(spec, algorithm=specs[0].algorithm) != specs[0] for spec in specs
    ):
        raise ValueError("Cells that train together need the same world, tracks and length")
    world = without_camera(specs[0])
    params = {"arm": LAYOUT, "inputs": REPLAYED}
    return replace(
        world, env=replace(world.env, feature_set=RoadSetFeatures, feature_params=params)
    )


@torch.inference_mode()
def check_from_pictures(cells: Sequence[Cell]) -> None:
    """Drive the checks of the other two ways with the saved policies and their readers.

    A policy is checked part after part until its stop rule ends it, so the choice is the same
    as if the training had stopped there.

    Args:
        cells: Trained cells.
    """
    prepare()
    spec = description(cells[0].pipeline, cells[0].train_tracks)
    seed_everything(spec.seed)
    sim = camera_sim(spec)
    seen = sim.get_observations()[:1]
    check_every = steps_between_checks(cells[0], spec.env.num_envs)
    size = int(sim.track.variant_idx.bincount().min())  # every driver needs a car per track
    for first in range(0, len(cells), size):
        some = cells[first : first + size]
        drivers = [Driver(cell, own_reader(cell)) for cell in some]
        shares: list[list[float]] = [[] for _ in some]
        rule = stop_rule(some[0])
        for part in range(1, some[0].checks + 1):
            files = [cell.root / TRAINING_FOLDER / part_file(part) for cell in some]
            networks = [own.load(file, seen) for own, file in zip(drivers, files, strict=True)]
            for own, laps in zip(
                shares, check(sim, networks, spec.env.max_speed, CHECK_SEEDS), strict=True
            ):
                own.append(clean_share(laps))
            print(f"part {part}: {[round(own[-1], 2) for own in shares]}", flush=True)
            if all(rule.stops_after(own) is not None for own in shares):
                break
        for cell, own in zip(some, shares, strict=True):
            keep_best(cell, own, check_every, cell.root / TRAINING_FOLDER)
            delete_networks(cell.root / TRAINING_FOLDER)

