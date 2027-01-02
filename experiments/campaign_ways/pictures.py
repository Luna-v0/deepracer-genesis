"""What end-to-end and copying share: one network that learns in the simulator with pictures."""

from __future__ import annotations

from collections.abc import Sequence
from json import dumps
from json import loads
from pathlib import Path
from shutil import copyfile
from typing import TYPE_CHECKING

from deepracer_genesis.experiment import CameraEnvironment
from experiments.camera_driver_tests import clean_share
from experiments.camera_driver_training import CHECKS_FILE as TRAINING_CHECKS
from experiments.camera_driver_training import Training
from experiments.camera_drivers import STEPS_PER_ROUND
from experiments.camera_drivers import CameraDriverRun
from experiments.campaign_ways.chain import stage
from experiments.campaign_ways.stages import DriverPolicy
from experiments.three_ways.inputs import prepare
from experiments.three_ways.settings import CHECK_SEEDS
from experiments.three_ways.stopping import StopRule
from experiments.three_ways.stopping import part_file
from experiments.three_ways.stopping import reported

if TYPE_CHECKING:
    from deepracer_genesis.campaign.plan import Cell
    from deepracer_genesis.experiment import ExperimentSpec
    from experiments.camera_drivers import CameraPolicy

DRIVER_FILE = "driver.pt"  # the network with the best check; it is scored
LAST_FILE = "driver_last.pt"  # the network at the end of the training
CHECKS_FILE = "checks.json"  # share of clean laps of every check on the training tracks
TRAINING_FOLDER = "training"  # what the pilot's training writes


class SmallTraining(Training):
    """The pilot's training, but with two networks per policy on the disk instead of all."""

    def save(self) -> None:
        """Save for a restart, then delete the networks that the stop rule no longer needs."""
        super().save()
        for policy in self.run.policies:
            own = reported(self.progress.shares(policy.name), self.run.stop)
            delete_networks(
                self.folder(policy.name), keep=(part_file(own.best), part_file(own.last))
            )


def delete_networks(folder: Path, keep: Sequence[str] = ()) -> None:
    """Delete saved networks of a training; its small text files stay.

    Args:
        folder: Where they are, also in folders inside it.
        keep: Names of the files that stay.
    """
    for file in folder.rglob("*.pt"):
        if file.name not in keep:
            file.unlink()


def shared_run(
    cells: Sequence[Cell], spec: ExperimentSpec, policies: Sequence[CameraPolicy]
) -> CameraDriverRun:
    """Describe the pilot's training of some cells in one simulator.

    Args:
        cells: What trains together.
        spec: Car, camera, reward, start and tracks; the same for all cells.
        policies: One per cell, with rsl-rl's settings from its chain.

    Returns:
        The run; ``end_to_end.py`` and ``copying.py`` add what only they have.
    """
    chain = cells[0].pipeline
    world = stage(chain, CameraEnvironment)
    return CameraDriverRun(
        policies=tuple(policies),
        out=cells[0].root / f"{TRAINING_FOLDER}_{len(cells)}",  # after a crash one trains alone
        critic_sees_pictures=False,
        cnn_activation=stage(chain, DriverPolicy).cnn["activation"],
        standard_reward=True,
        speed=world.max_speed,
        cars=world.num_envs,
        steps=cells[0].steps,
        check_every=steps_between_checks(cells[0], world.num_envs),
        tests=(),
        backend=world.backend,
        tracks=cells[0].train_tracks,
        check_seeds=CHECK_SEEDS,
        stop=stop_rule(cells[0]),
        spec=spec,
    )


def steps_between_checks(cell: Cell, cars: int) -> int:
    """Spread the checks of a cell over its training, in whole rounds.

    Args:
        cell: The training.
        cars: Cars of its policy.

    Returns:
        Driving steps from one check to the next.
    """
    round_steps = STEPS_PER_ROUND * cars
    return max(1, cell.steps // cell.checks // round_steps) * round_steps


def stop_rule(cell: Cell) -> StopRule:
    """Read when a training counts as ended.

    Args:
        cell: The training; without a stop it always has all its checks.

    Returns:
        The pilot's rule with the campaign's numbers.
    """
    if cell.stop is None:
        return StopRule(cell.checks, cell.checks, 0.0)
    return StopRule(cell.stop.least_checks, cell.stop.patience, cell.stop.least_gain)


def train(cells: Sequence[Cell], run: CameraDriverRun) -> None:
    """Train the cells and give each one its best network, its last one and its checks.

    Args:
        cells: What trains together, in the order of the run's policies.
        run: From ``shared_run``.
    """
    prepare()
    training = SmallTraining(run)
    training.finish()
    for cell, policy in zip(cells, run.policies, strict=True):
        folder = run.out / policy.name
        shares = [
            clean_share(check["laps"][policy.name])
            for check in loads((run.out / TRAINING_CHECKS).read_text())
        ]
        keep_best(cell, shares, run.check_every, folder)
    delete_networks(run.out)  # every cell has its own two now


def keep_best(cell: Cell, shares: Sequence[float], check_every: int, folder: Path) -> None:
    """Copy the networks of the best and of the last check before the stop; list all checks.

    Policies that train together do not end together. What one did after its own end does not
    count.

    Args:
        cell: Whose training it was.
        shares: Clean laps of every check, from 0 to 1.
        check_every: Driving steps from one check to the next.
        folder: Holds at least these two networks.
    """
    own = reported(shares, stop_rule(cell))
    cell.root.mkdir(parents=True, exist_ok=True)
    copyfile(folder / part_file(own.last), cell.root / LAST_FILE)
    report = {
        "clean": list(shares),
        "best": own.best,
        "last": own.last,
        "stopped": own.stopped,
        "steps": own.last * check_every,
    }
    (cell.root / CHECKS_FILE).write_text(dumps(report))
    # At the end, because finals.py takes this file as the sign of a finished training.
    copyfile(folder / part_file(own.best), cell.root / DRIVER_FILE)
