"""Trains the oracle in changed ways, and keeps a diary of what happens during the training.

The changes: a floor under the action spread, more cars per policy, and a shorter look ahead.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from dataclasses import replace
from functools import partial
from json import dumps
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from experiments import shared_training
from experiments.camera_motion_features import OracleFeatures
from experiments.campaign import jobs
from experiments.mindr_train import describe
from experiments.shared_tests import test_together
from experiments.shared_training import folder_of
from experiments.shared_training import train_or_report_memory
from experiments.shared_training import train_safely
from experiments.stacked_ppo import StackedPpo
from experiments.waypoint_policy_features import FEATURE_ARMS

if TYPE_CHECKING:
    from rsl_rl.algorithms import PPO
    from tensordict import TensorDict

    from deepracer_genesis.experiment.spec import ExperimentSpec
    from experiments.mindr_train import MindrRun

LONG_ROAD, SHORT_ROAD = "oracle", "oracle-2m"  # names of the inputs
USUAL_CARS = 256
DIARY = ("steering_spread", "throttle_spread", "crashes", "learning_rate")  # one row per update
DIARY_FILE = "diary.json"


class ShortRoadOracleFeatures(OracleFeatures):
    """What the oracle sees, without the road beyond 2 m and without the road's width."""

    ahead_m = tuple(distance for distance in OracleFeatures.ahead_m if distance <= 2.0)
    extra = OracleFeatures.extra[:-1]

    def compute(self) -> torch.Tensor:
        return super().compute()[:, :-1]


@dataclass(frozen=True)
class Way:
    """One way to train the oracle.

    Attributes:
        name: Name of its folder and in the tables.
        inputs: ``LONG_ROAD`` or ``SHORT_ROAD``.
        least_spread: The spread of both actions cannot fall below this; None is no floor. The
            commands go from -1 to 1.
        cars: Training cars per policy.
    """

    name: str
    inputs: str = LONG_ROAD
    least_spread: float | None = None
    cars: int = USUAL_CARS


class WatchedPpo(StackedPpo):
    """PPO that can keep the action spread up and writes a diary.

    Attributes:
        least_spread: See ``Way``.
        folders: One per policy; each receives ``DIARY_FILE`` at the end.
        crashes: ``(policies,)`` cars that left the road or stood still, since the last update.
        diary: ``(policies, updates, len(DIARY))``.
    """

    def __init__(
        self, algorithms: Sequence[PPO], *, least_spread: float | None, folders: Sequence[Path]
    ) -> None:
        super().__init__(algorithms)
        self.least_spread = least_spread
        self.folders = folders
        self.crashes = torch.zeros(self.policies, device=self.rates.device)
        self.diary = torch.zeros((self.policies, 0, len(DIARY)), device=self.rates.device)

    def remember(
        self, seen: TensorDict, reward: torch.Tensor, done: torch.Tensor, time_outs: torch.Tensor
    ) -> None:
        super().remember(seen, reward, done, time_outs)
        crashed = done.bool() & ~time_outs.bool()
        self.crashes += self.by_policy(crashed).sum(dim=1)

    def learn(self, seen: TensorDict) -> None:
        super().learn(seen)
        spread = self.std().detach()[:, 0]
        line = torch.cat((spread, self.crashes[:, None], self.rates), dim=1)
        self.diary = torch.cat((self.diary, line[:, None]), dim=1)
        self.crashes = torch.zeros_like(self.crashes)

    def _improve(self, *data: torch.Tensor) -> None:
        super()._improve(*data)
        if self.least_spread is not None:
            # Moves the weight itself: a limit only where it is read would stop its gradient.
            with torch.no_grad():
                spread = self.actor.named_weights()["distribution.std_param"]
                spread.clamp_(min=self.least_spread)

    def state(self, policy: int) -> dict:
        return {**super().state(policy), "diary": self.diary[policy].clone()}

    def restore(self, states: Sequence[dict]) -> None:
        super().restore(states)
        self.diary = torch.stack([state["diary"] for state in states])

    def copy_back(self) -> None:
        super().copy_back()
        for folder, rows in zip(self.folders, self.diary.tolist(), strict=True):
            columns = dict(zip(DIARY, zip(*rows, strict=True), strict=True))
            (folder / DIARY_FILE).write_text(dumps(columns))


def describe_with(
    cars: int,
) -> Callable[[MindrRun, str], tuple[ExperimentSpec, ExperimentSpec]]:
    """Makes a ``describe`` whose training has another number of cars per policy.

    Args:
        cars: Training cars per policy.
    """

    def described(run: MindrRun, plant: str) -> tuple[ExperimentSpec, ExperimentSpec]:
        training, test = describe(run, plant)
        return replace(training, env=replace(training.env, num_envs=cars)), test

    return described


def add_inputs() -> None:
    """Makes ``SHORT_ROAD`` a valid input set in this process."""
    FEATURE_ARMS[SHORT_ROAD] = ShortRoadOracleFeatures
    if SHORT_ROAD not in jobs.ARMS:
        jobs.ARMS = (*jobs.ARMS, SHORT_ROAD)


def train_group(way: Way, runs: Sequence[MindrRun]) -> bool:
    """Trains runs together in this process; False when the memory was not enough.

    Args:
        way: How they are trained.
        runs: Runs that can share a simulator.
    """
    add_inputs()
    shared_training.describe = describe_with(way.cars)
    shared_training.StackedPpo = partial(
        WatchedPpo, least_spread=way.least_spread, folders=[folder_of(run) for run in runs]
    )
    return train_or_report_memory(runs)


def test_group(runs: Sequence[MindrRun]) -> None:
    """Drives all tests of trained runs in this process and writes their ``result.json``."""
    add_inputs()
    test_together(runs)


def is_trained(runs: Sequence[MindrRun]) -> bool:
    """Says whether every run has its model and its diary."""
    names = ("model.pt", DIARY_FILE)
    return all((run.out / run.name / name).exists() for run in runs for name in names)


def train_then_test(way: Way, runs: Sequence[MindrRun]) -> None:
    """Trains the runs together, unless they are trained, and then drives their tests.

    Args:
        way: How they are trained.
        runs: Runs that can share a simulator.
    """
    if not is_trained(runs):
        train_safely(runs, partial(train_group, way))
    with ProcessPoolExecutor(1, get_context("spawn")) as pool:
        pool.submit(test_group, runs).result()
