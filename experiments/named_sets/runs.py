"""Trainings that carry the names of their random set, reward, speed limit, values and errors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from experiments.feature_match.policy_inputs import INPUTS
from experiments.mindr_train import MODE_ITERATIONS
from experiments.mindr_train import PLANTS
from experiments.mindr_train import describe
from experiments.named_sets.settings import PULL
from experiments.named_sets.settings import PULL_MODELS
from experiments.named_sets.settings import RANDOM_SETS
from experiments.named_sets.settings import REWARD
from experiments.named_sets.settings import WHOLE_CURVE
from experiments.named_sets.settings import RandomSet
from experiments.reward_test.arms import ARMS
from experiments.reward_test.arms import Arm
from experiments.reward_test.arms import RewardRun
from experiments.reward_test_2.rewards import FIXED_PRICE
from experiments.reward_test_2.rewards import laps_reward
from experiments.reward_test_2.training import ADAPTIVE
from experiments.reward_test_2.training import LAPS

if TYPE_CHECKING:
    from deepracer_genesis.experiment.spec import ExperimentSpec

REWARDS = {
    **ARMS,
    LAPS: Arm("laps, fixed price of a halt", laps_reward, -FIXED_PRICE),
    ADAPTIVE: Arm("laps, price follows the halts", laps_reward, 0.0),  # the training charges it
}
TRUE_CRITIC, NORMAL_CRITIC = "true-critic", "normal-critic"
ENTROPY = 0.001  # the feature study's PPO settings
INIT_STD = 0.2  # starting spread of the actions
USUAL_UPDATES = MODE_ITERATIONS["full"]
TESTS = ("held_fresh", "train_fresh")  # 12 unseen tracks x 64 cars, 47 training tracks x 16


def car_name(random_set: RandomSet, pull: str = PULL) -> str:
    """Names the cars of a set; a pull model other than the old one is part of the name.

    Args:
        random_set: The set.
        pull: One of ``PULL_MODELS``.
    """
    if pull == WHOLE_CURVE or not random_set.car.has_random_pull:
        return random_set.name
    return f"{random_set.name}+{pull}"


# Makes the names valid cars for the simulator, also in a new process that imports this module.
PLANTS |= {
    car_name(random_set, pull): random_set.car.simulator_settings(pull)
    for random_set in RANDOM_SETS
    for pull in PULL_MODELS
}


@dataclass(frozen=True)
class NamedRun(RewardRun):
    """One training; ``plant`` is a name from ``car_name``, ``arm`` is "<values>-<errors>".

    Attributes:
        least_spread: The spread of both actions cannot fall below this; None is no floor. The
            commands go from -1 to 1.
        smoothness: Weight of the loss term that punishes different commands for slightly
            different inputs; 0 is without it.
    """

    least_spread: float | None = None
    smoothness: float = 0.0

    @property
    def name(self) -> str:
        """Name of the run's folder, "DYNAMICS_reward-T_limit-2.0_shape-exact_true-critic_s0"."""
        return f"{group_name(self)}_s{self.seed_index}"


def group_name(run: NamedRun) -> str:
    """Names what all seeds of a run have in common: car, reward, limit, inputs and critic."""
    critic = TRUE_CRITIC if run.true_critic else NORMAL_CRITIC
    length = "" if run.iterations == USUAL_UPDATES else f"_{run.iterations}-updates"
    floor = "" if run.least_spread is None else f"_floor-{run.least_spread}"
    smooth = "" if run.smoothness == 0 else f"_smooth-{run.smoothness}"
    return f"{run.plant}_reward-{run.reward}_limit-{run.speed}_{run.arm}_{critic}{length}{floor}{smooth}"


@dataclass(frozen=True)
class Cell:
    """What the seeds of one group share.

    Attributes:
        random_set: Which cars are drawn.
        values: What the policy reads, a key of ``road_values.SETS``.
        errors: Errors of these values, in training and test: a key of ``policy_inputs.ERRORS``.
        limit: Speed limit in m/s.
        true_critic: Whether the critic sees the true car and road.
        reward: Key of ``REWARDS``.
        updates: Length of the training; 256 cars drive 24 steps for each update.
        least_spread: See ``NamedRun``.
    """

    random_set: RandomSet
    values: str
    errors: str
    limit: float
    true_critic: bool = True
    reward: str = REWARD
    updates: int = USUAL_UPDATES
    least_spread: float | None = None

    def __post_init__(self) -> None:
        if self.reward not in REWARDS:
            raise ValueError(f"reward must be one of {sorted(REWARDS)}, got {self.reward!r}")
        if self.inputs not in INPUTS:
            raise ValueError(f"{self.inputs!r} is no input of a policy")

    @property
    def inputs(self) -> str:
        """Name of the policy's inputs, for example "shape-recorded"."""
        return f"{self.values}-{self.errors}"

    def runs(self, seeds: Sequence[int], out: Path) -> list[NamedRun]:
        """Lists the trainings, one per seed; they can share a simulator.

        Args:
            seeds: Numbers of the training seeds.
            out: Folder that receives one folder per run.
        """
        return [
            NamedRun(
                self.inputs,
                car_name(self.random_set),
                seed,
                out,
                speed=self.limit,
                entropy=ENTROPY,
                init_std=INIT_STD,
                tests=TESTS,
                backend="gpu",
                true_critic=self.true_critic,
                reward=self.reward,
                iterations=self.updates,
                least_spread=self.least_spread,
            )
            for seed in seeds
        ]


def first_line(cells: Sequence[Cell]) -> str:
    """Writes everything that names a result; it is the first line of every table.

    Args:
        cells: The groups in the table.
    """
    rewards = {f"{cell.reward} ({REWARDS[cell.reward].meaning})": None for cell in cells}
    critics = {TRUE_CRITIC if cell.true_critic else NORMAL_CRITIC: None for cell in cells}
    parts = {
        "random set": {car_name(cell.random_set): None for cell in cells},
        "pull model": {PULL: None},
        "reward": rewards,
        "speed limit m/s": {f"{cell.limit}": None for cell in cells},
        "values": {cell.values: None for cell in cells},
        "input errors": {cell.errors: None for cell in cells},
        "critic": critics,
    }
    return " | ".join(f"{name}: {', '.join(found)}" for name, found in parts.items())


def training_spec(run: NamedRun) -> ExperimentSpec:
    """Describes a training on all 47 tracks with the run's reward.

    Args:
        run: The run's settings.
    """
    training, _ = describe(run, run.plant)
    chosen = REWARDS[run.reward]
    env = replace(
        training.env,
        reward=chosen.reward,
        crash_penalty=chosen.end_penalty,
        num_envs=run.cars or training.env.num_envs,
    )
    return replace(training, env=env)
