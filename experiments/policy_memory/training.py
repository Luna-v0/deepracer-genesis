"""The arms, their trainings, and PPO for networks with a state."""

from __future__ import annotations

from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from rsl_rl.runners import OnPolicyRunner

from deepracer_genesis.seeding import seed_everything
from experiments.mindr_train import Learning
from experiments.mindr_train import describe
from experiments.mindr_train import ppo_settings
from experiments.named_sets.runs import ENTROPY
from experiments.named_sets.runs import INIT_STD
from experiments.named_sets.runs import NamedRun
from experiments.named_sets.runs import car_name
from experiments.named_sets.settings import DYNAMICS
from experiments.named_sets.settings import LEAST_SPREAD
from experiments.named_sets.settings import LONG_UPDATES
from experiments.named_sets.settings import REWARD
from experiments.named_sets.training import prepare
from experiments.named_sets.training import save_settings
from experiments.named_sets.training import shared_sim
from experiments.oracle_training import WatchedPpo
from experiments.policy_memory.inputs import TRAINING
from experiments.policy_memory.inputs import input_name
from experiments.policy_memory.networks import STATE_SIZE
from experiments.policy_memory.networks import HistoryModel
from experiments.policy_memory.networks import NowModel
from experiments.policy_memory.networks import StackedHistory
from experiments.policy_memory.networks import StackedState
from experiments.policy_memory.networks import StackedToday
from experiments.policy_memory.networks import StateModel
from experiments.policy_memory.networks import TodayModel
from experiments.policy_memory.settings import LIMIT
from experiments.reward_test.training import fits_memory
from experiments.reward_test.training import learn
from experiments.reward_test.training import save_models
from experiments.reward_test.training import trained
from experiments.shared_training import OwnCars
from experiments.shared_training import check_runs
from experiments.shared_training import folder_of
from experiments.shared_training import train_safely

if TYPE_CHECKING:
    from rsl_rl.algorithms import PPO
    from tensordict import TensorDict


@dataclass(frozen=True)
class Arm:
    """One kind of memory.

    Attributes:
        model: The network of one policy.
        stacked: The same for many policies.
        hidden: Sizes of the linear layers; all arms have about 70,000 numbers to learn.
    """

    model: type[TodayModel]
    stacked: type[StackedToday]
    hidden: tuple[int, ...]


NOW, COMMANDS, HISTORY, STATE = "now", "commands", "history", "state"
ARMS = {
    NOW: Arm(NowModel, StackedToday, (256, 256)),
    COMMANDS: Arm(TodayModel, StackedToday, (256, 256)),
    HISTORY: Arm(HistoryModel, StackedHistory, (208, 208)),
    STATE: Arm(StateModel, StackedState, (128,)),
}


@dataclass(frozen=True)
class MemoryRun(NamedRun):
    """One training; ``memory`` is a key of ``ARMS``."""

    memory: str = COMMANDS

    @property
    def name(self) -> str:
        """Name of the run's folder, for example "state_change-0.01_s3"."""
        return f"{self.memory}_change-{self.learning.desired_kl}_s{self.seed_index}"


def runs_of(memory: str, change: float, seeds: Sequence[int], out: Path) -> list[MemoryRun]:
    """Lists the trainings of one arm, one per seed.

    Args:
        memory: Key of ``ARMS``.
        change: Wanted change per update; the learning rate follows it.
        seeds: Numbers of the seeds.
        out: Folder that receives one folder per training.
    """
    return [
        MemoryRun(
            input_name(TRAINING),
            car_name(DYNAMICS),
            seed,
            out,
            speed=LIMIT,
            entropy=ENTROPY,
            init_std=INIT_STD,
            true_critic=True,
            reward=REWARD,
            iterations=LONG_UPDATES,
            least_spread=LEAST_SPREAD,
            learning=Learning(desired_kl=change),
            memory=memory,
        )
        for seed in seeds
    ]


def settings_of(run: MemoryRun) -> dict:
    """Builds rsl-rl's settings with the networks of the run's arm."""
    training, _ = describe(run, run.plant)
    settings = ppo_settings(run, training)
    arm = ARMS[run.memory]
    settings["actor"].update(class_name=arm.model, hidden_dims=list(arm.hidden))
    settings["critic"]["class_name"] = TodayModel
    return settings


def runner_of(run: MemoryRun, cars: OwnCars) -> OnPolicyRunner:
    """Creates the networks of one policy with the first weights of its seed.

    Args:
        run: The run.
        cars: The policy's part of the simulator.
    """
    training, _ = describe(run, run.plant)
    seed_everything(training.seed)
    return OnPolicyRunner(cars, settings_of(run), device=str(cars.sim.device))


class MemoryPpo(WatchedPpo):
    """PPO for the arms; a policy with a state learns from whole sequences.

    Attributes:
        arm: The kind of memory.
        first_state: ``(policies, cars, STATE_SIZE)`` before the first stored step.
    """

    def __init__(self, algorithms: Sequence[PPO], *, arm: Arm, **watched: object) -> None:
        self.arm = arm
        super().__init__(algorithms, **watched)
        self.has_state = arm.stacked is StackedState
        size = (self.policies, self.cars, STATE_SIZE if self.has_state else 0)
        self.first_state = torch.zeros(size, device=self.rates.device)

    def stack_actors(self, models: Sequence[TodayModel]) -> StackedToday:
        return self.arm.stacked(models)

    def stack_critics(self, models: Sequence[TodayModel]) -> StackedToday:
        return StackedToday(models)

    def act(self, seen: TensorDict) -> torch.Tensor:
        if self.has_state and self.step == 0 and self.actor.state is not None:
            self.first_state.copy_(self.actor.state)
        return super().act(seen)

    def remember(
        self, seen: TensorDict, reward: torch.Tensor, done: torch.Tensor, time_outs: torch.Tensor
    ) -> None:
        super().remember(seen, reward, done, time_outs)
        if self.has_state:
            self.actor.forget(self.by_policy(done).bool())

    def minibatches(self) -> Iterator[torch.Tensor]:
        if not self.has_state:
            yield from super().minibatches()
            return
        device = self.rates.device
        steps = torch.arange(self.steps, device=device)[:, None] * self.cars
        for cars in torch.randperm(self.cars, device=device).chunk(self.batches):
            yield (steps + cars).flatten()

    def means(self, inputs: torch.Tensor) -> torch.Tensor:
        if not self.has_state:
            return super().means(inputs)
        cars = self.picks[: len(self.picks) // self.steps]  # those of the first step
        ended = self.rollout.dones[:, :, cars].transpose(0, 1)
        return self.actor.replay(
            inputs.unflatten(1, (self.steps, -1)), self.first_state[:, cars], ended
        )


def train_group(runs: Sequence[MemoryRun]) -> None:
    """Trains one policy per run in one simulator and saves each as ``model.pt``.

    Args:
        runs: Runs of one arm; they may differ in their seed and wanted change.
    """
    check_runs(runs)
    prepare()
    for run in runs:
        save_settings(run)
    sim = shared_sim(runs)
    runners = [
        runner_of(run, OwnCars(sim, slice(place, None, len(runs))))
        for place, run in enumerate(runs)
    ]
    ppo = MemoryPpo(
        [runner.alg for runner in runners],
        arm=ARMS[runs[0].memory],
        least_spread=runs[0].least_spread,
        folders=[folder_of(run) for run in runs],
    )
    learn(runs, sim, ppo)
    ppo.copy_back()
    save_models(runs, runners)


# It lives here so that a new process imports this module, and with it the inputs.
def train_or_report_memory(runs: Sequence[MemoryRun]) -> bool:
    """Trains the runs together and says whether the memory was enough."""
    return fits_memory(lambda: train_group(runs))


def train(runs: Sequence[MemoryRun]) -> None:
    """Trains one group of policies, unless it is finished."""
    if not trained(runs):
        train_safely(runs, train_or_report_memory)
