"""Train several policies in one simulator, so that the GPU gets many cars from one process.

Every policy has its own cars, network and PPO; only the simulator's step is shared.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from dataclasses import replace
from multiprocessing import get_context
from typing import TYPE_CHECKING

import torch
from rsl_rl.runners import OnPolicyRunner

from deepracer_genesis.seeding import seed_everything
from experiments.camera_motion_features import register
from experiments.mindr_batch import run_batch
from experiments.mindr_train import describe
from experiments.mindr_train import ppo_settings
from experiments.mindr_train import training_sim
from experiments.wrapped_env import WrappedEnv

if TYPE_CHECKING:
    from tensordict import TensorDict

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from experiments.mindr_train import MindrRun


class OwnCars(WrappedEnv):
    """What one policy sees of the shared simulator.

    Attributes:
        cars: The policy's cars: every n-th one, because neighbours share a track.
    """

    def __init__(self, sim: VectorDeepRacerEnv | WrappedEnv, cars: slice) -> None:
        super().__init__(sim)
        self.cars = cars
        self.num_envs = len(range(sim.num_envs)[cars])

    def get_observations(self) -> TensorDict:
        return self.sim.get_observations()[self.cars]


@dataclass
class Learner:
    """One policy while it trains.

    Attributes:
        run: The run's settings.
        cars: Which cars of the shared simulator are its own.
        runner: rsl-rl's networks and PPO for this policy.
        seen: What its cars see now.
    """

    run: MindrRun
    cars: slice
    runner: OnPolicyRunner
    seen: TensorDict

    def act(self) -> torch.Tensor:
        return self.runner.alg.act(self.seen)

    def remember(
        self, seen: TensorDict, reward: torch.Tensor, done: torch.Tensor, time_outs: torch.Tensor
    ) -> None:
        """Stores its own part of a step that all cars took.

        Args:
            seen: What every car sees after the step.
            reward: Reward of every car.
            done: Whether each car's episode ended.
            time_outs: Whether it ended only because the time was up.
        """
        self.seen = seen[self.cars]
        extras = {"time_outs": time_outs[self.cars]}
        self.runner.alg.process_env_step(
            self.seen, reward[self.cars], done[self.cars], extras
        )

    def save(self) -> None:
        folder = self.run.out / self.run.name
        folder.mkdir(parents=True, exist_ok=True)
        self.runner.save(str(folder / "model.pt"))


def train_together(runs: Sequence[MindrRun]) -> None:
    """Trains one policy per run and saves each as ``<out>/<name>/model.pt``.

    Args:
        runs: Runs that differ only in their training seed.

    Raises:
        ValueError: If the runs differ in anything else.
    """
    first = runs[0]
    if any(replace(run, seed_index=first.seed_index) != first for run in runs):
        raise ValueError("Runs that share a simulator may differ only in seed_index")
    register()
    training, _ = describe(first, first.plant)
    every_car = replace(training.env, num_envs=training.env.num_envs * len(runs))
    seed_everything(training.seed)
    sim = training_sim(first, replace(training, env=every_car))
    learners = [
        new_learner(run, sim, slice(place, None, len(runs))) for place, run in enumerate(runs)
    ]
    steps = learners[0].runner.cfg["num_steps_per_env"]
    for iteration in range(first.iterations):
        drive_and_remember(sim, learners, steps)
        for learner in learners:
            learner.runner.alg.update()
        print(f"iteration {iteration + 1}/{first.iterations}", flush=True)
    for learner in learners:
        learner.save()


def train_then_test(runs: Sequence[MindrRun], parallel: int) -> None:
    """Trains all runs in one GPU process, then drives their tests side by side on the CPU.

    Args:
        runs: Runs that differ only in their training seed.
        parallel: How many runs are tested at once.
    """
    together = [replace(run, backend="gpu") for run in runs]
    # An own process, so that its memory is free before the tests start.
    with ProcessPoolExecutor(1, get_context("spawn")) as pool:
        pool.submit(train_together, together).result()
    run_batch([replace(run, load=run.out / run.name / "model.pt") for run in runs], parallel)


def new_learner(run: MindrRun, sim: VectorDeepRacerEnv | WrappedEnv, cars: slice) -> Learner:
    """Creates a policy with the starting weights of the run's own seed.

    Args:
        run: The run's settings.
        sim: The shared simulator.
        cars: Which cars belong to this policy.
    """
    training, _ = describe(run, run.plant)
    seed_everything(training.seed)
    own = OwnCars(sim, cars)
    runner = OnPolicyRunner(own, ppo_settings(run, training), device=str(sim.device))
    runner.alg.train_mode()
    return Learner(run, cars, runner, own.get_observations())


@torch.inference_mode()
def drive_and_remember(
    sim: VectorDeepRacerEnv | WrappedEnv, learners: Sequence[Learner], steps: int
) -> None:
    """Drives all cars for one PPO iteration.

    Args:
        sim: The shared simulator.
        learners: The policies, which together own every car.
        steps: Decisions per car.
    """
    actions = torch.empty(sim.num_envs, sim.num_actions, device=sim.device)
    for _ in range(steps):
        for learner in learners:
            actions[learner.cars] = learner.act()
        seen, reward, done, extras = sim.step(actions)
        for learner in learners:
            learner.remember(seen, reward, done, extras["time_outs"])
    for learner in learners:
        learner.runner.alg.compute_returns(learner.seen)
