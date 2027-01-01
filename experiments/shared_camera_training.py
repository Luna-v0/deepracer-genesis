"""Let several camera policies drive in one simulator and learn one after another.

Works for end-to-end training (PPO) and for distillation: both are rsl-rl algorithms.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from deepracer_genesis._gs import ensure_init
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.seeding import seed_everything
from experiments.camera_networks import BytePictures
from experiments.draw_once import DrawOnceCars
from experiments.shared_training import OwnCars

if TYPE_CHECKING:
    from rsl_rl.algorithms import PPO
    from rsl_rl.algorithms import Distillation
    from tensordict import TensorDict

    from deepracer_genesis.experiment.spec import ExperimentSpec
    from experiments.camera_recipes import Recipe


@dataclass(frozen=True)
class SharedCameraRun:
    """Several camera policies that train in one simulator.

    Attributes:
        recipe: End-to-end or distillation.
        seeds: One per policy, for its first weights.
        cars: Cars of each policy.
        rounds: How often the policies drive 24 steps and then learn.
        out: Folder for ``policy_<seed>.pt``, in rsl-rl's own form.
        teacher: Saved PPO policy that distillation copies; None for end-to-end.
    """

    recipe: Recipe
    seeds: tuple[int, ...]
    cars: int
    rounds: int
    out: Path
    teacher: Path | None = None

    def __post_init__(self) -> None:
        if self.recipe.needs_teacher != (self.teacher is not None):
            raise ValueError("Distillation needs a teacher, end-to-end training has none")
        if len(set(self.seeds)) < len(self.seeds):
            raise ValueError("Every policy needs its own seed")


def train_together(run: SharedCameraRun) -> None:
    """Trains all policies of a run and saves them.

    Args:
        run: What to train.
    """
    spec = run.recipe.spec(run.cars * len(run.seeds))
    ensure_init(spec.env.backend)
    seed_everything(spec.seed)
    sim = BytePictures(DrawOnceCars(spec.env.num_envs, Builder(spec).sim_cfg()))
    algorithms = new_algorithms(run.recipe, spec, sim, run.seeds)
    if run.teacher is not None:
        teacher = torch.load(run.teacher, map_location=sim.device, weights_only=True)
        for algorithm in algorithms:
            algorithm.load(teacher, load_cfg=None, strict=True)
    seen = sim.get_observations()
    for _ in range(run.rounds):
        seen = drive(sim, algorithms, seen)
        learn_all(algorithms, seen)
    run.out.mkdir(parents=True, exist_ok=True)
    for seed, algorithm in zip(run.seeds, algorithms, strict=True):
        torch.save(algorithm.save(), run.out / f"policy_{seed}.pt")


def new_algorithms(
    recipe: Recipe, spec: ExperimentSpec, sim: BytePictures, seeds: Sequence[int]
) -> list[PPO | Distillation]:
    """Builds the networks and the learning of every policy.

    Args:
        recipe: End-to-end or distillation.
        spec: The recipe's experiment.
        sim: The shared simulator.
        seeds: One per policy, for its first weights.
    """
    algorithms = []
    for place, seed in enumerate(seeds):
        seed_everything(seed)
        cars = OwnCars(sim, own_cars(place, len(seeds)))
        runner = recipe.runner(cars, recipe.small_settings(spec), device=str(sim.device))
        runner.alg.train_mode()
        algorithms.append(runner.alg)
    return algorithms


@torch.inference_mode()
def drive(
    sim: BytePictures, algorithms: Sequence[PPO | Distillation], seen: TensorDict
) -> TensorDict:
    """Drives all cars for one round and stores what happened.

    Args:
        sim: The shared simulator.
        algorithms: One rsl-rl algorithm per policy.
        seen: What every car sees now.

    Returns:
        What every car sees after the last step.
    """
    for _ in range(algorithms[0].storage.num_transitions_per_env):
        seen, reward, done, extras = sim.step(act_all(algorithms, seen))
        store_all(algorithms, seen, reward, done, extras["time_outs"])
    return seen


def own_cars(place: int, policies: int) -> slice:
    """Picks every n-th car, because neighbours share a track.

    Args:
        place: Number of the policy, from 0.
        policies: How many policies share the simulator.
    """
    return slice(place, None, policies)


def act_all(algorithms: Sequence[PPO | Distillation], seen: TensorDict) -> torch.Tensor:
    """Lets every policy choose the commands of its own cars.

    Args:
        algorithms: One rsl-rl algorithm per policy.
        seen: What every car of the simulator sees.

    Returns:
        Commands in the order of the simulator's cars.
    """
    if len(algorithms) == 1:
        return algorithms[0].act(seen)
    count = len(algorithms)
    commands = [
        algorithm.act(seen[own_cars(place, count)]) for place, algorithm in enumerate(algorithms)
    ]
    return torch.stack(commands, dim=1).flatten(0, 1)


def store_all(
    algorithms: Sequence[PPO | Distillation],
    seen: TensorDict,
    reward: torch.Tensor,
    done: torch.Tensor,
    time_outs: torch.Tensor,
) -> None:
    """Gives every policy the result of its own cars' step.

    Args:
        algorithms: One rsl-rl algorithm per policy.
        seen: What every car sees after the step.
        reward: Reward of every car.
        done: Whether each car's episode ended.
        time_outs: Whether it ended only because the time was up.
    """
    for place, algorithm in enumerate(algorithms):
        cars = own_cars(place, len(algorithms))
        algorithm.process_env_step(
            seen[cars], reward[cars], done[cars], {"time_outs": time_outs[cars]}
        )


def learn_all(
    algorithms: Sequence[PPO | Distillation], seen: TensorDict
) -> list[dict[str, float]]:
    """Improves the policies one after another.

    Args:
        algorithms: One rsl-rl algorithm per policy.
        seen: What every car sees after the last step.

    Returns:
        Each policy's mean losses, with rsl-rl's names.
    """
    losses = []
    for place, algorithm in enumerate(algorithms):
        with torch.inference_mode():
            algorithm.compute_returns(seen[own_cars(place, len(algorithms))])
        losses.append(algorithm.update())
    return losses
