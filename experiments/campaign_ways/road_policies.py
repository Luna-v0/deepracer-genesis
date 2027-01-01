"""Trains many policies with road values side by side, without pictures.

Teachers, the drivers of the recordings, and the second half of the decoupled driver use it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from rsl_rl.runners import OnPolicyRunner

from deepracer_genesis.experiment import PPO
from deepracer_genesis.seeding import seed_everything
from experiments.camera_drivers import SEEDS
from experiments.campaign_ways.chain import LAYOUT
from experiments.campaign_ways.chain import check_ppo
from experiments.campaign_ways.chain import stage
from experiments.campaign_ways.stages import CommandSpread
from experiments.campaign_ways.stages import DriverPolicy
from experiments.mindr_train import MindrRun
from experiments.mindr_train import ppo_settings
from experiments.mindr_train import training_sim
from experiments.oracle_training import WatchedPpo
from experiments.shared_training import OwnCars
from experiments.shared_training import drive_and_remember
from experiments.stacked_ppo import StackedAdam
from experiments.three_ways.stopping import part_file

if TYPE_CHECKING:
    from rsl_rl.algorithms import PPO as RslPpo

    from deepracer_genesis.experiment import ExperimentSpec
    from deepracer_genesis.experiment import Pipeline
    from experiments.wrapped_env import WrappedEnv


@dataclass(frozen=True)
class RoadPolicy:
    """One policy of a group.

    Attributes:
        chain: Its experiment.
        seed: Number of the repeat; it decides the first weights.
        folder: Receives the network after every part of the training.
        actor_share: The actor's learning rate as a part of the critic's.
    """

    chain: Pipeline
    seed: int
    folder: Path
    actor_share: float = 1.0


class SlowAdam(StackedAdam):
    """Adam whose policies move slower than their learning rate says.

    Attributes:
        share: ``(policies, 1)`` factor on each policy's rate.
    """

    def __init__(
        self, weights: torch.Tensor, max_grad_norm: torch.Tensor, share: torch.Tensor
    ) -> None:
        """Start with empty averages.

        Args:
            weights: ``(policies, numbers)`` weights that the steps will move.
            max_grad_norm: ``(policies, 1)`` largest length of each policy's gradient.
            share: ``(policies, 1)`` factor on each policy's rate.
        """
        super().__init__(weights, max_grad_norm)
        self.share = share

    def step(self, gradient: torch.Tensor, rates: torch.Tensor) -> None:
        """Move the weights once.

        Args:
            gradient: ``(policies, numbers)`` gradient of the loss.
            rates: ``(policies, 1)`` learning rates of the critics.
        """
        super().step(gradient, self.share * rates)


def group_ppo(algorithms: Sequence[RslPpo], policies: Sequence[RoadPolicy]) -> WatchedPpo:
    """Join the policies' learning; every policy keeps its own settings.

    Args:
        algorithms: One untrained rsl-rl algorithm per policy.
        policies: Their chains, for the least spread, and their actors' shares.

    Returns:
        The joint learning of the pilot, with slower actors.
    """
    device = algorithms[0].device
    least = [[stage(policy.chain, CommandSpread).least] for policy in policies]
    share = [[policy.actor_share] for policy in policies]
    ppo = WatchedPpo(
        algorithms,
        least_spread=torch.tensor(least, device=device),
        folders=[policy.folder for policy in policies],
    )
    ppo.optimizers[0] = SlowAdam(
        ppo.actor.weights, ppo.numbers.max_grad_norm, torch.tensor(share, device=device)
    )
    return ppo


def train_group(
    policies: Sequence[RoadPolicy], spec: ExperimentSpec, steps: int, parts: int = 1
) -> None:
    """Train the policies in this program and save each after every part.

    Args:
        policies: Policies whose chains differ only in their learning.
        spec: The simulator without pictures; ``num_envs`` is the number of cars per policy.
        steps: Driving steps of each policy.
        parts: How often the networks are saved, for the checks from pictures.
    """
    count = len(policies)
    sim = shared_sim(spec, count, policies[0].folder)
    runners = [
        new_runner(policy, spec, OwnCars(sim, slice(place, None, count)))
        for place, policy in enumerate(policies)
    ]
    for policy in policies:
        policy.folder.mkdir(parents=True, exist_ok=True)
    ppo = group_ppo([runner.alg for runner in runners], policies)
    rounds = steps // parts // (stage(policies[0].chain, PPO).horizon * spec.env.num_envs)
    started, seen = perf_counter(), sim.get_observations()
    for part in range(1, parts + 1):
        for _ in range(rounds):
            seen = drive_and_remember(sim, ppo, seen)
            ppo.learn(seen)
        ppo.copy_back()
        for policy, runner in zip(policies, runners, strict=True):
            save_actor(runner, policy.folder / part_file(part))
        seconds = perf_counter() - started
        per_round = seconds / (part * rounds)
        print(f"part {part}/{parts}, {seconds:.0f} s, {per_round:.2f} s per round", flush=True)


def shared_sim(spec: ExperimentSpec, count: int, folder: Path) -> WrappedEnv:
    """Build one simulator with the cars of all policies, and the true values for critics.

    Args:
        spec: See ``train_group``.
        count: How many policies.
        folder: Any folder; the pilot's run needs one, nothing is written there.

    Returns:
        The simulator; car n belongs to policy n % count.
    """
    seed_everything(spec.seed)
    every_car = replace(spec.env, num_envs=spec.env.num_envs * count)
    return training_sim(pilot_run(spec, folder), replace(spec, env=every_car))


def pilot_run(spec: ExperimentSpec, folder: Path) -> MindrRun:
    """Name what the pilot's functions need besides the description.

    Args:
        spec: The simulator without pictures.
        folder: See ``shared_sim``.

    Returns:
        A run that changes nothing in the description; its critic sees the true values.

    Raises:
        ValueError: If the pilot now gives the critic another layout of the road.
    """
    inputs, speed = spec.env.feature_params["inputs"], spec.env.max_speed
    run = MindrRun(inputs, "fixed", 0, folder, speed=speed, true_critic=True)
    if run.job.layout != LAYOUT:
        raise ValueError(f"The pilot's critic now sees the layout {run.job.layout}")
    return run


def new_runner(policy: RoadPolicy, spec: ExperimentSpec, cars: OwnCars) -> OnPolicyRunner:
    """Create the networks and the learning of one policy.

    Args:
        policy: The policy.
        spec: The simulator without pictures.
        cars: The policy's cars.

    Returns:
        rsl-rl's runner, with first weights that only depend on the seed.
    """
    seed_everything(SEEDS[policy.seed])
    return OnPolicyRunner(cars, learning(policy.chain, spec), device=str(cars.device))


def learning(chain: Pipeline, spec: ExperimentSpec) -> dict:
    """Build rsl-rl's settings from a chain.

    Args:
        chain: The policy's experiment.
        spec: The simulator without pictures.

    Returns:
        What ``OnPolicyRunner`` takes.
    """
    ppo, network = stage(chain, PPO), stage(chain, DriverPolicy)
    check_ppo(ppo)
    own = replace(spec, algorithm=chain.build().algorithm)
    settings = ppo_settings(pilot_run(spec, Path()), own)
    settings["actor"]["distribution_cfg"]["init_std"] = stage(chain, CommandSpread).start
    for part, layers in (("actor", network.mlp), ("critic", network.critic_mlp)):
        settings[part].update(
            hidden_dims=list(layers["hidden"]), activation=layers["activation"]
        )
    return settings


def save_actor(runner: OnPolicyRunner, file: Path) -> None:
    """Save the driving network of a policy.

    Args:
        runner: Holds the network.
        file: Where to save it; this form is also what students load as their teacher.
    """
    torch.save({"actor_state_dict": runner.alg.get_policy().state_dict()}, file)
