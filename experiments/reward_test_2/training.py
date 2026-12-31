"""Trains the policies of one group: with the lap reward, or with one of the first test."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from json import dumps
from json import loads
from typing import TYPE_CHECKING

from deepracer_genesis.seeding import seed_everything
from experiments.mindr_train import training_sim
from experiments.reward_test import arms as first_test
from experiments.reward_test import training as first_training
from experiments.reward_test.training import fits_memory
from experiments.reward_test.training import save_models
from experiments.reward_test.training import trained
from experiments.reward_test_2.known_car import register_known_car
from experiments.reward_test_2.price import AdaptivePrice
from experiments.reward_test_2.rewards import FIXED_PRICE
from experiments.reward_test_2.rewards import laps_reward
from experiments.shared_training import SAVE_EVERY
from experiments.shared_training import check_runs
from experiments.shared_training import continue_saved
from experiments.shared_training import drive_and_remember
from experiments.shared_training import folder_of
from experiments.shared_training import own_runner
from experiments.shared_training import save_states
from experiments.shared_training import stop_before_memory_runs_out
from experiments.shared_training import train_safely
from experiments.stacked_ppo import StackedPpo

if TYPE_CHECKING:
    from deepracer_genesis.experiment.spec import ExperimentSpec
    from experiments.reward_test.arms import RewardRun
    from experiments.wrapped_env import WrappedEnv

LAPS, ADAPTIVE = "L", "A"
END_PENALTY = {LAPS: -FIXED_PRICE, ADAPTIVE: 0.0}  # ``AdaptivePrice`` charges for A
HALTS_FILE = "halts_and_laps.json"  # ``AdaptivePrice.history`` of one policy


def train(runs: Sequence[RewardRun]) -> None:
    """Trains all runs of one group, unless they are trained already.

    Args:
        runs: Runs of one reward, input set and speed that differ only in their seed.
    """
    if not trained(runs):
        train_safely(runs, train_or_report_memory)


def train_or_report_memory(runs: Sequence[RewardRun]) -> bool:
    """Trains the runs together and says whether the memory was enough.

    Args:
        runs: See ``train``.
    """
    return fits_memory(partial(train_group, runs))


def training_spec(run: RewardRun) -> ExperimentSpec:
    """Describes a training: for L and A that of STD with the lap reward and its price.

    Args:
        run: The run's settings.
    """
    if run.reward not in END_PENALTY:
        return first_test.training_spec(run)
    standard = first_test.training_spec(replace(run, reward=first_test.STANDARD))
    price = END_PENALTY[run.reward]
    env = replace(standard.env, reward=laps_reward, crash_penalty=price)
    return replace(standard, env=env)


def train_group(runs: Sequence[RewardRun]) -> None:
    """Trains one policy per run in one simulator and saves each as ``model.pt``.

    Args:
        runs: See ``train``.
    """
    check_runs(runs)
    register_known_car()
    save_settings(runs)
    sim = shared_sim(runs)
    count = len(runs)
    runners = [
        own_runner(run, sim, slice(place, None, count))
        for place, run in enumerate(runs)
    ]
    ppo = StackedPpo([runner.alg for runner in runners])
    if runs[0].reward == ADAPTIVE:
        learn_with_price(runs, AdaptivePrice(sim, sim.sim, count), ppo)
    else:
        first_training.learn(runs, sim, ppo)
    ppo.copy_back()
    save_models(runs, runners)


def save_settings(runs: Sequence[RewardRun]) -> None:
    """Writes the training's full description into the folder of every run."""
    for run in runs:
        text = dumps(training_spec(run).to_dict(), indent=1)
        (folder_of(run) / "config.json").write_text(text)


def shared_sim(runs: Sequence[RewardRun]) -> WrappedEnv:
    """Builds the simulator with the cars of all runs, inside the critic's wrapper.

    Args:
        runs: See ``train``.
    """
    spec = training_spec(runs[0])
    every_car = replace(spec.env, num_envs=spec.env.num_envs * len(runs))
    seed_everything(spec.seed)
    return training_sim(runs[0], replace(spec, env=every_car))


def learn_with_price(
    runs: Sequence[RewardRun], sim: AdaptivePrice, ppo: StackedPpo
) -> None:
    """Runs PPO like the first test, and sets the prices after every iteration.

    Args:
        runs: See ``train``.
        sim: Charges the prices.
        ppo: The policies, in the order of the runs.
    """
    wanted = runs[0].iterations
    done = continue_saved(runs, ppo)
    if done:
        sim.continue_from(read_halts(runs), done)
    seen = sim.get_observations()
    for iteration in range(done, wanted):
        seen = drive_and_remember(sim, ppo, seen)
        ppo.learn(seen)
        sim.end_iteration()
        if (iteration + 1) % SAVE_EVERY == 0:
            save_halts(runs, sim)
            save_states(runs, ppo, iteration + 1)
            print(f"iteration {iteration + 1}/{wanted}", flush=True)
            stop_before_memory_runs_out()
    save_halts(runs, sim)


def save_halts(runs: Sequence[RewardRun], sim: AdaptivePrice) -> None:
    """Writes the halts and laps after every iteration into the folder of each run.

    Args:
        runs: The runs, in the order of the policies.
        sim: Knows the halts and laps.
    """
    for run, past in zip(runs, sim.history, strict=True):
        (folder_of(run) / HALTS_FILE).write_text(dumps(past))


def read_halts(runs: Sequence[RewardRun]) -> list[list[list[float]]]:
    """Reads what ``save_halts`` wrote."""
    return [loads((folder_of(run) / HALTS_FILE).read_text()) for run in runs]
