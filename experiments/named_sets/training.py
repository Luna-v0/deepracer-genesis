"""Trains the seeds of one group together and drives their tests; finished parts are skipped."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from json import dumps
from multiprocessing import get_context
from typing import TYPE_CHECKING

from deepracer_genesis.seeding import seed_everything
from experiments.camera_motion_features import register
from experiments.end_angle_cars import add_new_cars
from experiments.mindr_train import training_sim
from experiments.named_sets.runs import training_spec
from experiments.oracle_training import WatchedPpo
from experiments.reward_test.training import fits_memory
from experiments.reward_test.training import learn
from experiments.reward_test.training import save_models
from experiments.reward_test.training import trained
from experiments.reward_test_2.price import AdaptivePrice
from experiments.reward_test_2.training import ADAPTIVE
from experiments.reward_test_2.training import learn_with_price
from experiments.shared_tests import test_together
from experiments.shared_training import check_runs
from experiments.shared_training import folder_of
from experiments.shared_training import own_runner
from experiments.shared_training import train_safely

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from experiments.named_sets.runs import NamedRun
    from experiments.stacked_ppo import ExtraLoss
    from experiments.wrapped_env import WrappedEnv


def prepare() -> None:
    """Makes the inputs, the seeds and the cars of every pull model valid in this process."""
    register()
    add_new_cars()


def is_tested(runs: Sequence[NamedRun]) -> bool:
    """Says whether every run has its results."""
    return all((run.out / run.name / "result.json").exists() for run in runs)


def train_and_test(runs: Sequence[NamedRun]) -> None:
    """Trains and tests one group on the graphics card, each in a new process, unless done.

    Args:
        runs: Runs that differ only in their seed.
    """
    if is_tested(runs):
        return
    if not trained(runs):
        train_safely(runs, train_or_report_memory)
    in_new_process(partial(drive_tests, runs))


def in_new_process(work: Callable[[], None]) -> None:
    """Does some work in a new process, because Genesis cannot be reset."""
    with ProcessPoolExecutor(1, get_context("spawn")) as pool:
        pool.submit(work).result()


def train_or_report_memory(
    runs: Sequence[NamedRun], extra_loss: ExtraLoss | None = None
) -> bool:
    """Trains the runs together and says whether the memory was enough.

    Args:
        runs: See ``train_and_test``.
        extra_loss: See ``StackedPpo``.
    """
    return fits_memory(partial(train_group, runs, extra_loss))


def save_settings(run: NamedRun) -> None:
    """Writes everything that describes the training into the run's folder."""
    settings = dumps(training_spec(run).to_dict(), indent=1)
    (folder_of(run) / "config.json").write_text(settings)


def train_group(runs: Sequence[NamedRun], extra_loss: ExtraLoss | None = None) -> None:
    """Trains one policy per run in one simulator and saves each as ``model.pt``.

    Args:
        runs: See ``train_and_test``.
        extra_loss: See ``StackedPpo``.
    """
    check_runs(runs)
    prepare()
    for run in runs:
        save_settings(run)
    sim = shared_sim(runs)
    count = len(runs)
    runners = [own_runner(run, sim, slice(place, None, count)) for place, run in enumerate(runs)]
    ppo = WatchedPpo(
        [runner.alg for runner in runners],
        least_spread=runs[0].least_spread,
        folders=[folder_of(run) for run in runs],
    )
    ppo.extra_loss = extra_loss
    if runs[0].reward == ADAPTIVE:
        simulator = sim.sim if runs[0].true_critic else sim
        learn_with_price(runs, AdaptivePrice(sim, simulator, count), ppo)
    else:
        learn(runs, sim, ppo)
    ppo.copy_back()
    save_models(runs, runners)


def shared_sim(runs: Sequence[NamedRun]) -> VectorDeepRacerEnv | WrappedEnv:
    """Builds the simulator with the cars of all runs.

    Args:
        runs: See ``train_and_test``.
    """
    spec = training_spec(runs[0])
    every_car = replace(spec.env, num_envs=spec.env.num_envs * len(runs))
    seed_everything(spec.seed)
    return training_sim(runs[0], replace(spec, env=every_car))


def drive_tests(runs: Sequence[NamedRun]) -> None:
    """Drives every test of the trained policies on the very same cars.

    Args:
        runs: See ``train_and_test``.
    """
    prepare()
    test_together(runs)
