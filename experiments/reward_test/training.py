"""Trains the policies of one reward together, as ``shared_training`` does.

Its ``train_together`` always takes today's reward, so the loop is repeated here.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from json import dumps
from typing import TYPE_CHECKING

from deepracer_genesis.seeding import seed_everything
from experiments.camera_motion_features import register
from experiments.mindr_train import training_sim
from experiments.reward_test.arms import training_spec
from experiments.shared_training import SAVE_EVERY
from experiments.shared_training import STATE_FILE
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
    from rsl_rl.runners import OnPolicyRunner

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from experiments.reward_test.arms import RewardRun
    from experiments.wrapped_env import WrappedEnv

MODEL_FILE = "model.pt"


def train(runs: Sequence[RewardRun]) -> None:
    """Trains all runs of one group, unless they are trained already.

    Args:
        runs: Runs of one reward, car and speed that differ only in their seed.
    """
    if not trained(runs):
        train_safely(runs, train_or_report_memory)


def trained(runs: Sequence[RewardRun]) -> bool:
    """Says whether every run has its model and no unfinished training."""
    folders = [folder_of(run) for run in runs]
    return all(
        (folder / MODEL_FILE).exists() and not (folder / STATE_FILE).exists()
        for folder in folders
    )


def train_or_report_memory(runs: Sequence[RewardRun]) -> bool:
    """Trains the runs together.

    Args:
        runs: See ``train``.

    Returns:
        True when they are trained, False when the memory was not enough.
    """
    return fits_memory(partial(train_group, runs))


def fits_memory(work: Callable[[], None]) -> bool:
    """Does some work and says whether the memory was enough.

    Args:
        work: What to do.
    """
    try:
        work()
    except (MemoryError, RuntimeError) as error:
        # The simulator, its compiler and PyTorch each have their own error for this.
        if "memory" not in str(error).lower():
            raise
        print(f"MEMORY {error}", flush=True)
        return False
    return True


def train_group(runs: Sequence[RewardRun]) -> None:
    """Trains one policy per run in one simulator and saves each as ``model.pt``.

    Args:
        runs: See ``train``.
    """
    check_runs(runs)
    register()
    save_settings(runs)
    sim = shared_sim(runs)
    count = len(runs)
    runners = [
        own_runner(run, sim, slice(place, None, count))
        for place, run in enumerate(runs)
    ]
    ppo = StackedPpo([runner.alg for runner in runners])
    learn(runs, sim, ppo)
    ppo.copy_back()
    save_models(runs, runners)


def save_settings(runs: Sequence[RewardRun]) -> None:
    """Writes the training's full description into the folder of every run."""
    for run in runs:
        text = dumps(training_spec(run).to_dict(), indent=1)
        (folder_of(run) / "config.json").write_text(text)


def shared_sim(runs: Sequence[RewardRun]) -> VectorDeepRacerEnv | WrappedEnv:
    """Builds the simulator with the cars of all runs.

    Args:
        runs: See ``train``.
    """
    spec = training_spec(runs[0])
    every_car = replace(spec.env, num_envs=spec.env.num_envs * len(runs))
    seed_everything(spec.seed)
    return training_sim(runs[0], replace(spec, env=every_car))


def learn(
    runs: Sequence[RewardRun], sim: VectorDeepRacerEnv | WrappedEnv, ppo: StackedPpo
) -> None:
    """Runs PPO from the last saved state to the last iteration.

    Args:
        runs: See ``train``.
        sim: The simulator from ``shared_sim``.
        ppo: The policies, in the order of the runs.
    """
    wanted = runs[0].iterations
    seen = sim.get_observations()
    for iteration in range(continue_saved(runs, ppo), wanted):
        seen = drive_and_remember(sim, ppo, seen)
        ppo.learn(seen)
        if (iteration + 1) % SAVE_EVERY == 0:
            save_states(runs, ppo, iteration + 1)
            print(f"iteration {iteration + 1}/{wanted}", flush=True)
            stop_before_memory_runs_out()


def save_models(runs: Sequence[RewardRun], runners: Sequence[OnPolicyRunner]) -> None:
    """Saves every policy and removes the state of its unfinished training.

    Args:
        runs: See ``train``.
        runners: Hold the trained networks, in the order of the runs.
    """
    for run, runner in zip(runs, runners, strict=True):
        runner.save(str(folder_of(run) / MODEL_FILE))
        (folder_of(run) / STATE_FILE).unlink(missing_ok=True)
