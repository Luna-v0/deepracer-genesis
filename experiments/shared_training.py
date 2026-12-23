"""Train several policies in one simulator, so that the GPU gets many cars from one process.

Every policy has its own cars, network and learning; see ``stacked_ppo``.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from rsl_rl.runners import OnPolicyRunner

from deepracer_genesis.seeding import seed_everything
from experiments.camera_motion_features import register
from experiments.mindr_train import Learning
from experiments.mindr_train import describe
from experiments.mindr_train import ppo_settings
from experiments.mindr_train import training_sim
from experiments.shared_tests import test_together
from experiments.stacked_ppo import StackedPpo
from experiments.wrapped_env import WrappedEnv

if TYPE_CHECKING:
    from tensordict import TensorDict

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from experiments.mindr_train import MindrRun

STATE_FILE = "training_state.pt"
SAVE_EVERY = 20  # iterations
LEAST_FREE_GB = 0.4
GIB = 2**30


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


def train_together(runs: Sequence[MindrRun]) -> None:
    """Trains one policy per run and saves each as ``<out>/<name>/model.pt``.

    Args:
        runs: Runs that pass ``check_runs``.
    """
    check_runs(runs)
    first = runs[0]
    register()
    training, _ = describe(first, first.plant)
    every_car = replace(training.env, num_envs=training.env.num_envs * len(runs))
    seed_everything(training.seed)
    sim = training_sim(first, replace(training, env=every_car))
    count = len(runs)
    runners = [
        own_runner(run, sim, slice(place, None, count)) for place, run in enumerate(runs)
    ]
    ppo = StackedPpo([runner.alg for runner in runners])
    seen = sim.get_observations()
    for iteration in range(continue_saved(runs, ppo), first.iterations):
        seen = drive_and_remember(sim, ppo, seen)
        ppo.learn(seen)
        if (iteration + 1) % SAVE_EVERY == 0:
            save_states(runs, ppo, iteration + 1)
            print(f"iteration {iteration + 1}/{first.iterations}", flush=True)
            stop_before_memory_runs_out()
    ppo.copy_back()
    for run, runner in zip(runs, runners, strict=True):
        runner.save(str(folder_of(run) / "model.pt"))
        (folder_of(run) / STATE_FILE).unlink(missing_ok=True)


def check_runs(runs: Sequence[MindrRun]) -> None:
    """Checks that the runs can share a simulator.

    They may differ in their seed, folder, entropy, first action noise and ``learning``.

    Args:
        runs: The runs that should train together.

    Raises:
        ValueError: If they differ in anything else, use a memory, or share a folder.
    """
    if any(simulator_part(run) != simulator_part(runs[0]) for run in runs):
        raise ValueError("Runs that share a simulator need equal cars, inputs, speed and length")
    if runs[0].gru_size is not None:
        raise ValueError("Shared training has no memory (gru_size) yet")
    if len({run.out / run.name for run in runs}) < len(runs):
        raise ValueError("Every run needs its own folder: change seed_index or out")


def simulator_part(run: MindrRun) -> MindrRun:
    """Removes what every policy may choose for itself; the rest belongs to the simulator."""
    return replace(
        run, seed_index=0, out=Path(), entropy=None, init_std=None, learning=Learning()
    )


def folder_of(run: MindrRun) -> Path:
    """Finds the run's own folder, and creates it if needed."""
    folder = run.out / run.name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_states(runs: Sequence[MindrRun], ppo: StackedPpo, iteration: int) -> None:
    """Saves every policy by itself, so that it can continue in a group of any size.

    Args:
        runs: The runs, in the order of the policies.
        ppo: The policies.
        iteration: How many iterations are done.
    """
    for policy, run in enumerate(runs):
        target = folder_of(run) / STATE_FILE
        unfinished = target.with_suffix(".new")
        torch.save({"iteration": iteration, "ppo": ppo.state(policy)}, unfinished)
        unfinished.replace(target)  # a crash while saving must not harm the last good state


def continue_saved(runs: Sequence[MindrRun], ppo: StackedPpo) -> int:
    """Loads the saved states, if every run has one from the same iteration.

    Args:
        runs: The runs, in the order of the policies.
        ppo: The policies, which receive the states.

    Returns:
        How many iterations are already done; 0 for a new training.
    """
    files = [folder_of(run) / STATE_FILE for run in runs]
    if not all(file.exists() for file in files):
        return 0
    device = ppo.rates.device
    saved = [torch.load(file, map_location=device, weights_only=True) for file in files]
    done = {state["iteration"] for state in saved}
    if len(done) > 1:
        return 0
    ppo.restore([state["ppo"] for state in saved])
    return done.pop()


def stop_before_memory_runs_out() -> None:
    """Checks the GPU's free memory; another program may have taken it.

    Raises:
        MemoryError: If less than ``LEAST_FREE_GB`` is left.
    """
    if not torch.cuda.is_available():
        return
    free = torch.cuda.mem_get_info()[0] / GIB
    if free < LEAST_FREE_GB:
        raise MemoryError(f"Only {free:.2f} GB of GPU memory left")


def train_or_report_memory(runs: Sequence[MindrRun]) -> bool:
    """Trains the runs together.

    Args:
        runs: Runs that pass ``check_runs``.

    Returns:
        True when they are trained, False when the memory was not enough.
    """
    try:
        train_together(runs)
    except (MemoryError, RuntimeError) as error:
        # The simulator, its compiler and PyTorch each have their own error for this.
        if "memory" not in str(error).lower():
            raise
        print(f"MEMORY {error}", flush=True)
        return False
    return True


def train_safely(
    runs: Sequence[MindrRun], train: Callable[[Sequence[MindrRun]], bool] = train_or_report_memory
) -> None:
    """Trains all runs; if the memory runs out, two halves continue from the last saved state.

    Args:
        runs: Runs that pass ``check_runs``.
        train: Trains one group in a new process and says whether the memory was enough.

    Raises:
        MemoryError: If the memory is not enough for a single policy.
    """
    waiting = [list(runs)]
    while waiting:
        group = waiting.pop(0)
        if enough_memory(group, train):
            continue
        if len(group) == 1:
            raise MemoryError(f"Not enough memory for {group[0].name} alone")
        half = len(group) // 2
        print(f"{len(group)} policies did not fit; continuing as two groups", flush=True)
        waiting = [group[:half], group[half:], *waiting]


def enough_memory(
    group: Sequence[MindrRun], train: Callable[[Sequence[MindrRun]], bool]
) -> bool:
    """Trains a group in a new process, because Genesis cannot be reset, nor its memory freed.

    Args:
        group: The runs of the group.
        train: See ``train_safely``.

    Returns:
        False when the process reported too little memory, or when the system stopped it.
    """
    with ProcessPoolExecutor(1, get_context("spawn")) as pool:
        try:
            return pool.submit(train, group).result()
        except BrokenProcessPool:  # Linux kills a program when the RAM is full
            return False


def train_then_test(runs: Sequence[MindrRun]) -> None:
    """Trains all runs together on the GPU, then drives all their tests together.

    Args:
        runs: Runs that pass ``check_runs``.
    """
    together = [replace(run, backend="gpu") for run in runs]
    train_safely(together)
    with ProcessPoolExecutor(1, get_context("spawn")) as pool:
        pool.submit(test_together, together).result()


def own_runner(
    run: MindrRun, sim: VectorDeepRacerEnv | WrappedEnv, cars: slice
) -> OnPolicyRunner:
    """Creates rsl-rl's networks for one policy, with the starting weights of the run's seed.

    Args:
        run: The run's settings.
        sim: The shared simulator.
        cars: Which cars belong to this policy.
    """
    training, _ = describe(run, run.plant)
    seed_everything(training.seed)
    return OnPolicyRunner(
        OwnCars(sim, cars), ppo_settings(run, training), device=str(sim.device)
    )


@torch.inference_mode()
def drive_and_remember(
    sim: VectorDeepRacerEnv | WrappedEnv, ppo: StackedPpo, seen: TensorDict
) -> TensorDict:
    """Drives all cars for one PPO iteration.

    Args:
        sim: The shared simulator.
        ppo: The policies, which together own every car.
        seen: What every car sees now.

    Returns:
        What every car sees after the last step.
    """
    for _ in range(ppo.steps):
        seen, reward, done, extras = sim.step(ppo.act(seen))
        ppo.remember(seen, reward, done, extras["time_outs"])
    return seen
