"""Where does the time of shared training go, and how many policies fit in one simulator?"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import torch

from deepracer_genesis.seeding import seed_everything
from experiments.camera_motion_features import register
from experiments.configs.shared_training_check import RUNS
from experiments.mindr_train import describe
from experiments.mindr_train import training_sim
from experiments.shared_training import own_runner
from experiments.stacked_ppo import StackedPpo

POLICIES = (1, 5, 20, 40, 80)
WARM_UP, MEASURED = 3, 6  # PPO iterations


class Clock:
    """Adds up the time of each part of the work.

    Attributes:
        seconds: Total time of each part.
    """

    def __init__(self) -> None:
        self.seconds: dict[str, float] = defaultdict(float)

    @contextmanager
    def part(self, name: str) -> Iterator[None]:
        """Times one part, and waits until the GPU has finished it."""
        started = perf_counter()
        yield
        torch.cuda.synchronize()
        self.seconds[name] += perf_counter() - started


def profile(policies: int) -> str:
    """Trains a few iterations and says how long each part took, in milliseconds.

    Args:
        policies: How many policies share the simulator, 256 cars each.
    """
    first = replace(RUNS[0], backend="gpu", out=Path("logs/profile"))
    register()
    training, _ = describe(first, first.plant)
    cars = training.env.num_envs * policies
    seed_everything(training.seed)
    sim = training_sim(first, replace(training, env=replace(training.env, num_envs=cars)))
    # The five campaign seeds repeat: this measures time, not driving.
    runs = [replace(first, seed_index=place % 5) for place in range(policies)]
    runners = [own_runner(run, sim, slice(n, None, policies)) for n, run in enumerate(runs)]
    ppo = StackedPpo([runner.alg for runner in runners])
    seen = sim.get_observations()
    clock = Clock()
    for iteration in range(WARM_UP + MEASURED):
        if iteration == WARM_UP:
            clock.seconds.clear()
        with torch.inference_mode():
            for _ in range(ppo.steps):
                with clock.part("policies act"):
                    actions = ppo.act(seen)
                with clock.part("simulator"):
                    seen, reward, done, extras = sim.step(actions)
                with clock.part("policies store"):
                    ppo.remember(seen, reward, done, extras["time_outs"])
        with clock.part("learning"):
            ppo.learn(seen)
    parts = {name: 1000 * total / MEASURED for name, total in clock.seconds.items()}
    whole = sum(parts.values())
    memory = torch.cuda.max_memory_allocated() / 2**30
    detail = "  ".join(f"{name} {value:.0f}" for name, value in parts.items())
    return (f"{policies:3d} policies {cars:6d} cars: {whole:6.0f} ms per iteration, "
            f"{whole / policies:5.0f} per policy | {detail} | torch {memory:.1f} GB")


if __name__ == "__main__":
    with ProcessPoolExecutor(1, get_context("spawn"), max_tasks_per_child=1) as pool:
        for line in pool.map(profile, POLICIES):
            print(line, flush=True)
