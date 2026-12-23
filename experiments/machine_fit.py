"""How many policies should train together on this machine? Measures speed and memory."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
from json import dumps
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import torch

from deepracer_genesis.seeding import seed_everything
from experiments.camera_motion_features import register
from experiments.mindr_train import describe
from experiments.mindr_train import training_sim
from experiments.shared_training import GIB
from experiments.shared_training import drive_and_remember
from experiments.shared_training import own_runner
from experiments.stacked_ppo import StackedPpo

if TYPE_CHECKING:
    from experiments.mindr_train import MindrRun

WARM_UP, MEASURED = 4, 12  # PPO iterations


@dataclass(frozen=True)
class Limits:
    """What the search must respect.

    Attributes:
        spare_gpu: Share of the GPU memory that must stay free.
        spare_ram_gb: RAM that must stay free, in GB.
        worth_it: A larger group must be this much faster per policy, for example 0.05.
    """

    spare_gpu: float = 0.15
    spare_ram_gb: float = 4.0
    worth_it: float = 0.05


@dataclass(frozen=True)
class Measurement:
    """What one group size needs.

    Attributes:
        policies: How many policies trained together.
        ms_per_policy: Milliseconds per PPO iteration and policy.
        gpu_gb: GPU memory that the whole program used.
        gpu_free_gb: GPU memory left for everything else.
        ram_gb: RAM of the program.
        ram_free_gb: RAM left for everything else.
    """

    policies: int
    ms_per_policy: float
    gpu_gb: float
    gpu_free_gb: float
    ram_gb: float
    ram_free_gb: float


def memory_line(file: str, name: str) -> float:
    """Reads one line such as ``VmRSS: 123 kB`` from a Linux status file, in GB."""
    for line in Path(file).read_text().splitlines():
        if line.startswith(f"{name}:"):
            return int(line.split()[1]) * 1024 / GIB
    raise ValueError(f"{file} has no {name}")


def measure(run: MindrRun, policies: int) -> Measurement:
    """Trains a few iterations with one group size.

    Args:
        run: What to train; every policy gets these settings.
        policies: How many policies share the simulator.
    """
    register()
    free_before = torch.cuda.mem_get_info()[0]
    training, _ = describe(run, run.plant)
    seed_everything(training.seed)
    env = replace(training.env, num_envs=training.env.num_envs * policies)
    sim = training_sim(run, replace(training, env=env))
    runners = [own_runner(run, sim, slice(place, None, policies)) for place in range(policies)]
    ppo = StackedPpo([runner.alg for runner in runners])
    seen = sim.get_observations()
    for iteration in range(WARM_UP + MEASURED):
        if iteration == WARM_UP:
            torch.cuda.synchronize()
            started = perf_counter()
        seen = drive_and_remember(sim, ppo, seen)
        ppo.learn(seen)
    torch.cuda.synchronize()
    seconds = (perf_counter() - started) / MEASURED
    free = torch.cuda.mem_get_info()[0]  # PyTorch keeps its peak, so this is the lowest
    return Measurement(
        policies=policies,
        ms_per_policy=1000 * seconds / policies,
        gpu_gb=(free_before - free) / GIB,
        gpu_free_gb=free / GIB,
        ram_gb=memory_line("/proc/self/status", "VmRSS"),
        ram_free_gb=memory_line("/proc/meminfo", "MemAvailable"),
    )


def expected(done: Sequence[Measurement], policies: int) -> tuple[float, float]:
    """Predicts the free memory of a larger group from the last two sizes, on a straight line.

    Args:
        done: Measurements so far, at least two, smallest group first.
        policies: The larger group.

    Returns:
        Free GPU memory and free RAM in GB.
    """
    before, last = done[-2:]
    steps = (policies - last.policies) / (last.policies - before.policies)
    gpu = last.gpu_free_gb - steps * max(0.0, last.gpu_gb - before.gpu_gb)
    ram = last.ram_free_gb - steps * max(0.0, last.ram_gb - before.ram_gb)
    return gpu, ram


def best_size(done: Sequence[Measurement], worth_it: float) -> int:
    """Picks the smallest group that is almost as fast per policy as the fastest one."""
    fastest = min(entry.ms_per_policy for entry in done)
    return next(e.policies for e in done if e.ms_per_policy <= fastest * (1 + worth_it))


def find_best_size(run: MindrRun, sizes: Sequence[int], limits: Limits, out: Path) -> int:
    """Tries larger and larger groups, and never one that should not fit.

    Args:
        run: What to train; every policy gets these settings.
        sizes: Group sizes to try, smallest first.
        limits: Memory to leave free, and what counts as faster.
        out: File for the measurements.

    Returns:
        How many policies to train together.
    """
    total = torch.cuda.mem_get_info()[1] / GIB
    done: list[Measurement] = []
    for policies in sizes:
        if len(done) >= 2:
            gpu, ram = expected(done, policies)
            if gpu < limits.spare_gpu * total or ram < limits.spare_ram_gb:
                print(f"{policies} policies would leave {gpu:.1f} GB on the GPU and {ram:.1f} GB "
                      "of RAM: not tried", flush=True)
                break
            if done[-1].ms_per_policy > done[-2].ms_per_policy * (1 - limits.worth_it):
                break
        with ProcessPoolExecutor(1, get_context("spawn")) as pool:
            done.append(pool.submit(measure, run, policies).result())
        print(done[-1], flush=True)
    best = best_size(done, limits.worth_it)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dumps({"best": best, "sizes": [asdict(entry) for entry in done]}, indent=1))
    return best
