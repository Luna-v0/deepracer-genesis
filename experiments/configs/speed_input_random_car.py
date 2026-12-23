"""Does an imperfect speed reading help once cars are random and commands arrive late?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr12")
TESTS = ("held_fresh", "train_fresh", "held_full_dr_fresh")  # own car twice, then no delay
PARALLEL = 1  # one GPU


def gpu_run(arm: str, speed: float, seed: int) -> MindrRun:
    return MindrRun(arm, CAR, seed, OUT, speed, entropy=0.001, tests=TESTS, backend="gpu")


# The partner without a speed input at 1.0 m/s: logs/mindr8 and logs/mindr11/spread_1.0.
SPEED_INPUT = [gpu_run("F-cam-speed", 1.0, seed) for seed in range(10)]
FASTER = [
    gpu_run(arm, 1.5, seed) for seed in range(5) for arm in ("F-cam-speed", "F-cam-noisy")
]

if __name__ == "__main__":
    run_batch(SPEED_INPUT + FASTER, PARALLEL)
