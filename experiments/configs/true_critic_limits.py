"""With the critic that sees the truth: does longer training help, and does 2.0 m/s work?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr18")
TESTS = ("held_fresh", "train_fresh")
PARALLEL = 10

# Partner with 360 iterations: logs/mindr16.
LONGER = [
    MindrRun("F-cam-noisy", CAR, seed, OUT / "longer", speed=1.5, iterations=720, entropy=0.001,
             tests=TESTS, true_critic=True)
    for seed in range(10)
]
# Upper limit: the policy itself knows the true road and motion.
TRUE_INPUTS = [
    MindrRun("F-full", CAR, seed, OUT / "true_inputs", speed=1.5, entropy=0.001, tests=TESTS)
    for seed in range(5)
]
FASTER = [
    MindrRun("F-cam-noisy", CAR, seed, OUT / f"critic_true_{truth}", speed=2.0, entropy=0.001,
             tests=TESTS, true_critic=truth)
    for seed in range(5)
    for truth in (True, False)
]

if __name__ == "__main__":
    run_batch(LONGER + TRUE_INPUTS + FASTER, PARALLEL)
