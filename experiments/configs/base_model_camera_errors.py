"""Does the base model reach 99 % from camera inputs with errors, without a speed input?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

OUT = Path("logs/mindr19")
PARALLEL = 4

# Partner with an imperfect speed input: logs/mindr15/base, 99 % or more in all five seeds.
RUNS = [
    MindrRun("F-cam-noisy", "fixed", seed, OUT / f"critic_true_{truth}", iterations=720,
             entropy=0.001, true_critic=truth)
    for truth in (True, False)
    for seed in range(5)
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)
