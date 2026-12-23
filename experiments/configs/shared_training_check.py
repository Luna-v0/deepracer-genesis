"""Do policies that share one GPU simulator drive as well as policies trained alone?"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from experiments.configs.retrain_sent_commands import small_correction
from experiments.shared_training import train_then_test

SPEED = 1.5
PARALLEL = 4  # tests at once
# Trained alone on the CPU: logs/mindr38/correction_0.2, ten seeds.
RUNS = [
    replace(small_correction(SPEED, seed), arm="F-cam-lasting-sent4", out=Path("logs/mindr44"))
    for seed in range(10)
]

if __name__ == "__main__":
    train_then_test(RUNS, PARALLEL)
