"""The whole command with the usual large exploration, with the commands that were sent."""

from __future__ import annotations

from experiments.configs.retrain_sent_commands import RULE
from experiments.configs.retrain_sent_commands import run
from experiments.mindr_batch import run_batch

PARALLEL = 1  # one GPU
RUNS = [run("whole", speed, seed, backend="gpu") for speed in RULE for seed in range(5)]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)
