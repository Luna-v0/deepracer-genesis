"""Finds how many policies this machine should train together. Takes a few minutes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from platform import node

from experiments.configs.shared_training_check import RUNS
from experiments.machine_fit import Limits
from experiments.machine_fit import find_best_size

RUN = replace(RUNS[0], backend="gpu")
SIZES = (5, 10, 20, 30, 40, 60, 80, 120)
LIMITS = Limits()
OUT = Path("logs/machine_fit") / f"{node()}.json"

if __name__ == "__main__":
    print("best:", find_best_size(RUN, SIZES, LIMITS, OUT), "policies together", flush=True)
