"""Do 40 policies trained in one simulator drive as well as policies trained alone?"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from experiments.configs.shared_training_check import RUNS
from experiments.shared_training import train_then_test

FORTY = [replace(RUNS[0], seed_index=seed, out=Path("logs/mindr45")) for seed in range(40)]

if __name__ == "__main__":
    train_then_test(FORTY)
    print("ALL END", flush=True)
