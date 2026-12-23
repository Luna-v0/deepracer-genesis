"""Seeds 5-9 of ``retrain_sent_commands``."""

from __future__ import annotations

from experiments.configs.retrain_sent_commands import runs
from experiments.mindr_batch import run_batch

PARALLEL = 10

if __name__ == "__main__":
    run_batch(runs(range(5, 10)), PARALLEL)
