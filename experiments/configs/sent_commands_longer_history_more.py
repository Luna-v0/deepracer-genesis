"""Seeds 5-9 of ``sent_commands_longer_history``."""

from __future__ import annotations

from dataclasses import replace

from experiments.configs.retrain_sent_commands import runs
from experiments.configs.sent_commands_longer_history import ARM
from experiments.configs.sent_commands_longer_history import OUT
from experiments.mindr_batch import run_batch

PARALLEL = 6
RUNS = [replace(run, arm=ARM, out=OUT / run.out.name) for run in runs(range(5, 10))]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)
