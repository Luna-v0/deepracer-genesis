"""Five more seeds of ``sent_commands_faster``, trained on a GPU."""

from __future__ import annotations

from dataclasses import replace

from experiments.configs.sent_commands_faster import runs
from experiments.mindr_batch import run_batch

PARALLEL = 2  # both share one GPU
RUNS = [replace(entry, backend="gpu") for entry in runs(range(5, 10))]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)
