"""Do four remembered commands, enough to cover the whole delay, beat two?"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from experiments.configs.retrain_sent_commands import runs
from experiments.mindr_batch import run_batch

ARM = "F-cam-lasting-sent4"
OUT = Path("logs/mindr38")
PARALLEL = 10
# Partners with two remembered commands: logs/mindr37.
RUNS = [replace(run, arm=ARM, out=OUT / run.out.name) for run in runs(range(5))]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)
