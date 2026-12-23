"""Which random car property costs the most, one at a time, with the critic that sees the truth?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

OUT = Path("logs/mindr20")
TESTS = ("held_fresh", "train_fresh", "held_full_dr_widedelay_fresh")  # own car twice, then all
PARALLEL = 5

# "fixed" has no random property; "allDR" has all of them but the delay (60-180 ms).
PIECES = ("fixed", "pullDR", "gainDR", "throttleDR", "widedelayDR", "allDR")
# All pieces and the delay together: logs/mindr14.
RUNS = [
    MindrRun("F-cam-noisy", piece, seed, OUT, entropy=0.001, tests=TESTS, true_critic=True)
    for piece in PIECES
    for seed in range(5)
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)
