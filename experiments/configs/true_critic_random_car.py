"""Does a critic that sees the truth in training give better or steadier policies?"""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/mindr14")
PARALLEL = 4

# Same runs with the normal critic: logs/mindr12 on LCC (F-cam-speed), and for F-cam-noisy
# logs/mindr8 (seeds 0-4) and logs/mindr11/spread_1.0 on LCC (seeds 5-9).
RUNS = [
    MindrRun(arm, CAR, seed, OUT, entropy=0.001, true_critic=True)
    for arm in ("F-cam-speed", "F-cam-noisy")
    for seed in range(10)
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)
