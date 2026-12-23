"""Camera-like inputs with camera-sized errors, on fully random cars without and with a long delay."""

from __future__ import annotations

from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

OUT = Path("logs/mindr8")
CARS = ("allDRwidedelay", "allDR")  # 60-180 ms command delay, then no delay
SEEDS = range(5)
PARALLEL = 4

RUNS = [
    MindrRun(arm="F-cam-noisy", plant=car, seed_index=seed, out=OUT, entropy=0.001)
    for car in CARS
    for seed in SEEDS
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)
