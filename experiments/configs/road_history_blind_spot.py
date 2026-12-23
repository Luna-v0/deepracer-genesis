"""Does showing the last road readings help in the blind spot? The partner of the GRU test (Q19).

Sony's table tennis robot Ace has no recurrent network: it reads its last 15 measurements.
"""

from __future__ import annotations

from pathlib import Path

from experiments.configs.gru_blind_spot import run
from experiments.mindr_batch import run_batch

OUT = Path("logs/mindr41")
PARALLEL = 10
ARMS = ("F-cam-blind-sent+5", "F-cam-blind-sent+15")  # readings, 70 ms apart
RUNS = [run("road_history", arm, seed, out=OUT) for seed in range(5) for arm in ARMS]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)
