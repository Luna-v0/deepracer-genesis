"""The learned correction on top of the rule that knows the delay, instead of plain pure pursuit."""

from __future__ import annotations

from pathlib import Path

from experiments.configs.delay_aware_pursuit import ARM
from experiments.configs.retrain_sent_commands import CAR
from experiments.configs.retrain_sent_commands import SMALL
from experiments.configs.retrain_sent_commands import TESTS
from experiments.delay_aware_pursuit import DelayAwarePursuit
from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun

# Best on the training tracks, logs/delay_aware_pursuit_finer and _longer_delay.
RULES = {
    1.0: DelayAwarePursuit(waypoint=1, gain=1.75, speed=1.0, delay_s=0.18),
    1.5: DelayAwarePursuit(waypoint=1, gain=1.5, speed=1.5, delay_s=0.24),
    2.0: DelayAwarePursuit(waypoint=1, gain=1.25, speed=2.0, delay_s=0.24),
}
OUT = Path("logs/mindr43")
PARALLEL = 10


def run(speed: float, seed: int) -> MindrRun:
    """Describes one training.

    Args:
        speed: Speed cap in m/s, a key of ``RULES``.
        seed: Training seed, 0 to 9.
    """
    return MindrRun(ARM, CAR, seed, OUT, speed=speed, entropy=0.001, tests=TESTS,
                    true_critic=True, base=RULES[speed], correction_size=SMALL)


RUNS = [run(speed, seed) for seed in range(5) for speed in (1.5, 2.0)]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)
