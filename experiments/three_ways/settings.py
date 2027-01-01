"""What the three ways of learning share: task, length, stop rule, seeds and folders.

Question, rule and limits: reports/2026-12-29_three_ways_basic/DESIGN.md.
"""

from __future__ import annotations

from pathlib import Path

from experiments.named_sets.settings import BASIC
from experiments.named_sets.settings import LONG_UPDATES
from experiments.three_ways.stopping import StopRule

HERE = Path(__file__).resolve().parents[2]
OUT = Path("logs/three_ways")  # below the folder where the program starts
RANDOM_SET = BASIC  # our car; only start and direction are random
LIMIT = 2.0  # m/s
SEEDS = tuple(range(8))
ROUND_STEPS = 24 * 256  # driving steps of one update of the policies with road values
CHECKS = 10  # at most, so every method trains at most LONG_UPDATES of these rounds
STEPS_PER_CHECK = LONG_UPDATES // CHECKS * ROUND_STEPS  # 0.66 million
MOST_STEPS = CHECKS * STEPS_PER_CHECK  # 6.64 million
# Two laps on each of the 47 training tracks; the deciding test has other starts.
CHECK_SEEDS = (20261225, 20261229)
STOP = StopRule(least=5, patience=3, new_best=0.02)
TEACHERS = OUT / "teachers"
POLICIES = OUT / "two_part"
READERS = HERE.parent / "feature-match-network/logs/three_ways/readers"
BY_REWARD, COPY, TWO_PART = "by_reward", "copy", "two_part"
WAYS = (BY_REWARD, COPY, TWO_PART)


def reader_file(seed: int) -> Path:
    """Names the network that reads the road for the two-part driver of one seed."""
    return READERS / f"shape_s{seed}/perception.pt"
