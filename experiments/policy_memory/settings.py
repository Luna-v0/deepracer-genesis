"""Settings of the memory study; plan and rule: reports/2027-01-01_policy_memory/DESIGN.md."""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).parents[2]
OUT = HERE / "logs/policy_memory"
ERRORS = OUT / "errors"

VALUES = "shape"
LIMIT = 2.0  # m/s
DECISIONS = 12  # of values and commands that the longest arm sees
SEQUENCE_STEPS = 24  # the GRU learns on all steps between two updates

# The recorded FULL drives: 20 policies x 2 networks x 2 cars on each track.
DRIVES = HERE.parent / "full-dr/logs/full_dr/drives/errors"
PLACES = Path.home() / ".cache/secret_scratch/memory_places"  # from the what-fails study's paths.py
POLICIES, LOOKS = 20, 4  # a look is one camera, with its colours, on one car
BIN_M = 0.1  # the errors are kept for every 0.1 m of road

CHECK_SEEDS = range(20, 25)
WANTED_CHANGES = (0.01, 0.02)  # per update; 0.01 is today's
SEEDS = range(20)
GROUP = 10  # policies that train in one simulator
LONGEST_FIRST_GROUP_MIN = 75  # the GRU's first group; if it needs more, the queue stops

TEST_CARS = 16  # per track and policy
CARS_SEED = 20270101
SHARES_SEED = 20270102  # which recorded drive each test car gets

LEAST_GAIN = 2.0  # points of clean laps
MOST_PRICE = 1.0  # points with exact values
CONFIDENCE = 0.975  # two comparisons
