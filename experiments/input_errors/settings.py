"""Settings of the study. Question, measure and rules: reports/2026-12-30_input_errors_ladder."""

from __future__ import annotations

from pathlib import Path

from experiments.delay_aware_pursuit import DelayAwarePursuit
from experiments.named_sets.settings import BASIC
from experiments.named_sets.settings import DYNAMICS
from experiments.named_sets.settings import DYNAMICS_SMALL
from experiments.pull_estimate import OffsetIntegralPursuit

HERE = Path(__file__).resolve().parents[2]
OUT = HERE / "logs/input_errors"
# Errors of camera networks with the right mount, plain look, on tracks they never saw.
NETWORK_ERRORS = HERE / "logs/speed_step/recorded_errors/shape.npz"
# Errors of other networks on FULL pictures (painted look, colours, blur), on DYNAMICS cars.
FULL_ERRORS = HERE / "logs/full_pictures/recorded_errors/shape.npz"
GROSS_FORMS = OUT / "gross/errors"  # the same errors with and without their gross moments

VALUES = "shape"
LIMIT = 2.0  # m/s
SEEDS = range(10)

# The ladder: size 1 is the standard deviation of the network's own errors.
SIZES = (0.5, 1.0, 1.5, 2.0, 3.0)
EVERY_DECISION, WHOLE_LAP, HALF = 0.0, 1.0, 0.5  # share of laps whose error stays constant

# Test cars. A new seed, because the simple rule was tuned on the older test cars.
CARS_SEED = 20261230
TRAINING_CARS = 8  # per track, 376 in all; they decide
UNSEEN_CARS = 8  # per track, 96 in all; only reported
MOST_CARS = 16_000  # in one simulator

TRAINED_SIZES = (0, 1, 2)  # of the policies that train with Gaussian errors
LARGEST_SIZE = 3  # of the policies that train with a random size in every lap
SMOOTH_SIZE = 2.0  # of the made-up errors in the smoothness term
SMOOTH_WEIGHTS = (1.0, 10.0)  # from the short check, configs/input_errors_smooth_weights.py

# The simple rule as it was tuned before on each kind of cars, with older recorded errors.
RULES = {
    BASIC.name: OffsetIntegralPursuit(DelayAwarePursuit(1, 1.25, LIMIT, 0.18), 0.0, 6.0),
    DYNAMICS_SMALL.name: OffsetIntegralPursuit(DelayAwarePursuit(1, 1.0, LIMIT, 0.24), 0.0, 6.0),
    DYNAMICS.name: OffsetIntegralPursuit(DelayAwarePursuit(1, 1.25, LIMIT, 0.18), 2.0, 6.0),
}

# Gross moments of the FULL errors: one value is off by more than this many standard deviations of
# size 2. So many decisions before and after belong to them.
GROSS_SPREADS, GROSS_MARGIN = 3.0, 2
GROSS_SEED = 20261231  # of the places of the other runs that are taken out

# Training with the gross mistakes of the camera networks, placed by the bend of the road.
# Plan and rule: reports/2026-12-31_policy_with_gross_mistakes/DESIGN.md.
MISTAKES = HERE / "logs/mistakes"
CHAIN_ERRORS = HERE.parents[1] / "raw_results/whole_chain_2026-12-31/drives/long_net/errors"
GROUPS = (0, 1, 2, 3)  # of tracks; each has one network of 45,000 steps that never saw them
TURN_LIMITS = (10.0, 30.0, 60.0, 90.0)  # degrees over the next 2 m; between them five ranges
