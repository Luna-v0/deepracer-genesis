"""Tests for the reachable speed band and the speed-cap guard."""

import math

import pytest

from deepracer_genesis.speed_band import (reachable_speed_band,
                                          validate_speed_cap)

ACTION_CFG = {"min_speed": 0.1, "max_speed": 4.0,
              "max_steering_deg": 30.0}


def test_band_shrinks_with_the_throttle_scale():
    """A smaller scale reaches a smaller top speed; the floor is the deadband."""
    wide = reachable_speed_band(ACTION_CFG, {"throttle_scale": 1.0,
                                             "throttle_deadband": 0.35})
    narrow = reachable_speed_band(ACTION_CFG, {"throttle_scale": 0.45,
                                               "throttle_deadband": 0.35})
    assert wide[1] > narrow[1]
    # The floor comes from the deadband, not from the scale: both bands stop
    # just above the throttle below which the car does not move at all.
    assert wide[0] == pytest.approx(narrow[0], abs=0.02)


def test_cap_inside_the_band_is_accepted():
    cfg = {"throttle_scale": 0.45, "throttle_deadband": 0.35}
    lo, hi = reachable_speed_band(ACTION_CFG, cfg)
    accepted = validate_speed_cap((lo + hi) / 2.0, ACTION_CFG, cfg)
    assert accepted == pytest.approx((lo + hi) / 2.0)


def test_cap_above_the_band_names_the_knob_to_change():
    cfg = {"throttle_scale": 0.45, "throttle_deadband": 0.35}
    with pytest.raises(ValueError, match="throttle_scale"):
        validate_speed_cap(2.5, ACTION_CFG, cfg)


def test_band_is_nan_when_nothing_is_reachable():
    lo, hi = reachable_speed_band(ACTION_CFG, {"throttle_scale": 0.01,
                                               "throttle_deadband": 0.35})
    assert math.isnan(lo) and math.isnan(hi)
    with pytest.raises(ValueError, match="no speed"):
        validate_speed_cap(1.0, ACTION_CFG,
                           {"throttle_scale": 0.01, "throttle_deadband": 0.35})
