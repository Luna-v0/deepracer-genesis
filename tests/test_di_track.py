"""Regression tests for the DI track (the work's printed Oval) in the catalog.

The DI track is built by scripts/build_di_track.py from the measured design
geometry (0.66 m lane, R 0.74 m corners, straights 2.17 m and 1.08 m). These
tests pin its registration and physical scale so a rebuild cannot silently
drift from the printed design.
"""

from __future__ import annotations

import math

import pytest

from deepracer_genesis import tracks

# Measured design geometry (metres), 2026-11-09 report.
LONG_STRAIGHT_M = 2.17
SHORT_STRAIGHT_M = 1.08
CORNER_RADIUS_M = 0.74
ROAD_WIDTH_M = 0.66


@pytest.mark.skipif(not tracks.exists("di_track"),
                    reason="di_track asset not built; run scripts/build_di_track.py")
def test_di_track_registered_as_generated() -> None:
    """The DI track is discoverable on import and flagged generated."""
    assert "di_track" in tracks.generated()
    assert tracks.info("di_track").source == "generated"


@pytest.mark.skipif(not tracks.exists("di_track"),
                    reason="di_track asset not built; run scripts/build_di_track.py")
def test_di_track_physical_scale() -> None:
    """Length, lane width and closure match the printed design."""
    info = tracks.info("di_track")
    analytic = 2 * (LONG_STRAIGHT_M + SHORT_STRAIGHT_M) + 2 * math.pi * CORNER_RADIUS_M
    assert info.length_m == pytest.approx(analytic, abs=0.05)
    assert info.avg_width_m == pytest.approx(ROAD_WIDTH_M, abs=0.02)
    assert info.closed is True
    assert info.num_waypoints >= 100


@pytest.mark.skipif(not tracks.exists("di_track"),
                    reason="di_track asset not built; run scripts/build_di_track.py")
def test_di_track_distinct_from_simulated_oval() -> None:
    """The DI track is markedly shorter than the official Oval_track.

    Lane width is not compared: route_half_width measures border-to-centre
    distance, which differs between the two route encodings (the official
    Oval_track's 0.71 m line-centre width reads ~0.61 m by this metric).
    """
    di = tracks.info("di_track")
    if tracks.exists("Oval_track"):
        oval = tracks.info("Oval_track")
        assert di.length_m < 0.7 * oval.length_m