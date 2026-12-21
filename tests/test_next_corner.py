"""Next-corner geometry: the opt-in look-ahead channels of ClassicFeatures.

Pins the table build (``_next_corner_tables``) on synthetic curvature so the
corner definition cannot drift silently, and the env-side query on a real
shipped track so the forward/reverse and approach/inside behaviour is checked
against the tables rather than a re-implementation.
"""

import numpy as np
import torch

from deepracer_genesis.envs.track import (
    CORNER_DIST_CAP_M,
    CORNER_MIN_RADIUS_M,
    MultiTrack,
    _next_corner_tables,
)


def _tables(curvature, spacing=1.0, cap=CORNER_DIST_CAP_M):
    k = np.asarray(curvature, dtype=float)
    cum = np.arange(len(k), dtype=float) * spacing
    return _next_corner_tables(k, cum, len(k) * spacing,
                               min_radius_m=1.0, cap_m=cap)


def test_no_corner_saturates_and_zero_curvature():
    dist_fwd, kappa_fwd, dist_rev, kappa_rev = _tables(np.zeros(10))
    assert np.all(dist_fwd == CORNER_DIST_CAP_M)
    assert np.all(dist_rev == CORNER_DIST_CAP_M)
    assert np.all(kappa_fwd == 0.0) and np.all(kappa_rev == 0.0)


def test_one_run_approach_inside_and_apex():
    k = np.zeros(10)
    k[4:7] = [1.0, 1.4, 1.1]                     # a 3-waypoint corner, apex 1.4
    dist_fwd, kappa_fwd, dist_rev, kappa_rev = _tables(k)
    # approach: 1 m per waypoint, 0 once inside the corner
    assert np.allclose(dist_fwd[1:5], [3, 2, 1, 0])
    assert np.allclose(dist_fwd[5:7], 0.0)
    # past it, the next corner is the same one a lap later
    assert dist_fwd[7] == 7.0 and dist_fwd[9] == 5.0
    # the apex is what the channel reports, wherever you look from
    assert np.allclose(kappa_fwd[0:7], 1.4)
    # reverse driving approaches the same run from behind
    assert np.allclose(dist_rev[7:], [1.0, 2.0, 3.0])
    assert np.allclose(kappa_rev, 1.4)


def test_curvature_below_threshold_is_not_a_corner():
    k = np.full(10, 1.0 / CORNER_MIN_RADIUS_M * 0.99)
    dist_fwd, kappa_fwd, _, _ = _tables(k)
    assert np.all(dist_fwd == CORNER_DIST_CAP_M) and np.all(kappa_fwd == 0.0)


def test_wraparound_run_is_one_corner():
    k = np.zeros(10)
    k[[0, 9]] = -1.2                              # cyclic contiguous run
    dist_fwd, kappa_fwd, dist_rev, _ = _tables(k)
    assert dist_fwd[8] == 1.0 and dist_rev[1] == 1.0
    # the far side saturates at the cap instead of reporting the true arclength
    assert dist_fwd[1] == CORNER_DIST_CAP_M and dist_rev[8] == CORNER_DIST_CAP_M
    assert kappa_fwd[8] == -1.2 and kappa_fwd[0] == -1.2
    assert np.allclose(kappa_fwd[[0, 9]], -1.2)   # apex is the run's own peak


def test_real_track_query_matches_tables_both_directions():
    tracks = MultiTrack(["Canada_Training"], 8, "cpu")
    track = tracks.tracks[0]
    progress = torch.linspace(0.0, float(track.total_len) - 1e-3, 8)
    dist, kappa = tracks.next_corner_ahead(progress)
    assert dist.shape == (8,) and kappa.shape == (8,)
    assert torch.all(dist >= 0) and torch.all(dist <= CORNER_DIST_CAP_M)
    # independent lookup: nearest waypoint at/behind the query, read its table
    cum = track.cum_len
    idx = (torch.searchsorted(cum, progress) - 1).clamp(min=0)
    along = progress - cum[idx]
    want = (track.corner_dist_fwd[idx] - along).clamp(min=0.0,
                                                      max=CORNER_DIST_CAP_M)
    assert torch.allclose(dist, want, atol=1e-5)
    assert torch.allclose(kappa, track.corner_kappa_fwd[idx], atol=1e-6)
    # a reversed view reads the reverse table and flips the curvature sign
    rev_d, rev_k = tracks.next_corner_ahead(progress, dir_sign=torch.full((8,), -1.0))
    assert torch.allclose(rev_d, (track.corner_dist_rev[idx] + along).clamp(
        min=0.0, max=CORNER_DIST_CAP_M), atol=1e-5)
    assert torch.allclose(rev_k, -track.corner_kappa_rev[idx], atol=1e-6)
