"""The local-window half width: robust by construction, identical on shipped routes.

Follow-up to the 2026-11-15 physical-width fix: the whole-polyline minimum is
correct on every shipped route but could pick a different stretch of road on a
track whose borders come near each other. These tests pin (1) bit-identity of the
new default with the applied definition on all shipped routes, (2) the local
definition against independent references on a synthetic corner and on China,
and (3) the robustness property on a synthetic self-approaching road. GPU-free.
"""

import math
import os

import numpy as np
import pytest
import torch

from deepracer_genesis import ASSETS_DIR
from deepracer_genesis.envs.track import (LOCAL_WIDTH_WINDOW, TRACKS, Track,
                                          load_route, route_half_width,
                                          route_half_width_local)

EVAL_TRACKS = ("reinvent_base", "Oval_track", "Mexico_track", "China_track",
               "reInvent2019_track", "2022_summit_speedway", "caecer_loop",
               "Bowtie_track", "New_York_Track", "thunder_hill_open",
               "arctic_open", "Canada_Training", "red_star_open", "H_track")


def _route(name):
    return load_route(os.path.join(ASSETS_DIR, TRACKS[name][1]))


def _seg_dist(p, a, b):
    """Independent point-to-segment distance (clamped projection)."""
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t * ab))


def _local_reference(w, window):
    """Per-waypoint loop over the windowed border segments, both sides averaged."""
    c, inner, outer = w[:, 0:2], w[:, 2:4], w[:, 4:6]
    W = len(c)
    out = np.empty(W)
    for i in range(W):
        def side(poly):
            return min(_seg_dist(c[i], poly[j % W], poly[(j + 1) % W])
                       for j in range(i - window, i + window + 1))
        out[i] = 0.5 * (side(inner) + side(outer))
    return out


@pytest.mark.parametrize("name", EVAL_TRACKS)
def test_local_default_is_bit_identical_to_the_applied_definition(name):
    t = Track(name, torch.device("cpu"))
    assert torch.equal(t.half_width, t.half_width_true)
    assert torch.equal(t.half_width_term, t.half_width_true)
    w = _route(name)
    assert np.array_equal(route_half_width_local(w), route_half_width(w))


def test_local_default_is_bit_identical_on_every_registered_route():
    for name, (_, route_rel, _) in TRACKS.items():
        w = load_route(os.path.join(ASSETS_DIR, route_rel))
        assert np.array_equal(route_half_width_local(w), route_half_width(w)), name


@pytest.mark.parametrize("name", ("China_track", "red_star_open", "Bowtie_track"))
def test_window_none_is_exactly_the_whole_polyline_definition(name):
    t = Track(name, torch.device("cpu"), width_window=None)
    assert torch.equal(t.half_width, t.half_width_true)
    assert torch.equal(t.half_width_local, t.half_width_true)


def _square_corner_route(side=4.0, step=0.05, half=0.33):
    """Synthetic 90-degree-corner loop: a square with index-aligned borders.

    Borders sit on each waypoint's outgoing-segment normal, so at a corner the
    border polyline cuts the chord and the raw nearest-point distance dips —
    the same tight-bend fold the shipped red_star_open shows.
    """
    pts = []
    corners = [(0.0, 0.0), (side, 0.0), (side, side), (0.0, side)]
    for k in range(4):
        a, b = np.array(corners[k]), np.array(corners[(k + 1) % 4])
        n = int(round(np.linalg.norm(b - a) / step))
        for j in range(n):
            pts.append(a + (b - a) * j / n)
    c = np.array(pts)
    nxt = np.roll(c, -1, axis=0)
    tan = nxt - c
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    normal = np.stack([-tan[:, 1], tan[:, 0]], axis=1)
    return np.concatenate([c, c + half * normal, c - half * normal],
                          axis=1).astype(np.float32)


def test_synthetic_corner_local_width_matches_the_independent_reference():
    from deepracer_genesis.envs.track import _np_local_polyline_dist
    w = _square_corner_route()
    W = len(w)
    raw_lib = 0.5 * (_np_local_polyline_dist(w[:, 0:2], w[:, 2:4], LOCAL_WIDTH_WINDOW)
                     + _np_local_polyline_dist(w[:, 0:2], w[:, 4:6], LOCAL_WIDTH_WINDOW))
    assert np.allclose(raw_lib, _local_reference(w, LOCAL_WIDTH_WINDOW), atol=1e-12)
    # the corner chord folds the border across the centreline: a genuine tight-bend
    # dip, like red_star_open's; the same +/-2 repair applies to both definitions
    assert raw_lib.min() < 0.30
    repaired = route_half_width_local(w)
    # the repair is the same +/-2 window maximum on both definitions
    assert np.array_equal(repaired, np.maximum.reduce([np.roll(raw_lib, k)
                                                       for k in range(-2, 3)]))
    # this synthetic fold is more degenerate than any shipped route (the border
    # crosses the centreline), so a far-index segment can be physically near and
    # local >= global rather than equal; locality never shrinks the width
    assert np.all(repaired >= route_half_width(w) - 1e-12)
    # mid-straight, at least 16 waypoints from every corner (the chord fold dips
    # for ~13 waypoints on each side of a corner), the true width holds
    mid = np.concatenate([np.arange(80 * k + 16, 80 * k + 64) for k in range(4)])
    assert np.allclose(repaired[mid], 0.33, atol=1e-5)
    assert W == 320


def test_synthetic_circle_local_width_is_the_constant_width():
    from test_tracks import _circle_route
    w = _circle_route(48, 2.0)
    assert np.allclose(route_half_width_local(w), 0.2, atol=1e-3)
    assert np.array_equal(route_half_width_local(w), route_half_width(w))


def test_china_local_width_matches_the_raycast_reference():
    """Independent ground truth: cast the centreline normal at the border."""
    w = torch.tensor(_route("China_track"), dtype=torch.float64)
    c, inner, outer = w[:, 0:2], w[:, 2:4], w[:, 4:6]
    nxt = torch.roll(c, -1, dims=0)
    tangent = nxt - c
    tangent = tangent / tangent.norm(dim=1, keepdim=True)
    normal = torch.stack([-tangent[:, 1], tangent[:, 0]], 1)

    def ray_hit(origin, direction, poly):
        a = poly
        e = torch.roll(poly, -1, dims=0) - a
        den = direction[0] * (-e[:, 1]) - direction[1] * (-e[:, 0])
        ok = den.abs() > 1e-12
        ao = a - origin
        t = (ao[:, 0] * (-e[:, 1]) - ao[:, 1] * (-e[:, 0])) / torch.where(ok, den, torch.ones_like(den))
        s = (direction[0] * ao[:, 1] - direction[1] * ao[:, 0]) / torch.where(ok, den, torch.ones_like(den))
        hit = ok & (t > 1e-9) & (s >= -1e-9) & (s <= 1 + 1e-9)
        t = torch.where(hit, t, torch.full_like(t, float("inf")))
        return t.min()

    rayc = torch.tensor([0.5 * (ray_hit(c[i], normal[i], inner) + ray_hit(c[i], -normal[i], outer))
                         for i in range(len(c))])
    t = Track("China_track", torch.device("cpu"))
    keep = ~torch.isinf(rayc)
    assert keep.float().mean() > 0.9
    interior = torch.zeros_like(keep)
    interior[5:-5] = True
    sel = keep & interior
    assert (rayc[sel] - t.half_width_local.double()[sel]).abs().max() < 0.01
    assert abs(float(rayc[keep].median()) - float(t.half_width_local.median())) < 0.01


def _approaching_arms_route(half=0.5, gap=0.3, n=100, step=0.1):
    """Out-and-back road whose two arms pass closer than the road width.

    The whole-polyline minimum sees the other arm's border and under-reports the
    width; the local window (far smaller than the ~n-index arm separation) must
    not. Borders are index-aligned, as in the shipped routes.
    """
    c = np.concatenate([np.stack([step * np.arange(n), np.zeros(n)], axis=1),
                        np.stack([step * np.arange(n)[::-1], np.full(n, gap)], axis=1)])
    yaw = np.concatenate([np.zeros(n), np.full(n, math.pi)])
    normal = np.stack([-np.sin(yaw), np.cos(yaw)], axis=1)
    return np.concatenate([c, c + half * normal, c - half * normal],
                          axis=1).astype(np.float32)


def test_local_window_excludes_a_far_approaching_arm():
    w = _approaching_arms_route()
    glob = route_half_width(w)
    local = route_half_width_local(w)
    mid = slice(20, 80)                      # well inside the outbound straight
    assert np.allclose(local[mid], 0.5, atol=1e-6)
    assert glob[mid].max() < 0.36            # the other arm steals the minimum
    assert (local[mid] - glob[mid]).min() > 0.1
    # the numpy and torch paths agree on the synthetic road too
    center = torch.tensor(w[:, 0:2])
    inner, outer = torch.tensor(w[:, 2:4]), torch.tensor(w[:, 4:6])
    from deepracer_genesis.envs.track import _local_side_dist, _point_polyline_dist
    torch_local = 0.5 * (_local_side_dist(center, inner, LOCAL_WIDTH_WINDOW)
                         + _local_side_dist(center, outer, LOCAL_WIDTH_WINDOW))
    assert torch.allclose(torch_local[mid], torch.tensor(local[mid]), atol=1e-6)
    assert (0.5 * (_point_polyline_dist(center, inner)
                   + _point_polyline_dist(center, outer)))[mid].max() < 0.36
