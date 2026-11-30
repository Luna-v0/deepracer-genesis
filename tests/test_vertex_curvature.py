"""Vertex-centred curvature is opt-in; the default array stays bit-identical.

The legacy curvature divides the turn at vertex i+1 by segment i's length and
reports it for segment i (over-permissive where spacing varies). The 2026-11-15
follow-up adds the vertex-centred definition behind vertex_curvature=True; these
tests pin the default to the exact legacy array on every eval track and check the
opt-in against an independent per-vertex recomputation. GPU-free, no env builds.
"""

import math
import os

import numpy as np
import pytest
import torch

from deepracer_genesis import ASSETS_DIR
from deepracer_genesis.envs.track import TRACKS, MultiTrack, Track, load_route

EVAL_TRACKS = ("reinvent_base", "Oval_track", "Mexico_track", "China_track",
               "reInvent2019_track", "2022_summit_speedway", "caecer_loop",
               "Bowtie_track", "New_York_Track", "thunder_hill_open",
               "arctic_open", "Canada_Training", "red_star_open", "H_track")


def _route(name):
    return torch.tensor(load_route(os.path.join(ASSETS_DIR, TRACKS[name][1])),
                        dtype=torch.float32)


def _legacy_curvature(w):
    """The pre-follow-up formula, rewritten independently: turn(i+1)/len(i)."""
    c = w[:, 0:2]
    nxt = torch.roll(c, -1, dims=0)
    seg = nxt - c
    seg_len = seg.norm(dim=1).clamp(min=1e-6)
    tangent = seg / seg_len[:, None]
    yaw = torch.atan2(tangent[:, 1], tangent[:, 0])
    dyaw = torch.remainder(torch.roll(yaw, -1) - yaw + math.pi, 2 * math.pi) - math.pi
    return dyaw / seg_len


def _legacy_curvature_loop(w):
    """Independent float64 per-segment loop of the legacy definition."""
    c = w[:, 0:2].double().numpy()
    W = len(c)
    seg = np.array([np.linalg.norm(c[(i + 1) % W] - c[i]) for i in range(W)])
    yaw = np.array([math.atan2(c[(i + 1) % W, 1] - c[i, 1],
                               c[(i + 1) % W, 0] - c[i, 0]) for i in range(W)])
    out = np.empty(W)
    for i in range(W):
        dyaw = (yaw[(i + 1) % W] - yaw[i] + math.pi) % (2 * math.pi) - math.pi
        out[i] = dyaw / max(seg[i], 1e-6)
    return out


def _vertex_curvature_reference(w):
    """Independent per-vertex loop in float64: wrap(yaw[i]-yaw[i-1]) / mean seg."""
    c = w[:, 0:2].double().numpy()
    W = len(c)
    seg = np.array([np.linalg.norm(c[(i + 1) % W] - c[i]) for i in range(W)])
    yaw = np.array([math.atan2(c[(i + 1) % W, 1] - c[i, 1],
                               c[(i + 1) % W, 0] - c[i, 0]) for i in range(W)])
    out = np.empty(W)
    for i in range(W):
        dyaw = (yaw[i] - yaw[i - 1] + math.pi) % (2 * math.pi) - math.pi
        out[i] = dyaw / (0.5 * (seg[i - 1] + seg[i]))
    return out


@pytest.mark.parametrize("name", EVAL_TRACKS)
def test_default_curvature_is_bit_identical_to_the_legacy_formula(name):
    w = _route(name)
    default = Track(name, torch.device("cpu")).curvature
    explicit_off = Track(name, torch.device("cpu"), vertex_curvature=False).curvature
    assert torch.equal(default, explicit_off)
    assert torch.equal(default, _legacy_curvature(w))
    assert torch.allclose(default.double(), torch.tensor(_legacy_curvature_loop(w)),
                          atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("name", EVAL_TRACKS)
def test_optin_curvature_matches_the_independent_vertex_recomputation(name):
    w = _route(name)
    optin = Track(name, torch.device("cpu"), vertex_curvature=True).curvature
    ref = _vertex_curvature_reference(w)
    assert torch.allclose(optin.double(), torch.tensor(ref), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("name", EVAL_TRACKS)
def test_optin_curvature_is_finite_and_bounded(name):
    t = Track(name, torch.device("cpu"), vertex_curvature=True)
    assert torch.isfinite(t.curvature).all()
    assert float(t.curvature.abs().max()) < 20.0


def test_optin_changes_the_array_where_spacing_varies():
    # Mexico has strongly varying waypoint spacing: the two definitions must
    # differ there, or the flag would be a no-op.
    legacy = Track("Mexico_track", torch.device("cpu")).curvature
    optin = Track("Mexico_track", torch.device("cpu"), vertex_curvature=True).curvature
    assert not torch.equal(legacy, optin)
    assert float((legacy - optin).abs().max()) > 0.01


def test_uniform_circle_both_definitions_agree():
    from test_tracks import _circle_route
    w = torch.tensor(_circle_route(48, 2.0))
    legacy = _legacy_curvature(w)
    assert torch.allclose(legacy, torch.full_like(legacy, 0.5), atol=1e-3)
    # uniform spacing: turn(i+1)/len(i) == turn(i)/mean(len) up to the index shift
    c = w[:, 0:2]
    nxt = torch.roll(c, -1, dims=0)
    seg = (nxt - c).norm(dim=1)
    yaw = torch.atan2(nxt[:, 1] - c[:, 1], nxt[:, 0] - c[:, 0])
    dyaw_v = torch.remainder(yaw - torch.roll(yaw, 1) + math.pi, 2 * math.pi) - math.pi
    vertex = dyaw_v / (0.5 * (torch.roll(seg, 1) + seg))
    assert torch.allclose(legacy, vertex, atol=1e-5)


def test_multitrack_propagates_the_flags():
    dev = torch.device("cpu")
    names = ["China_track", "Oval_track"]
    default = MultiTrack(names, 4, dev)
    assert all(not t.vertex_curvature for t in default.tracks)
    optin = MultiTrack(names, 4, dev, vertex_curvature=True)
    assert all(t.vertex_curvature for t in optin.tracks)
    for v, t in enumerate(optin.tracks):
        n = t.n_wps
        assert torch.equal(optin.curvature[v, :n], t.curvature)
    nowin = MultiTrack(names, 4, dev, width_window=None)
    for t in nowin.tracks:
        assert torch.equal(t.half_width, t.half_width_true)
