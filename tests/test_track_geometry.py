"""Road half width is the physical one, and the halt line reads it.

The 2026-11 road-width bug: ``half_width = 0.5*|outer[i] - inner[i]|`` is only
correct where the two border points of a route index sit on the normal through
the centre waypoint. In a corner they do not, so the formula reported the road
up to 2.5x too wide on 7 of the 14 eval tracks; the reward (centered, off_track),
the observation (lateral/half_width) and the termination all read it, so
policies learned that those corners were drivable and were then "bad" exactly
there when halts were counted at the real edge.

These tests pin the geometry itself (which no test did before) and the wiring
from the geometry into the halt rule. GPU-free: no Genesis, no env construction.
"""

import math
import os

import pytest
import torch

from deepracer_genesis import ASSETS_DIR
from deepracer_genesis.envs import mdp
from deepracer_genesis.envs.track import MultiTrack, Track, TRACKS, _point_polyline_dist

EVAL_TRACKS = ("reinvent_base", "Oval_track", "Mexico_track", "China_track",
               "reInvent2019_track", "2022_summit_speedway", "caecer_loop",
               "Bowtie_track", "New_York_Track", "thunder_hill_open",
               "arctic_open", "Canada_Training", "red_star_open", "H_track")
# where the index-paired border points are nearly on the normal: both formulas agree
CLEAN = ("reinvent_base", "reInvent2019_track", "2022_summit_speedway", "caecer_loop",
         "arctic_open")


def _route(name):
    from deepracer_genesis.envs.track import load_route
    return torch.tensor(load_route(os.path.join(ASSETS_DIR, TRACKS[name][1])), dtype=torch.float32)


@pytest.mark.parametrize("name", EVAL_TRACKS)
def test_half_width_never_exceeds_the_rulebook_span(name):
    # the rulebook span is a chord between two border points, so it can only
    # over-estimate the perpendicular distance. The 5-waypoint window maximum can
    # lift a waypoint by the local width change: <= 8 mm on the constant-width
    # routes, 33 mm on red_star_open, whose inner border folds over itself.
    t = Track(name, torch.device("cpu"))
    tol = 0.04 if name == "red_star_open" else 0.01
    assert torch.all(t.half_width <= t.half_width_rule + tol)
    assert t.half_width.min() > 0.2 and t.half_width.max() < 0.8


@pytest.mark.parametrize("name", CLEAN)
def test_clean_tracks_are_unchanged(name):
    t = Track(name, torch.device("cpu"))
    assert torch.allclose(t.half_width, t.half_width_rule, atol=0.02)


@pytest.mark.parametrize("name", ("China_track", "Mexico_track", "Bowtie_track",
                                  "Canada_Training", "New_York_Track", "Oval_track", "H_track"))
def test_corner_tracks_were_inflated_by_the_old_formula(name):
    t = Track(name, torch.device("cpu"))
    assert (t.half_width_rule - t.half_width).max() > 0.15   # metres of phantom road


def test_half_width_is_constant_on_a_constant_width_track():
    # the shipped routes are constant width; a wandering half width is a formula bug
    for name in ("China_track", "Oval_track", "Mexico_track", "Canada_Training",
                 "New_York_Track", "reinvent_base", "arctic_open"):
        t = Track(name, torch.device("cpu"))
        assert (t.half_width.max() - t.half_width.min()) < 0.025, name


def test_raycast_reference_agrees_on_china():
    """Independent ground truth: cast the centreline normal at the border."""
    w = _route("China_track").double()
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
    # the hairpin's two mouths are open, so a ray cast at the very ends hits the
    # opposite arm; compare the interior and the median instead
    keep = ~torch.isinf(rayc)
    assert keep.float().mean() > 0.9
    interior = torch.zeros_like(keep)
    interior[5:-5] = True
    sel = keep & interior
    assert (rayc[sel] - t.half_width.double()[sel]).abs().max() < 0.01
    assert abs(float(rayc[keep].median()) - float(t.half_width.median())) < 0.01


def test_rulebook_formula_depends_on_the_index_pairing():
    """The failure mode itself: roll the inner border and the rule formula breaks.

    In a corner the border polylines are sampled at different arclengths, so
    inner[i] is not the border point normal to centre[i]. Rolling the inner
    array by 20 indices emulates exactly that drift: the physical road (a
    polyline) does not move, the index-paired span does.
    """
    w = _route("China_track")
    centre, inner, outer = w[:, 0:2], w[:, 2:4], w[:, 4:6]
    drifted = torch.roll(inner, 20, dims=0)
    true = 0.5 * (_point_polyline_dist(centre, drifted) + _point_polyline_dist(centre, outer))
    rule = 0.5 * (outer - drifted).norm(dim=1)
    assert (true - 0.33).abs().max() < 0.02      # the polyline distance is index-free
    assert (rule - 0.33).max() > 0.5             # the index-paired span is not


def test_termination_reads_the_real_edge():
    class _Stub:
        def __init__(self, lateral, hw_obs, hw_term):
            self.cfg = {"termination": {"off_track_margin": 0.10, "crash_penalty": -10.0}}
            self.emit_cost = False
            self.cost_fn = "offtrack"
            self.lateral = torch.tensor(lateral)
            self.half_width = torch.tensor(hw_obs)
            self.half_width_term = torch.tensor(hw_term)
            self.up_z = torch.ones(len(lateral))
            self.laps = torch.zeros(len(lateral))
            self.episode_length_buf = torch.full((len(lateral),), 10)
            self.max_episode_length = 1500
            self.rew_buf = torch.zeros(len(lateral))
            self.episode_sums = {}
            self.state_buf = torch.zeros(len(lateral), 3)
            self.cost_buf = torch.zeros(len(lateral))
            self.cost_episode_sum = torch.zeros(len(lateral))

    # 0.50 m lateral: outside the real edge (0.33 + 0.10) but inside the inflated
    # rulebook band (0.84 + 0.10). Only half_width_term may decide the halt.
    env = _Stub([0.50], hw_obs=[0.84], hw_term=[0.33])
    mdp.check_termination(env)
    assert env.reset_buf.tolist() == [True]
    env = _Stub([0.50], hw_obs=[0.33], hw_term=[0.84])
    mdp.check_termination(env)
    assert env.reset_buf.tolist() == [False]


def test_localize_carries_the_termination_width():
    sim = MultiTrack(["China_track", "Oval_track"], 4, torch.device("cpu"))
    loc = sim.localize(torch.zeros(4, 2))
    assert "half_width_term" in loc
    assert torch.allclose(loc["half_width_term"], loc["half_width"])
