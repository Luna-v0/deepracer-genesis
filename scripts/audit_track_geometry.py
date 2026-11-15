"""Audit per-track route geometry for defects that can explain track-dependent behaviour.

Reads each route with the repo's own loader and computes independent geometric
ground truth, without Genesis:

  * waypoint spacing (density bias of the index-uniform random start),
  * half width: the rulebook formula (outer[i]-inner[i])/2, the "true" formula in
    use since 2026-11-11 (global nearest border point), and a strictly local
    definition (distance to the two adjacent border segments) -- the last is the
    physical width at that waypoint,
  * curvature used by the reward/speed limit (dyaw[i]/seg_len[i]) against the
    circumscribed-circle curvature through three consecutive centre points,
  * self-proximity ("pinch") of the centreline, where nearest-waypoint
    localization can jump,
  * how much of a lap fits in one 30 s episode at the action cap.

Usage:
    python scripts/audit_track_geometry.py [--json out.json] [track ...]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deepracer_genesis import ASSETS_DIR                      # noqa: E402
from deepracer_genesis.envs.track import TRACKS, load_route  # noqa: E402

EVAL_TRACKS = ["reinvent_base", "Oval_track", "Mexico_track", "China_track", "reInvent2019_track",
               "2022_summit_speedway", "caecer_loop", "Bowtie_track", "New_York_Track",
               "thunder_hill_open", "arctic_open", "Canada_Training", "red_star_open", "H_track"]
EPISODE_S = 30.0
DT = 0.07
MAX_SPEED = 3.5


def seg_dist(p, a, b):
    """Distance from point p to segment a-b (numpy, (2,))."""
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def local_half_width(centre_pt: np.ndarray, side: np.ndarray, i: int) -> float:
    """Distance from the centre waypoint i to its own two border segments."""
    W = len(side)
    d1 = seg_dist(centre_pt, side[(i - 1) % W], side[i])
    d2 = seg_dist(centre_pt, side[i], side[(i + 1) % W])
    return min(d1, d2)


def circum_curvature(a, b, c):
    """Signed curvature 1/R of the circle through a, b, c (+ = left turn)."""
    ab = b - a
    bc = c - b
    ac = c - a
    cross = ab[0] * bc[1] - ab[1] * bc[0]
    la, lb, lc = np.linalg.norm(ab), np.linalg.norm(bc), np.linalg.norm(ac)
    denom = la * lb * lc
    if denom < 1e-12:
        return 0.0
    k = 2.0 * cross / denom
    # sign: cross of (b-a) x (c-b) > 0 means turning left in a y-up frame
    return float(k)


def audit(name: str) -> dict:
    mesh_rel, route_rel, _ = TRACKS[name]
    w = load_route(os.path.join(ASSETS_DIR, route_rel)).astype(np.float64)
    centre, inner, outer = w[:, 0:2], w[:, 2:4], w[:, 4:6]
    W = len(centre)
    nxt = np.roll(centre, -1, axis=0)
    seg = nxt - centre
    slen = np.linalg.norm(seg, axis=1)
    tangent = seg / np.maximum(slen, 1e-9)[:, None]
    yaw = np.arctan2(tangent[:, 1], tangent[:, 0])
    dyaw = np.remainder(np.roll(yaw, -1) - yaw + math.pi, 2 * math.pi) - math.pi
    k_code = dyaw / np.maximum(slen, 1e-9)          # the repo's definition

    k_geo = np.array([circum_curvature(centre[(i - 1) % W], centre[i], centre[(i + 1) % W])
                      for i in range(W)])
    L = float(slen.sum())
    cum = np.concatenate([[0.0], np.cumsum(slen)[:-1]])

    hw_rule = 0.5 * np.linalg.norm(outer - inner, axis=1)
    # "true" as implemented since 2026-11-11: global nearest border point
    def point_polyline_dist(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
        ab = np.roll(poly, -1, axis=0) - poly
        ap = points[:, None, :] - poly[None, :, :]
        t = np.clip((ap * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)[None], 0.0, 1.0)
        proj = poly[None] + t[..., None] * ab[None]
        return np.linalg.norm(points[:, None, :] - proj, axis=-1).min(axis=1)

    hw_global = 0.5 * (point_polyline_dist(centre, inner) + point_polyline_dist(centre, outer))
    hw_local = np.array([0.5 * (local_half_width(centre[i], inner, i) + local_half_width(centre[i], outer, i))
                         for i in range(W)])

    # pinch: nearest non-neighbouring centre point
    D = np.linalg.norm(centre[:, None, :] - centre[None, :, :], axis=2)
    idx = np.arange(W)
    gap = np.minimum(np.abs(idx[:, None] - idx[None, :]), W - np.abs(idx[:, None] - idx[None, :]))
    D_far = np.where(gap > 5, D, np.inf)
    pinch_d = D_far.min(axis=1)
    pinch_i = int(np.argmin(pinch_d))

    # start bias: index-uniform starts vs arc-length-uniform starts, by curvature decile
    thr = np.quantile(np.abs(k_geo), 0.9)
    corner = np.abs(k_geo) >= thr
    share_arc_corner = float(slen[corner].sum() / L)
    rng = np.random.default_rng(0)
    s_idx = rng.integers(0, W, 200_000)
    share_start_corner = float(corner[s_idx].mean())
    # arclength midway through each segment (what an arclength-uniform start sees)
    share_arc_wp = float(slen[corner].sum() / L)   # same weighting, kept for clarity

    max_step = 1.5 * MAX_SPEED * DT
    return dict(
        name=name, W=W, L=round(L, 3), episode_s=EPISODE_S,
        seg_min=float(slen.min()), seg_med=float(np.median(slen)), seg_max=float(slen.max()),
        seg_ratio=float(slen.max() / max(slen.min(), 1e-9)),
        lap_s_at_cap=round(L / MAX_SPEED, 2),
        fits_episode=bool(L <= MAX_SPEED * EPISODE_S),
        # half width
        hw_mean_rule=float(hw_rule.mean()), hw_mean_global=float(hw_global.mean()),
        hw_mean_local=float(hw_local.mean()),
        hw_rule_err_max=float(np.abs(hw_rule - hw_local).max()),
        hw_global_err_max=float(np.abs(hw_global - hw_local).max()),
        hw_rule_over_frac=float((hw_rule - hw_local > 0.05).mean()),
        hw_global_over_frac=float((hw_global - hw_local > 0.05).mean()),
        hw_rule_minus_local_frac_mean=float((hw_rule - hw_local).mean()),
        hw_global_minus_local_frac_mean=float((hw_global - hw_local).mean()),
        # curvature
        k_code_max=float(np.abs(k_code).max()), k_geo_max=float(np.abs(k_geo).max()),
        R_geo_min=float(1.0 / max(np.abs(k_geo).max(), 1e-9)),
        R_code_min=float(1.0 / max(np.abs(k_code).max(), 1e-9)),
        k_ratio_p90=float(np.quantile(np.abs(k_code) / np.maximum(np.abs(k_geo), 1e-9), 0.9)),
        k_under_frac=float((np.abs(k_code) < 0.6 * np.abs(k_geo)).mean()),
        k_over_frac=float((np.abs(k_code) > 1.6 * np.abs(k_geo)).mean()),
        # pinch
        pinch_d=float(pinch_d.min()), pinch_wp=pinch_i,
        pinch_frac_wp=float((pinch_d < 1.0).mean()),
        # start bias
        corner_arc_share=share_arc_corner, corner_start_share=share_start_corner,
        start_bias=float(share_start_corner - share_arc_corner),
        # progress jump bound
        max_jump_per_step=max_step,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tracks", nargs="*")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    names = a.tracks or EVAL_TRACKS
    rows = [audit(n) for n in names]
    hdr = ("track                       W    L(m)  segmed  ratio  hwRuleErr hwGlobErr ruleOver globOver "
           "Rgeo  Rcode  pinch  startBias")
    print(hdr)
    for r in rows:
        print(f"{r['name']:26s} {r['W']:4d} {r['L']:6.2f} {r['seg_med']:6.2f} {r['seg_ratio']:6.1f} "
              f"{r['hw_rule_err_max']:9.3f} {r['hw_global_err_max']:9.3f} "
              f"{r['hw_rule_over_frac']:8.2f} {r['hw_global_over_frac']:8.2f} "
              f"{r['R_geo_min']:5.2f} {r['R_code_min']:5.2f} {r['pinch_d']:5.2f} {r['start_bias']:+9.2f}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=1)
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
