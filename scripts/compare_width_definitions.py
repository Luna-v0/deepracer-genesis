"""Compare the whole-polyline and local-window road half-width definitions.

Read-only: loads shipped routes, prints per-track max/median |delta| between the
2026-11-15 applied definition (route_half_width / Track.half_width_true) and the
local-window follow-up (route_half_width_local / Track.half_width), plus the
naive index-adjacent (+/-1 segment) definition for context. No writes, no network.
"""

import os

import numpy as np
import torch

from deepracer_genesis import ASSETS_DIR
from deepracer_genesis.envs.track import (LOCAL_WIDTH_WINDOW, TRACKS, Track,
                                          load_route, route_half_width,
                                          route_half_width_local,
                                          _np_local_polyline_dist)

EVAL_TRACKS = ("reinvent_base", "Oval_track", "Mexico_track", "China_track",
               "reInvent2019_track", "2022_summit_speedway", "caecer_loop",
               "Bowtie_track", "New_York_Track", "thunder_hill_open",
               "arctic_open", "Canada_Training", "red_star_open", "H_track")
WINDOW = LOCAL_WIDTH_WINDOW


def naive_adjacent_half_width(route: np.ndarray) -> np.ndarray:
    """Mean distance to the two index-adjacent border segments per side (raw)."""
    c, inner, outer = route[:, 0:2], route[:, 2:4], route[:, 4:6]
    W = len(c)

    def side(poly):
        d = np.empty(W)
        for i in range(W):
            best = np.inf
            for j in ((i - 1) % W, i):
                a, b = poly[j], poly[(j + 1) % W]
                ab = b - a
                t = np.clip(np.dot(c[i] - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
                best = min(best, np.linalg.norm(c[i] - (a + t * ab)))
            d[i] = best
        return d

    return 0.5 * (side(inner) + side(outer))


def main():
    dev = torch.device("cpu")
    print(f"locality window = +/-{WINDOW} border segments per side")
    print(f"{'track':24s} {'W':>4s} {'max|d| mm':>9s} {'med|d| mm':>9s} "
          f"{'bit-ident':>9s} {'naive±1 max mm':>14s} {'fold-repair mm':>14s}")
    eval_max = 0.0
    for name in EVAL_TRACKS:
        w = load_route(os.path.join(ASSETS_DIR, TRACKS[name][1]))
        old = route_half_width(w)
        new = route_half_width_local(w, WINDOW)
        delta = np.abs(new - old)
        naive = np.abs(naive_adjacent_half_width(w) - old)
        raw_local = 0.5 * (_np_local_polyline_dist(w[:, 0:2], w[:, 2:4], WINDOW)
                           + _np_local_polyline_dist(w[:, 0:2], w[:, 4:6], WINDOW))
        repair = float(np.abs(new - raw_local).max())
        t = Track(name, dev)
        bit = bool(torch.equal(t.half_width, t.half_width_true))
        assert bit and np.array_equal(new, old), name
        eval_max = max(eval_max, float(delta.max()))
        print(f"{name:24s} {len(w):4d} {1e3*delta.max():9.4f} "
              f"{1e3*np.median(delta):9.4f} {str(bit):>9s} "
              f"{1e3*naive.max():14.2f} {1e3*repair:14.2f}")

    # every registered route (eval + generated variants), default torch path
    n_ok, worst = 0, ("", 0.0)
    for name, (_, route_rel, _) in sorted(TRACKS.items()):
        w = load_route(os.path.join(ASSETS_DIR, route_rel))
        if not np.array_equal(route_half_width_local(w, WINDOW), route_half_width(w)):
            d = float(np.abs(route_half_width_local(w, WINDOW) - route_half_width(w)).max())
            worst = max(worst, (name, d), key=lambda x: x[1])
            continue
        t = Track(name, dev)
        if not torch.equal(t.half_width, t.half_width_true):
            worst = max(worst, (name, float((t.half_width - t.half_width_true).abs().max())),
                        key=lambda x: x[1])
            continue
        n_ok += 1
    print(f"\nregistered routes bit-identical (numpy AND torch default path): "
          f"{n_ok}/{len(TRACKS)}; worst mismatch: {worst}")
    print(f"max |delta| over the 14 eval tracks: {1e3*eval_max:.4f} mm")
    if eval_max <= 0.01 and n_ok == len(TRACKS):
        print("DECISION: definitions agree within 1 cm everywhere -> default "
              "switched to the local-window definition (bit-identical on shipped routes).")
    else:
        print("DECISION: disagreement > 1 cm somewhere -> default left as is.")


if __name__ == "__main__":
    main()
