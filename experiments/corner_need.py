"""Find, per track, the widest turning radius that can still finish a lap (kinematics only)."""

from __future__ import annotations

import json
from pathlib import Path
from sys import argv

import numpy as np

from deepracer_genesis.envs.track import Track
from experiments.corner_planner import plan_lap, raster


def laps(track: str, radius: float, starts: list[int]) -> float:
    """Share of centreline starts (both directions) from which a lap exists."""
    t = Track(track, "cpu")
    kaps = np.linspace(-1 / radius, 1 / radius, 9)
    ok = []
    for w in starts:
        for d in (1, -1):
            yaw = float(t.track_yaw[w]) + (np.pi if d < 0 else 0)
            ok.append(plan_lap(track, float(t.center[w, 0]), float(t.center[w, 1]), yaw, d,
                               kaps, 0.0817 * kaps).ok)
    return float(np.mean(ok))


def main() -> None:
    out = {}
    radii = np.arange(0.4, 2.01, 0.1)
    for track in argv[1:]:
        t = Track(track, "cpu")
        # straightest places, so a bad spawn does not hide what the track needs
        k = np.convolve(np.abs(np.tile(t.curvature.numpy(), 3)), np.ones(5), "same")
        k = k[t.n_wps : 2 * t.n_wps]
        starts = [int(np.argmin(k))]
        good = [laps(track, float(r), starts) for r in radii]
        full = [r for r, g in zip(radii, good, strict=True) if g == 1.0]
        some = [r for r, g in zip(radii, good, strict=True) if g > 0]
        out[track] = {"both": max(full, default=0.0), "any": max(some, default=0.0)}
        print(track, "len %.1f" % raster(track).length, out[track],
              "".join(str(int(2 * g)) for g in good), flush=True)
    Path(f"logs/corner/need_radius_{len(argv) - 1}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
