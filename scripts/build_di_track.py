"""Build and register the DI track (the work's printed Oval) in the catalog.

The DI track is the rounded-rectangle Oval of the physical car work, drawn
from its design drawing (di_track.svg) and scaled so the asphalt is 0.66 m
wide. Geometry from the 2026-11-09 measurement report: centre-line corner
radius 0.74 m, straights 2.17 m (long) and 1.08 m (short), centre line
11.14 m, centre-line box 3.65 x 2.56 m. It differs in size and corner radius
from the official simulated Oval_track (R ~1.12 m, 19.55 m). Running this
script writes assets/tracks/generated/di_track/{route.npy,track.obj} and
registers the name so it is usable wherever a track name is accepted.
"""

from __future__ import annotations

import numpy as np

from deepracer_genesis.tools.track_builder import install_track, route_from_waypoints
from deepracer_genesis import tracks

# Measured design geometry (metres), 0.66 m lane scale (2026-11-09 report).
CORNER_RADIUS_M = 0.74
LONG_STRAIGHT_M = 2.17
SHORT_STRAIGHT_M = 1.08
ROAD_WIDTH_M = 0.66
N_WAYPOINTS = 120
ARC_PTS = 40
STRAIGHT_PTS = 24
TRACK_NAME = "di_track"


def rounded_rectangle_centerline(
    long_straight: float = LONG_STRAIGHT_M,
    short_straight: float = SHORT_STRAIGHT_M,
    radius: float = CORNER_RADIUS_M,
    arc_pts: int = ARC_PTS,
    straight_pts: int = STRAIGHT_PTS,
) -> np.ndarray:
    """Centerline of a rounded rectangle, origin-centered, wound CCW.

    Two long straights (top/bottom) and two short straights (left/right)
    joined by four equal circular corners, matching the DI track design.

    Args:
        long_straight: Length of each long (horizontal) straight in metres.
        short_straight: Length of each short (vertical) straight in metres.
        radius: Centerline corner radius in metres; must exceed width / 2.
        arc_pts: Samples per 90-degree corner arc.
        straight_pts: Samples per straight section.

    Returns:
        (P, 2) centerline points ready for route_from_waypoints.
    """
    hl, hs = long_straight / 2.0, short_straight / 2.0
    bottom = np.stack([np.linspace(-hl, hl, straight_pts, endpoint=False),
                       np.full(straight_pts, -(hs + radius))], axis=1)
    a = np.linspace(-np.pi / 2, 0.0, arc_pts, endpoint=False)
    br = np.stack([hl + radius * np.cos(a), -hs + radius * np.sin(a)], axis=1)
    right = np.stack([np.full(straight_pts, hl + radius),
                      np.linspace(-hs, hs, straight_pts, endpoint=False)], axis=1)
    a = np.linspace(0.0, np.pi / 2, arc_pts, endpoint=False)
    tr = np.stack([hl + radius * np.cos(a), hs + radius * np.sin(a)], axis=1)
    top = np.stack([np.linspace(hl, -hl, straight_pts, endpoint=False),
                    np.full(straight_pts, hs + radius)], axis=1)
    a = np.linspace(np.pi / 2, np.pi, arc_pts, endpoint=False)
    tl = np.stack([-hl + radius * np.cos(a), hs + radius * np.sin(a)], axis=1)
    left = np.stack([np.full(straight_pts, -(hl + radius)),
                     np.linspace(hs, -hs, straight_pts, endpoint=False)], axis=1)
    a = np.linspace(np.pi, 3 * np.pi / 2, arc_pts, endpoint=False)
    bl = np.stack([-hl + radius * np.cos(a), -hs + radius * np.sin(a)], axis=1)
    return np.concatenate([bottom, br, right, tr, top, tl, left, bl], axis=0)


def main() -> None:
    """Build the DI track route, install it, and print its catalog metadata."""
    centerline = rounded_rectangle_centerline()
    route = route_from_waypoints(centerline, width=ROAD_WIDTH_M,
                                 n_waypoints=N_WAYPOINTS)
    track_dir = install_track(TRACK_NAME, route)
    info = tracks.info(TRACK_NAME)
    print(f"installed {TRACK_NAME} -> {track_dir}")
    print(f"  waypoints={info.num_waypoints} length_m={info.length_m:.3f} "
          f"avg_width_m={info.avg_width_m:.3f} closed={info.closed} "
          f"source={info.source}")


if __name__ == "__main__":
    main()