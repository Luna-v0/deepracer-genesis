"""Turn each perception CNN's output vector into geometry on the floor.

Every result is in the car frame: x forward, y left, metres, radians.
"""

# Where the channel meanings, order and scales come from:
#   lateral, heading, speed, yaw_rate, beta, curv@1m, curv@3m, corner_kappa:
#     deepracer_genesis/perception/schema.py (SCHEMA_V1_CURRENT7, SCHEMA_V2_PRUNED6)
#   rel_x / rel_y / speed / yaw_rate (waypoint CNNs, "perception-features/3"):
#     deepracer-studies experiments/monday_portfolio/waypoint_features.py
#   red[i] / v[i] (scan CNNs): envs/scan.py for the order, and deepracer-studies
#     experiments/perception_scans/constants.py for the fan (SCAN_X, R_M, RAY_AZ,
#     CAM_FWD_M); scans.py casts ray i along yaw + RAY_AZ[i], so + is left
# Signs, from envs/base_env.py and envs/track.py: lateral + = car left of the
# centreline, heading + = car points left of the track, curvature + = bends left.

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WAYPOINT_DISTANCES_M = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
WAYPOINT_SCALE_M = 3.0
SCAN_RAYS = 16
SCAN_RADIUS_M = 2.0
SCAN_AZIMUTHS = np.radians(np.linspace(-30.0, 30.0, SCAN_RAYS))
SCAN_ORIGIN_M = 0.145
CURVATURE_SCALE = 2.5

#: Spacing of the points along a drawn centreline.
PATH_STEP_M = 0.05


@dataclass(frozen=True)
class Channel:
    """One output channel; the physical value is ``raw * scale + mean``."""

    name: str
    scale: float = 1.0
    mean: float = 0.0


_SHARED = (Channel("lateral"), Channel("heading", math.pi), Channel("speed", 4.0),
           Channel("yaw_rate", 5.0), Channel("beta", 0.5))
_CURV_1M = Channel("curv@1m", CURVATURE_SCALE)
_CURV_3M = Channel("curv@3m", CURVATURE_SCALE)
_CORNER = Channel("corner_kappa", CURVATURE_SCALE)
_SCAN = (*(Channel(f"red[{i}]", SCAN_RADIUS_M) for i in range(SCAN_RAYS)),
         *(Channel(f"v[{i}]") for i in range(SCAN_RAYS)))

#: Output layouts by channel count, for logs without a perception_schema.json.
#: perception_union7 also has 7 outputs but ends in corner_kappa: pass its layout.
LAYOUTS: dict[int, tuple[Channel, ...]] = {
    6: (*_SHARED[:4], _CURV_1M, _CORNER),
    7: (*_SHARED, _CURV_1M, _CURV_3M),
    14: (Channel("speed", 4.0),
         *(Channel(f"rel_x[{d:g}m]", WAYPOINT_SCALE_M) for d in WAYPOINT_DISTANCES_M),
         *(Channel(f"rel_y[{d:g}m]", WAYPOINT_SCALE_M) for d in WAYPOINT_DISTANCES_M),
         Channel("yaw_rate", 5.0)),
    37: (*_SHARED, *_SCAN),
    39: (*_SHARED, *_SCAN, _CURV_1M, _CORNER),
}


@dataclass(frozen=True)
class Belief:
    """What the CNN claims about one frame; None where it claims nothing.

    Attributes:
        kind: "state", "waypoints", "scan" or "mask".
        half_width_m: Lane half-width used for the lane edges.
        path_xy: ``(N, 2)`` centreline points.
        waypoints_xy: ``(6, 2)`` predicted waypoints, before densifying.
        ray_xy: ``(16, 2)`` ray end points, rightmost ray first.
        ray_range: ``(16,)`` raw ranges over the 2 m bound; nominally 0 to 1.
        ray_hit: ``(16,)`` whether the CNN says the ray meets a lane edge.
        mask: ``(h, w)`` boolean paint mask covering the whole frame.
        lateral_m: Car position left of the centreline.
        heading_rad: Car heading left of the track direction.
        speed_mps: Estimated forward speed.
        yaw_rate_radps: Estimated yaw rate, positive to the left.
    """

    kind: str
    half_width_m: float
    path_xy: np.ndarray | None = None
    waypoints_xy: np.ndarray | None = None
    ray_xy: np.ndarray | None = None
    ray_range: np.ndarray | None = None
    ray_hit: np.ndarray | None = None
    mask: np.ndarray | None = None
    lateral_m: float | None = None
    heading_rad: float | None = None
    speed_mps: float | None = None
    yaw_rate_radps: float | None = None


def load_layout(path: Path) -> tuple[Channel, ...]:
    """Reads the output layout from an exported ``perception_schema.json``."""
    document = json.loads(Path(path).read_text())
    return tuple(Channel(c["name"], float(c["scale"]), float(c.get("mean", 0.0)))
                 for c in document["channels"])


def centreline(lateral_m: float, heading_rad: float,
               curvature: Mapping[float, float], length_m: float) -> np.ndarray:
    """Integrates the road ahead of the car from its state estimate.

    Args:
        lateral_m: Car position left of the centreline.
        heading_rad: Car heading left of the track direction.
        curvature: Curvature (1/m, + left) at distances ahead; interpolated
            between them and held constant outside.
        length_m: Arc length to draw.

    Returns:
        ``(N, 2)`` centreline points in the car frame.
    """
    arc = np.arange(0.0, length_m + PATH_STEP_M / 2, PATH_STEP_M)
    known = sorted(curvature)
    kappa = (np.interp(arc, known, [curvature[d] for d in known]) if known
             else np.zeros_like(arc))
    # Road direction relative to the car, integrated with the midpoint rule.
    turn = np.concatenate([[0.0], np.cumsum((kappa[1:] + kappa[:-1]) / 2)
                           * PATH_STEP_M])
    direction = turn - heading_rad
    middle = (direction[1:] + direction[:-1]) / 2
    steps = PATH_STEP_M * np.column_stack([np.cos(middle), np.sin(middle)])
    # Nearest centreline point: -lateral along the road's left normal.
    start = -lateral_m * np.array([math.sin(heading_rad), math.cos(heading_rad)])
    return np.vstack([start, start + np.cumsum(steps, axis=0)])


def _densify(points: np.ndarray, per_segment: int = 10) -> np.ndarray:
    """Subdivides straight segments so the lens can bend them when drawn."""
    index = np.arange(len(points))
    fine = np.linspace(0, len(points) - 1, (len(points) - 1) * per_segment + 1)
    return np.column_stack([np.interp(fine, index, points[:, k]) for k in (0, 1)])


def decode_output(values: Sequence[float], half_width_m: float,
                  layout: Sequence[Channel] | None = None) -> Belief:
    """Decodes one CNN output vector.

    Args:
        values: Raw network output, in channel order.
        half_width_m: Half-width of the real lane, for lateral and lane edges.
        layout: Channel layout; None looks it up in ``LAYOUTS`` by length.

    Returns:
        The decoded belief.

    Raises:
        ValueError: If the layout is unknown or does not match ``values``.
    """
    if layout is None:
        layout = LAYOUTS.get(len(values))
        if layout is None:
            raise ValueError(f"no known CNN has {len(values)} outputs; pass its layout")
    if len(layout) != len(values):
        raise ValueError(f"layout has {len(layout)} channels, got {len(values)} values")
    physical = {c.name: float(v) * c.scale + c.mean for c, v in zip(layout, values)}
    common = {"half_width_m": half_width_m, "speed_mps": physical.get("speed"),
              "yaw_rate_radps": physical.get("yaw_rate")}

    ahead = [name for name in physical if name.startswith("rel_x[")]
    if ahead:
        points = np.array([[physical[name], physical[name.replace("rel_x", "rel_y")]]
                           for name in ahead])
        return Belief(kind="waypoints", waypoints_xy=points,
                      path_xy=_densify(points), **common)

    if "lateral" not in physical or "heading" not in physical:
        raise ValueError("layout has neither waypoints nor lateral and heading")
    common["lateral_m"] = physical["lateral"] * half_width_m
    common["heading_rad"] = physical["heading"]

    if "red[0]" in physical:
        reach = np.array([physical[f"red[{i}]"] for i in range(SCAN_RAYS)])
        # v is a logit (BCE-with-logits head), so 0 is the 50 % point.
        hit = np.array([physical[f"v[{i}]"] > 0.0 for i in range(SCAN_RAYS)])
        shown = np.clip(reach, 0.0, SCAN_RADIUS_M)
        rays = np.column_stack([SCAN_ORIGIN_M + shown * np.cos(SCAN_AZIMUTHS),
                                shown * np.sin(SCAN_AZIMUTHS)])
        return Belief(kind="scan", ray_xy=rays, ray_range=reach / SCAN_RADIUS_M,
                      ray_hit=hit, **common)

    probes = {1.0: "curv@1m", 3.0: "curv@3m"}
    curvature = {d: physical[name] for d, name in probes.items() if name in physical}
    # Without the 3 m probe the road past 2 m would be a guess, so stop there.
    length = 3.0 if 3.0 in curvature else 2.0
    path = centreline(common["lateral_m"], common["heading_rad"], curvature, length)
    return Belief(kind="state", path_xy=path, **common)


def decode_mask(probabilities: np.ndarray, half_width_m: float,
                threshold: float = 0.5) -> Belief:
    """Decodes a segmentation output covering the whole camera frame.

    Args:
        probabilities: ``(h, w)`` paint probabilities in 0..1, any resolution.
        half_width_m: Half-width of the real lane (kept for the record only).
        threshold: Probability above which a pixel counts as paint.

    Returns:
        A belief that carries only the mask.
    """
    return Belief(kind="mask", half_width_m=half_width_m,
                  mask=np.asarray(probabilities) > threshold)
