"""Plain-language warnings about a belief that should not be trusted.

The limits are hand-picked display thresholds, not calibrated detectors.
"""

from __future__ import annotations

import math

import numpy as np

from deepracer_genesis.analysis.overlay.camera import GroundCamera
from deepracer_genesis.analysis.overlay.heads import WAYPOINT_DISTANCES_M
from deepracer_genesis.analysis.overlay.heads import Belief

#: Mean movement of the predicted geometry between consecutive frames; about
#: the 90th percentile over the December 2026 runs.
JUMP_M = 0.4
#: Sharpest believable turn between waypoints 0.5 m apart: a 0.57 m radius,
#: tighter than any corner of the lab tracks.
MAX_TURN_DEG = 50.0
#: Waypoints 0.5 m apart along such a road can never be closer than this.
MIN_STEP_M = 0.2
#: Share of the path that must land inside the image.
MIN_VISIBLE = 0.3
#: Raw scan range beyond which the head has left its trained 0..1 bound.
SCAN_OVERSHOOT = 1.1


def is_drivable(waypoints: np.ndarray) -> bool:
    """Returns whether waypoints start ahead and could lie on a real road."""
    steps = np.diff(waypoints, axis=0)
    turn = np.diff(np.unwrap(np.arctan2(steps[:, 1], steps[:, 0])))
    return bool(np.all(np.abs(turn) < math.radians(MAX_TURN_DEG))
                and np.linalg.norm(steps, axis=1).min() > MIN_STEP_M
                and steps[0, 0] > 0)


def movement_m(belief: Belief, previous: Belief) -> float:
    """Returns the mean distance the predicted points moved since ``previous``."""
    for name in ("waypoints_xy", "ray_xy", "path_xy"):
        now, before = getattr(belief, name), getattr(previous, name)
        if now is not None and before is not None:
            return float(np.linalg.norm(now - before, axis=1).mean())
    return 0.0


def _off_track_side(belief: Belief) -> str | None:
    """Returns the side the CNN places the car on when it is off the lane."""
    if belief.lateral_m is not None:
        if abs(belief.lateral_m) <= belief.half_width_m:
            return None
        return "LEFT" if belief.lateral_m > 0 else "RIGHT"
    if belief.waypoints_xy is None:
        return None
    # The first waypoint lies 0.5 m along the road, so whatever the heading its
    # distance is at most hypot(0.5, lateral); farther means off the lane.
    x, y = belief.waypoints_xy[0]
    if math.hypot(x, y) <= math.hypot(WAYPOINT_DISTANCES_M[0], belief.half_width_m):
        return None
    return "RIGHT" if y > 0 else "LEFT"


def warnings_for(belief: Belief, camera: GroundCamera,
                 previous: Belief | None = None) -> list[str]:
    """Lists what is suspicious about one belief.

    Args:
        belief: The decoded CNN output.
        camera: Camera used to draw it.
        previous: Belief of the frame just before, if it is recent.

    Returns:
        Short upper-case warnings, most serious first; empty when all is well.
    """
    found = []
    side = _off_track_side(belief)
    if side:
        found.append(f"CAR OFF TRACK ({side})")
    if belief.waypoints_xy is not None and not is_drivable(belief.waypoints_xy):
        found.append("IMPOSSIBLE ROAD SHAPE")
    if belief.path_xy is not None:
        pixels = camera.project(belief.path_xy)
        ahead = belief.path_xy[:, 0] > camera.forward_m + camera.height_m
        if camera.visible(pixels)[ahead].sum() < MIN_VISIBLE * max(ahead.sum(), 1):
            side = "LEFT" if belief.path_xy[ahead, 1].sum() > 0 else "RIGHT"
            found.append(f"PATH OFF FRAME ({side})")
    if belief.ray_range is not None and belief.ray_range.max() > SCAN_OVERSHOOT:
        found.append("SCAN OUT OF RANGE")
    if belief.ray_hit is not None and not belief.ray_hit.any():
        found.append("NO EDGE SEEN")
    if previous is not None:
        moved = movement_m(belief, previous)
        if moved > JUMP_M:
            found.append(f"JUMPED {moved:.1f} m")
    return found
