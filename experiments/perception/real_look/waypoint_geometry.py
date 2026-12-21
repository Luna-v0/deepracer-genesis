"""Builds camera head targets and compares decoded road geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from deepracer_genesis.analysis.overlay.heads import CURVATURE_SCALE
from deepracer_genesis.envs.track import route_half_width_local

DISTANCES = np.arange(0.5, 2.01, 0.5)
W8 = np.arange(0.25, 2.01, 0.25)
W6 = np.arange(0.5, 3.01, 0.5)
WAYPOINTS = {"W4": DISTANCES, "W8": W8, "W6": W6}
ARM_SIZE = {"W4": 8, "W8": 16, "W6": 12, "ST": 7}
WAYPOINT_SCALE_M = 2.0
BEND_RAD = np.deg2rad(10)
METRICS = (
    "mae_0.5m",
    "mae_1m",
    "mae_1.5m",
    "mae_2m",
    "mean_mae_m",
    "heading_mae_deg",
    "bend_accuracy",
    "impossible",
    "hard_bend_accuracy",
    "recall_right",
    "recall_straight",
    "recall_left",
    "p90_0.5m",
    "p90_1m",
    "p90_1.5m",
    "p90_2m",
)


def wrap(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def car_frame(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    delta = points - pose[:, None, :2]
    x, y = delta[..., 0], delta[..., 1]
    cos = np.cos(pose[:, 2, None])
    sin = np.sin(pose[:, 2, None])
    return np.stack((x * cos + y * sin, y * cos - x * sin), axis=-1)


class Route:
    """A closed centreline with its two edge polylines."""

    def __init__(self, rows: np.ndarray) -> None:
        self.centre = rows[:, :2].astype(np.float64)
        self.step = np.roll(self.centre, -1, axis=0) - self.centre
        self.length = np.linalg.norm(self.step, axis=1)
        self.arc = np.r_[0.0, np.cumsum(self.length)]
        self.tangent = self.step / self.length[:, None]
        self.yaw = np.arctan2(self.step[:, 1], self.step[:, 0])
        self.vertices = cKDTree(self.centre)
        self.half_width = float(np.median(route_half_width_local(rows)))

    def localize(
        self, pose: np.ndarray, stored_heading: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Projects locally and recovers the driving direction from the state heading."""
        distance, nearest = self.vertices.query(pose[:, :2])
        delta = pose[:, :2] - self.centre[nearest]
        simulator_arc = self.arc[nearest] + np.sum(delta * self.tangent[nearest], 1)
        arc_error = (simulator_arc - pose[:, 3] + self.arc[-1] / 2) % self.arc[
            -1
        ] - self.arc[-1] / 2
        angle = wrap(pose[:, 2] - self.yaw[nearest] - stored_heading)
        direction = np.where(np.cos(angle) >= 0, 1, -1)
        heading_error = np.abs(wrap(angle - np.where(direction == 1, 0, np.pi)))
        # Float roundoff at equidistant waypoints can change the chosen segment.
        if np.mean((abs(arc_error) < 0.05) & (heading_error < 0.05)) < 0.99:
            raise ValueError(
                "Recorded progress/heading disagrees with the route geometry"
            )
        if not np.isfinite(distance).all():
            raise ValueError("Nonfinite vehicle position")

        nearby = (nearest[:, None] + np.arange(-3, 4)) % len(self.centre)
        delta = pose[:, None, :2] - self.centre[nearby]
        along = np.clip(
            np.sum(delta * self.tangent[nearby], axis=-1), 0, self.length[nearby]
        )
        residual = delta - along[..., None] * self.tangent[nearby]
        pick = np.argmin(np.sum(residual**2, axis=-1), axis=1)
        row = np.arange(len(pick))
        segment = nearby[row, pick]
        arc = self.arc[segment] + along[row, pick]
        return arc, direction, segment

    def points(
        self,
        pose: np.ndarray,
        arc: np.ndarray,
        direction: np.ndarray,
        distances: np.ndarray,
    ) -> np.ndarray:
        """Samples the closed route in the recorded driving direction."""
        sample = (arc[:, None] + direction[:, None] * distances) % self.arc[-1]
        index = np.searchsorted(self.arc, sample, side="right") - 1
        points = (
            self.centre[index]
            + (sample - self.arc[index])[..., None] * (self.tangent[index])
        )
        return car_frame(points, pose)


@dataclass(frozen=True)
class Road:
    """Four common car-frame points and the near road heading."""

    points: np.ndarray
    heading: np.ndarray


def waypoint_heading(points: np.ndarray) -> np.ndarray:
    """Extrapolates the first two chord angles back to the road origin."""
    steps = np.diff(points[:, :3], axis=1)
    angles = np.arctan2(steps[..., 1], steps[..., 0])
    # Midpoints are 1.5 and 2.5 sample intervals after the start.
    return wrap(angles[:, 0] - 1.5 * wrap(np.diff(angles)[:, 0]))


def decode(arm: str, output: np.ndarray, width: float) -> Road:
    """Decodes one head into the common road quantities."""
    if arm in WAYPOINTS:
        distances = WAYPOINTS[arm]
        points = output.reshape(-1, len(distances), 2) * WAYPOINT_SCALE_M
        common = points[:, np.searchsorted(distances, DISTANCES)]
        return Road(common, waypoint_heading(common))

    heading = -output[:, 1] * np.pi
    offset = -output[:, 0] * width
    initial = offset[:, None] * np.stack((-np.sin(heading), np.cos(heading)), axis=1)
    ds = 0.025
    stations = (np.arange(80) + 0.5) * ds
    blend = np.maximum(0, (stations - 1) / 2)
    kappa = CURVATURE_SCALE * (
        output[:, 5, None] * (1 - blend) + output[:, 6, None] * blend
    )
    angle = heading[:, None] + (np.cumsum(kappa, axis=1) - 0.5 * kappa) * ds
    points = initial[:, None] + np.cumsum(
        np.stack((np.cos(angle), np.sin(angle)), axis=-1) * ds, axis=1
    )
    return Road(points[:, 19::20], heading)


def bend(points: np.ndarray) -> np.ndarray:
    chords = np.diff(points, axis=1)
    return np.arctan2(
        cross(chords[:, 0], chords[:, -1]),
        np.sum(chords[:, 0] * chords[:, -1], axis=1),
    )


def bend_class(turn: np.ndarray) -> np.ndarray:
    return (turn > BEND_RAD).astype(int) - (turn < -BEND_RAD).astype(int)


def impossible(points: np.ndarray) -> np.ndarray:
    chords = np.diff(points, axis=1)
    length = np.linalg.norm(chords, axis=-1)
    turns = np.arctan2(
        cross(chords[:, :-1], chords[:, 1:]),
        np.sum(chords[:, :-1] * chords[:, 1:], axis=-1),
    )
    first, second = np.triu_indices(chords.shape[1], k=2)
    a, b = points[:, first], points[:, first + 1]
    c, d = points[:, second], points[:, second + 1]
    crosses = (cross(b - a, c - a) * cross(b - a, d - a) < 0) & (
        cross(d - c, a - c) * cross(d - c, b - c) < 0
    )
    return (
        ~np.isfinite(points).all(axis=(1, 2))
        | ((length < 0.25) | (length > 0.55)).any(axis=1)
        | (abs(turns) > np.pi / 3).any(axis=1)
        | crosses.any(axis=1)
    )


def metrics(prediction: Road, truth: Road) -> dict[str, float | None]:
    """Computes the common metrics on one track."""
    residual = np.abs(prediction.points[..., 1] - truth.points[..., 1])
    error = residual.mean(axis=0)
    heading = np.rad2deg(abs(wrap(prediction.heading - truth.heading))).mean()
    truth_turn = bend(truth.points)
    expected = bend_class(truth_turn)
    correct = bend_class(bend(prediction.points)) == expected
    hard = abs(truth_turn) >= np.pi / 6
    values = [
        *error,
        error.mean(),
        heading,
        correct.mean(),
        impossible(prediction.points).mean(),
        correct[hard].mean() if hard.any() else None,
        *(
            correct[expected == sign].mean() if (expected == sign).any() else None
            for sign in (-1, 0, 1)
        ),
        *np.quantile(residual, 0.9, axis=0),
    ]
    return dict(
        zip(METRICS, [None if v is None else float(v) for v in values], strict=True)
    )
