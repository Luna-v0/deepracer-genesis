"""Drawing primitives: outlined strokes, plated text and the telemetry strip.

Every coordinate is in pixels of the image passed in; colours are BGR.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from deepracer_genesis.analysis.overlay.camera import GroundCamera
from deepracer_genesis.analysis.overlay.checks import is_drivable
from deepracer_genesis.analysis.overlay.heads import Belief

# Okabe-Ito palette, distinguishable with any colour-vision deficiency.
LANE = (233, 180, 86)     # sky blue: where the CNN puts the lane
SCAN = (167, 121, 204)    # reddish purple: scan rays
WARN = (0, 159, 230)      # orange: do not trust this
INK = (28, 24, 20)
PAPER = (245, 245, 245)
MUTED = (165, 160, 155)

TICKS_M = (0.5, 1.0, 2.0, 3.0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
#: Rays that hit within this distance of each other trace one lane edge.
EDGE_GAP_M = 0.35


def _unit(image: np.ndarray) -> float:
    """Returns the size of one 640-px-wide-image pixel in this image."""
    return image.shape[1] / 640


def _runs(keep: np.ndarray) -> list[np.ndarray]:
    """Splits indices into consecutive stretches where ``keep`` is true."""
    index = np.flatnonzero(keep)
    return np.split(index, np.flatnonzero(np.diff(index) > 1) + 1) if len(index) else []


def stroke(image: np.ndarray, pixels: np.ndarray, color: tuple[int, int, int],
           width: float) -> None:
    """Draws an anti-aliased polyline with a dark outline, broken at NaN."""
    unit = _unit(image)
    lines = [np.round(pixels[run] * 8).astype(np.int32).reshape(-1, 1, 2)
             for run in _runs(np.isfinite(pixels).all(axis=1)) if len(run) > 1]
    for tint, extra in ((INK, 3.0), (color, 0.0)):
        cv2.polylines(image, lines, False, tint, max(1, round((width + extra) * unit)),
                      cv2.LINE_AA, shift=3)


def dot(image: np.ndarray, pixel: np.ndarray, color: tuple[int, int, int],
        radius: float, *, filled: bool = True) -> None:
    """Draws one outlined dot, or a ring when not filled."""
    if not np.isfinite(pixel).all():
        return
    unit = _unit(image)
    centre = tuple(round(float(value)) for value in pixel)
    size = max(2, round(radius * unit))
    ring = max(1, round(1.6 * unit))
    if filled:
        cv2.circle(image, centre, size + ring, INK, -1, cv2.LINE_AA)
        cv2.circle(image, centre, size, color, -1, cv2.LINE_AA)
    else:
        cv2.circle(image, centre, size, INK, ring * 3, cv2.LINE_AA)
        cv2.circle(image, centre, size, color, ring, cv2.LINE_AA)


def text(image: np.ndarray, words: str, x: float, y: float, *, size: float = 0.45,
         color: tuple[int, int, int] = PAPER, plate: tuple[int, int, int] | None = INK,
         right: bool = False) -> float:
    """Draws text on a solid plate, so any background keeps it readable.

    Args:
        image: Image to draw on.
        words: The text.
        x: Left edge of the plate (right edge if ``right``).
        y: Top edge of the plate.
        size: Font scale for a 640-px-wide image.
        color: Text colour.
        plate: Plate colour; None draws bare text.
        right: Anchor the plate by its right edge.

    Returns:
        The x coordinate just past the plate.
    """
    unit = _unit(image)
    scale, weight = size * unit, max(1, round(unit))
    (width, height), _ = cv2.getTextSize(words, FONT, scale, weight)
    pad = 5 * unit
    x = x - width - 2 * pad if right else x
    if plate is not None:
        cv2.rectangle(image, (round(x), round(y)),
                      (round(x + width + 2 * pad), round(y + height + 2 * pad)),
                      plate, -1)
    cv2.putText(image, words, (round(x + pad), round(y + height + 0.7 * pad)), FONT,
                scale, color, weight, cv2.LINE_AA)
    return x + width + 2 * pad


def distance_ticks(image: np.ndarray, camera: GroundCamera) -> None:
    """Marks distances ahead of the lens along the left edge of the image."""
    unit = _unit(image)
    across = np.linspace(1.5, 0.0, 151)
    last_label = float("inf")
    for distance in TICKS_M:
        ahead = np.full_like(across, camera.forward_m + distance)
        pixels = camera.project(np.column_stack([ahead, across]))
        pixels = pixels[np.isfinite(pixels).all(axis=1) & (pixels[:, 0] >= 0)]
        if not len(pixels) or not 0 < pixels[0, 1] < camera.height:
            continue
        row = pixels[0, 1]
        stroke(image, np.array([[0, row], [10 * unit, row]]), PAPER, 1.5)
        if last_label - row > 20 * unit:
            text(image, f"{distance:g} m", 12 * unit, row - 9 * unit, size=0.38)
            last_label = row


def lane(image: np.ndarray, camera: GroundCamera, belief: Belief) -> None:
    """Draws the believed centreline, with lane edges when the path is sane."""
    path = belief.path_xy
    if belief.waypoints_xy is None or is_drivable(belief.waypoints_xy):
        along = np.gradient(path, axis=0)
        length = np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
        normal = np.column_stack([-along[:, 1], along[:, 0]]) / length
        for side in (1, -1):
            edge = path + side * belief.half_width_m * normal
            # Inside a tight bend the offset curve runs backwards: drop that bit.
            forward = (np.gradient(edge, axis=0) * along).sum(axis=1) > 0
            edge = np.where(forward[:, None], edge, np.nan)
            stroke(image, camera.project(edge), LANE, 3)
    stroke(image, camera.project(path), LANE, 1.5)
    if belief.waypoints_xy is not None:
        for pixel in camera.project(belief.waypoints_xy):
            dot(image, pixel, LANE, 5)


def scan(image: np.ndarray, camera: GroundCamera, belief: Belief) -> None:
    """Draws where the 16 rays end and joins neighbouring hits into an edge."""
    pixels = camera.project(belief.ray_xy)
    gaps = np.linalg.norm(np.diff(belief.ray_xy, axis=0), axis=1)
    for i, gap in enumerate(gaps):
        if belief.ray_hit[i] and belief.ray_hit[i + 1] and gap < EDGE_GAP_M:
            between = np.linspace(belief.ray_xy[i], belief.ray_xy[i + 1], 6)
            stroke(image, camera.project(between), SCAN, 3)
    for pixel, hit in zip(pixels, belief.ray_hit):
        dot(image, pixel, SCAN, 5 if hit else 4, filled=bool(hit))


def paint_mask(image: np.ndarray, belief: Belief) -> None:
    """Tints the segmented paint and outlines it."""
    height, width = image.shape[:2]
    mask = cv2.resize(belief.mask.astype(np.float32), (width, height),
                      interpolation=cv2.INTER_LINEAR) > 0.5
    image[mask] = (0.55 * image[mask] + 0.45 * np.array(LANE)).astype(np.uint8)
    outlines, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    unit = _unit(image)
    cv2.drawContours(image, outlines, -1, INK, max(2, round(4 * unit)), cv2.LINE_AA)
    cv2.drawContours(image, outlines, -1, LANE, max(1, round(2 * unit)), cv2.LINE_AA)


def legend(image: np.ndarray, belief: Belief) -> None:
    """Writes the one-line legend at the top left."""
    unit = _unit(image)
    x, y = 8 * unit, 8 * unit
    words = {
        "state": "CNN lane: lateral + heading + curvature",
        "waypoints": "CNN lane: 6 waypoints",
        "scan": "CNN lane edge: ray hit",
        "mask": "CNN paint mask",
    }[belief.kind]
    color = SCAN if belief.kind == "scan" else LANE
    end = text(image, "     " + words, x, y)
    dot(image, np.array([x + 11 * unit, y + 11 * unit]), color, 4)
    if belief.kind == "scan":
        text(image, "     no edge within 2 m", end, y)
        dot(image, np.array([end + 11 * unit, y + 11 * unit]), color, 4, filled=False)


def notices(image: np.ndarray, warnings: Sequence[str], caveat: str | None,
            label: str) -> None:
    """Writes warnings, the calibration caveat and the frame's label."""
    unit = _unit(image)
    x, y = 8 * unit, 34 * unit
    for words in warnings:
        x = text(image, words, x, y, color=INK, plate=WARN, size=0.5) + 6 * unit
    edge = image.shape[1] - 8 * unit
    if caveat:
        text(image, caveat, edge, 8 * unit, color=WARN, size=0.38, right=True)
    if label:
        text(image, label, edge, 30 * unit, color=MUTED, size=0.34, right=True)


def strip(width: int, height: int, readings: Sequence[tuple[str, str]],
          steer: float | None, steer_history: Sequence[tuple[float, float]],
          seconds: float) -> np.ndarray:
    """Draws the telemetry strip that goes under the image.

    Args:
        width: Strip width, the same as the image.
        height: Strip height.
        readings: (label, value) pairs, left to right.
        steer: Commanded steering now, -1..1 with + left; None hides the plot.
        steer_history: Recent (age in seconds, steering) pairs, oldest first.
        seconds: Time span of the steering plot.

    Returns:
        The strip image.
    """
    bar = np.full((height, width, 3), INK, np.uint8)
    unit = _unit(bar)
    plot = 104 * unit if steer is not None else 0
    column = (width - plot - 16 * unit) / max(len(readings), 1)
    for i, (label, value) in enumerate(readings):
        x = 4 * unit + i * column
        text(bar, label, x, 5 * unit, size=0.36, color=MUTED, plate=None)
        text(bar, value, x, 23 * unit, size=0.46, plate=None)
    if steer is None:
        return bar

    left, right = width - plot, width - 34 * unit
    top, bottom = 10 * unit, height - 10 * unit
    middle, reach = (top + bottom) / 2, (bottom - top) / 2
    line = max(1, round(unit))
    cv2.line(bar, (round(left), round(middle)), (round(right), round(middle)),
             (90, 85, 80), line)
    if len(steer_history) > 1:
        points = np.array([[right - age / seconds * (right - left),
                            middle - np.clip(value, -1, 1) * reach]
                           for age, value in steer_history])
        cv2.polylines(bar, [np.round(points).astype(np.int32)], False, PAPER, line,
                      cv2.LINE_AA)
    dot(bar, np.array([right, middle - np.clip(steer, -1, 1) * reach]), PAPER, 3)
    text(bar, "L", right + 6 * unit, top - 7 * unit, size=0.36, color=MUTED, plate=None)
    text(bar, "R", right + 6 * unit, bottom - 12 * unit, size=0.36, color=MUTED,
         plate=None)
    return bar
