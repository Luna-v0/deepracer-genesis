"""Splits a flat-coloured simulator frame into road, dash, outside and sky.

Outside pixels also store their floor distance from the road, to draw a line there.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

from deepracer_genesis import measurements
from deepracer_genesis.analysis.overlay.camera import GroundCamera
from deepracer_genesis.analysis.overlay.camera import lens_forward_m

HEIGHT, WIDTH = 120, 160
SKY, ROAD, DASH = 0, 1, 2
#: Codes from here up are outside: OUTSIDE + centimetres from the road edge.
OUTSIDE = 3
MAX_CM = 255 - OUTSIDE
#: Colours the unrandomised simulator draws (road is the commonest shade).
FLAT_COLOURS = {SKY: (0, 0, 0), ROAD: (98, 101, 117), DASH: (255, 255, 67)}
OUTSIDE_COLOUR = (255, 255, 255)

#: The camera of the corpus: 52 deg vertical, 12.3 deg down, 13.5 cm up.
SIM_CAMERA = GroundCamera(
    focal_px=(HEIGHT / 2) / math.tan(math.radians(26)),
    k1=0.0,
    k2=0.0,
    pitch_deg=12.3,
    height_m=0.135,
    forward_m=lens_forward_m(measurements.current()),
    width=WIDTH,
    height=HEIGHT,
    fisheye=False,
)


def floor_grid(camera: GroundCamera = SIM_CAMERA) -> np.ndarray:
    """Returns ``(H, W, 2)`` car-frame metres seen by each pixel, NaN above horizon.

    Args:
        camera: A camera with ``WIDTH`` x ``HEIGHT`` pixels.
    """
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    pixels = np.column_stack([cols.ravel(), rows.ravel()])
    return camera.to_floor(pixels).reshape(HEIGHT, WIDTH, 2)


def classify(rgb: np.ndarray) -> np.ndarray:
    """Labels each pixel SKY, ROAD, DASH or OUTSIDE by its flat colour.

    Args:
        rgb: ``(H, W, 3)`` uint8 frame collected without appearance randomisation.

    Returns:
        ``(H, W)`` uint8 labels.
    """
    red, blue = rgb[..., 0], rgb[..., 2]
    label = np.full(rgb.shape[:2], ROAD, np.uint8)
    label[rgb.max(-1) < 32] = SKY
    label[(red > 200) & (blue < 160)] = DASH
    label[(red > 200) & (blue >= 160)] = OUTSIDE
    # The mesh seam behind the white line shows as dotted road pixels: a road pixel
    # with at most two paved neighbours (3x3) belongs to the outside.
    paved = (label == ROAD) | (label == DASH)
    neighbours = uniform_filter(paved.astype(np.float32), 3, mode="nearest") * 9
    label[(label == ROAD) & (neighbours < 3.5)] = OUTSIDE
    return label


def split_parts(rgb: np.ndarray, floor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encodes a frame as part codes plus the floor size of each outside pixel.

    Args:
        rgb: ``(H, W, 3)`` uint8 frame in flat colours.
        floor: The grid from :func:`floor_grid`.

    Returns:
        ``(code, size_cm)``, both ``(H, W)`` uint8. An outside pixel spans floor
        distances ``code - OUTSIDE`` to ``code - OUTSIDE + size_cm`` from the road.
    """
    return encode_parts(classify(rgb), floor)


def encode_parts(code: np.ndarray, floor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Adds distance-to-edge and pixel size to an already classified frame."""
    code = code.copy()
    size = np.zeros_like(code)
    outside = code == OUTSIDE
    seen = np.isfinite(floor[..., 0])
    paved = (code == ROAD) | (code == DASH)
    edge = paved & binary_dilation(outside, np.ones((3, 3))) & seen
    code[outside], size[outside] = 255, 255
    wanted = outside & seen
    if edge.any() and wanted.any():
        edge_pixels, pixels = np.argwhere(edge), np.argwhere(wanted)
        metres, nearest = cKDTree(floor[edge]).query(floor[wanted])
        steps = np.linalg.norm(pixels - edge_pixels[nearest], axis=1)
        pixel_cm = 100 * metres / np.maximum(steps, 1)
        start_cm = 100 * metres - pixel_cm
        code[wanted] = OUTSIDE + np.clip(np.rint(start_cm), 0, MAX_CM)
        size[wanted] = np.clip(np.rint(pixel_cm), 1, 255)
    return code, size
