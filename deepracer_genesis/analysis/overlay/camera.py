"""One ground-plane camera: car-frame metres to pixels and back.

Car frame: x forward, y left, origin on the floor under the sim's base_link.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from deepracer_genesis import measurements

#: Points closer than this to the lens plane are treated as behind the camera.
MIN_DEPTH_M = 0.03


def lens_forward_m(ms: measurements.CarMeasurements) -> float:
    """Returns how far the lens sits ahead of base_link, from the URDF mount chain."""
    pitch = ms.urdf_zed_joint_pitch_rad
    along, _, up = ms.urdf_zed_link_to_camera_link_m
    return (ms.urdf_base_to_chassis_m[0] + ms.urdf_chassis_to_zed_joint_m[0]
            + along * math.cos(pitch) + up * math.sin(pitch))


@dataclass(frozen=True)
class GroundCamera:
    """A pitched camera looking at a flat floor.

    Attributes:
        focal_px: Focal length in pixels of the image being drawn on.
        k1: Fisheye coefficient on angle^2 (OpenCV ``fisheye`` convention).
        k2: Fisheye coefficient on angle^4.
        pitch_deg: Pitch below horizontal.
        height_m: Lens height above the floor.
        forward_m: Lens position ahead of the car-frame origin.
        width: Image width in pixels.
        height: Image height in pixels.
        fisheye: False ignores k1 and k2 and projects as a pinhole.
    """

    focal_px: float
    k1: float
    k2: float
    pitch_deg: float
    height_m: float
    forward_m: float
    width: int
    height: int
    fisheye: bool = True

    @classmethod
    def measured(cls, *, pitch_deg: float | None = None,
                 height_m: float | None = None) -> GroundCamera:
        """Builds the real car's camera from ``measurements.current()``.

        Args:
            pitch_deg: Session pitch; None keeps the measured value.
            height_m: Session lens height; None keeps the measured value.

        Returns:
            The camera at the measured 640x480 frame size.
        """
        ms = measurements.current()
        rows, cols = ms.image_hw
        return cls(
            focal_px=ms.fisheye_f_px, k1=ms.fisheye_k1, k2=ms.fisheye_k2,
            pitch_deg=ms.pitch_deg if pitch_deg is None else pitch_deg,
            height_m=ms.lens_height_m if height_m is None else height_m,
            forward_m=lens_forward_m(ms), width=cols, height=rows)

    def resized(self, width: int) -> GroundCamera:
        """Returns the same camera for an image resized to ``width`` pixels."""
        factor = width / self.width
        return replace(self, focal_px=self.focal_px * factor, width=width,
                       height=round(self.height * factor))

    # The fit in measurements.py is in the angle from the optical axis, not in
    # its tangent: radius = f * (a + k1 a^3 + k2 a^5). Only this form gives the
    # measured 64.8 x 47.2 deg field of view back.
    @cached_property
    def max_angle(self) -> float:
        """Largest usable angle from the optical axis, in radians.

        Past it the polynomial folds back, and points far outside the view
        would reappear inside the image.
        """
        if not self.fisheye:
            return math.radians(89.0)
        roots = np.roots([5 * self.k2, 3 * self.k1, 1.0])
        turning = [r.real for r in roots if abs(r.imag) < 1e-12 and r.real > 0]
        return min([math.sqrt(r) for r in turning] + [math.radians(89.0)])

    def image_radius(self, angle: np.ndarray) -> np.ndarray:
        """Returns the image radius, in focal lengths, of a ray at ``angle``."""
        if not self.fisheye:
            return np.tan(angle)
        return angle * (1 + self.k1 * angle**2 + self.k2 * angle**4)

    def project(self, points_xy: np.ndarray) -> np.ndarray:
        """Projects floor points into the image.

        Args:
            points_xy: ``(N, 2)`` car-frame points in metres.

        Returns:
            ``(N, 2)`` pixels (u right, v down); NaN for points behind the lens
            or beyond ``max_angle``. Points may lie outside the image.
        """
        points = np.asarray(points_xy, dtype=float).reshape(-1, 2)
        sin, cos = math.sin(math.radians(self.pitch_deg)), math.cos(
            math.radians(self.pitch_deg))
        ahead, left = points[:, 0] - self.forward_m, points[:, 1]
        depth = ahead * cos + self.height_m * sin
        down = self.height_m * cos - ahead * sin
        depth = np.where(depth > MIN_DEPTH_M, depth, np.nan)
        x, y = -left / depth, down / depth
        tangent = np.hypot(x, y)
        angle = np.arctan(tangent)
        with np.errstate(invalid="ignore"):
            angle = np.where(angle < self.max_angle, angle, np.nan)
        gain = self.focal_px * self.image_radius(angle) / np.maximum(tangent, 1e-12)
        return np.column_stack([gain * x + self.width / 2, gain * y + self.height / 2])

    def to_floor(self, pixels: np.ndarray) -> np.ndarray:
        """Back-projects pixels onto the floor.

        Args:
            pixels: ``(N, 2)`` pixel coordinates.

        Returns:
            ``(N, 2)`` car-frame metres; NaN at or above the horizon and
            outside the lens model's valid range.
        """
        pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
        offset = (pixels - [self.width / 2, self.height / 2]) / self.focal_px
        seen = np.hypot(offset[:, 0], offset[:, 1])
        # Bisection: the radius increases on [0, max_angle], so this cannot
        # land on the folded branch the way Newton steps can.
        low, high = np.zeros_like(seen), np.full_like(seen, self.max_angle)
        for _ in range(50):
            middle = (low + high) / 2
            below = self.image_radius(middle) < seen
            low, high = np.where(below, middle, low), np.where(below, high, middle)
        angle = np.where(seen <= self.image_radius(self.max_angle), low, np.nan)
        x, y = (offset * (np.tan(angle) / np.maximum(seen, 1e-12))[:, None]).T
        sin, cos = math.sin(math.radians(self.pitch_deg)), math.cos(
            math.radians(self.pitch_deg))
        down = sin + y * cos
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = np.where(down > 1e-6, self.height_m / down, np.nan)
        return np.column_stack([depth * (cos - y * sin) + self.forward_m, -depth * x])

    def visible(self, pixels: np.ndarray) -> np.ndarray:
        """Returns which projected pixels fall inside the image."""
        with np.errstate(invalid="ignore"):
            return ((pixels[:, 0] >= 0) & (pixels[:, 0] < self.width)
                    & (pixels[:, 1] >= 0) & (pixels[:, 1] < self.height))
