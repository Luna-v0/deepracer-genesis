"""Per-session camera pose: a small JSON, and the fit that produces it."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from deepracer_genesis import measurements
from deepracer_genesis.analysis.overlay.camera import GroundCamera

#: fitted = known floor points photographed in this session; estimated = guessed
#: from the footage itself; default = the calibration in measurements.py.
STATUSES = ("fitted", "estimated", "default")


@dataclass(frozen=True)
class SessionCalibration:
    """What changes between lab sessions: camera mount and lane width.

    Attributes:
        pitch_deg: Camera pitch below horizontal.
        height_m: Lens height above the floor.
        half_width_m: Lane half-width between white-line centres; turns the
            CNN's lateral (in half-widths) into metres.
        status: One of ``STATUSES``; only "fitted" silences the image warning.
        note: Where the numbers come from.
        rms_px: Reprojection error of the fit, if there was one.
    """

    pitch_deg: float
    height_m: float
    half_width_m: float
    status: str = "default"
    note: str = ""
    rms_px: float | None = None

    def __post_init__(self) -> None:
        """Rejects an unknown status or a non-physical mount."""
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")
        if self.height_m <= 0 or self.half_width_m <= 0:
            raise ValueError("height_m and half_width_m must be positive")

    @classmethod
    def default(cls) -> SessionCalibration:
        """Returns the measured car values, not fitted to any session."""
        ms = measurements.current()
        return cls(pitch_deg=ms.pitch_deg, height_m=ms.lens_height_m,
                   half_width_m=ms.track_width_line_centre_m / 2,
                   note="measurements.py")

    @classmethod
    def load(cls, path: Path) -> SessionCalibration:
        """Reads a session JSON; omitted fields keep the measured defaults."""
        document = {"status": "estimated", **json.loads(Path(path).read_text())}
        return replace(cls.default(), **document)

    def save(self, path: Path) -> None:
        """Writes the session JSON."""
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    def camera(self) -> GroundCamera:
        """Returns the measured lens at this session's pitch and height."""
        return GroundCamera.measured(pitch_deg=self.pitch_deg, height_m=self.height_m)


@dataclass(frozen=True)
class MountFit:
    """Result of ``fit_mount``.

    Attributes:
        pitch_deg: Fitted pitch below horizontal.
        height_m: Fitted lens height.
        yaw_deg: How far the car pointed left of the tape's forward axis.
        rms_px: Root-mean-square reprojection error.
        residuals_px: Error of each point; one large value is a bad click.
    """

    pitch_deg: float
    height_m: float
    yaw_deg: float
    rms_px: float
    residuals_px: tuple[float, ...]


def fit_mount(pixels: np.ndarray, floor_points: np.ndarray, *,
              start: GroundCamera | None = None) -> MountFit:
    """Fits camera pitch and height to floor points at known positions.

    Args:
        pixels: ``(N, 2)`` clicked pixels in the full-size frame, N >= 3.
        floor_points: ``(N, 2)`` metres ahead of and left of the lens's foot.
        start: Lens model and initial guess; None uses the measured camera.

    Returns:
        The least-squares mount, with the car's yaw against the tape removed.

    Raises:
        ValueError: If there are too few points or the fit does not settle on
            a physical mount.
    """
    pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
    floor_points = np.asarray(floor_points, dtype=float).reshape(-1, 2)
    if len(pixels) != len(floor_points) or len(pixels) < 3:
        raise ValueError("need at least 3 pixel/floor pairs")
    base = replace(start or GroundCamera.measured(), forward_m=0.0)

    def error(params: np.ndarray) -> np.ndarray:
        pitch, height, yaw = params
        cos, sin = math.cos(yaw), math.sin(yaw)
        # A car turned left by yaw sees the tape turned right by yaw.
        seen = floor_points @ np.array([[cos, -sin], [sin, cos]])
        camera = replace(base, pitch_deg=math.degrees(pitch), height_m=height)
        delta = camera.project(seen) - pixels
        return np.nan_to_num(delta, nan=1e3).ravel()

    params = np.array([math.radians(base.pitch_deg), base.height_m, 0.0])
    current, damping = error(params), 1e-3
    for _ in range(100):
        jacobian = np.column_stack([
            (error(params + step) - current) / 1e-6 for step in np.eye(3) * 1e-6])
        normal = jacobian.T @ jacobian
        step = np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-12),
                               -jacobian.T @ current)
        proposed = error(params + step)
        if proposed @ proposed < current @ current:
            params, current, damping = params + step, proposed, damping / 5
            if np.abs(step).max() < 1e-10:
                break
        else:
            damping *= 5
            if damping > 1e8:
                break
    pitch, height, yaw = params
    if not (0.01 < height < 1.0 and abs(math.degrees(pitch)) < 60):
        raise ValueError("fit did not reach a physical mount; check the point pairs")
    residuals = np.hypot(*current.reshape(-1, 2).T)
    return MountFit(
        pitch_deg=math.degrees(pitch), height_m=float(height),
        yaw_deg=math.degrees(yaw), rms_px=float(np.sqrt(np.mean(residuals**2))),
        residuals_px=tuple(float(r) for r in residuals))
