"""Camera mounts of the standing car, turned into the simulator's two camera settings.

The mount settings add to the camera link of the car model, which settles on its wheels
below and flatter than the model file says.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos
from math import radians

from deepracer_genesis.experiment.spec import CAMERA_LINK_TILT_DEG

# The camera link of the standing simulated car (experiments/camera_pose.py, 26 Dec).
LINK_HEIGHT_M = 0.1331
LINK_TILT_DEG = 13.6


@dataclass(frozen=True)
class Mount:
    """Where the lens of the standing car is.

    Attributes:
        height_m: Lens above the floor, in metres.
        tilt_deg: View below the horizontal, in degrees.
    """

    height_m: float
    tilt_deg: float

    @property
    def height_change_m(self) -> float:
        """Value for ``camera_mount_height_m``; it moves along the tilted link's up axis."""
        return (self.height_m - LINK_HEIGHT_M) / cos(radians(LINK_TILT_DEG))

    @property
    def tilt_setting_deg(self) -> float:
        """Value for ``camera_tilt_deg``, which counts from the link's 15 degrees."""
        return self.tilt_deg + CAMERA_LINK_TILT_DEG - LINK_TILT_DEG


REAL = Mount(0.135, 12.3)  # the car, by ruler
SHIFTED = Mount(0.150, 10.0)  # the other mount that the older recordings suggest
TRAINED_BEFORE = Mount(0.108, 10.9)  # what -0.025 and 12.3 gave
# Spread of the new training pictures, uniform, one draw per car.
HEIGHTS_M = (0.120, 0.155)
TILTS_DEG = (8.5, 14.5)
