"""Draw what a perception CNN believes on top of the camera frame it saw.

Needs only numpy and OpenCV at import; see ``docs/guides/camera-overlay.md``.
"""

from deepracer_genesis.analysis.overlay.calibration import SessionCalibration
from deepracer_genesis.analysis.overlay.calibration import fit_mount
from deepracer_genesis.analysis.overlay.camera import GroundCamera
from deepracer_genesis.analysis.overlay.heads import Belief
from deepracer_genesis.analysis.overlay.heads import decode_mask
from deepracer_genesis.analysis.overlay.heads import decode_output
from deepracer_genesis.analysis.overlay.heads import load_layout
from deepracer_genesis.analysis.overlay.render import OverlayRenderer
from deepracer_genesis.analysis.overlay.render import render_run

__all__ = [
    "Belief",
    "GroundCamera",
    "OverlayRenderer",
    "SessionCalibration",
    "decode_mask",
    "decode_output",
    "fit_mount",
    "load_layout",
    "render_run",
]
