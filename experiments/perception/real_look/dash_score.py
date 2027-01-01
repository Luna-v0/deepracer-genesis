"""Distance from the predicted road points to the visible yellow dashes on real pictures.

The measure of ``reports/2026-12-24_longer_networks/check_dashes.py``, table "all dashes,
moving": every picture of four drives, without those where the car stood still.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import cv2
import numpy as np
import torch
from torch import nn

from experiments.perception.real_look.waypoint_geometry import DISTANCES

DASH_FILE = "real_dashes.npz"
STILL_CHANGE = 1.5  # mean grey change below which a picture repeats the one before
BATCH = 64


def moving_pictures(common: ModuleType) -> list[tuple[str, int]]:
    """Lists ``(drive, frame)`` of every real picture stack taken while the car moved.

    Args:
        common: The loader of the real drives, from ``lens_heads._bend_source``.
    """
    kept = []
    for run, folder in common.RUN_DIR.items():
        previous = None
        count = len(list((common.DATA / folder / "frames").glob("f_*.jpg")))
        for index in range(3, count):
            pictures = common.real_frames(run, index)
            if any(picture is None for picture in pictures):
                continue
            grey = cv2.cvtColor(pictures[-1], cv2.COLOR_BGR2GRAY)
            small = cv2.resize(grey, (80, 60), interpolation=cv2.INTER_AREA).astype(float)
            if previous is None or np.abs(small - previous).mean() >= STILL_CHANGE:
                kept.append((run, index))
            previous = small
    return kept


@torch.inference_mode()
def score_dashes(model: nn.Module, device: str, out: Path) -> dict:
    """Measures one network and keeps the error of every picture and point.

    Args:
        model: A network that maps picture stacks to road values.
        device: Where the network lives.
        out: ``.npz`` file for the drive, frame and errors of every picture.

    Returns:
        Number of pictures, and mean error in metres (None where no point met a dash)
        and count per road point.
    """
    from experiments.perception.real_look.lens_heads import _bend_source
    from experiments.perception.real_look.lens_heads import decode
    from experiments.perception.real_look.real_bend_check import _frame
    from experiments.perception.real_look.real_bend_check import lateral_errors

    common = _bend_source()
    pictures = moving_pictures(common)
    if not pictures:
        raise ValueError("No real pictures were readable")
    errors = []
    for start in range(0, len(pictures), BATCH):
        part = pictures[start : start + BATCH]
        stacks = [common.stack(common.real_frames(run, i))[0] for run, i in part]
        images = torch.as_tensor(np.stack(stacks), device=device)
        points = decode(model(images).cpu().numpy()).points
        for (run, index), path in zip(part, points, strict=True):
            dashes = _frame(common, {"run": run, "frame": index}).dashes
            found = lateral_errors(path, dashes)
            errors.append([np.nan if error is None else error for error in found])
    values = np.array(errors, dtype=float)
    runs, frames = zip(*pictures, strict=True)
    np.savez(out, runs=np.array(runs), frames=np.array(frames), errors=values)
    seen = np.isfinite(values).sum(axis=0)
    total = np.nansum(values, axis=0)
    mean = [float(value / n) if n else None for value, n in zip(total, seen, strict=True)]
    return {
        "pictures": len(pictures),
        "distance_m": [float(distance) for distance in DISTANCES],
        "mean_error_m": mean,
        "count": seen.tolist(),
    }
