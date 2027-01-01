"""Real-look painting (border, room, mat) for the frames of the car-lens corpus."""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from deepracer_genesis import measurements
from deepracer_genesis.analysis.overlay.camera import GroundCamera, lens_forward_m
from deepracer_genesis.randomization.car_lens import NOMINAL_F_PX, NOMINAL_K1
from experiments.perception.real_look.paint import LOOKS, Painter, through_camera
from experiments.perception.real_look.part_map import part_map
from experiments.perception.real_look.parts import (
    HEIGHT,
    SIM_CAMERA,
    WIDTH,
    split_parts,
)

PARTS = "parts.npy"
STEP_M = 0.07  # floor passed per frame at 1 m/s, so wrinkles slide as on a drive
#: jitter: camera colours only. border and real: the pilot's looks. All three share the jitter.
LOOK_ARMS = {"jitter": None, "border": LOOKS["border"], "real": LOOKS["real"]}
#: mix: half of the stacks keep the plain look. long: three times the training steps. longest: nine times.
LOOK_ARMS |= dict.fromkeys(("mix", "real_long", "mix_long", "speed_long", "edge_long", "wide_long",
                           "mix_longest", "wide_longest", "narrow_long", "narrow_longest",
                           "unet_map", "unet_joint"), LOOKS["real"])
MIXED = ("mix", "mix_long", "speed_long", "edge_long", "wide_long", "mix_longest", "wide_longest",
         "narrow_long", "narrow_longest", "unet_map", "unet_joint")


def lens_floor() -> np.ndarray:
    """Return ``(H, W, 2)`` floor metres seen by each pixel of the car lens."""
    camera = GroundCamera(
        NOMINAL_F_PX,
        NOMINAL_K1,
        0.0,
        SIM_CAMERA.pitch_deg,
        SIM_CAMERA.height_m,
        lens_forward_m(measurements.current()),
        640,
        480,
    ).resized(WIDTH)
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    pixels = np.column_stack([cols.ravel(), rows.ravel()])
    return camera.to_floor(pixels).reshape(HEIGHT, WIDTH, 2)


def split_track(path: Path) -> str:
    """Save part code and floor size for every stored frame of one track."""
    if not (path / PARTS).is_file():
        low, floor = np.load(path / "low.npy", mmap_mode="r"), lens_floor()
        out = np.empty((len(low), HEIGHT, WIDTH, 2), np.uint8)
        for i, rgb in enumerate(low):
            out[i] = np.stack(split_parts(rgb, floor), -1)
        partial = path / f"{PARTS}.partial"
        with partial.open("wb") as handle:
            np.save(handle, out)
        partial.rename(path / PARTS)
    return path.parts[-2]


@cache
def _painter(arm: str, device: torch.device) -> Painter:
    painter = Painter(LOOK_ARMS[arm], device)
    floor = torch.from_numpy(lens_floor()).float().to(device)
    painter._floor = floor.nan_to_num(0.0)
    painter._fade = (1.0 / floor[..., 0].nan_to_num(1e3).clamp(min=1.0))[None, None]
    return painter


def dress(images: Tensor, arm: str, pose: Tensor | None = None) -> Tensor:
    """Turn ``(B, K, C, H, W)`` colours or part codes into jittered network input.

    Args:
        images: RGB in [0, 1] for "jitter", part code and size channels for the
            painted arms, and both (RGB first) for the mixed arms.
        arm: A key of ``LOOK_ARMS``.
        pose: ``(B, K, 4)`` true path of each stack, or None to slide the floor as at
            1 m/s. A network that must read speed needs the true path.

    Returns:
        ``(B, 3 K, H, W)`` images, oldest frame first.
    """
    if arm == "jitter":
        return through_camera(images.movedim(2, -1))
    return dress_with_map(images, arm, pose)[0]


def dress_with_map(
    images: Tensor, arm: str, pose: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Like ``dress`` for a painted arm, with the true map of the newest picture.

    Args:
        images: Part code and size channels, after RGB for the mixed arms.
        arm: A painted key of ``LOOK_ARMS``.
        pose: ``(B, K, 4)`` true path of each stack, or None.

    Returns:
        The network input of ``dress`` and ``(B, H, W)`` map classes.
    """
    plain = None
    if arm in MIXED:
        plain, images = images[:, :, :3], images[:, :, 3:]
    stacks, frames = images.shape[:2]
    if pose is None:
        # Straight at 1 m/s with a mild turn of the view.
        back = torch.arange(1 - frames, 1, device=images.device).float()
        pose = torch.zeros((stacks, frames, 4), device=images.device)
        pose[..., 0] = back * STEP_M
        pose[..., 2] = back * (torch.rand((stacks, 1), device=images.device) - 0.5) * 0.1
    code, size = images[:, :, 0], images[:, :, 1]
    painted, classes = _painter(arm, images.device).paint_with_map(code, size, pose)
    classes = classes[:, -1]
    if plain is not None:
        keep = torch.rand(stacks, device=images.device) < 0.5
        plain = plain.movedim(2, -1)
        painted = torch.where(keep[:, None, None, None, None], plain, painted)
        unpainted = part_map(code[:, -1], size[:, -1])
        classes = torch.where(keep[:, None, None], unpainted, classes)
    return through_camera(painted), classes


def main() -> None:
    from experiments.perception.real_look.lens_heads import _corpus
    from experiments.perception.real_look.lens_corpus import policy_split

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    data = _corpus("base", "base", "train", policy_split()["train"])
    paths = [Path(frames.target.filename).parent for frames in data.values()]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, name in enumerate(pool.map(split_track, paths), 1):
            print(f"{i}/{len(paths)} {name}", flush=True)


if __name__ == "__main__":
    main()
