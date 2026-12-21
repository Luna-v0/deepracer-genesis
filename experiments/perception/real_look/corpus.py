"""Turns the collected parquet frames into part-map arrays and serves random stacks.

``python -m experiments.perception.real_look.corpus <corpus>/train`` builds the arrays.
"""

from __future__ import annotations

import io
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch import Tensor

from deepracer_genesis.perception.dataset import valid_curvatures
from deepracer_genesis.perception.model import CHANNEL_NAMES
from experiments.perception.real_look.parts import floor_grid
from experiments.perception.real_look.parts import split_parts

FRAMES = 4
ARRAYS = ("code", "size", "pose", "target")
WORKERS = 5
#: What a left-right flip does to CHANNEL_NAMES: only the speed keeps its sign.
MIRROR_SIGN = tuple(1.0 if name == "speed" else -1.0 for name in CHANNEL_NAMES)


def build_track(folder: Path) -> None:
    """Writes the part maps, poses, labels and valid stack ends beside the shards."""
    tables = [pq.read_table(p) for p in sorted(folder.glob("rollout_*.parquet"))]
    floor = floor_grid()
    parts = [
        split_parts(np.asarray(Image.open(io.BytesIO(png)).convert("RGB")), floor)
        for table in tables
        for png in table["image"].to_pylist()
    ]

    def column(name: str) -> np.ndarray:
        return np.concatenate([np.stack(t[name].to_numpy()) for t in tables])

    target = column("state")[:, : len(CHANNEL_NAMES)].astype(np.float32)
    car, step, episode = column("env"), column("t"), column("episode")
    first = np.arange(len(car) - FRAMES + 1)
    last = first + FRAMES - 1
    whole = (car[first] == car[last]) & (episode[first] == episode[last])
    whole &= step[last] - step[first] == FRAMES - 1
    np.save(folder / "code.npy", np.stack([code for code, _ in parts]))
    np.save(folder / "size.npy", np.stack([size for _, size in parts]))
    np.save(folder / "pose.npy", column("pose").astype(np.float32))
    np.save(folder / "target.npy", target)
    np.save(folder / "last.npy", last[whole & valid_curvatures(target)[last]])


class StackSampler:
    """Random access to every whole four-frame stack of a corpus.

    Attributes:
        tracks: Track names, in the order ``ends`` refers to.
        ends: ``(N, 2)`` track index and newest row of each stack.
    """

    def __init__(self, corpus: Path) -> None:
        folders = sorted(p.parent for p in corpus.glob("*/last.npy"))
        self.tracks = [folder.name for folder in folders]
        self._data = [
            {name: np.load(folder / f"{name}.npy", mmap_mode="r") for name in ARRAYS}
            for folder in folders
        ]
        self.ends = np.concatenate(
            [
                np.column_stack([np.full(len(last), i), last])
                for i, folder in enumerate(folders)
                for last in [np.load(folder / "last.npy")]
            ]
        )

    def __len__(self) -> int:
        return len(self.ends)

    def batch(self, picks: np.ndarray, device: torch.device | str) -> dict[str, Tensor]:
        """Loads the chosen stacks.

        Args:
            picks: Indices into ``ends``.
            device: Where the tensors go.

        Returns:
            ``code``, ``size`` and ``pose`` per frame, oldest first, and the newest
            frame's ``target``.
        """
        chosen: dict[str, list[np.ndarray]] = {name: [] for name in ARRAYS}
        for track, row in self.ends[picks]:
            rows = slice(row - FRAMES + 1, row + 1)
            for name in ("code", "size", "pose"):
                chosen[name].append(self._data[track][name][rows])
            chosen["target"].append(self._data[track]["target"][row])
        return {
            name: torch.from_numpy(np.stack(values)).to(device)
            for name, values in chosen.items()
        }


def mirror_half(image: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """Flips a random half of finished pictures left-right, with their labels.

    Args:
        image: ``(B, C, H, W)`` pictures.
        target: ``(B, 7)`` labels in ``CHANNEL_NAMES`` order.

    Returns:
        The pictures and labels, about half of them mirrored.
    """
    flip = torch.rand(len(image), device=image.device) < 0.5
    sign = torch.tensor(MIRROR_SIGN, device=image.device)
    image = torch.where(flip[:, None, None, None], image.flip(-1), image)
    return image, torch.where(flip[:, None], target * sign, target)


def main() -> None:
    """Builds the arrays of every collected track that lacks them."""
    corpus = Path(sys.argv[1])
    folders = [p.parent for p in sorted(corpus.glob("*/meta.json"))]
    todo = [folder for folder in folders if not (folder / "last.npy").exists()]
    with ProcessPoolExecutor(WORKERS) as pool:
        for folder, _ in zip(todo, pool.map(build_track, todo), strict=True):
            print("built", folder.name, flush=True)


if __name__ == "__main__":
    main()
