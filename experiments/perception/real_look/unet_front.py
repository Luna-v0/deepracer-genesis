"""A U-Net that makes a part map, and a small head that reads only the map."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor
from torch import nn
from torch.nn.functional import avg_pool2d

from experiments.perception.real_look.part_map import MAP_CLASSES

IN_CHANNELS = 12  # four RGB pictures, oldest first
UNET_BASE = 8  # channels of the first level; the monday_portfolio segmenter has 16
UNET_DEPTH = 3
MAP_DOWN = 4  # the head reads the map at 30 x 40
HEAD_CHANNELS = (16, 32, 32)
HEAD_HIDDEN = 128
INPUT_HW = (120, 160)
MAP_WEIGHT = 0.1  # weight of the map loss, as in the partmap arm
FRONT_FILE = "unet_front.pt"


def _double_conv(channels_in: int, channels_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, padding=1),
        nn.GroupNorm(4, channels_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(channels_out, channels_out, 3, padding=1),
        nn.GroupNorm(4, channels_out),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """The layout of the monday_portfolio segmenter with one output per map class."""

    def __init__(self, base: int, depth: int) -> None:
        """Builds the way down, the way up and the class layer.

        Args:
            base: Channels of the first level; every level down doubles them.
            depth: Number of halvings of the picture.
        """
        super().__init__()
        widths = [base * 2**level for level in range(depth + 1)]
        self.enc = nn.ModuleList(
            _double_conv(before, width)
            for before, width in zip((IN_CHANNELS, *widths[:-1]), widths, strict=True)
        )
        self.down = nn.MaxPool2d(2)
        levels = range(depth - 1, -1, -1)
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(widths[i + 1], widths[i], 2, stride=2) for i in levels
        )
        self.dec = nn.ModuleList(_double_conv(widths[i] * 2, widths[i]) for i in levels)
        self.head = nn.Conv2d(widths[0], MAP_CLASSES, 1)

    def forward(self, images: Tensor) -> Tensor:
        """Gives ``(B, classes, H, W)`` logits for the newest picture.

        Args:
            images: ``(B, 12, H, W)`` picture stack in [0, 1].
        """
        skips = []
        values = images
        for block in self.enc[:-1]:
            values = block(values)
            skips.append(values)
            values = self.down(values)
        values = self.enc[-1](values)
        for up, block, skip in zip(self.up, self.dec, reversed(skips), strict=True):
            values = block(torch.cat((up(values), skip), dim=1))
        return self.head(values)


class MapHead(nn.Module):
    """Reads the road values from the class probabilities at low resolution."""

    def __init__(self, n_targets: int) -> None:
        """Builds three halving layers and two dense layers.

        Args:
            n_targets: Number of road values.
        """
        super().__init__()
        layers: list[nn.Module] = []
        before = MAP_CLASSES
        height, width = (side // MAP_DOWN for side in INPUT_HW)
        for channels in HEAD_CHANNELS:
            layers += [nn.Conv2d(before, channels, 3, stride=2, padding=1), nn.ReLU()]
            before = channels
            height, width = (height + 1) // 2, (width + 1) // 2
        layers += [
            nn.Flatten(),
            nn.Linear(before * height * width, HEAD_HIDDEN),
            nn.ReLU(),
            nn.Linear(HEAD_HIDDEN, n_targets),
        ]
        self.layers = nn.Sequential(*layers)

    def forward(self, probabilities: Tensor) -> Tensor:
        """Gives ``(B, n_targets)`` road values.

        Args:
            probabilities: ``(B, classes, H / MAP_DOWN, W / MAP_DOWN)`` small map.
        """
        return self.layers(probabilities)


class UNetFront(nn.Module):
    """Picture stack to part map to road values.

    Attributes:
        arch: The constructor arguments, stored in checkpoints.
    """

    def __init__(
        self,
        head_trains_unet: bool,
        n_targets: int = 10,
        base: int = UNET_BASE,
        depth: int = UNET_DEPTH,
    ) -> None:
        """Builds the U-Net and the head.

        Args:
            head_trains_unet: Whether the road loss also changes the U-Net.
            n_targets: Number of road values.
            base: Channels of the first U-Net level.
            depth: Number of U-Net halvings.
        """
        super().__init__()
        self.arch = {
            "head_trains_unet": head_trains_unet,
            "n_targets": n_targets,
            "base": base,
            "depth": depth,
        }
        self.unet = UNet(base, depth)
        self.head = MapHead(n_targets)

    def predict_map(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Gives the road values and the map logits.

        Args:
            images: ``(B, 12, H, W)`` picture stack in [0, 1].
        """
        logits = self.unet(images)
        probabilities = avg_pool2d(logits.softmax(dim=1), MAP_DOWN)
        if not self.arch["head_trains_unet"]:
            probabilities = probabilities.detach()
        return self.head(probabilities), logits

    def forward(self, images: Tensor) -> Tensor:
        """Gives the road values only, like ``PerceptionCNN``.

        Args:
            images: ``(B, 12, H, W)`` picture stack in [0, 1].
        """
        return self.predict_map(images)[0]


def save_front(model: UNetFront, path: Path, frame_interval_s: float) -> None:
    """Writes the network with its sizes.

    Args:
        model: The trained network.
        path: File to write.
        frame_interval_s: Seconds between the stacked pictures.
    """
    payload = {
        "arch": model.arch,
        "state_dict": model.state_dict(),
        "frame_interval_s": frame_interval_s,
    }
    torch.save(payload, path)


def load_front(path: Path) -> UNetFront:
    """Reads a network written by ``save_front``, on the CPU and ready to use.

    Args:
        path: The checkpoint file.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = UNetFront(**payload["arch"])
    model.load_state_dict(payload["state_dict"])
    return model.eval()
