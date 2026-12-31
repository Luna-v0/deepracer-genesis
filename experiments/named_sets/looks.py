"""Colours and look of the pictures while driving: drawn once for every lap of every car.

They follow the network's training (``real_look.paint``), which draws them once per example.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from deepracer_genesis import measurements
from deepracer_genesis.analysis.overlay.camera import GroundCamera
from deepracer_genesis.analysis.overlay.camera import lens_forward_m
from deepracer_genesis.randomization.car_lens import NOMINAL_F_PX
from deepracer_genesis.randomization.car_lens import NOMINAL_K1
from deepracer_genesis.randomization.visual import sample_world_color
from experiments.named_sets.road_parts import split_pictures
from experiments.perception.real_look.paint import LOOKS
from experiments.perception.real_look.paint import Painter
from experiments.perception.real_look.parts import HEIGHT
from experiments.perception.real_look.parts import SIM_CAMERA
from experiments.perception.real_look.parts import WIDTH
from experiments.perception.real_look.parts import floor_grid

if TYPE_CHECKING:
    from experiments.named_sets.settings import CameraRanges
    from experiments.named_sets.settings import Range

FRAMES = 4  # pictures in a stack
COLOURS = 3
POSE = 4  # x, y, direction, and a number that the painter does not use


def between(ends: Range, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Draws numbers from a range."""
    return ends[0] + (ends[1] - ends[0]) * torch.rand(shape, device=device)


class LapColours:
    """The camera's colours, constant for a lap; only the pixel noise is new in every picture.

    Attributes:
        ranges: What is random.
        chosen: The choices, one row per car: ``matrix``, ``bias``, ``balance``, ``brightness``,
            ``gamma``, ``contrast`` and ``noise``.
    """

    def __init__(self, cars: int, ranges: CameraRanges, device: torch.device) -> None:
        self.ranges = ranges
        self.device = device
        self.chosen = self._draw(cars)

    def _draw(self, cars: int) -> dict[str, torch.Tensor]:
        ranges, one = self.ranges, (cars, 1, 1)
        matrix, bias = sample_world_color(cars, ranges.scene_colour, self.device)
        balance = 1 + ranges.white_balance * between((-1.0, 1.0), (cars, 1, 3), self.device)
        return {
            "matrix": matrix,
            "bias": bias,
            "balance": balance,
            "brightness": between(ranges.brightness, one, self.device),
            "gamma": between(ranges.gamma, one, self.device),
            "contrast": between(ranges.contrast, one, self.device),
            "noise": between(ranges.pixel_noise, one, self.device),
        }

    def restart(self, cars: torch.Tensor) -> None:
        """Draws new colours for cars that start a lap.

        Args:
            cars: Numbers of these cars.
        """
        replace_rows(self.chosen, self._draw(len(cars)), cars)

    def __call__(self, pictures: torch.Tensor) -> torch.Tensor:
        """Changes the colours of every car's pictures.

        Args:
            pictures: ``(cars, pictures, H, W, 3)`` from 0 to 1.
        """
        chosen = self.chosen
        flat = pictures.flatten(1, 3) @ chosen["matrix"].transpose(1, 2) + chosen["bias"]
        flat = (flat.clamp(0, 1) * chosen["brightness"] * chosen["balance"]).clamp(0, 1)
        flat = flat ** chosen["gamma"]
        flat = (flat - 0.5) * chosen["contrast"] + 0.5
        flat = flat + chosen["noise"] * torch.randn_like(flat)
        return flat.clamp(0, 1).view_as(pictures)


class RealLook:
    """Paints the plain pictures of some cars like the real mat and room.

    Attributes:
        share: Share of the laps that get the real look.
        painter: Paints the parts, as in the network's training.
        floor: What every pixel shows of the floor, through our car's camera.
        codes: ``(cars, 4, H, W, 2)`` parts and sizes of the newest pictures, oldest first.
        path: ``(cars, 4, 4)`` where the car was when each picture was taken.
        choices: The painter's random choices for the lap, one row per car.
        painted: ``(cars,)`` whether the lap has the real look.
        started: ``(cars,)`` whether the next picture is the first one of a lap.
    """

    def __init__(self, cars: int, share: float, device: torch.device) -> None:
        self.share = share
        self.painter = Painter(LOOKS["real"], device)
        self.floor = torch.from_numpy(lens_floor()).float().to(device)
        self.painter.see_through(self.floor)
        self.codes = torch.zeros((cars, FRAMES, HEIGHT, WIDTH, 2), dtype=torch.uint8, device=device)
        self.path = torch.zeros((cars, FRAMES, POSE), device=device)
        self.choices = self.painter.draw(cars, self.path)
        self.painted = torch.zeros(cars, dtype=torch.bool, device=device)
        self.started = torch.ones(cars, dtype=torch.bool, device=device)

    def restart(self, cars: torch.Tensor) -> None:
        """Draws a new look for cars that start a lap.

        Args:
            cars: Numbers of these cars.
        """
        replace_rows(self.choices, self.painter.draw(len(cars), self.path), cars)
        self.painted[cars] = torch.rand(len(cars), device=self.path.device) < self.share
        self.started[cars] = True

    def advance(self, newest: torch.Tensor, pose: torch.Tensor, moved: torch.Tensor) -> None:
        """Remembers the parts of the newest pictures; the first one of a lap fills the stack.

        Args:
            newest: ``(cars, 3, H, W)`` plain pictures.
            pose: ``(cars, 3)`` where each car is: x, y and direction.
            moved: ``(cars,)`` which cars took a new picture since the last call.
        """
        code = torch.stack(split_pictures(newest, self.floor), dim=-1)[:, None]
        place = torch.cat((pose, torch.zeros_like(pose[:, :1])), dim=1)[:, None]
        for kept, new in ((self.codes, code), (self.path, place)):
            shape = (-1, *[1] * (kept.dim() - 1))
            rolled = torch.cat((kept[:, 1:], new), dim=1)
            kept.copy_(torch.where(moved.view(shape), rolled, kept))
            kept.copy_(torch.where(self.started.view(shape), new, kept))
        self.started[:] = False

    def __call__(self, plain: torch.Tensor) -> torch.Tensor:
        """Replaces the pictures of the laps that have the real look.

        Args:
            plain: ``(cars, 4, H, W, 3)`` pictures as the simulator draws them.
        """
        code, size = self.codes.unbind(-1)
        painted = self.painter.paint(code, size, self.path, self.choices)
        return torch.where(self.painted[:, None, None, None, None], painted, plain)


class LapLook:
    """Everything that changes a car's pictures for a lap: first the look, then the colours."""

    def __init__(self, cars: int, ranges: CameraRanges, device: torch.device) -> None:
        self.look = RealLook(cars, ranges.real_look_share, device)
        self.colours = LapColours(cars, ranges, device)

    def restart(self, cars: torch.Tensor) -> None:
        """Draws look and colours for cars that start a lap.

        Args:
            cars: Numbers of these cars.
        """
        self.look.restart(cars)
        self.colours.restart(cars)

    def __call__(
        self, stack: torch.Tensor, pose: torch.Tensor, moved: torch.Tensor
    ) -> torch.Tensor:
        """Dresses the picture stacks.

        Args:
            stack: ``(cars, 12, H, W)`` plain pictures from 0 to 1, oldest first.
            pose: See ``RealLook.advance``.
            moved: See ``RealLook.advance``.
        """
        self.look.advance(stack[:, -COLOURS:], pose, moved)
        plain = stack.unflatten(1, (FRAMES, COLOURS)).movedim(2, -1)
        dressed = self.colours(self.look(plain))
        return dressed.movedim(-1, 2).flatten(1, 2)


def replace_rows(
    kept: dict[str, torch.Tensor], new: dict[str, torch.Tensor], cars: torch.Tensor
) -> None:
    """Puts new random choices in the rows of some cars.

    Args:
        kept: The choices of all cars, which are changed.
        new: The new choices, with the same names.
        cars: Numbers of the cars, in the order of the new rows.
    """
    for name, rows in new.items():
        kept[name][cars] = rows


def lens_floor() -> np.ndarray:
    """Gives the floor that each pixel of our car's lens shows, as in the network's training.

    Returns:
        ``(H, W, 2)`` metres to the front and to the left, not a number above the horizon.
    """
    camera = GroundCamera(
        NOMINAL_F_PX,
        NOMINAL_K1,
        0.0,
        SIM_CAMERA.pitch_deg,
        SIM_CAMERA.height_m,
        lens_forward_m(measurements.current()),
        640,
        480,
    )
    return floor_grid(camera.resized(WIDTH))
