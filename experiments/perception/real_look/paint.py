"""Paints part maps as standard or real-looking camera frames, in batches on the GPU.

Only colours change; every random draw comes from torch's global generator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import interpolate

from deepracer_genesis.perception import augment
from deepracer_genesis.randomization.visual import sample_world_color
from experiments.perception.real_look.parts import DASH
from experiments.perception.real_look.parts import FLAT_COLOURS
from experiments.perception.real_look.parts import OUTSIDE
from experiments.perception.real_look.parts import OUTSIDE_COLOUR
from experiments.perception.real_look.parts import ROAD
from experiments.perception.real_look.parts import SIM_CAMERA
from experiments.perception.real_look.parts import SKY
from experiments.perception.real_look.parts import floor_grid

HORIZON_ROW = SIM_CAMERA.height / 2 - SIM_CAMERA.focal_px * math.tan(
    math.radians(SIM_CAMERA.pitch_deg)
)
WORLD_COLOUR = 0.6  # the strength every earlier corpus was collected with
TILE, TILE_CELL_M = 512, 0.02
ROOM_MARGIN = 120  # pixels the room extends past each side of the frame
ROOM_OBJECTS = 14


@dataclass(frozen=True)
class Look:
    """Which parts of the flat simulator picture are repainted.

    Attributes:
        border: Coloured border behind a separate white line.
        room: Invented clutter and floor beyond the border instead of black.
        mat: Dark road of varied shade with wrinkles and shine.
        dash: Orange to yellow dashes.
    """

    border: bool = False
    room: bool = False
    mat: bool = False
    dash: bool = False


LOOKS = {
    "standard": Look(),
    "border": Look(border=True),
    "real": Look(border=True, room=True, mat=True, dash=True),
}


def _between(low: float, high: float, shape: tuple[int, ...], like: Tensor) -> Tensor:
    return low + (high - low) * torch.rand(shape, device=like.device)


def _hsv(hue: Tensor, saturation: Tensor, value: Tensor) -> Tensor:
    """Converts HSV in [0, 1] to RGB along a new last axis."""
    wheel = torch.tensor([5.0, 3.0, 1.0], device=hue.device)
    k = (wheel + hue[..., None] * 6) % 6
    dip = torch.minimum(k, 4 - k).clamp(0, 1)
    return value[..., None] * (1 - saturation[..., None] * dip)


def _smooth_noise(count: int, height: int, width: int, like: Tensor) -> Tensor:
    """Returns ``(count, height, width)`` soft blobs in [0, 1]."""
    coarse = torch.rand(count, 1, 5, 6, device=like.device)
    return interpolate(coarse, (height, width), mode="bicubic").clamp(0, 1)[:, 0]


# The random choices of one look, one row per stack. Its names, if the look has the part:
# border, line_cm, white (brightness of the line): the border; border_cm, endless, room: what
# lies beyond it; dash; road, shift (which wrinkles lie under the car), relief, shine: the mat.
Draws = dict[str, Tensor]


class Painter:
    """Turns part codes into frames for one look.

    Attributes:
        look: The parts to repaint.
    """

    def __init__(self, look: Look, device: torch.device | str = "cpu") -> None:
        self.look = look
        flat = [*(FLAT_COLOURS[p] for p in (SKY, ROAD, DASH)), OUTSIDE_COLOUR]
        self._flat = torch.tensor(flat, device=device).float() / 255
        self.see_through(torch.from_numpy(floor_grid()).float().to(device))
        self._wrinkles = _wrinkle_tile().to(device)

    def see_through(self, floor: Tensor) -> None:
        """Sets the camera whose pictures are painted.

        Args:
            floor: ``(H, W, 2)`` metres that each pixel shows, not a number above the horizon.
        """
        self._floor = floor.nan_to_num(0.0)
        # Far floor cells are smaller than a pixel, so their texture averages out.
        self._fade = (1.0 / floor[..., 0].nan_to_num(1e3).clamp(min=1.0))[None, None]

    def __call__(self, code: Tensor, size: Tensor, pose: Tensor) -> Tensor:
        """Paints a batch of frame stacks with new random choices.

        Args:
            code: ``(B, K, H, W)`` uint8 part codes, oldest frame first.
            size: ``(B, K, H, W)`` uint8 floor size of the outside pixels, cm.
            pose: ``(B, K, 4)`` world x, y, yaw and progress of the car.

        Returns:
            ``(B, K, H, W, 3)`` RGB in [0, 1]; one set of colours per stack.
        """
        return self.paint(code, size, pose, self.draw(len(code), pose))

    def draw(self, stacks: int, like: Tensor) -> Draws:
        """Makes the random choices for some stacks.

        Args:
            stacks: Number of stacks.
            like: Any float tensor on the wanted device.
        """
        chosen: Draws = {}
        if self.look.border:
            chosen |= _draw_border(stacks, like)
        if self.look.dash:
            chosen["dash"] = _hsv(
                _between(0.06, 0.16, (stacks,), like),
                _between(0.6, 1.0, (stacks,), like),
                _between(0.7, 1.0, (stacks,), like),
            ).view(stacks, 1, 1, 1, 3)
        if self.look.mat:
            chosen |= _draw_mat(stacks, like)
        if self.look.room:
            one = (stacks, 1, 1, 1)
            chosen["border_cm"] = _between(40, 180, one, like)  # stays below parts.MAX_CM
            chosen["endless"] = torch.rand(one, device=like.device) < 0.3
            chosen["room"] = _room(stacks, like)
        return chosen

    def paint(self, code: Tensor, size: Tensor, pose: Tensor, draws: Draws) -> Tensor:
        """Paints a batch of frame stacks with given choices.

        Args:
            code: See ``__call__``.
            size: See ``__call__``.
            pose: See ``__call__``.
            draws: The choices of these stacks, from ``draw``.

        Returns:
            See ``__call__``.
        """
        image = self._flat[code.clamp(max=OUTSIDE).long()]
        outside = code >= OUTSIDE
        start = code.float() - OUTSIDE
        if self.look.border:
            # Share of the pixel that the line covers, so far lines fade, not vanish.
            covered = ((draws["line_cm"] - start) / size.clamp(min=1)).clamp(0, 1)[..., None]
            border = covered * draws["white"] + (1 - covered) * draws["border"]
            image = torch.where(outside[..., None], border, image)
        if self.look.dash:
            image = torch.where((code == DASH)[..., None], draws["dash"], image)
        if self.look.mat:
            image = self._paint_mat(image, code, pose, draws)
        if self.look.room:
            beyond = outside & (start > draws["border_cm"]) & ~draws["endless"]
            view = _pan(draws["room"], pose[..., 2])
            image = torch.where((beyond | (code == SKY))[..., None], view, image)
        return image.clamp(0, 1)

    def _paint_mat(self, image: Tensor, code: Tensor, pose: Tensor, draws: Draws) -> Tensor:
        """Shades the road, then lays wrinkles and shine over the printed mat."""
        image = torch.where((code == ROAD)[..., None], draws["road"], image)

        # Wrinkles stay put on the floor while the car moves over them.
        cos, sin = pose[..., 2].cos(), pose[..., 2].sin()
        ahead, left = self._floor[..., 0], self._floor[..., 1]
        cos, sin = cos[..., None, None], sin[..., None, None]
        x = pose[..., 0, None, None] + cos * ahead - sin * left
        y = pose[..., 1, None, None] + sin * ahead + cos * left
        column = ((x / TILE_CELL_M).floor().long() + draws["shift"][:, 0]) % TILE
        row = ((y / TILE_CELL_M).floor().long() + draws["shift"][:, 1]) % TILE
        wrinkle = self._wrinkles[row, column] * self._fade
        relief = 1 + draws["relief"] * wrinkle[..., None]
        mat = code != SKY
        image = torch.where(mat[..., None], image * relief, image)

        # Lamp reflections stay put in the picture, on the dark road only.
        return torch.where((code == ROAD)[..., None], image + draws["shine"], image)


def _draw_border(stacks: int, like: Tensor) -> Draws:
    """Chooses the colour of the border and the white line."""
    any_colour = torch.rand(stacks, device=like.device) < 0.3
    hue = _between(0.25, 0.50, (stacks,), like)
    hue = torch.where(any_colour, _between(0, 1, (stacks,), like), hue)
    shade = _hsv(
        hue,
        _between(0.25, 0.75, (stacks,), like),
        _between(0.35, 0.90, (stacks,), like),
    ).view(stacks, 1, 1, 1, 3)
    line_cm = _between(3, 9, (stacks, 1, 1, 1), like)
    white = _between(0.75, 1.0, (stacks, 1, 1, 1, 1), like)
    return {"border": shade, "line_cm": line_cm, "white": white}


def _draw_mat(stacks: int, like: Tensor) -> Draws:
    """Chooses the shade, the wrinkles and the reflections of the road."""
    one = (stacks, 1, 1, 1, 1)
    tint = _between(0.9, 1.1, (stacks, 1, 1, 1, 3), like)
    road = _between(0.08, 0.45, one, like) * tint
    shift = torch.randint(TILE, (2, stacks, 1, 1, 1), device=like.device)
    relief = _between(0, 0.25, one, like)
    shine = _smooth_noise(stacks, SIM_CAMERA.height, SIM_CAMERA.width, like) ** 3
    shine = shine[:, None, :, :, None] * _between(0, 0.7, one, like)
    return {"road": road, "shift": shift.transpose(0, 1), "relief": relief, "shine": shine}


def _wrinkle_tile() -> Tensor:
    """Returns a fixed, repeating ``(TILE, TILE)`` relief with zero mean, unit std."""
    generator = torch.Generator().manual_seed(0)
    freq = torch.fft.fftfreq(TILE)
    fy, fx = freq[:, None], freq[None, :]
    relief = torch.zeros(TILE, TILE)
    # (cells along a crease, cells across it); a cell is 2 cm
    for along, across in ((12.0, 1.0), (1.5, 8.0), (4.0, 4.0)):
        noise = torch.fft.fft2(torch.randn(TILE, TILE, generator=generator))
        keep = torch.exp(-2 * math.pi**2 * ((fx * along) ** 2 + (fy * across) ** 2))
        layer = torch.fft.ifft2(noise * keep).real
        relief += layer / layer.std()
    return (relief - relief.mean()) / relief.std()


def _room(count: int, like: Tensor) -> Tensor:
    """Invents ``count`` rooms: a wall, a floor and random boxes in front of them.

    Args:
        count: Number of rooms.
        like: Any tensor on the wanted device.

    Returns:
        ``(count, H, W + 2 * ROOM_MARGIN, 3)`` RGB in [0, 1].
    """
    height, width = SIM_CAMERA.height, SIM_CAMERA.width + 2 * ROOM_MARGIN
    rows = torch.arange(height, device=like.device).view(1, height, 1)
    cols = torch.arange(width, device=like.device).view(1, 1, width)
    one = (count, 1, 1)

    def colour(max_saturation: float) -> Tensor:
        return _hsv(
            _between(0, 1, one, like),
            _between(0, max_saturation, one, like),
            _between(0.05, 0.95, one, like),
        )

    wall_foot = HORIZON_ROW + _between(0, 14, one, like)
    room = torch.where((rows < wall_foot)[..., None], colour(0.3), colour(0.3))
    room = room.expand(count, height, width, 3).clone()
    for _ in range(ROOM_OBJECTS):
        # Log-uniform sizes give doors and cupboards as well as pipes and cables.
        half_width = 40 ** _between(0, 1, one, like)
        tall = 45 ** _between(0.1, 1, one, like)
        centre = _between(0, width, one, like)
        foot = wall_foot + _between(-35, 8, one, like)
        inside = (cols - centre).abs() < half_width
        inside = inside & (rows < foot) & (rows >= foot - tall)
        vivid = torch.rand(one, device=like.device) < 0.4
        paint = torch.where(vivid[..., None], colour(1.0), colour(0.25))
        room = torch.where(inside[..., None], paint, room)
    light = 0.6 + 0.7 * _smooth_noise(count, height, width, like)
    return (room * light[..., None]).clamp(0, 1)


def _pan(room: Tensor, yaw: Tensor) -> Tensor:
    """Cuts one view per frame, sliding the room sideways as the car turns.

    Args:
        room: Rooms from :func:`_room`.
        yaw: ``(B, K)`` car heading, radians, + = left.

    Returns:
        ``(B, K, H, W, 3)`` views; the newest frame looks at the middle.
    """
    turn = yaw - yaw[:, -1:]
    turn = torch.atan2(turn.sin(), turn.cos())
    shift = (-SIM_CAMERA.focal_px * turn).round().long()
    shift = shift.clamp(-ROOM_MARGIN, ROOM_MARGIN) + ROOM_MARGIN
    cols = shift[..., None] + torch.arange(SIM_CAMERA.width, device=room.device)
    stack = torch.arange(len(room), device=room.device)[:, None, None]
    return room.transpose(1, 2)[stack, cols].transpose(2, 3)


def through_camera(image: Tensor) -> Tensor:
    """Applies the usual colour remap and camera jitter, one draw per stack.

    Args:
        image: ``(B, K, H, W, 3)`` RGB in [0, 1].

    Returns:
        ``(B, 3 K, H, W)`` network input, oldest frame first.
    """
    stacks, frames, height, width, _ = image.shape
    matrix, bias = sample_world_color(stacks, WORLD_COLOUR, image.device)
    flat = image.reshape(stacks, -1, 3) @ matrix.transpose(1, 2) + bias
    one = (stacks, 1, 1)
    balance = 1 + augment.WHITE_BALANCE * _between(-1, 1, (stacks, 1, 3), image)
    flat = (flat.clamp(0, 1) * _between(*augment.GAIN, one, image) * balance).clamp(
        0, 1
    )
    flat = flat ** _between(*augment.GAMMA, one, image)
    flat = (flat - 0.5) * _between(*augment.CONTRAST, one, image) + 0.5
    flat = flat + _between(*augment.NOISE, one, image) * torch.randn_like(flat)
    image = flat.clamp(0, 1).view(stacks, frames, height, width, 3)
    return image.permute(0, 1, 4, 2, 3).reshape(stacks, -1, height, width)
