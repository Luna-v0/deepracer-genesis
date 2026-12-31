"""Splits plain pictures into road, dash, border and sky while driving, on the graphics card.

The same as ``real_look.parts.split_parts``, which made the parts for the network's training.
"""

from __future__ import annotations

import torch
from torch.nn.functional import avg_pool2d
from torch.nn.functional import max_pool2d
from torch.nn.functional import pad

from experiments.perception.real_look.parts import DASH
from experiments.perception.real_look.parts import MAX_CM
from experiments.perception.real_look.parts import OUTSIDE
from experiments.perception.real_look.parts import ROAD
from experiments.perception.real_look.parts import SKY

CARS_AT_ONCE = 8  # the distances of more cars together would need gigabytes
UNKNOWN = 255  # code and size of an outside pixel without a distance


def split_pictures(
    pictures: torch.Tensor, floor: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gives every pixel its part, and outside pixels their distance from the road.

    Args:
        pictures: ``(cars, 3, H, W)`` plain colours from 0 to 1.
        floor: ``(H, W, 2)`` metres to the front and to the left that each pixel shows; not a
            number above the horizon.

    Returns:
        ``(code, size)``, ``(cars, H, W)`` bytes, as in ``parts.split_parts``.
    """
    parts = classify((pictures * 255).round())
    codes = [distances(own, floor) for own in parts.split(CARS_AT_ONCE)]
    code, size = zip(*codes, strict=True)
    return torch.cat(code), torch.cat(size)


def classify(colours: torch.Tensor) -> torch.Tensor:
    """Labels each pixel SKY, ROAD, DASH or OUTSIDE by its flat colour.

    Args:
        colours: ``(cars, 3, H, W)`` from 0 to 255.
    """
    red, blue = colours[:, 0], colours[:, 2]
    label = torch.full_like(red, ROAD, dtype=torch.uint8)
    label[colours.amax(1) < 32] = SKY
    label[(red > 200) & (blue < 160)] = DASH
    label[(red > 200) & (blue >= 160)] = OUTSIDE
    # A road pixel with at most two paved neighbours is the seam behind the white line.
    paved = ((label == ROAD) | (label == DASH)).float()[:, None]
    neighbours = avg_pool2d(pad(paved, (1, 1, 1, 1), mode="replicate"), 3, stride=1)[:, 0] * 9
    label[(label == ROAD) & (neighbours < 3.5)] = OUTSIDE
    return label


def distances(label: torch.Tensor, floor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Adds the floor distance from the road, and the floor size, to every outside pixel.

    Args:
        label: ``(cars, H, W)`` from ``classify``.
        floor: See ``split_pictures``.
    """
    outside = label == OUTSIDE
    seen = floor[..., 0].isfinite()
    paved = (label == ROAD) | (label == DASH)
    edge = paved & (max_pool2d(outside.float()[:, None], 3, 1, 1)[:, 0] > 0) & seen
    code = torch.where(outside, UNKNOWN, label.long())
    size = torch.where(outside, UNKNOWN, 0)
    nearest, metres = nearest_edge(edge, floor)
    known = outside & seen & edge.flatten(1).any(1)[:, None, None]
    height, width = seen.shape
    rows, columns = torch.meshgrid(
        torch.arange(height, device=floor.device),
        torch.arange(width, device=floor.device),
        indexing="ij",
    )
    steps = torch.hypot(
        (rows - nearest // width).float(), (columns - nearest % width).float()
    )
    pixel_cm = 100 * metres / steps.clamp(min=1)
    start_cm = (100 * metres - pixel_cm).round().clamp(0, MAX_CM)
    code = torch.where(known, OUTSIDE + start_cm.nan_to_num(0).long(), code)
    size = torch.where(known, pixel_cm.round().clamp(1, 255).nan_to_num(1).long(), size)
    return code.byte(), size.byte()


def nearest_edge(edge: torch.Tensor, floor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Finds the edge pixel of the road that is nearest on the floor.

    Args:
        edge: ``(cars, H, W)`` which pixels are the edge of the road.
        floor: See ``split_pictures``.

    Returns:
        ``(cars, H, W)`` the number of that pixel, and its distance in metres; without an edge
        the distance is infinite.
    """
    cars, height, width = edge.shape
    flat = edge.flatten(1)
    most = max(int(flat.sum(1).max()), 1)
    is_edge, chosen = flat.float().topk(most, dim=1)  # a row with fewer edges ends with others
    places = floor.reshape(-1, 2).nan_to_num(0.0)
    gaps = torch.cdist(
        places.expand(cars, -1, -1), places[chosen], compute_mode="donot_use_mm_for_euclid_dist"
    )
    gaps = gaps.masked_fill(is_edge[:, None] == 0, torch.inf)
    metres, best = gaps.min(dim=2)
    return chosen.gather(1, best).view(cars, height, width), metres.view(cars, height, width)
