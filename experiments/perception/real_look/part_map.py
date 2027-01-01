"""The true part map of a simulator picture: road, line, outside of the road, other."""

from __future__ import annotations

from torch import Tensor

from experiments.perception.real_look.parts import DASH
from experiments.perception.real_look.parts import OUTSIDE
from experiments.perception.real_look.parts import SKY

#: Classes of the map. A dash is paint, so it counts as line.
MAP_ROAD, MAP_LINE, MAP_OUTSIDE, MAP_OTHER = 0, 1, 2, 3
MAP_CLASSES = 4
#: Line width of a plain picture, whose outside is all white; painted lines are 3 to 9 cm.
PLAIN_LINE_CM = 6.0
#: A pixel is line when the line covers at least this share of it, so far lines stay.
LINE_COVER = 0.25


def part_map(
    code: Tensor,
    size: Tensor,
    line_cm: Tensor | float = PLAIN_LINE_CM,
    beyond: Tensor | None = None,
) -> Tensor:
    """Turns part codes into the classes of the map.

    Args:
        code: Part codes of any shape, as stored in ``parts.npy``.
        size: Floor size of every outside pixel in cm, same shape.
        line_cm: Width of the white line that was painted, in cm.
        beyond: True where the painter showed the room instead of the border, or None.

    Returns:
        Class numbers as int64, same shape as ``code``.
    """
    outside = code >= OUTSIDE
    start = code.float() - OUTSIDE
    covered = (line_cm - start) / size.clamp(min=1)
    classes = code.new_full(code.shape, MAP_ROAD).long()
    classes[code == DASH] = MAP_LINE
    classes[code == SKY] = MAP_OTHER
    classes[outside] = MAP_OUTSIDE
    classes[outside & (covered >= LINE_COVER)] = MAP_LINE
    if beyond is not None:
        classes[beyond] = MAP_OTHER
    return classes
