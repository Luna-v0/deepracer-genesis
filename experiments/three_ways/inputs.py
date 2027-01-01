"""Makes the teacher's inputs and the names of the random sets valid in a new process."""

from __future__ import annotations

from experiments.end_angle_cars import add_new_cars
from experiments.named_sets import runs  # noqa: F401  (adds the cars of the named sets)
from experiments.speed_step import inputs  # noqa: F401  (adds the recorded errors of "shape")
from experiments.teacher_copying import add_inputs


def prepare() -> None:
    """Registers everything that a training or a test of this study may name."""
    add_inputs()
    add_new_cars()
