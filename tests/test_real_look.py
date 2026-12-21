"""The real-look painter: parts by colour, line on the floor, labels kept, seeded."""

import numpy as np
import pytest
import torch

from experiments.perception.real_look.corpus import mirror_half
from experiments.perception.real_look.paint import LOOKS
from experiments.perception.real_look.paint import ROOM_MARGIN
from experiments.perception.real_look.paint import Painter
from experiments.perception.real_look.paint import _pan
from experiments.perception.real_look.paint import through_camera
from experiments.perception.real_look.parts import DASH
from experiments.perception.real_look.parts import FLAT_COLOURS
from experiments.perception.real_look.parts import HEIGHT
from experiments.perception.real_look.parts import OUTSIDE
from experiments.perception.real_look.parts import OUTSIDE_COLOUR
from experiments.perception.real_look.parts import ROAD
from experiments.perception.real_look.parts import SKY
from experiments.perception.real_look.parts import WIDTH
from experiments.perception.real_look.parts import classify
from experiments.perception.real_look.parts import floor_grid
from experiments.perception.real_look.parts import split_parts

EDGE_LEFT_M = 0.10  # the road's left edge runs straight ahead, 10 cm to the left
ROW = 70  # sees 29 cm to either side


@pytest.fixture(scope="module")
def frame() -> np.ndarray:
    """A synthetic flat-coloured frame: straight road edge, one dash, black sky."""
    floor = floor_grid()
    rgb = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    seen = np.isfinite(floor[..., 0])
    left = np.nan_to_num(floor[..., 1])
    rgb[seen] = FLAT_COLOURS[ROAD]
    rgb[seen & (left > EDGE_LEFT_M)] = OUTSIDE_COLOUR
    rgb[90:100, 70:80] = FLAT_COLOURS[DASH]
    return rgb


@pytest.fixture(scope="module")
def stack(frame) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    code, size = split_parts(frame, floor_grid())
    code, size = (torch.from_numpy(a).expand(2, 4, -1, -1) for a in (code, size))
    return code, size, torch.zeros(2, 4, 4)


def test_classify_separates_the_four_colours(frame):
    label = classify(frame)
    for part, colour in {**FLAT_COLOURS, OUTSIDE: OUTSIDE_COLOUR}.items():
        assert (label[(frame == colour).all(-1)] == part).all()


def test_dotted_seam_counts_as_outside():
    rgb = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    rgb[60:100:2, 80] = FLAT_COLOURS[ROAD]
    assert (classify(rgb) == OUTSIDE).all()


def test_outside_code_is_the_floor_distance(frame):
    code, size = split_parts(frame, floor_grid())
    outside = np.flatnonzero(code[ROW] >= OUTSIDE)
    truth = 100 * (floor_grid()[ROW, outside, 1] - EDGE_LEFT_M)
    middle = code[ROW, outside] - OUTSIDE + size[ROW, outside] / 2
    assert np.abs(middle - truth).max() < 2.0


def test_standard_look_reproduces_the_simulator(frame, stack):
    image = Painter(LOOKS["standard"])(*stack)[0, 0].numpy() * 255
    assert np.abs(image - frame).max() < 0.01


def test_each_look_changes_only_its_own_parts(stack):
    code = stack[0]
    plain = Painter(LOOKS["standard"])(*stack)
    changed = (Painter(LOOKS["border"])(*stack) != plain).any(-1)
    assert not changed[code < OUTSIDE].any()
    changed = (Painter(LOOKS["real"])(*stack) != plain).any(-1)
    for part in (SKY, ROAD, DASH):
        assert changed[code == part].float().mean() > 0.9


def test_white_line_lies_between_road_and_border(stack):
    code, size, pose = stack
    torch.manual_seed(1)
    row = Painter(LOOKS["border"])(code, size, pose)[0, 0, ROW]
    outside = torch.nonzero(code[0, 0, ROW] >= OUTSIDE).flatten()
    beside_road, far_away = row[outside[-1]], row[outside[0]]
    assert beside_road.max() - beside_road.min() < 1e-4 and beside_road.min() > 0.7
    assert far_away.max() - far_away.min() > 0.05


def test_same_seed_same_picture(stack):
    def draw(seed: int) -> torch.Tensor:
        torch.manual_seed(seed)
        return through_camera(Painter(LOOKS["real"])(*stack))

    assert torch.equal(draw(3), draw(3))
    assert not torch.equal(draw(3), draw(4))
    assert draw(3).shape == (2, 12, HEIGHT, WIDTH)
    assert 0 <= draw(3).min() and draw(3).max() <= 1


def test_painting_leaves_its_inputs_alone(stack):
    before = [t.clone() for t in stack]
    through_camera(Painter(LOOKS["real"])(*stack))
    assert all(torch.equal(a, b) for a, b in zip(before, stack, strict=True))


def test_room_moves_right_when_the_car_turns_left():
    room = torch.zeros(1, HEIGHT, WIDTH + 2 * ROOM_MARGIN, 3)
    room[:, :, ROOM_MARGIN + 80] = 1.0  # straight ahead in the newest frame
    view = _pan(room, torch.tensor([[-0.1, 0.0]]))  # turned 0.1 rad left since
    old, new = (int(view[0, k, 0, :, 0].argmax()) for k in (0, 1))
    assert new == 80 and old == pytest.approx(80 - 12, abs=1)


def test_mirror_flips_picture_and_signs_together():
    torch.manual_seed(0)
    image = torch.rand(64, 12, 4, 6)
    target = torch.arange(1.0, 8.0).repeat(64, 1)
    seen, label = mirror_half(image, target)
    flipped = label[:, 0] < 0
    assert 0 < flipped.sum() < 64
    assert torch.equal(seen[flipped], image[flipped].flip(-1))
    assert torch.equal(seen[~flipped], image[~flipped])
    assert label[flipped][0].tolist() == [-1, -2, 3, -4, -5, -6, -7]
    assert torch.equal(label[~flipped], target[~flipped])
