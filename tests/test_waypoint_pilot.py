"""Checks analytic waypoint labels and the shared road scoring."""

import numpy as np
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal

from deepracer_genesis.analysis.overlay.heads import CURVATURE_SCALE
from experiments.perception.real_look.parts import DASH
from experiments.perception.real_look.parts import OUTSIDE
from experiments.perception.real_look.parts import ROAD
from experiments.perception.real_look.parts import SKY
from experiments.perception.real_look.waypoint_data import classify_randomized
from experiments.perception.real_look.waypoint_data import valid_ends
from experiments.perception.real_look.waypoint_geometry import DISTANCES
from experiments.perception.real_look.waypoint_geometry import WAYPOINT_SCALE_M
from experiments.perception.real_look.waypoint_geometry import WAYPOINTS
from experiments.perception.real_look.waypoint_geometry import Road
from experiments.perception.real_look.waypoint_geometry import Route
from experiments.perception.real_look.waypoint_geometry import bend
from experiments.perception.real_look.waypoint_geometry import bend_class
from experiments.perception.real_look.waypoint_geometry import decode
from experiments.perception.real_look.waypoint_geometry import impossible
from experiments.perception.real_look.waypoint_geometry import metrics


def test_straight_labels_both_directions() -> None:
    centre = np.array([[0, 0], [6, 0], [6, 5], [0, 5]], dtype=float)
    route = Route(np.column_stack([centre, centre * 0.85 + 0.4, centre * 1.15 - 0.4]))
    pose = np.array([[3, 0.2, 0, 3], [3, 0.2, np.pi, 3]])
    arc, direction, _ = route.localize(pose, np.zeros(2))
    assert_allclose(arc, 3)
    assert_array_equal(direction, [1, -1])
    points = route.points(pose, arc, direction, DISTANCES)
    assert_allclose(points[..., 0], np.tile(DISTANCES, (2, 1)), atol=1e-10)
    assert_allclose(points[..., 1], np.tile([[-0.2], [0.2]], (1, 4)))


def test_circle_labels_wrap_and_bend() -> None:
    radius = 2
    theta = np.arange(720) * (2 * np.pi / 720)
    unit = np.column_stack([np.cos(theta), np.sin(theta)])
    route = Route(np.column_stack([unit * radius, unit * 1.6, unit * 2.4]))
    pose = np.array([[radius, 0, np.pi / 2, 0], [radius, 0, -np.pi / 2, 0]])
    direction = np.array([1, -1])
    for distances in WAYPOINTS.values():
        result = route.points(pose, np.zeros(2), direction, distances)
        x = radius * np.sin(distances / radius)
        y = radius * (1 - np.cos(distances / radius))
        assert_allclose(result[0], np.column_stack([x, y]), atol=1e-4)
        assert_allclose(result[1], np.column_stack([x, -y]), atol=1e-4)
    common = route.points(pose, np.zeros(2), direction, DISTANCES)
    assert_array_equal(bend_class(bend(common)), [1, -1])
    assert not impossible(common).any()


def test_head_decoders_share_sampling_and_sign() -> None:
    heading = -np.pi / 12
    for name, distances in WAYPOINTS.items():
        points = np.column_stack(
            [np.cos(heading) * distances, np.sin(heading) * distances]
        )
        raw = points.reshape(1, -1) / WAYPOINT_SCALE_M
        decoded = decode(name, raw, 0.5)
        assert_allclose(decoded.heading, heading)
        assert_allclose(decoded.points[0, :, 1], np.sin(heading) * DISTANCES)

    state = np.zeros((1, 7))
    state[0, 1] = -heading / np.pi
    assert_allclose(
        decode("ST", state, 0.5).points[0, :, 1], np.sin(heading) * DISTANCES
    )
    state[0, 1] = 0
    state[0, 5:] = 0.5 / CURVATURE_SCALE
    curved = decode("ST", state, 0.5)
    assert_allclose(
        curved.points[0, :, 1], 2 * (1 - np.cos(0.5 * DISTANCES)), atol=1e-5
    )
    assert metrics(curved, curved)["mean_mae_m"] == 0
    assert metrics(curved, curved)["bend_accuracy"] == 1


def test_flag_common_and_long_shapes() -> None:
    straight = np.stack([np.arange(1, 7) * 0.5, np.zeros(6)], axis=1)[None]
    assert not impossible(straight).item()
    straight[0, -1, 0] += 0.5
    assert not impossible(straight[:, :4]).item()
    assert impossible(straight).item()
    collapsed = np.zeros((1, 4, 2))
    assert impossible(collapsed).item()
    score = metrics(Road(collapsed, np.zeros(1)), Road(straight[:, :4], np.zeros(1)))
    assert score["impossible"] == 1
    assert score["mean_mae_m"] == 0


def test_contiguous_episode_stacks() -> None:
    assert_array_equal(
        valid_ends(
            np.array([0] * 9 + [1] * 4),
            np.array([0] * 4 + [1] * 5 + [0] * 4),
            np.array([0, 1, 2, 3, 4, 6, 7, 8, 9, 0, 1, 2, 3]),
        ),
        [3, 8, 12],
    )


def test_parts_from_randomized_paint() -> None:
    rgb = np.full((120, 160, 3), [83, 83, 57], dtype=np.uint8)
    rgb[:35] = [7, 3, 0]
    rgb[35:, :25] = [226, 190, 167]
    rgb[50:65, 70:77] = [255, 123, 190]
    part = classify_randomized(rgb)
    assert part[10, 80] == SKY
    assert part[60, 10] == OUTSIDE
    assert part[60, 73] == DASH
    assert part[75, 80] == ROAD
