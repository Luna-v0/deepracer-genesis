"""Action tables: AWS units, validation, deadband inversion, quantisation."""

import math

import pytest
import torch

from deepracer_genesis.action_table import (
    ActionTable,
    action_to_speed,
    aws_style_table,
    build_action_table,
    command_from_speed,
    nearest_index,
    speeds_from_actions,
)
from deepracer_genesis.physics.limits import MAX_SPEED, MAX_STEERING_DEG, MIN_SPEED

CAPS = {"max_steering_deg": MAX_STEERING_DEG, "min_speed": MIN_SPEED,
        "max_speed": MAX_SPEED}
#: the stock nav-node throttle curve this repo trained with (2026-10-17)
THROTTLE = {"throttle_scale": 0.45, "throttle_deadband": 0.35}


def test_aws_style_table_has_odd_bins_over_the_cap():
    table = aws_style_table(5, (1.0, 2.0))
    steers = sorted({s for s, _ in table.entries})
    assert steers == [-30.0, -15.0, 0.0, 15.0, 30.0]
    assert len(table) == 10
    table.validate(CAPS)


def test_aws_style_table_rejects_even_bins():
    with pytest.raises(ValueError):
        aws_style_table(4, (1.0,))


def test_validate_rejects_duplicates_and_out_of_range():
    with pytest.raises(ValueError, match="duplicate"):
        ActionTable(((0.0, 1.0), (0.0, 1.0), (15.0, 1.0))).validate(CAPS)
    with pytest.raises(ValueError, match="steering outside"):
        ActionTable(((0.0, 1.0), (40.0, 1.0))).validate(CAPS)
    with pytest.raises(ValueError, match="speed"):
        ActionTable(((0.0, 9.0), (15.0, 1.0))).validate(CAPS)
    with pytest.raises(ValueError, match="go straight"):
        ActionTable(((10.0, 1.0), (20.0, 1.0))).validate(CAPS)


def test_validate_rejects_a_deadband_stop_entry():
    """A speed below the static-friction deadband would stop, not drive."""
    table = ActionTable(((0.0, 0.8), (15.0, 1.0)))
    with pytest.raises(ValueError, match="deadband"):
        table.validate(CAPS, THROTTLE)


def test_validate_rejects_an_unreachable_speed():
    """0.45 throttle scale tops out near 1.86 m/s; 2.5 m/s cannot be asked for."""
    table = ActionTable(((0.0, 1.5), (15.0, 2.5)))
    with pytest.raises(ValueError, match="not reachable"):
        table.validate(CAPS, THROTTLE)


def test_throttle_curve_round_trips_through_the_inverse():
    for speed in (1.5, 1.7, 1.85):
        cmd = command_from_speed(speed, CAPS, THROTTLE)
        assert cmd is not None
        assert action_to_speed(cmd["action"], CAPS, THROTTLE) == pytest.approx(
            speed, abs=1e-4)


def test_deadband_reports_a_true_stop():
    cmd = command_from_speed(0.5, CAPS, THROTTLE)
    assert cmd is not None
    assert cmd["effective_speed_mps"] == 0.0


def test_normalized_round_trip_both_throttle_laws():
    for dr in ({}, THROTTLE):
        speeds = (1.0, 2.0, 3.0) if not dr else (1.5, 1.7, 1.85)
        table = build_action_table((-30, 0, 30), speeds, CAPS, dr)
        norm = table.normalized(CAPS, dr)
        back = ActionTable.from_normalized(norm, CAPS, dr)
        assert [[round(v, 6) for v in pair] for pair in back.to_dict()["actions"]] \
            == [[round(v, 6) for v in pair] for pair in table.to_dict()["actions"]]


def test_normalized_pairs_are_in_unit_range():
    table = aws_style_table(5, (1.5, 1.85))
    for s, t in table.normalized(CAPS, THROTTLE):
        assert -1.0 <= s <= 1.0 and -1.0 <= t <= 1.0


def test_speeds_from_actions_matches_the_scalar_map():
    t = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0])
    out = speeds_from_actions(t, CAPS, THROTTLE)
    assert out.shape == t.shape
    for a, b in zip(t.tolist(), out.tolist()):
        assert b == pytest.approx(action_to_speed(a, CAPS, THROTTLE), abs=1e-6)
    # the deadband makes the low end a true stop, not min_speed
    assert out[0].item() == 0.0


def test_nearest_index_snaps_in_physical_units():
    table = build_action_table((-15, 0, 15), (1.5, 1.85), CAPS, THROTTLE)
    # steering +14 deg and the slow speed -> (15, 1.5), index 4
    steer_norm = 14.0 / MAX_STEERING_DEG
    slow = command_from_speed(1.5, CAPS, THROTTLE)["action"]
    fast = command_from_speed(1.85, CAPS, THROTTLE)["action"]
    idx, snapped = nearest_index(table, torch.tensor([[steer_norm, slow]]),
                                 CAPS, THROTTLE)
    assert int(idx[0]) == 4
    assert snapped[0, 0].item() == pytest.approx(15.0 / MAX_STEERING_DEG)
    idx2, _ = nearest_index(table, torch.tensor([[steer_norm, fast]]), CAPS,
                            THROTTLE)
    assert int(idx2[0]) == 5


def test_nearest_index_is_exact_on_table_points():
    table = aws_style_table(5, (1.5, 1.85), CAPS, THROTTLE)
    norm = torch.tensor(table.normalized(CAPS, THROTTLE))
    idx, snapped = nearest_index(table, norm, CAPS, THROTTLE)
    assert idx.tolist() == list(range(len(table)))
    assert torch.allclose(snapped, norm, atol=1e-6)


def test_table_json_round_trip(tmp_path):
    table = aws_style_table(3, (1.5, 1.85))
    path = table.save(str(tmp_path / "t.json"))
    back = ActionTable.from_dict(__import__("json").load(open(path)))
    assert back.entries == table.entries
