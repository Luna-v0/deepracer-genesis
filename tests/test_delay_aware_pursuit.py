"""The delay-aware driver must agree with plain pure pursuit when nothing is late."""

from __future__ import annotations

import pytest
import torch
from tensordict import TensorDict

from experiments.delay_aware_pursuit import DelayAwarePursuit
from experiments.pure_pursuit import POINT_SCALE_M
from experiments.pure_pursuit import WHEELBASE_M
from experiments.pure_pursuit import PurePursuit
from experiments.waypoint_policy_features import POINTS


def observations(steering: list[float], x: float, y: float) -> TensorDict:
    """Builds one car's inputs with every waypoint in the same place.

    Args:
        steering: Steering commands that were sent, the newest first.
        x: Metres forward to the waypoints.
        y: Metres to the left to the waypoints.
    """
    road = [0.0, 0.0, 1.0]
    sent = [value for steer in steering for value in (steer, 1.0)]
    points = [x / POINT_SCALE_M] * POINTS + [y / POINT_SCALE_M] * POINTS + [1.0] * POINTS
    return TensorDict({"state": torch.tensor([road + sent + points])}, batch_size=1)


def test_without_delay_it_is_plain_pure_pursuit() -> None:
    seen = observations([0.4, -0.3], x=1.0, y=0.2)
    aware = DelayAwarePursuit(1, 1.25, speed=1.5, delay_s=0.0)
    assert torch.equal(aware(seen), PurePursuit(1, 1.25)(seen))


def test_commands_on_their_way_fill_exactly_the_delay() -> None:
    driver = DelayAwarePursuit(1, 1.0, speed=1.0, delay_s=0.12)
    assert driver.times(4, 0.0, 0.12) == pytest.approx([0.0, 0.0, 0.05, 0.07])


def test_a_steady_turn_follows_its_circle() -> None:
    driver = DelayAwarePursuit(1, 1.0, speed=1.0, delay_s=0.14)
    angle = 0.2
    forward, left, turn = driver.motion(torch.full((1, 2), angle))
    radius = WHEELBASE_M / torch.tan(torch.tensor(angle))
    assert turn.item() == pytest.approx(0.14 / radius.item(), rel=1e-5)
    assert left.item() == pytest.approx((radius * (1 - torch.cos(turn))).item(), rel=1e-2)
    assert forward.item() == pytest.approx((radius * torch.sin(turn)).item(), rel=1e-2)
