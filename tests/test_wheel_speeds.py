"""Per-wheel rolling speeds (ADR 0015): geometry, turning radius, ids, old records."""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from math import radians

import numpy as np
import pytest
import torch

from deepracer_genesis.deploy.onnx import spec_from_record
from deepracer_genesis.experiment import (
    PPO,
    FeatureEnvironment,
    SpecError,
    VectorPolicy,
)
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.physics.limits import (
    FRONT_TRACK_M,
    REAR_TRACK_M,
    WHEELBASE_M,
    rolling_speed_ratios,
)

LEFT_DEG, RIGHT_DEG = 17.8, -13.7  # measured full lock, carpet
CASES = tuple(
    (deg, speed) for speed in (0.6, 1.0, 1.5, -1.0) for deg in (LEFT_DEG, RIGHT_DEG)
) + ((0.0, 1.0),)


def _spec(**kw):
    env = FeatureEnvironment(
        backend="cpu",
        num_envs=len(CASES),
        tracks=("reinvent_base",),
        random_start=False,
        **kw,
    )
    return (env >> VectorPolicy(keys=("state",)) >> PPO()).build(seed=0)


@cache
def _paths(mode: str) -> np.ndarray:
    """Drive every case for 5 s and return the base positions, ``(T, case, 2)``."""
    torch.manual_seed(0)
    sim = Builder(_spec(wheel_speeds=mode)).sim()
    steer = torch.tensor([[radians(d)] for d, _ in CASES])
    speed = torch.tensor([[v] for _, v in CASES])
    path = []
    for step in range(500):
        sim.car.drive(steer, speed * min(1.0, step / 200))
        sim.scene.step()
        path.append(sim.car.kinematics()[0][:, :2].cpu().numpy().copy())
    return np.stack(path)


def _radius(mode: str, deg: float, speed: float) -> float:
    """Fit a circle to the settled part of one path."""
    p = _paths(mode)[300:, CASES.index((deg, speed))]
    a = np.c_[2 * p, np.ones(len(p))]
    x, y, c = np.linalg.lstsq(a, (p**2).sum(1), rcond=None)[0]
    return float(np.sqrt(c + x * x + y * y))


def test_zero_steering_gives_exactly_equal_speeds():
    assert torch.equal(rolling_speed_ratios(torch.zeros(3, 1)), torch.ones(3, 4))


def test_ratios_are_distances_from_the_turning_centre():
    delta = torch.tensor([[radians(17.8)], [radians(-13.7)], [radians(57.0)]])
    r = WHEELBASE_M / torch.tan(delta[:, 0])  # signed, centre on the left if positive
    half_rear, half_front = REAR_TRACK_M / 2, FRONT_TRACK_M / 2
    want = (
        torch.stack(
            [
                (r - half_rear).abs(),
                (r + half_rear).abs(),
                torch.hypot(r - half_front, torch.tensor(WHEELBASE_M)),
                torch.hypot(r + half_front, torch.tensor(WHEELBASE_M)),
            ],
            dim=1,
        )
        / r.abs()[:, None]
    )
    assert torch.allclose(rolling_speed_ratios(delta), want, atol=1e-5)


def test_left_and_right_turns_mirror():
    left = rolling_speed_ratios(torch.tensor([[0.3]]))
    right = rolling_speed_ratios(torch.tensor([[-0.3]]))
    assert torch.allclose(left[:, [1, 0, 3, 2]], right)
    assert left[0, 0] < 1.0 < left[0, 1]


@pytest.mark.parametrize(("deg", "real_m"), [(LEFT_DEG, 0.51), (RIGHT_DEG, 0.67)])
def test_full_lock_matches_the_measured_radius(deg, real_m):
    assert _radius("rolling", deg, 1.0) == pytest.approx(real_m, rel=0.10)


@pytest.mark.parametrize("speed", [0.6, 1.5, -1.0])
def test_radius_holds_at_other_speeds_and_in_reverse(speed):
    assert _radius("rolling", LEFT_DEG, speed) == pytest.approx(0.51, rel=0.10)
    assert _radius("rolling", RIGHT_DEG, speed) == pytest.approx(0.67, rel=0.10)


def test_equal_mode_reproduces_the_old_wide_radius():
    assert _radius("equal", LEFT_DEG, 1.0) == pytest.approx(1.06, rel=0.10)
    assert _radius("equal", RIGHT_DEG, 1.0) == pytest.approx(1.38, rel=0.10)


def test_straight_driving_is_unchanged():
    i = CASES.index((0.0, 1.0))
    assert np.array_equal(_paths("rolling")[:, i], _paths("equal")[:, i])


def test_mode_reaches_the_car_and_the_default_is_rolling():
    assert Builder(_spec()).sim_cfg()["car"]["wheel_speeds"] == "rolling"
    assert (
        Builder(_spec(wheel_speeds="equal")).sim_cfg()["car"]["wheel_speeds"] == "equal"
    )
    with pytest.raises(SpecError, match="wheel_speeds"):
        _spec(wheel_speeds="locked").validate()


def test_equal_keeps_the_old_id_and_rolling_gets_a_new_one():
    old, new = _spec(wheel_speeds="equal"), _spec()
    assert old.id() == "7c4e60d78532"
    assert new.id() != old.id()


def test_a_record_without_the_field_drives_the_old_car():
    spec = replace(_spec(), variant="old")
    dump = spec.to_dict()
    payload = {"spec": dump, "seed": spec.seed, "group": None, "variant": "old"}
    assert spec_from_record(payload).env.wheel_speeds == "rolling"
    del dump["env"]["wheel_speeds"]
    assert spec_from_record(payload).env.wheel_speeds == "equal"
