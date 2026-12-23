"""Tests for the random steering motors."""

from __future__ import annotations

import pytest
import torch

from experiments.configs.random_steering_motor import runs
from experiments.shared_training import check_runs
from experiments.steering_motor import give_steering_motors
from experiments.steering_motor import motor_factors


class FakeCar:
    """Remembers the motor strength of three cars with two front wheels."""

    def __init__(self) -> None:
        self.strength = torch.full((3, 2), 25.0)

    def get_dofs_kp(self, wheels: list[int]) -> torch.Tensor:
        return self.strength[:, wheels]

    def set_dofs_kp(self, strength: torch.Tensor, wheels: list[int]) -> None:
        self.strength[:, wheels] = strength


class FakeBody:
    """The part of the simulated car that holds its joints."""

    def __init__(self) -> None:
        self.entity = FakeCar()
        self.steer_dofs = [0, 1]


class FakeSim:
    """The part of the simulator that ``give_steering_motors`` uses."""

    def __init__(self) -> None:
        self.car = FakeBody()
        self.device = "cpu"


def test_factors_stay_in_range_and_are_equal_for_both_wheels() -> None:
    factors = motor_factors(4000, 1.0, 10.0, seed=3)
    assert factors.shape == (4000, 2)
    assert factors.min() >= 1.0
    assert factors.max() <= 10.0
    assert torch.equal(factors[:, 0], factors[:, 1])


def test_half_of_the_motors_are_below_the_geometric_middle() -> None:
    factors = motor_factors(4000, 1.0, 10.0, seed=3)[:, 0]
    assert (factors < 10**0.5).float().mean().item() == pytest.approx(0.5, abs=0.03)


def test_same_seed_draws_the_same_motors() -> None:
    assert torch.equal(motor_factors(9, 1.0, 10.0, seed=1), motor_factors(9, 1.0, 10.0, seed=1))
    assert not torch.equal(motor_factors(9, 1.0, 10.0, seed=1), motor_factors(9, 1.0, 10.0, seed=2))


def test_drawing_works_when_new_numbers_go_to_another_device() -> None:
    expected = motor_factors(9, 1.0, 10.0, seed=1)
    with torch.device("meta"):  # stands in for the GPU, which Genesis makes the default
        drawn = motor_factors(9, 1.0, 10.0, seed=1)
    assert torch.equal(drawn, expected)


def test_each_car_gets_its_own_motor() -> None:
    sim = FakeSim()
    give_steering_motors(sim, torch.tensor([[1.0, 1.0], [2.0, 2.0], [10.0, 10.0]]))
    assert sim.car.entity.strength[:, 0].tolist() == [25.0, 50.0, 250.0]


def test_the_seeds_can_train_together() -> None:
    check_runs(runs(2.0))
