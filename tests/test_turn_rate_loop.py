"""The loop must hide a car's wrong steering from the driver, and leave a right car alone."""

from __future__ import annotations

import torch

from experiments.car_steering import CarSteering
from experiments.delay_aware_pursuit import DECISION_S
from experiments.delay_aware_pursuit import steering_angle
from experiments.gyroscope import TurnMeter
from experiments.turn_rate_loop import LoopGains
from experiments.turn_rate_loop import TurnRateLoop
from experiments.turn_rate_loop import as_wanted
from tests.test_pull_estimate import RULE
from tests.test_pull_estimate import seen

WANTED = 0.3
GAINS = LoopGains(now=0.3, lasting=0.1)


def last_command(car: CarSteering, share: float = 1.0) -> torch.Tensor:
    """Drives 150 decisions with a driver that always wants the same steering.

    Args:
        car: How the wheels answer.
        share: True speed, known to the loop, as a share of the assumed one.
    """
    cars = len(car.pull_deg)
    wanted = torch.tensor([[WANTED, 1.0]]).repeat(cars, 1)
    rate, sent = torch.zeros(cars), torch.zeros(cars, 6)
    speeds = torch.full((cars,), share * RULE.speed)
    meter = TurnMeter(lambda: rate)
    loop = TurnRateLoop(lambda _: wanted, RULE, GAINS, meter, lambda: speeds, wait=8)
    for _ in range(150):
        command = loop(seen(torch.zeros(cars, 3), sent[:, :4]))[:, :1]
        sent = torch.cat((command, sent[:, :-1]), dim=1)
        rate = share * RULE.motion_between(car.angles(sent), -DECISION_S, 0.0)[2] / DECISION_S
    return command


def test_a_wrong_car_turns_as_the_driver_wanted() -> None:
    car = CarSteering(
        torch.tensor([-3.0, 2.0, 0.0]), torch.tensor([1.2, 0.8, 0.8]), torch.ones(3))
    angles = car.angles(last_command(car))[:, 0]
    wanted = steering_angle(torch.full((3,), WANTED))
    torch.testing.assert_close(angles, wanted, atol=2e-3, rtol=0)


def test_our_own_car_gets_the_wanted_command() -> None:
    command = last_command(CarSteering.with_pull(torch.zeros(2)))
    torch.testing.assert_close(command, torch.full((2, 1), WANTED), atol=5e-3, rtol=0)


def test_a_slow_car_with_known_speed_gets_the_wanted_command() -> None:
    command = last_command(CarSteering.with_pull(torch.zeros(2)), share=0.5)
    torch.testing.assert_close(command, torch.full((2, 1), WANTED), atol=5e-3, rtol=0)


def test_the_driver_sees_its_own_commands() -> None:
    before = seen(torch.zeros(2, 3), torch.full((2, 4), 0.5))
    expected = seen(torch.zeros(2, 3), torch.full((2, 4), 0.1))
    after = as_wanted(before, torch.full((2, 6), 0.1))
    torch.testing.assert_close(after["state"], expected["state"])
    assert float(before["state"][0, 3]) == 0.5
