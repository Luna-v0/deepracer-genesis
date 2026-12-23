"""A gyroscope must give the pull of a car that follows its commands exactly."""

from __future__ import annotations

import torch

from experiments.car_steering import CarSteering
from experiments.delay_aware_pursuit import DECISION_S
from experiments.gyroscope import GyroscopePursuit
from experiments.gyroscope import TurnMeter
from tests.test_pull_estimate import PULLS
from tests.test_pull_estimate import RULE
from tests.test_pull_estimate import seen


def test_the_learned_pull_is_the_true_pull() -> None:
    rate = torch.zeros(len(PULLS))
    meter = TurnMeter(lambda: rate)
    driver = GyroscopePursuit(rule=RULE, least_weight=0.06, wait=0, turned=meter)
    sent = torch.zeros(len(PULLS), 6)
    for _ in range(150):
        command = driver(seen(torch.zeros(len(PULLS), 3), sent[:, :4]))[:, :1]
        sent = torch.cat((command, sent[:, :-1]), dim=1)
        angles = CarSteering.with_pull(PULLS).angles(sent)
        rate = RULE.motion_between(angles, -DECISION_S, 0.0)[2] / DECISION_S
    torch.testing.assert_close(driver.pull_deg, PULLS, rtol=0, atol=0.2)
