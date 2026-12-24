"""The road's movement must give the pull of a car that follows its commands exactly."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from experiments.car_steering import CarSteering
from experiments.delay_aware_pursuit import DECISION_S
from experiments.delay_aware_pursuit import DelayAwarePursuit
from experiments.learned_correction import OpenCorrectionEnv
from experiments.pull_estimate import OffsetIntegralPursuit
from experiments.pull_estimate import PullEstimatingPursuit
from experiments.pull_estimate import pursue
from experiments.pull_estimate import turn_error
from experiments.true_critic import CRITIC_GROUP
from experiments.waypoint_policy_features import POINTS

RULE = DelayAwarePursuit(waypoint=1, gain=1.5, speed=1.5, delay_s=0.18)
PULLS = torch.tensor([-3.0, 0.0, 2.0, 6.0])


def seen(place: torch.Tensor, sent: torch.Tensor) -> TensorDict:
    """Shows a straight road along the x axis to cars at ``(cars, 3)`` x, y and heading."""
    dx = torch.arange(1, POINTS + 1) * 0.5
    dy = -place[:, 1:2]
    cos, sin = torch.cos(place[:, 2:]), torch.sin(place[:, 2:])
    x, y = cos * dx + sin * dy, cos * dy - sin * dx
    road = torch.stack((place[:, 1] / 0.35, torch.sin(place[:, 2]), torch.cos(place[:, 2])), 1)
    commands = torch.stack((sent, torch.ones_like(sent)), dim=2).flatten(1)
    state = torch.cat((road, commands, x / 3, y / 3, torch.ones_like(x)), dim=1)
    return TensorDict({"state": state}, batch_size=len(state))


def drive(decisions: int) -> PullEstimatingPursuit:
    """Drives cars with different pulls that follow the rule's own model of movement."""
    driver = PullEstimatingPursuit(RULE, least_weight=0.06, wait=0)
    place, sent = torch.zeros(len(PULLS), 3), torch.zeros(len(PULLS), 6)
    for _ in range(decisions):
        command = driver(seen(place, sent[:, :4]))[:, :1]
        sent = torch.cat((command, sent[:, :-1]), dim=1)
        angles = CarSteering.with_pull(PULLS).angles(sent)
        forward, left, turn = RULE.motion_between(angles, -DECISION_S, 0.0)
        heading = place[:, 2]
        place = place + torch.stack((
            torch.cos(heading) * forward - torch.sin(heading) * left,
            torch.sin(heading) * forward + torch.cos(heading) * left,
            turn), dim=1)
    return driver


def test_the_learned_pull_is_the_true_pull() -> None:
    torch.testing.assert_close(drive(150).pull_deg, PULLS, rtol=0, atol=0.1)


def test_a_known_pull_changes_nothing_for_our_own_car() -> None:
    generator = torch.Generator().manual_seed(1)
    place = 0.1 * torch.randn(20, 3, generator=generator)
    observations = seen(place, torch.rand(20, 4, generator=generator) - 0.5)
    ours = CarSteering.with_pull(torch.zeros(20))
    commands = pursue(RULE, observations, ours)
    torch.testing.assert_close(commands, RULE(observations), atol=1e-5, rtol=0)


@pytest.mark.parametrize("angle", [-0.15, 0.0, 0.1])
def test_command_and_angle_belong_together(angle: float) -> None:
    car = CarSteering(torch.tensor([2.0]), torch.tensor([1.2]), torch.tensor([0.9]))
    command = car.commands(torch.tensor([angle]))
    assert float(car.angles(command[:, None])) == pytest.approx(angle, abs=1e-4)


def test_no_measurement_from_points_that_fold_back() -> None:
    x = torch.tensor([[0.4, 0.6, 0.5, 0.2]])
    still = (torch.zeros(1), torch.zeros(1), torch.zeros(1))
    assert float(turn_error((x, x), (x, x), still)) == 0.0


def test_the_offset_correction_learns_up_to_its_limit() -> None:
    driver = OffsetIntegralPursuit(RULE, rate=1.0, limit_deg=6.0)
    beside = torch.tensor([[0.0, 0.35, 0.0], [0.0, -0.35, 0.0]])  # half a road width
    driver(seen(beside, torch.zeros(2, 4)))
    torch.testing.assert_close(driver.pull_deg, torch.tensor([DECISION_S, -DECISION_S]))
    for _ in range(200):
        driver(seen(beside, torch.zeros(2, 4)))
    torch.testing.assert_close(driver.pull_deg, torch.tensor([6.0, -6.0]))


def test_without_strength_the_offset_correction_is_the_plain_rule() -> None:
    observations = seen(torch.tensor([[0.0, 0.2, 0.1]]), torch.zeros(1, 4))
    commands = OffsetIntegralPursuit(RULE, rate=0.0)(observations)
    torch.testing.assert_close(commands, RULE(observations), rtol=0, atol=1e-5)


def test_new_cars_start_without_the_pull_of_the_old_ones() -> None:
    driver = OffsetIntegralPursuit(RULE, rate=1.0)
    beside = torch.tensor([[0.0, 0.35, 0.0], [0.0, -0.35, 0.0]])
    driver(seen(beside, torch.zeros(2, 4)))
    driver.restart(torch.tensor([1, 0]))
    torch.testing.assert_close(driver.pull_deg, torch.tensor([0.0, -DECISION_S]))
    assert driver.fresh().pull_deg == 0.0


def test_the_critic_sees_the_commands_and_the_memory_of_the_rule() -> None:
    beside = torch.tensor([[0.0, 0.35, 0.0], [0.0, -0.35, 0.0]])

    def observe() -> TensorDict:
        observations = seen(beside, torch.zeros(2, 4))
        observations[CRITIC_GROUP] = torch.zeros(2, 3)
        return observations

    sim = SimpleNamespace(num_envs=2, num_actions=2, device="cpu", cfg={}, max_episode_length=9,
                          get_observations=observe,
                          step=lambda _: (observe(), torch.zeros(2), torch.tensor([1, 0]), {}))
    env = OpenCorrectionEnv(sim, OffsetIntegralPursuit(RULE, rate=1.0, limit_deg=6.0))
    env.get_observations()
    shown = env.step(torch.zeros(2, 2))[0]
    # The first car is new, so it has learned for one decision; the other one for two.
    pull = torch.tensor([DECISION_S, -2 * DECISION_S])
    torch.testing.assert_close(shown[CRITIC_GROUP][:, -1], pull / 6.0)
    torch.testing.assert_close(shown[CRITIC_GROUP][:, 3:5], env._base_commands)
    torch.testing.assert_close(shown["state"], observe()["state"])
