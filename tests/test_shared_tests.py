"""Every policy of a shared test must drive the same cars as a test of one policy."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from experiments.camera_motion_features import register
from experiments.campaign.cell import make_policy_env
from experiments.mindr_train import DrivingTest
from experiments.mindr_train import MindrRun
from experiments.shared_tests import give_same_cars
from experiments.shared_tests import test_spec as shared_spec

POLICIES = 3
TEST = DrivingTest("unseen", 4, seed=20261222)


def cars_of(policies: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Builds the test cars and reads their random properties and starts."""
    run = MindrRun("F-cam-lasting-sent4", "allDRwidedelay", 0, Path("unused"))
    sim = make_policy_env(shared_spec(run, TEST, policies), run.job, per_track_limit=True)
    cars = give_same_cars(sim, TEST.cars, policies)
    facts = {
        "throttle": sim._throttle_mps.flatten(),
        "pull": sim._steer_curve_off_deg,
        "left gain": sim._steer_curve_g_l,
        "place on the track": sim.track.localize(sim.base_pos[:, :2])["progress_m"],
        "track": sim.track.variant_idx,
    }
    return facts, cars


@pytest.fixture(scope="module")
def shared() -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    register()
    return cars_of(POLICIES)


def test_all_policies_get_the_same_cars(shared) -> None:
    facts, cars = shared
    for name, values in facts.items():
        for own in cars[1:]:
            torch.testing.assert_close(values[own], values[cars[0]], rtol=0, atol=1e-4, msg=name)


def test_they_are_the_cars_of_a_test_with_one_policy(shared) -> None:
    facts, cars = shared
    alone, only = cars_of(1)
    for name, values in facts.items():
        expected = alone[name][only[0]]
        torch.testing.assert_close(values[cars[0]], expected, rtol=0, atol=1e-4, msg=name)


def test_every_car_belongs_to_one_policy(shared) -> None:
    _, cars = shared
    assert sorted(cars.flatten().tolist()) == list(range(cars.numel()))
