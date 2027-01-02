"""Every simulator of the campaign draws the same cars, and every car can turn to both sides."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from deepracer_genesis.envs.mdp import steer_curve_rad
from deepracer_genesis.measurements import real_steer_curve
from deepracer_genesis.seeding import seed_everything
from experiments.camera_chain import build_sim
from experiments.camera_chain import camera_spec
from experiments.camera_drivers import camera_sim
from experiments.campaign_ways import question_1
from experiments.campaign_ways.chain import description
from experiments.campaign_ways.chain import with_values
from experiments.campaign_ways.drive_teachers import teachers_sim
from experiments.campaign_ways.new_process import in_new_process
from experiments.campaign_ways.recording import Recording
from experiments.campaign_ways.recording import track_drives
from experiments.campaign_ways.road_policies import shared_sim
from experiments.campaign_ways.scoring import CARS_PER_TRACK
from experiments.campaign_ways.scoring import one_lap
from experiments.end_angle_cars import RIGHT_END_DEG
from experiments.named_sets.settings import SCALED_ENDS
from experiments.speed_step.drives import chain_test
from experiments.three_ways.inputs import prepare

TRACK = ("Monaco",)
SEED = 5
DRIVER = question_1.end_to_end(question_1.Fixed(question_1.BY_REWARD_FIRST))


def small(chain):
    """The world of a chain with the cars of one scored track, all drawn from one seed."""
    spec = description(with_values(chain, type(chain.stages[0]), backend="cpu"), TRACK)
    return replace(spec, env=replace(spec.env, num_envs=CARS_PER_TRACK), seed=SEED)


def teachers_learn(folder):
    return shared_sim(small(question_1.TEACHER), 1, folder).sim  # without the critic's wrapper


def teachers_drive(folder):
    return teachers_sim(replace(one_lap(small(question_1.TEACHER), 1), seed=SEED), folder)


def pictures_learn(folder):
    """Trainings and their checks: both call ``camera_sim``."""
    return camera_sim(small(DRIVER))


def pictures_are_scored(folder):
    return camera_sim(replace(one_lap(small(DRIVER), 1), seed=SEED))


def finals_drive_dynamics(folder):
    chain = with_values(DRIVER, type(question_1.DYNAMICS), **vars(question_1.DYNAMICS))
    return camera_sim(replace(one_lap(small(chain), 1), seed=SEED))


def errors_are_recorded(folder):
    recording = Recording(
        question_1.road_reader(question_1.Fixed(question_1.READER_FIRST)),
        question_1.RECORDING_DRIVER,
        (folder / "policy.pt",), {TRACK[0]: folder / "reader.pt"},
        CARS_PER_TRACK, folder, "cpu",
    )
    test = replace(chain_test(track_drives(recording, 0)), scenario_seed=SEED)
    return build_sim(test, camera_spec(test))


def steering(build, file: Path) -> None:
    """Save the steering of every car: left and right strength and the pull."""
    prepare()
    seed_everything(SEED)
    sim = build(file.parent)
    cars = (sim._steer_curve_g_l, sim._steer_curve_g_r, sim._steer_curve_off_deg)
    torch.save(torch.stack([own.flatten().cpu() for own in cars]), file)


def cars_of(build, folder):
    file = folder / f"{build.__name__}.pt"
    in_new_process(steering, build, file)
    return torch.load(file)


def full_right_deg(cars):
    left, right, pull = cars[:, :, None]
    command = torch.full_like(left, -1.0)
    angles = steer_curve_rad(
        real_steer_curve(), command, left_gain=left, right_gain=right, offset_deg=pull
    )
    return -torch.rad2deg(angles)


@pytest.mark.parametrize("build", [
    teachers_drive, pictures_learn, pictures_are_scored, errors_are_recorded
])
def test_every_simulator_has_the_cars_of_the_teachers_training(build, tmp_path):
    expected = cars_of(teachers_learn, tmp_path)
    assert len(expected[2].unique()) == CARS_PER_TRACK
    torch.testing.assert_close(cars_of(build, tmp_path), expected)


@pytest.mark.skipif(question_1.PULL != SCALED_ENDS, reason="the older cars have other ends")
@pytest.mark.parametrize("build", [teachers_learn, pictures_learn, finals_drive_dynamics])
def test_full_right_stays_possible(build, tmp_path):
    assert full_right_deg(cars_of(build, tmp_path)).min() >= RIGHT_END_DEG[0] - 0.01
