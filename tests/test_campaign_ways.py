"""The chains of the campaign say exactly what the pilot trained, and nothing is ignored."""

from __future__ import annotations

from dataclasses import replace
from json import loads
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from deepracer_genesis.campaign.pick import Fixed
from deepracer_genesis.campaign.plan import Cell
from deepracer_genesis.campaign.plan import EarlyStop
from deepracer_genesis.campaign.training import checked
from deepracer_genesis.experiment import PPO
from deepracer_genesis.experiment import CameraEnvironment
from deepracer_genesis.experiment import DomainRandomizationCamera
from deepracer_genesis.experiment import DomainRandomizationPhysics
from deepracer_genesis.experiment import Pipeline
from experiments.camera_drivers import CNN
from experiments.camera_drivers import MLP
from experiments.camera_drivers import copy_settings
from experiments.camera_drivers import reward_settings
from experiments.camera_drivers import training_spec
from experiments.campaign_ways import copying
from experiments.campaign_ways import driver_with_reader
from experiments.campaign_ways import end_to_end
from experiments.campaign_ways import pictures
from experiments.campaign_ways import prepared
from experiments.campaign_ways import question_1
from experiments.campaign_ways import road_policies
from experiments.campaign_ways import road_reader
from experiments.campaign_ways.chain import EXACT_DRIVER
from experiments.campaign_ways.chain import READER
from experiments.campaign_ways.chain import as_text
from experiments.campaign_ways.chain import check_stages
from experiments.campaign_ways.chain import description
from experiments.campaign_ways.chain import stage
from experiments.campaign_ways.chain import with_values
from experiments.campaign_ways.driver_with_reader import StrongerErrors
from experiments.campaign_ways.pictures import CHECKS_FILE
from experiments.campaign_ways.pictures import DRIVER_FILE
from experiments.campaign_ways.pictures import LAST_FILE
from experiments.campaign_ways.pictures import keep_best
from experiments.campaign_ways.recording import named_cars
from experiments.campaign_ways.road_policies import SlowAdam
from experiments.campaign_ways.scoring import track_values
from experiments.campaign_ways.stages import DomainRandomizationStart
from experiments.campaign_ways.stages import DriverPolicy
from experiments.campaign_ways.stages import SentCommands
from experiments.campaign_ways.stages import SlowerActor
from experiments.feature_match.errors import RecordedErrors
from experiments.feature_match.road_values import NAMES
from experiments.mindr_train import PLANTS
from experiments.mindr_train import ppo_settings
from experiments.named_sets.runs import training_spec as named_spec
from experiments.named_sets.settings import BASIC
from experiments.named_sets.runs import car_name
from experiments.named_sets.settings import DYNAMICS
from experiments.named_sets.settings import DYNAMICS_SMALL
from experiments.speed_step.settings import TRAINING_TRACKS
from experiments.stacked_ppo import StackedAdam
from experiments.three_ways import runs
from experiments.three_ways.inputs import prepare
from experiments.three_ways.stopping import StopRule

# Fields of a description that only Genesis's own training and test read, not the pilot's.
NOT_USED = ("eval", "group", "objective", "total_env_steps", "variant")
READER_VALUES = question_1.READER_FIRST


@pytest.fixture(autouse=True)
def pilot(monkeypatch):
    """The pilot drove our own car and had another network."""
    prepare()
    own = {
        "CAR": question_1.BASIC,
        "CNN": CNN | {"activation": "elu"},
        "ACTOR": MLP,
        "BEST_READER": READER_VALUES,
    }
    for name, value in own.items():
        monkeypatch.setattr(question_1, name, value)


def cell(chain: Pipeline, seed: int = 0, root: Path = Path("cell")) -> Cell:
    tracks = tuple(training_spec(runs.by_reward(0)).env.tracks)
    steps, scored = runs.by_reward(0).steps, ("Canada_Training",)
    return Cell("way", chain, seed, steps, tracks, scored, root, 10, EarlyStop(5, 3, 0.02))


def used(spec) -> dict:
    whole = {name: value for name, value in spec.to_dict().items() if name not in NOT_USED}
    whole["algorithm"]["ppo"].pop("entropy_coef")  # the pilot sets it later, see the settings
    return whole


def without(chain: Pipeline, kind: type) -> Pipeline:
    return Pipeline([own for own in chain.stages if not isinstance(own, kind)])


def by_reward() -> Pipeline:
    return question_1.end_to_end(Fixed(question_1.BY_REWARD_FIRST))


def by_copying() -> Pipeline:
    return question_1.copying(Fixed(question_1.COPYING_FIRST))


def decoupled() -> Pipeline:
    return question_1.driver_with_reader(Fixed(question_1.DRIVER_FIRST))


def test_end_to_end_is_the_pilots_training():
    pilots, ours = runs.by_reward(0), end_to_end.run_of(cell(by_reward()))
    assert used(training_spec(ours)) == used(training_spec(pilots))
    settings = reward_settings(pilots, training_spec(pilots), pilots.policies[0])
    assert ours.policies[0].settings == settings
    same = ("cars", "steps", "check_every", "check_seeds", "least_spread", "actor_rate_share", "stop",
            "critic_sees_pictures", "standard_reward", "speed", "backend", "teacher")
    assert {name: vars(ours)[name] for name in same} == {name: vars(pilots)[name] for name in same}


def test_copying_is_the_pilots_training(monkeypatch):
    monkeypatch.setattr(copying, "own_teacher", lambda own: Path(f"teacher_{own.seed}"))
    pilots = runs.copying((0, 1, 2, 3))
    ours = copying.run_of([cell(by_copying(), seed) for seed in range(4)])
    left, right = used(training_spec(ours)), used(training_spec(pilots))
    left.pop("algorithm"), right.pop("algorithm")  # PPO, which copying does not use
    assert left == right
    assert [policy.settings for policy in ours.policies] == [copy_settings(
        training_spec(pilots))] * 4
    assert [policy.seed_index for policy in ours.policies] == [0, 1, 2, 3]
    assert [policy.teacher_file.name for policy in ours.policies][3] == "teacher_3"
    assert ours.teacher.arm == pilots.teacher.arm


def test_teacher_is_the_pilots_teacher():
    pilots = runs.teacher_runs((0,))[0]
    teacher = question_1.exact_driver(question_1.BlindOracleFeatures, "oracle-blind")
    spec = description(teacher, named_spec(pilots).env.tracks)
    assert used(spec) == used(named_spec(pilots))
    ours, theirs = road_policies.learning(teacher, spec), ppo_settings(pilots, named_spec(pilots))
    assert ours | {"save_interval": 0} == theirs | {"save_interval": 0}


def test_decoupled_policy_is_the_pilots_policy():
    pilots = runs.two_part_policies((0,))[0]
    ours = driver_with_reader.shared_description([cell(decoupled())])
    left, right = used(ours), used(named_spec(pilots))
    for spec in (left, right):
        spec["env"].pop("feature_params")  # other recorded errors
        spec["env"].pop("reward")  # the same formula, once for road values, once for pictures
    assert left == right


def test_named_sets_are_the_visible_cars():
    for visible, named in (
        (question_1.BASIC, BASIC),
        (question_1.DYNAMICS_SMALL, DYNAMICS_SMALL),
        (question_1.DYNAMICS, DYNAMICS),
    ):
        cars = PLANTS[car_name(named, question_1.PULL)]
        assert {name: value for name, value in vars(visible).items() if name in cars} == cars
    question_1.CAR = question_1.DYNAMICS_SMALL
    driver = question_1.exact_driver(question_1.RoadSetFeatures, "shape-noisy")
    assert named_cars(driver) == (DYNAMICS_SMALL, question_1.PULL)


@pytest.mark.parametrize("change", [
    lambda chain: chain >> DomainRandomizationPhysics(),
    lambda chain: chain >> SlowerActor(0.5),
    lambda chain: without(chain, SentCommands),
])
def test_other_stages_are_an_error(change):
    with pytest.raises(ValueError, match="exactly the stages"):
        end_to_end.train([cell(change(by_reward()))])


@pytest.mark.parametrize(("kind", "values"), [
    (CameraEnvironment, {"tracks": ("Monaco",)}),
    (DomainRandomizationCamera, {"brightness": (0.5, 1.5)}),
    (DomainRandomizationCamera, {"pixel_noise": 0.1}),
    (PPO, {"horizon": 48}),
    (DriverPolicy, {"actor_sees": ("camera",)}),
    (DriverPolicy, {"critic_sees": ("camera", "true_values")}),
])
def test_values_that_the_training_ignores_are_an_error(kind, values):
    with pytest.raises(ValueError):
        end_to_end.run_of(cell(with_values(by_reward(), kind, **values)))


def test_stages_refuse_what_the_simulator_cannot_do():
    with pytest.raises(ValueError, match="always starts"):
        DomainRandomizationStart(place=True, sideways_m=0.1, heading_rad=0.3, direction=0.5)
    with pytest.raises(ValueError, match="remembers 4"):
        SentCommands(remembered=8)


def test_cells_that_train_together_need_the_same_world():
    first = cell(by_copying())
    others = (
        replace(first, stop=EarlyStop(4, 2, 0.03)),
        replace(first, pipeline=with_values(first.pipeline, CameraEnvironment, max_speed=1.5)),
    )
    for other in others:
        with pytest.raises(ValueError, match="same world"):
            copying.shared_description([first, other])


def test_every_searched_setting_has_a_first_value():
    ways = (
        (question_1.end_to_end, question_1.BY_REWARD_FIRST),
        (question_1.copying, question_1.COPYING_FIRST),
        (question_1.road_reader, question_1.READER_FIRST),
        (question_1.driver_with_reader, question_1.DRIVER_FIRST),
    )
    for chain, first in ways:
        fixed = Fixed(first)
        chain(fixed)
        assert not fixed.unused
    checked(question_1.road_reader(Fixed(READER_VALUES)))  # the campaign does this for each try
    check_stages(question_1.road_reader(Fixed(READER_VALUES)), READER)
    check_stages(question_1.TEACHER, EXACT_DRIVER)


def test_groups_never_mix_training_and_scoring_and_keep_relatives():
    campaign = question_1.CAMPAIGN
    folds = campaign.plan.folds
    assert sorted(track for fold in folds for track in fold) == sorted(TRAINING_TRACKS)
    for fold in folds:
        assert {name.replace("_open", "_pro") for name in fold if name.endswith("_open")} <= set(fold)
        assert ("2022_summit_speedway_mini" in fold) == ("2024_reinvent_champ_cw" in fold)
    trained, scored = campaign.plan.search_split(0, 1)
    assert not set(trained) & set(scored) and not set(trained) & set(folds[0])


def test_prepared_files_belong_to_exactly_these_tracks(tmp_path):
    folder = prepared.make_folder(tmp_path, ("Monaco", "Austin"))
    assert prepared.make_folder(tmp_path, ("Bowtie_track",)) != folder
    assert prepared.find_folder(tmp_path, ("Austin", "Monaco")) == folder
    with pytest.raises(FileNotFoundError, match=r"prepare\.py"):
        prepared.find_folder(tmp_path, ("Monaco",))
    with pytest.raises(FileNotFoundError, match=r"prepare\.py"):
        prepared.existing(prepared.teacher_file(folder, 0))


def test_texts_of_equal_chains_are_equal():
    assert as_text(by_copying()) == as_text(by_copying())
    assert as_text(by_copying()) != as_text(with_values(by_copying(), CameraEnvironment, num_envs=65))
    assert " at 0x" not in as_text(by_copying())


def test_error_strength_belongs_to_the_policy(tmp_path):
    file = tmp_path / "errors.npz"
    np.savez(file, names=NAMES, errors=np.ones((50, len(NAMES)), np.float32),
             ends=np.arange(50) == 49)
    cpu = torch.device("cpu")
    errors = StrongerErrors(4, cpu, file=file, needed=NAMES, strengths=(0.5, 1.5))
    plain = RecordedErrors(4, cpu, file, NAMES)
    for own in (errors, plain):
        random = torch.Generator().manual_seed(1)
        own.restart(torch.arange(4), random)
        own.advance(torch.tensor([1, 2]), random)
        own.advance(torch.tensor([1, 2]), random)
    factors = torch.tensor([0.5, 1.5, 0.5, 1.5])[:, None]
    assert torch.allclose(errors.now, factors * plain.now)


def test_slower_actor_only_slows_its_own_policy():
    weights, gradient = torch.ones(2, 3), torch.ones(2, 3)
    usual, slow = weights.clone(), weights.clone()
    norm, rates = torch.ones(2, 1), torch.full((2, 1), 0.1)
    StackedAdam(usual, norm).step(gradient, rates)
    SlowAdam(slow, norm, torch.tensor([[1.0], [0.1]])).step(gradient, rates)
    assert torch.allclose(slow[0], usual[0])
    assert torch.allclose(1 - slow[1], 0.1 * (1 - usual[1]))


def test_out_of_time_counts_as_not_finished():
    laps = {"end": [0, 1, 3, 5], "speed": [1.0, 2.0, 1.0, 0.0]}
    assert track_values(laps) == {
        "mean_speed_mps": 1.0, "clean_completion_rate": 0.25, "episode_rule": "first_per_env"
    }


def test_best_check_before_the_stop_is_kept(tmp_path):
    folder = tmp_path / "training"
    folder.mkdir()
    for part in range(1, 7):
        (folder / f"part_{part:02d}.pt").write_text(str(part))
    own = cell(by_reward(), root=tmp_path / "cell")
    # Ends after check 4; the better check 6 belongs to nobody.
    own = replace(own, stop=EarlyStop(3, 2, 0.03))
    keep_best(own, [0.5, 0.9, 0.91, 0.92, 0.9, 1.0], 100, folder)
    assert (own.root / DRIVER_FILE).read_text() == "4"
    assert (own.root / LAST_FILE).read_text() == "4"
    checks = loads((own.root / CHECKS_FILE).read_text())
    assert (checks["last"], checks["steps"]) == (4, 400)
    keep_best(replace(own, stop=None), [0.5, 0.9, 0.91, 0.92, 0.9, 1.0], 100, folder)
    assert (own.root / DRIVER_FILE).read_text() == "6"


@pytest.mark.parametrize(
    ("shares", "left"),
    [
        ([0.5, 0.9, 0.7], {"part_02.pt", "part_03.pt"}),
        ([0.5, 0.9, 0.7, 0.8], {"part_02.pt", "part_04.pt"}),  # the rule ends it here
        ([0.5, 0.9, 0.7, 0.8, 1.0], {"part_02.pt", "part_04.pt"}),  # others still train
    ],
)
def test_a_training_keeps_two_networks_on_the_disk(tmp_path, monkeypatch, shares, left):
    monkeypatch.setattr(pictures.Training, "save", lambda self: None)
    training = object.__new__(pictures.SmallTraining)
    training.run = SimpleNamespace(
        out=tmp_path, policies=[SimpleNamespace(name="driver")], stop=StopRule(3, 2, 0.03)
    )
    training.progress = SimpleNamespace(shares=lambda name: shares)
    for part in range(1, len(shares) + 1):
        (training.folder("driver") / f"part_{part:02d}.pt").touch()
    (tmp_path / "driver/best_check.pt").touch()
    (tmp_path / "training_state.pt").touch()
    training.save()
    assert {file.name for file in (tmp_path / "driver").iterdir()} == left
    assert (tmp_path / "training_state.pt").exists()


def test_reader_is_scored_by_its_error_in_cm(tmp_path):
    own = cell(question_1.road_reader(Fixed(READER_VALUES)), root=tmp_path)
    (tmp_path / road_reader.ERRORS_FILE).write_text('{"Monaco": 2.0, "Austin": 4.0}')
    found = road_reader.record(own)
    assert found.holdout["Austin"] == {"reading_error_cm": 4.0}
    assert road_reader.score(found) == -3.0


def test_reader_layers_are_those_of_the_chain():
    reader = stage(question_1.road_reader(Fixed(READER_VALUES)), question_1.RoadReader)
    assert reader.cnn == question_1.CNN and reader.hidden == question_1.DENSE
