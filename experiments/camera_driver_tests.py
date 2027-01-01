"""Drive camera policies one clean lap: a short check in the training and the full test after it."""

from __future__ import annotations

from collections.abc import Iterator
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from json import dumps
from json import loads
from multiprocessing import get_context
from typing import TYPE_CHECKING

import torch

from deepracer_genesis.configs.lap_guard import lap_guard_steps
from deepracer_genesis.crn import build_scenario_bank
from deepracer_genesis.seeding import seed_everything
from experiments.camera_drivers import CHECK_SEED
from experiments.camera_drivers import camera_sim
from experiments.camera_drivers import saved_driver
from experiments.camera_drivers import with_pictures
from experiments.three_ways.inputs import prepare
from experiments.camera_networks import with_byte_pictures
from experiments.campaign.cell import evaluation_limit_s
from experiments.mindr_train import CLEAN
from experiments.mindr_train import TESTS
from experiments.mindr_train import describe
from experiments.mindr_train import summary
from experiments.shared_tests import LAP_FACTS
from experiments.shared_tests import give_same_cars
from experiments.sight_speed_pilot import first_laps
from experiments.turnable_cars import turning_radii

if TYPE_CHECKING:
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from deepracer_genesis.experiment.spec import ExperimentSpec
    from experiments.camera_drivers import CameraDriverRun
    from experiments.mindr_train import DrivingTest

MOST_CARS = 384  # per simulator, so that the pictures fit into 8 GB
STAND_STILL = (0.0, -1.0)  # steering, speed


class PictureDriver:
    """Lets every policy drive its own cars; cars without a policy stand still.

    Attributes:
        networks: The policies.
        cars: ``(policies, cars)`` numbers of the simulator's cars that each policy drives.
    """

    def __init__(self, networks: Sequence[MLPModel], cars: torch.Tensor) -> None:
        self.networks = networks
        self.cars = cars

    def __call__(self, seen: TensorDict) -> torch.Tensor:
        commands = torch.tensor(STAND_STILL, device=self.cars.device).repeat(len(seen), 1)
        for network, own in zip(self.networks, self.cars, strict=True):
            commands[own] = network(with_byte_pictures(seen[own]))
        return commands


@torch.inference_mode()
def restart(sim: VectorDeepRacerEnv, seed: int, same_start: bool = False) -> None:
    """Restarts all cars and random numbers, so that what follows depends on the seed only.

    Args:
        sim: The simulator itself, without wrappers.
        seed: Seed of the starts, the cars and all other random numbers.
        same_start: Whether all cars of a track get the same start and properties.
    """
    seed_everything(seed)
    sim.attach_scenarios(build_scenario_bank(seed, 1, sim))
    if same_start:
        sim._scenario_slots = [0] * sim.num_envs
    everyone = torch.arange(sim.num_envs, device=sim.device)
    sim.reset_idx(everyone)
    sim._post_physics(everyone)


def check(
    sim: VectorDeepRacerEnv,
    networks: Sequence[MLPModel],
    speed: float,
    seeds: Sequence[int] = (CHECK_SEED,),
) -> list[dict]:
    """Drives one lap per training track and policy; all policies get the same cars.

    The cars stay where the check leaves them, so call ``restart`` before the next training.

    Args:
        sim: The training simulator itself, without wrappers.
        networks: The policies.
        speed: Speed cap in m/s, for the time limit.
        seeds: One drive for each of these seeds of the starts.

    Returns:
        For each policy the facts about its laps.
    """
    drives = [check_once(sim, networks, speed, seed) for seed in seeds]
    return [add_laps(laps) for laps in zip(*drives, strict=True)]


def add_laps(drives: Sequence[dict]) -> dict:
    """Joins one policy's drives on the same tracks.

    Args:
        drives: Facts from ``lap_facts``.
    """
    names = [name for name in drives[0] if name != "tracks"]
    joined = {name: [value for laps in drives for value in laps[name]] for name in names}
    return joined | {"tracks": drives[0]["tracks"]}


def check_once(
    sim: VectorDeepRacerEnv, networks: Sequence[MLPModel], speed: float, seed: int
) -> list[dict]:
    """Drives one lap per training track and policy; see ``check``.

    Args:
        sim: The training simulator itself, without wrappers.
        networks: The policies.
        speed: Speed cap in m/s.
        seed: Seed of the starts.
    """
    cars = one_car_per_track(sim.track.variant_idx, len(networks))
    with one_timed_lap(sim, speed):
        restart(sim, seed, same_start=True)
        sim.share_sensor_errors(cars)
        return lap_facts(first_laps(sim, PictureDriver(networks, cars)), cars)


def one_car_per_track(tracks: torch.Tensor, policies: int) -> torch.Tensor:
    """Gives every policy one car on each track.

    Args:
        tracks: Track number of every car.
        policies: How many policies drive.

    Returns:
        ``(policies, tracks)`` car numbers.

    Raises:
        ValueError: If a track has fewer cars than there are policies.
    """
    on_track = [(tracks == track).nonzero().flatten() for track in tracks.unique()]
    if min(len(cars) for cars in on_track) < policies:
        raise ValueError(f"The check needs {policies} cars on every track")
    return torch.stack([cars[:policies] for cars in on_track], dim=1)


@contextmanager
def one_timed_lap(sim: VectorDeepRacerEnv, speed: float) -> Iterator[None]:
    """Ends every drive after one lap or after the time limit of the policy tests.

    Args:
        sim: The simulator itself; its own rules come back at the end.
        speed: Speed cap in m/s.
    """
    rules = sim.cfg["termination"]
    before = rules["laps_target"], sim.episode_time_guard_s, sim.max_episode_length
    rules["laps_target"] = 1
    limit_time(sim, speed)
    try:
        yield
    finally:
        rules["laps_target"], sim.episode_time_guard_s, sim.max_episode_length = before


def limit_time(sim: VectorDeepRacerEnv, speed: float) -> None:
    """Sets the time limit of ``campaign.cell.make_policy_env``.

    Args:
        sim: The simulator itself.
        speed: Speed cap in m/s.
    """
    sim.episode_time_guard_s = evaluation_limit_s(sim.track.total_len_env, speed)
    sim.max_episode_length = lap_guard_steps(sim.episode_time_guard_s, sim.dt)


def lap_facts(laps: dict, cars: torch.Tensor) -> list[dict]:
    """Splits the result of ``first_laps`` by policy.

    Args:
        laps: Facts with one value per car of the simulator.
        cars: ``(policies, cars)`` numbers of each policy's cars.
    """
    facts = {name: torch.tensor(laps[name]) for name in LAP_FACTS}
    return [
        {name: values[own].tolist() for name, values in facts.items()} | {"tracks": laps["tracks"]}
        for own in cars.cpu()
    ]


def clean_share(laps: dict) -> float:
    """Returns the share of clean laps, from 0 to 1.

    Args:
        laps: One policy's facts from ``lap_facts``.
    """
    return laps["terminal"].count(CLEAN) / len(laps["terminal"])


def run_tests(run: CameraDriverRun) -> None:
    """Drives the full tests and adds them to every policy's ``result.json``.

    Args:
        run: A run whose policies are trained.
    """
    for name in run.tests:
        every_policy = full_test(run, name, tracks_of(run, TESTS[name]))
        for policy, laps in zip(run.policies, every_policy, strict=True):
            file = run.out / policy.name / "result.json"
            file.write_text(dumps(loads(file.read_text()) | {name: laps}))
            print(f"DONE {policy.name} {name} {summary(laps)}", flush=True)


def tracks_of(run: CameraDriverRun, test: DrivingTest) -> tuple[str, ...]:
    """Lists the tracks of a test.

    Args:
        run: The run's settings.
        test: Which cars drive where.
    """
    training, unseen = describe(run.state_run, run.plant)
    if test.tracks == "training":
        return run.tracks or training.env.tracks
    return unseen.env.tracks


def full_test(run: CameraDriverRun, name: str, tracks: Sequence[str]) -> list[dict]:
    """Drives one test, a few tracks at a time, each group in a new program.

    Args:
        run: A run whose policies are trained.
        name: Key of ``TESTS``.
        tracks: Where to drive.

    Returns:
        For each policy the same facts as ``mindr_train.drive``.
    """
    size = max(1, MOST_CARS // (TESTS[name].cars * len(run.policies)))
    groups = [tuple(tracks[first : first + size]) for first in range(0, len(tracks), size)]
    with ProcessPoolExecutor(1, get_context("spawn"), max_tasks_per_child=1) as pool:
        results = list(pool.map(partial(drive_group, run, name), groups))
    return [join_groups(parts) for parts in zip(*results, strict=True)]


@torch.inference_mode()
def drive_group(run: CameraDriverRun, name: str, tracks: tuple[str, ...]) -> list[dict]:
    """Drives one test on some of its tracks.

    Args:
        run: A run whose policies are trained.
        name: Key of ``TESTS``.
        tracks: Where to drive.

    Returns:
        For each policy the facts about its laps.
    """
    prepare()
    test, policies = TESTS[name], len(run.policies)
    spec = describe_test(run, test, tracks)
    seed_everything(spec.seed)
    sim = camera_sim(spec, run.motion_sensor)
    limit_time(sim, run.speed)
    cars = give_same_cars(sim, test.cars, policies)
    give_same_cameras(sim, cars)
    sim.share_sensor_errors(cars)
    seen = sim.get_observations()[:1]
    files = [run.out / policy.name / "model.pt" for policy in run.policies]
    networks = [saved_driver(file, spec, seen, run.motion_sensor) for file in files]
    first = cars[0].tolist()
    same = {  # read before the drive, because a car that starts again is another one
        "direction": sim.dir_sign[first].int().tolist(),
        "turning_radius_m": turning_radii(sim, first),
    }
    laps = lap_facts(first_laps(sim, PictureDriver(networks, cars)), cars)
    print(f"tested {name} on {', '.join(tracks)}", flush=True)
    return [facts | same for facts in laps]


def give_same_cameras(sim: VectorDeepRacerEnv, cars: torch.Tensor) -> None:
    """Gives every policy's copy of a car the camera height and tilt of the first copy.

    The lens needs no copy: like the car, it follows from the car's number on its track.

    Args:
        sim: The simulator, with the cars at their starts.
        cars: ``(policies, cars)`` numbers from ``give_same_cars``.
    """
    mounts = sim.renderer.cam._attached_offset_T  # (cars, 4, 4), drawn when the simulator starts
    mounts[cars] = mounts[cars[0]]
    sim._observe_camera(torch.arange(sim.num_envs, device=sim.device))  # new first pictures


def describe_test(run: CameraDriverRun, test: DrivingTest, tracks: tuple[str, ...]) -> ExperimentSpec:
    """Describes a test with room for every policy's copy of the cars.

    Args:
        run: The run's settings.
        test: Which cars drive.
        tracks: Where they drive.
    """
    _, unseen = describe(run.state_run, test.plant or run.plant)
    cars = test.cars * len(tracks) * len(run.policies)
    seed = unseen.seed if test.seed is None else test.seed
    return with_pictures(
        replace(unseen, seed=seed, env=replace(unseen.env, tracks=tracks, num_envs=cars)),
        run.cnn_activation,
        run.vary_camera,
        run.camera,
    )


def join_groups(parts: Sequence[dict]) -> dict:
    """Joins one policy's laps from several groups of tracks.

    Args:
        parts: The facts of each group.
    """
    joined = {name: [] for name in parts[0]}
    for part in parts:
        shifted = [len(joined["tracks"]) + track for track in part["track_index"]]
        for name, values in (part | {"track_index": shifted}).items():
            joined[name].extend(values)
    return joined
