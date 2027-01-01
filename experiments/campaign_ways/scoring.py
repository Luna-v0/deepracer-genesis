"""Drives trained drivers on the scoring tracks, one lap per car, and writes the records.

A car that stood still, left the road, fell over or ran out of time did not finish (P39).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from json import dumps
from json import loads
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING

import torch

from deepracer_genesis.experiment import EvalRecord
from deepracer_genesis.experiment import capture_provenance
from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg
from deepracer_genesis.perception.model import load_checkpoint
from deepracer_genesis.seeding import seed_everything
from experiments.camera_driver_tests import MOST_CARS
from experiments.camera_driver_tests import PictureDriver
from experiments.camera_driver_tests import give_same_cameras
from experiments.camera_driver_tests import lap_facts
from experiments.camera_drivers import camera_sim
from experiments.camera_drivers import saved_driver
from experiments.campaign_ways.chain import as_text
from experiments.campaign_ways.chain import description
from experiments.campaign_ways.new_process import in_new_process
from experiments.campaign_ways.pictures import CHECKS_FILE
from experiments.campaign_ways.pictures import DRIVER_FILE
from experiments.mindr_train import CLEAN
from experiments.shared_tests import give_same_cars
from experiments.sight_speed_pilot import first_laps
from experiments.speed_step.readers import saved_policy
from experiments.three_ways.drivers import POLICY_INPUTS
from experiments.three_ways.drivers import TwoPartDriver
from experiments.three_ways.inputs import prepare

if TYPE_CHECKING:
    from deepracer_genesis.campaign.plan import Cell
    from tensordict import TensorDict
    from torch.nn import Module

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from deepracer_genesis.experiment import ExperimentSpec

CARS_PER_TRACK = 16
# Starts of the scoring drives: the same for every try and every way, and other ones than in
# the checks of the trainings, so that no network was chosen on them.
SCORE_SEED = 20261230
DRIVES_FILE = "drives.json"


@dataclass(frozen=True)
class Driver:
    """A trained driver.

    Attributes:
        cell: Its training; ``driver.pt`` in the cell's folder is the network that is scored.
        reader: The network that reads the road for it, or None if it sees the pictures.
    """

    cell: Cell
    reader: Path | None = None

    def load(self, file: Path, seen: TensorDict) -> Module:
        """Load the driver as one network from pictures to commands.

        Args:
            file: Its own network, for example the one after the third check.
            seen: What some cars see, for the sizes of the inputs and the device.

        Returns:
            The network, ready to drive without noise.
        """
        spec = description(self.cell.pipeline, self.cell.train_tracks)
        if self.reader is None:
            return saved_driver(file, spec, seen)
        layers = spec_to_train_cfg(spec)["actor"]
        layers = {name: value for name, value in layers.items() if name != "class_name"}
        policy = saved_policy(file, POLICY_INPUTS, layers, seen.device)
        reader = load_checkpoint(self.reader, str(seen.device)).to(seen.device).eval()
        return TwoPartDriver(reader, policy).eval()


def score(
    drivers: Sequence[Driver], tracks: tuple[str, ...] | None = None, name: str = DRIVES_FILE
) -> None:
    """Drive some tracks and write the laps into the folder of every cell.

    Args:
        drivers: Trained drivers with the same world.
        tracks: Where they drive, or None for the scoring tracks, which must be the same.
        name: Name of the ``.json`` files to write.
    """
    laps: list[dict[str, dict]] = [{} for _ in drivers]
    for number, some in enumerate(track_groups(drivers, tracks)):
        file = drivers[0].cell.root / f"part_{number}_{name}"
        in_new_process(drive_tracks, tuple(drivers), some, file)
        for own, found in zip(laps, loads(file.read_text()), strict=True):
            own.update(found)
    for driver, own in zip(drivers, laps, strict=True):
        (driver.cell.root / name).write_text(dumps(own))


def track_groups(
    drivers: Sequence[Driver], tracks: tuple[str, ...] | None = None
) -> list[tuple[str, ...]]:
    """Cut the tracks into groups whose cars fit into one simulator.

    Args:
        drivers: Who drives.
        tracks: See ``score``.

    Returns:
        The groups, in the order of the tracks.

    Raises:
        ValueError: If the drivers have other scoring tracks.
    """
    if tracks is None:
        tracks = drivers[0].cell.score_tracks
        if any(driver.cell.score_tracks != tracks for driver in drivers):
            raise ValueError("Drivers that are scored together need the same tracks")
    size = max(1, MOST_CARS // (CARS_PER_TRACK * len(drivers)))
    return [tuple(tracks[first : first + size]) for first in range(0, len(tracks), size)]


@torch.inference_mode()
def drive_tracks(drivers: Sequence[Driver], tracks: tuple[str, ...], file: Path) -> None:
    """Drive one lap per car in this program; all drivers get the same cars and starts.

    Args:
        drivers: Who drives.
        tracks: Where they drive.
        file: The ``.json`` file to write: for every driver its laps on every track.
    """
    prepare()
    spec = scoring_description(drivers, tracks)
    seed_everything(spec.seed)
    sim = camera_sim(spec)
    cars = give_same_cars(sim, CARS_PER_TRACK, len(drivers))
    give_same_cameras(sim, cars)
    seen = sim.get_observations()[:1]
    networks = [driver.load(driver.cell.root / DRIVER_FILE, seen) for driver in drivers]
    laps = lap_facts(first_laps(sim, PictureDriver(networks, cars)), cars)
    file.write_text(dumps([by_track(own, sim) for own in laps]))


def scoring_description(drivers: Sequence[Driver], tracks: tuple[str, ...]) -> ExperimentSpec:
    """Describe the simulator of the scoring: the world of the training on other tracks.

    Args:
        drivers: Who drives.
        tracks: Where they drive.

    Returns:
        The description, with room for every driver's copy of the cars. The time for a lap is
        the campaign's: 1.25 x length / 1.2 m/s, and at least 30 s.
    """
    return one_lap(description(drivers[0].cell.pipeline, tracks), len(drivers))


def one_lap(spec: ExperimentSpec, drivers: int) -> ExperimentSpec:
    """Change a training's simulator into one for a test with one lap per car.

    Args:
        spec: The training on the tracks of the test.
        drivers: How many drive.

    Returns:
        The description, see ``scoring_description``.
    """
    env = replace(
        spec.env,
        num_envs=CARS_PER_TRACK * len(spec.env.tracks) * drivers,
        laps_target=1,
        episode_length_s=None,
        max_laps=None,
        v_floor=None,
    )
    return replace(spec, env=env, seed=SCORE_SEED)


def by_track(laps: dict, sim: VectorDeepRacerEnv) -> dict[str, dict[str, list]]:
    """Sort one driver's laps by track.

    Args:
        laps: Its facts from ``lap_facts``.
        sim: The simulator, for the time of a decision.

    Returns:
        Track name -> how every lap ended, its share that was driven, its time in seconds and
        its mean speed in m/s.
    """
    sorted_laps: dict[str, dict[str, list]] = {
        track: {"end": [], "driven": [], "seconds": [], "speed": []} for track in laps["tracks"]
    }
    columns = ("track_index", "terminal", "lap_fraction", "active_steps", "forward_speed_sum")
    for track, end, driven, steps, speeds in zip(*(laps[name] for name in columns), strict=True):
        own = sorted_laps[laps["tracks"][track]]
        own["end"].append(end)
        own["driven"].append(driven)
        own["seconds"].append(steps * sim.dt)
        own["speed"].append(speeds / steps)
    return sorted_laps


def record(cell: Cell) -> EvalRecord:
    """Collect everything that the campaign keeps about a scored cell.

    Args:
        cell: The training; ``score`` has run.

    Returns:
        The record, with the values of every scoring track under the campaign's names.
    """
    checks = loads((cell.root / CHECKS_FILE).read_text())
    holdout = holdout_of(cell.root / DRIVES_FILE)
    return EvalRecord(
        seed=cell.seed,
        variant=cell.method_name,
        kind="campaign_ways",
        holdout=holdout,
        metrics={
            "clean_rate": fmean(own["clean_completion_rate"] for own in holdout.values()),
            "best_check_on_training_tracks": max(checks["clean"][: checks["last"]]),
        },
        train={"total_env_steps": checks["steps"], "checks": checks},
        provenance=capture_provenance(__file__),
        extra={"chain": as_text(cell.pipeline), "train_tracks": list(cell.train_tracks)},
    )


def holdout_of(file: Path) -> dict[str, dict[str, float | str]]:
    """Read the values of every track from the laps of one driver.

    Args:
        file: Its ``drives.json``.

    Returns:
        Track -> what the campaign's score needs.
    """
    return {track: track_values(own) for track, own in loads(file.read_text()).items()}


def track_values(laps: dict[str, list]) -> dict[str, float | str]:
    """Calculate what the campaign's score needs from the laps on one track.

    Args:
        laps: One track of ``by_track``.

    Returns:
        Mean speed in m/s until the end of each car's drive, and the share of cars that finished
        their lap on the road and in time.
    """
    return {
        "mean_speed_mps": fmean(laps["speed"]),
        "clean_completion_rate": laps["end"].count(CLEAN) / len(laps["end"]),
        "episode_rule": "first_per_env",
    }
