"""Drives the teachers with exact values on their training tracks and on tracks new to them.

Run it after ``prepare.py``. It needs no pictures, so the processor is enough.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from json import dumps
from json import loads
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING

import torch

from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg
from deepracer_genesis.seeding import seed_everything
from experiments.camera_driver_tests import lap_facts
from experiments.campaign_ways.chain import description
from experiments.campaign_ways.new_process import in_new_process
from experiments.campaign_ways.prepared import find_folder
from experiments.campaign_ways.prepared import teacher_file
from experiments.campaign_ways.question_1 import CAMPAIGN
from experiments.campaign_ways.question_1 import PREPARED
from experiments.campaign_ways.question_1 import SEEDS
from experiments.campaign_ways.question_1 import TEACHER
from experiments.campaign_ways.road_policies import pilot_run
from experiments.campaign_ways.scoring import CARS_PER_TRACK
from experiments.campaign_ways.scoring import by_track
from experiments.campaign_ways.scoring import one_lap
from experiments.end_angle_cars import make_env
from experiments.mindr_train import CLEAN
from experiments.shared_tests import give_same_cars
from experiments.sight_speed_pilot import first_laps
from experiments.speed_step.readers import STATE
from experiments.speed_step.readers import saved_policy
from experiments.three_ways.inputs import prepare

if TYPE_CHECKING:
    from tensordict import TensorDict
    from torch.nn import Module

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from deepracer_genesis.experiment import ExperimentSpec

BACKEND = "cpu"  # or "gpu"
RESULT_FILE = "teachers/drives.json"
Laps = dict[str, dict[str, list]]  # track -> the lists of ``by_track``


def teachers_world(tracks: tuple[str, ...], teachers: int, backend: str) -> ExperimentSpec:
    """Describe the simulator: the teachers' world, one lap, the campaign's time for a lap.

    Args:
        tracks: Where they drive.
        teachers: How many drive.
        backend: "cpu" or "gpu".

    Returns:
        The description, with room for every teacher's copy of the cars.
    """
    spec = one_lap(description(TEACHER, tracks), teachers)
    return replace(spec, env=replace(spec.env, backend=backend))


def teachers_sim(spec: ExperimentSpec, folder: Path) -> VectorDeepRacerEnv:
    """Build the simulator of the teachers' drives, with the cars of the campaign.

    Args:
        spec: From ``teachers_world``.
        folder: Any folder; the pilot's run needs one, nothing is written there.

    Returns:
        The simulator.
    """
    seed_everything(spec.seed)
    return make_env(spec, pilot_run(spec, folder).job)


@torch.inference_mode()
def drive(files: Sequence[Path], tracks: tuple[str, ...], backend: str, result: Path) -> None:
    """Drive one lap per car in this program; all teachers get the same cars and starts.

    Args:
        files: The saved teachers.
        tracks: Where they drive.
        backend: "cpu" or "gpu".
        result: The ``.json`` file to write: for every teacher its laps on every track.
    """
    prepare()
    spec = teachers_world(tracks, len(files), backend)
    sim = teachers_sim(spec, result.parent)
    cars = give_same_cars(sim, CARS_PER_TRACK, len(files))
    layers = spec_to_train_cfg(spec)["actor"]
    layers = {name: value for name, value in layers.items() if name != "class_name"}
    inputs = sim.get_observations()[STATE].shape[1]
    teachers = [saved_policy(file, inputs, layers, sim.device) for file in files]

    def commands(seen: TensorDict) -> torch.Tensor:
        """Ask every teacher what its own cars do.

        Args:
            seen: The exact values of all cars.

        Returns:
            Steering and speed of all cars.
        """
        return own_commands(teachers, cars, seen)

    laps = lap_facts(first_laps(sim, commands), cars)
    result.write_text(dumps([by_track(own, sim) for own in laps]))


def own_commands(teachers: Sequence[Module], cars: torch.Tensor, seen: TensorDict) -> torch.Tensor:
    """Let every teacher drive its own cars.

    Args:
        teachers: The networks.
        cars: ``(teachers, cars)`` numbers of each teacher's cars.
        seen: The exact values of all cars.

    Returns:
        ``(cars, 2)`` steering and speed.
    """
    commands = torch.zeros((cars.numel(), 2), device=cars.device)
    for teacher, own in zip(teachers, cars, strict=True):
        commands[own] = teacher(seen[own])
    return commands


def clean_and_time(laps: Laps, tracks: Sequence[str]) -> tuple[float, float]:
    """Join the laps of one teacher on some tracks.

    Args:
        laps: Its laps.
        tracks: The tracks to join.

    Returns:
        Clean laps in percent, and the mean time of a clean lap in seconds.
    """
    ends = [
        (end, seconds)
        for track in tracks
        for end, seconds in zip(laps[track]["end"], laps[track]["seconds"], strict=True)
    ]
    clean = [seconds for end, seconds in ends if end == CLEAN]
    return 100 * len(clean) / len(ends), fmean(clean) if clean else float("nan")


def lines(name: str, laps: Laps, parts: dict[str, Sequence[str]]) -> list[str]:
    """Write one teacher's results.

    Args:
        name: Its name in the table.
        laps: Its laps.
        parts: Name of a group of tracks -> its tracks.

    Returns:
        One line per group of tracks, with the tracks that lost laps.
    """
    table = []
    for part, tracks in parts.items():
        clean, seconds = clean_and_time(laps, tracks)
        lost = {track: clean_and_time(laps, [track])[0] for track in tracks}
        weak = ", ".join(f"{track} {own:.0f}" for track, own in lost.items() if own < 100)
        table.append(
            f"{name} {part:8} ({len(tracks)}): clean {clean:5.1f} %, clean lap {seconds:5.2f} s; "
            f"below 100 %: {weak or 'none'}"
        )
    return table


def main() -> None:
    """Drive the teachers of every set of training tracks, and print a table."""
    plan, number = CAMPAIGN.plan, CAMPAIGN.rounds[0]
    print("Exact values, 2.0 m/s, reward S, the cars of question_1.py, one lap per car")
    for inner in plan.inner_fold_indices(number, CAMPAIGN.inner_folds):
        train_tracks, score_tracks = plan.search_split(number, inner)
        folder = find_folder(PREPARED, train_tracks)
        files = [teacher_file(folder, seed) for seed in SEEDS]
        result = folder / RESULT_FILE
        if not result.exists():
            in_new_process(drive, files, train_tracks + score_tracks, BACKEND, result)
        parts = {"training": train_tracks, "scoring": score_tracks}
        for seed, laps in zip(SEEDS, loads(result.read_text()), strict=True):
            print("\n".join(lines(f"{folder.name} teacher {seed}", laps, parts)), flush=True)


if __name__ == "__main__":
    main()
