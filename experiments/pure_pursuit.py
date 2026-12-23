"""Pure pursuit: a driver without learning, on the same road inputs as the policies.

It steers along the circle that passes through one waypoint ahead, at full allowed speed.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from dataclasses import replace
from functools import partial
from json import dumps
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from deepracer_genesis.measurements import real_steer_curve
from experiments.camera_motion_features import register
from experiments.campaign.cell import make_policy_env
from experiments.campaign.cell import specs
from experiments.campaign.jobs import S2D
from experiments.campaign.jobs import Job
from experiments.mindr_train import FRESH_SEED
from experiments.mindr_train import PLANTS
from experiments.sight_speed_pilot import first_laps
from experiments.waypoint_policy_features import POINTS

if TYPE_CHECKING:
    from tensordict import TensorDict

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from experiments.learned_correction import Driver

WHEELBASE_M = 0.1634
FULL_SPEED = 1.0  # speed action; the simulator limits it to the speed cap
POINT_SCALE_M = 3.0  # the observations hold waypoint metres / 3
ROAD_COLUMNS = 3 * POINTS  # the observations end with x, y and a mask for each waypoint
CARS_PER_TRACK = {"held-out": 64, "train": 16}
Case = tuple[str, str, float]  # input set, random car properties, speed cap in m/s


@dataclass(frozen=True)
class PurePursuit:
    """Steers towards one waypoint.

    Attributes:
        waypoint: Which waypoint to aim at: 0 is 0.5 m ahead, 3 is 2.0 m ahead.
        gain: Factor on the steering angle; 1 is plain pure pursuit.
    """

    waypoint: int
    gain: float = 1.0

    def __call__(self, observations: TensorDict) -> torch.Tensor:
        state = observations["state"]
        first_x = state.shape[1] - ROAD_COLUMNS
        x = state[:, first_x + self.waypoint] * POINT_SCALE_M
        y = state[:, first_x + POINTS + self.waypoint] * POINT_SCALE_M
        return pursuit_command(x, y, self.gain)

    def fresh(self) -> PurePursuit:
        """Returns a driver for new cars; this one keeps nothing about them, so itself."""
        return self

    def restart(self, cars: torch.Tensor) -> None:
        """Does nothing: this driver keeps nothing about the cars."""


def pursuit_command(x: torch.Tensor, y: torch.Tensor, gain: float) -> torch.Tensor:
    """Steers along the circle through one point, at full allowed speed.

    Args:
        x: Metres from the car to the point, forward.
        y: Metres from the car to the point, to the left.
        gain: Factor on the steering angle; 1 is plain pure pursuit.

    Returns:
        ``(cars, 2)`` steering and speed commands.
    """
    angle = gain * torch.atan(2 * WHEELBASE_M * y / (x**2 + y**2))
    steer = steering_command(angle.rad2deg())
    return torch.stack((steer, torch.full_like(steer, FULL_SPEED)), dim=1)


def steering_command(angle_deg: torch.Tensor) -> torch.Tensor:
    """Finds the command that gives a steering angle on our car as measured.

    Args:
        angle_deg: Wanted steering angle in degrees, positive is left.

    Returns:
        Steering commands between -1 (right) and 1 (left).
    """
    commands, angles = zip(*real_steer_curve(), strict=True)
    found = np.interp(angle_deg.cpu().numpy(), angles, commands)
    return torch.as_tensor(found, dtype=angle_deg.dtype, device=angle_deg.device)


def build_test(arm: str, plant: str, speed: float, group: str) -> VectorDeepRacerEnv:
    """Builds the same test cars and starts that the policies got.

    Args:
        arm: Input set, "F-cam" (exact) or "F-cam-noisy" (camera-sized errors).
        plant: Key of ``PLANTS``: which car properties are random.
        speed: Speed cap in m/s.
        group: "held-out" for the unseen tracks or "train" for the training tracks.

    Returns:
        The simulator, standing at the starts.
    """
    job = Job(arm, speed, "A4", 0, Path("logs/pure_pursuit"), protocol=S2D)
    training, test = specs(job, "full")
    tracks = (training if group == "train" else test).env.tracks
    env = replace(test.env, backend="cpu", wheel_speeds="rolling", tracks=tracks,
                  num_envs=CARS_PER_TRACK[group] * len(tracks))
    car = replace(test.action_dr, **PLANTS[plant])
    return make_policy_env(
        replace(test, env=env, action_dr=car, seed=FRESH_SEED), job, per_track_limit=True
    )


@torch.inference_mode()
def score(sim: VectorDeepRacerEnv, drivers: Sequence[Driver]) -> list[float]:
    """Drives one first lap per car with every driver, always from the same starts.

    Args:
        sim: The simulator from ``build_test``.
        drivers: What to compare.

    Returns:
        The share of clean laps of each driver.
    """
    shares = []
    everyone = torch.arange(sim.num_envs, device=sim.device)
    for driver in drivers:
        sim.reset_scenarios()
        sim.reset_idx(everyone)
        sim._post_physics(everyone)
        shares.append(float(np.mean(np.array(first_laps(sim, driver)["terminal"]) == 0)))
    return shares


def run_case(case: Case, drivers: Sequence[Driver], out: Path) -> str:
    """Picks the best driver on the training tracks and scores it on the unseen ones.

    Args:
        case: Input set, random car properties and speed cap.
        drivers: The settings to try.
        out: Folder for the scores of every setting.

    Returns:
        One line with the result.
    """
    register()
    tuning = score(build_test(*case, "train"), drivers)
    best = drivers[tuning.index(max(tuning))]
    (unseen,) = score(build_test(*case, "held-out"), [best])
    row = {"case": case, "best": repr(best), "training": max(tuning), "unseen": unseen,
           "tuning": dict(zip(map(repr, drivers), tuning, strict=True))}
    (out / f"{'_'.join(map(str, case))}.json").write_text(dumps(row, indent=1))
    return f"{case} best {best} training {max(tuning):.3f} unseen {unseen:.3f}"


def tune_and_test(
    cases: Sequence[Case], drivers: Sequence[Driver], out: Path, parallel: int
) -> None:
    """Runs every case in its own process and prints one line for each.

    Args:
        cases: What to tune for.
        drivers: The settings to try in every case.
        out: Folder for the results.
        parallel: How many cases run at the same time.
    """
    out.mkdir(parents=True, exist_ok=True)
    work = partial(run_case, drivers=drivers, out=out)
    with ProcessPoolExecutor(parallel, get_context("spawn"), max_tasks_per_child=1) as pool:
        for line in pool.map(work, cases):
            print(line, flush=True)
    print("ALL END", flush=True)
