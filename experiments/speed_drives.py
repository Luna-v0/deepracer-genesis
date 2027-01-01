"""Records simulated drives with changing speeds, to judge speed estimates by."""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from experiments.campaign.cell import NOMINAL_MPS_PER_THROTTLE
from experiments.delay_aware_pursuit import DECISION_S
from experiments.sight_speed_pilot import first_laps

if TYPE_CHECKING:
    from tensordict import TensorDict

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from experiments.learned_correction import Driver

NO_LIMIT_MPS = 4.0  # above any speed here: only a car's own throttle strength limits it


@dataclass(frozen=True)
class SpeedPlan:
    """How the wanted speed changes during a drive.

    Attributes:
        nominal: Speed in m/s that our car would reach with the usual throttle.
        factors: Least and greatest wanted speed, as a share of ``nominal``.
        seconds: Least and greatest time in seconds that a wanted speed stays.
        coast_share: Share of the periods in which the throttle is released.
        coast_s: Seconds that the throttle stays released.
        steady_every: Every how many cars one keeps ``nominal`` all the time.
        weakening: Least and greatest share of the throttle strength that a car loses
            per second, as with an emptying battery.
        least_strength: Share of the strength at which the loss ends.
    """

    nominal: float
    factors: tuple[float, float] = (0.85, 1.3)
    seconds: tuple[float, float] = (1.0, 3.0)
    coast_share: float = 0.15
    coast_s: float = 0.4
    steady_every: int = 3
    weakening: tuple[float, float] = (0.0, 0.0)
    least_strength: float = 0.75


@dataclass(frozen=True)
class Drives:
    """True movement of many cars, one row per car and one column per decision.

    Attributes:
        forward: Forward speed in m/s at the decision.
        sideways: Speed to the left in m/s.
        heading: Direction of the car in radians.
        turning: Turn rate in rad/s, positive to the left.
        pitch: Nose up in radians.
        roll: Left side up in radians.
        throttle: Throttle that was sent one decision before, 0 to 1.
        steering: Steering command that was sent one decision before, -1 to 1.
        driving: True until the first lap ends.
        track: ``(cars,)`` number of each car's track.
    """

    forward: np.ndarray
    sideways: np.ndarray
    heading: np.ndarray
    turning: np.ndarray
    pitch: np.ndarray
    roll: np.ndarray
    throttle: np.ndarray
    steering: np.ndarray
    driving: np.ndarray
    track: np.ndarray


def throttle_of(speed_command: torch.Tensor) -> torch.Tensor:
    """Applies the throttle law of the car's software: -1 to 1 becomes 0 to 1."""
    x = (speed_command + 1) / 2
    return -1.2 * x**2 + 2.2 * x


def speed_command(speed: torch.Tensor) -> torch.Tensor:
    """Finds the speed command that makes our car drive a speed.

    Args:
        speed: Wanted speeds in m/s, up to ``NOMINAL_MPS_PER_THROTTLE``.
    """
    throttle = (speed / NOMINAL_MPS_PER_THROTTLE).clamp(0, 1)
    x = (2.2 - torch.sqrt(2.2**2 - 4 * 1.2 * throttle)) / (2 * 1.2)
    return 2 * x - 1


def wanted_speeds(plan: SpeedPlan, cars: int, decisions: int, seed: int) -> np.ndarray:
    """Draws the wanted speed of every car at every decision.

    Args:
        plan: How the speeds change.
        cars: Number of cars.
        decisions: Length of the longest drive.
        seed: Seed of the draw.

    Returns:
        ``(cars, decisions)`` speeds in m/s.
    """
    generator = np.random.default_rng(seed)
    wanted = np.full((cars, decisions), plan.nominal, dtype=np.float32)
    for car in range(cars):
        if car % plan.steady_every == 0:
            continue
        start = 0
        while start < decisions:
            coasts = start > 0 and generator.random() < plan.coast_share
            seconds = plan.coast_s if coasts else generator.uniform(*plan.seconds)
            speed = 0.0 if coasts else plan.nominal * generator.uniform(*plan.factors)
            end = start + max(1, round(seconds / DECISION_S))
            wanted[car, start:end] = speed
            start = end
    return wanted


def strength_left(plan: SpeedPlan, cars: int, decisions: int, seed: int) -> np.ndarray:
    """Draws how the throttle of every car gets weaker during a drive.

    Args:
        plan: How fast the strength is lost and where the loss ends.
        cars: Number of cars.
        decisions: Length of the longest drive.
        seed: Seed of the draw.

    Returns:
        ``(cars, decisions)`` shares of the strength at the start.
    """
    generator = np.random.default_rng((seed, 1))
    loss = generator.uniform(*plan.weakening, size=(cars, 1))
    left = 1 - loss * DECISION_S * np.arange(decisions)
    return np.maximum(left, plan.least_strength).astype(np.float32)


@dataclass
class PlannedSpeed:
    """Lets a driver steer while the throttle follows a plan.

    Attributes:
        driver: Chooses the steering.
        commands: ``(cars, decisions)`` speed commands from the plan.
        decision: Number of the next decision.
    """

    driver: Driver
    commands: torch.Tensor
    decision: int = 0

    def __call__(self, observations: TensorDict) -> torch.Tensor:
        chosen = self.driver(observations).clone()
        chosen[:, 1] = self.commands[:, min(self.decision, self.commands.shape[1] - 1)]
        self.decision += 1
        return chosen


def tilt(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Finds how a car leans.

    Args:
        quat: ``(cars, 4)`` orientation, w first.

    Returns:
        Radians nose up, and radians left side up.
    """
    w, x, y, z = quat.unbind(1)
    # Height of the car's own forward and left directions above the ground plane.
    pitch, roll = 2 * (x * z - w * y), 2 * (y * z + w * x)
    return torch.asin(pitch.clamp(-1, 1)), torch.asin(roll.clamp(-1, 1))


class DriveRecorder:
    """Keeps the true movement of every step of ``first_laps``."""

    def __init__(self) -> None:
        self.steps: list[torch.Tensor] = []

    def __call__(
        self, station: torch.Tensor, active: torch.Tensor, info: dict[str, torch.Tensor]
    ) -> None:
        sent = info["chosen_actions"]
        self.steps.append(
            torch.stack(
                (
                    info["v_forward"],
                    info["v_lateral"],
                    info["yaw"],
                    info["yaw_rate"],
                    *tilt(info["base_quat"]),
                    throttle_of(sent[:, 1]),
                    sent[:, 0],
                    (active & ~info["nonfinite"]).float(),
                ),
                dim=1,
            )
        )

    def drives(self, track: np.ndarray) -> Drives:
        """Joins the steps; each holds a command and the movement one decision later.

        Args:
            track: ``(cars,)`` number of each car's track.
        """
        table = torch.stack(self.steps, dim=1).cpu().numpy().astype(np.float32)
        columns = [table[..., i] for i in range(8)]
        return Drives(*columns, driving=table[..., 8] > 0, track=track)


def record_drives(
    sim: VectorDeepRacerEnv, driver: Driver, plan: SpeedPlan, seed: int
) -> Drives:
    """Drives one first lap per car and keeps the true movement.

    A weaker throttle is a smaller command; the drives keep the one that was wanted.

    Args:
        sim: The simulator from ``build_test``.
        driver: Chooses the steering.
        plan: How the wanted speeds change.
        seed: Seed of the plan.
    """
    sim.cfg["action"]["max_speed"] = NO_LIMIT_MPS
    decisions = int(torch.as_tensor(sim.max_episode_length).max())
    wanted = wanted_speeds(plan, sim.num_envs, decisions, seed)
    wanted = np.minimum(wanted, NOMINAL_MPS_PER_THROTTLE)  # full throttle
    left = strength_left(plan, sim.num_envs, decisions, seed)
    commands = speed_command(torch.as_tensor(wanted * left))
    recorder = DriveRecorder()
    first_laps(sim, PlannedSpeed(driver, commands), on_step=recorder)
    drives = recorder.drives(sim.track.variant_idx.cpu().numpy())
    return replace(drives, throttle=drives.throttle / left[:, : len(recorder.steps)])


def save_drives(path: Path, drives: Drives) -> None:
    """Writes the drives to one ``.npz`` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **asdict(drives))


def load_drives(path: Path) -> Drives:
    """Reads what ``save_drives`` wrote."""
    with np.load(path) as saved:
        return Drives(**saved)
