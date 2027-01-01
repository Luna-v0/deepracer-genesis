"""The simulated gyroscope and accelerometer of a driving car, one reading per decision.

Error sizes: the chip's come from its data sheet, all others are assumed; none is measured yet.
The formulas are those of ``speed_sensors``, which makes the readings of whole recorded drives.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from experiments.speed_drives import tilt
from experiments.speed_sensors import GRAVITY
from experiments.speed_sensors import MOVING
from experiments.speed_sensors import SETTLED
from experiments.speed_sensors import CarErrors
from experiments.speed_sensors import ChipErrors
from experiments.speed_sensors import FloorErrors

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

READING_SIZE = 3  # acceleration forward and to the left in m/s2, turn rate to the left in rad/s
STANDING = 14  # decisions (1 s) that the car stands before a drive, to measure its offsets


@dataclass(frozen=True)
class MotionErrors:
    """All error sizes of the motion sensor; sizes measured on the real car go in here.

    Attributes:
        chip: Errors of the chip itself, from its data sheet.
        car: How the chip sits in the car, and how the car shakes and leans; assumed.
        floor: How far the floor is from level; assumed.
    """

    chip: ChipErrors = ChipErrors()
    car: CarErrors = CarErrors()
    floor: FloorErrors = FloorErrors()


class MotionSensor:
    """Turns the true movement of every car into what its sensor says.

    A reading is the mean since the previous decision, minus what the sensor said while the car
    stood still before the drive.

    Attributes:
        errors: Sizes of the errors.
        step_s: Seconds between two decisions.
        random: Source of all errors; only this class uses it, so the cars stay the same.
        same_as: ``(cars,)`` for each car the number of the car whose random numbers it gets.
        before: Movement of all cars at the previous decision.
        decisions: ``(cars,)`` readings since the start of the drive.
        rest_tilt: ``(cars, 2)`` tilt after the simulator dropped the car on the floor.
        waves: ``(cars, 2)`` local slope of the floor under each car; 1 is its usual size.
        drive: Errors that stay the same for a whole drive.
        standing: ``(cars, 3)`` what the sensor said before the drive.
    """

    def __init__(
        self, cars: int, step_s: float, device: torch.device, errors: MotionErrors
    ) -> None:
        self.errors = errors
        self.step_s = step_s
        self.random = torch.Generator(device=device).manual_seed(0)
        self.same_as = torch.arange(cars, device=device)
        self.before = standing_still(cars, device)
        self.decisions = torch.zeros(cars, dtype=torch.long, device=device)
        self.rest_tilt = torch.zeros(cars, 2, device=device)
        self.waves = self.normal(2)
        self.drive = self.drive_errors()
        self.standing = self.stand(self.before["heading"])

    def reseed(self, seed: int) -> None:
        """Starts the random numbers again; every car gets its own.

        Args:
            seed: Seed of the errors of all drives that follow.
        """
        self.random.manual_seed(seed)
        self.same_as = torch.arange(len(self.same_as), device=self.same_as.device)

    def share(self, cars: torch.Tensor) -> None:
        """Gives copies of a car equal random numbers from now on, until ``reseed``.

        Args:
            cars: ``(copies, cars)`` car numbers.
        """
        first = cars[0].expand_as(cars).flatten()
        self.same_as = self.same_as.index_copy(0, cars.flatten(), first)

    def restart(self, cars: torch.Tensor, now: TensorDict) -> None:
        """Gives new errors to cars that start a drive.

        Args:
            cars: Numbers of these cars.
            now: Movement of all cars, from ``movement``.
        """
        starts = torch.zeros_like(self.decisions, dtype=torch.bool).index_fill(0, cars, True)
        self.before = torch.where(starts, now, self.before)
        self.decisions = torch.where(starts, 0, self.decisions)
        self.drive = torch.where(starts, self.drive_errors(), self.drive)
        self.waves = torch.where(starts[:, None], self.normal(2), self.waves)
        self.standing = torch.where(starts[:, None], self.stand(now["heading"]), self.standing)

    def read(self, now: TensorDict) -> torch.Tensor:
        """Makes the readings of all cars since the previous decision.

        Args:
            now: Movement of all cars, from ``movement``.

        Returns:
            ``(cars, 3)`` accelerations forward and to the left in m/s2, turn rate in rad/s.
        """
        self.decisions = self.decisions + 1
        speed = now["speed"][:, :1].abs()
        kept = torch.exp(-speed * self.step_s / self.errors.floor.wave_length)
        self.waves = kept * self.waves + (1 - kept**2).sqrt() * self.normal(2)
        shaking = self.drive["shaking"] * (speed > MOVING)
        reading = torch.cat((self.acceleration(now, shaking), self.turning(now, shaking)), dim=1)
        self.before = now
        return reading - self.standing

    def normal(self, axes: int) -> torch.Tensor:
        """Draws ``(cars, axes)`` normal numbers of size 1.

        Args:
            axes: Numbers per car.
        """
        cars, device = len(self.same_as), self.same_as.device
        return torch.randn(cars, axes, device=device, generator=self.random)[self.same_as]

    def evenly(self) -> torch.Tensor:
        """Draws ``(cars, 1)`` numbers between 0 and 1."""
        cars, device = len(self.same_as), self.same_as.device
        return torch.rand(cars, 1, device=device, generator=self.random)[self.same_as]

    def drive_errors(self) -> TensorDict:
        """Draws errors for a whole drive of every car."""
        chip, car, floor = self.errors.chip, self.errors.car, self.errors.floor
        return TensorDict(
            {
                "slope": floor.slope * self.normal(2),  # along two directions of the world
                "mounting": car.mounting_angle * self.normal(2),
                "place": car.place * self.normal(2),
                "lean": 2 * car.lean * self.evenly(),
                "shaking": car.shake_range ** (2 * self.evenly() - 1),
                "scale": chip.acceleration_scale * self.normal(2),
                "offset": chip.acceleration_offset * self.normal(2),
                "turn_scale": chip.turn_scale * self.normal(1),
                "turn_offset": chip.turn_offset * self.normal(1),
            },
            batch_size=len(self.same_as),
        )

    def stand(self, heading: torch.Tensor) -> torch.Tensor:
        """Finds the mean reading of ``STANDING`` decisions without movement or shaking.

        Args:
            heading: ``(cars,)`` direction of the cars in radians.

        Returns:
            ``(cars, 3)`` accelerations and turn rate.
        """
        chip, drive = self.errors.chip, self.drive
        felt = GRAVITY * (self.floor_slope(heading) + drive["mounting"]).sin()
        noise = self.normal(READING_SIZE) / sqrt(STANDING)
        read = felt * (1 + drive["scale"]) + drive["offset"]
        accelerations = read + chip.acceleration_noise * noise[:, :2]
        turning = drive["turn_offset"] + chip.turn_noise * noise[:, 2:]
        return torch.cat((accelerations, turning), dim=1)

    def acceleration(self, now: TensorDict, shaking: torch.Tensor) -> torch.Tensor:
        """Reads the accelerometer; a raised nose reads as speeding up.

        Args:
            now: Movement of all cars.
            shaking: ``(cars, 1)`` how strongly each car shakes; 1 is usual.

        Returns:
            ``(cars, 2)`` m/s2 forward and to the left.
        """
        chip, drive = self.errors.chip, self.drive
        true = self.at_the_chip(now)
        slope = self.floor_slope(now["heading"]) + self.body_tilt(now["tilt"])
        angle = slope + drive["lean"] * true + drive["mounting"]
        felt = true * angle.cos() + GRAVITY * angle.sin()
        felt = felt + self.errors.car.shake * shaking * self.normal(2)
        read = felt * (1 + drive["scale"]) + drive["offset"]
        read = read + chip.acceleration_noise * self.normal(2)
        return read.clamp(-chip.reach, chip.reach)

    def turning(self, now: TensorDict, shaking: torch.Tensor) -> torch.Tensor:
        """Reads the gyroscope, ``(cars, 1)`` rad/s to the left.

        Args:
            now: Movement of all cars.
            shaking: ``(cars, 1)`` how strongly each car shakes; 1 is usual.
        """
        true = (self.before["turning"] + now["turning"]) / 2
        chip_noise = torch.full_like(shaking, self.errors.chip.turn_noise)
        noise = torch.hypot(chip_noise, self.errors.car.shake_turn * shaking) * self.normal(1)
        return true * (1 + self.drive["turn_scale"]) + self.drive["turn_offset"] + noise

    def at_the_chip(self, now: TensorDict) -> torch.Tensor:
        """Finds the true mean acceleration where the chip sits, ``(cars, 2)`` m/s2.

        Args:
            now: Movement of all cars.
        """
        turning = (self.before["turning"] + now["turning"]) / 2
        spin_up = (now["turning"] - self.before["turning"]) / self.step_s
        ahead, left = self.drive["place"].split(1, dim=1)
        middle = mean_acceleration(self.before, now, self.step_s)
        return middle - turning**2 * self.drive["place"] + spin_up * torch.cat((-left, ahead), 1)

    def floor_slope(self, heading: torch.Tensor) -> torch.Tensor:
        """Finds how far the floor lifts each car's nose and left side, in radians.

        Args:
            heading: ``(cars,)`` direction of the cars in radians.
        """
        cos, sin = heading.cos(), heading.sin()
        east, north = self.drive["slope"].unbind(1)
        whole = torch.stack((cos * east + sin * north, cos * north - sin * east), dim=1)
        return whole + self.errors.floor.waves * self.waves

    def body_tilt(self, now: torch.Tensor) -> torch.Tensor:
        """Finds how much more each car tilts than at rest, in radians.

        Args:
            now: ``(cars, 2)`` nose up and left side up.
        """
        # The simulator drops a car on the floor; that tilt is no part of a real drive.
        landing = (self.decisions <= SETTLED + 1)[:, None]
        self.rest_tilt = torch.where(landing, now, self.rest_tilt)
        return torch.where(landing, 0.0, (self.before["tilt"] + now) / 2 - self.rest_tilt)


def mean_acceleration(before: TensorDict, now: TensorDict, step_s: float) -> torch.Tensor:
    """Finds each car's mean acceleration between two decisions, as the car sees it.

    Args:
        before: Movement at the previous decision.
        now: Movement at this decision.
        step_s: Seconds between them.

    Returns:
        ``(cars, 2)`` m/s2 forward and to the left.
    """
    turned = now["heading"] - before["heading"]
    half_turn = torch.atan2(turned.sin(), turned.cos()) / 2
    cos, sin = half_turn.cos(), half_turn.sin()
    gain_forward, gain_left = (now["speed"] - before["speed"]).unbind(1)
    sum_forward, sum_left = (now["speed"] + before["speed"]).unbind(1)
    forward = cos * gain_forward - sin * sum_left
    left = cos * gain_left + sin * sum_forward
    return torch.stack((forward, left), dim=1) / step_s


def movement(sim: VectorDeepRacerEnv) -> TensorDict:
    """Reads the true movement of every car at this moment.

    Args:
        sim: The simulator.

    Returns:
        Per car the speed forward and to the left, heading, turn rate, and tilt.
    """
    return TensorDict(
        {
            "speed": torch.stack((sim.v_forward, sim.v_lateral), dim=1),
            "heading": sim.yaw.clone(),
            "turning": sim.yaw_rate[:, None].clone(),
            "tilt": torch.stack(tilt(sim.base_quat), dim=1),
        },
        batch_size=sim.num_envs,
    )


def standing_still(cars: int, device: torch.device) -> TensorDict:
    """Describes cars that stand on a level floor, in the form of ``movement``.

    Args:
        cars: How many.
        device: Where the numbers live.
    """
    return TensorDict(
        {
            "speed": torch.zeros(cars, 2, device=device),
            "heading": torch.zeros(cars, device=device),
            "turning": torch.zeros(cars, 1, device=device),
            "tilt": torch.zeros(cars, 2, device=device),
        },
        batch_size=cars,
    )
