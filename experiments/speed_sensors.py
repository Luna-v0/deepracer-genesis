"""Turns true movement into what the car's sensors would say, with named error sizes.

Units: metres, seconds, radians. A size is a standard deviation or says what it is.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from math import radians

import numpy as np

from experiments.delay_aware_pursuit import DECISION_S
from experiments.speed_drives import Drives

GRAVITY = 9.81  # m/s2
MILLI_G = GRAVITY / 1000
MOVING = 0.1  # m/s; slower cars do not shake
SETTLED = 6  # decisions until a car that the simulator drops has come to rest


@dataclass(frozen=True)
class ChipErrors:
    """Errors of the Bosch BMI160 itself, from its data sheet (BST-BMI160-DS000-07).

    Attributes:
        acceleration_offset: Constant error in m/s2 for a whole drive.
        acceleration_noise: New error in m/s2 at every reading.
        acceleration_scale: Relative error of the size of a reading.
        turn_offset: Constant error in rad/s for a whole drive.
        turn_noise: New error in rad/s at every reading.
        turn_scale: Relative error of the size of a reading.
        reach: Greatest acceleration in m/s2 that can be read; not a random size.
    """

    acceleration_offset: float = (
        40 * MILLI_G
    )  # "soldered, board level" (150 over life time)
    acceleration_noise: float = 1.8 * MILLI_G  # 80 Hz filter
    acceleration_scale: float = 0.02  # limits are +-4 %
    turn_offset: float = radians(3.0)
    turn_noise: float = radians(0.07)  # 74.6 Hz filter
    turn_scale: float = 0.015  # limits are +-3 %
    reach: float = 8 * GRAVITY


@dataclass(frozen=True)
class CarErrors:
    """How the chip sits in the car, and how the car moves it; all assumed.

    Attributes:
        mounting_angle: Unknown angle between chip and car, forward and sideways.
        place: Unknown distance in metres of the chip from the middle of the axles,
            forward and sideways.
        lean: Radians that the springs let the body lean per m/s2; a drive draws a value
            between 0 and twice this. The simulated car has no springs.
        shake: Error in m/s2 from wheels and floor that is left after averaging all
            readings between two decisions.
        shake_turn: The same for the turn rate, in rad/s.
        shake_range: A drive's shaking is up to this factor smaller or larger.
    """

    mounting_angle: float = radians(2.0)
    place: float = 0.03
    lean: float = radians(0.3)
    shake: float = 0.3
    shake_turn: float = radians(1.0)
    shake_range: float = 2.0


@dataclass(frozen=True)
class FloorErrors:
    """How far the floor is from level; all assumed.

    Attributes:
        slope: Slope in radians of the whole floor, along each of two directions.
        waves: Slope in radians of local waves.
        wave_length: Metres after which a wave has faded to a third; not a random size.
    """

    slope: float = radians(0.3)
    waves: float = radians(0.3)
    wave_length: float = 0.5


@dataclass(frozen=True)
class CameraErrors:
    """Errors of the speed that the camera network reads.

    Attributes:
        speeds: Speeds in m/s for which the next two are given.
        offset: Mean error in m/s at each of ``speeds``.
        spread: Size of the errors in m/s at each of ``speeds``, without the next one.
        drive_offset: Constant error in m/s for a whole drive.
        kept: Correlation of the lasting errors of two decisions in a row.
        memory: Share of the newest and of each older picture's speed in an answer.
    """

    speeds: tuple[float, ...]
    offset: tuple[float, ...]
    spread: tuple[float, ...]
    drive_offset: float
    kept: float
    memory: tuple[float, ...]


@dataclass(frozen=True)
class SensorErrors:
    """All errors of one simulated set of sensors."""

    camera: CameraErrors
    chip: ChipErrors = ChipErrors()
    car: CarErrors = CarErrors()
    floor: FloorErrors = FloorErrors()

    def times(self, factor: float) -> SensorErrors:
        """Makes every error larger; lengths, ranges and correlations stay."""
        chip, car, floor, camera = self.chip, self.car, self.floor, self.camera
        return SensorErrors(
            camera=replace(
                camera,
                offset=tuple(factor * value for value in camera.offset),
                spread=tuple(factor * value for value in camera.spread),
                drive_offset=factor * camera.drive_offset,
            ),
            chip=ChipErrors(
                acceleration_offset=factor * chip.acceleration_offset,
                acceleration_noise=factor * chip.acceleration_noise,
                acceleration_scale=factor * chip.acceleration_scale,
                turn_offset=factor * chip.turn_offset,
                turn_noise=factor * chip.turn_noise,
                turn_scale=factor * chip.turn_scale,
                reach=chip.reach,
            ),
            car=CarErrors(
                mounting_angle=factor * car.mounting_angle,
                place=factor * car.place,
                lean=factor * car.lean,
                shake=factor * car.shake,
                shake_turn=factor * car.shake_turn,
                shake_range=car.shake_range,
            ),
            floor=replace(
                floor, slope=factor * floor.slope, waves=factor * floor.waves
            ),
        )


@dataclass(frozen=True)
class Readings:
    """What the car knows at every decision; ``(cars, decisions)`` each.

    Attributes:
        camera: Speed in m/s that the camera network reads.
        forward: Mean acceleration forward in m/s2 since the previous decision.
        sideways: The same to the left.
        turning: Mean turn rate in rad/s since the previous decision.
        throttle: Throttle that was sent one decision before, 0 to 1.
    """

    camera: np.ndarray
    forward: np.ndarray
    sideways: np.ndarray
    turning: np.ndarray
    throttle: np.ndarray


def since_previous(values: np.ndarray) -> np.ndarray:
    """Subtracts each column's left neighbour; the first column becomes zero."""
    return np.diff(values, axis=1, prepend=values[:, :1])


def halfway(values: np.ndarray) -> np.ndarray:
    """Averages each column with its left neighbour; the first column stays."""
    return values - since_previous(values) / 2


def true_acceleration(drives: Drives) -> tuple[np.ndarray, np.ndarray]:
    """Finds the mean acceleration of the middle of the axles between two decisions.

    The mean over a time window is exactly the change of the velocity over that window.

    Args:
        drives: True movement.

    Returns:
        ``(cars, decisions)`` m/s2 forward and to the left, as the car sees it.
    """
    half_turn = (since_previous(drives.heading) + np.pi) % (2 * np.pi) - np.pi
    cos, sin = np.cos(half_turn / 2), np.sin(half_turn / 2)
    speed, slip = drives.forward, drives.sideways
    speed_before = speed - since_previous(speed)
    slip_before = slip - since_previous(slip)
    forward = cos * (speed - speed_before) - sin * (slip + slip_before)
    sideways = cos * (slip - slip_before) + sin * (speed + speed_before)
    return forward / DECISION_S, sideways / DECISION_S


def lasting_noise(
    generator: np.random.Generator, kept: np.ndarray, first: np.ndarray
) -> np.ndarray:
    """Draws noise of size 1 whose neighbours resemble each other.

    Args:
        generator: Source of the random numbers.
        kept: ``(cars, decisions)`` correlation of each value with the one before.
        first: ``(cars,)`` values before the first decision.
    """
    fresh = generator.standard_normal(kept.shape, dtype=np.float32) * np.sqrt(
        1 - kept**2
    )
    noise = np.empty_like(fresh)
    value = first
    for column in range(kept.shape[1]):
        value = kept[:, column] * value + fresh[:, column]
        noise[:, column] = value
    return noise


class DriveDraws:
    """Draws the errors that stay the same for a whole drive."""

    def __init__(self, generator: np.random.Generator, cars: int) -> None:
        self.generator = generator
        self.cars = cars

    def normal(self, size: float) -> np.ndarray:
        """Returns one normal number of a size per car, as a column."""
        return size * self.generator.standard_normal((self.cars, 1), dtype=np.float32)

    def between(self, low: float, high: float) -> np.ndarray:
        """Returns one number per car, evenly spread, as a column."""
        return self.generator.uniform(low, high, (self.cars, 1)).astype(np.float32)


def camera_speed(
    drives: Drives, errors: CameraErrors, generator: np.random.Generator
) -> np.ndarray:
    """Makes the speed in m/s that the camera network would read."""
    draw = DriveDraws(generator, len(drives.forward))
    seen = np.zeros_like(drives.forward)
    older = drives.forward
    for share in errors.memory:
        seen += share * older
        older = np.concatenate((older[:, :1], older[:, :-1]), axis=1)
    kept = np.full_like(seen, errors.kept)
    lasting = lasting_noise(generator, kept, draw.normal(1.0)[:, 0])
    offset = np.interp(seen, errors.speeds, errors.offset) + draw.normal(
        errors.drive_offset
    )
    return seen + offset + np.interp(seen, errors.speeds, errors.spread) * lasting


def floor_slopes(
    drives: Drives, errors: FloorErrors, generator: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Finds how far the floor lifts the car's nose and left side, in radians."""
    draw = DriveDraws(generator, len(drives.forward))
    east, north = draw.normal(errors.slope), draw.normal(errors.slope)
    cos, sin = np.cos(drives.heading), np.sin(drives.heading)
    kept = np.exp(-np.abs(drives.forward) * DECISION_S / errors.wave_length)
    nose_wave, side_wave = (
        errors.waves * lasting_noise(generator, kept, draw.normal(1.0)[:, 0])
        for _ in range(2)
    )
    return cos * east + sin * north + nose_wave, cos * north - sin * east + side_wave


def accelerometer(
    drives: Drives,
    errors: SensorErrors,
    shaking: np.ndarray,
    generator: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Makes the accelerometer's mean readings between two decisions.

    Args:
        drives: True movement.
        errors: Sizes of the errors.
        shaking: ``(cars, decisions)`` how strongly each car shakes, 1 is usual.
        generator: Source of the random numbers.

    Returns:
        Readings in m/s2 forward and to the left; a raised nose reads as speeding up.
    """
    chip, car = errors.chip, errors.car
    draw = DriveDraws(generator, len(drives.forward))
    ahead, left = draw.normal(car.place), draw.normal(car.place)
    turning, spin_up = (
        halfway(drives.turning),
        since_previous(drives.turning) / DECISION_S,
    )
    forward, sideways = true_acceleration(drives)
    forward = forward - turning**2 * ahead - spin_up * left
    sideways = sideways - turning**2 * left + spin_up * ahead
    lean = draw.between(0, 2 * car.lean)
    slopes = floor_slopes(drives, errors.floor, generator)
    readings = []
    for true, slope, body in zip(
        (forward, sideways), slopes, (drives.pitch, drives.roll), strict=True
    ):
        angle = slope + halfway(body) + lean * true + draw.normal(car.mounting_angle)
        felt = true * np.cos(angle) + GRAVITY * np.sin(angle)
        felt = felt + car.shake * shaking * generator.standard_normal(
            true.shape, np.float32
        )
        read = felt * (1 + draw.normal(chip.acceleration_scale))
        read = read + draw.normal(chip.acceleration_offset)
        read = read + chip.acceleration_noise * generator.standard_normal(
            true.shape, np.float32
        )
        readings.append(read.clip(-chip.reach, chip.reach))
    return readings[0], readings[1]


def gyroscope(
    drives: Drives,
    errors: SensorErrors,
    shaking: np.ndarray,
    generator: np.random.Generator,
) -> np.ndarray:
    """Makes the gyroscope's mean readings between two decisions, in rad/s.

    Args:
        drives: True movement.
        errors: Sizes of the errors.
        shaking: ``(cars, decisions)`` how strongly each car shakes, 1 is usual.
        generator: Source of the random numbers.
    """
    draw = DriveDraws(generator, len(drives.forward))
    noise = np.hypot(errors.chip.turn_noise, errors.car.shake_turn * shaking)
    noise = noise * generator.standard_normal(noise.shape, np.float32)
    true = halfway(drives.turning) * (1 + draw.normal(errors.chip.turn_scale))
    return true + draw.normal(errors.chip.turn_offset) + noise


def read_sensors(drives: Drives, errors: SensorErrors, seed: int) -> Readings:
    """Makes everything the car would know on these drives.

    Args:
        drives: True movement.
        errors: Sizes of the errors.
        seed: Seed of all errors.
    """
    generator = np.random.default_rng(seed)
    draw = DriveDraws(generator, len(drives.forward))
    strength = errors.car.shake_range ** draw.between(-1, 1)
    shaking = strength * (np.abs(drives.forward) > MOVING)
    forward, sideways = accelerometer(drives, errors, shaking, generator)
    return Readings(
        camera=camera_speed(drives, errors.camera, generator).astype(np.float32),
        forward=forward.astype(np.float32),
        sideways=sideways.astype(np.float32),
        turning=gyroscope(drives, errors, shaking, generator).astype(np.float32),
        throttle=drives.throttle,
    )


def with_standing_start(drives: Drives, decisions: int) -> Drives:
    """Puts some time before every drive in which the car stands still.

    Args:
        drives: True movement; the first column is one decision after the start.
        decisions: How long the car stands.
    """

    def before(values: np.ndarray, still: np.ndarray) -> np.ndarray:
        return np.concatenate((np.repeat(still, decisions, axis=1), values), axis=1)

    def at_rest(tilt: np.ndarray) -> np.ndarray:
        # The drop is no part of a real drive: its tilt would look like a slope.
        rest = tilt[:, SETTLED : SETTLED + 1]
        return before(
            np.concatenate((rest.repeat(SETTLED, axis=1), tilt[:, SETTLED:]), 1), rest
        )

    zero = np.zeros((len(drives.forward), 1), np.float32)
    return Drives(
        forward=before(drives.forward, zero),
        sideways=before(drives.sideways, zero),
        heading=before(drives.heading, drives.heading[:, :1]),
        turning=before(drives.turning, zero),
        pitch=at_rest(drives.pitch),
        roll=at_rest(drives.roll),
        throttle=before(drives.throttle, zero),
        steering=before(drives.steering, zero),
        driving=before(drives.driving, zero > 0),
        track=drives.track,
    )


def without_standing_offset(readings: Readings, decisions: int) -> Readings:
    """Removes what the accelerometer and gyroscope read while the car stood still.

    Args:
        readings: What the sensors said.
        decisions: How long every car stood at the start.
    """

    def corrected(values: np.ndarray) -> np.ndarray:
        return values - values[:, :decisions].mean(axis=1, keepdims=True)

    return replace(
        readings,
        forward=corrected(readings.forward),
        sideways=corrected(readings.sideways),
        turning=corrected(readings.turning),
    )
