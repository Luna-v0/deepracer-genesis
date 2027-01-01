"""The standard sets of random properties, the standard reward and the standard pull model.

Values, sources and names: reports/2026-12-26_standard/SETS_AND_NAMES.md.
"""

from __future__ import annotations

from dataclasses import dataclass

from experiments.end_angle_cars import PULSE_CURVE
from experiments.end_angle_cars import SCALED_OFFSETS_DEG

Range = tuple[float, float]  # (lowest, highest); every value between them is equally likely

# How a random pull changes the steering. One choice for every set, see ``PULL``.
WHOLE_CURVE = "whole"  # the pull is added to all steering angles: the cars until 26 Dec 2026
SCALED_ENDS = "scaled"  # only the middle moves; the measured curve is stretched to its ends
PULSE_ENDS = "pulse"  # only the middle moves; a line with two flat ends, on the pulse scale
PULL_MODELS = (WHOLE_CURVE, SCALED_ENDS, PULSE_ENDS)

# THE STANDARDS. The winner of a test goes here, nowhere else; the pull test still runs (26 Dec).
PULL = WHOLE_CURVE  # test P1 of PULL.md, and the photos of the wheels on 4 January
REWARD = "S"  # RESULTS_REWARD_2.md, decided 26 Dec 22:02; a key of ``named_sets.runs.REWARDS``


@dataclass(frozen=True, kw_only=True)
class CarRanges:
    """Which cars are drawn, one for every lap.

    Attributes:
        steering_gain: Factor on the angles of our car, for the left and the right side apart.
        pull_deg: Degrees added to every steering angle, positive is left. For ``WHOLE_CURVE``.
        middle_change_deg: Degrees added to the angle at command 0 alone. For the other models.
        full_speed_mps: Speed at full throttle.
        deadband: Share of the throttle that the car needs to start moving.
        speeding_up_mps2: Largest acceleration.
        slowing_down_mps2: Largest braking.
        start_delay_s: How long a standing car ignores the throttle.
        command_delay_ms: Time from a command to its effect, or None for no delay.
    """

    steering_gain: Range
    pull_deg: Range
    middle_change_deg: Range
    full_speed_mps: Range
    deadband: Range
    speeding_up_mps2: Range
    slowing_down_mps2: Range
    start_delay_s: Range
    command_delay_ms: Range | None

    @property
    def has_random_pull(self) -> bool:
        """Whether the pull differs between cars, so that the pull model matters."""
        return self.pull_deg[0] < self.pull_deg[1]

    def simulator_settings(self, pull: str) -> dict:
        """Lists the ranges by the simulator's names, as an entry of ``PLANTS``.

        Args:
            pull: One of ``PULL_MODELS``. A set without a random pull does not use it.
        """
        moves_middle = self.has_random_pull and pull != WHOLE_CURVE
        settings = {
            "steer_curve_left_gain": self.steering_gain,
            "steer_curve_right_gain": self.steering_gain,
            "steer_curve_offset_deg": self.middle_change_deg if moves_middle else self.pull_deg,
            "throttle_mps_per_unit": self.full_speed_mps,
            "throttle_deadband_range": self.deadband,
            "throttle_accel_limit": self.speeding_up_mps2,
            "throttle_decel_limit": self.slowing_down_mps2,
            "throttle_start_delay_s": self.start_delay_s,
        }
        if self.command_delay_ms is not None:
            settings["latency_ms"] = self.command_delay_ms
        if moves_middle and pull == PULSE_ENDS:
            settings["steer_curve"] = PULSE_CURVE
        return settings


@dataclass(frozen=True, kw_only=True)
class CameraRanges:
    """Which cameras and looks are drawn, one for every lap.

    Attributes:
        height_m: Lens above the floor, on the standing car.
        tilt_deg: View below the horizontal, on the standing car.
        focal_px: Focal length at 640x480 pixels.
        lens_bend: Bend k1 of the lens; negative bends straight lines outwards.
        scene_colour: Strength of the change of hue, saturation and brightness of the scene.
        brightness: Factor on the picture.
        contrast: Factor on the distance from middle grey.
        gamma: Exponent of the picture's values.
        white_balance: Largest change of a colour channel, as a share.
        pixel_noise: Standard deviation of the noise of a lap; the noise itself is new in
            every picture.
        real_look_share: Share of the laps that look like the real mat and room.
    """

    height_m: Range
    tilt_deg: Range
    focal_px: Range
    lens_bend: Range
    scene_colour: float
    brightness: Range
    contrast: Range
    gamma: Range
    white_balance: float
    pixel_noise: Range
    real_look_share: float

    @property
    def changes_pictures(self) -> bool:
        """Whether colours or look differ from what the simulator draws."""
        return self.scene_colour > 0 or self.real_look_share > 0


@dataclass(frozen=True)
class RandomSet:
    """One named set. Start place and driving direction are random in all of them.

    Attributes:
        name: Name in folders, tables and in the dissertation.
        car: Which cars are drawn.
        camera: Which cameras are drawn. It matters only for drivers that see pictures.
    """

    name: str
    car: CarRanges
    camera: CameraRanges


# Our car's camera, by ruler on 21 December, with the simulator's plain look.
OUR_CAMERA = CameraRanges(
    height_m=(0.135, 0.135),
    tilt_deg=(12.3, 12.3),
    focal_px=(510.0, 510.0),
    lens_bend=(-0.12, -0.12),
    scene_colour=0.0,
    brightness=(1.0, 1.0),
    contrast=(1.0, 1.0),
    gamma=(1.0, 1.0),
    white_balance=0.0,
    pixel_noise=(0.0, 0.0),
    real_look_share=0.0,
)
OUR_CAR = CarRanges(
    steering_gain=(1.0, 1.0),
    pull_deg=(0.0, 0.0),
    middle_change_deg=(0.0, 0.0),
    full_speed_mps=(2.2, 2.2),
    deadband=(0.34, 0.34),
    speeding_up_mps2=(0.4, 0.4),
    slowing_down_mps2=(1.1, 1.1),
    start_delay_s=(0.6, 0.6),
    command_delay_ms=None,
)
RANDOM_CARS = CarRanges(
    steering_gain=(0.8, 1.2),
    pull_deg=(-3.0, 6.0),
    # -3 to 4; our middle is -4.7, and above -0.7 no allowed right end exists.
    middle_change_deg=SCALED_OFFSETS_DEG[0],
    full_speed_mps=(1.7, 2.7),
    deadband=(0.28, 0.40),
    speeding_up_mps2=(0.3, 0.5),
    slowing_down_mps2=(0.8, 1.4),
    start_delay_s=(0.5, 0.7),
    command_delay_ms=(60.0, 180.0),
)
# Half as wide around the same middle values. The pull is chosen so that every car can turn.
SMALL_RANDOM_CARS = CarRanges(
    steering_gain=(0.9, 1.1),
    pull_deg=(-2.0, 3.0),
    middle_change_deg=SCALED_OFFSETS_DEG[1],  # -1.25 to 2.25
    full_speed_mps=(1.95, 2.45),
    deadband=(0.31, 0.37),
    speeding_up_mps2=(0.35, 0.45),
    slowing_down_mps2=(0.95, 1.25),
    start_delay_s=(0.55, 0.65),
    command_delay_ms=(90.0, 150.0),
)
RANDOM_CAMERAS = CameraRanges(
    height_m=(0.120, 0.155),
    tilt_deg=(8.5, 14.5),
    focal_px=(485.0, 535.0),
    lens_bend=(-0.15, -0.09),
    scene_colour=0.6,
    brightness=(0.75, 1.30),
    contrast=(0.85, 1.15),
    gamma=(0.80, 1.25),
    white_balance=0.07,
    pixel_noise=(0.0, 0.03),
    real_look_share=0.5,
)

# How every new policy trains since the control of 27 Dec 2026 (training_control.py).
LONG_UPDATES = 1080  # 256 cars drive 24 steps for each update
LEAST_SPREAD = 0.05  # it helps the oracle and changed nothing for the policies

BASIC = RandomSet("BASIC", OUR_CAR, OUR_CAMERA)
DYNAMICS_SMALL = RandomSet("DYNAMICS-SMALL", SMALL_RANDOM_CARS, OUR_CAMERA)
DYNAMICS = RandomSet("DYNAMICS", RANDOM_CARS, OUR_CAMERA)
CAMERA = RandomSet("CAMERA", OUR_CAR, RANDOM_CAMERAS)
FULL = RandomSet("FULL", RANDOM_CARS, RANDOM_CAMERAS)  # DYNAMICS + CAMERA
RANDOM_SETS = (BASIC, DYNAMICS_SMALL, DYNAMICS, CAMERA, FULL)
