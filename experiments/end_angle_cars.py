"""Two new kinds of random cars, whose full steering does not move with the pull.

``SCALED``: our measured curve, stretched between a middle and two ends. ``PULSE``: a line with
two flat ends on the scale of the servo's pulse. The same car number has the same middle in both,
and its start, delay and speed are those of today's random car with that number.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
from numpy.random import default_rng

from deepracer_genesis.crn import Scenario
from deepracer_genesis.crn import ScenarioBank
from deepracer_genesis.envs import mdp
from deepracer_genesis.envs.mdp import map_command
from deepracer_genesis.measurements import real_steer_curve
from experiments import mindr_train
from experiments import shared_tests
from experiments.campaign.cell import make_policy_env
from experiments.mindr_train import PLANTS
from experiments.mindr_train import WIDE_DELAY
from experiments.turnable_cars import STEERING

if TYPE_CHECKING:
    from deepracer_genesis.envs.base_env import DeepRacerEnv
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from deepracer_genesis.experiment.spec import ExperimentSpec
    from experiments.campaign.cell import SteerOnly
    from experiments.campaign.jobs import Job

SCALED, PULSE = "allDRwidedelay+scaled", "allDRwidedelay+pulse"  # keys of ``PLANTS``
NEW_CARS = (SCALED, PULSE)
PULSE_FULL = "allDRwidedelay+pulse-full"  # ``PULSE`` with the middles of ``PLANNED_MIDDLE_DEG``
# Our car's measured curve: the middle in degrees (positive is left), and how far each end is.
OUR_MIDDLE_DEG, OUR_LEFT_REACH_DEG, OUR_RIGHT_REACH_DEG = -4.7, 22.5, 9.0
GAINS = (0.8, 1.2)  # allowed strength of each side against our car's, and range of today's draw
# Ranges in degrees; angles of the ends are sizes, without a sign.
RIGHT_END_DEG = (11.5, 16.0)  # also the flat right end of ``PULSE``
LEFT_END_DEG = (13.5, 20.5)
PLANNED_MIDDLE_DEG = (-7.7, 1.3)
# With a middle above -0.7 no right end from 11.5 degrees on keeps the right gain at 1.2 or less.
MIDDLE_DEG = (-7.7, GAINS[1] * OUR_RIGHT_REACH_DEG - RIGHT_END_DEG[0])
FLAT_LEFT_DEG = (15.0, 22.5)
SLOPE_FACTORS = (0.8, 1.2)
SLOPE_DEG_PER_US = 0.18  # degrees per microsecond of pulse, fitted to our car
LEFT_PULSE_US, RIGHT_PULSE_US = 200.0, 300.0  # from the middle to each end: our car's settings


def pulse_angles(
    command: torch.Tensor,
    middle: torch.Tensor,
    slope_factor: torch.Tensor,
    flat_right: torch.Tensor,
    flat_left: torch.Tensor,
) -> torch.Tensor:
    """Calculates steering angles in degrees, positive to the left; all shapes must fit together.

    Args:
        command: Steering commands, -1 (right) to 1 (left).
        middle: Angle at command 0 in degrees.
        slope_factor: Factor on ``SLOPE_DEG_PER_US``.
        flat_right: Angle in degrees that the wheels reach at most to the right, without a sign.
        flat_left: The same to the left.
    """
    slope = SLOPE_DEG_PER_US * slope_factor
    flat_at_middle = torch.where(middle < 0, flat_right, flat_left)
    shift = flat_at_middle * torch.atanh(middle / flat_at_middle) / slope
    command = command.clamp(-1.0, 1.0)
    pulse = command * torch.where(command > 0, LEFT_PULSE_US, RIGHT_PULSE_US)
    straight = slope * (pulse + shift)
    flat = torch.where(straight > 0, flat_left, flat_right)
    return flat * torch.tanh(straight / flat)


def our_pulse_curve() -> tuple[tuple[float, float], ...]:
    """Lists command and angle of our car in the pulse model, at the nine measured commands."""
    commands = torch.tensor([command for command, _ in real_steer_curve()])
    car = torch.tensor([OUR_MIDDLE_DEG, 1.0, 11.7, 19.8])  # the numbers of PULL.md
    angles = pulse_angles(commands, *car).tolist()
    return tuple(
        (command, round(angle, 1))
        for (command, _), angle in zip(real_steer_curve(), angles, strict=True)
    )


# Settings of the simulator. The bank turns the three draws of today into the new cars' numbers.
# The pulse cars are known by their curve, the scaled ones by their shorter offset range.
SETTINGS = {
    **WIDE_DELAY,
    "steer_curve_left_gain": GAINS,
    "steer_curve_right_gain": GAINS,
    # -3 to 4; rounded, because simulators are recognised by exactly these numbers.
    "steer_curve_offset_deg": tuple(round(end - OUR_MIDDLE_DEG, 2) for end in MIDDLE_DEG),
}
PULSE_CURVE = our_pulse_curve()
# ``make_env`` knows the scaled cars by these ranges: the full one, and the one half as wide of
# the set DYNAMICS-SMALL.
SCALED_OFFSETS_DEG = (SETTINGS["steer_curve_offset_deg"], (-1.25, 2.25))


def between(share: float, ends: tuple[float, float]) -> float:
    """Finds the value at a share from 0 to 1 of a range."""
    return ends[0] + (ends[1] - ends[0]) * share


def allowed_ends(middle: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Finds the ranges of the right and of the left end that keep both gains in ``GAINS``.

    A draw between them is the same as drawing from the full ranges again until the gains fit.

    Args:
        middle: Angle at command 0 in degrees, from ``MIDDLE_DEG``.
    """
    right, left = (
        (max(full[0], GAINS[0] * reach + side * middle),
         min(full[1], GAINS[1] * reach + side * middle))
        for full, reach, side in (
            (RIGHT_END_DEG, OUR_RIGHT_REACH_DEG, -1), (LEFT_END_DEG, OUR_LEFT_REACH_DEG, 1)
        )
    )
    return right, left


def gains_of(left_end: float, right_end: float, middle: float) -> dict[str, float]:
    """Turns the three angles of a car into the simulator's values, by their names in a scenario.

    Args:
        left_end: Angle at full left in degrees.
        right_end: Angle at full right in degrees, without a sign.
        middle: Angle at command 0 in degrees.
    """
    values = (
        (left_end - middle) / OUR_LEFT_REACH_DEG,
        (middle + right_end) / OUR_RIGHT_REACH_DEG,
        middle - OUR_MIDDLE_DEG,
    )
    return dict(zip(STEERING, values, strict=True))


@dataclass(frozen=True, kw_only=True)
class ScaledCars(ScenarioBank):
    """A scenario bank that reads today's three steering draws as two ends and the middle."""

    def scenario(self, track: str, slot: int, episode: int, **geometry: Any) -> Scenario:
        drawn = super().scenario(track, slot, episode, **geometry)
        left, right, offset = (drawn.dr[name] for name in STEERING)
        steering = self._steering(drawn, share_of_gain(left), share_of_gain(right),
                                  offset + OUR_MIDDLE_DEG)
        return replace(drawn, dr={**drawn.dr, **steering})

    def _steering(
        self, drawn: Scenario, left: float, right: float, middle: float
    ) -> dict[str, float]:
        """Chooses the ends of a car.

        Args:
            drawn: Today's car.
            left: Where the left end lies in its range, 0 to 1.
            right: The same for the right end.
            middle: Angle at command 0 in degrees.
        """
        right_range, left_range = allowed_ends(middle)
        return gains_of(between(left, left_range), between(right, right_range), middle)


def share_of_gain(gain: float) -> float:
    """Finds where a gain lies in ``GAINS``, 0 to 1."""
    return (gain - GAINS[0]) / (GAINS[1] - GAINS[0])


PULSE_NUMBERS = ("middle_deg", "slope_factor", "flat_right_deg", "flat_left_deg")


@dataclass(frozen=True, kw_only=True)
class PulseCars(ScaledCars):
    """The same for the pulse model. The gains it gives fit the car's full left and full right.

    They are what a critic or an oracle is told; the wheels follow ``numbers``.

    Attributes:
        numbers: ``(cars, 4)`` the ``PULSE_NUMBERS`` of every car in the simulator now.
        slope_factors: Lowest and highest slope factor of a car.
    """

    numbers: torch.Tensor
    slope_factors: tuple[float, float] = SLOPE_FACTORS

    def _steering(
        self, drawn: Scenario, left: float, right: float, middle: float
    ) -> dict[str, float]:
        # Its own generator, so the start and all other values of the car stay the same.
        random = default_rng((self.seed, drawn.track_index, drawn.env_slot, drawn.episode))
        car = (middle, random.uniform(*self.slope_factors), between(right, RIGHT_END_DEG),
               between(left, FLAT_LEFT_DEG))
        ends = pulse_angles(torch.tensor([1.0, -1.0]), *torch.tensor(car)).tolist()
        return gains_of(ends[0], -ends[1], middle) | dict(zip(PULSE_NUMBERS, car, strict=True))

    def remember(self, cars: torch.Tensor, scenarios: Sequence[Scenario]) -> None:
        """Keeps the numbers of cars that start again.

        Args:
            cars: Their numbers in the simulator.
            scenarios: Their new scenarios, in the same order.
        """
        rows = [[scenario.dr[name] for name in PULSE_NUMBERS] for scenario in scenarios]
        self.numbers[cars] = torch.tensor(rows, device=self.numbers.device)


def map_new_command(
    env: DeepRacerEnv, command: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Does what ``mdp.map_command`` does, but steers the cars of ``PulseCars`` by their pulse.

    Args:
        env: The simulator.
        command: ``(cars, 2)`` steering and speed commands.
    """
    steer, speed = map_command(env, command)
    if isinstance(env.scenarios, PulseCars):
        numbers = env.scenarios.numbers.to(command.dtype)
        angles = pulse_angles(command[:, 0], *numbers.unbind(dim=1))
        steer = torch.deg2rad(angles)[:, None]
    return steer, speed


def give_bank(sim: VectorDeepRacerEnv, *, pulse: bool) -> None:
    """Makes a simulator with the settings of new cars draw them, from its first episode.

    Args:
        sim: The simulator, with its scenario bank attached.
        pulse: Whether the cars are ``PULSE`` and not ``SCALED``.
    """
    old = sim.scenarios
    same = {"seed": old.seed, "episodes": old.episodes, "tracks": old.tracks,
            "entries": old.entries, "version": old.version, "env_sig": old.env_sig}
    if pulse:
        numbers = torch.zeros((sim.num_envs, len(PULSE_NUMBERS)), device=sim.device)
        # A set with a narrower draw of the gains gets the same narrower draw of the slope.
        slopes = tuple(sim.action_dr["steer_curve_left_gain"])
        bank = PulseCars(**same, numbers=numbers, slope_factors=slopes)
        remember_restarts(sim, bank)
    else:
        bank = ScaledCars(**same)
    sim.scenarios = bank
    sim.reset_scenarios()
    everyone = torch.arange(sim.num_envs, device=sim.device)
    sim.reset_idx(everyone)
    sim._post_physics(everyone)


def remember_restarts(sim: VectorDeepRacerEnv, bank: PulseCars) -> None:
    """Tells the bank about every car that starts again.

    Args:
        sim: The simulator that will use the bank.
        bank: The bank.
    """
    usual_batch = sim._scenario_batch

    def batch(cars: torch.Tensor) -> list[Scenario]:
        scenarios = usual_batch(cars)
        bank.remember(cars, scenarios)
        return scenarios

    sim._scenario_batch = batch


def make_env(
    spec: ExperimentSpec, job: Job, *, per_track_limit: bool = False
) -> VectorDeepRacerEnv | SteerOnly:
    """Does what ``make_policy_env`` does, and gives a description of the new cars its cars.

    Args:
        spec: Description of the simulator.
        job: The campaign job.
        per_track_limit: Whether the time limit follows from each track's length.
    """
    sim = make_policy_env(spec, job, per_track_limit=per_track_limit)
    give_new_cars(sim, spec)
    return sim


def give_new_cars(sim: VectorDeepRacerEnv | SteerOnly, spec: ExperimentSpec) -> None:
    """Makes a simulator draw the new cars if its description is one of them.

    Args:
        sim: The simulator.
        spec: Its description.
    """
    pulse = spec.action_dr.steer_curve == PULSE_CURVE
    if pulse or spec.action_dr.steer_curve_offset_deg in SCALED_OFFSETS_DEG:
        give_bank(sim, pulse=pulse)


def add_new_cars() -> None:
    """Makes ``NEW_CARS`` and ``PULSE_FULL`` valid cars in this process."""
    PLANTS[SCALED] = dict(SETTINGS)
    PLANTS[PULSE] = {**SETTINGS, "steer_curve": PULSE_CURVE}
    every_middle = tuple(end - OUR_MIDDLE_DEG for end in PLANNED_MIDDLE_DEG)
    PLANTS[PULSE_FULL] = {**PLANTS[PULSE], "steer_curve_offset_deg": every_middle}
    mindr_train.make_policy_env = make_env
    shared_tests.make_policy_env = make_env
    mdp.map_command = map_new_command
