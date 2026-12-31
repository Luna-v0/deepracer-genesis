"""Drives saved policies and the simple rule with road values that are wrong step by step more."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from json import dumps
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import torch

from experiments import shared_tests
from experiments.feature_match.policy_inputs import COMMAND_SIZE
from experiments.feature_match.policy_inputs import SENT_COMMANDS
from experiments.feature_match.road_values import CORE
from experiments.feature_match.road_values import SETS
from experiments.feature_match.rule_driver import rule_inputs
from experiments.input_errors.gaussian import RECORDED
from experiments.input_errors.gaussian import RECORDED_FULL
from experiments.input_errors.gaussian import gaussian_kind
from experiments.input_errors.settings import CARS_SEED
from experiments.input_errors.settings import EVERY_DECISION
from experiments.input_errors.settings import MOST_CARS
from experiments.input_errors.settings import RULES
from experiments.input_errors.settings import SIZES
from experiments.input_errors.settings import TRAINING_CARS
from experiments.input_errors.settings import UNSEEN_CARS
from experiments.input_errors.settings import VALUES
from experiments.input_errors.settings import WHOLE_LAP
from experiments.mindr_train import DrivingTest
from experiments.named_sets.training import prepare
from experiments.shared_tests import give_same_cars
from experiments.shared_tests import saved_networks
from experiments.shared_tests import test_spec
from experiments.sight_speed_pilot import first_laps

if TYPE_CHECKING:
    from tensordict import TensorDict

    from experiments.input_errors.gaussian import GaussianErrors
    from experiments.named_sets.runs import NamedRun
    from experiments.pull_estimate import OffsetIntegralPursuit
    from experiments.stacked_ppo import StackedNetwork

RULE = "rule"
SAVED = ("terminal", "active_steps", "lap_fraction", "track_index")
FULL_LOCK = 0.999  # steering commands go from -1 to 1


@dataclass(frozen=True)
class Rung:
    """One step of the ladder.

    Attributes:
        size: Size of the Gaussian errors in multiples of the network's; None is its recorded
            errors.
        lap_share: ``EVERY_DECISION`` or ``WHOLE_LAP``: how long an error lasts.
        recorded: Which recorded errors, if there is no size.
    """

    size: float | None
    lap_share: float = EVERY_DECISION
    recorded: str = RECORDED

    @property
    def name(self) -> str:
        """Name in files and tables, for example "1.5 lap"."""
        if self.size is None:
            return self.recorded.removesuffix("-mount")
        return f"{self.size} {'lap' if self.lap_share == WHOLE_LAP else 'decision'}"


EXACT, REPLAYED = Rung(0.0), Rung(None)
FULL_PICTURES = Rung(None, recorded=RECORDED_FULL)
LADDER = (EXACT, *(Rung(size, share) for share in (EVERY_DECISION, WHOLE_LAP) for size in SIZES))
TESTS = {
    "training": DrivingTest("training", TRAINING_CARS, seed=CARS_SEED),
    "unseen": DrivingTest("unseen", UNSEEN_CARS, seed=CARS_SEED),
}


class PoliciesAndRule:
    """Lets every policy and the simple rule drive their own cars, and counts their steering.

    Attributes:
        networks: The policies.
        rule: The simple rule, without memories of other cars.
        cars: ``(drivers, cars)`` numbers of the cars; the last row is the rule's.
        core: Places of the rule's values and the sent commands in what the policies read.
        steering: ``(all cars,)`` the newest steering command, from -1 to 1.
        change: ``(all cars,)`` how far it is from the one before.
        full_steering: ``(all cars,)`` decisions with full steering in the first lap.
        steering_change: ``(all cars,)`` sum of ``change`` over the first lap.
    """

    def __init__(
        self, networks: StackedNetwork, rule: OffsetIntegralPursuit, cars: torch.Tensor
    ) -> None:
        names = SETS[VALUES]
        self.networks = networks
        self.rule = rule.fresh()
        self.cars = cars
        sent = range(len(names), len(names) + COMMAND_SIZE * SENT_COMMANDS)
        self.core = [*(names.index(name) for name in CORE), *sent]
        self.last_steering = len(names)  # place of the newest sent steering
        self.steering = torch.zeros(cars.numel(), device=cars.device)
        self.change = torch.zeros_like(self.steering)
        self.full_steering = torch.zeros_like(self.steering)
        self.steering_change = torch.zeros_like(self.steering)

    def __call__(self, observations: TensorDict) -> torch.Tensor:
        state = observations["state"]
        commands = state.new_empty((len(state), COMMAND_SIZE))
        commands[self.cars[:-1]] = self.networks(state[self.cars[:-1]])
        commands[self.cars[-1]] = self.rule(rule_inputs(state[self.cars[-1]][:, self.core]))
        self.steering = commands[:, 0].clamp(-1, 1)
        self.change = (self.steering - state[:, self.last_steering]).abs()
        return commands

    def count(self, _station: torch.Tensor, active: torch.Tensor, _info: dict) -> None:
        """Counts the steering of cars that are still in their first lap, after every decision.

        Args:
            active: ``(all cars,)`` which cars these are.
        """
        self.full_steering += active & (self.steering.abs() >= FULL_LOCK)
        self.steering_change += torch.where(active, self.change, 0.0)


def drive(
    run: NamedRun, test: DrivingTest, rungs: Sequence[Rung], networks: StackedNetwork
) -> list[list[dict]]:
    """Drives one first lap per car, driver and rung; all of them get the very same cars.

    Args:
        run: The kind of cars; its inputs are replaced.
        test: Which cars drive where.
        rungs: Steps of the ladder with Gaussian errors, or only one with recorded errors.
        networks: The policies; the simple rule drives beside them.

    Returns:
        For each rung and driver what ``SAVED`` names and the counted steering, one value per
        car; the rule is the last.
    """
    gaussian = rungs[0].size is not None
    kind = gaussian_kind(0) if gaussian else rungs[0].recorded
    run = replace(run, arm=f"{VALUES}-{kind}")
    drivers = len(networks.models) + 1
    copies = len(rungs) * drivers
    sim = shared_tests.make_policy_env(
        test_spec(run, test, copies), run.job, per_track_limit=True
    )
    cars = give_same_cars(sim, test.cars, copies)
    blocks = cars.view(len(rungs), drivers, -1)
    if gaussian:
        set_rungs(sim.feature_set.added, rungs, blocks)
        give_same_cars(sim, test.cars, copies)  # starts again, now with errors of the right size
    every_car = blocks.transpose(0, 1).flatten(1)  # one row per driver
    driver = PoliciesAndRule(networks, RULES[run.plant], every_car)
    laps = first_laps(sim, driver, on_step=driver.count)
    facts = {name: torch.tensor(laps[name]) for name in SAVED}
    facts |= {
        "full_steering": driver.full_steering.int().cpu(),
        "steering_change": driver.steering_change.cpu(),
    }
    names = {"tracks": laps["tracks"], "control_dt_s": laps["control_dt_s"]}
    return [
        [{name: values[own].tolist() for name, values in facts.items()} | names for own in rung]
        for rung in blocks.cpu()
    ]


def set_rungs(errors: GaussianErrors, rungs: Sequence[Rung], cars: torch.Tensor) -> None:
    """Gives every car the errors of its rung, from its next start on.

    Args:
        errors: The errors of all cars in the simulator.
        rungs: Steps of the ladder.
        cars: ``(rungs, drivers, cars)`` numbers of the cars.
    """
    for rung, own in zip(rungs, cars, strict=True):
        errors.size[own.flatten()] = rung.size
        errors.lap_share[own.flatten()] = rung.lap_share


def parts(rungs: Sequence[Rung], cars_per_rung: int) -> list[tuple[Rung, ...]]:
    """Cuts the ladder into parts that fit in one simulator.

    Args:
        rungs: Steps of the ladder.
        cars_per_rung: Cars of all drivers together on one step.
    """
    most = max(1, MOST_CARS // cars_per_rung)
    return [tuple(rungs[first : first + most]) for first in range(0, len(rungs), most)]


def climb(
    run: NamedRun,
    models: dict[str, Path],
    test_name: str,
    out: Path,
    rungs: Sequence[Rung] = (REPLAYED, *LADDER),
) -> None:
    """Drives the ladder and saves every lap.

    Args:
        run: The kind of cars.
        models: Name of a policy -> its file.
        test_name: Key of ``TESTS``.
        out: Receives one JSON file per part; finished parts are skipped.
        rungs: Steps to drive.
    """
    prepare()
    test = TESTS[test_name]
    networks = saved_networks(run, list(models.values()))
    tracks = len(test_spec(run, test, 1).env.tracks)
    cars_per_rung = tracks * test.cars * (len(models) + 1)
    out.mkdir(parents=True, exist_ok=True)
    recorded = [(rung,) for rung in rungs if rung.size is None]
    gaussian = parts([rung for rung in rungs if rung.size is not None], cars_per_rung)
    for number, part in enumerate([*recorded, *gaussian]):
        file = out / f"{run.plant}_{test_name}_{number}.json"
        if file.exists():
            continue
        start = perf_counter()
        laps = drive(run, test, part, networks)
        saved = {
            rung.name: dict(zip([*models, RULE], every, strict=True))
            for rung, every in zip(part, laps, strict=True)
        }
        file.write_text(dumps(saved))
        cars = cars_per_rung * len(part)
        print(f"DONE {file.stem}: {cars} cars, {perf_counter() - start:.0f} s", flush=True)
