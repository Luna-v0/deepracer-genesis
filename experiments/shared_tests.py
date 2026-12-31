"""Test many policies in one simulator; every policy drives the very same cars and starts."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import replace
from json import dumps
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from rsl_rl.runners import OnPolicyRunner

from experiments.camera_motion_features import register
from experiments.campaign.cell import make_policy_env
from experiments.learned_correction import corrected
from experiments.mindr_train import TESTS
from experiments.mindr_train import describe
from experiments.mindr_train import ppo_settings
from experiments.mindr_train import summary
from experiments.mindr_train import training_sim
from experiments.sight_speed_pilot import first_laps
from experiments.stacked_ppo import StackedNetwork
from experiments.turnable_cars import turning_radii

if TYPE_CHECKING:
    from tensordict import TensorDict

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from deepracer_genesis.experiment.spec import ExperimentSpec
    from experiments.learned_correction import Driver
    from experiments.learned_correction import SimpleDriver
    from experiments.mindr_train import DrivingTest
    from experiments.mindr_train import MindrRun

# What first_laps gives as one value per car. The lap time is active_steps x control_dt_s.
LAP_FACTS = ("terminal", "lap_fraction", "track_index", "active_steps", "forward_speed_sum")


class StackedDriver:
    """Lets each saved policy drive its own copy of the test cars.

    Attributes:
        networks: The policies, evaluated in one operation.
        cars: ``(policies, cars)`` numbers of the simulator's cars that each policy drives.
        base: Simple driver that the policies only correct, or None.
        size: The correction size that the policies were trained with.
    """

    def __init__(
        self, networks: StackedNetwork, cars: torch.Tensor, base: SimpleDriver | None, size: float
    ) -> None:
        self.networks = networks
        self.cars = cars
        self.base = None if base is None else base.fresh()
        self.size = size

    def __call__(self, observations: TensorDict) -> torch.Tensor:
        outputs = self.networks(self.networks.inputs(observations)[self.cars])
        commands = torch.empty(self.cars.numel(), outputs.shape[-1], device=outputs.device)
        commands[self.cars] = outputs
        if self.base is None:
            return commands
        return corrected(self.base(observations), commands, self.size)


def test_together(runs: Sequence[MindrRun]) -> None:
    """Drives every test of saved policies and writes each policy's ``result.json``.

    Args:
        runs: Runs that can share a simulator, with ``model.pt`` in their folders.
    """
    register()
    first = runs[0]
    networks = saved_networks(first, [run.out / run.name / "model.pt" for run in runs])
    results: list[dict] = [{} for _ in runs]
    for name in first.tests or TESTS:
        every_lap = drive_all(first, TESTS[name], networks)
        for run, result, laps in zip(runs, results, every_lap, strict=True):
            result[name] = laps
            print(f"DONE {run.name} {name} {summary(laps)}", flush=True)
    for run, result in zip(runs, results, strict=True):
        (run.out / run.name / "result.json").write_text(dumps(result))


def saved_networks(run: MindrRun, models: Sequence[Path]) -> StackedNetwork:
    """Loads the policies' networks.

    Args:
        run: Settings that all policies share.
        models: Files that rsl-rl saved.
    """
    training, _ = describe(run, run.plant)
    small = replace(training, env=replace(training.env, num_envs=len(training.env.tracks)))
    sim = training_sim(run, small)
    actors = []
    for model in models:
        runner = OnPolicyRunner(sim, ppo_settings(run, training), device=str(sim.device))
        runner.load(str(model), map_location=str(sim.device))
        actors.append(runner.alg.actor)
    return StackedNetwork(actors)


def drive_all(run: MindrRun, test: DrivingTest, networks: StackedNetwork) -> list[dict]:
    """Drives one first lap per car and policy.

    Args:
        run: Settings that all policies share.
        test: Which cars drive where.
        networks: The policies.

    Returns:
        For each policy the same facts as ``mindr_train.drive``.
    """

    def driver(cars: torch.Tensor) -> StackedDriver:
        return StackedDriver(networks, cars, run.base, run.correction_size)

    return drive_copies(run, test, len(networks.models), driver)


def drive_copies(
    run: MindrRun, test: DrivingTest, copies: int, driver: Callable[[torch.Tensor], Driver]
) -> list[dict]:
    """Drives one first lap per car, with several copies of the same cars side by side.

    Args:
        run: Settings of the simulator.
        test: Which cars drive where.
        copies: How often every car exists.
        driver: Builds what drives all copies, from their ``(copies, cars)`` numbers.

    Returns:
        For each copy the same facts as ``mindr_train.drive``.
    """
    sim = make_policy_env(test_spec(run, test, copies), run.job, per_track_limit=True)
    cars = give_same_cars(sim, test.cars, copies)
    first = cars[0].tolist()
    same = {  # read before the drive, because a car that starts again is another one
        "direction": [sim.scenarios.entries[car].direction for car in first],
        "turning_radius_m": turning_radii(sim, first),
    }
    laps = first_laps(sim, driver(cars))
    facts = {name: torch.tensor(laps[name]) for name in LAP_FACTS}
    same |= {"tracks": laps["tracks"], "control_dt_s": laps["control_dt_s"]}
    return [
        {name: values[own].tolist() for name, values in facts.items()} | same
        for own in cars.cpu()
    ]


def test_spec(run: MindrRun, test: DrivingTest, policies: int) -> ExperimentSpec:
    """Describes the simulator of a test, with room for every policy's copy of the cars.

    Args:
        run: Settings that all policies share.
        test: Which cars drive where.
        policies: How many policies drive.
    """
    training, unseen = describe(run, test.plant or run.plant)
    tracks = (training if test.tracks == "training" else unseen).env.tracks
    env = replace(unseen.env, tracks=tracks, num_envs=test.cars * len(tracks) * policies)
    return replace(unseen, seed=unseen.seed if test.seed is None else test.seed, env=env)


def give_same_cars(sim: VectorDeepRacerEnv, cars_per_track: int, policies: int) -> torch.Tensor:
    """Restarts the simulator so that every policy gets the same cars and starts.

    A car's properties and start follow from its number on its track. The simulator numbers
    them 0, 1, 2, ...; here the numbers start again at 0 for every policy.

    Args:
        sim: The simulator from ``test_spec``.
        cars_per_track: Cars per track and policy.
        policies: How many policies drive.

    Returns:
        ``(policies, cars)`` numbers of the simulator's cars that each policy drives.
    """
    everyone = torch.arange(sim.num_envs, device=sim.device)
    sim.reset_scenarios()
    sim._scenario_slots = [slot % cars_per_track for slot in sim._scenario_slots]
    sim.reset_idx(everyone)
    sim._post_physics(everyone)
    blocks = everyone.view(-1, policies, cars_per_track)  # the cars of a track are neighbours
    return blocks.transpose(0, 1).flatten(1)
