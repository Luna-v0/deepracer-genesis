"""How much does it help to know a car's pull, and can the road itself tell it?"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from json import dumps
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from experiments.camera_motion_features import register
from experiments.car_steering import CarSteering
from experiments.delay_aware_pursuit import DelayAwarePursuit
from experiments.gyroscope import Gyroscope
from experiments.gyroscope import GyroscopeErrors
from experiments.gyroscope import GyroscopePursuit
from experiments.gyroscope import TurnMeter
from experiments.pull_estimate import InformedPursuit
from experiments.pull_estimate import OffsetIntegralPursuit
from experiments.pull_estimate import PullEstimatingPursuit
from experiments.pure_pursuit import build_test
from experiments.pure_pursuit import score
from experiments.turn_rate_loop import LoopGains
from experiments.turn_rate_loop import TurnRateLoop

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from experiments.learned_correction import Driver

INPUTS, CAR = "F-cam-lasting-sent4", "allDRwidedelay"
SPEEDS = (2.0, 1.5, 1.0)
GAINS = (1.25, 1.5, 1.75)
DELAYS_S = (0.12, 0.18, 0.24)
WAIT = 8  # decisions, about half a second
OUT = Path("logs/pull_estimate")
PARALLEL = 15


def true_pull(sim: VectorDeepRacerEnv) -> CarSteering:
    """Reads only the pull of every car from the simulator."""
    return CarSteering.with_pull(CarSteering.true_values(sim).pull_deg)


def today(rule: DelayAwarePursuit, sim: VectorDeepRacerEnv) -> list[Driver]:
    return [rule]


def offset_integral(rule: DelayAwarePursuit, sim: VectorDeepRacerEnv) -> list[Driver]:
    return [OffsetIntegralPursuit(rule, rate) for rate in (2.0, 6.0)]


def road_movement(rule: DelayAwarePursuit, sim: VectorDeepRacerEnv) -> list[Driver]:
    return [PullEstimatingPursuit(rule, weight, WAIT) for weight in (0.02, 0.06)]


def gyroscope(rule: DelayAwarePursuit, sim: VectorDeepRacerEnv) -> list[Driver]:
    sensor = Gyroscope(sim, GyroscopeErrors())
    return [
        GyroscopePursuit(rule=rule, least_weight=weight, wait=WAIT, turned=TurnMeter(sensor))
        for weight in (0.02, 0.06)
    ]


def turn_rate_loops(
    rule: DelayAwarePursuit, sim: VectorDeepRacerEnv, speed: Callable[[], torch.Tensor]
) -> list[Driver]:
    """Wraps one rule in a steering loop with each of the gains to try.

    Args:
        rule: The driver, and the model of our car.
        sim: The simulator in which they will drive.
        speed: What the loop takes for the cars' speeds in m/s.
    """
    sensor = Gyroscope(sim, GyroscopeErrors())
    return [
        TurnRateLoop(rule, rule, gains, TurnMeter(sensor), speed, WAIT)
        for gains in (LoopGains(now=0.0, lasting=0.1), LoopGains(now=0.3, lasting=0.1))
    ]


def turn_rate_loop(rule: DelayAwarePursuit, sim: VectorDeepRacerEnv) -> list[Driver]:
    assumed = torch.full((sim.num_envs,), rule.speed, device=sim.device)
    return turn_rate_loops(rule, sim, lambda: assumed)


def turn_rate_loop_true_speed(
    rule: DelayAwarePursuit, sim: VectorDeepRacerEnv
) -> list[Driver]:
    return turn_rate_loops(rule, sim, lambda: sim.v_forward)


def knows_pull(rule: DelayAwarePursuit, sim: VectorDeepRacerEnv) -> list[Driver]:
    return [InformedPursuit(rule, partial(true_pull, sim))]


def knows_steering(rule: DelayAwarePursuit, sim: VectorDeepRacerEnv) -> list[Driver]:
    return [InformedPursuit(rule, partial(CarSteering.true_values, sim))]


ARMS = {
    "today": today,
    "offset_integral": offset_integral,
    "road_movement": road_movement,
    "gyroscope": gyroscope,
    "turn_rate_loop": turn_rate_loop,
    "turn_rate_loop_true_speed": turn_rate_loop_true_speed,
    "knows_pull": knows_pull,
    "knows_steering": knows_steering,
}
Maker = Callable[[DelayAwarePursuit, "VectorDeepRacerEnv"], list["Driver"]]


def every_setting(make: Maker, speed: float, sim: VectorDeepRacerEnv) -> list[Driver]:
    """Lists new drivers with all settings, always in the same order.

    Args:
        make: Builds an arm's drivers around one rule.
        speed: Speed cap in m/s.
        sim: The simulator in which they will drive.
    """
    rules = [DelayAwarePursuit(1, gain, speed, delay) for gain, delay in product(GAINS, DELAYS_S)]
    return [driver for rule in rules for driver in make(rule, sim)]


def tune_and_score(arm: str, speed: float) -> str:
    """Picks an arm's best setting on the training tracks and scores it on the unseen ones."""
    register()
    make = ARMS[arm]
    sim = build_test(INPUTS, CAR, speed, "train")
    tuning = score(sim, every_setting(make, speed, sim))
    best = tuning.index(max(tuning))
    sim = build_test(INPUTS, CAR, speed, "held-out")
    driver = every_setting(make, speed, sim)[best]
    setting = str(driver)[:160]
    (unseen,) = score(sim, [driver])
    row = {"arm": arm, "speed": speed, "best": setting, "tuning": tuning, "unseen": unseen}
    (OUT / f"{arm}_{speed}.json").write_text(dumps(row, indent=1))
    return f"{speed} {arm}: training {max(tuning):.3f} unseen {unseen:.3f} {setting}"


def compare(arms: Sequence[str]) -> None:
    """Tunes and scores every arm at every speed, and prints each result as it comes.

    Args:
        arms: Names from ``ARMS``.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(PARALLEL, get_context("spawn")) as pool:
        for line in pool.map(tune_and_score, *zip(*product(arms, SPEEDS), strict=True)):
            print(line, flush=True)
    print("ALL END", flush=True)


if __name__ == "__main__":
    compare(tuple(ARMS))
