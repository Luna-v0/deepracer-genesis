"""The trainings of the three ways, one policy per seed."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from experiments.camera_drivers import CameraDriverRun
from experiments.camera_drivers import CameraPolicy
from experiments.camera_drivers import Teacher
from experiments.named_sets.runs import NamedRun
from experiments.named_sets.runs import car_name
from experiments.named_sets.settings import LEAST_SPREAD
from experiments.named_sets.settings import LONG_UPDATES
from experiments.named_sets.settings import REWARD
from experiments.speed_step.inputs import policy_runs
from experiments.speed_step.settings import SMALLER
from experiments.teacher_copying import BLIND
from experiments.three_ways.settings import BY_REWARD
from experiments.three_ways.settings import CHECK_SEEDS
from experiments.three_ways.settings import COPY
from experiments.three_ways.settings import LIMIT
from experiments.three_ways.settings import MOST_STEPS
from experiments.three_ways.settings import OUT
from experiments.three_ways.settings import POLICIES
from experiments.three_ways.settings import RANDOM_SET
from experiments.three_ways.settings import STEPS_PER_CHECK
from experiments.three_ways.settings import STOP
from experiments.three_ways.settings import TEACHERS

# As ``more_cars`` of reward_pictures (28 Dec): 256 cars and an actor ten times slower.
MANY_CARS, FEW_CARS = 256, 64
SLOW_ACTOR = 0.1
ENTROPY, INIT_STD = 0.001, 0.2


def camera_run(policies: Sequence[CameraPolicy], out: Path, cars: int) -> CameraDriverRun:
    """Describes a training from pictures with everything that both ways share.

    Args:
        policies: Who trains together.
        out: Folder of the run.
        cars: Cars of each policy.
    """
    return CameraDriverRun(
        policies=tuple(policies),
        out=out,
        critic_sees_pictures=False,
        cnn_activation="elu",
        plant=car_name(RANDOM_SET),
        camera=RANDOM_SET.camera,
        standard_reward=True,
        speed=LIMIT,
        cars=cars,
        steps=MOST_STEPS,
        check_every=STEPS_PER_CHECK,
        tests=(),
        check_seeds=CHECK_SEEDS,
        stop=STOP,
    )


def by_reward(seed: int) -> CameraDriverRun:
    """Describes the end-to-end training of one seed, which fills an 8 GB card by itself."""
    name = f"{BY_REWARD}_s{seed}"
    run = camera_run([CameraPolicy(name, seed)], OUT / name, MANY_CARS)
    return CameraDriverRun(**vars(run) | {"least_spread": LEAST_SPREAD,
                                          "actor_rate_share": SLOW_ACTOR})


def teacher_runs(seeds: Sequence[int]) -> list[NamedRun]:
    """Lists the blind oracles: exact road up to 9 m, no picture; one for every student."""
    return [
        NamedRun(BLIND, car_name(RANDOM_SET), seed, TEACHERS, speed=LIMIT, entropy=ENTROPY,
                 init_std=INIT_STD, tests=("train_fresh",), backend="gpu", true_critic=True,
                 reward=REWARD, iterations=LONG_UPDATES, least_spread=LEAST_SPREAD)
        for seed in seeds
    ]


def copying(seeds: Sequence[int]) -> CameraDriverRun:
    """Describes students that train together; each copies the teacher with its own number.

    Args:
        seeds: Up to four fit into 8 GB.
    """
    files = [run.out / run.name / "model.pt" for run in teacher_runs(seeds)]
    policies = [
        CameraPolicy(f"{COPY}_s{seed}", seed, teacher_file=file)
        for seed, file in zip(seeds, files, strict=True)
    ]
    out = OUT / f"{COPY}_s{seeds[0]}-{seeds[-1]}"
    run = camera_run(policies, out, FEW_CARS)
    return CameraDriverRun(**vars(run) | {"teacher": Teacher(files[0], arm=BLIND)})


def two_part_policies(seeds: Sequence[int]) -> list[NamedRun]:
    """Lists the second halves of the two-part drivers: the recipe of 28 Dec for "shape"."""
    return [
        NamedRun(**vars(run) | {"out": POLICIES})
        for run in policy_runs(RANDOM_SET, SMALLER, seeds)
    ]
