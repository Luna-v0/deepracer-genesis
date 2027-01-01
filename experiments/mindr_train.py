"""Train on a car without randomised dynamics: only random start and driving direction vary.

``ideal`` answers throttle at once; ``fixed`` has the real car's middle values, the same
for every car. Scores held-out and training tracks, then the full randomised car.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
from json import dumps
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

from deepracer_genesis.algorithms.rsl_rl import learn
from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg
from deepracer_genesis.seeding import seed_everything
from experiments.camera_motion_features import register
from experiments.campaign.cell import MODE_ITERATIONS
from experiments.campaign.cell import make_policy_env
from experiments.campaign.cell import specs
from experiments.campaign.jobs import S2D
from experiments.campaign.jobs import Job
from experiments.learned_correction import CORRECTION_SIZE
from experiments.learned_correction import CorrectedDriver
from experiments.learned_correction import CorrectionEnv
from experiments.learned_correction import OpenCorrectionEnv
from experiments.policy_protocol import STALLED_CODE
from experiments.sight_speed_pilot import first_laps
from experiments.steering_motor import MOTOR_PER_CAR
from experiments.steering_motor import give_steering_motors
from experiments.steering_motor import motor_factors
from experiments.true_critic import CRITIC_GROUP
from experiments.true_critic import TrueCriticEnv
from experiments.turnable_cars import keep_turnable_cars
from experiments.turnable_cars import turning_radii

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from deepracer_genesis.experiment.spec import ExperimentSpec
    from experiments.learned_correction import Driver
    from experiments.learned_correction import SimpleDriver
    from experiments.wrapped_env import WrappedEnv

STEERING = {
    "steer_curve_offset_deg": (0.0, 0.0),
    "steer_curve_left_gain": (1.0, 1.0),
    "steer_curve_right_gain": (1.0, 1.0),
    "throttle_mps_per_unit": (2.2, 2.2),
}
PLANTS = {
    "ideal": {
        **STEERING,
        "throttle_deadband_range": (0.0, 0.0),
        "throttle_accel_limit": None,
        "throttle_decel_limit": None,
        "throttle_start_delay_s": None,
    },
    "fixed": {
        **STEERING,
        "throttle_deadband_range": (0.34, 0.34),
        "throttle_accel_limit": (0.4, 0.4),
        "throttle_decel_limit": (1.1, 1.1),
        "throttle_start_delay_s": (0.6, 0.6),
    },
}

# One randomised piece at a time: each drops its keys from "fixed", so they keep the full DR range.
PIECES = {
    "pull": ("steer_curve_offset_deg",),
    "gain": ("steer_curve_left_gain", "steer_curve_right_gain"),
    "throttle": ("throttle_mps_per_unit", "throttle_deadband_range", "throttle_accel_limit",
                 "throttle_decel_limit", "throttle_start_delay_s"),
}
PLANTS |= {f"{name}DR": {k: v for k, v in PLANTS["fixed"].items() if k not in keys}
           for name, keys in PIECES.items()}
PLANTS["allDR"] = {}
DELAY = {"latency_ms": (30.0, 90.0)}  # calibration page placeholder
PLANTS["delayDR"] = {**PLANTS["fixed"], **DELAY}
PLANTS["allDRdelay"] = dict(DELAY)
WIDE_DELAY = {"latency_ms": (60.0, 180.0)}  # node on the car: 80 ms hoped after the fix, 176 before
PLANTS["allDRwidedelay"] = dict(WIDE_DELAY)
PLANTS["widedelayDR"] = {**PLANTS["fixed"], **WIDE_DELAY}
FRESH_SEED = 20261222
CLEAN, OFF_TRACK = 0, 1  # how a first lap can end, as ``first_laps`` codes it


@dataclass(frozen=True)
class Learning:
    """PPO settings that a run changes; None keeps the pilot's value.

    Attributes:
        learning_rate: Learning rate at the start.
        clip_param: How far an update may change the chance of an action.
        gamma: How much the next step's reward counts compared with this one's.
        lam: How far advantages look ahead: 0 is one step, 1 is to the end.
        desired_kl: Change per update that the learning rate aims at.
        value_loss_coef: Weight of the critic's error in the loss.
    """

    learning_rate: float | None = None
    clip_param: float | None = None
    gamma: float | None = None
    lam: float | None = None
    desired_kl: float | None = None
    value_loss_coef: float | None = None

    def chosen(self) -> dict[str, float]:
        """Lists the changed settings by the names that rsl-rl uses."""
        return {name: value for name, value in asdict(self).items() if value is not None}


@dataclass(frozen=True)
class MindrRun:
    """One training on a car with chosen randomness, plus its driving tests.

    Attributes:
        arm: Name of the policy's input set, for example "F-cam-noisy".
        plant: Key of ``PLANTS``: which car properties are random, for example "allDR".
        seed_index: Which training seed: 0-4 are the campaign's, 5-9 are extra.
        out: Folder that receives this run's own folder.
        speed: Speed cap in m/s.
        iterations: PPO iterations.
        entropy: Entropy bonus, or None for the pilot's value.
        init_std: Starting action spread, or None for the pilot's 1.0.
        load: Saved model to score instead of training one, or None.
        tests: Names from ``TESTS`` to run, or None for all.
        backend: Where physics and learning run: "cpu" or "gpu".
        true_critic: Whether PPO's critic sees the true car and road during training.
        max_radius_m: In training, redraw cars that turn wider than this, in metres; None
            keeps every car. The tests always keep every car.
        base: Simple driver that the policy only corrects, or None to learn the whole command.
        correction_size: With ``base``, how far a policy output of 1 moves a command.
        open_base: Whether the critic of ``true_critic`` also sees the commands and memory of
            ``base``, which then must be a ``RememberingDriver``.
        gru_size: Numbers that the policy can remember between decisions, or None for a
            policy without memory. The critic never gets a memory.
        learning: Changed PPO settings.
        steering_motor: In training, slowest and fastest steering motor, as factors on today's
            motor; None gives every car today's motor. The tests always use today's motor.
    """

    arm: str
    plant: str
    seed_index: int
    out: Path
    speed: float = 1.0
    iterations: int = MODE_ITERATIONS["full"]
    entropy: float | None = None
    init_std: float | None = None
    load: Path | None = None
    tests: Sequence[str] | None = None
    backend: str = "cpu"
    true_critic: bool = False
    max_radius_m: float | None = None
    base: SimpleDriver | None = None
    correction_size: float = CORRECTION_SIZE
    open_base: bool = False
    gru_size: int | None = None
    learning: Learning = Learning()
    steering_motor: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.plant not in PLANTS:
            raise ValueError(f"plant must be one of {sorted(PLANTS)}, got {self.plant!r}")

    @property
    def name(self) -> str:
        """Name of the run's folder, for example "F-cam-noisy_allDR_1.0_s0"."""
        return f"{self.arm}_{self.plant}_{self.speed}_s{self.seed_index}"

    @property
    def job(self) -> Job:
        """The campaign job with the same inputs, speed cap and seed."""
        out = self.out / self.name
        return Job(self.arm, self.speed, "A4", self.seed_index, out, protocol=S2D)


@dataclass(frozen=True)
class DrivingTest:
    """Which cars drive one lap where, after a training.

    Attributes:
        tracks: "unseen" or "training".
        cars: Cars per track.
        plant: Key of ``PLANTS``, or None for the training's own car.
        seed: Seed of the cars and starts, or None for the campaign's.
    """

    tracks: str
    cars: int
    plant: str | None = None
    seed: int | None = None


TESTS = {
    "held": DrivingTest("unseen", 32),
    "train": DrivingTest("training", 8),
    "held_full_dr": DrivingTest("unseen", 16, "allDR"),
    "held_fresh": DrivingTest("unseen", 64, seed=FRESH_SEED),
    "train_fresh": DrivingTest("training", 16, seed=FRESH_SEED),
    "held_full_dr_fresh": DrivingTest("unseen", 64, "allDR", FRESH_SEED),
    "held_full_dr_delay_fresh": DrivingTest("unseen", 64, "allDRdelay", FRESH_SEED),
    "held_full_dr_widedelay_fresh": DrivingTest("unseen", 64, "allDRwidedelay", FRESH_SEED),
}


def train_and_test(run: MindrRun) -> None:
    """Trains (or loads) one policy, runs its tests, and writes ``result.json``.

    Args:
        run: The run's settings.
    """
    register()
    torch.set_num_threads(1)
    out = run.out / run.name
    out.mkdir(parents=True, exist_ok=True)
    training, test = describe(run, run.plant)
    config = {"train": training.to_dict(), "evaluation": test.to_dict()}
    (out / "config.json").write_text(dumps(config, indent=1))
    cfg = ppo_settings(run, training)
    started = perf_counter()
    policy = trained_policy(run, training, cfg)
    result = {
        "train_s": perf_counter() - started,
        "iterations": run.iterations,
        "entropy_coef": cfg["algorithm"]["entropy_coef"],
        "init_std": cfg["actor"]["distribution_cfg"]["init_std"],
    }
    for name in run.tests or TESTS:
        result[name] = drive(run, TESTS[name], policy)
        print(f"DONE {run.name} {name} {summary(result[name])}", flush=True)
    (out / "result.json").write_text(dumps(result))


def describe(run: MindrRun, plant: str) -> tuple[ExperimentSpec, ExperimentSpec]:
    """Describes the training and the tests of a run.

    Args:
        run: The run's settings.
        plant: Key of ``PLANTS``: which car properties are random.

    Returns:
        The training's description, and the tests' with the unseen tracks.
    """
    training, test = (
        replace(
            spec,
            env=replace(spec.env, backend=run.backend, wheel_speeds="rolling"),
            action_dr=replace(spec.action_dr, **PLANTS[plant]),
        )
        for spec in specs(run.job, "full")
    )
    return training, test


def ppo_settings(run: MindrRun, training: ExperimentSpec) -> dict:
    """Builds rsl-rl's settings.

    Args:
        run: The run's settings.
        training: The training's description from ``describe``.

    Returns:
        The settings that ``OnPolicyRunner`` takes.
    """
    cfg = spec_to_train_cfg(training)
    cfg.update(logger="tensorboard", save_interval=run.iterations + 1)
    cfg["algorithm"].update(run.learning.chosen())
    if run.entropy is not None:
        cfg["algorithm"]["entropy_coef"] = run.entropy
    if run.init_std is not None:
        cfg["actor"]["distribution_cfg"]["init_std"] = run.init_std
    if run.gru_size is not None:
        cfg["actor"].update(class_name="RNNModel", rnn_type="gru", rnn_hidden_dim=run.gru_size)
    if run.true_critic:
        cfg["obs_groups"]["critic"] = [*cfg["obs_groups"]["critic"], CRITIC_GROUP]
    return cfg


def trained_policy(run: MindrRun, training: ExperimentSpec, cfg: dict) -> Driver:
    """Trains the policy, or loads it when the run names a saved one.

    Args:
        run: The run's settings.
        training: The training's description from ``describe``.
        cfg: The settings from ``ppo_settings``.

    Returns:
        What drives the car in the tests, with the simple driver included if there is one.
    """
    seed_everything(training.seed)
    sim = training_sim(run, training)
    out = run.out / run.name
    runner = OnPolicyRunner(sim, cfg, str(out), device=str(sim.device))
    if run.load:
        runner.load(str(run.load), map_location=str(sim.device))
    else:
        learn(runner, num_learning_iterations=run.iterations, init_at_random_ep_len=False)
        runner.save(str(out / "model.pt"))
    policy = runner.get_inference_policy(device=str(sim.device))
    if run.base is None:
        return policy
    return CorrectedDriver(run.base, policy, run.correction_size)


def training_sim(
    run: MindrRun, training: ExperimentSpec
) -> VectorDeepRacerEnv | WrappedEnv:
    """Builds the simulator that PPO trains in.

    Args:
        run: The run's settings.
        training: The training's description from ``describe``.
    """
    if run.steering_motor is not None:
        batched = replace(training.obs_dr, physics=MOTOR_PER_CAR)
        training = replace(training, obs_dr=batched)
    sim = make_policy_env(training, run.job)
    if run.steering_motor is not None:
        factors = motor_factors(sim.num_envs, *run.steering_motor, seed=training.seed)
        give_steering_motors(sim, factors)
    if run.max_radius_m is not None:
        keep_turnable_cars(sim, run.max_radius_m)
    if run.true_critic:
        sim = TrueCriticEnv(sim, run.job.layout)
    if run.base is not None:
        correction = OpenCorrectionEnv if run.open_base else CorrectionEnv
        sim = correction(sim, run.base, run.correction_size)
    return sim


def drive(run: MindrRun, test: DrivingTest, policy: Driver) -> dict:
    """Drives one first lap per car.

    Args:
        run: The run's settings.
        test: Which cars drive where, for example ``TESTS["held_fresh"]``.
        policy: What drives, from ``trained_policy``.

    Returns:
        How each lap ended, how far and how long it was, and its track, direction and car.
    """
    training, unseen = describe(run, test.plant or run.plant)
    tracks = (training if test.tracks == "training" else unseen).env.tracks
    spec = replace(
        unseen,
        seed=unseen.seed if test.seed is None else test.seed,
        env=replace(unseen.env, tracks=tracks, num_envs=test.cars * len(tracks)),
    )
    sim = make_policy_env(spec, run.job, per_track_limit=True)
    direction = [scenario.direction for scenario in sim.scenarios.entries]
    radii = turning_radii(sim, range(sim.num_envs))
    policy.reset()  # a memory must not carry over from the training or the test before
    laps = first_laps(sim, policy)
    kept = (
        "terminal", "lap_fraction", "track_index", "tracks", "active_steps",
        "forward_speed_sum", "control_dt_s",
    )
    facts = {key: laps[key] for key in kept}
    return {**facts, "direction": direction, "turning_radius_m": radii}


def summary(laps: dict) -> str:
    """Puts the result of one test in one line.

    Args:
        laps: The result from ``drive``.
    """
    ends = np.array(laps["terminal"])
    off, stall = np.sum(ends == OFF_TRACK), np.sum(ends == STALLED_CODE)
    failed = Counter(
        laps["tracks"][track]
        for track, end in zip(laps["track_index"], ends, strict=True)
        if end != CLEAN
    )
    return (
        f"clean {np.mean(ends == CLEAN):.3f} off {off} stall {stall} "
        f"other {np.sum(ends != CLEAN) - off - stall} of {len(ends)} | "
        f"directions {dict(Counter(laps['direction']))} | failed {dict(failed)}"
    )
