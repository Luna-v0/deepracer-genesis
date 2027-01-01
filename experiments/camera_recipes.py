"""The two ways to train a driver from pictures, as in deepracer-studies.

``END_TO_END`` copies camera_only_k4_e2e (K4b); ``DISTILLATION`` copies scripts/dr_distill.
Rewards are the library's defaults: they change what is learned, not how long it takes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rsl_rl.runners import DistillationRunner
from rsl_rl.runners import OnPolicyRunner

from deepracer_genesis.datasets import ORIGINAL_TRACKS
from deepracer_genesis.datasets import PRINTED_TRACKS
from deepracer_genesis.experiment import PPO
from deepracer_genesis.experiment import AsymmetricCameraPolicy
from deepracer_genesis.experiment import CameraEnvironment
from deepracer_genesis.experiment import DomainRandomizationActions
from deepracer_genesis.experiment import DomainRandomizationCamera
from deepracer_genesis.experiment import DomainRandomizationPhysics
from deepracer_genesis.experiment import DomainRandomizationTrackAppearance
from deepracer_genesis.experiment import build_folds
from deepracer_genesis.experiment.rsl_backend import distill_train_cfg
from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg
from experiments.camera_networks import ByteCnnModel
from experiments.camera_networks import FirstReader
from experiments.camera_networks import SecondReader

if TYPE_CHECKING:
    from deepracer_genesis.experiment.spec import ExperimentSpec

SEED = 503057950  # K4b's
CONTROL_DT_S = 0.07
RESOLUTION = (160, 120)
POOL = tuple(track for track in ORIGINAL_TRACKS if track not in PRINTED_TRACKS)
K4_TRACKS = tuple(track for track in POOL if track not in build_folds(POOL, 5, 0)[0])
DISTILL_TRACKS = (
    "reinvent_base", "Oval_track", "Mexico_track", "China_track", "reInvent2019_track",
    "2022_summit_speedway", "caecer_loop",
)


@dataclass(frozen=True)
class Recipe:
    """One way to train from pictures.

    Attributes:
        name: Name in the results.
        spec: Builds the experiment for a number of cars.
        settings: Turns the experiment into rsl-rl's settings.
        small_networks: Network class per rsl-rl role, for byte pictures.
        runner: The rsl-rl class that builds the networks and the learning.
        needs_teacher: Whether the policies copy a trained one.
    """

    name: str
    spec: Callable[[int], ExperimentSpec]
    settings: Callable[[ExperimentSpec], dict]
    small_networks: dict[str, type[ByteCnnModel]]
    runner: type[OnPolicyRunner]
    needs_teacher: bool = False

    def small_settings(self, spec: ExperimentSpec) -> dict:
        """Gives rsl-rl's settings with the networks for byte pictures.

        Args:
            spec: The experiment.
        """
        settings = self.settings(spec)
        for role, network in self.small_networks.items():
            settings[role]["class_name"] = network
        return settings


def end_to_end_spec(cars: int) -> ExperimentSpec:
    """K4b: four pictures, a CNN of four layers, 6 x 8 learning steps per round.

    Args:
        cars: Cars in the simulator.
    """
    cnn = {
        "channels": (32, 64, 64, 64),
        "kernels": (5, 3, 3, 3),
        "strides": (2, 2, 2, 2),
        "activation": "relu",
    }
    pipeline = (
        CameraEnvironment(
            render="madrona", resolution=RESOLUTION, fov=52.0, camera_tilt_deg=12.3,
            frame_stack=4, lookahead_k=10, num_envs=cars, tracks=K4_TRACKS,
            random_start=True, random_direction=0.5, control_dt_s=CONTROL_DT_S,
        )
        >> AsymmetricCameraPolicy(
            actor_keys=("camera",), critic_keys=("camera", "state"), cnn=cnn,
            mlp={"hidden": (256, 256), "activation": "relu"},
        )
        >> PPO(
            lr=2.489930946898371e-4, entropy_coef=4.6109949355929575e-3, epochs=6,
            minibatches=8, clip=0.21731100810039858, horizon_s=5.6136076611515335,
            lam_horizon_s=0.30997976331699006,
        )
    )
    return pipeline.build(seed=SEED)


def distillation_spec(cars: int) -> ExperimentSpec:
    """car_timing_fs2: two pictures, varied colours, camera and commands.

    Args:
        cars: Cars in the simulator.
    """
    pipeline = (
        CameraEnvironment(
            render="madrona", resolution=RESOLUTION, fov=90.0, camera_tilt_deg=15.0,
            frame_stack=2, num_envs=cars, tracks=DISTILL_TRACKS, random_direction=True,
            control_dt_s=CONTROL_DT_S, frame_interval_s=CONTROL_DT_S,
        )
        >> DomainRandomizationTrackAppearance(strength=0.6)
        >> DomainRandomizationCamera(
            brightness=(0.7, 1.3), hue=0.05, blur=0.3,
            camera_jitter={"pitch_deg": 10.0, "pos_m": 0.005, "fov_deg": (50.0, 90.0)},
        )
        >> DomainRandomizationPhysics()
        >> AsymmetricCameraPolicy(
            actor_keys=("camera",), critic_keys=("camera", "state"),
            distribution={"std_range": (0.1, 1.0)},
        )
        >> DomainRandomizationActions(
            steer_noise=0.02, speed_noise=0.05, latency_ms=(30.0, 90.0),
            latency_jitter_ms=10.0, decision_drop=0.05,
        )
        >> PPO()
    )
    return pipeline.build(seed=0)


END_TO_END = Recipe(
    "end-to-end", end_to_end_spec, spec_to_train_cfg,
    {"actor": FirstReader, "critic": SecondReader}, OnPolicyRunner,
)
DISTILLATION = Recipe(
    "distillation", distillation_spec, distill_train_cfg,
    {"student": ByteCnnModel}, DistillationRunner, needs_teacher=True,
)
