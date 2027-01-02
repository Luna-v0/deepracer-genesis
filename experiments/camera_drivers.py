"""Drivers that turn pictures and sent commands into commands with one network.

Two ways to learn: by reward (end-to-end, PPO), or by copying a teacher that sees exact road
values (distilled). Car, reward, tracks and starts are those of ``mindr_train``.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from dataclasses import replace
from functools import partial
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from rsl_rl.models import MLPModel
from rsl_rl.runners import DistillationRunner
from rsl_rl.runners import OnPolicyRunner
from torch.optim import Adam

from deepracer_genesis.experiment import AsymmetricCameraPolicy
from deepracer_genesis.experiment import CameraEnvironment
from deepracer_genesis.experiment.rsl_backend import distill_train_cfg
from deepracer_genesis.seeding import seed_everything
from experiments.camera_chain import camera_model
from experiments.camera_chain import named_camera
from experiments.camera_chain import tilt_setting_deg
from experiments.camera_motion_features import CAMPAIGN_SEEDS
from experiments.camera_motion_features import EXTRA_SEEDS
from experiments.camera_networks import CAMERA
from experiments.camera_networks import ByteCnnModel
from experiments.camera_networks import FirstReader
from experiments.camera_networks import SecondReader
from experiments.driver_inputs import COMMAND_SIZE
from experiments.driver_inputs import MOTION
from experiments.driver_inputs import SENT_COMMANDS
from experiments.driver_inputs import driver_sees
from experiments.driver_inputs import with_driver_inputs
from experiments.end_angle_cars import give_new_cars
from experiments.mindr_train import MindrRun
from experiments.mindr_train import describe
from experiments.mindr_train import ppo_settings
from experiments.motion_sensor import MotionErrors
from experiments.road_reward import standard_reward
from experiments.shared_camera_training import own_cars
from experiments.shared_training import OwnCars
from experiments.sight_speed_pilot import make_sim
from experiments.three_ways.stopping import StopRule
from experiments.true_critic import CRITIC_GROUP

if TYPE_CHECKING:
    from rsl_rl.algorithms import PPO
    from rsl_rl.algorithms import Distillation
    from tensordict import TensorDict

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from deepracer_genesis.experiment.spec import ExperimentSpec
    from experiments.named_sets.settings import CameraRanges
    from experiments.wrapped_env import WrappedEnv

SEEDS = (*CAMPAIGN_SEEDS, *EXTRA_SEEDS)  # the same list as the drivers with road values
STEPS_PER_ROUND = 24  # rsl-rl's rollout length in every study here
PICTURE = (160, 120)
DRAWN_LARGER = 2.0  # drawn at 320x240 and averaged, like the pictures of the two-part driver
# The layers of camera_only_k4_e2e.
CNN = {
    "channels": (32, 64, 64, 64),
    "kernels": (5, 3, 3, 3),
    "strides": (2, 2, 2, 2),
}
MLP = {"hidden": (256, 256), "activation": "relu"}  # also the network of the state policies
ENTROPY = 0.001  # this and the spread are those of the state policies (configs/oracle.py)
INIT_STD = 0.2
# Distillation: one CNN step per this many driving steps. The old recipe used 24, which gives
# only one step per round for the same computing time.
STEPS_PER_COPY = 6
LIBRARY_CNN_STEPS = 2
CHECK_SEED = 20261225  # starts of the short check; the full tests use other seeds


@dataclass(frozen=True)
class Teacher:
    """A trained policy with exact road values.

    Attributes:
        file: What rsl-rl saved.
        arm: Its input set, for example "F-cam".
        least_clean: Share of clean laps, from 0 to 1, that it must reach in the short check of
            47 laps before anyone copies it. Below that it probably reads wrong inputs.
    """

    file: Path
    arm: str
    least_clean: float = 0.9


@dataclass(frozen=True)
class CameraPolicy:
    """One of the policies that train together.

    Attributes:
        name: Name of its folder.
        seed_index: Which seed gives its first weights: 0-4 are the campaign's, 5 and up are extra.
        cnn_steps: Adam steps of the CNN per learning step. 2 is what rsl-rl does when actor
            and critic share the CNN, because it lists the CNN twice; all other cases are 1.
        fixed_rate: By reward: a learning rate that never changes, or None for rsl-rl's own
            rule, which follows how much each update changes the policy.
        teacher_file: Its own teacher, with the inputs of the run's ``teacher``; None for the
            file of that one.
        settings: rsl-rl's settings for its networks and its learning; None builds them from
            the run. Policies that copy may have different ones and still train together.
    """

    name: str
    seed_index: int
    cnn_steps: int = 1
    fixed_rate: float | None = None
    teacher_file: Path | None = None
    settings: dict | None = None


@dataclass(frozen=True)
class CameraDriverRun:
    """Camera policies that train in one simulator.

    Attributes:
        policies: The policies.
        out: Folder for the results.
        teacher: Whom the policies copy; None to learn by reward.
        critic_sees_pictures: By reward: whether the critic also reads the pictures, through the
            actor's CNN. It always gets the sent commands and the true values.
        cnn_activation: What follows every CNN layer: "relu", or "elu", which can still learn
            where relu gives only zeros.
        spread_learns: By reward: whether the training may change how much the actions vary; else
            the spread stays ``INIT_STD``.
        plant: Key of ``PLANTS``: which car properties are random.
        vary_camera: Whether every car gets its own lens, camera height and tilt, as in the
            picture tests of the two-part driver; else all have our car's camera.
        camera: The cameras of a named set, at their true height and tilt. None is the camera of
            the older studies, which sits 2.7 cm too low (P38).
        motion_sensor: Error sizes of a gyroscope and accelerometer whose last ten readings the
            driver (and by reward the critic) also gets; None leaves the sensor out.
        standard_reward: By reward: whether driving is paid as in all runs since 26 Dec; else as
            before (metres driven, in any direction).
        least_spread: By reward: the spread of both commands, which go from -1 to 1, cannot fall
            below this; None is no floor.
        actor_rate_share: By reward: the actor's learning rate as a part of the critic's. rsl-rl's
            rule finds one rate for both and never goes below 1e-5; with 0.1 the actor can go
            down to 1e-6.
        speed: Speed cap in m/s.
        cars: Cars of each policy.
        steps: Driving steps of each policy.
        check_every: Driving steps between two saves, each with a short driving test.
        tests: Names from ``TESTS`` for the end.
        backend: "gpu", or "cpu" for a small check (another, slower renderer).
        tracks: Training tracks, or None for all 47.
        check_seeds: Every short check drives one lap per track and policy for each of them.
        stop: When a policy counts as finished before ``steps``; the run ends with its last
            policy. None trains to the end. With a rule, the network of every part is kept.
        spec: The whole description of car, cameras, reward and network. None builds it from
            the fields above; with it, ``speed`` and ``tracks`` must say the same as it does.
    """

    policies: tuple[CameraPolicy, ...]
    out: Path
    teacher: Teacher | None = None
    critic_sees_pictures: bool = True
    cnn_activation: str = "relu"
    spread_learns: bool = True
    plant: str = "fixed"
    vary_camera: bool = False
    camera: CameraRanges | None = None
    motion_sensor: MotionErrors | None = None
    standard_reward: bool = False
    least_spread: float | None = None
    actor_rate_share: float = 1.0
    speed: float = 1.0
    cars: int = 64
    steps: int = 15_000_000
    check_every: int = 1_000_000
    tests: tuple[str, ...] = ("train_fresh", "held_fresh")
    backend: str = "gpu"
    tracks: tuple[str, ...] | None = None
    check_seeds: tuple[int, ...] = (CHECK_SEED,)
    stop: StopRule | None = None
    spec: ExperimentSpec | None = None

    def __post_init__(self) -> None:
        if self.spec is not None and self.speed != self.spec.env.max_speed:
            raise ValueError("The run and its description have different speed limits")
        if len({policy.name for policy in self.policies}) < len(self.policies):
            raise ValueError("Every policy needs its own name")
        if self.camera is not None and self.vary_camera:
            raise ValueError("The set decides whether the camera varies, not vary_camera")
        shared_cnn = self.teacher is None and self.critic_sees_pictures
        allowed = (1, LIBRARY_CNN_STEPS) if shared_cnn else (1,)
        if any(policy.cnn_steps not in allowed for policy in self.policies):
            raise ValueError(f"Here the CNN can only make {allowed} steps per learning step")
        if shared_cnn and self.actor_rate_share != 1.0:
            raise ValueError("A CNN that actor and critic share cannot have two learning rates")

    @property
    def parts(self) -> int:
        """How many times the training is saved."""
        return round(self.steps / self.check_every)

    @property
    def rounds_per_part(self) -> int:
        """Rounds of driving and learning between two saves."""
        return max(1, round(self.check_every / self.steps_per_round))

    @property
    def steps_per_round(self) -> int:
        """Driving steps of one policy in one round."""
        return STEPS_PER_ROUND * self.cars

    @property
    def state_run(self) -> MindrRun:
        """The state policy with the same car, speed cap, reward and PPO settings."""
        arm = self.teacher.arm if self.teacher else "F-cam"
        return MindrRun(arm, self.plant, 0, self.out, speed=self.speed, entropy=ENTROPY,
                        init_std=INIT_STD, backend=self.backend)


def training_spec(run: CameraDriverRun) -> ExperimentSpec:
    """Describes the training simulator.

    Args:
        run: The run's settings.
    """
    cars = run.cars * len(run.policies)
    if run.spec is not None:
        env = replace(run.spec.env, num_envs=cars, tracks=run.tracks or run.spec.env.tracks)
        return replace(run.spec, env=env)
    training, _ = describe(run.state_run, run.plant)
    env = replace(training.env, num_envs=cars, tracks=run.tracks or training.env.tracks)
    if run.standard_reward:
        env = replace(env, reward=standard_reward)
    return with_pictures(
        replace(training, env=env), run.cnn_activation, run.vary_camera, run.camera
    )


def with_pictures(
    spec: ExperimentSpec,
    cnn_activation: str,
    vary_camera: bool = False,
    camera: CameraRanges | None = None,
) -> ExperimentSpec:
    """Gives the cars of a state policy the camera of our car and a policy that reads it.

    Args:
        spec: Description from ``mindr_train.describe``, with its final tracks and cars.
        cnn_activation: What follows every CNN layer.
        vary_camera: Whether every car gets its own lens, camera height and tilt.
        camera: See ``CameraDriverRun``.
    """
    lens = camera_model(vary=vary_camera) if camera is None else named_camera(camera)
    seeing = (
        CameraEnvironment(
            render="madrona", backend=spec.env.backend, resolution=PICTURE, fov=82.0,
            camera_tilt_deg=tilt_setting_deg(camera), frame_stack=4,
        )
        >> replace(lens, car_lens=lens.car_lens | {"render_scale": DRAWN_LARGER})
        >> AsymmetricCameraPolicy(cnn=CNN | {"activation": cnn_activation}, mlp=MLP)
    ).build()
    env = replace(
        spec.env,
        modality=seeing.env.modality,
        render=seeing.env.render,
        resolution=seeing.env.resolution,
        fov=seeing.env.fov,
        camera_tilt_deg=seeing.env.camera_tilt_deg,
        frame_stack=seeing.env.frame_stack,
    )
    return replace(spec, env=env, obs_dr=seeing.obs_dr, policy=seeing.policy)


def camera_sim(
    spec: ExperimentSpec, motion_sensor: MotionErrors | None = None
) -> VectorDeepRacerEnv:
    """Builds the simulator of the policy studies with the inputs of ``driver_sees``.

    Args:
        spec: Description from ``with_pictures``.
        motion_sensor: Errors of a gyroscope and accelerometer, or None without them.
    """
    adapt = partial(with_driver_inputs, motion_sensor=motion_sensor)
    sim = make_sim(spec, spec.seed, cap_wheel_speed=True, adapt_env=adapt)
    give_new_cars(sim, spec)
    return sim


def reward_settings(run: CameraDriverRun, spec: ExperimentSpec, policy: CameraPolicy) -> dict:
    """Builds rsl-rl's settings for one policy that learns by reward.

    Args:
        run: The run's settings.
        spec: The training's description.
        policy: Says whether its learning rate is fixed.
    """
    settings = ppo_settings(run.state_run, spec)
    settings["actor"].update(class_name=FirstReader, obs_normalization=True)
    settings["critic"].update(class_name=SecondReader, obs_normalization=True)
    settings["actor"]["distribution_cfg"]["learn_std"] = run.spread_learns
    if policy.fixed_rate is not None:
        settings["algorithm"].update(schedule="fixed", learning_rate=policy.fixed_rate)
    values = [SENT_COMMANDS, CRITIC_GROUP]
    if run.motion_sensor is not None:
        values.append(MOTION)
    actor = list(driver_sees(run.motion_sensor))
    settings["obs_groups"] = {"actor": actor, "critic": [CAMERA, *values]}
    if not run.critic_sees_pictures:
        settings["obs_groups"]["critic"] = values
        settings["critic"]["class_name"] = MLPModel
        del settings["critic"]["cnn_cfg"]
        settings["algorithm"]["share_cnn_encoders"] = False
    return settings


def copy_settings(spec: ExperimentSpec, motion_sensor: MotionErrors | None = None) -> dict:
    """Builds rsl-rl's settings for copying a teacher: the student drives, the teacher labels.

    Args:
        spec: The training's description.
        motion_sensor: Errors of the student's gyroscope and accelerometer, or None.
    """
    settings = distill_train_cfg(
        spec, gradient_length=STEPS_PER_COPY, student_keys=driver_sees(motion_sensor)
    )
    settings["student"].update(class_name=ByteCnnModel, obs_normalization=True)
    settings["teacher"].update(hidden_dims=list(MLP["hidden"]), activation=MLP["activation"])
    return settings


def new_algorithms(
    run: CameraDriverRun, spec: ExperimentSpec, sim: VectorDeepRacerEnv | WrappedEnv
) -> list[PPO | Distillation]:
    """Builds the networks and the learning of every policy.

    Args:
        run: The run's settings.
        spec: The training's description.
        sim: The shared simulator with byte pictures.
    """
    algorithms = []
    for place, policy in enumerate(run.policies):
        seed_everything(SEEDS[policy.seed_index])
        cars = OwnCars(sim, own_cars(place, len(run.policies)))
        build = new_copier if run.teacher else new_ppo
        algorithm = build(run, spec, cars, policy)
        algorithm.train_mode()
        algorithms.append(algorithm)
    return algorithms


def new_ppo(
    run: CameraDriverRun, spec: ExperimentSpec, cars: OwnCars, policy: CameraPolicy
) -> PPO:
    """Builds one policy that learns by reward.

    Args:
        run: The run's settings.
        spec: The training's description.
        cars: The policy's cars.
        policy: Says how often its CNN steps, and whether its learning rate is fixed.
    """
    settings = policy.settings or reward_settings(run, spec, policy)
    ppo = OnPolicyRunner(cars, deepcopy(settings), device=str(cars.device)).alg
    if run.critic_sees_pictures and policy.cnn_steps == 1:
        list_weights_once(ppo)
    if run.actor_rate_share != 1.0:
        slow_the_actor(ppo, run.actor_rate_share)
    if run.least_spread is not None:
        keep_spread(ppo, run.least_spread)
    return ppo


def slow_the_actor(ppo: PPO, share: float) -> None:
    """Gives the actor a smaller learning rate than the critic.

    Args:
        ppo: Untrained learning whose actor and critic share no weights.
        share: The actor's rate as a part of the critic's.
    """
    groups = [{"params": list(network.parameters())} for network in (ppo.actor, ppo.critic)]
    ppo.optimizer = Adam(groups, lr=ppo.learning_rate)

    def set_rate(*_: object) -> None:
        # rsl-rl writes its one rate into both groups before every step.
        ppo.optimizer.param_groups[0]["lr"] = share * ppo.learning_rate

    ppo.optimizer.register_step_pre_hook(set_rate)


def keep_spread(ppo: PPO, least: float) -> None:
    """Lifts the spread of the commands back to a floor after every step of the optimizer.

    Args:
        ppo: Learning by reward, with its final optimizer.
        least: The smallest spread; the commands go from -1 to 1.
    """
    spread = ppo.actor.distribution.std_param

    def lift(*_: object) -> None:
        # Moves the weight itself: a limit only where it is read would stop its gradient.
        with torch.no_grad():
            spread.clamp_(min=least)

    ppo.optimizer.register_step_post_hook(lift)


def list_weights_once(ppo: PPO) -> None:
    """Replaces rsl-rl's optimizer, which moves a shared CNN twice, by one that does it once.

    Args:
        ppo: Untrained learning whose actor and critic share a CNN.
    """
    weights = dict.fromkeys(chain(ppo.actor.parameters(), ppo.critic.parameters()))
    ppo.optimizer = Adam(list(weights), lr=ppo.learning_rate)


def new_copier(
    run: CameraDriverRun, spec: ExperimentSpec, cars: OwnCars, policy: CameraPolicy
) -> Distillation:
    """Builds one policy that copies the teacher.

    Args:
        run: The run's settings, with a teacher.
        spec: The training's description.
        cars: The policy's cars.
        policy: May have its own teacher.
    """
    settings = policy.settings or copy_settings(spec, run.motion_sensor)
    copier = DistillationRunner(cars, deepcopy(settings), device=str(cars.device)).alg
    file = policy.teacher_file or run.teacher.file
    saved = torch.load(file, map_location=cars.device, weights_only=True)
    copier.load(saved, {"teacher": True}, strict=True)
    return copier


def saved_driver(
    file: Path,
    spec: ExperimentSpec,
    seen: TensorDict,
    motion_sensor: MotionErrors | None = None,
) -> ByteCnnModel:
    """Loads the driving network of a trained policy.

    Args:
        file: The policy's ``model.pt``.
        spec: A description from ``with_pictures``.
        seen: What some cars see, for the sizes of the inputs.
        motion_sensor: Errors of its gyroscope and accelerometer, or None without them.
    """
    settings = copy_settings(spec, motion_sensor)["student"]
    del settings["class_name"]
    groups = {"driver": list(driver_sees(motion_sensor))}
    network = ByteCnnModel(seen, groups, "driver", COMMAND_SIZE, **settings).to(seen.device)
    saved = torch.load(file, map_location=seen.device, weights_only=True)
    network.load_state_dict(saved["actor_state_dict"])
    return network
