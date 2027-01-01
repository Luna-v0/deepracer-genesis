"""Turns a chain of stages into what the pilot's trainings take.

The simulator is built from the chain's own description, so what the owner reads is what runs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from types import FunctionType
from typing import TypeVar

from deepracer_genesis.campaign.training import checked
from deepracer_genesis.experiment import PPO
from deepracer_genesis.experiment import CameraEnvironment
from deepracer_genesis.experiment import DomainRandomizationActions
from deepracer_genesis.experiment import DomainRandomizationCamera
from deepracer_genesis.experiment import EvalConfig
from deepracer_genesis.experiment import ExperimentSpec
from deepracer_genesis.experiment import FeatureEnvironment
from deepracer_genesis.experiment import ObsDRSpec
from deepracer_genesis.experiment import Pipeline
from deepracer_genesis.experiment import RewardShaping
from deepracer_genesis.experiment import Stage
from experiments.camera_drivers import SEEDS
from experiments.camera_drivers import STEPS_PER_ROUND
from experiments.campaign_ways.stages import CommandSpread
from experiments.campaign_ways.stages import CopyTeacher
from experiments.campaign_ways.stages import DomainRandomizationStart
from experiments.campaign_ways.stages import DriverPolicy
from experiments.campaign_ways.stages import LearnFromPictures
from experiments.campaign_ways.stages import ReadRoad
from experiments.campaign_ways.stages import RecordedPictures
from experiments.campaign_ways.stages import RoadReader
from experiments.campaign_ways.stages import SentCommands
from experiments.campaign_ways.stages import SlowerActor
from experiments.waypoint_policy_features import FEATURE_ARMS

AnyStage = TypeVar("AnyStage", bound=Stage)

PICTURES_AND_COMMANDS = ("camera", "sent_commands")
ROAD_AND_COMMANDS = ("road_values", "sent_commands")
TRUTH_AND_COMMANDS = ("sent_commands", "true_values")
# "state" is what the chain's own feature set gives, for example that of the teacher.
STATE_ONLY, STATE_AND_TRUTH = ("state",), ("state", "true_values")
ROAD_COMMANDS_AND_TRUTH = (*ROAD_AND_COMMANDS, "true_values")

UNREAD = "F-cam"
LAYOUT = "A4"  # which places of the road the critic's true values hold

CAR_AND_REWARD = (DomainRandomizationStart, DomainRandomizationActions, RewardShaping)
CAMERA_CAR = (CameraEnvironment, DomainRandomizationCamera, *CAR_AND_REWARD, SentCommands)
BY_REWARD = (DriverPolicy, PPO, CommandSpread)
# Every kind of chain has each of its stages once, and no other. Else it is an error.
END_TO_END = (*CAMERA_CAR, *BY_REWARD, SlowerActor)
COPYING = (*CAMERA_CAR, DriverPolicy, CopyTeacher)
EXACT_DRIVER = (FeatureEnvironment, *CAR_AND_REWARD, *BY_REWARD)
READER = (RecordedPictures, RoadReader, LearnFromPictures)
POLICY = (*CAMERA_CAR, ReadRoad, *BY_REWARD, SlowerActor)

# A world without a camera.
PLAIN = FeatureEnvironment().apply(ExperimentSpec()).env


def check_stages(chain: Pipeline, wanted: Sequence[type[Stage]]) -> None:
    """Check that the training knows every stage of a chain.

    Args:
        chain: The experiment.
        wanted: The stages that it must have, each once.

    Raises:
        ValueError: If one is missing, double, or not known.
    """
    found = sorted(type(stage).__name__ for stage in chain.stages)
    names = sorted(kind.__name__ for kind in wanted)
    if found != names:
        raise ValueError(f"This way needs exactly the stages {names}, the chain has {found}")


def stage(chain: Pipeline, kind: type[AnyStage]) -> AnyStage:
    """Find a stage of a chain that passed ``check_stages``.

    Args:
        chain: The experiment.
        kind: The stage's class.

    Returns:
        The stage.
    """
    return next(own for own in chain.stages if isinstance(own, kind))


def with_values(chain: Pipeline, kind: type[Stage], **values: object) -> Pipeline:
    """Change some values of a stage, for a small test of a chain.

    Args:
        chain: The experiment.
        kind: The stage's class.
        **values: New values by name.

    Returns:
        A new chain.
    """
    return Pipeline(
        [replace(own, **values) if isinstance(own, kind) else own for own in chain.stages]
    )


def description(chain: Pipeline, train_tracks: tuple[str, ...]) -> ExperimentSpec:
    """Build the simulator's description from a chain, with the campaign's tracks.

    Args:
        chain: An experiment that drives.
        train_tracks: Where the cars learn.

    Returns:
        The description; as in the pilot all repeats drive in the same simulated world, and
        only the networks have other seeds.

    Raises:
        ValueError: If the chain holds a value that the trainings do not support.
    """
    spec = checked(chain)
    if spec.obs_dr.image_aug or spec.obs_dr.pixel_noise or spec.obs_dr.physics:
        raise ValueError("These trainings know random cameras, but no random colours or noise")
    if spec.eval != EvalConfig():
        raise ValueError("The campaign scores the driver: the chain needs no Evaluation")
    env = replace(spec.env, tracks=train_tracks)
    if env.feature_set is None:
        # The simulator always computes a state. Nobody reads this one; it is the pilot's.
        env = replace(env, feature_set=FEATURE_ARMS[UNREAD], feature_params=state_params(UNREAD))
    return replace(spec, env=env, seed=SEEDS[0])


def state_params(inputs: str) -> dict[str, str]:
    """Name the state vector of a simulator the way the pilot does.

    Args:
        inputs: What it holds, a key of ``FEATURE_ARMS``.

    Returns:
        The parameters of the feature set.
    """
    return {"arm": LAYOUT, "inputs": inputs}


def without_camera(spec: ExperimentSpec) -> ExperimentSpec:
    """Take the camera out of a description; car, start, reward and tracks stay.

    Args:
        spec: Description of a simulator with pictures.

    Returns:
        The same world for a policy that reads road values.
    """
    env = replace(
        spec.env, modality=PLAIN.modality, render=PLAIN.render, resolution=PLAIN.resolution,
        fov=PLAIN.fov, camera_tilt_deg=PLAIN.camera_tilt_deg, frame_stack=PLAIN.frame_stack,
    )
    return replace(spec, env=env, obs_dr=ObsDRSpec())


def check_inputs(policy: DriverPolicy, actor: Sequence[str], critic: Sequence[str] | None) -> None:
    """Check that the chain names the inputs that the training really gives.

    Args:
        policy: The chain's policy.
        actor: Inputs of the driving network in this way of learning.
        critic: Inputs of the critic, or None without one.

    Raises:
        ValueError: If the chain says something else.
    """
    named = policy.actor_sees, policy.critic_sees
    given = tuple(actor), None if critic is None else tuple(critic)
    if named != given:
        raise ValueError(f"The chain names the inputs {named}, this way gives {given}")


def check_ppo(ppo: PPO) -> None:
    """Check the one value of PPO that the pilot's training counts on.

    Args:
        ppo: The chain's learning.

    Raises:
        ValueError: If a round has another length.
    """
    if ppo.horizon != STEPS_PER_ROUND:
        raise ValueError(f"A round has {STEPS_PER_ROUND} steps per car, not {ppo.horizon}")


def as_text(chain: Pipeline) -> str:
    """Write a chain as the owner reads it, with every value; equal chains give equal texts.

    Args:
        chain: The experiment.

    Returns:
        One line per stage.
    """
    return "\n>> ".join(_stage_text(own) for own in chain.stages)


def _stage_text(own: Stage) -> str:
    """Write one stage.

    Args:
        own: The stage.

    Returns:
        For example "SlowerActor(share=0.1)".
    """
    values = ", ".join(f"{name}={_value_text(value)}" for name, value in vars(own).items())
    return f"{type(own).__name__}({values})"


def _value_text(value: object) -> str:
    """Write one value of a stage; a function or a class by its name.

    Args:
        value: The value; a chain inside a chain is written out too.

    Returns:
        The text, without addresses in the memory.
    """
    if isinstance(value, Pipeline):
        return f"[{as_text(value)}]"
    if isinstance(value, FunctionType | type):
        return value.__name__
    return repr(value)
