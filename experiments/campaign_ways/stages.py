"""The stages that Genesis does not have; with its own they describe a whole experiment.

A value that a training could not use is an error here or in ``chain.py``, never ignored.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from typing import TYPE_CHECKING

from deepracer_genesis.experiment import CameraEnvironment
from deepracer_genesis.experiment import PolicySpec
from deepracer_genesis.experiment import Stage

if TYPE_CHECKING:
    from pathlib import Path

    from deepracer_genesis.experiment import ExperimentSpec
    from deepracer_genesis.experiment import Pipeline

SIDEWAYS_M, HEADING_RAD = 0.15, 0.3  # what this branch of Genesis always does at a start
REMEMBERED_COMMANDS = 4  # what the simulator of the pilot remembers
PICTURE, FRAMES = (160, 120), 4  # the stored pictures


class OutsideStage(Stage):
    """A stage that changes the learning, for which Genesis's description has no place."""

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        """Leave the description alone; ``chain.py`` reads the stage itself.

        Args:
            spec: The description so far.

        Returns:
            The same description.
        """
        return spec


@dataclass(frozen=True)
class DomainRandomizationStart(Stage):
    """Where and how a car begins; the same names as the stage that Genesis will get.

    Attributes:
        place: Whether every episode starts at a random place of the track.
        sideways_m: Largest distance from the middle of the road, in metres.
        heading_rad: Largest turn away from the road's direction, in radians.
        direction: Share of the episodes that drive the track the other way round.
        KIND: What Genesis counts it as.
    """

    place: bool
    sideways_m: float
    heading_rad: float
    direction: float

    KIND = "start_dr"

    def __post_init__(self) -> None:
        """Refuse what this branch cannot do.

        Raises:
            ValueError: If distance or turn differ from the two fixed values of Genesis.
        """
        if (self.sideways_m, self.heading_rad) != (SIDEWAYS_M, HEADING_RAD):
            raise ValueError(
                f"This branch always starts within {SIDEWAYS_M} m and {HEADING_RAD} rad"
            )

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        """Write place and direction into the simulator's part.

        Args:
            spec: The description so far, with an environment.

        Returns:
            The description with these starts.
        """
        env = replace(spec.env, random_start=self.place, random_direction=self.direction)
        return replace(spec, env=env)


@dataclass(frozen=True)
class SentCommands(OutsideStage):
    """Gives the driver the last steering and speed commands that it sent, newest first.

    Attributes:
        remembered: How many decisions; one is 0.07 s.
        KIND: What Genesis counts it as.
    """

    remembered: int

    KIND = "sent_commands"

    def __post_init__(self) -> None:
        """Refuse what the simulator does not remember.

        Raises:
            ValueError: If it is another number than that of the pilot.
        """
        if self.remembered != REMEMBERED_COMMANDS:
            raise ValueError(f"The simulator remembers {REMEMBERED_COMMANDS} commands")


@dataclass(frozen=True)
class DriverPolicy(Stage):
    """The driving network, and by reward the critic that helps it to learn.

    Genesis's camera policy cannot say that the critic sees no pictures, so this is our own.

    Attributes:
        actor_sees: Inputs of the driving network.
        critic_sees: Inputs of the critic, or None without one (copying).
        cnn: Conv layers for the pictures: channels, kernels, strides, activation. None for a
            policy that reads road values.
        mlp: Dense layers of the driving network: hidden, activation.
        critic_mlp: Dense layers of the critic, or None without one.
        KIND: What Genesis counts it as.
    """

    actor_sees: tuple[str, ...]
    mlp: dict
    cnn: dict | None = None
    critic_sees: tuple[str, ...] | None = None
    critic_mlp: dict | None = None

    KIND = "policy"

    def __post_init__(self) -> None:
        """Refuse half a critic.

        Raises:
            ValueError: If only one of the critic's two fields is given.
        """
        if (self.critic_sees is None) != (self.critic_mlp is None):
            raise ValueError("A critic needs both its inputs and its layers")

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        """Write the layers into the policy's part; ``chain.py`` sets the true inputs.

        Args:
            spec: The description so far.

        Returns:
            The description with this network, and input names that Genesis accepts.
        """
        actor, critic = (("camera",), ("camera", "state")) if self.cnn else (("state",),) * 2
        policy = PolicySpec(actor_keys=actor, critic_keys=critic, cnn=self.cnn, mlp=self.mlp)
        return replace(spec, policy=policy)


@dataclass(frozen=True)
class CommandSpread(OutsideStage):
    """How much the commands vary while learning by reward; they go from -1 to 1.

    Attributes:
        start: Standard deviation at the beginning; the learning changes it.
        least: It cannot fall below this.
        KIND: What Genesis counts it as.
    """

    start: float
    least: float

    KIND = "command_spread"


@dataclass(frozen=True)
class SlowerActor(OutsideStage):
    """Gives the driving network a smaller learning rate than the critic.

    Attributes:
        share: The actor's rate as a part of the critic's, up to 1.
        KIND: What Genesis counts it as.
    """

    share: float

    KIND = "slower_actor"


@dataclass(frozen=True)
class CopyTeacher(Stage):
    """Learns by copying, in the place of PPO: the student drives, the teacher answers.

    Attributes:
        teacher: The teacher's own experiment. ``prepare.py`` trains it, only on the training
            tracks of the student.
        prepared: Folder where ``prepare.py`` put the teachers.
        lr: Learning rate.
        steps_per_learning_step: Driving steps of all cars for each learning step.
        passes: How often every step is learned from.
        spread: Standard deviation of the student's commands while it drives, from -1 to 1.
        least_clean: Clean laps, from 0 to 1, that the teacher must reach in a check of two laps
            per training track before the first learning step; below it the training is an error.
        KIND: What Genesis counts it as.
    """

    teacher: Pipeline
    prepared: Path
    lr: float
    steps_per_learning_step: int
    passes: int
    spread: float
    least_clean: float

    KIND = "algorithm"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        """Let the simulator also give the inputs of the teacher.

        Args:
            spec: The description so far.

        Returns:
            The description with the teacher's inputs as ``state``.
        """
        seen = self.teacher.build().env
        env = replace(
            spec.env, feature_set=seen.feature_set, feature_params=seen.feature_params
        )
        return replace(spec, env=env)


@dataclass(frozen=True)
class RecordedPictures(Stage):
    """The stored pictures of the training tracks, each with the true road values.

    Attributes:
        cameras: Folders of the pictures, one per kind of camera; together every car has its
            own height (12.0-15.5 cm) and tilt (8.5-14.5 degrees).
        KIND: What Genesis counts it as.
    """

    cameras: tuple[str, ...]

    KIND = "environment"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        """Describe the pictures; this lets the campaign check the chain like any other.

        Args:
            spec: The description so far.

        Returns:
            The description of a camera. No simulator is ever built from it.
        """
        return CameraEnvironment(resolution=PICTURE, frame_stack=FRAMES).apply(spec)


@dataclass(frozen=True)
class RoadReader(Stage):
    """The network that reads the road from four pictures.

    Attributes:
        values: What it reads, a key of ``feature_match.road_values.SETS``.
        cnn: Conv layers: channels, kernels, strides, activation.
        hidden: Widths of the dense layers; ReLU follows each of them.
        KIND: What Genesis counts it as.
    """

    values: str
    cnn: dict
    hidden: tuple[int, ...]

    KIND = "policy"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        """Write the layers into the place that Genesis has for a network.

        Args:
            spec: The description so far.

        Returns:
            The description with this network.
        """
        layers = {"hidden": self.hidden, "activation": "relu"}
        policy = PolicySpec(("camera",), ("camera",), cnn=self.cnn, mlp=layers)
        return replace(spec, policy=policy)


@dataclass(frozen=True)
class LearnFromPictures(OutsideStage):
    """Learns the true values of the pictures; there is no driving.

    Attributes:
        lr: Learning rate at the start; it falls to 0 along a cosine.
        steps: Learning steps.
        batch: Pictures per learning step.
        KIND: What Genesis counts it as.
    """

    lr: float
    steps: int
    batch: int

    KIND = "learn_from_pictures"


@dataclass(frozen=True)
class ReadRoad(OutsideStage):
    """The policy gets road values instead of pictures.

    It learns from the true values plus errors that readers really made. In every check and in
    the scoring drives the reader itself reads them from the pictures.

    Attributes:
        reader: The reader's own experiment. ``prepare.py`` trains it and records its errors,
            only with the training tracks of the policy.
        recorded_with: The experiment of the policies that drove while the errors were recorded.
        prepared: Folder where ``prepare.py`` put readers and errors.
        error_strength: Factor on the recorded errors.
        KIND: What Genesis counts it as.
    """

    reader: Pipeline
    recorded_with: Pipeline
    prepared: Path
    error_strength: float

    KIND = "road_values"
