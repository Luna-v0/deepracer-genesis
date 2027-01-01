"""The five rewards by name, and a training run that names its reward."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from typing import TYPE_CHECKING

from experiments.mindr_train import MindrRun
from experiments.mindr_train import describe
from experiments.reward_test.rewards import brake_reward
from experiments.reward_test.rewards import in_bend_reward
from experiments.reward_test.rewards import standard_reward
from experiments.reward_test.tracks import VALIDATION_TRACKS
from experiments.sight_speed_pilot import reward as todays_reward

if TYPE_CHECKING:
    from deepracer_genesis.envs.rewards import RewardFn
    from deepracer_genesis.experiment.spec import ExperimentSpec

END_PENALTY = -10.0
LARGE_END_PENALTY = -100.0


@dataclass(frozen=True)
class Arm:
    """One reward of the test.

    Attributes:
        meaning: Short text for the tables.
        reward: What every decision earns.
        end_penalty: Added when a car leaves the road, falls over or stands still for 2 s.
    """

    meaning: str
    reward: RewardFn
    end_penalty: float = END_PENALTY


TODAY, STANDARD, BRAKE, IN_BEND, PENALTY = "T", "S", "B", "I", "P"
ARMS = {
    TODAY: Arm("today", todays_reward),
    STANDARD: Arm("STD", standard_reward),
    BRAKE: Arm("STD, slow before tight bends", brake_reward),
    IN_BEND: Arm("STD, slow in tight bends", in_bend_reward),
    PENALTY: Arm("STD, end penalty 100", standard_reward, LARGE_END_PENALTY),
}


@dataclass(frozen=True)
class RewardRun(MindrRun):
    """One training with one of the rewards; ``arm`` still names the policy's inputs.

    Attributes:
        reward: Key of ``ARMS``.
        cars: Cars that train one policy, or None for the pilot's 256.
    """

    reward: str = TODAY
    cars: int | None = None

    @property
    def name(self) -> str:
        """Name of the run's folder: "S_points+speed-exact_allDRwidedelay_2.0_s0"."""
        return f"{self.reward}_{super().name}"


def training_spec(run: RewardRun) -> ExperimentSpec:
    """Describes a training: today's, with the arm's reward and without validation tracks.

    Args:
        run: The run's settings.
    """
    today, _ = describe(run, run.plant)
    arm = ARMS[run.reward]
    tracks = tuple(name for name in today.env.tracks if name not in VALIDATION_TRACKS)
    env = replace(
        today.env,
        tracks=tracks,
        reward=arm.reward,
        crash_penalty=arm.end_penalty,
        num_envs=run.cars or today.env.num_envs,
    )
    return replace(today, env=env)
