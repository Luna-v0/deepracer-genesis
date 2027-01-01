"""What a camera driver gets besides its pictures: values that the real car knows too.

To give it another sensor: keep the readings in a ``Memory`` and return them from
``_obs_groups`` under a new name, as ``with_motion_sensor`` does, and add the name to
``driver_sees``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from deepracer_genesis.crn import eval_stream_seed
from experiments.camera_networks import CAMERA
from experiments.campaign.stall import with_stall_termination
from experiments.draw_once import DrawOnceCars
from experiments.motion_sensor import READING_SIZE
from experiments.motion_sensor import MotionErrors
from experiments.motion_sensor import MotionSensor
from experiments.motion_sensor import movement

if TYPE_CHECKING:
    from tensordict import TensorDict

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

SENT_COMMANDS = "sent_commands"
MOTION = "motion"
REMEMBERED_COMMANDS = 4  # with the newest first, as in LongSentLastingErrorFeatures
COMMAND_SIZE = 2  # steering and speed
REMEMBERED_READINGS = 10  # 0.7 s of the motion sensor, newest first


def driver_sees(motion_sensor: MotionErrors | None) -> tuple[str, ...]:
    """Names the inputs of the driving network.

    Args:
        motion_sensor: Errors of its gyroscope and accelerometer, or None without them.
    """
    if motion_sensor is None:
        return (CAMERA, SENT_COMMANDS)
    return (CAMERA, SENT_COMMANDS, MOTION)


class Memory:
    """The last few values of every car, newest first, with zeros before its start.

    Attributes:
        size: Numbers per step.
        values: ``(cars, steps * size)`` remembered numbers.
    """

    def __init__(self, cars: int, steps: int, size: int, device: torch.device) -> None:
        self.size = size
        self.values = torch.zeros(cars, steps * size, device=device)

    def add(self, newest: torch.Tensor) -> None:
        """Remembers one more step and drops the oldest.

        Args:
            newest: ``(cars, size)`` values of this step.
        """
        self.values = torch.cat((newest, self.values[:, : -self.size]), dim=1)

    def forget(self, cars: torch.Tensor) -> None:
        """Clears the cars that start again.

        Args:
            cars: Their numbers.
        """
        self.values = self.values.index_fill(0, cars, 0.0)


def with_driver_inputs(
    base: type[VectorDeepRacerEnv], motion_sensor: MotionErrors | None = None
) -> type[VectorDeepRacerEnv]:
    """Adds pictures, the sent commands and the rule for standing cars to a simulator.

    Args:
        base: The simulator class of the policy studies.
        motion_sensor: Errors of a gyroscope and accelerometer, or None without them.
    """

    class CameraDriverCars(DrawOnceCars, base):
        def _init_buffers(self, env_cfg: dict) -> None:
            self.sent = Memory(self.num_envs, REMEMBERED_COMMANDS, COMMAND_SIZE, self.device)
            super()._init_buffers(env_cfg)

        def step(
            self, actions: torch.Tensor
        ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
            # Before the step, because a car that restarts inside it must forget this too.
            self.sent.add(actions.clamp(-1.0, 1.0))
            return super().step(actions)

        def reset_idx(self, env_ids: torch.Tensor) -> None:
            super().reset_idx(env_ids)
            self.sent.forget(env_ids)

        def _obs_groups(self) -> dict[str, torch.Tensor]:
            return super()._obs_groups() | {SENT_COMMANDS: self.sent.values}

        def share_sensor_errors(self, cars: torch.Tensor) -> None:
            """Gives copies of a car equal sensor errors; pictures and commands have none.

            Args:
                cars: ``(copies, cars)`` car numbers.
            """

    if motion_sensor is None:
        return with_stall_termination(CameraDriverCars)
    return with_stall_termination(with_motion_sensor(CameraDriverCars, motion_sensor))


def with_motion_sensor(
    base: type[VectorDeepRacerEnv], errors: MotionErrors
) -> type[VectorDeepRacerEnv]:
    """Adds the last ``REMEMBERED_READINGS`` readings of a motion sensor to every car.

    Args:
        base: ``CameraDriverCars``.
        errors: Errors of the sensor.
    """

    class MotionSensorCars(base):
        def _init_buffers(self, env_cfg: dict) -> None:
            cars, device = self.num_envs, self.device
            self.motion_sensor = MotionSensor(cars, self.dt, device, errors)
            self.felt = Memory(cars, REMEMBERED_READINGS, READING_SIZE, device)
            super()._init_buffers(env_cfg)

        def _rewind_obs_rng(self, seed: int | None) -> None:
            super()._rewind_obs_rng(seed)
            if seed is not None:
                self.motion_sensor.reseed(eval_stream_seed(seed, MOTION))

        def _post_physics(self, env_ids: torch.Tensor | None = None) -> None:
            super()._post_physics(env_ids)
            if env_ids is None:  # one more decision has passed for all cars
                self.felt.add(self.motion_sensor.read(movement(self)))
            else:  # these cars stand at a new start
                self.motion_sensor.restart(env_ids, movement(self))
                self.felt.forget(env_ids)

        def _obs_groups(self) -> dict[str, torch.Tensor]:
            return super()._obs_groups() | {MOTION: self.felt.values}

        def share_sensor_errors(self, cars: torch.Tensor) -> None:
            self.motion_sensor.share(cars)
            everyone = torch.arange(self.num_envs, device=self.device)
            self.motion_sensor.restart(everyone, movement(self))

    return MotionSensorCars
