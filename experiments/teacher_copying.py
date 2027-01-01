"""Students without car values copy trained teachers: the student drives, the teacher answers.

The learning is rsl-rl's ``Distillation`` with the settings of our picture drivers that copy
(wt/end-to-end-speed, ``camera_drivers.copy_settings``); only the inputs differ.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from json import dumps
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from rsl_rl.runners import DistillationRunner
from rsl_rl.runners import OnPolicyRunner

from deepracer_genesis.experiment.rsl_backend import distill_train_cfg
from deepracer_genesis.seeding import seed_everything
from experiments.camera_motion_features import OracleFeatures
from experiments.camera_motion_features import register
from experiments.campaign import jobs
from experiments.feature_match.policy_inputs import COMMAND_SIZE
from experiments.feature_match.policy_inputs import INPUTS
from experiments.feature_match.policy_inputs import RoadSetFeatures
from experiments.mindr_train import TESTS
from experiments.mindr_train import describe
from experiments.mindr_train import ppo_settings
from experiments.mindr_train import summary
from experiments.mindr_train import training_sim
from experiments.oracle_car_values import CAR_COLUMNS
from experiments.shared_tests import drive_all
from experiments.shared_training import OwnCars
from experiments.shared_training import folder_of
from experiments.stacked_ppo import StackedNetwork
from experiments.waypoint_policy_features import FEATURE_ARMS
from experiments.wrapped_env import WrappedEnv

if TYPE_CHECKING:
    from rsl_rl.algorithms import Distillation
    from tensordict import TensorDict

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from deepracer_genesis.experiment.spec import ExperimentSpec
    from experiments.mindr_train import MindrRun

BLIND = "oracle-blind"  # name of the blind teacher's inputs
ROAD_SET = "shape-exact"  # the road values that the student sees at every step
STUDENT = f"{ROAD_SET}-16"  # name of the student's inputs
STEPS_SEEN = 16  # decisions that the student sees, the current one included; 1.1 s
STUDENT_GROUP = "student_sees"
# Driving steps per learning step. The picture students used 6 with 64 cars; with 256 cars this
# gives learning steps of about the same size and, in 1080 rounds, the same number of them.
STEPS_PER_COPY = 2
PRINT_EVERY = 20  # rounds
COPY_FILE = "copying.json"


class BlindOracleFeatures(OracleFeatures):
    """What the oracle sees, without its four car values."""

    extra = OracleFeatures.extra[CAR_COLUMNS.stop :]

    def compute(self) -> torch.Tensor:
        seen = super().compute()
        return torch.cat((seen[:, : CAR_COLUMNS.start], seen[:, CAR_COLUMNS.stop :]), dim=1)


class RoadHistoryFeatures(RoadSetFeatures):
    """The road values and the sent commands of the last ``STEPS_SEEN`` decisions, newest first.

    Attributes:
        readings: ``(cars, STEPS_SEEN * values)``. Before the start a car stood still, so its
            first reading fills all places; its commands were 0.
    """

    def __init__(self, env: VectorDeepRacerEnv, params: dict) -> None:
        super().__init__(env, params)
        cars, device = env.num_envs, env.device
        self.sent = torch.zeros((cars, STEPS_SEEN * COMMAND_SIZE), device=device)
        self.readings = torch.zeros((cars, STEPS_SEEN * len(self.columns)), device=device)

    @classmethod
    def dim_for(cls, *, lookahead_k: int, params: dict) -> int:
        return STEPS_SEEN * (len(INPUTS[params["inputs"]].names) + COMMAND_SIZE)

    @classmethod
    def layout_for(cls, *, lookahead_k: int, params: dict) -> str:
        names = ", ".join(INPUTS[params["inputs"]].names)
        return f"({names}) x {STEPS_SEEN}, sent steering and speed x {STEPS_SEEN}, newest first"

    def compute(self) -> torch.Tensor:
        first = self.previous_step == -1
        later = self.previous_step != self.env.episode_length_buf
        seen = super().compute()
        now = seen[:, : len(self.columns)]
        moved_on = torch.cat((now, self.readings[:, : -len(self.columns)]), dim=1)
        kept = torch.where(later[:, None], moved_on, self.readings)
        self.readings = torch.where(first[:, None], now.repeat(1, STEPS_SEEN), kept)
        return torch.cat((self.readings, self.sent), dim=1)


@dataclass(frozen=True)
class Copy:
    """One student and whom it copies.

    Attributes:
        teacher: The finished training of the teacher.
        student: The student's own settings; its ``arm`` is ``STUDENT``.
    """

    teacher: MindrRun
    student: MindrRun

    @property
    def name(self) -> str:
        """Name of the student's folder."""
        return self.student.name


class WithStudentInputs(WrappedEnv):
    """Adds what the student sees to a simulator that gives the teacher's inputs.

    Attributes:
        history: The student's inputs.
    """

    def __init__(self, sim: VectorDeepRacerEnv, params: dict) -> None:
        super().__init__(sim)
        self.history = RoadHistoryFeatures(sim, params)
        self.history.reset(torch.arange(sim.num_envs, device=sim.device))

    def get_observations(self) -> TensorDict:
        return self._with_history(self.sim.get_observations())

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        observations, reward, done, extras = self.sim.step(actions)
        self.history.reset(done.nonzero().flatten())
        return self._with_history(observations), reward, done, extras

    def _with_history(self, observations: TensorDict) -> TensorDict:
        observations[STUDENT_GROUP] = self.history.compute()
        return observations


def add_inputs() -> None:
    """Makes the inputs of the blind teacher and of the students valid in this process."""
    register()
    INPUTS[STUDENT] = INPUTS[ROAD_SET]
    FEATURE_ARMS[BLIND], FEATURE_ARMS[STUDENT] = BlindOracleFeatures, RoadHistoryFeatures
    jobs.ARMS = tuple(dict.fromkeys((*jobs.ARMS, BLIND, STUDENT)))


def copying_sim(teacher: MindrRun, students: int) -> WithStudentInputs:
    """Builds the simulator of the teacher's training, which also gives the students' inputs.

    Args:
        teacher: Any of the teachers.
        students: How many students train together, each with the teacher's number of cars.
    """
    run = replace(teacher, true_critic=False)  # copying has no critic
    training, _ = describe(run, run.plant)
    cars = training.env.num_envs * students
    seed_everything(training.seed)
    sim = training_sim(run, replace(training, env=replace(training.env, num_envs=cars)))
    return WithStudentInputs(sim, training.env.feature_params | {"inputs": STUDENT})


def copy_settings(training: ExperimentSpec) -> dict:
    """Builds rsl-rl's settings; student and teacher have the network of all our policies.

    Args:
        training: The training's description from ``describe``.
    """
    settings = distill_train_cfg(
        training, gradient_length=STEPS_PER_COPY, student_keys=(STUDENT_GROUP,)
    )
    student = settings["student"]
    settings["teacher"].update(
        hidden_dims=student["hidden_dims"], activation=student["activation"]
    )
    return settings


def new_copier(copy: Copy, cars: OwnCars) -> Distillation:
    """Builds an untrained student beside its teacher.

    Args:
        copy: The student and its teacher.
        cars: The student's cars.
    """
    training, _ = describe(copy.teacher, copy.teacher.plant)
    seed_everything(training.seed)
    copier = DistillationRunner(cars, copy_settings(training), device=str(cars.device)).alg
    saved = torch.load(model_of(copy.teacher), map_location=cars.device, weights_only=True)
    copier.load(saved, {"teacher": True}, strict=True)
    copier.train_mode()
    return copier


def model_of(run: MindrRun) -> Path:
    """Finds the saved network of a run."""
    return run.out / run.name / "model.pt"


@torch.inference_mode()
def drive(
    sim: WithStudentInputs, copiers: Sequence[Distillation], seen: TensorDict
) -> TensorDict:
    """Lets the students drive one round and stores what their teachers would have done.

    Args:
        sim: The shared simulator; car n belongs to student n % students.
        copiers: The students.
        seen: What every car sees now.

    Returns:
        What every car sees after the last step.
    """
    count = len(copiers)
    for _ in range(copiers[0].storage.num_transitions_per_env):
        commands = [copier.act(seen[place::count]) for place, copier in enumerate(copiers)]
        seen, reward, done, _ = sim.step(torch.stack(commands, dim=1).flatten(0, 1))
        for place, copier in enumerate(copiers):
            own = slice(place, None, count)
            copier.process_env_step(seen[own], reward[own], done[own], {})
    return seen


def copy_group(copies: Sequence[Copy]) -> bool:
    """Trains students together in this process and saves each network and its errors.

    Args:
        copies: Students whose teachers see the same inputs and drove the same cars.

    Returns:
        Always True: ``train_safely`` wants to know that the memory was enough.
    """
    add_inputs()
    count, first = len(copies), copies[0].student
    sim = copying_sim(copies[0].teacher, count)
    copiers = [new_copier(copy, OwnCars(sim, slice(place, None, count)))
               for place, copy in enumerate(copies)]
    seen, errors = sim.get_observations(), []
    for number in range(1, first.iterations + 1):
        seen = drive(sim, copiers, seen)
        errors.append([copier.update()["behavior"] for copier in copiers])
        if number % PRINT_EVERY == 0:
            print(f"round {number}/{first.iterations}, errors {errors[-1]}", flush=True)
    for copy, copier, own in zip(copies, copiers, zip(*errors, strict=True), strict=True):
        folder = folder_of(copy.student)
        (folder / COPY_FILE).write_text(
            dumps({"teacher": str(model_of(copy.teacher)), "squared_error": own})
        )
        torch.save({"actor_state_dict": copier.get_policy().state_dict()}, folder / "model.pt")
    return True


def student_networks(students: Sequence[MindrRun]) -> StackedNetwork:
    """Loads trained students, which have no critic, as one network that drives without noise.

    Args:
        students: Runs whose ``model.pt`` comes from ``copy_group``.
    """
    first = replace(students[0], true_critic=False)
    training, _ = describe(first, first.plant)
    small = replace(training, env=replace(training.env, num_envs=len(training.env.tracks)))
    sim = training_sim(first, small)
    actors = []
    for student in students:
        settings = ppo_settings(first, training)
        ppo = OnPolicyRunner(sim, settings, device=str(sim.device)).alg
        saved = torch.load(model_of(student), map_location=sim.device, weights_only=True)
        ppo.load(saved, {"actor": True}, strict=True)
        actors.append(ppo.actor)
    return StackedNetwork(actors)


def test_students(students: Sequence[MindrRun]) -> None:
    """Drives all tests of trained students in this process and writes ``result.json``.

    Args:
        students: Runs that can share a simulator.
    """
    add_inputs()
    networks = student_networks(students)
    laps = {name: drive_all(students[0], TESTS[name], networks) for name in students[0].tests}
    for place, student in enumerate(students):
        own = {name: every_student[place] for name, every_student in laps.items()}
        for name, its_laps in own.items():
            print(f"DONE {student.name} {name} {summary(its_laps)}", flush=True)
        (folder_of(student) / "result.json").write_text(dumps(own))
