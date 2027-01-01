"""Train camera policies for many hours: save, check, continue after a stop, test at the end.

The training is cut into parts of about one million steps. A part depends only on the saved
state and its number, so a continued training does the same as one that never stopped.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from json import dumps
from multiprocessing import get_context
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from rsl_rl.algorithms import Distillation

from deepracer_genesis.seeding import seed_everything
from experiments.camera_driver_tests import check
from experiments.camera_driver_tests import clean_share
from experiments.camera_driver_tests import restart
from experiments.camera_driver_tests import run_tests
from experiments.camera_drivers import camera_sim
from experiments.camera_drivers import new_algorithms
from experiments.camera_drivers import training_spec
from experiments.three_ways.inputs import prepare
from experiments.camera_networks import BytePictures
from experiments.shared_camera_training import drive
from experiments.shared_camera_training import learn_all
from experiments.shared_training import GIB
from experiments.three_ways.stopping import part_file
from experiments.true_critic import TrueCriticEnv

if TYPE_CHECKING:
    from pathlib import Path

    from rsl_rl.algorithms import PPO
    from tensordict import TensorDict

    from experiments.camera_drivers import CameraDriverRun

STATE_FILE = "training_state.pt"
CHECKS_FILE = "checks.json"
PROGRESS_ROUNDS = 50
HOUR = 3600.0


@dataclass
class Progress:
    """How far a training is.

    Attributes:
        parts: Finished parts.
        seconds: Training time so far, with the checks.
        checks: Result of each check: the driving steps and each policy's laps.
    """

    parts: int = 0
    seconds: float = 0.0
    checks: list[dict] = field(default_factory=list)

    def best(self, policy: str) -> float:
        """Returns the policy's best share of clean laps in the checks so far.

        Args:
            policy: Name of the policy.
        """
        return max(self.shares(policy), default=-1.0)

    def shares(self, policy: str) -> list[float]:
        """Lists a policy's shares of clean laps in the checks so far.

        Args:
            policy: Name of the policy.
        """
        return [clean_share(done["laps"][policy]) for done in self.checks]


class Training:
    """The simulator, the policies and what is saved about them.

    Attributes:
        run: The run's settings.
        cars: The simulator itself.
        critic_env: Adds the critic's true values; None when a teacher is copied.
        seen_env: What the policies train in: the simulator with all extra inputs.
        algorithms: One rsl-rl algorithm per policy.
        progress: How far the training is.
    """

    def __init__(self, run: CameraDriverRun) -> None:
        self.run = run
        spec = training_spec(run)
        seed_everything(spec.seed)
        self.seed = spec.seed
        self.cars = camera_sim(spec, run.motion_sensor)
        self.critic_env = None if run.teacher else TrueCriticEnv(self.cars, run.state_run.job.layout)
        self.seen_env = BytePictures(self.critic_env or self.cars)
        self.algorithms = new_algorithms(run, spec, self.seen_env)
        self.progress = Progress()
        self.continue_saved()

    def finish(self) -> None:
        """Trains the parts that are missing, with a check and a save after each."""
        if self.run.teacher and self.progress.parts == 0:
            self.check_teacher()
        while self.progress.parts < self.run.parts and not self.all_stopped():
            started = perf_counter()
            self.train_part(self.progress.parts)
            trained = perf_counter()
            self.progress.parts += 1
            self.check_policies()
            self.progress.seconds += perf_counter() - started
            self.save()
            self.report(trained - started)

    def all_stopped(self) -> bool:
        """Says whether the stop rule has ended the training of every policy."""
        rule = self.run.stop
        if rule is None:
            return False
        shares = [self.progress.shares(policy.name) for policy in self.run.policies]
        return all(rule.stops_after(own) is not None for own in shares)

    def check_teacher(self) -> None:
        """Lets every teacher drive the check.

        Raises:
            ValueError: If one drives badly, for example because its inputs are wrong.
        """
        teachers = [algorithm.teacher for algorithm in self.algorithms]
        every_teacher = check(self.cars, teachers, self.run.speed, self.run.check_seeds)
        least = self.run.teacher.least_clean
        clean = [clean_share(laps) for laps in every_teacher]
        print(f"teachers: clean {[round(share, 2) for share in clean]} of "
              f"{len(every_teacher[0]['terminal'])} laps, needs {least:.2f}", flush=True)
        if min(clean) < least:
            raise ValueError("A teacher does not drive well in this simulator")

    def start_part(self, part: int) -> TensorDict:
        """Restarts everything that a save does not hold.

        Args:
            part: Number of the part, from 0.

        Returns:
            What every car sees.
        """
        restart(self.cars, self.seed + part)
        if self.critic_env is not None:
            with torch.inference_mode():
                self.critic_env.road.reset(torch.arange(self.cars.num_envs, device=self.cars.device))
        with torch.inference_mode():
            return self.seen_env.get_observations()

    def train_part(self, part: int) -> None:
        """Drives and learns for one part.

        Args:
            part: Number of the part, from 0.
        """
        seen, started = self.start_part(part), perf_counter()
        for number in range(1, self.run.rounds_per_part + 1):
            seen = drive(self.seen_env, self.algorithms, seen)
            rewards = [algorithm.storage.rewards.mean().item() for algorithm in self.algorithms]
            losses = learn_all(self.algorithms, seen)
            if number % PROGRESS_ROUNDS == 0:
                seconds = (perf_counter() - started) / number
                print(self.progress_line(part, number, seconds, rewards, losses), flush=True)

    def progress_line(
        self, part: int, number: int, seconds: float, rewards: list[float], losses: list[dict]
    ) -> str:
        """Describes one round of all policies.

        Args:
            part: Number of the part, from 0.
            number: Rounds done in this part.
            seconds: Time per round in this part.
            rewards: Each policy's mean reward per step.
            losses: Each policy's losses.
        """
        done = part * self.run.rounds_per_part + number
        left = self.run.parts * self.run.rounds_per_part - done
        policies = [
            f"{policy.name}: reward {reward:.4f} "
            + " ".join(f"{name} {value:.4f}" for name, value in loss.items())
            + f" learning rate {algorithm.learning_rate:.1e}"
            + spread_text(algorithm)
            for policy, algorithm, reward, loss in zip(
                self.run.policies, self.algorithms, rewards, losses, strict=True
            )
        ]
        return (
            f"{done * self.run.steps_per_round / 1e6:.2f} M steps, {seconds:.2f} s per round, "
            f"about {left * seconds / HOUR:.1f} h left without checks | " + " | ".join(policies)
        )

    def check_policies(self) -> None:
        """Drives the check with every policy and keeps the best networks."""
        networks = [algorithm.get_policy() for algorithm in self.algorithms]
        every_policy = check(self.cars, networks, self.run.speed, self.run.check_seeds)
        steps = self.progress.parts * self.run.rounds_per_part * self.run.steps_per_round
        for policy, network, laps in zip(self.run.policies, networks, every_policy, strict=True):
            if clean_share(laps) > self.progress.best(policy.name):
                save_driver(network, self.folder(policy.name) / "best_check.pt")
            if self.run.stop is not None:
                save_driver(network, self.folder(policy.name) / part_file(self.progress.parts))
        names = [policy.name for policy in self.run.policies]
        laps = dict(zip(names, every_policy, strict=True))
        self.progress.checks.append({"steps": steps, "laps": laps})

    def report(self, training_seconds: float) -> None:
        """Prints one line about the part that just ended.

        Args:
            training_seconds: Its time without the check.
        """
        last = self.progress.checks[-1]
        clean = ", ".join(f"{name} {clean_share(laps):.2f}" for name, laps in last["laps"].items())
        print(
            f"PART {self.progress.parts}/{self.run.parts}, {last['steps'] / 1e6:.2f} M steps, "
            f"{training_seconds / self.run.rounds_per_part:.2f} s per round, "
            f"{self.progress.seconds / HOUR:.2f} h so far, clean laps: {clean}",
            flush=True,
        )
        if torch.cuda.is_available():
            print(f"free GPU memory: {torch.cuda.mem_get_info()[0] / GIB:.1f} GB", flush=True)

    def folder(self, policy: str) -> Path:
        """Finds a policy's folder, and creates it if needed.

        Args:
            policy: Name of the policy.
        """
        folder = self.run.out / policy
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def save(self) -> None:
        """Saves everything that the next part needs, in one file; the last save is replaced."""
        state = {
            "parts": self.progress.parts,
            "seconds": self.progress.seconds,
            "checks": self.progress.checks,
            "algorithms": [algorithm.save() for algorithm in self.algorithms],
            # rsl-rl changes this number while it learns, but does not save it.
            "learning_rates": [algorithm.learning_rate for algorithm in self.algorithms],
        }
        self.run.out.mkdir(parents=True, exist_ok=True)
        unfinished = self.run.out / f"{STATE_FILE}.new"
        torch.save(state, unfinished)
        unfinished.replace(self.run.out / STATE_FILE)  # a crash must not harm the last good save
        (self.run.out / CHECKS_FILE).write_text(dumps(self.progress.checks))

    def continue_saved(self) -> None:
        """Loads the last save, if there is one."""
        file = self.run.out / STATE_FILE
        if not file.exists():
            return
        state = torch.load(file, map_location=self.cars.device, weights_only=True)
        self.progress = Progress(state["parts"], state["seconds"], state["checks"])
        saved = zip(self.algorithms, state["algorithms"], state["learning_rates"], strict=True)
        for algorithm, networks, learning_rate in saved:
            algorithm.load(networks, None, strict=True)
            algorithm.learning_rate = learning_rate
        print(f"continue after part {self.progress.parts}", flush=True)

    def save_results(self) -> None:
        """Writes each policy's final network and a ``result.json`` without tests."""
        rounds = self.progress.parts * self.run.rounds_per_part
        sensor = self.run.motion_sensor
        for policy, algorithm in zip(self.run.policies, self.algorithms, strict=True):
            folder = self.folder(policy.name)
            save_driver(algorithm.get_policy(), folder / "model.pt")
            result = {
                "train_s": self.progress.seconds,  # of all policies together
                "iterations": rounds,
                "steps": rounds * self.run.steps_per_round,
                "seed_index": policy.seed_index,
                "cnn_steps": policy.cnn_steps,
                "critic_sees_pictures": self.run.critic_sees_pictures,
                "cnn_activation": self.run.cnn_activation,
                "plant": self.run.plant,
                "vary_camera": self.run.vary_camera,
                "camera": asdict(self.run.camera) if self.run.camera else None,
                "motion_sensor": asdict(sensor) if sensor else None,
                "standard_reward": self.run.standard_reward,
                "least_spread": self.run.least_spread,
                "actor_rate_share": self.run.actor_rate_share,
                "cars": self.run.cars,
                "speed": self.run.speed,
                "teacher": str(policy.teacher_file or self.run.teacher.file)
                if self.run.teacher else None,
            }
            (folder / "result.json").write_text(dumps(result))


def spread_text(algorithm: PPO | Distillation) -> str:
    """Describes how much a policy varies its commands; empty for one that copies a teacher.

    Args:
        algorithm: The policy's learning.
    """
    if isinstance(algorithm, Distillation):
        return ""
    steering, speed = algorithm.actor.distribution.std_param.tolist()
    return f" spread {steering:.3f} {speed:.3f}"


def save_driver(network: torch.nn.Module, file: Path) -> None:
    """Saves a driving network without the learning's numbers.

    Args:
        network: The policy's network.
        file: Where to save it.
    """
    torch.save({"actor_state_dict": network.state_dict()}, file)


def train(run: CameraDriverRun) -> None:
    """Trains all policies of a run, or what is missing of it.

    Args:
        run: The run's settings.
    """
    prepare()
    training = Training(run)
    training.finish()
    training.save_results()


def train_then_test(runs: Sequence[CameraDriverRun]) -> None:
    """Trains and tests one run after another; finished runs are left out.

    Args:
        runs: The runs.
    """
    prepare()
    for run in runs:
        finished = run.out / "FINISHED"
        if finished.exists():
            continue
        # A new program per run, because Genesis cannot free its GPU memory.
        with ProcessPoolExecutor(1, get_context("spawn")) as pool:
            pool.submit(train, run).result()
        run_tests(run)
        finished.touch()
