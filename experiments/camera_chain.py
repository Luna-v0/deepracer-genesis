"""Drive a trained policy from rendered pictures: picture, network, waypoints, policy.

Every condition meets the same cars and the same starts on a track, so the differences
between them come from where the policy's road inputs come from.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from contextlib import redirect_stderr
from contextlib import redirect_stdout
from dataclasses import dataclass
from dataclasses import replace
from fcntl import LOCK_EX
from fcntl import flock
from json import dumps
from multiprocessing import get_context
from os import environ
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn.functional import avg_pool2d

from deepracer_genesis.configs.lap_guard import lap_guard_steps
from deepracer_genesis.envs.vision_env import VisionDeepRacerEnv
from deepracer_genesis.experiment import CameraEnvironment
from deepracer_genesis.experiment.stages import DomainRandomizationCamera
from deepracer_genesis.experiment.stages import VectorPolicy
from deepracer_genesis.perception.model import load_checkpoint
from deepracer_genesis.physics.limits import MAX_SPEED
from deepracer_genesis.randomization.car_lens import DEFAULT_F_RANGE
from deepracer_genesis.randomization.car_lens import DEFAULT_K1_RANGE
from deepracer_genesis.randomization.car_lens import NOMINAL_F_PX
from deepracer_genesis.randomization.car_lens import NOMINAL_K1
from experiments.camera_motion_features import register
from experiments.camera_mount import REAL
from experiments.camera_mount import Mount
from experiments.campaign.cell import evaluation_limit_s
from experiments.campaign.cell import specs
from experiments.campaign.jobs import S2D
from experiments.campaign.jobs import Job
from experiments.campaign.stall import with_stall_termination
from experiments.end_angle_cars import add_new_cars
from experiments.end_angle_cars import give_new_cars
from experiments.feature_match.picture_inputs import NETWORK  # what the network reads
from experiments.feature_match.picture_inputs import PictureFeatures
from experiments.feature_match.policy_inputs import INPUTS
from experiments.learned_correction import CORRECTION_SIZE
from experiments.learned_correction import CorrectedDriver
from experiments.mindr_train import PLANTS
from experiments.named_sets.looks import LapLook
from experiments.pure_pursuit import PurePursuit
from experiments.sight_speed_pilot import first_laps
from experiments.sight_speed_pilot import make_sim
from experiments.shared_tests import LAP_FACTS
from experiments.turnable_cars import turning_radii
from experiments.waypoint_policy_features import CameraFeatures
from experiments.waypoint_policy_features import NoisyCameraFeatures
from experiments.waypoint_policy_features import NoisyCameraSpeedFeatures

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from deepracer_genesis.experiment.spec import ExperimentSpec
    from experiments.named_sets.settings import CameraRanges

TRUE = "true"  # exact road values from the simulator
NOISY = "noisy"  # exact values plus the errors used in training
WAYPOINT_SCALE_M = 2.0  # the network's outputs are waypoint metres / 2
SPEED_SCALE_MPS = 2.0  # and speed / 2 m/s, for the networks that read speed
SPEED_OUTPUT = 10  # column of the speed; the ten road values come first


@dataclass(frozen=True)
class Condition:
    """One policy driving with one source of road inputs.

    Attributes:
        name: Label in the result file; unique inside a test.
        policy: Saved policy (``model.pt``), or a driver without learning.
        source: Where the road inputs come from: ``TRUE``, ``NOISY`` or ``NETWORK``.
        network: Saved camera network; only for ``NETWORK``.
        base: Simple driver that the saved policy only corrects, or None.
        correction_size: With ``base``, the correction size the policy was trained with.
    """

    name: str
    policy: Path | PurePursuit
    source: str
    network: Path | None = None
    base: PurePursuit | None = None
    correction_size: float = CORRECTION_SIZE

    def __post_init__(self) -> None:
        if self.source not in (TRUE, NOISY, NETWORK):
            raise ValueError(f"Unknown source {self.source!r}")
        if (self.source == NETWORK) != (self.network is not None):
            raise ValueError("A network file goes with the network source, and only with it")


@dataclass(frozen=True)
class ChainTest:
    """All conditions on one track.

    Attributes:
        track: Track name.
        plant: Key of ``PLANTS``: which car properties are random.
        conditions: What to compare.
        out: Folder that receives ``<track>.json``.
        cars: Cars side by side, each with its own start and car properties.
        speed: Speed cap in m/s.
        scenario_seed: Seed of the starts and car properties.
        backend: "gpu", or "cpu" for a small check (another, slower renderer).
        vary_camera: Whether every car gets its own lens, camera height and tilt.
        arm: The policies' input set, a key of ``CHAIN_FEATURES``.
        trace: Also save the network's error at every step, one ``.npz`` per condition.
        camera: The cameras of a named set, at the car's true height and tilt. None is the
            camera of the older studies, which sits 2.7 cm too low (P38).
    """

    track: str
    plant: str
    conditions: tuple[Condition, ...]
    out: Path
    cars: int = 64
    speed: float = 1.0
    scenario_seed: int = 20261222
    backend: str = "gpu"
    vary_camera: bool = False
    arm: str = "F-cam-noisy"
    trace: bool = False
    camera: CameraRanges | None = None

    def __post_init__(self) -> None:
        if self.camera is not None and self.vary_camera:
            raise ValueError("The set decides whether the camera varies, not vary_camera")


class ChainFeatures(NoisyCameraFeatures):
    """Policy inputs whose road part comes from the source chosen in ``source``.

    Attributes:
        source: ``TRUE``, ``NOISY`` or ``NETWORK``.
        network: The camera network in use, or None.
        output: What the network read from the newest pictures, one row per car.
        errors: Per step, the network's mean absolute error for each of ``error_names``.
        trace: Per step, a ``(cars, 22)`` table for ``save_trace``, or None to keep nothing.
    """

    error_names = ("lateral_m", "heading_rad", "forward_m", "left_m")

    def __init__(self, env: VectorDeepRacerEnv, params: dict) -> None:
        super().__init__(env, params)
        self.source = TRUE
        self.network = None
        self.output = torch.empty(0)
        self.errors: list[torch.Tensor] = []
        self.trace: list[torch.Tensor] | None = None

    def _road_state(self, *geometry):
        if self.source == NOISY:
            return super()._road_state(*geometry)
        return CameraFeatures._road_state(self, *geometry)

    def _geometry(self) -> tuple[torch.Tensor, ...]:
        truth = super()._geometry()  # also moves the car's position along the track forward
        if self.source != NETWORK:
            return truth
        seen = self._read_picture()
        self.errors.append(self._error(seen, truth))
        if self.trace is not None:
            self.trace.append(self._trace_row(seen, truth))
        return seen

    def load_network(self, file: Path) -> None:
        """Takes the camera network in ``file`` into use."""
        self.network = load_checkpoint(file, str(self.env.device)).to(self.env.device)

    def save_trace(self, path: Path) -> None:
        """Writes the kept steps, see ``save_trace``."""
        save_trace(path, self.trace)

    def _trace_row(
        self, seen: tuple[torch.Tensor, ...], truth: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        step = self.env.episode_length_buf[:, None].float()
        values = [
            torch.cat((side[:, None], torch.atan2(sin, cos)[:, None], x, y), dim=1)
            for side, sin, cos, x, y in (seen, truth)
        ]
        return torch.cat((step, *values, self.env.v_forward[:, None]), dim=1)

    def _read_picture(self) -> tuple[torch.Tensor, ...]:
        # The network was trained on 160x120 pictures: averages of 2x2 pixels.
        self.output = output = self.network(avg_pool2d(self.env.camera_stack, 2))
        points = output[:, :8].reshape(-1, 4, 2) * WAYPOINT_SCALE_M
        half_width = self.env.track.tracks[0].half_width.median()
        heading = output[:, 9] * torch.pi
        return (
            output[:, 8] * half_width,
            heading.sin(),
            heading.cos(),
            points[..., 0],
            points[..., 1],
        )

    def _error(
        self, seen: tuple[torch.Tensor, ...], truth: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        lateral, sin, cos, x, y = seen
        true_lateral, true_sin, true_cos, true_x, true_y = truth
        turn = torch.atan2(sin * true_cos - cos * true_sin, cos * true_cos + sin * true_sin)
        gaps = (lateral - true_lateral, turn, x - true_x, y - true_y)
        return torch.stack([gap.abs().mean() for gap in gaps])


class ChainSpeedFeatures(ChainFeatures, NoisyCameraSpeedFeatures):
    """The same for policies that also get a speed, read by the network from four pictures."""

    error_names = (*ChainFeatures.error_names, "speed_mps", "speed_bias_mps")

    def _road_state(self, *geometry):
        state, y = super()._road_state(*geometry)
        if self.source == NOISY:
            return state, y  # already holds the speed with the training errors
        speed = self._speed_seen() if self.source == NETWORK else self.env.v_forward
        return (*state, speed[:, None] / MAX_SPEED), y

    def _speed_seen(self) -> torch.Tensor:
        return self.output[:, SPEED_OUTPUT] * SPEED_SCALE_MPS

    def _error(
        self, seen: tuple[torch.Tensor, ...], truth: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        gap = self._speed_seen() - self.env.v_forward
        speed_errors = torch.stack((gap.abs().mean(), gap.mean()))
        return torch.cat((super()._error(seen, truth), speed_errors))


# Input set of the policy -> the features that can feed it from pictures.
class SentChainFeatures(ChainFeatures):
    """The same for policies that remember the commands they sent."""

    sees_sent_commands = True


class LongSentChainFeatures(SentChainFeatures):
    """Four remembered commands instead of two."""

    remembered = 4


CHAIN_FEATURES = {
    "F-cam-noisy": ChainFeatures,
    "F-cam-speed": ChainSpeedFeatures,
    "F-cam-lasting-sent": SentChainFeatures,
    "F-cam-lasting-sent4": LongSentChainFeatures,
    **dict.fromkeys(INPUTS, PictureFeatures),
}


def with_camera(base: type[VectorDeepRacerEnv]) -> type[VectorDeepRacerEnv]:
    """Adds the rendered picture to a state-vector environment.

    Args:
        base: The environment class to extend.

    Returns:
        A class that renders only while the network is driving.
    """

    class CameraPilotEnv(VisionDeepRacerEnv, base):
        def _observe_camera(self, env_ids: torch.Tensor | None = None) -> None:
            if self.feature_set.source == NETWORK:
                super()._observe_camera(env_ids)

        def _obs_groups(self) -> dict[str, torch.Tensor]:
            # The policy reads the state only. Pictures here would fill the GPU memory.
            groups = super()._obs_groups()
            groups.pop("camera")
            return groups

    return with_stall_termination(CameraPilotEnv)


def camera_model(vary: bool) -> DomainRandomizationCamera:
    """Describes the car's camera, as in the picture corpus.

    Args:
        vary: Give every car its own lens, 1.5 cm more or less height and 2 degrees of tilt.

    Returns:
        The camera stage of the experiment.
    """
    height = -0.025  # metres from the simulator's default mount to the measured one
    return DomainRandomizationCamera(
        car_lens={"f": NOMINAL_F_PX, "k1": NOMINAL_K1},
        car_lens_f_range=DEFAULT_F_RANGE if vary else None,
        car_lens_k1_range=DEFAULT_K1_RANGE if vary else None,
        camera_jitter={"pitch_deg": 2.0} if vary else False,
        camera_mount_height_m=(height - 0.015, height + 0.015) if vary else height,
    )


def named_camera(camera: CameraRanges) -> DomainRandomizationCamera:
    """Describes lens and mount of a named set; ``LapLook`` changes the colours.

    Args:
        camera: The cameras of the set.
    """
    heights = tuple(Mount(height, REAL.tilt_deg).height_change_m for height in camera.height_m)
    lowest, highest = camera.tilt_deg
    spread = (highest - lowest) / 2
    varies = camera.focal_px[0] < camera.focal_px[1]
    return DomainRandomizationCamera(
        car_lens={"f": mean(camera.focal_px), "k1": mean(camera.lens_bend)},
        car_lens_f_range=camera.focal_px if varies else None,
        car_lens_k1_range=camera.lens_bend if varies else None,
        camera_jitter={"pitch_deg": spread} if spread > 0 else False,
        camera_mount_height_m=heights,
    )


def tilt_setting_deg(camera: CameraRanges | None) -> float:
    """Gives the simulator's camera tilt; the older studies used 12.3 for it.

    Args:
        camera: See ``ChainTest``.
    """
    if camera is None:
        return 12.3
    return Mount(REAL.height_m, mean(camera.tilt_deg)).tilt_setting_deg


def camera_spec(test: ChainTest) -> ExperimentSpec:
    """Joins the policy test's car and rules with the camera of the picture corpus.

    Args:
        test: The test to describe.

    Returns:
        The full experiment description.
    """
    job = Job(test.arm, test.speed, "A4", 0, test.out, protocol=S2D)
    _, evaluation = specs(job, "full")
    own = test.camera
    camera = camera_model(test.vary_camera) if own is None else named_camera(own)
    camera = (
        CameraEnvironment(
            render="madrona",
            backend=test.backend,
            resolution=(320, 240),
            fov=82.0,
            camera_tilt_deg=tilt_setting_deg(test.camera),
            frame_stack=4,
            tracks=(test.track,),
            num_envs=test.cars,
        )
        >> camera
        >> VectorPolicy()
    ).build()
    env = replace(
        evaluation.env,
        modality=camera.env.modality,
        render=camera.env.render,
        backend=camera.env.backend,
        resolution=camera.env.resolution,
        fov=camera.env.fov,
        camera_tilt_deg=camera.env.camera_tilt_deg,
        frame_stack=camera.env.frame_stack,
        tracks=camera.env.tracks,
        num_envs=camera.env.num_envs,
        feature_set=CHAIN_FEATURES[test.arm],
        wheel_speeds="rolling",
    )
    return replace(
        evaluation,
        env=env,
        obs_dr=camera.obs_dr,
        action_dr=replace(evaluation.action_dr, **PLANTS[test.plant]),
        seed=test.scenario_seed,
    )


def build_sim(test: ChainTest, spec: ExperimentSpec) -> VectorDeepRacerEnv:
    """Builds the simulator with the lap time limit of the policy tests.

    Args:
        test: The test being run.
        spec: Its description from ``camera_spec``.

    Returns:
        The simulator, standing at the first scenario of every car.
    """
    if test.backend == "gpu":
        import gs_madrona  # noqa: F401  (sets its own cache folder when imported)

        cache = Path(environ["XDG_CACHE_HOME"]) / "madrona"
        cache.mkdir(parents=True, exist_ok=True)
        environ["MADRONA_ROOT_CACHE_DIR"] = str(cache)
    sim = make_sim(spec, spec.seed, cap_wheel_speed=True, adapt_env=with_camera)
    sim.episode_time_guard_s = evaluation_limit_s(sim.track.total_len_env, test.speed)
    sim.max_episode_length = lap_guard_steps(sim.episode_time_guard_s, sim.dt)
    give_new_cars(sim, spec)
    return sim


class Aside:
    """Measures how far each car drives beside the middle of the road."""

    def __init__(self, sim: VectorDeepRacerEnv) -> None:
        self.metres = torch.zeros(sim.num_envs, device=sim.device)
        self.steps = torch.zeros(sim.num_envs, device=sim.device)

    def __call__(
        self, station: torch.Tensor, active: torch.Tensor, info: dict[str, torch.Tensor]
    ) -> None:
        """Adds one step of the cars that still drive their first lap.

        Args:
            station: Position along the track in metres; not used.
            active: Which cars still drive their first lap.
            info: The simulator's values of this step.
        """
        self.metres += torch.where(active, info["lateral"].abs(), 0.0)
        self.steps += active

    def mean_m(self) -> list[float]:
        """Mean distance from the middle in metres, one value per car."""
        return (self.metres / self.steps).tolist()


@torch.inference_mode()
def drive(sim: VectorDeepRacerEnv, runner, condition: Condition, trace: bool = False) -> dict:
    """Drives one first lap per car, always from the same starts.

    Args:
        sim: The simulator from ``build_sim``.
        runner: The rsl-rl runner that holds the policy network.
        condition: What drives.
        trace: Keep the network's error at every step in ``sim.feature_set.trace``.

    Returns:
        Lap results per car, plus the network's mean errors for ``NETWORK``.
    """
    features = sim.feature_set
    features.source, features.errors = condition.source, []
    features.trace = [] if trace and condition.source == NETWORK else None
    if condition.network is not None:
        features.load_network(condition.network)
    policy = condition.policy
    if isinstance(policy, Path):
        # Only the driving network: the critic's inputs differ between trainings.
        runner.load(str(policy), {"actor": True}, map_location=str(sim.device))
        policy = runner.get_inference_policy(device=str(sim.device))
    if condition.base is not None:
        policy = CorrectedDriver(condition.base, policy, condition.correction_size)
    sim.reset_scenarios()
    everyone = torch.arange(sim.num_envs, device=sim.device)
    sim.reset_idx(everyone)
    sim._post_physics(everyone)
    aside = Aside(sim)
    cars = range(sim.num_envs)
    same = {
        "direction": [sim.scenarios.entries[car].direction for car in cars],
        "turning_radius_m": turning_radii(sim, cars),
    }
    laps = first_laps(sim, policy, on_step=aside)
    row = {key: laps[key] for key in LAP_FACTS} | same
    row["tracks"], row["control_dt_s"] = laps["tracks"], laps["control_dt_s"]
    row["aside_m"] = aside.mean_m()
    if features.errors:
        means = torch.stack(features.errors).mean(0).tolist()
        row["network_error"] = dict(zip(features.error_names, means, strict=True))
    return row


def save_trace(path: Path, rows: list[torch.Tensor]) -> None:
    """Writes what the network read and the truth, for every step and car.

    Args:
        path: The ``.npz`` file to write.
        rows: One table per step from ``ChainFeatures._trace_row``.
    """
    table = torch.stack(rows).cpu().numpy().astype(np.float32)
    # Each block of ten: lateral (m), heading (rad), four forward and four left metres.
    np.savez_compressed(path, step=table[..., 0], seen=table[..., 1:11],
                        truth=table[..., 11:21], speed=table[..., 21])


def run_chain_test(test: ChainTest) -> str:
    """Runs every condition on one track and writes ``<track>.json``.

    Args:
        test: The track, car and conditions.

    Returns:
        The track name.
    """
    from rsl_rl.runners import OnPolicyRunner

    from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg
    from deepracer_genesis.seeding import seed_everything

    register()
    add_new_cars()
    test.out.mkdir(parents=True, exist_ok=True)
    seed_everything(test.scenario_seed)
    spec = camera_spec(test)
    sim = build_sim(test, spec)
    dressed = test.camera is not None and test.camera.changes_pictures
    if dressed:
        sim.feature_set.look = LapLook(sim.num_envs, test.camera, sim.device)
    cfg = spec_to_train_cfg(spec)
    cfg["logger"] = "tensorboard"
    runner = OnPolicyRunner(sim, cfg, None, device=str(sim.device))
    result = {"track": test.track, "plant": test.plant, "cars": test.cars,
              "scenario_seed": test.scenario_seed, "conditions": {}}
    for condition in test.conditions:
        if dressed:
            seed_everything(test.scenario_seed)  # every condition meets the same colours
        row = drive(sim, runner, condition, test.trace)
        if sim.feature_set.trace:
            sim.feature_set.save_trace(test.out / f"{test.track}_{condition.name}.npz")
        result["conditions"][condition.name] = row
        ends = dict(Counter(row["terminal"]))
        clean = np.mean(np.array(row["terminal"]) == 0)
        print(f"{test.track} {condition.name} clean {clean:.3f} ends {ends} "
              f"{row.get('network_error', '')}", flush=True)
        (test.out / f"{test.track}.json").write_text(dumps(result))
    return test.track


def run_logged(test: ChainTest) -> str:
    """Runs one test with its output in ``<track>.log``.

    Args:
        test: The test to run.

    Returns:
        The track name.
    """
    test.out.mkdir(parents=True, exist_ok=True)
    log_file = test.out / f"{test.track}.log"
    with log_file.open("w", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        return run_chain_test(test)


@contextmanager
def gpu_turn(lock: Path) -> Iterator[None]:
    """Waits until no other job of ours uses the GPU, and keeps it until the end.

    Args:
        lock: The lock file that every GPU job here shares.
    """
    with lock.open() as handle:
        flock(handle, LOCK_EX)
        yield


def run_chain_tests(tests: Sequence[ChainTest], parallel: int) -> None:
    """Runs one fresh process per track.

    Args:
        tests: The tests, one per track.
        parallel: How many share the GPU at once.
    """
    with ProcessPoolExecutor(parallel, get_context("spawn"), max_tasks_per_child=1) as pool:
        for track in pool.map(run_logged, tests):
            print(f"finished {track}", flush=True)
    print("ALL END", flush=True)
