"""Shared helpers of the corner diagnosis: load a saved policy and build its sim on the CPU."""

from __future__ import annotations

from dataclasses import replace
from json import loads
from pathlib import Path
from typing import TYPE_CHECKING, Any

from experiments.campaign.cell import make_policy_env, specs
from experiments.campaign.jobs import Job
from experiments.places import WORKTREES

if TYPE_CHECKING:
    from deepracer_genesis.experiment.spec import ExperimentSpec

S2D = WORKTREES / "campaign/logs/campaign/s2d"

# One change per name; the scenario bank keeps every other draw identical.
DR_OFF: dict[str, dict[str, Any]] = {
    "all_on": {},
    "offset": {"steer_curve_offset_deg": (0.0, 0.0)},
    "gain": {"steer_curve_left_gain": (1.0, 1.0), "steer_curve_right_gain": (1.0, 1.0)},
    "delay": {"throttle_start_delay_s": None},
    "deadband": {"throttle_deadband_range": (0.0, 0.0)},
    "mps": {"throttle_mps_per_unit": (2.2, 2.2)},
}
DR_OFF["steering"] = {**DR_OFF["offset"], **DR_OFF["gain"]}
DR_OFF["throttle"] = {**DR_OFF["delay"], **DR_OFF["deadband"], **DR_OFF["mps"]}
DR_OFF["all_off"] = {**DR_OFF["steering"], **DR_OFF["throttle"]}


def load_job(run_dir: Path) -> tuple[Job, dict]:
    """Rebuild the job of one finished run from its record."""
    r = loads((run_dir / "run.json").read_text())
    job = Job(r["arm"], r["speed_mps"], r["layout"], r["seed_index"], run_dir,
              r["control"], r["protocol"], r["reward"])
    return job, r


def eval_env(job: Job, dr: str = "all_on", tracks: tuple[str, ...] | None = None,
             cars: int = 16):
    """Build the first-lap evaluation sim on the CPU with one DR part changed."""
    spec, evaluation = specs(job, "full")
    env = replace(evaluation.env, backend="cpu", wheel_speeds="equal")
    if tracks is not None:
        env = replace(env, tracks=tracks, num_envs=cars * len(tracks))
    evaluation = replace(evaluation, env=env,
                         action_dr=replace(evaluation.action_dr, **DR_OFF[dr]))
    return make_policy_env(evaluation, job, per_track_limit=True), spec


def load_policy(run_dir: Path, sim, spec: ExperimentSpec):
    """Load the deterministic (mean action) policy of one run."""
    from rsl_rl.runners import OnPolicyRunner

    from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg

    cfg = spec_to_train_cfg(spec)
    cfg["logger"] = "tensorboard"
    runner = OnPolicyRunner(sim, cfg, None, device=str(sim.device))
    runner.load(str(next(run_dir.glob("attempt-*")) / "model.pt"), map_location=str(sim.device))
    return runner.get_inference_policy(device=str(sim.device)), runner


def fit_differential(sim) -> None:
    """Give each wheel its own rolling speed, as a car with differentials has.

    The library sends one speed to all four wheels. This patch is for diagnosis only.
    """
    import torch

    from deepracer_genesis.physics.limits import FRONT_TRACK_M, WHEELBASE_M

    car = sim.car
    names = {j.dof_idx_local: j.name for j in car.entity.joints
             if j.name.endswith("wheel_joint")}
    side = [1.0 if "left" in names[d] else -1.0 for d in car.wheel_dofs]
    front = [WHEELBASE_M if "front" in names[d] else 0.0 for d in car.wheel_dofs]

    def drive(steer, speed) -> None:
        car.entity.control_dofs_position(car.steer_targets(steer), car.steer_dofs)
        kappa = torch.tan(steer) / WHEELBASE_M
        ratio = [torch.sqrt((1 - kappa * s * FRONT_TRACK_M / 2) ** 2 + (kappa * x) ** 2)
                 for s, x in zip(side, front, strict=True)]
        omega = speed * torch.cat(ratio, dim=1) / car.wheel_radius
        car.entity.control_dofs_velocity(omega, car.wheel_dofs)

    car.drive = drive
