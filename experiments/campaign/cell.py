"""Train and score a capped-speed or steer-only S2 policy."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import asdict

# isort: split
from dataclasses import replace
from hashlib import sha256
from json import dumps
from math import sqrt
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import torch

from deepracer_genesis.configs.lap_guard import lap_guard_steps
from deepracer_genesis.envs.rewards import SPEED_BAND_DEFAULTS, speed_band
from deepracer_genesis.experiment import ActionDRSpec
from deepracer_genesis.experiment.provenance import capture_provenance
from deepracer_genesis.measurements import real_steer_curve
from experiments.campaign.jobs import CAPPED

# isort: split
from experiments.campaign.jobs import CONTROLS, CURV, LEGACY, PLAIN, S2D

# isort: split
from experiments.campaign.jobs import SCHEMA

# isort: split
from experiments.campaign.jobs import SEEDS

# isort: split
from experiments.campaign.jobs import Job

# isort: split
from experiments.campaign.jobs import write_record
from experiments.campaign.stall import (
    STALL_DURATION_S,
    STALL_SPEED_MPS,
    with_stall_termination,
)
from experiments.sight_speed_pilot import EVAL_SEED

# isort: split
from experiments.sight_speed_pilot import STUDY

# isort: split
from experiments.sight_speed_pilot import first_laps

# isort: split
from experiments.sight_speed_pilot import make_sim
from experiments.waypoint_policy_features import FEATURE_ARMS
from experiments.waypoint_policy_pilot import ITERATIONS

# isort: split
from experiments.waypoint_policy_pilot import specs as pilot_specs

if TYPE_CHECKING:
    from tensordict import TensorDict

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from deepracer_genesis.experiment.spec import ExperimentSpec

MODES = ("full", "smoke", "timing")
MODE_ITERATIONS = {"full": ITERATIONS, "smoke": 1, "timing": 10}
THROTTLE_SCALE = 1.0
NOMINAL_MPS_PER_THROTTLE = 2.2


class SteerOnly:
    """Present one output to PPO and pass a fixed drive command to the sim."""

    num_actions = 1

    def __init__(self, sim: VectorDeepRacerEnv, speed_mps: float) -> None:
        self.sim = sim
        # Invert the navigation-node throttle curve at the nominal drive gain.
        # Use the same command on every car so ADR 0011 can still vary the plant.
        throttle = speed_mps / NOMINAL_MPS_PER_THROTTLE / THROTTLE_SCALE
        x = (2.2 - sqrt(2.2**2 - 4 * 1.2 * throttle)) / (2 * 1.2)
        self.speed_action = 2 * x - 1

    def __getattr__(self, name: str) -> Any:
        return getattr(self.sim, name)

    def step(
        self, steering: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        if steering.shape != (self.sim.num_envs, 1):
            raise ValueError("Expected one steering command per car")
        speed = torch.full_like(steering, self.speed_action)
        return self.sim.step(torch.cat((steering, speed), dim=1))


def specs(job: Job, mode: str) -> tuple[ExperimentSpec, ExperimentSpec]:
    """Keep the pilot split and PPO settings with both car ADRs enabled."""
    spec, evaluation = pilot_specs("A4", 0, mode == "smoke")
    assert spec.env is not None and evaluation.env is not None
    feature = {
        "feature_set": FEATURE_ARMS[job.arm],
        "feature_params": {"arm": job.layout, "inputs": job.arm},
    }
    if job.control == CAPPED:
        feature["max_speed"] = job.speed_mps
    dr = ActionDRSpec(
        steer_curve=real_steer_curve(),
        steer_curve_left_gain=(0.80, 1.20),
        steer_curve_right_gain=(0.80, 1.20),
        steer_curve_offset_deg=(-3.0, 6.0),
        throttle_scale=THROTTLE_SCALE,
        throttle_mps_per_unit=(1.7, 2.7),
        throttle_deadband_range=(0.28, 0.40),
        throttle_accel_limit=(0.3, 0.5),
        throttle_decel_limit=(0.8, 1.4),
        throttle_start_delay_s=(0.5, 0.7),
    )
    steps_per_iteration = spec.total_env_steps // (1 if mode == "smoke" else ITERATIONS)
    spec = replace(
        spec,
        env=replace(spec.env, **feature),
        action_dr=dr,
        eval=replace(spec.eval, keep_dr=("*",)),
        seed=SEEDS[job.seed_index],
        total_env_steps=MODE_ITERATIONS[mode] * steps_per_iteration,
        group="holiday_campaign_s2",
        variant=f"{job.arm}_{job.control}_{job.speed_mps:g}_{job.layout}",
    )
    held_out = replace(evaluation.env, **feature)
    if job.reward == CURV:
        spec = replace(
            spec,
            env=replace(
                spec.env,
                reward=speed_band,
                reward_params={
                    **SPEED_BAND_DEFAULTS,
                    "speed_shape": "curv",
                    "target_from": "truth",
                    # The default 2 m/s² barely binds on these tracks at 1 m/s.
                    "a_eff": 1.0,
                    "v_floor": 0.6,
                    "v_ceil": job.speed_mps,
                    # The environment charges the same terminal penalty for both failures.
                    "w_off": 0.0,
                },
            ),
            variant=f"{spec.variant}_curv",
        )
    if mode != "smoke":
        held_out = replace(held_out, episode_length_s=None)
    return spec, replace(spec, env=held_out, seed=EVAL_SEED)


def evaluation_limit_s(length_m: torch.Tensor, speed_mps: float) -> torch.Tensor:
    """Budget a first lap at the cell's cap or nominal steer-only speed."""
    return 1.5 * length_m.double() / speed_mps + 10.0


def make_policy_env(
    spec: ExperimentSpec, job: Job, *, per_track_limit: bool = False
) -> VectorDeepRacerEnv | SteerOnly:
    """Expose the selected action space with the same actuator in both modes."""
    capped = job.control == CAPPED
    sim = make_sim(
        spec,
        spec.seed,
        cap_wheel_speed=capped,
        adapt_env=with_stall_termination if job.protocol == S2D else None,
    )
    if per_track_limit:
        sim.episode_time_guard_s = evaluation_limit_s(
            sim.track.total_len_env, job.speed_mps
        )
        sim.max_episode_length = lap_guard_steps(sim.episode_time_guard_s, sim.dt)
    return sim if capped else SteerOnly(sim, job.speed_mps)


def run(job: Job, mode: str, out: Path) -> None:
    """Write a complete run record after training and all first episodes finish."""
    from rsl_rl.runners import OnPolicyRunner

    from deepracer_genesis.algorithms.rsl_rl import learn
    from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg
    from deepracer_genesis.seeding import seed_everything

    started = perf_counter()
    provenance = capture_provenance(__file__)
    study_provenance = capture_provenance(
        STUDY / "experiments/corner_kappa_policy/runner.py"
    )
    provenance["code"]["studies"] = study_provenance["code"]["driver"]
    spec, evaluation = specs(job, mode)
    assert spec.env is not None
    iterations = MODE_ITERATIONS[mode]
    seed_everything(spec.seed)
    cfg = spec_to_train_cfg(spec)
    cfg.update(logger="tensorboard", save_interval=iterations + 1)
    config = {
        "train": spec.to_dict(),
        "evaluation": evaluation.to_dict(),
        "evaluation_time_limit": "per_track_speed" if mode != "smoke" else "fixed",
        "train_config": cfg,
        "iterations": iterations,
        "speed_mps": job.speed_mps,
        "control": job.control,
        "nominal_mps_per_throttle": NOMINAL_MPS_PER_THROTTLE,
        "policy_action_dim": 2 if job.control == CAPPED else SteerOnly.num_actions,
        "mode": mode,
    }
    if job.protocol == S2D:
        config["stall_rule"] = {
            "speed_mps": STALL_SPEED_MPS,
            "duration_s": STALL_DURATION_S,
        }
    payload = dumps(config, sort_keys=True, indent=2)
    spec_hash = sha256(payload.encode()).hexdigest()
    (out / "config.json").write_text(payload, encoding="utf-8")
    print(f"{spec.variant} seed={spec.seed} spec_sha256={spec_hash}", flush=True)

    sim = make_policy_env(spec, job)
    runner = OnPolicyRunner(sim, cfg, str(out), device=str(sim.device))
    train_started = perf_counter()
    learn(runner, num_learning_iterations=iterations, init_at_random_ep_len=False)
    train_s = perf_counter() - train_started
    runner.save(str(out / "model.pt"))
    policy = runner.get_inference_policy(device=str(sim.device))

    eval_started = perf_counter()
    eval_sim = make_policy_env(evaluation, job, per_track_limit=mode != "smoke")
    scenarios = dumps([asdict(s) for s in eval_sim.scenarios.entries], sort_keys=True)
    (out / "scenarios.json").write_text(scenarios, encoding="utf-8")
    lap_data = first_laps(eval_sim, policy)
    record = {
        "schema": SCHEMA,
        "complete": True,
        "tag": "exploratory",
        "mode": mode,
        **job.identity(),
        "provenance": provenance,
        "spec_sha256": spec_hash,
        "scenario_sha256": sha256(scenarios.encode()).hexdigest(),
        "evaluation_seed": EVAL_SEED,
        "training_tracks": list(spec.env.tracks),
        "iterations": iterations,
        "train_steps": spec.total_env_steps,
        "train_s": train_s,
        "track_length_m": eval_sim.track.total_len_v.tolist(),
        "time_limit_s": eval_sim.episode_time_guard_s.tolist(),
        "evaluation_s": perf_counter() - eval_started,
        "wall_s": perf_counter() - started,
        **lap_data,
    }
    write_record(out / "run.json", record)
    print(f"Completed in {record['wall_s']:.2f}s", flush=True)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("speed", type=float)
    parser.add_argument("layout")
    parser.add_argument("seed_index", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("--control", choices=CONTROLS, default=CAPPED)
    parser.add_argument("--protocol", choices=(LEGACY, S2D), default=LEGACY)
    parser.add_argument("--reward", choices=(PLAIN, CURV), default=PLAIN)
    parser.add_argument("--mode", required=True, choices=MODES)
    args = parser.parse_args()
    run(
        Job(
            args.arm,
            args.speed,
            args.layout,
            args.seed_index,
            args.output,
            args.control,
            args.protocol,
            args.reward,
        ),
        args.mode,
        args.attempt,
    )


if __name__ == "__main__":
    main()
