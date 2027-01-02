"""Train and score one cell of the exploratory sight-speed pilot."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
from json import dumps
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from numpy.random import default_rng

from deepracer_genesis.datasets import ORIGINAL_TRACKS
from deepracer_genesis.datasets import PRINTED_TRACKS
from deepracer_genesis.datasets.splits import is_reserved_circuit
from deepracer_genesis.envs.rewards import reads
from deepracer_genesis.experiment import OBJECTIVE_VERSION
from deepracer_genesis.experiment import PPO
from deepracer_genesis.experiment import ActionDRSpec
from deepracer_genesis.experiment import Evaluation
from deepracer_genesis.experiment import FeatureEnvironment
from deepracer_genesis.experiment import VectorPolicy
from deepracer_genesis.experiment import build_folds
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg
from deepracer_genesis.measurements import real_steer_curve
from deepracer_genesis.randomization.catalog import BY_NAME
from deepracer_genesis.seeding import seed_everything
from experiments.places import STUDIES
from experiments.policy_protocol import CARS_PER_TRACK

# isort: split
from experiments.policy_protocol import EVAL_SEED, STALLED_CODE
from experiments.sight_speed_features import SIGHTS_M

# isort: split
from experiments.sight_speed_features import SightFeatures

if TYPE_CHECKING:
    from collections.abc import Callable

    from tensordict import TensorDict

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
    from deepracer_genesis.experiment.spec import ExperimentSpec

STUDY = STUDIES  # not needed here; ``campaign/cell.py`` and ``lens_corpus.py`` use it
STUDY_SEEDS = default_rng(1802).integers(0, 2**31 - 1, size=5).tolist()
STUDY_PPO = {
    "lr": 2.489930946898371e-4,
    "entropy_coef": 4.6109949355929575e-3,
    "epochs": 6,
    "minibatches": 8,
    "clip": 0.21731100810039858,
    "horizon_s": 5.6136076611515335,
    "lam_horizon_s": 0.30997976331699006,
}
TRAIN_CARS = 256
CAPS_MPS = (1.0, 2.0, 3.0, 4.0)
ROOT = Path("runs/exploratory_sight_speed")


@reads("v_forward")
def reward(env: VectorDeepRacerEnv) -> torch.Tensor:
    return env.v_forward.clamp_min(0.0) * env.dt


def study_spec(seed: int) -> ExperimentSpec:
    """Describe the drivers of the study ``corner_kappa_policy``, arm "A_classic".

    Args:
        seed: Training seed.

    Returns:
        The description; ``build_spec`` replaces its reward, length and inputs.
    """
    originals = [track for track in ORIGINAL_TRACKS if track not in PRINTED_TRACKS]
    held_out = tuple(build_folds(originals, 5, 0)[0])
    chain = (
        FeatureEnvironment(
            num_envs=TRAIN_CARS,
            tracks=tuple(track for track in originals if track not in held_out),
            lookahead_k=10,
            random_start=True,
            random_direction=BY_NAME["direction"].wide,
            max_speed=None,
            control_dt_s=0.07,
        )
        >> VectorPolicy(keys=("state",), mlp={"hidden": (256, 256), "activation": "relu"})
        >> PPO(**STUDY_PPO)
        >> Evaluation(real_tracks=held_out, charts=False, keep_dr=("direction",))
    )
    return chain.build(seed=seed, objective=OBJECTIVE_VERSION)


def build_spec(
    sight: float, cap: float, seed_index: int, iterations: int
) -> ExperimentSpec:
    spec = study_spec(STUDY_SEEDS[seed_index])
    env = replace(
        spec.env,
        max_speed=cap,
        feature_set=SightFeatures,
        feature_params={"sight_m": sight},
        episode_length_s=30.0,
        reward=reward,
        reward_scales={},
        reward_params={},
        crash_penalty=-10.0,
    )
    spec = replace(
        spec,
        env=env,
        action_dr=ActionDRSpec(steer_curve=real_steer_curve()),
        variant=f"d{sight:g}_cap{cap:g}",
        group="exploratory_sight_speed",
        eval_every_steps=0,
    )
    steps = iterations * TRAIN_CARS * spec_to_train_cfg(spec)["num_steps_per_env"]
    return replace(spec, total_env_steps=steps)


def make_sim(
    spec: ExperimentSpec,
    scenario_seed: int,
    *,
    cap_wheel_speed: bool = False,
    adapt_env: Callable[[type[VectorDeepRacerEnv]], type[VectorDeepRacerEnv]]
    | None = None,
) -> VectorDeepRacerEnv:
    from deepracer_genesis._gs import ensure_init
    from deepracer_genesis.crn import build_scenario_bank
    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

    class PilotEnv(VectorDeepRacerEnv):
        def _init_buffers(self, env_cfg: dict) -> None:
            self.sight_spawn_waypoint = torch.zeros(
                self.num_envs, dtype=torch.long, device=self.device
            )
            super()._init_buffers(env_cfg)

        def _scenario_batch(self, env_ids: torch.Tensor):
            batch = super()._scenario_batch(env_ids)
            if batch is not None:
                self.sight_spawn_waypoint[env_ids] = torch.tensor(
                    [scenario.waypoint for scenario in batch], device=self.device
                )
            return batch

    class CappedPilotEnv(PilotEnv):
        def _shape_speed(self, speed: torch.Tensor, dt: float) -> torch.Tensor:
            # ADR 0011 maps throttle to m/s independently of max_speed.
            target = speed.clamp_max(self.cfg["action"]["max_speed"])
            return super()._shape_speed(target, dt)

    assert spec.env is not None
    if any(is_reserved_circuit(t) for t in spec.env.tracks):
        raise ValueError("Pilot cannot use a reserved track")
    cfg = Builder(spec).sim_cfg()
    ensure_init(spec.env.backend)
    random_start = cfg["spawn"]["random_start"]
    # Construction has no scenario bank yet. Use the known waypoint-zero anchor
    # during construction, then use explicit scenario anchors for every trial.
    cfg["spawn"]["random_start"] = False
    env_class: type[VectorDeepRacerEnv] = (
        CappedPilotEnv if cap_wheel_speed else PilotEnv
    )
    if adapt_env is not None:
        env_class = adapt_env(env_class)
    sim = env_class(num_envs=spec.env.num_envs, env_cfg=cfg)
    cfg["spawn"]["random_start"] = random_start
    sim.attach_scenarios(build_scenario_bank(scenario_seed, 1, sim))
    ids = torch.arange(sim.num_envs, device=sim.device)
    sim.reset_idx(ids)
    sim._post_physics(ids)
    return sim


@torch.inference_mode()
def first_laps(
    sim: VectorDeepRacerEnv,
    policy: Callable[[TensorDict], torch.Tensor],
    *,
    on_step: Callable[[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]], None]
    | None = None,
) -> dict:
    sim.enable_step_snapshot()
    device = sim.device
    active = torch.ones(sim.num_envs, dtype=torch.bool, device=device)
    terminal = torch.full((sim.num_envs,), -1, dtype=torch.long, device=device)
    steps = torch.zeros_like(terminal)
    speed_sum = torch.zeros(sim.num_envs, device=device)
    lap_fraction = torch.zeros_like(speed_sum)
    has_stalls = False
    max_steps = int(torch.as_tensor(sim.max_episode_length).max())
    for _ in range(max_steps):
        if on_step is not None:
            station = sim.progress_m.clone()
        _, _, dones, _ = sim.step(policy(sim.get_observations()))
        info = sim.step_info
        if on_step is not None:
            on_step(station, active, info)
        steps += active.long()
        valid = active & ~info["nonfinite"]
        speed_sum += torch.where(valid, info["v_forward"], 0.0)
        lap_fraction = torch.where(
            valid, info["laps_done"].clamp(0.0, 1.0), lap_fraction
        )
        new = active & dones
        # Pre-reset flags, ordered from lowest to highest priority.
        reason = torch.where(info["time_out"], 3, -1)
        if "stalled" in info:
            has_stalls = True
            reason = torch.where(info["stalled"], STALLED_CODE, reason)
        reason = torch.where(info["flipped"], 2, reason)
        reason = torch.where(info["offtrack"], 1, reason)
        reason = torch.where(info["success"], 0, reason)
        reason = torch.where(info["nonfinite"], 4, reason)
        terminal = torch.where(new, reason, terminal)
        active = active & ~dones
        if not active.any():
            break
    if active.any():
        raise RuntimeError("Some first episodes exceeded the configured time limit")
    if (terminal < 0).any():
        raise RuntimeError("Some first episodes ended without a termination reason")
    return {
        "track_index": sim.track.variant_idx.tolist(),
        "tracks": list(sim.track.names),
        "terminal": terminal.tolist(),
        "termination_codes": {
            "clean": 0,
            "offtrack": 1,
            "flip": 2,
            "timeout": 3,
            "nonfinite": 4,
            **({"stalled": STALLED_CODE} if has_stalls else {}),
        },
        "lap_fraction": lap_fraction.tolist(),
        "active_steps": steps.tolist(),
        "forward_speed_sum": speed_sum.tolist(),
        "control_dt_s": sim.dt,
    }


def main() -> None:
    from rsl_rl.runners import OnPolicyRunner

    from deepracer_genesis.algorithms.rsl_rl import learn

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("sight", type=float, choices=SIGHTS_M)
    parser.add_argument("cap", type=float, choices=CAPS_MPS)
    parser.add_argument("seed_index", type=int, choices=(0, 1, 2))
    parser.add_argument("iterations", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    spec = build_spec(args.sight, args.cap, args.seed_index, args.iterations)
    out = ROOT / ("smoke" if args.smoke else f"{spec.variant}_{spec.seed}")
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(spec.seed)
    cfg = spec_to_train_cfg(spec)
    cfg["logger"] = "tensorboard"
    cfg["save_interval"] = args.iterations + 1
    eval_tracks = tuple(sorted(spec.eval.real_tracks))
    assert spec.env is not None and not set(eval_tracks) & set(spec.env.tracks)
    eval_spec = replace(
        spec,
        env=replace(
            spec.env,
            tracks=eval_tracks,
            num_envs=CARS_PER_TRACK * len(eval_tracks),
            episode_length_s=90.0,
            laps_target=1,
        ),
    )
    config = {
        "train": spec.to_dict(),
        "evaluation": eval_spec.to_dict(),
        "evaluation_seed": EVAL_SEED,
        "train_config": cfg,
    }
    serialized = dumps(config, indent=2, sort_keys=True)
    config_hash = sha256(serialized.encode()).hexdigest()
    (out / "config.json").write_text(serialized)
    print(
        f"exploratory {spec.variant} seed={spec.seed} config_sha256={config_hash}",
        flush=True,
    )
    start = perf_counter()
    sim = make_sim(spec, spec.seed)
    runner = OnPolicyRunner(sim, cfg, str(out), device=str(sim.device))
    train_start = perf_counter()
    learn(runner, num_learning_iterations=args.iterations, init_at_random_ep_len=False)
    train_s = perf_counter() - train_start
    runner.save(str(out / "model.pt"))
    policy = runner.get_inference_policy(device=str(sim.device))
    eval_start = perf_counter()
    eval_sim = make_sim(eval_spec, EVAL_SEED)
    lap_data = first_laps(eval_sim, policy)
    record = {
        "sight_m": args.sight,
        "cap_mps": args.cap,
        "seed": spec.seed,
        "iterations": args.iterations,
        "train_steps": spec.total_env_steps,
        "config_sha256": config_hash,
        "train_s": train_s,
        "evaluation_s": perf_counter() - eval_start,
        "wall_s": perf_counter() - start,
        **lap_data,
    }
    (out / "first_laps.json").write_text(dumps(record, indent=2))
    print(
        f"Measured timing: {train_s:.2f}s training, {record['wall_s']:.2f}s total.",
        flush=True,
    )


if __name__ == "__main__":
    main()
