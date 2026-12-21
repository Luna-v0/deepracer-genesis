"""Train and evaluate one waypoint configuration with the sight-speed protocol."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import asdict

# isort: split
from dataclasses import replace
from hashlib import sha256
from json import dumps
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from experiments.policy_protocol import PILOT_SEEDS as SEEDS
from experiments.sight_speed_pilot import CARS_PER_TRACK

# isort: split
from experiments.sight_speed_pilot import EVAL_SEED

# isort: split
from experiments.sight_speed_pilot import build_spec as sight_speed_spec

# isort: split
from experiments.sight_speed_pilot import first_laps

# isort: split
from experiments.sight_speed_pilot import make_sim
from experiments.waypoint_policy_bends import BendScorer
from experiments.waypoint_policy_features import ARMS

# isort: split
from experiments.waypoint_policy_features import WaypointFeatures

if TYPE_CHECKING:
    from deepracer_genesis.experiment.spec import ExperimentSpec

ITERATIONS = 360
TRANSITIONS = 2_211_840
CAP_MPS = 2.0
SCHEMA = 1


def specs(
    arm: str, seed_index: int, smoke: bool
) -> tuple[ExperimentSpec, ExperimentSpec]:
    spec = sight_speed_spec(2.0, CAP_MPS, seed_index, ITERATIONS)
    assert spec.env is not None
    horizon = spec.total_env_steps // (ITERATIONS * spec.env.num_envs)
    tracks = tuple(sorted(spec.eval.real_tracks))
    if (
        spec.seed != SEEDS[seed_index]
        or spec.total_env_steps != TRANSITIONS
        or len(spec.env.tracks) != 47
        or len(tracks) != 12
        or set(tracks) & set(spec.env.tracks)
    ):
        raise ValueError("The source pilot split, seeds or budget changed")
    env = replace(spec.env, feature_set=WaypointFeatures, feature_params={"arm": arm})
    evaluation = replace(
        env,
        tracks=tracks,
        num_envs=CARS_PER_TRACK * len(tracks),
        episode_length_s=90.0,
        laps_target=1,
    )
    if smoke:
        # Keep one track from each side of the split and use the same real PPO
        # and first-episode code. Shorten only the smoke's size and duration.
        env = replace(env, backend="cpu", num_envs=4, tracks=env.tracks[:1])
        evaluation = replace(
            evaluation,
            backend="cpu",
            num_envs=4,
            tracks=tracks[:1],
            episode_length_s=2.0,
        )
    spec = replace(spec, env=env, group="waypoint_policy_pilot", variant=arm)
    if smoke:
        spec = replace(spec, total_env_steps=env.num_envs * horizon)
    return spec, replace(spec, env=evaluation)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed_index", type=int, choices=range(len(SEEDS)))
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    from rsl_rl.runners import OnPolicyRunner

    from deepracer_genesis.algorithms.rsl_rl import learn
    from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg
    from deepracer_genesis.seeding import seed_everything

    spec, evaluation = specs(args.arm, args.seed_index, args.smoke)
    iterations = 1 if args.smoke else ITERATIONS
    start = perf_counter()
    seed_everything(spec.seed)
    cfg = spec_to_train_cfg(spec)
    cfg.update(logger="tensorboard", save_interval=iterations + 1)

    count, spacing = ARMS[args.arm]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    config = {
        "train": spec.to_dict(),
        "evaluation": evaluation.to_dict(),
        "evaluation_seed": EVAL_SEED,
        "train_config": cfg,
        "arm": args.arm,
        "count": count,
        "spacing_m": spacing,
        "iterations": iterations,
        "smoke": args.smoke,
    }
    serialized = dumps(config, indent=2, sort_keys=True)
    config_hash = sha256(serialized.encode()).hexdigest()
    if (out / "first_laps.json").exists():
        raise FileExistsError(f"Completed run already exists in {out}")
    (out / "config.json").write_text(serialized, encoding="utf-8")
    print(f"{args.arm} seed={spec.seed} config_sha256={config_hash}", flush=True)

    sim = make_sim(spec, spec.seed)
    runner = OnPolicyRunner(sim, cfg, str(out), device=str(sim.device))
    train_start = perf_counter()
    learn(runner, num_learning_iterations=iterations, init_at_random_ep_len=False)
    train_s = perf_counter() - train_start
    runner.save(str(out / "model.pt"))
    policy = runner.get_inference_policy(device=str(sim.device))

    eval_start = perf_counter()
    eval_sim = make_sim(evaluation, EVAL_SEED)
    assert eval_sim.scenarios is not None
    scenarios = dumps([asdict(s) for s in eval_sim.scenarios.entries], sort_keys=True)
    (out / "scenarios.json").write_text(scenarios, encoding="utf-8")
    bends = BendScorer(eval_sim.track, max_step_m=1.5 * CAP_MPS * eval_sim.dt)
    lap_data = first_laps(eval_sim, policy, on_step=bends.observe)
    record = {
        "schema": SCHEMA,
        "smoke": args.smoke,
        "arm": args.arm,
        "count": count,
        "spacing_m": spacing,
        "reach_m": count * spacing,
        "cap_mps": CAP_MPS,
        "seed": spec.seed,
        "iterations": iterations,
        "train_steps": spec.total_env_steps,
        "config_sha256": config_hash,
        "scenario_sha256": sha256(scenarios.encode()).hexdigest(),
        "train_s": train_s,
        "evaluation_s": perf_counter() - eval_start,
        "wall_s": perf_counter() - start,
        "bends": bends.record(),
        **lap_data,
    }
    staging = out / "first_laps.json.tmp"
    staging.write_text(dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    staging.replace(out / "first_laps.json")
    print(
        f"Measured timing: {train_s:.2f}s training, {record['wall_s']:.2f}s total.",
        flush=True,
    )


if __name__ == "__main__":
    main()
