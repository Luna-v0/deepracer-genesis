"""Train one campaign cell on the CPU, with or without per-wheel (differential) drive speeds."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import replace
from json import dumps
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.campaign.cell import MODE_ITERATIONS, make_policy_env, specs
from experiments.campaign.jobs import S2D, SEEDS, Job
from experiments.corner_lib import DR_OFF, fit_differential
from experiments.sight_speed_pilot import first_laps


def main() -> None:
    p = ArgumentParser(description=__doc__)
    p.add_argument("arm")
    p.add_argument("speed", type=float)
    p.add_argument("seed_index", type=int)
    p.add_argument("--plant", choices=("stock", "diff", "library"), required=True)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    from rsl_rl.runners import OnPolicyRunner

    from deepracer_genesis.algorithms.rsl_rl import learn
    from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg
    from deepracer_genesis.seeding import seed_everything

    out = Path("logs/corner/train") / f"{a.arm}_{a.speed}_{a.plant}_s{a.seed_index}"
    out.mkdir(parents=True, exist_ok=True)
    job = Job(a.arm, a.speed, "A4", a.seed_index, out, protocol=S2D)
    spec, evaluation = specs(job, "full")
    mode = "rolling" if a.plant == "library" else "equal"
    spec = replace(spec, env=replace(spec.env, backend="cpu", wheel_speeds=mode))
    evaluation = replace(evaluation, env=replace(evaluation.env, backend="cpu", wheel_speeds=mode))
    assert spec.seed == SEEDS[a.seed_index]
    seed_everything(spec.seed)
    cfg = spec_to_train_cfg(spec)
    cfg.update(logger="tensorboard", save_interval=MODE_ITERATIONS["full"] + 1)
    started = perf_counter()
    sim = make_policy_env(spec, job)
    if a.plant == "diff":
        fit_differential(sim)
    runner = OnPolicyRunner(sim, cfg, str(out), device="cpu")
    learn(runner, num_learning_iterations=MODE_ITERATIONS["full"], init_at_random_ep_len=False)
    runner.save(str(out / "model.pt"))
    policy = runner.get_inference_policy(device="cpu")
    result = {"train_s": perf_counter() - started}
    for dr in ("all_on", "offset", "all_off"):
        ev = replace(evaluation, action_dr=replace(evaluation.action_dr, **DR_OFF[dr]))
        esim = make_policy_env(ev, job, per_track_limit=True)
        if a.plant == "diff":
            fit_differential(esim)
        laps = first_laps(esim, policy)
        t = np.array(laps["terminal"])
        result[dr] = {k: laps[k] for k in ("terminal", "lap_fraction", "track_index", "tracks")}
        print(f"DONE {out.name} {dr} clean {np.mean(t == 0):.3f} off {np.mean(t == 1):.3f} "
              f"stall {np.mean(t == 5):.3f} train_s {result['train_s']:.0f}", flush=True)
    (out / "result.json").write_text(dumps(result))


if __name__ == "__main__":
    main()
