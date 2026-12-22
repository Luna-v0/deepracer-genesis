"""Replay saved S2 capped policies on the held-out first laps and log the speed chain."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import replace
from json import loads
from pathlib import Path

import numpy as np
import torch

from deepracer_genesis.envs import mdp
from experiments.campaign.cell import make_policy_env
from experiments.campaign.cell import specs
from experiments.campaign.jobs import CAPPED
from experiments.campaign.jobs import Job
from experiments.sight_speed_pilot import first_laps

FIELDS = (
    "steer_action", "speed_action", "throttle", "drive_mps", "target_mps",
    "shaped_mps", "v_forward", "progress_m", "lateral", "heading_err",
    "half_width", "yaw_rate", "active",
)


def replay(
    run_dir: Path, out: Path, episode_s: float = 90.0, *, force_go: bool = False
) -> None:
    """Re-run one cell's first laps and save per-step arrays; optionally forbid stopping."""
    from rsl_rl.runners import OnPolicyRunner

    from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg

    record = loads((run_dir / "run.json").read_text())
    attempt = next(run_dir.glob("attempt-*"))
    job = Job(record["arm"], record["speed_mps"], record["layout"],
              record["seed_index"], run_dir, record["control"])
    assert job.control == CAPPED
    spec, evaluation = specs(job, "full")
    evaluation = replace(evaluation, env=replace(evaluation.env, episode_length_s=episode_s))
    cfg = spec_to_train_cfg(spec)
    cfg["logger"] = "tensorboard"
    sim = make_policy_env(evaluation, job)
    runner = OnPolicyRunner(sim, cfg, None, device=str(sim.device))
    runner.load(str(attempt / "model.pt"))
    trained = runner.get_inference_policy(device=str(sim.device))

    def policy(obs):
        action = trained(obs)
        if force_go:
            # Counterfactual: keep the steering, always command full speed (the cap).
            action = torch.cat((action[:, :1], torch.ones_like(action[:, 1:])), dim=1)
        return action

    rows: dict[str, list[np.ndarray]] = {k: [] for k in FIELDS}

    def on_step(station, active, info) -> None:
        cmd = info["applied_actions"]
        x = (cmd[:, 1] + 1) * 0.5
        thr = (sim.action_dr["throttle_scale"] * (-1.2 * x**2 + 2.2 * x)).clamp(0, 1)
        _, drive = mdp.map_command(sim, cmd)
        drive = drive[:, 0]
        vals = {
            "steer_action": cmd[:, 0], "speed_action": cmd[:, 1], "throttle": thr,
            "drive_mps": drive, "target_mps": drive.clamp_max(sim.cfg["action"]["max_speed"]),
            "shaped_mps": sim._v_cmd[:, 0], "v_forward": info["v_forward"],
            "progress_m": info["progress_m"], "lateral": info["lateral"],
            "heading_err": info["heading_err"], "half_width": info["half_width"],
            "yaw_rate": info["yaw_rate"].reshape(sim.num_envs, -1)[:, -1],
            "active": active.float(),
        }
        for k, v in vals.items():
            rows[k].append(v.detach().float().cpu().numpy())

    # map_command reads the per-env DR draws, which reset_idx redraws for done
    # rows before on_step runs; those rows are inactive and masked below.
    dr = {
        "deadband": sim._throttle_deadband.cpu().numpy(),
        "mps": sim._throttle_mps.cpu().numpy(),
        **{k: v.cpu().numpy() for k, v in sim._start_stop.items()},
    }
    laps = first_laps(sim, policy, on_step=on_step)
    np.savez_compressed(
        out,
        **{k: np.stack(v) for k, v in rows.items()},
        **{f"dr_{k}": v for k, v in dr.items()},
        terminal=np.array(laps["terminal"]),
        recorded_terminal=np.array(record["terminal"]),
        track_index=np.array(laps["track_index"]),
        tracks=np.array(laps["tracks"]),
        length_m=sim.track.total_len_env.cpu().numpy(),
    )
    agree = np.mean(np.array(laps["terminal"]) == np.array(record["terminal"]))
    print(f"{run_dir.name}: replay terminal agrees with run.json on {agree:.1%}", flush=True)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--force-go", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for run_dir in args.run_dirs:
        suffix = "_forcego" if args.force_go else ""
        replay(run_dir, args.out_dir / f"{run_dir.name}{suffix}.npz", force_go=args.force_go)


if __name__ == "__main__":
    main()
