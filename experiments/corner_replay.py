"""Replay saved S2d policies on the CPU: one DR part off at a time, or on the training tracks."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from experiments.corner_lib import DR_OFF, S2D, eval_env, load_job, load_policy
from experiments.sight_speed_pilot import first_laps


def car_draws(sim) -> dict[str, np.ndarray]:
    """Read the per-car draws and spawn of the current (first) episodes."""
    out = {
        "off": sim._steer_curve_off_deg, "g_l": sim._steer_curve_g_l,
        "g_r": sim._steer_curve_g_r, "deadband": sim._throttle_deadband,
        "mps": sim._throttle_mps, "dir": sim.dir_sign,
    }
    n = sim.num_envs
    return {k: (v.reshape(n).cpu().numpy().copy() if v is not None else np.zeros(n))
            for k, v in out.items()}


def replay(run_dir: Path, out: Path, dr: str, train_tracks: bool, cars: int) -> None:
    """Score one policy's first laps and save the result and per-step traces."""
    job, record = load_job(run_dir)
    tracks = tuple(sorted(record["training_tracks"])) if train_tracks else None
    sim, spec = eval_env(job, dr, tracks, cars)
    policy, _ = load_policy(run_dir, sim, spec)
    draws = car_draws(sim)
    keys = ("lateral", "heading_err", "v_forward", "progress_m", "half_width")
    rows: dict[str, list] = {k: [] for k in (*keys, "steer", "speed", "x", "y", "active")}

    def on_step(station, active, info) -> None:
        for k in keys:
            rows[k].append(info[k].cpu().numpy().copy())
        act, pos = info["applied_actions"].cpu().numpy(), info["base_pos"].cpu().numpy()
        for k, v in (("steer", act[:, 0]), ("speed", act[:, 1]),
                     ("x", pos[:, 0]), ("y", pos[:, 1]), ("active", active.cpu().numpy())):
            rows[k].append(v.copy())

    laps = first_laps(sim, policy, on_step=on_step)
    np.savez_compressed(
        out, **{k: np.stack(v).astype(np.float32) for k, v in rows.items()},
        **{f"dr_{k}": v for k, v in draws.items()},
        terminal=np.array(laps["terminal"]), lap_fraction=np.array(laps["lap_fraction"]),
        track_index=np.array(laps["track_index"]), tracks=np.array(laps["tracks"]),
        length_m=sim.track.total_len_env.cpu().numpy(),
    )
    t = np.array(laps["terminal"])
    agree = ""
    if dr == "all_on" and not train_tracks:
        agree = f" agrees with run.json {np.mean(t == np.array(record['terminal'])):.1%}"
    print(f"DONE {out.stem} clean {np.mean(t == 0):.3f} off {np.mean(t == 1):.3f} "
          f"stall {np.mean(t == 5):.3f}{agree}", flush=True)


def main() -> None:
    p = ArgumentParser(description=__doc__)
    p.add_argument("out_dir", type=Path)
    p.add_argument("runs", nargs="+", help="run folders relative to s2d/")
    p.add_argument("--dr", nargs="+", default=["all_on"], choices=list(DR_OFF))
    p.add_argument("--train-tracks", action="store_true")
    p.add_argument("--cars", type=int, default=16)
    a = p.parse_args()
    torch.set_num_threads(4)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for run in a.runs:
        for dr in a.dr:
            tag = "train" if a.train_tracks else "held"
            out = a.out_dir / f"{run.replace('/', '_')}__{tag}__{dr}.npz"
            if not out.exists():
                replay(S2D / run, out, dr, a.train_tracks, a.cars)


if __name__ == "__main__":
    main()
