"""Measure the sim car's steady turning radius and turn-in lag for fixed steering angles."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from experiments.corner_lib import S2D, eval_env, fit_differential, load_job


def main() -> None:
    p = ArgumentParser(description=__doc__)
    p.add_argument('--differential', action='store_true')
    differential = p.parse_args().differential
    torch.set_num_threads(1)
    job, _ = load_job(S2D / "capped/F-full_1.0_A4_s0")
    sim, _ = eval_env(job, "throttle")
    if differential:
        fit_differential(sim)
    n = sim.num_envs
    angles = np.array([-20, -17, -13.7, -11, -8, -5, 5, 8, 11, 14, 17.8, 21])
    want = torch.tensor(np.repeat(angles, n // len(angles)), dtype=torch.float32)
    sim.cfg["termination"]["off_track_margin"] = 1e4
    sim.max_episode_length = 10**6
    sim.episode_time_guard_s = None
    sim.enable_step_snapshot()
    table = []
    for cap in (0.6, 1.0, 1.5):
        sim.cfg["action"]["max_speed"] = cap
        sim.reset_idx(torch.arange(n))
        sim._post_physics(torch.arange(n))
        sim._steer_curve_g_l[:] = 1
        sim._steer_curve_g_r[:] = 1
        sim._throttle_mps[:] = 2.2
        act = torch.zeros(n, 2)
        act[:, 1] = 1.0
        yaw_rate, speed, vlat = [], [], []
        for k in range(150):
            # straight for 70 steps, then a step to the wanted angle
            target = want if k >= 70 else torch.zeros(n)
            sim._steer_curve_off_deg[:] = (target + 4.7).reshape(sim._steer_curve_off_deg.shape)
            _, _, done, _ = sim.step(act)
            assert not done.any(), k
            yaw_rate.append(sim.yaw_rate.reshape(n, -1)[:, -1].clone().numpy())
            speed.append(sim.v_forward.numpy().copy())
            vlat.append(sim.v_lateral.numpy().copy())
        w, v, u = map(np.stack, (yaw_rate, speed, vlat))
        for a in angles:
            m = want.numpy() == np.float32(a)
            wa, va = w[:, m].mean(1), v[:, m].mean(1)
            ss = wa[-20:].mean() / va[-20:].mean()
            lag = int(np.argmax(np.abs(wa[70:]) > 0.63 * abs(wa[-20:].mean())))
            table.append({"cap": cap, "deg": float(a), "v": float(va[-20:].mean()),
                          "radius_m": float(1 / ss),
                          "bicycle_m": float(0.163974 / np.tan(np.radians(a))),
                          "beta_rad": float(u[-20:, m].mean() / va[-20:].mean()),
                          "lag_steps": lag})
            print(table[-1], flush=True)
    Path(f"logs/corner/calib_{'diff' if differential else 'stock'}.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
