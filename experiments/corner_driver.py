"""Drive a planned lap in the real simulator with true state: can this car finish this track?"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from deepracer_genesis.measurements import real_steer_curve
from experiments.corner_lib import S2D, eval_env, fit_differential, load_job
from experiments.corner_planner import choices, plan_lap, steering_range
from experiments.corner_replay import car_draws
from experiments.sight_speed_pilot import first_laps

SPARE = 0.93  # plan with 93 % of the steering range first, to leave room for corrections


class Tracker:
    """Follow planned paths: planned curvature ahead plus lateral and heading feedback."""

    def __init__(self, sim, plans, draws, model: str, cap: float) -> None:
        self.sim, self.draws = sim, draws
        n = sim.num_envs
        size = max(len(p.path) for p in plans) + 1
        self.path = np.zeros((n, size, 4))
        self.last = np.ones(n, int)
        for i, p in enumerate(plans):
            if p.ok:
                self.path[i, : len(p.path)] = p.path
                self.path[i, len(p.path):] = p.path[-1]
                self.last[i] = len(p.path) - 1
        self.at = np.zeros(n, int)
        self.tables = []
        knots = np.array([k for k, _ in real_steer_curve()])
        curve = np.array([d for _, d in real_steer_curve()])
        cmd = np.linspace(-1, 1, 201)
        zero = dict(real_steer_curve())[0.0]
        for i in range(n):
            gain = np.where(cmd > 0, draws["g_l"][i], draws["g_r"][i])
            deg = zero + draws["off"][i] + (np.interp(cmd, knots, curve) - zero) * gain
            kap = np.array([_kappa(model, cap, d) for d in deg])
            self.tables.append((kap, cmd))

    def __call__(self, _obs) -> torch.Tensor:
        sim = self.sim
        pos = sim.base_pos[:, :2].numpy()
        yaw = sim.yaw.numpy()
        out = np.ones((sim.num_envs, 2), np.float32)
        for i in range(sim.num_envs):
            seg = self.path[i, self.at[i] : self.at[i] + 8]
            j = int(np.argmin(((seg[:, :2] - pos[i]) ** 2).sum(1)))
            self.at[i] = min(self.at[i] + j, self.last[i])
            k = self.at[i]
            x, y, w, _ = self.path[i, k]
            ahead = self.path[i, min(k + 1, self.last[i]), 3]
            err = -(pos[i, 0] - x) * np.sin(w) + (pos[i, 1] - y) * np.cos(w)
            head = (yaw[i] - w + np.pi) % (2 * np.pi) - np.pi
            want = ahead - 6.0 * err - 3.0 * head
            kap, cmd = self.tables[i]
            out[i, 0] = np.interp(want, kap, cmd)
        return torch.from_numpy(out)


def _kappa(model: str, cap: float, deg: float) -> float:
    kap, _ = choices(model, cap, deg, deg, 1)
    return float(kap[0])


def main() -> None:
    p = ArgumentParser(description=__doc__)
    p.add_argument("--plant", choices=("stock", "diff"), default="stock")
    p.add_argument("--dr", default="all_on")
    p.add_argument("--cap", type=float, default=1.0)
    p.add_argument("--slow", action="store_true",
                   help="plan with the tighter turning measured at 0.6 m/s (needs --plan-only)")
    p.add_argument("--plan-only", action="store_true")
    a = p.parse_args()
    assert a.plan_only or not a.slow
    plan_cap = 0.6 if a.slow else a.cap
    torch.set_num_threads(1)
    job, _ = load_job(S2D / f"capped/F-full_{a.cap}_A4_s0")
    sim, _ = eval_env(job, a.dr)
    if a.plant == "diff":
        fit_differential(sim)
    draws = car_draws(sim)
    if a.dr in ("steering", "all_off"):
        draws["g_l"][:] = draws["g_r"][:] = 1.0
    names = list(sim.track.names)
    ti = sim.track.variant_idx.numpy()
    pos, yaw = sim.base_pos.numpy().copy(), sim.yaw.numpy().copy()
    lag = {"stock": 0.15, "diff": 0.07}[a.plant] * plan_cap
    plans = []
    for i in range(sim.num_envs):
        lo, hi = steering_range(draws["off"][i], draws["g_l"][i], draws["g_r"][i])
        for spare in (SPARE, 1.0):
            kaps, betas = choices(a.plant, plan_cap, lo, hi)
            plan = plan_lap(names[ti[i]], float(pos[i, 0]), float(pos[i, 1]), float(yaw[i]),
                            int(draws["dir"][i]), kaps * spare, betas * spare, lag)
            if plan.ok:
                break
        plans.append(plan)
    ok = np.array([q.ok for q in plans])
    tag = f"{a.plant}_{a.dr}_{a.cap}{'_slow' if a.slow else ''}"
    result = {"plan_ok": ok, "plan_far": np.array([q.far_m for q in plans]),
              "track_index": ti, "tracks": np.array(names),
              **{f"dr_{k}": v for k, v in draws.items()}}
    if not a.plan_only:
        laps = first_laps(sim, Tracker(sim, plans, draws, a.plant, a.cap))
        result.update(terminal=np.array(laps["terminal"]),
                      lap_fraction=np.array(laps["lap_fraction"]))
    np.savez_compressed(Path("logs/corner") / f"ceiling_{tag}.npz", **result)
    print(f"DONE {tag} plan {ok.mean():.3f}", flush=True)
    for k, name in enumerate(names):
        m = ti == k
        drive = f"{np.mean(result['terminal'][m] == 0):.2f}" if "terminal" in result else "-"
        print(f"{name:20s} plan {ok[m].mean():.2f} drive {drive}", flush=True)


if __name__ == "__main__":
    main()
