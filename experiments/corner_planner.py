"""Search one lap for a car with a known steering range, using the env's own off-track rule."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from numba import njit

from deepracer_genesis.envs.track import Track
from deepracer_genesis.measurements import real_steer_curve

MARGIN_M = 0.10  # termination.off_track_margin of the campaign
STEP_M = 0.15  # one steering choice
SUBSTEPS = 3
SLICE_M = 0.10
CELL_M = 0.01


@cache
def plant(name: str, cap: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measured steering angle (deg) to path curvature and body slip of one drive model."""
    rows = [r for r in json.loads(Path(f"logs/corner/calib_{name}.json").read_text())
            if r["cap"] == cap]
    deg = np.array([r["deg"] for r in rows] + [0.0])
    kap = np.array([1 / r["radius_m"] for r in rows] + [0.0])
    beta = np.array([r["beta_rad"] for r in rows] + [0.0])
    order = np.argsort(deg)
    return deg[order], kap[order], beta[order]


def steering_range(off: float, g_l: float, g_r: float) -> tuple[float, float]:
    """Return the (full right, full left) steering angle in degrees of one car."""
    curve = real_steer_curve()
    zero = dict(curve)[0.0]
    return (zero + off + (curve[0][1] - zero) * g_r,
            zero + off + (curve[-1][1] - zero) * g_l)


@dataclass(frozen=True)
class Raster:
    """Nearest-waypoint lookup of one track: signed lateral offset ratio and progress."""

    name: str
    x0: float
    y0: float
    ratio: np.ndarray  # lateral / (half width + margin); beyond +-1 is off the track
    progress: np.ndarray
    yaw: np.ndarray
    length: float


@cache
def raster(name: str) -> Raster:
    """Tabulate the env's localize() and off-track rule on a 1 cm grid."""
    t = Track(name, "cpu")
    c, tan, nor = (v.numpy().astype(np.float64) for v in (t.center, t.tangent, t.normal))
    lim = t.half_width_term.numpy().astype(np.float64) + MARGIN_M
    x0, y0 = c.min(0) - 1.0
    nx, ny = (np.ceil((c.max(0) + 1.0 - (x0, y0)) / CELL_M)).astype(int)
    ratio, prog, yaw = _fill(c, tan, nor, lim, t.cum_len.numpy().astype(np.float64),
                             float(t.total_len), t.track_yaw.numpy().astype(np.float64),
                             x0, y0, nx, ny)
    return Raster(name, x0, y0, ratio, prog, yaw, float(t.total_len))


@njit(cache=True)
def _fill(c, tan, nor, lim, cum, total, tyaw, x0, y0, nx, ny):
    ratio = np.full((nx, ny), 9.0, np.float32)
    prog = np.zeros((nx, ny), np.float32)
    yaw = np.zeros((nx, ny), np.float32)
    for i in range(nx):
        x = x0 + (i + 0.5) * CELL_M
        for j in range(ny):
            y = y0 + (j + 0.5) * CELL_M
            best, k = 1e9, 0
            for w in range(len(c)):
                d = (c[w, 0] - x) ** 2 + (c[w, 1] - y) ** 2
                if d < best:
                    best, k = d, w
            rx, ry = x - c[k, 0], y - c[k, 1]
            ratio[i, j] = (rx * nor[k, 0] + ry * nor[k, 1]) / lim[k]
            prog[i, j] = (cum[k] + rx * tan[k, 0] + ry * tan[k, 1]) % total
            yaw[i, j] = tyaw[k]
    return ratio, prog, yaw


@njit(cache=True)
def _search(ratio, prog, tyaw, x0, y0, total, sx, sy, syaw, direction, kaps, betas,
            lag_m, goal, soft):
    """Best-first sweep over progress slices; every node is a real, reachable state."""
    n_d, n_y, n_k = 24, 64, 3
    slices = int(goal / SLICE_M) + 40
    grid = np.full((slices, n_d, n_y, n_k), -1, np.int32)
    cap = 12_000_000
    st = np.empty((cap, 4), np.float32)  # x, y, yaw, curvature
    pr = np.empty(cap, np.float32)
    cost = np.empty(cap, np.float32)
    parent = np.empty(cap, np.int32)
    action = np.empty(cap, np.int8)
    nxt = np.full(cap, -1, np.int32)  # linked list of nodes to expand per slice
    head = np.full(slices, -1, np.int32)
    n = 1
    st[0] = (sx, sy, syaw, 0.0)
    pr[0], cost[0], parent[0], action[0] = 0.0, 0.0, -1, -1
    off0 = 2  # slice 0 holds small negative progress
    head[off0] = 0
    decay = np.exp(-(STEP_M / SUBSTEPS) / lag_m)
    ds = STEP_M / SUBSTEPS
    kmax = np.abs(kaps).max() + 1e-6
    far, best_goal, goal_cost = 0.0, -1, 1e18
    for s in range(slices):
        while head[s] >= 0:
            i = head[s]
            head[s] = nxt[i]
            for a in range(len(kaps)):
                x, y, w, k = st[i]
                p, c, ok = pr[i], cost[i], True
                rat = 0.0
                for _ in range(SUBSTEPS):
                    k = kaps[a] + (k - kaps[a]) * decay
                    w += k * ds
                    frac = k / kaps[a] if abs(kaps[a]) > 1e-3 else 0.0
                    h = w + betas[a] * min(max(frac, 0.0), 1.0)
                    x += np.cos(h) * ds
                    y += np.sin(h) * ds
                    ix, iy = int((x - x0) / CELL_M), int((y - y0) / CELL_M)
                    if ix < 0 or iy < 0 or ix >= ratio.shape[0] or iy >= ratio.shape[1]:
                        ok = False
                        break
                    rat = ratio[ix, iy]
                    if abs(rat) > 0.99:
                        ok = False
                        break
                    q = (prog[ix, iy] * direction - (p + _P0(prog, x0, y0, sx, sy, direction))) % total
                    if q > 0.5 * total:
                        q -= total
                    if abs(q) > 1.2:  # a jump to another part of the road
                        ok = False
                        break
                    p += q
                    c += ds * (soft * rat ** 6 + 0.02 * (k / kmax) ** 2 + 0.05)
                if not ok or p < pr[i] - 0.05:
                    continue
                ix, iy = int((x - x0) / CELL_M), int((y - y0) / CELL_M)
                e = w - tyaw[ix, iy] - (np.pi if direction < 0 else 0.0)
                e = (e + np.pi) % (2 * np.pi) - np.pi
                if abs(e) > 1.9:
                    continue
                far = max(far, p)
                if p >= goal:
                    if c < goal_cost and n < cap:
                        st[n] = (x, y, w, k)
                        pr[n], cost[n], parent[n], action[n] = p, c, i, a
                        best_goal, goal_cost = n, c
                        n += 1
                    continue
                t = int(p / SLICE_M) + off0
                if t < s:
                    continue
                bx = int((rat + 1) * 0.499 * n_d)
                by = int((e + 1.9) / 3.8 * (n_y - 1))
                bk = int((k / kmax + 1) * 0.499 * n_k)
                old = grid[t, bx, by, bk]
                if old >= 0 and (cost[old] <= c + 0.05):
                    continue
                if n >= cap:
                    return best_goal, far, n, st, pr, parent, action
                st[n] = (x, y, w, k)
                pr[n], cost[n], parent[n], action[n] = p, c, i, a
                grid[t, bx, by, bk] = n
                nxt[n] = head[t]
                head[t] = n
                n += 1
    return best_goal, far, n, st, pr, parent, action


@njit(cache=True)
def _P0(prog, x0, y0, sx, sy, direction):
    return prog[int((sx - x0) / CELL_M), int((sy - y0) / CELL_M)] * direction


@dataclass(frozen=True)
class Plan:
    """One planned lap, or the furthest progress when no lap exists."""

    ok: bool
    far_m: float
    path: np.ndarray  # x, y, yaw, curvature per STEP_M


def plan_lap(track: str, x: float, y: float, yaw: float, direction: int,
             kaps: np.ndarray, betas: np.ndarray, lag_m: float = 0.15,
             soft: float = 1.0) -> Plan:
    """Search a full lap from one pose; every node obeys the car's steering range."""
    r = raster(track)
    goal = r.length + 0.1
    end, far, n, st, _, parent, _ = _search(
        r.ratio, r.progress, r.yaw, r.x0, r.y0, r.length, x, y, yaw, direction,
        kaps, betas, lag_m, goal, soft)
    if end < 0 and n >= 12_000_000:
        raise RuntimeError(f"{track}: node limit reached, feasibility unknown")
    path = []
    while end >= 0:
        path.append(st[end].copy())
        end = parent[end]
    return Plan(bool(path), float(far) / r.length, np.array(path[::-1]))


def choices(model: str, cap: float, lo_deg: float, hi_deg: float,
            count: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """Discretise one car's steering range into path curvatures and slips."""
    deg, kap, beta = plant(model, cap)
    a = np.linspace(lo_deg, hi_deg, count)
    if lo_deg < 0 < hi_deg:
        a = np.sort(np.append(a, 0.0))
    inside = np.clip(a, deg[0], deg[-1])
    scale = np.ones_like(a)
    nz = np.abs(inside) > 1e-6
    scale[nz] = np.tan(np.radians(a[nz])) / np.tan(np.radians(inside[nz]))
    return np.interp(inside, deg, kap) * scale, np.interp(inside, deg, beta) * scale
