"""Build a synthetic eval-run tree for the Gradio dashboard demo.

Creates two conditions x ``seeds`` runs, each with an ``eval_record.json``
and per-track telemetry parquets over two real catalog tracks, plus a
versioned ``anchors.json``. Used by ``tests/test_dash_app.py`` and by the
demo launch command documented in ``deepracer_genesis/dash/app.py``.

Usage:
    env -u PYTHONPATH .venv/bin/python scripts/make_dash_demo.py \
        --root /mnt/hd/Repos/hermes-port/hermes-home/cache/scratch/dash-demo
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from deepracer_genesis.analysis.anchors import write_anchors
from deepracer_genesis.analysis.trackplots import _route
from deepracer_genesis.experiment.evaluator import EvalRecord

#: the two catalog tracks the demo evaluates on
DEMO_TRACKS = ("reinvent_base", "reInvent2019_track")

#: condition -> per-track (completion, clean, halt_rate, speed) base rates
_CONDITIONS = {
    "safe": {
        DEMO_TRACKS[0]: (0.95, 0.90, 0.05, 2.6),
        DEMO_TRACKS[1]: (0.75, 0.65, 0.18, 2.1),
    },
    "wide": {
        DEMO_TRACKS[0]: (0.60, 0.54, 0.10, 2.2),
        DEMO_TRACKS[1]: (0.45, 0.39, 0.25, 1.8),
    },
}

#: demo anchors: floor = random-legal stand-in, ceiling = frozen reference
_DEMO_FLOOR = {DEMO_TRACKS[0]: 0.05, DEMO_TRACKS[1]: 0.08}
_DEMO_CEILING = {DEMO_TRACKS[0]: 0.92, DEMO_TRACKS[1]: 0.80}


def _holdout(condition: str, seed: int) -> dict[str, dict]:
    """Per-track holdout metrics for one synthetic run.

    Args:
        condition: Key into ``_CONDITIONS`` (the run's group).
        seed: Seed index; shifts rates by a small deterministic jitter.

    Returns:
        Track -> metrics dict shaped like a real out-of-loop eval holdout.
    """
    out = {}
    for track, (comp, clean, halt, speed) in _CONDITIONS[condition].items():
        jitter = 0.01 * seed
        episodes = 540
        out[track] = {
            "episodes": episodes,
            "completion_rate": round(comp - jitter, 4),
            "clean_completion_rate": round(clean - jitter, 4),
            "halt_rate": halt,
            "halts": round(halt * episodes),
            "mean_speed_mps": speed,
            "mean_progress_m": round(16.0 * comp, 2),
        }
    return out


def _frames(track: str, seed: int, envs: int = 2, episodes: int = 2) -> pd.DataFrame:
    """A small telemetry table walking the track's real centerline.

    Args:
        track: Catalog track name whose route supplies the centerline.
        seed: RNG seed for the pose jitter.
        envs: Number of parallel envs to synthesize.
        episodes: Episodes per env; episode 1 halts early (off-track exit).

    Returns:
        Telemetry DataFrame with the recorder's column set.
    """
    rng = np.random.default_rng(seed)
    route = _route(track)
    center = route[:, 0:2]
    n_wp = len(center)
    seg = np.linalg.norm(np.roll(center, -1, axis=0) - center, axis=1)
    total = float(seg.sum())
    rows = []
    step = 0
    for env in range(envs):
        for ep in range(episodes):
            n = max(4, int(n_wp * (0.9 - 0.3 * ep)))
            start = (env * n_wp) // envs
            idx = (start + np.arange(n)) % n_wp
            jitter = rng.normal(0, 0.04, size=(n, 2))
            for k in range(n):
                i = int(idx[k])
                last = k == n - 1
                rows.append(
                    {
                        "step": step,
                        "env": env,
                        "episode": ep,
                        "track": track,
                        "x": float(center[i, 0] + jitter[k, 0]),
                        "y": float(center[i, 1] + jitter[k, 1]),
                        "yaw": 0.0,
                        "steer": 0.05,
                        "throttle": 0.6,
                        "speed": 1.6 + 0.3 * float(rng.random()),
                        "reward": 1.0,
                        "progress_delta": float(seg[i]),
                        "progress_m": float(k) * total / n_wp,
                        "off_track": bool(last and env == 1),
                        "done": bool(last),
                        "track_len": total,
                        "dt": 0.02,
                    }
                )
                step += 1
    return pd.DataFrame(rows)


def build_demo_tree(root: str, seeds: int = 2) -> str:
    """Write the synthetic run tree (records, telemetry, anchors) under root.

    Args:
        root: Destination directory (created if missing).
        seeds: Runs per condition; 1 gives the minimal two-run tree.

    Returns:
        The ``root`` written.
    """
    root = os.path.abspath(root)
    for condition in _CONDITIONS:
        for seed in range(seeds):
            run_dir = os.path.join(root, condition, f"{condition}_s{seed}")
            os.makedirs(os.path.join(run_dir, "telemetry"), exist_ok=True)
            record = EvalRecord(
                spec_id=f"demo{condition}{seed}",
                seed=seed,
                group=condition,
                variant=condition,
                spec={"total_env_steps": 1000},
                metrics={
                    "episodes": 1080,
                    "completion_rate": 0.80,
                    "clean_completion_rate": 0.70,
                    "halt_rate": 0.15,
                    "mean_speed_mps": 2.2,
                    "mean_progress_m": 12.0,
                    "mean_return": 90.0,
                    "mean_laps": 0.80,
                },
                eval_history=[
                    {
                        "frames": 500,
                        "completion_rate": 0.30,
                        "clean_completion_rate": 0.20,
                        "halt_rate": 0.60,
                        "mean_speed_mps": 1.0,
                        "mean_progress_m": 4.0,
                        "mean_return": 30.0,
                        "mean_laps": 0.20,
                    },
                    {
                        "frames": 1000,
                        "completion_rate": 0.80,
                        "clean_completion_rate": 0.70,
                        "halt_rate": 0.15,
                        "mean_speed_mps": 2.2,
                        "mean_progress_m": 12.0,
                        "mean_return": 90.0,
                        "mean_laps": 0.80,
                    },
                ],
                holdout=_holdout(condition, seed),
            )
            record.save(run_dir)
            for j, track in enumerate(DEMO_TRACKS):
                df = _frames(track, seed=10 * seed + j)
                df.to_parquet(
                    os.path.join(run_dir, "telemetry", f"holdout_{track}.parquet")
                )
    write_anchors(
        os.path.join(root, "anchors.json"),
        _DEMO_FLOOR,
        _DEMO_CEILING,
        version="demo-v1",
        source="synthetic demo anchors (make_dash_demo.py)",
    )
    return root


def main() -> None:
    """CLI entry: build the demo tree at --root (default: scratch/dash-demo)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="destination directory")
    parser.add_argument(
        "--seeds", type=int, default=2, help="runs per condition (default 2)"
    )
    args = parser.parse_args()
    root = build_demo_tree(args.root, seeds=args.seeds)
    print(f"demo tree written to {root}")


if __name__ == "__main__":
    main()
