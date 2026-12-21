"""Applies the predeclared track-weighted waypoint decision rule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.perception.real_look.waypoint_geometry import DISTANCES
from experiments.perception.real_look.waypoint_geometry import METRICS
from experiments.perception.real_look.waypoint_train import ARMS
from experiments.perception.real_look.waypoint_train import SEEDS
from experiments.perception.real_look.waypoint_train import STEPS

BOOTSTRAPS = 20_000
MAE = dict(zip(DISTANCES, METRICS[:4], strict=True))
P90 = dict(zip(DISTANCES, METRICS[-4:], strict=True))
COMPARISONS = (
    ("W4", "ST"),
    ("W8", "ST"),
    ("W6", "ST"),
    ("W8", "W4"),
    ("W6", "W4"),
    ("W8", "W6"),
)


def estimate(values: np.ndarray, sample: np.ndarray) -> dict:
    """Summarizes equally weighted tracks and a track bootstrap interval."""
    valid = values[np.isfinite(values)]
    if not len(valid):
        return {"mean": None, "interval95": None, "track_range": None}
    sampled = values[sample]
    count = np.isfinite(sampled).sum(axis=1)
    keep = count > 0
    boot = np.nansum(sampled[keep], axis=1) / count[keep]
    return {
        "mean": float(valid.mean()),
        "interval95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "track_range": [float(valid.min()), float(valid.max())],
    }


def values(record: dict, track_names: tuple[str, ...], key: str) -> np.ndarray:
    return np.array(
        [record["tracks"][track].get(key) for track in track_names], dtype=float
    )


def summarize(root: Path) -> dict:
    """Aggregates completed runs while recording each absent arm and seed."""
    oracle = json.loads((root / "oracle.json").read_text())
    track_names = tuple(oracle)
    sample = np.random.default_rng(729).integers(
        0, len(track_names), size=(BOOTSTRAPS, len(track_names))
    )
    runs = {}
    for path in sorted(root.glob("*/run.json")):
        record = json.loads(path.read_text())
        if record["steps"] != STEPS or set(record["tracks"]) != set(track_names):
            raise ValueError(f"Inconsistent full run {path}")
        runs[record["arm"], record["seed"]] = record
    by_seed = {
        f"{arm}_s{seed}": {
            key: estimate(values(run, track_names, key), sample)
            for key in run["tracks"][track_names[0]]
        }
        for (arm, seed), run in runs.items()
    }

    comparisons, heads, useful_reach = {}, {}, {}
    for arm in ARMS:
        seed_names = [f"{arm}_s{seed}" for seed in SEEDS]
        if any(name not in by_seed for name in seed_names):
            continue
        heads[arm] = {}
        for key in by_seed[seed_names[0]]:
            seed_scores = [by_seed[name][key]["mean"] for name in seed_names]
            if any(value is None for value in seed_scores):
                continue
            heads[arm][key] = {
                "mean": float(np.mean(seed_scores)),
                "seed_range": [min(seed_scores), max(seed_scores)],
            }

        reach = 0.0
        for distance in DISTANCES:
            if (
                heads[arm][MAE[distance]]["seed_range"][1] > 0.10
                or heads[arm][P90[distance]]["seed_range"][1] > 0.20
            ):
                break
            reach = float(distance)
        useful_reach[arm] = reach

    for candidate, baseline in COMPARISONS:
        if candidate not in heads or baseline not in heads:
            continue
        keys = ("mean_mae_m", "heading_mae_deg", "bend_accuracy", "impossible")
        primary = keys[0]
        paired = [
            values(runs[baseline, seed], track_names, primary)
            - values(runs[candidate, seed], track_names, primary)
            for seed in SEEDS
        ]
        difference = estimate(np.mean(paired, axis=0), sample)
        improvement = difference["mean"] / heads[baseline][primary]["mean"]
        per_seed = [float(track_diff.mean()) for track_diff in paired]
        head, base = heads[candidate], heads[baseline]
        regressions = {key: head[key]["mean"] - base[key]["mean"] for key in keys[1:]}
        meaningful = (
            min(per_seed) > 0
            and improvement >= 0.10
            and difference["interval95"][0] > 0
            and regressions["heading_mae_deg"] <= 3
            and regressions["bend_accuracy"] >= -0.05
            and regressions["impossible"] <= 0.05
        )
        comparisons[f"{candidate} vs {baseline}"] = {
            "difference_m": difference,
            "per_seed_difference_m": per_seed,
            "relative_improvement": improvement,
            "secondary_candidate_minus_baseline": regressions,
            "meaningful": meaningful,
        }
    return {
        "tracks": track_names,
        "by_seed": by_seed,
        "by_arm": heads,
        "useful_reach_m": useful_reach,
        "comparisons": comparisons,
        "missing": [
            f"{arm}_s{seed}"
            for seed in SEEDS
            for arm in ARMS
            if (arm, seed) not in runs
        ],
        "total_run_seconds": sum(run["seconds"] for run in runs.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.models)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"{len(summary['by_seed'])}/12 complete. Wrote {args.out}")


if __name__ == "__main__":
    main()
