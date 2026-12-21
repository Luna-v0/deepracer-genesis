"""Print the S2 decision table from complete campaign runs."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import product
from pathlib import Path
from typing import TypeAlias

import numpy as np

from experiments.campaign.jobs import ARMS

# isort: split
from experiments.campaign.jobs import CAPPED

# isort: split
from experiments.campaign.jobs import LAYOUTS

# isort: split
from experiments.campaign.jobs import SEEDS

# isort: split
from experiments.campaign.jobs import SPEEDS

# isort: split
from experiments.campaign.jobs import STEER_ONLY

# isort: split
from experiments.campaign.jobs import Job

# isort: split
from experiments.campaign.jobs import is_complete

# isort: split
from experiments.campaign.jobs import matches

# isort: split
from experiments.campaign.jobs import read_jobs

# isort: split
from experiments.campaign.jobs import read_record
from experiments.policy_protocol import CARS_PER_TRACK

# isort: split
from experiments.policy_protocol import EVAL_SEED

Cell: TypeAlias = tuple[str, float, str, str]
SeedRates: TypeAlias = Mapping[int, float]
MAIN_CAR = ("F-cam-speed", 1.0, "A4", CAPPED)
CAMERA_GATE = ("F-cam-noisy", 1.0, "A4", CAPPED)
STEER_COMPARISON = ("F-cam-speed", 1.0, "A4", STEER_ONLY)
CELLS: tuple[Cell, ...] = (
    *((arm, speed, "A4", CAPPED) for speed in SPEEDS for arm in ARMS),
    STEER_COMPARISON,
)
# Five seeds make all 5^5 bootstrap resamples small enough to enumerate.
RESAMPLES = np.asarray(list(product(range(len(SEEDS)), repeat=len(SEEDS))))


def load_rates(jobs: Sequence[Job]) -> dict[Cell, dict[int, float]]:
    """Validate the held-out scoring manifest and reduce each seed to one rate."""
    scores: dict[Cell, dict[int, float]] = {}
    scenario_hash = None
    for job in jobs:
        record = read_record(job.output / "run.json")
        if not is_complete(record):
            continue
        if record.get("mode") in ("smoke", "timing"):
            continue
        if not matches(record, job, "full"):
            raise ValueError(f"Mismatched completed run: {job.output}")
        tracks = record["tracks"]
        terminals = record["terminal"]
        track_indices = record["track_index"]
        if (
            len(set(tracks)) != 12
            or len(tracks) != 12
            or len(track_indices) != len(terminals)
            or Counter(track_indices) != {i: CARS_PER_TRACK for i in range(12)}
            or not set(terminals) <= {0, 1, 2, 3}
            or record["evaluation_seed"] != EVAL_SEED
        ):
            raise ValueError(f"Invalid held-out scoring data: {job.output}")
        if scenario_hash is None:
            scenario_hash = record["scenario_sha256"]
        if record["scenario_sha256"] != scenario_hash:
            raise ValueError(f"Held-out scenarios differ: {job.output}")
        cell = (job.arm, job.speed_mps, job.layout, job.control)
        scores.setdefault(cell, {})[job.seed_index] = terminals.count(0) / len(
            terminals
        )
    return scores


def _ordered(rates: SeedRates) -> np.ndarray:
    return np.asarray([rates[seed] for seed in range(len(SEEDS))])


def interval(values: np.ndarray) -> tuple[float, float]:
    """Compute a percentile interval by resampling whole seeds."""
    lower, upper = np.percentile(values[RESAMPLES].mean(axis=1), (2.5, 97.5))
    return float(lower), float(upper)


def _percent_interval(values: np.ndarray) -> str:
    lower, upper = interval(values)
    return f"[{100 * lower:+.1f}, {100 * upper:+.1f}]"


def _car_gate(rates: SeedRates) -> str:
    if len(rates) != len(SEEDS):
        return "Pending"
    values = _ordered(rates)
    return "Yes" if values.mean() >= 0.90 and values.min() >= 0.85 else "No"


def table(scores: Mapping[Cell, SeedRates]) -> str:
    """Summarize rates and apply exactly the five-seed S2 thresholds."""
    total = len(SEEDS)
    rows = [
        (
            "| Inputs | Control | m/s | Layout | Seeds | Clean % [95% CI] | "
            "Min seed % | Δ vs capped F-full, pp [95% CI] | Matches F-full |"
        ),
        "|---|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for arm, speed, layout, control in CELLS:
        rates = scores.get((arm, speed, layout, control), {})
        rate_text = minimum = "—"
        full_delta = match = "—"
        if rates:
            rate_text = f"{100 * np.mean(list(rates.values())):.1f}"
            minimum = f"{100 * min(rates.values()):.1f}"
        if len(rates) == total:
            values = _ordered(rates)
            low, high = interval(values)
            rate_text += f" [{low:.1%}, {high:.1%}]"
        if arm != "F-full" and control == CAPPED:
            reference = scores.get(("F-full", speed, "A4", CAPPED), {})
            match = "Pending"
            if len(rates) == len(reference) == total:
                delta = _ordered(rates) - _ordered(reference)
                full_delta = f"{100 * delta.mean():+.1f} {_percent_interval(delta)}"
                match = "Yes" if interval(delta)[0] > -0.03 else "No"
        rows.append(
            f"| {arm} | {control} | {speed:.1f} | {layout} | {len(rates)}/{total} | "
            f"{rate_text} | {minimum} | {full_delta} | {match} |"
        )
    main = scores.get(MAIN_CAR, {})
    steer = scores.get(STEER_COMPARISON, {})
    control_delta = "Pending"
    if len(main) == len(steer) == total:
        delta = _ordered(main) - _ordered(steer)
        control_delta = f"{100 * delta.mean():+.1f} {_percent_interval(delta)} pp"
    rows.extend(
        (
            "",
            f"Main car arm (F-cam-speed, 1.0 m/s cap) meets the lap gate? {_car_gate(main)}",
            f"Plan's F-cam-noisy lap gate at 1.0 m/s cap? {_car_gate(scores.get(CAMERA_GATE, {}))}",
            f"F-cam-speed at 1.0 m/s, capped minus steer-only: {control_delta}",
        )
    )
    for layout in LAYOUTS:
        if layout == CAMERA_GATE[2]:
            continue
        compare = scores.get((CAMERA_GATE[0], CAMERA_GATE[1], layout, CAPPED), {})
        if not compare:
            continue
        base = scores.get(CAMERA_GATE, {})
        verdict = "Pending"
        if len(compare) == len(base) == total:
            delta = _ordered(compare) - _ordered(base)
            gain = delta.mean() >= 0.03 and interval(delta)[0] > 0.0
            decision = "Eligible to replace A4" if gain else "Keep A4"
            verdict = (
                f"{100 * delta.mean():+.1f} {_percent_interval(delta)} pp. {decision}"
            )
        rows.append(f"F-cam-noisy at 1.0 m/s cap, {layout} minus A4: {verdict}")
    return "\n".join(rows)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path)
    args = parser.parse_args()
    print(table(load_rates(read_jobs(args.queue))))


if __name__ == "__main__":
    main()
