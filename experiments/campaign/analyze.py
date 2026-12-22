"""Print the S2 decision table from complete campaign runs."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean
from typing import TypeAlias

import numpy as np

from experiments.campaign.jobs import ARMS

# isort: split
from experiments.campaign.jobs import CAPPED, CURV, CURV_SEEDS, PLAIN, S2D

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
from experiments.policy_protocol import EVAL_SEED, STALLED_CODE

Cell: TypeAlias = tuple[str, float, str, str, str]
SeedRates: TypeAlias = Mapping[int, float]
MAIN_CAR = ("F-cam-speed", 1.0, "A4", CAPPED, PLAIN)
CAMERA_GATE = ("F-cam-noisy", 1.0, "A4", CAPPED, PLAIN)
STEER_COMPARISON = ("F-cam-speed", 1.0, "A4", STEER_ONLY, PLAIN)
CELLS: tuple[Cell, ...] = (
    *((arm, speed, "A4", CAPPED, PLAIN) for speed in SPEEDS for arm in ARMS),
    STEER_COMPARISON,
)
CURVE_CELLS: tuple[Cell, ...] = tuple(
    ("F-cam-speed", speed, "A4", CAPPED, CURV) for speed in SPEEDS
)
# Five seeds make all 5^5 bootstrap resamples small enough to enumerate.
RESAMPLES = np.asarray(list(product(range(len(SEEDS)), repeat=len(SEEDS))))


@dataclass(frozen=True)
class SeedScore:
    clean: float
    offtrack: float
    timeout: float | None = None
    lap_fraction: float | None = None
    stalled: float | None = None

    @property
    def failed(self) -> float:
        return 1.0 - self.clean


def load_scores(jobs: Sequence[Job]) -> dict[Cell, dict[int, SeedScore]]:
    """Validate the held-out manifest and summarize first episodes per seed."""
    scores: dict[Cell, dict[int, SeedScore]] = {}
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
        codes = record.get("termination_codes", {})
        stall_code = codes.get("stalled")
        valid_codes = {0, 1, 2, 3, 4}
        if stall_code == STALLED_CODE:
            valid_codes.add(STALLED_CODE)
        track_indices = record["track_index"]
        if (
            len(set(tracks)) != 12
            or len(tracks) != 12
            or len(track_indices) != len(terminals)
            or Counter(track_indices) != {i: CARS_PER_TRACK for i in range(12)}
            or not set(terminals) <= valid_codes
            or (job.protocol == S2D and stall_code != STALLED_CODE)
            or record["evaluation_seed"] != EVAL_SEED
        ):
            raise ValueError(f"Invalid held-out scoring data: {job.output}")
        if scenario_hash is None:
            scenario_hash = record["scenario_sha256"]
        if record["scenario_sha256"] != scenario_hash:
            raise ValueError(f"Held-out scenarios differ: {job.output}")
        laps = record.get("lap_fraction")
        timeout = (
            terminals.count(3) / len(terminals) if codes.get("timeout") == 3 else None
        )
        stalled = (
            terminals.count(STALLED_CODE) / len(terminals)
            if stall_code == STALLED_CODE
            else None
        )
        lap_fraction = None
        if laps is not None:
            if (
                not isinstance(laps, list)
                or len(laps) != len(terminals)
                or not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in laps)
                or timeout is None
            ):
                raise ValueError(f"Invalid first-lap diagnostics: {job.output}")
            lap_fraction = mean(laps)
        cell = (job.arm, job.speed_mps, job.layout, job.control, job.reward)
        scores.setdefault(cell, {})[job.seed_index] = SeedScore(
            clean=terminals.count(0) / len(terminals),
            offtrack=terminals.count(1) / len(terminals),
            timeout=timeout,
            lap_fraction=lap_fraction,
            stalled=stalled,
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


def table(
    scores: Mapping[Cell, Mapping[int, SeedScore]], *, include_curve: bool = False
) -> str:
    """Summarize rates and apply exactly the five-seed S2 thresholds."""
    clean = {
        cell: {seed: score.clean for seed, score in seeds.items()}
        for cell, seeds in scores.items()
    }
    total = len(SEEDS)
    include_curve |= any(cell in scores for cell in CURVE_CELLS)
    cells = (*CELLS, *CURVE_CELLS) if include_curve else CELLS
    rows = [
        (
            "| Inputs | Control | Reward | m/s | Layout | Seeds | Clean % [95% CI] | "
            "Min seed % | Δ vs capped F-full, pp [95% CI] | Matches F-full | "
            "Failed % | Off-track % | Stalled % | Timeout % | Mean lap fraction |"
        ),
        "|---|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for cell in cells:
        arm, speed, layout, control, reward = cell
        expected = CURV_SEEDS if reward == CURV else total
        rates = clean.get(cell, {})
        seed_scores = scores.get(cell, {}).values()
        rate_text = minimum = "—"
        failed = offtrack = stalled = timeout = lap_fraction = "—"
        full_delta = match = "—"
        if rates:
            rate_text = f"{100 * np.mean(list(rates.values())):.1f}"
            minimum = f"{100 * min(rates.values()):.1f}"
            failed = f"{100 * mean(score.failed for score in seed_scores):.1f}"
            offtrack = f"{100 * mean(score.offtrack for score in seed_scores):.1f}"
            stalls = [
                score.stalled for score in seed_scores if score.stalled is not None
            ]
            timeouts = [
                score.timeout for score in seed_scores if score.timeout is not None
            ]
            laps = [
                score.lap_fraction
                for score in seed_scores
                if score.lap_fraction is not None
            ]
            if len(timeouts) == len(rates):
                timeout = f"{100 * mean(timeouts):.1f}"
            if len(stalls) == len(rates):
                stalled = f"{100 * mean(stalls):.1f}"
            if len(laps) == len(rates):
                lap_fraction = f"{mean(laps):.3f}"
        if len(rates) == total:
            values = _ordered(rates)
            low, high = interval(values)
            rate_text += f" [{low:.1%}, {high:.1%}]"
        if arm != "F-full" and control == CAPPED and reward == PLAIN:
            reference = clean.get(("F-full", speed, "A4", CAPPED, PLAIN), {})
            match = "Pending"
            if len(rates) == len(reference) == total:
                delta = _ordered(rates) - _ordered(reference)
                full_delta = f"{100 * delta.mean():+.1f} {_percent_interval(delta)}"
                match = "Yes" if interval(delta)[0] > -0.03 else "No"
        rows.append(
            f"| {arm} | {control} | {reward} | {speed:.1f} | {layout} | {len(rates)}/{expected} | "
            f"{rate_text} | {minimum} | {full_delta} | {match} | "
            f"{failed} | {offtrack} | {stalled} | {timeout} | {lap_fraction} |"
        )
    main = clean.get(MAIN_CAR, {})
    steer = clean.get(STEER_COMPARISON, {})
    control_delta = "Pending"
    if len(main) == len(steer) == total:
        delta = _ordered(main) - _ordered(steer)
        control_delta = f"{100 * delta.mean():+.1f} {_percent_interval(delta)} pp"
    rows.extend(
        (
            "",
            f"Main car arm (F-cam-speed, 1.0 m/s cap) meets the lap gate? {_car_gate(main)}",
            f"Plan's F-cam-noisy lap gate at 1.0 m/s cap? {_car_gate(clean.get(CAMERA_GATE, {}))}",
            f"F-cam-speed at 1.0 m/s, capped minus steer-only: {control_delta}",
        )
    )
    for layout in LAYOUTS:
        if layout == CAMERA_GATE[2]:
            continue
        compare = clean.get((CAMERA_GATE[0], CAMERA_GATE[1], layout, CAPPED, PLAIN), {})
        if not compare:
            continue
        base = clean.get(CAMERA_GATE, {})
        verdict = "Pending"
        if len(compare) == len(base) == total:
            delta = _ordered(compare) - _ordered(base)
            gain = delta.mean() >= 0.03 and interval(delta)[0] > 0.0
            decision = "Eligible to replace A4" if gain else "Keep A4"
            verdict = (
                f"{100 * delta.mean():+.1f} {_percent_interval(delta)} pp. {decision}"
            )
        rows.append(f"F-cam-noisy at 1.0 m/s cap, {layout} minus A4: {verdict}")
    if include_curve:
        for arm, speed, layout, control, reward in CURVE_CELLS:
            curve = clean.get((arm, speed, layout, control, reward), {})
            plain = clean.get((arm, speed, layout, control, PLAIN), {})
            seeds = range(CURV_SEEDS)
            result = "Pending"
            if all(seed in curve and seed in plain for seed in seeds):
                result = (
                    f"{100 * mean(curve[seed] - plain[seed] for seed in seeds):+.1f} pp"
                )
            rows.append(
                f"{arm} at {speed:.1f} m/s, curv minus plain (3 paired seeds): {result}"
            )
    return "\n".join(rows)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path)
    args = parser.parse_args()
    jobs = read_jobs(args.queue)
    print(
        table(load_scores(jobs), include_curve=any(job.reward == CURV for job in jobs))
    )


if __name__ == "__main__":
    main()
