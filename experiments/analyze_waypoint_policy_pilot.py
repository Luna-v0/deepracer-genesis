"""Validate completed pilot cells and write per-seed and arm summary tables."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from json import loads
from math import isclose

# isort: split
from math import isfinite
from pathlib import Path
from statistics import mean

from experiments.sight_speed_pilot import CARS_PER_TRACK

# isort: split
from experiments.sight_speed_pilot import EVAL_SEED
from experiments.waypoint_policy_bends import SIDES
from experiments.waypoint_policy_features import ARMS
from experiments.waypoint_policy_pilot import CAP_MPS

# isort: split
from experiments.waypoint_policy_pilot import ITERATIONS

# isort: split
from experiments.waypoint_policy_pilot import SCHEMA

# isort: split
from experiments.waypoint_policy_pilot import SEEDS

# isort: split
from experiments.waypoint_policy_pilot import TRANSITIONS

RATE_MARGIN = 0.05
SPEED_MARGIN = 0.15
MIN_PASSAGES = 30
MIN_CLEAN_RATE = 0.05


@dataclass(frozen=True)
class Scores:
    """Rates, measured speeds and the counts behind the rates."""

    clean: int
    episodes: int
    speed: float
    exits: tuple[int, int]
    passages: tuple[int, int]
    bend_speed: tuple[float | None, float | None]

    @property
    def rates(self) -> tuple[float, float | None, float | None]:
        left, right = (
            exits / total if total else None
            for exits, total in zip(self.exits, self.passages, strict=True)
        )
        return self.clean / self.episodes, left, right

    @property
    def speeds(self) -> tuple[float, float | None, float | None]:
        return (self.speed, *self.bend_speed)


def load_cell(path: Path, arm: str, seed: int, smoke: bool) -> tuple[Scores, str]:
    """Check the run protocol and return scores plus its scenario identity."""
    record = loads((path / "first_laps.json").read_text(encoding="utf-8"))
    count, spacing = ARMS[arm]
    expected = {
        "schema": SCHEMA,
        "smoke": smoke,
        "arm": arm,
        "seed": seed,
        "count": count,
        "spacing_m": spacing,
        "reach_m": count * spacing,
        "cap_mps": CAP_MPS,
        "iterations": 1 if smoke else ITERATIONS,
        "train_steps": 96 if smoke else TRANSITIONS,
    }
    for key, value in expected.items():
        if record[key] != value:
            raise ValueError(f"{path}: invalid {key}, expected {value}")
    for filename, key in (
        ("config.json", "config_sha256"),
        ("scenarios.json", "scenario_sha256"),
    ):
        if sha256((path / filename).read_bytes()).hexdigest() != record[key]:
            raise ValueError(f"{path}: {filename} hash mismatch")
    config = loads((path / "config.json").read_bytes())
    if config["evaluation_seed"] != EVAL_SEED or not (path / "model.pt").is_file():
        raise ValueError(f"{path}: missing checkpoint or incorrect evaluation seed")

    terminal = record["terminal"]
    lap_steps = record["active_steps"]
    lap_speed_sums = record["forward_speed_sum"]
    track_count = 1 if smoke else 12
    cars = 4 if smoke else CARS_PER_TRACK
    episodes = track_count * cars
    if (
        len(terminal) != episodes
        or len(record["tracks"]) != track_count
        or len(set(record["tracks"])) != track_count
        or Counter(record["track_index"]) != {i: cars for i in range(track_count)}
        or set(terminal) - {0, 1, 2, 3, 4}
    ):
        raise ValueError(f"{path}: invalid first-episode coverage")
    if (
        len(lap_steps) != episodes
        or len(lap_speed_sums) != episodes
        or any(s <= 0 for s in lap_steps)
        or not all(map(isfinite, lap_speed_sums))
    ):
        raise ValueError(f"{path}: invalid speed samples")
    speed = mean(s / n for s, n in zip(lap_speed_sums, lap_steps, strict=True))

    bends = record["bends"]
    columns: dict[str, tuple] = {}
    if tuple(bends["sides"]) != SIDES:
        raise ValueError(f"{path}: invalid bend directions")
    for key in ("exits", "passages", "step_equivalents", "forward_speed_sum"):
        rows = bends[key]
        if len(rows) != episodes or any(len(row) != 2 for row in rows):
            raise ValueError(f"{path}: invalid bend samples for {key}")
        columns[key] = tuple(map(sum, zip(*rows, strict=True)))
    for index in range(episodes):
        for side in range(2):
            passage_count = bends["passages"][index][side]
            elapsed = bends["step_equivalents"][index][side]
            if (
                not 0 <= bends["exits"][index][side] <= passage_count
                or (elapsed > 0) != (passage_count > 0)
                or not 0 <= elapsed <= lap_steps[index] + 1e-8
            ):
                raise ValueError(f"{path}: invalid bend counts")
        if (
            sum(bends["exits"][index]) > int(terminal[index] == 1)
            or sum(bends["step_equivalents"][index]) > lap_steps[index] + 1e-8
        ):
            raise ValueError(f"{path}: inconsistent first-episode and bend totals")
    if not all(map(isfinite, columns["forward_speed_sum"])):
        raise ValueError(f"{path}: invalid bend speed samples")
    left_steps, right_steps = columns["step_equivalents"]
    left_sum, right_sum = columns["forward_speed_sum"]
    return (
        Scores(
            terminal.count(0),
            episodes,
            speed,
            columns["exits"],
            columns["passages"],
            (
                left_sum / left_steps if left_steps else None,
                right_sum / right_steps if right_steps else None,
            ),
        ),
        record["scenario_sha256"],
    )


def _mean_or_missing(values: Sequence[float | None]) -> float | None:
    return mean(v for v in values if v is not None) if None not in values else None


def _qualifies(
    arm: str,
    rates: Mapping[str, Sequence[float | None]],
    speeds: Mapping[str, Sequence[float | None]],
) -> bool:
    for index, direction in enumerate((1, -1, -1)):
        candidate = rates[arm][index]
        reference = speeds[arm][index]
        if candidate is None or reference is None:
            return False
        # Compare each metric against its own best arm. Every tied best must
        # also be within the pace tolerance for that metric to qualify.
        values = {key: row[index] for key, row in rates.items()}
        if any(value is None for value in values.values()):
            return False
        best = max(direction * value for value in values.values() if value is not None)
        if best - direction * candidate > RATE_MARGIN + 1e-12:
            return False
        for key, value in values.items():
            if value is not None and isclose(direction * value, best, abs_tol=1e-12):
                pace = speeds[key][index]
                if pace is None or abs(reference - pace) > SPEED_MARGIN + 1e-12:
                    return False
    return True


def _smallest(
    rates: Mapping[str, Sequence[float | None]],
    speeds: Mapping[str, Sequence[float | None]],
) -> str | None:
    ordered = sorted(ARMS, key=lambda arm: (ARMS[arm][0] * ARMS[arm][1], ARMS[arm][0]))
    return next((arm for arm in ordered if _qualifies(arm, rates, speeds)), None)


def decide(cells: Mapping[str, Sequence[Scores]]) -> str:
    """Apply the registered margin, pace, coverage and seed agreement rules."""
    if any(len(cells[arm]) != len(SEEDS) for arm in ARMS):
        raise ValueError("The decision requires all 15 cells")
    if any(min(row.passages) < MIN_PASSAGES for rows in cells.values() for row in rows):
        return "3 seeds cannot tell. A cell had fewer than 30 passages on one side."
    if any(
        max(cells[arm][i].rates[0] for arm in ARMS) < MIN_CLEAN_RATE
        for i in range(len(SEEDS))
    ):
        return "3 seeds cannot tell. A seed had fewer than 5% clean laps in every arm."
    picks = [
        _smallest(
            {arm: rows[i].rates for arm, rows in cells.items()},
            {arm: rows[i].speeds for arm, rows in cells.items()},
        )
        for i in range(len(SEEDS))
    ]
    means = _smallest(
        {
            arm: tuple(
                map(_mean_or_missing, zip(*(r.rates for r in rows), strict=True))
            )
            for arm, rows in cells.items()
        },
        {
            arm: tuple(
                map(_mean_or_missing, zip(*(r.speeds for r in rows), strict=True))
            )
            for arm, rows in cells.items()
        },
    )
    if means is not None and all(pick == means for pick in picks):
        count, spacing = ARMS[means]
        return f"Pilot choice is {means}, {count} × {spacing:.2f} m through {count * spacing:g} m."
    seed_picks = ", ".join(
        f"{seed} {pick or 'none'}" for seed, pick in zip(SEEDS, picks, strict=True)
    )
    return (
        f"3 seeds cannot tell. Smallest qualifying arms by seed are {seed_picks}. "
        f"The seed-mean choice is {means or 'none'}."
    )


def _format(value: float | None, fmt: str) -> str:
    return "—" if value is None else format(value, fmt)


def _row(arm: str, label: str, rows: Sequence[Scores]) -> str:
    count, spacing = ARMS[arm]
    rates = list(map(_mean_or_missing, zip(*(r.rates for r in rows), strict=True)))
    speeds = list(map(_mean_or_missing, zip(*(r.speeds for r in rows), strict=True)))
    clean = f"{sum(r.clean for r in rows)}/{sum(r.episodes for r in rows)}"
    fields = [
        f"{arm} ({count} × {spacing:.2f} m)",
        label,
        f"{clean} ({_format(rates[0], '.1%')})",
        _format(speeds[0], ".3f"),
    ]
    for side in range(2):
        totals = (
            f"{sum(r.exits[side] for r in rows)}/{sum(r.passages[side] for r in rows)}"
        )
        fields.extend(
            (
                f"{totals} ({_format(rates[side + 1], '.1%')})",
                _format(speeds[side + 1], ".3f"),
            )
        )
    return "| " + " | ".join(fields) + " |"


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cells: dict[str, list[Scores]] = {}
    seeds = SEEDS[:1] if args.smoke else SEEDS
    scenarios = set()
    for arm in ARMS:
        cells[arm] = []
        for seed in seeds:
            score, identity = load_cell(
                args.root / f"{arm}_{seed}", arm, seed, args.smoke
            )
            cells[arm].append(score)
            scenarios.add(identity)
    if len(scenarios) != 1:
        raise ValueError("Evaluation scenarios differ between cells")
    lines = [
        "# Waypoint policy CPU smoke" if args.smoke else "# Waypoint policy pilot",
        "",
        "CPU smoke checks the reporting chain." if args.smoke else decide(cells),
        "",
        (
            "| Arm | Seed | Clean first laps | Actual speed (m/s) | "
            "Left exits/passages | Left speed (m/s) | "
            "Right exits/passages | Right speed (m/s) |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, rows in cells.items():
        lines.extend(
            _row(arm, str(seed), (row,)) for seed, row in zip(seeds, rows, strict=True)
        )
        if not args.smoke:
            lines.append(_row(arm, "Mean", rows))
    lines.extend(
        (
            "",
            "Mean rows use equal seed weights for rates and speeds. Counts are sums.",
            "An em dash indicates that no speed or rate could be estimated.",
            "",
        )
    )
    staging = args.root / "summary.md.tmp"
    staging.write_text("\n".join(lines), encoding="utf-8")
    target = staging.replace(args.root / "summary.md")
    print(target)


if __name__ == "__main__":
    main()
