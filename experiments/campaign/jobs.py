"""Queue entries and atomic records shared by the S2 tools."""

from __future__ import annotations

from dataclasses import dataclass
from json import JSONDecodeError

# isort: split
from json import dumps

# isort: split
from json import loads
from pathlib import Path
from typing import Any

from experiments.policy_protocol import PILOT_SEEDS

ARMS = ("F-full", "F-cam", "F-cam-noisy", "F-wp", "F-cam-speed")
SPEEDS = (1.0, 1.5)
# The S2c sweep adds caps that are not part of the S2 decision table.
SWEEP_SPEEDS = (0.7, *SPEEDS, 2.0)
# Faster than any policy for the car: only to find where the best possible driver fails.
ORACLE_SPEEDS = (3.0, 4.0)
LAYOUTS = ("A2", "A4", "A10")
SEEDS = (*PILOT_SEEDS, 834107921, 1247393027)
SCHEMA = 1
CAPPED = "capped"
STEER_ONLY = "steer-only"
CONTROLS = (CAPPED, STEER_ONLY)
LEGACY = "legacy"
S2D = "s2d"
PLAIN = "plain"
CURV = "curv"
CURV_SEEDS = 3


@dataclass(frozen=True)
class Job:
    arm: str
    speed_mps: float
    layout: str
    seed_index: int
    output: Path
    control: str = CAPPED
    protocol: str = LEGACY
    reward: str = PLAIN

    def __post_init__(self) -> None:
        if (
            self.arm not in ARMS
            or self.speed_mps not in (*SWEEP_SPEEDS, *ORACLE_SPEEDS)
            or self.layout not in LAYOUTS
            or self.seed_index not in range(len(SEEDS))
            or self.control not in CONTROLS
            or self.protocol not in (LEGACY, S2D)
            or self.reward not in (PLAIN, CURV)
            or (
                self.reward == CURV
                and (self.arm, self.control, self.protocol, self.layout)
                != ("F-cam-speed", CAPPED, S2D, "A4")
            )
            or (self.reward == CURV and self.seed_index >= CURV_SEEDS)
        ):
            raise ValueError(f"Invalid S2 job {self}")

    def identity(self) -> dict[str, str | float | int]:
        identity = {
            "arm": self.arm,
            "speed_mps": self.speed_mps,
            "layout": self.layout,
            "seed_index": self.seed_index,
            "train_seed": SEEDS[self.seed_index],
            "control": self.control,
        }
        if self.protocol == S2D:
            identity.update(protocol=self.protocol, reward=self.reward)
        return identity


def read_jobs(path: Path) -> list[Job]:
    """Read jobs with optional control, protocol, and reward columns."""
    jobs = []
    outputs = set()
    identities = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        try:
            arm, speed, layout, seed, output, *options = fields
            if len(options) > 3:
                raise ValueError("Expected at most eight columns")
            job = Job(arm, float(speed), layout, int(seed), Path(output), *options)
            identity = tuple(job.identity().values())
            resolved = job.output.resolve()
            if resolved in outputs or identity in identities:
                raise ValueError("Duplicate job or output directory")
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
        outputs.add(resolved)
        identities.add(identity)
        jobs.append(job)
    return jobs


def read_record(path: Path) -> dict[str, Any]:
    try:
        record = loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, JSONDecodeError, UnicodeDecodeError):
        return {}
    return record if isinstance(record, dict) else {}


def write_record(path: Path, record: dict[str, Any]) -> None:
    staging = path.with_suffix(".json.tmp")
    staging.write_text(
        dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    staging.replace(path)


def is_complete(record: dict[str, Any]) -> bool:
    return (
        record.get("schema") == SCHEMA
        and record.get("complete") is True
        and isinstance(record.get("iterations"), int)
        and record["iterations"] > 0
        and isinstance(record.get("provenance"), dict)
        and isinstance(record.get("terminal"), list)
        and bool(record["terminal"])
    )


def matches(record: dict[str, Any], job: Job, mode: str) -> bool:
    return (
        record.get("mode") == mode
        and record.get("protocol", LEGACY) == job.protocol
        and all(record.get(key) == value for key, value in job.identity().items())
    )
