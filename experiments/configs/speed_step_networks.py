"""Speed step 1: networks for "shape" and "shape+speed", trained in exactly the same way.

Both see the same plain pictures with the right camera, four at a time, in the same order. The
training tracks are cut into five groups; each network leaves one group out and is scored there.
Design: reports/2026-12-28_speed_from_pictures_step/DESIGN.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from itertools import product
from json import dumps
from json import loads
from pathlib import Path
from time import perf_counter

import numpy as np

from deepracer_genesis.perception.model import save_checkpoint
from experiments.perception.real_look.all_values import NETWORK_FILE
from experiments.perception.real_look.all_values import PLAIN
from experiments.perception.real_look.all_values import REPORT_FILE
from experiments.perception.real_look.all_values import Study
from experiments.perception.real_look.all_values import as_text
from experiments.perception.real_look.all_values import error_table
from experiments.perception.real_look.all_values import frames
from experiments.perception.real_look.all_values import only
from experiments.perception.real_look.all_values import read_sets
from experiments.perception.real_look.all_values import read_track
from experiments.perception.real_look.all_values import tracks_in
from experiments.perception.real_look.lens_corpus import DT
from experiments.perception.real_look.lens_heads import BATCH
from experiments.perception.real_look.lens_heads import LONG_STEPS
from experiments.perception.real_look.lens_heads import Frames
from experiments.perception.real_look.lens_heads import PerceptionCNN
from experiments.perception.real_look.lens_heads import train

HERE = Path(__file__).resolve().parents[2]
CORPUS = HERE.parent / "camera-mount-train/runs/s3/corpus"
# Written by ``experiments.configs.speed_step_labels`` in the worktree speed-from-pictures.
LABELS = HERE.parent / "speed-from-pictures/logs/speed_step/labels"
OUT = HERE / "logs/speed_step/networks"
PARTS = ("wide_base", "wide_lens", "wide_mount")
SCORED_PART = "wide_base"  # the lens of our car, as in the drives
READINGS_FILE = "readings.npz"
SETS = ("shape", "shape+speed")
NUMBERS = range(3)  # networks per set and group


@dataclass(frozen=True)
class Training:
    """One network.

    Attributes:
        values: The set that it learns, one of ``SETS``.
        fold: Number of the group of tracks that it never sees.
        number: Which of the networks that differ only in chance.
    """

    values: str
    fold: int
    number: int

    @property
    def name(self) -> str:
        """Name of its folder, for example "shape+speed_fold0_n2"."""
        return f"{self.values}_fold{self.fold}_n{self.number}"

    @property
    def seed(self) -> int:
        """Both sets get the same seed, so they see the same pictures in the same order."""
        return 10 * self.fold + self.number


def read_study(corpus: Path, labels: Path) -> tuple[Study, list[tuple[str, ...]]]:
    """Reads the names and the scaling of all values, and the groups of tracks.

    Args:
        corpus: Folder of the pictures.
        labels: Folder of the labels.
    """
    table = loads((labels / "values.json").read_text())
    study = Study(
        corpus=corpus,
        labels=labels,
        names=tuple(row["name"] for row in table),
        units=tuple(row["unit"] for row in table),
        middle=np.array([row["middle"] for row in table]),
        spread=np.array([row["spread"] for row in table]),
        mirror=tuple(row["mirror"] for row in table),
        validation=(),
        columns=tuple(range(len(table))),
        label_size=len(table),
    )
    return study, [tuple(fold) for fold in loads((labels / "folds.json").read_text())]


def seen_frames(study: Study) -> list[Frames]:
    """Opens the plain pictures of every track except the group that is left out.

    Args:
        study: Files of the study; ``validation`` holds the group.
    """
    return [
        frames(study, part, "train", track, PLAIN)
        for part in PARTS
        for track in tracks_in(study, part, "train")
        if track not in study.validation
    ]


def score(model: PerceptionCNN, study: Study, device: str, out: Path) -> dict:
    """Measures the network on the tracks that it never saw, and keeps all its readings.

    Args:
        model: The network.
        study: Files of the study; ``validation`` holds these tracks.
        device: Where the network lives.
        out: Receives ``READINGS_FILE``.
    """
    pairs = [
        read_track(model, frames(study, SCORED_PART, "train", track, PLAIN), study, device)
        for track in study.validation
    ]
    seen, truth = (np.concatenate(side).astype(np.float32) for side in zip(*pairs, strict=True))
    np.savez_compressed(out / READINGS_FILE, names=study.names, seen=seen, truth=truth)
    table = error_table(seen, truth, study)
    print(as_text(table), flush=True)
    return table


def train_and_score(
    study: Study, training: Training, out: Path, device: str, steps: int, batch: int
) -> None:
    """Trains one network and saves it with its scores; the report comes last.

    Args:
        study: Files of the study, cut to the network's values and group.
        training: Which network.
        out: Its folder.
        device: "cuda", or "cpu" for a small check.
        steps: Training steps.
        batch: Pictures per step.
    """
    out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    data = seen_frames(study)
    model = train(data, PLAIN, training.seed, device, steps, batch, signs=study.mirror)
    save_checkpoint(model, out / NETWORK_FILE, frame_interval_s=DT)
    report = {
        "values": study.names,
        "never_seen": study.validation,
        "seed": training.seed,
        "look": PLAIN,
        "steps": steps,
        "batch": batch,
        "scores": score(model, study, device, out),
        "wall_s": perf_counter() - started,
    }
    (out / REPORT_FILE).write_text(dumps(report, indent=1))


def train_missing(trainings: Sequence[Training], out: Path) -> None:
    """Trains the networks that have no report yet.

    Args:
        trainings: Which networks.
        out: Folder that receives one folder per network.
    """
    study, folds = read_study(CORPUS, LABELS)
    sets = read_sets(LABELS)
    for training in trainings:
        folder = out / training.name
        if (folder / REPORT_FILE).exists():
            continue
        own = replace(only(study, sets[training.values]), validation=folds[training.fold])
        train_and_score(own, training, folder, "cuda", LONG_STEPS, BATCH)
        print(f"finished {training.name}", flush=True)


# One network of every kind first, so that a stopped queue leaves equal numbers of both sets.
TRAININGS = [
    Training(values, fold, number)
    for number, fold, values in product(NUMBERS, range(5), SETS)
]

if __name__ == "__main__":
    train_missing(TRAININGS, OUT)
    print("ALL END", flush=True)
