"""One network that reads every road value of the feature study at once, or only one set of them.

It is the recipe ``wide_long`` with other outputs. The labels, their order and their scaling
come from the files that the study wrote (``experiments/feature_match`` on its own branch), so
an output of this network is exactly what a policy of the study gets as input.
"""

from __future__ import annotations

from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from json import dumps
from json import loads
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from deepracer_genesis.perception.model import load_checkpoint
from deepracer_genesis.perception.model import save_checkpoint
from experiments.perception.real_look.dash_score import DASH_FILE
from experiments.perception.real_look.dash_score import score_dashes
from experiments.perception.real_look.lens_corpus import DT
from experiments.perception.real_look.lens_heads import Frames
from experiments.perception.real_look.lens_heads import real_bends
from experiments.perception.real_look.lens_heads import train
from experiments.perception.real_look.lens_motion import relative_poses
from experiments.perception.real_look.waypoint_geometry import DISTANCES
from experiments.perception.real_look.waypoint_geometry import WAYPOINT_SCALE_M
from experiments.perception.real_look.waypoint_real import LAB_WIDTH_M
from experiments.perception.real_look.waypoint_real import SIGN
from experiments.perception.real_look.waypoint_real import read_labs
from experiments.perception.real_look.waypoint_real import report_loaders

RECIPE = "wide_long"  # how the pictures are painted
PLAIN = "base"  # pictures as the simulator draws them, for the scores
PARTS = ("base", "lens", "mount")
LABEL_FILE, STACK_FILE = "labels.npy", "stack_poses.npy"
NETWORK_FILE, REPORT_FILE = "perception.pt", "metrics.json"
POINTS = tuple(f"{side}_{distance}m" for distance in DISTANCES for side in ("forward", "left"))
ALL_VALUES = "all_values"  # name of the networks that read every value
OLD_OUTPUTS = 10  # four points, offset in half widths, heading / pi


@dataclass(frozen=True)
class Study:
    """Files of the feature study.

    Attributes:
        corpus: Folder of the pictures, ``<part>/<group>/<track>``.
        labels: Folder of the labels, with the same folders inside.
        names: The values that the network reads, in the order of its outputs.
        units: Unit of every value.
        middle: What is subtracted from every value before it is scaled.
        spread: What it is then divided by.
        mirror: -1 for the values that change their sign in a mirrored picture, else 1.
        validation: Training tracks that the network must not see.
        columns: Place of every one of ``names`` in a row of the label files.
        label_size: How many values such a row has; more than ``names`` for a smaller set.
    """

    corpus: Path
    labels: Path
    names: tuple[str, ...]
    units: tuple[str, ...]
    middle: np.ndarray
    spread: np.ndarray
    mirror: tuple[int, ...]
    validation: tuple[str, ...]
    columns: tuple[int, ...]
    label_size: int


def read_study(corpus: Path, labels: Path) -> Study:
    """Reads the names, the scaling and the split that the study wrote beside its labels.

    Args:
        corpus: Folder of the pictures.
        labels: Folder of the labels.
    """
    table = loads((labels / "values.json").read_text())
    return Study(
        corpus=corpus,
        labels=labels,
        names=tuple(row["name"] for row in table),
        units=tuple(row["unit"] for row in table),
        middle=np.array([row["middle"] for row in table]),
        spread=np.array([row["spread"] for row in table]),
        mirror=tuple(row["mirror"] for row in table),
        validation=tuple(loads((labels / "validation_tracks.json").read_text())),
        columns=tuple(range(len(table))),
        label_size=len(table),
    )


def read_sets(labels: Path) -> dict[str, tuple[str, ...]]:
    """Reads which values every set of the study has, for example those of "core".

    Args:
        labels: Folder of the labels, with ``sets.json``.
    """
    sets = loads((labels / "sets.json").read_text())
    return {name: tuple(values) for name, values in sets.items()}


def only(study: Study, names: Sequence[str]) -> Study:
    """Keeps some of the values; the pictures, the scaling and the split stay the same.

    Args:
        study: The study with every value.
        names: The values that the network should learn, in the order of its outputs.

    Raises:
        ValueError: If the study does not have one of the values.
    """
    unknown = set(names) - set(study.names)
    if unknown:
        raise ValueError(f"The study has no values {sorted(unknown)}, only {study.names}")
    places = [study.names.index(name) for name in names]
    return replace(
        study,
        names=tuple(names),
        units=tuple(study.units[place] for place in places),
        middle=study.middle[places],
        spread=study.spread[places],
        mirror=tuple(study.mirror[place] for place in places),
        columns=tuple(study.columns[place] for place in places),
    )


def tracks_in(study: Study, part: str, group: str) -> list[str]:
    """Lists the labelled tracks of one part of the pictures.

    Args:
        study: Files of the study.
        part: Which pictures, for example "lens".
        group: "train" or "held-out".
    """
    files = (study.labels / part / group).glob(f"*/{LABEL_FILE}")
    return sorted(file.parent.name for file in files)


def frames(study: Study, part: str, group: str, track: str, look: str) -> Frames:
    """Opens the pictures of one track, with the study's labels and the car's true path.

    Args:
        study: Files of the study.
        part: Which pictures, for example "lens".
        group: "train" or "held-out".
        track: Name of the track.
        look: ``RECIPE`` for training, ``PLAIN`` for scores.

    Raises:
        ValueError: If the labels do not belong to these pictures.
    """
    folder = study.corpus / part / group / track
    attempt = folder / loads((folder / "complete.json").read_text())["attempt"]
    opened = Frames(attempt, look, part)
    labels = study.labels / part / group / track
    stored = np.load(labels / LABEL_FILE)
    opened.pose = relative_poses(np.load(labels / STACK_FILE)).astype(np.float32)
    if stored.shape != (len(opened.lookup), study.label_size):
        pictures = len(opened.lookup)
        raise ValueError(f"{labels}: {stored.shape} labels for {pictures} pictures")
    opened.target = np.ascontiguousarray(stored[:, study.columns])
    return opened


def training_frames(study: Study) -> list[Frames]:
    """Opens the painted pictures of every training track except the validation tracks."""
    return [
        frames(study, part, "train", track, RECIPE)
        for part in PARTS
        for track in tracks_in(study, part, "train")
        if track not in study.validation
    ]


def scored_frames(study: Study) -> Iterator[tuple[str, dict[str, Frames]]]:
    """Gives the name and the tracks of every group of pictures that the network never saw."""
    for part in PARTS:
        tracks = {
            track: frames(study, part, "train", track, PLAIN) for track in study.validation
        }
        yield f"validation_{part}", tracks
    unseen = tracks_in(study, "base", "held-out")
    yield "unseen_base", {t: frames(study, "base", "held-out", t, PLAIN) for t in unseen}


@torch.inference_mode()
def read_values(model: nn.Module, stacks: np.ndarray, study: Study, device: str) -> np.ndarray:
    """Reads every value from picture stacks, in metres, radians and m/s.

    Args:
        model: The network.
        stacks: ``(pictures, 12, 120, 160)`` colours from 0 to 1.
        study: Tells the scaling.
        device: Where the network lives.
    """
    outputs = model(torch.as_tensor(stacks, dtype=torch.float32, device=device))
    return outputs.cpu().numpy() * study.spread + study.middle


def read_track(
    model: nn.Module, track: Frames, study: Study, device: str
) -> tuple[np.ndarray, np.ndarray]:
    """Reads all pictures of a track.

    Args:
        model: The network.
        track: The pictures.
        study: Tells the scaling.
        device: Where the network lives.

    Returns:
        What the network read and the truth, ``(pictures, values)``, in units.
    """
    seen = []
    for rows in np.array_split(np.arange(len(track.target)), len(track.target) // 64 + 1):
        pictures, _ = track.batch(rows)
        stacks = np.moveaxis(pictures, -1, 2).reshape(len(rows), -1, *pictures.shape[2:4]) / 255
        seen.append(read_values(model, stacks, study, device))
    return np.concatenate(seen), track.target * study.spread + study.middle


def error_table(seen: np.ndarray, truth: np.ndarray, study: Study) -> dict[str, dict[str, float]]:
    """Measures the error of every value.

    Args:
        seen: ``(pictures, values)`` read by the network, in units.
        truth: The same shape.
        study: Tells the names and units.

    Returns:
        For every value its unit, mean absolute error, bias, standard error of a reading
        (``rmse``), and ``share``: ``rmse`` divided by how much the value varies over the
        training pictures. A share of 1 is as bad as always answering the mean.
    """
    gap = seen - truth
    rmse = np.sqrt((gap**2).mean(axis=0))
    columns = zip(
        study.names, study.units, np.abs(gap).mean(axis=0).tolist(), gap.mean(axis=0).tolist(),
        rmse.tolist(), (rmse / study.spread).tolist(), strict=True,
    )
    return {
        name: {"unit": unit, "mean_abs": size, "bias": bias, "rmse": spread, "share": share}
        for name, unit, size, bias, spread, share in columns
    }


def score_pictures(model: nn.Module, study: Study, device: str, out: Path) -> dict:
    """Measures the network on every group of unseen tracks and keeps all its readings.

    Args:
        model: The network.
        study: Files of the study.
        device: Where the network lives.
        out: Receives one ``readings-<group>.npz`` per group.
    """
    report = {}
    for group, tracks in scored_frames(study):
        pairs = {name: read_track(model, track, study, device) for name, track in tracks.items()}
        seen, truth = (np.concatenate(side) for side in zip(*pairs.values(), strict=True))
        names = np.repeat(list(pairs), [len(pair[0]) for pair in pairs.values()])
        np.savez_compressed(out / f"readings-{group}.npz", names=study.names, track=names,
                            seen=seen.astype(np.float32), truth=truth.astype(np.float32))
        report[group] = {
            "all": error_table(seen, truth, study),
            "tracks": {name: error_table(*pair, study) for name, pair in pairs.items()},
        }
        print(f"{group}\n{as_text(report[group]['all'])}", flush=True)
    return report


def as_text(table: dict[str, dict[str, float]]) -> str:
    """Writes an ``error_table`` with one line per value."""
    return "\n".join(
        f"  {name:14} {row['mean_abs']:7.3f} {row['unit']:4} rmse {row['rmse']:.3f} "
        f"bias {row['bias']:+.3f} share of spread {row['share']:.2f}"
        for name, row in table.items()
    )


class OldOutputs(nn.Module):
    """Gives the network's readings in the old form, for the checks on real pictures.

    A value that the network does not read becomes "not a number", so it cannot be used unseen.

    Attributes:
        network: The network, which reads at least the four road points.
        filled: Places of the old outputs that the network can fill.
        read: For each of ``filled``, its place among the network's readings.
        divisor: Metres or radians that count as 1 in each of these old outputs.
    """

    def __init__(self, network: nn.Module, study: Study) -> None:
        super().__init__()
        self.network = network
        old_names = (*POINTS, "offset", "heading")
        divisors = (*[WAYPOINT_SCALE_M] * len(POINTS), LAB_WIDTH_M, torch.pi)
        self.filled = [place for place, name in enumerate(old_names) if name in study.names]
        self.read = [study.names.index(old_names[place]) for place in self.filled]
        divisor = [divisors[place] for place in self.filled]
        self.register_buffer("divisor", torch.tensor(divisor, dtype=torch.float32))
        self.register_buffer("middle", torch.tensor(study.middle, dtype=torch.float32))
        self.register_buffer("spread", torch.tensor(study.spread, dtype=torch.float32))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        values = self.network(images) * self.spread + self.middle
        old = values.new_full((len(values), OLD_OUTPUTS), torch.nan)
        old[:, self.filled] = values[:, self.read] / self.divisor
        return old


def score_real(model: nn.Module, study: Study, device: str, out: Path) -> dict:
    """Checks the network on every real picture that has a label.

    Args:
        model: The network.
        study: Tells the scaling.
        device: Where the network lives.
        out: Folder for the errors of every picture with yellow dashes.

    Returns:
        The three lab poses. If the network reads all four road points, which these two checks
        use, also the 39 labelled bends and the distance to the yellow dashes.
    """
    scores = {"lab_poses": score_lab_poses(model, study, device)}
    if set(POINTS) <= set(study.names):
        old = OldOutputs(model, study).to(device).eval()
        scores["bends"] = real_bends(old, PLAIN, device)
        scores["dashes"] = score_dashes(old, device, out / DASH_FILE)
    return scores


def score_lab_poses(model: nn.Module, study: Study, device: str) -> list[dict]:
    """Compares the network with the three places in the lab where the car stood still.

    Args:
        model: The network.
        study: Tells the names and the scaling.
        device: Where the network lives.

    Returns:
        For every place the truth and the reading of what was measured there and is read.
    """
    photos, missing = read_labs(*report_loaders())
    if missing:
        raise FileNotFoundError(f"Lab photos are missing: {missing}")
    rows = []
    for row, stacks in photos:
        read = np.median(read_values(model, stacks, study, device), axis=0)
        seen = dict(zip(study.names, read.tolist(), strict=True))
        truth = {name: value for name, value in lab_truth(row).items() if name in seen}
        rows.append({"pose": int(row["pose"]), "truth": truth,
                     "seen": {name: seen[name] for name in truth}})
    return rows


def lab_truth(row: dict[str, str]) -> dict[str, float]:
    """Reads what was measured at one place in the lab, in metres, radians and m/s.

    Args:
        row: Its line of ``positions.csv``; the heading is "straight", "left 15" or "right 15".
    """
    if float(row["cm_from_centre"]) != 0:
        raise ValueError("Only places in the middle of the road have a clear sign")
    words = row["heading"].split()
    degrees = 0.0 if words == ["straight"] else SIGN[words[0]] * float(words[1])
    return {"offset": 0.0, "heading": float(np.deg2rad(degrees)), "speed": 0.0,
            "half_width": LAB_WIDTH_M}


def train_and_score(
    study: Study, seed: int, out: Path, device: str, steps: int, batch: int
) -> None:
    """Trains one network and saves it with its scores on simulated pictures.

    Args:
        study: Files of the study.
        seed: Training seed.
        out: Folder for the network and ``metrics.json``.
        device: "cuda", or "cpu" for a small check.
        steps: Training steps.
        batch: Pictures per step.
    """
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    data = training_frames(study)
    model = train(data, RECIPE, seed, device, steps, batch, signs=study.mirror)
    save_checkpoint(model, out / NETWORK_FILE, frame_interval_s=DT)
    report = {
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "values": study.names,
        "validation_tracks": study.validation,
        "scores": score_pictures(model, study, device, out),
        "wall_s": perf_counter() - start,
    }
    (out / REPORT_FILE).write_text(dumps(report, indent=1))


def add_real_scores(study: Study, out: Path, device: str) -> None:
    """Adds the scores on real pictures to a finished network's report.

    Args:
        study: Files of the study.
        out: The network's folder.
        device: Where to calculate.
    """
    model = load_checkpoint(out / NETWORK_FILE, device).to(device).eval()
    report = loads((out / REPORT_FILE).read_text())
    report["real"] = score_real(model, study, device, out)
    (out / REPORT_FILE).write_text(dumps(report, indent=1))


def finished(out: Path) -> bool:
    """Says whether a network is trained and scored, also on the real pictures."""
    report = out / REPORT_FILE
    return report.exists() and "real" in loads(report.read_text())


def run(
    study: Study, seeds: Sequence[int], out: Path, steps: int, batch: int, name: str = ALL_VALUES
) -> None:
    """Trains one network per seed on the GPU; finished ones are skipped.

    Args:
        study: Files of the study.
        seeds: Training seeds.
        out: Folder that receives ``<name>_s<seed>`` per network.
        steps: Training steps.
        batch: Pictures per step.
        name: What the network learns, for example "core" for a study that ``only`` cut to that set.
    """
    for seed in seeds:
        folder = out / f"{name}_s{seed}"
        if finished(folder):
            continue
        if not (folder / REPORT_FILE).exists():
            train_and_score(study, seed, folder, "cuda", steps, batch)
        add_real_scores(study, folder, "cuda")
        print(f"finished {folder}", flush=True)
    print("ALL END", flush=True)
