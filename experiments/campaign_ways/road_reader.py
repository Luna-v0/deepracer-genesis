"""Decoupled, first part: a network learns to read the road from stored pictures.

There is no simulator and no driving. The 38 GB of pictures are only on the owner's PC.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from json import dumps
from json import loads
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import torch

from deepracer_genesis.experiment import EvalRecord
from deepracer_genesis.experiment import capture_provenance
from deepracer_genesis.perception.model import save_checkpoint
from experiments.campaign_ways.chain import READER
from experiments.campaign_ways.chain import as_text
from experiments.campaign_ways.chain import check_stages
from experiments.campaign_ways.chain import stage
from experiments.campaign_ways.new_process import in_new_process
from experiments.campaign_ways.stages import LearnFromPictures
from experiments.campaign_ways.stages import RecordedPictures
from experiments.campaign_ways.stages import RoadReader
from experiments.configs.speed_step_networks import CORPUS
from experiments.configs.speed_step_networks import LABELS
from experiments.configs.speed_step_networks import SCORED_PART
from experiments.configs.speed_step_networks import read_study
from experiments.configs.three_ways_readers import FIRST_SEED
from experiments.perception.real_look.all_values import PLAIN
from experiments.perception.real_look.all_values import REPORT_FILE
from experiments.perception.real_look.all_values import frames
from experiments.perception.real_look.all_values import only
from experiments.perception.real_look.all_values import read_sets
from experiments.perception.real_look.all_values import read_track
from experiments.perception.real_look.all_values import tracks_in
from experiments.perception.real_look.lens_corpus import DT
from experiments.perception.real_look.lens_heads import train as fit

if TYPE_CHECKING:
    from deepracer_genesis.campaign.plan import Cell
    from torch.nn import Module

    from deepracer_genesis.experiment import Pipeline
    from experiments.perception.real_look.all_values import Study
    from experiments.perception.real_look.lens_heads import Frames

ERROR = "reading_error_cm"  # name in the records
READER_FILE, ERRORS_FILE = "reader.pt", "reading_errors.json"
CM_PER_M = 100


@dataclass(frozen=True)
class Pictures:
    """Where the pictures and their true road values are.

    Attributes:
        corpus: Folder of the pictures.
        labels: Folder of the true values.
    """

    corpus: Path = CORPUS
    labels: Path = LABELS


STORED = Pictures()


def train(cells: Sequence[Cell]) -> list[EvalRecord]:
    """Train the readers of the cells one after the other, and measure their errors.

    ``Cell.steps`` counts driving steps, so it means nothing here; the chain has the length.

    Args:
        cells: The trainings.

    Returns:
        One record per cell, in the same order; every scoring track holds ``ERROR``.
    """
    for cell in cells:
        check_stages(cell.pipeline, READER)
        in_new_process(train_one, cell)
    return [record(cell) for cell in cells]


def score(record: EvalRecord) -> float:
    """Tell the search how good a reader is.

    Args:
        record: From ``train``.

    Returns:
        Minus the mean error over the scoring tracks, in cm; higher is better.
    """
    return -fmean(values[ERROR] for values in record.holdout.values())


def mean_error(folder: Path) -> float:
    """Read how wrong a reader is.

    Args:
        folder: The folder of its cell.

    Returns:
        The mean error over the scoring tracks, in cm.
    """
    return fmean(loads((folder / ERRORS_FILE).read_text()).values())


def train_one(cell: Cell, pictures: Pictures = STORED) -> None:
    """Train one reader in this program and write its network and its errors.

    Args:
        cell: The training.
        pictures: Where the pictures are.
    """
    cell.root.mkdir(parents=True, exist_ok=True)
    study = study_of(cell.pipeline, pictures)
    model = trained_reader(cell.pipeline, cell.train_tracks, cell.seed, pictures)
    save_reader(model, study.names, cell.root / READER_FILE)
    errors = {track: error_on(model, study, track) for track in cell.score_tracks}
    (cell.root / ERRORS_FILE).write_text(dumps(errors))


def study_of(chain: Pipeline, pictures: Pictures) -> Study:
    """Open the pictures' true values, cut to those that the network reads.

    Args:
        chain: The reader's experiment.
        pictures: Where the pictures are.

    Returns:
        Names, units, scaling and files.
    """
    study, _ = read_study(pictures.corpus, pictures.labels)
    return only(study, read_sets(pictures.labels)[stage(chain, RoadReader).values])


def trained_reader(
    chain: Pipeline, tracks: Sequence[str], seed: int, pictures: Pictures = STORED
) -> Module:
    """Train a reader with the pilot's function.

    Args:
        chain: The reader's experiment.
        tracks: The only tracks whose pictures it sees.
        seed: Number of the repeat.
        pictures: Where the pictures are.

    Returns:
        The trained network, on the card if there is one.
    """
    reader, length = stage(chain, RoadReader), stage(chain, LearnFromPictures)
    study = study_of(chain, pictures)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = perf_counter()
    model = fit(
        seen_pictures(study, stage(chain, RecordedPictures).cameras, tracks),
        PLAIN,
        FIRST_SEED + seed,
        device,
        length.steps,
        length.batch,
        signs=study.mirror,
        layers={**reader.cnn, "head": reader.hidden},
        rate=length.lr,
    )
    print(f"reader trained in {perf_counter() - started:.0f} s", flush=True)
    return model


def seen_pictures(study: Study, cameras: Sequence[str], tracks: Sequence[str]) -> list[Frames]:
    """Open the pictures of the training tracks.

    Args:
        study: Files and scaling.
        cameras: Folders of the pictures, one per kind of camera.
        tracks: The training tracks.

    Returns:
        One entry per kind of camera and track.

    Raises:
        ValueError: If a track has no pictures.
    """
    for camera in cameras:
        missing = set(tracks) - set(tracks_in(study, camera, "train"))
        if missing:
            raise ValueError(f"{study.corpus / camera} has no pictures of {sorted(missing)}")
    return [
        frames(study, camera, "train", track, PLAIN)
        for camera in cameras
        for track in sorted(tracks)
    ]


def error_on(model: Module, study: Study, track: str) -> float:
    """Measure a reader on one track with our car's lens.

    Args:
        model: The reader.
        study: Files and scaling.
        track: A track that it never saw.

    Returns:
        Mean absolute error in cm over all pictures and all nine values: the car's distance to
        the middle, and where the road is 0.5, 1, 1.5 and 2 m ahead (forward and left).

    Raises:
        ValueError: If one of the values is no length.
    """
    if set(study.units) != {"m"}:
        raise ValueError(f"An error in cm needs lengths, not {study.units}")
    pictures = frames(study, SCORED_PART, "train", track, PLAIN)
    device = str(next(model.parameters()).device)
    seen, truth = read_track(model, pictures, study, device)
    return CM_PER_M * float(np.abs(seen - truth).mean())


def save_reader(model: Module, names: Sequence[str], file: Path) -> None:
    """Save a reader, and beside it the names of what it reads.

    Args:
        model: The reader.
        names: What it reads, in the order of its outputs.
        file: Where to save it.
    """
    save_checkpoint(model, file, frame_interval_s=DT)
    (file.parent / REPORT_FILE).write_text(dumps({"values": list(names)}))


def record(cell: Cell) -> EvalRecord:
    """Collect what the campaign keeps about a reader.

    Args:
        cell: A trained cell.

    Returns:
        The record.
    """
    errors = (cell.root / ERRORS_FILE).read_text()
    return EvalRecord(
        seed=cell.seed,
        variant=cell.method_name,
        kind="campaign_ways",
        holdout={track: {ERROR: error} for track, error in loads(errors).items()},
        provenance=capture_provenance(__file__),
        extra={"chain": as_text(cell.pipeline), "train_tracks": list(cell.train_tracks)},
    )
