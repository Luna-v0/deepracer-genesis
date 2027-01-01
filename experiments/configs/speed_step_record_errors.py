"""Speed step 2: records how the new networks misread the road, on tracks they never saw."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from experiments.feature_match.recorded_errors import describe
from experiments.feature_match.road_values import NAMES
from experiments.speed_step.drives import drive_missing
from experiments.speed_step.plan import error_file
from experiments.speed_step.plan import recording
from experiments.speed_step.settings import ERRORS
from experiments.speed_step.settings import TRAINING_TRACKS
from experiments.speed_step.settings import VALUES
from experiments.speed_step.settings import check_networks

PARALLEL = 1  # simulators on the graphics card; two are not known to fit into 16 GB


def join(files: Iterable[Path], out: Path) -> str:
    """Joins the recordings of all tracks into the file that ``RecordedErrors`` replays.

    Args:
        files: From ``ManyReaders.save_errors``.
        out: The ``.npz`` file to write.

    Returns:
        One line for every value that the networks read.
    """
    errors, ends = [], []
    for file in files:
        with np.load(file) as saved:
            errors.append(saved["errors"])
            ends.append(saved["ends"])
    every_error, every_end = np.concatenate(errors).astype(np.float32), np.concatenate(ends)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, names=NAMES, errors=every_error, ends=every_end)
    return describe(every_error, every_end)


if __name__ == "__main__":
    check_networks()
    drive_missing([recording(track) for track in TRAINING_TRACKS], PARALLEL)
    for chosen in VALUES:
        print(chosen)
        print(join([error_file(track, chosen) for track in TRAINING_TRACKS],
                   ERRORS / f"{chosen}.npz"), flush=True)
    print("ALL END", flush=True)
