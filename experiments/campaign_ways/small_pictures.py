"""Packs a few of the stored pictures, for tests on a computer that does not have them.

Run it where the real pictures are, then copy ``data/`` into the other copy of the repository;
``places_example.py`` looks for the pictures there.
"""

from __future__ import annotations

from json import loads
from pathlib import Path
from shutil import copyfile

import numpy as np

from experiments.perception.real_look.all_values import LABEL_FILE
from experiments.perception.real_look.all_values import STACK_FILE
from experiments.places import PICTURES
from experiments.places import PICTURE_VALUES
from experiments.places import REPOSITORY

CAMERAS = ("wide_base", "wide_lens", "wide_mount")
TRACKS = ("Bowtie_track", "China_track", "Monaco")  # those of the tiny campaign
STACKS = 32  # per track and camera, of 768; a stack has four pictures
OUT = REPOSITORY / "data"
SMALL_PICTURES, SMALL_VALUES = OUT / "pictures", OUT / "picture_values"


def pack_pictures(source: Path, target: Path) -> None:
    """Copy the first stacks of a track; the pictures keep their form.

    Args:
        source: Folder of the track in ``PICTURES``.
        target: Its new folder.
    """
    attempt = loads((source / "complete.json").read_text())["attempt"]
    (target / attempt).mkdir(parents=True, exist_ok=True)
    copyfile(source / "complete.json", target / "complete.json")
    lookup = np.load(source / attempt / "lookup.npy")[:STACKS]
    used, places = np.unique(lookup, return_inverse=True)
    pictures = np.load(source / attempt / "low.npy", mmap_mode="r")[used]
    np.save(target / attempt / "low.npy", pictures)
    np.save(target / attempt / "lookup.npy", places.reshape(lookup.shape))
    np.save(target / attempt / "target.npy", np.load(source / attempt / "target.npy")[:STACKS])


def pack_values(source: Path, target: Path) -> None:
    """Copy the true road values of the same stacks.

    Args:
        source: Folder of the track in ``PICTURE_VALUES``.
        target: Its new folder.
    """
    target.mkdir(parents=True, exist_ok=True)
    for name in (LABEL_FILE, STACK_FILE):
        np.save(target / name, np.load(source / name)[:STACKS])


def main() -> None:
    """Pack all cameras and tracks."""
    for camera in CAMERAS:
        for track in TRACKS:
            place = Path(camera, "train", track)
            pack_pictures(PICTURES / place, SMALL_PICTURES / place)
            pack_values(PICTURE_VALUES / place, SMALL_VALUES / place)
    for file in PICTURE_VALUES.glob("*.json"):  # names and scaling of the values
        copyfile(file, SMALL_VALUES / file.name)
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
