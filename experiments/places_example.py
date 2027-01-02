"""Copy this to ``places.py`` beside it, which git ignores, and change what is elsewhere here."""

from __future__ import annotations

from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]

# --- the campaign of question 1 ---
# Training pictures of the road readers (only the files low.npy, lookup.npy and target.npy, 22 GB)
# and the true road values of every picture (13 MB).
PICTURES = REPOSITORY / "data/pictures"
PICTURE_VALUES = REPOSITORY / "data/picture_values"
# Names of the computers that have the pictures, as ``hostname`` prints them; None: all have them.
PICTURE_COMPUTERS: tuple[str, ...] | None = None
# Programs that use the graphics card wait for this file, so that only one uses it at a time.
CARD_LOCK = REPOSITORY / "logs/card.lock"

# --- a campaign on two computers: see services.py ---
DATABASE_COMPUTER = "my-computer"  # has the database, the tunnel and the nightly copy
OTHER_COMPUTER = "laptop"  # its name for ssh on that computer
OTHER_RESULTS = "deepracer-genesis/runs/campaigns/"  # on the other computer
BACKUPS = REPOSITORY / "backups"  # best on another disk; must exist
PROCESSORS = "0-2"  # cores that the programs of the campaign may use

# --- older studies; the campaign needs none of these ---
STUDIES = REPOSITORY.parent / "deepracer-studies"  # the repository deepracer-studies
WORKTREES = REPOSITORY.parent  # holds folders of this repository with older results
REPORTS = REPOSITORY.parent / "reports"
RAW_PICTURES = REPOSITORY / "data/raw_pictures"
