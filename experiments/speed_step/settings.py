"""Does the speed help when a network reads it from pictures: files, tracks, cameras and seeds.

Question, rule and limits: reports/2026-12-28_speed_from_pictures_step/DESIGN.md.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path

from experiments.camera_mount import HEIGHTS_M
from experiments.camera_mount import TILTS_DEG
from experiments.configs.camera_chain_random_car import HELD_OUT
from experiments.named_sets.settings import BASIC
from experiments.named_sets.settings import DYNAMICS_SMALL
from experiments.named_sets.settings import OUR_CAMERA
from experiments.places import PICTURES
from experiments.places import WORKTREES

HERE = Path(__file__).resolve().parents[2]
OUT = HERE / "logs/speed_step"
CORPUS = PICTURES  # pictures; read only
PARTS = ("wide_base", "wide_lens", "wide_mount")  # all with 12.0-15.5 cm and 8.5-14.5 degrees
LABELS = OUT / "labels"
VALUES_FILE = LABELS / "values.json"  # these three are for the network's program
SETS_FILE = LABELS / "sets.json"
FOLDS_FILE = LABELS / "folds.json"
NETWORKS = WORKTREES / "feature-match-network/logs/speed_step/networks"
RECORDINGS = OUT / "recordings"
ERRORS = OUT / "recorded_errors"  # <set of values>.npz, what the new policies replay
POLICIES = OUT / "policies"
DRIVES = OUT / "drives"
TEST_C = WORKTREES / "named-sets/logs/feature_test_c"  # finished policies; read only

SMALLER, LARGER = "shape", "shape+speed"  # the two sets of values
VALUES = (SMALLER, LARGER)
RANDOM_SETS = (BASIC, DYNAMICS_SMALL)
LIMIT = 2.0  # m/s
SEEDS = range(40)  # policies per set and kind of cars
TOGETHER = 20  # policies in one simulator, as in test C
NETWORKS_PER_FOLD = 3  # per set of values
# Lens and look as in the pictures of the training; every car has its own height and tilt.
CAMERA = replace(OUR_CAMERA, height_m=HEIGHTS_M, tilt_deg=TILTS_DEG)

# The 47 training tracks in five groups. The networks of a group learn from the other four, so
# they read only tracks that they never saw. Sisters ("_open", "_pro") are in the same group;
# narrow (0.30-0.38 m half width) and wide (0.7 m) tracks are spread out.
FOLDS = (
    ("AWS_track", "H_track", "Austin", "2022_april_open", "2022_april_pro", "dubai_open",
     "dubai_pro", "Albert", "2022_august_pro"),
    ("Bowtie_track", "China_track", "Monaco", "2022_june_open", "2022_june_pro",
     "jyllandsringen_open", "jyllandsringen_pro", "Belille", "2022_july_pro"),
    ("Mexico_track", "2024_reinvent_champ_cw", "2022_reinvent_champ", "2022_march_open",
     "2022_march_pro", "morgan_open", "morgan_pro", "LGSWide", "AmericasGeneratedInclStart"),
    ("Tokyo_Training_track", "Virtual_May19_Train_track", "July_2020", "2022_october_open",
     "2022_october_pro", "penbay_open", "penbay_pro", "Vegas_track", "arctic_pro",
     "hamption_pro"),
    ("Spain_track", "2022_september_open", "2022_september_pro", "red_star_open",
     "red_star_pro", "thunder_hill_open", "thunder_hill_pro", "caecer_gp",
     "reInvent2019_track", "2022_summit_speedway_mini"),
)
TRAINING_TRACKS = tuple(sorted(track for fold in FOLDS for track in fold))
UNSEEN_TRACKS = tuple(sorted(HELD_OUT))  # no network and no policy saw them; only reported


def fold_of(track: str) -> int:
    """Finds the group whose networks never saw a track; unseen tracks take turns.

    Args:
        track: Name of a training track or of an unseen track.
    """
    if track in UNSEEN_TRACKS:
        return UNSEEN_TRACKS.index(track) % len(FOLDS)
    return next(number for number, fold in enumerate(FOLDS) if track in fold)


def network_file(values: str, fold: int, number: int) -> Path:
    """Names the file of one network.

    Args:
        values: The set that it learns, one of ``VALUES``.
        fold: The group of tracks that it never saw.
        number: From 0 to ``NETWORKS_PER_FOLD`` - 1.
    """
    return NETWORKS / f"{values}_fold{fold}_n{number}/perception.pt"


def check_networks() -> None:
    """Checks that all networks exist, before any time is spent.

    Raises:
        FileNotFoundError: If one is missing.
    """
    every = product(VALUES, range(len(FOLDS)), range(NETWORKS_PER_FOLD))
    missing = [file for file in (network_file(*one) for one in every) if not file.exists()]
    if missing:
        raise FileNotFoundError(f"Train these networks first: {missing}")
