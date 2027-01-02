"""Where the study keeps its files, and which tracks the network must not train on."""

from __future__ import annotations

from pathlib import Path

from experiments.places import WORKTREES

HERE = Path(__file__).resolve().parents[2]
OUT = HERE / "logs/feature_match"
FINISHED = WORKTREES / "feature-match/logs/feature_match"  # results of the study; read only
LABELS = OUT / "labels"
VALUES_FILE = LABELS / "values.json"  # names, units and scaling, for the network's program
VALIDATION_FILE = LABELS / "validation_tracks.json"  # for the same program
SETS_FILE = LABELS / "sets.json"  # which values every set has, for the same program
RECORDED_ERRORS = OUT / "recorded_errors.npz"  # from ``record_errors``, for step 2
OWN_ERRORS = OUT / "own_errors"  # <set>.npz: the same for the networks that learned one set
# What policies replay: the finished recordings, never those that this folder writes.
REPLAYED_ERRORS = FINISHED / "recorded_errors.npz"
REPLAYED_OWN_ERRORS = FINISHED / "own_errors"
CAMERA_ERRORS = HERE / "logs/camera_errors/recorded_errors.npz"  # from ``record_camera_errors``
CORPUS = WORKTREES / "s3-cnn/runs/s3/corpus"  # pictures; read only
PARTS = ("base", "lens", "mount")  # the pictures that the recipe ``wide_long`` trains on
# Five of the 47 training tracks, kept from the network: its errors are measured on them.
# One narrow, one of 0.46 m, two of 0.53 m and one of 0.72 m half width, like the 12 unseen
# tracks, and none has a sister track in training (for example "_open" and "_pro").
VALIDATION_TRACKS = ("China_track", "July_2020", "Albert", "LGSWide", "Monaco")
