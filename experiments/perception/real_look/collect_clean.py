"""Collects the pilot's frames in flat, unrandomised colours, so parts are separable.

The usage line is in main(); rerun to resume.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from deepracer_genesis.datasets.splits import is_reserved_circuit

# This package lives in the studies worktree, which must come first on the path.
from experiments.perception_corpus.collect import collect_corpus
from experiments.perception_corpus.config import CorpusConfig
from experiments.perception_corpus.splits import find_leaks

TRAIN = (
    "2022_april_pro",
    "2022_june_open",
    "2022_march_open",
    "2022_october_open",
    "2022_summit_speedway_mini",
    "AWS_track",
    "Albert",
    "Austin",
    "Bowtie_track",
    "China_track",
    "Mexico_track",
    "Spain_track",
    "dubai_open",
    "red_star_pro",
)
HELD_OUT = (
    "Aragon",
    "Canada_Training",
    "FS_June2020",
    "New_York_Track",
    "Singapore",
    "caecer_loop",
)


def main() -> None:
    """Collects the training tracks, then a smaller held-out set."""
    # Run as a file from a folder without an "experiments" package (runs/real_look):
    # PYTHONPATH=<collector worktree>:<this worktree> python <this file> --out ...
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    args = parser.parse_args()

    printed = [t for t in TRAIN + HELD_OUT if is_reserved_circuit(t)]
    leaks = find_leaks({"train": TRAIN, "held-out": HELD_OUT})
    if printed or leaks:
        raise SystemExit(f"printed tracks {printed}, shared layouts {leaks}")
    for name, tracks, frames, seed in (
        ("train", TRAIN, 16_384, 0),
        ("held-out", HELD_OUT, 4_096, 100),
    ):
        config = CorpusConfig(
            split={name: tracks},
            teacher_checkpoint=args.teacher_checkpoint,
            frames_per_track=frames,
            seed=seed,
            appearance_strength=0.0,  # looks are painted at training time
        )
        collect_corpus(config, args.out / name)


if __name__ == "__main__":
    main()
