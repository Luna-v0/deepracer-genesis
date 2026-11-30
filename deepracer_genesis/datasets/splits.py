"""Deterministic ML-style train/test track split with a by-name holdout.

Depends only on (names, holdout, test_fraction, seed), not registration order.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field

#: tracks with a physical counterpart — final-eval only, never in train/test.
#: di_track is the printed dissertation oval (~Oval_track geometry), so it is
#: held out alongside Oval_track to keep the oval shape out of sim training.
PRINTED_TRACKS = ("reinvent_base", "Oval_track", "di_track")

#: Curated leak-free pool: one representative per distinct ORIGINAL geometry
#: (tight shape-distance threshold 0.015). Procedural rz/rs perturbations and
#: the synthetic donut_track / lab_twin_stadium are excluded. PRINTED_TRACKS
#: (reinvent_base, Oval_track, di_track) are held out of the split for sim2real.
ORIGINAL_TRACKS = (
    "2022_april_open", "2022_april_pro", "2022_august_open", "2022_august_pro",
    "2022_july_open", "2022_july_pro", "2022_june_open", "2022_june_pro",
    "2022_march_open", "2022_march_pro", "2022_may_open", "2022_may_pro",
    "2022_october_open", "2022_october_pro", "2022_reinvent_champ",
    "2022_september_open", "2022_september_pro", "2022_summit_speedway_mini",
    "2024_reinvent_champ_cw", "AWS_track", "Albert", "AmericasGeneratedInclStart",
    "Aragon", "Austin", "Belille", "Bowtie_track", "Canada_Training",
    "China_track", "FS_June2020", "H_track", "July_2020", "LGSWide",
    "Mexico_track", "Monaco", "New_York_Track", "Oval_track", "Singapore",
    "Spain_track", "Tokyo_Training_track", "Vegas_track",
    "Virtual_May19_Train_track", "arctic_open", "arctic_pro", "caecer_gp",
    "caecer_loop", "di_track", "dubai_open", "dubai_pro", "hamption_open",
    "hamption_pro", "jyllandsringen_open", "jyllandsringen_pro", "morgan_open",
    "morgan_pro", "penbay_open", "penbay_pro", "reInvent2019_track",
    "red_star_open", "red_star_pro", "reinvent_base", "thunder_hill_open",
    "thunder_hill_pro",
)


@dataclass(frozen=True)
class TrackDataset:
    """Deterministic train/test split over track names with a by-name holdout.

    Attributes:
        names: track names to split; defaults to every registered track.
        holdout: tracks excluded from train/test (final-eval only).
        test_fraction: share of the non-holdout pool assigned to test.
        seed: seed making the split order reproducible.
        train: tracks selected for training.
        test: tracks selected for testing.
    """

    names: Sequence[str] | None = None       # default: every registered track
    holdout: Sequence[str] = PRINTED_TRACKS
    test_fraction: float = 0.2
    seed: int = 0

    train: tuple[str, ...] = field(init=False)
    test: tuple[str, ...] = field(init=False)

    def __post_init__(self):
        if self.names is None:
            from ..envs.track import TRACKS
            names = sorted(TRACKS)
        else:
            names = sorted(self.names)

        missing = set(self.holdout) - set(names)
        if missing:
            raise ValueError(f"holdout tracks not registered: {sorted(missing)}")
        pool = [n for n in names if n not in set(self.holdout)]

        # deterministic order: hash each name with the seed, sort by digest
        # (stable under adding/removing OTHER tracks, unlike a shuffled index)
        def key(name: str) -> str:
            return hashlib.sha1(f"{self.seed}:{name}".encode()).hexdigest()

        ranked = sorted(pool, key=key)
        n_test = max(1, round(len(ranked) * self.test_fraction)) if ranked else 0
        object.__setattr__(self, "test", tuple(sorted(ranked[:n_test])))
        object.__setattr__(self, "train", tuple(sorted(ranked[n_test:])))

    def __repr__(self) -> str:
        return (f"TrackDataset(train={len(self.train)}, test={len(self.test)}, "
                f"holdout={list(self.holdout)})")
