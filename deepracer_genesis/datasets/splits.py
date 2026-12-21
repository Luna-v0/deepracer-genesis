"""Deterministic ML-style train/test track split with circuit-level leak guards.

Depends only on (names, holdout, test_fraction, seed), not registration order.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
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

# Variant suffixes emitted by perception datasets (_vN), zoo noise clones
# (_nN, _nNcM), zoo styles (_wNNN, palette, field, barrier), and official
# route derivatives (_cw, _ccw, _mirrored, _building, _f1, _wide).
_VARIANT_SUFFIX = re.compile(
    r"(?:"
    r"_v\d+"
    r"|_n\d+(?:c\d+)?"
    r"|_b(?:white|grey|dark|red|[0-9a-f]{6})"
    r"|_f(?:grass|sand|concrete|[0-9a-f]{6})"
    r"|_(?:classic|asphalt_light|dusk|faded|p[0-9a-f]{6})"
    r"|_w\d{3,}"
    r"|_(?:cw|ccw|mirrored|building|f1|wide)"
    r")$"
)

# Geometry-verified aliases whose official names do not share the base stem:
# reInvent2019_wide* is the widened road copy of reinvent_base (Procrustes
# 0.029, rigid RMS 0.194 m); 2024_reinvent_champ* reuses the 2022_summit_speedway
# centerline (Procrustes 0.010, rigid RMS 0.034 m).
_CIRCUIT_ALIASES: dict[str, str] = {
    "reInvent2019_wide": "reinvent_base",
    "2024_reinvent_champ": "2022_summit_speedway",
}


def base_circuit(name: str) -> str:
    """Return the canonical base circuit for a track or variant name.

    Strips dataset, noise, width, look, direction, scenery and mirror tags,
    then resolves verified geometric aliases.

    Args:
        name: Registered track, variant or perception dataset track name.

    Returns:
        The canonical base circuit identifier.
    """
    current = name
    while True:
        if current in _CIRCUIT_ALIASES:
            current = _CIRCUIT_ALIASES[current]
            continue
        stripped = _VARIANT_SUFFIX.sub("", current)
        if stripped == current:
            break
        current = stripped
    return _CIRCUIT_ALIASES.get(current, current)


def is_reserved_circuit(
    name: str,
    reserved: Iterable[str] = PRINTED_TRACKS,
) -> bool:
    """Return whether ``name`` belongs to any reserved base circuit.

    Args:
        name: Track or variant name to check.
        reserved: Reserved track names (defaults to :data:`PRINTED_TRACKS`).

    Returns:
        True if ``base_circuit(name)`` matches any reserved track's base circuit.
    """
    reserved_bases = {base_circuit(r) for r in reserved}
    return base_circuit(name) in reserved_bases


@dataclass(frozen=True)
class TrackDataset:
    """Deterministic train/test split over track names with circuit-level guards.

    Attributes:
        names: Track names to split; defaults to :data:`ORIGINAL_TRACKS`.
        holdout: Tracks excluded from train/test (final-eval only).
        test_fraction: Share of the non-holdout circuit groups assigned to test.
        seed: Seed making the split order reproducible.
        train: Tracks selected for training.
        test: Tracks selected for testing.
    """

    names: Sequence[str] | None = None
    holdout: Sequence[str] = PRINTED_TRACKS
    test_fraction: float = 0.2
    seed: int = 0

    train: tuple[str, ...] = field(init=False)
    test: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        names = sorted(ORIGINAL_TRACKS if self.names is None else self.names)

        missing = set(self.holdout) - set(names)
        if missing:
            raise ValueError(f"holdout tracks not registered: {sorted(missing)}")
        pool = [n for n in names if n not in set(self.holdout)]

        bad_reserved = [n for n in pool if is_reserved_circuit(n)]
        if bad_reserved:
            raise ValueError(
                f"reserved circuits cannot enter train/test: {bad_reserved}"
            )
        holdout_circuits = {base_circuit(h) for h in self.holdout}
        bad_holdout = [n for n in pool if base_circuit(n) in holdout_circuits]
        if bad_holdout:
            raise ValueError(
                f"holdout circuit variants cannot enter train/test: {bad_holdout}"
            )

        # Group variants by base circuit so copies of one circuit never split
        # across train and test. Singletons hash by their own name so explicit
        # distinct-circuit callers (e.g. ORIGINAL_TRACKS) keep identical splits.
        groups: dict[str, list[str]] = defaultdict(list)
        for name in pool:
            groups[base_circuit(name)].append(name)

        def key(item: tuple[str, list[str]]) -> str:
            circuit, members = item
            label = members[0] if len(members) == 1 else circuit
            return hashlib.sha1(f"{self.seed}:{label}".encode()).hexdigest()

        ranked = sorted(groups.items(), key=key)
        n_test = max(1, round(len(ranked) * self.test_fraction)) if ranked else 0
        test_tracks = [n for _, members in ranked[:n_test] for n in members]
        train_tracks = [n for _, members in ranked[n_test:] for n in members]
        object.__setattr__(self, "test", tuple(sorted(test_tracks)))
        object.__setattr__(self, "train", tuple(sorted(train_tracks)))

    def __repr__(self) -> str:
        return (
            f"TrackDataset(train={len(self.train)}, test={len(self.test)}, "
            f"holdout={list(self.holdout)})"
        )
