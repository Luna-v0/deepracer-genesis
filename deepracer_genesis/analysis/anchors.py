"""Versioned normalization anchors: fixed floor/ceiling per track, on disk.

Anchors are the two pre-registered points every normalized score is measured
against — ``floor`` = the random-legal policy's score on that track,
``ceiling`` = a frozen reference policy's score. They are produced ONCE
(a random-legal sweep over every track plus the reference's existing eval
records), written to a small JSON file, versioned, and never move afterwards.

Why not derive min/max from the runs being plotted: a cohort-derived scale
makes every score a function of which arms happen to be present, so adding or
removing an arm retroactively moves all the other curves, the best arm is
pinned to 1.0 and the worst to 0.0 by construction, and interval estimates
over the cohort lose their meaning. Fixed, versioned anchors keep the scale
absolute and reproducible; the ``version`` string is the protocol identity —
two runs normalized under different anchor versions are NOT comparable, and
the dashboard says so.
"""

from __future__ import annotations

import datetime
import json
import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

#: JSON keys of an anchors file.
_FILE_KEYS = ("version", "created", "source", "floor", "ceiling")


def _clean_anchors(values: Mapping[str, Any], what: str) -> dict[str, float]:
    """Validate one anchor mapping: track -> finite float.

    Args:
        values: Candidate mapping (from a caller or a JSON file).
        what: ``"floor"``/``"ceiling"`` for error messages.

    Returns:
        A plain ``{track: float}`` dict.

    Raises:
        TypeError: If ``values`` is not a mapping.
        ValueError: If it is empty or holds a non-finite/non-numeric value.
    """
    if not isinstance(values, dict):
        raise TypeError(f"{what} anchors must be a track -> value mapping")
    out: dict[str, float] = {}
    for track, v in values.items():
        try:
            f = float(v)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{what} anchor for {track!r} is not numeric: "
                             f"{v!r}") from e
        if not math.isfinite(f):
            raise ValueError(f"{what} anchor for {track!r} is not finite: {v!r}")
        out[str(track)] = f
    if not out:
        raise ValueError(f"{what} anchors must cover at least one track")
    return out


@dataclass(frozen=True)
class Anchors:
    """A loaded, validated anchor set.

    Attributes:
        version: Protocol identity string; different versions are not
            comparable.
        created: UTC ISO timestamp written by :func:`write_anchors`.
        source: Free-text provenance (which sweep/reference produced them).
        floor: Track -> lower anchor (random-legal policy).
        ceiling: Track -> upper anchor (frozen reference policy).
        missing: Tracks expected by the caller but absent from the file;
            reported, never silently filled.
        extra: Tracks in the file the caller did not ask about.
    """

    version: str
    created: str
    source: str
    floor: dict[str, float]
    ceiling: dict[str, float]
    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()

    @property
    def tracks(self) -> tuple[str, ...]:
        """Sorted track names the file covers."""
        return tuple(sorted(self.floor))

    def arrays(self, tasks: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Floor/ceiling arrays aligned to ``tasks``; NaN for missing tracks.

        Args:
            tasks: Task order the caller aggregates in.

        Returns:
            ``(floor_arr, ceiling_arr)``, both ``(len(tasks),)``; a track the
            file does not cover becomes NaN in both, which
            :func:`.stats.normalized_scores` masks out.
        """
        lo = np.asarray([self.floor.get(t, np.nan) for t in tasks], dtype=float)
        hi = np.asarray([self.ceiling.get(t, np.nan) for t in tasks], dtype=float)
        return lo, hi


def write_anchors(path: str, floor: Mapping[str, Any],
                  ceiling: Mapping[str, Any], *, version: str,
                  source: str) -> str:
    """Persist a versioned anchor set as JSON.

    Args:
        path: Destination ``.json`` file (parent dirs created).
        floor: Track -> random-legal policy score.
        ceiling: Track -> frozen reference policy score; must cover exactly
            the same tracks as ``floor``.
        version: Mandatory protocol identity (e.g. ``"v1"``); empty strings
            are rejected.
        source: Provenance line (which sweep/runs produced the anchors).

    Returns:
        The ``path`` written.

    Raises:
        ValueError: If ``version`` is empty, an anchor value is non-finite,
            or the floor/ceiling track sets differ (the mismatched names are
            reported in the message).
    """
    if not str(version).strip():
        raise ValueError("anchors need a non-empty version (protocol identity)")
    lo = _clean_anchors(floor, "floor")
    hi = _clean_anchors(ceiling, "ceiling")
    if set(lo) != set(hi):
        raise ValueError(f"floor/ceiling track sets differ: floor-only "
                         f"{sorted(set(lo) - set(hi))}, ceiling-only "
                         f"{sorted(set(hi) - set(lo))}")
    payload = {"version": str(version),
               "created": datetime.datetime.now(datetime.timezone.utc)
               .isoformat(timespec="seconds"),
               "source": str(source),
               "floor": {k: lo[k] for k in sorted(lo)},
               "ceiling": {k: hi[k] for k in sorted(hi)}}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
        f.write("\n")
    return path


def load_anchors(path: str, tracks: Sequence[str] | None = None) -> Anchors:
    """Load and validate an anchors JSON file.

    Args:
        path: File written by :func:`write_anchors`.
        tracks: Optional track names the caller needs; the result then
            reports which of them the file lacks (``missing`` — those tracks
            get masked, never filled) and which file tracks are unneeded
            (``extra``).

    Returns:
        The validated :class:`Anchors`.

    Raises:
        TypeError: If the file's JSON root is not an object.
        ValueError: If a required key is absent, ``version`` is empty, an
            anchor value is non-finite, or the file's floor/ceiling track
            sets disagree (names reported, not silently filled).
        OSError: If the file is missing or unreadable.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise TypeError(f"{path}: anchors file must hold a JSON object")
    for key in _FILE_KEYS:
        if key not in data:
            raise ValueError(f"{path}: anchors file lacks required key {key!r}")
    version = str(data["version"]).strip()
    if not version:
        raise ValueError(f"{path}: anchors version must be a non-empty string")
    lo = _clean_anchors(data["floor"], "floor")
    hi = _clean_anchors(data["ceiling"], "ceiling")
    if set(lo) != set(hi):
        raise ValueError(f"{path}: floor/ceiling track sets differ: floor-only "
                         f"{sorted(set(lo) - set(hi))}, ceiling-only "
                         f"{sorted(set(hi) - set(lo))}")
    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    if tracks is not None:
        wanted = {str(t) for t in tracks}
        missing = tuple(t for t in tracks if str(t) not in lo)
        extra = tuple(sorted(set(lo) - wanted))
    return Anchors(version=version, created=str(data["created"]),
                   source=str(data["source"]), floor=lo, ceiling=hi,
                   missing=missing, extra=extra)
