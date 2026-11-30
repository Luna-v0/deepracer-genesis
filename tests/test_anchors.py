"""Tests for versioned normalization anchors: write, load, validate, stability.

Covers the JSON round-trip, the mandatory version, floor/ceiling track-set
validation, missing/extra track reporting (never silently filled) and the
reproducibility guarantees: same anchors file -> byte-identical normalized
scores, and adding a run never moves an existing score.
"""

import json

import numpy as np
import pytest

from deepracer_genesis.analysis import stats
from deepracer_genesis.analysis.anchors import load_anchors, write_anchors

FLOOR = {"t1": 0.1, "t2": 0.2}
CEILING = {"t1": 0.9, "t2": 0.6}


def _write(tmp_path, name="anchors.json", **kw):
    kwargs = {"version": "v1", "source": "random-legal sweep 2026-11",
              **kw}
    return write_anchors(str(tmp_path / name), FLOOR, CEILING, **kwargs)


def test_write_load_roundtrip(tmp_path):
    """The JSON file carries version/created/source/floor/ceiling."""
    path = _write(tmp_path)
    data = json.loads((tmp_path / "anchors.json").read_text())
    assert set(data) == {"version", "created", "source", "floor", "ceiling"}
    assert data["version"] == "v1"
    assert data["floor"] == FLOOR and data["ceiling"] == CEILING
    a = load_anchors(path)
    assert a.version == "v1"
    assert a.source == "random-legal sweep 2026-11"
    assert a.tracks == ("t1", "t2")
    lo, hi = a.arrays(["t2", "t1"])
    assert lo == pytest.approx([0.2, 0.1]) and hi == pytest.approx([0.6, 0.9])


def test_version_is_mandatory(tmp_path):
    """An empty/missing version is rejected: it is the protocol identity."""
    with pytest.raises(ValueError, match="version"):
        write_anchors(str(tmp_path / "a.json"), FLOOR, CEILING, version="",
                      source="x")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"version": "", "created": "t", "source": "s",
                               "floor": FLOOR, "ceiling": CEILING}))
    with pytest.raises(ValueError, match="version"):
        load_anchors(str(bad))
    nokey = tmp_path / "nk.json"
    nokey.write_text(json.dumps({"created": "t", "source": "s",
                                 "floor": FLOOR, "ceiling": CEILING}))
    with pytest.raises(ValueError, match="version"):
        load_anchors(str(nokey))


def test_mismatched_track_sets_and_values_rejected(tmp_path):
    """floor/ceiling mismatches report names; non-finite values raise."""
    with pytest.raises(ValueError, match="t2"):
        write_anchors(str(tmp_path / "a.json"), FLOOR, {"t1": 1.0},
                      version="v1", source="s")
    with pytest.raises(ValueError, match="not finite"):
        write_anchors(str(tmp_path / "b.json"), {**FLOOR, "t1": float("nan")},
                      CEILING, version="v1", source="s")
    broken = tmp_path / "c.json"
    broken.write_text(json.dumps({"version": "v1", "created": "t",
                                  "source": "s", "floor": {"t1": 0.0},
                                  "ceiling": {"t1": 1.0, "t9": 2.0}}))
    with pytest.raises(ValueError, match="ceiling-only"):
        load_anchors(str(broken))


def test_missing_and_extra_tracks_reported_not_filled(tmp_path):
    """load_anchors(tracks=...) reports gaps; missing tracks mask exactly."""
    path = _write(tmp_path)
    a = load_anchors(path, tracks=["t1", "t2", "t3"])
    assert a.missing == ("t3",)
    assert a.extra == ()
    b = load_anchors(path, tracks=["t1"])
    assert b.missing == () and b.extra == ("t2",)
    # normalizing with the NaN anchor of the missing track masks exactly it
    raw = {"t1": [0.5], "t2": [0.4], "t3": [0.3]}
    lo, hi = a.arrays(["t1", "t2", "t3"])
    out = stats.normalized_scores(raw, dict(zip(
        ["t1", "t2", "t3"], lo)), dict(zip(["t1", "t2", "t3"], hi)))
    assert out.mask.tolist() == [True, True, False]
    assert out.n_excluded == 1 and out.excluded == ("t3",)
    assert out.scores["t1"] == pytest.approx([0.5])


def test_same_file_gives_byte_identical_scores_twice(tmp_path):
    """Two calls under one anchors file produce byte-identical scores."""
    path = _write(tmp_path)
    raw = {"t1": [0.3, 0.7], "t2": [0.25, 0.55]}
    outs = []
    for _ in range(2):
        a = load_anchors(path)
        lo, hi = a.arrays(["t1", "t2"])
        r = stats.normalized_scores(raw, dict(zip(["t1", "t2"], lo)),
                                    dict(zip(["t1", "t2"], hi)))
        outs.append(np.concatenate([r.scores["t1"], r.scores["t2"]]).tobytes())
    assert outs[0] == outs[1]


def test_new_run_never_moves_existing_scores(tmp_path):
    """Fixed anchors: the cohort can grow without retroactive rescaling."""
    path = _write(tmp_path)
    a = load_anchors(path)
    raw = {"t1": [0.3, 0.7], "t2": [0.25]}
    r1 = stats.normalized_scores(raw, a.floor, a.ceiling)
    grown = {"t1": [0.3, 0.7, 0.95], "t2": [0.25, 0.1]}
    r2 = stats.normalized_scores(grown, a.floor, a.ceiling)
    for t, vals in raw.items():
        n = len(vals)
        assert r2.scores[t][:n].tobytes() == r1.scores[t].tobytes()
    # a cohort min/max, in contrast, WOULD move the old scores — which is
    # exactly why it is banned; the fixed anchors keep them absolute
