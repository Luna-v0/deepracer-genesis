"""The ML track split: base-circuit resolution, leak-free pool, holdout, determinism."""

import hashlib
import os

import numpy as np
import pytest

from deepracer_genesis import ASSETS_DIR
from deepracer_genesis.datasets import (
    ORIGINAL_TRACKS,
    PRINTED_TRACKS,
    TrackDataset,
    base_circuit,
    is_reserved_circuit,
)
from deepracer_genesis.envs.track import TRACKS, load_route


def test_the_original_pool_is_registered_and_distinct():
    assert len(ORIGINAL_TRACKS) == 62
    assert len(set(ORIGINAL_TRACKS)) == len(ORIGINAL_TRACKS)
    assert set(ORIGINAL_TRACKS) <= set(TRACKS)


def test_base_circuit_is_pure_idempotent_over_all_registered_tracks():
    for name in sorted(TRACKS):
        root = base_circuit(name)
        assert root and isinstance(root, str)
        assert base_circuit(root) == root, f"not idempotent on {name!r} -> {root!r}"


@pytest.mark.parametrize(
    "variant, expected",
    [
        ("reinvent_base", "reinvent_base"),
        ("reinvent_base_v2", "reinvent_base"),
        ("reinvent_base_cw", "reinvent_base"),
        ("reinvent_base_ccw", "reinvent_base"),
        ("reinvent_base_n0", "reinvent_base"),
        ("reinvent_base_n7", "reinvent_base"),
        ("reinvent_base_n0c1", "reinvent_base"),
        ("reinvent_base_w090", "reinvent_base"),
        ("reinvent_base_w115", "reinvent_base"),
        ("reinvent_base_wide", "reinvent_base"),
        ("reinvent_base_mirrored", "reinvent_base"),
        ("reinvent_base_dusk", "reinvent_base"),
        ("reinvent_base_bwhite", "reinvent_base"),
        ("reinvent_base_w090_bwhite", "reinvent_base"),
        ("reinvent_base_w115_dusk_bdark", "reinvent_base"),
        ("reinvent_base_w115_faded_fconcrete", "reinvent_base"),
        ("reinvent_base_asphalt_light_fsand_bwhite", "reinvent_base"),
        ("reinvent_base_p123abc_f456def_b789012", "reinvent_base"),
        ("reInvent2019_wide", "reinvent_base"),
        ("reInvent2019_wide_ccw", "reinvent_base"),
        ("reInvent2019_wide_cw", "reinvent_base"),
        ("reInvent2019_wide_mirrored", "reinvent_base"),
        ("Oval_track_v2", "Oval_track"),
        ("Oval_track_n7", "Oval_track"),
        ("Oval_track_w090_dusk", "Oval_track"),
        ("di_track_v2", "di_track"),
        ("di_track_w115_bwhite", "di_track"),
        ("Monaco_building_n0", "Monaco"),
        ("Singapore_f1_n7", "Singapore"),
        ("Singapore_building", "Singapore"),
        ("Spain_track_f1", "Spain_track"),
        ("2024_reinvent_champ_cw", "2022_summit_speedway"),
        ("2024_reinvent_champ_ccw_n0", "2022_summit_speedway"),
        ("2022_april_open_ccw_n0", "2022_april_open"),
        ("2022_april_pro_cw", "2022_april_pro"),
        ("reInvent2019_track_cw_n7", "reInvent2019_track"),
        ("LGSWide_n0", "LGSWide"),
        ("Virtual_May19_Train_track", "Virtual_May19_Train_track"),
    ],
)
def test_base_circuit_strips_all_variant_kinds(variant, expected):
    assert base_circuit(variant) == expected
    assert is_reserved_circuit(variant) == (expected in PRINTED_TRACKS)


def test_no_non_reserved_registered_track_is_a_geometric_copy_of_a_reserved_track():
    """Verify by centerline geometry that every reserved copy is caught."""

    def resample(name: str, n: int = 128) -> np.ndarray:
        c = load_route(os.path.join(ASSETS_DIR, TRACKS[name][1]))[:, :2].astype(
            np.float64
        )
        seg = np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)
        if seg[-1] > 4.0 * float(np.median(seg[:-1])):
            seg = seg[:-1]
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            s = np.linspace(0.0, cum[-1], n)
            idx = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(c) - 2)
            frac = (s - cum[idx]) / np.maximum(seg[idx], 1e-12)
            return c[idx] * (1.0 - frac[:, None]) + c[idx + 1] * frac[:, None]
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        s = np.linspace(0.0, cum[-1], n, endpoint=False)
        idx = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(c) - 1)
        nxt = (idx + 1) % len(c)
        frac = (s - cum[idx]) / np.maximum(seg[idx], 1e-12)
        return c[idx] * (1.0 - frac[:, None]) + c[nxt] * frac[:, None]

    def rigid_and_proc(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        ac, bc = a - a.mean(0), b - b.mean(0)
        za = ac[:, 0] + 1j * ac[:, 1]
        zb = bc[:, 0] + 1j * bc[:, 1]
        fa = np.fft.fft(za)
        a2, b2 = float(np.sum(np.abs(za) ** 2)), float(np.sum(np.abs(zb) ** 2))
        best = max(
            float(np.max(np.abs(np.fft.ifft(fa * np.conj(np.fft.fft(z2))))))
            for z2 in (zb, zb[::-1], np.conj(zb), np.conj(zb[::-1]))
        )
        rigid = float(np.sqrt(max(0.0, a2 + b2 - 2.0 * best) / len(a)))
        proc = float(np.sqrt(max(0.0, 1.0 - (best**2) / (a2 * b2))))
        return rigid, proc

    reserved_pts = {r: resample(r) for r in PRINTED_TRACKS}
    leaks = []
    for name in sorted(TRACKS):
        if is_reserved_circuit(name):
            continue
        pts = resample(name)
        for res, rpts in reserved_pts.items():
            rigid, proc = rigid_and_proc(rpts, pts)
            if rigid < 0.25 and proc < 0.06:
                leaks.append((name, res, rigid, proc))
    assert leaks == [], f"uncaught geometric copies of reserved tracks: {leaks}"


def test_default_track_dataset_excludes_reserved_variants_and_groups_circuits():
    ds = TrackDataset()
    all_assigned = set(ds.train) | set(ds.test)
    assert all(not is_reserved_circuit(t) for t in all_assigned)
    assert set(ds.holdout) == set(PRINTED_TRACKS)
    assert all_assigned == set(ORIGINAL_TRACKS) - set(PRINTED_TRACKS)
    assert {base_circuit(t) for t in ds.train} & {
        base_circuit(t) for t in ds.test
    } == set()


def test_variants_of_one_circuit_stay_on_one_side_of_split():
    names = [
        "Monaco", "Monaco_building", "Monaco_building_n0",
        "Singapore", "Singapore_building", "Singapore_f1", "Singapore_f1_n7",
        "2022_april_open", "2022_april_open_cw", "2022_april_open_ccw_n0",
        "2022_summit_speedway", "2024_reinvent_champ_cw", "2024_reinvent_champ_ccw",
        "Austin", "Aragon", "Belille",
    ]
    for seed in range(5):
        ds = TrackDataset(names=names, holdout=(), test_fraction=0.3, seed=seed)
        assert set(ds.train) | set(ds.test) == set(names)
        assert {base_circuit(t) for t in ds.train} & {
            base_circuit(t) for t in ds.test
        } == set()


def test_all_non_reserved_registered_tracks_split_without_circuit_leak():
    non_reserved = [t for t in sorted(TRACKS) if not is_reserved_circuit(t)]
    ds = TrackDataset(names=non_reserved, holdout=(), test_fraction=0.2, seed=0)
    assert set(ds.train) | set(ds.test) == set(non_reserved)
    assert {base_circuit(t) for t in ds.train} & {
        base_circuit(t) for t in ds.test
    } == set()


@pytest.mark.parametrize(
    "bad_track",
    [
        "reinvent_base",
        "reinvent_base_dusk",
        "reinvent_base_w090_bwhite",
        "reinvent_base_n0",
        "reInvent2019_wide",
        "reInvent2019_wide_mirrored",
        "Oval_track",
        "Oval_track_n7",
        "di_track",
        "di_track_w115",
    ],
)
def test_explicit_reserved_circuit_or_variant_for_training_raises(bad_track):
    with pytest.raises(ValueError, match="reserved"):
        TrackDataset(names=["Monaco", "Austin", bad_track], holdout=())


def test_explicit_holdout_variant_in_pool_raises():
    with pytest.raises(ValueError, match="reserved"):
        TrackDataset(
            names=["reinvent_base", "reinvent_base_w090", "Monaco", "Austin"],
            holdout=("reinvent_base",),
        )
    with pytest.raises(ValueError, match="holdout"):
        TrackDataset(
            names=["Monaco", "Monaco_building", "Austin", "Aragon"],
            holdout=("Monaco",),
        )


def test_the_printed_tracks_are_held_out_of_train_and_test():
    ds = TrackDataset(names=ORIGINAL_TRACKS)
    assert set(ds.train) & set(PRINTED_TRACKS) == set()
    assert set(ds.test) & set(PRINTED_TRACKS) == set()
    assert set(ds.holdout) == set(PRINTED_TRACKS)
    assert "di_track" in ds.holdout  # oval geometry reserved for sim2real


def test_the_split_is_disjoint_and_complete_over_the_remaining_pool():
    ds = TrackDataset(names=ORIGINAL_TRACKS)
    assert set(ds.train) & set(ds.test) == set()
    expected = set(ORIGINAL_TRACKS) - set(PRINTED_TRACKS)
    assert set(ds.train) | set(ds.test) == expected
    assert len(ds.train) + len(ds.test) == 59


def test_explicit_original_tracks_split_matches_legacy_hash_order():
    pool = sorted(set(ORIGINAL_TRACKS) - set(PRINTED_TRACKS))
    ranked = sorted(
        pool, key=lambda n: hashlib.sha1(f"0:{n}".encode()).hexdigest()
    )
    ds = TrackDataset(names=ORIGINAL_TRACKS, seed=0)
    assert ds.test == tuple(sorted(ranked[:12]))
    assert ds.train == tuple(sorted(ranked[12:]))


def test_the_test_share_is_about_a_fifth():
    ds = TrackDataset(names=ORIGINAL_TRACKS, test_fraction=0.2)
    assert len(ds.test) == 12
    assert len(ds.train) == 47


def test_the_split_is_reproducible_and_seed_sensitive():
    a = TrackDataset(names=ORIGINAL_TRACKS, seed=0)
    b = TrackDataset(names=ORIGINAL_TRACKS, seed=0)
    c = TrackDataset(names=ORIGINAL_TRACKS, seed=1)
    assert a.test == b.test and a.train == b.train
    assert a.test != c.test


def test_a_holdout_track_absent_from_the_pool_is_refused():
    with pytest.raises(ValueError, match="holdout"):
        TrackDataset(names=["Monaco"], holdout=("Oval_track",))
