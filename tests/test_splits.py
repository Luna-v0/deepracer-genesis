"""The ML track split: leak-free pool, printed-track holdout, determinism."""

import pytest

from deepracer_genesis.datasets import ORIGINAL_TRACKS, PRINTED_TRACKS, TrackDataset
from deepracer_genesis.envs.track import TRACKS


def test_the_original_pool_is_registered_and_distinct():
    assert len(ORIGINAL_TRACKS) == 62
    assert len(set(ORIGINAL_TRACKS)) == len(ORIGINAL_TRACKS)
    assert set(ORIGINAL_TRACKS) <= set(TRACKS)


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