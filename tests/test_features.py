"""Feature-set selection is a real parameter (Part C.2 / Finding 1).

These are pure width/layout checks that need no Genesis sim: they exercise the
`feature_dim`/`feature_layout`/`resolve_feature_set` surface the env sizes its
state buffer from (`base_env.py`), so a regression that silently ignores the
selected `FeatureSet` (the original Finding 1 bug) fails here.
"""

from deepracer_genesis.envs.features import (
    ClassicFeatures,
    PerceptionFeatures,
    feature_dim,
    resolve_feature_set,
)


def test_resolve_defaults_to_classic():
    assert resolve_feature_set(None) is ClassicFeatures
    assert resolve_feature_set(PerceptionFeatures) is PerceptionFeatures


def test_perception_changes_observation_width():
    """The whole point of Finding 1: selecting perception must change the
    state-vector width the env allocates, not be silently ignored."""
    classic = feature_dim(None, lookahead_k=10)
    perception = feature_dim(PerceptionFeatures, lookahead_k=10)
    assert classic != perception, (
        "PerceptionFeatures produced the same width as ClassicFeatures — the "
        "feature_set parameter is being ignored (Finding 1 regression)")


def test_explicit_classic_matches_default():
    assert feature_dim(ClassicFeatures, lookahead_k=10) == feature_dim(None, lookahead_k=10)


# --------------------------------------------- SelectFeatures (Part K.2)
def test_select_features_full_matches_classic_width():
    from deepracer_genesis.envs.features import SelectFeatures
    FULL = ("v_forward", "v_lateral", "yaw_rate", "lateral", "heading",
            "last_action", "lookahead_xy")
    assert (feature_dim(SelectFeatures, lookahead_k=10, params={"features": FULL})
            == feature_dim(ClassicFeatures, lookahead_k=10))


def test_select_features_subset_widths():
    from deepracer_genesis.envs.features import SelectFeatures
    MINIMAL = ("v_forward", "lateral", "heading")
    KINEMATIC = ("v_forward", "v_lateral", "yaw_rate", "lateral", "heading", "last_action")
    assert feature_dim(SelectFeatures, lookahead_k=10, params={"features": MINIMAL}) == 4
    assert feature_dim(SelectFeatures, lookahead_k=10, params={"features": KINEMATIC}) == 8
    # lookahead width scales with lookahead_k
    d5 = feature_dim(SelectFeatures, lookahead_k=5, params={"features": ("lookahead_xy",)})
    assert d5 == 10


def test_select_features_rejects_unknown_and_empty():
    import pytest

    from deepracer_genesis.envs.features import SelectFeatures
    with pytest.raises(ValueError, match="unknown feature block"):
        feature_dim(SelectFeatures, params={"features": ("v_forward", "bogus")})
    with pytest.raises(ValueError, match="non-empty"):
        feature_dim(SelectFeatures, params={"features": ()})


# --------------------------------------------- opt-in next-corner channels
def test_next_corner_adds_two_channels_only_when_asked():
    from deepracer_genesis.envs.features import NEXT_CORNER_CHANNELS, NEXT_CORNER_PARAM
    base = feature_dim(ClassicFeatures, lookahead_k=10)
    ext = feature_dim(ClassicFeatures, lookahead_k=10,
                      params={NEXT_CORNER_PARAM: True})
    assert ext == base + NEXT_CORNER_CHANNELS == 30
    # default off: every pre-existing recipe keeps its width
    assert feature_dim(None, lookahead_k=10, params={}) == base
    assert feature_dim(None, lookahead_k=10,
                       params={NEXT_CORNER_PARAM: False}) == base


def test_next_corner_layout_names_the_channels():
    from deepracer_genesis.envs.features import NEXT_CORNER_PARAM, feature_layout
    off = feature_layout(ClassicFeatures, lookahead_k=10)
    on = feature_layout(ClassicFeatures, lookahead_k=10,
                        params={NEXT_CORNER_PARAM: True})
    assert "next_corner" not in off
    assert "next_corner_dist/8" in on and "next_corner_curvature/k_max" in on
    assert on.startswith(off)          # same vector, two channels appended


# --------------------------------------------- opt-in corner-lookahead channels
def test_corner_lookahead_options_add_one_channel_each():
    from deepracer_genesis.envs.features import (
        CORNER_KAPPA_PARAM,
        CURV_3M_PARAM,
        NEXT_CORNER_PARAM,
    )
    base = feature_dim(ClassicFeatures, lookahead_k=10)
    assert feature_dim(ClassicFeatures, lookahead_k=10,
                       params={CURV_3M_PARAM: True}) == base + 1
    assert feature_dim(ClassicFeatures, lookahead_k=10,
                       params={CORNER_KAPPA_PARAM: True}) == base + 1
    assert feature_dim(ClassicFeatures, lookahead_k=10,
                       params={CURV_3M_PARAM: True,
                               CORNER_KAPPA_PARAM: True}) == base + 2
    assert feature_dim(ClassicFeatures, lookahead_k=10,
                       params={NEXT_CORNER_PARAM: True, CURV_3M_PARAM: True,
                               CORNER_KAPPA_PARAM: True}) == base + 4
    # default off: the classic vector is untouched
    assert feature_dim(None, lookahead_k=10, params={}) == base


def test_corner_lookahead_layout_names_the_channels():
    from deepracer_genesis.envs.features import (
        CORNER_KAPPA_PARAM,
        CURV_3M_PARAM,
        feature_layout,
    )
    off = feature_layout(ClassicFeatures, lookahead_k=10)
    curv = feature_layout(ClassicFeatures, lookahead_k=10,
                          params={CURV_3M_PARAM: True})
    corner = feature_layout(ClassicFeatures, lookahead_k=10,
                            params={CORNER_KAPPA_PARAM: True})
    assert "curvature@3.0m" not in off and "corner_kappa" not in off
    assert "curvature@3.0m/k_max" in curv
    assert "corner_kappa/k_max" in corner
    assert curv.startswith(off) and corner.startswith(off)


def test_perception_corner_kappa_table_matches_the_definition():
    import numpy as np

    from deepracer_genesis.envs.track import _perception_corner_kappa_table
    ds = 0.05
    kappa = np.zeros(400)
    kappa[50:63] = -1.0          # 0.65 m run, left-hand negative curvature
    kappa[120:141] = 0.5         # 1.05 m run
    table = _perception_corner_kappa_table(kappa, ds)
    first_mean = -13.0 / 19.0    # the smoothed run spans 46..64
    assert table[55] == first_mean                # inside its own corner
    assert table[50] == first_mean                # at the entry
    assert table[0] == first_mean                 # 2.5 m before entry
    assert table[100] == 0.5                      # 1.0 m before the second
    assert table[300] == first_mean               # 7.5 m before the first
    assert table[200] == 0.0                      # 12.5 m before the next
    # a raw run far below the 0.6 m floor never reaches the smoothed threshold
    short = np.zeros(400)
    short[10:13] = 1.0           # 0.15 m
    assert not _perception_corner_kappa_table(short, ds).any()
