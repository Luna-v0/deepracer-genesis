"""Known answers for fixed-anchor scores and training-seed intervals."""

import numpy as np
import pytest

from deepracer_genesis.analysis import stats


def test_iqm_hand_computed():
    """IQM = mean of the values inside the [25%, 75%] percentile band."""
    # 1..20: q25 = 5.75, q75 = 15.25 -> keeps 6..15 -> mean = 10.5
    assert stats.iqm(np.arange(1, 21)) == pytest.approx(10.5)
    # 1..4: q25 = 1.75, q75 = 3.25 -> keeps {2, 3} -> 2.5
    assert stats.iqm([1, 2, 3, 4]) == pytest.approx(2.5)
    # constant vector: band collapses onto the value itself
    assert stats.iqm([0.7] * 9) == pytest.approx(0.7)
    # no finite value -> NaN
    assert np.isnan(stats.iqm([np.nan, np.inf]))


def test_mean_median_iqm_dict():
    """The three point summaries come back in one dict."""
    out = stats.mean_median_iqm([1, 2, 3, 4])
    assert out["mean"] == pytest.approx(2.5)
    assert out["median"] == pytest.approx(2.5)
    assert out["iqm"] == pytest.approx(2.5)
    assert set(out) == {"mean", "median", "iqm"}


def test_normalized_scores_two_anchors_and_masking():
    """(raw - floor)/(ceiling - floor) per task; degenerate span -> masked."""
    raw = {"t1": [1.0, 2.0], "t2": [0.0, 1.0], "t3": [3.0]}
    floor = {"t1": 0.0, "t2": 0.0, "t3": 0.0}
    ceiling = {"t1": 4.0, "t2": 0.02, "t3": 4.0}   # t2 span 0.02 < delta
    out = stats.normalized_scores(raw, floor, ceiling, delta=0.05)
    assert out.scores["t1"] == pytest.approx([0.25, 0.5])
    assert out.scores["t3"] == pytest.approx([0.75])
    assert np.all(np.isnan(out.scores["t2"]))       # masked -> NaN
    assert out.mask.tolist() == [True, False, True]
    assert out.n_excluded == 1
    assert out.excluded == ("t2",)


def test_normalized_scores_missing_anchor_masks_exactly_that_task():
    """A track without an anchor pair is masked and counted, never filled."""
    raw = {"a": [1.0], "b": [1.0], "c": [1.0]}
    floor = {"a": 0.0, "c": 0.0}                    # b has no anchors
    ceiling = {"a": 2.0, "b": 2.0}                  # ... on either side
    out = stats.normalized_scores(raw, floor, ceiling)
    assert out.scores["a"] == pytest.approx([0.5])
    assert np.isnan(out.scores["b"]).all()
    assert out.scores.get("c") is not None and np.isnan(out.scores["c"]).all()
    assert out.n_excluded == 2
    assert set(out.excluded) == {"b", "c"}


def test_normalized_scores_callable_anchors_and_array_input():
    """Callable anchors receive task names; 2-D array input returns an array."""
    raw = np.array([[1.0, 2.0], [0.5, 1.5]])
    out = stats.normalized_scores(raw, floor=lambda i: 0.0,
                                  ceiling=lambda i: 4.0)
    assert isinstance(out.scores, np.ndarray)
    assert out.scores.ravel() == pytest.approx([0.25, 0.5, 0.125, 0.375])
    by_name = stats.normalized_scores({"t1": [2.0]}, floor=lambda t: 0.0,
                                      ceiling=lambda t: {"t1": 8.0}[t])
    assert by_name.scores["t1"] == pytest.approx([0.25])


def test_normalized_scores_fixed_anchors_are_stable_under_new_runs():
    """Adding a run never moves an existing run's normalized score."""
    raw = {"t1": [1.0, 3.0]}
    floor, ceiling = {"t1": 0.0}, {"t1": 4.0}
    first = stats.normalized_scores(raw, floor, ceiling).scores["t1"]
    raw2 = {"t1": [1.0, 3.0, 2.0, 0.0]}            # cohort grew
    second = stats.normalized_scores(raw2, floor, ceiling).scores["t1"]
    assert second[:2].tobytes() == first.tobytes()  # byte-identical prefix


def test_performance_profile_known_fractions():
    """At tau the profile is exactly the fraction of runs at or above it."""
    prof = stats.performance_profile({"m": [1.0, 2.0, 3.0, 4.0]},
                                     [0.0, 2.5, 4.0, 5.0])
    assert prof["m"] == pytest.approx([1.0, 0.5, 0.25, 0.0])
    # dict-of-tasks input pools across tasks
    prof2 = stats.performance_profile({"m": {"t1": [1.0], "t2": [3.0]}}, [2.0])
    assert prof2["m"] == pytest.approx([0.5])


def test_bootstrap_ci_brackets_stat_and_widens_with_fewer_tasks():
    """The CI contains the point estimate and grows when a task is dropped."""
    full = {"t1": [0.19, 0.20, 0.21], "t2": [0.49, 0.50, 0.51],
            "t3": [0.79, 0.80, 0.81]}
    lo, hi, point = stats.stratified_bootstrap_ci(
        full, n_boot=2000, seed=0, resampling="tracks_and_runs"
    )
    assert lo <= point <= hi
    assert point == pytest.approx(stats.iqm(np.concatenate(list(full.values()))))
    subset = {"t1": full["t1"], "t3": full["t3"]}   # drop the middle task
    lo2, hi2, _ = stats.stratified_bootstrap_ci(
        subset, n_boot=2000, seed=0, resampling="tracks_and_runs"
    )
    assert (hi2 - lo2) > (hi - lo)
    # determinism: same seed -> same interval
    assert stats.stratified_bootstrap_ci(
        full, n_boot=200, seed=7, resampling="tracks_and_runs"
    ) == stats.stratified_bootstrap_ci(
        full, n_boot=200, seed=7, resampling="tracks_and_runs"
    )


def test_bootstrap_ci_keeps_tracks_fixed():
    """The thesis protocol keeps track values fixed while resampling seeds."""
    runs = {
        "low_track": dict.fromkeys(range(4), 0.1),
        "high_track": dict.fromkeys(range(4), 0.9),
    }

    lo, hi, point = stats.stratified_bootstrap_ci(runs, n_boot=500, seed=0)
    assert (lo, hi) == (point, point)

    generalised = stats.stratified_bootstrap_ci(
        runs, n_boot=500, seed=0, resampling="tracks_and_runs"
    )
    assert generalised[1] > generalised[0]


def test_bootstrap_ci_rejects_empty_input():
    """Empty or all-NaN task mappings raise instead of bootstrapping."""
    with pytest.raises(ValueError):
        stats.stratified_bootstrap_ci({})
    with pytest.raises(ValueError):
        stats.stratified_bootstrap_ci({"t": [np.nan]})


def test_prob_improvement_dominance_and_ties():
    """Dominating arm scores 1.0, identical arms score 0.5."""
    a = {"t1": {7: 1.0, 8: 1.0}, "t2": {8: 0.9, 7: 1.0}}
    b = {"t1": {8: 0.0, 7: 0.1}, "t2": {7: 0.0, 8: 0.2}}
    out = stats.prob_improvement(a, b, n_boot=200, seed=0)
    assert out["prob"] == 1.0
    assert out["ci"][0] == pytest.approx(1.0)
    assert out["n_tasks"] == 2
    same = {"t1": {7: 0.4, 8: 0.6}, "t2": {8: 0.5, 7: 0.1}}
    tie = stats.prob_improvement(same, same, n_boot=200, seed=0)
    assert tie["prob"] == pytest.approx(0.5)
    assert tie["ci"] == (0.5, 0.5)


def test_prob_improvement_midway_and_paired_by_task():
    """A mixed arm lands strictly between 0.5 and 1, pairing per task."""
    a = {"t1": {10: 1.0}, "t2": {10: 0.0}}
    b = {"t1": {10: 0.0}, "t2": {10: 1.0}}
    out = stats.prob_improvement(a, b, n_boot=200, seed=0)
    assert out["prob"] == pytest.approx(0.5)  # wins one task, loses one
    c = {"t1": [1.0, 0.5], "shared": [0.7]}
    d = {"t1": [0.4, 0.6], "shared": [0.9], "only_d": [0.1]}
    out2 = stats.prob_improvement(
        c, d, n_boot=200, seed=0, resampling="tracks_and_runs"
    )
    assert out2["n_tasks"] == 2  # only_d not paired
    assert 0.0 < out2["prob"] < 1.0
    assert out2["ci"][0] <= out2["prob"] <= out2["ci"][1]
    with pytest.raises(ValueError):
        stats.prob_improvement({"x": [1.0]}, {"y": [1.0]})


def test_aggregate_table_orders_methods_and_brackets_iqm():
    """Per-method IQM/mean/median/CI in one table, better arm on top."""
    runs = {
        "dr": {"t1": [0.8, 0.82], "t2": [0.6, 0.62], "t3": [0.4, 0.42]},
        "nodr": {"t1": [0.3, 0.32], "t2": [0.2, 0.22], "t3": [0.1, 0.12]},
    }
    runs = {
        m: {t: dict(enumerate(v)) for t, v in per.items()} for m, per in runs.items()
    }
    floor = {t: 0.0 for t in ("t1", "t2", "t3")}
    ceiling = {t: 1.0 for t in ("t1", "t2", "t3")}
    table = stats.aggregate_table(
        runs, floor=floor, ceiling=ceiling, n_boot=500, seed=0
    )
    assert set(table) == {"dr", "nodr"}
    assert table["dr"]["iqm"] > table["nodr"]["iqm"]
    for row in table.values():
        assert set(row) >= {
            "iqm",
            "mean",
            "median",
            "ci",
            "n_tasks",
            "n_runs",
            "n_excluded_tasks",
        }
        lo, hi = row["ci"]
        assert lo <= row["iqm"] <= hi
        assert row["n_runs"] == 6
    # degenerate task excluded from every method and attributed
    ceiling["t3"] = 0.01
    table2 = stats.aggregate_table(
        runs, floor=floor, ceiling=ceiling, n_boot=200, seed=0
    )
    assert table2["dr"]["n_excluded_tasks"] == 1
    assert table2["dr"]["n_tasks"] == 2
    with pytest.raises(ValueError):
        stats.aggregate_table(runs, floor=floor)


def test_same_draw_on_all_tracks_even_if_mapping_order_differs():
    """Complementary track scores must sum to one in every replicate."""
    scores = {"a": {7: 0, 42: 1}, "b": {42: 0, 7: 1}}
    assert stats.stratified_bootstrap_ci(scores, np.mean, n_boot=100) == (0.5,) * 3
    lo, hi, point = stats.stratified_bootstrap_ci(
        scores, np.mean, n_boot=500, resampling="runs_within_tracks"
    )
    assert lo < point < hi
    # Anonymous arrays still work in the two explicitly selected protocols.
    arrays = {k: list(v.values()) for k, v in scores.items()}
    for mode in ("runs_within_tracks", "tracks_and_runs"):
        assert stats.stratified_bootstrap_ci(
            arrays, n_boot=30, resampling=mode
        ) == stats.stratified_bootstrap_ci(scores, n_boot=30, resampling=mode)


@pytest.mark.parametrize(
    ("scores", "reason"),
    [
        ({"x": [1, 2], "y": [3, 4]}, "seed: score"),
        ({"x": {7: 0, 9: 1}, "y": {7: 1}}, "mismatched training seeds"),
        ({"x": {7: 0}, "y": {9: 1}}, "mismatched training seeds"),
        ({"x": {7: 0, 9: np.nan}}, "finite score"),
        ({"x": {7: np.inf}}, "finite score"),
        ({"x": {None: 1}}, "integer training seed"),
        ({"x": {}}, "non-empty"),
        ({"x": {7: 1}, (0, "y"): {7: 0}}, "round number"),
    ],
)
def test_seed_alignment_is_required(scores, reason):
    with pytest.raises(ValueError, match=reason):
        stats.stratified_bootstrap_ci(scores)
    with pytest.raises(ValueError, match=reason):
        stats.aggregate_table({"arm": scores})


def test_campaign_draws_independent_seeds_per_round_and_pools_before_iqm():
    """Replay the 5×5 design by hand, reusing seed IDs between rounds."""
    cells = np.arange(5 * 11 * 5, dtype=float).reshape(5, 11, 5) ** 2
    scores = {
        (r, f"track_{11 * r + j}"): dict(enumerate(row))
        for r, fold in enumerate(cells)
        for j, row in enumerate(fold)
    }
    rng = np.random.default_rng(13)
    reps = []
    for _ in range(200):
        parts = [fold[:, rng.integers(5, size=5)] for fold in cells]
        reps.append(stats.iqm(np.concatenate(parts)))
    expected = (*np.quantile(reps, [0.025, 0.975]), stats.iqm(cells))
    assert stats.stratified_bootstrap_ci(scores, n_boot=200, seed=13) == expected
    table = stats.aggregate_table({"arm": scores}, n_boot=200, seed=13)
    assert table["arm"]["ci"] == expected[:2]


def test_anchors_preserve_seed_ids_and_drop_only_masked_tracks():
    scores = {"a": {42: 2, 7: 0}, "b": {7: 4, 42: 0}, "invalid": {7: 1, 42: 1}}
    floor = dict.fromkeys(scores, 0)
    ceiling = {"a": 2, "b": 4, "invalid": 0}
    norm = stats.normalized_scores(scores, floor, ceiling)
    assert norm.scores["a"] == {42: 1, 7: 0}
    assert norm.scores["b"] == {7: 1, 42: 0}
    row = stats.aggregate_table({"arm": scores}, floor, ceiling, n_boot=100)["arm"]
    assert row["ci"] == (0.5, 0.5)
    assert row["n_excluded_tasks"] == 1
    masked = stats.aggregate_table({"arm": scores}, floor, floor)["arm"]
    assert np.isnan(masked["ci"]).all()


def test_probability_pairs_tracks_and_seeds_but_retains_all_pairs_point():
    a = {"x": {1: 1, 2: 3}, "y": {2: 1, 1: 3}}
    b = {"y": {1: 2, 2: 2}, "x": {2: 2, 1: 2}}
    assert stats.prob_improvement(a, b, n_boot=100)["ci"] == (0.5, 0.5)
    # Both matched pairs win. Three of the four cross-pairs win.
    c = {"x": {2: 2, 1: 0}}
    assert stats.prob_improvement({"x": a["x"]}, c, n_boot=100)["prob"] == 0.75
    with pytest.raises(ValueError, match="identical tracks"):
        stats.prob_improvement(a, c)
    with pytest.raises(ValueError, match="mismatched training seeds"):
        stats.prob_improvement({"x": {1: 0, 3: 0}}, c)
    historical = stats.prob_improvement(
        a, a, n_boot=200, resampling="runs_within_tracks"
    )
    assert historical["ci"][0] < 0.5 < historical["ci"][1]
