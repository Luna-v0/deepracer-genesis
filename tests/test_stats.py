"""Known-answer tests for the local rliable-style statistics module.

Hand-computed values for the IQM, performance profile, two-anchor
normalization (incl. degenerate-task masking), the two-level stratified
bootstrap CI and the paired probability of improvement.
"""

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
    lo, hi, point = stats.stratified_bootstrap_ci(full, n_boot=2000, seed=0)
    assert lo <= point <= hi
    assert point == pytest.approx(stats.iqm(np.concatenate(list(full.values()))))
    subset = {"t1": full["t1"], "t3": full["t3"]}   # drop the middle task
    lo2, hi2, _ = stats.stratified_bootstrap_ci(subset, n_boot=2000, seed=0)
    assert (hi2 - lo2) > (hi - lo)
    # determinism: same seed -> same interval
    assert stats.stratified_bootstrap_ci(full, n_boot=200, seed=7) == \
        stats.stratified_bootstrap_ci(full, n_boot=200, seed=7)


def test_bootstrap_ci_rejects_empty_input():
    """Empty or all-NaN task mappings raise instead of bootstrapping."""
    with pytest.raises(ValueError):
        stats.stratified_bootstrap_ci({})
    with pytest.raises(ValueError):
        stats.stratified_bootstrap_ci({"t": [np.nan]})


def test_prob_improvement_dominance_and_ties():
    """Dominating arm scores 1.0, identical arms score 0.5."""
    a = {"t1": [1.0, 1.0], "t2": [0.9, 1.0]}
    b = {"t1": [0.0, 0.1], "t2": [0.0, 0.2]}
    out = stats.prob_improvement(a, b, n_boot=200, seed=0)
    assert out["prob"] == 1.0
    assert out["ci"][0] == pytest.approx(1.0)
    assert out["n_tasks"] == 2
    same = {"t1": [0.4, 0.6], "t2": [0.5]}
    tie = stats.prob_improvement(same, same, n_boot=200, seed=0)
    assert tie["prob"] == pytest.approx(0.5)
    # bootstrap run-resamples differ between the two arms, so the tie CI
    # legitimately has width — it must just contain the 0.5 point estimate
    assert tie["ci"][0] <= 0.5 <= tie["ci"][1]


def test_prob_improvement_midway_and_paired_by_task():
    """A mixed arm lands strictly between 0.5 and 1, pairing per task."""
    a = {"t1": [1.0], "t2": [0.0]}
    b = {"t1": [0.0], "t2": [1.0]}
    out = stats.prob_improvement(a, b, n_boot=200, seed=0)
    assert out["prob"] == pytest.approx(0.5)        # wins one task, loses one
    c = {"t1": [1.0, 0.5], "shared": [0.7]}
    d = {"t1": [0.4, 0.6], "shared": [0.9], "only_d": [0.1]}
    out2 = stats.prob_improvement(c, d, n_boot=200, seed=0)
    assert out2["n_tasks"] == 2                     # only_d not paired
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
    floor = {t: 0.0 for t in ("t1", "t2", "t3")}
    ceiling = {t: 1.0 for t in ("t1", "t2", "t3")}
    table = stats.aggregate_table(runs, floor=floor, ceiling=ceiling,
                                  n_boot=500, seed=0)
    assert set(table) == {"dr", "nodr"}
    assert table["dr"]["iqm"] > table["nodr"]["iqm"]
    for row in table.values():
        assert set(row) >= {"iqm", "mean", "median", "ci", "n_tasks",
                            "n_runs", "n_excluded_tasks"}
        lo, hi = row["ci"]
        assert lo <= row["iqm"] <= hi
        assert row["n_runs"] == 6
    # degenerate task excluded from every method and attributed
    ceiling["t3"] = 0.01
    table2 = stats.aggregate_table(runs, floor=floor, ceiling=ceiling,
                                   n_boot=200, seed=0)
    assert table2["dr"]["n_excluded_tasks"] == 1
    assert table2["dr"]["n_tasks"] == 2
    with pytest.raises(ValueError):
        stats.aggregate_table(runs, floor=floor)
