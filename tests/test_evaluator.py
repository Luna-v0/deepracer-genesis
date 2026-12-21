"""Unit tests for the torchrl-agnostic episodic aggregation (Phase 1)."""

import math

import torch

from deepracer_genesis.experiment.evaluator import aggregate_episodes

L = 10.0   # track length used throughout


def _streams(T, N):
    return dict(
        reward=torch.zeros(T, N),
        done=torch.zeros(T, N, dtype=torch.bool),
        progress_delta=torch.zeros(T, N),
        offtrack=torch.zeros(T, N, dtype=torch.bool),
    )


def test_no_completed_episode():
    m = aggregate_episodes(control_dt=0.02, track_length=L, **_streams(10, 4))
    assert m["episodes"] == m["unfinished"] == 4
    assert m["completion_rate"] == 0


def test_single_episode_accounting():
    s = _streams(10, 1)
    s["reward"][:, 0] = 1.0
    s["progress_delta"][:, 0] = 2.0            # 10 m over the 5-step episode = 1 lap
    s["done"][4, 0] = True
    m = aggregate_episodes(control_dt=0.02, track_length=L, **s)
    assert m["episodes"] == 1
    assert m["mean_return"] == 5.0             # steps 0..4 only
    assert m["mean_progress_m"] == 10.0
    assert m["completion_rate"] == 1.0
    assert math.isclose(m["lap_time_s"], 5 * 0.02, rel_tol=1e-6)
    assert m["offtrack_rate"] == 0.0


def test_laps_from_progress_not_line_crossings():
    # a car spawning just before the finish line gains almost no progress:
    # crossing the line must NOT count as a completed lap
    s = _streams(5, 1)
    s["progress_delta"][0, 0] = 0.3            # crossed the line, tiny progress
    s["done"][4, 0] = True
    m = aggregate_episodes(control_dt=0.02, track_length=L, **s)
    assert m["completion_rate"] == 0.0
    assert math.isnan(m["lap_time_s"])


def test_partial_trailing_episode_excluded():
    s = _streams(10, 1)
    s["reward"][:, 0] = 1.0
    s["done"][3, 0] = True                     # one finished episode (4 steps)
    m = aggregate_episodes(control_dt=0.02, track_length=L, **s)
    assert m["episodes"] == 1
    assert m["mean_return"] == 4.0             # trailing 6 steps not counted


def test_restart_does_not_change_first_result():
    s = _streams(8, 1)
    s["reward"][:, 0] = 1.0
    s["done"][2, 0] = True                     # 3 steps
    s["done"][6, 0] = True                     # 4 steps
    s["offtrack"][6, 0] = True
    m = aggregate_episodes(control_dt=0.02, track_length=L, **s)
    assert m["episodes"] == 1
    assert m["mean_return"] == 3
    assert m["offtrack_rate"] == 0


def test_cost_metrics():
    s = _streams(6, 2)
    s["done"][5, :] = True
    cost = torch.zeros(6, 2)
    cost[:, 0] = 1.0                           # ep cost 6 (> budget)
    cost[:, 1] = 0.5                           # ep cost 3 (< budget)
    m = aggregate_episodes(control_dt=0.02, track_length=L,
                           cost=cost, cost_budget=5.0, **s)
    assert m["mean_cost"] == 4.5
    assert m["cost_violation_rate"] == 0.5
    assert m["budget_satisfied"] is True       # mean 4.5 <= 5.0


def test_multi_lap_lap_time_and_per_env_track_length():
    s = _streams(10, 2)
    s["done"][9, :] = True
    s["progress_delta"][:, 0] = 2.0            # 20 m = 2 laps of L=10
    s["progress_delta"][:, 1] = 2.0            # 20 m = 1 lap of L=20
    m = aggregate_episodes(control_dt=1.0, track_length=torch.tensor([10.0, 20.0]), **s)
    assert m["completion_rate"] == 1.0
    # lap times: env0 10s/2laps = 5s; env1 10s/1lap = 10s -> mean 7.5
    assert math.isclose(m["lap_time_s"], 7.5, rel_tol=1e-6)


# ------------------------------------------- clean completion (proposal :1418)
# A CLEAN completion is lap_counts >= 1 AND no halt (off-track or flip) at the
# done step — the halt vector aggregate_episodes already records for `halts`.
# completion_rate stays halt-agnostic for backward compat, so a post-lap halt
# lowers only the clean rate, and clean <= completion always.

def test_clean_lap_counts_in_both_rates():
    s = _streams(10, 2)
    s["progress_delta"][:, :] = 2.0            # 5 steps x 2 m = exactly 1 lap
    s["done"][4, :] = True                     # both end on their own, no halt
    m = aggregate_episodes(control_dt=0.02, track_length=L, **s)
    assert m["halts"] == 0
    assert m["completion_rate"] == 1.0
    assert m["clean_completion_rate"] == 1.0   # clean laps count in both


def test_post_lap_halt_lowers_clean_not_regular():
    s = _streams(10, 2)
    s["progress_delta"][:, :] = 2.0            # 7 steps x 2 m = 14 m > 1 lap
    s["done"][6, :] = True
    s["offtrack"][6, 1] = True                 # env 1: lap done, THEN halts
    m = aggregate_episodes(control_dt=0.02, track_length=L, **s)
    assert m["completion_rate"] == 1.0         # halt-agnostic: unchanged
    assert m["clean_completion_rate"] == 0.5   # only the halt-free lap is clean
    assert m["clean_completion_rate"] <= m["completion_rate"]


def test_flip_after_lap_lowers_clean_too():
    # a flip end is a halt under the scorer's (offtrack | flipped) rule
    s = _streams(10, 1)
    s["progress_delta"][:, 0] = 2.0            # 5 steps x 2 m = 1 lap
    s["done"][4, 0] = True
    flip = torch.zeros(10, 1, dtype=torch.bool)
    flip[4, 0] = True
    m = aggregate_episodes(control_dt=0.02, track_length=L, **s, flipped=flip)
    assert m["completion_rate"] == 1.0
    assert m["clean_completion_rate"] == 0.0


def test_clean_completion_mixed_episodes():
    # 4 finished episodes: clean lap / lap then halt / short lap then halt /
    # short lap no halt -> completion 2/4, clean 1/4
    s = _streams(12, 4)
    s["progress_delta"][:, 0] = 2.5            # 4 steps x 2.5 m = 1 lap, clean
    s["done"][3, 0] = True
    s["progress_delta"][:, 1] = 2.5            # 1 lap but the end is a halt
    s["done"][3, 1] = True
    s["offtrack"][3, 1] = True
    s["progress_delta"][:, 2] = 0.9            # 3.6 m short lap, halt
    s["done"][3, 2] = True
    s["offtrack"][3, 2] = True
    s["progress_delta"][:, 3] = 0.9            # 3.6 m short lap, no halt
    s["done"][3, 3] = True
    m = aggregate_episodes(control_dt=0.02, track_length=L, **s)
    assert m["episodes"] == 4
    assert m["halts"] == 2
    assert m["completion_rate"] == 0.5
    assert m["clean_completion_rate"] == 0.25


def test_clean_leq_completion_on_random_streams():
    # the rate is a subset mean by construction: sweep seeded random streams
    # and assert the inequality plus its stored-record position (trails the
    # pre-existing keys, additive only)
    for trial in range(25):
        torch.manual_seed(trial)
        T, N = 30, 5
        done = torch.rand(T, N) < 0.1
        if not bool(done.any()):
            done[T - 1, 0] = True
        s = _streams(T, N)
        s.update(done=done, progress_delta=torch.rand(T, N) * 3.0,
                 offtrack=torch.rand(T, N) < 0.3)
        m = aggregate_episodes(control_dt=0.02, track_length=L, **s)
        assert "clean_completion_rate" in m
        assert m["clean_completion_rate"] <= m["completion_rate"] + 1e-9
        assert list(m)[-4:] == [
            "clean_completion_rate", "unfinished", "timeout_rate", "laps_completed"
        ]


def test_five_crashes_and_one_clean_lap():
    s = _streams(5, 2)
    s["done"][:, 0] = True
    s["offtrack"][:, 0] = True
    s["done"][-1, 1] = True
    s["progress_delta"][:, 1] = 4
    s["progress_delta"][1:, 0] = 100
    s["reward"][:] = 1
    cost = torch.zeros(5, 2)
    cost[:, 0] = 2
    m = aggregate_episodes(
        **s, control_dt=1, track_length=[10, 20], cost=cost, cost_budget=1
    )
    assert m["episodes"] == 2
    assert m["mean_return"] == m["mean_episode_s"] == 3
    assert m["mean_progress_m"] == 10
    assert m["mean_speed_mps"] == 2
    assert m["mean_laps"] == m["laps_completed"] == 0.5
    assert m["lap_time_s"] == 5
    assert m["completion_rate"] == m["clean_completion_rate"] == 0.5
    assert m["halts"] == 1
    assert m["offtrack_rate"] == m["halt_rate"] == 0.5
    assert m["mean_cost"] == 1
    assert m["cost_violation_rate"] == 0.5
    assert m["budget_satisfied"] is True


def test_first_terminals_only_with_lap_target():
    from deepracer_genesis.analysis import telemetry

    s = _streams(4, 2)
    s["done"][1:, :] = True
    s["progress_delta"][:] = 10
    s["flipped"] = s["done"].clone()
    s["flipped"][1, 1] = False
    s["timeout"] = s["done"] & ~s["flipped"]
    s["term_reason"] = torch.where(
        s["flipped"], telemetry.TERM_FLIPPED, telemetry.TERM_TIMEOUT
    )
    m = aggregate_episodes(**s, control_dt=1, track_length=[10, 20], laps_target=2)
    assert m["episodes"] == 2
    assert m["completion_rate"] == 1
    assert m["clean_completion_rate"] == 0
    assert m["term_flipped"] == m["flips"] == m["term_timeout"] == 1
    assert m["flip_rate"] == m["timeout_rate"] == 0.5


def test_unfinished_first_attempt_remains_in_denominator():
    s = _streams(4, 2)
    s["done"][1, 0] = True
    s["progress_delta"][:, 0] = 5
    s["reward"][:, 1] = -1
    m = aggregate_episodes(**s, control_dt=1, track_length=L)
    assert m["episodes"] == 2
    assert m["unfinished"] == 1
    assert m["mean_return"] == -2
    assert m["mean_episode_s"] == 3
    assert m["mean_speed_mps"] == 2.5
    assert m["completion_rate"] == m["clean_completion_rate"] == 0.5
    assert m["halt_rate"] == m["timeout_rate"] == 0
