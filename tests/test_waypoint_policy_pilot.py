"""Check waypoint visibility, tight-bend scoring, and the pilot decision."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_sight_speed_features import Route

from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg
from deepracer_genesis.measurements import real_steer_curve
from experiments.analyze_waypoint_policy_pilot import Scores

# isort: split
from experiments.analyze_waypoint_policy_pilot import decide
from experiments.waypoint_policy_bends import BendScorer

# isort: split
from experiments.waypoint_policy_bends import signed_bend_ids
from experiments.waypoint_policy_features import ARMS

# isort: split
from experiments.waypoint_policy_features import WaypointFeatures
from experiments.waypoint_policy_pilot import SEEDS

# isort: split
from experiments.waypoint_policy_pilot import TRANSITIONS

# isort: split
from experiments.waypoint_policy_pilot import specs


def observe(
    points: list[tuple[float, float]], direction: int, arm: str, x: float
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    track = Route(points, direction)
    zero = torch.zeros(1, dtype=torch.float64)
    env = SimpleNamespace(
        track=track,
        num_envs=1,
        device=track.device,
        base_pos=torch.tensor([[0.0, 0.2]], dtype=torch.float64),
        sight_spawn_waypoint=track.spawn,
        dir_sign=torch.tensor([float(direction)], dtype=torch.float64),
        v_forward=torch.ones_like(zero),
        v_lateral=zero,
        yaw_rate=zero,
        yaw=zero,
        actions=torch.tensor([[0.2, 0.8]], dtype=torch.float64),
        episode_length_buf=torch.zeros(1, dtype=torch.long),
    )
    feature = WaypointFeatures(env, {"arm": arm})
    feature.station = feature.station.double()
    feature.preview = feature.preview.double()
    queries = []
    sample = track.lookahead_points_m

    def record_samples(
        station: torch.Tensor, distances: torch.Tensor, sign: torch.Tensor
    ) -> torch.Tensor:
        queries.append(distances.clone())
        return sample(station, distances, sign)

    track.lookahead_points_m = record_samples
    feature.reset(torch.tensor([0]))
    feature.compute()
    env.base_pos[0, 0] = x
    env.episode_length_buf += 1
    observation = feature.compute()
    torch.testing.assert_close(feature.compute(), observation, atol=0, rtol=0)
    return observation, queries


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("direction", (1, -1))
@pytest.mark.parametrize("x", (0.25, -0.25))
def test_hidden_road_and_mask(arm: str, direction: int, x: float) -> None:
    count, spacing = ARMS[arm]
    cutoff = x + count * spacing
    visible = [(-2.0, 0.0), (-1.0, 0.0), (0.0, 0.0), (cutoff, 0.0)]
    hidden = [(cutoff, 0.75), (x, 0.22), (-2.0, 0.75)]
    obs, queries = observe(visible + hidden, direction, arm, x)
    mirror, _ = observe(visible + [(px, -py) for px, py in hidden], direction, arm, x)
    torch.testing.assert_close(obs, mirror, atol=2e-7, rtol=0)

    # At the exact boundary only arclength and projection roundoff may differ.
    # Offset the edit 1 cm farther to also demand bitwise equality away from it.
    outside = visible[:3] + [(cutoff + 0.01, 0.0)]
    far_hidden = [(cutoff + 0.01, 0.75), (x, 0.22), (-2.0, 0.75)]
    far, _ = observe(outside + far_hidden, direction, arm, x)
    far_mirror, _ = observe(
        outside + [(px, -py) for px, py in far_hidden], direction, arm, x
    )
    torch.testing.assert_close(far, far_mirror, atol=0, rtol=0)

    detour = [(cutoff, 2.0), (-3.0, 2.0), (-3.0, 1.0), (-2.0, 1.0)]
    length_edit, _ = observe(visible + detour, direction, arm, x)
    torch.testing.assert_close(obs, length_edit, atol=2e-7, rtol=0)
    visible_edit = visible[:3] + [(cutoff, 0.25)] + hidden
    changed, _ = observe(visible_edit, direction, arm, x)
    assert not torch.allclose(obs, changed)

    assert obs.shape == (1, 38)
    torch.testing.assert_close(
        queries[-1][2:], torch.arange(1, count + 1, dtype=torch.float64) * spacing
    )
    assert obs[0, 8 + count : 18].eq(0).all()
    assert obs[0, 18 + count : 28].eq(0).all()
    assert obs[0, 28 : 28 + count].eq(1).all()
    assert obs[0, 28 + count :].eq(0).all()


def _circle(radius: float) -> np.ndarray:
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    return radius * np.stack((np.cos(angles), np.sin(angles)), axis=1)


def test_circular_tight_bend_and_turn_sign() -> None:
    assert np.all(signed_bend_ids(_circle(1.4)) == 1)
    assert np.all(signed_bend_ids(_circle(1.4)[::-1]) == -1)
    assert np.all(signed_bend_ids(_circle(1.6)) == 0)


def test_first_episode_passages_and_terminal_speed() -> None:
    track = SimpleNamespace(
        tracks=[SimpleNamespace(center=torch.from_numpy(_circle(1.4)))],
        variant_idx=torch.tensor([0, 0]),
        total_len_env=torch.tensor([8.8, 8.8]),
        device="cpu",
    )
    scorer = BendScorer(track, max_step_m=0.21)
    # A left run spans the lap seam and is interrupted by a straight section.
    scorer.ids = torch.tensor([[1, 0, -2, 1]])
    scorer.cells.fill_(4)
    scorer.cell_width = scorer.length / scorer.cells
    info = {
        "dir_sign": torch.tensor([1, -1]),
        "offtrack": torch.tensor([False, False]),
        "nonfinite": torch.tensor([False, False]),
        "v_forward": torch.tensor([1.5, 1.0]),
    }
    active = torch.tensor([True, True])

    def stationary_step(station: torch.Tensor) -> None:
        info["progress_m"] = station
        scorer.observe(station, active, info)

    stationary_step(torch.tensor([8.7, 0.1]))
    info["offtrack"][1] = True
    stationary_step(torch.tensor([0.1, 8.7]))
    active[1] = False
    info["v_forward"][1] = 123
    stationary_step(torch.tensor([3.0, 3.0]))
    stationary_step(torch.tensor([0.1, 0.1]))
    assert scorer.record() == {
        "sides": ["left", "right"],
        "passages": [[2, 0], [0, 1]],
        "exits": [[0, 0], [0, 1]],
        "step_equivalents": [[3, 0], [0, 2]],
        "forward_speed_sum": [[4.5, 0.0], [0.0, 2.0]],
    }


def test_bend_crossed_entirely_between_control_samples() -> None:
    track = SimpleNamespace(
        tracks=[SimpleNamespace(center=torch.from_numpy(_circle(1.4)))],
        variant_idx=torch.tensor([0, 0]),
        total_len_env=torch.tensor([0.5, 0.5]),
        device="cpu",
    )
    scorer = BendScorer(track, max_step_m=0.21)
    scorer.ids = torch.tensor([[0, 1, 0, 0, 0, 0, 0, 0, 0, 0]])
    scorer.cells.fill_(10)
    scorer.cell_width = scorer.length / scorer.cells
    scorer.observe(
        torch.tensor([0.02, 0.12], dtype=torch.float64),
        torch.tensor([True, True]),
        {
            "progress_m": torch.tensor([0.12, 0.02], dtype=torch.float64),
            "dir_sign": torch.tensor([1, -1]),
            "offtrack": torch.tensor([False, False]),
            "nonfinite": torch.tensor([False, False]),
            "v_forward": torch.tensor([2.0, 2.0]),
        },
    )
    record = scorer.record()
    assert record["passages"] == [[1, 0], [0, 1]]
    assert record["step_equivalents"][0] == pytest.approx([0.5, 0])
    assert record["step_equivalents"][1] == pytest.approx([0, 0.5])
    assert record["forward_speed_sum"][0] == pytest.approx([1, 0])
    assert record["forward_speed_sum"][1] == pytest.approx([0, 1])


def _scores() -> dict[str, list[Scores]]:
    score = Scores(90, 100, 1.7, (5, 5), (100, 100), (1.5, 1.5))
    return {arm: [score] * len(SEEDS) for arm in ARMS}


def test_decision_accepts_exact_rate_and_speed_margins() -> None:
    cells = _scores()
    cells["A2"] = [
        replace(s, clean=85, speed=1.55, exits=(10, 10), bend_speed=(1.35, 1.35))
        for s in cells["A2"]
    ]
    assert decide(cells).startswith("Pilot choice is A2")


def test_shorter_reach_wins_when_count_and_reach_disagree() -> None:
    cells = _scores()
    for arm in ("A2", "A4"):
        cells[arm] = [replace(score, clean=80) for score in cells[arm]]
    assert decide(cells).startswith("Pilot choice is A8")


@pytest.mark.parametrize(
    "change",
    [{"clean": 84}, {"speed": 1.54}, {"exits": (11, 5)}, {"bend_speed": (1.34, 1.5)}],
)
def test_decision_requires_agreement_across_seeds(change: dict) -> None:
    cells = _scores()
    cells["A2"][0] = replace(cells["A2"][0], **change)
    assert decide(cells).startswith("3 seeds cannot tell")


def test_decision_rejects_sparse_exposure_and_failed_floor() -> None:
    cells = _scores()
    cells["A8"][2] = replace(cells["A8"][2], passages=(29, 100))
    assert "fewer than 30 passages" in decide(cells)
    cells = _scores()
    for rows in cells.values():
        rows[1] = replace(rows[1], clean=4)
    assert "fewer than 5% clean laps" in decide(cells)


def test_full_protocol_specs() -> None:
    for arm in ARMS:
        for seed_index, seed in enumerate(SEEDS):
            train, evaluation = specs(arm, seed_index, smoke=False)
            assert train.seed == evaluation.seed == seed
            assert train.total_env_steps == TRANSITIONS
            assert train.env.num_envs == 256
            assert evaluation.env.num_envs == 192
            assert not set(train.env.tracks) & set(evaluation.env.tracks)
            assert train.env.episode_length_s == 30
            assert evaluation.env.episode_length_s == 90
            assert evaluation.env.laps_target == 1
            for spec in (train, evaluation):
                assert spec.env.max_speed == 2
                assert spec.action_dr.steer_curve == real_steer_curve()
                assert Builder(spec).sim_cfg()["action_dr"]["steer_curve"] is not None
            cfg = spec_to_train_cfg(train)
            assert cfg["num_steps_per_env"] == 24
            assert (
                cfg["actor"]["hidden_dims"]
                == cfg["critic"]["hidden_dims"]
                == [256, 256]
            )
