"""Exercise the pilot observation against counterfactual centerlines."""

from types import SimpleNamespace

import pytest
import torch

from deepracer_genesis.envs.track import MultiTrack
from experiments.sight_speed_features import SIGHTS_M

# isort: split
from experiments.sight_speed_features import SightFeatures
from experiments.sight_speed_pilot import reward


class Route:
    lookahead_points_m = MultiTrack.lookahead_points_m

    def __init__(self, points: list[tuple[float, float]], direction: int) -> None:
        start = points.index((0.0, 0.0))
        if direction < 0:
            points = points[::-1]
            start = len(points) - 1 - start
        center = torch.tensor(points, dtype=torch.float64)
        delta = torch.roll(center, -1, dims=0) - center
        segment_lengths = delta.norm(dim=1)
        self.device = torch.device("cpu")
        self.center = center.unsqueeze(0)
        self.tangent = (delta / segment_lengths[:, None]).unsqueeze(0)
        self.cum_len = (segment_lengths.cumsum(0) - segment_lengths).unsqueeze(0)
        self.total_len_env = segment_lengths.sum().unsqueeze(0)
        self.n_wps_env = torch.tensor([len(points)])
        self.variant_idx = torch.zeros(1, dtype=torch.long)
        self._ev = self.variant_idx
        self.spawn = torch.tensor([start])


def observe(
    points: list[tuple[float, float]], direction: int, sight: float, x: float
) -> tuple[torch.Tensor, torch.Tensor]:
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
    feature = SightFeatures(env, {"sight_m": sight})
    feature.station = feature.station.double()
    feature.reset(torch.tensor([0]))
    feature.compute()
    env.base_pos[0, 0] = x
    env.episode_length_buf += 1
    observation = feature.compute()
    torch.testing.assert_close(feature.compute(), observation, atol=0.0, rtol=0.0)
    return observation, env.base_pos


@pytest.mark.parametrize("sight", SIGHTS_M)
@pytest.mark.parametrize("direction", (1, -1))
@pytest.mark.parametrize("x", (0.25, -0.25))
def test_hidden_road_edit_keeps_policy_observation(
    sight: float, direction: int, x: float
) -> None:
    cutoff = x + sight
    visible = [(-2.0, 0.0), (-1.0, 0.0), (0.0, 0.0), (cutoff, 0.0)]
    hidden = [(cutoff, 0.75), (x, 0.22), (-2.0, 0.75)]
    original = visible + hidden
    edited = visible + [(px, -py) for px, py in hidden]
    first, pos = observe(original, direction, sight, x)
    second, _ = observe(edited, direction, sight, x)
    torch.testing.assert_close(first, second, atol=0.0, rtol=0.0)

    def nearest(points: list[tuple[float, float]]) -> torch.Tensor:
        return (torch.tensor(points) - pos).norm(dim=1).argmin()

    assert nearest(original) != nearest(edited)
    # Change the loop length and vertex count too. Absolute arclength wrapping
    # can round differently even when the local Cartesian samples agree.
    detour = visible + [(cutoff, 2.0), (-3.0, 2.0), (-3.0, 1.0), (-2.0, 1.0)]
    length_edited, _ = observe(detour, direction, sight, x)
    torch.testing.assert_close(first, length_edited, atol=2e-7, rtol=0.0)
    visible_edit = visible[:3] + [(cutoff, 0.25)] + hidden
    changed, _ = observe(visible_edit, direction, sight, x)
    assert not torch.allclose(first, changed)


@pytest.mark.parametrize("cap", (1.0, 2.0, 3.0, 4.0))
def test_identical_reward_for_identical_actual_speed(cap: float) -> None:
    velocity = torch.tensor([-1.0, 0.0, 0.8, 2.3, 4.2])
    env = SimpleNamespace(
        v_forward=velocity, dt=0.07, cfg={"action": {"max_speed": cap}}
    )
    torch.testing.assert_close(reward(env), torch.tensor([0, 0, 0.056, 0.161, 0.294]))
