"""Verify S2 observation contracts, speed control, and camera noise."""

from __future__ import annotations

from dataclasses import replace
from math import floor, pi

# isort: split
from math import radians

# isort: split
from math import sqrt
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_sight_speed_features import Route

from deepracer_genesis.envs.mdp import map_command
from deepracer_genesis.envs.rewards import speed_band
from deepracer_genesis.physics.limits import MAX_SPEED
from experiments.campaign.cell import SteerOnly

# isort: split
from experiments.campaign.cell import make_policy_env

# isort: split
from experiments.campaign.cell import specs
from experiments.campaign.jobs import SEEDS

# isort: split
from experiments.campaign.jobs import Job
from experiments.campaign.stall import STALL_DURATION_S
from experiments.sight_speed_pilot import first_laps
from experiments.waypoint_policy_features import ARMS

# isort: split
from experiments.waypoint_policy_features import FEATURE_ARMS


def _env(rows: int = 1) -> SimpleNamespace:
    track = Route([(-1, 0), (0, 0), (6, 0), (6, 2), (-1, 2)], 1)
    track.center = track.center.float()
    track.tangent = track.tangent.float()
    track.cum_len = track.cum_len.float()
    track.total_len_env = track.total_len_env.float()
    track.variant_idx = torch.zeros(rows, dtype=torch.long)
    return SimpleNamespace(
        track=track,
        device=track.device,
        num_envs=rows,
        dir_sign=torch.ones(rows),
        sight_spawn_waypoint=track.spawn.expand(rows),
        yaw=torch.zeros(rows),
        base_pos=torch.zeros(rows, 2),
        episode_length_buf=torch.zeros(rows, dtype=torch.long),
        applied_actions=torch.zeros(rows, 2),
        _obs_noise_gen=torch.Generator().manual_seed(17),
    )


@pytest.mark.parametrize(
    "arm,width",
    (
        ("F-full", 38),
        ("F-cam", 37),
        ("F-cam-noisy", 37),
        ("F-wp", 34),
        ("F-cam-speed", 38),
    ),
)
@pytest.mark.parametrize("layout", ("A2", "A4", "A10"))
def test_layout_and_no_privileged_reads(arm: str, width: int, layout: str) -> None:
    env = _env()
    if arm == "F-full":
        env.v_forward = env.v_lateral = env.yaw_rate = torch.zeros(1)
        env.actions = env.applied_actions
    elif arm == "F-cam-speed":
        env.v_forward = torch.zeros(1)
    # Any forbidden read of a motion signal raises on these sparse envs.
    feature = FEATURE_ARMS[arm](env, {"arm": layout})
    feature.reset(torch.tensor([0]))
    obs = feature.compute()
    count, spacing = ARMS[layout]
    assert obs.shape == (1, feature.dim) == (1, width)
    torch.testing.assert_close(feature.preview, torch.arange(1, count + 1) * spacing)
    assert obs[0, width - 10 : width - 10 + count].eq(1).all()
    assert obs[0, width - 10 + count :].eq(0).all()
    assert obs[0, width - 20 + count : width - 10].eq(0).all()
    assert obs[0, width - 30 + count : width - 20].eq(0).all()


@pytest.mark.parametrize("arm,offset", [("F-cam", 3), ("F-cam-noisy", 3), ("F-wp", 0)])
def test_applied_action_history_and_reset(arm: str, offset: int) -> None:
    env = _env()
    feature = FEATURE_ARMS[arm](env, {"arm": "A4"})
    feature.reset(torch.tensor([0]))
    feature.compute()
    env.actions = torch.tensor([[0.9, 0.9]])
    for command in (torch.tensor([[0.2, 0.3]]), torch.tensor([[0.4, 0.5]])):
        env.applied_actions = command
        env.episode_length_buf += 1
        obs = feature.compute()
        torch.testing.assert_close(feature.compute(), obs, rtol=0, atol=0)
    torch.testing.assert_close(
        obs[0, offset : offset + 4], torch.tensor([0.4, 0.5, 0.2, 0.3])
    )
    feature.reset(torch.tensor([0]))
    env.episode_length_buf.zero_()
    assert feature.compute()[0, offset : offset + 4].eq(0).all()


def test_noise_matches_pilot_step_and_episode_targets() -> None:
    n = 16_384

    def observe(arm: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        env = _env(n)
        env.v_forward = torch.full((n,), 1.25)
        feature = FEATURE_ARMS[arm](env, {"arm": "A4"})
        zeros = torch.zeros(n)
        waypoints = torch.zeros(n, 4)

        def geometry() -> tuple:
            feature.previous_step.copy_(env.episode_length_buf)
            return zeros, zeros, torch.ones_like(zeros), waypoints, waypoints

        feature._geometry = geometry
        feature.reset(torch.arange(n))
        initial_bias = feature.bias.clone()
        start = feature.compute()
        env.episode_length_buf += 1
        next_obs = feature.compute()
        torch.testing.assert_close(feature.compute(), next_obs, atol=0, rtol=0)
        torch.testing.assert_close(feature.bias, initial_bias, atol=0, rtol=0)
        noisy_state = torch.cat(
            (
                start[:, -20:-16] * 3,
                start[:, :1] * 0.5,
                torch.atan2(start[:, 1:2], start[:, 2:3]),
            ),
            dim=1,
        )
        feature.reset(torch.tensor([0]))
        assert not torch.equal(feature.bias[0], initial_bias[0])
        torch.testing.assert_close(feature.bias[1:], initial_bias[1:])
        return noisy_state, initial_bias, next_obs

    observed, bias, _ = observe("F-cam-noisy")
    repeat, _, _ = observe("F-cam-noisy")
    torch.testing.assert_close(observed, repeat, atol=0, rtol=0)
    expected = torch.tensor(
        [0.325 / 3, 0.335 / 3, 0.401 / 3, 0.588 / 3, 0.325 / 3, radians(12.8)]
    ) * sqrt(pi / 2)
    torch.testing.assert_close((observed - bias).std(0), expected, atol=0, rtol=0.05)
    torch.testing.assert_close(bias.std(0), expected * 0.5, atol=0, rtol=0.05)
    _, speed_bias, speed_obs = observe("F-cam-speed")
    error = speed_obs[:, 3] * MAX_SPEED / 1.25 - 1
    assert float(speed_bias[:, -1].std()) == pytest.approx(0.075, rel=0.05)
    step_error = error - speed_bias[:, -1]
    assert float(step_error.std()) == pytest.approx(0.15, rel=0.05)
    assert abs(float(error.mean())) < 0.005


@pytest.mark.parametrize("cap", (1.0, 1.5))
def test_capped_speed_still_uses_adr_shaping(cap: float) -> None:
    job = Job("F-cam-speed", cap, "A4", 0, Path("unused"))
    train, evaluation = specs(job, "smoke")
    assert train.env.max_speed == evaluation.env.max_speed == cap
    assert train.env.episode_length_s == 30.0
    assert evaluation.env.episode_length_s == 2.0
    sim = make_policy_env(train, job)
    assert sim.num_actions == 2
    sim._throttle_mps.fill_(2.7)
    sim._throttle_deadband.fill_(0.28)
    actions = torch.tensor([[0, -1.0], [0, -0.7], [0, -0.4], [0, 1.0]])
    _, target = map_command(sim, actions)
    assert target[0, 0] == 0 and 0 < target[1, 0] < cap < target[-1, 0]
    assert sim._shape_speed(target, sim.dt).eq(0).all()
    for _ in range(int(7 / sim.dt)):
        shaped = sim._shape_speed(target, sim.dt)
        assert (shaped <= cap).all()
    torch.testing.assert_close(shaped, target.clamp_max(cap))
    rolling = sim._shape_speed(torch.zeros_like(target), sim.dt)
    assert 0 < rolling[-1, 0] < cap


@pytest.mark.parametrize("speed", (1.0, 1.5))
def test_speed_adapter_keeps_fixed_nominal_command_and_car_dynamics(
    speed: float,
) -> None:
    job = Job("F-cam-speed", speed, "A4", 4, Path("unused"), "steer-only")
    spec, evaluation = specs(job, "full")
    assert spec.seed == SEEDS[4]
    assert spec.action_dr == evaluation.action_dr
    assert spec.eval.keep_dr == ("*",)
    assert spec.action_dr.throttle_deadband_range == (0.28, 0.40)
    assert spec.action_dr.steer_curve_left_gain == (0.80, 1.20)
    assert spec.action_dr.steer_curve_right_gain == (0.80, 1.20)
    assert spec.action_dr.steer_curve_offset_deg == (-3.0, 6.0)
    assert spec.action_dr.throttle_mps_per_unit == (1.7, 2.7)
    assert spec.action_dr.throttle_accel_limit == (0.3, 0.5)
    assert spec.action_dr.throttle_decel_limit == (0.8, 1.4)
    assert spec.action_dr.throttle_start_delay_s == (0.5, 0.7)
    assert len(evaluation.env.tracks) == 12 and evaluation.env.num_envs == 192
    assert not set(evaluation.env.tracks) & set(spec.env.tracks)
    assert spec.env.episode_length_s == 30.0
    assert evaluation.env.episode_length_s is None

    sim = SimpleNamespace(
        num_envs=2,
        step=lambda actions: actions,
        cfg={"action": {"max_steering_deg": 30}},
        action_dr={"throttle_scale": spec.action_dr.throttle_scale},
        _throttle_deadband=torch.tensor([0.4, 0.4]),
        _throttle_mps=torch.tensor([2.2, 2.2]),
    )
    wrapped = SteerOnly(sim, speed)
    steering = torch.tensor([[-0.9], [0.9]])
    command = wrapped.step(steering)
    assert wrapped.num_actions == 1
    torch.testing.assert_close(command[:, :1], steering)
    assert command[0, 1] == command[1, 1]
    torch.testing.assert_close(wrapped.step(-steering)[:, 1], command[:, 1])
    _, target = map_command(sim, command)
    torch.testing.assert_close(target, torch.full((2, 1), speed))
    sim._throttle_mps = torch.tensor([1.7, 2.7])
    _, target = map_command(sim, command)
    torch.testing.assert_close(target[:, 0], speed * sim._throttle_mps / 2.2)
    with pytest.raises(ValueError, match="one steering"):
        wrapped.step(command)


def test_first_episodes_stop_at_their_own_track_limits(monkeypatch) -> None:
    job = Job("F-full", 1.5, "A4", 0, Path("unused"))
    _, evaluation = specs(job, "full")
    sim = SimpleNamespace(
        dt=0.7,
        device="cpu",
        num_envs=5,
        track=SimpleNamespace(
            total_len_env=torch.tensor([4.0, 8.0, 4.0, 4.0, 4.0]),
            variant_idx=torch.tensor([0, 1, 0, 0, 0]),
            names=["short", "long"],
        ),
        enable_step_snapshot=lambda: None,
        get_observations=lambda: None,
    )
    monkeypatch.setattr("experiments.campaign.cell.make_sim", lambda *a, **kw: sim)
    assert make_policy_env(evaluation, job, per_track_limit=True) is sim
    assert sim.episode_time_guard_s.tolist() == [14.0, 18.0, 14.0, 14.0, 14.0]
    assert sim.max_episode_length.tolist() == [20, 26, 20, 20, 20]
    step = 0

    def step_env(_actions):
        nonlocal step
        step += 1
        timeout = step == sim.max_episode_length
        offtrack = torch.tensor([False, False, step == 20, False, False])
        success = torch.tensor([False, False, False, step == 2, False])
        nonfinite = torch.tensor([False, False, False, False, step == 3])
        sim.step_info = {
            "time_out": timeout,
            "offtrack": offtrack,
            "flipped": torch.zeros_like(offtrack),
            "success": success,
            "nonfinite": nonfinite,
            "laps_done": torch.tensor(
                [
                    0.6 if step == 20 else 0.1,
                    0.8 if step == 26 else 0.1,
                    0.2 if step == 20 else 0.1,
                    1.01 if step == 2 else 0.1,
                    float("nan") if step == 3 else 0.15,
                ]
            ),
            "v_forward": torch.ones(5),
        }
        return None, None, timeout | offtrack | success | nonfinite, {}

    sim.step = step_env
    record = first_laps(sim, lambda _obs: None)
    assert record["terminal"] == [3, 3, 1, 0, 4]
    assert record["active_steps"] == [20, 26, 20, 2, 3]
    assert record["lap_fraction"] == pytest.approx([0.6, 0.8, 0.2, 1.0, 0.15])


@pytest.mark.parametrize("reward", ("plain", "curv"))
def test_parked_training_car_gets_crash_penalty_and_respawns(reward: str) -> None:
    job = Job("F-cam-speed", 1.0, "A4", 0, Path("unused"), "capped", "s2d", reward)
    train, evaluation = specs(job, "smoke")
    assert train.env.crash_penalty == evaluation.env.crash_penalty == -10.0
    if reward == "curv":
        assert train.env.reward is speed_band
        assert train.env.reward_params["speed_shape"] == "curv"
        assert train.env.reward_params["v_ceil"] == job.speed_mps
        assert train.env.reward_params["w_off"] == 0.0

    sim = make_policy_env(train, job)
    sim.enable_step_snapshot()
    actions = torch.tensor([[0.0, -1.0]]).expand(sim.num_envs, -1)
    for delay in (0.5, 0.7):
        sim._start_stop["throttle_start_delay_s"].fill_(delay)
        deadline = floor((delay + STALL_DURATION_S) / sim.dt) + 1
        for step in range(1, deadline + 1):
            _, rewards, done, extras = sim.step(actions)
            assert done.tolist() == [step == deadline] * sim.num_envs
            assert not extras["time_outs"].any()
        assert sim.step_info["stalled"].all()
        assert not sim.step_info["offtrack"].any()
        assert extras["log"]["Episode/rew_crash_penalty"] == -10.0
        if reward == "plain":
            progress_reward = sim.step_info["v_forward"].clamp_min(0.0) * sim.dt
            torch.testing.assert_close(rewards, progress_reward - 10.0)
        else:
            assert (rewards < -9.0).all()
        assert sim.episode_length_buf.eq(0).all()


def test_first_laps_distinguishes_parked_and_slow_cornering_cars(monkeypatch) -> None:
    job = Job("F-cam-speed", 1.0, "A4", 0, Path("unused"), "capped", "s2d")
    _, evaluation = specs(job, "smoke")
    evaluation = replace(evaluation, env=replace(evaluation.env, episode_length_s=3.5))
    sim = make_policy_env(evaluation, job)
    delays = [0.5, 0.7, 0.5, 0.5]
    sim._start_stop["throttle_start_delay_s"].copy_(torch.tensor(delays))
    post_physics = sim._post_physics
    moving_step = 14

    def drive_speed(env_ids=None):
        post_physics(env_ids)
        if env_ids is None:
            # The first two rows park. Row 2 keeps moving slowly around a bend.
            sim.v_forward[2] = 0.15
            # Row 3 briefly recovers, restarting its continuous low-speed timer.
            if sim.episode_length_buf[3] == moving_step:
                sim.v_forward[3] = 0.15

    monkeypatch.setattr(sim, "_post_physics", drive_speed)
    actions = torch.tensor([[0.0, -1.0]]).expand(sim.num_envs, -1)
    record = first_laps(sim, lambda _obs: actions)
    stalled = record["termination_codes"]["stalled"]
    timeout = record["termination_codes"]["timeout"]
    assert record["terminal"] == [stalled, stalled, timeout, stalled]
    assert record["active_steps"] == [
        floor((delays[0] + STALL_DURATION_S) / sim.dt) + 1,
        floor((delays[1] + STALL_DURATION_S) / sim.dt) + 1,
        int(sim.max_episode_length),
        moving_step + floor(STALL_DURATION_S / sim.dt) + 1,
    ]
