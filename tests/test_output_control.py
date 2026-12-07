"""Opt-in output-space PID controller (control.pid) between policy and actuators.

Covers the pure loop math, the spec/builder plumbing (off by default, hash
stable), the live-sim seam (policy command vs applied command, reset), and the
telemetry block that records the divergence.
"""

import os
import tempfile

import pytest
import torch

from deepracer_genesis.analysis.telemetry import (
    COLUMNS,
    CONTROL_COLUMNS,
    TelemetryRecorder,
    load_telemetry,
)
from deepracer_genesis.control.output_pid import (
    OutputController,
    action_from_throttle,
    throttle_fraction,
)
from deepracer_genesis.experiment import (
    PPO,
    DomainRandomizationActions,
    FeatureEnvironment,
    OutputControl,
    SpecError,
    VectorPolicy,
)
from deepracer_genesis.experiment.builder import Builder

CAPS = {"max_steering_deg": 30.0, "min_speed": 0.1, "max_speed": 4.0}
DR = {"throttle_scale": 0.45, "throttle_deadband": 0.35}


def _ctl(steer=None, speed=None, caps=CAPS, action_dr=DR, n=3):
    cfg = {}
    if steer is not None:
        cfg["steer"] = steer
    if speed is not None:
        cfg["speed"] = speed
    return OutputController(cfg, action_cfg=caps, action_dr=action_dr,
                            num_envs=n, dt=0.02, device=torch.device("cpu"))


def _state(n=3, lateral=0.0, v_lat=0.0, v=0.0):
    return {"lateral": torch.full((n,), float(lateral)),
            "v_lateral": torch.full((n,), float(v_lat)),
            "v_forward": torch.full((n,), float(v))}


# ------------------------------------------------------------------ pure math

def test_throttle_fraction_is_the_inverse_of_the_speed_map():
    speed = torch.tensor([CAPS["min_speed"], 2.05, CAPS["max_speed"]])
    frac = throttle_fraction(speed, CAPS)
    assert torch.allclose(frac, torch.tensor([0.0, 0.5, 1.0]), atol=1e-6)


def test_action_from_throttle_round_trips_through_the_stock_curve():
    frac = torch.tensor([0.0, 0.1, 0.35, 0.45])
    a = action_from_throttle(frac, 0.45)
    x = (a + 1.0) * 0.5
    back = (0.45 * (-1.2 * x ** 2 + 2.2 * x)).clamp(0.0, 1.0)
    assert torch.allclose(back, frac, atol=1e-5)


def test_action_from_throttle_legacy_map_is_linear():
    frac = torch.tensor([0.0, 0.5, 1.0])
    assert torch.allclose(action_from_throttle(frac, None),
                          torch.tensor([-1.0, 0.0, 1.0]))


def test_steer_loop_corrects_toward_the_centre_line():
    cmd = torch.tensor([[0.0, 0.0]] * 3)
    left = _ctl(steer={})(cmd, _state(lateral=0.2))    # car left of centre
    right = _ctl(steer={})(cmd, _state(lateral=-0.2))  # car right of centre
    assert left[0, 0] < 0.0 < right[0, 0]
    assert left[0, 0] == pytest.approx(-right[0, 0], abs=1e-6)


def test_steer_loop_adds_to_the_policy_steering_as_feedforward():
    c = _ctl(steer={"kp": 0.0, "ki": 0.0, "kd": 0.0, "ff_gain": 0.5})
    cmd = torch.tensor([[0.4, 0.0]] * 3)
    out = c(cmd, _state())
    assert out[0, 0] == pytest.approx(0.2, abs=1e-6)


def test_steer_integral_is_clamped():
    c = _ctl(steer={"i_clamp": 0.05, "ff_gain": 0.0}, n=1)
    cmd = torch.zeros(1, 2)
    for _ in range(500):
        c(cmd, _state(n=1, lateral=0.4))
    assert abs(float(c.i_steer[0])) <= 0.05 + 1e-6


def test_steer_integral_freezes_at_the_action_cap():
    """Anti-windup: the accumulator stops growing once the output saturates."""
    c = _ctl(steer={"kp": 20.0, "ki": 4.0, "i_clamp": 10.0, "ff_gain": 0.0},
             n=1)
    cmd = torch.zeros(1, 2)
    for _ in range(50):
        c(cmd, _state(n=1, lateral=0.4))
    held = float(c.i_steer[0])
    for _ in range(50):
        c(cmd, _state(n=1, lateral=0.4))
    assert c.sat_steer[0].item()
    assert abs(float(c.i_steer[0]) - held) < 1e-6


def test_speed_loop_rate_limits_the_command():
    c = _ctl(speed={"rate_mps2": 1.0})
    cmd = torch.tensor([[0.0, 1.0]] * 3)        # ask for full speed from rest
    c(cmd, _state(v=0.0))                       # first step: no limit
    u = float(c.u_speed[0])
    c(cmd, _state(v=u))
    assert float(c.u_speed[0]) - u <= 1.0 * 0.02 + 1e-6


def test_speed_loop_lifts_a_crawl_onto_the_friction_threshold():
    # a proportional-only loop asking for 1.0 m/s: below the 1.365 m/s the
    # deadband throttle reaches, above half of it, so the actuator would stall
    c = _ctl(speed={"kp": 0.0, "ki": 0.0})
    cmd = torch.tensor([[0.0, -0.4514]] * 3)
    out = c(cmd, _state(v=0.0))
    v_star = CAPS["min_speed"] + 0.45 * (
        -1.2 * ((cmd[0, 1] + 1) * 0.5) ** 2 + 2.2 * ((cmd[0, 1] + 1) * 0.5)) * 3.9
    assert float(v_star) == pytest.approx(1.0, abs=1e-3)
    x = (out[:, 1:2] + 1) * 0.5
    applied = (DR["throttle_scale"] * (-1.2 * x ** 2 + 2.2 * x)).clamp(0, 1)
    assert bool(c.deadband_moves[0])
    assert float(applied[0, 0]) >= DR["throttle_deadband"]


def test_speed_loop_holds_a_stop_when_the_policy_asks_for_none():
    c = _ctl(speed={})
    cmd = torch.full((3, 2), -1.0)              # the minimum action
    for _ in range(10):
        out = c(cmd, _state(v=0.0))
    x = (out[:, 1:2] + 1) * 0.5
    applied = (DR["throttle_scale"] * (-1.2 * x ** 2 + 2.2 * x)).clamp(0, 1)
    assert torch.all(applied < DR["throttle_deadband"])


def test_unknown_loop_key_is_rejected():
    with pytest.raises(ValueError, match="unknown key"):
        _ctl(steer={"not_a_gain": 1.0})


def test_negative_gain_is_rejected():
    with pytest.raises(ValueError, match=">= 0"):
        _ctl(speed={"kp": -0.1})


def test_speed_integral_modes_full_window_and_off():
    cmd = torch.tensor([[0.0, 0.2]] * 1)
    c_full = _ctl(speed={"kp": 0.0, "ki": 0.4, "kd": 0.0, "rate_mps2": 100.0,
                         "integral_mode": "full"},
                  action_dr={"throttle_scale": 1.0, "throttle_deadband": 0.0},
                  n=1)
    c_win = _ctl(speed={"kp": 0.0, "ki": 0.4, "kd": 0.0, "rate_mps2": 100.0,
                        "integral_mode": "window", "integral_tau_s": 0.267},
                 action_dr={"throttle_scale": 1.0, "throttle_deadband": 0.0},
                 n=1)
    c_off = _ctl(speed={"kp": 0.0, "ki": 0.4, "kd": 0.0, "rate_mps2": 100.0,
                        "integral_mode": "off"},
                 action_dr={"throttle_scale": 1.0, "throttle_deadband": 0.0},
                 n=1)
    # Apply constant positive error for 20 steps, then zero error for 20 steps
    for _ in range(20):
        c_full(cmd, _state(n=1, v=0.5))
        c_win(cmd, _state(n=1, v=0.5))
        c_off(cmd, _state(n=1, v=0.5))
    assert float(c_off.i_speed[0]) == 0.0
    assert 0.0 < float(c_win.i_speed[0]) < float(c_full.i_speed[0])
    i_win_peak = float(c_win.i_speed[0])
    i_full_peak = float(c_full.i_speed[0])
    v_ref = float(c_full.v_ref[0])
    # Zero error: full holds its integral; window decays exponentially
    for _ in range(20):
        c_full(cmd, _state(n=1, v=v_ref))
        c_win(cmd, _state(n=1, v=v_ref))
        c_off(cmd, _state(n=1, v=v_ref))
    assert float(c_off.i_speed[0]) == 0.0
    assert float(c_full.i_speed[0]) == pytest.approx(i_full_peak, abs=1e-5)
    alpha = 0.02 / 0.267
    assert float(c_win.i_speed[0]) == pytest.approx(
        i_win_peak * ((1.0 - alpha) ** 20), rel=1e-4)


def test_steer_integral_modes_window_and_off():
    cmd = torch.zeros(1, 2)
    c_win = _ctl(steer={"kp": 0.0, "ki": 0.6, "kd": 0.0, "ff_gain": 0.0,
                        "integral_mode": "window", "integral_tau_s": 0.267},
                 n=1)
    c_off = _ctl(steer={"kp": 0.8, "ki": 0.6, "kd": 0.2, "ff_gain": 0.0,
                        "integral_mode": "off"},
                 n=1)
    for _ in range(10):
        c_win(cmd, _state(n=1, lateral=0.1))
        c_off(cmd, _state(n=1, lateral=0.1))
    assert float(c_off.i_steer[0]) == 0.0
    peak = float(c_win.i_steer[0])
    assert peak < 0.0
    c_win(cmd, _state(n=1, lateral=0.0))
    alpha = 0.02 / 0.267
    assert float(c_win.i_steer[0]) == pytest.approx(peak * (1.0 - alpha), rel=1e-4)


def test_invalid_integral_mode_and_tau_are_rejected():
    with pytest.raises(ValueError, match="integral_mode"):
        _ctl(speed={"integral_mode": "leaky"})
    with pytest.raises(ValueError, match="integral_tau_s"):
        _ctl(speed={"integral_tau_s": 0.0})
    with pytest.raises(ValueError, match=">= 0"):
        _ctl(speed={"integral_tau_s": -0.5})


def test_reset_clears_the_accumulators():
    c = _ctl(steer={}, speed={})
    cmd = torch.tensor([[0.5, 0.5]] * 3)
    c(cmd, _state(lateral=0.3, v=0.0))
    c.reset(torch.tensor([0, 1]))
    assert torch.all(c.i_steer[:2] == 0) and torch.all(c.i_speed[:2] == 0)
    assert torch.all(c._first[:2])


# --------------------------------------------------------------- spec/builder

def _pipeline(**ctl):
    p = (FeatureEnvironment(num_envs=4, backend="cpu") >> VectorPolicy() >> PPO())
    if ctl:
        p = p >> OutputControl(**ctl)
    return p


def test_off_by_default_keeps_the_golden_id():
    base = _pipeline().build(seed=0)
    assert base.id() == "954bac4294db"
    assert not base.control.active


def test_empty_loop_dict_means_on_at_defaults():
    spec = _pipeline(steer={}).build(seed=0)
    assert spec.control.active
    assert Builder(spec).sim_cfg()["control"] == {"steer": {}}


def test_controller_is_absent_from_the_config_when_off():
    assert "control" not in Builder(_pipeline().build()).sim_cfg()


def test_controller_changes_the_content_id():
    off = _pipeline().build(seed=0).id()
    on = _pipeline(steer={}, speed={}).build(seed=0).id()
    assert off != on


def test_deadband_needs_the_throttle_curve():
    with pytest.raises(SpecError, match="throttle curve"):
        (_pipeline(speed={"deadband": 0.35}).build(seed=0))


def test_controller_refuses_a_discrete_action_table():
    with pytest.raises(SpecError, match="continuous"):
        (FeatureEnvironment() >> VectorPolicy(actions=((-1, 0.5), (1, 0.5)))
         >> OutputControl(steer={})).build(seed=0)


# ------------------------------------------------------------------- sim layer

def _sim(**ctl):
    pipeline = (FeatureEnvironment(num_envs=4, backend="cpu",
                                   tracks=("reinvent_base",), random_start=False)
                >> VectorPolicy() >> PPO()
                >> DomainRandomizationActions(throttle_scale=0.45,
                                              throttle_deadband=0.35))
    if ctl:
        pipeline = pipeline >> OutputControl(**ctl)
    torch.manual_seed(0)
    return Builder(pipeline.build(seed=0)).sim()


def test_env_keeps_the_policy_command_and_applies_the_corrected_one():
    sim = _sim(steer={})
    a = torch.tensor([[0.5, 0.3]] * 4)
    sim.step(a)
    assert torch.allclose(sim.actions, a)
    assert not torch.allclose(sim.applied_actions[:, 0], sim.actions[:, 0])
    # the throttle channel has no speed loop in this arm: it passes through
    assert torch.allclose(sim.applied_actions[:, 1],
                          sim.actions[:, 1].clamp(-1, 1))


def test_no_controller_is_bit_identical_to_the_dr_only_path():
    on = _sim()
    off = _sim()
    assert on.control is None and off.control is None
    a = torch.rand(4, 2) * 2 - 1
    o1, r1, _d1, _ = on.step(a.clone())
    o2, r2, _d2, _ = off.step(a.clone())
    assert torch.equal(o1["state"], o2["state"])
    assert torch.equal(r1, r2)


def test_integrators_reset_when_an_episode_ends():
    sim = _sim(steer={}, speed={})
    for _ in range(5):
        sim.step(torch.tensor([[0.5, 0.5]] * 4))
    assert torch.any(sim.control.i_steer != 0) or torch.any(sim.control.i_speed != 0)
    sim.reset_idx(torch.arange(4))
    assert torch.all(sim.control.i_steer == 0)
    assert torch.all(sim.control.i_speed == 0)


def test_live_throttle_scale_does_not_under_command_after_scale_change():
    """Controller built at scale 1.0 follows env acting at scale 0.5."""
    from deepracer_genesis.envs import mdp

    pipeline = (
        FeatureEnvironment(num_envs=4, backend="cpu",
                           tracks=("reinvent_base",), random_start=False)
        >> VectorPolicy() >> PPO()
        >> DomainRandomizationActions(throttle_scale=1.0, throttle_deadband=0.0)
        >> OutputControl(speed={"kp": 0.6, "ki": 0.4, "kd": 0.0, "rate_mps2": 100.0})
    )
    torch.manual_seed(0)
    sim = Builder(pipeline.build(seed=0)).sim()
    assert sim.control.throttle_scale == pytest.approx(1.0)

    # Env now acts at scale 0.5 (live action_dr mutation after __init__)
    sim.action_dr["throttle_scale"] = 0.5
    assert sim.control.throttle_scale == pytest.approx(0.5)

    cmd = torch.tensor([[0.0, 0.0]] * 4)
    errs = []
    for _ in range(5):
        sim.step(cmd)
        _, applied_speed = mdp.map_command(sim, sim.applied_actions)
        errs.append((applied_speed.reshape(-1) - sim.control.u_speed).abs().max().item())
    # Applied speed from mdp.map_command matches controller's target u_speed
    assert max(errs) < 1e-4


def test_controller_accepts_scalar_action_dr_and_tensor_scale():
    c_scalar = OutputController(
        {"speed": {}}, action_cfg=CAPS, action_dr=0.45,
        num_envs=2, dt=0.02, device=torch.device("cpu"))
    assert c_scalar.throttle_scale == pytest.approx(0.45)

    live_dr = {"throttle_scale": torch.tensor([1.0, 0.5]), "throttle_deadband": 0.0}
    c_tensor = OutputController(
        {"speed": {"kp": 0.0, "ki": 0.0, "rate_mps2": 100.0}},
        action_cfg=CAPS, action_dr=live_dr,
        num_envs=2, dt=0.02, device=torch.device("cpu"))
    cmd = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    out = c_tensor(cmd, _state(n=2, v=1.0))
    # Identity feedforward should invert back to the same action on both scales
    assert torch.allclose(out[:, 1], cmd[:, 1], atol=1e-5)


def test_telemetry_records_the_divergence_only_with_a_controller():
    a = torch.tensor([[0.3, 0.4]] * 4)
    out = {}
    for label, kwargs in (("on", {"steer": {}, "speed": {}}), ("off", None)):
        sim = _sim(**kwargs) if kwargs else _sim()
        rec = TelemetryRecorder(sim)
        for _ in range(4):
            _, r, d, _ = sim.step(a)
            rec.step(r, d, sim.offtrack_buf | sim.flipped_buf, sim.d_progress,
                     snapshot=sim.step_info)
        path = os.path.join(tempfile.mkdtemp(), "t.parquet")
        rec.flush(path)
        out[label] = load_telemetry(path)
    on, off = out["on"], out["off"]
    assert set(CONTROL_COLUMNS) <= set(on.columns)
    assert not set(CONTROL_COLUMNS) & set(off.columns)
    assert list(off.columns) == list(COLUMNS)
    assert (on["cmd_steer"] - on["steer"]).abs().max() > 1e-4
    assert on["pid_u_speed"].notna().all()
    for col in ("pid_v_ref", "pid_d_speed", "pid_d_steer", "pid_ff_steer"):
        assert col in on.columns
        assert on[col].notna().all()


def test_observe_state_appends_controller_channels_and_preserves_default():
    base_spec = (_pipeline() >> OutputControl(speed={})).build(seed=0)
    obs_spec = (_pipeline() >> OutputControl(speed={}, observe_state=True)).build(seed=0)
    assert base_spec.id() != obs_spec.id()
    assert "observe_state" not in Builder(base_spec).sim_cfg()["control"]
    assert Builder(obs_spec).sim_cfg()["control"]["observe_state"] is True

    sim_base = Builder(base_spec).sim()
    sim_obs = Builder(obs_spec).sim()
    assert sim_obs.num_state_obs == sim_base.num_state_obs + 3

    a = torch.tensor([[0.0, 0.5]] * 4)
    obs, _, _, _ = sim_obs.step(a)
    state = obs["state"]
    assert state.shape == (4, sim_base.num_state_obs + 3)
    tail = state[:, -3:]
    expected = sim_obs.control.obs_state(sim_obs.v_forward)
    assert torch.allclose(tail, expected, atol=1e-6)
    assert torch.any(tail[:, 2] > 0.0)   # v_ref / max_speed is positive

    with pytest.raises(ValueError, match="observe_state"):
        OutputController(
            {"speed": {}, "observe_state": "yes"},
            action_cfg=CAPS, action_dr={}, num_envs=2, dt=0.02,
            device=torch.device("cpu"))
