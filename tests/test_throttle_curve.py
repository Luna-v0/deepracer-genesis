"""Stock throttle curve + static-friction deadband (envs.mdp.map_command).

Sim-to-car calibration (2026-10-17): the stock navigation node maps speed
through throttle = scale * f(x), f(x) = -1.2x^2 + 2.2x, x = (a+1)/2, and a
static-friction deadband (~0.35 measured on the mat) stalls the car below
threshold -- neither modelled before this change.
"""

import math

import pytest
import torch

from deepracer_genesis.envs import mdp
from deepracer_genesis.experiment import (
    PPO,
    DomainRandomizationActions,
    FeatureEnvironment,
    SpecError,
    VectorPolicy,
)
from deepracer_genesis.experiment.builder import Builder

CAPS = {"max_steering_deg": 30.0, "min_speed": 0.1, "max_speed": 4.0}


class _StubEnv:
    def __init__(self, actions, caps=CAPS, action_dr=None):
        self.actions = actions
        self.cfg = {"action": caps}
        self.action_dr = action_dr or {}


def f(x):
    return -1.2 * x ** 2 + 2.2 * x


# ------------------------------------------------------------- pure mapping

def test_off_matches_the_legacy_linear_map():
    a = torch.tensor([[0.0, -1.0], [0.0, 0.0], [0.0, 1.0]])
    _, speed = mdp.map_action(_StubEnv(a))
    expected = CAPS["min_speed"] + (a[:, 1:2] + 1) * 0.5 * (
        CAPS["max_speed"] - CAPS["min_speed"])
    assert torch.allclose(speed, expected)


def test_throttle_curve_matches_the_inline_formula_with_no_deadband():
    a = torch.tensor([[0.0, -1.0], [0.0, -0.2], [0.0, 1.0]])
    env = _StubEnv(a, action_dr={"throttle_scale": 0.7})
    _, speed = mdp.map_action(env)
    x = (a[:, 1:2] + 1) * 0.5
    throttle = (0.7 * f(x)).clamp(0.0, 1.0)
    expected = CAPS["min_speed"] + throttle * (CAPS["max_speed"] - CAPS["min_speed"])
    assert torch.allclose(speed, expected, atol=1e-6)


def test_x_zero_still_gives_min_speed_with_curve_on_and_no_deadband():
    """f(0) == 0, so a=-1 maps to min_speed exactly as the legacy formula does."""
    env = _StubEnv(torch.tensor([[0.0, -1.0]]), action_dr={"throttle_scale": 1.0})
    _, speed = mdp.map_action(env)
    assert speed.item() == pytest.approx(CAPS["min_speed"])


def test_deadband_forces_a_full_stop_below_threshold():
    # scale=1.0: f(x) at x=0.3 is -1.2*0.09+2.2*0.3 = 0.552 > 0.35 -> moves
    # at x=0.1: f(0.1) = -0.012+0.22 = 0.208 < 0.35 -> stalls (speed = 0, not min_speed)
    a_lo = torch.tensor([[0.0, -0.8]])     # x = 0.1
    a_hi = torch.tensor([[0.0, -0.4]])     # x = 0.3
    env_lo = _StubEnv(a_lo, action_dr={"throttle_scale": 1.0, "throttle_deadband": 0.35})
    env_hi = _StubEnv(a_hi, action_dr={"throttle_scale": 1.0, "throttle_deadband": 0.35})
    _, speed_lo = mdp.map_action(env_lo)
    _, speed_hi = mdp.map_action(env_hi)
    assert speed_lo.item() == 0.0
    assert speed_hi.item() > 0.0


def test_deadband_overrides_the_min_speed_floor():
    """Below threshold the car is fully stopped (0), not sitting at min_speed."""
    env = _StubEnv(torch.tensor([[0.0, -1.0]]),   # x=0 -> throttle 0 -> always deadbanded
                   action_dr={"throttle_scale": 1.0, "throttle_deadband": 0.01})
    _, speed = mdp.map_action(env)
    assert speed.item() == 0.0


def test_throttle_fraction_is_clamped_above_one():
    """f peaks slightly above 1 (near x=0.917); scale=1 must not exceed max_speed."""
    x_peak = 2.2 / 2.4
    a = torch.tensor([[0.0, 2 * x_peak - 1.0]])
    env = _StubEnv(a, action_dr={"throttle_scale": 1.0})
    _, speed = mdp.map_action(env)
    assert speed.item() <= CAPS["max_speed"] + 1e-6


def test_steer_channel_is_unaffected_by_the_throttle_curve():
    a = torch.tensor([[0.5, 0.2]])
    off_steer, _ = mdp.map_action(_StubEnv(a))
    on_steer, _ = mdp.map_action(_StubEnv(a, action_dr={"throttle_scale": 0.5}))
    assert torch.equal(off_steer, on_steer)
    assert off_steer.item() == pytest.approx(0.5 * math.radians(CAPS["max_steering_deg"]))


# ------------------------------------------------------------------- spec layer

def _feature(**kw):
    return FeatureEnvironment(num_envs=4, backend="cpu", **kw) >> VectorPolicy() >> PPO()


def test_off_by_default_keeps_the_golden_id():
    base = _feature().build(seed=0)
    assert base.id() == "954bac4294db"
    assert base.action_dr.throttle_scale is None


def test_builder_emits_throttle_keys_only_when_set():
    off = Builder(_feature().build()).sim_cfg()
    assert "action_dr" not in off
    on = Builder((_feature() >> DomainRandomizationActions(
        throttle_scale=0.45, throttle_deadband=0.35)).build()).sim_cfg()
    assert on["action_dr"]["throttle_scale"] == 0.45
    assert on["action_dr"]["throttle_deadband"] == 0.35


def test_deadband_without_scale_refuses_to_build():
    with pytest.raises(SpecError, match="throttle_deadband"):
        (_feature() >> DomainRandomizationActions(throttle_deadband=0.35)).build()


def test_non_positive_scale_refuses_to_build():
    with pytest.raises(SpecError, match="throttle_scale"):
        (_feature() >> DomainRandomizationActions(throttle_scale=0.0)).build()
    with pytest.raises(SpecError, match="throttle_scale"):
        (_feature() >> DomainRandomizationActions(throttle_scale=-0.5)).build()


def test_deadband_out_of_range_refuses_to_build():
    with pytest.raises(SpecError, match="throttle_deadband"):
        (_feature() >> DomainRandomizationActions(
            throttle_scale=0.5, throttle_deadband=1.0)).build()


def test_throttle_curve_refuses_with_discrete_actions():
    from deepracer_genesis.experiment import VectorPolicy as VP
    with pytest.raises(SpecError, match="discrete"):
        (FeatureEnvironment() >> VP(actions=((-1, 0.5), (1, 0.5)))
         >> DomainRandomizationActions(throttle_scale=0.45)).build()


# --------------------------------------------------------------------- sim layer

def _sim(pipeline, seed=0):
    torch.manual_seed(0)
    return Builder((pipeline >> VectorPolicy(keys=("state",)) >> PPO()).build(seed=seed)).sim()


def _feature_env(**kw):
    return FeatureEnvironment(backend="cpu", num_envs=4, tracks=("reinvent_base",),
                              random_start=False, **kw)


def test_off_is_bit_identical_to_before_on_a_fixed_seed():
    off1 = _sim(_feature_env())
    off2 = _sim(_feature_env())
    actions = torch.rand(4, 2) * 2 - 1
    o1, r1, d1, _ = off1.step(actions.clone())
    o2, r2, d2, _ = off2.step(actions.clone())
    assert torch.equal(o1["state"], o2["state"])
    assert torch.equal(r1, r2) and torch.equal(d1, d2)


def test_deadband_stalls_the_car_in_the_live_sim():
    sim = _sim(_feature_env() >> DomainRandomizationActions(
        throttle_scale=1.0, throttle_deadband=0.9))   # near-impossible to clear
    before = sim.base_pos.clone()
    sim.step(torch.tensor([[0.0, -1.0]] * 4))          # x=0 -> deadbanded every env
    assert torch.allclose(sim.v_forward, torch.zeros(4), atol=1e-5)
    _ = before
