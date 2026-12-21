"""Explicit steering response: a measured command-to-angle curve (action DR ``steer_curve``).

The real car turns at most 17.8 deg left and 13.7 deg right and pulls 4.7 deg
right at zero command (reports/2026-12-21_real_steering). The curve replaces
``command * max_steering_deg`` at the one place the env turns a command into an
angle (``mdp.map_command``). Off by default: ids, config and angles stay
bit-identical.
"""

import math
from dataclasses import replace

import pytest
import torch

from deepracer_genesis import measurements
from deepracer_genesis.envs import mdp
from deepracer_genesis.experiment import (
    PPO,
    DomainRandomizationActions,
    FeatureEnvironment,
    OutputControl,
    SpecError,
    VectorPolicy,
)
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.experiment.spec import strip_dr

CAPS = {"max_steering_deg": 30.0, "min_speed": 0.1, "max_speed": 4.0}
CURVE = ((-1.0, -13.7), (0.0, -4.7), (1.0, 17.8))


class _Env:
    def __init__(self, action_dr=None):
        self.cfg = {"action": CAPS}
        if action_dr is not None:
            self.action_dr = action_dr


def _deg(env, steer):
    cmd = torch.tensor([[s, 0.0] for s in steer])
    return torch.rad2deg(mdp.map_command(env, cmd)[0]).flatten()


def test_curve_hits_the_knots_and_interpolates():
    got = _deg(_Env({"steer_curve": CURVE}), [-1.0, 0.0, 1.0, 0.5, -0.5])
    assert torch.allclose(got, torch.tensor([-13.7, -4.7, 17.8, 6.55, -9.2]), atol=1e-4)


def test_curve_clamps_beyond_the_ends_and_accepts_lists():
    env = _Env({"steer_curve": [list(k) for k in CURVE]})    # JSON round trip gives lists
    got = _deg(env, [-2.0, 2.0])
    assert torch.allclose(got, torch.tensor([-13.7, 17.8]), atol=1e-4)


def test_no_curve_is_bit_identical_to_the_linear_map():
    cmd = torch.tensor([[-1.0, -1.0], [0.3, 0.2], [1.0, 1.0]])
    expected = cmd[:, 0:1] * math.radians(30.0)
    for env in (_Env(), _Env({}), _Env({"steer_curve": None})):
        assert torch.equal(mdp.map_command(env, cmd)[0], expected)


def test_curve_leaves_speed_alone():
    cmd = torch.tensor([[0.3, 0.2], [-0.7, -0.4]])
    assert torch.equal(mdp.map_command(_Env({"steer_curve": CURVE}), cmd)[1],
                       mdp.map_command(_Env(), cmd)[1])


# ------------------------------------------------------------------- spec layer

def _feature():
    return FeatureEnvironment(num_envs=4, backend="cpu") >> VectorPolicy() >> PPO()


def test_off_by_default_keeps_the_ids():
    assert _feature().build(seed=0).id() == "954bac4294db"
    dr = DomainRandomizationActions(steer_asym_ratio_range=(0.6, 1.7),
                                    throttle_scale=0.45, throttle_deadband=0.35)
    assert (_feature() >> dr).build(seed=0).id() == "2844d767f956"


def test_curve_changes_the_id_and_reaches_the_env_cfg_only_when_set():
    base = _feature().build(seed=0)
    on = (_feature() >> DomainRandomizationActions(steer_curve=CURVE)).build(seed=0)
    assert on.id() != base.id()
    assert "action_dr" not in Builder(base).sim_cfg()
    assert Builder(on).sim_cfg()["action_dr"]["steer_curve"] == CURVE


def test_strip_dr_keeps_the_curve_it_is_the_plant_not_randomisation():
    on = (_feature() >> DomainRandomizationActions(
        steer_noise=0.1, steer_curve=CURVE)).build(seed=0)
    out = strip_dr(on, keep=())
    assert out.action_dr.steer_curve == CURVE
    assert out.action_dr.steer_noise == 0.0


@pytest.mark.parametrize("curve", [
    ((-1.0, -10.0), (1.0, 10.0), (0.0, 0.0)),        # commands not increasing
    ((-1.0, -10.0),),                                # too short
    ((-0.5, -10.0), (1.0, 10.0)),                    # does not reach -1
    ((-1.0, 10.0), (0.0, 0.0), (1.0, -10.0)),        # angle decreases with command
    ((-1.0, -10.0), (1.0, 60.0)),                    # beyond the +-57 deg hinge
])
def test_bad_curves_refuse_to_build(curve):
    with pytest.raises(SpecError, match="steer_curve"):
        (_feature() >> DomainRandomizationActions(steer_curve=curve)).build()


def test_curve_refuses_the_steering_pid():
    with pytest.raises(SpecError, match="steer_curve"):
        (_feature() >> DomainRandomizationActions(steer_curve=CURVE)
         >> OutputControl(steer={"kp": 0.1})).build()


# ------------------------------------------------------------------- live sim

def test_live_sim_drives_with_the_curve_but_features_keep_the_nominal_30_deg():
    """The chosen command and the steer-error features stay on the 30 deg bicycle."""
    def sim_for(dr):
        torch.manual_seed(0)
        env = FeatureEnvironment(backend="cpu", num_envs=4, tracks=("reinvent_base",),
                                 random_start=False)
        return Builder((env >> dr >> VectorPolicy(keys=("state",)) >> PPO())
                       .build(seed=0)).sim()

    plain = sim_for(DomainRandomizationActions(steer_noise=0.0, speed_noise=0.0,
                                               delay_steps=0, steer_curve=None))
    curved = sim_for(DomainRandomizationActions(steer_curve=CURVE))
    a = torch.tensor([[1.0, 0.5], [-1.0, 0.5], [0.0, 0.5], [0.5, 0.5]])
    for sim in (plain, curved):
        sim.step(a.clone())
    assert torch.equal(curved.actions, plain.actions)
    steer, _ = mdp.map_command(curved, curved.applied_actions)
    assert torch.allclose(torch.rad2deg(steer).flatten(),
                          torch.tensor([17.8, -13.7, -4.7, 6.55]), atol=1e-3)


# ------------------------------------------------------------------- measurements

def test_measured_curve_is_recorded_with_provenance_and_matches_the_report():
    rec = measurements.CALIBRATED.record("real_steer_curve")
    assert rec.provenance.status == "measured"
    assert rec.provenance.uncertainty == pytest.approx(0.10)       # +-10 % relative
    assert rec.value[0] == (-1.0, -13.7) and rec.value[-1] == (1.0, 17.8)
    assert dict(rec.value)[0.0] == -4.7
    assert measurements.real_steer_curve() == rec.value


def test_calibrated_action_dr_is_unchanged_by_the_new_measurement():
    assert "steer_curve" not in measurements.calibrated().action_dr


# ------------------------------------------------------ per-episode curve DR

def test_curve_randomisation_scales_each_side_around_zero_and_offsets_zero():
    cmd = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0])
    got = torch.rad2deg(
        mdp.steer_curve_rad(
            CURVE, cmd, left_gain=1.2, right_gain=0.8, offset_deg=2.0
        )
    )
    # CURVE: (-1, -13.7), (0, -4.7), (1, 17.8); base0 = -4.7
    # left excursion from base0: +22.5 -> +11.25 at 0.5, +22.5 at 1.0
    # right excursion from base0: -9.0 -> -4.5 at -0.5, -9.0 at -1.0
    expected = torch.tensor([
        -4.7 + 2.0 + (-9.0) * 0.8,
        -4.7 + 2.0 + (-4.5) * 0.8,
        -4.7 + 2.0,
        -4.7 + 2.0 + 11.25 * 1.2,
        -4.7 + 2.0 + 22.5 * 1.2,
    ])
    assert torch.allclose(got, expected, atol=1e-4)


def test_curve_randomisation_is_continuous_at_zero_and_clamps_to_hinge():
    eps = 1e-6
    near = torch.rad2deg(
        mdp.steer_curve_rad(
            CURVE,
            torch.tensor([-eps, 0.0, eps]),
            left_gain=1.5,
            right_gain=0.5,
            offset_deg=3.0,
        )
    )
    assert torch.allclose(near, torch.full((3,), -1.7), atol=1e-3)
    huge = torch.rad2deg(
        mdp.steer_curve_rad(
            CURVE,
            torch.tensor([-1.0, 1.0]),
            left_gain=4.0,
            right_gain=8.0,
            offset_deg=0.0,
        )
    )
    assert torch.allclose(huge, torch.tensor([-57.0, 57.0]), atol=1e-4)


def test_curve_randomisation_batched_per_env_tensors_do_not_cross_broadcast():
    env = _Env({"steer_curve": CURVE})
    env._steer_curve_g_l = torch.tensor([0.8, 1.2, 1.0])
    env._steer_curve_g_r = torch.tensor([1.1, 0.9, 1.0])
    env._steer_curve_off_deg = torch.tensor([1.0, -2.0, 4.7])
    cmd = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]])
    steer, _ = mdp.map_command(env, cmd)
    assert steer.shape == (3, 1)
    expected = torch.tensor([
        -4.7 + 1.0 + 22.5 * 0.8,
        -4.7 - 2.0 + (-9.0) * 0.9,
        0.0,
    ])
    assert torch.allclose(torch.rad2deg(steer).flatten(), expected, atol=1e-4)


def test_drive_randomisation_maps_mps_per_throttle_and_deadband_per_env():
    env = _Env({"throttle_scale": 0.45})
    env._throttle_mps = torch.tensor([2.2, 2.0, 2.5])
    env._throttle_deadband = torch.tensor([0.35, 0.40, 0.30])
    # x = 1.0 -> f(1) = 1.0 -> throttle = 0.45 (all above deadband)
    # x = 0.5 -> f(0.5) = 0.8 -> throttle = 0.36 (env 0 & 2 move, env 1 stalls)
    cmd = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    _, speed = mdp.map_command(env, cmd)
    assert speed.shape == (3, 1)
    assert torch.allclose(
        speed.flatten(), torch.tensor([0.36 * 2.2, 0.0, 0.36 * 2.5]), atol=1e-5
    )


def test_curve_dr_and_drive_dr_spec_validation_and_strip_dr():
    dr = DomainRandomizationActions(
        steer_curve=CURVE,
        steer_curve_left_gain=(0.8, 1.2),
        steer_curve_right_gain=(0.8, 1.2),
        steer_curve_offset_deg=(-3.0, 6.0),
        throttle_scale=0.45,
        throttle_mps_per_unit=(1.7, 2.7),
        throttle_deadband_range=(0.30, 0.40),
    )
    spec = (_feature() >> dr).build(seed=0)
    fixed = (_feature() >> DomainRandomizationActions(steer_curve=CURVE)).build(seed=0)
    assert spec.id() != fixed.id()

    cfg_ad = Builder(spec).sim_cfg()["action_dr"]
    assert cfg_ad["steer_curve_left_gain"] == (0.8, 1.2)
    assert cfg_ad["steer_curve_right_gain"] == (0.8, 1.2)
    assert cfg_ad["steer_curve_offset_deg"] == (-3.0, 6.0)
    assert cfg_ad["throttle_mps_per_unit"] == (1.7, 2.7)
    assert cfg_ad["throttle_deadband_range"] == (0.30, 0.40)

    # strip_dr keeps the measured curve, strips all randomisation ranges
    stripped = strip_dr(spec, keep=())
    assert stripped.action_dr.steer_curve == CURVE
    assert stripped.action_dr.steer_curve_left_gain is None
    assert stripped.action_dr.steer_curve_right_gain is None
    assert stripped.action_dr.steer_curve_offset_deg is None
    assert stripped.action_dr.throttle_mps_per_unit is None
    assert stripped.action_dr.throttle_deadband_range is None

    # keep=("*",) preserves the randomisation ranges alongside the curve
    kept = strip_dr(spec, keep=("*",))
    assert kept.action_dr == spec.action_dr


@pytest.mark.parametrize("bad_kwargs", [
    {"steer_curve_left_gain": (0.8, 1.2)},
    {"steer_curve_right_gain": (0.8, 1.2)},
    {"steer_curve_offset_deg": (-2.0, 2.0)},
    {"steer_curve": CURVE, "steer_curve_left_gain": (0.0, 1.2)},
    {"steer_curve": CURVE, "steer_curve_left_gain": (1.2, 0.8)},
    {"steer_curve": CURVE, "steer_curve_right_gain": (-0.5, 1.0)},
    {"steer_curve": CURVE, "steer_curve_offset_deg": (5.0, -5.0)},
    {"steer_curve": CURVE, "steer_curve_offset_deg": (-60.0, 5.0)},
    {"throttle_mps_per_unit": (1.7, 2.7)},
    {"throttle_scale": 0.45, "throttle_mps_per_unit": (0.0, 2.0)},
    {"throttle_scale": 0.45, "throttle_mps_per_unit": (3.0, 2.0)},
    {"throttle_deadband_range": (0.3, 0.4)},
    {"throttle_scale": 0.45, "throttle_deadband_range": (-0.1, 0.4)},
    {"throttle_scale": 0.45, "throttle_deadband_range": (0.3, 1.0)},
    {"throttle_scale": 0.45, "throttle_deadband_range": (0.4, 0.3)},
    {"throttle_scale": 0.45, "throttle_deadband": 0.35,
     "throttle_deadband_range": (0.3, 0.4)},
])
def test_bad_curve_or_drive_dr_refuses_to_build(bad_kwargs):
    with pytest.raises(SpecError):
        (_feature() >> DomainRandomizationActions(**bad_kwargs)).build()


@pytest.mark.parametrize("asym_kwargs", [
    {"steer_asym_ratio_range": (0.7, 1.4)},
    {"steer_asym_trim": 0.1},
])
def test_steer_curve_refuses_steer_asym_to_avoid_double_counting(asym_kwargs):
    with pytest.raises(SpecError, match="steer_asym"):
        (_feature() >> DomainRandomizationActions(
            steer_curve=CURVE, **asym_kwargs
        )).build()
    with pytest.raises(SpecError, match="steer_asym"):
        (_feature() >> DomainRandomizationActions(
            steer_curve=CURVE,
            steer_curve_left_gain=(0.8, 1.2),
            **asym_kwargs,
        )).build()


def test_live_sim_resamples_curve_and_drive_per_episode_and_off_keeps_rng_identical():
    def make_sim(dr):
        torch.manual_seed(0)
        env = FeatureEnvironment(
            backend="cpu", num_envs=8, tracks=("reinvent_base",), random_start=False
        )
        return Builder((env >> dr >> VectorPolicy(keys=("state",)) >> PPO()).build(
            seed=0
        )).sim()

    # Off by default: RNG state and rollout stay identical
    s1 = make_sim(DomainRandomizationActions(steer_curve=CURVE))
    rng1 = torch.get_rng_state().clone()
    s2 = make_sim(DomainRandomizationActions(steer_curve=CURVE))
    rng2 = torch.get_rng_state().clone()
    assert torch.equal(rng1, rng2)
    a = torch.tensor([[0.6, 0.2]] * 8)
    o1, r1, d1, _ = s1.step(a.clone())
    o2, r2, d2, _ = s2.step(a.clone())
    assert torch.equal(o1["state"], o2["state"])
    assert torch.equal(r1, r2) and torch.equal(d1, d2)

    # On: draws per env within bounds, constant within episode, changes on reset
    sim = make_sim(DomainRandomizationActions(
        steer_curve=CURVE,
        steer_curve_left_gain=(0.8, 1.2),
        steer_curve_right_gain=(0.85, 1.15),
        steer_curve_offset_deg=(-3.0, 6.0),
        throttle_scale=0.45,
        throttle_mps_per_unit=(1.7, 2.7),
        throttle_deadband_range=(0.30, 0.40),
    ))
    gl0 = sim._steer_curve_g_l.clone()
    gr0 = sim._steer_curve_g_r.clone()
    off0 = sim._steer_curve_off_deg.clone()
    mps0 = sim._throttle_mps.clone()
    db0 = sim._throttle_deadband.clone()
    assert (0.8 <= gl0).all() and (gl0 <= 1.2).all() and gl0.std() > 0
    assert (0.85 <= gr0).all() and (gr0 <= 1.15).all() and gr0.std() > 0
    assert (-3.0 <= off0).all() and (off0 <= 6.0).all() and off0.std() > 0
    assert (1.7 <= mps0).all() and (mps0 <= 2.7).all() and mps0.std() > 0
    assert (0.30 <= db0).all() and (db0 <= 0.40).all() and db0.std() > 0

    sim.step(torch.tensor([[0.0, 0.0]] * 8))
    assert torch.equal(sim._steer_curve_g_l, gl0)
    assert torch.equal(sim._throttle_mps, mps0)

    sim.reset_idx(torch.tensor([0, 1]))
    assert not torch.equal(sim._steer_curve_g_l[:2], gl0[:2])
    assert torch.equal(sim._steer_curve_g_l[2:], gl0[2:])
    assert not torch.equal(sim._throttle_mps[:2], mps0[:2])
    assert torch.equal(sim._throttle_mps[2:], mps0[2:])
