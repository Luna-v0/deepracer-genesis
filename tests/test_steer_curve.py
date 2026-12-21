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
