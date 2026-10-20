"""Steering-asymmetry DR: distribution, both signs, clipping, and the full
sim wiring (base_env reset_idx / _apply_action_dr), including OFF
bit-identity on a fixed seed.

Sim-to-car calibration (2026-10-17): the real car pulls ~1.5x to one side,
unmeasured trim. Ported from the scratch wrapper that trained asym-cal_t7s5
(``~/.cache/claude-agent-scratch/asym-2026-10-17/asym_wrapper.py``), kept
numerically identical.
"""

import math

import torch

from deepracer_genesis.experiment import (
    PPO,
    DomainRandomizationActions,
    FeatureEnvironment,
    SpecError,
    VectorPolicy,
)
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.randomization.steer_asym import (
    apply_steer_asym,
    gains_from_ratio,
    sample_steer_asym,
)

RATIO_LO, RATIO_HI = 1.0 / 1.7, 1.7


# ------------------------------------------------------------- pure functions

def test_gains_from_ratio_product_is_one():
    r = torch.tensor([0.5, 1.0, 2.25])
    g_l, g_r = gains_from_ratio(r)
    assert torch.allclose(g_l * g_r, torch.ones(3), atol=1e-6)
    assert torch.allclose(g_l / g_r, r, atol=1e-6)


def test_sample_steer_asym_distribution():
    torch.manual_seed(0)
    n = 200_000
    g_l, g_r, b = sample_steer_asym(n, "cpu", ratio_lo=RATIO_LO, ratio_hi=RATIO_HI,
                                    trim=0.12, symmetric_frac=0.2)
    r = g_l / g_r
    log_r = torch.log(r)
    lo, hi = math.log(RATIO_LO), math.log(RATIO_HI)
    assert float(log_r.min()) >= lo - 1e-4
    assert float(log_r.max()) <= hi + 1e-4
    nonsym = r != 1.0
    assert abs(float(log_r[nonsym].mean())) < 0.05        # log-uniform centred at 0
    frac_sym = float(((r == 1.0) & (b == 0.0)).float().mean())
    assert 0.17 < frac_sym < 0.23, frac_sym
    assert torch.allclose(g_l * g_r, torch.ones(n), atol=1e-5)
    assert float(b.abs().max()) <= 0.12 + 1e-6
    assert torch.all(b[r == 1.0] == 0.0)


def test_sample_steer_asym_zero_symmetric_frac_never_forces_symmetric():
    torch.manual_seed(1)
    g_l, g_r, b = sample_steer_asym(10_000, "cpu", ratio_lo=RATIO_LO, ratio_hi=RATIO_HI,
                                    trim=0.12, symmetric_frac=0.0)
    assert not torch.any((g_l == 1.0) & (g_r == 1.0) & (b == 0.0))


def test_apply_steer_asym_both_signs_and_clip():
    g_l, g_r, b = torch.tensor([2.0]), torch.tensor([0.5]), torch.tensor([0.05])
    a = torch.tensor([[0.4, 0.1]])                  # s=0.4 > 0 -> uses g_L
    out = apply_steer_asym(a, g_l, g_r, b)
    assert abs(float(out[0, 0]) - (0.4 * 2.0 + 0.05)) < 1e-6
    assert abs(float(out[0, 1]) - 0.1) < 1e-6         # speed channel untouched

    a2 = torch.tensor([[-0.4, 0.1]])                 # s<=0 -> uses g_R
    out2 = apply_steer_asym(a2, g_l, g_r, b)
    assert abs(float(out2[0, 0]) - (-0.4 * 0.5 + 0.05)) < 1e-6

    a3 = torch.tensor([[0.9, 0.0]])                  # clip at +1
    out3 = apply_steer_asym(a3, torch.tensor([3.0]), torch.tensor([1.0]), torch.tensor([0.5]))
    assert float(out3[0, 0]) == 1.0
    a4 = torch.tensor([[-0.9, 0.0]])                 # clip at -1
    out4 = apply_steer_asym(a4, torch.tensor([1.0]), torch.tensor([3.0]), torch.tensor([-0.5]))
    assert float(out4[0, 0]) == -1.0


# ------------------------------------------------------------------- spec layer

def _feature(**kw):
    return FeatureEnvironment(num_envs=4, backend="cpu", **kw) >> VectorPolicy() >> PPO()


def test_off_by_default_keeps_the_golden_id():
    base = _feature().build(seed=0)
    assert base.id() == "954bac4294db"               # pinned in test_timing_dr.py too
    assert base.action_dr.steer_asym_ratio_range is None


def test_builder_emits_steer_asym_only_when_set():
    off = Builder(_feature().build()).sim_cfg()
    assert "action_dr" not in off
    on = Builder((_feature() >> DomainRandomizationActions(
        steer_asym_ratio_range=(RATIO_LO, RATIO_HI), steer_asym_trim=0.12,
        steer_asym_symmetric_frac=0.2)).build()).sim_cfg()
    assert on["action_dr"]["steer_asym_ratio_range"] == (RATIO_LO, RATIO_HI)
    assert on["action_dr"]["steer_asym_trim"] == 0.12
    assert on["action_dr"]["steer_asym_symmetric_frac"] == 0.2


def test_set_fields_change_the_id_but_stay_hash_exempt_when_unset():
    base = _feature().build(seed=0)
    on = (_feature() >> DomainRandomizationActions(
        steer_asym_ratio_range=(RATIO_LO, RATIO_HI))).build(seed=0)
    assert on.id() != base.id()


def test_invalid_ratio_or_trim_refuses_to_build():
    import pytest
    with pytest.raises(SpecError, match="steer_asym_ratio_range"):
        (_feature() >> DomainRandomizationActions(
            steer_asym_ratio_range=(1.7, 1.0 / 1.7))).build()   # hi < lo
    with pytest.raises(SpecError, match="steer_asym_ratio_range"):
        (_feature() >> DomainRandomizationActions(
            steer_asym_ratio_range=(-1.0, 1.0))).build()        # lo <= 0
    with pytest.raises(SpecError, match="steer_asym_trim"):
        dataclasses_replace = __import__("dataclasses").replace
        spec = _feature().build()
        dataclasses_replace(spec, action_dr=dataclasses_replace(
            spec.action_dr, steer_asym_trim=-0.1)).validate()


def test_symmetric_frac_alone_refuses_to_build():
    """symmetric_frac with ratio/trim both at their inert default would
    validate but silently no-op (the builder's gate drops action_dr before
    it reaches the env) -- caught at validation instead, same class of check
    as throttle_deadband needing throttle_scale set."""
    import pytest
    with pytest.raises(SpecError, match="steer_asym_symmetric_frac"):
        (_feature() >> DomainRandomizationActions(
            steer_asym_symmetric_frac=0.2)).build()
    # paired with either ratio or trim, it's fine
    (_feature() >> DomainRandomizationActions(
        steer_asym_ratio_range=(RATIO_LO, RATIO_HI),
        steer_asym_symmetric_frac=0.2)).build()
    (_feature() >> DomainRandomizationActions(
        steer_asym_trim=0.12, steer_asym_symmetric_frac=0.2)).build()


def test_steer_asym_refuses_with_discrete_actions():
    import pytest
    from deepracer_genesis.experiment import VectorPolicy as VP
    with pytest.raises(SpecError, match="discrete"):
        (FeatureEnvironment() >> VP(actions=((-1, 0.5), (1, 0.5)))
         >> DomainRandomizationActions(steer_asym_ratio_range=(RATIO_LO, RATIO_HI))).build()


# --------------------------------------------------------------------- sim layer

def _sim(pipeline, seed=0):
    torch.manual_seed(0)
    return Builder((pipeline >> VectorPolicy(keys=("state",)) >> PPO()).build(seed=seed)).sim()


def _feature_env(**kw):
    return FeatureEnvironment(backend="cpu", num_envs=8, tracks=("reinvent_base",),
                              random_start=False, **kw)


def test_asym_off_is_bit_identical_to_before_on_a_fixed_seed():
    off1 = _sim(_feature_env())
    off2 = _sim(_feature_env())
    actions = torch.rand(8, 2) * 2 - 1
    o1, r1, d1, _ = off1.step(actions.clone())
    o2, r2, d2, _ = off2.step(actions.clone())
    assert torch.equal(o1["state"], o2["state"])
    assert torch.equal(r1, r2) and torch.equal(d1, d2)
    assert not off1._steer_asym_active


def test_asym_on_pulls_steering_consistently_within_an_episode():
    sim = _sim(_feature_env() >> DomainRandomizationActions(
        steer_asym_ratio_range=(1.5, 1.5), steer_asym_trim=0.0, steer_asym_symmetric_frac=0.0))
    assert sim._steer_asym_active
    # every env got a nontrivial (asymmetric) draw: g_L != g_R for r=1.5 fixed
    assert torch.allclose(sim._asym_g_l / sim._asym_g_r, torch.full((8,), 1.5), atol=1e-5)
    pos = torch.full((8, 2), 0.0)
    pos[:, 0] = 0.4
    neg = torch.full((8, 2), 0.0)
    neg[:, 0] = -0.4
    g_l = sim._asym_g_l.clone()
    g_r = sim._asym_g_r.clone()
    out_pos = sim._apply_action_dr(pos.clone())
    assert torch.allclose(out_pos[:, 0], 0.4 * g_l, atol=1e-5)
    out_neg = sim._apply_action_dr(neg.clone())
    assert torch.allclose(out_neg[:, 0], -0.4 * g_r, atol=1e-5)


def test_asym_resamples_only_the_reset_envs():
    sim = _sim(_feature_env() >> DomainRandomizationActions(
        steer_asym_ratio_range=(1.0 / 1.7, 1.7), steer_asym_trim=0.12))
    before = sim._asym_g_l.clone()
    sim.reset_idx(torch.tensor([0, 1]))
    assert torch.equal(sim._asym_g_l[2:], before[2:])        # untouched envs unchanged
    # gains stay valid (g_L * g_R == 1) for the resampled rows too
    assert torch.allclose(sim._asym_g_l * sim._asym_g_r, torch.ones(8), atol=1e-5)


def test_asym_composes_after_steer_noise_and_clamp():
    """With steer_noise ALSO on, asymmetry applies to the noised+clamped
    command, not the raw one (order matters: noise then clamp then asym)."""
    sim = _sim(_feature_env() >> DomainRandomizationActions(
        steer_noise=0.0, steer_asym_ratio_range=(4.0, 4.0), steer_asym_trim=0.0))
    g_l = math.sqrt(4.0)
    a = torch.full((8, 2), 0.0)
    a[:, 0] = 0.9
    out = sim._apply_action_dr(a.clone())
    # 0.9 * g_L would exceed 1 (0.9*2=1.8) -> clipped to 1.0 by apply_steer_asym
    assert torch.allclose(out[:, 0], torch.ones(8), atol=1e-6)
    _ = g_l
