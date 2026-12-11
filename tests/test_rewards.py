"""Sign conventions of the built-in reward terms (GPU-free stub env).

The convention in ``rewards.deepracer`` is that SIGNS LIVE IN THE TERMS and
``reward_scales`` stay positive. A 2026-08 bug had the ``off_track`` term
positive, so the default +2.0 scale *rewarded* edge-riding at 4x the
centered bonus — these tests pin every term's sign so that cannot recur.
"""

import pytest
import torch

from deepracer_genesis.envs.rewards import deepracer


class _StubEnv:
    """Minimal env double exposing the tensors ``rewards.deepracer`` reads.

    Attributes:
        Everything is (2,)-shaped: car 0 drives centered and clean, car 1
        rides beyond the wheel margin with steering/heading activity.
    """

    def __init__(self):
        self.dt = 0.02
        self.cfg = {"termination": {"wheel_margin": 0.08},
                    "action": {"max_speed": 3.0}}
        self.lateral = torch.tensor([0.0, 0.30])
        self.half_width = torch.tensor([0.35, 0.35])
        self.d_progress = torch.tensor([0.05, 0.05])
        self.v_forward = torch.tensor([1.5, 1.5])
        self.heading_err = torch.tensor([0.0, 0.4])
        self.actions = torch.tensor([[0.0, 0.5], [0.6, 0.5]])
        self.last_actions = torch.zeros(2, 2)


def test_offtrack_term_is_a_penalty():
    """Edge-riding must be strictly worse than staying inside the margin."""
    terms = deepracer(_StubEnv())
    assert terms["off_track"][0] == 0.0          # centered car: no penalty
    assert terms["off_track"][1] < 0.0           # edge-rider: negative term


def test_penalty_terms_are_nonpositive_and_bonuses_nonnegative():
    """Positive scales must never flip a term's intent."""
    terms = deepracer(_StubEnv())
    for name in ("heading", "steering", "action_rate", "off_track"):
        assert (terms[name] <= 0).all(), f"{name} must be a penalty term"
    for name in ("progress", "speed", "centered"):
        assert (terms[name] >= 0).all(), f"{name} must be a bonus term"


def test_steering_sq_is_a_quadratic_penalty_on_the_issued_steer():
    """steering_sq = -steer^2 * dt: full lock costs 4x a half-lock command."""
    env = _StubEnv()
    env.actions = torch.tensor([[1.0, 0.5], [0.5, 0.5]])
    terms = deepracer(env)
    assert torch.allclose(terms["steering_sq"], torch.tensor([-0.02, -0.005]))
    assert (deepracer(_StubEnv())["steering_sq"] <= 0).all()


def test_steering_sq_is_off_by_default_and_summed_when_scaled():
    """The term is never summed unless a spec scales it (default scales lack it)."""
    from deepracer_genesis.configs.cfgs import get_env_cfg
    from deepracer_genesis.envs.mdp import compute_reward

    defaults = get_env_cfg()["reward"]["reward_scales"]
    assert "steering_sq" not in defaults

    def reward(scales):
        env = _StubEnv()
        env.reward_terms = deepracer
        env.reward_scales = dict(scales)
        env.rew_buf = torch.zeros(2)
        env.episode_sums = {k: torch.zeros(2) for k in scales}
        compute_reward(env)
        return env.rew_buf.clone()

    base = reward(defaults)
    with_sq = reward({**defaults, "steering_sq": 1.0})
    steer = _StubEnv().actions[:, 0]
    assert torch.allclose(with_sq - base, -(steer ** 2) * 0.02)


def test_reward_terms_are_exactly_the_builtin_terms():
    """REWARD_TERMS is the HPO whitelist of reward axes; it must not drift."""
    from deepracer_genesis.envs.rewards import REWARD_TERMS

    assert set(deepracer(_StubEnv())) == set(REWARD_TERMS)


def test_speed_target_pulls_the_speed_term_toward_the_parameter():
    """The preset replaces ``speed`` with -|v - target_speed| * dt."""
    from deepracer_genesis.envs.rewards import speed_target

    env = _StubEnv()
    env.reward_params = {"target_speed": 1.5}
    matched = speed_target(env)
    assert torch.allclose(matched["speed"], torch.zeros(2))
    env.reward_params = {"target_speed": 2.0}
    off = speed_target(env)
    assert torch.allclose(off["speed"], -torch.full((2,), 0.5) * env.dt)
    # every other term is the built-in one, untouched
    base = deepracer(_StubEnv())
    for name in ("progress", "centered", "heading", "steering", "action_rate",
                 "off_track"):
        assert torch.allclose(off[name], base[name])


def test_speed_target_needs_the_target_speed_parameter():
    import pytest

    from deepracer_genesis.envs.rewards import speed_target

    env = _StubEnv()
    env.reward_params = {}
    with pytest.raises(ValueError, match="target_speed"):
        speed_target(env)


# ---------------------------------------------------------------------------
# speed_band: the trapezoid band, grip, lap and off-track preset
# ---------------------------------------------------------------------------
class _BandStubEnv:
    """Env double for ``rewards.speed_band``: two cars, no history between calls.

    Car 0 sits centred on the road at the band's plateau speed; car 1 is also
    on track, at ``v_cap`` where the band pays its floor. Tests mutate single
    fields and re-call the preset.
    """

    def __init__(self):
        from deepracer_genesis.envs.rewards import SPEED_BAND_DEFAULTS

        self.dt = 0.02
        self.cfg = {"termination": {"off_track_margin": 0.0,
                                    "wheel_margin": 0.08},
                    "action": {"max_speed": 4.0}}
        self.reward_params = dict(SPEED_BAND_DEFAULTS)
        self.d_progress = torch.zeros(2)
        self.v_forward = torch.tensor([2.0, 3.0])
        self.lateral = torch.tensor([0.0, 0.0])
        self.half_width = torch.tensor([0.35, 0.35])
        self.half_width_term = torch.tensor([0.35, 0.35])
        self.curvature_ahead = torch.zeros(2)
        self.laps = torch.zeros(2)
        self.episode_length_buf = torch.full((2,), 10.0)


def _band(env):
    """Run the speed_band preset once on ``env``."""
    from deepracer_genesis.envs.rewards import speed_band

    return speed_band(env)


def test_band_speed_value_plateau_taper_floor_and_zero():
    """r_speed is 1 on [v_lo, v_hi], tapers to the floor at v_cap, then 0."""
    from deepracer_genesis.envs.rewards import band_speed_value

    kw = {"v_lo": 1.5, "v_hi": 2.5, "v_cap": 3.0, "floor": 0.3}
    v = torch.tensor([0.0, 1.49, 1.5, 2.0, 2.5, 2.9, 3.0, 3.01])
    want = torch.tensor([0.0, 0.3 * 1.49 / 1.5, 1.0, 1.0, 1.0,
                         0.3 + 0.7 * (0.1 / 0.5), 0.3, 0.0])
    got = band_speed_value(v, **kw)
    assert torch.allclose(got, want, atol=1e-6), (got, want)
    assert got[1] < got[2] <= got[3] <= got[4]        # rise, then flat
    assert got[4] > got[5] > got[6] > got[7] == 0.0   # taper, then a hard zero


def test_band_speed_value_rejects_bad_edges():
    """The envelope must be ordered 0 < v_lo <= v_hi < v_cap."""
    import pytest

    from deepracer_genesis.envs.rewards import band_speed_value

    with pytest.raises(ValueError, match="v_lo"):
        band_speed_value(torch.tensor([1.0]), v_lo=2.5, v_hi=2.0, v_cap=3.0,
                         floor=0.3)
    with pytest.raises(ValueError, match="v_lo"):
        band_speed_value(torch.tensor([1.0]), v_lo=1.5, v_hi=2.5, v_cap=2.0,
                         floor=0.3)


def test_band_reward_is_exactly_the_weighted_sum():
    """The step reward is the six-term sum, on a hand-computable step."""
    env = _BandStubEnv()
    env.d_progress = torch.tensor([0.04, 0.0])       # v_ref * dt: progress = 1
    out = _band(env)
    # car 0: progress capped at 1, band 1 (plateau), centre 1
    assert out[0].item() == pytest.approx(1.0 + 0.5 + 0.3, abs=1e-6)
    # car 1: no progress, band floor 0.3 at v_cap, centred, straight
    assert out[1].item() == pytest.approx(0.5 * 0.3 + 0.3, abs=1e-6)


def test_band_progress_is_capped_per_metre():
    """Progress saturates at 1 per step: a longer step earns no more."""
    env = _BandStubEnv()
    env.d_progress = torch.full((2,), 0.04)          # exactly v_ref * dt
    at_ref = _band(env)
    env2 = _BandStubEnv()
    env2.d_progress = torch.full((2,), 0.40)         # 10x the reference step
    ten_x = _band(env2)
    base = 0.5 + 0.3                                 # band + centre, no progress
    assert at_ref[0].item() == pytest.approx(base + 1.0, abs=1e-6)
    assert ten_x[0].item() == pytest.approx(base + 1.0, abs=1e-6)


def test_band_grip_is_zero_below_the_threshold_and_positive_above():
    """v^2|kappa|/a_max <= 1 is free; above it the term is a penalty."""
    env = _BandStubEnv()
    v, a_max = 3.0, env.reward_params["a_max"]
    kappa_limit = a_max / v ** 2                     # exactly on the limit
    env.curvature_ahead = torch.full((2,), kappa_limit)
    free = _band(env)
    env2 = _BandStubEnv()
    env2.curvature_ahead = torch.full((2,), 2.0 * kappa_limit)
    tight = _band(env2)
    assert tight[1].item() - free[1].item() == pytest.approx(-1.0, abs=1e-5)
    assert free[1].item() == pytest.approx(_band(_BandStubEnv())[1].item(),
                                           abs=1e-6)


def test_band_lap_bonus_pays_once_per_clean_lap():
    """+w_lap on the step the count increments, and never twice for one lap."""
    env = _BandStubEnv()
    base = _band(env)[0].item()                      # history: laps = 0
    env.laps = torch.tensor([1.0, 0.0])
    on_lap = _band(env)[0].item()
    still = _band(env)[0].item()                     # same count: no new lap
    assert on_lap - base == pytest.approx(10.0, abs=1e-5)
    assert still == pytest.approx(base, abs=1e-5)


def test_band_lap_bonus_is_withheld_when_the_lap_ends_off_track():
    """A lap completed off the road is not clean: no bonus, and the exit is charged."""
    env = _BandStubEnv()
    _band(env)
    env.laps = torch.tensor([0.0, 1.0])              # car 1 crosses the line
    env.lateral = torch.tensor([0.0, 0.60])          # ... off the road
    out = _band(env)
    centre = float(torch.exp(torch.tensor(-(0.60 / 0.35) ** 2)))
    assert out[1].item() == pytest.approx(0.5 * 0.3 + 0.3 * centre - 10.0,
                                          abs=1e-5)
    # the same lap completed on track does pay
    env2 = _BandStubEnv()
    _band(env2)
    env2.laps = torch.tensor([0.0, 1.0])
    assert _band(env2)[1].item() == pytest.approx(0.5 * 0.3 + 0.3 + 10.0,
                                                  abs=1e-5)


def test_band_off_track_is_a_terminal_penalty_not_a_per_step_toll():
    """Off-track pays -w_off on the exit step; repeating the state pays again
    only because the step is still the exit — the penalty is the terminal
    event, not a scaled rate."""
    env = _BandStubEnv()
    env.lateral = torch.tensor([0.0, 0.60])
    out = _band(env)
    centre = float(torch.exp(torch.tensor(-(0.60 / 0.35) ** 2)))
    assert out[1].item() == pytest.approx(0.5 * 0.3 + 0.3 * centre - 10.0,
                                          abs=1e-5)
    assert out[0].item() == pytest.approx(0.5 + 0.3, abs=1e-6)


def test_band_jerk_term_charges_the_second_difference_and_spares_respawns():
    """|a_t - a_{t-1}| is charged once the speed ramps; a respawn step is free."""
    env = _BandStubEnv()
    env.v_forward = torch.tensor([2.0, 2.0])
    base = _band(env)[0].item()                      # history: v = 2, a = 0
    env.v_forward = torch.tensor([2.1, 2.1])         # a = 5 m/s^2
    ramp = _band(env)[0].item()
    env.v_forward = torch.tensor([2.2, 2.2])         # a still 5 m/s^2
    steady = _band(env)[0].item()
    assert ramp == pytest.approx(base - 0.05 * 5.0, abs=1e-5)
    assert steady == pytest.approx(base, abs=1e-5)   # constant a: no jerk

    # a row's first step after a respawn reports no jerk, however big the jump
    env2 = _BandStubEnv()
    env2.v_forward = torch.tensor([0.0, 0.0])
    _band(env2)
    env2.episode_length_buf = torch.ones(2)          # respawn step
    env2.v_forward = torch.tensor([2.0, 2.0])
    assert _band(env2)[0].item() == pytest.approx(0.5 + 0.3, abs=1e-5)


def test_band_every_constant_comes_from_reward_params():
    """No term hides a constant: dropping any param raises, zeroing any weight
    removes exactly that term."""
    import pytest

    from deepracer_genesis.envs.rewards import SPEED_BAND_DEFAULTS, speed_band

    for name in SPEED_BAND_DEFAULTS:
        env = _BandStubEnv()
        env.reward_params.pop(name)
        with pytest.raises(ValueError, match=name):
            speed_band(env)
    env = _BandStubEnv()
    env.v_forward = torch.tensor([2.0, 2.0])
    env.reward_params["w_band"] = 0.0
    assert _band(env)[0].item() == pytest.approx(0.3, abs=1e-6)   # centre only
    env.reward_params["w_centre"] = 0.0
    assert _band(env)[0].item() == pytest.approx(0.0, abs=1e-6)
    env.reward_params["w_prog"] = 0.0                        # still zero: no progress
    env.d_progress = torch.full((2,), 0.04)
    assert _band(env)[0].item() == pytest.approx(0.0, abs=1e-6)


def test_band_runs_verbatim_through_compute_reward_with_no_scales():
    """The preset IS the reward: an empty scales dict must be legal."""
    from deepracer_genesis.envs.mdp import compute_reward
    from deepracer_genesis.envs.rewards import speed_band

    env = _BandStubEnv()
    env.reward_terms = speed_band
    env.reward_scales = {}
    env.rew_buf = torch.zeros(2)
    env.episode_sums = {}
    compute_reward(env)
    assert "total" in env.episode_sums
    assert torch.allclose(env.rew_buf, speed_band(_BandStubEnv()))


def test_band_declares_its_reads():
    """The preset declares the signal names it reads (K.5 learnability check)."""
    from deepracer_genesis.envs.rewards import reward_reads, speed_band

    assert {"d_progress", "v_forward", "lateral", "half_width",
            "curvature_ahead", "off_track"} <= reward_reads(speed_band)
