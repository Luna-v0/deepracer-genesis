"""Sign conventions of the built-in reward terms (GPU-free stub env).

The convention in ``rewards.deepracer`` is that SIGNS LIVE IN THE TERMS and
``reward_scales`` stay positive. A 2026-08 bug had the ``off_track`` term
positive, so the default +2.0 scale *rewarded* edge-riding at 4x the
centered bonus — these tests pin every term's sign so that cannot recur.
"""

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
