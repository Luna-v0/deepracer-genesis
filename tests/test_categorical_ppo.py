"""Categorical PPO pieces: GAE, sampling, the update, and spec dispatch."""

import pytest
import torch
from tensordict import TensorDict

from deepracer_genesis.action_table import aws_style_table
from deepracer_genesis.algorithms.categorical_ppo import (
    CategoricalActorCritic,
    CategoricalPPOConfig,
    DiscretePolicy,
    _collect,
    _sample_with,
    _update,
    gae,
    run_categorical,
)


def test_gae_matches_a_hand_computed_case():
    rewards = torch.tensor([[1.0], [1.0]])
    values = torch.zeros(2, 1)
    dones = torch.zeros(2, 1, dtype=torch.bool)
    adv, ret = gae(rewards, values, dones, torch.zeros(1), gamma=1.0, lam=1.0)
    assert adv.flatten().tolist() == pytest.approx([2.0, 1.0])
    assert ret.flatten().tolist() == pytest.approx([2.0, 1.0])


def test_gae_stops_at_a_done():
    rewards = torch.tensor([[1.0], [1.0]])
    values = torch.zeros(2, 1)
    dones = torch.tensor([[False], [True]])
    adv, _ = gae(rewards, values, dones, torch.tensor([5.0]), 1.0, 1.0)
    # the second step is terminal: its bootstrap is dropped
    assert adv.flatten().tolist() == pytest.approx([2.0, 1.0])


def test_model_shapes_and_act():
    model = CategoricalActorCritic(obs_dim=12, num_actions=15, hidden=(32, 16))
    logits, value = model(torch.zeros(4, 12))
    assert logits.shape == (4, 15) and value.shape == (4,)
    idx, logp, ent, val = model.act(torch.zeros(4, 12), deterministic=True)
    assert idx.shape == (4,) and idx.dtype == torch.long
    assert logp.shape == (4,) and ent.shape == (4,) and val.shape == (4,)
    assert bool((ent > 0).all())


def test_sampling_follows_the_generator_and_the_distribution():
    logits = torch.tensor([[0.0, 10.0], [10.0, 0.0]])
    dist = torch.distributions.Categorical(logits=logits)
    g1 = torch.Generator().manual_seed(0)
    g2 = torch.Generator().manual_seed(0)
    assert _sample_with(dist, g1).tolist() == _sample_with(dist, g2).tolist()
    assert _sample_with(dist, torch.Generator().manual_seed(3)).tolist() == [1, 0]


def test_discrete_policy_writes_an_index_action():
    model = CategoricalActorCritic(8, 5, hidden=(16,))
    td = TensorDict({"state": torch.zeros(3, 8)}, batch_size=[3])
    out = DiscretePolicy(model)(td)
    assert out["action"].shape == (3,) and out["action"].dtype == torch.long
    assert int(out["action"].max()) < 5


def test_update_changes_parameters_and_stays_finite():
    torch.manual_seed(0)
    model = CategoricalActorCritic(6, 4, hidden=(16,))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    cfg = CategoricalPPOConfig(epochs=2, minibatches=2)
    T, N = 4, 3
    states = torch.randn(T, N, 6)
    with torch.no_grad():
        logits, values = model(states.reshape(-1, 6))
        dist = torch.distributions.Categorical(logits=logits)
        acts = dist.sample().reshape(T, N)
        logp = dist.log_prob(acts.reshape(-1)).reshape(T, N)
    adv = torch.randn(T, N)
    ret = torch.randn(T, N) + values.reshape(T, N)
    before = model.pi.weight.detach().clone()
    stats = _update(model, opt, cfg, states, acts, logp, adv, ret)
    assert not torch.equal(before, model.pi.weight)
    assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())
    assert stats["entropy"] > 0


def test_run_categorical_refuses_a_continuous_spec():
    from deepracer_genesis.experiment import FeatureEnvironment, PPO, VectorPolicy

    spec = (FeatureEnvironment(tracks=("reinvent_base",), num_envs=2)
            >> VectorPolicy() >> PPO()).build()
    with pytest.raises(ValueError, match="actions"):
        run_categorical(spec)


def test_discrete_spec_carries_the_normalized_table():
    from deepracer_genesis.experiment import FeatureEnvironment, PPO, VectorPolicy

    table = aws_style_table(5, (1.5, 1.85))
    spec = (FeatureEnvironment(tracks=("reinvent_base",), num_envs=2)
            >> VectorPolicy(actions=table) >> PPO()).build()
    assert len(spec.policy.actions) == len(table)
    for s, t in spec.policy.actions:
        assert -1.0 <= s <= 1.0 and -1.0 <= t <= 1.0


@pytest.mark.parametrize("reuse_buffer", [False, True])
@pytest.mark.parametrize("at_cap", [False, True])
def test_collect_bootstraps_only_truncations(reuse_buffer, at_cap):
    class Sim:
        # Timeout, lap success, off-track and a continuing episode.
        reward = torch.ones(4)
        step_count = 0

        def get_observations(self):
            return {"state": torch.full((4, 1), 4.0 + 10 * self.step_count)}

        def step(self, actions):
            self.step_count += 1
            if not reuse_buffer:
                self.reward = torch.empty(4)
            self.reward.fill_(self.step_count)
            if self.step_count == 1:
                done = torch.tensor([True, True, True, False])
                self.step_info = {
                    "success": torch.tensor([False, True, False, False]),
                    "offtrack": torch.tensor([False, False, True, False]),
                }
                extras = {"time_outs": torch.tensor([True, at_cap, at_cap, False])}
            else:
                done = torch.ones(4, dtype=torch.bool)
                extras = {}
            return self.get_observations(), self.reward, done, extras

    sim = Sim()
    model = CategoricalActorCritic(1, 2, hidden=())
    with torch.no_grad():
        model.v.weight.fill_(1)
    cfg = CategoricalPPOConfig(horizon=2, gamma=0.5, lam=1.0)
    _, _, _, values, rewards, dones, raw_sum = _collect(sim, model, cfg, None, "cpu")
    _, returns = gae(rewards, values, dones, torch.full((4,), 99.0), cfg.gamma, cfg.lam)
    # Timeout uses the pre-step V=4 exactly once. Only the live row sees step 2.
    assert returns[0].tolist() == [3.0, 1.0, 1.0, 2.0]
    assert returns[1].tolist() == [2.0] * 4
    assert sim.reward.tolist() == [2.0] * 4
    assert raw_sum.tolist() == [3.0] * 4
