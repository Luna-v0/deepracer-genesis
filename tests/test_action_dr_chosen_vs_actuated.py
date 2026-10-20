"""Action DR acts on the actuated command only (QUESTIONS 8d, 2026-10-20).

Action noise and the steering asymmetry used to be written into
``env.actions``, which the ``last_action`` feature, the ``action_rate`` /
``steering`` penalties and the timing queue's "issued" bookkeeping read, so the
policy was observed and penalised on the perturbed command instead of the one
it chose. The car's node only knows what it chose. The env now keeps the chosen
command in ``env.actions`` and drives the car with the actuated one,
``env.applied_actions``.

Small CPU sims, built the way test_timing_dr / test_steer_asymmetry build them.
"""

import torch

from deepracer_genesis.envs import mdp
from deepracer_genesis.experiment import (
    PPO,
    DomainRandomizationActions,
    FeatureEnvironment,
    VectorPolicy,
)
from deepracer_genesis.experiment.builder import Builder

#: the last_action[2] slot of the default feature vector (test_timing_dr reads it too)
LAST_ACTION = slice(6, 8)
#: large on purpose: a leak of the noise into the chosen command cannot hide
NOISE = {"steer_noise": 0.2, "speed_noise": 0.2}
#: a fixed 4x left/right gain ratio, no trim: g_L = 2, g_R = 0.5
ASYM = {"steer_asym_ratio_range": (4.0, 4.0), "steer_asym_trim": 0.0}
A1 = torch.tensor([[0.3, 0.5], [-0.4, 0.2], [0.1, -0.3], [-0.2, 0.6]])
A2 = torch.tensor([[-0.1, 0.4], [0.5, 0.1], [0.2, 0.0], [0.0, 0.7]])


def _sim(dr, **env_kw):
    torch.manual_seed(0)
    env = FeatureEnvironment(backend="cpu", num_envs=4, tracks=("reinvent_base",),
                             random_start=False, **env_kw)
    return Builder((env >> dr >> VectorPolicy(keys=("state",)) >> PPO())
                   .build(seed=0)).sim()


def _asym(sim, a):
    """The steering asymmetry applied to ``a`` with the sim's own draw."""
    out = a.clone()
    gain = torch.where(a[:, 0] > 0, sim._asym_g_l, sim._asym_g_r)
    out[:, 0] = (a[:, 0] * gain + sim._asym_b).clamp(-1.0, 1.0)
    return out


def _record_reward_terms(sim):
    seen = []
    terms_fn = sim.reward_terms

    def recorder(env):
        terms = terms_fn(env)
        seen.append({k: v.clone() for k, v in terms.items()})
        return terms

    sim.reward_terms = recorder
    return seen


# ------------------------------------------------------------- regression (8d)

def test_action_noise_last_action_observes_the_policy_output():
    sim = _sim(DomainRandomizationActions(**NOISE))
    obs, *_ = sim.step(A1.clone())
    assert torch.equal(sim.actions, A1)
    assert torch.equal(obs["state"][:, LAST_ACTION], A1)
    obs, *_ = sim.step(A2.clone())
    assert torch.equal(sim.actions, A2)
    assert torch.equal(obs["state"][:, LAST_ACTION], A2)
    # the actuator still gets the noised command
    assert not torch.allclose(sim.applied_actions, A2, atol=1e-3)


def test_action_noise_action_rate_is_computed_on_consecutive_chosen_actions():
    sim = _sim(DomainRandomizationActions(**NOISE))
    seen = _record_reward_terms(sim)
    sim.step(A1.clone())
    assert torch.equal(sim.last_actions, A1)
    sim.step(A2.clone())
    terms = seen[-1]
    expected = -((A2 - A1) ** 2).sum(dim=1) * sim.dt
    ref_dt = sim.cfg["reward"].get("action_rate_dt_ref")
    if ref_dt:
        expected = expected * (ref_dt / sim.dt) ** 2
    assert torch.allclose(terms["action_rate"], expected, rtol=0, atol=1e-7)
    # the steering penalties read the chosen steering too
    assert torch.allclose(terms["steering"], -A2[:, 0].abs() * sim.dt, rtol=0, atol=1e-7)
    assert torch.allclose(terms["steering_sq"], -A2[:, 0] ** 2 * sim.dt, rtol=0, atol=1e-7)


def test_steer_asymmetry_is_actuated_but_never_observed():
    sim = _sim(DomainRandomizationActions(**ASYM))
    obs, *_ = sim.step(A1.clone())
    assert torch.equal(sim.actions, A1)
    assert torch.equal(obs["state"][:, LAST_ACTION], A1)
    assert torch.allclose(sim.applied_actions, _asym(sim, A1), rtol=0, atol=1e-6)
    assert not torch.allclose(sim.applied_actions, A1, atol=1e-3)


def test_timing_queue_carries_the_actuated_command_and_features_the_chosen_one():
    # 30 ms latency < 50 ms period: the command lands within the same step
    sim = _sim(DomainRandomizationActions(latency_ms=(30.0, 30.0), **ASYM),
               control_dt_s=0.05)
    assert sim._timing is not None
    obs, *_ = sim.step(A1.clone())
    assert torch.equal(sim.actions, A1)
    assert torch.equal(obs["state"][:, LAST_ACTION], A1)
    assert torch.allclose(sim.applied_actions, _asym(sim, A1), rtol=0, atol=1e-6)


def test_legacy_delay_steps_observes_the_delayed_chosen_command_without_noise():
    """delay_steps keeps its documented legacy semantics (ADR 0005: the
    features read the delayed command); only the noise leaves env.actions."""
    sim = _sim(DomainRandomizationActions(delay_steps=1, **NOISE))
    sim.step(A1.clone())
    assert torch.equal(sim.actions, torch.zeros_like(A1))   # nothing chosen a step ago
    obs, *_ = sim.step(A2.clone())
    assert torch.equal(sim.actions, A1)
    assert torch.equal(obs["state"][:, LAST_ACTION], A1)
    assert not torch.allclose(sim.applied_actions, A1, atol=1e-3)   # noise still actuated


# ------------------------------------------------- the actuation is unchanged

def test_the_car_is_driven_with_the_actuated_command():
    sim = _sim(DomainRandomizationActions(**ASYM))
    calls = []
    drive = sim.car.drive

    def record(steer, speed):
        calls.append((steer.clone(), speed.clone()))
        return drive(steer, speed)

    sim.car.drive = record
    sim.step(A1.clone())
    assert len(calls) == 1
    steer, speed = mdp.map_command(sim, _asym(sim, A1))
    assert torch.allclose(calls[0][0], steer, rtol=0, atol=1e-6)
    assert torch.allclose(calls[0][1], speed, rtol=0, atol=1e-6)
    chosen_steer, _ = mdp.map_command(sim, A1)
    assert not torch.allclose(calls[0][0], chosen_steer, atol=1e-3)


def test_actuated_noise_draw_is_unchanged_by_the_fix():
    """Same RNG draws, same order as before the fix: for the same chosen
    actions the car gets the same command it got when the noise lived in
    env.actions, so physics rollouts are unchanged; only what the policy is
    shown and charged for changes."""
    sim = _sim(DomainRandomizationActions(**NOISE))
    torch.manual_seed(123)
    sim.step(A1.clone())
    torch.manual_seed(123)
    noise = torch.stack([torch.randn(4) * NOISE["steer_noise"],
                         torch.randn(4) * NOISE["speed_noise"]], dim=1)
    assert torch.equal(sim.applied_actions, (A1 + noise).clamp(-1.0, 1.0))


def test_reset_zeroes_the_actuated_command_of_respawned_envs():
    """Telemetry reads applied_actions after the step; a respawned env's row
    reads 0, as it did when applied_actions aliased env.actions."""
    sim = _sim(DomainRandomizationActions(**NOISE))
    sim.step(A1.clone())
    before = sim.applied_actions.clone()
    sim.reset_idx(torch.tensor([0]))
    assert torch.equal(sim.applied_actions[0], torch.zeros(2))
    assert torch.equal(sim.applied_actions[1:], before[1:])


def test_no_action_dr_keeps_one_tensor():
    sim = _sim(DomainRandomizationActions())
    sim.step(A1.clone())
    assert sim.applied_actions is sim.actions
    assert torch.equal(sim.actions, A1)


def test_dr_editor_action_noise_proof_reads_the_actuated_command():
    """The DR editor's has-effect check for steer/speed noise must look at the
    actuated command: the chosen one no longer moves with the noise."""
    from types import SimpleNamespace

    from deepracer_genesis.tools.dr_editor.knobs import get
    from deepracer_genesis.tools.dr_editor.prove import _prove_action
    from deepracer_genesis.tools.dr_editor.session import EditorSession

    sim = _sim(DomainRandomizationActions())
    session = SimpleNamespace(env=sim, num_envs=sim.num_envs)
    session.poke_action_dr = (lambda **kw: EditorSession.poke_action_dr(session, **kw))
    for name in ("steer_noise", "speed_noise"):
        (verdict,) = _prove_action(session, get(name), seed=0)
        assert verdict.passed, verdict
        assert sim.action_dr == {}          # the probe un-pokes the noise
