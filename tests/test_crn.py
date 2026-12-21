"""CRN scenario bank: determinism, versioning, hashing, replay contract."""

import json

import pytest
import torch

from deepracer_genesis.crn import (
    BANK_FILENAME,
    SCHEMA_VERSION,
    ScenarioBank,
    build_scenario_bank,
    policy_stream_seed,
)


class _FakeTrack:
    """Just enough MultiTrack surface for the bank builder."""

    def __init__(self, n_wps: int = 40, n_tracks: int = 1):
        self.names = [f"t{i}" for i in range(n_tracks)]
        self.n_wps_v = torch.full((n_tracks,), n_wps, dtype=torch.long)
        ang = torch.linspace(0, 6.28, n_wps)
        center = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)  # (W, 2)
        self.center = center.repeat(n_tracks, 1, 1)
        self.normal = torch.zeros(n_tracks, n_wps, 2)
        self.normal[..., 1] = 1.0
        self.track_yaw = ang.repeat(n_tracks, 1)


class _FakeEnv:
    """Minimal env stand-in: cfg + track geometry, nothing stepped."""

    def __init__(self, n_tracks: int = 1, **overrides):
        self.track = _FakeTrack(n_tracks=n_tracks)
        self.cfg = {
            "spawn": {"random_start": True, "random_direction": True,
                      "spawn_lateral_noise": 0.15, "spawn_yaw_noise": 0.3,
                      "spawn_height": 0.03},
            "rand": {"track_width_scale": (0.85, 1.15)},
            "action_dr": {"steer_asym_ratio_range": (0.6, 1.7),
                          "steer_asym_trim": 0.12,
                          "steer_asym_symmetric_frac": 0.2,
                          "latency_ms": (10.0, 40.0)},
        }
        self.cfg.update(overrides)


def test_same_seed_and_episode_reproduce_the_same_entry():
    env = _FakeEnv()
    a = build_scenario_bank(7, 8, env)
    b = build_scenario_bank(7, 8, env)
    assert a.digest() == b.digest()
    assert [e.__dict__ for e in a.entries] == [e.__dict__ for e in b.entries]


def test_different_seed_or_episode_changes_the_draws():
    env = _FakeEnv()
    a = build_scenario_bank(7, 8, env)
    c = build_scenario_bank(8, 8, env)
    assert a.digest() != c.digest()
    assert a.entries[0].pos_x != a.entries[1].pos_x or \
           a.entries[0].waypoint != a.entries[1].waypoint


def test_bank_is_versioned_and_bound_to_the_schema_version():
    env = _FakeEnv()
    bank = build_scenario_bank(3, 4, env)
    assert bank.version == SCHEMA_VERSION
    payload = bank.to_dict()
    assert payload["version"] == SCHEMA_VERSION


def test_save_load_round_trip_preserves_the_digest(tmp_path):
    env = _FakeEnv()
    bank = build_scenario_bank(11, 6, env)
    path = bank.save(str(tmp_path / BANK_FILENAME.format(seed=11)))
    back = ScenarioBank.load(path)
    assert back.digest() == bank.digest()
    assert back.entries[3].yaw == pytest.approx(bank.entries[3].yaw)


def test_load_refuses_an_unknown_schema_version(tmp_path):
    env = _FakeEnv()
    bank = build_scenario_bank(11, 2, env)
    payload = bank.to_dict()
    payload["version"] = SCHEMA_VERSION + 1
    path = tmp_path / "old.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="schema"):
        ScenarioBank.load(str(path))


def test_entries_are_json_safe():
    env = _FakeEnv()
    bank = build_scenario_bank(5, 3, env)
    json.dumps(bank.to_dict())          # must not raise on numpy scalars


def test_entry_wraps_by_ordinal():
    env = _FakeEnv()
    bank = build_scenario_bank(5, 4, env)
    assert bank.entry(0) is bank.entries[0]
    assert bank.entry(4) is bank.entries[0]
    assert bank.entry(6) is bank.entries[2]


def test_dr_vector_carries_the_active_knobs():
    env = _FakeEnv()
    bank = build_scenario_bank(5, 3, env)
    dr = bank.entries[0].dr
    assert 0.85 <= dr["track_width_scale"] <= 1.15
    assert 10.0 <= dr["latency_ms"] <= 40.0
    ratio = dr["steer_ratio"]
    assert ratio == 1.0 or 0.6 <= ratio <= 1.7


def test_multi_track_bank_pins_a_track_per_entry():
    env = _FakeEnv(n_tracks=3)
    bank = build_scenario_bank(5, 12, env)
    assert {e.track for e in bank.entries} <= {"t0", "t1", "t2"}
    assert all(e.track_index == int(e.track[1:]) for e in bank.entries)


def test_policy_stream_is_outside_the_env_key_space():
    assert policy_stream_seed(0) != 0
    assert policy_stream_seed(3) != policy_stream_seed(4)


def test_env_sig_records_the_knobs_that_shaped_the_draws():
    bank = build_scenario_bank(5, 2, _FakeEnv())
    assert bank.env_sig["spawn"]["random_direction"] is True
    assert bank.env_sig["steer_asym"]["trim"] == pytest.approx(0.12)


def test_run_rsl_records_persisted_bank(monkeypatch, tmp_path):
    from dataclasses import replace
    from pathlib import Path
    from unittest.mock import Mock

    from rsl_rl import runners

    from deepracer_genesis import experiment
    from deepracer_genesis.experiment import rsl_backend
    from deepracer_genesis.experiment.builder import Builder
    from deepracer_genesis.experiment.records import EvalRecord

    spec = (
        experiment.FeatureEnvironment(backend="cpu", num_envs=2)
        >> experiment.VectorPolicy(keys=("state",))
        >> experiment.PPO()
    ).build(seed=5)
    spec = replace(spec, crn=True, crn_episodes=4, total_env_steps=1,
                   eval_every_steps=0, eval=replace(spec.eval, charts=False))
    sim = _FakeEnv()
    sim.device = "cpu"
    sim.attach_scenarios = Mock()
    monkeypatch.setattr(Builder, "sim", lambda self: sim)
    monkeypatch.setattr(runners, "OnPolicyRunner", Mock())
    monkeypatch.setattr(rsl_backend, "learn", Mock())
    monkeypatch.setattr(rsl_backend, "_eval", Mock(return_value={}))
    monkeypatch.setattr(rsl_backend, "_onboard_feature_caps", Mock(return_value={}))
    monkeypatch.setattr(rsl_backend, "_log_track_scalars", Mock())
    monkeypatch.setattr(rsl_backend, "capture_provenance", Mock(return_value={}))
    monkeypatch.setattr(rsl_backend, "_MlflowTracker", Mock())
    rsl_backend.run_rsl(spec, root=str(tmp_path))
    path = Path(spec.run_dir(str(tmp_path))) / BANK_FILENAME.format(seed=spec.seed)
    bank = ScenarioBank.load(str(path))
    saved = EvalRecord.load(path.parent / "eval_record.json")
    assert saved.scenario_bank == {
        "hash": bank.digest(),
        "path": str(path),
        "version": SCHEMA_VERSION,
        "episodes": 4,
    }


def test_eval_rewinds_to_per_env_entries_and_full_guards():
    from deepracer_genesis.envs.base_env import DeepRacerEnv
    from deepracer_genesis.experiment.evaluator import evaluate_policy

    class Sim(_FakeEnv):
        num_envs = 2
        device = "cpu"
        dt = 1.0
        max_episode_length = torch.tensor([2, 4])
        reset_scenarios = DeepRacerEnv.reset_scenarios
        _scenario_batch = DeepRacerEnv._scenario_batch

        def reset_idx(self, ids):
            self.starts = self._scenario_batch(ids)
            self.age[ids] = 0

        def _post_physics(self, ids):
            self.progress[ids] = 0

        def get_observations(self):
            return self.progress

        def step(self, action):
            self.age += 1
            self.progress += 1
            done = self.age == self.max_episode_length
            self.step_info = {
                "progress_delta": torch.ones(2),
                "offtrack": torch.zeros(2, dtype=torch.bool),
                "flipped": torch.zeros(2, dtype=torch.bool),
                "time_out": done,
            }
            return None, action, done, {}

    sim = Sim()
    sim.track.total_len_env = torch.tensor([2, 4])
    sim.track.variant_idx = torch.zeros(2, dtype=torch.long)
    sim.scenarios = build_scenario_bank(7, 4, sim)
    for prior_age in (1, 7):
        sim.age = torch.full((2,), prior_age)
        sim.progress = torch.full((2,), 42.0)
        sim.scenario_ordinal = torch.full((2,), prior_age)
        metrics = evaluate_policy(sim, lambda td: {"action": td})
        assert [s.episode for s in sim.starts] == [0, 1]
        assert metrics["episode_rule"] == "first_per_env"
        assert metrics["mean_episode_s"] == 3
        assert metrics["mean_return"] == 3.5
        assert metrics["timeout_rate"] == 1
        assert metrics["mean_laps"] == 1
        assert sim.age.tolist() == [304, 304]


def test_multitrack_eval_offsets_match_fixed_track_tiles():
    from deepracer_genesis.envs.base_env import DeepRacerEnv

    sim = _FakeEnv(n_tracks=2)
    sim.device = "cpu"
    sim.scenarios = build_scenario_bank(7, 64, sim)
    sim.scenario_ordinal = torch.zeros(4, dtype=torch.long)
    sim.track.variant_idx = torch.tensor([1, 0, 1, 0])
    DeepRacerEnv.reset_scenarios(sim)
    batch = DeepRacerEnv._scenario_batch(sim, torch.arange(4))
    assert [s.track_index for s in batch] == [1, 0, 1, 0]
    assert len({s.episode for s in batch}) == 4
