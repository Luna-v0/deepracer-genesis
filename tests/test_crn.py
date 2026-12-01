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
