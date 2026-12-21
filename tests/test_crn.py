"""CRN scenario bank: determinism, versioning, hashing, replay contract."""

import json
import math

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
        assert [(s.env_slot, s.episode) for s in sim.starts] == [(0, 0), (1, 0)]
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
    assert len({(s.track, s.env_slot, s.episode) for s in batch}) == 4


def _distinct_fake_env(names, variant_idx, *, tiled: bool = False):
    """Build a multi-track fake env where each track has distinct geometry."""
    env = _FakeEnv(n_tracks=len(names))
    n_wps = 40
    ang = torch.linspace(0, 6.28, n_wps)
    centers = []
    for idx, name in enumerate(names):
        # Track-specific radius/offset keyed by name so geometry follows track.
        shift = float(sum(ord(ch) for ch in name) % 17) + 2.0
        c = torch.stack([torch.cos(ang) + shift, torch.sin(ang) - shift], dim=-1)
        centers.append(c)
    env.track.names = list(names)
    env.track.n_wps_v = torch.full((len(names),), n_wps, dtype=torch.long)
    env.track.tracks = [
        type("T", (), {"name": n, "center": c.clone()})()
        for n, c in zip(names, centers)
    ]
    env.track.variant_offset = (
        torch.tensor([[100.0 * i, 0.0] for i in range(len(names))])
        if tiled else torch.zeros(len(names), 2)
    )
    env.track.center = torch.stack([
        c + env.track.variant_offset[i] for i, c in enumerate(centers)
    ])
    env.track.variant_idx = torch.tensor(variant_idx, dtype=torch.long)
    env.num_envs = len(variant_idx)
    env.device = "cpu"
    env.scenario_ordinal = torch.zeros(len(variant_idx), dtype=torch.long)
    return env


def test_restarts_advance_each_env_independently_even_when_bank_equals_num_envs():
    """With episodes == num_envs, restarts never replay neighbor or repeat k=0."""
    from deepracer_genesis.envs.base_env import DeepRacerEnv

    sim = _distinct_fake_env(["Monaco"], [0, 0, 0, 0])
    bank = build_scenario_bank(7, 4, sim)
    DeepRacerEnv.attach_scenarios(sim, bank)

    k0 = DeepRacerEnv._scenario_batch(sim, torch.arange(4))
    k1 = DeepRacerEnv._scenario_batch(sim, torch.arange(4))
    poses_k0 = [(s.waypoint, s.pos_x, s.pos_y, s.yaw, s.direction) for s in k0]
    poses_k1 = [(s.waypoint, s.pos_x, s.pos_y, s.yaw, s.direction) for s in k1]
    assert len(set(poses_k0)) == 4
    assert len(set(poses_k1)) == 4
    # Env i on k=1 must not replay env i+1's k=0 or repeat its own k=0.
    assert set(poses_k0).isdisjoint(set(poses_k1))

    # Partial resets on env 0 must not shift env 1's k=1 scenario.
    DeepRacerEnv.reset_scenarios(sim)
    DeepRacerEnv._scenario_batch(sim, torch.arange(4))  # k=0 all
    for _ in range(5):
        DeepRacerEnv._scenario_batch(sim, torch.tensor([0]))  # env 0 crashes 5x
    env1_k1 = DeepRacerEnv._scenario_batch(sim, torch.tensor([1]))[0]
    assert (env1_k1.waypoint, env1_k1.pos_x, env1_k1.pos_y, env1_k1.yaw,
            env1_k1.direction) == poses_k1[1]


def test_multitrack_restarts_stay_on_own_track_and_match_single_track():
    """The k-th episode of env i on track T is invariant to other tracks and tiling."""
    from deepracer_genesis.envs.base_env import DeepRacerEnv

    single = _distinct_fake_env(["Singapore"], [0, 0], tiled=False)
    pair = _distinct_fake_env(["Monaco", "Singapore"], [0, 0, 1, 1], tiled=True)
    reversed_pair = _distinct_fake_env(["Singapore", "Monaco"], [0, 0, 1, 1], tiled=True)

    for sim in (single, pair, reversed_pair):
        bank = build_scenario_bank(13, 4, sim)
        DeepRacerEnv.attach_scenarios(sim, bank)

    for k in range(3):
        b_single = DeepRacerEnv._scenario_batch(single, torch.arange(2))
        b_pair = DeepRacerEnv._scenario_batch(pair, torch.arange(4))
        b_rev = DeepRacerEnv._scenario_batch(reversed_pair, torch.arange(4))
        assert [s.track for s in b_pair] == ["Monaco", "Monaco", "Singapore", "Singapore"]
        assert [s.track for s in b_rev] == ["Singapore", "Singapore", "Monaco", "Monaco"]
        for slot in range(2):
            s_one = b_single[slot]
            s_two = b_pair[2 + slot]
            s_rev = b_rev[slot]
            key_one = (s_one.track, s_one.waypoint, s_one.pos_x, s_one.pos_y,
                       s_one.yaw, s_one.direction, s_one.dr)
            key_two = (s_two.track, s_two.waypoint, s_two.pos_x, s_two.pos_y,
                       s_two.yaw, s_two.direction, s_two.dr)
            key_rev = (s_rev.track, s_rev.waypoint, s_rev.pos_x, s_rev.pos_y,
                       s_rev.yaw, s_rev.direction, s_rev.dr)
            assert key_one == key_two == key_rev


def test_old_v1_saved_bank_is_refused_with_clear_message(tmp_path):
    """Legacy v1 JSON banks (mixed tracks, no env_slot) are refused cleanly."""
    v1_payload = {
        "version": 1,
        "seed": 503057950,
        "episodes": 2,
        "tracks": ["TrackA", "TrackB"],
        "env_sig": {},
        "entries": [
            {"episode": 0, "track": "TrackB", "track_index": 1, "waypoint": 5,
             "pos_x": 101.0, "pos_y": 2.0, "yaw": 0.5, "direction": 1,
             "dr": {"track_width_scale": 1.0}},
            {"episode": 1, "track": "TrackA", "track_index": 0, "waypoint": 8,
             "pos_x": 1.0, "pos_y": 2.0, "yaw": 0.1, "direction": -1,
             "dr": {"track_width_scale": 1.0}},
        ],
    }
    path = tmp_path / "scenarios_v1.json"
    path.write_text(json.dumps(v1_payload))
    with pytest.raises(ValueError, match="v1"):
        ScenarioBank.load(str(path))


def test_attach_scenarios_refuses_bank_missing_env_track():
    from deepracer_genesis.envs.base_env import DeepRacerEnv

    sim_a = _distinct_fake_env(["Monaco"], [0, 0])
    sim_b = _distinct_fake_env(["Singapore"], [0, 0])
    bank_a = build_scenario_bank(5, 4, sim_a)
    with pytest.raises(ValueError, match="Singapore"):
        DeepRacerEnv.attach_scenarios(sim_b, bank_a)


def test_actuation_timing_rewinds_and_is_independent_of_prior_draws():
    from deepracer_genesis.randomization.actuation_timing import ActuationTiming

    def rollout(t):
        t.reset(torch.arange(4), latency_ms=torch.tensor([10.0, 30.0, 50.0, 70.0]))
        out = []
        for step in range(15):
            t.issue(torch.full((4, 2), float(step + 1) / 15.0))
            out.append(torch.stack([t.advance(), t.advance()]))
        return torch.stack(out)

    t = ActuationTiming(4, latency_ms=(10.0, 90.0), jitter_ms=15.0, drop=0.25,
                        sim_dt=0.01, decimation=2, device="cpu", seed=9)
    t.rewind(42)
    first = rollout(t)
    # Advance arbitrarily (simulating variable training length).
    for _ in range(37):
        t.issue(torch.zeros(4, 2))
        t.advance()
        t.advance()
    t.rewind(42)
    second = rollout(t)
    assert torch.equal(first, second)


def test_frame_latency_and_camera_stall_rewind_independent_of_global_rng():
    from deepracer_genesis.randomization.latency import CameraStall, FrameLatency

    fl = FrameLatency(4, latency=1, drop=0.5, device="cpu")
    cs = CameraStall(4, p_per_s=8.0, dur_lo=0.1, dur_hi=0.3, dt=0.05, device="cpu")
    frames = [torch.full((4, 3, 2, 2), float(t)) for t in range(12)]

    torch.manual_seed(111)
    fl.rewind(77)
    cs.rewind(88)
    out1 = [cs.advance(fl.advance(f)) for f in frames]

    # Pollute global RNG and advance differently.
    torch.manual_seed(999)
    _ = torch.rand(500)
    fl.advance(frames[0])
    cs.advance(frames[0])

    fl.rewind(77)
    cs.rewind(88)
    out2 = [cs.advance(fl.advance(f)) for f in frames]
    assert all(torch.equal(a, b) for a, b in zip(out1, out2))


def test_crn_off_rng_draws_stay_bit_identical_for_action_obs_and_camera_dr():
    from deepracer_genesis.randomization.image_aug import apply_image_aug
    from deepracer_genesis.randomization.latency import CameraStall, FrameLatency
    from deepracer_genesis.randomization.visual import (
        add_pixel_noise,
        sample_world_color,
    )

    aug = {"brightness": (0.7, 1.3), "contrast": (0.8, 1.2), "noise": 0.05,
           "cutout": 0.5, "blur": 1.0}
    img = torch.full((2, 3, 8, 8), 0.5)

    # With generator=None (CRN off), global torch.manual_seed reproduces identically.
    def run_all():
        torch.manual_seed(1234)
        fl = FrameLatency(2, latency=1, drop=0.5, device="cpu")
        cs = CameraStall(2, p_per_s=5.0, dur_lo=0.1, dur_hi=0.2, dt=0.05, device="cpu")
        a = apply_image_aug(img, aug)
        b = add_pixel_noise(a, 0.03)
        c, d = sample_world_color(2, 0.5, "cpu")
        e = cs.advance(fl.advance(b))
        return a, b, c, d, e

    r1 = run_all()
    r2 = run_all()
    assert all(torch.equal(x, y) for x, y in zip(r1, r2))

    # With explicit generator (CRN on), global RNG pollution does not shift draws.
    torch.manual_seed(1)
    g1 = torch.Generator().manual_seed(55)
    o1 = apply_image_aug(img, aug, generator=g1)
    torch.manual_seed(9999)
    _ = torch.rand(100)
    g2 = torch.Generator().manual_seed(55)
    o2 = apply_image_aug(img, aug, generator=g2)
    assert torch.equal(o1, o2)


def test_holdout_eval_reseeds_per_track_independent_of_rng_and_track_list(monkeypatch):
    from deepracer_genesis.experiment import evaluator as ev

    recorded = {}

    def fake_factory(track):
        return (track, torch.rand(4).tolist())

    def fake_eval(sim, actor, **kw):
        track, build_draws = sim
        recorded[track] = (build_draws, torch.rand(4).tolist())
        return {"episodes": 4}

    monkeypatch.setattr(ev, "evaluate_policy", fake_eval)

    # Pollute RNG differently and evaluate two tracks vs one track alone.
    torch.manual_seed(1)
    ev.evaluate_on_tracks(object(), ["TrackA", "TrackB"],
                          sim_factory=fake_factory, eval_seed=42)
    from_pair = recorded["TrackB"]

    torch.manual_seed(999999)
    _ = torch.rand(12345)
    recorded.clear()
    ev.evaluate_on_tracks(object(), ["TrackB"],
                          sim_factory=fake_factory, eval_seed=42)
    from_single = recorded["TrackB"]

    assert from_pair == from_single


def test_eval_seed_hash_exempt_when_none_and_wired_in_holdout(monkeypatch):
    from deepracer_genesis.experiment import (
        PPO,
        Evaluation,
        FeatureEnvironment,
        VectorPolicy,
    )
    from deepracer_genesis.experiment import evaluator as ev
    from deepracer_genesis.experiment.rsl_backend import _holdout_eval

    base = (FeatureEnvironment(num_envs=4, backend="cpu")
            >> VectorPolicy() >> PPO()
            >> Evaluation(real_tracks=("reinvent_base",))).build(seed=0)
    assert base.id() == "7152a5cfabcd"
    assert base.eval.eval_seed is None

    seeded = (FeatureEnvironment(num_envs=4, backend="cpu")
              >> VectorPolicy() >> PPO()
              >> Evaluation(real_tracks=("reinvent_base",), eval_seed=42)).build(seed=0)
    assert seeded.id() != base.id()
    assert seeded.eval.eval_seed == 42

    captured = {}

    def fake_on_tracks(actor, tracks, **kw):
        captured.update(kw)
        return {}

    monkeypatch.setattr(ev, "evaluate_on_tracks", fake_on_tracks)
    _holdout_eval(seeded, lambda td: td, None, "/tmp", 100)
    assert captured["eval_seed"] == 42
    assert captured["scenarios_seed"] is None  # crn=False

    seeded_crn = (FeatureEnvironment(num_envs=4, backend="cpu")
                  >> VectorPolicy() >> PPO()
                  >> Evaluation(real_tracks=("reinvent_base",), eval_seed=42)).build(seed=7)
    from dataclasses import replace
    seeded_crn = replace(seeded_crn, crn=True)
    captured.clear()
    _holdout_eval(seeded_crn, lambda td: td, None, "/tmp", 100)
    assert captured["eval_seed"] == 42
    assert captured["scenarios_seed"] == 42


def test_run_distill_wires_crn_bank_for_in_loop_and_final_eval(monkeypatch, tmp_path):
    from dataclasses import replace
    from pathlib import Path
    from unittest.mock import Mock

    from rsl_rl import runners

    from deepracer_genesis import experiment
    from deepracer_genesis.experiment import rsl_backend
    from deepracer_genesis.experiment.builder import Builder
    from deepracer_genesis.experiment.records import EvalRecord

    spec = (
        experiment.CameraEnvironment(backend="cpu", num_envs=2)
        >> experiment.AsymmetricCameraPolicy()
        >> experiment.PPO()
    ).build(seed=5)
    spec = replace(spec, crn=True, crn_episodes=4, total_env_steps=48,
                   eval_every_steps=48, eval=replace(spec.eval, charts=False))
    sim = _distinct_fake_env(["reinvent_base"], [0, 0])
    sim.attach_scenarios = Mock()
    sim.get_observations = lambda: {"state": torch.zeros(2, 10)}
    runner_inst = Mock()
    runner_inst.alg.teacher_loaded = True
    runner_inst.alg.teacher.obs_normalizer = None
    eval_banks = []

    def fake_eval(s, policy, **kw):
        eval_banks.append(kw.get("scenarios"))
        return {"completion_rate": 0.5}

    monkeypatch.setattr(Builder, "sim", lambda self: sim)
    monkeypatch.setattr(runners, "DistillationRunner", Mock(return_value=runner_inst))
    monkeypatch.setattr(rsl_backend, "learn", Mock())
    monkeypatch.setattr(rsl_backend, "_eval", fake_eval)
    monkeypatch.setattr(rsl_backend, "_holdout_eval", Mock(return_value={}))
    monkeypatch.setattr(rsl_backend, "_onboard_feature_caps", Mock(return_value={}))
    monkeypatch.setattr(rsl_backend, "capture_provenance", Mock(return_value={}))
    monkeypatch.setattr(rsl_backend, "_MlflowTracker", Mock())

    rsl_backend.run_distill(spec, teacher_ckpt="fake.pt", root=str(tmp_path))

    path = Path(spec.run_dir(str(tmp_path))) / BANK_FILENAME.format(seed=spec.seed)
    bank = ScenarioBank.load(str(path))
    saved = EvalRecord.load(path.parent / "eval_record.json")
    assert saved.scenario_bank == {
        "hash": bank.digest(),
        "path": str(path),
        "version": SCHEMA_VERSION,
        "episodes": 4,
    }
    assert len(eval_banks) == 2  # periodic + final
    assert all(b is not None and b.digest() == bank.digest() for b in eval_banks)
    assert sim.attach_scenarios.called


def test_real_cpu_multitrack_crn_no_teleport_and_deterministic_eval():
    """End-to-end CPU sim: multitrack CRN stays on track and rewinds all eval RNG."""
    from dataclasses import replace

    from deepracer_genesis.experiment import (
        PPO,
        DomainRandomizationActions,
        FeatureEnvironment,
        VectorPolicy,
    )
    from deepracer_genesis.experiment.builder import Builder
    from deepracer_genesis.experiment.evaluator import evaluate_policy

    def build_sim(tracks, num_envs, seed):
        spec = (
            FeatureEnvironment(backend="cpu", tracks=tracks, num_envs=num_envs,
                               episode_length_s=0.4)
            >> DomainRandomizationActions(
                steer_noise=0.05, speed_noise=0.05,
                steer_asym_ratio_range=(0.7, 1.4), steer_asym_trim=0.1,
                latency_ms=(20.0, 60.0), latency_jitter_ms=10.0,
                decision_drop=0.1,
            )
            >> VectorPolicy() >> PPO()
        ).build(seed=seed)
        spec = replace(spec, crn=True)
        return Builder(spec).sim()

    sim_pair = build_sim(("Monaco", "Singapore"), num_envs=4, seed=1)
    bank_pair = build_scenario_bank(42, 4, sim_pair)
    sim_pair.attach_scenarios(bank_pair)

    def zero_actor(td):
        return td.set("action", torch.zeros(td.batch_size[0], 2))

    # Step 1 with zero action: NO env may crash off-track due to track teleport.
    sim_pair.reset_scenarios()
    sim_pair.reset_idx(torch.arange(4))
    sim_pair._post_physics(torch.arange(4))
    _, _, dones, _ = sim_pair.step(torch.zeros(4, 2))
    assert not bool(sim_pair.step_info["offtrack"].any()), (
        f"multi-track CRN teleported an env off-track: {sim_pair.step_info['offtrack']}"
    )
    assert not bool(dones.any())

    # Two evals separated by arbitrary stepping + global RNG pollution match bit-for-bit.
    torch.manual_seed(1)
    log1 = []
    m1 = evaluate_policy(sim_pair, zero_actor, steps=45, scenarios=bank_pair,
                         episode_log=log1)
    for _ in range(13):
        sim_pair.step(torch.rand(4, 2) * 2 - 1)
    torch.manual_seed(99999)
    log2 = []
    m2 = evaluate_policy(sim_pair, zero_actor, steps=45, scenarios=bank_pair,
                         episode_log=log2)
    assert set(m1) == set(m2)
    for k in m1:
        v1, v2 = m1[k], m2[k]
        if isinstance(v1, float) and math.isnan(v1):
            assert isinstance(v2, float) and math.isnan(v2)
        else:
            assert v1 == v2, f"metric {k!r} differed: {v1!r} vs {v2!r}"
    assert log1 == log2

    # Single-track Singapore bank gives identical k=0 and k=1 spawns as pair bank.
    sim_sg = build_sim(("Singapore",), num_envs=2, seed=99)
    bank_sg = build_scenario_bank(42, 4, sim_sg)
    for slot in range(2):
        for k in range(3):
            s_pair = bank_pair.scenario("Singapore", slot, k, track_geom=sim_pair.track)
            s_sg = bank_sg.scenario("Singapore", slot, k, track_geom=sim_sg.track)
            assert (s_pair.waypoint, s_pair.pos_x, s_pair.pos_y, s_pair.yaw,
                    s_pair.direction, s_pair.dr) == (
                s_sg.waypoint, s_sg.pos_x, s_sg.pos_y, s_sg.yaw,
                s_sg.direction, s_sg.dr,
            )


def test_real_cpu_multitrack_camera_crn_tiling_and_obs_rng_rewind():
    """End-to-end CPU camera sim: tiled multitrack CRN stays on tile and rewinds DR."""
    from dataclasses import replace

    from deepracer_genesis.experiment import (
        PPO,
        AsymmetricCameraPolicy,
        CameraEnvironment,
        DomainRandomizationCamera,
        DomainRandomizationTrackAppearance,
    )
    from deepracer_genesis.experiment.builder import Builder
    from deepracer_genesis.experiment.evaluator import evaluate_policy

    spec = (
        CameraEnvironment(
            backend="cpu",
            tracks=("Monaco", "Singapore"),
            num_envs=4,
            resolution=(32, 24),
            frame_stack=2,
            episode_length_s=0.3,
        )
        >> DomainRandomizationTrackAppearance(strength=0.4)
        >> DomainRandomizationCamera(
            latency_steps=1,
            frame_drop=0.4,
            camera_stall_p=4.0,
            camera_stall_dur=(0.1, 0.2),
            brightness=(0.7, 1.3),
            noise=0.04,
            pixel_noise=0.03,
        )
        >> AsymmetricCameraPolicy()
        >> PPO()
    ).build(seed=3)
    spec = replace(spec, crn=True)
    sim = Builder(spec).sim()
    assert torch.any(sim.track.variant_offset != 0), "camera multitrack should be tiled"

    bank = build_scenario_bank(77, 4, sim)
    # Banked coordinates must be track-local (un-tiled); reset_idx adds tile offset.
    sg_entry = bank.scenario("Singapore", 0, 0)
    assert abs(sg_entry.pos_x) < 50.0 and abs(sg_entry.pos_y) < 50.0

    frames_1: list[torch.Tensor] = []
    frames_2: list[torch.Tensor] = []

    def recording_actor(buf):
        def _act(td):
            buf.append(td["camera"].clone())
            return td.set("action", torch.zeros(td.batch_size[0], 2))
        return _act

    torch.manual_seed(1)
    m1 = evaluate_policy(sim, recording_actor(frames_1), steps=10, scenarios=bank)
    assert m1["halts"] == 0, f"tiled camera CRN halted on zero action: {m1}"

    # Advance arbitrarily and pollute global RNG before re-evaluating.
    for _ in range(7):
        sim.step(torch.rand(4, 2) * 2 - 1)
    torch.manual_seed(88888)
    _ = torch.rand(500)

    m2 = evaluate_policy(sim, recording_actor(frames_2), steps=10, scenarios=bank)
    assert len(frames_1) == len(frames_2) == 10
    assert all(torch.equal(a, b) for a, b in zip(frames_1, frames_2))
    for k in m1:
        v1, v2 = m1[k], m2[k]
        if isinstance(v1, float) and math.isnan(v1):
            assert isinstance(v2, float) and math.isnan(v2)
        else:
            assert v1 == v2, f"camera metric {k!r} differed: {v1!r} vs {v2!r}"


def test_saved_v2_bank_replays_beyond_materialized_prefix_and_rejects_bad_json(tmp_path):
    sim = _distinct_fake_env(["Monaco", "Singapore"], [0, 0, 1, 1], tiled=True)
    bank = build_scenario_bank(19, 2, sim)
    path = bank.save(str(tmp_path / "bank_v2.json"))
    loaded = ScenarioBank.load(path)
    # k=5 is past the materialized 2 entries/track; must match live generation.
    live = bank.scenario("Singapore", 1, 5, track_geom=sim.track)
    from_disk = loaded.scenario("Singapore", 1, 5, track_geom=sim.track)
    assert live == from_disk

    # Malformed v2 payload missing env_slot is rejected clearly.
    bad = loaded.to_dict()
    del bad["entries"][0]["env_slot"]
    bad_path = tmp_path / "bad_v2.json"
    bad_path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="env_slot"):
        ScenarioBank.load(str(bad_path))


def test_run_rsl_decoupled_eval_seed_restores_train_bank_after_periodic_eval(
    monkeypatch, tmp_path
):
    from dataclasses import replace
    from pathlib import Path
    from unittest.mock import Mock

    from rsl_rl import runners

    from deepracer_genesis import experiment
    from deepracer_genesis.envs.base_env import DeepRacerEnv
    from deepracer_genesis.experiment import rsl_backend
    from deepracer_genesis.experiment.builder import Builder
    from deepracer_genesis.experiment.records import EvalRecord

    spec = (
        experiment.FeatureEnvironment(backend="cpu", num_envs=2)
        >> experiment.VectorPolicy(keys=("state",))
        >> experiment.PPO()
        >> experiment.Evaluation(charts=False, eval_seed=42)
    ).build(seed=5)
    spec = replace(spec, crn=True, crn_episodes=4, total_env_steps=96,
                   eval_every_steps=48)
    sim = _distinct_fake_env(["reinvent_base"], [0, 0])
    sim.attach_scenarios = DeepRacerEnv.attach_scenarios.__get__(sim)
    sim.reset_scenarios = DeepRacerEnv.reset_scenarios.__get__(sim)

    seen_eval_seeds = []
    seen_train_ordinals = []

    def fake_learn(runner, **kw):
        seen_train_ordinals.append((sim.scenarios.seed, sim.scenario_ordinal.tolist()))
        sim.scenario_ordinal += 3  # pretend training consumed 3 episodes per env

    def fake_eval(s, policy, **kw):
        bank = kw.get("scenarios")
        seen_eval_seeds.append(bank.seed if bank is not None else None)
        s.attach_scenarios(bank)
        s.reset_scenarios()
        s.scenario_ordinal += 1
        return {"completion_rate": 0.5}

    monkeypatch.setattr(Builder, "sim", lambda self: sim)
    monkeypatch.setattr(runners, "OnPolicyRunner", Mock())
    monkeypatch.setattr(rsl_backend, "learn", fake_learn)
    monkeypatch.setattr(rsl_backend, "_eval", fake_eval)
    monkeypatch.setattr(rsl_backend, "_onboard_feature_caps", Mock(return_value={}))
    monkeypatch.setattr(rsl_backend, "_log_track_scalars", Mock())
    monkeypatch.setattr(rsl_backend, "capture_provenance", Mock(return_value={}))
    monkeypatch.setattr(rsl_backend, "_MlflowTracker", Mock())

    rsl_backend.run_rsl(spec, root=str(tmp_path))

    # Training stayed on seed 5 and resumed at ordinal 3 after periodic eval.
    assert seen_train_ordinals == [(5, [0, 0]), (5, [3, 3])]
    # Periodic (2x) + final (1x) eval all used eval_seed=42.
    assert seen_eval_seeds == [42, 42, 42]
    path = Path(spec.run_dir(str(tmp_path))) / BANK_FILENAME.format(seed=42)
    saved = EvalRecord.load(path.parent / "eval_record.json")
    assert saved.scenario_bank["hash"] == ScenarioBank.load(str(path)).digest()


def test_eval_seed_validation_and_record_round_trip():
    from deepracer_genesis.deploy.onnx import spec_from_record
    from deepracer_genesis.experiment import (
        EvalConfig,
        Evaluation,
        FeatureEnvironment,
        VectorPolicy,
    )

    with pytest.raises(TypeError, match="eval_seed"):
        EvalConfig(eval_seed=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="eval_seed"):
        EvalConfig(eval_seed="42")  # type: ignore[arg-type]

    spec = (
        FeatureEnvironment(num_envs=2, backend="cpu")
        >> VectorPolicy()
        >> Evaluation(eval_seed=42)
    ).build(seed=3)
    rec = {"spec": spec.to_dict(), "spec_id": spec.id(), "seed": spec.seed,
           "group": None, "variant": None}
    back = spec_from_record(rec)
    assert back.eval.eval_seed == 42
    assert back.id() == spec.id()


def test_crn_steer_curve_and_drive_dr_are_per_episode_and_off_preserves_bank(tmp_path):
    """Curve and drive DR draws belong to (seed, track, slot, k); off = unchanged."""
    base_env = _FakeEnv()
    assert (
        build_scenario_bank(7, 8, base_env).digest()
        == "43e226f90fd57b1d7437ddcd54041682cf51c1191198a8d4b5acac32cbe2a7b0"
    )
    base_bank = build_scenario_bank(7, 4, base_env)
    assert "steer_curve_dr" not in base_bank.env_sig
    assert "throttle_mps_per_unit" not in base_bank.env_sig
    assert "throttle_deadband_range" not in base_bank.env_sig
    for key in (
        "steer_curve_left_gain",
        "steer_curve_right_gain",
        "steer_curve_offset_deg",
        "throttle_mps",
        "throttle_deadband",
    ):
        assert key not in base_bank.entries[0].dr

    ad = {
        "steer_curve": ((-1.0, -13.7), (0.0, -4.7), (1.0, 17.8)),
        "steer_curve_left_gain": (0.8, 1.2),
        "steer_curve_right_gain": (0.85, 1.15),
        "steer_curve_offset_deg": (-3.0, 6.0),
        "throttle_scale": 0.45,
        "throttle_mps_per_unit": (1.7, 2.7),
        "throttle_deadband_range": (0.30, 0.40),
    }
    env_single = _distinct_fake_env(["Singapore"], [0, 0])
    env_single.cfg["action_dr"] = dict(ad)
    env_pair = _distinct_fake_env(["Monaco", "Singapore"], [0, 1, 0, 1])
    env_pair.cfg["action_dr"] = dict(ad)

    bank_single = build_scenario_bank(19, 4, env_single)
    bank_pair = build_scenario_bank(19, 4, env_pair)
    path = bank_pair.save(str(tmp_path / BANK_FILENAME.format(seed=19)))
    reloaded = ScenarioBank.load(path)
    assert reloaded.digest() == bank_pair.digest()

    for slot in range(2):
        for k in range(4):
            s1 = bank_single.scenario("Singapore", slot, k, track_geom=env_single.track)
            s2 = reloaded.scenario("Singapore", slot, k, track_geom=env_pair.track)
            assert s1.dr == s2.dr
            assert 0.8 <= s1.dr["steer_curve_left_gain"] <= 1.2
            assert 0.85 <= s1.dr["steer_curve_right_gain"] <= 1.15
            assert -3.0 <= s1.dr["steer_curve_offset_deg"] <= 6.0
            assert 1.7 <= s1.dr["throttle_mps"] <= 2.7
            assert 0.30 <= s1.dr["throttle_deadband"] <= 0.40

    # Same track, different slot or restart gives a different car
    s00 = bank_single.scenario("Singapore", 0, 0, track_geom=env_single.track)
    s10 = bank_single.scenario("Singapore", 1, 0, track_geom=env_single.track)
    s01 = bank_single.scenario("Singapore", 0, 1, track_geom=env_single.track)
    assert s00.dr["steer_curve_left_gain"] != s10.dr["steer_curve_left_gain"]
    assert s00.dr["steer_curve_left_gain"] != s01.dr["steer_curve_left_gain"]


def test_live_cpu_sim_replays_crn_curve_and_drive_car_draws():
    from dataclasses import replace

    from deepracer_genesis.experiment import (
        PPO,
        DomainRandomizationActions,
        FeatureEnvironment,
        VectorPolicy,
    )
    from deepracer_genesis.experiment.builder import Builder

    curve = ((-1.0, -13.7), (0.0, -4.7), (1.0, 17.8))
    spec = (
        FeatureEnvironment(backend="cpu", tracks=("reinvent_base",), num_envs=4)
        >> DomainRandomizationActions(
            steer_curve=curve,
            steer_curve_left_gain=(0.8, 1.2),
            steer_curve_right_gain=(0.8, 1.2),
            steer_curve_offset_deg=(-3.0, 6.0),
            throttle_scale=0.45,
            throttle_mps_per_unit=(1.7, 2.7),
            throttle_deadband_range=(0.30, 0.40),
        )
        >> VectorPolicy()
        >> PPO()
    ).build(seed=3)
    sim = Builder(replace(spec, crn=True)).sim()
    bank = build_scenario_bank(13, 4, sim)
    sim.attach_scenarios(bank)
    sim.reset_scenarios()
    sim.reset_idx(torch.arange(4))

    expected = [bank.scenario("reinvent_base", i, 0, track_geom=sim.track).dr
                for i in range(4)]
    assert torch.allclose(
        sim._steer_curve_g_l,
        torch.tensor([d["steer_curve_left_gain"] for d in expected]),
    )
    assert torch.allclose(
        sim._steer_curve_g_r,
        torch.tensor([d["steer_curve_right_gain"] for d in expected]),
    )
    assert torch.allclose(
        sim._steer_curve_off_deg,
        torch.tensor([d["steer_curve_offset_deg"] for d in expected]),
    )
    assert torch.allclose(
        sim._throttle_mps,
        torch.tensor([d["throttle_mps"] for d in expected]),
    )
    assert torch.allclose(
        sim._throttle_deadband,
        torch.tensor([d["throttle_deadband"] for d in expected]),
    )
