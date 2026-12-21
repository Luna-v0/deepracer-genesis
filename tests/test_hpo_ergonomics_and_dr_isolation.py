"""Tests for HPO ergonomics, run() early_stop, direction & obs_noise DR, and eval isolation.

Covers:
(a) default_hyperspace(arch, overrides) compatibility with suggest_value and stages.PPO,
(b) hp_to_kwargs(trial_params, arch_keys) round-tripping an Optuna trial into stages,
(c) run(..., early_stop=...) passthrough to both continuous and discrete backends,
(d) direction catalogue knob, per-episode sampling, and fixed nominal eval direction,
(e) obs_noise per-episode range sampling, actor-only/clean-critic application, and
    zero-noise stripping across build_single_track_sim, rollout_video, and dr_editor.
"""

from __future__ import annotations

import dataclasses
import math
import sys
import types
from types import SimpleNamespace

import optuna
import pytest
import torch

from deepracer_genesis.configs.cfgs import get_env_cfg
from deepracer_genesis.crn import build_scenario_bank
from deepracer_genesis.envs.base_env import DeepRacerEnv
from deepracer_genesis.experiment import (
    DEFAULT_MLP_KEYS,
    PPO,
    AsymmetricCameraPolicy,
    CameraEnvironment,
    DomainRandomizationActions,
    DomainRandomizationCamera,
    DomainRandomizationPhysics,
    Evaluation,
    Experiment,
    FeatureEnvironment,
    SpecError,
    VectorPolicy,
    default_hyperspace,
    hp_to_kwargs,
    run,
    strip_dr,
)
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.experiment.cv import suggest_value
from deepracer_genesis.experiment.evaluator import build_single_track_sim
from deepracer_genesis.experiment.overrides import override
from deepracer_genesis.experiment.spec import _active_knobs
from deepracer_genesis.randomization.catalog import BY_NAME
from deepracer_genesis.randomization.spaces import FloatRange

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ------------------------------------------------------------------ helpers


def _feature_spec(**env_kwargs):
    """Build a minimal validated CPU feature spec."""
    return (
        FeatureEnvironment(num_envs=4, backend="cpu", **env_kwargs)
        >> VectorPolicy()
        >> PPO()
    ).build(seed=0)


def _camera_spec(**env_kwargs):
    """Build a minimal validated CPU camera spec."""
    return (
        CameraEnvironment(num_envs=4, backend="cpu", **env_kwargs)
        >> AsymmetricCameraPolicy()
        >> PPO()
    ).build(seed=0)


def _stub_env(
    num_envs: int,
    *,
    obs_noise=0.0,
    random_direction: bool | float = False,
    routed: bool = False,
) -> DeepRacerEnv:
    """Create a Genesis-free DeepRacerEnv stub exercising real reset_idx/_post_physics."""
    env = object.__new__(DeepRacerEnv)
    env.device = torch.device("cpu")
    env.num_envs = num_envs
    env.vision = False
    env.dt = 0.02
    env.cfg = get_env_cfg(vision=False, randomize=False, backend="cpu")
    env.cfg["obs"]["obs_noise"] = obs_noise
    env.cfg["spawn"]["random_direction"] = random_direction
    env.cfg["spawn"]["random_start"] = False
    env.cfg["spawn"]["spawn_lateral_noise"] = 0.0
    env.cfg["spawn"]["spawn_yaw_noise"] = 0.0

    env.dir_sign = torch.ones(num_envs)
    env.track_width_factor = torch.ones(num_envs)
    env.obs_noise_std = torch.zeros(num_envs)
    env.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
    env.laps = torch.zeros(num_envs)
    env.progress_m = torch.zeros(num_envs)
    env.episode_progress_m = torch.zeros(num_envs)
    env.actions = torch.zeros(num_envs, 2)
    env.last_actions = torch.zeros(num_envs, 2)
    env.applied_actions = env.actions
    env.extras = {"log": {}}
    env.episode_sums = {}
    env.emit_cost = False
    env._act_delay = 0
    env._steer_asym_active = False
    env._timing = None
    env.control = None
    env.scenarios = None
    env.scenario_ordinal = torch.zeros(num_envs, dtype=torch.long)
    env._routed = routed

    clean_actor = torch.arange(num_envs * 4, dtype=torch.float32).reshape(num_envs, 4)
    clean_critic = torch.arange(num_envs * 6, dtype=torch.float32).reshape(num_envs, 6)
    env._clean_actor = clean_actor
    env._clean_critic = clean_critic

    def _spawn_pose(env_ids, random_start, lateral_noise=0.0, yaw_noise=0.0):
        k = len(env_ids)
        return torch.zeros(k, 2), torch.zeros(k)

    def _localize(pos_xy, envs_idx=None):
        k = pos_xy.shape[0]
        return {
            "wp_idx": torch.zeros(k, dtype=torch.long),
            "lateral": torch.zeros(k),
            "half_width": torch.full((k,), 0.4),
            "half_width_term": torch.full((k,), 0.5),
            "track_yaw": torch.zeros(k),
            "progress_m": torch.zeros(k),
        }

    env.track = SimpleNamespace(
        spawn_pose=_spawn_pose,
        localize=_localize,
        total_len_env=torch.full((num_envs,), 20.0),
    )

    last_qpos = {"val": None}

    def _reset_pose(qpos, env_ids):
        last_qpos["val"] = qpos.clone()

    def _kinematics():
        pos = torch.zeros(num_envs, 3)
        quat = torch.zeros(num_envs, 4)
        quat[:, 0] = 1.0
        vel = torch.zeros(num_envs, 3)
        ang = torch.zeros(num_envs, 3)
        return pos, quat, vel, ang

    env.car = SimpleNamespace(reset_pose=_reset_pose, kinematics=_kinematics)
    env._last_qpos = last_qpos
    env.renderer = SimpleNamespace(resample_appearance=lambda ids: None)
    env.signals = SimpleNamespace(invalidate=lambda: None)
    env.feature_set = SimpleNamespace(
        reset=lambda ids: None,
        compute=lambda: clean_actor.clone(),
        compute_actor=lambda: clean_actor.clone(),
        compute_critic=lambda: clean_critic.clone(),
    )
    return env


# ---------------------------------------------- (a) default_hyperspace


@pytest.mark.parametrize("arch", ["feature", "e2e", "camera", "frozen_cnn", "distill"])
def test_default_hyperspace_accepted_by_suggest_value(arch):
    """Every entry of default_hyperspace(arch) is accepted by suggest_value."""
    space = default_hyperspace(arch)
    assert set(DEFAULT_MLP_KEYS) <= set(space)
    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    drawn = {name: suggest_value(trial, name, entry) for name, entry in space.items()}
    assert set(drawn) == set(space)
    assert drawn["mlp_width"] in (64, 128, 256, 512)
    assert 1 <= drawn["mlp_depth"] <= 3
    assert drawn["mlp_activation"] in ("relu", "elu", "tanh")


def test_default_hyperspace_ppo_axes_match_stages_ppo_fields():
    """Every non-MLP axis in PPO hyperspaces is consumed by stages.PPO."""
    ppo_fields = {f.name for f in dataclasses.fields(PPO)}
    for arch in ("feature", "e2e", "camera", "frozen_cnn"):
        space = default_hyperspace(arch)
        stage_keys = set(space) - set(DEFAULT_MLP_KEYS)
        assert stage_keys == {"lr", "entropy_coef", "epochs", "minibatches"}
        assert stage_keys <= ppo_fields


def test_default_hyperspace_overrides_merge_drop_and_validate():
    """Overrides merge tweaks, drop None axes, and reject bad arch/budget/entries."""
    base = default_hyperspace("feature")
    tweaked = default_hyperspace(
        "feature",
        overrides={
            "lr": FloatRange(1e-4, 5e-4, log=True),
            "clip": {"type": "float", "low": 0.1, "high": 0.3},
            "mlp_activation": None,
        },
    )
    assert "mlp_activation" not in tweaked
    assert "mlp_activation" in base  # defaults were not mutated
    assert tweaked["clip"] == {"type": "float", "low": 0.1, "high": 0.3}
    assert isinstance(tweaked["lr"], FloatRange)

    with pytest.raises(ValueError, match="unknown arch"):
        default_hyperspace("nonexistent")
    with pytest.raises(ValueError, match="budget keys"):
        default_hyperspace("feature", overrides={"steps": (1000, 2000)})
    with pytest.raises(ValueError, match="unrecognized hyperspace entry"):
        default_hyperspace("feature", overrides={"lr": 123})


# ---------------------------------------------- (b) hp_to_kwargs


def test_hp_to_kwargs_round_trips_optuna_trial_into_stages():
    """A trial sampled from default_hyperspace splits cleanly into PPO + VectorPolicy."""
    space = default_hyperspace("feature")
    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    params = {name: suggest_value(trial, name, entry) for name, entry in space.items()}
    snapshot = dict(params)

    stage_kwargs, mlp_dict = hp_to_kwargs(params, DEFAULT_MLP_KEYS)
    assert params == snapshot  # pure function: input not mutated
    assert set(stage_kwargs) == {"lr", "entropy_coef", "epochs", "minibatches"}
    assert mlp_dict == {
        "hidden": (params["mlp_width"],) * params["mlp_depth"],
        "activation": params["mlp_activation"],
    }

    spec = (
        FeatureEnvironment(num_envs=4, backend="cpu")
        >> VectorPolicy(mlp=mlp_dict)
        >> PPO(**stage_kwargs)
    ).build(seed=0)
    assert spec.policy.mlp == mlp_dict
    for key, val in stage_kwargs.items():
        assert spec.algorithm.ppo[key] == val


def test_hp_to_kwargs_defaults_and_error_handling():
    """Missing MLP keys fall back to DEFAULT_MLP; bad keys/values raise ValueError."""
    stage_kwargs, mlp_dict = hp_to_kwargs({"lr": 1e-4, "mlp_width": 128}, DEFAULT_MLP_KEYS)
    assert stage_kwargs == {"lr": 1e-4}
    assert mlp_dict == {"hidden": (128, 128, 128), "activation": "elu"}

    _, mlp_hidden = hp_to_kwargs({"mlp_hidden": (64, 32)}, ("mlp_hidden",))
    assert mlp_hidden == {"hidden": (64, 32), "activation": "elu"}

    with pytest.raises(ValueError, match="unknown arch_keys"):
        hp_to_kwargs({"lr": 1e-4}, ("bogus_key",))
    with pytest.raises(ValueError, match="mlp_width"):
        hp_to_kwargs({"mlp_width": 0}, DEFAULT_MLP_KEYS)
    with pytest.raises(ValueError, match="mlp_depth"):
        hp_to_kwargs({"mlp_depth": True}, DEFAULT_MLP_KEYS)
    with pytest.raises(ValueError, match="mlp_activation"):
        hp_to_kwargs({"mlp_activation": "   "}, DEFAULT_MLP_KEYS)


# ---------------------------------------------- (c) run() early_stop passthrough


def test_run_forwards_early_stop_to_rsl_backend(monkeypatch):
    """run(..., early_stop=...) passes the plateau config straight to run_rsl."""
    captured = {}

    def _fake_run_rsl(spec, root="runs", on_eval=None, early_stop=None):
        captured["spec"] = spec
        captured["root"] = root
        captured["on_eval"] = on_eval
        captured["early_stop"] = early_stop
        return "sentinel_record"

    import deepracer_genesis.experiment.rsl_backend as rsl_mod

    monkeypatch.setattr(rsl_mod, "run_rsl", _fake_run_rsl)
    early_stop = {
        "metric": "clean_completion_rate",
        "patience": 3,
        "min_steps": 3_000_000,
        "min_delta": 0.0,
    }
    spec = _feature_spec()
    out = run(spec, root="runs/test", early_stop=early_stop)
    assert out == "sentinel_record"
    assert captured["spec"] == spec
    assert captured["root"] == "runs/test"
    assert captured["early_stop"] == early_stop


def test_run_forwards_early_stop_to_categorical_backend(monkeypatch):
    """run(..., early_stop=...) forwards early_stop to run_categorical for discrete specs."""
    captured = {}

    def _fake_run_cat(spec, root="runs", on_eval=None, early_stop=None):
        captured["spec"] = spec
        captured["early_stop"] = early_stop
        return "cat_record"

    import deepracer_genesis.algorithms.categorical_ppo as cat_mod

    monkeypatch.setattr(cat_mod, "run_categorical", _fake_run_cat)
    spec = (
        FeatureEnvironment(num_envs=4, backend="cpu")
        >> VectorPolicy(actions=((-1.0, 0.5), (0.0, 0.5), (1.0, 0.5)))
        >> PPO()
    ).build(seed=0)
    early_stop = {"metric": "completion_rate", "patience": 2}
    assert run(spec, root="runs/cat", early_stop=early_stop) == "cat_record"
    assert captured["early_stop"] == early_stop


@pytest.mark.parametrize(
    "bad",
    ["not-a-dict", {"patience": 3}, {"metric": "completion_rate", "patience": 0}],
)
def test_run_rejects_malformed_early_stop(bad):
    """Malformed early_stop configs raise ValueError before touching a backend."""
    with pytest.raises(ValueError, match="early_stop"):
        run(_feature_spec(), build_only=True, early_stop=bad)


# ---------------------------------------------- (d) direction DR knob


def test_direction_registered_in_catalog_and_spec_plumbing():
    """direction is a modality-agnostic task knob landing in spawn.random_direction."""
    knob = BY_NAME["direction"]
    assert knob.modalities == frozenset({"camera", "feature"})
    assert knob.group == "task"
    assert knob.layer == "geometry"
    assert knob.cfg_key == "spawn.random_direction"
    assert knob.space == FloatRange(0.0, 0.5)

    base = _feature_spec()
    assert base.env.random_direction is False
    assert _active_knobs(base) == []
    assert Builder(base).sim_cfg()["spawn"]["random_direction"] is False

    on_bool = override(base, "env.random_direction", True)
    on_bool.validate()
    assert {k.name for k, _ in _active_knobs(on_bool)} == {"direction"}
    assert Builder(on_bool).sim_cfg()["spawn"]["random_direction"] is True

    on_prob = override(base, "env.random_direction", 0.5)
    on_prob.validate()
    assert {k.name for k, _ in _active_knobs(on_prob)} == {"direction"}
    assert Builder(on_prob).sim_cfg()["spawn"]["random_direction"] == 0.5

    cam_on = override(_camera_spec(), "env.random_direction", 0.5)
    cam_on.validate()
    assert {k.name for k, _ in _active_knobs(cam_on)} == {"direction"}


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), "cw"])
def test_direction_rejects_invalid_probabilities(bad):
    """random_direction must be a bool or a finite probability in [0, 1]."""
    spec = override(_feature_spec(), "env.random_direction", bad)
    with pytest.raises(SpecError, match="random_direction"):
        spec.validate()


def test_direction_samples_per_episode_and_stays_fixed_when_nominal():
    """reset_idx samples CW/CCW directions per episode when on and pins +1 when off."""
    torch.manual_seed(0)
    n = 64
    ids = torch.arange(n)

    train_env = _stub_env(n, random_direction=0.5)
    train_env.reset_idx(ids)
    draw1 = train_env.dir_sign.clone()
    assert set(draw1.tolist()) == {-1.0, 1.0}
    # reversed envs must have spawn yaw rotated by pi (sin(pi/2) == 1 in qpos[:, 6])
    qpos = train_env._last_qpos["val"]
    reversed_mask = draw1 < 0
    assert torch.allclose(qpos[reversed_mask, 6].abs(), torch.ones(int(reversed_mask.sum())), atol=1e-5)
    assert torch.allclose(qpos[~reversed_mask, 6], torch.zeros(int((~reversed_mask).sum())), atol=1e-5)

    train_env.reset_idx(ids)
    draw2 = train_env.dir_sign.clone()
    assert set(draw2.tolist()) == {-1.0, 1.0}
    assert not torch.equal(draw1, draw2)

    eval_env = _stub_env(n, random_direction=False)
    eval_env.dir_sign.fill_(-1.0)  # prove reset_idx restores nominal +1.0
    eval_env.reset_idx(ids)
    assert torch.equal(eval_env.dir_sign, torch.ones(n))


# ---------------------------------------------- (e) obs_noise per-episode & eval isolation


def test_obs_noise_samples_per_episode_and_keeps_critic_clean():
    """obs_noise=(lo, hi) resamples per episode and perturbs actor buffer only."""
    torch.manual_seed(123)
    n = 32
    ids = torch.arange(n)

    env = _stub_env(n, obs_noise=(0.01, 0.05), routed=True)
    env.reset_idx(ids)
    stds1 = env.obs_noise_std.clone()
    assert float(stds1.min()) >= 0.01
    assert float(stds1.max()) <= 0.05
    assert float(stds1.std()) > 0.0  # distinct per-env draws

    env.reset_idx(ids)
    stds2 = env.obs_noise_std.clone()
    assert not torch.equal(stds1, stds2)

    env._post_physics()
    assert not torch.allclose(env.obs_actor_buf, env._clean_actor)
    assert torch.equal(env.obs_critic_buf, env._clean_critic)
    assert torch.equal(env.state_buf, env._clean_critic)

    # Nominal eval: obs_noise=0.0 yields exact clean actor and critic observations
    clean_env = _stub_env(n, obs_noise=0.0, routed=True)
    clean_env.reset_idx(ids)
    assert torch.equal(clean_env.obs_noise_std, torch.zeros(n))
    clean_env._post_physics()
    assert torch.equal(clean_env.obs_actor_buf, clean_env._clean_actor)
    assert torch.equal(clean_env.obs_critic_buf, clean_env._clean_critic)


def test_crn_records_per_episode_obs_noise_and_direction_prob():
    """CRN bank draws per-episode obs_noise when active and supports float direction."""
    n_wps = 40
    ang = torch.linspace(0, 2 * math.pi, n_wps)
    center = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1).unsqueeze(0)
    normal = torch.zeros(1, n_wps, 2)
    normal[..., 1] = 1.0
    fake_env = SimpleNamespace(
        track=SimpleNamespace(
            names=["t0"],
            n_wps_v=torch.tensor([n_wps]),
            center=center,
            normal=normal,
            track_yaw=ang.unsqueeze(0),
        ),
        cfg={
            "spawn": {
                "random_start": True,
                "random_direction": 0.5,
                "spawn_lateral_noise": 0.1,
                "spawn_yaw_noise": 0.1,
                "spawn_height": 0.03,
            },
            "rand": {"track_width_scale": (1.0, 1.0)},
            "obs": {"obs_noise": (0.01, 0.05)},
        },
    )
    bank = build_scenario_bank(7, 32, fake_env)
    dirs = {e.direction for e in bank.entries}
    noises = [e.dr["obs_noise"] for e in bank.entries]
    assert dirs == {-1, 1}
    assert all(0.01 <= v <= 0.05 for v in noises)
    assert len(set(noises)) > 1
    assert bank.env_sig["obs_noise"] == [0.01, 0.05]


def test_eval_isolation_strips_obs_noise_and_direction_everywhere(monkeypatch, tmp_path):
    """build_single_track_sim, rollout_video, and EditorSession.from_target strip all DR."""
    noisy_spec = (
        FeatureEnvironment(
            num_envs=4,
            backend="cpu",
            obs_noise=(0.01, 0.05),
            random_direction=True,
        )
        >> DomainRandomizationPhysics(friction=(0.6, 1.4))
        >> VectorPolicy()
        >> DomainRandomizationActions(steer_noise=0.05)
        >> PPO()
        >> Evaluation(real_tracks=("reinvent_base",))
    ).build(seed=0)
    assert {"obs_noise", "direction"} <= {k.name for k, _ in _active_knobs(noisy_spec)}

    # 1. strip_dr helper
    nominal = strip_dr(noisy_spec)
    assert _active_knobs(nominal) == []
    nom_cfg = Builder(nominal).sim_cfg()
    assert nom_cfg["obs"]["obs_noise"] == 0.0
    assert nom_cfg["spawn"]["random_direction"] is False

    # 2. build_single_track_sim
    captured_sim = {}

    class _FakeEnv:
        def __init__(self, num_envs, env_cfg):
            captured_sim["num_envs"] = num_envs
            captured_sim["cfg"] = env_cfg

    monkeypatch.setattr("deepracer_genesis._gs.ensure_init", lambda backend: None)
    monkeypatch.setattr("deepracer_genesis.envs.DeepRacerEnv", _FakeEnv)
    build_single_track_sim(noisy_spec, "reinvent_base", num_envs=4)
    assert captured_sim["cfg"]["obs"]["obs_noise"] == 0.0
    assert captured_sim["cfg"]["spawn"]["random_direction"] is False
    assert captured_sim["cfg"]["rand"]["randomize"] is False
    assert "action_dr" not in captured_sim["cfg"]

    # 3. rollout_video
    captured_video = {}

    class _StopVideo(RuntimeError):
        pass

    class _SpyBuilder:
        def __init__(self, spec):
            captured_video["spec"] = spec
            captured_video["cfg"] = Builder(spec).sim_cfg()
            raise _StopVideo()

    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"fake")
    monkeypatch.setattr("deepracer_genesis.experiment.builder.Builder", _SpyBuilder)
    from deepracer_genesis.experiment.visualize import rollout_video

    with pytest.raises(_StopVideo):
        rollout_video(noisy_spec, ckpt=str(ckpt), steps=1)
    assert captured_video["spec"].env.obs_noise is None
    assert captured_video["spec"].env.random_direction is False
    assert captured_video["cfg"]["obs"]["obs_noise"] == 0.0
    assert captured_video["cfg"]["spawn"]["random_direction"] is False

    # 4. EditorSession.from_target
    monkeypatch.setattr("deepracer_genesis.experiment.builder.Builder", Builder)
    cam_dr_spec = (
        CameraEnvironment(num_envs=4, backend="cpu", random_direction=0.5)
        >> DomainRandomizationCamera(brightness=(0.7, 1.3))
        >> AsymmetricCameraPolicy()
        >> PPO()
    ).build(seed=0)

    class _TargetExp(Experiment):
        def spec(self):
            return cam_dr_spec

    fake_mod = types.ModuleType("_fake_dr_editor_target")
    fake_mod.TargetExp = _TargetExp
    monkeypatch.setitem(sys.modules, "_fake_dr_editor_target", fake_mod)

    captured_editor = {}

    class _StopEditor(RuntimeError):
        pass

    from deepracer_genesis.tools.dr_editor.session import EditorSession

    def _spy_init(self, env_cfg, num_envs, *, dr=None, spec=None):
        captured_editor["cfg"] = env_cfg
        captured_editor["dr"] = dr
        raise _StopEditor()

    monkeypatch.setattr(EditorSession, "__init__", _spy_init)
    with pytest.raises(_StopEditor):
        EditorSession.from_target("_fake_dr_editor_target:TargetExp", num_envs=4)
    assert captured_editor["cfg"]["obs"]["obs_noise"] == 0.0
    assert captured_editor["cfg"]["spawn"]["random_direction"] is False
    assert captured_editor["cfg"]["rand"]["randomize"] is False
    assert "image_aug" not in captured_editor["cfg"]
