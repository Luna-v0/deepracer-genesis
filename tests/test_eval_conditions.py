"""Eval-condition tests: the holdout must honour the study's randomised condition.

Covers ``EvalConfig.keep_dr`` end to end:
(a) the default reproduces today's all-nominal holdout and leaves spec ids alone,
(b) ``keep_dr=("direction",)`` keeps direction active in ``build_single_track_sim``
    while every other knob stays nominal,
(c) ``("*",)`` keeps the whole training condition,
(d) the resolved condition is recorded in ``eval_record.json``,
(e) a bad name fails at build time, never after training.
"""

from __future__ import annotations

import json

import pytest
import torch

from deepracer_genesis.experiment import (
    DomainRandomizationActions,
    DomainRandomizationPhysics,
    Evaluation,
    EvalConfig,
    FeatureEnvironment,
    PPO,
    SpecError,
    VectorPolicy,
    active_knobs,
    strip_dr,
)
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.experiment.evaluator import EvalRecord, build_single_track_sim
from deepracer_genesis.experiment.rsl_backend import _eval_conditions

#: Spec ids recorded BEFORE ``eval.keep_dr`` existed. They must not move: a new
#: EvalConfig field may not silently re-identify every run on disk.
BASELINE_FEATURE_ID = "954bac4294db"
BASELINE_FEATURE_EVAL_ID = "7152a5cfabcd"


def _noisy(**eval_kwargs):
    """Build a validated CPU feature spec whose knobs cover every DR layer.

    Args:
        **eval_kwargs: Keyword arguments forwarded to the ``Evaluation`` stage.

    Returns:
        A three-track-agnostic spec with physics, action, obs-noise and
        direction DR all active, plus the requested eval config.
    """
    return (
        FeatureEnvironment(num_envs=4, backend="cpu", obs_noise=(0.01, 0.05),
                          random_direction=0.5)
        >> DomainRandomizationPhysics(friction=(0.6, 1.4))
        >> VectorPolicy()
        >> DomainRandomizationActions(steer_noise=0.05)
        >> PPO()
        >> Evaluation(real_tracks=("reinvent_base",), **eval_kwargs)
    ).build(seed=0)


def _captured_holdout_cfg(monkeypatch, spec):
    """Run ``build_single_track_sim`` without Genesis and capture its sim cfg.

    Args:
        monkeypatch: pytest's monkeypatch fixture.
        spec: The experiment spec to build the holdout sim for.

    Returns:
        The ``env_cfg`` dict the holdout sim would have been constructed with.
    """
    captured = {}

    class _FakeEnv:
        def __init__(self, num_envs, env_cfg):
            captured["num_envs"] = num_envs
            captured["cfg"] = env_cfg

    monkeypatch.setattr("deepracer_genesis._gs.ensure_init", lambda backend: None)
    monkeypatch.setattr("deepracer_genesis.envs.DeepRacerEnv", _FakeEnv)
    build_single_track_sim(spec, "reinvent_base", num_envs=4)
    return captured["cfg"]


# ---------------------------------------------------------- (a) default = today


def test_default_keep_dr_reproduces_the_nominal_holdout(monkeypatch):
    """Without keep_dr the holdout sim is exactly today's: zero DR, +1 direction."""
    spec = _noisy()
    assert spec.eval.keep_dr == ()
    assert {"direction", "obs_noise", "friction", "steer_noise"} <= {
        k.name for k, _ in active_knobs(spec)}

    holdout = strip_dr(spec)
    assert active_knobs(holdout) == []
    cfg = _captured_holdout_cfg(monkeypatch, spec)
    assert cfg["obs"]["obs_noise"] == 0.0
    assert cfg["spawn"]["random_direction"] is False
    assert cfg["rand"]["randomize"] is False
    assert "action_dr" not in cfg


def test_default_keep_dr_leaves_existing_spec_ids_unchanged():
    """The new field is hash-exempt at its default, so run dirs stay valid."""
    feature = (FeatureEnvironment(num_envs=4, backend="cpu")
               >> VectorPolicy() >> PPO()).build(seed=0)
    assert feature.id() == BASELINE_FEATURE_ID
    evaluated = (FeatureEnvironment(num_envs=4, backend="cpu")
                 >> VectorPolicy() >> PPO()
                 >> Evaluation(real_tracks=("reinvent_base",))).build(seed=0)
    assert evaluated.id() == BASELINE_FEATURE_EVAL_ID


def test_keep_dr_changes_the_spec_id():
    """A run that keeps knobs is a different evaluation contract, not the same run."""
    nominal = _noisy()
    kept = _noisy(keep_dr=("direction",))
    assert nominal.id() != kept.id()
    assert nominal.id() == _noisy(keep_dr=()).id()   # explicit default == default


# ------------------------------------------- (b) the condition survives stripping


def test_keep_dr_direction_stays_active_in_the_holdout_sim(monkeypatch):
    """keep_dr=("direction",) evaluates under the study's own condition."""
    spec = _noisy(keep_dr=("direction",))
    assert spec.env is not None
    assert spec.env.random_direction == 0.5
    assert ("direction", 0.5) in [(k.name, v) for k, v in active_knobs(spec)]

    holdout = strip_dr(spec)
    assert [k.name for k, _ in active_knobs(holdout)] == ["direction"]
    assert holdout.env.random_direction == 0.5

    cfg = _captured_holdout_cfg(monkeypatch, spec)
    assert cfg["spawn"]["random_direction"] == 0.5
    # and nothing else leaked back in
    assert cfg["obs"]["obs_noise"] == 0.0
    assert cfg["rand"]["randomize"] is False
    assert "action_dr" not in cfg
    # random_start is spawn policy, not DR: it stays on either way
    assert cfg["spawn"]["random_start"] is True


def test_kept_direction_drives_reset_sampling(monkeypatch):
    """A holdout sim built from a keep_dr spec resamples CW/CCW per episode."""
    from types import SimpleNamespace

    from deepracer_genesis.configs.cfgs import get_env_cfg
    from deepracer_genesis.envs.base_env import DeepRacerEnv

    spec = _noisy(keep_dr=("direction",))
    cfg = _captured_holdout_cfg(monkeypatch, spec)
    n = 32

    env = object.__new__(DeepRacerEnv)
    env.device = torch.device("cpu")
    env.num_envs = n
    env.vision = False
    env.dt = 0.02
    env.cfg = get_env_cfg(vision=False, randomize=False, backend="cpu")
    env.cfg["spawn"].update(cfg["spawn"])
    env.dir_sign = torch.ones(n)
    env.track_width_factor = torch.ones(n)
    env.obs_noise_std = torch.zeros(n)
    env.episode_length_buf = torch.zeros(n, dtype=torch.long)
    env.laps = torch.zeros(n)
    env.progress_m = torch.zeros(n)
    env.episode_progress_m = torch.zeros(n)
    env.actions = torch.zeros(n, 2)
    env.last_actions = torch.zeros(n, 2)
    env.applied_actions = env.actions
    env.extras = {"log": {}}
    env.episode_sums = {}
    env.emit_cost = False
    env._act_delay = 0
    env._steer_asym_active = False
    env._timing = None
    env.control = None
    env.scenarios = None
    env.scenario_ordinal = torch.zeros(n, dtype=torch.long)
    env._routed = False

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
        total_len_env=torch.full((n,), 20.0))
    last_qpos = {"val": None}
    env.car = SimpleNamespace(
        reset_pose=lambda qpos, env_ids: last_qpos.__setitem__("val", qpos.clone()))
    env.renderer = SimpleNamespace(resample_appearance=lambda ids: None)
    env.feature_set = SimpleNamespace(reset=lambda ids: None)

    torch.manual_seed(0)
    draws = []
    for _ in range(5):
        env.reset_idx(torch.arange(n))
        draws.append(env.dir_sign.clone())
    assert all(set(d.tolist()) == {-1.0, 1.0} for d in draws)
    # the spawn yaw of every reversed env is rotated by pi: qpos holds
    # (cos(yaw/2), sin(yaw/2)) in columns 3 and 6, so reversed envs sit at z=1
    reversed_mask = draws[-1] < 0        # qpos belongs to the LAST reset
    assert bool(reversed_mask.any()) and bool((~reversed_mask).any())
    qpos = last_qpos["val"]
    assert qpos is not None
    assert torch.allclose(qpos[reversed_mask, 6].abs(),
                          torch.ones(int(reversed_mask.sum())), atol=1e-5)
    assert torch.allclose(qpos[~reversed_mask, 6],
                          torch.zeros(int((~reversed_mask).sum())), atol=1e-5)


# ----------------------------------------------------- (c) the whole condition


def test_keep_dr_wildcard_keeps_every_active_knob(monkeypatch):
    """keep_dr=("*",) evaluates under the full training condition."""
    spec = _noisy(keep_dr=("*",))
    train_knobs = sorted(k.name for k, _ in active_knobs(spec))
    holdout = strip_dr(spec)
    assert sorted(k.name for k, _ in active_knobs(holdout)) == train_knobs
    cfg = _captured_holdout_cfg(monkeypatch, spec)
    assert cfg["spawn"]["random_direction"] == 0.5
    assert cfg["obs"]["obs_noise"] == (0.01, 0.05)
    assert cfg["rand"]["randomize"] is True
    assert "action_dr" in cfg


def test_wildcard_cannot_be_combined_with_names():
    """'*' means everything; mixing it with names would be ambiguous."""
    with pytest.raises(ValueError, match="cannot be combined"):
        EvalConfig(keep_dr=("*", "direction"))


# ---------------------------------------------------------- (d) record on disk


def test_eval_conditions_recorded_in_eval_record(tmp_path):
    """eval_record.json states the resolved holdout condition."""
    spec = _noisy(keep_dr=("direction",))
    block = _eval_conditions(spec)
    assert block["holdout"]["policy"] == "condition-aware"
    assert block["holdout"]["keep_dr"] == ["direction"]
    assert block["holdout"]["active_knobs"] == ["direction"]
    assert block["holdout"]["random_direction"] == 0.5
    assert block["holdout"]["random_start"] is True
    assert block["holdout"]["tracks"] == ["reinvent_base"]
    assert "direction" in block["periodic"]["active_knobs"]

    nominal = _eval_conditions(_noisy())
    assert nominal["holdout"]["policy"] == "nominal"
    assert nominal["holdout"]["active_knobs"] == []
    assert nominal["holdout"]["random_direction"] is False

    record = EvalRecord(spec_id=spec.id(), spec=spec.to_dict(), seed=0,
                        group=None, variant=None, eval_conditions=block)
    path = record.save(str(tmp_path))
    on_disk = json.loads(open(path).read())
    assert on_disk["eval_conditions"]["holdout"]["keep_dr"] == ["direction"]
    assert EvalRecord.load(path).eval_conditions == block


def test_old_records_load_with_an_empty_eval_conditions_block(tmp_path):
    """A pre-field record loads: empty means 'unknown', not 'nominal'."""
    payload = {"spec_id": "x", "spec": {}, "seed": 0, "group": None,
               "variant": None}
    path = tmp_path / "eval_record.json"
    path.write_text(json.dumps(payload))
    assert EvalRecord.load(str(path)).eval_conditions == {}


# ------------------------------------------------------ (e) fail at build time


def test_keep_dr_unknown_name_fails_at_validate():
    """A typo raises at build, not after 15M steps at holdout."""
    with pytest.raises(SpecError, match="keep_dr names unknown"):
        (FeatureEnvironment(num_envs=4, backend="cpu")
         >> VectorPolicy() >> PPO()
         >> Evaluation(keep_dr=("direktion",))).build(seed=0)


def test_keep_dr_routeless_knob_fails_at_validate():
    """A knob with no spec route can never be kept, so it is rejected."""
    with pytest.raises(SpecError, match="no spec route"):
        (FeatureEnvironment(num_envs=4, backend="cpu")
         >> VectorPolicy() >> PPO()
         >> Evaluation(keep_dr=("background_dir",))).build(seed=0)


def test_keep_dr_inert_name_is_a_no_op():
    """Naming a knob this arm does not activate keeps nothing, and is not an error.

    The notebook build order is build().then(override the arm), so a keep list
    naming the arm's knob is transiently inert; warning there would fire on
    every correct cell.
    """
    spec = (FeatureEnvironment(num_envs=4, backend="cpu")
            >> VectorPolicy() >> PPO()
            >> Evaluation(keep_dr=("direction",))).build(seed=0)
    assert spec.eval.keep_dr == ("direction",)
    assert [k.name for k, _ in active_knobs(strip_dr(spec))] == []


def test_keep_dr_rejects_a_bare_string():
    """A string would iterate characters; require a tuple."""
    with pytest.raises(ValueError, match="must be a tuple"):
        EvalConfig(keep_dr="direction")  # type: ignore[arg-type]
