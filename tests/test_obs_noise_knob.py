"""The ``obs_noise`` knob: catalogue registration, spec plumbing, refusals.

Covers the feature-only observation-noise knob end to end at the spec layer:
the catalogue entry, the ``EnvSpec`` field and its hash exemption, the
``Builder.sim_cfg`` landing site the env reads, and the refusal on a camera
env. GPU-free: no sim is constructed.
"""

import pytest

from deepracer_genesis.experiment import (
    PPO,
    AsymmetricCameraPolicy,
    CameraEnvironment,
    FeatureEnvironment,
    SpecError,
    VectorPolicy,
)
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.experiment.overrides import override
from deepracer_genesis.experiment.spec import _active_knobs
from deepracer_genesis.randomization.catalog import BY_NAME


def _feature_spec():
    """A minimal validated feature spec (4 CPU envs)."""
    return (FeatureEnvironment(num_envs=4, backend="cpu")
            >> VectorPolicy() >> PPO()).build(seed=0)


def _camera_spec():
    """A minimal validated camera spec (4 CPU envs, rasterizer)."""
    return (CameraEnvironment(num_envs=4, backend="cpu")
            >> AsymmetricCameraPolicy() >> PPO()).build(seed=0)


def test_obs_noise_is_a_feature_only_observation_knob():
    """The catalogue advertises a feature-only Gaussian obs-noise knob."""
    knob = BY_NAME["obs_noise"]
    assert knob.modalities == frozenset({"feature"})
    assert knob.group == "observation"
    assert knob.cfg_key == "obs.obs_noise"


def test_obs_noise_reaches_the_env_config_through_env_spec():
    """The EnvSpec field lands in cfg['obs']['obs_noise'], off when unset."""
    base = _feature_spec()
    assert base.env.obs_noise is None
    assert Builder(base).sim_cfg()["obs"]["obs_noise"] == 0.0

    on = override(base, "env.obs_noise", 0.02)
    on.validate()
    assert on.env.obs_noise == 0.02
    assert Builder(on).sim_cfg()["obs"]["obs_noise"] == 0.02
    assert {knob.name for knob, _ in _active_knobs(on)} == {"obs_noise"}

    rng = override(base, "env.obs_noise", (0.0, 0.05))
    rng.validate()
    assert rng.env.obs_noise == (0.0, 0.05)
    assert Builder(rng).sim_cfg()["obs"]["obs_noise"] == (0.0, 0.05)
    assert {knob.name for knob, _ in _active_knobs(rng)} == {"obs_noise"}

    zero_rng = override(base, "env.obs_noise", (0.0, 0.0))
    zero_rng.validate()
    assert _active_knobs(zero_rng) == []


def test_obs_noise_stage_accepts_space_and_range():
    """FeatureEnvironment accepts a FloatRange Space or (lo, hi) tuple."""
    from deepracer_genesis.randomization.spaces import FloatRange

    from_space = (FeatureEnvironment(num_envs=4, backend="cpu",
                                     obs_noise=FloatRange(0.0, 0.05))
                  >> VectorPolicy() >> PPO()).build(seed=0)
    assert from_space.env.obs_noise == (0.0, 0.05)
    assert Builder(from_space).sim_cfg()["obs"]["obs_noise"] == (0.0, 0.05)


def test_obs_noise_is_hash_exempt_when_unset():
    """Setting the field changes the id; leaving it None keeps it stable."""
    base = _feature_spec()
    assert base.id() == _feature_spec().id()
    assert override(base, "env.obs_noise", 0.02).id() != base.id()
    assert override(base, "env.obs_noise", (0.0, 0.05)).id() != base.id()


def test_obs_noise_refuses_a_camera_env():
    """A camera env cannot observe the knob, so the spec refuses to build."""
    cam = override(_camera_spec(), "env.obs_noise", 0.02)
    with pytest.raises(SpecError, match="no effect in camera mode"):
        cam.validate()
    cam_rng = override(_camera_spec(), "env.obs_noise", (0.0, 0.05))
    with pytest.raises(SpecError, match="no effect in camera mode"):
        cam_rng.validate()


@pytest.mark.parametrize(
    "bad",
    [-0.01, float("nan"), True, "0.02", (-0.01, 0.05), (0.05, 0.01),
     (0.0, float("nan")), (0.0, True), (0.0, 0.02, 0.05)],
)
def test_obs_noise_rejects_a_non_std(bad):
    """The field is a finite non-negative Gaussian std or (lo, hi) range."""
    spec = override(_feature_spec(), "env.obs_noise", bad)
    with pytest.raises(SpecError, match="obs_noise"):
        spec.validate()
