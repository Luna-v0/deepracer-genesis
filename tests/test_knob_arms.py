"""Catalogue metadata and the per-knob arm conversion (`arm_for`/`arm_reason`).

Every declared arm must land on exactly the knob it names when applied to a
real spec — the check runs through the library's own ``active_knobs``
resolver, so a wrong ``target`` fails here instead of silently widening
nothing. Which arms a study actually runs is the notebook's decision, so no
grid test lives here. No sim is built (spec level only).
"""

from typing import Any

import pytest

from deepracer_genesis.experiment import (
    PPO,
    AsymmetricCameraPolicy,
    CameraEnvironment,
    FeatureEnvironment,
    VectorPolicy,
)
from deepracer_genesis.experiment.overrides import override
from deepracer_genesis.experiment.spec import active_knobs
from deepracer_genesis.randomization.catalog import CATALOG, Knob, arm_for
from deepracer_genesis.randomization.spaces import FloatRange


def _feature_spec():
    """A minimal validated feature-env spec with no DR enabled."""
    return (FeatureEnvironment(num_envs=2, tracks=("reinvent_base",))
            >> VectorPolicy(keys=("state",)) >> PPO()).build()


def _camera_spec():
    """A minimal validated camera-env spec with no DR enabled."""
    return (CameraEnvironment(num_envs=2, tracks=("reinvent_base",))
            >> AsymmetricCameraPolicy() >> PPO()).build()


FEATURE_ARMS = [k for k in CATALOG
                if k.applies_in("feature") and k.arm_reason() is None]
CAMERA_ARMS = [k for k in CATALOG
               if k.applies_in("camera") and k.arm_reason() is None]


# ------------------------------------------------------------------ metadata
def test_feature_arms_declare_wide_and_target():
    assert FEATURE_ARMS, "no feature arms in the catalogue"
    for knob in FEATURE_ARMS:
        assert knob.wide is not None, knob.name
        assert isinstance(knob.target, tuple) and len(knob.target) == 2, knob.name


def test_applies_in_follows_the_modality_matrix():
    by_name = {k.name: k for k in CATALOG}
    assert by_name["friction"].applies_in("feature")
    assert by_name["friction"].applies_in("camera")
    assert by_name["world_color"].applies_in("camera")
    assert not by_name["world_color"].applies_in("feature")


def test_arm_reason_covers_flags_and_companions():
    by_name = {k.name: k for k in CATALOG}
    assert by_name["friction"].arm_reason() is None
    assert by_name["throttle_deadband"].arm_reason() == "needs throttle_scale set"
    reason = by_name["env_map_texture"].arm_reason()
    assert reason is not None and reason.startswith("not a per-env DR draw")
    reason = by_name["obs_noise"].arm_reason("camera")
    assert reason is not None and "camera" in reason


@pytest.mark.parametrize("knob", FEATURE_ARMS, ids=lambda k: k.name)
def test_feature_arm_activates_exactly_one_knob(knob):
    condition = arm_for(knob)
    assert condition.path is not None
    spec = _feature_spec()
    assert active_knobs(spec) == []
    arm = override(spec, condition.path, condition.patch)
    arm.validate()
    active = [(k.name, value) for k, value in active_knobs(arm)]
    assert active == [(condition.knob, condition.value)]


@pytest.mark.parametrize("knob", CAMERA_ARMS, ids=lambda k: k.name)
def test_camera_arm_resolves_to_exactly_one_knob(knob):
    # no validate(): a Nyx-only knob is inert under Madrona and vice versa, so
    # renderer compatibility is the knob's own property, not the arm's.
    condition = arm_for(knob)
    assert condition.path is not None
    arm = override(_camera_spec(), condition.path, condition.patch)
    active = [(k.name, value) for k, value in active_knobs(arm)]
    assert active == [(condition.knob, condition.value)]


# ------------------------------------------------------------------ guards
def _knob(name: str, **kw: Any) -> Knob:
    """A synthetic knob carrying explicit arm metadata (overridable per test)."""
    params: dict[str, Any] = {
        "space": FloatRange(0.0, 1.0), "layer": "physics",
        "cfg_key": "rand.friction_range", "group": "dynamics",
        "wide": 0.5, "target": ("obs_dr.physics", "friction_range"),
    }
    params.update(kw)
    return Knob(name=name, **params)


def test_unrouteable_knob_raises():
    with pytest.raises(ValueError, match="routable target"):
        arm_for(_knob("a", target=None))
    with pytest.raises(ValueError, match="routable target"):
        arm_for(_knob("a", target="obs_dr.physics"))
    with pytest.raises(ValueError, match="no one-knob arm can reach"):
        arm_for(_knob("a", target=("vision.env_map", "texture")))


def test_arm_without_a_wide_value_raises():
    with pytest.raises(ValueError, match="no wide value"):
        arm_for(_knob("a", wide=None))
