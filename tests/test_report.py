"""Reporter unit tests over synthetic EvalRecords.

Self-contained: builds the archetype specs it needs inline via the DSL, so it
does not depend on any authored experiments/examples package.
"""

from dataclasses import replace

from deepracer_genesis.experiment import (
    AsymmetricCameraPolicy,
    CameraEnvironment,
    DomainRandomizationActions,
    DomainRandomizationCamera,
    DomainRandomizationPhysics,
    DomainRandomizationTrackAppearance,
    FeatureEnvironment,
    FrozenCNNToFeatureVector,
    SafeRLCameraEnvironment,
    VectorPolicy,
)
from deepracer_genesis.experiment.evaluator import EvalRecord
from deepracer_genesis.experiment.report import grouped_rows, spec_axes
from deepracer_genesis.experiment.spec import NEUTRAL_PHYSICS, active_knobs


def _camera_full_dr():
    return (CameraEnvironment(render="madrona", num_envs=64)
            >> DomainRandomizationTrackAppearance(strength=0.6)
            >> DomainRandomizationCamera(brightness=(0.7, 1.3), camera_jitter=True)
            >> DomainRandomizationPhysics()
            >> AsymmetricCameraPolicy(actor_keys=("camera",),
                                      critic_keys=("camera", "state"))
            >> DomainRandomizationActions(steer_noise=0.02)).build()


def _camera_no_dr():
    return (CameraEnvironment(render="madrona", num_envs=64)
            >> AsymmetricCameraPolicy(actor_keys=("camera",),
                                      critic_keys=("camera", "state"))).build()


def _safe_transfer():
    return (SafeRLCameraEnvironment(render="madrona",
                                    cost="offtrack_or_overspeed", budget=25.0)
            >> DomainRandomizationCamera(brightness=(0.7, 1.3))
            >> FrozenCNNToFeatureVector(checkpoint="x.pt", output_dim=256)
            >> VectorPolicy(keys=("encoded", "state"))
            >> DomainRandomizationActions(steer_noise=0.02)).build()


def _feature():
    return (FeatureEnvironment(num_envs=64) >> VectorPolicy(keys=("state",))).build()


def _rec(spec, variant, group, seed=0, **metrics):
    return EvalRecord(spec_id=spec.id(), spec=spec.to_dict(), seed=seed,
                      group=group, variant=variant, metrics=metrics)


def test_spec_axes_derivation():
    full = _camera_full_dr()
    expected_full = "+".join(sorted({k.name for k, _ in active_knobs(full)}))
    axes = spec_axes(full.to_dict())
    assert axes == {"modality": "camera", "render": "madrona",
                    "algorithm": "PPO", "asymmetry": "asymmetric",
                    "encoder": "none", "dr_profile": expected_full}
    axes = spec_axes(_camera_no_dr().to_dict())
    assert axes["dr_profile"] == "none" and axes["asymmetry"] == "asymmetric"
    axes = spec_axes(_safe_transfer().to_dict())
    assert axes["algorithm"] == "PPOLagrangian"
    assert axes["encoder"] == "frozen_cnn"
    assert axes["dr_profile"] == "brightness+steer_noise"


def test_spec_axes_reflects_modern_dr_knobs_from_catalog():
    latency_spec = (
        FeatureEnvironment(num_envs=64)
        >> VectorPolicy(keys=("state",))
        >> DomainRandomizationActions(
            latency_ms=(30.0, 90.0),
            decision_drop=0.05,
            steer_asym_ratio_range=(0.7, 1.4),
        )
    ).build()
    assert (
        spec_axes(latency_spec.to_dict())["dr_profile"]
        == "decision_drop+latency_ms+steer_asym_ratio"
    )

    direction_spec = (
        FeatureEnvironment(num_envs=64, random_direction=0.5)
        >> VectorPolicy(keys=("state",))
    ).build()
    assert spec_axes(direction_spec.to_dict())["dr_profile"] == "direction"

    obs_noise_spec = (
        FeatureEnvironment(num_envs=64, obs_noise=0.02)
        >> VectorPolicy(keys=("state",))
    ).build()
    assert spec_axes(obs_noise_spec.to_dict())["dr_profile"] == "obs_noise"

    visual_spec = (
        CameraEnvironment(render="madrona", num_envs=64)
        >> DomainRandomizationTrackAppearance(strength=0.6)
        >> DomainRandomizationCamera(pixel_noise=0.02)
        >> AsymmetricCameraPolicy(actor_keys=("camera",),
                                  critic_keys=("camera", "state"))
    ).build()
    assert (
        spec_axes(visual_spec.to_dict())["dr_profile"]
        == "pixel_noise+world_color"
    )

    throttle_spec = (
        FeatureEnvironment(num_envs=64)
        >> VectorPolicy(keys=("state",))
        >> DomainRandomizationActions(throttle_scale=0.45, throttle_deadband=0.35)
    ).build()
    assert (
        spec_axes(throttle_spec.to_dict())["dr_profile"]
        == "throttle_deadband+throttle_scale"
    )

    # Neutral physics values equal to defaults must still report "none".
    base = _feature()
    neutral = replace(
        base,
        obs_dr=replace(base.obs_dr, physics=dict(NEUTRAL_PHYSICS)),
    )
    assert spec_axes(neutral.to_dict())["dr_profile"] == "none"


def test_grouped_rows_keeps_modern_dr_conditions_separate():
    nominal = _feature()
    latency = (
        FeatureEnvironment(num_envs=64)
        >> VectorPolicy(keys=("state",))
        >> DomainRandomizationActions(latency_ms=(30.0, 90.0))
    ).build()
    direction = (
        FeatureEnvironment(num_envs=64, random_direction=0.5)
        >> VectorPolicy(keys=("state",))
    ).build()
    obs_noise = (
        FeatureEnvironment(num_envs=64, obs_noise=0.02)
        >> VectorPolicy(keys=("state",))
    ).build()
    recs = [
        _rec(nominal, "none", "dr", seed=0, completion_rate=0.2),
        _rec(latency, "latency", "dr", seed=0, completion_rate=0.6),
        _rec(direction, "direction", "dr", seed=0, completion_rate=0.8),
        _rec(obs_noise, "obs_noise", "dr", seed=0, completion_rate=0.9),
    ]
    rows = grouped_rows(recs)
    by_profile = {row["dr_profile"]: row["completion_rate"][0] for row in rows}
    assert by_profile == {
        "none": 0.2,
        "latency_ms": 0.6,
        "direction": 0.8,
        "obs_noise": 0.9,
    }


def test_grouped_rows_aggregate_over_seeds():
    feat = _feature()
    recs = [_rec(feat, "feature", "baselines", seed=s, completion_rate=0.9 + 0.02 * s)
            for s in range(2)]
    rows = grouped_rows(recs)
    assert len(rows) == 1
    mean, std = rows[0]["completion_rate"]
    assert abs(mean - 0.91) < 1e-9 and std > 0
    assert rows[0]["n_runs"] == 2


def test_grouped_rows_separate_episode_rules():
    feat = _feature()
    old = _rec(feat, "a", "b", completion_rate=0.2)
    new = _rec(feat, "a", "b", completion_rate=0.8, episode_rule="first_per_env")
    rows = grouped_rows([old, new])
    assert {row["episode_rule"]: row["completion_rate"][0] for row in rows} == {
        "all_finished": 0.2,
        "first_per_env": 0.8,
    }
