"""Two short functional runs that exercise the whole v3 pipeline end to end.

Not an experiment: each class is a deliberately small budget over the real
example pipelines, run once per front type, so one run dir proves the
telemetry schema, the terminal snapshot, the per-track scalars and the ONNX
export path. Feature front ~3M env-steps, camera front ~1.5M env-steps.

Run::

    env -u PYTHONPATH .venv/bin/python -m deepracer_genesis.experiment \
        experiments.pipeline_v3_check:FeatureV3Check --root runs/pipeline_v3
    env -u PYTHONPATH .venv/bin/python -m deepracer_genesis.experiment \
        experiments.pipeline_v3_check:CameraV3Check --root runs/pipeline_v3

Each class must run in its own process: Genesis builds one scene per process.
"""

from deepracer_genesis.envs.features import SelectFeatures
from deepracer_genesis.experiment import (
    PPO,
    AsymmetricCameraPolicy,
    CameraEnvironment,
    DomainRandomizationActions,
    DomainRandomizationCamera,
    DomainRandomizationPhysics,
    DomainRandomizationTrackAppearance,
    Evaluation,
    Experiment,
    FeatureEnvironment,
    VectorPolicy,
)
from deepracer_genesis.randomization.spaces import FloatRange, SymRange

FULL = ("v_forward", "v_lateral", "yaw_rate", "lateral", "heading",
        "last_action", "lookahead_xy")

#: two distinct geometries from the existing pool, so per-track scalars are plural
TRAIN_TRACKS = ("reinvent_base", "donut_track")


class FeatureV3Check(Experiment):
    """Privileged feature-vector front, ~3M env-steps on the GPU backend.

    Blends: 1024 parallel envs across two pool tracks + the FULL feature set
    + physics DR + a two-track out-of-loop holdout, so the run writes two
    ``track/<track>/...`` groups and a full holdout block.
    """

    total_env_steps = 3_000_000
    eval_every_steps = 1_000_000
    group = "pipeline_v3"
    variant = "feature_v3"

    def pipeline(self):
        return (
            FeatureEnvironment(num_envs=1024, tracks=TRAIN_TRACKS,
                               feature_set=SelectFeatures,
                               feature_params={"features": FULL})
            >> DomainRandomizationPhysics(friction=FloatRange(0.6, 1.4),
                          mass=SymRange(0.2), com=SymRange(0.01))
            >> VectorPolicy(keys=("state",))
            >> Evaluation(real_tracks=TRAIN_TRACKS, charts=True)
        )


class CameraV3Check(Experiment):
    """End-to-end camera front, ~1.5M env-steps on the Madrona renderer.

    Blends: 128 envs + 160x120 camera + appearance/camera/physics/action DR
    + the asymmetric camera policy + a single-track holdout. Mirrors
    ``experiments.camera_std_sweep``'s proven 128-env / 8-minibatch layout,
    which is the largest camera config that fits this card.
    """

    total_env_steps = 1_500_000
    eval_every_steps = 750_000
    group = "pipeline_v3"
    variant = "camera_v3"

    def pipeline(self):
        return (
            CameraEnvironment(render="madrona", resolution=(160, 120),
                              num_envs=128)
            >> DomainRandomizationTrackAppearance(strength=0.6)
            >> DomainRandomizationCamera(brightness=(0.7, 1.3), hue=0.05,
                                         blur=0.3, camera_jitter=True)
            >> DomainRandomizationPhysics()
            >> AsymmetricCameraPolicy(actor_keys=("camera",),
                                      critic_keys=("camera", "state"))
            >> DomainRandomizationActions(steer_noise=0.02, speed_noise=0.05,
                                          delay_steps=1)
            >> PPO(minibatches=8)
            >> Evaluation(real_tracks=("reinvent_base",), charts=True)
        )
